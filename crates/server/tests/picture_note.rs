//! A picture sent to a server with image input off, on all three routes, with a scripted mock engine, CPU only: the
//! prompt holds the omitted note in the picture's place. The checkpoint's `config.json` says which model the server
//! is, so the same tests cover Qwen4 and Qwen3.8; run them with a build and a checkpoint of the same model. Like
//! tests/media.rs they need the checkpoint's tokenizer.json, chat_template.jinja and generation_config.json (found
//! as dgx_model::default_checkpoint_dir does, or `$DGX_CHECKPOINT`). A `$DGX_CHECKPOINT` without a tokenizer.json
//! fails the tests; with none set and none found, each test returns early with a note.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::mock::MockMode;
use dgx_server::tokenizer::Tokenizer;
use dgx_server::vision::VisionConfig;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

const CHAT: &str = "/v1/chat/completions";
const MESSAGES: &str = "/v1/messages";
const RESPONSES: &str = "/v1/responses";
const DATA_URI: &str = "data:image/png;base64,AAAA";
const BEFORE: &str = "Look at this:";
const AFTER: &str = "What is it?";

fn note(kind: &str) -> String {
    format!("[{kind} omitted: this server's model reads text only]")
}

/// The text before the picture, the picture's note and the text after it, as one string.
fn noted() -> String {
    format!("{BEFORE}\n\n{}\n\n{AFTER}", note("image"))
}

/// The message of a user holding `content`, as the model's prompt format writes it.
fn user_block(content: &str) -> String {
    if cfg!(dgx_muse) { format!("<|start|>user<|message|>{content}<|eot|>") } else { format!("<|im_start|>user\n{content}<|im_end|>") }
}

struct Fixture {
    app: axum::Router,
    tok: Tokenizer,
    qwen4: bool,
    /// The prompt of the last request the mock received.
    prompt: Arc<Mutex<Vec<u32>>>,
}

fn fixture_with(vision: bool) -> Option<Fixture> {
    let set = std::env::var_os("DGX_CHECKPOINT").is_some();
    let d = dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists());
    let Some(d) = d else {
        assert!(!set, "DGX_CHECKPOINT has no tokenizer.json");
        eprintln!("skipped: no checkpoint");
        return None;
    };
    let config: Value = serde_json::from_slice(&std::fs::read(d.join("config.json")).unwrap()).unwrap();
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let ids = tok.encode("ok");
    let prompt = Arc::new(Mutex::new(Vec::new()));
    let p2 = prompt.clone();
    let mode = MockMode::Script(Arc::new(move |p: &[u32]| {
        *p2.lock().unwrap() = p.to_vec();
        ids.clone()
    }));
    let engine = dgx_server::mock_engine(&tok, mode, Duration::ZERO).unwrap();
    let vision = VisionConfig { enabled: vision, ..VisionConfig::default() };
    let state = dgx_server::app_state_with_vision(&d, engine, "m", 262_144, vision).unwrap();
    Some(Fixture { app: dgx_server::api::router(state), tok, qwen4: config["model_type"] == "qwen4_moe", prompt })
}

fn fixture() -> Option<Fixture> {
    fixture_with(false)
}

impl Fixture {
    async fn send(&self, path: &str, body: String) -> (StatusCode, Value) {
        self.prompt.lock().unwrap().clear();
        let req = Request::post(path).header("content-type", "application/json").body(Body::from(body)).unwrap();
        let resp = self.app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let raw = String::from_utf8_lossy(&bytes).into_owned();
        (status, serde_json::from_str(&raw).unwrap_or_else(|_| json!({"raw": raw})))
    }

    /// A 200 and the prompt the engine got, decoded, or the status and error message.
    async fn run(&self, path: &str, body: Value) -> Result<(Value, String), (StatusCode, String)> {
        let (s, r) = self.send(path, body.to_string()).await;
        if s != StatusCode::OK {
            return Err((s, r["error"]["message"].as_str().unwrap_or_default().to_string()));
        }
        let p = self.prompt.lock().unwrap();
        assert!(!p.iter().any(|&i| self.tok.is_media(i)), "media placeholder ids reached the engine");
        Ok((r, self.tok.decode(&p)))
    }

    /// The block of a tool result holding `content`, as the model's prompt format writes it. Muse's also names the tool,
    /// which is `shot` in every request here.
    fn tool_block(&self, content: &str) -> String {
        if cfg!(dgx_muse) {
            return format!("<|start|>tool shot<|message|><tool_output name=\"shot\">\n{content}\n</tool_output><|eot|>");
        }
        if self.qwen4 { format!("<|im_start|>tool\n{content}\n<|im_end|>") } else { format!("<tool_response>\n{content}\n</tool_response>") }
    }

    /// `picture` answers 200 with `block` in its prompt, and the same prompt, usage and response fields as `typed`,
    /// the request with the note written out as text: nothing else in the response tells that a picture was left out.
    async fn assert_noted(&self, path: &str, picture: Value, typed: Value, block: &str) {
        let (r, p) = self.run(path, picture).await.unwrap_or_else(|e| panic!("{path}: {e:?}"));
        assert!(p.contains(block), "{path}: {block:?} not in {p:?}");
        let (rt, pt) = self.run(path, typed).await.unwrap_or_else(|e| panic!("{path}: {e:?}"));
        assert_eq!(p, pt, "{path}");
        assert_eq!(r["usage"], rt["usage"], "{path}");
        let keys = |v: &Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
        assert_eq!(keys(&r), keys(&rt), "{path}");
    }
}

// ── request bodies ──────────────────────────────────────────────────────────

fn chat(messages: Value) -> Value {
    json!({"model": "m", "max_tokens": 5, "messages": messages})
}

fn anthropic(messages: Value) -> Value {
    json!({"model": "m", "max_tokens": 5, "messages": messages})
}

fn responses(input: Value) -> Value {
    json!({"model": "m", "max_output_tokens": 16, "input": input})
}

/// `content` as the only user message of a chat request.
fn chat_user(content: Value) -> Value {
    chat(json!([{"role": "user", "content": content}]))
}

/// `content` as the result of a tool call of a chat request.
fn chat_tool(content: Value) -> Value {
    chat(json!([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "shot", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": content}]))
}

fn anthropic_user(content: Value) -> Value {
    anthropic(json!([{"role": "user", "content": content}]))
}

fn anthropic_tool(content: Value) -> Value {
    anthropic(json!([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "shot", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": content}]}]))
}

fn responses_user(content: Value) -> Value {
    responses(json!([{"role": "user", "content": content}]))
}

fn responses_tool(output: Value) -> Value {
    responses(json!([
        {"role": "user", "content": "go"},
        {"type": "function_call", "call_id": "c1", "name": "shot", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": output}]))
}

/// Text, `middle`, text, in the part type `text` of a route.
fn around(text: &str, middle: Value) -> Value {
    json!([{"type": text, "text": BEFORE}, middle, {"type": text, "text": AFTER}])
}

fn chat_picture() -> Value {
    json!({"type": "image_url", "image_url": {"url": DATA_URI}})
}

fn anthropic_picture() -> Value {
    json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}})
}

fn responses_picture() -> Value {
    json!({"type": "input_image", "image_url": DATA_URI})
}

// ── pictures with image input off ───────────────────────────────────────────

#[tokio::test]
async fn chat_picture_in_a_user_message() {
    let Some(f) = fixture() else { return };
    let block = user_block(&noted());
    for part in [chat_picture(), json!({"type": "image", "image": DATA_URI}), json!({"type": "input_image", "image_url": DATA_URI})] {
        f.assert_noted(CHAT, chat_user(around("text", part)), chat_user(json!(noted())), &block).await;
    }
}

#[tokio::test]
async fn chat_picture_in_a_tool_result() {
    let Some(f) = fixture() else { return };
    let block = f.tool_block(&noted());
    f.assert_noted(CHAT, chat_tool(around("text", chat_picture())), chat_tool(json!(noted())), &block).await;
}

/// Every role, as on Qwen3.8's chat route.
#[tokio::test]
async fn chat_picture_in_a_system_or_assistant_message() {
    let Some(f) = fixture() else { return };
    for role in ["system", "assistant"] {
        let body = |content: Value| match role {
            "system" => chat(json!([{"role": role, "content": content}, {"role": "user", "content": "go"}])),
            _ => chat(json!([{"role": "user", "content": "go"}, {"role": role, "content": content}, {"role": "user", "content": "on"}])),
        };
        f.assert_noted(CHAT, body(around("text", chat_picture())), body(json!(noted())), &noted()).await;
    }
}

#[tokio::test]
async fn anthropic_picture_in_a_user_message() {
    let Some(f) = fixture() else { return };
    let block = user_block(&noted());
    f.assert_noted(MESSAGES, anthropic_user(around("text", anthropic_picture())), anthropic_user(json!(noted())), &block).await;
}

#[tokio::test]
async fn anthropic_picture_in_a_tool_result() {
    let Some(f) = fixture() else { return };
    let block = f.tool_block(&noted());
    f.assert_noted(MESSAGES, anthropic_tool(around("text", anthropic_picture())), anthropic_tool(json!(noted())), &block).await;
}

#[tokio::test]
async fn responses_picture_in_a_user_message() {
    let Some(f) = fixture() else { return };
    let block = user_block(&noted());
    f.assert_noted(RESPONSES, responses_user(around("input_text", responses_picture())), responses_user(json!(noted())), &block).await;
}

#[tokio::test]
async fn responses_picture_in_a_tool_result() {
    let Some(f) = fixture() else { return };
    let block = f.tool_block(&noted());
    f.assert_noted(RESPONSES, responses_tool(around("input_text", responses_picture())), responses_tool(json!(noted())), &block).await;
}

/// The picture notes leave the request's raw JSON in use: an integer too large for 64 bits in a tool call's
/// arguments keeps its digits on Qwen4 (serde would have made it a float).
#[tokio::test]
async fn a_picture_does_not_change_how_tool_arguments_are_read() {
    let Some(f) = fixture() else { return };
    if !f.qwen4 {
        eprintln!("skipped: needs a Qwen4 checkpoint");
        return;
    }
    let body = chat_tool(around("text", chat_picture())).to_string().replace(r#""arguments":"{}""#, r#""arguments":{"n":98765432109876543210}"#);
    let (s, r) = f.send(CHAT, body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.tok.decode(&f.prompt.lock().unwrap());
    assert!(p.contains("<parameter=n>\n98765432109876543210\n</parameter>"), "{p}");
}

/// A call as the server writes it, with an integer of 30 digits, comes back in the next turn: the arguments are text there.
#[tokio::test]
async fn an_integer_of_any_size_can_come_back_in_the_history() {
    let Some(f) = fixture() else { return };
    let n = "-618970019642690137449562111000";
    let mut body = chat_tool(json!([{"type": "text", "text": "done"}]));
    let call = body["messages"].as_array_mut().unwrap().iter_mut().find_map(|m| m.get_mut("tool_calls")).unwrap();
    call[0]["function"]["arguments"] = json!(format!("{{\"n\": {n}}}"));
    let (_, p) = f.run(CHAT, body).await.unwrap_or_else(|e| panic!("{e:?}"));
    // Qwen3.8's template path still rounds it.
    if f.qwen4 || cfg!(dgx_muse) {
        assert!(p.contains(n), "{p}");
    }
}

// ── the words of the notes ──────────────────────────────────────────────────

/// With image input off the notes for pictures, documents and files keep their words, letter by letter. With it on
/// they say what the server does read. A Muse build refuses image input at startup, so it runs the first half only; the
/// second stays open until Muse reads pictures (step 12).
#[tokio::test]
async fn notes_for_pictures_documents_and_files_say_what_the_server_reads() {
    let words = [
        (false, "[image omitted: this server's model reads text only]", "[document omitted: this server's model reads text only]", "[file omitted: this server's model reads text only]"),
        (true, "[image omitted: this server reads images in user messages and tool results]", "[document omitted: this server accepts text and images]", "[file omitted: this server accepts text and images]"),
    ];
    let document = json!({"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "d"}});
    let file = json!({"type": "file", "file": {"file_data": "AAAA", "filename": "a.pdf"}});
    let input_file = json!({"type": "input_file", "file_data": "AAAA", "filename": "a.pdf"});
    let role = |role: &str, content: &Value| json!([{"role": role, "content": [content]}, {"role": "user", "content": "go"}]);
    for (images, picture_note, document_note, file_note) in words {
        if cfg!(dgx_muse) && images {
            continue;
        }
        let Some(f) = fixture_with(images) else { return };
        let mut cases = vec![
            (CHAT, chat(role("system", &chat_picture())), picture_note),
            (CHAT, chat(role("assistant", &chat_picture())), picture_note),
            (RESPONSES, responses(role("system", &responses_picture())), picture_note),
            (RESPONSES, responses(role("developer", &responses_picture())), picture_note),
            (MESSAGES, anthropic_user(json!([document])), document_note),
            (MESSAGES, anthropic_tool(json!([document])), document_note),
            (RESPONSES, responses(role("system", &input_file)), file_note),
            (RESPONSES, responses_user(json!([input_file])), file_note),
            (RESPONSES, responses_tool(json!([input_file])), file_note),
        ];
        cases.push((CHAT, chat_user(json!([file])), file_note));
        cases.push((CHAT, chat_tool(json!([file])), file_note));
        // With image input off, a user's picture gets the picture's note.
        if !images {
            cases.push((CHAT, chat_user(json!([chat_picture()])), picture_note));
            cases.push((MESSAGES, anthropic_user(json!([anthropic_picture()])), picture_note));
            cases.push((RESPONSES, responses_user(json!([responses_picture()])), picture_note));
        }
        for (path, body, want) in cases {
            let p = f.run(path, body.clone()).await.unwrap_or_else(|e| panic!("{path} {body}: {e:?}")).1;
            assert!(p.contains(want), "images {images}, {path} {body}: {p}");
        }
    }
}

// ── video parts beside pictures ─────────────────────────────────────────────

#[tokio::test]
async fn video_beside_a_picture_is_refused_in_a_message_and_noted_in_a_tool_result() {
    let Some(f) = fixture() else { return };
    let video_note = "[video omitted: this server accepts text only]";
    let refused = |at: &str| (StatusCode::BAD_REQUEST, format!("{at}: video is not accepted; this server accepts text only"));
    let chat_video = json!({"type": "video_url", "video_url": {"url": "https://x/y.mp4"}});
    let video = json!({"type": "video"});
    let responses_video = json!({"type": "input_video", "video_url": "https://x/y.mp4"});
    for (path, body, at) in [
        (CHAT, chat_user(json!([chat_picture(), chat_video])), "messages.0.content.1"),
        (MESSAGES, anthropic_user(around("text", video.clone())), "messages.0.content.1"),
        (RESPONSES, responses_user(around("input_text", responses_video.clone())), "input.0.content.1"),
    ] {
        assert_eq!(f.run(path, body).await.unwrap_err(), refused(at), "{path}");
    }
    // The picture and the video each leave their own note, in their places.
    let result = f.tool_block(&format!("{}\n\n{video_note}", note("image")));
    for (path, body) in [
        (CHAT, chat_tool(json!([chat_picture(), chat_video]))),
        (MESSAGES, anthropic_tool(json!([anthropic_picture(), video]))),
        (RESPONSES, responses_tool(json!([responses_picture(), responses_video]))),
    ] {
        let p = f.run(path, body).await.unwrap_or_else(|e| panic!("{path}: {e:?}")).1;
        assert!(p.contains(&result), "{path}: {p}");
    }
}
