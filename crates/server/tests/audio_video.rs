//! Video and audio parts on all three routes, with image input off and on, with a scripted engine, CPU only. A message
//! that holds one is a 400; in a tool result it becomes a note. The checkpoint's `config.json` says which model the
//! server is, so the same tests cover Qwen4 and Qwen3.8; run them with a build and a checkpoint of the same model. A
//! `$DGX_CHECKPOINT` without a tokenizer.json fails them; with none set and none found, each test prints "skipped".
//! A Muse build has no image input yet: it runs every test with image input off only, and the other half stays open
//! until Muse reads pictures (step 12).

mod common;

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::engine::{Engine, GenerateRequest, RequestHandle, RequestId};
use dgx_server::mock::{MockEngine, MockMode};
use dgx_server::pictures::PictureIndex;
use dgx_server::tokenizer::Tokenizer;
use dgx_server::vision::VisionConfig;
use dgx_server::vision::testing::data_uri;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

const CHAT: &str = "/v1/chat/completions";
const MESSAGES: &str = "/v1/messages";
const COUNT: &str = "/v1/messages/count_tokens";
const RESPONSES: &str = "/v1/responses";
const IMAGE_NOTE: &str = "[image omitted: this server's model reads text only]";
/// The base64 of the sound in the parts below, and the address of the video: neither belongs in a log.
const SOUND: &str = "QUFBQUFBQUE=";
const CLIP: &str = "https://media.invalid/secret-clip.mp4";

fn accepted(images: bool) -> &'static str {
    if images { "text and images" } else { "text only" }
}

fn note(kind: &str, images: bool) -> String {
    format!("[{kind} omitted: this server accepts {}]", accepted(images))
}

// ── the server ──────────────────────────────────────────────────────────────

/// The mock engine, taking pictures and recording each prompt.
struct Stand {
    inner: Arc<MockEngine>,
    index: Arc<PictureIndex>,
    prompts: Mutex<Vec<Vec<u32>>>,
}

impl Engine for Stand {
    fn submit(self: Arc<Self>, mut req: GenerateRequest) -> anyhow::Result<RequestHandle> {
        drop(std::mem::take(&mut req.pictures));
        self.prompts.lock().unwrap().push(req.prompt.clone());
        self.inner.clone().submit(req)
    }
    fn cancel(&self, id: RequestId) {
        self.inner.cancel(id);
    }
    fn running(&self) -> usize {
        self.inner.running()
    }
    fn describe(&self) -> String {
        self.inner.describe()
    }
    fn pictures(&self) -> Option<Arc<PictureIndex>> {
        Some(self.index.clone())
    }
}

struct Fixture {
    app: axum::Router,
    stand: Arc<Stand>,
    tok: Tokenizer,
    qwen4: bool,
    images: bool,
    /// What the engine answers, in order; "ok" when none is left.
    replies: Arc<Mutex<VecDeque<Vec<u32>>>>,
}

fn fixture(images: bool) -> Option<Fixture> {
    if images && cfg!(dgx_muse) {
        return None;
    }
    let set = std::env::var_os("DGX_CHECKPOINT").is_some();
    let Some(d) = dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists()) else {
        assert!(!set, "DGX_CHECKPOINT has no tokenizer.json");
        eprintln!("skipped: no checkpoint");
        return None;
    };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let replies: Arc<Mutex<VecDeque<Vec<u32>>>> = Arc::default();
    let (queue, ok) = (replies.clone(), tok.encode("ok"));
    let mode = MockMode::Script(Arc::new(move |_: &[u32]| queue.lock().unwrap().pop_front().unwrap_or_else(|| ok.clone())));
    let inner = dgx_server::mock_engine(&tok, mode, Duration::ZERO).unwrap();
    let stand = Arc::new(Stand { inner, index: Arc::default(), prompts: Mutex::default() });
    let vision = VisionConfig { enabled: images, ..VisionConfig::default() };
    let state = dgx_server::app_state_with_vision(&d, stand.clone(), "m", 262_144, vision).unwrap();
    Some(Fixture { app: dgx_server::api::router(state), stand, tok, qwen4: common::qwen4(&d), images, replies })
}

/// A server with image input off and one with it on; none when there is no checkpoint.
fn both() -> Vec<Fixture> {
    [false, true].into_iter().filter_map(fixture).collect()
}

impl Fixture {
    async fn post(&self, path: &str, body: &Value) -> (StatusCode, Value) {
        let mut req = Request::post(path).header("content-type", "application/json");
        if path.starts_with(MESSAGES) {
            // The headers Claude Code sends.
            req = req.header("x-api-key", "sk-ant-ignored").header("anthropic-version", "2023-06-01").header("anthropic-beta", "claude-code-20250219,interleaved-thinking-2025-05-14");
        }
        let resp = self.app.clone().oneshot(req.body(Body::from(body.to_string())).unwrap()).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let raw = String::from_utf8_lossy(&bytes).into_owned();
        (status, serde_json::from_str(&raw).unwrap_or_else(|_| json!({"raw": raw})))
    }

    /// A 200, and the prompt the engine got for it.
    async fn run(&self, path: &str, body: &Value) -> (Value, Vec<u32>) {
        self.stand.prompts.lock().unwrap().clear();
        let (s, r) = self.post(path, body).await;
        assert_eq!(s, StatusCode::OK, "{path} {body}: {r}");
        let mut prompts = self.stand.prompts.lock().unwrap();
        assert_eq!(prompts.len(), 1, "{path}");
        (r, prompts.remove(0))
    }

    /// The same, the prompt decoded.
    async fn prompt(&self, path: &str, body: &Value) -> String {
        let (_, ids) = self.run(path, body).await;
        self.tok.decode(&ids)
    }

    /// `body` is a 400 with the message for a `kind` part at `at`, of the type the route gives `other`, a request that
    /// is wrong for another reason. Nothing reaches the engine.
    async fn refused(&self, path: &str, body: &Value, at: &str, kind: &str, other: &Value) {
        self.stand.prompts.lock().unwrap().clear();
        let (s, r) = self.post(path, body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{path} {body}: {r}");
        let want = format!("{at}: {kind} is not accepted; this server accepts {}", accepted(self.images));
        assert_eq!(r["error"]["message"], json!(want), "{path} {body}");
        let (s, o) = self.post(path, other).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{path}: {o}");
        assert_eq!(r["error"]["type"], o["error"]["type"], "{path}");
        assert!(self.stand.prompts.lock().unwrap().is_empty(), "{path}");
    }

    /// The block of a tool result holding `content`, as the model's prompt format writes it. Muse's also names the tool,
    /// which is `record` in every request whose block is asked for.
    fn tool_block(&self, content: &str) -> String {
        if cfg!(dgx_muse) {
            return format!("<|start|>tool record<|message|><tool_output name=\"record\">\n{content}\n</tool_output><|eot|>");
        }
        if self.qwen4 { format!("<|im_start|>tool\n{content}\n<|im_end|>") } else { format!("<tool_response>\n{content}\n</tool_response>") }
    }
}

// ── parts and requests ──────────────────────────────────────────────────────

/// A black PNG of 256 x 256, whole: with image input on its pixels are decoded.
fn picture_uri() -> String {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, 256, 256);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&vec![0; 256 * 256 * 3]).unwrap();
    writer.finish().unwrap();
    data_uri("image/png", &out)
}

/// The 64 image tokens of [`picture_uri`], as a prompt holds them.
fn placed() -> String {
    format!("<|vision_start|>{}<|vision_end|>", "<|image_pad|>".repeat(64))
}

fn chat_media() -> Vec<(&'static str, Value)> {
    vec![
        ("video", json!({"type": "video_url", "video_url": {"url": CLIP}})),
        ("audio", json!({"type": "input_audio", "input_audio": {"data": SOUND, "format": "wav"}})),
        ("video", json!({"type": "video", "video": CLIP})),
        ("video", json!({"type": "input_video", "video_url": CLIP})),
        ("video", json!({"video": CLIP})),
        ("audio", json!({"type": "audio_url", "audio_url": {"url": CLIP}})),
        ("audio", json!({"type": "audio"})),
    ]
}

fn messages_media() -> Vec<(&'static str, Value)> {
    vec![
        ("video", json!({"type": "video", "source": {"type": "url", "url": CLIP}})),
        ("audio", json!({"type": "audio", "source": {"type": "base64", "media_type": "audio/wav", "data": SOUND}})),
    ]
}

fn responses_media() -> Vec<(&'static str, Value)> {
    vec![
        ("video", json!({"type": "input_video", "video_url": CLIP})),
        ("audio", json!({"type": "input_audio", "input_audio": {"data": SOUND, "format": "wav"}})),
    ]
}

fn text(t: &str) -> Value {
    json!({"type": "text", "text": t})
}

fn chat(messages: Value) -> Value {
    json!({"model": "m", "max_tokens": 5, "messages": messages})
}

fn input(items: Value) -> Value {
    json!({"model": "m", "max_output_tokens": 16, "input": items})
}

/// A request whose tool result holds `content`, on each route.
fn chat_tool(content: Value) -> Value {
    chat(json!([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "record", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": content}]))
}

fn messages_tool(content: Value) -> Value {
    chat(json!([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "record", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": content}]}]))
}

fn responses_tool(output: Value) -> Value {
    input(json!([
        {"role": "user", "content": "go"},
        {"type": "function_call", "call_id": "c1", "name": "record", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": output}]))
}

// ── a message that holds one is refused ─────────────────────────────────────

#[tokio::test]
async fn chat_refuses_video_and_audio_in_messages() {
    let other = chat(json!([{"role": "user", "content": [{"type": "hologram"}]}]));
    for f in both() {
        for (kind, part) in chat_media() {
            let parts = json!([text("a"), part]);
            for role in ["user", "system", "developer", "assistant"] {
                // As the newest message, and in an earlier turn of a conversation that goes on.
                let new = if role == "user" { json!([{"role": role, "content": parts}]) } else { json!([{"role": role, "content": parts}, {"role": "user", "content": "go"}]) };
                f.refused(CHAT, &chat(new), "messages.0.content.1", kind, &other).await;
                let earlier = json!([{"role": "user", "content": "hi"}, {"role": role, "content": parts}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "go on"}]);
                f.refused(CHAT, &chat(earlier), "messages.1.content.1", kind, &other).await;
            }
            for key in ["reasoning_content", "reasoning"] {
                let mut assistant = json!({"role": "assistant", "content": "x"});
                assistant[key] = json!([part]);
                let body = chat(json!([{"role": "user", "content": "hi"}, assistant, {"role": "user", "content": "go on"}]));
                f.refused(CHAT, &body, &format!("messages.1.{key}.0"), kind, &other).await;
            }
        }
    }
}

#[tokio::test]
async fn messages_refuses_video_and_audio_in_messages() {
    let other = chat(json!([{"role": "user", "content": [{"type": "hologram"}]}]));
    let user = |content: Value| json!({"role": "user", "content": content});
    for f in both() {
        for (kind, part) in messages_media() {
            let parts = json!([text("a"), part]);
            let mut with_system = chat(json!([user(json!("go"))]));
            with_system["system"] = parts.clone();
            for path in [MESSAGES, COUNT] {
                f.refused(path, &with_system, "system.1", kind, &other).await;
                f.refused(path, &chat(json!([user(parts.clone())])), "messages.0.content.1", kind, &other).await;
                for role in ["user", "system", "assistant"] {
                    let earlier = json!([user(json!("hi")), {"role": role, "content": parts}, user(json!("go on"))]);
                    f.refused(path, &chat(earlier), "messages.1.content.1", kind, &other).await;
                }
            }
        }
    }
}

#[tokio::test]
async fn responses_refuses_video_and_audio_in_messages() {
    let other = input(json!([{"role": "user", "content": [{"type": "hologram"}]}]));
    for f in both() {
        for (kind, part) in responses_media() {
            let parts = json!([{"type": "input_text", "text": "a"}, part]);
            f.refused(RESPONSES, &input(json!([{"role": "user", "content": parts}])), "input.0.content.1", kind, &other).await;
            for role in ["user", "system", "developer", "assistant"] {
                let earlier = json!([{"role": "user", "content": "hi"}, {"role": role, "content": parts}, {"role": "user", "content": "go on"}]);
                f.refused(RESPONSES, &input(earlier), "input.1.content.1", kind, &other).await;
            }
        }
    }
}

// ── in a tool result it becomes a note ──────────────────────────────────────

#[tokio::test]
async fn chat_tool_results_note_video_and_audio() {
    for f in both() {
        for (kind, part) in chat_media() {
            let n = note(kind, f.images);
            let alone = f.prompt(CHAT, &chat_tool(json!([part]))).await;
            assert!(alone.contains(&f.tool_block(&n)), "{alone}");
            // Text and a picture keep their places; the chat route writes a placed picture with nothing between parts.
            let p = f.prompt(CHAT, &chat_tool(json!([text("before"), {"type": "image_url", "image_url": {"url": picture_uri()}}, part, text("after")]))).await;
            let want = if f.images { format!("before{}{n}after", placed()) } else { format!("before\n\n{IMAGE_NOTE}\n\n{n}\n\nafter") };
            assert!(p.contains(&f.tool_block(&want)), "images {}: {want:?} not in {p}", f.images);
        }
    }
}

/// The Messages and Responses routes join the parts of a tool result with blank lines.
fn joined(f: &Fixture, n: &str) -> String {
    let picture = if f.images { placed() } else { IMAGE_NOTE.to_string() };
    format!("before\n\n{picture}\n\n{n}\n\nafter")
}

#[tokio::test]
async fn messages_tool_results_note_video_and_audio() {
    for f in both() {
        let source = json!({"type": "base64", "media_type": "image/png", "data": picture_uri().split_once(',').unwrap().1});
        for (kind, part) in messages_media() {
            let n = note(kind, f.images);
            let alone = f.prompt(MESSAGES, &messages_tool(json!([part]))).await;
            assert!(alone.contains(&f.tool_block(&n)), "{alone}");
            let p = f.prompt(MESSAGES, &messages_tool(json!([text("before"), {"type": "image", "source": source}, part, text("after")]))).await;
            assert!(p.contains(&f.tool_block(&joined(&f, &n))), "images {}: {p}", f.images);
        }
    }
}

#[tokio::test]
async fn responses_tool_results_note_video_and_audio() {
    let words = |t: &str| json!({"type": "input_text", "text": t});
    for f in both() {
        for (kind, part) in responses_media() {
            let n = note(kind, f.images);
            let alone = f.prompt(RESPONSES, &responses_tool(json!([part]))).await;
            assert!(alone.contains(&f.tool_block(&n)), "{alone}");
            let p = f.prompt(RESPONSES, &responses_tool(json!([words("before"), {"type": "input_image", "image_url": picture_uri()}, part, words("after")]))).await;
            assert!(p.contains(&f.tool_block(&joined(&f, &n))), "images {}: {p}", f.images);
        }
    }
}

#[tokio::test]
async fn count_tokens_counts_the_notes_as_the_request_does() {
    for f in both() {
        let source = json!({"type": "base64", "media_type": "image/png", "data": picture_uri().split_once(',').unwrap().1});
        let mut content = vec![text("before"), json!({"type": "image", "source": source})];
        content.extend(messages_media().into_iter().map(|(_, part)| part));
        content.push(text("after"));
        let body = messages_tool(json!(content));
        let (r, ids) = f.run(MESSAGES, &body).await;
        let p = f.tok.decode(&ids);
        assert!(p.contains(&note("video", f.images)) && p.contains(&note("audio", f.images)), "{p}");
        let (s, counted) = f.post(COUNT, &body).await;
        assert_eq!(s, StatusCode::OK, "{counted}");
        assert_eq!(counted["input_tokens"], json!(ids.len()), "images {}", f.images);
        assert_eq!(counted["input_tokens"], r["usage"]["input_tokens"], "images {}", f.images);
    }
}

// ── a conversation with such a result goes on ───────────────────────────────

/// The engine's answers: a call of `record`, then words.
fn script(f: &Fixture) {
    let call = "I will record.</think><tool_call>\n<function=record>\n<parameter=seconds>\n2\n</parameter>\n</function>\n</tool_call>";
    let mut words = "Listening.</think>I cannot hear it.";
    let mut call = call;
    if cfg!(dgx_muse) {
        call = concat!(
            " to=self<|message|>I will record.<|eom|><|start|>assistant to=record<|message|>",
            "<atem:function_calls>\n<atem:invoke name=\"record\">\n<atem:parameter name=\"seconds\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
        );
        words = " to=self<|message|>Listening.<|eom|><|start|>assistant to=user<|message|>I cannot hear it.";
    }
    f.replies.lock().unwrap().extend([f.tok.encode(call), f.tok.encode(words)]);
}

/// Claude Code's form of a conversation: it sends the reply's blocks back, the result as a `tool_result` in a user
/// message, and then everything again with the next message.
#[tokio::test]
async fn a_messages_conversation_with_audio_from_a_tool_goes_on() {
    for f in both() {
        script(&f);
        let tools = json!([{"name": "record", "description": "Records sound.", "input_schema": {"type": "object", "properties": {"seconds": {"type": "integer"}}}}]);
        let mut messages = vec![json!({"role": "user", "content": "Record two seconds."})];
        let request = |messages: &[Value]| json!({"model": "claude-opus-4-1", "max_tokens": 200, "tools": tools, "messages": messages});
        let (r, _) = f.run(MESSAGES, &request(&messages)).await;
        assert_eq!(r["stop_reason"], "tool_use", "{r}");
        let id = r["content"].as_array().unwrap().iter().find(|b| b["type"] == "tool_use").unwrap()["id"].clone();
        messages.push(json!({"role": "assistant", "content": r["content"]}));
        messages.push(json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": id, "content": [messages_media()[1].1]}]}));
        let (r, _) = f.run(MESSAGES, &request(&messages)).await;
        messages.push(json!({"role": "assistant", "content": r["content"]}));
        messages.push(json!({"role": "user", "content": "Then describe it."}));
        let p = f.prompt(MESSAGES, &request(&messages)).await;
        assert!(p.contains(&f.tool_block(&note("audio", f.images))) && p.contains("Then describe it."), "{p}");
    }
}

/// Codex's form: it sends the output items back as it got them, the result as a `function_call_output` item, and then
/// everything again with the next message.
#[tokio::test]
async fn a_responses_conversation_with_audio_from_a_tool_goes_on() {
    for f in both() {
        script(&f);
        let tools = json!([{"type": "function", "name": "record", "description": "Records sound.", "parameters": {"type": "object", "properties": {"seconds": {"type": "integer"}}}}]);
        let mut items = vec![json!({"role": "user", "content": "Record two seconds."})];
        let request = |items: &[Value]| json!({"model": "gpt-5-codex", "instructions": "You are terse.", "tools": tools, "input": items});
        let (r, _) = f.run(RESPONSES, &request(&items)).await;
        let output = r["output"].as_array().unwrap().clone();
        let call = output.iter().find(|i| i["type"] == "function_call").unwrap_or_else(|| panic!("no call: {r}")).clone();
        items.extend(output);
        items.push(json!({"type": "function_call_output", "call_id": call["call_id"], "output": [responses_media()[1].1]}));
        let (r, _) = f.run(RESPONSES, &request(&items)).await;
        items.extend(r["output"].as_array().unwrap().clone());
        items.push(json!({"role": "user", "content": "Then describe it."}));
        let p = f.prompt(RESPONSES, &request(&items)).await;
        assert!(p.contains(&f.tool_block(&note("audio", f.images))) && p.contains("Then describe it."), "{p}");
    }
}

// ── the server's log ────────────────────────────────────────────────────────

const LOG_TEST: &str = "each_request_logs_one_line_for_each_kind_it_left_out";
const LOG_CHILD: &str = "DGX_TEST_AUDIO_VIDEO_LOG";

/// The requests whose log the test below reads, one after another.
async fn logged_requests() {
    let (Some(off), on) = (fixture(false), fixture(true)) else { return };
    assert!(on.is_some() || cfg!(dgx_muse), "no server with image input on");
    let video = json!({"type": "video_url", "video_url": {"url": CLIP}});
    let audio = json!({"type": "input_audio", "input_audio": {"data": SOUND, "format": "wav"}});
    let file = json!({"type": "image_url", "image_url": {"url": picture_uri()}});
    off.run(CHAT, &chat_tool(json!([video, audio, video, file]))).await;
    let [(_, clip), (_, sound)] = <[_; 2]>::try_from(messages_media()).unwrap();
    let mut two_results = messages_tool(json!([sound, sound]));
    two_results["messages"][2]["content"].as_array_mut().unwrap().push(json!({"type": "tool_result", "tool_use_id": "t2", "content": [sound]}));
    off.run(MESSAGES, &two_results).await;
    assert_eq!(off.post(COUNT, &two_results).await.0, StatusCode::OK);
    let [(_, v), (_, a)] = <[_; 2]>::try_from(responses_media()).unwrap();
    off.run(RESPONSES, &responses_tool(json!([a, v, a]))).await;
    // A refused request leaves no line, and with image input on a picture is not left out.
    assert_eq!(off.post(MESSAGES, &chat(json!([{"role": "user", "content": [clip]}]))).await.0, StatusCode::BAD_REQUEST);
    if let Some(on) = on {
        on.run(CHAT, &chat_tool(json!([file, audio]))).await;
    }
}

#[test]
fn each_request_logs_one_line_for_each_kind_it_left_out() {
    if std::env::var_os(LOG_CHILD).is_some() {
        tokio::runtime::Runtime::new().unwrap().block_on(logged_requests());
        return;
    }
    // The log is this process's standard error: the requests run in a copy of the test program, which is read.
    let exe = std::env::current_exe().unwrap();
    let o = std::process::Command::new(exe).args(["--exact", LOG_TEST, "--nocapture"]).env(LOG_CHILD, "1").output().unwrap();
    let log = String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success(), "{log}");
    if log.contains("skipped: no checkpoint") {
        eprintln!("skipped: no checkpoint");
        return;
    }
    let lines: Vec<&str> = log.lines().filter(|l| l.contains("of tool results")).collect();
    let mut want: Vec<String> = [("audio", 1), ("image", 1), ("video", 2), ("audio", 3), ("audio", 3), ("audio", 2), ("video", 1), ("audio", 1)]
        .map(|(kind, n)| format!("dgx-server: warning: left out of the prompt, {kind} parts of tool results: {n}"))
        .into();
    if cfg!(dgx_muse) {
        // The last line is of the request to the server with image input on, which Muse does not have.
        want.pop();
    }
    assert_eq!(lines, want, "{log}");
    for held in [SOUND, "secret-clip", "https://", "data:", "base64"] {
        assert!(!log.contains(held), "{held:?} in the log: {log}");
    }
}
