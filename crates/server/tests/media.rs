//! In-process tests of non-text content on the OpenAI routes, with a
//! scripted mock engine, CPU only. The checkpoint's vision tower is never run,
//! so image, audio, video and file parts must become the same omitted notes
//! the Anthropic route writes, and no media placeholder token
//! (`<|image_pad|>` and the rest of `MEDIA_TOKENS`) may reach the engine.
//! Like tests/anthropic.rs they need the checkpoint's tokenizer.json,
//! chat_template.jinja and generation_config.json (found as
//! dgx_model::default_checkpoint_dir does, or `$DGX_CHECKPOINT`); without
//! them each test returns early with a note.

mod common;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::mock::MockMode;
use dgx_server::tokenizer::{MEDIA_TOKENS, Tokenizer};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

const IMAGE_NOTE: &str = "[image omitted: this server's model reads text only]";

/// The message of `role` holding `content`, as the model's prompt format writes it.
fn block(role: &str, content: &str) -> String {
    if cfg!(dgx_muse) { format!("<|start|>{role}<|message|>{content}<|eot|>") } else { format!("<|im_start|>{role}\n{content}<|im_end|>") }
}

fn ckpt() -> Option<PathBuf> {
    let d = dgx_model::default_checkpoint_dir()?;
    d.join("tokenizer.json").exists().then_some(d)
}

struct Fixture {
    app: axum::Router,
    tok: Tokenizer,
    /// The prompt of the last request the mock received.
    prompt: Arc<Mutex<Vec<u32>>>,
}

impl Fixture {
    fn last_prompt(&self) -> String {
        self.tok.decode(&self.prompt.lock().unwrap())
    }

    /// Panics if the last prompt holds a media placeholder token.
    fn assert_no_media(&self) {
        let p = self.prompt.lock().unwrap();
        assert!(!p.is_empty(), "the mock saw no prompt");
        let bad: Vec<u32> = p.iter().copied().filter(|i| self.tok.is_media(*i)).collect();
        assert!(bad.is_empty(), "media placeholder ids reached the engine: {bad:?}");
    }
}

/// A server whose mock answers "ok" to every request and records its prompt.
fn fixture() -> Option<Fixture> {
    let d = ckpt()?;
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let ids = tok.encode("ok");
    let prompt = Arc::new(Mutex::new(Vec::new()));
    let p2 = prompt.clone();
    let mode = MockMode::Script(Arc::new(move |p: &[u32]| {
        *p2.lock().unwrap() = p.to_vec();
        ids.clone()
    }));
    let engine = dgx_server::mock_engine(&tok, mode, Duration::ZERO).unwrap();
    let state = dgx_server::app_state(&d, engine, "qwen3.8-flash-next", 262_144).unwrap();
    Some(Fixture { app: dgx_server::api::router(state), tok, prompt })
}

async fn send(app: &axum::Router, req: Request<Body>) -> (StatusCode, Value) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let raw = String::from_utf8_lossy(&bytes).into_owned();
    (status, serde_json::from_str(&raw).unwrap_or_else(|_| json!({"raw": raw})))
}

async fn post(app: &axum::Router, path: &str, body: Value) -> (StatusCode, Value) {
    let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    send(app, req).await
}

async fn chat(f: &Fixture, messages: Value) -> (StatusCode, Value) {
    post(&f.app, "/v1/chat/completions", json!({"model": "m", "max_tokens": 5, "messages": messages})).await
}

/// The checkpoint is Qwen4's ([`common::qwen4`]).
fn qwen4() -> bool {
    common::qwen4(&ckpt().expect("a fixture was made"))
}

fn image_url() -> Value {
    json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}})
}

#[tokio::test]
async fn an_image_url_part_becomes_the_note() {
    let Some(f) = fixture() else { return };
    let (s, r) = chat(&f, json!([{"role": "user", "content": [image_url()]}])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    assert!(p.contains(&block("user", IMAGE_NOTE)), "{p}");
    assert!(!p.contains("<|vision_start|>") && !p.contains("<|image_pad|>"), "{p}");
    if cfg!(dgx_muse) {
        assert!(MEDIA_TOKENS.iter().all(|t| !p.contains(t)), "{p}");
    }
    f.assert_no_media();
}

#[tokio::test]
async fn text_and_image_join_as_on_the_anthropic_route() {
    let Some(f) = fixture() else { return };
    let (s, r) = chat(&f, json!([{"role": "user", "content": [
        {"type": "text", "text": "What is this?"}, image_url(), {"type": "text", "text": "Be brief."}]}])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    assert!(p.contains(&block("user", &format!("What is this?\n\n{IMAGE_NOTE}\n\nBe brief."))), "{p}");
    f.assert_no_media();
}

#[tokio::test]
async fn an_image_in_a_tool_message_becomes_the_note() {
    let Some(f) = fixture() else { return };
    let (s, r) = chat(&f, json!([
        {"role": "user", "content": "Take a screenshot."},
        {"role": "assistant", "content": null, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "saved"}, image_url()]}])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    let result = if cfg!(dgx_muse) {
        format!("<|start|>tool screenshot<|message|><tool_output name=\"screenshot\">\nsaved\n\n{IMAGE_NOTE}\n</tool_output><|eot|>")
    } else if qwen4() {
        format!("<|im_start|>tool\nsaved\n\n{IMAGE_NOTE}\n<|im_end|>")
    } else {
        format!("<tool_response>\nsaved\n\n{IMAGE_NOTE}\n</tool_response>")
    };
    assert!(p.contains(&result), "{p}");
    f.assert_no_media();
}

#[tokio::test]
async fn audio_and_video_are_refused_and_files_and_system_images_stay() {
    let Some(f) = fixture() else { return };
    for (part, kind) in [
        (json!({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}), "audio"),
        (json!({"type": "video_url", "video_url": {"url": "https://x/y.mp4"}}), "video"),
    ] {
        let (s, r) = chat(&f, json!([{"role": "user", "content": [part]}])).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{part}: {r}");
        assert_eq!(r["error"]["message"], format!("messages.0.content.0: {kind} is not accepted; this server accepts text only"), "{r}");
    }
    let system = json!({"role": "system", "content": [{"type": "text", "text": "Be terse."}, {"type": "image_url", "image_url": {"url": "https://x/y.png"}}]});
    let file = json!({"type": "file", "file": {"file_data": "AAAA", "filename": "a.pdf"}});
    let picture = json!({"image_url": {"url": "https://x/z.png"}});
    let (s, r) = chat(&f, json!([system, {"role": "user", "content": [file, picture]}])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    // Muse's one system message holds the caller's text between the server's date and the effort's strength.
    let instructions = if cfg!(dgx_muse) {
        format!(".\n\nBe terse.\n\n{IMAGE_NOTE}\n\nReasoning strength: ")
    } else {
        format!("<|im_start|>system\nBe terse.\n\n{IMAGE_NOTE}<|im_end|>")
    };
    assert!(p.contains(&instructions), "{p}");
    let notes = ["file", "image"].map(|k| format!("[{k} omitted: this server's model reads text only]")).join("\n\n");
    assert!(p.contains(&block("user", &notes)), "{p}");
    f.assert_no_media();
}

#[tokio::test]
async fn text_only_part_lists_render_as_before() {
    let Some(f) = fixture() else { return };
    // The template concatenates text parts; an extra `image` key on a text
    // part no longer makes the template treat it as an image.
    let second = json!({"text": "world", "image": "ignored"});
    let (s, r) = chat(&f, json!([{"role": "user", "content": [{"type": "text", "text": "Hello, "}, second]}])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    assert!(p.contains(&block("user", "Hello, world")), "{p}");
    f.assert_no_media();
}

#[tokio::test]
async fn an_unknown_part_type_is_a_400() {
    let Some(f) = fixture() else { return };
    let (s, r) = chat(&f, json!([{"role": "user", "content": [{"type": "hologram", "data": "x"}]}])).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    // Qwen4 writes the name in double quotation marks.
    let name = if qwen4() { "\"hologram\"" } else { "'hologram'" };
    assert!(r["error"]["message"].as_str().unwrap_or_default().contains(&format!("messages.0.content.0: unsupported content part type {name}")), "{r}");
}

#[tokio::test]
async fn placeholder_tokens_in_text_stay_text() {
    let Some(f) = fixture() else { return };
    let spelled = MEDIA_TOKENS.join(" ");
    let (s, r) = chat(&f, json!([{"role": "user", "content": format!("Explain {spelled}")}])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    f.assert_no_media();
    // The spelling survives as plain text. Muse's prompt breaks every "<|" of a message, so that no text of a caller
    // reads as structure.
    let kept = if cfg!(dgx_muse) { format!("Explain {}<|eot|>", spelled.replace("<|", "< |")) } else { format!("Explain {spelled}<|im_end|>") };
    assert!(f.last_prompt().contains(&kept), "{}", f.last_prompt());

    // /v1/completions, as a string and as token ids.
    let (pad_name, start_name) = if cfg!(dgx_muse) { ("<|image|>", "<|image_start|>") } else { ("<|image_pad|>", "<|vision_start|>") };
    let (s, r) = post(&f.app, "/v1/completions", json!({"model": "m", "max_tokens": 5, "prompt": format!("a {pad_name} b")})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    f.assert_no_media();
    let pad = f.tok.token_to_id(pad_name).expect("the checkpoint has the image token");
    let hello = f.tok.encode("hello");
    let ids: Vec<u32> = hello.iter().copied().chain([pad]).chain(hello.iter().copied()).collect();
    let (s, r) = post(&f.app, "/v1/completions", json!({"model": "m", "max_tokens": 5, "prompt": ids})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    f.assert_no_media();
    assert_eq!(f.last_prompt(), format!("hello{pad_name}hello"));

    // /tokenize reports the same ids the engine would get.
    let (s, r) = post(&f.app, "/tokenize", json!({"prompt": start_name})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let toks: Vec<u32> = r["tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    assert!(toks.len() > 1 && toks.iter().all(|i| !f.tok.is_media(*i)), "{r}");
}

#[tokio::test]
async fn models_reports_no_vision() {
    let Some(f) = fixture() else { return };
    let (s, r) = send(&f.app, Request::get("/v1/models").body(Body::empty()).unwrap()).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(r["data"][0]["vision"], json!(false), "{r}");
}
