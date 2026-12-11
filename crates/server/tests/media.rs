//! In-process tests of non-text content on the OpenAI routes, with a
//! scripted mock engine, CPU only. The checkpoint's vision tower is never run,
//! so image, audio, video and file parts must become the same omitted notes
//! the Anthropic route writes, and no media placeholder token
//! (`<|image_pad|>` and the rest of `MEDIA_TOKENS`) may reach the engine.
//! Like tests/anthropic.rs they need the checkpoint's tokenizer.json,
//! chat_template.jinja and generation_config.json (found as
//! dgx_model::default_checkpoint_dir does, or `$DGX_CHECKPOINT`); without
//! them each test returns early with a note.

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

fn image_url() -> Value {
    json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}})
}

#[tokio::test]
async fn an_image_url_part_becomes_the_note() {
    let Some(f) = fixture() else { return };
    let (s, r) = chat(&f, json!([{"role": "user", "content": [image_url()]}])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    assert!(p.contains(&format!("<|im_start|>user\n{IMAGE_NOTE}<|im_end|>")), "{p}");
    assert!(!p.contains("<|vision_start|>") && !p.contains("<|image_pad|>"), "{p}");
    f.assert_no_media();
}

#[tokio::test]
async fn text_and_image_join_as_on_the_anthropic_route() {
    let Some(f) = fixture() else { return };
    let (s, r) = chat(&f, json!([{"role": "user", "content": [
        {"type": "text", "text": "What is this?"}, image_url(), {"type": "text", "text": "Be brief."}]}])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    assert!(p.contains(&format!("<|im_start|>user\nWhat is this?\n\n{IMAGE_NOTE}\n\nBe brief.<|im_end|>")), "{p}");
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
    assert!(p.contains(&format!("<tool_response>\nsaved\n\n{IMAGE_NOTE}\n</tool_response>")), "{p}");
    f.assert_no_media();
}

#[tokio::test]
async fn audio_video_file_and_system_images_become_notes() {
    let Some(f) = fixture() else { return };
    let (s, r) = chat(&f, json!([
        {"role": "system", "content": [{"type": "text", "text": "Be terse."}, {"type": "image_url", "image_url": {"url": "https://x/y.png"}}]},
        {"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
            {"type": "video_url", "video_url": {"url": "https://x/y.mp4"}},
            {"type": "file", "file": {"file_data": "AAAA", "filename": "a.pdf"}},
            {"image_url": {"url": "https://x/z.png"}}]}])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    assert!(p.contains(&format!("<|im_start|>system\nBe terse.\n\n{IMAGE_NOTE}<|im_end|>")), "{p}");
    let notes = ["audio", "video", "file", "image"].map(|k| format!("[{k} omitted: this server's model reads text only]")).join("\n\n");
    assert!(p.contains(&format!("<|im_start|>user\n{notes}<|im_end|>")), "{p}");
    f.assert_no_media();
}

#[tokio::test]
async fn text_only_part_lists_render_as_before() {
    let Some(f) = fixture() else { return };
    // The template concatenates text parts; an extra `image` key on a text
    // part no longer makes the template treat it as an image.
    let (s, r) = chat(&f, json!([{"role": "user", "content": [
        {"type": "text", "text": "Hello, "}, {"text": "world", "image": "ignored"}]}])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    assert!(p.contains("<|im_start|>user\nHello, world<|im_end|>"), "{p}");
    f.assert_no_media();
}

#[tokio::test]
async fn an_unknown_part_type_is_a_400() {
    let Some(f) = fixture() else { return };
    let (s, r) = chat(&f, json!([{"role": "user", "content": [{"type": "hologram", "data": "x"}]}])).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(r["error"]["message"].as_str().unwrap_or_default().contains("messages.0.content.0: unsupported content part type 'hologram'"), "{r}");
}

#[tokio::test]
async fn placeholder_tokens_in_text_stay_text() {
    let Some(f) = fixture() else { return };
    let spelled = MEDIA_TOKENS.join(" ");
    let (s, r) = chat(&f, json!([{"role": "user", "content": format!("Explain {spelled}")}])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    f.assert_no_media();
    // The spelling survives as plain text.
    assert!(f.last_prompt().contains(&format!("Explain {spelled}<|im_end|>")), "{}", f.last_prompt());

    // /v1/completions, as a string and as token ids.
    let (s, r) = post(&f.app, "/v1/completions", json!({"model": "m", "max_tokens": 5, "prompt": "a <|image_pad|> b"})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    f.assert_no_media();
    let pad = f.tok.token_to_id("<|image_pad|>").expect("the checkpoint has <|image_pad|>");
    let hello = f.tok.encode("hello");
    let ids: Vec<u32> = hello.iter().copied().chain([pad]).chain(hello.iter().copied()).collect();
    let (s, r) = post(&f.app, "/v1/completions", json!({"model": "m", "max_tokens": 5, "prompt": ids})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    f.assert_no_media();
    assert_eq!(f.last_prompt(), "hello<|image_pad|>hello");

    // /tokenize reports the same ids the engine would get.
    let (s, r) = post(&f.app, "/tokenize", json!({"prompt": "<|vision_start|>"})).await;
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
