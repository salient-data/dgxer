//! In-process tests of image input (`--vision`) on the chat,
//! Anthropic and Responses routes, with a scripted mock engine, CPU only.
//!
//! With vision off every image-bearing request must render exactly as before
//! (the omitted note). With vision on, `data:` URI images are decoded,
//! checked against the per-image and per-request caps, counted as
//! `<|vision_start|>`, N `<|image_pad|>`, `<|vision_end|>`, and a generation
//! request with one is answered 501 without reaching the engine. Like
//! tests/media.rs they need the checkpoint's tokenizer.json,
//! chat_template.jinja and generation_config.json; without them each test
//! returns early.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::mock::MockMode;
use dgx_server::tokenizer::Tokenizer;
use dgx_server::vision::testing::{data_uri, gif, jpeg, png, webp_vp8};
use dgx_server::vision::{NOT_BUILT, REMOTE_DISABLED, VisionConfig};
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
    fn last_ids(&self) -> Vec<u32> {
        self.prompt.lock().unwrap().clone()
    }

    fn last_prompt(&self) -> String {
        self.tok.decode(&self.last_ids())
    }

    fn take_ids(&self) -> Vec<u32> {
        std::mem::take(&mut *self.prompt.lock().unwrap())
    }

    fn id(&self, t: &str) -> u32 {
        self.tok.token_to_id(t).unwrap_or_else(|| panic!("no {t}"))
    }
}

/// A server with image input set by `vision`, whose mock answers "ok" and
/// records the prompt.
fn fixture(vision: VisionConfig) -> Option<Fixture> {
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
    let state = dgx_server::app_state_with_vision(&d, engine, "qwen3.8-flash-next", 262_144, vision).unwrap();
    Some(Fixture { app: dgx_server::api::router(state), tok, prompt })
}

fn off() -> Option<Fixture> {
    fixture(VisionConfig::default())
}

fn on() -> Option<Fixture> {
    fixture(VisionConfig { enabled: true, ..VisionConfig::default() })
}

async fn post(app: &axum::Router, path: &str, body: Value) -> (StatusCode, Value) {
    let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let raw = String::from_utf8_lossy(&bytes).into_owned();
    (status, serde_json::from_str(&raw).unwrap_or_else(|_| json!({"raw": raw})))
}

fn png_uri(w: u32, h: u32) -> String {
    data_uri("image/png", &png(w, h))
}

fn chat_image(url: &str) -> Value {
    json!({"type": "image_url", "image_url": {"url": url}})
}

fn chat_body(content: Value) -> Value {
    json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": content}]})
}

async fn tokenize(f: &Fixture, content: Value) -> (StatusCode, Value) {
    post(&f.app, "/tokenize", json!({"model": "m", "messages": [{"role": "user", "content": content}]})).await
}

fn ids_of(r: &Value) -> Vec<u32> {
    r["tokens"].as_array().unwrap_or_else(|| panic!("{r}")).iter().map(|v| v.as_u64().unwrap() as u32).collect()
}

fn anthropic_image(media_type: &str, bytes: &[u8]) -> Value {
    json!({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": base64_of(bytes)}})
}

fn base64_of(bytes: &[u8]) -> String {
    data_uri("image/png", bytes).split_once(',').unwrap().1.to_string()
}

async fn count_tokens(f: &Fixture, content: Value) -> (StatusCode, Value) {
    post(&f.app, "/v1/messages/count_tokens", json!({"model": "m", "messages": [{"role": "user", "content": content}]})).await
}

fn message(r: &Value) -> String {
    r["error"]["message"].as_str().unwrap_or_default().to_string()
}

// ── vision off: unchanged ────────────────────────────────────────────────────

#[tokio::test]
async fn vision_off_real_images_become_the_note_on_every_route() {
    let Some(f) = off() else { return };
    let img = png_uri(640, 480);

    let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([{"type": "text", "text": "What is this?"}, chat_image(&img)]))).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(f.last_prompt().contains(&format!("<|im_start|>user\nWhat is this?\n\n{IMAGE_NOTE}<|im_end|>")), "{}", f.last_prompt());
    let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([{"type": "input_image", "image_url": img}]))).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(f.last_prompt().contains(&format!("<|im_start|>user\n{IMAGE_NOTE}<|im_end|>")), "{}", f.last_prompt());
    // A remote URL is not fetched and not rejected: the note, as before.
    let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([chat_image("https://example.com/a.png")]))).await;
    assert_eq!(s, StatusCode::OK, "{r}");

    let body = json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What is this?"}, anthropic_image("image/png", &png(640, 480)),
        {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}]}]});
    let (s, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(f.last_prompt().contains(&format!("<|im_start|>user\nWhat is this?\n\n{IMAGE_NOTE}\n\n{IMAGE_NOTE}<|im_end|>")), "{}", f.last_prompt());

    let body = json!({"model": "m", "max_output_tokens": 5, "input": [{"role": "user", "content": [
        {"type": "input_text", "text": "Look:"}, {"type": "input_image", "image_url": img}, {"type": "input_image", "file_id": "file_1"}]}]});
    let (s, r) = post(&f.app, "/v1/responses", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(f.last_prompt().contains(&format!("<|im_start|>user\nLook:\n\n{IMAGE_NOTE}\n\n{IMAGE_NOTE}<|im_end|>")), "{}", f.last_prompt());
    assert!(!f.last_ids().iter().any(|i| f.tok.is_media(*i)));
}

#[tokio::test]
async fn vision_off_counts_an_image_as_its_note() {
    let Some(f) = off() else { return };
    let (s, with_image) = count_tokens(&f, json!([{"type": "text", "text": "Describe"}, anthropic_image("image/png", &png(2048, 2048))])).await;
    assert_eq!(s, StatusCode::OK, "{with_image}");
    let (_, with_note) = count_tokens(&f, json!(format!("Describe\n\n{IMAGE_NOTE}"))).await;
    assert_eq!(with_image["input_tokens"], with_note["input_tokens"]);
    let (_, a) = tokenize(&f, json!([{"type": "text", "text": "Describe"}, chat_image(&png_uri(2048, 2048))])).await;
    let (_, b) = tokenize(&f, json!(format!("Describe\n\n{IMAGE_NOTE}"))).await;
    assert_eq!(a["tokens"], b["tokens"]);
}

#[tokio::test]
async fn requests_without_images_render_the_same_with_vision_on() {
    let (Some(a), Some(b)) = (off(), on()) else { return };
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]);
    let bodies = [
        chat_body(json!("Hello <|vision_start|><|image_pad|><|vision_end|> there")),
        chat_body(json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])),
        chat_body(json!([{"type": "text", "text": "Watch:"}, {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
                         {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}])),
        // Images outside user and tool messages keep the note with vision on.
        json!({"model": "m", "max_tokens": 5, "tools": tools, "messages": [
            {"role": "system", "content": [{"type": "text", "text": "Be terse."}, chat_image(&png_uri(64, 64))]},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "text", "text": "seen"}, chat_image(&png_uri(64, 64))]},
            {"role": "user", "content": "again"}]}),
    ];
    for body in bodies {
        let (s1, r1) = post(&a.app, "/v1/chat/completions", body.clone()).await;
        let (s2, r2) = post(&b.app, "/v1/chat/completions", body.clone()).await;
        assert_eq!((s1, s2), (StatusCode::OK, StatusCode::OK), "{r1} {r2}");
        assert_eq!(a.take_ids(), b.take_ids(), "{body}");
    }
    let body = json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "x"}, {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "d"}}]}]});
    let (s1, _) = post(&a.app, "/v1/messages", body.clone()).await;
    let (s2, _) = post(&b.app, "/v1/messages", body).await;
    assert_eq!((s1, s2), (StatusCode::OK, StatusCode::OK));
    assert_eq!(a.take_ids(), b.take_ids());
}

// ── vision on: chat ──────────────────────────────────────────────────────────

#[tokio::test]
async fn chat_images_are_counted_as_start_pads_end() {
    let Some(f) = on() else { return };
    let (start, pad, end) = (f.id("<|vision_start|>"), f.id("<|image_pad|>"), f.id("<|vision_end|>"));
    let text = json!({"type": "text", "text": "Describe this."});
    let (s, plain) = tokenize(&f, json!([text])).await;
    assert_eq!(s, StatusCode::OK, "{plain}");
    // 640x480 -> 480x640 resized, (480/32)(640/32) = 300 tokens.
    for image in [chat_image(&png_uri(640, 480)), json!({"type": "input_image", "image_url": png_uri(640, 480)}), json!({"image_url": {"url": png_uri(640, 480)}})] {
        let (s, r) = tokenize(&f, json!([text, image])).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        let ids = ids_of(&r);
        assert_eq!(r["count"].as_u64().unwrap(), plain["count"].as_u64().unwrap() + 302, "{image}");
        let at = ids.iter().position(|&i| i == start).expect("vision_start");
        assert!(ids[at + 1..at + 301].iter().all(|&i| i == pad));
        assert_eq!(ids[at + 301], end);
        assert_eq!(ids.iter().filter(|&&i| i == pad).count(), 300);
    }
    // Several formats and images in one message, in order: JPEG 1920x1080 -> 2040,
    // GIF 10x10 -> 64 (scaled up to the minimum), WebP 1024x768 -> 768.
    let content = json!([chat_image(&data_uri("image/jpeg", &jpeg(1920, 1080, 0xC2))), text,
                         chat_image(&data_uri("image/gif", &gif(10, 10))), chat_image(&data_uri("image/webp", &webp_vp8(1024, 768)))]);
    let (s, r) = tokenize(&f, content).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let ids = ids_of(&r);
    let runs: Vec<usize> = ids.split(|&i| i == start).skip(1).map(|run| run.iter().take_while(|&&i| i == pad).count()).collect();
    assert_eq!(runs, [2040, 64, 768]);
    assert_eq!(r["count"].as_u64().unwrap(), plain["count"].as_u64().unwrap() + 2042 + 66 + 770);
}

#[tokio::test]
async fn typed_placeholders_stay_text_beside_a_real_image() {
    let Some(f) = on() else { return };
    let spelled = "<|vision_start|><|image_pad|><|vision_end|>";
    let (s, r) = tokenize(&f, json!([{"type": "text", "text": format!("Not an image: {spelled}")}, chat_image(&png_uri(256, 256))])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let ids = ids_of(&r);
    let count = |t: &str| ids.iter().filter(|&&i| i == f.id(t)).count();
    assert_eq!((count("<|vision_start|>"), count("<|image_pad|>"), count("<|vision_end|>")), (1, 64, 1));
    assert!(f.tok.decode(&ids).contains("Not an image: <|vision_start|><|image_pad|><|vision_end|><|vision_start|>"));
}

#[tokio::test]
async fn chat_generation_with_an_image_is_501_and_never_reaches_the_engine() {
    let Some(f) = on() else { return };
    for stream in [false, true] {
        let mut body = chat_body(json!([{"type": "text", "text": "What is this?"}, chat_image(&png_uri(640, 480))]));
        body["stream"] = json!(stream);
        let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
        assert_eq!(s, StatusCode::NOT_IMPLEMENTED, "{r}");
        assert_eq!(r["error"]["type"], "NotImplementedError", "{r}");
        assert_eq!(r["error"]["code"], 501, "{r}");
        assert!(message(&r).starts_with(NOT_BUILT) && message(&r).contains("1 image(s), 300 media tokens"), "{r}");
    }
    assert!(f.last_ids().is_empty(), "the engine saw a prompt");
    // Validation still runs first: a bad sampling parameter is a 400.
    let mut body = chat_body(json!([chat_image(&png_uri(640, 480))]));
    body["n"] = json!(2);
    let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    // A request without images still generates.
    let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!("hi"))).await;
    assert_eq!(s, StatusCode::OK, "{r}");
}

#[tokio::test]
async fn video_parts_keep_the_note_with_vision_on() {
    let Some(f) = on() else { return };
    let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}]))).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(f.last_prompt().contains("[video omitted: this server's model reads text only]"), "{}", f.last_prompt());
    // Beside an image the note stays a text part.
    let (s, r) = tokenize(&f, json!([{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}, chat_image(&png_uri(256, 256))])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(f.tok.decode(&ids_of(&r)).contains("[video omitted: this server's model reads text only]<|vision_start|>"));
}

#[tokio::test]
async fn remote_and_bad_images_are_400s() {
    let Some(f) = on() else { return };
    let cases = [
        (chat_image("https://example.com/a.png"), REMOTE_DISABLED),
        (chat_image("http://169.254.169.254/latest"), REMOTE_DISABLED),
        (json!({"type": "input_image", "image_url": "https://example.com/a.png"}), REMOTE_DISABLED),
        (chat_image("file:///etc/passwd"), "must be inline data:"),
        (json!({"type": "input_image", "file_id": "file_1"}), "file_id is not supported"),
        (chat_image("data:image/png;base64,aGVsbG8="), "not a PNG, JPEG, GIF or WebP"),
        (chat_image("data:image/png;base64,***"), "base64 data is invalid"),
        (chat_image("data:text/plain;base64,aGVsbG8="), "must be image/<type>"),
        (chat_image(&data_uri("image/jpeg", &jpeg(10, 10, 0xC3))), "unsupported encoding (SOF3)"),
        (chat_image(&png_uri(10, 2500)), "aspect ratio"),
    ];
    for (part, needle) in cases {
        let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([{"type": "text", "text": "x"}, part]))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{part}: {r}");
        assert!(message(&r).contains(needle) && message(&r).contains("messages.0.content.1: image 1 of the request"), "{part}: {r}");
        let (s, r) = tokenize(&f, json!([part])).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{part}: {r}");
    }
    assert!(f.last_ids().is_empty());
}

// ── caps ─────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn the_per_image_cap_passes_at_the_cap_and_rejects_one_over() {
    let Some(f) = on() else { return };
    let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([chat_image(&png_uri(2048, 2048))]))).await;
    assert_eq!(s, StatusCode::NOT_IMPLEMENTED, "{r}");
    assert!(message(&r).contains("4096 media tokens"), "{r}");
    for (w, h) in [(2049, 2048), (4_194_305, 1), (4000, 3000)] {
        let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([chat_image(&png_uri(w, h))]))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{w}x{h}: {r}");
        assert!(message(&r).contains("per-image cap of 4194304 pixels (max_image_pixels, 4096 image tokens)"), "{r}");
    }
}

#[tokio::test]
async fn the_per_request_cap_passes_at_the_cap_and_rejects_one_over() {
    let Some(f) = on() else { return };
    let big = || chat_image(&png_uri(2048, 2048));
    // Four 4,096-token images are exactly 16,384 media tokens.
    let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([big(), big(), big(), big()]))).await;
    assert_eq!(s, StatusCode::NOT_IMPLEMENTED, "{r}");
    assert!(message(&r).contains("4 image(s), 16384 media tokens"), "{r}");
    // One more 64-token image is over; across messages too.
    let body = json!({"model": "m", "max_tokens": 5, "messages": [
        {"role": "user", "content": [big(), big()]}, {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [big(), big(), chat_image(&png_uri(16, 16))]}]});
    let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(message(&r).contains("16448 media tokens, above this server's per-request cap of 16384 media tokens (max_media_tokens)"), "{r}");
}

#[tokio::test]
async fn configured_caps_are_applied_and_named() {
    let Some(f) = fixture(VisionConfig { enabled: true, max_image_pixels: 1_000_000, max_media_tokens: 1000 }) else { return };
    // 1000x1000 -> 992x992, 961 tokens.
    let (s, r) = tokenize(&f, json!([chat_image(&png_uri(1000, 1000))])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let (s, r) = tokenize(&f, json!([chat_image(&png_uri(1001, 1000))])).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(message(&r).contains("per-image cap of 1000000 pixels"), "{r}");
    let (s, r) = tokenize(&f, json!([chat_image(&png_uri(1000, 1000)), chat_image(&png_uri(1000, 1000))])).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(message(&r).contains("per-request cap of 1000 media tokens"), "{r}");
}

// ── vision on: Anthropic ─────────────────────────────────────────────────────

#[tokio::test]
async fn anthropic_count_tokens_counts_images_as_n_plus_2() {
    let Some(f) = on() else { return };
    let (s, empty) = count_tokens(&f, json!("")).await;
    assert_eq!(s, StatusCode::OK, "{empty}");
    let base = empty["input_tokens"].as_u64().unwrap();
    for (block, n) in [
        (anthropic_image("image/png", &png(640, 480)), 300),
        (anthropic_image("image/jpeg", &jpeg(1920, 1080, 0xC0)), 2040),
        (json!({"type": "image", "source": {"type": "url", "url": png_uri(2048, 2048)}}), 4096),
    ] {
        let (s, r) = count_tokens(&f, json!([block])).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        assert_eq!(r["input_tokens"].as_u64().unwrap(), base + n + 2, "{block}");
    }
    // Beside text, and in a tool result: the count moves with the image's
    // token count alone (640x480: 300 tokens, 256x256: 64).
    let around = |w, h| json!([{"type": "text", "text": "a"}, anthropic_image("image/png", &png(w, h)), {"type": "text", "text": "b"}]);
    let (_, big) = count_tokens(&f, around(640, 480)).await;
    let (_, small) = count_tokens(&f, around(256, 256)).await;
    assert_eq!(big["input_tokens"].as_u64().unwrap(), small["input_tokens"].as_u64().unwrap() + 236);
    let tool = |w, h| {
        json!({"model": "m", "messages": [
            {"role": "user", "content": "Take a screenshot."},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "shot", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
                {"type": "text", "text": "saved"}, anthropic_image("image/png", &png(w, h))]}]}],
            "tools": [{"name": "shot", "input_schema": {"type": "object", "properties": {}}}]})
    };
    let (s, big) = post(&f.app, "/v1/messages/count_tokens", tool(640, 480)).await;
    assert_eq!(s, StatusCode::OK, "{big}");
    let (_, small) = post(&f.app, "/v1/messages/count_tokens", tool(256, 256)).await;
    assert_eq!(big["input_tokens"].as_u64().unwrap(), small["input_tokens"].as_u64().unwrap() + 236);
}

#[tokio::test]
async fn tool_message_images_are_placed_inside_the_tool_response() {
    let Some(f) = on() else { return };
    let body = json!({"model": "m", "messages": [
        {"role": "user", "content": "Take a screenshot."},
        {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "shot", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "saved"}, chat_image(&png_uri(256, 256))]}]});
    let (s, r) = post(&f.app, "/tokenize", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let text = f.tok.decode(&ids_of(&r));
    let pads = "<|image_pad|>".repeat(64);
    assert!(text.contains(&format!("<tool_response>\nsaved<|vision_start|>{pads}<|vision_end|>\n</tool_response>")), "{text}");
}

#[tokio::test]
async fn anthropic_images_are_501_and_remote_urls_400() {
    let Some(f) = on() else { return };
    let messages = |content: Value| json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": content}]});
    let (s, r) = post(&f.app, "/v1/messages", messages(json!([{"type": "text", "text": "Hi"}, anthropic_image("image/png", &png(640, 480))]))).await;
    assert_eq!(s, StatusCode::NOT_IMPLEMENTED, "{r}");
    assert_eq!(r["type"], "error", "{r}");
    assert_eq!(r["error"]["type"], "api_error", "{r}");
    assert!(r["error"]["message"].as_str().unwrap().starts_with(NOT_BUILT), "{r}");

    let url = json!({"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}});
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let (s, r) = post(&f.app, path, messages(json!([url]))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
        assert_eq!(r["error"]["type"], "invalid_request_error", "{r}");
        let m = r["error"]["message"].as_str().unwrap();
        assert!(m.contains("messages.0.content.0.source.url") && m.contains(REMOTE_DISABLED), "{r}");
    }
    let file = json!({"type": "image", "source": {"type": "file", "file_id": "file_1"}});
    let (s, r) = post(&f.app, "/v1/messages", messages(json!([file]))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("file sources are not supported"), "{r}");
    let big = anthropic_image("image/png", &png(2049, 2048));
    let (s, r) = post(&f.app, "/v1/messages/count_tokens", messages(json!([big]))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("per-image cap of 4194304 pixels"), "{r}");
    assert!(f.last_ids().is_empty());
}

// ── vision on: Responses ─────────────────────────────────────────────────────

#[tokio::test]
async fn responses_images_are_501_and_file_ids_and_remote_urls_400() {
    let Some(f) = on() else { return };
    let input = |content: Value| json!({"model": "m", "max_output_tokens": 5, "input": [{"role": "user", "content": content}]});
    let (s, r) = post(&f.app, "/v1/responses", input(json!([{"type": "input_text", "text": "Look:"}, {"type": "input_image", "image_url": png_uri(640, 480), "detail": "auto"}]))).await;
    assert_eq!(s, StatusCode::NOT_IMPLEMENTED, "{r}");
    assert_eq!(r["error"]["type"], "NotImplementedError", "{r}");
    assert!(message(&r).starts_with(NOT_BUILT) && message(&r).contains("300 media tokens"), "{r}");

    let (s, r) = post(&f.app, "/v1/responses", input(json!([{"type": "input_image", "file_id": "file_1"}]))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(message(&r).contains("input.0.content.0.file_id: file_id is not supported"), "{r}");
    let (s, r) = post(&f.app, "/v1/responses", input(json!([{"type": "input_image", "image_url": "https://example.com/a.png"}]))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(message(&r).contains(REMOTE_DISABLED), "{r}");

    // An image in a function call output is read as well (the 501 counts it).
    let body = json!({"model": "m", "max_output_tokens": 5,
        "tools": [{"type": "function", "name": "shot", "parameters": {"type": "object", "properties": {}}}],
        "input": [{"role": "user", "content": "Take a screenshot."},
                  {"type": "function_call", "call_id": "c1", "name": "shot", "arguments": "{}"},
                  {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_image", "image_url": png_uri(2048, 2048)}]}]});
    let (s, r) = post(&f.app, "/v1/responses", body).await;
    assert_eq!(s, StatusCode::NOT_IMPLEMENTED, "{r}");
    assert!(message(&r).contains("1 image(s), 4096 media tokens"), "{r}");
    assert!(f.last_ids().is_empty());
}

// ── misc ─────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn models_reports_no_vision_while_the_tower_is_not_built() {
    let Some(f) = on() else { return };
    let resp = f.app.clone().oneshot(Request::get("/v1/models").body(Body::empty()).unwrap()).await.unwrap();
    let v: Value = serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(v["data"][0]["vision"], json!(false), "{v}");
}

#[test]
fn encode_with_media_places_pads_and_reports_offsets() {
    let Some(d) = ckpt() else { return };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let s = "\u{E000}nonce\u{E001}";
    let (ids, offsets) = tok.encode_with_media(&format!("a{s}b <|image_pad|>{s}"), s, &[3, 1]).unwrap();
    let (start, pad, end) = (tok.token_to_id("<|vision_start|>").unwrap(), tok.token_to_id("<|image_pad|>").unwrap(), tok.token_to_id("<|vision_end|>").unwrap());
    let a = tok.encode("a");
    let b = tok.encode("b <|image_pad|>");
    assert!(!b.contains(&pad), "a typed placeholder stays text");
    let want: Vec<u32> = [a.clone(), vec![start, pad, pad, pad, end], b.clone(), vec![start, pad, end]].concat();
    assert_eq!(ids, want);
    assert_eq!(offsets, [a.len() + 1, a.len() + 5 + b.len() + 1]);
    assert!(tok.encode_with_media(&format!("a{s}"), s, &[1, 1]).is_err());
}
