//! In-process tests of image input (`--vision`) on the chat,
//! Anthropic and Responses routes, with a scripted mock engine, CPU only.
//!
//! With vision off every image-bearing request must render exactly as before
//! (the omitted note). With vision on, `data:` URI images are decoded,
//! resized to the per-image limit, checked against the request's limit on pixels, counted as
//! its start marker, N image tokens, its end marker, and a generation
//! request with one is answered 501 without reaching the engine. Like
//! tests/media.rs they need the checkpoint's tokenizer.json,
//! chat_template.jinja and generation_config.json; without them each test
//! returns early.

mod common;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::mock::MockMode;
use dgx_server::tokenizer::{MEDIA_TOKENS, Tokenizer};
use dgx_server::vision::testing::{data_uri, gif, jpeg, png, webp_vp8};
use dgx_server::vision::{MAX_SOURCE_PIXELS, NO_TOWER, REMOTE_DISABLED, VisionConfig, parse_image};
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

/// The checkpoint is Qwen4's ([`common::qwen4`]).
fn qwen4() -> bool {
    common::qwen4(&ckpt().expect("a fixture was made"))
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

/// Image tokens of pictures by width and height, by hand from the model's size rule.
fn tokens(w: u32, h: u32) -> u64 {
    let (qwen, muse) = match (w, h) {
        (640, 480) => (300, 17 * 23),
        (256, 256) => (64, 100),
        (16, 16) | (10, 10) => (64, 1),
        (1024, 768) => (768, 27 * 36),
        (1920, 1080) => (2040, 39 * 69),
        (2048, 2048) => (4096, 4096),
        (8000, 6000) => (16170, 55 * 73),
        _ => panic!("{w}x{h}"),
    };
    if cfg!(dgx_muse) { muse } else { qwen }
}

/// The ids around a picture in the prompt, and the one of each of its tokens.
const START: &str = if cfg!(dgx_muse) { "<|image_start|>" } else { "<|vision_start|>" };
const PAD: &str = if cfg!(dgx_muse) { "<|patch|>" } else { "<|image_pad|>" };
const END: &str = if cfg!(dgx_muse) { "<|image_end|>" } else { "<|vision_end|>" };

/// The message of a user holding `content`, as the model's prompt format writes it.
fn user_block(content: &str) -> String {
    if cfg!(dgx_muse) { format!("<|start|>user<|message|>{content}<|eot|>") } else { format!("<|im_start|>user\n{content}<|im_end|>") }
}

#[tokio::test]
async fn vision_off_real_images_become_the_note_on_every_route() {
    let Some(f) = off() else { return };
    let img = png_uri(640, 480);

    let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([{"type": "text", "text": "What is this?"}, chat_image(&img)]))).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(f.last_prompt().contains(&user_block(&format!("What is this?\n\n{IMAGE_NOTE}"))), "{}", f.last_prompt());
    let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([{"type": "input_image", "image_url": img}]))).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(f.last_prompt().contains(&user_block(IMAGE_NOTE)), "{}", f.last_prompt());
    // A remote URL is not fetched and not rejected: the note, as before.
    let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([chat_image("https://example.com/a.png")]))).await;
    assert_eq!(s, StatusCode::OK, "{r}");

    let body = json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What is this?"}, anthropic_image("image/png", &png(640, 480)),
        {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}]}]});
    let (s, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(f.last_prompt().contains(&user_block(&format!("What is this?\n\n{IMAGE_NOTE}\n\n{IMAGE_NOTE}"))), "{}", f.last_prompt());

    let body = json!({"model": "m", "max_output_tokens": 5, "input": [{"role": "user", "content": [
        {"type": "input_text", "text": "Look:"}, {"type": "input_image", "image_url": img}, {"type": "input_image", "file_id": "file_1"}]}]});
    let (s, r) = post(&f.app, "/v1/responses", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(f.last_prompt().contains(&user_block(&format!("Look:\n\n{IMAGE_NOTE}\n\n{IMAGE_NOTE}"))), "{}", f.last_prompt());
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
    ];
    for body in bodies {
        let (s1, r1) = post(&a.app, "/v1/chat/completions", body.clone()).await;
        let (s2, r2) = post(&b.app, "/v1/chat/completions", body.clone()).await;
        assert_eq!((s1, s2), (StatusCode::OK, StatusCode::OK), "{r1} {r2}");
        assert_eq!(a.take_ids(), b.take_ids(), "{body}");
    }
    // An image outside user and tool messages, and a document, are notes in both: only the note's words differ.
    let system_and_assistant = json!({"model": "m", "max_tokens": 5, "tools": tools, "messages": [
        {"role": "system", "content": [{"type": "text", "text": "Be terse."}, chat_image(&png_uri(64, 64))]},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "seen"}, chat_image(&png_uri(64, 64))]},
        {"role": "user", "content": "again"}]});
    let document = json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "x"}, {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "d"}}]}]});
    for (path, body, off_note, on_note) in [
        ("/v1/chat/completions", system_and_assistant, IMAGE_NOTE, "[image omitted: this server reads images in user messages and tool results]"),
        ("/v1/messages", document, "[document omitted: this server's model reads text only]", "[document omitted: this server accepts text and images]"),
    ] {
        let (s1, _) = post(&a.app, path, body.clone()).await;
        let (s2, _) = post(&b.app, path, body).await;
        assert_eq!((s1, s2), (StatusCode::OK, StatusCode::OK));
        let (off, on) = (a.tok.decode(&a.take_ids()), b.tok.decode(&b.take_ids()));
        assert!(off.contains(off_note) && on.contains(on_note), "{off}\n{on}");
        assert_eq!(off.replace(off_note, on_note), on);
    }
}

// ── vision on: chat ──────────────────────────────────────────────────────────

#[tokio::test]
async fn chat_images_are_counted_as_start_pads_end() {
    let Some(f) = on() else { return };
    let (start, pad, end) = (f.id(START), f.id(PAD), f.id(END));
    let text = json!({"type": "text", "text": "Describe this."});
    let (s, plain) = tokenize(&f, json!([text])).await;
    assert_eq!(s, StatusCode::OK, "{plain}");
    let n = tokens(640, 480) as usize;
    for image in [chat_image(&png_uri(640, 480)), json!({"type": "input_image", "image_url": png_uri(640, 480)}), json!({"image_url": {"url": png_uri(640, 480)}})] {
        let (s, r) = tokenize(&f, json!([text, image])).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        let ids = ids_of(&r);
        assert_eq!(r["count"].as_u64().unwrap(), plain["count"].as_u64().unwrap() + n as u64 + 2, "{image}");
        let at = ids.iter().position(|&i| i == start).expect("the start of a picture");
        assert!(ids[at + 1..at + 1 + n].iter().all(|&i| i == pad));
        assert_eq!(ids[at + 1 + n], end);
        assert_eq!(ids.iter().filter(|&&i| i == pad).count(), n);
    }
    // Several formats and images in one message, in order: JPEG, GIF (scaled up to the
    // minimum), WebP.
    let content = json!([chat_image(&data_uri("image/jpeg", &jpeg(1920, 1080, 0xC2))), text,
                         chat_image(&data_uri("image/gif", &gif(10, 10))), chat_image(&data_uri("image/webp", &webp_vp8(1024, 768)))]);
    let (s, r) = tokenize(&f, content).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let ids = ids_of(&r);
    let runs: Vec<u64> = ids.split(|&i| i == start).skip(1).map(|run| run.iter().take_while(|&&i| i == pad).count() as u64).collect();
    let want = [tokens(1920, 1080), tokens(10, 10), tokens(1024, 768)];
    assert_eq!(runs, want);
    assert_eq!(r["count"].as_u64().unwrap(), plain["count"].as_u64().unwrap() + want.iter().sum::<u64>() + 6);
}

#[tokio::test]
async fn typed_placeholders_stay_text_beside_a_real_image() {
    let Some(f) = on() else { return };
    let spelled = [START, PAD, END].concat();
    let (s, r) = tokenize(&f, json!([{"type": "text", "text": format!("Not an image: {spelled}")}, chat_image(&png_uri(256, 256))])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let ids = ids_of(&r);
    let count = |t: &str| ids.iter().filter(|&&i| i == f.id(t)).count();
    assert_eq!((count(START), count(PAD), count(END)), (1, tokens(256, 256) as usize, 1));
    let written = if cfg!(dgx_muse) { spelled.replace("<|", "< |") } else { spelled };
    assert!(f.tok.decode(&ids).contains(&format!("Not an image: {written}{START}")));
}

/// Text that spells a picture marker is that text, wherever it stands: no route and no role turns it into the marker's
/// token, with image input on or off. Only a picture that the request carries becomes the token.
#[tokio::test]
async fn spelled_picture_markers_are_text_in_every_role_and_route() {
    let spelled = MEDIA_TOKENS.join("");
    let call = json!({"id": "c1", "type": "function", "function": {"name": "f", "arguments": json!({"a": spelled}).to_string()}});
    let user = json!([{"role": "user", "content": spelled}]);
    let bodies = [
        ("/v1/chat/completions", 1, json!({"max_tokens": 5, "messages": user})),
        ("/v1/chat/completions", 1, json!({"max_tokens": 5, "messages": [{"role": "user", "content": [{"type": "text", "text": spelled}]}]})),
        ("/v1/chat/completions", 4, json!({"max_tokens": 5, "messages": [
            {"role": "system", "content": spelled}, {"role": "user", "content": "x"},
            {"role": "assistant", "content": spelled, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": spelled}]})),
        ("/v1/messages", 2, json!({"max_tokens": 5, "system": spelled, "messages": user})),
        ("/v1/responses", 2, json!({"max_output_tokens": 5, "instructions": spelled, "input": spelled})),
        ("/v1/completions", 1, json!({"max_tokens": 5, "prompt": spelled})),
    ];
    for (what, f) in [("off", off()), ("on", on())] {
        let Some(f) = f else { return eprintln!("no checkpoint; skipped") };
        for (path, times, body) in &bodies {
            let mut body = body.clone();
            body["model"] = json!("m");
            let (s, r) = post(&f.app, path, body.clone()).await;
            assert_eq!(s, StatusCode::OK, "vision {what}, {path}: {r}");
            let ids = f.take_ids();
            assert!(!ids.is_empty() && ids.iter().all(|&i| !f.tok.is_media(i)), "vision {what}, {path}: a picture token from text");
            // Muse Glimmer's chat prompt writes a space into every spelled token.
            let written = if cfg!(dgx_muse) && *path != "/v1/completions" { spelled.replace("<|", "< |") } else { spelled.clone() };
            assert_eq!(f.tok.decode(&ids).matches(&written).count(), *times, "vision {what}, {path}: {}", f.tok.decode(&ids));
        }
    }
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
        assert!(message(&r).starts_with(NO_TOWER) && message(&r).contains(&format!("1 image(s), {} media tokens", tokens(640, 480))), "{r}");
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
async fn video_in_a_tool_result_keeps_a_note_with_vision_on() {
    let Some(f) = on() else { return };
    let note = "[video omitted: this server accepts text and images]";
    let video = json!({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}});
    let messages = |content: Value| json!([
        {"role": "user", "content": "Record."},
        {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "record", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": content}]);
    let (s, r) = post(&f.app, "/v1/chat/completions", json!({"model": "m", "max_tokens": 5, "messages": messages(json!([video]))})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(f.last_prompt().contains(note), "{}", f.last_prompt());
    // Beside an image the note stays a text part.
    let (s, r) = post(&f.app, "/tokenize", json!({"model": "m", "messages": messages(json!([video, chat_image(&png_uri(256, 256))]))})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(f.tok.decode(&ids_of(&r)).contains(&format!("{note}{START}")));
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
        if cfg!(dgx_muse) { (chat_image(&png_uri(10, 200_000)), "too long and narrow") } else { (chat_image(&png_uri(10, 2500)), "aspect ratio") },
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
async fn an_image_over_the_limit_is_made_smaller_and_a_huge_one_is_rejected() {
    let Some(f) = on() else { return };
    let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([chat_image(&png_uri(2048, 2048))]))).await;
    assert_eq!(s, StatusCode::NOT_IMPLEMENTED, "{r}");
    assert!(message(&r).contains("4096 media tokens"), "{r}");
    let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([chat_image(&png_uri(8000, 6000))]))).await;
    assert_eq!(s, StatusCode::NOT_IMPLEMENTED, "{r}");
    assert!(message(&r).contains(&format!("{} media tokens", tokens(8000, 6000))), "{r}");
    let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([chat_image(&png_uri(20_000, 20_000))]))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(message(&r).contains("20000x20000 (400000000 pixels)"), "{r}");
}

#[tokio::test]
async fn image_tokens_have_no_limit_of_their_own() {
    let Some(f) = on() else { return };
    let big = || chat_image(&png_uri(2048, 2048));
    let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([big(), big(), big(), big()]))).await;
    assert_eq!(s, StatusCode::NOT_IMPLEMENTED, "{r}");
    assert!(message(&r).contains("4 image(s), 16384 media tokens"), "{r}");
    // More than one image's most tokens, across messages.
    let body = json!({"model": "m", "max_tokens": 5, "messages": [
        {"role": "user", "content": [big(), big()]}, {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [big(), big(), chat_image(&png_uri(16, 16))]}]});
    let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
    assert_eq!(s, StatusCode::NOT_IMPLEMENTED, "{r}");
    assert!(message(&r).contains(&format!("5 image(s), {} media tokens", 4 * tokens(2048, 2048) + tokens(16, 16))), "{r}");
}

/// The grid of a picture of `w` x `h` pixels as a request with it gets it, or the message of its 400.
fn grid_of(cfg: &VisionConfig, w: u32, h: u32) -> Result<[u32; 3], String> {
    parse_image(&png_uri(w, h), cfg).map(|s| s.grid_thw)
}

/// Muse Glimmer's token limit keeps every side within the 8192 patches that its tower takes. What is longer is refused by
/// its size.
#[tokio::test]
#[cfg(dgx_muse)]
async fn a_picture_with_too_many_tokens_is_a_400() {
    let Some(f) = on() else { return };
    let cfg = VisionConfig { enabled: true, ..VisionConfig::default() };
    let long = 4098 * 28;
    assert_eq!((grid_of(&cfg, long, 28), grid_of(&cfg, 28, long)), (Ok([1, 2, 8192]), Ok([1, 8192, 2])));
    for (w, h) in [(long + 1, 28), (28, long + 1)] {
        let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(json!([chat_image(&png_uri(w, h))]))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{w}x{h}: {r}");
        assert!(message(&r).contains("too long and narrow") && message(&r).contains("4097 image tokens"), "{w}x{h}: {r}");
        assert!(f.last_ids().is_empty(), "the engine saw a prompt");
    }
}

/// The tower takes 8192 patches on a side. Only an output limit far above the default reaches that.
#[test]
#[cfg(not(dgx_muse))]
fn a_side_longer_than_the_tower_takes_is_refused_when_the_request_arrives() {
    let cfg = VisionConfig { enabled: true, max_image_pixels: MAX_SOURCE_PIXELS, ..VisionConfig::default() };
    let long = 8192 * 16;
    for (w, h, grid) in [(long, 672, [1, 42, 8192]), (672, long, [1, 8192, 42])] {
        assert_eq!(grid_of(&cfg, w, h), Ok(grid), "{w}x{h}");
    }
    // One block of 32 pixels more.
    for (w, h) in [(long + 32, 672), (672, long + 32)] {
        let e = grid_of(&cfg, w, h).expect_err("accepted");
        assert!(e.contains("8194 patches") && e.contains("at most 8192") && e.contains("vision_max_image_pixels"), "{e}");
    }
}

/// With a small output limit, a side of one block at the least makes a narrow picture larger than the limit.
#[test]
#[cfg(not(dgx_muse))]
fn more_patches_than_the_tower_takes_are_refused_when_the_request_arrives() {
    let cfg = VisionConfig { enabled: true, max_image_pixels: 65_536, ..VisionConfig::default() };
    assert_eq!(grid_of(&cfg, 256, 256), Ok([1, 16, 16]));
    let e = grid_of(&cfg, 7200, 36).expect_err("accepted");
    assert!(e.contains("452 patches") && e.contains("at most 256") && e.contains("vision_max_image_pixels"), "{e}");
}

/// At the default limit the tower takes every picture the other limits accept: the shorter sides one by one, with the
/// longest other sides, both ways round.
#[test]
fn at_the_default_limit_no_accepted_picture_is_too_large_for_the_tower() {
    let cfg = VisionConfig { enabled: true, ..VisionConfig::default() };
    let area = MAX_SOURCE_PIXELS;
    for short in 1..=area.isqrt() {
        let most = if cfg!(dgx_muse) { short * 4098 } else { short * 200 };
        let long = (area / short).min(most);
        for long in [long, long.saturating_sub(15).max(short), long.saturating_sub(31).max(short), short] {
            for (w, h) in [(long, short), (short, long)] {
                let grid = grid_of(&cfg, w as u32, h as u32);
                assert!(grid.is_ok(), "{w}x{h}: {grid:?}");
            }
        }
    }
}

/// Image input changes nothing for a request without a picture, whatever form its text has.
#[tokio::test]
async fn a_request_without_pictures_has_the_same_prompt_with_image_input_on() {
    let (Some(on), Some(off)) = (on(), off()) else { return };
    let n = "12345678901234567890123";
    let call = json!({"role": "assistant", "content": [{"type": "text", "text": "I look."}],
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "look", "arguments": format!("{{\"n\": {n}}}")}}]});
    for messages in [
        json!([{"role": "user", "content": "plain <|patch|> \u{e9}"}]),
        json!([{"role": "user", "content": [{"type": "text", "text": " a\n"}, {"type": "text", "text": ""}, {"type": "text", "text": "<|image_pad|> b "}]}]),
        json!([{"role": "system", "content": [{"type": "text", "text": "rules"}]}, {"role": "user", "content": "go"}, call,
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "seen <b>"}, {"type": "text", "text": "twice"}]},
            {"role": "user", "content": [{"type": "text", "text": "and now?"}]}]),
        json!([{"role": "user", "content": []}, {"role": "user", "content": "x"}]),
    ] {
        let body = json!({"model": "m", "messages": messages, "chat_template_kwargs": {"current_date": "2026-12-28"}});
        let (a, b) = (post(&on.app, "/tokenize", body.clone()).await, post(&off.app, "/tokenize", body).await);
        assert_eq!(a, b, "{messages}");
        assert_eq!(a.0, StatusCode::OK, "{messages}: {}", a.1);
        assert!(a.1["count"].as_u64().unwrap() > 0);
    }
}

/// Muse Glimmer has no picture that is too large for the tower: a long one is made smaller, to at most 4,096 cells.
#[tokio::test]
#[cfg(dgx_muse)]
async fn a_long_picture_is_made_smaller_on_the_chat_route() {
    let Some(f) = on() else { return };
    let long = 8192 * 16 + 32;
    for (w, h) in [(long, 672), (672, long)] {
        let picture = json!([chat_image(&png_uri(w, h))]);
        let (s, r) = tokenize(&f, picture.clone()).await;
        assert_eq!(s, StatusCode::OK, "{w}x{h}: {r}");
        let pads = r["tokens"].as_array().unwrap().iter().filter(|&i| i.as_u64() == Some(f.id(PAD) as u64)).count();
        assert!((1..=4096).contains(&pads), "{w}x{h}: {pads}");
        // The chat route takes it too; this engine has no tower to read it with.
        let (s, r) = post(&f.app, "/v1/chat/completions", chat_body(picture)).await;
        assert_eq!(s, StatusCode::NOT_IMPLEMENTED, "{w}x{h}: {r}");
        assert!(message(&r).contains(&format!("{pads} media tokens accepted")), "{w}x{h}: {r}");
    }
}

#[tokio::test]
#[cfg(not(dgx_muse))]
async fn a_picture_too_large_for_the_tower_is_a_400_on_the_chat_route() {
    let Some(f) = fixture(VisionConfig { enabled: true, max_image_pixels: MAX_SOURCE_PIXELS, ..VisionConfig::default() }) else { return };
    // Too wide, and too tall.
    let long = 8192 * 16 + 32;
    for (w, h) in [(long, 672), (672, long)] {
        let body = chat_body(json!([chat_image(&png_uri(w, h))]));
        let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{w}x{h}: {r}");
        assert!(message(&r).contains("at most 8192") && message(&r).contains("vision_max_image_pixels"), "{w}x{h}: {r}");
        assert!(f.last_ids().is_empty(), "the engine saw a prompt");
    }
}

#[tokio::test]
async fn configured_caps_are_applied_and_named() {
    let Some(f) = fixture(VisionConfig { enabled: true, max_image_pixels: 1_000_000, max_decoded_bytes: 5_000_000 }) else { return };
    let (s, r) = tokenize(&f, json!([chat_image(&png_uri(1000, 1000))])).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let (s, r) = tokenize(&f, json!([chat_image(&png_uri(1001, 1000))])).await;
    assert_eq!(s, StatusCode::OK, "made smaller: {r}");
    let (s, r) = tokenize(&f, json!([chat_image(&png_uri(1000, 1000)), chat_image(&png_uri(1000, 1000))])).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(message(&r).contains("more than 5000000 bytes as pixels"), "{r}");
}

// ── vision on: Anthropic ─────────────────────────────────────────────────────

#[tokio::test]
async fn anthropic_count_tokens_counts_images_as_n_plus_2() {
    let Some(f) = on() else { return };
    let (s, empty) = count_tokens(&f, json!("")).await;
    assert_eq!(s, StatusCode::OK, "{empty}");
    let base = empty["input_tokens"].as_u64().unwrap();
    for (block, n) in [
        (anthropic_image("image/png", &png(640, 480)), tokens(640, 480)),
        (anthropic_image("image/jpeg", &jpeg(1920, 1080, 0xC0)), tokens(1920, 1080)),
        (json!({"type": "image", "source": {"type": "url", "url": png_uri(2048, 2048)}}), tokens(2048, 2048)),
    ] {
        let (s, r) = count_tokens(&f, json!([block])).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        assert_eq!(r["input_tokens"].as_u64().unwrap(), base + n + 2, "{block}");
    }
    // Beside text, and in a tool result: the count moves with the image's
    // token count alone.
    let more = tokens(640, 480) - tokens(256, 256);
    let around = |w, h| json!([{"type": "text", "text": "a"}, anthropic_image("image/png", &png(w, h)), {"type": "text", "text": "b"}]);
    let (_, big) = count_tokens(&f, around(640, 480)).await;
    let (_, small) = count_tokens(&f, around(256, 256)).await;
    assert_eq!(big["input_tokens"].as_u64().unwrap(), small["input_tokens"].as_u64().unwrap() + more);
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
    assert_eq!(big["input_tokens"].as_u64().unwrap(), small["input_tokens"].as_u64().unwrap() + more);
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
    let pads = PAD.repeat(tokens(256, 256) as usize);
    let result = format!("saved{START}{pads}{END}");
    let result = if cfg!(dgx_muse) {
        format!("<|start|>tool shot<|message|><tool_output name=\"shot\">\n{result}\n</tool_output><|eot|>")
    } else if qwen4() { format!("<|im_start|>tool\n{result}\n<|im_end|>") } else { format!("<tool_response>\n{result}\n</tool_response>") };
    assert!(text.contains(&result), "{text}");
}

#[tokio::test]
async fn anthropic_images_are_501_and_remote_urls_400() {
    let Some(f) = on() else { return };
    let messages = |content: Value| json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": content}]});
    let (s, r) = post(&f.app, "/v1/messages", messages(json!([{"type": "text", "text": "Hi"}, anthropic_image("image/png", &png(640, 480))]))).await;
    assert_eq!(s, StatusCode::NOT_IMPLEMENTED, "{r}");
    assert_eq!(r["type"], "error", "{r}");
    assert_eq!(r["error"]["type"], "api_error", "{r}");
    assert!(r["error"]["message"].as_str().unwrap().starts_with(NO_TOWER), "{r}");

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
    let big = anthropic_image("image/png", &png(20_000, 20_000));
    let (s, r) = post(&f.app, "/v1/messages/count_tokens", messages(json!([big]))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("this server reads images of up to 178956970 pixels"), "{r}");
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
    assert!(message(&r).starts_with(NO_TOWER) && message(&r).contains(&format!("{} media tokens", tokens(640, 480))), "{r}");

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
    let (ids, offsets) = tok.encode_with_media(&format!("a{s}b {PAD}{s}"), s, &[3, 1]).unwrap();
    let (start, pad, end) = (tok.token_to_id(START).unwrap(), tok.token_to_id(PAD).unwrap(), tok.token_to_id(END).unwrap());
    let a = tok.encode("a");
    let b = tok.encode(&format!("b {PAD}"));
    assert!(!b.contains(&pad), "a typed placeholder stays text");
    let want: Vec<u32> = [a.clone(), vec![start, pad, pad, pad, end], b.clone(), vec![start, pad, end]].concat();
    assert_eq!(ids, want);
    assert_eq!(offsets, [a.len() + 1, a.len() + 5 + b.len() + 1]);
    assert!(tok.encode_with_media(&format!("a{s}"), s, &[1, 1]).is_err());
}
