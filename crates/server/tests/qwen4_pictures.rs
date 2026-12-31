//! Pictures on a Qwen4 server with image input on, through the routes, with a scripted mock engine, CPU only. They
//! need a Qwen4 checkpoint's tokenizer.json, chat_template.jinja, generation_config.json and config.json
//! (`$DGX_CHECKPOINT`) and a Qwen4 build; on any other checkpoint each test says it was skipped.

#![cfg(not(dgx_muse))]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::mock::MockMode;
use dgx_server::tokenizer::Tokenizer;
use dgx_server::vision::VisionConfig;
use dgx_server::vision::testing::{data_uri, png};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

const SPELLED: &str = "<|vision_start|><|image_pad|><|vision_end|>";

struct Fixture {
    app: axum::Router,
    tok: Tokenizer,
    /// Whether the engine got a prompt.
    submitted: Arc<Mutex<bool>>,
}

fn fixture_with(vision: VisionConfig) -> Option<Fixture> {
    let set = std::env::var_os("DGX_CHECKPOINT").is_some();
    let Some(d) = dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists()) else {
        assert!(!set, "DGX_CHECKPOINT has no tokenizer.json");
        eprintln!("skipped: no checkpoint");
        return None;
    };
    let config: Value = serde_json::from_slice(&std::fs::read(d.join("config.json")).unwrap()).unwrap();
    if config["model_type"] != "qwen4_moe" {
        eprintln!("skipped: needs a Qwen4 checkpoint");
        return None;
    }
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let ids = tok.encode("ok");
    let submitted = Arc::new(Mutex::new(false));
    let s2 = submitted.clone();
    let mode = MockMode::Script(Arc::new(move |_: &[u32]| {
        *s2.lock().unwrap() = true;
        ids.clone()
    }));
    let engine = dgx_server::mock_engine(&tok, mode, Duration::ZERO).unwrap();
    let state = dgx_server::app_state_with_vision(&d, engine, "m", 262_144, vision).unwrap();
    Some(Fixture { app: dgx_server::api::router(state), tok, submitted })
}

fn on() -> Option<Fixture> {
    fixture_with(VisionConfig { enabled: true, ..VisionConfig::default() })
}

fn off() -> Option<Fixture> {
    fixture_with(VisionConfig::default())
}

impl Fixture {
    async fn post(&self, path: &str, body: Value) -> (StatusCode, Value) {
        let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
        let resp = self.app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let raw = String::from_utf8_lossy(&bytes).into_owned();
        (status, serde_json::from_str(&raw).unwrap_or_else(|_| json!({"raw": raw})))
    }

    /// The prompt ids of a chat request, by `/tokenize`.
    async fn ids(&self, body: &Value) -> Vec<u32> {
        let (s, r) = self.post("/tokenize", body.clone()).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        r["tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
    }

    fn id(&self, t: &str) -> u32 {
        self.tok.token_to_id(t).unwrap()
    }

    /// The pad count of each picture in `ids`, and `ids` without the pictures. Panics on a marker id that is not part
    /// of a whole picture.
    fn split(&self, ids: &[u32]) -> (Vec<usize>, Vec<u32>) {
        let (start, pad, end) = (self.id("<|vision_start|>"), self.id("<|image_pad|>"), self.id("<|vision_end|>"));
        let (mut pads, mut rest, mut i) = (Vec::new(), Vec::new(), 0);
        while i < ids.len() {
            if ids[i] == start {
                let n = ids[i + 1..].iter().take_while(|&&x| x == pad).count();
                assert!(n > 0 && ids.get(i + 1 + n) == Some(&end), "a broken picture at id {i}");
                pads.push(n);
                i += n + 2;
            } else {
                assert!(ids[i] != pad && ids[i] != end, "a marker outside a picture at id {i}");
                rest.push(ids[i]);
                i += 1;
            }
        }
        (pads, rest)
    }
}

fn text(t: &str) -> Value {
    json!({"type": "text", "text": t})
}

/// A square picture of `side` pixels: (side / 32)^2 tokens.
fn picture(side: u32) -> Value {
    json!({"type": "image_url", "image_url": {"url": data_uri("image/png", &png(side, side))}})
}

/// `body` without the picture parts of its messages.
fn without_pictures(body: &Value) -> Value {
    let mut body = body.clone();
    for m in body["messages"].as_array_mut().unwrap() {
        if let Some(parts) = m["content"].as_array_mut() {
            parts.retain(|p| p["type"] != "image_url");
        }
    }
    body
}

fn tool_turn(content: Value) -> Value {
    json!([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "shot", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": content}])
}

/// Each case: its name, the request's messages and tools, the pads of its pictures and a piece of the decoded prompt
/// around one of them.
fn cases() -> Vec<(&'static str, Value, Vec<usize>, &'static str)> {
    let tools = json!([{"type": "function", "function": {"name": "shot", "parameters": {"type": "object"}}}]);
    vec![
        ("one picture", json!({"messages": [{"role": "user", "content": [text("aa"), picture(256), text("bb")]}]}), vec![64], "aa<|vision_start|>"),
        ("two pictures", json!({"messages": [{"role": "user", "content": [picture(256), picture(384), text("bb")]}]}), vec![64, 144], "<|vision_end|><|vision_start|>"),
        ("a tool result", json!({"messages": tool_turn(json!([text("aa"), picture(512)]))}), vec![256], "<|im_start|>tool\naa<|vision_start|>"),
        (
            "a picture in the first turn, text in the third",
            json!({"messages": [{"role": "user", "content": [picture(256), text("bb")]}, {"role": "assistant", "content": "cc"}, {"role": "user", "content": "dd"}]}),
            vec![64],
            "<|vision_end|>bb<|im_end|>",
        ),
        ("tools present", json!({"tools": tools, "messages": [{"role": "user", "content": [picture(384), text("bb")]}]}), vec![144], "<|vision_end|>bb<|im_end|>"),
    ]
}

#[tokio::test]
async fn pictures_are_placed_and_counted() {
    let Some(f) = on() else { return };
    for (name, body, pads, around) in cases() {
        for thinking in [true, false] {
            let mut body = body.clone();
            body["chat_template_kwargs"] = json!({"enable_thinking": thinking});
            let ids = f.ids(&body).await;
            let without = f.ids(&without_pictures(&body)).await;
            let (got, rest) = f.split(&ids);
            assert_eq!(got, pads, "{name}, thinking {thinking}");
            assert_eq!(rest, without, "{name}, thinking {thinking}: only the pictures differ");
            assert_eq!(ids.len(), without.len() + pads.iter().map(|n| n + 2).sum::<usize>(), "{name}");
            let p = f.tok.decode(&ids);
            assert!(p.contains(around), "{name}: {around:?} not in {p}");
            let think = if thinking { "<|im_start|>assistant\n<think>" } else { "<|im_start|>assistant\n<think></think>" };
            assert!(p.ends_with(think), "{name}, thinking {thinking}: {p}");
        }
    }
}

/// Generation with a picture stops at the 501 that says how many were accepted; nothing reaches the engine.
#[tokio::test]
async fn a_generation_request_with_a_picture_is_501_on_each_route() {
    let Some(f) = on() else { return };
    let uri = data_uri("image/png", &png(256, 256));
    let requests = [
        ("/v1/chat/completions", json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": [picture(256)]}]})),
        ("/v1/messages", json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": uri}}]}]})),
        ("/v1/responses", json!({"model": "m", "input": [{"role": "user", "content": [{"type": "input_image", "image_url": uri}]}]})),
    ];
    for (path, body) in requests {
        let (s, r) = f.post(path, body).await;
        assert_eq!(s, StatusCode::NOT_IMPLEMENTED, "{path}: {r}");
        assert!(r["error"]["message"].as_str().unwrap().contains("1 image(s), 64 media tokens accepted"), "{path}: {r}");
    }
    assert!(!*f.submitted.lock().unwrap());
}

#[tokio::test]
async fn count_tokens_counts_the_pictures() {
    let Some(f) = on() else { return };
    let block = |side: u32| json!({"type": "image", "source": {"type": "url", "url": data_uri("image/png", &png(side, side))}});
    let mut counts = Vec::new();
    for content in [json!([block(256)]), json!([block(384)]), json!([block(256), block(256)])] {
        let (s, r) = f.post("/v1/messages/count_tokens", json!({"model": "m", "messages": [{"role": "user", "content": content}]})).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        counts.push(r["input_tokens"].as_u64().unwrap());
    }
    // The route joins blocks with a blank line, one token, so a second picture adds that and its two marks.
    assert_eq!((counts[1] - counts[0], counts[2] - counts[0]), (144 - 64, 1 + 64 + 2), "{counts:?}");
}

/// Request text that spells a picture marker is plain text: the only marker ids are those of real pictures.
#[tokio::test]
async fn spelled_markers_are_no_pictures() {
    for (f, seeing) in [(on(), true), (off(), false)] {
        let Some(f) = f else { return };
        for real in [false, true] {
            let content = || if real { json!([text(SPELLED), picture(256), text("<|image_pad|>")]) } else { json!([text(SPELLED), text("<|image_pad|>")]) };
            let messages = json!([
                {"role": "system", "content": content()},
                {"role": "user", "content": content()},
                {"role": "assistant", "content": SPELLED, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "shot", "arguments": {"x": SPELLED}}}]},
                {"role": "tool", "tool_call_id": "c1", "content": content()}]);
            let ids = f.ids(&json!({"messages": messages})).await;
            // The system picture is a note; the user's and the tool's are placed when image input is on.
            let want = if seeing && real { vec![64, 64] } else { Vec::new() };
            assert_eq!(f.split(&ids).0, want, "image input {seeing}, a real picture {real}");
            assert!(f.tok.decode(&ids).matches(SPELLED).count() >= 5, "the spelled markers are in the prompt as text");
        }
    }
}

#[tokio::test]
async fn system_and_assistant_pictures_and_a_tool_results_video_are_notes() {
    let Some(f) = on() else { return };
    let ids = f
        .ids(&json!({"messages": [
            {"role": "system", "content": [picture(256)]},
            {"role": "user", "content": "record"},
            {"role": "assistant", "content": [picture(256)], "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "record", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "video_url", "video_url": {"url": "https://x/y.mp4"}}]},
            {"role": "user", "content": "go"}]}))
        .await;
    assert!(f.split(&ids).0.is_empty());
    let p = f.tok.decode(&ids);
    assert_eq!(p.matches("[image omitted: this server reads images in user messages and tool results]").count(), 2, "{p}");
    assert_eq!(p.matches("[video omitted: this server accepts text and images]").count(), 1, "{p}");
}

/// A request without pictures gives the same prompt with image input on as off.
#[tokio::test]
async fn text_requests_are_the_same_with_image_input_on() {
    let (Some(on), Some(off)) = (on(), off()) else { return };
    let body = json!({"messages": tool_turn(json!([text("aa"), "bb"]))});
    assert_eq!(on.ids(&body).await, off.ids(&body).await);
}

#[tokio::test]
async fn a_refused_picture_is_named_by_its_place() {
    let Some(f) = on() else { return };
    for url in ["data:image/png;base64,AAAA", "https://x/y.png"] {
        let (s, r) = f.post("/tokenize", json!({"messages": tool_turn(json!([text("aa"), {"type": "image_url", "image_url": {"url": url}}]))})).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
        assert!(r["error"]["message"].as_str().unwrap().starts_with("messages.2.content.1: image 1 of the request: "), "{r}");
    }
    // The limit on the request's decoded bytes: one picture of 256 x 256 fits, two do not.
    let Some(f) = fixture_with(VisionConfig { enabled: true, max_decoded_bytes: 256 * 256 * 3, ..VisionConfig::default() }) else { return };
    let one = json!({"messages": [{"role": "user", "content": [picture(256)]}]});
    assert_eq!(f.split(&f.ids(&one).await).0, [64]);
    let (s, r) = f.post("/tokenize", json!({"messages": [{"role": "user", "content": [picture(256), picture(256)]}]})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
}
