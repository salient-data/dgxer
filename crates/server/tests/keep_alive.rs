//! Keep-alive: the OpenAI-style streams (`/v1/chat/completions`, `/v1/completions`) send an SSE comment after
//! every `sse_ping` of silence, so a long prefill before the first token does not trip a client's idle timeout.
//! The mock engine sleeps before every token, so a per-token delay of 2.5 s holds back the first token for
//! 2.5 s; with `DGX_SSE_PING_S=1` at least one keep-alive comment must arrive before the first data event.
//! Every stream opens with one ':' at once; request preparation runs off the runtime's workers.
//! Needs the checkpoint's tokenizer.json, chat_template.jinja and generation_config.json (found as
//! dgx_model::default_checkpoint_dir does); without them each test returns early with a note.

use std::path::PathBuf;
use std::sync::{Arc, Once};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::mock::MockMode;
use dgx_server::tokenizer::Tokenizer;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

/// Every test sets the interval before anything reads it (`sse_ping` reads `DGX_SSE_PING_S` once per process).
fn ping_every_second() {
    static ONCE: Once = Once::new();
    // SAFETY: called before any test in this binary starts a server; nothing reads the environment concurrently.
    ONCE.call_once(|| unsafe { std::env::set_var("DGX_SSE_PING_S", "1") });
}

fn ckpt() -> Option<PathBuf> {
    let d = dgx_model::default_checkpoint_dir()?;
    d.join("tokenizer.json").exists().then_some(d)
}

/// A router whose mock emits "ready" one token every `delay_ms` (the first after `delay_ms` too).
fn app(delay_ms: u64) -> Option<axum::Router> {
    ping_every_second();
    let d = ckpt()?;
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let ids = tok.encode("ready");
    let mode = MockMode::Script(Arc::new(move |_p: &[u32]| ids.clone()));
    let engine = dgx_server::mock_engine(&tok, mode, Duration::from_millis(delay_ms)).unwrap();
    let state = dgx_server::app_state(&d, engine, "qwen3.8-flash-next", 262_144).unwrap();
    Some(dgx_server::api::router(state))
}

/// The raw SSE body of a streamed request, split into events (blank-line separated).
async fn events(app: &axum::Router, path: &str, body: Value) -> (StatusCode, Vec<String>) {
    let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    (status, text.split("\n\n").filter(|e| !e.is_empty()).map(str::to_owned).collect())
}

/// Checks one stream: a keep-alive comment before the first data event, every comment exactly ":" (axum's
/// empty comment), and the data events a well-formed stream ending in [DONE] with a finish reason.
fn check(ev: &[String], what: &str) {
    let first_data = ev.iter().position(|e| e.starts_with("data:")).unwrap_or_else(|| panic!("{what}: no data event: {ev:?}"));
    let first_comment = ev.iter().position(|e| e.starts_with(':'));
    assert!(matches!(first_comment, Some(i) if i < first_data), "{what}: no keep-alive comment before the first data event: {ev:?}");
    for e in ev.iter().filter(|e| e.starts_with(':')) {
        assert_eq!(e, ":", "{what}: a keep-alive event is not the empty comment");
    }
    let data: Vec<&str> = ev.iter().filter_map(|e| e.strip_prefix("data: ")).collect();
    assert_eq!(ev.iter().filter(|e| !e.starts_with(':')).count(), data.len(), "{what}: an event is neither a comment nor 'data: '");
    assert_eq!(data.last(), Some(&"[DONE]"), "{what}: the stream does not end with [DONE]");
    let chunks: Vec<Value> = data[..data.len() - 1].iter().map(|d| serde_json::from_str(d).unwrap()).collect();
    assert!(chunks.iter().any(|c| c["choices"][0]["finish_reason"].is_string()), "{what}: no finish reason in {data:?}");
}

#[tokio::test]
async fn chat_stream_sends_keep_alive_before_a_late_first_token() {
    let Some(app) = app(2500) else { return eprintln!("no checkpoint; skipped") };
    let body = json!({"messages": [{"role": "user", "content": "Reply with: ready"}], "max_tokens": 1, "stream": true});
    let (s, ev) = events(&app, "/v1/chat/completions", body).await;
    assert_eq!(s, StatusCode::OK);
    check(&ev, "/v1/chat/completions");
}

#[tokio::test]
async fn completions_stream_sends_keep_alive_before_a_late_first_token() {
    let Some(app) = app(2500) else { return eprintln!("no checkpoint; skipped") };
    let body = json!({"prompt": "Reply with: ready", "max_tokens": 1, "stream": true});
    let (s, ev) = events(&app, "/v1/completions", body).await;
    assert_eq!(s, StatusCode::OK);
    check(&ev, "/v1/completions");
}

/// Every stream opens with one ':' comment at once (before, the interval's first wait came after the
/// headers, so the first byte came a full interval after them). Past it, a fast stream's events are exactly what
/// they were before the keep-alive comments (data only).
#[tokio::test]
async fn fast_streams_open_with_one_comment_then_data_only() {
    let Some(app) = app(0) else { return eprintln!("no checkpoint; skipped") };
    for (path, body) in [
        ("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "Reply with: ready"}], "max_tokens": 4, "stream": true,
                                        "stream_options": {"include_usage": true}})),
        ("/v1/completions", json!({"prompt": "Reply with: ready", "max_tokens": 4, "stream": true})),
    ] {
        let (s, ev) = events(&app, path, body).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(ev.first().map(String::as_str), Some(":"), "{path}: the stream does not open with ':': {ev:?}");
        assert!(ev[1..].iter().all(|e| e.starts_with("data: ")), "{path}: past the opening comment a fast stream carries only data: {ev:?}");
        assert_eq!(ev.last().map(String::as_str), Some("data: [DONE]"));
    }
}

/// An error found while preparing a streamed request keeps its HTTP status (no headers go out before validation):
/// a prompt over the context is a 400, not a 200 stream with an error event.
#[tokio::test]
async fn streamed_request_errors_keep_their_status() {
    ping_every_second();
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let engine = dgx_server::mock_engine(&tok, MockMode::Echo { eos_after_echo: true }, Duration::ZERO).unwrap();
    // Muse's own system message is longer than 64 tokens: a limit that low would refuse every chat request.
    let (limit, words) = if cfg!(dgx_muse) { (512, 1000) } else { (64, 200) };
    let app = dgx_server::api::router(dgx_server::app_state(&d, engine, "qwen3.8-flash-next", limit).unwrap());
    let long = "word ".repeat(words);
    let (s, _) = events(&app, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": long}], "stream": true})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "/v1/chat/completions");
    let (s, _) = events(&app, "/v1/completions", json!({"prompt": "word ".repeat(words), "stream": true})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "/v1/completions");
    let (s, _) = events(&app, "/v1/messages", json!({"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": long}], "stream": true})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "/v1/messages");
    let (s, _) = events(&app, "/v1/responses", json!({"model": "m", "input": long, "stream": true})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "/v1/responses");
}

/// The exact context check runs before the head on /v1/messages (so the head is sent promptly): a
/// streamed request whose prompt is N tokens gets a 400 when the limit is N (over by one: the prompt must be shorter
/// than max_model_len) and a 200 stream when the limit is N + 1. N comes from message_start's input_tokens.
#[tokio::test]
async fn messages_stream_context_check_is_exact_and_before_the_head() {
    ping_every_second();
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let body = json!({"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": "word ".repeat(40)}], "stream": true});
    let mk = |limit: usize| {
        let engine = dgx_server::mock_engine(&tok, MockMode::Echo { eos_after_echo: true }, Duration::ZERO).unwrap();
        dgx_server::api::router(dgx_server::app_state(&d, engine, "qwen3.8-flash-next", limit).unwrap())
    };
    let (s, ev) = events(&mk(4096), "/v1/messages", body.clone()).await;
    assert_eq!(s, StatusCode::OK);
    let start: Value = serde_json::from_str(ev[0].split_once("data: ").unwrap().1).unwrap();
    let n = start["message"]["usage"]["input_tokens"].as_u64().unwrap() as usize;
    assert!(n > 40, "input_tokens {n}");
    let (s, ev) = events(&mk(n), "/v1/messages", body.clone()).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "limit {n} = prompt {n}: want a 400 before any byte, got {s} ({:?})", ev.first());
    assert!(ev.concat().contains("prompt is too long"), "error body {ev:?}");
    let (s, ev) = events(&mk(n + 1), "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK, "limit {} = prompt + 1: want a stream", n + 1);
    assert!(ev[0].starts_with("event: message_start\n"), "first event {:?}", ev[0]);
}

/// A streamed /v1/messages body as the server writes it: the first event is message_start (its `event:` line before
/// its `data:` line), a ping follows at once, and message_delta carries input_tokens and cache_read_input_tokens.
/// With KAK_DUMP set, the raw body is written to that path (a test client replays its framing).
#[tokio::test]
async fn messages_stream_shape() {
    let Some(app) = app(1500) else { return eprintln!("no checkpoint; skipped") };
    let body = json!({"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": "Reply with: ready"}], "stream": true});
    let req = Request::post("/v1/messages").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let text = String::from_utf8(resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    if let Ok(p) = std::env::var("KAK_DUMP") {
        std::fs::write(p, &text).unwrap();
    }
    let ev: Vec<&str> = text.split("\n\n").filter(|e| !e.is_empty()).collect();
    assert!(ev[0].starts_with("event: message_start\ndata: "), "first event {:?}", ev[0]);
    assert_eq!(ev[1], "event: ping\ndata: {\"type\":\"ping\"}", "second event");
    assert!(ev.iter().filter(|e| e.starts_with("event: ping\n")).count() >= 2, "no timed ping during the 1.5 s wait");
    let md = ev.iter().find(|e| e.starts_with("event: message_delta\n")).expect("no message_delta");
    let u: Value = serde_json::from_str(md.split_once("data: ").unwrap().1).unwrap();
    assert!(u["usage"]["input_tokens"].as_u64().unwrap() > 0 && u["usage"]["cache_read_input_tokens"].is_u64(), "usage {}", u["usage"]);
    assert_eq!(*ev.last().unwrap(), "event: message_stop\ndata: {\"type\":\"message_stop\"}");
}

/// The opening ':' arrives with the headers, not an interval later: with the first token 2.5 s away (ping 1 s), the
/// first body frame comes within 0.5 s of the response head and is exactly ":\n\n" (not a long wait after
/// the headers).
#[tokio::test]
async fn opening_comment_comes_with_the_headers() {
    let Some(app) = app(2500) else { return eprintln!("no checkpoint; skipped") };
    for (path, body) in [
        ("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "Reply with: ready"}], "max_tokens": 1, "stream": true})),
        ("/v1/completions", json!({"prompt": "Reply with: ready", "max_tokens": 1, "stream": true})),
    ] {
        let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        let t_head = std::time::Instant::now();
        assert_eq!(resp.status(), StatusCode::OK, "{path}");
        let mut b = resp.into_body();
        let f = loop {
            let f = b.frame().await.expect("no frame").unwrap();
            if f.is_data() {
                break f.into_data().unwrap();
            }
        };
        let dt = t_head.elapsed().as_secs_f64();
        assert_eq!(&f[..], b":\n\n", "{path}: the first frame is not the opening comment");
        assert!(dt < 0.5, "{path}: the opening comment came {dt:.2} s after the headers");
    }
}

/// Request preparation (render, tokenize, submit) runs on a blocking thread: while one request's preparation blocks
/// for 3 s (the mock's submit delay, which stands in for tokenizing a long prompt on the same closure), a second,
/// already open stream keeps its keep-alives on time and /health answers. The test's runtime has one thread, so
/// preparation on a runtime worker would stall both for the 3 s. One test per route that renders a chat prompt.
#[tokio::test(flavor = "current_thread")]
async fn slow_preparation_does_not_stall_other_streams_or_health() {
    stall_check("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "Reply with: ready"}], "max_tokens": 1, "stream": true})).await;
}

#[tokio::test(flavor = "current_thread")]
async fn slow_preparation_does_not_stall_other_streams_or_health_messages() {
    stall_check("/v1/messages", json!({"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": "Reply with: ready"}], "stream": true})).await;
}

#[tokio::test(flavor = "current_thread")]
async fn slow_preparation_does_not_stall_other_streams_or_health_responses() {
    stall_check("/v1/responses", json!({"model": "m", "input": "Reply with: ready", "max_output_tokens": 16, "stream": true})).await;
}

/// The non-streamed routes that render, tokenize or decode: the same check, with the server's prep pause (3 s at the
/// start of each render, tokenize or decode step) as A's slow step, and B a chat stream.
#[tokio::test(flavor = "current_thread")]
async fn slow_tokenize_does_not_stall_other_streams_or_health() {
    let chat = json!({"messages": [{"role": "user", "content": "Reply with: ready"}], "max_tokens": 1, "stream": true});
    let msgs = json!([{"role": "user", "content": "Reply with: ready"}]);
    for (a_path, a_body) in [
        ("/tokenize", json!({"messages": msgs})),
        ("/tokenize", json!({"prompt": "Reply with: ready"})),
        ("/detokenize", json!({"tokens": [9, 10, 11]})),
        ("/v1/messages/count_tokens", json!({"model": "m", "messages": msgs})),
    ] {
        stall_check_with("/v1/chat/completions", chat.clone(), a_path, a_body, Slow::Prep).await;
    }
}

#[derive(Clone, Copy)]
enum Slow {
    /// The mock engine's submit delay (inside start_chat / submit_chat).
    Submit,
    /// AppState::set_prep_delay (render_chat_raw, /tokenize's prompt, /detokenize).
    Prep,
}

async fn stall_check(path: &'static str, chat: Value) {
    stall_check_with(path, chat.clone(), path, chat, Slow::Submit).await;
}

async fn stall_check_with(b_path: &'static str, chat: Value, a_path: &'static str, a_body: Value, slow: Slow) {
    let path = a_path;
    ping_every_second();
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let ids = tok.encode("ready");
    let mode = MockMode::Script(Arc::new(move |_p: &[u32]| ids.clone()));
    // Every token after 6 s: stream B stays silent (keep-alives only) through A's preparation.
    let engine = dgx_server::mock_engine(&tok, mode, Duration::from_millis(6000)).unwrap();
    let state = dgx_server::app_state(&d, engine.clone(), "qwen3.8-flash-next", 262_144).unwrap();
    let app = dgx_server::api::router(state.clone());
    let post = move |p: &str, b: &Value| Request::post(p).header("content-type", "application/json").body(Body::from(b.to_string())).unwrap();

    // B: open, and record the arrival time of every body frame.
    let resp_b = app.clone().oneshot(post(b_path, &chat)).await.unwrap();
    assert_eq!(resp_b.status(), StatusCode::OK);
    let (ftx, mut frx) = tokio::sync::mpsc::unbounded_channel::<std::time::Instant>();
    let reader = tokio::spawn(async move {
        let mut body = resp_b.into_body();
        while let Some(Ok(f)) = body.frame().await {
            if f.is_data() {
                let _ = ftx.send(std::time::Instant::now());
            }
        }
    });
    let first = frx.recv().await.expect("B sent nothing");

    // A: preparation blocks for 3 s.
    match slow {
        Slow::Submit => engine.set_submit_delay(Duration::from_millis(3000)),
        Slow::Prep => state.set_prep_delay(Duration::from_millis(3000)),
    }
    let a_app = app.clone();
    let t_a = std::time::Instant::now();
    let a = tokio::spawn(async move { a_app.oneshot(post(a_path, &a_body)).await.unwrap() });
    // Timed from when /health was due (300 ms into A's preparation), so a stalled runtime counts: the sleep itself
    // would end late.
    let due = tokio::time::Instant::from_std(t_a + Duration::from_millis(300));
    tokio::time::sleep_until(due).await;
    let h = app.clone().oneshot(Request::get("/health").body(Body::empty()).unwrap()).await.unwrap();
    let health_s = due.elapsed().as_secs_f64();
    assert_eq!(h.status(), StatusCode::OK);
    assert!(health_s < 1.0, "{path}: /health took {health_s:.2} s during another request's 3 s preparation");

    // B's frames from its first one to 3.5 s after A's start: no gap over 1.6 s (ping 1 s).
    let mut ts = vec![first];
    while t_a.elapsed() < Duration::from_millis(3500) {
        if let Ok(Some(t)) = tokio::time::timeout(Duration::from_millis(3500).saturating_sub(t_a.elapsed()), frx.recv()).await {
            ts.push(t);
        }
    }
    ts.push(std::time::Instant::now().min(t_a + Duration::from_millis(3500)));
    let worst = ts.windows(2).map(|w| w[1].duration_since(w[0]).as_secs_f64()).fold(0.0, f64::max);
    assert!(worst <= 1.6, "{path}: B's largest gap was {worst:.2} s during A's 3 s preparation (frames {})", ts.len() - 1);

    let resp_a = a.await.unwrap();
    assert!(t_a.elapsed() >= Duration::from_millis(3000), "A's preparation did not block");
    assert_eq!(resp_a.status(), StatusCode::OK, "{path}: A's status");
    engine.set_submit_delay(Duration::ZERO);
    state.set_prep_delay(Duration::ZERO);
    reader.abort();
}
