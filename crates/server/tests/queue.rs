//! The wait queue's bound and timeout on every generation route, with
//! a mock engine of one lane: a request that holds the lane makes the next
//! ones wait. Over the bound, a submit answers 429; a request still waiting at
//! the queue timeout answers 503 (non-streaming) or ends its stream with an
//! error event. Both carry `Retry-After`. They need the checkpoint's tokenizer
//! files, as tests/http.rs does; without them each test returns early.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use dgx_server::engine::{Engine, GenerateRequest, QueueLimits, RequestHandle, SamplingParams, WaitQueue};
use dgx_server::mock::{MockEngine, MockMode};
use dgx_server::tokenizer::Tokenizer;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

fn ckpt() -> Option<PathBuf> {
    let d = dgx_model::default_checkpoint_dir()?;
    d.join("tokenizer.json").exists().then_some(d)
}

struct Fixture {
    app: axum::Router,
    engine: Arc<MockEngine>,
}

/// A server on a one-lane mock that replies "ok", with the wait-queue limits `queue`.
fn fixture(queue: QueueLimits) -> Option<Fixture> {
    let d = ckpt()?;
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let ids = tok.encode("ok");
    let mode = MockMode::Script(Arc::new(move |_p: &[u32]| ids.clone()));
    let engine = dgx_server::mock_engine_queued(&tok, mode, Duration::from_millis(5), Some(1), queue).unwrap();
    let state = dgx_server::app_state(&d, engine.clone(), "qwen3.8-flash-next", 262_144).unwrap();
    Some(Fixture { app: dgx_server::api::router(state), engine })
}

impl Fixture {
    /// Submits a request that generates until dropped and waits until it holds the lane.
    async fn occupy_lane(&self) -> RequestHandle {
        let params = SamplingParams { max_tokens: 1_000_000, ignore_eos: true, ..SamplingParams::default() };
        let h = self.engine.clone().submit(GenerateRequest { prompt: vec![1, 2, 3], params, grammar: None }).unwrap();
        self.until(|e| e.running() == 1 && e.waiting() == 0).await;
        h
    }

    /// Submits a request that waits behind the lane holder.
    async fn wait_in_queue(&self) -> RequestHandle {
        let n = self.engine.waiting();
        let params = SamplingParams { max_tokens: 4, ..SamplingParams::default() };
        let h = self.engine.clone().submit(GenerateRequest { prompt: vec![1, 2, 3], params, grammar: None }).unwrap();
        assert_eq!(self.engine.waiting(), n + 1);
        h
    }

    async fn until(&self, f: impl Fn(&MockEngine) -> bool) {
        let t0 = std::time::Instant::now();
        while !f(&self.engine) {
            assert!(t0.elapsed() < Duration::from_secs(5), "engine state not reached: running {}, waiting {}", self.engine.running(), self.engine.waiting());
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
}

async fn post(app: &axum::Router, path: &str, body: &Value) -> (StatusCode, HeaderMap, String) {
    let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let (status, headers) = (resp.status(), resp.headers().clone());
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8_lossy(&bytes).into_owned())
}

fn json_of(raw: &str) -> Value {
    serde_json::from_str(raw).unwrap_or_else(|e| panic!("{raw:?}: {e}"))
}

/// One non-streaming request per generation route, and how its error body names the error type.
fn routes(stream: bool) -> Vec<(&'static str, Value)> {
    let msgs = json!([{"role": "user", "content": "hi"}]);
    vec![
        ("/v1/chat/completions", json!({"messages": msgs, "max_tokens": 4, "stream": stream})),
        ("/v1/completions", json!({"prompt": "hi", "max_tokens": 4, "stream": stream})),
        ("/v1/messages", json!({"model": "m", "max_tokens": 4, "messages": msgs, "stream": stream})),
        ("/v1/responses", json!({"input": "hi", "max_output_tokens": 4, "stream": stream})),
    ]
}

/// The error type of an OpenAI-shaped or Anthropic-shaped error body.
fn error_type(path: &str, v: &Value) -> String {
    if path == "/v1/messages" {
        assert_eq!(v["type"], "error", "{v}");
    }
    v["error"]["type"].as_str().unwrap_or_else(|| panic!("{path}: no error type in {v}")).to_string()
}

#[tokio::test]
async fn over_the_bound_is_429_on_every_route() {
    let Some(f) = fixture(QueueLimits { max_waiting: 2, timeout: None }) else { return eprintln!("no checkpoint; skipped") };
    let lane = f.occupy_lane().await;
    let queued = [f.wait_in_queue().await, f.wait_in_queue().await];
    assert_eq!(f.engine.waiting(), 2);
    for stream in [false, true] {
        for (path, body) in routes(stream) {
            let (s, h, raw) = post(&f.app, path, &body).await;
            assert_eq!(s, StatusCode::TOO_MANY_REQUESTS, "{path} stream={stream}: {raw}");
            assert_eq!(h.get("retry-after").map(|v| v.to_str().unwrap()), Some("5"), "{path}");
            let v = json_of(&raw);
            let want = if path == "/v1/messages" { "rate_limit_error" } else { "RateLimitError" };
            assert_eq!(error_type(path, &v), want, "{path}: {v}");
            assert!(v["error"]["message"].as_str().unwrap().contains("overloaded"), "{path}: {v}");
        }
    }
    // A rejected request never entered the queue; the queued ones leave it when dropped.
    assert_eq!(f.engine.waiting(), 2);
    drop(queued);
    f.until(|e| e.waiting() == 0).await;
    drop(lane);
    f.until(|e| e.running() == 0).await;
    // With room again, every route answers normally.
    for (path, body) in routes(false) {
        let (s, _, raw) = post(&f.app, path, &body).await;
        assert_eq!(s, StatusCode::OK, "{path}: {raw}");
    }
    assert_eq!((f.engine.running(), f.engine.waiting()), (0, 0));
}

#[tokio::test]
async fn queue_timeout_is_503_without_streaming() {
    let Some(f) = fixture(QueueLimits { max_waiting: 8, timeout: Some(Duration::from_millis(150)) }) else { return };
    let lane = f.occupy_lane().await;
    for (path, body) in routes(false) {
        let t0 = std::time::Instant::now();
        let (s, h, raw) = post(&f.app, path, &body).await;
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{path}: {raw}");
        assert!(t0.elapsed() >= Duration::from_millis(150), "{path}: answered after {:?}", t0.elapsed());
        assert_eq!(h.get("retry-after").map(|v| v.to_str().unwrap()), Some("5"), "{path}");
        let v = json_of(&raw);
        let want = if path == "/v1/messages" { "overloaded_error" } else { "ServiceUnavailableError" };
        assert_eq!(error_type(path, &v), want, "{path}: {v}");
        assert!(v["error"]["message"].as_str().unwrap().contains("queue timeout"), "{path}: {v}");
        assert_eq!(f.engine.waiting(), 0, "{path}: a timed-out request still counts as waiting");
    }
    // The lane holder is not affected by the timeout.
    assert_eq!(f.engine.running(), 1);
    drop(lane);
    f.until(|e| e.running() == 0).await;
    let (s, _, raw) = post(&f.app, "/v1/chat/completions", &routes(false)[0].1).await;
    assert_eq!(s, StatusCode::OK, "{raw}");
}

/// A streaming request has its 200 headers before it is admitted; a queue
/// timeout ends the stream with the route's error event.
#[tokio::test]
async fn queue_timeout_ends_a_stream_with_an_error_event() {
    let Some(f) = fixture(QueueLimits { max_waiting: 8, timeout: Some(Duration::from_millis(100)) }) else { return };
    let _lane = f.occupy_lane().await;
    for (path, body) in routes(true) {
        let (s, _, raw) = post(&f.app, path, &body).await;
        assert_eq!(s, StatusCode::OK, "{path}");
        assert!(raw.contains("queue timeout"), "{path}: {raw}");
        match path {
            "/v1/chat/completions" | "/v1/completions" => {
                assert!(raw.contains("\"code\":503"), "{path}: {raw}");
                assert!(raw.trim_end().ends_with("data: [DONE]"), "{path}: {raw}");
            }
            "/v1/messages" => assert!(raw.contains("event: error") && raw.contains("overloaded_error"), "{path}: {raw}"),
            _ => assert!(raw.contains("event: response.failed"), "{path}: {raw}"),
        }
        assert_eq!(f.engine.waiting(), 0, "{path}");
    }
}

/// Requests that wait less than the timeout run as usual, in order.
#[tokio::test]
async fn waiting_requests_within_the_limits_are_served() {
    let Some(f) = fixture(QueueLimits { max_waiting: 4, timeout: Some(Duration::from_secs(30)) }) else { return };
    let mut tasks = Vec::new();
    for (path, body) in routes(false) {
        let app = f.app.clone();
        tasks.push(tokio::spawn(async move { (path, post(&app, path, &body).await) }));
    }
    for t in tasks {
        let (path, (s, _, raw)) = t.await.unwrap();
        assert_eq!(s, StatusCode::OK, "{path}: {raw}");
    }
    assert_eq!((f.engine.running(), f.engine.waiting()), (0, 0));
}

/// The count itself: a ticket per waiting request, released on drop.
#[test]
fn wait_queue_counts_tickets() {
    let q = WaitQueue::new(QueueLimits { max_waiting: 2, timeout: None });
    let a = q.enter().unwrap();
    let b = q.enter().unwrap();
    assert_eq!(q.enter().unwrap_err().max_waiting, 2);
    assert_eq!(q.len(), 2);
    assert!(!a.expired() && a.deadline.is_none());
    drop(a);
    let c = q.enter().unwrap();
    drop((b, c));
    assert!(q.is_empty());
    let q = WaitQueue::new(QueueLimits { max_waiting: 1, timeout: Some(Duration::ZERO) });
    assert!(q.enter().unwrap().expired());
}
