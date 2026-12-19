//! The non-finite logprob guard through the HTTP API, streamed and not: each NaN or +inf logprob value a request's
//! tokens carry adds exactly one to `dgx_logprob_nonfinite_total`, -inf adds nothing, and the client sees -9999.0 for
//! all three, never `null`. The streamed path holds each token's logprobs in the stop filter's queue and the
//! non-streamed path keeps them all; both take the values after the guard has replaced them.
//!
//! The counter is process-wide, so this file is its own test binary with one test. It needs the checkpoint's
//! tokenizer.json, chat_template.jinja and generation_config.json (found as dgx_model::default_checkpoint_dir does);
//! without them it returns early with a note.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::engine::{Engine, EngineEvent, FinishReason, GenerateRequest, RequestHandle, RequestId, TokenLogprobs};
use dgx_server::tokenizer::Tokenizer;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

/// An engine that answers every request with `script`: each token with the logprobs given for it, then Length.
struct LogprobEngine {
    script: Vec<(u32, TokenLogprobs)>,
    next_id: AtomicU64,
}

impl Engine for LogprobEngine {
    fn submit(self: Arc<Self>, _req: GenerateRequest) -> anyhow::Result<RequestHandle> {
        let id: RequestId = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        for (tok, l) in &self.script {
            tx.send(EngineEvent::Token { id: *tok, logprobs: Some(l.clone()) }).unwrap();
        }
        tx.send(EngineEvent::Finished(FinishReason::Length)).unwrap();
        Ok(RequestHandle::new(id, rx, self))
    }
    fn cancel(&self, _id: RequestId) {}
    fn running(&self) -> usize {
        0
    }
    fn describe(&self) -> String {
        "logprob-test".into()
    }
}

async fn send(app: &axum::Router, req: Request<Body>) -> (StatusCode, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

async fn nonfinite_total(app: &axum::Router) -> u64 {
    let (s, text) = send(app, Request::get("/metrics").body(Body::empty()).unwrap()).await;
    assert_eq!(s, StatusCode::OK);
    let line = text.lines().find(|l| l.starts_with("dgx_logprob_nonfinite_total ")).expect("the metric is exported");
    line.rsplit(' ').next().unwrap().parse().unwrap()
}

/// Every "logprob" number in the response's logprobs entries and their alternatives, in order. A `null` fails.
fn logprob_values(entries: &[Value]) -> Vec<f64> {
    let mut out = Vec::new();
    for e in entries {
        out.push(e["logprob"].as_f64().unwrap_or_else(|| panic!("logprob is not a number: {e}")));
        for t in e["top_logprobs"].as_array().unwrap() {
            out.push(t["logprob"].as_f64().unwrap_or_else(|| panic!("top logprob is not a number: {t}")));
        }
    }
    out
}

#[tokio::test]
async fn each_nan_or_plus_inf_logprob_counts_once_streamed_or_not() {
    let Some(d) = dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists()) else {
        return eprintln!("no checkpoint; skipped");
    };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let ids = tok.encode("Hello there, world.");
    assert!(ids.len() >= 3, "the script needs three tokens: {ids:?}");
    let (a, b, c) = (ids[0], ids[1], ids[2]);
    // Token a: two NaN (its own logprob and its first alternative). Token b: two +inf and one -inf. Token c: finite.
    // So 4 values count, and 5 are reported as -9999.0 (the -inf too).
    let script = vec![
        (a, TokenLogprobs { logprob: f32::NAN, top: vec![(a, f32::NAN), (b, -1.0)] }),
        (b, TokenLogprobs { logprob: f32::INFINITY, top: vec![(b, f32::INFINITY), (c, f32::NEG_INFINITY)] }),
        (c, TokenLogprobs { logprob: -0.5, top: vec![(c, -0.5), (a, -2.0)] }),
    ];
    let want: Vec<f64> = vec![-9999.0, -9999.0, -1.0, -9999.0, -9999.0, -9999.0, -0.5, -0.5, -2.0];
    let engine: Arc<dyn Engine> = Arc::new(LogprobEngine { script, next_id: AtomicU64::new(1) });
    let state = dgx_server::app_state(&d, engine, "test-model", 262_144).unwrap();
    let app = dgx_server::api::router(state);

    for stream in [false, true] {
        let before = nonfinite_total(&app).await;
        let body = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "stream": stream,
                          "logprobs": true, "top_logprobs": 2, "chat_template_kwargs": {"enable_thinking": false}});
        let req = Request::post("/v1/chat/completions").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
        let (s, text) = send(&app, req).await;
        assert_eq!(s, StatusCode::OK, "stream {stream}: {text}");
        assert!(!text.contains("NaN") && !text.contains("Infinity"), "stream {stream}: {text}");
        let entries: Vec<Value> = if stream {
            text.split("\n\n")
                .filter_map(|e| e.trim().strip_prefix("data: ").filter(|j| *j != "[DONE]"))
                .map(|j| serde_json::from_str::<Value>(j).unwrap())
                .flat_map(|e| e["choices"][0]["logprobs"]["content"].as_array().cloned().unwrap_or_default())
                .collect()
        } else {
            let v: Value = serde_json::from_str(&text).unwrap();
            v["choices"][0]["logprobs"]["content"].as_array().cloned().unwrap_or_default()
        };
        assert_eq!(entries.len(), 3, "stream {stream}: one entry per token: {text}");
        assert_eq!(logprob_values(&entries), want, "stream {stream}");
        assert_eq!(nonfinite_total(&app).await - before, 4, "stream {stream}: each NaN or +inf value counts once, -inf not");
    }
}
