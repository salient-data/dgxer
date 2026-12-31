//! How the server ends a generation: at a stop string the answer is complete, so the engine is told to finish the request; a
//! client that leaves cancels it. The tests need the checkpoint's tokenizer.json and chat template; without them each one says
//! "skipped" and returns.

mod common;

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::Request;
use dgx_server::engine::{Engine, EngineEvent, GenerateRequest, RequestHandle, RequestId};
use dgx_server::tokenizer::Tokenizer;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

/// Writes its tokens and never an end, and keeps what it is told.
struct Endless {
    tokens: Vec<u32>,
    told: Mutex<Vec<&'static str>>,
    open: Mutex<Vec<mpsc::UnboundedSender<EngineEvent>>>,
}

impl Engine for Endless {
    fn submit(self: Arc<Self>, _req: GenerateRequest) -> anyhow::Result<RequestHandle> {
        let (tx, rx) = mpsc::unbounded_channel();
        for &id in &self.tokens {
            tx.send(EngineEvent::Token { id, logprobs: None })?;
        }
        self.open.lock().unwrap().push(tx);
        Ok(RequestHandle::new(1, rx, self))
    }

    fn cancel(&self, _id: RequestId) {
        self.told.lock().unwrap().push("cancel");
    }

    fn finish(&self, _id: RequestId) {
        self.told.lock().unwrap().push("finish");
    }

    fn running(&self) -> usize {
        0
    }

    fn describe(&self) -> String {
        "endless".into()
    }
}

fn server(text: &str) -> Option<(Arc<Endless>, axum::Router)> {
    let Some(d) = dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists()) else {
        println!("skipped: no checkpoint");
        return None;
    };
    let tokens = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap().encode(text);
    let e = Arc::new(Endless { tokens, told: Mutex::default(), open: Mutex::default() });
    Some((e.clone(), dgx_server::api::router(common::app_state_thinking_off(&d, e, "m", 262_144).unwrap())))
}

fn request(path: &str, body: &Value) -> Request<Body> {
    Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()
}

#[tokio::test]
async fn a_stop_string_finishes_the_request_once() {
    let user = json!([{"role": "user", "content": "x"}]);
    for (path, body, reason) in [
        ("/v1/chat/completions", json!({"messages": user, "stop": ["four"]}), "\"stop\""),
        ("/v1/completions", json!({"prompt": "x", "max_tokens": 100, "stop": ["four"]}), "\"stop\""),
        ("/v1/messages", json!({"model": "m", "max_tokens": 100, "messages": user, "stop_sequences": ["four"]}), "\"stop_sequence\""),
    ] {
        for stream in [false, true] {
            let Some((e, app)) = server("one two three four five six") else { return };
            let mut body = body.clone();
            body["stream"] = json!(stream);
            let got = app.oneshot(request(path, &body)).await.unwrap().into_body().collect().await.unwrap().to_bytes();
            let got = String::from_utf8(got.to_vec()).unwrap();
            assert!(got.contains("three") && !got.contains("five") && got.contains(reason), "{path}, stream {stream}: {got}");
            assert_eq!(*e.told.lock().unwrap(), ["finish"], "{path}, stream {stream}");
        }
    }
}

#[tokio::test]
async fn a_client_that_leaves_cancels_the_request() {
    let Some((e, app)) = server("one two three four five six") else { return };
    let body = json!({"messages": [{"role": "user", "content": "x"}], "stream": true, "stop": ["seven"]});
    let resp = app.oneshot(request("/v1/chat/completions", &body)).await.unwrap();
    let mut data = resp.into_body();
    assert!(data.frame().await.is_some());
    drop(data);
    for _ in 0..200 {
        if !e.told.lock().unwrap().is_empty() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(*e.told.lock().unwrap(), ["cancel"]);
}
