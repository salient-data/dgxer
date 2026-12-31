//! In-process tests of the server's request features with scripted mock engines,
//! CPU only: API-key auth, 400s for unsupported sampling parameters, min_p,
//! min_tokens, parallel_tool_calls=false, cached-token usage, /health, and
//! per-chunk streaming logprobs. Like tests/http.rs they need the
//! checkpoint's tokenizer.json, chat_template.jinja and
//! generation_config.json (found as dgx_model::default_checkpoint_dir does);
//! without them each test returns early with a note.

mod common;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::engine::{Engine, GenerateRequest, RequestHandle, RequestId, SamplingParams};
use dgx_server::mock::{MockEngine, MockMode};
use dgx_server::tokenizer::Tokenizer;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

fn ckpt() -> Option<PathBuf> {
    let d = dgx_model::default_checkpoint_dir()?;
    d.join("tokenizer.json").exists().then_some(d)
}

/// A mock engine that records what each request asked the engine for.
struct Capture {
    inner: Arc<MockEngine>,
    /// The last request's sampling parameters and whether it carried a token mask.
    last: Mutex<Option<(SamplingParams, bool)>>,
}

impl Engine for Capture {
    fn submit(self: Arc<Self>, req: GenerateRequest) -> anyhow::Result<RequestHandle> {
        *self.last.lock().unwrap() = Some((req.params.clone(), req.grammar.is_some()));
        self.inner.clone().submit(req)
    }
    fn cancel(&self, id: RequestId) {
        self.inner.cancel(id)
    }
    fn running(&self) -> usize {
        self.inner.running()
    }
    fn describe(&self) -> String {
        "capture".into()
    }
    fn healthy(&self) -> bool {
        self.inner.healthy()
    }
    fn kernels(&self) -> Option<String> {
        Some("qwen4 up to 262144 tokens".into())
    }
}

struct Fixture {
    app: axum::Router,
    engine: Arc<Capture>,
}

impl Fixture {
    fn last(&self) -> (SamplingParams, bool) {
        self.engine.last.lock().unwrap().clone().expect("no request reached the engine")
    }
}

/// A server whose mock emits `reply` (then `<|im_end|>`) for every request,
/// behind `api_key` if given.
fn fixture(reply: &str, api_key: Option<&str>) -> Option<Fixture> {
    let d = ckpt()?;
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let ids = tok.encode(reply);
    let mode = MockMode::Script(Arc::new(move |_p: &[u32]| ids.clone()));
    let inner = dgx_server::mock_engine(&tok, mode, Duration::ZERO).unwrap();
    let engine = Arc::new(Capture { inner, last: Mutex::new(None) });
    let state = common::app_state_thinking_off(&d, engine.clone(), "qwen3.8-flash-next", 262_144).unwrap();
    let app = dgx_server::auth::protect(dgx_server::api::router(state), api_key.map(str::to_string));
    Some(Fixture { app, engine })
}

async fn send(app: &axum::Router, req: Request<Body>) -> (StatusCode, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

fn json_of(raw: &str) -> Value {
    serde_json::from_str(raw).unwrap_or_else(|_| json!({"raw": raw}))
}

async fn post_with(app: &axum::Router, path: &str, body: &Value, headers: &[(&str, &str)]) -> (StatusCode, Value) {
    let mut b = Request::post(path).header("content-type", "application/json");
    for (k, v) in headers {
        b = b.header(*k, *v);
    }
    let (s, raw) = send(app, b.body(Body::from(body.to_string())).unwrap()).await;
    (s, json_of(&raw))
}

async fn post(app: &axum::Router, path: &str, body: Value) -> (StatusCode, Value) {
    post_with(app, path, &body, &[]).await
}

async fn get(app: &axum::Router, path: &str, headers: &[(&str, &str)]) -> StatusCode {
    let mut b = Request::get(path);
    for (k, v) in headers {
        b = b.header(*k, *v);
    }
    send(app, b.body(Body::empty()).unwrap()).await.0
}

/// The `data:` payloads of an SSE body, without `[DONE]`.
async fn stream(app: &axum::Router, path: &str, body: Value) -> Vec<Value> {
    let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let (s, raw) = send(app, req).await;
    assert_eq!(s, StatusCode::OK, "{raw}");
    raw.split("\n\n").filter_map(|ev| ev.trim().strip_prefix("data: ")).filter(|j| *j != "[DONE]").map(|j| serde_json::from_str(j).unwrap()).collect()
}

fn user(t: &str) -> Value {
    json!([{"role": "user", "content": t}])
}

// ── 1. API-key auth ──────────────────────────────────────────────────────────

#[tokio::test]
async fn api_key_guards_every_route_but_health() {
    let Some(f) = fixture("ready", Some("s3cret")) else { return eprintln!("no checkpoint; skipped") };
    assert_eq!(get(&f.app, "/health", &[]).await, StatusCode::OK);
    assert_eq!(get(&f.app, "/v1/models", &[]).await, StatusCode::UNAUTHORIZED);
    assert_eq!(get(&f.app, "/metrics", &[]).await, StatusCode::UNAUTHORIZED);
    assert_eq!(get(&f.app, "/v1/models", &[("authorization", "Bearer s3cret")]).await, StatusCode::OK);
    assert_eq!(get(&f.app, "/v1/models", &[("x-api-key", "s3cret")]).await, StatusCode::OK);
    assert_eq!(get(&f.app, "/v1/models", &[("authorization", "Bearer wrong")]).await, StatusCode::UNAUTHORIZED);
    assert_eq!(get(&f.app, "/v1/models", &[("authorization", "Bearer s3cret2")]).await, StatusCode::UNAUTHORIZED);
    // Unknown routes are guarded too (no route discovery without the key).
    assert_eq!(get(&f.app, "/nope", &[]).await, StatusCode::UNAUTHORIZED);

    let body = json!({"messages": user("hi"), "max_tokens": 5});
    let (s, r) = post(&f.app, "/v1/chat/completions", body.clone()).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert_eq!(r["error"]["code"], 401);
    assert!(r["error"]["message"].as_str().unwrap().contains("API key"));
    assert!(!r.to_string().contains("s3cret"), "the key leaked into the error: {r}");
    let (s, _) = post_with(&f.app, "/v1/chat/completions", &body, &[("authorization", "Bearer s3cret")]).await;
    assert_eq!(s, StatusCode::OK);

    // The Anthropic route answers in its own envelope.
    let msg = json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]});
    let (s, r) = post(&f.app, "/v1/messages", msg.clone()).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert_eq!(r["type"], "error");
    assert_eq!(r["error"]["type"], "authentication_error");
    let (s, _) = post_with(&f.app, "/v1/messages", &msg, &[("x-api-key", "s3cret")]).await;
    assert_eq!(s, StatusCode::OK);
}

#[tokio::test]
async fn no_api_key_means_no_auth() {
    let Some(f) = fixture("ready", None) else { return };
    assert_eq!(get(&f.app, "/v1/models", &[]).await, StatusCode::OK);
    let (s, _) = post(&f.app, "/v1/chat/completions", json!({"messages": user("hi"), "max_tokens": 5})).await;
    assert_eq!(s, StatusCode::OK);
}

#[test]
fn api_key_file_is_trimmed_and_wins() {
    use dgx_server::auth::load_api_key;
    let dir = std::env::temp_dir().join(format!("dgx60-key-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("key");
    std::fs::write(&file, "  from-file\n").unwrap();
    assert_eq!(load_api_key(None, None).unwrap(), None);
    assert_eq!(load_api_key(Some("flag".into()), None).unwrap().as_deref(), Some("flag"));
    assert_eq!(load_api_key(None, Some(&file)).unwrap().as_deref(), Some("from-file"));
    assert_eq!(load_api_key(Some("flag".into()), Some(&file)).unwrap().as_deref(), Some("from-file"));
    std::fs::write(&file, "\n").unwrap();
    assert!(load_api_key(None, Some(&file)).is_err(), "an empty key file must fail");
    assert!(load_api_key(None, Some(&dir.join("missing"))).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

// ── 2. unsupported sampling parameters ───────────────────────────────────────

#[tokio::test]
async fn unsupported_parameters_are_400_unless_neutral() {
    let Some(f) = fixture("ready", None) else { return };
    let rejected = [
        ("best_of", json!(2)),
        ("logit_bias", json!({"1234": 5})),
        ("echo", json!(true)),
        ("presence_penalty", json!(0.5)),
        ("frequency_penalty", json!(-1)),
        ("repetition_penalty", json!(1.1)),
    ];
    let neutral = [
        ("best_of", json!(1)),
        ("best_of", json!(null)),
        ("logit_bias", json!({})),
        ("logit_bias", json!(null)),
        ("echo", json!(false)),
        ("presence_penalty", json!(0)),
        ("frequency_penalty", json!(0.0)),
        ("repetition_penalty", json!(1)),
        ("repetition_penalty", json!(null)),
    ];
    for (path, base) in [
        ("/v1/chat/completions", json!({"messages": user("hi"), "max_tokens": 5})),
        ("/v1/completions", json!({"prompt": "hi", "max_tokens": 5})),
    ] {
        for (k, v) in &rejected {
            let mut b = base.clone();
            b[*k] = v.clone();
            let (s, r) = post(&f.app, path, b).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{path} {k}={v}: {r}");
            assert_eq!(r["error"]["message"], format!("{k} is not supported by this server"), "{path}");
            assert_eq!(r["error"]["param"], *k);
        }
        for (k, v) in &neutral {
            let mut b = base.clone();
            b[*k] = v.clone();
            let (s, r) = post(&f.app, path, b).await;
            assert_eq!(s, StatusCode::OK, "{path} {k}={v}: {r}");
        }
    }
    // prompt_logprobs stays a 400.
    let (s, _) = post(&f.app, "/v1/completions", json!({"prompt": "hi", "max_tokens": 5, "prompt_logprobs": 1})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

// ── 3. min_p ─────────────────────────────────────────────────────────────────

#[tokio::test]
async fn min_p_reaches_the_engine() {
    let Some(f) = fixture("ready", None) else { return };
    let (s, _) = post(&f.app, "/v1/chat/completions", json!({"messages": user("hi"), "max_tokens": 5, "min_p": 0.05})).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(f.last().0.min_p, 0.05);
    let (s, _) = post(&f.app, "/v1/completions", json!({"prompt": "hi", "max_tokens": 5, "min_p": 1})).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(f.last().0.min_p, 1.0);
    let (s, _) = post(&f.app, "/v1/chat/completions", json!({"messages": user("hi"), "max_tokens": 5})).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(f.last().0.min_p, 0.0, "min_p defaults to off");
    for bad in [json!(1.5), json!(-0.1), json!("x")] {
        let (s, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("hi"), "max_tokens": 5, "min_p": bad})).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "min_p {bad}");
        assert_eq!(r["error"]["param"], "min_p");
    }
}

// ── 4. min_tokens ────────────────────────────────────────────────────────────

#[tokio::test]
async fn min_tokens_holds_off_eos() {
    let Some(f) = fixture("ready", None) else { return };
    // Without it: "ready" and <|im_end|>, no token mask.
    let (_, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("hi"), "max_tokens": 20})).await;
    assert_eq!(r["usage"]["completion_tokens"], 2);
    assert!(!f.last().1, "a request without min_tokens must carry no mask");
    // With it: the EOS is banned for the first 5 tokens; the mock then emits
    // the first allowed token instead, and the EOS as the 6th.
    let (s, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("hi"), "max_tokens": 20, "min_tokens": 5})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(r["usage"]["completion_tokens"], 6, "{r}");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert!(r["choices"][0]["message"]["content"].as_str().unwrap().starts_with("ready"));
    let (p, masked) = f.last();
    assert_eq!(p.min_tokens, 5);
    assert!(masked, "min_tokens without ignore_eos needs the mask");
    // Completions too.
    let (_, r) = post(&f.app, "/v1/completions", json!({"prompt": "hi", "max_tokens": 20, "min_tokens": 4})).await;
    assert_eq!(r["usage"]["completion_tokens"], 5, "{r}");
    // With ignore_eos no mask is needed: the request decodes unconstrained.
    let (s, _) = post(&f.app, "/v1/chat/completions", json!({"messages": user("hi"), "max_tokens": 8, "min_tokens": 8, "ignore_eos": true})).await;
    assert_eq!(s, StatusCode::OK);
    let (p, masked) = f.last();
    assert_eq!(p.min_tokens, 8);
    assert!(!masked, "ignore_eos with min_tokens must stay unconstrained (decodebench's shape)");
    // min_tokens above max_tokens is a 400.
    let (s, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("hi"), "max_tokens": 4, "min_tokens": 5})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(r["error"]["param"], "min_tokens");
}

#[tokio::test]
async fn min_tokens_holds_off_stop_strings() {
    let Some(f) = fixture("Monday\nTuesday\nWednesday\n", None) else { return };
    let (_, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("days"), "max_tokens": 50, "stop": ["Monday"]})).await;
    // An empty message has null content, not an empty string.
    assert_eq!(r["choices"][0]["message"]["content"], Value::Null, "{r}");
    assert_eq!(r["choices"][0]["stop_reason"], "Monday");
    let (_, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("days"), "max_tokens": 50, "stop": ["Monday"], "min_tokens": 2})).await;
    assert_eq!(r["choices"][0]["message"]["content"], "Monday\nTuesday\nWednesday\n", "{r}");
    // A stop string after min_tokens still ends it.
    let (_, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("days"), "max_tokens": 50, "stop": ["Wednesday"], "min_tokens": 2})).await;
    assert_eq!(r["choices"][0]["message"]["content"], "Monday\nTuesday\n", "{r}");
}

// ── 5. parallel_tool_calls=false ─────────────────────────────────────────────

fn weather_tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
         "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
        {"type": "function", "function": {"name": "read_file", "description": "Read a file from the repository.",
         "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
    ])
}

/// Two calls in one reply, as the model writes them.
const TWO_CALLS: &str = if cfg!(dgx_muse) {
    " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Oslo</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">README.md</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
} else {
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>"
};

#[tokio::test]
async fn parallel_tool_calls_false_allows_one_call() {
    let Some(f) = fixture(TWO_CALLS, None) else { return };
    let calls = |r: &Value| r["choices"][0]["message"]["tool_calls"].as_array().map_or(0, Vec::len);
    for choice in ["auto", "required"] {
        let base = json!({"messages": user("weather and readme"), "tools": weather_tools(), "tool_choice": choice, "max_tokens": 200});
        let (_, r) = post(&f.app, "/v1/chat/completions", base.clone()).await;
        assert_eq!(calls(&r), 2, "{choice}, default: {r}");
        let mut b = base.clone();
        b["parallel_tool_calls"] = json!(true);
        let (_, r) = post(&f.app, "/v1/chat/completions", b).await;
        assert_eq!(calls(&r), 2, "{choice}, parallel_tool_calls true: {r}");
        let mut b = base.clone();
        b["parallel_tool_calls"] = json!(false);
        let (s, r) = post(&f.app, "/v1/chat/completions", b).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(calls(&r), 1, "{choice}, parallel_tool_calls false: {r}");
        assert_eq!(r["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather");
        assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");
    }
    // Without tools the flag changes nothing.
    let (_, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("x"), "parallel_tool_calls": false, "max_tokens": 200})).await;
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert!(!f.last().1);
}

// ── 6. cached tokens in usage ────────────────────────────────────────────────

#[tokio::test]
async fn usage_reports_cached_tokens() {
    let Some(f) = fixture("ready", None) else { return };
    let (_, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("hi"), "max_tokens": 5})).await;
    assert_eq!(r["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    let msg = json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]});
    let (_, r) = post(&f.app, "/v1/messages", msg.clone()).await;
    assert_eq!(r["usage"]["cache_read_input_tokens"], 0, "{r}");
    let prompt = r["usage"]["input_tokens"].as_u64().unwrap();
    f.engine.inner.set_cached_tokens(7);
    let (_, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("hi"), "max_tokens": 5})).await;
    assert_eq!(r["usage"]["prompt_tokens_details"]["cached_tokens"], 7);
    let (_, r) = post(&f.app, "/v1/completions", json!({"prompt": "one two three four five six seven eight nine ten", "max_tokens": 5})).await;
    assert_eq!(r["usage"]["prompt_tokens_details"]["cached_tokens"], 7);
    // Streaming: the usage chunk.
    let evs = stream(&f.app, "/v1/chat/completions", json!({"messages": user("hi"), "max_tokens": 5, "stream": true, "stream_options": {"include_usage": true}})).await;
    let u = evs.iter().find(|e| e.get("usage").is_some_and(|u| !u.is_null())).expect("no usage chunk");
    assert_eq!(u["usage"]["prompt_tokens_details"]["cached_tokens"], 7);
    let evs = stream(&f.app, "/v1/completions", json!({"prompt": "one two three four five six seven eight nine ten", "max_tokens": 5, "stream": true, "stream_options": {"include_usage": true}})).await;
    let u = evs.iter().find(|e| e.get("usage").is_some_and(|u| !u.is_null())).expect("no usage chunk");
    assert_eq!(u["usage"]["prompt_tokens_details"]["cached_tokens"], 7);
    // Anthropic: cache reads split off input_tokens, the sum is the prompt.
    let (_, r) = post(&f.app, "/v1/messages", msg).await;
    assert_eq!(r["usage"]["cache_read_input_tokens"], 7, "{r}");
    assert_eq!(r["usage"]["input_tokens"].as_u64().unwrap() + 7, prompt, "{r}");
}

// ── 7. /health ───────────────────────────────────────────────────────────────

#[tokio::test]
async fn health_follows_the_engine() {
    let Some(f) = fixture("ready", Some("k")) else { return };
    assert_eq!(get(&f.app, "/health", &[]).await, StatusCode::OK);
    f.engine.inner.set_healthy(false);
    assert_eq!(get(&f.app, "/health", &[]).await, StatusCode::SERVICE_UNAVAILABLE);
    f.engine.inner.set_healthy(true);
    assert_eq!(get(&f.app, "/health", &[]).await, StatusCode::OK);
    // The loaded kernels are a header; the body of a healthy answer stays empty.
    let r = f.app.clone().oneshot(Request::get("/health").body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(r.headers()[dgx_server::api::KERNELS_HEADER], "qwen4 up to 262144 tokens");
    assert!(r.into_body().collect().await.unwrap().to_bytes().is_empty());
}

// ── 8. streaming logprobs per chunk ──────────────────────────────────────────

#[tokio::test]
async fn chat_stream_carries_logprobs_per_chunk() {
    let Some(f) = fixture("Monday\nTuesday\nWednesday\n", None) else { return };
    let body = json!({"messages": user("days"), "max_tokens": 50, "stream": true, "logprobs": true, "top_logprobs": 2,
                      "stream_options": {"include_usage": true}});
    let evs = stream(&f.app, "/v1/chat/completions", body).await;
    let mut total = 0;
    let mut content_chunks = 0;
    let (mut content, mut lp_text) = (String::new(), String::new());
    for e in evs.iter().filter(|e| e["choices"].as_array().is_some_and(|c| !c.is_empty())) {
        let c = &e["choices"][0];
        let lps = c["logprobs"]["content"].as_array();
        if let Some(t) = c["delta"]["content"].as_str().filter(|t| !t.is_empty()) {
            content_chunks += 1;
            content.push_str(t);
            let lps = lps.unwrap_or_else(|| panic!("a content chunk without logprobs: {e}"));
            assert!(!lps.is_empty(), "{e}");
            assert_eq!(lps[0]["top_logprobs"].as_array().unwrap().len(), 2);
        }
        for l in lps.into_iter().flatten() {
            lp_text.push_str(l["token"].as_str().unwrap());
        }
        total += lps.map_or(0, Vec::len);
    }
    assert!(content_chunks > 1, "expected several content chunks");
    // The logprob tokens spell the content (then the EOS).
    assert!(lp_text.starts_with(&content), "{lp_text:?} vs {content:?}");
    let usage = evs.iter().find(|e| e.get("usage").is_some_and(|u| !u.is_null())).unwrap();
    // Every token's logprobs arrive exactly once (the EOS's with the final chunk).
    assert_eq!(total as u64, usage["usage"]["completion_tokens"].as_u64().unwrap());
}

#[tokio::test]
async fn completions_stream_carries_logprobs_per_chunk() {
    let Some(f) = fixture("Monday\nTuesday\n", None) else { return };
    let body = json!({"prompt": "days", "max_tokens": 50, "stream": true, "logprobs": 2, "stream_options": {"include_usage": true}});
    let evs = stream(&f.app, "/v1/completions", body).await;
    let mut total = 0;
    for e in evs.iter().filter(|e| e["choices"].as_array().is_some_and(|c| !c.is_empty())) {
        let c = &e["choices"][0];
        let text = c["text"].as_str().unwrap();
        if !text.is_empty() {
            let toks: Vec<&str> = c["logprobs"]["tokens"].as_array().unwrap_or_else(|| panic!("no logprobs: {e}")).iter().map(|t| t.as_str().unwrap()).collect();
            assert_eq!(toks.concat(), text);
            assert_eq!(c["logprobs"]["token_logprobs"].as_array().unwrap().len(), toks.len());
        }
        total += c["logprobs"]["tokens"].as_array().map_or(0, Vec::len);
    }
    let usage = evs.iter().find(|e| e.get("usage").is_some_and(|u| !u.is_null())).unwrap();
    assert_eq!(total as u64, usage["usage"]["completion_tokens"].as_u64().unwrap());
    // Without logprobs the chunks keep null.
    let evs = stream(&f.app, "/v1/completions", json!({"prompt": "days", "max_tokens": 50, "stream": true})).await;
    assert!(evs.iter().all(|e| e["choices"][0]["logprobs"].is_null()));
}
