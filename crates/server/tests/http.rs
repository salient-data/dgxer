//! In-process HTTP tests of the server with scripted mock engines. They need
//! the checkpoint's tokenizer.json, chat_template.jinja and
//! generation_config.json (found as dgx_model::default_checkpoint_dir does);
//! without them each test returns early with a note.
//!
//! The scripts stand in for a model: they test the server's mechanics (stop
//! strings, EOS, the reasoning split, tool-call grammar and parsing,
//! cancellation, 400s), not model quality.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::engine::Engine;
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

/// A server whose mock emits `reply` (encoded with the tokenizer, so
/// `<think>`, `</think>`, `<tool_call>` become their single tokens) for every
/// request.
fn fixture_script(reply: &str) -> Option<Fixture> {
    let d = ckpt()?;
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let ids = tok.encode(reply);
    let mode = MockMode::Script(Arc::new(move |_p: &[u32]| ids.clone()));
    fixture(&d, &tok, mode, 0)
}

fn fixture(d: &std::path::Path, tok: &Tokenizer, mode: MockMode, delay_ms: u64) -> Option<Fixture> {
    let engine = dgx_server::mock_engine(tok, mode, Duration::from_millis(delay_ms)).unwrap();
    let state = dgx_server::app_state(d, engine.clone(), "qwen3.8-flash-next", 262_144).unwrap();
    Some(Fixture { app: dgx_server::api::router(state), engine })
}

async fn post(app: &axum::Router, path: &str, body: Value) -> (StatusCode, Value) {
    let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v = serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({"raw": String::from_utf8_lossy(&bytes)}));
    (status, v)
}

fn user(t: &str) -> Value {
    json!([{"role": "user", "content": t}])
}

#[tokio::test]
async fn eos_ends_with_stop_and_counts_eos() {
    let Some(f) = fixture_script("ready") else { return eprintln!("no checkpoint; skipped") };
    let (s, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("Reply with: ready"), "max_tokens": 50})).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert_eq!(r["choices"][0]["message"]["content"], "ready");
    // "ready" + <|im_end|>: usage counts the EOS token.
    assert_eq!(r["usage"]["completion_tokens"], 2);
}

#[tokio::test]
async fn stop_string_is_excluded() {
    let Some(f) = fixture_script("Monday\nTuesday\nWednesday\nThursday\nFriday\n") else { return };
    let body = json!({"messages": user("days"), "max_tokens": 100, "stop": ["Thursday"]});
    let (_, r) = post(&f.app, "/v1/chat/completions", body).await;
    let c = &r["choices"][0];
    assert_eq!(c["message"]["content"], "Monday\nTuesday\nWednesday\n");
    assert_eq!(c["finish_reason"], "stop");
    assert_eq!(c["stop_reason"], "Thursday");
    assert_eq!(f.engine.running(), 0);
}

#[tokio::test]
async fn thinking_splits_reasoning_and_content() {
    let Some(f) = fixture_script("12 times 13 is 156.\n</think>\n\n156") else { return };
    let on = json!({"messages": user("12*13?"), "chat_template_kwargs": {"enable_thinking": true}});
    let (_, r) = post(&f.app, "/v1/chat/completions", on).await;
    let m = &r["choices"][0]["message"];
    assert_eq!(m["reasoning"], "12 times 13 is 156.\n");
    assert_eq!(m["content"], "\n\n156");
    // Thinking off (the server default): no reasoning split at all.
    let Some(f) = fixture_script("156") else { return };
    let (_, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("12*13?")})).await;
    assert_eq!(r["choices"][0]["message"]["reasoning"], Value::Null);
    assert_eq!(r["choices"][0]["message"]["content"], "156");
}

fn weather_tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
         "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"]}}},
        {"type": "function", "function": {"name": "read_file", "description": "Read a file from the repository.",
         "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                        "max_lines": {"type": "integer"}}, "required": ["path"]}}}
    ])
}

const READ_CALL: &str = "I'll read it.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n<parameter=max_lines>\n20\n</parameter>\n</function>\n</tool_call>";

#[tokio::test]
async fn auto_tool_call_is_parsed_and_typed() {
    let Some(f) = fixture_script(READ_CALL) else { return };
    let body = json!({"messages": user("first 20 lines of src/main.py"), "tools": weather_tools(), "tool_choice": "auto"});
    let (_, r) = post(&f.app, "/v1/chat/completions", body).await;
    let c = &r["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls");
    assert_eq!(c["message"]["content"], "I'll read it.");
    let call = &c["message"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "read_file");
    assert_eq!(call["function"]["arguments"], r#"{"path": "src/main.py", "max_lines": 20}"#);
    assert!(call["id"].as_str().unwrap().starts_with("chatcmpl-tool-"));
    // tool_choice none: markup removed, no calls.
    let body = json!({"messages": user("x"), "tools": weather_tools(), "tool_choice": "none"});
    let (_, r) = post(&f.app, "/v1/chat/completions", body).await;
    assert_eq!(r["choices"][0]["message"]["tool_calls"], json!([]));
    assert_eq!(r["choices"][0]["message"]["content"], "I'll read it.\n\n");
}

#[tokio::test]
async fn named_tool_choice_is_forced_by_the_grammar() {
    // The script says something else entirely; the grammar overrides every
    // token it does not allow, so the reply must still be a get_weather call.
    let Some(d) = ckpt() else { return };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let ids = tok.encode("<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>");
    let f = fixture(&d, &tok, MockMode::Script(Arc::new(move |_| ids.clone())), 0).unwrap();
    let body = json!({"messages": user("weather in Oslo"), "tools": weather_tools(),
                      "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "max_tokens": 100});
    let (_, r) = post(&f.app, "/v1/chat/completions", body).await;
    let c = &r["choices"][0];
    assert_eq!(c["finish_reason"], "stop", "a named tool choice reports stop, as OpenAI does");
    assert_eq!(c["message"]["tool_calls"][0]["function"]["arguments"], r#"{"city": "Oslo", "unit": "celsius"}"#);

    // A script that ignores the schema: the enum still comes out valid.
    let bad = tok.encode("<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=unit>\nkelvin\n</parameter>\n</function>\n</tool_call>");
    let f = fixture(&d, &tok, MockMode::Script(Arc::new(move |_| bad.clone())), 0).unwrap();
    let body = json!({"messages": user("weather"), "tools": weather_tools(),
                      "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "max_tokens": 100});
    let (_, r) = post(&f.app, "/v1/chat/completions", body).await;
    let args: Value = serde_json::from_str(r["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert!(args["unit"] == "celsius" || args["unit"] == "fahrenheit", "{args}");
}

#[tokio::test]
async fn json_schema_response_format_is_enforced() {
    let Some(f) = fixture_script("not json at all") else { return };
    let schema = json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "additionalProperties": false});
    let body = json!({"messages": user("x"), "max_tokens": 40,
                      "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": schema}}});
    let (_, r) = post(&f.app, "/v1/chat/completions", body).await;
    let text = r["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    // The mock fills free positions with the lowest allowed token, so the
    // value may be long; the structure must be valid when it finishes.
    if r["choices"][0]["finish_reason"] == "stop" {
        let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text:?}: {e}"));
        assert!(v["n"].as_f64().is_some_and(|x| x.fract() == 0.0), "{v}");
    } else {
        assert!(text.starts_with("{"), "{text:?}");
    }
}

#[tokio::test]
async fn reasoning_effort_is_validated() {
    let Some(f) = fixture_script("ok") else { return };
    // reasoning_effort is mapped onto the template's low/medium/xhigh
    // (api::template_effort); chat_template_kwargs reach the template as given.
    for (effort, want) in [("low", 200), ("medium", 200), ("xhigh", 200), ("high", 200), ("max", 200), ("minimal", 200), ("bogus", 400), ("none", 200)] {
        let body = json!({"messages": user("hi"), "reasoning_effort": effort, "max_tokens": 4});
        let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
        assert_eq!(s.as_u16(), want, "{effort}: {r}");
        let body = json!({"messages": user("hi"), "max_tokens": 4, "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": effort}});
        let (s, _) = post(&f.app, "/v1/chat/completions", body).await;
        let want_kw = if ["low", "medium", "xhigh"].contains(&effort) { 200 } else { 400 };
        assert_eq!(s.as_u16(), want_kw, "chat_template_kwargs {effort}");
    }
}

#[tokio::test]
async fn logprobs_and_token_ids() {
    let Some(f) = fixture_script("ready") else { return };
    let body = json!({"messages": user("x"), "logprobs": true, "top_logprobs": 3, "return_token_ids": true, "return_tokens_as_token_ids": true});
    let (_, r) = post(&f.app, "/v1/chat/completions", body).await;
    let c = &r["choices"][0];
    let lp = c["logprobs"]["content"].as_array().unwrap();
    assert_eq!(lp.len(), c["token_ids"].as_array().unwrap().len());
    assert_eq!(lp[0]["top_logprobs"].as_array().unwrap().len(), 3);
    assert!(lp[0]["token"].as_str().unwrap().starts_with("token_id:"));
    assert!(r["prompt_token_ids"].is_array());
}

#[tokio::test]
async fn disconnect_cancels_the_request() {
    let Some(d) = ckpt() else { return };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let f = fixture(&d, &tok, MockMode::Echo { eos_after_echo: false }, 5).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = f.app.clone();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let body = json!({"messages": user("Write a very long essay about rivers."), "max_tokens": 100000, "stream": true}).to_string();
    {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}", body.len());
        s.write_all(req.as_bytes()).await.unwrap();
        let mut buf = vec![0u8; 4096];
        let n = s.read(&mut buf).await.unwrap();
        assert!(n > 0);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(f.engine.running(), 1);
    } // socket dropped: the client is gone
    let t0 = std::time::Instant::now();
    while f.engine.running() > 0 && t0.elapsed() < Duration::from_secs(5) {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(f.engine.running(), 0, "request still running {:?} after disconnect", t0.elapsed());
}

/// The role chunk must not precede generation: benchmark clients
/// time prefill to the first SSE chunk carrying `choices`, so an early role
/// chunk reports prefill as instantaneous. With a 300 ms per-token mock delay
/// standing in for prefill, nothing may arrive before the first token.
#[tokio::test]
async fn stream_role_chunk_waits_for_first_token() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let ids = tok.encode("ready");
    let mode = MockMode::Script(Arc::new(move |_p: &[u32]| ids.clone()));
    let f = fixture(&d, &tok, mode, 300).unwrap();
    let body = json!({"messages": user("Reply with: ready"), "max_tokens": 50, "stream": true});
    let req = Request::post("/v1/chat/completions").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let t0 = std::time::Instant::now();
    let mut resp = f.app.clone().oneshot(req).await.unwrap().into_body();
    let mut events: Vec<(Duration, Value)> = Vec::new();
    let mut buf = String::new();
    while let Some(frame) = resp.frame().await {
        let Ok(data) = frame.unwrap().into_data() else { continue };
        buf.push_str(&String::from_utf8_lossy(&data));
        while let Some(i) = buf.find("\n\n") {
            let ev: String = buf.drain(..i + 2).collect();
            if let Some(j) = ev.trim().strip_prefix("data: ").filter(|j| *j != "[DONE]") {
                events.push((t0.elapsed(), serde_json::from_str(j).unwrap()));
            }
        }
    }
    let (t, first) = &events[0];
    assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
    assert!(*t >= Duration::from_millis(250), "role chunk sent after {t:?}, before the first token");
    let roles = events.iter().filter(|(_, e)| e["choices"][0]["delta"].get("role").is_some()).count();
    assert_eq!(roles, 1);
    let text: String = events.iter().filter_map(|(_, e)| e["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(text, "ready");
}

// One request body limit on every route (default 64 MiB, DGX_MAX_BODY_BYTES), with a JSON 413.
#[tokio::test]
async fn chat_accepts_bodies_over_axums_2mb_default() {
    let Some(f) = fixture_script("ok") else { return eprintln!("no checkpoint; skipped") };
    // About 3 MB of JSON: over axum's 2 MB default, so a route on that default would answer 413.
    let big = "word ".repeat(600_000);
    let (s, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user(&big), "max_tokens": 5})).await;
    assert_ne!(s, StatusCode::PAYLOAD_TOO_LARGE, "{r}");
}

#[tokio::test]
async fn bodies_over_the_limit_get_a_json_413_on_every_route() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let engine = dgx_server::mock_engine(&tok, MockMode::Echo { eos_after_echo: true }, Duration::from_millis(0)).unwrap();
    let state = dgx_server::app_state(&d, engine, "qwen3.8-flash-next", 262_144).unwrap();
    let mut st = Arc::try_unwrap(state).ok().expect("fresh state");
    st.cfg.max_body_bytes = 1 << 20;
    let app = dgx_server::api::router(Arc::new(st));
    let big = "word ".repeat(300_000); // about 1.5 MB
    for path in ["/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"] {
        let body = match path {
            "/v1/completions" => json!({"prompt": big, "max_tokens": 1}),
            "/v1/messages" => json!({"model": "m", "max_tokens": 1, "messages": user(&big)}),
            "/v1/responses" => json!({"input": big}),
            _ => json!({"messages": user(&big)}),
        };
        let (s, r) = post(&app, path, body).await;
        assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE, "{path}: {r}");
        assert_eq!(r["error"]["code"], 413, "{path}: {r}");
        assert!(r["error"]["message"].as_str().unwrap().contains("1048576 bytes"), "{path}: {r}");
    }
}

/// A token that decodes, alone, to an incomplete UTF-8 sequence (a byte fragment).
fn fragment_token(tok: &Tokenizer) -> u32 {
    (0..tok.vocab_size()).find(|&i| tok.decode(&[i]).ends_with('\u{FFFD}')).expect("a byte-fragment token")
}

/// RC47 items 2/10 (the kit's single-stream step): a max_tokens 1 completion whose one token
/// is a byte fragment returns text (the fragment, decoded lossily to U+FFFD), not "", both
/// non-streaming and streaming. Before the fix the detokenizer held the bytes and they were lost.
#[tokio::test]
async fn completion_flushes_a_held_fragment() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let frag = fragment_token(&tok);
    let mode = MockMode::Script(Arc::new(move |_p: &[u32]| vec![frag]));
    let f = fixture(&d, &tok, mode, 0).unwrap();
    let (s, r) = post(&f.app, "/v1/completions", json!({"prompt": "Hello there, friend", "max_tokens": 1, "temperature": 0})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(r["choices"][0]["text"], "\u{FFFD}", "{r}");
    assert_eq!(r["usage"]["completion_tokens"], 1, "{r}");
    let body = json!({"prompt": "Hello there, friend", "max_tokens": 1, "temperature": 0, "stream": true, "stream_options": {"include_usage": true}});
    let req = Request::post("/v1/completions").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let bytes = f.app.clone().oneshot(req).await.unwrap().into_body().collect().await.unwrap().to_bytes();
    let text: String = String::from_utf8_lossy(&bytes)
        .split("\n\n")
        .filter_map(|e| e.trim().strip_prefix("data: ").filter(|j| *j != "[DONE]").map(|j| serde_json::from_str::<Value>(j).unwrap()))
        .filter_map(|e| e["choices"].get(0).and_then(|c| c["text"].as_str()).map(str::to_string))
        .collect();
    assert_eq!(text, "\u{FFFD}", "streamed text");
}

/// RC47 item 3: a 1-token prompt is served (200 and the scripted text), in both modes; an
/// empty prompt is a 400 (param "prompt") before any streaming.
#[tokio::test]
async fn one_token_prompt_is_served() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let reply = tok.encode(" ripe and yellow");
    let f = fixture(&d, &tok, MockMode::Script(Arc::new(move |_p: &[u32]| reply.clone())), 0).unwrap();
    let one = tok.encode(" banana");
    assert_eq!(one.len(), 1, "the test prompt must be one token");
    let (s, r) = post(&f.app, "/v1/completions", json!({"prompt": one, "max_tokens": 8})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(r["choices"][0]["text"], " ripe and yellow", "{r}");
    let body = json!({"prompt": one, "max_tokens": 8, "stream": true});
    let req = Request::post("/v1/completions").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let resp = f.app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text: String = String::from_utf8_lossy(&bytes)
        .split("\n\n")
        .filter_map(|e| e.trim().strip_prefix("data: ").filter(|j| *j != "[DONE]").map(|j| serde_json::from_str::<Value>(j).unwrap()))
        .filter_map(|e| e["choices"].get(0).and_then(|c| c["text"].as_str()).map(str::to_string))
        .collect();
    assert_eq!(text, " ripe and yellow", "streamed text");
    for stream in [false, true] {
        let (s, r) = post(&f.app, "/v1/completions", json!({"prompt": Vec::<u32>::new(), "max_tokens": 8, "stream": stream})).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "empty prompt, stream {stream}: {r}");
        assert_eq!(r["error"]["param"], "prompt", "empty prompt, stream {stream}: {r}");
    }
}
