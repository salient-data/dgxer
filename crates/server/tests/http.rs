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

/// The calls' names, the visible text and the finish reason of a chat reply, streamed or not.
async fn chat_calls(app: &axum::Router, mut body: Value, stream: bool) -> (Vec<String>, String, String) {
    body["stream"] = json!(stream);
    let (s, r) = post(app, "/v1/chat/completions", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let parts: Vec<Value> = if stream {
        let raw = r["raw"].as_str().unwrap();
        raw.split("\n\n").filter_map(|e| e.trim().strip_prefix("data: ").filter(|j| *j != "[DONE]")).map(|j| serde_json::from_str(j).unwrap()).collect()
    } else {
        vec![r]
    };
    let (mut names, mut text, mut finish) = (Vec::new(), String::new(), String::new());
    for c in parts.iter().filter_map(|p| p["choices"].get(0)) {
        let m = if stream { &c["delta"] } else { &c["message"] };
        names.extend(m["tool_calls"].as_array().into_iter().flatten().map(|t| t["function"]["name"].as_str().unwrap().to_string()));
        text.push_str(m["content"].as_str().unwrap_or(""));
        finish = c["finish_reason"].as_str().unwrap_or(&finish).to_string();
    }
    (names, text, finish)
}

/// A reply that ends inside a tool's name, at every token limit, by the end token or by a stop string, gives no call
/// with the shortened name on any route, and "tool_calls" is never the finish reason of a reply without a call.
#[tokio::test]
async fn a_shortened_tool_name_is_never_a_call() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let whole = tok.encode(READ_CALL).len();
    assert!(tok.encode("read_file").len() > 1, "no token limit can cut the name");
    let f = fixture_script(READ_CALL).unwrap();
    let ask = json!({"messages": user("x"), "tools": weather_tools()});
    let read = &weather_tools()[1]["function"];
    for n in 1..=whole {
        for stream in [false, true] {
            let mut body = ask.clone();
            body["max_tokens"] = json!(n);
            let (names, text, finish) = chat_calls(&f.app, body, stream).await;
            assert!(names.iter().all(|c| c == "read_file") && names.len() <= 1, "limit {n}, stream {stream}: {names:?}");
            assert_eq!(finish, "length", "limit {n}, stream {stream}");
            assert!("I'll read it.\n\n".starts_with(&text), "limit {n}, stream {stream}: {text:?}");
        }
        let body = json!({"model": "m", "max_tokens": n, "messages": user("x"),
                          "tools": [{"name": "read_file", "input_schema": read["parameters"]}]});
        let (s, r) = post(&f.app, "/v1/messages", body).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        assert!(r["content"].as_array().unwrap().iter().all(|b| b["type"] != "tool_use" || b["name"] == "read_file"), "limit {n}: {r}");
        assert_eq!(r["stop_reason"], "max_tokens", "limit {n}: {r}");
        let body = json!({"input": "x", "max_output_tokens": n,
                          "tools": [{"type": "function", "name": "read_file", "parameters": read["parameters"]}]});
        let (s, r) = post(&f.app, "/v1/responses", body).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        assert!(r["output"].as_array().unwrap().iter().all(|b| b["type"] != "function_call" || b["name"] == "read_file"), "limit {n}: {r}");
        assert_eq!(r["status"], "incomplete", "limit {n}: {r}");
    }
    let cut = fixture_script("I'll read it.\n\n<tool_call>\n<function=read").unwrap();
    let mut stopped = ask.clone();
    stopped["stop"] = json!(["_file"]);
    for (what, app, body) in [("end token", &cut.app, ask), ("stop string", &f.app, stopped)] {
        for stream in [false, true] {
            let got = chat_calls(app, body.clone(), stream).await;
            assert_eq!(got, (vec![], "I'll read it.\n\n".to_string(), "stop".to_string()), "{what}, stream {stream}");
        }
    }
    // Nothing before the call: an empty reply, not an error.
    let bare = fixture_script("<tool_call>\n<function=read").unwrap();
    for stream in [false, true] {
        let got = chat_calls(&bare.app, json!({"messages": user("x"), "tools": weather_tools()}), stream).await;
        assert_eq!(got, (vec![], String::new(), "stop".to_string()), "stream {stream}");
    }
}

/// A stop string that ends the reply inside a tool call is the reason for its end: a client that reads "tool_calls" or
/// "tool_use" would run a call whose last parameter is missing. A stop string after a whole call changes nothing, and that
/// includes "</tool_call>", which agents send. "</function>" itself counts as inside: the call was never closed.
#[tokio::test]
async fn a_stop_string_inside_a_tool_call_is_not_a_tool_call_ending() {
    let Some(f) = fixture_script(&format!("{READ_CALL}\nDONE")) else { return eprintln!("no checkpoint; skipped") };
    let read = &weather_tools()[1]["function"];
    for (stop, cut) in [("main.py", true), ("20", true), ("</function>", true), ("</tool_call>", false), ("DONE", false)] {
        for stream in [false, true] {
            let body = json!({"messages": user("x"), "tools": weather_tools(), "stop": [stop]});
            let (names, _, finish) = chat_calls(&f.app, body, stream).await;
            assert_eq!(names, ["read_file"], "stop {stop:?}, stream {stream}");
            assert_eq!(finish, if cut { "stop" } else { "tool_calls" }, "stop {stop:?}, stream {stream}");
            let body = json!({"model": "m", "max_tokens": 200, "messages": user("x"), "stop_sequences": [stop], "stream": stream,
                              "tools": [{"name": "read_file", "input_schema": read["parameters"]}]});
            let (s, r) = post(&f.app, "/v1/messages", body).await;
            assert_eq!(s, StatusCode::OK, "{r}");
            let end = if stream {
                let raw = r["raw"].as_str().unwrap();
                raw.lines().filter_map(|l| l.strip_prefix("data: ")).map(|j| serde_json::from_str::<Value>(j).unwrap()).find(|e| e["type"] == "message_delta").unwrap()["delta"].clone()
            } else {
                r
            };
            let want = if cut { (json!("stop_sequence"), json!(stop)) } else { (json!("tool_use"), Value::Null) };
            assert_eq!((end["stop_reason"].clone(), end["stop_sequence"].clone()), want, "stop {stop:?}, stream {stream}");
        }
    }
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
async fn an_over_limit_grammar_is_a_400_that_says_how_to_fix_it() {
    // A reference chain one past the limit (a chain of rules: start, then r0 -> r1 -> ...; 1,000 rules
    // aborted the server before the limit) and a 65-level schema are refused before compiling, with the limit and the
    // fix in the message.
    let Some(f) = fixture_script("ok") else { return };
    let n = dgx_server::grammar::limits::LARK_MAX_CHAIN;
    let alts: Vec<String> = (0..n).map(|i| format!("r{i}")).collect();
    let defs: Vec<String> = (0..n).map(|i| format!("r{i}: \"w{i}\" r{}?", (i + 1) % n)).collect();
    let lark = format!("start: {}\n{}\n", alts.join(" | "), defs.join("\n"));
    let body = json!({"messages": user("x"), "max_tokens": 4, "structured_outputs": {"grammar": lark}});
    let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    let m = r["error"]["message"].as_str().unwrap_or_default();
    assert!(m.contains(&format!("chain is {} levels deep", n + 1)) && m.contains(&format!("the limit is {n}")) && m.contains("item+"), "{m}");
    let mut schema = json!({"type": "integer"});
    for _ in 0..64 {
        schema = json!({"type": "array", "items": schema});
    }
    let body = json!({"messages": user("x"), "max_tokens": 4,
                      "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": schema}}});
    let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    let m = r["error"]["message"].as_str().unwrap_or_default();
    assert!(m.contains("nests 65 levels deep") && m.contains("the limit is 64"), "{m}");
}

#[tokio::test]
async fn a_grammar_that_fails_while_generating_is_an_error_not_a_short_reply() {
    // It compiles, then has more than llguidance's 2,000 items in a parser row once a token is read: the engine must
    // end the request with an error, never with a cut reply that looks done. The grammar is the client's, so the status
    // is 400, as for one that does not compile: a client that retries on a 5xx would send the same grammar again.
    let Some(f) = fixture_script("ok") else { return };
    let n = 2_500;
    let alts: Vec<String> = (0..n).map(|i| format!("q{i}")).collect();
    let defs: Vec<String> = (0..n).map(|i| format!("q{i}: \"v{i}\"")).collect();
    let lark = format!("start: {}\n{}\n", alts.join(" | "), defs.join("\n"));
    let mut body = json!({"messages": user("x"), "max_tokens": 8, "structured_outputs": {"grammar": lark}});
    let (s, r) = post(&f.app, "/v1/chat/completions", body.clone()).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert_eq!((&r["error"]["type"], &r["error"]["code"]), (&json!("BadRequestError"), &json!(400)), "{r}");
    assert!(r["error"]["message"].as_str().is_some_and(|m| m.contains("grammar")), "{r}");
    body["stream"] = json!(true);
    let (_, r) = post(&f.app, "/v1/chat/completions", body).await;
    let raw = r["raw"].as_str().map(str::to_string).unwrap_or_else(|| r.to_string());
    assert!(raw.contains("\"error\"") && raw.contains("grammar") && !raw.contains("\"finish_reason\":\"stop\""), "{raw}");
    assert!(raw.contains("\"code\":400"), "{raw}");
}

/// A body that is not valid JSON, or not sent as JSON, gets the JSON error envelope on every POST route.
#[tokio::test]
async fn a_body_that_is_not_json_gets_the_error_envelope_on_every_route() {
    let Some(f) = fixture_script("ok") else { return };
    let mut faults = Vec::new();
    for path in ["/v1/chat/completions", "/v1/completions", "/tokenize", "/detokenize", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens"] {
        for (body, says) in [("{\"messages\": [{\"role\": \"user\", \"content\": \"cut", "EOF while parsing a string"), ("", "EOF while parsing a value")] {
            let req = axum::http::Request::post(path).header("content-type", "application/json").body(axum::body::Body::from(body)).unwrap();
            let res = tower::ServiceExt::oneshot(f.app.clone(), req).await.unwrap();
            let status = res.status();
            let text = String::from_utf8(axum::body::to_bytes(res.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();
            let message = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["error"]["message"].as_str().map(str::to_string));
            if status != StatusCode::BAD_REQUEST || !message.is_some_and(|m| m.contains(says)) {
                faults.push(format!("{path} {body:?}: {status} {text}"));
            }
        }
    }
    // The OpenAI routes ask for the JSON content type; the refusal is JSON too.
    let req = axum::http::Request::post("/v1/completions").header("content-type", "text/plain").body(axum::body::Body::from("{}")).unwrap();
    let res = tower::ServiceExt::oneshot(f.app.clone(), req).await.unwrap();
    let status = res.status();
    let text = String::from_utf8(axum::body::to_bytes(res.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();
    let code = serde_json::from_str::<Value>(&text).ok().map(|v| v["error"]["code"].clone());
    if status != StatusCode::UNSUPPORTED_MEDIA_TYPE || code != Some(json!(415)) {
        faults.push(format!("text/plain: {status} {text}"));
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

#[tokio::test]
async fn a_grammar_at_the_chain_limit_is_served() {
    // The deepest chain the limit allows (start plus LARK_MAX_CHAIN - 1 rules) compiles on the compile thread
    // and its masks run on the engine's side; before the limit a 1,000-rule chain aborted the process.
    let Some(f) = fixture_script("ok") else { return };
    // entered from r0 alone: a start naming every rule is over llguidance's 2,000 items per parser row at the first mask
    let n = dgx_server::grammar::limits::LARK_MAX_CHAIN - 1;
    let defs: Vec<String> = (0..n).map(|i| format!("r{i}: \"w{i}\" r{}?", (i + 1) % n)).collect();
    let lark = format!("start: r0\n{}\n", defs.join("\n"));
    let body = json!({"messages": user("x"), "max_tokens": 8, "structured_outputs": {"grammar": lark}});
    let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(r["choices"][0]["message"]["content"].as_str().is_some_and(|t| t.starts_with('w')), "{r}");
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

/// /v1/completions logprobs honour return_tokens_as_token_ids, as the chat route does
/// ("token_id:<id>" for the sampled token and each top entry); without it they stay decoded text.
#[tokio::test]
async fn completion_logprobs_return_tokens_as_token_ids() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let reply = tok.encode(" ripe and yellow");
    let want = reply.clone();
    let f = fixture(&d, &tok, MockMode::Script(Arc::new(move |_p: &[u32]| reply.clone())), 0).unwrap();
    let ids = json!({"prompt": "Bananas are", "max_tokens": 8, "temperature": 0, "logprobs": 1, "return_tokens_as_token_ids": true});
    let (s, r) = post(&f.app, "/v1/completions", ids).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let lp = &r["choices"][0]["logprobs"];
    let toks: Vec<&str> = lp["tokens"].as_array().unwrap().iter().map(|t| t.as_str().unwrap()).collect();
    assert!(toks.len() >= want.len(), "{r}");
    let expect: Vec<String> = want.iter().map(|i| format!("token_id:{i}")).collect();
    assert_eq!(toks[..want.len()], expect.iter().map(String::as_str).collect::<Vec<_>>()[..], "{r}");
    for top in lp["top_logprobs"].as_array().unwrap() {
        assert!(top.as_object().unwrap().keys().all(|k| k.starts_with("token_id:")), "{r}");
    }
    // Default: decoded text, unchanged.
    let (s, r) = post(&f.app, "/v1/completions", json!({"prompt": "Bananas are", "max_tokens": 8, "temperature": 0, "logprobs": 1})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let first = r["choices"][0]["logprobs"]["tokens"][0].as_str().unwrap().to_string();
    assert_eq!(first, tok.decode(&want[..1]), "{r}");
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

/// `base` with the fields of the object `extra` added.
fn merged(mut base: Value, extra: Value) -> Value {
    for (k, v) in extra.as_object().unwrap() {
        base[k.as_str()] = v.clone();
    }
    base
}

/// Integer-valued request fields are checked in the width they were sent in: a bad value is an HTTP 400
/// naming the field and the value, never narrowed, treated as omitted, or dropped (audit item 3).
/// Each case is `(field, value, accepted)`; both OpenAI routes share the parser, so both run every case.
#[tokio::test]
async fn integer_fields_are_validated_in_their_own_width() {
    let Some(f) = fixture_script("ok") else { return eprintln!("no checkpoint; skipped") };
    let big = json!(4294967297u64);
    let huge = json!(1e30);
    let not_int = json!(1.5);
    let text = |s: &str| json!(s);
    #[rustfmt::skip]
    let cases: Vec<(&str, Value, bool)> = vec![
        ("max_tokens", Value::Null, true), ("max_tokens", json!(1), true), ("max_tokens", json!(0), false),
        ("max_tokens", json!(-1), false), ("max_tokens", not_int.clone(), false), ("max_tokens", text("10"), false),
        ("max_tokens", big.clone(), false), ("max_tokens", huge.clone(), false),
        ("max_completion_tokens", Value::Null, true), ("max_completion_tokens", json!(1), true), ("max_completion_tokens", json!(0), false),
        ("max_completion_tokens", json!(-1), false), ("max_completion_tokens", not_int.clone(), false), ("max_completion_tokens", text("10"), false),
        ("max_completion_tokens", big.clone(), false), ("max_completion_tokens", huge.clone(), false),
        ("top_logprobs", Value::Null, true), ("top_logprobs", json!(0), true), ("top_logprobs", json!(1), true), ("top_logprobs", json!(20), true),
        ("top_logprobs", json!(21), false), ("top_logprobs", json!(-1), false), ("top_logprobs", not_int.clone(), false),
        ("top_logprobs", text("3"), false), ("top_logprobs", big.clone(), false), ("top_logprobs", huge.clone(), false),
        ("top_k", Value::Null, true), ("top_k", json!(0), true), ("top_k", json!(1), true), ("top_k", json!(-1), true),
        ("top_k", json!(-2), false), ("top_k", not_int.clone(), false), ("top_k", text("5"), false),
        ("top_k", big.clone(), false), ("top_k", huge.clone(), false),
        ("seed", Value::Null, true), ("seed", json!(0), true), ("seed", json!(1), true), ("seed", big.clone(), true),
        ("seed", json!(-1), false), ("seed", not_int.clone(), false), ("seed", text("7"), false), ("seed", huge.clone(), false),
        ("n", Value::Null, true), ("n", json!(1), true), ("n", json!(0), false), ("n", json!(2), false), ("n", json!(-1), false),
        ("n", not_int.clone(), false), ("n", text("1"), false), ("n", big.clone(), false), ("n", huge.clone(), false),
        ("stop_token_ids", Value::Null, true), ("stop_token_ids", json!([]), true), ("stop_token_ids", json!([0]), true),
        ("stop_token_ids", json!([1]), true), ("stop_token_ids", json!([-1]), false), ("stop_token_ids", json!([1.5]), false),
        ("stop_token_ids", json!(["1"]), false), ("stop_token_ids", json!([4294967297u64]), false), ("stop_token_ids", json!([1e30]), false),
        ("stop_token_ids", json!(5), false), ("stop_token_ids", json!("x"), false),
        ("logprobs", Value::Null, true), ("logprobs", json!(false), true), ("logprobs", json!(0), true), ("logprobs", json!(1), true),
        ("logprobs", json!(21), false), ("logprobs", json!(-1), false), ("logprobs", not_int.clone(), false),
        ("logprobs", text("1"), false), ("logprobs", big.clone(), false), ("logprobs", huge.clone(), false),
    ];
    for path in ["/v1/chat/completions", "/v1/completions"] {
        let base = if path == "/v1/completions" { json!({"prompt": "hi"}) } else { json!({"messages": user("hi")}) };
        for (field, value, ok) in &cases {
            let mut body = base.clone();
            body[*field] = value.clone();
            let (s, r) = post(&f.app, path, body).await;
            if *ok {
                assert_eq!(s, StatusCode::OK, "{path} {field}={value} should be accepted: {r}");
                continue;
            }
            assert_eq!(s, StatusCode::BAD_REQUEST, "{path} {field}={value} should be a 400: {r}");
            let msg = r["error"]["message"].as_str().unwrap_or_default();
            assert_eq!(r["error"]["param"], *field, "{path} {field}={value}: {r}");
            assert!(msg.contains(field), "the message names the field: {r}");
            let shown = match value {
                Value::Array(a) if a.len() == 1 => a[0].to_string(),
                v => v.to_string(),
            };
            assert!(msg.contains(&shown), "the message shows the bad value {shown}: {r}");
        }
    }
}

/// The 400 comes before any stream starts, and also for the fields checked after narrowing before.
#[tokio::test]
async fn bad_integer_fields_are_a_400_when_streaming_too() {
    let Some(f) = fixture_script("ok") else { return eprintln!("no checkpoint; skipped") };
    for extra in [json!({"max_tokens": 0}), json!({"max_tokens": -5}), json!({"top_k": 4294967297u64}), json!({"seed": -1})] {
        let (s, r) = post(&f.app, "/v1/chat/completions", merged(json!({"messages": user("hi"), "stream": true}), extra.clone())).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{extra}: {r}");
        let (s, r) = post(&f.app, "/v1/completions", merged(json!({"prompt": "hi", "stream": true}), extra.clone())).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{extra}: {r}");
    }
    // top_logprobs with logprobs on: 4294967297 used to narrow to 1 before the <= 20 check.
    let body = json!({"messages": user("hi"), "logprobs": true, "top_logprobs": 4294967297u64});
    let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("top_logprobs"), "{r}");
}

/// max_tokens 0 is refused ("at least 1") on the OpenAI routes, as the Anthropic and Responses routes already do.
#[tokio::test]
async fn max_tokens_zero_is_refused_on_every_route() {
    let Some(f) = fixture_script("ok") else { return eprintln!("no checkpoint; skipped") };
    let (s, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("hi"), "max_tokens": 0})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("at least 1"), "{r}");
    let (s, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("hi"), "max_completion_tokens": 0})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert_eq!(r["error"]["param"], "max_completion_tokens", "{r}");
    // The other routes' own 400s, unchanged.
    let (s, r) = post(&f.app, "/v1/messages", json!({"model": "m", "max_tokens": 0, "messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().starts_with("max_tokens: must be an integer of at least 1"), "{r}");
    let (s, r) = post(&f.app, "/v1/responses", json!({"input": "hi", "max_output_tokens": 0})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("max_output_tokens must be an integer of at least 1"), "{r}");
    // 1 is the smallest request, and it yields one token.
    let (s, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("hi"), "max_tokens": 1})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(r["usage"]["completion_tokens"], 1, "{r}");
}

/// A JSON null for one alias must not hide the other: max_completion_tokens null with max_tokens 3 limits to 3;
/// with both set, max_completion_tokens still wins (unchanged).
#[tokio::test]
async fn null_alias_does_not_hide_max_tokens() {
    let Some(f) = fixture_script(&"word ".repeat(30)) else { return eprintln!("no checkpoint; skipped") };
    let body = json!({"messages": user("hi"), "max_completion_tokens": null, "max_tokens": 3});
    let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(r["usage"]["completion_tokens"], 3, "{r}");
    assert_eq!(r["choices"][0]["finish_reason"], "length", "{r}");
    let body = json!({"messages": user("hi"), "max_completion_tokens": 2, "max_tokens": 5});
    let (_, r) = post(&f.app, "/v1/chat/completions", body).await;
    assert_eq!(r["usage"]["completion_tokens"], 2, "{r}");
    let (s, r) = post(&f.app, "/v1/completions", json!({"prompt": "hi", "max_completion_tokens": null, "max_tokens": 3})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(r["usage"]["completion_tokens"], 3, "{r}");
    // A bad alias is refused even when the other one is valid.
    let body = json!({"messages": user("hi"), "max_completion_tokens": 0, "max_tokens": 5});
    let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
}

/// Streams a chat request and returns every logprobs entry of every chunk, in order, and the raw body text.
async fn stream_logprob_entries(app: &axum::Router, body: Value) -> (Vec<Value>, String) {
    let req = Request::post("/v1/chat/completions").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8_lossy(&bytes).to_string();
    let mut entries = Vec::new();
    for e in text.split("\n\n").filter_map(|e| e.trim().strip_prefix("data: ").filter(|j| *j != "[DONE]").map(|j| serde_json::from_str::<Value>(j).unwrap())) {
        if let Some(c) = e["choices"].get(0).and_then(|c| c["logprobs"]["content"].as_array()) {
            entries.extend(c.iter().cloned());
        }
    }
    (entries, text)
}

/// A streamed chat response with `include_reasoning: false` and logprobs on carries no logprobs entry for a
/// hidden reasoning token, and none of the hidden text in any `top_logprobs`. Before the fix the logprobs of the
/// tokens in a chunk with an empty delta (every hidden token, and the `</think>` token) were held and sent with the
/// next visible chunk, entry by entry, with the hidden token's text and its alternatives.
/// The mock's alternatives of a token are the ids after it, so the expected entries can be written out exactly.
#[tokio::test]
async fn streamed_logprobs_leave_out_hidden_reasoning() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let hidden_text = "SECRETWORD is the hidden reasoning.\n";
    let mut hidden: Vec<u32> = tok.encode(hidden_text);
    let close = tok.encode("</think>");
    assert_eq!(close.len(), 1, "</think> is one token");
    hidden.extend(&close);
    let mut visible: Vec<u32> = tok.encode("\n\nThe answer is 156.");
    let script: Vec<u32> = hidden.iter().chain(&visible).copied().collect();
    // The mock ends every script with the end-of-turn token, which has an entry like any other.
    visible.push(tok.im_end);
    let f = fixture(&d, &tok, MockMode::Script(Arc::new(move |_p: &[u32]| script.clone())), 0).unwrap();
    let k = 3u32;
    let body = |include: bool| {
        json!({"messages": user("12*13?"), "stream": true, "max_tokens": 200, "logprobs": true, "top_logprobs": k,
               "include_reasoning": include, "chat_template_kwargs": {"enable_thinking": true}})
    };
    // What the mock reports for a sampled id: the id, then the next ids.
    let entry = |id: u32| {
        let tops: Vec<String> = (0..k).map(|i| tok.decode(&[if i == 0 { id } else { (id + i) % 248_000 }])).collect();
        (tok.decode(&[id]), tops)
    };
    let seen = |entries: &[Value]| -> Vec<(String, Vec<String>)> {
        entries
            .iter()
            .map(|e| {
                let tops = e["top_logprobs"].as_array().unwrap().iter().map(|t| t["token"].as_str().unwrap().to_string()).collect();
                (e["token"].as_str().unwrap().to_string(), tops)
            })
            .collect()
    };

    let (entries, text) = stream_logprob_entries(&f.app, body(false)).await;
    assert!(!text.contains("\"reasoning\""), "reasoning is hidden: {text}");
    let want: Vec<_> = visible.iter().map(|&id| entry(id)).collect();
    assert_eq!(seen(&entries), want, "exactly the visible tokens have entries, with their own alternatives");
    // The same request with reasoning shown has an entry for every token, hidden ones first: the check above
    // separates the two cases.
    let (entries, text) = stream_logprob_entries(&f.app, body(true)).await;
    assert!(text.contains("\"reasoning\""), "reasoning shown: {text}");
    let want: Vec<_> = hidden.iter().chain(&visible).map(|&id| entry(id)).collect();
    assert_eq!(seen(&entries), want, "reasoning shown: an entry for every token");
}

/// What a chat response carries, streamed or not: the logprobs entries in order, the body text, the content and
/// reasoning text, and the finish reason.
struct ChatReply {
    entries: Vec<Value>,
    raw: String,
    content: String,
    reasoning: String,
    finish: Value,
}

/// Sends a chat request (streamed when `body["stream"]` is true) and gathers its [`ChatReply`].
async fn chat_once(app: &axum::Router, body: Value, tag: &str) -> ChatReply {
    if body["stream"] == json!(true) {
        let req = Request::post("/v1/chat/completions").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
        let bytes = app.clone().oneshot(req).await.unwrap().into_body().collect().await.unwrap().to_bytes();
        let raw = String::from_utf8_lossy(&bytes).to_string();
        let mut r = ChatReply { entries: Vec::new(), raw: raw.clone(), content: String::new(), reasoning: String::new(), finish: Value::Null };
        for e in raw.split("\n\n").filter_map(|e| e.trim().strip_prefix("data: ").filter(|j| *j != "[DONE]").map(|j| serde_json::from_str::<Value>(j).unwrap())) {
            let c = &e["choices"][0];
            r.entries.extend(c["logprobs"]["content"].as_array().cloned().unwrap_or_default());
            r.content.push_str(c["delta"]["content"].as_str().unwrap_or(""));
            r.reasoning.push_str(c["delta"]["reasoning"].as_str().unwrap_or(""));
            if !c["finish_reason"].is_null() {
                r.finish = c["finish_reason"].clone();
            }
        }
        r
    } else {
        let (s, v) = post(app, "/v1/chat/completions", body).await;
        assert_eq!(s, StatusCode::OK, "{tag}: {v}");
        let c = &v["choices"][0];
        ChatReply {
            entries: c["logprobs"]["content"].as_array().cloned().unwrap_or_default(),
            raw: v.to_string(),
            content: c["message"]["content"].as_str().unwrap_or("").to_string(),
            reasoning: c["message"]["reasoning"].as_str().unwrap_or("").to_string(),
            finish: c["finish_reason"].clone(),
        }
    }
}

/// An entry as (token text, top-alternative texts), the part of it the mock makes predictable.
fn entry_texts(entries: &[Value]) -> Vec<(String, Vec<String>)> {
    entries
        .iter()
        .map(|e| (e["token"].as_str().unwrap().to_string(), e["top_logprobs"].as_array().unwrap().iter().map(|t| t["token"].as_str().unwrap().to_string()).collect()))
        .collect()
}

/// The mock's entry for a sampled id: the id, then the next ids as alternatives.
fn mock_entry(tok: &Tokenizer, id: u32, k: u32) -> (String, Vec<String>) {
    (tok.decode(&[id]), (0..k).map(|i| tok.decode(&[if i == 0 { id } else { (id + i) % 248_000 }])).collect())
}

/// Streaming and non-streaming, `include_reasoning` on and off, logprobs on and off, with a scripted reasoning and
/// answer. With `include_reasoning` false, no reasoning token's text is anywhere in the response: not in the
/// content, not in a logprobs entry, not in a `top_logprobs` alternative. The non-streaming response then carries
/// the answer tokens' logprobs (earlier releases sent none), and they are identical to the streamed ones, field by field.
#[tokio::test]
async fn hidden_reasoning_is_nowhere_in_the_response_and_logprobs_match_across_modes() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let mut hidden: Vec<u32> = tok.encode("SECRETWORD is the hidden reasoning.\n");
    hidden.extend(tok.encode("</think>"));
    let mut visible: Vec<u32> = tok.encode("\n\nThe answer is 156.");
    let script: Vec<u32> = hidden.iter().chain(&visible).copied().collect();
    visible.push(tok.im_end);
    let f = fixture(&d, &tok, MockMode::Script(Arc::new(move |_p: &[u32]| script.clone())), 0).unwrap();
    let k = 3u32;
    // Strings only a hidden token (or its alternatives) can produce: not the text of a visible token or alternative.
    let shown: std::collections::HashSet<String> = visible.iter().flat_map(|&v| mock_entry(&tok, v, k).1).collect();
    let forbidden: Vec<String> = hidden.iter().map(|&h| tok.decode(&[h])).filter(|s| !s.trim().is_empty() && !shown.contains(s)).collect();
    assert!(forbidden.len() >= 2, "the script has hidden-only token texts: {forbidden:?}");
    let want_entries: Vec<_> = visible.iter().map(|&id| mock_entry(&tok, id, k)).collect();
    let all_entries: Vec<_> = hidden.iter().chain(&visible).map(|&id| mock_entry(&tok, id, k)).collect();
    let visible_text = "\n\nThe answer is 156.";

    let mut kept: Vec<(bool, Vec<Value>)> = Vec::new(); // (stream, entries) with include_reasoning false, logprobs on
    for stream in [false, true] {
        for include in [false, true] {
            for logprobs in [false, true] {
                let mut body = json!({"messages": user("12*13?"), "max_tokens": 200, "stream": stream, "include_reasoning": include,
                                      "chat_template_kwargs": {"enable_thinking": true}});
                if logprobs {
                    body["logprobs"] = json!(true);
                    body["top_logprobs"] = json!(k);
                }
                let tag = format!("stream {stream}, include_reasoning {include}, logprobs {logprobs}");
                let r = chat_once(&f.app, body, &tag).await;
                assert_eq!(r.content, visible_text, "{tag}");
                if !logprobs {
                    assert!(r.entries.is_empty(), "{tag}: logprobs were not asked for");
                } else if include {
                    assert_eq!(entry_texts(&r.entries), all_entries, "{tag}: an entry for every token");
                } else {
                    assert_eq!(entry_texts(&r.entries), want_entries, "{tag}: entries for the answer tokens only");
                    kept.push((stream, r.entries.clone()));
                }
                if include {
                    assert!(!r.reasoning.is_empty(), "{tag}: reasoning shown");
                } else {
                    assert!(r.reasoning.is_empty(), "{tag}");
                    for s in &forbidden {
                        let quoted = serde_json::to_string(s).unwrap();
                        assert!(!r.raw.contains(&quoted), "{tag}: hidden token text {quoted} is in the response: {}", r.raw);
                    }
                }
            }
        }
    }
    // Same entries, field by field (token, logprob, bytes, top_logprobs), in both modes.
    let nonstream = &kept.iter().find(|(s, _)| !*s).unwrap().1;
    let streamed = &kept.iter().find(|(s, _)| *s).unwrap().1;
    assert_eq!(nonstream, streamed, "answer-token logprobs differ between streaming and non-streaming");
}

/// A stop string cuts the answer: the response carries an entry for each token with returned text, and none for a
/// token the stop string removes (nor for any later token), the same in both modes, with reasoning shown or hidden.
/// Two stops: one that falls inside a token (a token whose text is part returned and part in the stop string keeps
/// its entry), and one that removes whole tokens. Before the change a non-streaming response held an entry for
/// every token the engine generated, including those after the stop.
#[tokio::test]
async fn a_stop_string_trims_logprobs_the_same_in_both_modes() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let mut hidden: Vec<u32> = tok.encode("SECRETWORD is the hidden reasoning.\n");
    hidden.extend(tok.encode("</think>"));
    let visible_text = "\n\nThe answer is 156.";
    let visible: Vec<u32> = tok.encode(visible_text);
    let script: Vec<u32> = hidden.iter().chain(&visible).copied().collect();
    let f = fixture(&d, &tok, MockMode::Script(Arc::new(move |_p: &[u32]| script.clone())), 0).unwrap();
    let k = 3u32;
    // The start offset of each visible token in the visible text.
    let mut starts = Vec::new();
    let mut acc = 0;
    for &id in &visible {
        starts.push(acc);
        acc += tok.decode(&[id]).len();
    }
    assert_eq!(acc, visible_text.len(), "the tokens decode back to the text");
    for (stop, straddle) in [("wer", true), (" is 156", false)] {
        let pos = visible_text.find(stop).unwrap();
        // A token is returned in whole or in part when it starts before the stop string.
        let n_returned = starts.iter().filter(|&&s| s < pos).count();
        let straddles = (0..visible.len()).any(|i| starts[i] < pos && pos < starts[i] + tok.decode(&[visible[i]]).len());
        assert_eq!(straddles, straddle, "stop {stop:?}: the tokenization of the script is not the one the test assumes");
        assert!(n_returned < visible.len(), "the stop string cuts something");
        let want: Vec<_> = visible[..n_returned].iter().map(|&id| mock_entry(&tok, id, k)).collect();
        for include in [true, false] {
            let mut by_mode = Vec::new();
            for stream in [false, true] {
                let body = json!({"messages": user("12*13?"), "max_tokens": 200, "stream": stream, "include_reasoning": include, "stop": [stop],
                                  "logprobs": true, "top_logprobs": k, "chat_template_kwargs": {"enable_thinking": true}});
                let tag = format!("stop {stop:?}, include_reasoning {include}, stream {stream}");
                let r = chat_once(&f.app, body, &tag).await;
                assert_eq!(r.finish, json!("stop"), "{tag}");
                assert_eq!(r.content.trim_end(), visible_text[..pos].trim_end(), "{tag}");
                let mut expect: Vec<_> = Vec::new();
                if include {
                    expect.extend(hidden.iter().map(|&id| mock_entry(&tok, id, k)));
                }
                expect.extend(want.iter().cloned());
                assert_eq!(entry_texts(&r.entries), expect, "{tag}: an entry for each token with returned text, none after the stop");
                by_mode.push(r.entries);
            }
            assert_eq!(by_mode[0], by_mode[1], "stop {stop:?}, include_reasoning {include}: streamed and non-streamed entries differ");
        }
    }
}

/// Malformed tool input is a 400 naming the index, not silently changed (Qwen3.8 checkpoint only).
#[tokio::test]
async fn malformed_tool_input_is_a_400() {
    let Some(f) = fixture_script("ready") else { return eprintln!("no checkpoint; skipped") };
    let model_type = dgx_model::default_checkpoint_dir()
        .and_then(|d| std::fs::read_to_string(d.join("config.json")).ok())
        .and_then(|c| serde_json::from_str::<Value>(&c).ok())
        .and_then(|c| c["model_type"].as_str().map(str::to_owned));
    if model_type.as_deref() == Some("qwen4_moe") {
        return eprintln!("Qwen4 checkpoint: validated by the encoder; skipped");
    }
    let tool = json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}});
    let msgs = |args: Value| json!([{"role": "user", "content": "go"}, {"role": "assistant", "content": "",
        "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": args}}]}, {"role": "tool", "tool_call_id": "a", "content": "r"}]);
    let cases = [
        (json!({"messages": user("hi"), "tools": [{"name": "f", "parameters": {"type": "object"}}]}), "tools[0].function"),
        (json!({"messages": user("hi"), "tools": [{"type": "function", "function": {"parameters": {}}}]}), "tools[0].function.name"),
        (json!({"messages": msgs(json!("{oops")), "tools": [tool.clone()]}), "messages[1].tool_calls[0].function.arguments"),
        (json!({"messages": msgs(json!("[1]")), "tools": [tool.clone()]}), "messages[1].tool_calls[0].function.arguments"),
        (json!({"messages": msgs(json!(5)), "tools": [tool.clone()]}), "messages[1].tool_calls[0].function.arguments"),
    ];
    for (body, want) in cases {
        let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
        assert!(r["error"]["message"].as_str().unwrap().contains(want), "{r}");
    }
    let ok = json!({"messages": msgs(json!("{\"a\": 1}")), "tools": [tool.clone()], "max_tokens": 20});
    let (s, r) = post(&f.app, "/v1/chat/completions", ok).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    // A tool type other than "function" is not malformed: it is left out (with a warning line), not refused.
    let custom = json!({"messages": user("hi"), "max_tokens": 20,
        "tools": [{"type": "custom", "name": "apply_patch", "description": "d"}, tool]});
    let (s, r) = post(&f.app, "/v1/chat/completions", custom).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    // /v1/messages, the same rule: a server or client tool type is left out; a non-object tool_use input is a 400.
    let m = json!({"model": "m", "max_tokens": 20, "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "web_search_20250305", "name": "web_search"}, {"name": "f", "input_schema": {"type": "object"}}]});
    let (s, r) = post(&f.app, "/v1/messages", m).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let bad = json!({"model": "m", "max_tokens": 20, "messages": [{"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "f", "input": "x"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "r"}]}],
        "tools": [{"name": "f", "input_schema": {"type": "object"}}]});
    let (s, r) = post(&f.app, "/v1/messages", bad).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
}
