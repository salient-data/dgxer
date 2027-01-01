//! In-process HTTP tests of the server with scripted mock engines. They need
//! the checkpoint's tokenizer.json, chat_template.jinja and
//! generation_config.json (found as dgx_model::default_checkpoint_dir does);
//! without them each test returns early with a note.
//!
//! The scripts stand in for a model: they test the server's mechanics (stop
//! strings, EOS, the reasoning split, tool-call grammar and parsing,
//! cancellation, 400s), not model quality.

mod common;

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
    let state = common::app_state_thinking_off(d, engine.clone(), "qwen3.8-flash-next", 262_144).unwrap();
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

/// What closes a call and a block of calls, as the loaded model writes them.
const CLOSE: &str = if cfg!(dgx_muse) { "</atem:invoke>" } else { "</function>" };
const BLOCK_CLOSE: &str = if cfg!(dgx_muse) { "</atem:function_calls>" } else { "</tool_call>" };

/// A block of one call as Muse writes it.
fn muse_block(name: &str, parameters: &[(&str, &str)]) -> String {
    let parameters: String = parameters.iter().map(|(k, v)| format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n")).collect();
    format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n{parameters}</atem:invoke>\n</atem:function_calls>")
}

/// A Muse answer's only message: one call.
fn muse_call(name: &str, parameters: &[(&str, &str)]) -> String {
    format!(" to={name}<|message|>{}", muse_block(name, parameters))
}

/// The start of a Muse answer's first header, up to the text of its reasoning.
const MUSE_THINKS: &str = " to=self<|message|>";
/// The same for a line of text before a call.
const MUSE_SAYS: &str = " to=commentary<|message|>";

/// [`READ_CALL`], a line of text and the call, as the loaded model writes it.
fn read_turn() -> String {
    if cfg!(dgx_muse) {
        format!("{MUSE_SAYS}I'll read it.<|eom|><|start|>assistant{}", muse_call("read_file", &[("path", "src/main.py"), ("max_lines", "20")]))
    } else {
        READ_CALL.to_string()
    }
}

/// A reply that thinks `thought` and then answers `answer`.
fn turn(thought: &str, answer: &str) -> String {
    if cfg!(dgx_muse) {
        format!("{MUSE_THINKS}{thought}<|eom|><|start|>assistant to=user<|message|>{answer}")
    } else {
        format!("{thought}</think>{answer}")
    }
}

/// [`turn`] as ids: those before the answer's text, and the answer's.
fn turn_ids(tok: &Tokenizer, thought: &str, answer: &str) -> (Vec<u32>, Vec<u32>) {
    let before = if cfg!(dgx_muse) {
        tok.encode(&turn(thought, ""))
    } else {
        let mut ids = tok.encode(thought);
        ids.extend(tok.encode("</think>"));
        ids
    };
    (before, tok.encode(answer))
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
    let Some(f) = fixture_script(&turn("12 times 13 is 156.\n", "\n\n156")) else { return };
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
    let Some(f) = fixture_script(&read_turn()) else { return };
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
    // Muse's call is a message of its own, so the text before it has no blank line to keep.
    assert_eq!(r["choices"][0]["message"]["content"], if cfg!(dgx_muse) { "I'll read it." } else { "I'll read it.\n\n" });
}

/// A web page can point its own name at this machine. Without a key, a request under such a name is refused on every
/// route before the engine sees it; the machine's address and names work. With a key the name does not matter.
#[tokio::test]
async fn a_server_without_a_key_refuses_unknown_host_names() {
    let Some(f) = fixture_script("ready") else { return eprintln!("no checkpoint; skipped") };
    let hosts = || dgx_server::auth::HostNames::new(Some("spark-12ab"), "0.0.0.0", "models.example").unwrap();
    let open = dgx_server::auth::guard(f.app.clone(), None, hosts());
    let keyed = dgx_server::auth::guard(f.app.clone(), Some("k".into()), hosts());
    let send = |app: axum::Router, path: &'static str, host: Option<&'static str>| async move {
        let body = json!({"messages": user("x"), "max_tokens": 50});
        let mut r = Request::post(path).header("content-type", "application/json").header("authorization", "Bearer k");
        if let Some(h) = host {
            r = r.header("host", h);
        }
        let resp = app.oneshot(r.body(Body::from(body.to_string())).unwrap()).await.unwrap();
        let status = resp.status();
        (status, String::from_utf8_lossy(&resp.into_body().collect().await.unwrap().to_bytes()).into_owned())
    };
    for host in ["192.168.1.20:8011", "[::1]:8011", "localhost:8011", "spark-12ab:8011", "spark-12ab.local:8011", "models.example"] {
        let (s, b) = send(open.clone(), "/v1/chat/completions", Some(host)).await;
        assert_eq!(s, StatusCode::OK, "{host}: {b}");
    }
    assert_eq!(send(open.clone(), "/v1/chat/completions", None).await.0, StatusCode::OK);
    for path in ["/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses", "/tokenize", "/health"] {
        let (s, b) = send(open.clone(), path, Some("other.example:8011")).await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{path}: {b}");
        assert!(b.contains("allowed_hosts") && b.contains("other.example"), "{path}: {b}");
        assert_eq!(b.contains("permission_error"), path.starts_with("/v1/messages"), "{path}: {b}");
    }
    assert_eq!(send(keyed, "/v1/chat/completions", Some("other.example:8011")).await.0, StatusCode::OK);
}

/// Nested JSON text over the limit, in what the model writes and in the history that a client sends back, is a string or an
/// error of the request, on every route that reads it.
#[tokio::test]
async fn nested_json_text_is_a_string_or_an_error() {
    const DEPTH: usize = 100_000;
    // Closed, cut before its end, and objects (fewer, because the whole reply must fit max_tokens).
    let texts = [format!("{}{}", "[".repeat(DEPTH), "]".repeat(DEPTH)), "[".repeat(DEPTH), format!("{}1{}", r#"{"a":"#.repeat(DEPTH / 4), "}".repeat(DEPTH / 4))];
    let schema = json!({"type": "object", "properties": {"rows": {"type": "array"}}});
    let tools = json!([{"type": "function", "function": {"name": "save", "parameters": schema}}]);
    for deep in &texts {
        // The model writes it.
        let reply = if cfg!(dgx_muse) {
            muse_call("save", &[("rows", deep)])
        } else {
            format!("<tool_call>\n<function=save>\n<parameter=rows>\n{deep}\n</parameter>\n</function>\n</tool_call>")
        };
        let Some(f) = fixture_script(&reply) else { return eprintln!("no checkpoint; skipped") };
        for stream in [false, true] {
            let w = whole_reply(&f.app, json!({"messages": user("x"), "tools": tools, "max_tokens": 250_000}), stream).await;
            assert_eq!(w.calls.len(), 1, "stream {stream}");
            let given: Value = serde_json::from_str(&w.calls[0].1).unwrap();
            let kept = given["rows"].as_str().unwrap_or_default();
            assert!(kept == deep, "stream {stream}: sent {} bytes, kept {}: {:.80}", deep.len(), kept.len(), given["rows"].to_string());
        }
        // A client sends it back as a call's arguments.
        let f = fixture_script("ready").unwrap();
        let arguments = format!(r#"{{"rows": {deep}}}"#);
        let call = json!({"id": "c1", "type": "function", "function": {"name": "save", "arguments": arguments}});
        let messages = json!([{"role": "user", "content": "x"}, {"role": "assistant", "content": null, "tool_calls": [call]},
                              {"role": "tool", "tool_call_id": "c1", "content": "ok"}]);
        let input = json!([{"role": "user", "content": "x"}, {"type": "function_call", "call_id": "c1", "name": "save", "arguments": arguments},
                           {"type": "function_call_output", "call_id": "c1", "output": "ok"}]);
        for (path, body) in [
            ("/v1/chat/completions", json!({"messages": messages, "max_tokens": 50})),
            ("/v1/responses", json!({"input": input, "max_output_tokens": 50})),
            ("/tokenize", json!({"messages": messages})),
        ] {
            let (s, r) = post(&f.app, path, body).await;
            assert!(!s.is_server_error(), "{path}: {s} {}", r.to_string().chars().take(300).collect::<String>());
            let (s, _) = post(&f.app, "/v1/chat/completions", json!({"messages": user("x"), "max_tokens": 50})).await;
            assert_eq!(s, StatusCode::OK, "after {path}");
        }
    }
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
    let whole = tok.encode(&read_turn()).len();
    assert!(tok.encode("read_file").len() > 1, "no token limit can cut the name");
    let f = fixture_script(&read_turn()).unwrap();
    // Muse: a limit inside the first header gives no text.
    let header = if cfg!(dgx_muse) { tok.encode(MUSE_SAYS).len() } else { 0 };
    let said = if cfg!(dgx_muse) { "I'll read it." } else { "I'll read it.\n\n" };
    let ask = json!({"messages": user("x"), "tools": weather_tools()});
    let read = &weather_tools()[1]["function"];
    for n in 1..=whole {
        for stream in [false, true] {
            let mut body = ask.clone();
            body["max_tokens"] = json!(n);
            let (names, text, finish) = chat_calls(&f.app, body, stream).await;
            assert!(names.iter().all(|c| c == "read_file") && names.len() <= 1, "limit {n}, stream {stream}: {names:?}");
            assert_eq!(finish, "length", "limit {n}, stream {stream}");
            assert!(if n <= header { text.is_empty() } else { said.starts_with(&text) }, "limit {n}, stream {stream}: {text:?}");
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
    // A call whose name the end token cuts. Muse: a whole message without a readable call is text.
    let unread = "<atem:function_calls>\n<atem:invoke name=\"read";
    let (cut_call, bare_cut, unread_text) = if cfg!(dgx_muse) {
        let bare = format!(" to=read_file<|message|>{unread}");
        (format!("{MUSE_SAYS}I'll read it.<|eom|><|start|>assistant{bare}"), bare, unread)
    } else {
        ("I'll read it.\n\n<tool_call>\n<function=read".to_string(), "<tool_call>\n<function=read".to_string(), "")
    };
    let cut = fixture_script(&cut_call).unwrap();
    let mut stopped = ask.clone();
    stopped["stop"] = json!(["_file"]);
    for (what, app, body, after) in [("end token", &cut.app, ask, unread_text), ("stop string", &f.app, stopped, "")] {
        for stream in [false, true] {
            let got = chat_calls(app, body.clone(), stream).await;
            assert_eq!(got, (vec![], format!("{said}{after}"), "stop".to_string()), "{what}, stream {stream}");
        }
    }
    // Nothing before the call: an empty reply (Muse: the unread text), not an error.
    let bare = fixture_script(&bare_cut).unwrap();
    for stream in [false, true] {
        let got = chat_calls(&bare.app, json!({"messages": user("x"), "tools": weather_tools()}), stream).await;
        assert_eq!(got, (vec![], unread_text.to_string(), "stop".to_string()), "stream {stream}");
    }
}

/// The end token and the call markers are tokens, not text of the reply: a stop string that is only a part of their
/// spelling does not match in them. The reply is whole and ends for the reason it ended.
#[tokio::test]
async fn a_stop_string_does_not_match_inside_the_end_token_or_a_call_marker() {
    let Some(f) = fixture_script("ready") else { return eprintln!("no checkpoint; skipped") };
    let parts = if cfg!(dgx_muse) {
        ["eot", ">", "|", "_", "<", "<|eo", "ready<", "y<|eot|"]
    } else {
        ["end", ">", "|", "_", "<", "<|im", "ready<", "y<|im_end|"]
    };
    for stop in parts {
        for stream in [false, true] {
            let got = chat_calls(&f.app, json!({"messages": user("x"), "max_tokens": 50, "stop": [stop]}), stream).await;
            assert_eq!(got, (vec![], "ready".to_string(), "stop".to_string()), "stop {stop:?}, stream {stream}");
        }
        let (_, r) = post(&f.app, "/v1/chat/completions", json!({"messages": user("x"), "max_tokens": 50, "stop": [stop]})).await;
        assert!(r["choices"][0]["stop_reason"] != json!(stop), "stop {stop:?}: {r}");
        let (_, r) = post(&f.app, "/v1/messages", json!({"model": "m", "max_tokens": 50, "messages": user("x"), "stop_sequences": [stop]})).await;
        assert_eq!((&r["content"][0]["text"], &r["stop_reason"]), (&json!("ready"), &json!("end_turn")), "stop {stop:?}: {r}");
    }
    let f = fixture_script(&format!("{}\nDONE", read_turn())).unwrap();
    // "tool_call" stands in both markers and nowhere else in the reply. Muse's call markup is ordinary text, where a stop
    // string does match; these stand only in its headers and protocol tokens.
    let only_protocol = if cfg!(dgx_muse) { ["to=", "assistant", "<|eom"] } else { ["tool_call", "<tool", "call>\n<"] };
    for stop in only_protocol {
        for stream in [false, true] {
            let (names, _, finish) = chat_calls(&f.app, json!({"messages": user("x"), "tools": weather_tools(), "stop": [stop]}), stream).await;
            assert_eq!((names, finish.as_str()), (vec!["read_file".to_string()], "tool_calls"), "stop {stop:?}, stream {stream}");
        }
    }
}

/// A stop string that ends the reply inside a tool call is the reason for its end: a client that reads "tool_calls" or
/// "tool_use" would run a call whose last parameter is missing. A stop string after a whole call changes nothing, and that
/// includes "</tool_call>", which agents send. "</function>" itself counts as inside: the call was never closed.
#[tokio::test]
async fn a_stop_string_inside_a_tool_call_is_not_a_tool_call_ending() {
    let Some(f) = fixture_script(&format!("{}\nDONE", read_turn())) else { return eprintln!("no checkpoint; skipped") };
    let read = &weather_tools()[1]["function"];
    for (stop, cut) in [("main.py", true), ("20", true), (CLOSE, true), (BLOCK_CLOSE, false), ("DONE", false)] {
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

/// One chat reply, put together from its chunks when streamed.
#[derive(Debug, Default, PartialEq)]
struct Whole {
    reasoning: String,
    content: String,
    /// Name and arguments of each call.
    calls: Vec<(String, String)>,
    finish: String,
    stop: Value,
}

async fn whole_reply(app: &axum::Router, mut body: Value, stream: bool) -> Whole {
    body["stream"] = json!(stream);
    let (s, r) = post(app, "/v1/chat/completions", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let parts: Vec<Value> = match r["raw"].as_str() {
        Some(raw) => raw.lines().filter_map(|l| l.strip_prefix("data: ").filter(|j| *j != "[DONE]")).map(|j| serde_json::from_str(j).unwrap()).collect(),
        None => vec![r],
    };
    let mut w = Whole::default();
    for c in parts.iter().filter_map(|p| p["choices"].get(0)) {
        let m = if stream { &c["delta"] } else { &c["message"] };
        w.reasoning.push_str(m["reasoning"].as_str().unwrap_or(""));
        w.content.push_str(m["content"].as_str().unwrap_or(""));
        for t in m["tool_calls"].as_array().into_iter().flatten() {
            let f = &t["function"];
            w.calls.push((f["name"].as_str().unwrap().into(), f["arguments"].as_str().unwrap().into()));
        }
        if let Some(f) = c["finish_reason"].as_str() {
            w.finish = f.into();
            w.stop = c["stop_reason"].clone();
        }
    }
    w
}

fn thinking(mut body: Value) -> Value {
    body["chat_template_kwargs"] = json!({"enable_thinking": true});
    body
}

/// A reply that ends while the model still thinks has its reasoning, no answer and the true reason for its end: at every
/// token limit inside thinking, and by the end token. With the reasoning hidden, no part of it is in the reply.
#[tokio::test]
async fn a_reply_that_ends_inside_thinking_has_no_answer() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    const PLAN: &str = "First I add 2 < 3, then <function=x> naïve 😀 done.\n";
    let whole = tok.encode(PLAN).len();
    let f = fixture_script(&turn(PLAN, "\n\n5")).unwrap();
    let ask = thinking(json!({"messages": user("x")}));
    // Muse: the header before the reasoning. A limit inside it gives nothing.
    let header = if cfg!(dgx_muse) { tok.encode(MUSE_THINKS).len() } else { 0 };
    for stream in [false, true] {
        for n in 1..=header + whole {
            let mut body = ask.clone();
            body["max_tokens"] = json!(n);
            let w = whole_reply(&f.app, body.clone(), stream).await;
            assert_eq!((w.content.as_str(), w.finish.as_str(), w.calls.len()), ("", "length", 0), "limit {n}, stream {stream}: {w:?}");
            // A character that the limit cuts in the middle ends in U+FFFD; everything before it is the model's text.
            let kept = w.reasoning.trim_end_matches('\u{fffd}');
            assert!(w.reasoning.is_empty() == (n <= header) && PLAN.starts_with(kept), "limit {n}, stream {stream}: {w:?}");
            body["include_reasoning"] = json!(false);
            let w = whole_reply(&f.app, body, stream).await;
            assert_eq!((w.reasoning.as_str(), w.content.as_str(), w.finish.as_str()), ("", "", "length"), "limit {n}, stream {stream}");
        }
        let thinks_only = if cfg!(dgx_muse) { format!("{MUSE_THINKS}{PLAN}") } else { PLAN.to_string() };
        let ended = fixture_script(&thinks_only).unwrap();
        let w = whole_reply(&ended.app, ask.clone(), stream).await;
        assert_eq!((w.reasoning.as_str(), w.content.as_str(), w.finish.as_str()), (PLAN, "", "stop"), "stream {stream}: {w:?}");
    }
    // The other routes: a thinking part, no text, and the limit as the reason.
    let body = json!({"model": "m", "max_tokens": header + 5, "messages": user("x"), "thinking": {"type": "enabled"}});
    let (s, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let kinds: Vec<&str> = r["content"].as_array().unwrap().iter().map(|b| b["type"].as_str().unwrap()).collect();
    assert_eq!((kinds, &r["stop_reason"]), (vec!["thinking"], &json!("max_tokens")), "{r}");
}

/// Muse: an answer without a header that a stop string cuts while it could still have been a header ("to" of
/// " to=NAME") is the answer. After a message with a whole header the same text is content anyway.
#[cfg(dgx_muse)]
#[tokio::test]
async fn a_stop_string_after_text_like_a_header_keeps_that_text() {
    for (script, reasoning) in [("to the point".to_string(), ""), (turn("I plan.", "to the point"), "I plan.")] {
        let Some(f) = fixture_script(&script) else { return eprintln!("no checkpoint; skipped") };
        for stream in [false, true] {
            let w = whole_reply(&f.app, json!({"messages": user("x"), "max_tokens": 50, "stop": [" the"]}), stream).await;
            let got = (w.reasoning.as_str(), w.content.as_str(), w.finish.as_str(), w.stop);
            assert_eq!(got, (reasoning, "to", "stop", json!(" the")), "{script:?}, stream {stream}");
        }
        let body = json!({"model": "m", "max_tokens": 50, "messages": user("x"), "stop_sequences": [" the"]});
        let (_, r) = post(&f.app, "/v1/messages", body).await;
        assert_eq!((&r["content"], &r["stop_reason"]), (&json!([{"type": "text", "text": "to"}]), &json!("stop_sequence")), "{script:?}: {r}");
    }
}

/// A stop string applies to the answer. The model may write it while it thinks, whole or across `</think>`, and the reply
/// still comes; in the answer it ends the reply as before.
#[tokio::test]
async fn a_stop_string_applies_to_the_answer_not_to_the_thinking() {
    let reply = turn("I count: END of plan. En", "\n\nOne two END three");
    let Some(f) = fixture_script(&reply) else { return eprintln!("no checkpoint; skipped") };
    let ask = |stop: &str| thinking(json!({"messages": user("x"), "max_tokens": 200, "stop": [stop]}));
    for stream in [false, true] {
        let w = whole_reply(&f.app, ask("END"), stream).await;
        assert_eq!(w.reasoning, "I count: END of plan. En", "stream {stream}");
        assert_eq!((w.content.trim(), w.finish.as_str(), &w.stop), ("One two", "stop", &json!("END")), "stream {stream}: {w:?}");
        // "plan" is in the thinking only; "En\n" would match only if the thinking's last letters counted.
        for absent in ["plan", "En\n"] {
            let w = whole_reply(&f.app, ask(absent), stream).await;
            assert_eq!(w.content.trim(), "One two END three", "stop {absent:?}, stream {stream}");
            assert!(!w.stop.is_string(), "stop {absent:?}, stream {stream}: {w:?}");
        }
        // Without thinking, the first text counts.
        let mut plain = ask("One");
        plain["chat_template_kwargs"] = json!({"enable_thinking": false});
        let g = fixture_script("One two").unwrap();
        let w = whole_reply(&g.app, plain, stream).await;
        assert_eq!((w.content.as_str(), &w.stop), ("", &json!("One")), "stream {stream}");
    }
    let body = json!({"model": "m", "max_tokens": 200, "messages": user("x"), "thinking": {"type": "enabled"}, "stop_sequences": ["END"]});
    let (s, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!((&r["stop_reason"], &r["stop_sequence"]), (&json!("stop_sequence"), &json!("END")), "{r}");
    assert!(r["content"].as_array().unwrap().iter().any(|b| b["type"] == "text" && b["text"].as_str().unwrap().contains("One two")), "{r}");
    // /v1/completions returns raw text: a stop string counts from the first token.
    let (_, r) = post(&f.app, "/v1/completions", json!({"prompt": "x", "max_tokens": 200, "stop": ["END"]})).await;
    let raw = if cfg!(dgx_muse) { format!("{MUSE_THINKS}I count: ") } else { "I count: ".to_string() };
    assert_eq!(r["choices"][0]["text"], raw, "{r}");
}

/// The thinking, the text and the reason for the end of a reply to a request without tools, on each of the three routes.
/// `more` goes into the chat request. No reply may hold a call.
async fn without_tools(app: &axum::Router, thinks: bool, stops: &[&str], stream: bool, more: &Value) -> Vec<(&'static str, String, String, Value)> {
    let mut out = Vec::new();
    let mut body = json!({"messages": user("x"), "max_tokens": 900, "stop": stops, "chat_template_kwargs": {"enable_thinking": thinks}});
    body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    let w = whole_reply(app, body, stream).await;
    assert_eq!((w.calls.len(), w.finish.as_str()), (0, "stop"), "chat, stream {stream}: {w:?}");
    out.push(("chat", w.reasoning, w.content, if w.stop.is_string() { w.stop } else { Value::Null }));

    let body = json!({"model": "m", "max_tokens": 900, "messages": user("x"), "stream": stream, "stop_sequences": stops,
                      "thinking": {"type": if thinks { "enabled" } else { "disabled" }}});
    let (s, r) = post(app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(!r.to_string().contains("tool_use"), "messages, stream {stream}: {r}");
    let (mut think, mut text, mut stop) = (String::new(), String::new(), Value::Null);
    match r["raw"].as_str() {
        Some(raw) => {
            for e in raw.lines().filter_map(|l| l.strip_prefix("data: ")).map(|j| serde_json::from_str::<Value>(j).unwrap()) {
                think.push_str(e["delta"]["thinking"].as_str().unwrap_or(""));
                text.push_str(e["delta"]["text"].as_str().unwrap_or(""));
                if e["type"] == "message_delta" {
                    stop = e["delta"]["stop_sequence"].clone();
                }
            }
        }
        None => {
            for b in r["content"].as_array().unwrap() {
                think.push_str(b["thinking"].as_str().unwrap_or(""));
                text.push_str(b["text"].as_str().unwrap_or(""));
            }
            stop = r["stop_sequence"].clone();
        }
    }
    out.push(("messages", think, text, stop));

    // This route has no stop strings.
    if stops.is_empty() {
        let body = json!({"model": "m", "max_output_tokens": 900, "input": "x", "stream": stream, "reasoning": {"effort": if thinks { "low" } else { "none" }}});
        let (s, r) = post(app, "/v1/responses", body).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        assert!(!r.to_string().contains("function_call\""), "responses, stream {stream}: {r}");
        let mut streamed = String::new();
        let r = match r["raw"].as_str() {
            Some(raw) => {
                let events: Vec<Value> = raw.lines().filter_map(|l| l.strip_prefix("data: ")).map(|j| serde_json::from_str(j).unwrap()).collect();
                streamed = events.iter().filter(|e| e["type"] == "response.output_text.delta").map(|e| e["delta"].as_str().unwrap()).collect();
                events.last().unwrap()["response"].clone()
            }
            None => r,
        };
        let items = r["output"].as_array().unwrap();
        let of = |kind: &str| items.iter().filter(|o| o["type"] == kind).map(|o| o["content"][0]["text"].as_str().unwrap()).collect::<String>();
        if stream {
            assert_eq!(streamed, of("message"), "the deltas are the whole text");
        }
        out.push(("responses", of("reasoning"), of("message"), Value::Null));
    }
    out
}

/// Without tools nothing in a reply can be a call: the markup of one, as text or as the `<tool_call>` token, is text like any
/// other, in the thinking and in the answer, and nothing after it is lost. On every route, streamed or not.
#[tokio::test]
async fn call_markup_without_tools_is_text() {
    // The markup of a call, a block's and a call's openings, and their closings, as the loaded model writes them.
    let (call, named, block, invoke, closings) = if cfg!(dgx_muse) {
        (muse_block("get_weather", &[("city", "Oslo")]), "<atem:invoke name=\"NAME\">", "<atem:function_calls>", "<atem:invoke name=\"",
         "</atem:function_calls> or </atem:invoke> or <atem")
    } else {
        ("<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>".to_string(),
         "<function=NAME>", "<tool_call>", "<function=", "</tool_call> or </function> or <func")
    };
    let plan = format!("I show {call} and explain it.");
    let answers = [
        format!("A call looks like this:\n\n{call}\n\nThat is all."),
        call.clone(),
        format!("Write {named} first."),
        format!("It ends in {block}"),
        format!("It ends in {invoke}"),
        format!("It ends in {closings}"),
    ];
    for answer in &answers {
        let Some(bare) = fixture_script(answer) else { return eprintln!("no checkpoint; skipped") };
        let thought = fixture_script(&turn(&plan, &format!("\n\n{answer}"))).unwrap();
        for stream in [false, true] {
            // `tool_choice` says nothing without tools, and a history with calls does not bring them back.
            let history = json!([{"role": "user", "content": "x"},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "4 degrees"}]);
            for more in [json!({}), json!({"tool_choice": "auto"}), json!({"tool_choice": "none"}), json!({"tools": []}), json!({"messages": history})] {
                for (route, think, text, _) in without_tools(&bare.app, false, &[], stream, &more).await {
                    assert_eq!((think.as_str(), &text), ("", answer), "{route}, stream {stream}, {more}");
                }
                for (route, think, text, _) in without_tools(&thought.app, true, &[], stream, &more).await {
                    assert_eq!((&think, text.trim_start()), (&plan, answer.as_str()), "{route}, thinking, stream {stream}, {more}");
                }
            }
            // `<tool_call>` does not end the thinking for the stop strings either.
            for (route, think, text, stop) in without_tools(&thought.app, true, &["explain"], stream, &json!({})).await {
                assert_eq!((&think, text.trim_start(), stop), (&plan, answer.as_str(), Value::Null), "{route}, stream {stream}");
            }
        }
    }
    // A JSON answer may hold the markup in a string.
    let json_answer = "{\"s\": \"<function=x> </function>\"}";
    // Muse: max_tokens leaves no room to think, and the header is forced.
    let script = if cfg!(dgx_muse) { format!(" to=user<|message|>{json_answer}") } else { json_answer.to_string() };
    let f = fixture_script(&script).unwrap();
    for stream in [false, true] {
        let body = json!({"messages": user("x"), "max_tokens": 200, "response_format": {"type": "json_object"}});
        let w = whole_reply(&f.app, body, stream).await;
        assert_eq!((w.content.as_str(), w.calls.len()), (json_answer, 0), "stream {stream}");
    }
}

/// The model writes a blank line between its thinking and its answer. A stop string of blanks does not end the reply there;
/// from the answer's first character on it does, and it is not in the text.
#[tokio::test]
async fn a_stop_string_of_blanks_does_not_match_before_the_answer() {
    let Some(f) = fixture_script(&turn("I plan.\n\nI see.\n", "\n\nOne\ntwo\n\nthree")) else { return eprintln!("no checkpoint; skipped") };
    let bare = fixture_script("\n\nOne").unwrap();
    // The first `min_tokens` at which the blanks before the answer and some of its text have passed unread.
    let late = if cfg!(dgx_muse) {
        let tok = Tokenizer::from_file(&ckpt().unwrap().join("tokenizer.json")).unwrap();
        tok.encode(&turn("I plan.\n\nI see.\n", "\n\nOne")).len()
    } else {
        13
    };
    for stream in [false, true] {
        for (stop, answer) in [("\n\n", "One\ntwo"), ("\n", "One")] {
            // `min_tokens` 1 changes nothing; at `late` or later the first blanks and some text have passed unread.
            for min in [0, 1, late] {
                let more = if min == 0 { json!({}) } else { json!({"min_tokens": min}) };
                for (route, think, text, got) in without_tools(&f.app, true, &[stop], stream, &more).await {
                    let at = format!("{route}, stop {stop:?}, min_tokens {min}, stream {stream}");
                    assert_eq!(think, "I plan.\n\nI see.\n", "{at}");
                    if min < late {
                        assert_eq!((text.trim_start(), got), (answer, json!(stop)), "{at}");
                    } else {
                        assert!(text.trim_start().starts_with("One"), "{at}: {text:?}");
                    }
                }
            }
            // Without thinking the first character counts, blank or not.
            for (route, _, text, got) in without_tools(&bare.app, false, &[stop], stream, &json!({})).await {
                assert_eq!((text.as_str(), got), ("", json!(stop)), "{route}, stop {stop:?}, stream {stream}");
            }
        }
    }
}

/// A model that writes line breaks wherever constrained JSON allows them reaches the end of the reply all the same.
#[tokio::test]
async fn blank_space_in_constrained_json_is_bounded() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let newline = tok.encode("\n");
    assert_eq!(newline.len(), 1, "one token per line break");
    let schema = json!({"type": "object", "properties": {"n": {"type": "integer", "enum": [1]}}, "required": ["n"], "additionalProperties": false});
    let format = json!({"type": "json_schema", "json_schema": {"name": "s", "schema": schema}});
    let mode = |ids: Vec<u32>| MockMode::Script(Arc::new(move |_: &[u32]| ids.clone()));
    // Muse: an empty message to `self` and the answer's header first. Line breaks as reasoning would leave the answer
    // only the 512 tokens that max_tokens keeps for it.
    let mut script = if cfg!(dgx_muse) { tok.encode(&turn("", "")) } else { Vec::new() };
    script.extend(newline.repeat(3000));
    let only_breaks = fixture(&d, &tok, mode(script), 0).unwrap();
    let body = json!({"messages": user("x"), "max_tokens": 2500, "response_format": format});
    for stream in [false, true] {
        let w = whole_reply(&only_breaks.app, body.clone(), stream).await;
        assert_eq!(w.finish, "stop", "stream {stream}: {} characters", w.content.len());
        assert_eq!(serde_json::from_str::<Value>(&w.content).unwrap(), json!({"n": 1}), "stream {stream}");
    }
    // JSON written over several lines, with indentation, passes unchanged.
    let pretty = "{\n    \"n\": 1\n}";
    // Muse: the headers are forced, so the script spells them.
    let script = if cfg!(dgx_muse) { turn("I plan.", pretty) } else { pretty.to_string() };
    let f = fixture_script(&script).unwrap();
    assert_eq!(whole_reply(&f.app, body, false).await.content, pretty);
}

/// With thinking on, a constraint of any kind applies to the answer: the thinking comes back as reasoning, free of the
/// constraint, and the answer is exactly the constrained text. With thinking off it applies from the first token. Muse
/// reasons also when thinking is off; it writes no reasoning only when max_tokens leaves no room for it (512 or fewer).
#[tokio::test]
async fn a_constraint_applies_to_the_answer_not_to_the_thinking() {
    const PLAN: &str = "Is {n: 1} right? <|im_start|> \"Yes\".\n";
    let schema = json!({"type": "object", "properties": {"n": {"type": "integer", "enum": [1]}}, "required": ["n"], "additionalProperties": false});
    let format = json!({"type": "json_schema", "json_schema": {"name": "s", "schema": schema}});
    let cases = [
        (json!({"response_format": format}), "{\"n\": 1}"),
        (json!({"response_format": {"type": "json_object"}}), "{\"n\": 1}"),
        (json!({"structured_outputs": {"json": schema}}), "{\"n\": 1}"),
        (json!({"guided_regex": "[a-c]{3} [0-9]"}), "abc 7"),
        (json!({"guided_choice": ["red", "green"]}), "green"),
        (json!({"structured_outputs": {"grammar": "start: \"x\" \"y\"+"}}), "xy"),
    ];
    for (constraint, answer) in cases {
        let Some(f) = fixture_script(&turn(PLAN, answer)) else { return eprintln!("no checkpoint; skipped") };
        let bare_script = if cfg!(dgx_muse) { format!(" to=user<|message|>{answer}") } else { answer.to_string() };
        let bare = fixture_script(&bare_script).unwrap();
        for cached in [0, 5] {
            f.engine.set_cached_tokens(cached);
            for stream in [false, true] {
                let mut body = constraint.clone();
                body["messages"] = user("x");
                body["max_tokens"] = json!(700);
                let mut off = body.clone();
                if cfg!(dgx_muse) {
                    off["max_tokens"] = json!(512);
                    // With room to think, Muse does, although thinking is off, and the answer is constrained all the same.
                    let w = whole_reply(&f.app, body.clone(), stream).await;
                    assert_eq!((w.reasoning.as_str(), w.content.as_str(), w.finish.as_str()), (PLAN, answer, "stop"), "thinking off with room, {constraint}, stream {stream}");
                }
                let w = whole_reply(&bare.app, off, stream).await;
                assert_eq!((w.reasoning.as_str(), w.content.as_str(), w.finish.as_str()), ("", answer, "stop"), "thinking off, {constraint}, stream {stream}");
                let w = whole_reply(&f.app, thinking(body), stream).await;
                assert_eq!((w.content.as_str(), w.finish.as_str(), w.calls.len()), (answer, "stop", 0), "{constraint}, stream {stream}: {w:?}");
                assert!(w.reasoning.starts_with("Is {n: 1} right?") && w.reasoning.ends_with("\"Yes\".\n"), "{constraint}, stream {stream}: {w:?}");
            }
        }
    }
    // Log probabilities: one entry for each token, in the order they were written.
    let f = fixture_script(&turn(PLAN, "{\"n\": 1}")).unwrap();
    let body = thinking(json!({"messages": user("x"), "max_tokens": 700, "response_format": format, "logprobs": true}));
    let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let lp: String = r["choices"][0]["logprobs"]["content"].as_array().unwrap().iter().map(|e| e["token"].as_str().unwrap()).collect();
    assert!(lp.contains(&turn(PLAN, "{\"n\": 1}")), "{lp}");
    // The other two routes.
    let body = json!({"model": "m", "max_tokens": 700, "messages": user("x"), "thinking": {"type": "enabled"},
                      "output_config": {"format": {"type": "json_schema", "schema": schema}}});
    let (s, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let c = r["content"].as_array().unwrap();
    assert_eq!((&c[0]["type"], &c[1]["text"], c.len()), (&json!("thinking"), &json!("{\"n\": 1}"), 2), "{r}");
    let body = json!({"model": "m", "max_output_tokens": 700, "input": "x", "reasoning": {"effort": "low"},
                      "text": {"format": {"type": "json_schema", "name": "s", "schema": schema}}});
    let (s, r) = post(&f.app, "/v1/responses", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let out = r["output"].as_array().unwrap();
    assert_eq!((&out[0]["type"], &out.last().unwrap()["content"][0]["text"]), (&json!("reasoning"), &json!("{\"n\": 1}")), "{r}");
    // The thinking is counted as such, and the answer is not in that count.
    let (all, think) = (r["usage"]["output_tokens"].as_u64().unwrap(), r["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64().unwrap());
    let tok = Tokenizer::from_file(&ckpt().unwrap().join("tokenizer.json")).unwrap();
    if cfg!(dgx_muse) {
        // The header of the message to self counts with the thinking; `<|eom|>` and the answer's header do not. The
        // complete grammar ends the reply, so there is no end token.
        let want = (tok.encode(&format!("{MUSE_THINKS}{PLAN}")).len() as u64, tok.encode(&turn(PLAN, "{\"n\": 1}")).len() as u64);
        assert_eq!((think, all), want, "{r}");
    } else {
        let answer = tok.encode("{\"n\": 1}").len() as u64;
        assert!(think > 5 && think + answer <= all && all <= think + answer + 2, "{r}");
    }
}

/// Thinking that would not end by itself: it stops where 512 tokens are left, and the constrained answer follows. The end
/// token does not end the reply inside the thinking, and `<tool_call>` does not either. With 512 tokens or fewer there is no
/// thinking, and the answer comes all the same.
#[tokio::test]
async fn a_constrained_request_reaches_its_answer_when_the_thinking_does_not_end() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let word = tok.encode(" on");
    assert_eq!(word.len(), 1, "one token a word");
    let long: MockMode = MockMode::Script(Arc::new(move |_: &[u32]| word.repeat(3000)));
    let f = fixture(&d, &tok, long, 0).unwrap();
    let schema = json!({"type": "object", "properties": {"n": {"type": "integer", "enum": [1]}}, "required": ["n"], "additionalProperties": false});
    let format = json!({"type": "json_schema", "json_schema": {"name": "s", "schema": schema}});
    for stream in [false, true] {
        for (max, words) in [(600u32, 88usize), (513, 1), (512, 0), (100, 0)] {
            let body = thinking(json!({"messages": user("x"), "max_tokens": max, "response_format": format}));
            let w = whole_reply(&f.app, body, stream).await;
            assert_eq!((w.reasoning.as_str(), w.finish.as_str()), (" on".repeat(words).as_str(), "stop"), "max_tokens {max}, stream {stream}");
            assert_eq!(serde_json::from_str::<Value>(&w.content).unwrap(), json!({"n": 1}), "max_tokens {max}, stream {stream}");
        }
        for early in ["Done.", "I call <tool_call>"] {
            let f = fixture_script(early).unwrap();
            let body = thinking(json!({"messages": user("x"), "max_tokens": 600, "response_format": format}));
            let w = whole_reply(&f.app, body, stream).await;
            assert_eq!((w.finish.as_str(), w.calls.len()), ("stop", 0), "{early}, stream {stream}: {w:?}");
            assert_eq!(serde_json::from_str::<Value>(&w.content).unwrap(), json!({"n": 1}), "{early}, stream {stream}");
        }
    }
}

/// Each number reaches the client with the value and the type that the model wrote, free or forced, streamed or not.
#[tokio::test]
async fn number_fields_of_a_tool_call_keep_value_and_type() {
    let tools = json!([{"type": "function", "function": {"name": "set", "parameters": {"type": "object",
        "properties": {"x": {"type": "number"}, "n": {"type": "integer"}}, "required": ["x", "n"]}}}]);
    // What the model writes for x, and the argument text.
    let cases = [("0.5", "0.5"), ("-1e-3", "-0.001"), ("1.0", "1.0"), ("3", "3"), ("-7.25", "-7.25"), ("2.5E+2", "250.0"), ("9007199254740993", "9007199254740993"),
        ("618970019642690137449562111000", "618970019642690137449562111000"), ("-98765432109876543210", "-98765432109876543210"), ("1e+30", "1e+30")];
    for (wrote, want) in cases {
        let call = if cfg!(dgx_muse) {
            muse_call("set", &[("x", wrote), ("n", "-20")])
        } else {
            format!("<tool_call>\n<function=set>\n<parameter=x>\n{wrote}\n</parameter>\n<parameter=n>\n-20\n</parameter>\n</function>\n</tool_call>")
        };
        let Some(f) = fixture_script(&call) else { return eprintln!("no checkpoint; skipped") };
        for choice in [json!("auto"), json!("required"), json!({"type": "function", "function": {"name": "set"}})] {
            for stream in [false, true] {
                let body = json!({"messages": user("x"), "tools": tools, "tool_choice": choice, "max_tokens": 200});
                let w = whole_reply(&f.app, body, stream).await;
                assert_eq!(w.calls, [("set".to_string(), format!("{{\"x\": {want}, \"n\": -20}}"))], "{wrote}, {choice}, stream {stream}");
            }
        }
    }
}

/// The events of a streamed reply, or the reply itself.
fn events(r: Value) -> Vec<Value> {
    match r["raw"].as_str() {
        Some(raw) => raw.lines().filter_map(|l| l.strip_prefix("data: ")).map(|j| serde_json::from_str(j).unwrap()).collect(),
        None => vec![r],
    }
}

/// A call that the token limit cuts, at every token: its arguments hold only whole parameters, and no route calls it
/// complete. The arguments of a cut call are open JSON: they lack the closing brace. `/v1/messages` without a stream can only give a whole object, and leaves the call out. Once `</function>` is
/// there, the call is whole.
#[tokio::test]
async fn a_call_cut_by_the_token_limit_is_never_complete() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let total = tok.encode(&read_turn()).len();
    let f = fixture_script(&read_turn()).unwrap();
    let read = &weather_tools()[1]["function"];
    let mut seen = std::collections::BTreeSet::new();
    for n in 1..=total {
        let written = tok.decode(&tok.encode(&read_turn())[..n]);
        let closed = written.contains(CLOSE);
        for stream in [false, true] {
            let w = whole_reply(&f.app, json!({"messages": user("x"), "tools": weather_tools(), "max_tokens": n}), stream).await;
            assert_eq!(w.finish, "length", "limit {n}, stream {stream}");
            let ok = |args: &str| match closed {
                true => args == r#"{"path": "src/main.py", "max_lines": 20}"#,
                false => ["{", r#"{"path": "src/main.py""#, r#"{"path": "src/main.py", "max_lines": 20"#].contains(&args),
            };
            for (_, args) in &w.calls {
                assert!(ok(args), "limit {n}, stream {stream}: {args}");
                seen.insert(args.clone());
            }
            let body = json!({"model": "m", "max_tokens": n, "messages": user("x"), "stream": stream,
                              "tools": [{"name": "read_file", "input_schema": read["parameters"]}]});
            let (s, r) = post(&f.app, "/v1/messages", body).await;
            assert_eq!(s, StatusCode::OK, "{r}");
            if stream {
                let args: Vec<String> = events(r).iter().filter_map(|e| Some(e["delta"]["partial_json"].as_str()?.to_string())).collect();
                assert_eq!(args.len(), w.calls.len(), "limit {n}: {args:?}");
                assert!(args.iter().all(|a| ok(a) || (closed && serde_json::from_str::<Value>(a).unwrap() == json!({"path": "src/main.py", "max_lines": 20}))), "limit {n}: {args:?}");
            } else {
                let calls: Vec<Value> = r["content"].as_array().unwrap().iter().filter(|b| b["type"] == "tool_use").map(|b| b["input"].clone()).collect();
                assert_eq!(calls, if closed { vec![json!({"path": "src/main.py", "max_lines": 20})] } else { vec![] }, "limit {n}");
            }
            let body = json!({"input": "x", "max_output_tokens": n, "stream": stream,
                              "tools": [{"type": "function", "name": "read_file", "parameters": read["parameters"]}]});
            let (s, r) = post(&f.app, "/v1/responses", body).await;
            assert_eq!(s, StatusCode::OK, "{r}");
            let end = match r["raw"].as_str() {
                Some(raw) => raw.lines().filter_map(|l| l.strip_prefix("data: ")).map(|j| serde_json::from_str::<Value>(j).unwrap()).last().unwrap()["response"].clone(),
                None => r,
            };
            assert_eq!(end["status"], "incomplete", "limit {n}, stream {stream}");
            for item in end["output"].as_array().unwrap().iter().filter(|i| i["type"] == "function_call") {
                assert_eq!(item["status"], if closed { "completed" } else { "incomplete" }, "limit {n}, stream {stream}: {item}");
                assert!(ok(item["arguments"].as_str().unwrap()), "limit {n}, stream {stream}: {item}");
            }
        }
    }
    assert_eq!(seen.len(), 4, "the limits reach a call without, with one and with both parameters, and the whole call: {seen:?}");
}

/// Two calls, cut at every token: the first one is whole from its `</function>` on, also when the limit cuts the second one
/// inside its name or before it, so that it is not in the reply.
#[tokio::test]
async fn a_whole_call_stays_whole_when_the_next_one_is_cut() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let call = |p: &str| format!("<tool_call>\n<function=read_file>\n<parameter=path>\n{p}\n</parameter>\n</function>\n</tool_call>\n");
    let script = if cfg!(dgx_muse) {
        format!("{}<|eom|><|start|>assistant{}", muse_call("read_file", &[("path", "a.txt")]), muse_call("read_file", &[("path", "b.txt")]))
    } else {
        call("a.txt") + &call("b.txt")
    };
    let f = fixture_script(&script).unwrap();
    let read = &weather_tools()[1]["function"];
    let (mut one, mut two) = (0, 0);
    let ids = tok.encode(&script);
    for n in 1..=ids.len() {
        let whole = tok.decode(&ids[..n]).matches(CLOSE).count();
        for stream in [false, true] {
            let w = whole_reply(&f.app, json!({"messages": user("x"), "tools": weather_tools(), "max_tokens": n}), stream).await;
            assert_eq!(w.calls.iter().filter(|c| c.1.ends_with('}')).count(), whole, "limit {n}, stream {stream}: {w:?}");
            assert!(w.calls.iter().take(whole).all(|c| c.1.ends_with('}')) && w.calls.len() <= whole + 1, "limit {n}, stream {stream}: {w:?}");
            let body = json!({"input": "x", "max_output_tokens": n, "stream": stream, "tools": [{"type": "function", "name": "read_file", "parameters": read["parameters"]}]});
            let (s, r) = post(&f.app, "/v1/responses", body).await;
            assert_eq!(s, StatusCode::OK, "{r}");
            let end = events(r).pop().unwrap();
            let end = if stream { &end["response"] } else { &end };
            let status: Vec<&str> = end["output"].as_array().unwrap().iter().filter(|i| i["type"] == "function_call").map(|i| i["status"].as_str().unwrap()).collect();
            assert_eq!((status.len(), status.iter().filter(|s| **s == "completed").count()), (w.calls.len(), whole), "limit {n}, stream {stream}: {status:?}");
            one += usize::from(whole == 1 && w.calls.len() == 1);
            two += usize::from(whole == 1 && w.calls.len() == 2);
        }
    }
    assert!(one > 2 && two > 2, "limits before the second call's name ends: {one}, after it: {two}");
}

#[tokio::test]
async fn named_tool_choice_is_forced_by_the_grammar() {
    // The script says something else entirely; the grammar overrides every
    // token it does not allow, so the reply must still be a get_weather call.
    let Some(d) = ckpt() else { return };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let call = |unit: &str| {
        if cfg!(dgx_muse) {
            muse_call("get_weather", &[("city", "Oslo"), ("unit", unit)])
        } else {
            format!("<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=unit>\n{unit}\n</parameter>\n</function>\n</tool_call>")
        }
    };
    // Muse's closing tags are longer, and the mock may fill them a byte at a time.
    let max = if cfg!(dgx_muse) { 200 } else { 100 };
    let ids = tok.encode(&call("celsius"));
    let f = fixture(&d, &tok, MockMode::Script(Arc::new(move |_| ids.clone())), 0).unwrap();
    let body = json!({"messages": user("weather in Oslo"), "tools": weather_tools(),
                      "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "max_tokens": max});
    let (_, r) = post(&f.app, "/v1/chat/completions", body).await;
    let c = &r["choices"][0];
    assert_eq!(c["finish_reason"], "stop", "a named tool choice reports stop, as OpenAI does");
    assert_eq!(c["message"]["tool_calls"][0]["function"]["arguments"], r#"{"city": "Oslo", "unit": "celsius"}"#);

    // A script that ignores the schema: the enum still comes out valid.
    let bad = tok.encode(&call("kelvin"));
    let f = fixture(&d, &tok, MockMode::Script(Arc::new(move |_| bad.clone())), 0).unwrap();
    let body = json!({"messages": user("weather"), "tools": weather_tools(),
                      "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "max_tokens": max});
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

/// A structured-output field that cannot be applied is a 400 that names it; before, the client got free text and status 200.
#[tokio::test]
async fn a_structured_output_field_is_applied_or_refused() {
    let Some(f) = fixture_script("free text") else { return eprintln!("no checkpoint; skipped") };
    let schema = json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "additionalProperties": false});
    let ask = |path: &str, more: &Value| {
        let base = if path == "/v1/completions" { json!({"prompt": "x", "max_tokens": 60}) } else { json!({"messages": user("x"), "max_tokens": 60, "chat_template_kwargs": {"enable_thinking": false}}) };
        merged(base, more.clone())
    };
    let refused = [
        (json!({"guided_regex": ["a", "b"]}), "guided_regex must be a string"),
        (json!({"guided_grammar": {"a": 1}}), "guided_grammar must be a string"),
        (json!({"guided_choice": "yes"}), "guided_choice must be a list of strings"),
        (json!({"guided_choice": ["yes", 1]}), "guided_choice must be a list of strings"),
        (json!({"guided_choice": []}), "guided_choice must be a list of strings"),
        (json!({"guided_json": 5}), "guided_json must be a JSON schema"),
        (json!({"guided_json": "[1]"}), "guided_json must be a JSON schema"),
        (json!({"structured_outputs": "json"}), "structured_outputs must be an object"),
        (json!({"structured_outputs": {"regex": 1}}), "structured_outputs.regex must be a string"),
        (json!({"structured_outputs": {"json_object": "yes"}}), "structured_outputs.json_object must be true or false"),
        (json!({"structured_outputs": {"structural_tag": "{}"}}), "structured_outputs.structural_tag is not supported"),
        (json!({"structured_outputs": {"jsn": schema}}), "structured_outputs.jsn is not supported"),
        (json!({"response_format": "json_object"}), "response_format must be an object"),
        (json!({"response_format": {}}), "response_format must be an object"),
        (json!({"response_format": {"type": "json_schema"}}), "response_format.json_schema.schema"),
        (json!({"response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": "x"}}}), "response_format.json_schema.schema"),
    ];
    for path in ["/v1/chat/completions", "/v1/completions"] {
        for (more, needle) in &refused {
            let (s, r) = post(&f.app, path, ask(path, more)).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{path} {more}: {r}");
            assert!(r["error"]["message"].as_str().unwrap().contains(needle), "{path} {more}: {r}");
        }
    }
    // Applied: the text begins as the constraint says, and not with the script's words.
    let reply = async |more: Value| {
        let (s, r) = post(&f.app, "/v1/completions", ask("/v1/completions", &more)).await;
        assert_eq!(s, StatusCode::OK, "{more}: {r}");
        r["choices"][0]["text"].as_str().unwrap().trim_start().to_string()
    };
    for more in [
        json!({"response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": schema}}}),
        json!({"response_format": {"type": "json_schema", "name": "s", "schema": schema}}),
        json!({"structured_outputs": {"json": schema, "regex": null, "disable_any_whitespace": true, "disable_additional_properties": false}}),
        json!({"structured_outputs": {"json": null}, "guided_json": schema.to_string()}),
    ] {
        let t = reply(more.clone()).await;
        assert!(t.starts_with('{') && t[1..].trim_start().starts_with("\"n\""), "{more}: {t:?}");
    }
    assert!(reply(json!({"structured_outputs": {"json_object": true}})).await.starts_with('{'));
    for more in [json!({"guided_choice": ["yes", "no"]}), json!({"structured_outputs": {"choice": ["yes", "no"]}})] {
        let t = reply(more.clone()).await;
        assert!(t == "yes" || t == "no", "{more}: {t:?}");
    }
    for more in [json!({}), json!({"response_format": null}), json!({"response_format": {"type": "text"}}), json!({"structured_outputs": null}), json!({"structured_outputs": {}}), json!({"structured_outputs": {"json_object": false}})] {
        assert_eq!(reply(more.clone()).await, "free text", "{more}");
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
    // Every POST route asks for the JSON content type, and the refusal is JSON too. The body is a good request, so the type alone decides.
    let good = json!({"model": "m", "max_tokens": 5, "prompt": "x", "input": "x", "tokens": [1], "messages": [{"role": "user", "content": "x"}]}).to_string();
    for path in ["/v1/chat/completions", "/v1/completions", "/tokenize", "/detokenize", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens"] {
        for kind in [Some("text/plain"), Some("application/x-www-form-urlencoded"), Some("multipart/form-data; boundary=x"), Some("text/plain; a=application/json"), None] {
            let mut req = axum::http::Request::post(path);
            if let Some(k) = kind {
                req = req.header("content-type", k);
            }
            let res = tower::ServiceExt::oneshot(f.app.clone(), req.body(axum::body::Body::from(good.clone())).unwrap()).await.unwrap();
            let status = res.status();
            let text = String::from_utf8(axum::body::to_bytes(res.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();
            let message = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["error"]["message"].as_str().map(str::to_string));
            if status != StatusCode::UNSUPPORTED_MEDIA_TYPE || !message.is_some_and(|m| m.contains("application/json")) {
                faults.push(format!("{path} {kind:?}: {status} {text}"));
            }
        }
        for kind in ["application/json; charset=utf-8", "Application/JSON"] {
            let req = axum::http::Request::post(path).header("content-type", kind).body(axum::body::Body::from(good.clone())).unwrap();
            let status = tower::ServiceExt::oneshot(f.app.clone(), req).await.unwrap().status();
            if status == StatusCode::UNSUPPORTED_MEDIA_TYPE {
                faults.push(format!("{path} {kind}: refused"));
            }
        }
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
        // Qwen4 takes every name of its table here too; "none" means off, which conflicts with enable_thinking.
        // Muse takes every name here too, and `enable_thinking` beside "none" is no conflict: none is its lowest effort.
        let want_kw = if cfg!(dgx_muse) {
            if effort == "bogus" { 400 } else { 200 }
        } else if common::qwen4(&ckpt().unwrap()) {
            if ["bogus", "none"].contains(&effort) { 400 } else { 200 }
        } else if ["low", "medium", "xhigh"].contains(&effort) {
            200
        } else {
            400
        };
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
        if path == "/v1/messages" {
            assert_eq!((&r["type"], &r["error"]["type"]), (&json!("error"), &json!("request_too_large")), "{path}: {r}");
        } else {
            assert_eq!(r["error"]["code"], 413, "{path}: {r}");
        }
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
    let close = if cfg!(dgx_muse) { "<|eom|>" } else { "</think>" };
    assert_eq!(tok.encode(close).len(), 1, "{close} is one token");
    let (hidden, mut visible) = turn_ids(&tok, hidden_text, "\n\nThe answer is 156.");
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

/// A call inside the thinking does not end it: the model thinks on until `</think>`. With `include_reasoning` false that
/// text is nowhere in the response either, and a stop string in it does not end the answer.
#[cfg(not(dgx_muse))]
#[tokio::test]
async fn the_thinking_behind_a_call_stays_hidden() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let script = tok.encode("First.<tool_call>\n<function=f>\n</function>\n</tool_call>SECRETWORD and HALT here.</think>\n\nThe answer is 156.");
    let f = fixture(&d, &tok, MockMode::Script(Arc::new(move |_p: &[u32]| script.clone())), 0).unwrap();
    for stream in [false, true] {
        let body = |include: bool, stop: Value| {
            json!({"messages": user("x"), "stream": stream, "max_tokens": 200, "logprobs": true, "top_logprobs": 0, "stop": stop, "include_reasoning": include,
                   "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}], "chat_template_kwargs": {"enable_thinking": true}})
        };
        let text = |r: &ChatReply| r.entries.iter().map(|e| e["token"].as_str().unwrap()).collect::<String>();
        let r = chat_once(&f.app, body(false, Value::Null), "hidden").await;
        assert!(!r.raw.contains("SECRET") && !text(&r).contains("SECRET"), "stream {stream}: {}", r.raw);
        assert!(text(&r).contains("The answer is 156.") && r.content.contains("The answer is 156."), "stream {stream}: {}", r.raw);
        let r = chat_once(&f.app, body(true, Value::Null), "shown").await;
        assert!(text(&r).contains("SECRET") && r.reasoning.contains("SECRETWORD and HALT here."), "stream {stream}: {}", r.raw);
        let r = chat_once(&f.app, body(true, json!("HALT")), "stop").await;
        assert!(r.content.contains("The answer is 156."), "stream {stream}: {}", r.raw);
        let r = chat_once(&f.app, body(true, json!("answer")), "stop in the answer").await;
        assert!(r.content.trim() == "The", "stream {stream}: {}", r.raw);
    }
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
    let thought_text = "SECRETWORD is the hidden reasoning.\n";
    let (hidden, mut visible) = turn_ids(&tok, thought_text, "\n\nThe answer is 156.");
    let script: Vec<u32> = hidden.iter().chain(&visible).copied().collect();
    visible.push(tok.im_end);
    // The hidden tokens whose text a response must not hold. Muse's headers spell words that every response holds (the
    // role, "assistant"), so for it these are the reasoning and its end; the exact entry lists below cover the headers.
    let secret: Vec<u32> = if cfg!(dgx_muse) { tok.encode(&format!("{thought_text}<|eom|>")) } else { hidden.clone() };
    let f = fixture(&d, &tok, MockMode::Script(Arc::new(move |_p: &[u32]| script.clone())), 0).unwrap();
    let k = 3u32;
    // Strings only a hidden token (or its alternatives) can produce: not the text of a visible token or alternative.
    let shown: std::collections::HashSet<String> = visible.iter().flat_map(|&v| mock_entry(&tok, v, k).1).collect();
    let forbidden: Vec<String> = secret.iter().map(|&h| tok.decode(&[h])).filter(|s| !s.trim().is_empty() && !shown.contains(s)).collect();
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
    let visible_text = "\n\nThe answer is 156.";
    let (hidden, visible) = turn_ids(&tok, "SECRETWORD is the hidden reasoning.\n", visible_text);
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

/// Qwen4 shows a tool without a `function` object to the model as a function. Then the types of its arguments, a choice by
/// name and `required` work as with the usual form, and the prompt is the same.
#[tokio::test]
async fn qwen4_a_bare_tool_works_like_a_wrapped_one() {
    let call = "<tool_call>\n<function=f>\n<parameter=count>\n5\n</parameter>\n</function>\n</tool_call>";
    let Some(f) = fixture_script(call) else { return eprintln!("no checkpoint; skipped") };
    if !common::qwen4(&ckpt().unwrap()) {
        return eprintln!("a rule of Qwen4's encoder; skipped");
    }
    let bare = json!({"name": "f", "description": "d", "parameters": {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}});
    let wrapped = json!({"type": "function", "function": bare});
    for choice in [json!("auto"), json!("required"), json!({"type": "function", "function": {"name": "f"}})] {
        let mut calls = Vec::new();
        for tool in [&bare, &wrapped] {
            let body = json!({"messages": user("x"), "max_tokens": 200, "tools": [tool], "tool_choice": choice, "chat_template_kwargs": {"enable_thinking": false}});
            let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
            assert_eq!(s, StatusCode::OK, "{choice}: {r}");
            let c = &r["choices"][0]["message"]["tool_calls"][0]["function"];
            assert_eq!(c["name"], "f", "{choice}: {r}");
            calls.push((c["arguments"].clone(), r["usage"]["prompt_tokens"].clone()));
        }
        assert_eq!(calls[0], calls[1], "{choice}");
        assert!(choice != "auto" || calls[0].0 == "{\"count\": 5}", "{:?}", calls[0]);
    }
}

/// `temperature`, `top_p` and `min_p` of a wrong type or range are a 400 that names the field, on every route that reads them.
#[tokio::test]
async fn sampling_numbers_are_validated() {
    let Some(f) = fixture_script("ok") else { return eprintln!("no checkpoint; skipped") };
    let base = |path: &str| match path {
        "/v1/completions" => json!({"prompt": "x", "max_tokens": 4}),
        "/v1/messages" => json!({"model": "m", "messages": user("x"), "max_tokens": 4}),
        "/v1/responses" => json!({"input": "x", "max_output_tokens": 4}),
        _ => json!({"messages": user("x"), "max_tokens": 4}),
    };
    for path in ["/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"] {
        let mut cases = vec![("temperature", json!("0.2"), false), ("temperature", json!(-1), false), ("temperature", json!(1e300), false), ("temperature", json!([1]), false)];
        cases.extend([("top_p", json!("0.9"), false), ("top_p", json!(7), false), ("top_p", json!(-0.1), false), ("top_p", json!(true), false)]);
        cases.extend([("temperature", json!(0), true), ("temperature", json!(2.5), true), ("temperature", json!(null), true), ("top_p", json!(0), true), ("top_p", json!(1), true), ("top_p", json!(null), true)]);
        if path.ends_with("completions") {
            cases.extend([("min_p", json!("0.1"), false), ("min_p", json!(2), false), ("min_p", json!(0.1), true)]);
        }
        for (key, v, ok) in cases {
            let mut body = base(path);
            body[key] = v.clone();
            let (s, r) = post(&f.app, path, body).await;
            assert_eq!(s, if ok { StatusCode::OK } else { StatusCode::BAD_REQUEST }, "{path} {key} {v}: {r}");
            assert!(ok || r["error"]["message"].as_str().unwrap().contains(&format!("{key} must be a number")), "{path} {key} {v}: {r}");
        }
    }
}

/// An answer that begins with an indented line keeps the indentation on every route, streamed or not.
#[tokio::test]
async fn the_indentation_of_the_first_line_stays() {
    for thinks in [false, true] {
        let reply = if thinks { turn("plan", "\n\n    return x") } else { "    return x".to_string() };
        let Some(f) = fixture_script(&reply) else { return eprintln!("no checkpoint; skipped") };
        if cfg!(dgx_muse) {
            return eprintln!("Muse's text goes through as written; skipped");
        }
        let effort = if thinks { "high" } else { "none" };
        for stream in [false, true] {
            let messages = json!({"model": "m", "messages": user("x"), "max_tokens": 60, "stream": stream, "thinking": {"type": if thinks { "adaptive" } else { "disabled" }}});
            let responses = json!({"input": "x", "max_output_tokens": 60, "stream": stream, "reasoning": {"effort": effort}});
            for (path, body) in [("/v1/messages", messages), ("/v1/responses", responses)] {
                let (s, r) = post(&f.app, path, body).await;
                assert_eq!(s, StatusCode::OK, "{path}: {r}");
                let text: String = if stream {
                    events(r).iter().filter(|e| e["delta"]["type"] == "text_delta" || e["type"] == "response.output_text.delta").map(|e| e["delta"]["text"].as_str().or(e["delta"].as_str()).unwrap().to_string()).collect()
                } else if path == "/v1/messages" {
                    r["content"].as_array().unwrap().iter().filter_map(|b| b["text"].as_str()).collect::<String>()
                } else {
                    r["output"].as_array().unwrap().iter().filter(|i| i["type"] == "message").map(|i| i["content"][0]["text"].as_str().unwrap()).collect()
                };
                assert_eq!(text, "    return x", "{path} thinks {thinks} stream {stream}");
            }
        }
    }
}

/// The counters of the prefix cache are the sums of what the answers' usage said, on every route, streamed or not.
#[tokio::test]
async fn metrics_count_the_prompt_tokens_that_the_cache_served() {
    let Some(f) = fixture_script("hello") else { return eprintln!("no checkpoint; skipped") };
    let counters = |text: &str| {
        ["queries", "hits"].map(|n| text.lines().find_map(|l| l.strip_prefix(&format!("vllm:prefix_cache_{n}_total{{"))?.rsplit(' ').next()?.parse::<u64>().ok()).unwrap_or_else(|| panic!("no {n}: {text}")))
    };
    let text = metrics_text(&f.app).await;
    assert_eq!(counters(&text), [0, 0]);
    let (mut asked, mut served) = (0, 0);
    for cached in [0u64, 5] {
        f.engine.set_cached_tokens(cached as usize);
        let msgs = user("one two three four five six seven");
        for (route, body) in [
            ("/v1/chat/completions", json!({"messages": msgs, "max_tokens": 8})),
            ("/v1/completions", json!({"prompt": "one two three four five six seven eight", "max_tokens": 8})),
            ("/v1/messages", json!({"model": "m", "messages": msgs, "max_tokens": 8})),
            ("/v1/responses", json!({"input": "one two three four five six seven", "max_output_tokens": 8})),
        ] {
            let (s, r) = post(&f.app, route, body).await;
            assert_eq!(s, StatusCode::OK, "{route}: {r}");
            let u = &r["usage"];
            let n = |v: &Value| v.as_u64().unwrap_or(0);
            let hit = n(&u["prompt_tokens_details"]["cached_tokens"]) + n(&u["input_tokens_details"]["cached_tokens"]) + n(&u["cache_read_input_tokens"]);
            assert_eq!(hit, cached, "{route}: {u}");
            // Anthropic's input_tokens leaves out the tokens that the cache served.
            asked += n(&u["prompt_tokens"]) + n(&u["input_tokens"]) + n(&u["cache_read_input_tokens"]);
            served += hit;
        }
        let w = whole_reply(&f.app, json!({"messages": msgs, "max_tokens": 8}), true).await;
        assert_eq!(w.finish, "stop");
        let (s, r) = post(&f.app, "/v1/chat/completions", json!({"messages": msgs, "max_tokens": 8})).await;
        assert_eq!(s, StatusCode::OK);
        // The streamed request had the same prompt as this one.
        asked += 2 * r["usage"]["prompt_tokens"].as_u64().unwrap();
        served += 2 * cached;
    }
    // A request that is refused counts nowhere.
    let (s, _) = post(&f.app, "/v1/chat/completions", json!({"messages": []})).await;
    assert_ne!(s, StatusCode::OK);
    let text = metrics_text(&f.app).await;
    assert_eq!(counters(&text), [asked, served]);
}

async fn metrics_text(app: &axum::Router) -> String {
    let resp = app.clone().oneshot(Request::get("/metrics").body(Body::empty()).unwrap()).await.unwrap();
    String::from_utf8(resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap()
}
