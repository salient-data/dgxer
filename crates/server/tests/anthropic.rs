//! In-process tests of the Anthropic Messages API (`/v1/messages`,
//! `/v1/messages/count_tokens`) with scripted mock engines, CPU only. Like
//! tests/http.rs they need the checkpoint's tokenizer.json,
//! chat_template.jinja and generation_config.json (found as
//! dgx_model::default_checkpoint_dir does, or `$DGX_CHECKPOINT`); without
//! them each test returns early with a note.

mod common;

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::engine::{Engine, EngineEvent, GenerateRequest, RequestHandle, RequestId};
use dgx_server::mock::MockMode;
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
    tok: Tokenizer,
    /// The prompt of the last request the mock received.
    prompt: Arc<Mutex<Vec<u32>>>,
}

impl Fixture {
    fn last_prompt(&self) -> String {
        self.tok.decode(&self.prompt.lock().unwrap())
    }
}

/// The checkpoint is Qwen4's, whose prompts and effort names differ ([`common::qwen4`]).
fn qwen4() -> bool {
    common::qwen4(&ckpt().expect("a fixture was made"))
}

/// The message of a user holding `content`, as the model's prompt format writes it.
fn user_block(content: &str) -> String {
    if cfg!(dgx_muse) { format!("<|start|>user<|message|>{content}<|eot|>") } else { format!("<|im_start|>user\n{content}<|im_end|>") }
}

/// The end of a prompt that leaves the think block closed, and of one that leaves it open.
fn thinking_off_tail() -> &'static str {
    if qwen4() { "<|im_start|>assistant\n<think></think>" } else { "<|im_start|>assistant\n<think>\n\n</think>\n\n" }
}

fn thinking_on_tail() -> &'static str {
    if cfg!(dgx_muse) {
        // Muse's generation prompt is the same for every request: it always reasons.
        "<|start|>assistant"
    } else if qwen4() {
        "<|im_start|>assistant\n<think>"
    } else {
        "<|im_start|>assistant\n<think>\n"
    }
}

/// A server whose mock emits `reply` (encoded with the tokenizer, so
/// `</think>` and `<tool_call>` become their single tokens) for every request
/// and records the prompt it was given.
fn fixture(reply: &str) -> Option<Fixture> {
    fixture_len(reply, 262_144)
}

fn fixture_len(reply: &str, max_model_len: usize) -> Option<Fixture> {
    let d = ckpt()?;
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let ids = tok.encode(reply);
    let prompt = Arc::new(Mutex::new(Vec::new()));
    let p2 = prompt.clone();
    let mode = MockMode::Script(Arc::new(move |p: &[u32]| {
        *p2.lock().unwrap() = p.to_vec();
        ids.clone()
    }));
    let engine = dgx_server::mock_engine(&tok, mode, Duration::ZERO).unwrap();
    let state = common::app_state_thinking_off(&d, engine, "qwen3.8-flash-next", max_model_len).unwrap();
    Some(Fixture { app: dgx_server::api::router(state), tok, prompt })
}

/// POSTs `body` with the headers Claude Code sends, returning status and the
/// raw body.
async fn post_raw(app: &axum::Router, path: &str, body: String) -> (StatusCode, String) {
    let req = Request::post(path)
        .header("content-type", "application/json")
        .header("x-api-key", "sk-ant-ignored")
        .header("anthropic-version", "2023-06-01")
        .header("anthropic-beta", "claude-code-20250219,interleaved-thinking-2025-05-14")
        .body(Body::from(body))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn post(app: &axum::Router, path: &str, body: Value) -> (StatusCode, Value) {
    let (s, raw) = post_raw(app, path, body.to_string()).await;
    (s, serde_json::from_str(&raw).unwrap_or_else(|_| json!({"raw": raw})))
}

/// Parses an SSE body into (event name, data) pairs, checking that every
/// event's name equals its data's `type`.
fn sse_events(raw: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    for frame in raw.split("\n\n").filter(|f| !f.trim().is_empty()) {
        let mut name = None;
        let mut data = String::new();
        for line in frame.lines() {
            if let Some(n) = line.strip_prefix("event: ").or_else(|| line.strip_prefix("event:")) {
                name = Some(n.trim().to_string());
            } else if let Some(d) = line.strip_prefix("data: ").or_else(|| line.strip_prefix("data:")) {
                data.push_str(d);
            }
        }
        let name = name.unwrap_or_else(|| panic!("frame without an event name: {frame:?}"));
        let v: Value = serde_json::from_str(&data).unwrap_or_else(|e| panic!("{data:?}: {e}"));
        assert_eq!(v["type"], name.as_str(), "{frame}");
        out.push((name, v));
    }
    out
}

fn tools() -> Value {
    json!([
        {"name": "get_weather", "description": "Current weather for a city.",
         "input_schema": {"type": "object", "properties": {"city": {"type": "string"},
                          "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"]}},
        {"name": "read_file", "description": "Read a file from the repository.", "cache_control": {"type": "ephemeral"},
         "input_schema": {"type": "object", "properties": {"path": {"type": "string"},
                          "max_lines": {"type": "integer"}}, "required": ["path"]}},
        {"type": "web_search_20250305", "name": "web_search", "max_uses": 2}
    ])
}

const READ_CALL: &str = "I'll read it.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n<parameter=max_lines>\n20\n</parameter>\n</function>\n</tool_call>";

/// The call of [`READ_CALL`] as Muse writes it, as the answer's only message.
const MUSE_CALL: &str = concat!(
    " to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n",
    "<atem:parameter name=\"path\">src/main.py</atem:parameter>\n<atem:parameter name=\"max_lines\">20</atem:parameter>\n",
    "</atem:invoke>\n</atem:function_calls>",
);

/// [`READ_CALL`], a line of text and the call, as the loaded model writes it.
fn read_turn() -> String {
    if cfg!(dgx_muse) {
        format!(" to=commentary<|message|>I'll read it.<|eom|><|start|>assistant{MUSE_CALL}")
    } else {
        READ_CALL.to_string()
    }
}

/// The call alone.
fn bare_call() -> String {
    if cfg!(dgx_muse) { MUSE_CALL.to_string() } else { READ_CALL.trim_start_matches("I'll read it.\n\n").to_string() }
}

#[tokio::test]
async fn text_reply_has_the_messages_shape() {
    let Some(f) = fixture("ready") else { return eprintln!("no checkpoint; skipped") };
    let body = json!({
        "model": "claude-sonnet-4-5-20250929", "max_tokens": 64,
        "system": [{"type": "text", "text": "You are terse.", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Reply with: ready", "cache_control": {"type": "ephemeral"}}]}],
        "metadata": {"user_id": "u"}, "service_tier": "auto", "some_future_field": {"x": 1},
    });
    // Claude Code appends ?beta=true.
    let (s, r) = post(&f.app, "/v1/messages?beta=true", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(r["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(r["type"], "message");
    assert_eq!(r["role"], "assistant");
    assert_eq!(r["model"], "claude-sonnet-4-5-20250929", "the requested model id is echoed");
    assert_eq!(r["content"], json!([{"type": "text", "text": "ready"}]));
    assert_eq!(r["stop_reason"], "end_turn");
    assert_eq!(r["stop_sequence"], Value::Null);
    assert_eq!(r["usage"]["output_tokens"], 2, "ready + <|im_end|>");
    assert!(r["usage"]["input_tokens"].as_u64().unwrap() > 5);
    let p = f.last_prompt();
    if cfg!(dgx_muse) {
        // Muse reasons without being asked, at its highest strength, and has one system message of its own.
        assert!(p.contains(".\n\nYou are terse.\n\nReasoning strength: 512."), "{p}");
        assert!(p.contains(&user_block("Reply with: ready")) && p.ends_with("<|start|>assistant"), "{p}");
        return;
    }
    assert!(p.contains("<|im_start|>system\nYou are terse.<|im_end|>"), "{p}");
    assert!(p.contains("<|im_start|>user\nReply with: ready<|im_end|>"), "{p}");
    // Thinking off (the server default) unless asked for.
    assert!(p.ends_with(thinking_off_tail()), "{p}");
}

#[tokio::test]
async fn stop_sequence_and_max_tokens() {
    let Some(f) = fixture("Monday\nTuesday\nWednesday\nThursday\nFriday\n") else { return };
    let body = json!({"model": "m", "max_tokens": 100, "stop_sequences": ["Thursday"], "messages": [{"role": "user", "content": "days"}]});
    let (_, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(r["content"][0]["text"], "Monday\nTuesday\nWednesday\n");
    assert_eq!(r["stop_reason"], "stop_sequence");
    assert_eq!(r["stop_sequence"], "Thursday");
    let body = json!({"model": "m", "max_tokens": 2, "messages": [{"role": "user", "content": "days"}]});
    let (_, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(r["stop_reason"], "max_tokens");
    assert_eq!(r["usage"]["output_tokens"], 2);
}

/// An answer that the end of the context cuts, because the request asked for more tokens than there was room, says so. One
/// that ends at the request's own limit says `max_tokens`, also when that limit is exactly the room.
#[tokio::test]
async fn the_end_of_the_context_has_its_own_stop_reason() {
    let ask = |max: usize, stream: bool| json!({"model": "m", "max_tokens": max, "stream": stream, "messages": [{"role": "user", "content": "days"}]});
    let Some(f) = fixture("Monday\nTuesday\nWednesday\n") else { return eprintln!("no checkpoint; skipped") };
    let (_, r) = post(&f.app, "/v1/messages", ask(1, false)).await;
    let prompt = r["usage"]["input_tokens"].as_u64().unwrap() as usize;
    let f = fixture_len("Monday\nTuesday\nWednesday\n", prompt + 3).unwrap();
    for (max, want) in [(2, "max_tokens"), (3, "max_tokens"), (4, "model_context_window_exceeded"), (128_000, "model_context_window_exceeded")] {
        let (s, r) = post(&f.app, "/v1/messages", ask(max, false)).await;
        assert_eq!((s, &r["stop_reason"]), (StatusCode::OK, &json!(want)), "max_tokens {max}: {r}");
        assert_eq!(r["usage"]["output_tokens"], max.min(3), "max_tokens {max}");
        let (_, raw) = post_raw(&f.app, "/v1/messages", ask(max, true).to_string()).await;
        assert!(raw.contains(&format!("\"stop_reason\":\"{want}\"")), "max_tokens {max}: {raw}");
    }
    // An answer that ends by itself is not cut, whatever the request asked for.
    let f = fixture_len("Hi", prompt + 3).unwrap();
    let (_, r) = post(&f.app, "/v1/messages", ask(128_000, false)).await;
    assert_eq!(r["stop_reason"], "end_turn", "{r}");
}

#[tokio::test]
async fn tool_use_then_tool_result_round_trip() {
    let Some(f) = fixture(&read_turn()) else { return };
    let ask = json!({"role": "user", "content": "first 20 lines of src/main.py"});
    let body = json!({"model": "claude-opus-4-1", "max_tokens": 200, "tools": tools(), "tool_choice": {"type": "auto"}, "messages": [ask]});
    let (s, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(r["stop_reason"], "tool_use");
    let c = r["content"].as_array().unwrap();
    assert_eq!(c.len(), 2, "{r}");
    assert_eq!(c[0], json!({"type": "text", "text": "I'll read it."}));
    assert_eq!(c[1]["type"], "tool_use");
    assert_eq!(c[1]["name"], "read_file");
    assert_eq!(c[1]["input"], json!({"path": "src/main.py", "max_lines": 20}), "max_lines typed by the schema");
    let tool_id = c[1]["id"].as_str().unwrap().to_string();
    assert!(tool_id.starts_with("toolu_"));
    // The server tool is left out of the prompt; the custom tools are in it.
    let p = f.last_prompt();
    assert!(p.contains("\"name\": \"read_file\"") && !p.contains("web_search"), "{p}");

    // The next turn: the assistant reply (with a prior thinking block) and
    // the tool result go back in.
    let mut assistant = r["content"].clone();
    assistant.as_array_mut().unwrap().insert(0, json!({"type": "thinking", "thinking": "The user wants the file.", "signature": "anything"}));
    assistant.as_array_mut().unwrap().push(json!({"type": "redacted_thinking", "data": "opaque"}));
    let body = json!({"model": "claude-opus-4-1", "max_tokens": 200, "tools": tools(), "messages": [
        ask,
        {"role": "assistant", "content": assistant},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": tool_id, "content": [{"type": "text", "text": "print('hi')"}, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]},
            {"type": "tool_result", "tool_use_id": "toolu_other", "content": "no such file", "is_error": true},
            {"type": "text", "text": "Now summarize."}
        ]}
    ]});
    let (s, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    let want_assistant = "<|im_start|>assistant\n<think>\nThe user wants the file.\n</think>\n\nI'll read it.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n<parameter=max_lines>\n20\n</parameter>\n</function>\n</tool_call><|im_end|>";
    // Qwen4 writes no line breaks around the think block or before the call, and gives each tool result a turn.
    let (want_assistant, first_result, last_result) = if cfg!(dgx_muse) {
        // A result whose call is not in the request is named by its id.
        ("<|start|>assistant to=self<|message|>The user wants the file.<|eom|><|start|>assistant to=commentary<|message|>I'll read it.<|eom|><|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">src/main.py</atem:parameter>\n<atem:parameter name=\"max_lines\">20</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>",
         "<|start|>tool read_file<|message|><tool_output name=\"read_file\">\nprint('hi')\n\n[image omitted",
         "<|start|>tool toolu_other<|message|><tool_output name=\"toolu_other\">\nError: no such file\n</tool_output><|eot|><|start|>user<|message|>Now summarize.<|eot|>")
    } else if qwen4() {
        ("<|im_start|>assistant\n<think>The user wants the file.</think>I'll read it.<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n<parameter=max_lines>\n20\n</parameter>\n</function>\n</tool_call><|im_end|>",
         "<|im_start|>tool\nprint('hi')\n\n[image omitted",
         "<|im_start|>tool\nError: no such file\n<|im_end|>\n<|im_start|>user\nNow summarize.<|im_end|>")
    } else {
        (want_assistant,
         "<|im_start|>user\n<tool_response>\nprint('hi')\n\n[image omitted",
         "<tool_response>\nError: no such file\n</tool_response><|im_end|>\n<|im_start|>user\nNow summarize.<|im_end|>")
    };
    assert!(p.contains(want_assistant), "{p}");
    assert!(p.contains(first_result), "{p}");
    assert!(p.contains(last_result), "{p}");

    // tool_choice none suppresses calls; tool forces the named call (through
    // the grammar, with a script that is the bare call).
    let body = json!({"model": "m", "max_tokens": 200, "tools": tools(), "tool_choice": {"type": "none"},
                      "messages": [{"role": "user", "content": "x"}]});
    let (_, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(r["stop_reason"], "end_turn");
    assert!(r["content"].as_array().unwrap().iter().all(|b| b["type"] == "text"), "{r}");
    let f = fixture(&bare_call()).unwrap();
    for choice in [json!({"type": "tool", "name": "read_file"}), json!({"type": "any"})] {
        let body = json!({"model": "m", "max_tokens": 200, "tools": tools(), "tool_choice": choice, "messages": [{"role": "user", "content": "x"}]});
        let (_, r) = post(&f.app, "/v1/messages", body).await;
        assert_eq!(r["stop_reason"], "tool_use", "{choice}: {r}");
        assert_eq!(r["content"], json!([{"type": "tool_use", "id": r["content"][0]["id"], "name": "read_file",
                                         "input": {"path": "src/main.py", "max_lines": 20}}]), "{choice}");
    }
}

/// A whole number that 64 bits do not hold reaches the client with every digit, on all three routes. The replies are read
/// as text, because a JSON value of this test would round the number too.
#[tokio::test]
async fn a_long_whole_number_in_a_call_keeps_every_digit() {
    // The second one is beyond every floating-point number.
    for long in ["123456789012345678901234567".to_string(), "1234567890".repeat(32)] {
        a_whole_number_keeps_every_digit(&long).await;
    }
}

async fn a_whole_number_keeps_every_digit(long: &str) {
    let call = bare_call().replace("20", long);
    assert!(call.contains(long), "{call}");
    let Some(f) = fixture(&call) else { return eprintln!("no checkpoint; skipped") };
    let schema = json!({"type": "object", "properties": {"path": {"type": "string"}, "max_lines": {"type": "integer"}}, "required": ["path"]});
    let user = json!([{"role": "user", "content": "x"}]);
    for stream in [false, true] {
        let messages = json!({"model": "m", "max_tokens": 600, "stream": stream, "tools": tools(), "messages": user});
        let chat = json!({"model": "m", "max_tokens": 600, "stream": stream, "messages": user,
                          "tools": [{"type": "function", "function": {"name": "read_file", "parameters": schema}}]});
        let responses = json!({"model": "m", "max_output_tokens": 600, "stream": stream, "input": "x",
                               "tools": [{"type": "function", "name": "read_file", "parameters": schema}]});
        for (path, body) in [("/v1/messages", messages), ("/v1/chat/completions", chat), ("/v1/responses", responses)] {
            let (s, raw) = post_raw(&f.app, path, body.to_string()).await;
            assert_eq!(s, StatusCode::OK, "{path}: {raw}");
            // A stream may cut the arguments in parts: join them. In a string, the quotes of the arguments are escaped.
            let text = if stream {
                let events = raw.lines().filter_map(|l| serde_json::from_str::<Value>(l.strip_prefix("data: ")?).ok());
                events.filter_map(|e| {
                    let chat = &e["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"];
                    let response = if e["type"] == "response.function_call_arguments.delta" { &e["delta"] } else { &Value::Null };
                    [&e["delta"]["partial_json"], chat, response].into_iter().find_map(Value::as_str).map(str::to_string)
                }).collect::<String>()
            } else {
                raw.replace("\\\"", "\"")
            };
            assert!(text.contains(&format!("\"max_lines\": {long}}}")), "{path}, stream {stream}: {text}");
        }
        if !stream {
            // A JSON value of this test cannot hold a number beyond every floating-point number: a short one takes its place.
            let (_, raw) = post_raw(&f.app, "/v1/messages", json!({"model": "m", "max_tokens": 600, "tools": tools(), "messages": user}).to_string()).await;
            let r: Value = serde_json::from_str(&raw.replace(long, "20")).unwrap();
            let keys: Vec<&String> = r.as_object().unwrap().keys().collect();
            assert_eq!((keys.len(), &r["stop_reason"], &r["content"][0]["input"]["path"]), (8, &json!("tool_use"), &json!("src/main.py")), "{r}");
        }
    }
}

#[tokio::test]
async fn stream_emits_the_event_sequence() {
    let reply = if cfg!(dgx_muse) {
        format!(" to=self<|message|>Let me look.\n<|eom|><|start|>assistant{}", read_turn())
    } else {
        format!("Let me look.\n</think>\n\n{READ_CALL}")
    };
    let Some(f) = fixture(&reply) else { return };
    let body = json!({"model": "claude-opus-4-1", "max_tokens": 300, "stream": true, "tools": tools(),
                      "thinking": {"type": "enabled", "budget_tokens": 200},
                      "messages": [{"role": "user", "content": "first 20 lines of src/main.py"}]});
    let (s, raw) = post_raw(&f.app, "/v1/messages", body.to_string()).await;
    assert_eq!(s, StatusCode::OK, "{raw}");
    let ev = sse_events(&raw);
    let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).filter(|n| *n != "ping").collect();
    assert_eq!(names.first(), Some(&"message_start"));
    assert_eq!(&names[names.len() - 2..], &["message_delta", "message_stop"]);
    assert_eq!(ev[1].0, "ping");
    let start = &ev[0].1["message"];
    assert_eq!(start["model"], "claude-opus-4-1");
    assert_eq!(start["content"], json!([]));
    assert!(start["usage"]["input_tokens"].as_u64().unwrap() > 0);

    // Blocks: open, deltas of their own index, close, in order.
    let mut blocks: Vec<(Value, String)> = Vec::new();
    let mut open: Option<usize> = None;
    let mut signatures = 0;
    for (name, v) in &ev {
        match name.as_str() {
            "content_block_start" => {
                assert!(open.is_none(), "block started while {open:?} is open");
                let i = v["index"].as_u64().unwrap() as usize;
                assert_eq!(i, blocks.len());
                blocks.push((v["content_block"].clone(), String::new()));
                open = Some(i);
            }
            "content_block_delta" => {
                let i = v["index"].as_u64().unwrap() as usize;
                assert_eq!(Some(i), open);
                let d = &v["delta"];
                let piece = match d["type"].as_str().unwrap() {
                    "thinking_delta" => d["thinking"].as_str().unwrap(),
                    "text_delta" => d["text"].as_str().unwrap(),
                    "input_json_delta" => d["partial_json"].as_str().unwrap(),
                    "signature_delta" => {
                        signatures += 1;
                        assert!(!d["signature"].as_str().unwrap().is_empty());
                        ""
                    }
                    t => panic!("unexpected delta {t}"),
                };
                let kind = blocks[i].0["type"].as_str().unwrap();
                let ok = match d["type"].as_str().unwrap() {
                    "thinking_delta" | "signature_delta" => kind == "thinking",
                    "text_delta" => kind == "text",
                    _ => kind == "tool_use",
                };
                assert!(ok, "{} in a {kind} block", d["type"]);
                blocks[i].1.push_str(piece);
            }
            "content_block_stop" => {
                assert_eq!(open.take(), Some(v["index"].as_u64().unwrap() as usize));
            }
            _ => {}
        }
    }
    assert!(open.is_none());
    assert_eq!(blocks.len(), 3, "{blocks:?}");
    assert_eq!(blocks[0].0["type"], "thinking");
    assert_eq!(blocks[0].1, "Let me look.\n");
    assert_eq!(signatures, 1);
    assert_eq!(blocks[1].0["type"], "text");
    assert_eq!(blocks[1].1, "I'll read it.");
    assert_eq!(blocks[2].0["type"], "tool_use");
    assert_eq!(blocks[2].0["name"], "read_file");
    assert!(blocks[2].0["id"].as_str().unwrap().starts_with("toolu_"));
    assert_eq!(blocks[2].0["input"], json!({}));
    let input: Value = serde_json::from_str(&blocks[2].1).unwrap();
    assert_eq!(input, json!({"path": "src/main.py", "max_lines": 20}));

    let md = &ev.iter().find(|(n, _)| n == "message_delta").unwrap().1;
    assert_eq!(md["delta"]["stop_reason"], "tool_use");
    assert!(md["usage"]["output_tokens"].as_u64().unwrap() > 10);
    assert!(f.last_prompt().ends_with(thinking_on_tail()), "thinking enabled");
    // Muse's tail says nothing of thinking: its strength line does.
    assert!(!cfg!(dgx_muse) || f.last_prompt().contains("Reasoning strength: 512."), "{}", f.last_prompt());
}

/// Muse states a strength for each effort, has no way not to reason, and reasons at its highest strength when the
/// request says nothing.
#[cfg(dgx_muse)]
#[tokio::test]
async fn muse_effort_levels_are_accepted_on_both_apis() {
    let Some(f) = fixture("ok") else { return };
    let line = |strength: u32| format!("Reasoning strength: {strength}.");
    for (effort, strength) in [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512), ("max", 512), ("minimal", 8)] {
        let body = json!({"model": "claude-opus-4-5", "max_tokens": 8, "thinking": {"type": "adaptive"}, "output_config": {"effort": effort},
                          "messages": [{"role": "user", "content": "hi"}]});
        let (s, r) = post(&f.app, "/v1/messages", body).await;
        assert_eq!(s, StatusCode::OK, "messages effort {effort}: {r}");
        let p = f.last_prompt();
        assert!(p.contains(&line(strength)) && p.ends_with("<|start|>assistant"), "{effort}: {p}");
        let body = json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": effort, "max_tokens": 4});
        let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
        assert_eq!(s, StatusCode::OK, "chat effort {effort}: {r}");
        assert_eq!(f.last_prompt(), p, "{effort}: both APIs render the same prompt");
    }
    // A top-level effort is read too; effort none is the lowest strength.
    let body = json!({"model": "m", "max_tokens": 8, "thinking": {"type": "enabled", "budget_tokens": 4}, "effort": "none",
                      "messages": [{"role": "user", "content": "hi"}]});
    let (s, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(f.last_prompt().contains(&line(8)), "{}", f.last_prompt());
    // An effort without a thinking field counts; thinking disabled is the lowest strength whatever the effort.
    for (thinking, strength) in [(Value::Null, 256), (json!({"type": "disabled"}), 8)] {
        let body = json!({"model": "m", "max_tokens": 8, "thinking": thinking, "output_config": {"effort": "high"},
                          "messages": [{"role": "user", "content": "hi"}]});
        let (s, r) = post(&f.app, "/v1/messages", body).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        assert!(f.last_prompt().contains(&line(strength)), "{thinking}: {}", f.last_prompt());
    }
    let body = json!({"model": "m", "max_tokens": 8, "output_config": {"effort": "extreme"}, "messages": [{"role": "user", "content": "hi"}]});
    let (s, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(r["error"]["type"], "invalid_request_error");
}

#[cfg(not(dgx_muse))]
#[tokio::test]
async fn effort_levels_are_accepted_on_both_apis() {
    let Some(f) = fixture("ok") else { return };
    let instruction = |level: &str| format!("Reasoning effort is set to {level}.");
    // Each model's own table of effort names. Qwen4 reads "medium" as its level "high".
    let levels = if qwen4() {
        [("low", Some("low")), ("medium", Some("high")), ("high", Some("high")), ("xhigh", Some("xhigh")), ("max", Some("xhigh")), ("minimal", Some("low"))]
    } else {
        [("low", Some("low")), ("medium", None), ("high", Some("xhigh")), ("xhigh", Some("xhigh")), ("max", Some("xhigh")), ("minimal", Some("low"))]
    };
    for (effort, level) in levels {
        // Anthropic: output_config.effort with adaptive thinking.
        let body = json!({"model": "claude-opus-4-5", "max_tokens": 8, "thinking": {"type": "adaptive"}, "output_config": {"effort": effort},
                          "messages": [{"role": "user", "content": "hi"}]});
        let (s, r) = post(&f.app, "/v1/messages", body).await;
        assert_eq!(s, StatusCode::OK, "messages effort {effort}: {r}");
        let p = f.last_prompt();
        match level {
            // medium has no instruction line in the template.
            None => assert!(!p.contains("Reasoning effort is set to"), "{effort}: {p}"),
            Some(l) => assert!(p.contains(&instruction(l)), "{effort} -> {l}: {p}"),
        }
        assert!(p.ends_with(thinking_on_tail()), "{effort}: thinking on");
        // OpenAI: reasoning_effort.
        let body = json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": effort, "max_tokens": 4});
        let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
        assert_eq!(s, StatusCode::OK, "chat effort {effort}: {r}");
        assert_eq!(f.last_prompt(), p, "{effort}: both APIs render the same prompt");
    }
    // A top-level effort is read too; effort none turns thinking off.
    let body = json!({"model": "m", "max_tokens": 8, "thinking": {"type": "enabled", "budget_tokens": 4}, "effort": "none",
                      "messages": [{"role": "user", "content": "hi"}]});
    let (s, _) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK);
    assert!(f.last_prompt().ends_with(thinking_off_tail()));
    // Qwen3.8: an effort alone does not turn thinking on. Qwen4: an effort with no thinking field asks for thinking.
    // Thinking disabled stays off on both, and the effort beside it is ignored.
    for thinking in [Value::Null, json!({"type": "disabled"})] {
        let body = json!({"model": "m", "max_tokens": 8, "thinking": thinking, "output_config": {"effort": "high"},
                          "messages": [{"role": "user", "content": "hi"}]});
        let (s, r) = post(&f.app, "/v1/messages", body).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        let tail = if qwen4() && thinking.is_null() { thinking_on_tail() } else { thinking_off_tail() };
        assert!(f.last_prompt().ends_with(tail), "{thinking}");
    }
    let body = json!({"model": "m", "max_tokens": 8, "output_config": {"effort": "extreme"}, "messages": [{"role": "user", "content": "hi"}]});
    let (s, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(r["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn errors_use_the_anthropic_envelope() {
    let Some(f) = fixture("ok") else { return };
    let user = json!([{"role": "user", "content": "hi"}]);
    let cases: Vec<(&str, String, u16, &str)> = vec![
        ("missing max_tokens", json!({"model": "m", "messages": user}).to_string(), 400, "max_tokens"),
        ("bad json", "{not json".to_string(), 400, "JSON"),
        ("no messages", json!({"model": "m", "max_tokens": 5, "messages": []}).to_string(), 400, "messages"),
        ("bad role", json!({"model": "m", "max_tokens": 5, "messages": [{"role": "developer", "content": "x"}]}).to_string(), 400, "role"),
        ("unknown tool", json!({"model": "m", "max_tokens": 5, "messages": user, "tools": tools(),
            "tool_choice": {"type": "tool", "name": "nope"}}).to_string(), 400, "nope"),
        ("prefill", json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}).to_string(), 400, "prefill"),
    ];
    for (what, body, status, needle) in cases {
        let (s, raw) = post_raw(&f.app, "/v1/messages", body).await;
        assert_eq!(s.as_u16(), status, "{what}: {raw}");
        let r: Value = serde_json::from_str(&raw).unwrap_or_else(|e| panic!("{what}: {raw:?}: {e}"));
        assert_eq!(r["type"], "error", "{what}");
        assert_eq!(r["error"]["type"], "invalid_request_error", "{what}");
        assert!(r["error"]["message"].as_str().unwrap().contains(needle), "{what}: {r}");
    }
    let (s, r) = post(&f.app, "/v1/messages/batches", json!({})).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert_eq!(r["error"]["type"], "not_found_error");
}

#[tokio::test]
async fn system_role_messages_are_accepted() {
    // Claude Code puts system-role messages inside `messages`: a leading one joins the system prompt, a later one
    // becomes a user turn in place (the chat template allows a system message only first).
    let Some(f) = fixture("ok") else { return };
    let body = json!({"model": "m", "max_tokens": 8, "system": "Top rules.", "messages": [
        {"role": "system", "content": [{"type": "text", "text": "Lead note."}]},
        {"role": "user", "content": "first"},
        {"role": "system", "content": "Mid note."},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "second"}]});
    let (s, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    assert!(p.contains("Top rules.\n\nLead note."), "{p}");
    // Qwen4's effort line is a system turn of its own, before the request's.
    let system = if cfg!(dgx_muse) { "<|start|>system" } else { "<|im_start|>system" };
    assert_eq!(p.matches(system).count(), if qwen4() { 2 } else { 1 }, "{p}");
    assert!(p.contains(&user_block("Mid note.")), "{p}");
    let (first, mid) = (p.find("first").unwrap(), p.find("Mid note.").unwrap());
    assert!(first < mid && mid < p.find("second").unwrap(), "{p}");
}

#[tokio::test]
async fn count_tokens_matches_the_rendered_prompt() {
    let Some(f) = fixture("ok") else { return };
    let req = json!({"model": "claude-haiku-4-5", "system": "Be brief.", "tools": tools(),
                     "messages": [{"role": "user", "content": [{"type": "text", "text": "How many tokens is this?"}]}]});
    let (s, r) = post(&f.app, "/v1/messages/count_tokens", req.clone()).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let n = r["input_tokens"].as_u64().unwrap();
    assert_eq!(r.as_object().unwrap().len(), 1, "{r}");
    let mut full = req;
    full["max_tokens"] = json!(4);
    let (_, m) = post(&f.app, "/v1/messages", full).await;
    assert_eq!(m["usage"]["input_tokens"].as_u64(), Some(n));
    assert_eq!(f.prompt.lock().unwrap().len() as u64, n);
    let (s, r) = post(&f.app, "/v1/messages/count_tokens", json!({"model": "m"})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(r["type"], "error");
    // A final assistant message and image or document blocks are counted
    // (the generation-only checks do not apply).
    let req = json!({"model": "m", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "Look:"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
            {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "x"}}]},
        {"role": "assistant", "content": "It is a picture."}]});
    let (s, r) = post(&f.app, "/v1/messages/count_tokens", req).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(r["input_tokens"].as_u64().unwrap() > 10);
}

#[tokio::test]
async fn images_and_documents_become_notes() {
    let Some(f) = fixture("ok") else { return };
    let body = json!({"model": "m", "max_tokens": 5, "messages": [
        {"role": "user", "content": [{"type": "text", "text": "What is this?"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]},
        {"role": "assistant", "content": "I cannot see images."},
        {"role": "user", "content": [{"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "x"}}, {"type": "text", "text": "And this?"}]}]});
    let (s, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    assert!(p.contains(&user_block("What is this?\n\n[image omitted: this server's model reads text only]")), "{p}");
    assert!(p.contains(&user_block("[document omitted: this server's model reads text only]\n\nAnd this?")), "{p}");
}

#[tokio::test]
async fn context_overflow_uses_the_wording_claude_code_knows() {
    // Muse's own system message is longer than 64 tokens, and the short prompt below must still fit.
    let (limit, words) = if cfg!(dgx_muse) { (512, 1000) } else { (64, 200) };
    let Some(f) = fixture_len("ok", limit) else { return };
    let long = "word ".repeat(words);
    let (s, r) = post(&f.app, "/v1/messages", json!({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": long}]})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(r["error"]["type"], "invalid_request_error");
    let msg = r["error"]["message"].as_str().unwrap();
    assert!(msg.starts_with("prompt is too long: ") && msg.ends_with(&format!(" tokens > {} maximum", limit - 1)), "{msg}");
    // The OpenAI route reports the same error in its own wording.
    let (s, r) = post(&f.app, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": long}]})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(r["error"]["message"].as_str().unwrap().contains(&format!("maximum context length is {limit} tokens")), "{r}");
    assert_eq!(r["error"]["code"], 400, "{r}");
    // Clients of the Responses API look for this code.
    let (s, r) = post(&f.app, "/v1/responses", json!({"input": long})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(r["error"]["code"], "context_length_exceeded", "{r}");
    // A short prompt with a large max_tokens is served, cut to the room left.
    let (s, r) = post(&f.app, "/v1/messages", json!({"model": "m", "max_tokens": 64000, "messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
}

/// dgx-serve-cuda gives the server the usable context as its max_model_len:
/// 262,080 with copy drafts on and 262,112 off (dgx_serving::usable_context; its unit test pins the same
/// two values). On /v1/messages, /v1/chat/completions and /v1/completions, a prompt of usable - 1 tokens
/// is served and prompts of usable and usable + 1 tokens are a 400 before anything reaches the engine.
/// The old edge case, a 262,113-token prompt (accepted at 262,144, then refused by admission with an
/// HTTP 500), is a 400 at both.
#[tokio::test]
async fn the_usable_context_is_the_edge_on_every_route() {
    let Some(probe) = fixture_len("ok", 1 << 20) else { return eprintln!("no checkpoint; skipped") };
    let msg = |text: &str| json!({"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": text}]});
    let chat = |text: &str| json!({"max_tokens": 1, "messages": [{"role": "user", "content": text}]});
    // The rendered prompt's length for `n` words on `path`, from the prompt the mock engine was given.
    async fn rendered(f: &Fixture, path: &str, body: Value) -> usize {
        let (s, r) = post(&f.app, path, body).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        f.prompt.lock().unwrap().len()
    }
    let words = |n: usize| "word ".repeat(n);
    for (path, body) in [("/v1/messages", &msg as &dyn Fn(&str) -> Value), ("/v1/chat/completions", &chat)] {
        // Each "word " is one token after the first: the template's overhead is the rest.
        let base = 261_000;
        let over = rendered(&probe, path, body(&words(base))).await - base;
        for usable in [262_080usize, 262_112] {
            let f = fixture_len("ok", usable).unwrap();
            for (len, served) in [(usable - 1, true), (usable, false), (usable + 1, false), (262_113, false)] {
                let text = words(len - over);
                assert_eq!(rendered(&probe, path, body(&text)).await, len, "{path}: the prompt has {len} tokens");
                let (s, r) = post(&f.app, path, body(&text)).await;
                let want = if served { StatusCode::OK } else { StatusCode::BAD_REQUEST };
                assert_eq!(s, want, "{path} at usable {usable}: a prompt of {len} tokens: {r}");
            }
        }
    }
    // /v1/completions takes token ids, so the lengths are exact.
    for usable in [262_080usize, 262_112] {
        let f = fixture_len("ok", usable).unwrap();
        for (len, served) in [(usable - 1, true), (usable, false), (usable + 1, false), (262_113, false)] {
            let (s, r) = post(&f.app, "/v1/completions", json!({"prompt": vec![1000u32; len], "max_tokens": 1})).await;
            let want = if served { StatusCode::OK } else { StatusCode::BAD_REQUEST };
            assert_eq!(s, want, "/v1/completions at usable {usable}: a prompt of {len} tokens: {r}");
        }
        // max_tokens beyond the room left is a 400 on the OpenAI routes.
        let (s, r) = post(&f.app, "/v1/completions", json!({"prompt": vec![1000u32; usable - 1], "max_tokens": 2})).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    }
}

/// A request far above the context is refused without tokenizing all of it, on every route; counting still counts all.
#[tokio::test]
async fn a_prompt_far_above_the_context_is_refused_early() {
    const USABLE: usize = 10_000;
    let Some(f) = fixture_len("ok", USABLE) else { return eprintln!("no checkpoint; skipped") };
    // 12 MB, about 3 million tokens.
    let text = "one line of a long log file with some words\n".repeat(280_000);
    let messages = json!([{"role": "user", "content": text}]);
    // The first number after `before`: the count that the refusal names.
    let count = |r: &Value, before: &str, after: &str| -> usize {
        let m = r["error"]["message"].as_str().unwrap_or_default();
        let part = m.split(before).nth(1).and_then(|m| m.split(after).next()).unwrap_or_else(|| panic!("{m}"));
        part.trim().parse().unwrap_or_else(|_| panic!("{m}"))
    };
    let (s, r) = post(&f.app, "/v1/messages/count_tokens", json!({"model": "m", "messages": messages})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let all = r["input_tokens"].as_u64().unwrap() as usize;
    assert!(all > 2_000_000, "{all}");
    for (path, body, before, after) in [
        ("/v1/messages", json!({"model": "m", "max_tokens": 1, "messages": messages}), "prompt is too long:", "tokens"),
        ("/v1/chat/completions", json!({"max_tokens": 1, "messages": messages}), "your request has", "input tokens"),
        ("/tokenize", json!({"messages": messages}), "your request has", "input tokens"),
        ("/v1/responses", json!({"max_output_tokens": 1, "input": text}), "your request has", "input tokens"),
    ] {
        let (s, r) = post(&f.app, path, body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{path}");
        let read = count(&r, before, after);
        assert!(read >= USABLE && read < all / 4, "{path}: {read} of {all} tokens");
    }
    let (s, _) = post(&f.app, "/v1/completions", json!({"prompt": text, "max_tokens": 1})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    // The server still answers, large requests included: every turn was given back.
    let (s, r) = post(&f.app, "/v1/messages", json!({"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": "x"}]})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
}

#[tokio::test]
async fn output_format_json_schema_is_enforced() {
    let Some(f) = fixture("not json at all") else { return };
    let schema = json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "additionalProperties": false});
    for body in [
        json!({"model": "m", "max_tokens": 40, "output_config": {"format": {"type": "json_schema", "schema": schema}}, "messages": [{"role": "user", "content": "x"}]}),
        json!({"model": "m", "max_tokens": 40, "output_format": {"type": "json_schema", "schema": schema}, "messages": [{"role": "user", "content": "x"}]}),
    ] {
        let (s, r) = post(&f.app, "/v1/messages", body).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        let text = r["content"][0]["text"].as_str().unwrap().to_string();
        // The mock fills free positions with the lowest allowed token, so the
        // value may run to max_tokens; a finished reply must be valid.
        if r["stop_reason"] == "end_turn" {
            let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text:?}: {e}"));
            // An integer ("-0" parses as the float -0.0).
            assert!(v["n"].as_f64().is_some_and(|x| x.fract() == 0.0), "{text}");
        } else {
            assert!(text.starts_with('{'), "{text:?}");
        }
    }
    let body = json!({"model": "m", "max_tokens": 40, "output_config": {"format": {"type": "xml"}}, "messages": [{"role": "user", "content": "x"}]});
    let (s, _) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

/// Blocks that only the hosted API writes become notes, in their place, and a server tool without a name is left out.
#[tokio::test]
async fn blocks_of_a_conversation_that_began_elsewhere_are_noted() {
    let Some(f) = fixture("ok") else { return };
    let messages = json!([
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": [
            {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "secret query"}},
            {"type": "web_search_tool_result", "tool_use_id": "s1", "content": [{"type": "web_search_result", "title": "secret title"}]},
            {"type": "text", "text": "found"}]},
        {"role": "user", "content": [{"type": "container_upload", "file_id": "secret file"}, {"type": "text", "text": "second"}]}]);
    let tools = json!([{"type": "mcp_toolset", "mcp_server_name": "x"}]);
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let (s, r) = post(&f.app, path, json!({"model": "m", "max_tokens": 5, "tools": tools, "messages": messages})).await;
        assert_eq!(s, StatusCode::OK, "{path}: {r}");
    }
    let p = f.last_prompt();
    let at = |what: &str| p.find(what).unwrap_or_else(|| panic!("no {what} in {p}"));
    let order = ["first", "[server_tool_use block omitted]", "[web_search_tool_result block omitted]", "found", "[container_upload block omitted]", "second"].map(at);
    assert!(order.is_sorted(), "{order:?} {p}");
    assert!(!p.contains("secret"), "{p}");
    // A type that no API writes, and a function without a name, are still mistakes to report.
    for (tools, messages, needle) in [
        (json!([]), json!([{"role": "user", "content": [{"type": "txet", "text": "x"}]}]), "txet"),
        (json!([{"type": "custom", "input_schema": {"type": "object"}}]), json!([{"role": "user", "content": "x"}]), "tools.0.name"),
        (json!([{"input_schema": {"type": "object"}}]), json!([{"role": "user", "content": "x"}]), "tools.0.name"),
    ] {
        let (s, r) = post(&f.app, "/v1/messages", json!({"model": "m", "max_tokens": 5, "tools": tools, "messages": messages})).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
        assert!(r["error"]["message"].as_str().unwrap().contains(needle), "{r}");
    }
}

#[tokio::test]
async fn tool_choice_of_a_server_tool_falls_back_to_auto() {
    let Some(f) = fixture("ok") else { return };
    let server_only = json!([{"type": "web_search_20250305", "name": "web_search"}]);
    for (tools, choice) in [
        (tools(), json!({"type": "tool", "name": "web_search"})),
        (server_only.clone(), json!({"type": "any"})),
        (server_only, json!({"type": "tool", "name": "web_search"})),
    ] {
        let body = json!({"model": "m", "max_tokens": 5, "tools": tools, "tool_choice": choice, "messages": [{"role": "user", "content": "x"}]});
        let (s, r) = post(&f.app, "/v1/messages", body).await;
        assert_eq!(s, StatusCode::OK, "{choice}: {r}");
        assert_eq!(r["content"], json!([{"type": "text", "text": "ok"}]), "{choice}");
    }
}

/// Muse reasons whatever the request says. The reply shows that thinking only to a request that asked for it; `usage`
/// counts it either way.
#[cfg(dgx_muse)]
#[tokio::test]
async fn muse_thinking_that_was_not_asked_for_is_not_in_the_reply() {
    let reply = " to=self<|message|>PRIVATE<|eom|><|start|>assistant to=user<|message|>Hi";
    let Some(f) = fixture(reply) else { return };
    let output = f.tok.encode(reply).len() + 1;
    for (thinking, shown) in [(Value::Null, false), (json!({"type": "disabled"}), false), (json!({"type": "enabled"}), true), (json!({"type": "adaptive"}), true)] {
        let mut body = json!({"model": "m", "max_tokens": 100, "messages": [{"role": "user", "content": "x"}]});
        if !thinking.is_null() {
            body["thinking"] = thinking.clone();
        }
        let (s, r) = post(&f.app, "/v1/messages", body.clone()).await;
        assert_eq!(s, StatusCode::OK, "{thinking}: {r}");
        let kinds: Vec<&str> = r["content"].as_array().unwrap().iter().map(|b| b["type"].as_str().unwrap()).collect();
        assert_eq!(kinds, if shown { vec!["thinking", "text"] } else { vec!["text"] }, "{thinking}: {r}");
        assert_eq!(r.to_string().contains("PRIVATE"), shown, "{thinking}: {r}");
        assert_eq!(r["usage"]["output_tokens"], output, "{thinking}: {r}");
        body["stream"] = json!(true);
        let (s, raw) = post_raw(&f.app, "/v1/messages", body.to_string()).await;
        assert_eq!(s, StatusCode::OK, "{thinking}: {raw}");
        assert_eq!(raw.contains("thinking_delta"), shown, "{thinking}: {raw}");
        // The stream splits the word.
        let thought: String = sse_events(&raw).iter().filter_map(|(_, v)| v["delta"]["thinking"].as_str().map(str::to_string)).collect();
        assert_eq!(thought, if shown { "PRIVATE" } else { "" }, "{thinking}: {raw}");
        assert!(shown || !raw.contains("IVATE"), "{thinking}: {raw}");
        let text: String = sse_events(&raw).iter().filter_map(|(_, v)| v["delta"]["text"].as_str().map(str::to_string)).collect();
        assert_eq!(text, "Hi", "{thinking}: {raw}");
    }
}

/// Muse has no way not to reason: effort none is its lowest strength, also beside `enable_thinking: true`, so the
/// conflict that Qwen3.8's template refuses is none here.
#[cfg(dgx_muse)]
#[tokio::test]
async fn muse_openai_effort_none_reaches_the_template() {
    let Some(f) = fixture("ok") else { return };
    for kwargs in [json!({}), json!({"enable_thinking": true})] {
        let body = json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none", "max_tokens": 4,
                          "chat_template_kwargs": kwargs});
        let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
        assert_eq!(s, StatusCode::OK, "{kwargs}: {r}");
        let p = f.last_prompt();
        assert!(p.contains("Reasoning strength: 8.") && p.ends_with("<|start|>assistant"), "{kwargs}: {p}");
    }
}

#[cfg(not(dgx_muse))]
#[tokio::test]
async fn openai_effort_none_reaches_the_template() {
    let Some(f) = fixture("ok") else { return };
    let body = json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none", "max_tokens": 4});
    let (s, _) = post(&f.app, "/v1/chat/completions", body).await;
    assert_eq!(s, StatusCode::OK);
    assert!(f.last_prompt().ends_with(thinking_off_tail()));
    // Thinking forced on with effort none: the template rejects it (HTTP 400).
    let body = json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none", "max_tokens": 4,
                      "chat_template_kwargs": {"enable_thinking": true}});
    let (s, r) = post(&f.app, "/v1/chat/completions", body).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
}

/// An engine that accepts requests and never produces a token, as a long
/// prefill looks to the server; it counts cancellations.
struct SilentEngine {
    next: AtomicU64,
    running: AtomicUsize,
    cancels: AtomicUsize,
    senders: Mutex<Vec<tokio::sync::mpsc::UnboundedSender<EngineEvent>>>,
}

impl Engine for SilentEngine {
    fn submit(self: Arc<Self>, _req: GenerateRequest) -> anyhow::Result<RequestHandle> {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        self.senders.lock().unwrap().push(tx);
        self.running.fetch_add(1, Ordering::SeqCst);
        let id = self.next.fetch_add(1, Ordering::SeqCst);
        let engine: Arc<dyn Engine> = self;
        Ok(RequestHandle::new(id, rx, engine))
    }
    fn cancel(&self, _id: RequestId) {
        self.cancels.fetch_add(1, Ordering::SeqCst);
        self.running.fetch_sub(1, Ordering::SeqCst);
    }
    fn running(&self) -> usize {
        self.running.load(Ordering::SeqCst)
    }
    fn describe(&self) -> String {
        "silent".into()
    }
}

/// A client that disconnects before the first token cancels its request on
/// all three streaming endpoints, without waiting for a token to fail to send.
#[tokio::test]
async fn disconnect_before_the_first_token_cancels() {
    let Some(d) = ckpt() else { return };
    let cases = [
        ("/v1/messages", json!({"model": "m", "max_tokens": 100, "stream": true, "messages": [{"role": "user", "content": "hi"}]})),
        ("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100, "stream": true})),
        ("/v1/completions", json!({"prompt": "hi", "max_tokens": 100, "stream": true})),
    ];
    for (path, body) in cases {
        let engine = Arc::new(SilentEngine { next: AtomicU64::new(1), running: AtomicUsize::new(0), cancels: AtomicUsize::new(0), senders: Mutex::new(Vec::new()) });
        let state = dgx_server::app_state(&d, engine.clone(), "qwen3.8-flash-next", 262_144).unwrap();
        let app = dgx_server::api::router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let body = body.to_string();
        {
            use tokio::io::AsyncWriteExt;
            let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
            let req = format!("POST {path} HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}", body.len());
            s.write_all(req.as_bytes()).await.unwrap();
            let t0 = std::time::Instant::now();
            while engine.running() == 0 && t0.elapsed() < Duration::from_secs(5) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(engine.running(), 1, "{path}: not submitted");
            tokio::time::sleep(Duration::from_millis(100)).await;
            assert_eq!(engine.cancels.load(Ordering::SeqCst), 0, "{path}: cancelled while connected");
        } // socket dropped
        let t0 = std::time::Instant::now();
        while engine.cancels.load(Ordering::SeqCst) == 0 && t0.elapsed() < Duration::from_secs(5) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(engine.cancels.load(Ordering::SeqCst), 1, "{path}: not cancelled {:?} after the disconnect", t0.elapsed());
        assert_eq!(engine.running(), 0, "{path}");
    }
}

/// A forced tool call thinks before its call: a message to `self`, then the header and the call that the grammar forces.
/// Call markup in the thinking is only thinking. With thinking disabled Muse reasons all the same, and the reply leaves
/// it out.
#[cfg(dgx_muse)]
#[tokio::test]
async fn muse_forced_tool_call_thinks_first() {
    let turn = |thought: &str| format!(" to=self<|message|>{thought}<|eom|><|start|>assistant{}", bare_call());
    let ask = |thinking: Value| {
        json!({"model": "m", "max_tokens": 1000, "tools": tools(), "tool_choice": {"type": "tool", "name": "read_file"},
               "thinking": thinking, "messages": [{"role": "user", "content": "first 20 lines of src/main.py"}]})
    };
    let input = json!({"path": "src/main.py", "max_lines": 20});
    for thought in ["Let me look.", "Let me look.\n<atem:function_calls>\n<atem:invoke name=\"read_file\">"] {
        let Some(f) = fixture(&turn(thought)) else { return };
        let (s, r) = post(&f.app, "/v1/messages", ask(json!({"type": "enabled"}))).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        let c = r["content"].as_array().unwrap();
        assert_eq!(c.len(), 2, "{r}");
        assert_eq!((&c[0]["type"], &c[0]["thinking"]), (&json!("thinking"), &json!(thought)), "{r}");
        assert_eq!((&c[1]["type"], &c[1]["name"], &c[1]["input"]), (&json!("tool_use"), &json!("read_file"), &input), "{r}");
    }
    let Some(f) = fixture(&turn("Let me look.")) else { return };
    let (s, r) = post(&f.app, "/v1/messages", ask(json!({"type": "disabled"}))).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let c = r["content"].as_array().unwrap();
    assert_eq!(c.len(), 1, "{r}");
    assert_eq!((&c[0]["type"], &c[0]["input"]), (&json!("tool_use"), &input), "{r}");
}

/// A forced tool call with thinking on thinks before its call: the
/// tool grammar applies from `</think>` and accepts the blank line after it.
/// With thinking off the grammar applies from the first token, as before.
#[cfg(not(dgx_muse))]
#[tokio::test]
async fn forced_tool_call_thinks_first() {
    let bare = READ_CALL.trim_start_matches("I'll read it.\n\n");
    let Some(f) = fixture(&format!("Let me look.\n</think>\n\n{bare}")) else { return };
    let body = json!({"model": "m", "max_tokens": 1000, "tools": tools(), "tool_choice": {"type": "tool", "name": "read_file"},
                      "thinking": {"type": "enabled"}, "messages": [{"role": "user", "content": "first 20 lines of src/main.py"}]});
    let (s, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let c = r["content"].as_array().unwrap();
    assert_eq!(c[0]["type"], "thinking", "{r}");
    assert!(c[0]["thinking"].as_str().unwrap().contains("Let me look."), "{r}");
    let call = c.iter().find(|b| b["type"] == "tool_use").unwrap_or_else(|| panic!("no tool_use block: {r}"));
    assert_eq!(call["name"], "read_file", "{r}");
    assert_eq!(call["input"]["path"], "src/main.py", "{r}");

    // A `<tool_call>` inside thinking ends it (as the response parser reads
    // it) and is the call's first token.
    let Some(f) = fixture(&format!("Let me look.\n{bare}")) else { return };
    let body = json!({"model": "m", "max_tokens": 1000, "tools": tools(), "tool_choice": {"type": "tool", "name": "read_file"},
                      "thinking": {"type": "enabled"}, "messages": [{"role": "user", "content": "first 20 lines of src/main.py"}]});
    let (s, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let c = r["content"].as_array().unwrap();
    assert!(c.iter().any(|b| b["type"] == "tool_use" && b["input"]["path"] == "src/main.py"), "{r}");

    let Some(f) = fixture(bare) else { return };
    let body = json!({"model": "m", "max_tokens": 1000, "tools": tools(), "tool_choice": {"type": "tool", "name": "read_file"},
                      "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "first 20 lines of src/main.py"}]});
    let (s, r) = post(&f.app, "/v1/messages", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let c = r["content"].as_array().unwrap();
    assert!(c.iter().all(|b| b["type"] != "thinking"), "{r}");
    assert!(c.iter().any(|b| b["type"] == "tool_use" && b["name"] == "read_file"), "{r}");
}

/// thinking.budget_tokens on an unforced request is
/// enforced only where it can bind before max_tokens: max_tokens − budget >
/// 256 makes the request a masked lane that allows only `</think>` (Muse:
/// `<|eom|>`) once the budget is spent; at 256 or less there is no mask (the
/// real engine keeps drafting) and max_tokens bounds thinking.
#[tokio::test]
async fn budget_tokens_is_enforced_only_where_it_can_bind() {
    let reply = if cfg!(dgx_muse) {
        " to=self<|message|>one two three four five six seven eight<|eom|><|start|>assistant to=user<|message|>Done."
    } else {
        "one two three four five six seven eight\n</think>\n\nDone."
    };
    let Some(f) = fixture(reply) else { return };
    let ids = f.tok.encode(reply);
    // Muse: the budget counts the tokens after the header of the message to `self`.
    let from = if cfg!(dgx_muse) { f.tok.encode(" to=self<|message|>").len() } else { 0 };
    let think = |max: u32| {
        let app = f.app.clone();
        async move {
            let body = json!({"model": "m", "max_tokens": max, "thinking": {"type": "enabled", "budget_tokens": 4},
                              "messages": [{"role": "user", "content": "count"}]});
            let (s, r) = post(&app, "/v1/messages", body).await;
            assert_eq!(s, StatusCode::OK, "{r}");
            assert_eq!(r["content"][0]["type"], "thinking", "{r}");
            r["content"][0]["thinking"].as_str().unwrap().trim().to_string()
        }
    };
    // 261 − 4 = 257 > 256: enforced; thinking ends after 4 tokens.
    assert_eq!(think(261).await, f.tok.decode(&ids[from..from + 4]).trim());
    // 260 − 4 = 256: not masked; thinking runs to its own `</think>`.
    assert_eq!(think(260).await, "one two three four five six seven eight");
}

/// thinking.budget_tokens must be an integer of at least 1 and below
/// max_tokens, and the 400 says how to fix it; thinking disabled ignores it.
#[tokio::test]
async fn budget_tokens_is_validated() {
    let Some(f) = fixture("ok") else { return };
    for b in [json!(8), json!(9), json!(0), json!(-1), json!(2.5), json!("4")] {
        let body = json!({"model": "m", "max_tokens": 8, "thinking": {"type": "enabled", "budget_tokens": b},
                          "messages": [{"role": "user", "content": "hi"}]});
        let (s, r) = post(&f.app, "/v1/messages", body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "budget {b}: {r}");
        assert_eq!(r["error"]["type"], "invalid_request_error", "{r}");
        let m = r["error"]["message"].as_str().unwrap();
        assert!(m.contains("set budget_tokens below max_tokens, or leave it out"), "{m}");
    }
    let body = json!({"model": "m", "max_tokens": 8, "thinking": {"type": "enabled", "budget_tokens": 7},
                      "messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(post(&f.app, "/v1/messages", body).await.0, StatusCode::OK);
    let body = json!({"model": "m", "max_tokens": 8, "thinking": {"type": "disabled", "budget_tokens": 9},
                      "messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(post(&f.app, "/v1/messages", body).await.0, StatusCode::OK, "ignored with thinking disabled");
}
