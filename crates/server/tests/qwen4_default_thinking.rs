//! Qwen4 thinks when a request says nothing about it: the server's `qwen4_default_effort` is "high" unless set. Each
//! chat route shows the thinking apart from the answer. Qwen3.8 does not have this default, so those tests need a Qwen4
//! checkpoint.

#![cfg(not(dgx_muse))]

mod common;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::mock::MockMode;
use dgx_server::tokenizer::Tokenizer;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

async fn post(app: &axum::Router, path: &str, body: Value) -> Value {
    let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(status, StatusCode::OK, "{path}: {}", String::from_utf8_lossy(&bytes));
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn a_request_that_says_nothing_about_thinking_thinks() {
    let Some(d) = dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists()) else { return eprintln!("skipped: no checkpoint") };
    if !common::qwen4(&d) {
        return eprintln!("skipped: needs a Qwen4 checkpoint");
    }
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let reply = tok.encode("plan</think>answer");
    let prompt = Arc::new(Mutex::new(Vec::new()));
    let seen = prompt.clone();
    let mode = MockMode::Script(Arc::new(move |p: &[u32]| {
        *seen.lock().unwrap() = p.to_vec();
        reply.clone()
    }));
    let engine = dgx_server::mock_engine(&tok, mode, Duration::ZERO).unwrap();
    let app = dgx_server::api::router(dgx_server::app_state(&d, engine, "m", 4096).unwrap());
    let thinks = |route: &str| {
        let p = tok.decode(&prompt.lock().unwrap());
        assert!(p.starts_with("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"), "{route}: {p}");
        assert!(p.ends_with("<|im_start|>assistant\n<think>"), "{route}: {p}");
    };
    let user = json!([{"role": "user", "content": "q"}]);

    let r = post(&app, "/v1/chat/completions", json!({"messages": user})).await;
    let m = &r["choices"][0]["message"];
    assert_eq!((&m["reasoning"], &m["content"]), (&json!("plan"), &json!("answer")), "{r}");
    thinks("chat");

    let r = post(&app, "/v1/messages", json!({"model": "m", "max_tokens": 20, "messages": user})).await;
    let c = r["content"].as_array().unwrap();
    assert_eq!((c.len(), &c[0]["thinking"], &c[1]["text"]), (2, &json!("plan"), &json!("answer")), "{r}");
    thinks("messages");

    let r = post(&app, "/v1/responses", json!({"model": "m", "input": "q"})).await;
    let out = r["output"].as_array().unwrap();
    assert_eq!((out.len(), &out[0]["content"][0]["text"], &out[1]["content"][0]["text"]), (2, &json!("plan"), &json!("answer")), "{r}");
    thinks("responses");
}

// The requests below say nothing about thinking either, and the scripted engine writes its thinking first.

/// A server on the built-in default with a Qwen4 checkpoint, whose engine writes `reply` for every request.
struct Scripted {
    app: axum::Router,
    tok: Tokenizer,
    prompt: Arc<Mutex<Vec<u32>>>,
    /// Whether the requests leave thinking to Qwen4's default, whose effort the prompt then names.
    by_default: bool,
}

/// The checkpoint the tests run on; none prints "skipped".
fn checkpoint() -> Option<std::path::PathBuf> {
    let d = dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists());
    if d.is_none() {
        eprintln!("skipped: no checkpoint");
    }
    d
}

/// A server whose mock answers every request with the ids that `reply` gives.
fn serve(d: &std::path::Path, reply: impl FnOnce(&Tokenizer) -> Vec<u32>) -> Scripted {
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let ids = reply(&tok);
    let prompt = Arc::new(Mutex::new(Vec::new()));
    let seen = prompt.clone();
    let mode = MockMode::Script(Arc::new(move |p: &[u32]| {
        *seen.lock().unwrap() = p.to_vec();
        ids.clone()
    }));
    let engine = dgx_server::mock_engine(&tok, mode, Duration::ZERO).unwrap();
    let app = dgx_server::api::router(dgx_server::app_state(d, engine, "m", 4096).unwrap());
    Scripted { app, tok, prompt, by_default: false }
}

fn scripted(reply: &str) -> Option<Scripted> {
    let d = checkpoint()?;
    if !common::qwen4(&d) {
        eprintln!("skipped: needs a Qwen4 checkpoint");
        return None;
    }
    Some(Scripted { by_default: true, ..serve(&d, |tok| tok.encode(reply)) })
}

/// A chat reply put together, streamed or not.
#[derive(Debug, Default)]
struct Chat {
    reasoning: String,
    content: String,
    calls: Vec<(String, String)>,
    finish: String,
    stop_reason: Value,
    completion_tokens: u64,
}

impl Scripted {
    /// The last prompt left the think block open (Qwen3.8 writes a line break after it); by default, at effort "high".
    fn thought(&self) {
        let p = self.tok.decode(&self.prompt.lock().unwrap());
        if self.by_default {
            assert!(p.starts_with("<|im_start|>system\nReasoning effort is set to high."), "{p}");
        }
        assert!(p.trim_end_matches('\n').ends_with("<|im_start|>assistant\n<think>"), "{p}");
    }

    async fn chat(&self, mut body: Value, stream: bool) -> Chat {
        body["messages"] = json!([{"role": "user", "content": "q"}]);
        body["stream"] = json!(stream);
        if stream {
            body["stream_options"] = json!({"include_usage": true});
        }
        let req = Request::post("/v1/chat/completions").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
        let resp = self.app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let raw = String::from_utf8_lossy(&resp.into_body().collect().await.unwrap().to_bytes()).into_owned();
        assert_eq!(status, StatusCode::OK, "{raw}");
        let parts: Vec<Value> = if stream {
            raw.lines().filter_map(|l| l.strip_prefix("data: ").filter(|j| *j != "[DONE]")).map(|j| serde_json::from_str(j).unwrap()).collect()
        } else {
            vec![serde_json::from_str(&raw).unwrap()]
        };
        let mut c = Chat::default();
        for p in &parts {
            c.completion_tokens += p["usage"]["completion_tokens"].as_u64().unwrap_or(0);
            let Some(choice) = p["choices"].get(0) else { continue };
            let m = if stream { &choice["delta"] } else { &choice["message"] };
            c.reasoning.push_str(m["reasoning"].as_str().unwrap_or(""));
            c.content.push_str(m["content"].as_str().unwrap_or(""));
            for t in m["tool_calls"].as_array().into_iter().flatten() {
                let f = &t["function"];
                if let Some(name) = f["name"].as_str() {
                    c.calls.push((name.into(), String::new()));
                }
                c.calls.last_mut().unwrap().1.push_str(f["arguments"].as_str().unwrap_or(""));
            }
            if let Some(f) = choice["finish_reason"].as_str() {
                c.finish = f.into();
                c.stop_reason = choice["stop_reason"].clone();
            }
        }
        self.thought();
        c
    }
}

const CALL: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";
const ARGS: &str = r#"{"city": "Oslo"}"#;

fn chat_tools() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather by city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}])
}

fn messages_body(mut body: Value) -> Value {
    body["model"] = json!("m");
    body["messages"] = json!([{"role": "user", "content": "q"}]);
    body
}

fn messages_tools() -> Value {
    json!([{"name": "get_weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}])
}

fn responses_tools() -> Value {
    json!([{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}])
}

/// Stop strings apply to the answer, not to the thinking (the rule is written at `Stops` in src/api.rs): the one that
/// stands in both ends the reply where it stands in the answer.
#[tokio::test]
async fn a_stop_string_in_the_thinking_and_the_answer_ends_the_answer() {
    let Some(s) = scripted("Say END now.</think>alpha END beta") else { return };
    for stream in [false, true] {
        let c = s.chat(json!({"stop": ["END"], "max_tokens": 50}), stream).await;
        assert_eq!((c.reasoning.as_str(), c.content.as_str()), ("Say END now.", "alpha "), "stream {stream}: {c:?}");
        assert_eq!((c.finish.as_str(), &c.stop_reason), ("stop", &json!("END")), "stream {stream}: {c:?}");
    }
}

#[tokio::test]
async fn a_tool_call_after_the_thinking_is_a_call() {
    let Some(s) = scripted(&format!("plan</think>{CALL}")) else { return };
    for stream in [false, true] {
        let c = s.chat(json!({"tools": chat_tools(), "max_tokens": 200}), stream).await;
        assert_eq!((c.reasoning.as_str(), c.content.as_str(), c.finish.as_str()), ("plan", "", "tool_calls"), "stream {stream}: {c:?}");
        assert_eq!(c.calls, [("get_weather".to_string(), ARGS.to_string())], "stream {stream}");
    }

    let r = post(&s.app, "/v1/messages", messages_body(json!({"tools": messages_tools(), "max_tokens": 200}))).await;
    s.thought();
    let c = r["content"].as_array().unwrap();
    assert_eq!((c.len(), &c[0]["thinking"], &c[1]["name"]), (2, &json!("plan"), &json!("get_weather")), "{r}");
    assert_eq!((&c[1]["type"], &c[1]["input"], &r["stop_reason"]), (&json!("tool_use"), &json!({"city": "Oslo"}), &json!("tool_use")), "{r}");

    let r = post(&s.app, "/v1/responses", json!({"model": "m", "input": "q", "tools": responses_tools(), "max_output_tokens": 200})).await;
    s.thought();
    let out = r["output"].as_array().unwrap();
    assert_eq!((out.len(), &out[0]["content"][0]["text"], &out[1]["type"]), (2, &json!("plan"), &json!("function_call")), "{r}");
    assert_eq!((&out[1]["name"], &out[1]["arguments"], &r["status"]), (&json!("get_weather"), &json!(ARGS), &json!("completed")), "{r}");
}

/// Call markup that the thinking quotes without the `<tool_call>` token stays thinking.
#[tokio::test]
async fn function_markup_quoted_in_the_thinking_is_not_a_call() {
    let quoted = "Write <function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function> later.";
    let Some(s) = scripted(&format!("{quoted}</think>Done.")) else { return };
    for stream in [false, true] {
        let c = s.chat(json!({"tools": chat_tools(), "max_tokens": 200}), stream).await;
        assert_eq!((c.reasoning.as_str(), c.content.as_str(), c.finish.as_str()), (quoted, "Done.", "stop"), "stream {stream}: {c:?}");
        assert!(c.calls.is_empty(), "stream {stream}: {c:?}");
    }

    let r = post(&s.app, "/v1/messages", messages_body(json!({"tools": messages_tools(), "max_tokens": 200}))).await;
    s.thought();
    let c = r["content"].as_array().unwrap();
    assert_eq!((c.len(), &c[0]["thinking"], &c[1]["text"], &r["stop_reason"]), (2, &json!(quoted), &json!("Done."), &json!("end_turn")), "{r}");

    let r = post(&s.app, "/v1/responses", json!({"model": "m", "input": "q", "tools": responses_tools(), "max_output_tokens": 200})).await;
    s.thought();
    let out = r["output"].as_array().unwrap();
    assert_eq!((out.len(), &out[0]["content"][0]["text"], &out[1]["content"][0]["text"]), (2, &json!(quoted), &json!("Done.")), "{r}");
}

/// The `<tool_call>` marker, one token, also ends thinking that `</think>` did not close (`is_call_open` in
/// src/parser.rs; the doc of `Stops` in src/api.rs). When a `</think>` and an answer follow the call, the reply holds the
/// answer beside it. Ordinary tokens that spell the marker are thinking like any text. The same on both models; each request asks for
/// thinking, which Qwen3.8 does not do by default.
#[tokio::test]
async fn the_call_marker_ends_the_thinking_and_its_spelling_does_not() {
    let Some(d) = checkpoint() else { return };
    let quoted = format!("Write {CALL} later.");
    let with_marker = |text: &str| {
        serve(&d, |tok| {
            let ids = tok.encode(text);
            assert!(ids.contains(&tok.token_to_id("<tool_call>").unwrap()));
            ids
        })
    };
    let (marker, closed) = (with_marker(&quoted), with_marker(&format!("{quoted}</think>Done.")));
    let spelled = serve(&d, |tok| {
        // With the file's added tokens left out, every marker name in a text encodes as ordinary tokens.
        let path = d.join("tokenizer.json");
        let mut plain = Tokenizer::from_file(&path).unwrap();
        plain.load_data_mode(&path).unwrap();
        let mut ids = plain.encode_plain(&quoted).unwrap();
        assert!(!ids.contains(&tok.token_to_id("<tool_call>").unwrap()));
        ids.extend(tok.encode("</think>Done."));
        ids
    });
    let call = [("get_weather".to_string(), ARGS.to_string())];
    let asked = || json!({"tools": chat_tools(), "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": true}});
    for stream in [false, true] {
        let c = marker.chat(asked(), stream).await;
        assert_eq!((c.reasoning.as_str(), c.content.as_str(), c.finish.as_str()), ("Write ", "", "tool_calls"), "stream {stream}: {c:?}");
        assert_eq!(c.calls, call, "stream {stream}");
        let c = closed.chat(asked(), stream).await;
        assert_eq!((c.reasoning.as_str(), c.content.as_str(), c.finish.as_str()), ("Write  later.", "Done.", "tool_calls"), "stream {stream}: {c:?}");
        assert_eq!(c.calls, call, "stream {stream}");
        let c = spelled.chat(asked(), stream).await;
        assert_eq!((c.reasoning.as_str(), c.content.as_str(), c.finish.as_str()), (quoted.as_str(), "Done.", "stop"), "stream {stream}: {c:?}");
        assert!(c.calls.is_empty(), "stream {stream}: {c:?}");
    }
    let body = || messages_body(json!({"tools": messages_tools(), "max_tokens": 200, "thinking": {"type": "enabled", "budget_tokens": 100}}));
    let r = post(&marker.app, "/v1/messages", body()).await;
    marker.thought();
    let c = r["content"].as_array().unwrap();
    assert_eq!((c.len(), &c[0]["thinking"], &c[1]["type"], &r["stop_reason"]), (2, &json!("Write "), &json!("tool_use"), &json!("tool_use")), "{r}");
    let r = post(&spelled.app, "/v1/messages", body()).await;
    spelled.thought();
    let c = r["content"].as_array().unwrap();
    assert_eq!((c.len(), &c[0]["thinking"], &c[1]["text"], &r["stop_reason"]), (2, &json!(quoted), &json!("Done."), &json!("end_turn")), "{r}");
    let r = post(&closed.app, "/v1/messages", body()).await;
    closed.thought();
    let c = r["content"].as_array().unwrap();
    assert_eq!((c.len(), &c[0]["thinking"], &c[1]["text"], &c[2]["type"], &r["stop_reason"]), (3, &json!("Write  later."), &json!("Done."), &json!("tool_use"), &json!("tool_use")), "{r}");

    let body = || json!({"model": "m", "input": "q", "tools": responses_tools(), "max_output_tokens": 200, "reasoning": {"effort": "high"}});
    let r = post(&marker.app, "/v1/responses", body()).await;
    marker.thought();
    let out = r["output"].as_array().unwrap();
    assert_eq!((out.len(), &out[0]["content"][0]["text"], &out[1]["type"]), (2, &json!("Write "), &json!("function_call")), "{r}");
    let r = post(&spelled.app, "/v1/responses", body()).await;
    spelled.thought();
    let out = r["output"].as_array().unwrap();
    assert_eq!((out.len(), &out[0]["content"][0]["text"], &out[1]["content"][0]["text"]), (2, &json!(quoted), &json!("Done.")), "{r}");
    let r = post(&closed.app, "/v1/responses", body()).await;
    closed.thought();
    let out = r["output"].as_array().unwrap();
    assert_eq!((out.len(), &out[0]["content"][0]["text"], &out[1]["content"][0]["text"], &out[2]["type"]), (3, &json!("Write  later."), &json!("Done."), &json!("function_call")), "{r}");
}

/// Thinking, answer and calls of a reply, put together from the parts of the stream.
async fn streamed(app: &axum::Router, path: &str, mut body: Value) -> (String, String, Vec<(String, Value)>) {
    body["stream"] = json!(true);
    let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let raw = app.clone().oneshot(req).await.unwrap().into_body().collect().await.unwrap().to_bytes();
    let (mut thinking, mut text, mut calls) = (String::new(), String::new(), Vec::<(String, String)>::new());
    for e in String::from_utf8_lossy(&raw).lines().filter_map(|l| serde_json::from_str::<Value>(l.strip_prefix("data: ")?).ok()) {
        let s = |v: &Value| v.as_str().unwrap_or("").to_string();
        match e["type"].as_str().unwrap_or("") {
            "content_block_start" if e["content_block"]["type"] == "tool_use" => calls.push((s(&e["content_block"]["name"]), String::new())),
            "content_block_delta" => {
                thinking += &s(&e["delta"]["thinking"]);
                text += &s(&e["delta"]["text"]);
                if let Some(part) = e["delta"]["partial_json"].as_str() {
                    calls.last_mut().unwrap().1 += part;
                }
            }
            "response.output_item.added" if e["item"]["type"] == "function_call" => calls.push((s(&e["item"]["name"]), String::new())),
            "response.reasoning_text.delta" => thinking += &s(&e["delta"]),
            "response.output_text.delta" => text += &s(&e["delta"]),
            "response.function_call_arguments.delta" => calls.last_mut().unwrap().1 += &s(&e["delta"]),
            _ => {}
        }
    }
    (thinking, text, calls.into_iter().map(|(n, a)| (n, serde_json::from_str(&a).unwrap())).collect())
}

/// A call inside the thinking, more thinking, `</think>` and an answer: with and without a stream, all three routes give
/// the same thinking, answer and call.
#[tokio::test]
async fn a_call_inside_the_thinking_and_the_answer_after_it_are_the_same_in_a_stream() {
    let Some(d) = checkpoint() else { return };
    let s = serve(&d, |tok| tok.encode(&format!("Write {CALL} later.</think>\n\nDone. ")));
    let args = json!({"city": "Oslo"});
    let want = ("Write  later.".to_string(), "Done.".to_string(), vec![("get_weather".to_string(), args.clone())]);
    for stream in [false, true] {
        let c = s.chat(json!({"tools": chat_tools(), "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": true}}), stream).await;
        let calls: Vec<(String, Value)> = c.calls.iter().map(|(n, a)| (n.clone(), serde_json::from_str(a).unwrap())).collect();
        assert_eq!((c.reasoning.clone(), c.content.trim().to_string(), calls), want, "stream {stream}: {c:?}");
    }
    let body = messages_body(json!({"tools": messages_tools(), "max_tokens": 200, "thinking": {"type": "enabled", "budget_tokens": 100}}));
    let r = post(&s.app, "/v1/messages", body.clone()).await;
    let c = &r["content"];
    assert_eq!((&c[0]["thinking"], &c[1]["text"], &c[2]["name"], &c[2]["input"], c.as_array().unwrap().len()), (&json!(want.0), &json!(want.1), &json!("get_weather"), &args, 3), "{r}");
    assert_eq!(streamed(&s.app, "/v1/messages", body).await, want, "/v1/messages");
    let body = json!({"model": "m", "input": "q", "tools": responses_tools(), "max_output_tokens": 200, "reasoning": {"effort": "high"}});
    let r = post(&s.app, "/v1/responses", body.clone()).await;
    let out = &r["output"];
    assert_eq!((&out[0]["content"][0]["text"], &out[1]["content"][0]["text"], &out[2]["name"], out.as_array().unwrap().len()), (&json!(want.0), &json!(want.1), &json!("get_weather"), 3), "{r}");
    assert_eq!(serde_json::from_str::<Value>(out[2]["arguments"].as_str().unwrap()).unwrap(), args);
    assert_eq!(streamed(&s.app, "/v1/responses", body).await, want, "/v1/responses");
}

/// The same reply with stop strings. One that begins as the call's end does holds that text back, which must still come
/// before the thinking behind it. One of blanks does not count in the blank line before the answer.
#[tokio::test]
async fn stop_strings_beside_a_call_inside_the_thinking() {
    let Some(d) = checkpoint() else { return };
    let s = serve(&d, |tok| tok.encode(&format!("Write {CALL} later.</think>\n\nDone.\n\nMore")));
    for (stop, answer, finish) in [("</tool_call>\nEND", "Done.\n\nMore", "tool_calls"), ("\n\n", "Done.", "stop")] {
        for stream in [false, true] {
            let c = s.chat(json!({"tools": chat_tools(), "stop": [stop], "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": true}}), stream).await;
            let calls: Vec<(String, Value)> = c.calls.iter().map(|(n, a)| (n.clone(), serde_json::from_str(a).unwrap())).collect();
            assert_eq!((c.reasoning.as_str(), c.content.trim(), calls), ("Write  later.", answer, vec![("get_weather".to_string(), json!({"city": "Oslo"}))]), "{stop:?}, stream {stream}: {c:?}");
            // Which word a stop string gives beside a call is not this test's question; it must not be the token limit.
            assert!(c.finish == finish || c.finish == "tool_calls", "{stop:?}, stream {stream}: {c:?}");
        }
    }
}

/// The token limit inside the thinking: the reply says so, holds the thinking and no answer, and counts the thinking.
#[tokio::test]
async fn the_token_limit_inside_the_thinking_leaves_no_answer() {
    const PLAN: &str = "one two three four five six seven eight</think>answer";
    let Some(s) = scripted(PLAN) else { return };
    let cut = s.tok.decode(&s.tok.encode(PLAN)[..5]);
    assert_eq!(cut, "one two three four five");
    for stream in [false, true] {
        let c = s.chat(json!({"max_tokens": 5}), stream).await;
        assert_eq!((c.finish.as_str(), c.reasoning.as_str(), c.content.as_str()), ("length", cut.as_str(), ""), "stream {stream}: {c:?}");
        assert_eq!(c.completion_tokens, 5, "stream {stream}");
    }

    let r = post(&s.app, "/v1/messages", messages_body(json!({"max_tokens": 5}))).await;
    s.thought();
    let c = r["content"].as_array().unwrap();
    assert_eq!((c.len(), &c[0]["type"], &c[0]["thinking"]), (1, &json!("thinking"), &json!(cut)), "{r}");
    assert_eq!((&r["stop_reason"], &r["usage"]["output_tokens"]), (&json!("max_tokens"), &json!(5)), "{r}");

    let r = post(&s.app, "/v1/responses", json!({"model": "m", "input": "q", "max_output_tokens": 5})).await;
    s.thought();
    let out = r["output"].as_array().unwrap();
    // A response without calls always holds a message item; here it is empty.
    assert_eq!((out.len(), &out[0]["type"], &out[0]["content"][0]["text"]), (2, &json!("reasoning"), &json!(cut)), "{r}");
    assert_eq!((&out[1]["type"], &out[1]["content"][0]["text"]), (&json!("message"), &json!("")), "{r}");
    assert_eq!((&r["status"], &r["incomplete_details"]["reason"]), (&json!("incomplete"), &json!("max_output_tokens")), "{r}");
    assert_eq!((&r["usage"]["output_tokens"], &r["usage"]["output_tokens_details"]["reasoning_tokens"]), (&json!(5), &json!(5)), "{r}");
}

/// A forced call follows the thinking (`grammar_spec` and `think_cap` in src/api.rs: the constraint applies from
/// `</think>`, and thinking may use the token limit less `CONSTRAINED_RESERVE`, 512). A named choice ends with "stop",
/// a required one with "tool_calls" (`finish_reason` in src/api.rs).
#[tokio::test]
async fn a_forced_call_follows_the_thinking() {
    let choices = [(json!({"type": "function", "function": {"name": "get_weather"}}), "stop"), (json!("required"), "tool_calls")];
    let call = [("get_weather".to_string(), ARGS.to_string())];
    let Some(s) = scripted(&format!("plan</think>{CALL}")) else { return };
    for (choice, finish) in &choices {
        for stream in [false, true] {
            let c = s.chat(json!({"tools": chat_tools(), "tool_choice": choice, "max_tokens": 1000}), stream).await;
            assert_eq!((c.reasoning.as_str(), c.content.as_str(), c.finish.as_str()), ("plan", "", *finish), "{choice}, stream {stream}: {c:?}");
            assert_eq!(c.calls, call, "{choice}, stream {stream}");
        }
    }
    // A limit of 512 or less leaves no room to think: `</think>` is the only token allowed first.
    let s = scripted(&format!("x{CALL}")).unwrap();
    for (choice, finish) in &choices {
        for stream in [false, true] {
            let c = s.chat(json!({"tools": chat_tools(), "tool_choice": choice, "max_tokens": 512}), stream).await;
            assert_eq!((c.reasoning.as_str(), c.content.as_str(), c.finish.as_str()), ("", "", *finish), "{choice}, stream {stream}: {c:?}");
            assert_eq!(c.calls, call, "{choice}, stream {stream}");
        }
    }
}
