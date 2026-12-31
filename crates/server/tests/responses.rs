//! In-process tests of the OpenAI Responses API (`/v1/responses`) with
//! scripted mock engines, CPU only. Like tests/anthropic.rs they need the
//! checkpoint's tokenizer.json, chat_template.jinja and
//! generation_config.json (found as dgx_model::default_checkpoint_dir does,
//! or `$DGX_CHECKPOINT`); without them each test returns early with a note.

mod common;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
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

/// The message of a user holding `content`, as the model's prompt format writes it.
fn user_block(content: &str) -> String {
    if cfg!(dgx_muse) { format!("<|start|>user<|message|>{content}<|eot|>") } else { format!("<|im_start|>user\n{content}<|im_end|>") }
}

/// An earlier answer in the history. Qwen4 writes no line breaks around the think block.
fn earlier_answer(reasoning: &str, answer: &str) -> String {
    if cfg!(dgx_muse) {
        let thought = if reasoning.is_empty() { String::new() } else { format!("<|start|>assistant to=self<|message|>{reasoning}<|eom|>") };
        return format!("{thought}<|start|>assistant to=user<|message|>{answer}<|eot|>");
    }
    match (qwen4(), reasoning) {
        (true, _) => format!("<|im_start|>assistant\n<think>{reasoning}</think>{answer}<|im_end|>"),
        (false, "") => format!("<|im_start|>assistant\n<think>\n\n</think>\n\n{answer}<|im_end|>"),
        (false, _) => format!("<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{answer}<|im_end|>"),
    }
}

/// A server whose mock emits `reply` (encoded with the tokenizer, so
/// `</think>` and `<tool_call>` become their single tokens) for every request
/// and records the prompt it was given.
fn fixture(reply: &str) -> Option<Fixture> {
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
    let state = common::app_state_thinking_off(&d, engine, "qwen3.8-flash-next", 262_144).unwrap();
    Some(Fixture { app: dgx_server::api::router(state), tok, prompt })
}

async fn post_raw(app: &axum::Router, path: &str, body: String) -> (StatusCode, String) {
    let req = Request::post(path)
        .header("content-type", "application/json")
        .header("authorization", "Bearer ignored")
        .body(Body::from(body))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn post(app: &axum::Router, body: Value) -> (StatusCode, Value) {
    let (s, raw) = post_raw(app, "/v1/responses", body.to_string()).await;
    (s, serde_json::from_str(&raw).unwrap_or_else(|_| json!({"raw": raw})))
}

/// Parses an SSE body into (event name, data) pairs, checking that every
/// event's name equals its data's `type`. Comment-only frames (keep-alives)
/// are skipped.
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
        if name.is_none() && data.is_empty() {
            continue;
        }
        let name = name.unwrap_or_else(|| panic!("frame without an event name: {frame:?}"));
        let v: Value = serde_json::from_str(&data).unwrap_or_else(|e| panic!("{data:?}: {e}"));
        assert_eq!(v["type"], name.as_str(), "{frame}");
        out.push((name, v));
    }
    out
}

/// Function tools in the flat Responses shape.
fn tools() -> Value {
    json!([
        {"type": "function", "name": "get_weather", "description": "Current weather for a city.", "strict": true,
         "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"], "additionalProperties": false}},
        {"type": "function", "name": "read_file", "description": "Read a file from the repository.", "strict": false,
         "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                        "max_lines": {"type": "integer"}}, "required": ["path"]}}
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

fn args(item: &Value) -> Value {
    serde_json::from_str(item["arguments"].as_str().unwrap()).unwrap_or_else(|e| panic!("{item}: {e}"))
}

#[tokio::test]
async fn text_reply_has_the_responses_shape() {
    let Some(f) = fixture("ready") else { return eprintln!("no checkpoint; skipped") };
    let body = json!({"model": "gpt-5-codex", "instructions": "You are terse.", "input": "Reply with: ready",
                      "metadata": {"k": "v"}, "user": "u1", "store": false, "some_future_field": 1});
    let (s, r) = post(&f.app, body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(r["id"].as_str().unwrap().starts_with("resp_"), "{r}");
    assert_eq!(r["object"], "response");
    assert_eq!(r["status"], "completed");
    assert_eq!(r["model"], "gpt-5-codex", "the requested model id is echoed");
    assert!(r["created_at"].as_u64().unwrap() > 0);
    assert_eq!(r["incomplete_details"], Value::Null);
    assert_eq!(r["error"], Value::Null);
    let out = r["output"].as_array().unwrap();
    assert_eq!(out.len(), 1, "{r}");
    assert_eq!(out[0]["type"], "message");
    assert!(out[0]["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(out[0]["role"], "assistant");
    assert_eq!(out[0]["status"], "completed");
    assert_eq!(out[0]["content"], json!([{"type": "output_text", "text": "ready", "annotations": []}]));
    assert!(r.get("output_text").is_none(), "output_text is an SDK convenience, not wire format");
    let u = &r["usage"];
    assert_eq!(u["output_tokens"], 2, "ready + <|im_end|>");
    assert!(u["input_tokens"].as_u64().unwrap() > 5);
    assert_eq!(u["total_tokens"].as_u64(), Some(u["input_tokens"].as_u64().unwrap() + 2));
    assert_eq!(u["input_tokens_details"]["cached_tokens"], 0);
    assert_eq!(u["output_tokens_details"]["reasoning_tokens"], 0);
    // Echoed request fields.
    assert_eq!(r["instructions"], "You are terse.");
    assert_eq!(r["metadata"], json!({"k": "v"}));
    assert_eq!(r["store"], false);
    assert_eq!(r["previous_response_id"], Value::Null);
    assert_eq!(r["tool_choice"], "auto");
    assert_eq!(r["tools"], json!([]));
    assert_eq!(r["parallel_tool_calls"], true);
    assert_eq!(r["text"], json!({"format": {"type": "text"}}));
    let p = f.last_prompt();
    if cfg!(dgx_muse) {
        // Muse reasons without being asked, at its highest strength, and has one system message of its own.
        assert!(p.contains(".\n\nYou are terse.\n\nReasoning strength: 512."), "{p}");
        assert!(p.contains(&user_block("Reply with: ready")) && p.ends_with("<|start|>assistant"), "{p}");
        return;
    }
    assert!(p.contains("<|im_start|>system\nYou are terse.<|im_end|>"), "{p}");
    assert!(p.contains("<|im_start|>user\nReply with: ready<|im_end|>"), "{p}");
    // Thinking off (the server default) unless an effort asks for it.
    assert!(p.ends_with(thinking_off_tail()), "{p}");
}

#[tokio::test]
async fn multi_turn_input_items() {
    let Some(f) = fixture("ok") else { return };
    let body = json!({"model": "m", "instructions": "Top rules.", "input": [
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Dev note."}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "first"}, {"type": "input_text", "text": "question"}]},
        {"type": "message", "role": "assistant", "id": "msg_prior", "status": "completed",
         "content": [{"type": "output_text", "text": "Prior answer.", "annotations": []}]},
        {"role": "system", "content": "Mid note."},
        {"role": "user", "content": "second"}]});
    let (s, r) = post(&f.app, body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    // Muse's one system message holds the caller's text between the server's date and the effort's strength.
    let instructions = if cfg!(dgx_muse) { ".\n\nTop rules.\n\nDev note.\n\nReasoning strength: " } else { "<|im_start|>system\nTop rules.\n\nDev note.<|im_end|>" };
    assert!(p.contains(instructions), "{p}");
    // Qwen4's effort line is a system turn of its own, before the request's.
    let system = if cfg!(dgx_muse) { "<|start|>system" } else { "<|im_start|>system" };
    assert_eq!(p.matches(system).count(), if qwen4() { 2 } else { 1 }, "{p}");
    assert!(p.contains(&user_block("first\n\nquestion")), "{p}");
    assert!(p.contains(&earlier_answer("", "Prior answer.")), "{p}");
    let between = if cfg!(dgx_muse) { "" } else { "\n" };
    assert!(p.contains(&format!("{}{between}{}", user_block("Mid note."), user_block("second"))), "{p}");
}

#[tokio::test]
async fn function_call_round_trip() {
    let Some(f) = fixture(&read_turn()) else { return };
    let ask = json!({"role": "user", "content": "first 20 lines of src/main.py"});
    let body = json!({"model": "m", "tools": tools(), "tool_choice": "auto", "parallel_tool_calls": false, "input": [ask]});
    let (s, r) = post(&f.app, body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(r["status"], "completed");
    assert_eq!(r["parallel_tool_calls"], false);
    assert_eq!(r["tools"], tools(), "tools are echoed as sent");
    let out = r["output"].as_array().unwrap().clone();
    assert_eq!(out.len(), 2, "{r}");
    assert_eq!(out[0]["type"], "message");
    assert_eq!(out[0]["content"][0]["text"], "I'll read it.");
    let call = &out[1];
    assert_eq!(call["type"], "function_call");
    assert_eq!(call["name"], "read_file");
    assert_eq!(call["status"], "completed");
    assert!(call["id"].as_str().unwrap().starts_with("fc_"));
    assert!(call["call_id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(args(call), json!({"path": "src/main.py", "max_lines": 20}), "max_lines typed by the schema");
    let p = f.last_prompt();
    assert!(p.contains("\"name\": \"read_file\"") && p.contains("\"name\": \"get_weather\""), "{p}");

    // The next turn: a prior reasoning item, the output items as returned,
    // the function output, and a new user message.
    let mut input = vec![ask, json!({"type": "reasoning", "id": "rs_prior", "summary": [],
                                     "content": [{"type": "reasoning_text", "text": "The user wants the file."}]})];
    input.extend(out.iter().cloned());
    input.push(json!({"type": "function_call_output", "call_id": call["call_id"], "output": "print('hi')"}));
    input.push(json!({"role": "user", "content": "Now summarize."}));
    let body = json!({"model": "m", "tools": tools(), "input": input});
    let (s, r) = post(&f.app, body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    let want_assistant = "<|im_start|>assistant\n<think>\nThe user wants the file.\n</think>\n\nI'll read it.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n<parameter=max_lines>\n20\n</parameter>\n</function>\n</tool_call><|im_end|>";
    // Qwen4 also writes no line break before the call, and gives the tool result a turn of its own.
    let (want_assistant, result) = if cfg!(dgx_muse) {
        // Muse writes one message for the reasoning, one for the text and one for each call.
        ("<|start|>assistant to=self<|message|>The user wants the file.<|eom|><|start|>assistant to=commentary<|message|>I'll read it.<|eom|><|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">src/main.py</atem:parameter>\n<atem:parameter name=\"max_lines\">20</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>",
         "<|start|>tool read_file<|message|><tool_output name=\"read_file\">\nprint('hi')\n</tool_output><|eot|><|start|>user<|message|>Now summarize.<|eot|>")
    } else if qwen4() {
        ("<|im_start|>assistant\n<think>The user wants the file.</think>I'll read it.<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n<parameter=max_lines>\n20\n</parameter>\n</function>\n</tool_call><|im_end|>",
         "<|im_start|>tool\nprint('hi')\n<|im_end|>\n<|im_start|>user\nNow summarize.<|im_end|>")
    } else {
        (want_assistant, "<|im_start|>user\n<tool_response>\nprint('hi')\n</tool_response><|im_end|>\n<|im_start|>user\nNow summarize.<|im_end|>")
    };
    assert!(p.contains(want_assistant), "{p}");
    assert!(p.contains(result), "{p}");

    // tool_choice none: no function_call items.
    let body = json!({"model": "m", "tools": tools(), "tool_choice": "none", "input": "x"});
    let (s, r) = post(&f.app, body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert!(r["output"].as_array().unwrap().iter().all(|i| i["type"] == "message"), "{r}");
}

#[tokio::test]
async fn tool_choice_required_and_named() {
    // Muse reasons before a forced call when max_output_tokens leaves room, and this route shows the reasoning.
    let script = if cfg!(dgx_muse) {
        format!(" to=self<|message|>Read it.<|eom|><|start|>assistant{MUSE_CALL}")
    } else {
        READ_CALL.trim_start_matches("I'll read it.\n\n").to_string()
    };
    let Some(f) = fixture(&script) else { return };
    for choice in [json!("required"), json!({"type": "function", "name": "read_file"})] {
        let body = json!({"model": "m", "tools": tools(), "tool_choice": choice, "input": "x"});
        let (s, r) = post(&f.app, body).await;
        assert_eq!(s, StatusCode::OK, "{choice}: {r}");
        let mut out = r["output"].as_array().unwrap().clone();
        if cfg!(dgx_muse) {
            let thought = out.remove(0);
            assert_eq!((&thought["type"], &thought["content"][0]["text"]), (&json!("reasoning"), &json!("Read it.")), "{choice}: {r}");
        }
        assert_eq!(out.len(), 1, "{choice}: only the call: {r}");
        assert_eq!(out[0]["type"], "function_call", "{choice}");
        assert_eq!(out[0]["name"], "read_file", "{choice}");
        assert_eq!(args(&out[0]), json!({"path": "src/main.py", "max_lines": 20}), "{choice}");
        assert_eq!(r["tool_choice"], choice, "{choice}: echoed");
    }
    // A named function that is not in tools, and an unknown choice.
    for choice in [json!({"type": "function", "name": "nope"}), json!("any"), json!({"type": "web_search"})] {
        let body = json!({"model": "m", "tools": tools(), "tool_choice": choice, "input": "x"});
        let (s, r) = post(&f.app, body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{choice}: {r}");
    }
}

/// Codex sends tools that this server does not run (`web_search`, and `namespace` groups) beside its functions. They are
/// left out of the prompt, and the functions work. A choice that names a left-out tool becomes auto.
#[tokio::test]
async fn tools_of_other_types_are_left_out() {
    let bare = if cfg!(dgx_muse) { MUSE_CALL } else { READ_CALL.trim_start_matches("I'll read it.\n\n") };
    let Some(f) = fixture(bare) else { return };
    let group = json!({"type": "namespace", "name": "goals", "description": "Tools in the goals namespace.", "tools": [
        {"type": "function", "name": "create_goal", "strict": false, "parameters": {"type": "object", "properties": {}}}]});
    let search = json!({"type": "web_search", "external_web_access": true});
    let mut mixed = vec![search.clone(), group.clone()];
    mixed.extend(tools().as_array().unwrap().iter().cloned());
    let (s, _) = post(&f.app, json!({"model": "m", "tools": tools(), "input": "x"})).await;
    assert_eq!(s, StatusCode::OK);
    let alone = f.last_prompt();
    for choice in [json!("auto"), json!({"type": "web_search"})] {
        for stream in [false, true] {
            let body = json!({"model": "m", "tools": mixed, "tool_choice": choice, "input": "x", "stream": stream});
            let (s, raw) = post_raw(&f.app, "/v1/responses", body.to_string()).await;
            assert_eq!(s, StatusCode::OK, "{choice}: {raw}");
            assert_eq!(f.last_prompt(), alone, "{choice}: the prompt is the one of the functions alone");
            let r = if stream { sse_events(&raw).last().unwrap().1["response"].clone() } else { serde_json::from_str(&raw).unwrap() };
            assert_eq!(r["output"][0]["name"], "read_file", "{choice}: {r}");
            assert_eq!(r["tools"].as_array().unwrap().len(), mixed.len(), "echoed as sent");
        }
    }
    // No function is left: a plain answer, also when a call was required.
    let f = fixture("ok").unwrap();
    for choice in [json!("auto"), json!("required")] {
        let (s, r) = post(&f.app, json!({"model": "m", "tools": [search, group], "tool_choice": choice, "input": "x"})).await;
        assert_eq!(s, StatusCode::OK, "{choice}: {r}");
        assert_eq!(r["output"][0]["content"][0]["text"], "ok", "{choice}: {r}");
        assert!(!f.last_prompt().contains("goal"), "{choice}");
    }
}

/// Muse states a strength for each effort, and has no way not to reason: effort none is its lowest strength.
#[cfg(dgx_muse)]
#[tokio::test]
async fn muse_reasoning_effort_maps_like_the_chat_api() {
    let Some(f) = fixture("ok") else { return };
    for (effort, strength) in [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512), ("max", 512), ("minimal", 8), ("none", 8)] {
        let body = json!({"model": "m", "input": "hi", "reasoning": {"effort": effort, "summary": "auto"}, "max_output_tokens": 8});
        let (s, r) = post(&f.app, body).await;
        assert_eq!(s, StatusCode::OK, "effort {effort}: {r}");
        assert_eq!(r["reasoning"], json!({"effort": effort, "summary": "auto"}), "echoed");
        let p = f.last_prompt();
        assert!(p.contains(&format!("Reasoning strength: {strength}.")) && p.ends_with("<|start|>assistant"), "{effort}: {p}");
        let chat = json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": effort, "max_tokens": 4});
        let (s, r) = post_raw(&f.app, "/v1/chat/completions", chat.to_string()).await;
        assert_eq!(s, StatusCode::OK, "chat effort {effort}: {r}");
        assert_eq!(f.last_prompt(), p, "{effort}: both APIs render the same prompt");
    }
    let (s, r) = post(&f.app, json!({"model": "m", "input": "hi", "reasoning": {"effort": "extreme"}})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("reasoning.effort"), "{r}");
}

#[cfg(not(dgx_muse))]
#[tokio::test]
async fn reasoning_effort_maps_like_the_chat_api() {
    let Some(f) = fixture("ok") else { return };
    let instruction = |level: &str| format!("Reasoning effort is set to {level}.");
    // Each model's own table of effort names. Qwen4 reads "medium" as its level "high".
    let levels = if qwen4() {
        [("low", Some("low")), ("medium", Some("high")), ("high", Some("high")), ("xhigh", Some("xhigh")), ("max", Some("xhigh")), ("minimal", Some("low"))]
    } else {
        [("low", Some("low")), ("medium", None), ("high", Some("xhigh")), ("xhigh", Some("xhigh")), ("max", Some("xhigh")), ("minimal", Some("low"))]
    };
    for (effort, level) in levels {
        let body = json!({"model": "m", "input": "hi", "reasoning": {"effort": effort, "summary": "auto"}, "max_output_tokens": 8});
        let (s, r) = post(&f.app, body).await;
        assert_eq!(s, StatusCode::OK, "effort {effort}: {r}");
        assert_eq!(r["reasoning"], json!({"effort": effort, "summary": "auto"}), "echoed");
        let p = f.last_prompt();
        match level {
            None => assert!(!p.contains("Reasoning effort is set to"), "{effort}: {p}"),
            Some(l) => assert!(p.contains(&instruction(l)), "{effort} -> {l}: {p}"),
        }
        assert!(p.ends_with(thinking_on_tail()), "{effort}: an effort turns thinking on");
        let chat = json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": effort, "max_tokens": 4});
        let (s, r) = post_raw(&f.app, "/v1/chat/completions", chat.to_string()).await;
        assert_eq!(s, StatusCode::OK, "chat effort {effort}: {r}");
        assert_eq!(f.last_prompt(), p, "{effort}: both APIs render the same prompt");
    }
    let (s, _) = post(&f.app, json!({"model": "m", "input": "hi", "reasoning": {"effort": "none"}})).await;
    assert_eq!(s, StatusCode::OK);
    assert!(f.last_prompt().ends_with(thinking_off_tail()), "effort none turns thinking off");
    let (s, r) = post(&f.app, json!({"model": "m", "input": "hi", "reasoning": {"effort": "extreme"}})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("reasoning.effort"), "{r}");
}

#[tokio::test]
async fn reasoning_comes_back_as_a_reasoning_item() {
    let reply = if cfg!(dgx_muse) {
        " to=self<|message|>Let me think.<|eom|><|start|>assistant to=user<|message|>Answer."
    } else {
        "Let me think.\n</think>\n\nAnswer."
    };
    let Some(f) = fixture(reply) else { return };
    let body = json!({"model": "m", "input": "q", "reasoning": {"effort": "high"}, "include": ["reasoning.encrypted_content"]});
    let (s, r) = post(&f.app, body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let out = r["output"].as_array().unwrap();
    assert_eq!(out.len(), 2, "{r}");
    let rs = &out[0];
    assert_eq!(rs["type"], "reasoning");
    assert!(rs["id"].as_str().unwrap().starts_with("rs_"));
    assert_eq!(rs["summary"], json!([]));
    assert_eq!(rs["content"][0]["type"], "reasoning_text");
    assert_eq!(rs["content"][0]["text"].as_str().unwrap().trim(), "Let me think.");
    let enc = rs["encrypted_content"].as_str().unwrap();
    assert!(enc.starts_with(dgx_server::responses::PLAIN_REASONING_PREFIX), "{enc}");
    assert_eq!(out[1]["content"][0]["text"], "Answer.");
    let u = &r["usage"];
    let reasoning = u["output_tokens_details"]["reasoning_tokens"].as_u64().unwrap();
    assert!(reasoning > 0 && reasoning < u["output_tokens"].as_u64().unwrap(), "{u}");

    // Sent back with only encrypted_content, the reasoning is restored; a
    // foreign encrypted_content is ignored.
    let back = json!({"type": "reasoning", "id": rs["id"], "summary": [], "encrypted_content": enc});
    let body = json!({"model": "m", "input": [{"role": "user", "content": "q"}, back, out[1].clone(), {"role": "user", "content": "more"}]});
    let (s, r) = post(&f.app, body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    assert!(p.contains(&earlier_answer("Let me think.", "Answer.")), "{p}");
    let foreign = json!({"type": "reasoning", "id": "rs_x", "summary": [], "encrypted_content": "gAAAAABfake"});
    let body = json!({"model": "m", "input": [{"role": "user", "content": "q"}, foreign, out[1].clone(), {"role": "user", "content": "more"}]});
    let (s, _) = post(&f.app, body).await;
    assert_eq!(s, StatusCode::OK);
    let p = f.last_prompt();
    assert!(p.contains(&earlier_answer("", "Answer.")) && !p.contains("gAAAA"), "{p}");
}

#[tokio::test]
async fn max_output_tokens_makes_the_response_incomplete() {
    let Some(f) = fixture("Monday\nTuesday\nWednesday\nThursday\n") else { return };
    let (s, r) = post(&f.app, json!({"model": "m", "input": "days", "max_output_tokens": 2})).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    assert_eq!(r["status"], "incomplete");
    assert_eq!(r["incomplete_details"], json!({"reason": "max_output_tokens"}));
    assert_eq!(r["max_output_tokens"], 2);
    assert_eq!(r["usage"]["output_tokens"], 2);
    assert_eq!(r["output"][0]["type"], "message");
    assert_eq!(r["output"][0]["status"], "incomplete");
    // Streaming ends with response.incomplete.
    let body = json!({"model": "m", "input": "days", "max_output_tokens": 2, "stream": true});
    let (s, raw) = post_raw(&f.app, "/v1/responses", body.to_string()).await;
    assert_eq!(s, StatusCode::OK, "{raw}");
    let ev = sse_events(&raw);
    let (name, last) = ev.last().unwrap();
    assert_eq!(name, "response.incomplete");
    assert_eq!(last["response"]["status"], "incomplete");
    assert_eq!(last["response"]["incomplete_details"]["reason"], "max_output_tokens");
    for bad in [json!(0), json!(-1), json!("10")] {
        let (s, r) = post(&f.app, json!({"model": "m", "input": "days", "max_output_tokens": bad})).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad}: {r}");
    }
}

#[tokio::test]
async fn stream_emits_the_event_sequence() {
    let reply = if cfg!(dgx_muse) {
        format!(" to=self<|message|>Let me look.<|eom|><|start|>assistant{}", read_turn())
    } else {
        format!("Let me look.\n</think>\n\n{READ_CALL}")
    };
    let Some(f) = fixture(&reply) else { return };
    let body = json!({"model": "gpt-5", "stream": true, "tools": tools(), "reasoning": {"effort": "high"},
                      "input": [{"role": "user", "content": "first 20 lines of src/main.py"}]});
    let (s, raw) = post_raw(&f.app, "/v1/responses", body.to_string()).await;
    assert_eq!(s, StatusCode::OK, "{raw}");
    let ev = sse_events(&raw);
    for (i, (_, v)) in ev.iter().enumerate() {
        assert_eq!(v["sequence_number"].as_u64(), Some(i as u64), "sequence numbers count from 0: {v}");
    }
    // Event names with runs of the same delta collapsed.
    let mut names: Vec<&str> = Vec::new();
    for (n, _) in &ev {
        if !(n.ends_with(".delta") && names.last() == Some(&n.as_str())) {
            names.push(n);
        }
    }
    let want = [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.content_part.added",
        "response.reasoning_text.delta",
        "response.reasoning_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ];
    assert_eq!(names, want, "{raw}");
    let created = &ev[0].1["response"];
    assert_eq!(created["status"], "in_progress");
    assert_eq!(created["model"], "gpt-5");
    assert_eq!(created["output"], json!([]));

    let joined = |ty: &str, field: &str| -> String { ev.iter().filter(|(n, _)| n == ty).map(|(_, v)| v[field].as_str().unwrap().to_string()).collect() };
    let reasoning = joined("response.reasoning_text.delta", "delta");
    assert_eq!(reasoning.trim(), "Let me look.");
    assert_eq!(joined("response.reasoning_text.done", "text"), reasoning);
    let text = joined("response.output_text.delta", "delta");
    assert_eq!(text, "I'll read it.");
    assert_eq!(joined("response.output_text.done", "text"), text);
    let arguments = joined("response.function_call_arguments.delta", "delta");
    assert_eq!(serde_json::from_str::<Value>(&arguments).unwrap(), json!({"path": "src/main.py", "max_lines": 20}));
    assert_eq!(joined("response.function_call_arguments.done", "arguments"), arguments);

    // Items: output_index 0, 1, 2; deltas carry their item's id; the final
    // response holds the items as output_item.done sent them.
    let done: Vec<&Value> = ev.iter().filter(|(n, _)| n == "response.output_item.done").map(|(_, v)| v).collect();
    for (i, d) in done.iter().enumerate() {
        assert_eq!(d["output_index"].as_u64(), Some(i as u64));
    }
    for (n, v) in &ev {
        if n.ends_with(".delta") || n.ends_with("text.done") || n.ends_with("arguments.done") || n.starts_with("response.content_part") {
            let i = v["output_index"].as_u64().unwrap() as usize;
            assert_eq!(v["item_id"], done[i]["item"]["id"], "{n}");
        }
    }
    let fin = &ev.last().unwrap().1["response"];
    assert_eq!(fin["status"], "completed");
    let out = fin["output"].as_array().unwrap();
    assert_eq!(out.len(), 3, "{fin}");
    for (i, item) in out.iter().enumerate() {
        assert_eq!(item, &done[i]["item"]);
    }
    assert_eq!(out[0]["type"], "reasoning");
    assert_eq!(out[1]["type"], "message");
    assert_eq!(out[1]["content"][0]["text"], "I'll read it.");
    assert_eq!(out[2]["type"], "function_call");
    assert_eq!(out[2]["name"], "read_file");
    assert!(out[2]["call_id"].as_str().unwrap().starts_with("call_"));
    let u = &fin["usage"];
    assert!(u["output_tokens"].as_u64().unwrap() > 10, "{u}");
    assert!(u["output_tokens_details"]["reasoning_tokens"].as_u64().unwrap() > 0, "{u}");
    assert_eq!(u["total_tokens"].as_u64(), Some(u["input_tokens"].as_u64().unwrap() + u["output_tokens"].as_u64().unwrap()));
    assert!(f.last_prompt().ends_with(thinking_on_tail()), "thinking on");
    if cfg!(dgx_muse) {
        assert!(f.last_prompt().contains("Reasoning strength: 256."), "effort high: {}", f.last_prompt());
    }
}

#[tokio::test]
async fn stateful_and_unknown_requests_are_rejected() {
    let Some(f) = fixture("ok") else { return };
    let cases: Vec<(&str, String, &str)> = vec![
        ("previous_response_id", json!({"model": "m", "input": "hi", "previous_response_id": "resp_1"}).to_string(), "previous_response_id"),
        ("store", json!({"model": "m", "input": "hi", "store": true}).to_string(), "store"),
        ("background", json!({"model": "m", "input": "hi", "background": true}).to_string(), "background"),
        ("conversation", json!({"model": "m", "input": "hi", "conversation": "conv_1"}).to_string(), "conversation"),
        ("conversation object", json!({"model": "m", "input": "hi", "conversation": {"id": "conv_1"}}).to_string(), "conversation"),
        ("prompt template", json!({"model": "m", "input": "hi", "prompt": {"id": "pmpt_1"}}).to_string(), "prompt"),
        ("include", json!({"model": "m", "input": "hi", "include": ["file_search_call.results"]}).to_string(), "file_search_call.results"),
        ("unknown item", json!({"model": "m", "input": [{"type": "web_search_call", "id": "ws_1"}, {"role": "user", "content": "hi"}]}).to_string(), "web_search_call"),
        ("item_reference", json!({"model": "m", "input": [{"type": "item_reference", "id": "msg_1"}]}).to_string(), "item_reference"),
        ("tool type", json!({"model": "m", "input": "hi", "tools": [{"type": 5}]}).to_string(), "tools.0.type"),
        ("function under a wrong type", json!({"model": "m", "input": "hi", "tools": [{"type": "funtion", "name": "f", "parameters": {"type": "object"}}]}).to_string(), "tools.0.type"),
        ("function without a name", json!({"model": "m", "input": "hi", "tools": [{"type": "web_search"}, {"type": "function"}]}).to_string(), "tools.1.name"),
        ("unknown part", json!({"model": "m", "input": [{"role": "user", "content": [{"type": "input_hologram", "url": "x"}]}]}).to_string(), "input_hologram"),
        ("bad role", json!({"model": "m", "input": [{"role": "tool", "content": "x"}]}).to_string(), "role"),
        ("prefill", json!({"model": "m", "input": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}).to_string(), "prefill"),
        ("no input", json!({"model": "m"}).to_string(), "input"),
        ("bad json", "{not json".to_string(), "JSON"),
        ("text format", json!({"model": "m", "input": "hi", "text": {"format": {"type": "xml"}}}).to_string(), "text.format"),
    ];
    for (what, body, needle) in cases {
        let (s, raw) = post_raw(&f.app, "/v1/responses", body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{what}: {raw}");
        let r: Value = serde_json::from_str(&raw).unwrap_or_else(|e| panic!("{what}: {raw:?}: {e}"));
        let msg = r["error"]["message"].as_str().unwrap_or_else(|| panic!("{what}: {r}"));
        assert!(msg.contains(needle), "{what}: {r}");
    }
    // store false, background false, a null conversation and an empty include are served.
    let body = json!({"model": "m", "input": "hi", "store": false, "background": false, "conversation": null, "include": [], "previous_response_id": null});
    let (s, r) = post(&f.app, body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
}

#[tokio::test]
async fn images_and_files_become_notes() {
    let Some(f) = fixture("ok") else { return };
    let body = json!({"model": "m", "tools": tools(), "input": [
        {"role": "user", "content": [{"type": "input_text", "text": "Look:"},
                                     {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "auto"}]},
        {"type": "function_call", "call_id": "call_1", "name": "read_file", "arguments": "{\"path\": \"a.pdf\"}"},
        {"type": "function_call_output", "call_id": "call_1",
         "output": [{"type": "input_text", "text": "Contents:"}, {"type": "input_file", "file_data": "AAAA", "filename": "a.pdf"}]},
        {"role": "user", "content": [{"type": "input_file", "file_id": "file_1"}, {"type": "input_text", "text": "And this?"}]}]});
    let (s, r) = post(&f.app, body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let p = f.last_prompt();
    assert!(p.contains(&user_block("Look:\n\n[image omitted: this server's model reads text only]")), "{p}");
    let result = "Contents:\n\n[file omitted: this server's model reads text only]";
    let result = if cfg!(dgx_muse) {
        format!("<|start|>tool read_file<|message|><tool_output name=\"read_file\">\n{result}\n</tool_output><|eot|>")
    } else if qwen4() {
        format!("<|im_start|>tool\n{result}\n<|im_end|>")
    } else {
        format!("<tool_response>\n{result}\n</tool_response>")
    };
    assert!(p.contains(&result), "{p}");
    assert!(p.contains(&user_block("[file omitted: this server's model reads text only]\n\nAnd this?")), "{p}");
    assert!(!p.contains("<|image_pad|>") && !p.contains("<|vision_start|>"), "{p}");
    if cfg!(dgx_muse) {
        assert!(dgx_server::tokenizer::MEDIA_TOKENS.iter().all(|t| !p.contains(t)), "{p}");
    }
}

#[tokio::test]
async fn text_format_json_schema_is_enforced() {
    let Some(f) = fixture("not json at all") else { return };
    let schema = json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "additionalProperties": false});
    let body = json!({"model": "m", "input": "x", "max_output_tokens": 40,
                      "text": {"format": {"type": "json_schema", "name": "count", "schema": schema, "strict": true}}});
    let (s, r) = post(&f.app, body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let text = r["output"][0]["content"][0]["text"].as_str().unwrap().to_string();
    // The mock fills free positions with the lowest allowed token, so the
    // value may run to max_output_tokens; a finished reply must be valid.
    if r["status"] == "completed" {
        let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text:?}: {e}"));
        assert!(v["n"].as_f64().is_some_and(|x| x.fract() == 0.0), "{text}");
    } else {
        assert!(text.starts_with('{'), "{text:?}");
    }
    assert_eq!(r["text"]["format"]["name"], "count", "echoed");
}
