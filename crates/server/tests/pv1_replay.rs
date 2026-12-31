//! Replays of the request and response shapes from failed tool-use tasks
//! of an agentic coding evaluation (a client with five file tools, below)
//! run against the engine.
//!
//! In those tasks the model called tools the request does not define
//! (`edit_file` with `context`/`replacement`, `grep`, `run_file`), often two
//! in one turn, and the client answered each with a tool message saying the
//! arguments did not match. These tests check that the server passes such
//! calls through as the Qwen3 tool-call format defines them, and that the
//! conversation that follows renders to the recorded prompt. They need the checkpoint's
//! tokenizer and chat template, as tests/http.rs does, and skip without them.

mod common;

use std::io::BufRead;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::mock::MockMode;
use dgx_server::template::{ChatTemplate, messages_for_template, tools_for_template};
use dgx_server::tokenizer::Tokenizer;
use http_body_util::BodyExt;
use serde_json::{Map, Value, json};
use tower::ServiceExt;

fn ckpt() -> Option<PathBuf> {
    let d = dgx_model::default_checkpoint_dir()?;
    d.join("tokenizer.json").exists().then_some(d)
}

/// A server whose mock engine emits `reply` for every request.
fn app(reply: &str) -> Option<(axum::Router, Tokenizer)> {
    let d = ckpt()?;
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let ids = tok.encode(reply);
    let engine = dgx_server::mock_engine(&tok, MockMode::Script(Arc::new(move |_p: &[u32]| ids.clone())), Duration::ZERO).unwrap();
    let state = dgx_server::app_state(&d, engine, "qwen3.8-flash-next", 262_144).unwrap();
    Some((dgx_server::api::router(state), tok))
}

async fn post(app: &axum::Router, path: &str, body: Value) -> (StatusCode, Value) {
    let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap())
}

/// The five tools the evaluation client sends.
fn pv1_tools() -> Value {
    let path = json!({"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]});
    json!([
        {"type": "function", "function": {"name": "list_files", "description": "List files under a directory of the repository (recursive).",
         "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "directory, '.' for the root"}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "read_file", "description": "Read a text file from the repository.", "parameters": path}},
        {"type": "function", "function": {"name": "search", "description": "Search all repository files for a regular expression; returns path:line: text for each match.",
         "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}},
        {"type": "function", "function": {"name": "write_file", "description": "Create or overwrite a text file with the full new content.",
         "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
        {"type": "function", "function": {"name": "run_tests", "description": "Run one test file of the repository with python and return its output and pass/fail.", "parameters": path}}
    ])
}

const SYSTEM: &str = "You are a careful senior software engineer. Follow the instructions exactly. You can use tools to inspect and change the repository.";

/// Turn 5 of tool-rename-key (seed 17, thinking on, effort low): two calls
/// to `edit_file`, which the request does not define.
#[cfg(not(dgx_muse))]
const EDIT_FILE_TURN: &str = "<think>\nRename in both files.\n</think>\n\n\
<tool_call>\n<function=edit_file>\n<parameter=path>\nconfig/defaults.py\n</parameter>\n<parameter=context>\nmax_conn = 16\n</parameter>\n<parameter=replacement>\nmax_connections = 16\n</parameter>\n</function>\n</tool_call>\n\
<tool_call>\n<function=edit_file>\n<parameter=path>\nconfig/prod.py\n</parameter>\n<parameter=context>\nmax_conn = 64\n</parameter>\n<parameter=replacement>\nmax_connections = 64\n</parameter>\n</function>\n</tool_call>";

/// The same turn as Muse writes it: one message for the reasoning and one for each call.
#[cfg(dgx_muse)]
const EDIT_FILE_TURN: &str = " to=self<|message|>\nRename in both files.\n<|eom|>\
<|start|>assistant to=edit_file<|message|><atem:function_calls>\n<atem:invoke name=\"edit_file\">\n<atem:parameter name=\"path\">config/defaults.py</atem:parameter>\n<atem:parameter name=\"context\">max_conn = 16</atem:parameter>\n<atem:parameter name=\"replacement\">max_connections = 16</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>\
<|start|>assistant to=edit_file<|message|><atem:function_calls>\n<atem:invoke name=\"edit_file\">\n<atem:parameter name=\"path\">config/prod.py</atem:parameter>\n<atem:parameter name=\"context\">max_conn = 64</atem:parameter>\n<atem:parameter name=\"replacement\">max_connections = 64</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

fn on_low() -> Value {
    json!({"enable_thinking": true, "reasoning_effort": "low"})
}

/// The Qwen3 tool-call parser keeps a call to an undefined tool: the name as the
/// model wrote it and its parameters as strings (no schema to coerce them
/// to). The client, not the server, rejects it.
#[tokio::test]
async fn undefined_tool_calls_pass_through_as_vllm_parses_them() {
    let Some((app, _)) = app(EDIT_FILE_TURN) else { return eprintln!("no checkpoint; skipped") };
    let body = json!({"model": "qwen3.8-flash-next", "messages": [{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": "Rename max_conn to max_connections."}],
                      "tools": pv1_tools(), "tool_choice": "auto", "max_tokens": 8192, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                      "seed": 22, "chat_template_kwargs": on_low()});
    let (status, r) = post(&app, "/v1/chat/completions", body).await;
    assert_eq!(status, StatusCode::OK, "{r}");
    let c = &r["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls");
    let m = &c["message"];
    assert_eq!(m["reasoning"], "\nRename in both files.\n");
    assert!(m["content"].is_null(), "{m}");
    let calls = m["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["function"]["name"], "edit_file");
    assert_eq!(calls[0]["function"]["arguments"], r#"{"path": "config/defaults.py", "context": "max_conn = 16", "replacement": "max_connections = 16"}"#);
    assert_eq!(calls[1]["function"]["arguments"], r#"{"path": "config/prod.py", "context": "max_conn = 64", "replacement": "max_connections = 64"}"#);
    assert_ne!(calls[0]["id"], calls[1]["id"]);
}

/// The same turn streamed: the deltas carry the same two calls, indexed 0
/// and 1, and the stream ends with finish_reason "tool_calls".
#[tokio::test]
async fn undefined_tool_calls_stream_like_the_non_streaming_reply() {
    let Some((app, _)) = app(EDIT_FILE_TURN) else { return eprintln!("no checkpoint; skipped") };
    let body = json!({"messages": [{"role": "user", "content": "Rename max_conn."}], "tools": pv1_tools(), "stream": true,
                      "chat_template_kwargs": on_low()});
    let req = Request::post("/v1/chat/completions").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let bytes = app.oneshot(req).await.unwrap().into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8_lossy(&bytes);
    let chunks: Vec<Value> = text
        .split("\n\n")
        .filter_map(|e| e.trim().strip_prefix("data: "))
        .filter(|j| *j != "[DONE]")
        .map(|j| serde_json::from_str(j).unwrap())
        .collect();
    let mut names: Vec<(u64, String)> = Vec::new();
    let mut args = vec![String::new(), String::new()];
    let mut finish = None;
    for ch in &chunks {
        let c = &ch["choices"][0];
        for tc in c["delta"]["tool_calls"].as_array().into_iter().flatten() {
            let i = tc["index"].as_u64().unwrap();
            if let Some(n) = tc["function"]["name"].as_str() {
                names.push((i, n.to_string()));
            }
            if let Some(a) = tc["function"]["arguments"].as_str() {
                args[i as usize].push_str(a);
            }
        }
        if let Some(f) = c["finish_reason"].as_str() {
            finish = Some(f.to_string());
        }
    }
    assert_eq!(names, vec![(0, "edit_file".to_string()), (1, "edit_file".to_string())]);
    let a0: Value = serde_json::from_str(&args[0]).unwrap();
    assert_eq!(a0, json!({"path": "config/defaults.py", "context": "max_conn = 16", "replacement": "max_connections = 16"}));
    let a1: Value = serde_json::from_str(&args[1]).unwrap();
    assert_eq!(a1["path"], "config/prod.py");
    assert_eq!(finish.as_deref(), Some("tool_calls"));
}

/// The conversation after that turn, as the evaluation client sends it:
/// assistant content "" with the calls' arguments as JSON strings, one tool
/// message per call carrying the client's schema error. The server renders
/// the arguments as parameters (not as a JSON string) and the error inside
/// a tool response, then the thinking generation prompt.
#[cfg(not(dgx_muse))]
#[tokio::test]
async fn history_with_rejected_undefined_calls_renders_them_as_parameters() {
    let Some((app, tok)) = app("x") else { return eprintln!("no checkpoint; skipped") };
    let err = "error: arguments did not match the tool schema";
    let calls = json!([
        {"id": "chatcmpl-tool-a", "type": "function", "function": {"name": "edit_file",
         "arguments": "{\"path\": \"config/defaults.py\", \"context\": \"max_conn = 16\", \"replacement\": \"max_connections = 16\"}"}},
        {"id": "chatcmpl-tool-b", "type": "function", "function": {"name": "edit_file",
         "arguments": "{\"path\": \"config/prod.py\", \"context\": \"max_conn = 64\", \"replacement\": \"max_connections = 64\"}"}}
    ]);
    let messages = json!([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Rename max_conn to max_connections."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "chatcmpl-tool-0", "type": "function",
         "function": {"name": "read_file", "arguments": "{\"path\": \"config/defaults.py\"}"}}]},
        {"role": "tool", "tool_call_id": "chatcmpl-tool-0", "content": "# Default settings.\nREQUEST_TIMEOUT_S = 37\nRETRIES = 4\nmax_conn = 16\n"},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "chatcmpl-tool-a", "content": err},
        {"role": "tool", "tool_call_id": "chatcmpl-tool-b", "content": err}
    ]);
    let body = json!({"messages": messages, "tools": pv1_tools(), "chat_template_kwargs": on_low()});
    let (status, r) = post(&app, "/tokenize", body).await;
    assert_eq!(status, StatusCode::OK, "{r}");
    let ids: Vec<u32> = r["tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let text = tok.decode(&ids);
    assert!(
        text.contains("<function=edit_file>\n<parameter=path>\nconfig/defaults.py\n</parameter>\n<parameter=context>\nmax_conn = 16\n</parameter>\n<parameter=replacement>\nmax_connections = 16\n</parameter>\n</function>"),
        "{text}"
    );
    assert!(!text.contains("\"context\""), "arguments rendered as a JSON string: {text}");
    // Qwen4 gives each tool result a turn and opens the think block without a line break.
    let (result, tail) = if common::qwen4(&ckpt().unwrap()) {
        (format!("<|im_start|>tool\n{err}\n<|im_end|>"), "<|im_start|>assistant\n<think>")
    } else {
        (format!("<tool_response>\n{err}\n</tool_response>"), "<|im_start|>assistant\n<think>\n")
    };
    assert_eq!(text.matches(&result).count(), 2, "{text}");
    assert!(text.ends_with(tail), "{text:?}");
}

/// Every recorded conversation of the evaluation client (pv1-conversations.jsonl:
/// python, typescript, edit and multi-turn tool prompts, thinking off and
/// on-low, including calls to undefined tools and the client's error
/// replies) renders and tokenizes to its recorded reference prompt_token_ids.
#[cfg(not(dgx_muse))]
#[test]
fn pv1_conversations_render_to_vllms_prompt_tokens() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    if common::qwen4(&d) {
        return eprintln!("skipped: the recorded prompt ids are Qwen3.8's");
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../results/server/pv1-conversations.jsonl");
    let tmpl = ChatTemplate::from_file(&d.join("chat_template.jinja")).unwrap();
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let (mut n, mut bad) = (0, Vec::new());
    for l in std::io::BufReader::new(std::fs::File::open(&path).unwrap()).lines() {
        let p: Value = serde_json::from_str(&l.unwrap()).unwrap();
        let msgs = messages_for_template(p["messages"].as_array().unwrap());
        let tools = p.get("tools").and_then(Value::as_array).map(|t| tools_for_template(t));
        let mut kw = Map::new();
        kw.insert("add_generation_prompt".into(), json!(true));
        kw.insert("enable_thinking".into(), json!(false));
        if let Some(Value::Object(extra)) = p.get("kwargs") {
            for (k, v) in extra {
                kw.insert(k.clone(), v.clone());
            }
        }
        let ids = tok.encode(&tmpl.render(&msgs, tools.as_ref(), &kw).unwrap());
        let want: Vec<u32> = p["prompt_token_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        n += 1;
        if ids != want {
            bad.push(p["id"].as_str().unwrap().to_string());
        }
    }
    assert_eq!(n, 315);
    assert!(bad.is_empty(), "{} of {n} differ from the recorded prompt_token_ids: {:?}", bad.len(), &bad[..bad.len().min(5)]);
}
