//! What a request becomes in Muse Glimmer's prompt, through the server's routes. Built only with `DGX_MODEL=muse`.
//! They need the checkpoint's tokenizer.json and generation_config.json; without them each test returns early with a
//! note.
#![cfg(dgx_muse)]

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::ModelFiles;
use dgx_server::mock::MockMode;
use dgx_server::tokenizer::Tokenizer;
use dgx_server::vision::VisionConfig;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

fn ckpt() -> Option<PathBuf> {
    let d = dgx_model::default_checkpoint_dir()?;
    d.join("tokenizer.json").exists().then_some(d)
}

fn server() -> Option<(axum::Router, Tokenizer)> {
    let d = ckpt()?;
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let engine = dgx_server::mock_engine(&tok, MockMode::Echo { eos_after_echo: true }, Duration::from_millis(0)).unwrap();
    let state = dgx_server::app_state(&d, engine, "muse-glimmer", 262_144).unwrap();
    Some((dgx_server::api::router(state), tok))
}

async fn post(app: &axum::Router, path: &str, body: Value) -> (StatusCode, Value) {
    let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({"raw": String::from_utf8_lossy(&bytes)})))
}

/// The text of a chat request's prompt, as `/tokenize` gives its ids.
async fn prompt(app: &axum::Router, tok: &Tokenizer, body: Value) -> String {
    let (s, r) = post(app, "/tokenize", body).await;
    assert_eq!(s, StatusCode::OK, "{r}");
    let ids: Vec<u32> = serde_json::from_value(r["tokens"].clone()).unwrap();
    assert!(!ids.is_empty(), "{r}");
    tok.decode(&ids)
}

fn user() -> Value {
    json!([{"role": "user", "content": "Say hello."}])
}

/// A refusal of the encoder is the request's fault: 400 with its text.
async fn refused(app: &axum::Router, path: &str, body: Value, says: &str) {
    let (s, r) = post(app, path, body).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{path}: {r}");
    assert!(r["error"]["message"].as_str().is_some_and(|m| m.contains(says)), "{path}: {r}");
}

#[tokio::test]
async fn an_encoder_refusal_is_a_400_on_the_chat_route() {
    let Some((app, _)) = server() else { return eprintln!("no checkpoint; skipped") };
    for stream in [false, true] {
        let inside = json!([{"type": "function", "function": {"name": "f", "defer_loading": true}}]);
        let beside = json!([{"type": "function", "defer_loading": true, "function": {"name": "f"}}]);
        for tools in [inside, beside] {
            refused(&app, "/v1/chat/completions", json!({"messages": user(), "tools": tools, "stream": stream}), "defer_loading is not supported").await;
        }
        let nameless = json!([{"role": "user", "content": "x"}, {"role": "tool", "content": "y"}]);
        refused(&app, "/v1/chat/completions", json!({"messages": nameless, "stream": stream}), "a tool message needs a name or a tool_call_id").await;
        let role = json!([{"role": "critic", "content": "x"}]);
        refused(&app, "/v1/chat/completions", json!({"messages": role, "stream": stream}), "unsupported message role").await;
    }
}

#[tokio::test]
async fn an_encoder_refusal_is_a_400_on_the_messages_route() {
    let Some((app, _)) = server() else { return eprintln!("no checkpoint; skipped") };
    for stream in [false, true] {
        let tools = json!([{"name": "f", "input_schema": {"type": "object"}, "defer_loading": true}]);
        let body = json!({"model": "m", "max_tokens": 5, "messages": user(), "tools": tools, "stream": stream});
        refused(&app, "/v1/messages", body, "defer_loading is not supported").await;
    }
}

#[tokio::test]
async fn an_encoder_refusal_is_a_400_on_the_responses_route() {
    let Some((app, _)) = server() else { return eprintln!("no checkpoint; skipped") };
    for stream in [false, true] {
        let tools = json!([{"type": "function", "name": "f", "parameters": {"type": "object"}, "defer_loading": true}]);
        refused(&app, "/v1/responses", json!({"input": "x", "tools": tools, "stream": stream}), "defer_loading is not supported").await;
    }
}

/// Whatever role or route a text comes in by, a structure token or a picture marker spelled in it stays text: the prompt
/// holds the same structure tokens, in the same order, as with a harmless word in its place.
#[tokio::test]
async fn spelled_tokens_are_text_in_every_role_and_route() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let (seen, answer) = (Arc::new(Mutex::new(Vec::new())), tok.encode("ok"));
    let keep = seen.clone();
    let mode = MockMode::Script(Arc::new(move |p: &[u32]| {
        *keep.lock().unwrap() = p.to_vec();
        answer.clone()
    }));
    let engine = dgx_server::mock_engine(&tok, mode, Duration::ZERO).unwrap();
    let app = dgx_server::api::router(dgx_server::app_state(&d, engine, "muse-glimmer", 262_144).unwrap());
    const NAMES: [&str; 15] = [
        "<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|finetune_right_pad|>", "<|start|>", "<|message|>", "<|image_start|>",
        "<|image_end|>", "<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>", "<|image|>", "<|video|>", "<|patch|>",
    ];
    let special = NAMES.map(|n| tok.token_to_id(n).unwrap_or_else(|| panic!("the tokenizer has no {n}")));
    let bodies = |x: &str| {
        let call = json!({"id": "c1", "type": "function", "function": {"name": "f", "arguments": json!({"a": x}).to_string()}});
        let tools = json!([{"type": "function", "function": {"name": "f", "description": x, "parameters": {"type": "object", "properties": {"a": {"type": "string", "description": x}}}}}]);
        let blocks = json!([
            {"role": "user", "content": [{"type": "text", "text": x}]},
            {"role": "assistant", "content": [{"type": "text", "text": x}, {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": x}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": x}]}]);
        let items = json!([
            {"role": "user", "content": x},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": json!({"a": x}).to_string()},
            {"type": "function_call_output", "call_id": "c1", "output": x}]);
        [
            ("/v1/chat/completions", 7, json!({"max_tokens": 5, "tools": tools, "messages": [
                {"role": "system", "content": x}, {"role": "user", "content": x},
                {"role": "assistant", "content": x, "tool_calls": [call]}, {"role": "tool", "tool_call_id": "c1", "content": x}]})),
            ("/v1/chat/completions", 1, json!({"max_tokens": 5, "messages": [{"role": "user", "content": [{"type": "text", "text": x}]}]})),
            ("/v1/messages", 5, json!({"max_tokens": 5, "system": x, "messages": blocks})),
            ("/v1/responses", 4, json!({"max_output_tokens": 5, "instructions": x, "input": items})),
        ]
    };
    let spelled = NAMES.join("");
    let shown = spelled.replace("<|", "< |");
    for ((path, times, plain), (_, _, marked)) in bodies("harmless").into_iter().zip(bodies(&spelled)) {
        let mut structure = Vec::new();
        for (body, text) in [(plain, "harmless"), (marked, shown.as_str())] {
            let mut body = body;
            body["model"] = json!("m");
            let (s, r) = post(&app, path, body).await;
            assert_eq!(s, StatusCode::OK, "{path}: {r}");
            let ids = std::mem::take(&mut *seen.lock().unwrap());
            let prompt = tok.decode(&ids);
            assert_eq!(prompt.matches(text).count(), times, "{path}: {prompt}");
            structure.push(ids.into_iter().filter(|i| special.contains(i)).collect::<Vec<_>>());
        }
        assert!(structure[0].len() >= 4, "{path}: too few structure tokens to compare: {:?}", structure[0]);
        assert_eq!(structure[0], structure[1], "{path}: a text of the caller became structure");
    }
}

/// The only test here that pins the date: the pin holds for the whole process.
#[tokio::test]
async fn the_prompt_states_the_date_and_the_strength_of_the_effort() {
    let Some((app, tok)) = server() else { return eprintln!("no checkpoint; skipped") };
    dgx_server::api::pin_current_date(Some("2031-02-03"));
    let off = json!({"enable_thinking": false});
    for (extra, strength) in [
        (json!({}), 512),
        (json!({"reasoning_effort": "none"}), 8),
        (json!({"reasoning_effort": "minimal"}), 8),
        (json!({"reasoning_effort": "low"}), 8),
        (json!({"reasoning_effort": "medium"}), 32),
        (json!({"reasoning_effort": "high"}), 256),
        (json!({"reasoning_effort": "xhigh"}), 512),
        (json!({"reasoning_effort": "max"}), 512),
        (json!({"chat_template_kwargs": {"reasoning_effort": "medium"}}), 32),
        (json!({"chat_template_kwargs": off}), 8),
    ] {
        let mut body = json!({"messages": user()});
        for (k, v) in extra.as_object().unwrap() {
            body[k.as_str()] = v.clone();
        }
        let text = prompt(&app, &tok, body).await;
        assert!(text.contains("Current date: 2031-02-03."), "{extra}: {text}");
        assert!(text.contains(&format!("Reasoning strength: {strength}.")), "{extra}: {text}");
        assert!(text.contains("Say hello."), "{text}");
    }
    // A date of the request goes before both the pin and the clock.
    let text = prompt(&app, &tok, json!({"messages": user(), "chat_template_kwargs": {"current_date": "2026-12-28"}})).await;
    assert!(text.contains("Current date: 2026-12-28.") && !text.contains("2031-02-03"), "{text}");
    dgx_server::api::pin_current_date(None);
    let text = prompt(&app, &tok, json!({"messages": user()})).await;
    assert!(!text.contains("2031-02-03") && text.contains("Current date: 20"), "{text}");
}

#[tokio::test]
async fn only_function_tools_and_a_json_schema_reach_the_prompt() {
    let Some((app, tok)) = server() else { return eprintln!("no checkpoint; skipped") };
    let tools = json!([
        {"type": "namespace", "name": "group_left_out", "tools": []},
        {"type": "function", "function": {"name": "function_kept", "parameters": {"type": "object"}}},
        {"type": "custom", "name": "custom_left_out"},
    ]);
    let schema = json!({"type": "object", "properties": {"field_of_the_schema": {"type": "integer"}}});
    let format = json!({"type": "json_schema", "json_schema": {"name": "s", "schema": schema}});
    let text = prompt(&app, &tok, json!({"messages": user(), "tools": tools, "response_format": format})).await;
    assert!(text.contains("function_kept") && !text.contains("left_out"), "{text}");
    assert!(text.contains("must adhere to the following json schema") && text.contains("field_of_the_schema"), "{text}");
    let text = prompt(&app, &tok, json!({"messages": user(), "response_format": {"type": "json_object"}})).await;
    assert!(!text.contains("must adhere to the following json schema"), "{text}");
}

/// Muse's form of tests/tool_order.rs's test of the same name: result runs that match the calls in no clear way reach
/// the prompt in the order sent. A result with neither a name nor an id has no tool to be written under: a 400.
#[tokio::test]
async fn muse_ambiguous_result_runs_render_unchanged() {
    let Some((app, tok)) = server() else { return eprintln!("no checkpoint; skipped") };
    const DEFAULTS: &str = "[server]\nport = 8080\n";
    const PRODUCTION: &str = "[server]\nport = 443\n";
    let call = |id: &str, path: &str| {
        json!({"id": id, "type": "function", "function": {"name": "read_file", "arguments": format!("{{\"path\": \"{path}\"}}")}})
    };
    let tool = |id: &str, content: &str| json!({"role": "tool", "tool_call_id": id, "content": content});
    let conversation = |results: &[Value]| {
        let mut m = vec![
            json!({"role": "user", "content": "Which port does each config use?"}),
            json!({"role": "assistant", "content": "", "tool_calls": [call("call_a", "defaults.toml"), call("call_b", "production.toml")]}),
        ];
        m.extend_from_slice(results);
        json!({"messages": m})
    };
    for results in [
        vec![tool("call_b", PRODUCTION), tool("call_x", DEFAULTS)],
        vec![tool("call_b", PRODUCTION), tool("call_b", DEFAULTS)],
        vec![tool("call_b", PRODUCTION)],
    ] {
        let text = prompt(&app, &tok, conversation(&results)).await;
        let at = |r: &Value| text.find(r["content"].as_str().unwrap()).unwrap_or_else(|| panic!("{r} not in {text}"));
        if let [first, second] = &results[..] {
            assert!(at(first) < at(second), "reordered an ambiguous run: {text}");
        } else {
            at(&results[0]);
        }
    }
    let nameless = [json!({"role": "tool", "content": PRODUCTION}), tool("call_a", DEFAULTS)];
    refused(&app, "/tokenize", conversation(&nameless), "a tool message needs a name or a tool_call_id").await;
}

/// Muse's form of tests/tool_order.rs's reversed test: results that a client appended as they finished reach the prompt
/// in call order.
#[tokio::test]
async fn muse_reversed_parallel_results_render_in_call_order() {
    let Some((app, tok)) = server() else { return eprintln!("no checkpoint; skipped") };
    const DEFAULTS: &str = "[server]\nport = 8080\n";
    const PRODUCTION: &str = "[server]\nport = 443\n";
    let call = |id: &str, path: &str| {
        json!({"id": id, "type": "function", "function": {"name": "read_file", "arguments": format!("{{\"path\": \"{path}\"}}")}})
    };
    let tool = |id: &str, content: &str| json!({"role": "tool", "tool_call_id": id, "content": content});
    let conversation = |first: Value, second: Value| {
        json!({"messages": [{"role": "user", "content": "Which port does each config use?"},
            {"role": "assistant", "content": "", "tool_calls": [call("call_a", "defaults.toml"), call("call_b", "production.toml")]},
            first, second]})
    };
    let in_order = prompt(&app, &tok, conversation(tool("call_a", DEFAULTS), tool("call_b", PRODUCTION))).await;
    let reversed = prompt(&app, &tok, conversation(tool("call_b", PRODUCTION), tool("call_a", DEFAULTS))).await;
    let at = |needle: &str| in_order.find(needle).unwrap_or_else(|| panic!("{needle:?} not in {in_order}"));
    assert!(at(DEFAULTS) < at(PRODUCTION), "{in_order}");
    assert_eq!(reversed, in_order, "reversed results must render exactly as in-order results");
}

#[test]
fn a_chat_template_is_refused_at_startup() {
    let Some(d) = ckpt() else { return eprintln!("no checkpoint; skipped") };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    let engine = dgx_server::mock_engine(&tok, MockMode::Echo { eos_after_echo: true }, Duration::from_millis(0)).unwrap();
    let files = ModelFiles { chat_template: Some(d.join("chat_template.jinja")), ..ModelFiles::default() };
    let Err(e) = dgx_server::app_state_with_files(&d, files, engine, "muse-glimmer", 262_144, VisionConfig::default()) else {
        panic!("a server started with a chat template");
    };
    assert!(e.to_string().contains("--chat-template"), "{e}");
}
