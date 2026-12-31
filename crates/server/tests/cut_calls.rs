//! Tool calls that end early, on `/v1/chat/completions`, `/v1/responses` and `/v1/messages`, with and without a stream. A call
//! is whole once its close ([`CLOSE`]) was read. The arguments of any other call are open JSON, or the call is not in the reply.
//! The tests need the checkpoint's tokenizer.json and chat template; without them each one says "skipped" and returns.

mod common;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use dgx_server::engine::{Engine, EngineEvent, FinishReason, GenerateRequest, RequestHandle, RequestId};
use dgx_server::mock::MockMode;
use dgx_server::tokenizer::Tokenizer;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

const CONTEXT: usize = 262_144;
/// An answer with a line of text and one call, as the model writes it.
const CALL: &str = if cfg!(dgx_muse) {
    " to=user<|message|>I'll read it.<|eom|><|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">src/main.py</atem:parameter>\n<atem:parameter name=\"max_lines\">20</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
} else {
    "I'll read it.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.py\n</parameter>\n<parameter=max_lines>\n20\n</parameter>\n</function>\n</tool_call>"
};
/// The end of [`CALL`]'s first line that names the call.
const NAME_READ: &str = if cfg!(dgx_muse) { "read_file\">" } else { "read_file>" };
/// What closes a parameter, a call and a block of calls.
const PARAMETER_CLOSE: &str = if cfg!(dgx_muse) { "</atem:parameter>" } else { "</parameter>" };
const CLOSE: &str = if cfg!(dgx_muse) { "</atem:invoke>" } else { "</function>" };
const BLOCK_CLOSE: &str = if cfg!(dgx_muse) { "</atem:function_calls>" } else { "</tool_call>" };
const END_TOKEN: &str = if cfg!(dgx_muse) { "<|eot|>" } else { "<|im_end|>" };

/// Sends the tokens and then the end that were set last, whatever the request's limits are.
struct Ends(Mutex<(Vec<u32>, EngineEvent)>);

impl Ends {
    fn new() -> Arc<Self> {
        Arc::new(Self(Mutex::new((Vec::new(), EngineEvent::Finished(FinishReason::Stop)))))
    }

    fn set(&self, tokens: &[u32], end: EngineEvent) {
        *self.0.lock().unwrap() = (tokens.to_vec(), end);
    }
}

impl Engine for Ends {
    fn submit(self: Arc<Self>, _req: GenerateRequest) -> anyhow::Result<RequestHandle> {
        let (tx, rx) = mpsc::unbounded_channel();
        let (tokens, end) = self.0.lock().unwrap().clone();
        for id in tokens {
            tx.send(EngineEvent::Token { id, logprobs: None })?;
        }
        tx.send(end)?;
        Ok(RequestHandle::new(1, rx, self))
    }

    fn cancel(&self, _id: RequestId) {}

    fn running(&self) -> usize {
        0
    }

    fn describe(&self) -> String {
        "a scripted end".into()
    }
}

fn ckpt() -> Option<(PathBuf, Tokenizer)> {
    let d = dgx_model::default_checkpoint_dir().filter(|d| d.join("tokenizer.json").exists());
    let Some(d) = d else {
        println!("skipped: no checkpoint");
        return None;
    };
    let tok = Tokenizer::from_file(&d.join("tokenizer.json")).unwrap();
    Some((d, tok))
}

fn app(d: &std::path::Path, engine: Arc<dyn Engine>, context: usize) -> axum::Router {
    dgx_server::api::router(common::app_state_thinking_off(d, engine, "m", context).unwrap())
}

/// A server whose engine writes `reply` and then the end token, and stops at the request's own limits.
fn writes(d: &std::path::Path, tok: &Tokenizer, reply: &str, context: usize) -> axum::Router {
    let ids = tok.encode(reply);
    app(d, dgx_server::mock_engine(tok, MockMode::Script(Arc::new(move |_| ids.clone())), Duration::ZERO).unwrap(), context)
}

async fn post(app: &axum::Router, path: &str, body: &Value) -> (StatusCode, String) {
    let req = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    (status, String::from_utf8(resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap())
}

const ROUTES: [&str; 3] = ["/v1/chat/completions", "/v1/responses", "/v1/messages"];

/// A request that offers `read_file`. `stop`: a stop string, which `/v1/responses` does not have.
fn ask(path: &str, stream: bool, stop: Option<&str>) -> Value {
    let schema = json!({"type": "object", "properties": {"path": {"type": "string"}, "max_lines": {"type": "integer"}}, "required": ["path"]});
    let user = json!([{"role": "user", "content": "x"}]);
    let mut b = match path {
        "/v1/chat/completions" => json!({"messages": user, "tools": [{"type": "function", "function": {"name": "read_file", "parameters": schema}}]}),
        "/v1/responses" => json!({"input": "x", "tools": [{"type": "function", "name": "read_file", "parameters": schema}]}),
        _ => json!({"model": "m", "max_tokens": 128_000, "messages": user, "tools": [{"name": "read_file", "input_schema": schema}]}),
    };
    b["stream"] = json!(stream);
    if let Some(s) = stop {
        b[if path == "/v1/messages" { "stop_sequences" } else { "stop" }] = json!([s]);
    }
    b
}

/// What a client reads: each call's arguments as they were sent, the calls' item statuses (`/v1/responses`) and the reason.
#[derive(Debug, Default)]
struct Reply {
    calls: Vec<String>,
    items: Vec<String>,
    reason: String,
}

fn read(path: &str, stream: bool, body: &str) -> Reply {
    let parts: Vec<Value> = match stream {
        true => body.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]").map(|l| serde_json::from_str(l).unwrap()).collect(),
        false => vec![serde_json::from_str(body).unwrap()],
    };
    let mut r = Reply::default();
    let text = |v: &Value| v.as_str().unwrap().to_string();
    match path {
        "/v1/chat/completions" => {
            for c in parts.iter().filter_map(|p| p["choices"].get(0)) {
                let m = if stream { &c["delta"] } else { &c["message"] };
                r.calls.extend(m["tool_calls"].as_array().into_iter().flatten().map(|t| text(&t["function"]["arguments"])));
                r.reason = c["finish_reason"].as_str().map_or(r.reason, String::from);
            }
        }
        "/v1/responses" => {
            let end = parts.last().unwrap();
            let end = if stream { &end["response"] } else { end };
            for i in end["output"].as_array().into_iter().flatten().filter(|i| i["type"] == "function_call") {
                r.calls.push(text(&i["arguments"]));
                r.items.push(text(&i["status"]));
            }
            if stream {
                for kind in ["response.function_call_arguments.delta", "response.function_call_arguments.done"] {
                    let sent: Vec<String> = parts.iter().filter(|p| p["type"] == kind).map(|p| text(p.get("delta").unwrap_or(&p["arguments"]))).collect();
                    assert_eq!(sent, r.calls, "{kind}: every event carries the same arguments");
                }
            }
            r.reason = end["status"].as_str().unwrap_or("").into();
        }
        _ if stream => {
            r.calls = parts.iter().filter_map(|p| p["delta"]["partial_json"].as_str()).map(String::from).collect();
            r.reason = parts.iter().find_map(|p| p["delta"]["stop_reason"].as_str()).unwrap_or("").into();
        }
        _ => {
            let blocks = parts[0]["content"].as_array().expect("content is a list");
            r.calls = blocks.iter().filter(|b| b["type"] == "tool_use").map(|b| b["input"].to_string()).collect();
            r.reason = text(&parts[0]["stop_reason"]);
        }
    }
    r
}

/// Checks one reply. `calls`: for each call that the reply can hold, whether it is whole. `runs`: the reason for the end is
/// the one that asks the client to run calls.
fn check(path: &str, stream: bool, body: &str, calls: &[bool], runs: bool, what: &str) {
    let r = read(path, stream, body);
    let what = format!("{what}, {path}, stream {stream}: {r:?}");
    let leaves_out = path == "/v1/messages" && !stream;
    let want: Vec<bool> = calls.iter().copied().filter(|whole| *whole || !leaves_out).collect();
    let got: Vec<bool> = r.calls.iter().map(|a| serde_json::from_str::<Value>(a).is_ok_and(|v| v.is_object())).collect();
    assert_eq!(got, want, "{what}");
    assert!(r.calls.iter().all(|a| a.starts_with('{')), "{what}");
    if path == "/v1/responses" {
        let status: Vec<&str> = want.iter().map(|w| if *w { "completed" } else { "incomplete" }).collect();
        assert_eq!(r.items, status, "{what}");
    } else {
        assert_eq!(["tool_calls", "tool_use"].contains(&r.reason.as_str()), runs, "{what}");
    }
}

/// The output ends after each token of a call: at a limit, at the end token, and with an engine error. After an error no route
/// sends a call at all.
#[tokio::test]
async fn a_call_is_whole_only_after_its_function_close_whatever_ends_the_output() {
    let Some((d, tok)) = ckpt() else { return };
    let ids = tok.encode(CALL);
    let name_read = tok.encode(&CALL[..CALL.find(NAME_READ).unwrap() + NAME_READ.len()]).len();
    let (mut cut, mut whole_calls) = (0, 0);
    let engine = Ends::new();
    let a = app(&d, engine.clone(), CONTEXT);
    for n in name_read + 1..=ids.len() {
        let whole = tok.decode(&ids[..n]).contains(CLOSE);
        (cut, whole_calls) = (cut + usize::from(!whole), whole_calls + usize::from(whole));
        let mut with_end = ids[..n].to_vec();
        with_end.extend(tok.encode(END_TOKEN));
        for path in ROUTES {
            for stream in [false, true] {
                engine.set(&ids[..n], EngineEvent::Finished(FinishReason::Length));
                let (s, b) = post(&a, path, &ask(path, stream, None)).await;
                assert_eq!(s, StatusCode::OK, "{b}");
                check(path, stream, &b, &[whole], false, &format!("limit after {n} tokens"));

                engine.set(&with_end, EngineEvent::Finished(FinishReason::Stop));
                let (s, b) = post(&a, path, &ask(path, stream, None)).await;
                assert_eq!(s, StatusCode::OK, "{b}");
                check(path, stream, &b, &[whole], whole, &format!("end token after {n} tokens"));

                engine.set(&ids[..n], EngineEvent::Error("the engine failed".into()));
                let (s, b) = post(&a, path, &ask(path, stream, None)).await;
                assert_eq!(s, if stream { StatusCode::OK } else { StatusCode::INTERNAL_SERVER_ERROR }, "{b}");
                let call = ["\"tool_calls\"", "function_call", "\"tool_use\"", "src/main.py"].iter().any(|c| b.contains(c));
                assert!(b.contains("the engine failed") && !call, "error after {n} tokens, {path}, stream {stream}: {b}");
            }
        }
    }
    assert!(cut > 10 && whole_calls >= 2, "ends inside the call: {cut}, after its close: {whole_calls}");
}

/// The same at a stop string and where the context is full.
#[tokio::test]
async fn a_stop_string_or_a_full_context_inside_a_call_leaves_it_open() {
    let Some((d, tok)) = ckpt() else { return };
    let text = format!("{CALL}\nDONE");
    let free = writes(&d, &tok, &text, CONTEXT);
    for (stop, whole) in [("main.py", false), ("20", false), (CLOSE, false), (BLOCK_CLOSE, true), ("DONE", true)] {
        for path in ["/v1/chat/completions", "/v1/messages"] {
            for stream in [false, true] {
                let (s, b) = post(&free, path, &ask(path, stream, Some(stop))).await;
                assert_eq!(s, StatusCode::OK, "{b}");
                check(path, stream, &b, &[whole], whole, &format!("stop string {stop:?}"));
            }
        }
    }
    let to = |part: &str| tok.encode(&CALL[..CALL.find(part).unwrap() + part.len()]).len();
    for path in ROUTES {
        let (_, b) = post(&free, path, &ask(path, false, None)).await;
        let u = serde_json::from_str::<Value>(&b).unwrap()["usage"].clone();
        let prompt = u.get("prompt_tokens").unwrap_or(&u["input_tokens"]).as_u64().unwrap() as usize;
        for (room, whole) in [(to("src/main"), false), (to(&format!("{PARAMETER_CLOSE}\n")), false), (to(&format!("{CLOSE}\n")), true)] {
            let full = writes(&d, &tok, &text, prompt + room);
            for stream in [false, true] {
                let (s, b) = post(&full, path, &ask(path, stream, None)).await;
                assert_eq!(s, StatusCode::OK, "{b}");
                check(path, stream, &b, &[whole], false, &format!("room for {room} tokens"));
                if path == "/v1/messages" {
                    assert_eq!(read(path, stream, &b).reason, "model_context_window_exceeded", "room for {room} tokens: {b}");
                }
            }
        }
    }
}

/// Only a full context gives the context's reason: an engine can end an answer before that, when its page pool is full.
#[tokio::test]
async fn an_early_end_with_room_left_is_not_a_full_context() {
    let Some((d, tok)) = ckpt() else { return };
    let engine = Ends::new();
    engine.set(&tok.encode("Monday Tuesday"), EngineEvent::Finished(FinishReason::Length));
    let ends = app(&d, engine, 60_000);
    for stream in [false, true] {
        let (_, b) = post(&ends, "/v1/messages", &ask("/v1/messages", stream, None)).await;
        assert_eq!(read("/v1/messages", stream, &b).reason, "max_tokens", "{b}");
    }
}

/// Two calls. The second one is cut, or the first one has no close: only that one is open, and the whole one is to be run.
#[tokio::test]
async fn a_cut_call_does_not_change_the_whole_one_beside_it() {
    let Some((d, tok)) = ckpt() else { return };
    // `head` opens the message that holds the calls.
    let (head, open, whole, unclosed_first) = if cfg!(dgx_muse) {
        let open = "<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">a.txt</atem:parameter>\n";
        let second = "<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">b.txt</atem:parameter>\n</atem:invoke>";
        (" to=read_file<|message|>", open, format!("{open}</atem:invoke>\n"), format!("{open}{second}"))
    } else {
        let open = "<tool_call>\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n";
        let second = "<function=read_file>\n<parameter=path>\nb.txt\n</parameter>\n</function>\n</tool_call>";
        ("", open, format!("{open}</function>\n</tool_call>\n"), format!("{open}{second}"))
    };
    for (reply, calls) in [(format!("{head}{whole}{open}"), [true, false]), (format!("{head}{unclosed_first}"), [false, true]), (format!("{head}{whole}{whole}"), [true, true])] {
        let at_end = writes(&d, &tok, &reply, CONTEXT);
        let engine = Ends::new();
        engine.set(&tok.encode(&reply), EngineEvent::Finished(FinishReason::Length));
        let at_limit = app(&d, engine, CONTEXT);
        for path in ROUTES {
            for stream in [false, true] {
                let (_, b) = post(&at_end, path, &ask(path, stream, None)).await;
                check(path, stream, &b, &calls, true, &format!("end token, {reply:?}"));
                let (_, b) = post(&at_limit, path, &ask(path, stream, None)).await;
                check(path, stream, &b, &calls, false, &format!("limit, {reply:?}"));
            }
        }
    }
}

/// A client can send an unfinished call back as it got it, with its own error as the result.
/// The session goes on, and the prompt holds the text as unfinished, not as a call with that path.
#[tokio::test]
async fn a_cut_call_in_the_history_reaches_the_model_as_unfinished() {
    let Some((d, tok)) = ckpt() else { return };
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (ids, keep) = (tok.encode("ok"), seen.clone());
    let script = move |p: &[u32]| {
        *keep.lock().unwrap() = p.to_vec();
        ids.clone()
    };
    let a = app(&d, dgx_server::mock_engine(&tok, MockMode::Script(Arc::new(script)), Duration::ZERO).unwrap(), CONTEXT);
    let cuts = ["{", r#"{"path""#, r#"{"path": "src/ma"#, r#"{"path": "src/main.py""#, r#"{"path": "a.txt", "max_lines": 2"#, r#"{"path": {"a": 1}"#];
    for sent in cuts.into_iter().chain([r#"{"path": "whole.txt"}"#]) {
        let whole = sent.contains("whole");
        for result in [true, false] {
            for (path, body) in history(sent, result) {
                let (s, b) = post(&a, path, &body).await;
                assert_eq!(s, StatusCode::OK, "{path}, {sent:?}, result {result}: {b}");
                let prompt = tok.decode(&seen.lock().unwrap());
                assert_eq!(prompt.matches("unfinished_arguments").count(), usize::from(!whole), "{path}, {sent:?}: {prompt}");
                // How the model's prompt format names the parameter `path` of a call.
                let named = if cfg!(dgx_muse) { "<atem:parameter name=\"path\">" } else { "<parameter=path>" };
                assert_eq!(prompt.contains(named), whole, "{path}, {sent:?}: {prompt}");
                assert!(whole || prompt.contains(sent), "{path}, {sent:?}: {prompt}");
                assert_eq!(prompt.contains("not run"), result, "{path}, {sent:?}: {prompt}");
            }
        }
    }
}

/// `/v1/chat/completions` and `/v1/responses` requests whose history has one call with `sent` as its arguments.
fn history(sent: &str, result: bool) -> [(&'static str, Value); 2] {
    let mut chat = ask("/v1/chat/completions", false, None);
    let mut m = vec![json!({"role": "user", "content": "x"}),
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": sent}}]})];
    let mut responses = ask("/v1/responses", false, None);
    let mut i = vec![json!({"role": "user", "content": "x"}), json!({"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": sent, "status": "incomplete"})];
    if result {
        m.push(json!({"role": "tool", "tool_call_id": "c1", "content": "not run"}));
        i.push(json!({"type": "function_call_output", "call_id": "c1", "output": "not run"}));
    }
    m.push(json!({"role": "user", "content": "go on"}));
    i.push(json!({"role": "user", "content": "go on"}));
    chat["messages"] = json!(m);
    responses["input"] = json!(i);
    [("/v1/chat/completions", chat), ("/v1/responses", responses)]
}

/// Arguments that are broken in another way than by an early end get a 400 that names the place, and so does a string where
/// `/v1/messages` wants an object.
#[tokio::test]
async fn other_broken_arguments_in_the_history_are_refused_by_name() {
    let Some((d, tok)) = ckpt() else { return };
    let a = writes(&d, &tok, "ok", CONTEXT);
    for broken in [r#"{"path" "a"}"#, r#"{"path": "a"}}"#, r#"{path: "a""#, "[1, 2", r#""a.txt"#, "a.txt"] {
        for (path, body) in history(broken, true) {
            let (s, b) = post(&a, path, &body).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{path}, {broken:?}: {b}");
            assert!(b.contains("arguments") && b.contains("tool_calls"), "{path}, {broken:?}: {b}");
        }
    }
    let messages = json!({"model": "m", "max_tokens": 9, "messages": [{"role": "user", "content": "x"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "read_file", "input": "{"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "not run"}]}]});
    let (s, b) = post(&a, "/v1/messages", &messages).await;
    assert!(s == StatusCode::BAD_REQUEST && b.contains("messages.1.content.0.input"), "{b}");
}
