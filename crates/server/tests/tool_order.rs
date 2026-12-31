//! Parallel tool results must reach the model in call order.
//!
//! The checkpoint's chat template renders each tool result as an anonymous
//! `<tool_response>` block, in message order; nothing in the block names its
//! `tool_call_id`. A client that runs two tools concurrently and appends each
//! result as it finishes can therefore hand the model the results in the
//! wrong order, and the model maps them to the wrong calls (for example two
//! `read_file` calls with results reversed: at temperature 0 the model swaps
//! the two files' values). These tests render that conversation with the real
//! template and check that the blocks follow the calls. They need the
//! checkpoint's chat template and skip without it.

use std::path::PathBuf;

use dgx_server::template::{ChatTemplate, messages_for_template};
use serde_json::{Map, Value, json};

fn template() -> Option<ChatTemplate> {
    let d: PathBuf = dgx_model::default_checkpoint_dir()?;
    let p = d.join("chat_template.jinja");
    p.exists().then(|| ChatTemplate::from_file(&p).unwrap())
}

fn render(t: &ChatTemplate, messages: &Value) -> String {
    let msgs = messages_for_template(messages.as_array().unwrap());
    let mut kw = Map::new();
    kw.insert("add_generation_prompt".into(), json!(true));
    kw.insert("enable_thinking".into(), json!(false));
    t.render(&msgs, None, &kw).unwrap()
}

const DEFAULTS: &str = "[server]\nport = 8080\n";
const PRODUCTION: &str = "[server]\nport = 443\n";

fn call(id: &str, path: &str) -> Value {
    json!({"id": id, "type": "function",
           "function": {"name": "read_file", "arguments": format!("{{\"path\": \"{path}\"}}")}})
}

fn tool(id: &str, content: &str) -> Value {
    json!({"role": "tool", "tool_call_id": id, "content": content})
}

/// The two-`read_file` conversation with the given tool messages after the two calls.
fn conversation(results: Vec<Value>) -> Value {
    let mut m = vec![
        json!({"role": "user", "content": "Which port does each config use?"}),
        json!({"role": "assistant", "content": "",
               "tool_calls": [call("call_a", "defaults.toml"), call("call_b", "production.toml")]}),
    ];
    m.extend(results);
    Value::Array(m)
}

fn pos(text: &str, needle: &str) -> usize {
    text.find(needle).unwrap_or_else(|| panic!("{needle:?} not rendered: {text}"))
}

#[test]
fn reversed_parallel_results_render_in_call_order() {
    let Some(t) = template() else { return eprintln!("no checkpoint; skipped") };
    let in_order = render(&t, &conversation(vec![tool("call_a", DEFAULTS), tool("call_b", PRODUCTION)]));
    let reversed = render(&t, &conversation(vec![tool("call_b", PRODUCTION), tool("call_a", DEFAULTS)]));
    assert!(pos(&in_order, DEFAULTS) < pos(&in_order, PRODUCTION), "{in_order}");
    assert_eq!(reversed, in_order, "reversed results must render exactly as in-order results");
}

/// Shapes the rule does not cover render as sent: a missing or unknown id,
/// a duplicate id, or a result count that differs from the call count.
/// Muse's form is in tests/muse_prompt.rs.
#[cfg(not(dgx_muse))]
#[test]
fn ambiguous_result_runs_render_unchanged() {
    let Some(t) = template() else { return eprintln!("no checkpoint; skipped") };
    let cases = [
        vec![tool("call_b", PRODUCTION), tool("call_x", DEFAULTS)],
        vec![tool("call_b", PRODUCTION), tool("call_b", DEFAULTS)],
        vec![tool("call_b", PRODUCTION)],
        vec![json!({"role": "tool", "content": PRODUCTION}), tool("call_a", DEFAULTS)],
    ];
    for results in cases {
        let r = render(&t, &conversation(results.clone()));
        let first = results[0]["content"].as_str().unwrap();
        let last = results.last().unwrap()["content"].as_str().unwrap();
        assert!(pos(&r, first) <= pos(&r, last), "reordered an ambiguous run: {r}");
    }
}
