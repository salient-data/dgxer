//! Earlier assistant turns keep their reasoning when a client sends back the
//! `reasoning` field dgxer's chat-completions responses carry.
//!
//! The checkpoint's chat template reads only `reasoning_content`. With
//! `preserve_thinking` true it renders every earlier assistant turn as
//! `<think>` + reasoning_content + `</think>`. Before the fix, clients that echo
//! `reasoning` back got an empty think block for every earlier turn. These
//! tests need the checkpoint's chat template and skip without it.

mod common;

use std::path::PathBuf;

use dgx_server::api::{DefaultEffort, qwen4_prompt};
use dgx_server::template::{ChatTemplate, messages_for_template};
use serde_json::{Map, Value, json};

fn template() -> Option<ChatTemplate> {
    let d: PathBuf = dgx_model::default_checkpoint_dir()?;
    let p = d.join("chat_template.jinja");
    p.exists().then(|| ChatTemplate::from_file(&p).unwrap())
}

fn qwen4() -> bool {
    common::qwen4(&dgx_model::default_checkpoint_dir().expect("a template was read"))
}

fn render(t: &ChatTemplate, assistant: Value) -> String {
    let messages = json!([
        {"role": "user", "content": "Find the port."},
        assistant,
        {"role": "tool", "tool_call_id": "call_a", "content": "port = 8080"},
    ]);
    // Qwen4 does not use the checkpoint's template: its prompt is the encoder's segments.
    if qwen4() {
        let body = json!({"messages": messages, "chat_template_kwargs": {"enable_thinking": true, "preserve_thinking": true}});
        let q = qwen4_prompt(&body, None, &Map::new(), DefaultEffort::default()).unwrap_or_else(|r| panic!("{}", r.message));
        return q.segments.iter().map(|s| s.text.as_str()).collect();
    }
    let msgs = messages_for_template(messages.as_array().unwrap());
    let mut kw = Map::new();
    kw.insert("add_generation_prompt".into(), json!(true));
    kw.insert("enable_thinking".into(), json!(true));
    kw.insert("preserve_thinking".into(), json!(true));
    t.render(&msgs, None, &kw).unwrap()
}

fn turn(fields: Value) -> Value {
    let mut a = json!({"role": "assistant", "content": "",
        "tool_calls": [{"id": "call_a", "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"path\": \"a.toml\"}"}}]});
    for (k, v) in fields.as_object().unwrap() {
        a[k] = v.clone();
    }
    a
}

const PLAN: &str = "I should read a.toml first.";

#[cfg(not(dgx_muse))]
#[test]
fn resent_reasoning_field_renders_in_the_think_block() {
    let Some(t) = template() else { return eprintln!("no checkpoint; skipped") };
    let via_reasoning = render(&t, turn(json!({"reasoning": PLAN})));
    let via_content = render(&t, turn(json!({"reasoning_content": PLAN})));
    let block = if qwen4() { format!("<think>{PLAN}</think>") } else { format!("<think>\n{PLAN}\n</think>") };
    assert!(via_reasoning.contains(&block), "{via_reasoning}");
    assert_eq!(via_reasoning, via_content, "reasoning and reasoning_content must render alike");
}

#[cfg(not(dgx_muse))]
#[test]
fn no_reasoning_renders_an_empty_think_block() {
    let Some(t) = template() else { return eprintln!("no checkpoint; skipped") };
    let r = render(&t, turn(json!({})));
    assert!(r.contains(if qwen4() { "<think></think>" } else { "<think>\n\n</think>" }), "{r}");
    assert!(!r.contains(PLAN));
}
