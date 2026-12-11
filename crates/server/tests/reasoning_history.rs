//! Earlier assistant turns keep their reasoning when a client sends back the
//! `reasoning` field dgxer's chat-completions responses carry.
//!
//! The checkpoint's chat template reads only `reasoning_content`. With
//! `preserve_thinking` true it renders every earlier assistant turn as
//! `<think>` + reasoning_content + `</think>`. Before the fix, clients that echo
//! `reasoning` back got an empty think block for every earlier turn. These
//! tests need the checkpoint's chat template and skip without it.

use std::path::PathBuf;

use dgx_server::template::{ChatTemplate, messages_for_template};
use serde_json::{Map, Value, json};

fn template() -> Option<ChatTemplate> {
    let d: PathBuf = dgx_model::default_checkpoint_dir()?;
    let p = d.join("chat_template.jinja");
    p.exists().then(|| ChatTemplate::from_file(&p).unwrap())
}

fn render(t: &ChatTemplate, assistant: Value) -> String {
    let messages = json!([
        {"role": "user", "content": "Find the port."},
        assistant,
        {"role": "tool", "tool_call_id": "call_a", "content": "port = 8080"},
    ]);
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

#[test]
fn resent_reasoning_field_renders_in_the_think_block() {
    let Some(t) = template() else { return eprintln!("no checkpoint; skipped") };
    let via_reasoning = render(&t, turn(json!({"reasoning": PLAN})));
    let via_content = render(&t, turn(json!({"reasoning_content": PLAN})));
    assert!(via_reasoning.contains(&format!("<think>\n{PLAN}\n</think>")), "{via_reasoning}");
    assert_eq!(via_reasoning, via_content, "reasoning and reasoning_content must render alike");
}

#[test]
fn no_reasoning_renders_an_empty_think_block() {
    let Some(t) = template() else { return eprintln!("no checkpoint; skipped") };
    let r = render(&t, turn(json!({})));
    assert!(r.contains("<think>\n\n</think>"), "{r}");
    assert!(!r.contains(PLAN));
}
