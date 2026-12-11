//! The checkpoint's `chat_template.jinja`, rendered with minijinja in the
//! environment Hugging Face transformers uses (`trim_blocks`,
//! `lstrip_blocks`, loop controls, `raise_exception`, a Python-compatible
//! `tojson`, and Python string methods through minijinja-contrib's pycompat).

use std::path::Path;

use minijinja::{Environment, Error, ErrorKind, Value};
use serde_json::{Map, Value as Json};

use crate::pyjson;

pub struct ChatTemplate {
    env: Environment<'static>,
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct TemplateError(pub String);

fn raise_exception(msg: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, msg))
}

/// transformers' `tojson`: `json.dumps(x, ensure_ascii=False, indent=indent)`,
/// not HTML-escaped (minijinja's built-in escapes `<`, `>`, `&`, `'`).
fn tojson(v: Value) -> Result<Value, Error> {
    let j = serde_json::to_value(&v).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    Ok(Value::from_safe_string(pyjson::dumps(&j)))
}

impl ChatTemplate {
    pub fn from_file(path: &Path) -> anyhow::Result<Self> {
        let src = std::fs::read_to_string(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        Self::from_source(src)
    }

    pub fn from_source(src: String) -> anyhow::Result<Self> {
        let mut env = Environment::new();
        env.set_syntax(minijinja::syntax::SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build()?);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", raise_exception);
        env.add_filter("tojson", tojson);
        env.add_template_owned("chat", src)?;
        Ok(Self { env })
    }

    /// Renders `messages` (already in template form: tool-call arguments as
    /// objects) with `tools` and the effective template kwargs, which must
    /// include `add_generation_prompt`.
    pub fn render(&self, messages: &Json, tools: Option<&Json>, kwargs: &Map<String, Json>) -> Result<String, TemplateError> {
        let mut ctx = kwargs.clone();
        ctx.insert("messages".into(), messages.clone());
        if let Some(t) = tools {
            ctx.insert("tools".into(), t.clone());
        }
        let tmpl = self.env.get_template("chat").map_err(|e| TemplateError(e.to_string()))?;
        tmpl.render(Value::from(minijinja::value::Serde(&ctx))).map_err(|e| {
            // Surface the template's own message as the text of the HTTP 400.
            let mut msg = e.detail().map(str::to_string).unwrap_or_else(|| e.to_string());
            if e.kind() != ErrorKind::InvalidOperation {
                msg = e.to_string();
            }
            TemplateError(msg)
        })
    }
}

/// Message post-processing before rendering: assistant tool-call
/// arguments given as JSON strings become objects (invalid or non-object
/// JSON becomes `{}`), and an empty `tool_calls` list is dropped.
///
/// An assistant message's `reasoning` (the field the chat-completions API
/// returns) becomes its `reasoning_content` (the only field the template
/// reads) when `reasoning_content` is absent or not a string. Without this, a
/// client that sends back dgxer's own responses has every earlier turn
/// rendered with an empty think block. A string `reasoning_content` wins.
pub fn messages_for_template(messages: &[Json]) -> Json {
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let mut m = m.clone();
        if let Json::Object(obj) = &mut m
            && obj.get("role").and_then(Json::as_str) == Some("assistant") {
                if !matches!(obj.get("reasoning_content"), Some(Json::String(_)))
                    && let Some(Json::String(r)) = obj.get("reasoning")
                {
                    let r = r.clone();
                    obj.insert("reasoning_content".into(), Json::String(r));
                }
                let empty = matches!(obj.get("tool_calls"), Some(Json::Array(a)) if a.is_empty());
                if empty {
                    obj.remove("tool_calls");
                } else if let Some(Json::Array(calls)) = obj.get_mut("tool_calls") {
                    for c in calls {
                        if let Some(Json::Object(f)) = c.get_mut("function") {
                            let parsed = match f.get("arguments") {
                                Some(Json::String(s)) if !s.is_empty() => {
                                    match serde_json::from_str::<Json>(s) {
                                        Ok(Json::Object(o)) => Some(Json::Object(o)),
                                        _ => Some(Json::Object(Map::new())),
                                    }
                                }
                                Some(Json::Object(o)) => Some(Json::Object(o.clone())),
                                Some(Json::Null) | None => None,
                                Some(Json::String(_)) => None,
                                Some(_) => Some(Json::Object(Map::new())),
                            };
                            if let Some(p) = parsed {
                                f.insert("arguments".into(), p);
                            }
                        }
                    }
                }
            }
        out.push(m);
    }
    order_parallel_results(&mut out);
    Json::Array(out)
}

/// The template renders tool results as anonymous `<tool_response>` blocks
/// in message order, so results a client appended in finish order would be
/// read against the wrong calls. When an
/// assistant message with two or more calls is followed by exactly as many
/// `tool` messages, every call id is unique and non-empty, and each result's
/// `tool_call_id` names a different one of those calls, the results are put
/// in call order. Any other shape is left as sent.
fn order_parallel_results(msgs: &mut [Json]) {
    let role = |m: &Json| m.get("role").and_then(Json::as_str).map(str::to_owned);
    let mut i = 0;
    while i < msgs.len() {
        let ids: Vec<String> = match msgs[i].get("tool_calls") {
            Some(Json::Array(calls)) if role(&msgs[i]).as_deref() == Some("assistant") => calls
                .iter()
                .map(|c| c.get("id").and_then(Json::as_str).unwrap_or("").to_owned())
                .collect(),
            _ => Vec::new(),
        };
        let start = i + 1;
        let run = msgs[start..].iter().take_while(|m| role(m).as_deref() == Some("tool")).count();
        i = start + run;
        let n = ids.len();
        let unique = ids.iter().all(|s| !s.is_empty()) && ids.iter().collect::<std::collections::HashSet<_>>().len() == n;
        if n < 2 || run != n || !unique {
            continue;
        }
        let results = &mut msgs[start..start + n];
        let slot: Option<Vec<usize>> = results
            .iter()
            .map(|m| m.get("tool_call_id").and_then(Json::as_str).and_then(|id| ids.iter().position(|c| c == id)))
            .collect();
        let Some(slot) = slot else { continue };
        if slot.iter().collect::<std::collections::HashSet<_>>().len() != n {
            continue;
        }
        let mut ordered = vec![Json::Null; n];
        for (m, s) in results.iter().zip(&slot) {
            ordered[*s] = m.clone();
        }
        results.clone_from_slice(&ordered);
    }
}

/// The tool definitions in the form the template receives them: each tool
/// rebuilt in the OpenAI tool schema, `{"type", "function":
/// {"name", "description", "parameters", ...}}` in that key order.
pub fn tools_for_template(tools: &[Json]) -> Json {
    let mut out = Vec::with_capacity(tools.len());
    for t in tools {
        let mut o = Map::new();
        o.insert("type".into(), t.get("type").cloned().unwrap_or(Json::String("function".into())));
        if let Some(Json::Object(f)) = t.get("function") {
            let mut fo = Map::new();
            fo.insert("name".into(), f.get("name").cloned().unwrap_or(Json::Null));
            fo.insert("description".into(), f.get("description").cloned().unwrap_or(Json::Null));
            fo.insert("parameters".into(), f.get("parameters").cloned().unwrap_or(Json::Null));
            for (k, v) in f {
                if !fo.contains_key(k) {
                    fo.insert(k.clone(), v.clone());
                }
            }
            o.insert("function".into(), Json::Object(fo));
        }
        out.push(Json::Object(o));
    }
    Json::Array(out)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// The assistant message (index 1) after `messages_for_template`.
    fn assistant(fields: Json) -> Json {
        let mut a = json!({"role": "assistant", "content": "done"});
        for (k, v) in fields.as_object().unwrap() {
            a[k] = v.clone();
        }
        messages_for_template(&[json!({"role": "user", "content": "q"}), a])[1].clone()
    }

    #[test]
    fn reasoning_alone_becomes_reasoning_content() {
        let m = assistant(json!({"reasoning": "plan A"}));
        assert_eq!(m["reasoning_content"], json!("plan A"));
        assert_eq!(m["reasoning"], json!("plan A"));
    }

    #[test]
    fn reasoning_content_alone_is_kept() {
        let m = assistant(json!({"reasoning_content": "plan B"}));
        assert_eq!(m["reasoning_content"], json!("plan B"));
        assert!(m.get("reasoning").is_none());
    }

    #[test]
    fn reasoning_content_wins_when_both_are_present() {
        let m = assistant(json!({"reasoning": "plan A", "reasoning_content": "plan B"}));
        assert_eq!(m["reasoning_content"], json!("plan B"));
    }

    #[test]
    fn null_reasoning_content_takes_reasoning() {
        let m = assistant(json!({"reasoning": "plan A", "reasoning_content": null}));
        assert_eq!(m["reasoning_content"], json!("plan A"));
    }

    #[test]
    fn neither_field_adds_nothing() {
        let m = assistant(json!({}));
        assert!(m.get("reasoning_content").is_none());
        let m = assistant(json!({"reasoning": null}));
        assert!(m.get("reasoning_content").is_none());
    }

    #[test]
    fn other_roles_are_not_mapped() {
        let out = messages_for_template(&[json!({"role": "user", "content": "q", "reasoning": "x"})]);
        assert!(out[0].get("reasoning_content").is_none());
    }
}
