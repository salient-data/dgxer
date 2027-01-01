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

/// `src` with transformers' `{% generation %}` / `{% endgeneration %}` block tags (Qwen4's chat template; they mark
/// the assistant tokens for training masks and render their body unchanged) turned into `{% if true %}` /
/// `{% endif %}`, keeping each tag's `-` whitespace markers. minijinja has no such tag and refuses the template
/// otherwise. A template without them (Qwen3.8's) comes back unchanged.
pub fn without_generation_tags(src: &str) -> String {
    static OPEN: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"\{%(-?)\s*generation\s*(-?)%\}").unwrap());
    static CLOSE: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"\{%(-?)\s*endgeneration\s*(-?)%\}").unwrap());
    let s = OPEN.replace_all(src, "{%${1} if true ${2}%}");
    CLOSE.replace_all(&s, "{%${1} endif ${2}%}").into_owned()
}

impl ChatTemplate {
    pub fn from_file(path: &Path) -> anyhow::Result<Self> {
        let src = std::fs::read_to_string(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        Self::from_source(src)
    }

    pub fn from_source(src: String) -> anyhow::Result<Self> {
        let src = without_generation_tags(&src);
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
                                // The template takes no field and "" as no parameters, and fails on null.
                                Some(Json::Null) => Some(Json::Object(Map::new())),
                                None => None,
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

/// Qwen4 message preprocessing. Qwen's compat chat template reads tool-call `arguments` only as an
/// object, while Qwen's encoder also takes a JSON string or an array of objects (`_normalize_arguments`). This
/// rewrites those forms to the object the encoder would read and changes nothing else:
/// - a string that parses to an object becomes it; one that parses to an array is merged as below;
/// - an array of objects with no key repeated becomes one object, keys in order.
///
/// Everything else stays as sent: an empty or blank string (no parameters), and every form the template then
/// refuses (invalid JSON, a JSON scalar, a non-object item, a repeated key; the encoder renders repeated keys,
/// which an object cannot hold).
pub fn messages_for_template_qwen4(messages: &[Json]) -> Json {
    let mut out = messages.to_vec();
    for m in &mut out {
        if m.get("role").and_then(Json::as_str) != Some("assistant") {
            continue;
        }
        let Some(Json::Array(calls)) = m.get_mut("tool_calls") else { continue };
        for c in calls {
            let wrapped = c.get("function").is_some_and(Json::is_object);
            let holder = if wrapped { c.get_mut("function").unwrap() } else { c };
            if let Some(a) = holder.as_object_mut().and_then(|o| o.get_mut("arguments"))
                && let Some(n) = qwen4_arguments(a)
            {
                *a = n;
            }
        }
    }
    Json::Array(out)
}

/// The object [`messages_for_template_qwen4`] puts in place of `a`, or `None` to leave it as sent.
fn qwen4_arguments(a: &Json) -> Option<Json> {
    let merge = |items: &[Json]| {
        let mut o = Map::new();
        for it in items {
            for (k, v) in it.as_object()? {
                if o.insert(k.clone(), v.clone()).is_some() {
                    return None;
                }
            }
        }
        Some(Json::Object(o))
    };
    match a {
        Json::String(s) if !s.trim().is_empty() => match serde_json::from_str::<Json>(s.trim()) {
            Ok(Json::Object(o)) => Some(Json::Object(o)),
            Ok(Json::Array(items)) => merge(&items),
            _ => None,
        },
        Json::Array(items) => merge(items),
        _ => None,
    }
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

    /// The arguments of the first tool call after [`messages_for_template_qwen4`], for a call holding `args`.
    fn q4(args: Json) -> Json {
        let msgs = [json!({"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": args}}]})];
        messages_for_template_qwen4(&msgs)[0]["tool_calls"][0]["function"]["arguments"].clone()
    }

    /// The passage of Qwen3.8's template that writes a call: null, "", blanks and no field are a call without parameters,
    /// and a value that is no text is written as JSON.
    #[test]
    fn a_call_without_arguments_renders_in_each_form() {
        let t = ChatTemplate::from_source(
            "{% for m in messages %}{% for c in m.tool_calls %}{% set c = c.function %}<{{ c.name }}>\
             {% if c.arguments is defined and c.arguments != '' %}{% for k, v in c.arguments|items %}\
             {% set v = v | string if v is string else v | tojson | safe %}{{ k }}={{ v }};{% endfor %}{% endif %}{% endfor %}{% endfor %}".into(),
        )
        .unwrap();
        let render = |f: Json| {
            let m = messages_for_template(&[json!({"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": f}]})]);
            t.render(&m, None, &Map::new()).map_err(|e| e.0)
        };
        for f in [json!({"name": "f", "arguments": null}), json!({"name": "f", "arguments": ""}), json!({"name": "f", "arguments": "  "}), json!({"name": "f", "arguments": {}}), json!({"name": "f"})] {
            assert_eq!(render(f.clone()).as_deref(), Ok("<f>"), "{f}");
        }
        let all = "{\"a\": false, \"b\": null, \"c\": 1e-05, \"d\": 1e16, \"e\": 1.0, \"f\": \"False\", \"g\": [true]}";
        assert_eq!(render(json!({"name": "f", "arguments": all})).as_deref(), Ok("<f>a=false;b=null;c=1e-05;d=1e+16;e=1.0;f=False;g=[true];"));
    }

    #[test]
    fn qwen4_arguments_object_string_becomes_the_object() {
        assert_eq!(q4(json!("{\"b\": 1, \"a\": [2]}")), json!({"b": 1, "a": [2]}));
        assert_eq!(serde_json::to_string(&q4(json!(" {\"b\": 1, \"a\": 2} "))).unwrap(), "{\"b\":1,\"a\":2}", "key order kept");
    }

    #[test]
    fn qwen4_arguments_arrays_merge_in_order() {
        let got = q4(json!([{"path": "x"}, {"content": "y", "mode": 1}]));
        assert_eq!(serde_json::to_string(&got).unwrap(), "{\"path\":\"x\",\"content\":\"y\",\"mode\":1}");
        assert_eq!(q4(json!("[{\"p\": 1}, {\"q\": 2}]")), json!({"p": 1, "q": 2}), "a string holding an array");
        assert_eq!(q4(json!([])), json!({}), "an empty array: no parameters");
    }

    #[test]
    fn qwen4_arguments_object_and_blank_strings_stay() {
        assert_eq!(q4(json!({"a": 1})), json!({"a": 1}));
        assert_eq!(q4(json!("")), json!(""));
        assert_eq!(q4(json!("  \n")), json!("  \n"));
        assert_eq!(q4(Json::Null), Json::Null);
    }

    /// Every form the encoder refuses or reads differently is left as sent, for the template to refuse.
    #[test]
    fn qwen4_arguments_refusal_branches_stay_as_sent() {
        for bad in [
            json!("{not json"),                // invalid JSON
            json!("5"),                        // a JSON scalar
            json!("null"),
            json!("\"text\""),
            json!(7),                          // not a string, object or array
            json!(true),
            json!([{"a": 1}, 2]),              // a non-object item
            json!(["a"]),
            json!([{"a": 1}, {"a": 2}]),       // a repeated key (the encoder renders both: intended difference)
            json!("[{\"a\": 1}, {\"a\": 2}]"),
        ] {
            assert_eq!(q4(bad.clone()), bad, "{bad}");
        }
    }

    #[test]
    fn qwen4_preprocessing_changes_only_assistant_arguments() {
        let msgs = [
            json!({"role": "user", "content": "hi", "tool_calls": [{"function": {"name": "f", "arguments": "{\"a\": 1}"}}]}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"name": "g", "arguments": "{\"b\": 2}"}]}),
            json!({"role": "assistant", "content": "", "tool_calls": []}),
            json!({"role": "tool", "tool_call_id": "z", "content": "r2"}),
            json!({"role": "tool", "tool_call_id": "y", "content": "r1"}),
        ];
        let got = messages_for_template_qwen4(&msgs);
        assert_eq!(got[0], msgs[0], "a user message is untouched");
        assert_eq!(got[1]["tool_calls"][0]["arguments"], json!({"b": 2}), "an unwrapped call is normalised too");
        assert_eq!(got[2], msgs[2], "an empty tool_calls list stays");
        assert_eq!(got[3], msgs[3], "tool results are not reordered");
        assert_eq!(got[4], msgs[4]);
    }

    #[test]
    fn chat_format_is_qwen4_only_for_qwen4_moe() {
        use crate::api::ChatFormat;
        assert_eq!(ChatFormat::from_model_type(Some("qwen4_moe")), ChatFormat::Qwen4);
        assert_eq!(ChatFormat::from_model_type(Some("qwen4_exp")), ChatFormat::Qwen38, "Qwen3.8's own model_type");
        assert_eq!(ChatFormat::from_model_type(Some("qwen4_moe_text")), ChatFormat::Qwen38);
        assert_eq!(ChatFormat::from_model_type(None), ChatFormat::Qwen38);
    }

    #[test]
    fn generation_tags_become_if_blocks() {
        let src = "a{%- generation -%} b {%- endgeneration -%}c{% generation %}d{% endgeneration %}";
        assert_eq!(without_generation_tags(src), "a{%- if true -%} b {%- endif -%}c{% if true %}d{% endif %}");
        let plain = "{%- if add_generation_prompt -%}x{%- endif -%}";
        assert_eq!(without_generation_tags(plain), plain, "add_generation_prompt is not a tag");
        let t = ChatTemplate::from_source("{%- generation -%} x {%- endgeneration -%}".into()).unwrap();
        assert_eq!(t.render(&json!([]), None, &Map::new()).unwrap(), "x");
    }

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
