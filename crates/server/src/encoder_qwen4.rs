//! Qwen4 chat encoder: a request's messages, tools and thinking settings become an
//! ordered list of segments, each tokenized on its own under its own flag ([`Segment::special`]): protocol literals
//! with added tokens recognised, every other text (user text included) with control-token names as plain text.
//!
//! Written only from dgxer's own encoder specification,
//! whose sources are the reference encoder's recorded outputs, the two corpora and Qwen's README-tokenizer.md.
//! Section numbers below (§n) and record ids (`basic-000`, `ext_bad-005`) refer to that spec. D1-D3 are dgxer's
//! deliberate deviations and R1-R6 the residual choices (spec §10).
//!
//! Values are [`Py`] (Python's `json` model): integers of any size, insertion-ordered objects.

use crate::pyjson::{Py, is_py_space, loads, py_strip};

/// One encoder output unit (§1). Never empty, never merged or split after it is produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    /// `allow_special`: a protocol literal (§2), tokenized with added tokens recognised.
    pub special: bool,
}

/// Why a request is refused; the server answers HTTP 400 with [`Refusal::message`] and [`Refusal::param`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefusalClass {
    /// `enable_thinking` and `reasoning_effort` disagree (§3; the 8 `thinking-*` refusals).
    ThinkingConflict,
    /// `reasoning_effort` outside off/low/high/xhigh at the encoder (§3), or, at the server, a name outside
    /// [`crate::api::QWEN4_EFFORT_MAP`] or not a string.
    UnknownEffort,
    /// A message role other than system, developer, user, assistant, tool (`ext_unknown-000`).
    UnknownRole,
    /// String tool arguments that are not JSON (`ext_bad-000`).
    ArgumentsInvalidJson,
    /// Tool arguments that are a JSON scalar (`ext_bad-001`, `-002`; R6).
    ArgumentsScalar,
    /// An array of tool arguments with a non-object item (`ext_bad-003`).
    ArgumentsItemNotObject,
    /// D2: an integer outside the 64-bit range in tool arguments (`ext_args-002`, `-007`).
    IntOutOfRange,
    /// D1: an image or video content part (`ext_unknown-001`, `-002`).
    MediaPart,
    /// R1: NaN or an infinity in tool arguments or tool schemas.
    NonFinite,
    /// R5: a tool wrapper form the references never show.
    ToolForm,
    /// A value of the wrong shape (a message that is not an object, content that is a number, ...).
    Malformed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub class: RefusalClass,
    pub message: String,
    /// The request field the message is about (`messages`, `tools`, `reasoning_effort`, ...).
    pub param: &'static str,
}

fn refuse(class: RefusalClass, param: &'static str, message: impl Into<String>) -> Refusal {
    Refusal { class, message: message.into(), param }
}

/// A client-supplied value in a message: at most 32 characters, as a Rust debug string.
pub fn shown(s: &str) -> String {
    let mut t: String = s.chars().take(32).collect();
    if t.len() < s.len() {
        t.push('…');
    }
    format!("{t:?}")
}

/// The four efforts the encoder accepts (§3).
pub const EFFORTS: [&str; 4] = ["off", "low", "high", "xhigh"];

/// The request settings (§3). `None` is "absent"; the caller maps JSON null to `None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Settings<'a> {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    pub preserve_thinking: Option<bool>,
    pub add_generation_prompt: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Encoded {
    pub segments: Vec<Segment>,
    /// The effective effort (§3), one of [`EFFORTS`].
    pub effort: &'static str,
}

/// §3: the effective effort, or the thinking-conflict / unknown-effort refusal.
pub fn effective_effort(s: &Settings) -> Result<&'static str, Refusal> {
    let re = match s.reasoning_effort {
        None => None,
        Some(e) => Some(*EFFORTS.iter().find(|x| **x == e).ok_or_else(|| {
            refuse(
                RefusalClass::UnknownEffort,
                "reasoning_effort",
                format!("unsupported reasoning_effort value {}, expected one of off, low, high, xhigh", shown(e)),
            )
        })?),
    };
    match (s.enable_thinking, re) {
        (Some(true), Some("off")) | (Some(false), Some("low" | "high" | "xhigh")) => Err(refuse(
            RefusalClass::ThinkingConflict,
            "reasoning_effort",
            format!(
                "conflicting thinking settings: enable_thinking={} reasoning_effort={:?}. Pick one: thinking off (enable_thinking false, or reasoning_effort off or none) or thinking on (enable_thinking true, or another effort), not both",
                s.enable_thinking.unwrap_or_default(),
                re.unwrap_or_default()
            ),
        )),
        (_, Some(e)) => Ok(e),
        (Some(false), None) => Ok("off"),
        _ => Ok("high"),
    }
}

const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_TAIL: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const TOOLS_EXAMPLE: &str = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

#[derive(Default)]
struct Out(Vec<Segment>);

impl Out {
    /// A protocol literal (§2).
    fn s(&mut self, text: &str) {
        self.0.push(Segment { text: text.to_string(), special: true });
    }
    /// A text segment; empty texts are never emitted (§1).
    fn t(&mut self, text: &str) {
        if !text.is_empty() {
            self.0.push(Segment { text: text.to_string(), special: false });
        }
    }
}

fn get<'a>(d: &'a [(String, Py)], key: &str) -> Option<&'a Py> {
    d.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn has(d: &[(String, Py)], key: &str) -> bool {
    d.iter().any(|(k, _)| k == key)
}

fn as_dict<'a>(v: &'a Py, what: impl FnOnce() -> String, param: &'static str) -> Result<&'a [(String, Py)], Refusal> {
    match v {
        Py::Dict(d) => Ok(d),
        _ => Err(refuse(RefusalClass::Malformed, param, format!("{} must be an object", what()))),
    }
}

fn role_of(m: &[(String, Py)]) -> Option<&str> {
    match get(m, "role") {
        Some(Py::Str(r)) => Some(r),
        _ => None,
    }
}

/// Encodes a request (§3-§7). `tools`: `None` or an empty list gives no tools section (§5).
pub fn encode(messages: &[Py], tools: Option<&[Py]>, s: &Settings) -> Result<Encoded, Refusal> {
    let effort = effective_effort(s)?;
    let mut out = Out::default();
    // §3: the first block is always the system block with the effort line; §5: the tools section inside it.
    out.s("<|im_start|>system\n");
    out.t(&format!("Reasoning effort is set to {effort}."));
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        out.s("\n\n");
        out.s(TOOLS_HEAD);
        for (k, t) in tools.iter().enumerate() {
            out.t(&tool_schema(t, k)?);
            out.s("\n");
        }
        out.s(TOOLS_TAIL);
        out.s("<tool_call>\n");
        out.t(TOOLS_EXAMPLE);
        out.s("</tool_call>");
    }
    out.s("<|im_end|>\n");

    let dicts: Vec<&[(String, Py)]> =
        messages.iter().enumerate().map(|(i, m)| as_dict(m, || format!("messages.{i}"), "messages")).collect::<Result<_, _>>()?;
    for (i, m) in dicts.iter().enumerate() {
        match role_of(m) {
            Some("system" | "developer" | "user" | "assistant" | "tool") => {}
            Some(r) => {
                return Err(refuse(
                    RefusalClass::UnknownRole,
                    "messages",
                    format!("messages.{i}: unsupported message role {}, expected system, developer, user, assistant or tool", shown(r)),
                ));
            }
            None => return Err(refuse(RefusalClass::Malformed, "messages", format!("messages.{i}: role must be a string"))),
        }
    }
    // §4: with preserve_thinking false, only assistant messages after the last user message keep their reasoning.
    let preserve = s.preserve_thinking.unwrap_or(true);
    let last_user = dicts.iter().rposition(|m| role_of(m) == Some("user"));
    let mut i = 0;
    while i < dicts.len() {
        let m = dicts[i];
        match role_of(m).unwrap_or_default() {
            "system" | "developer" => {
                out.s("<|im_start|>system\n");
                plain_content(&mut out, get(m, "content"), i)?;
                out.s("<|im_end|>\n");
            }
            "user" => {
                out.s("<|im_start|>user\n");
                plain_content(&mut out, get(m, "content"), i)?;
                out.s("<|im_end|>\n");
            }
            "assistant" => {
                let keep = preserve || last_user.is_none_or(|u| i > u);
                assistant(&mut out, m, keep, i)?;
            }
            _ => {
                // "tool": a run of consecutive tool messages, one block each.
                let mut j = i;
                while j < dicts.len() && role_of(dicts[j]) == Some("tool") {
                    j += 1;
                }
                for k in tool_order(&dicts, i, j) {
                    out.s("<|im_start|>tool\n");
                    plain_content(&mut out, get(dicts[k], "content"), k)?;
                    out.s("\n<|im_end|>\n");
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    // §7.
    if s.add_generation_prompt {
        out.s("<|im_start|>assistant\n");
        out.s("<think>");
        if effort == "off" {
            out.s("</think>");
        }
    }
    Ok(Encoded { segments: out.0, effort })
}

/// The text of one content part (§4): a bare string or `{"type": "text", "text": ...}`. D1: image and video parts
/// are refused; any other part is refused too.
fn part_text(p: &Py, i: usize, j: usize) -> Result<&str, Refusal> {
    let bad = |m: String| refuse(RefusalClass::Malformed, "messages", format!("messages.{i}.content.{j}: {m}"));
    match p {
        Py::Str(s) => Ok(s),
        Py::Dict(d) => match get(d, "type") {
            Some(Py::Str(t)) if t == "text" => match get(d, "text") {
                Some(Py::Str(s)) => Ok(s),
                _ => Err(bad("a text part needs a string text".into())),
            },
            Some(Py::Str(t)) if matches!(t.as_str(), "image" | "image_url" | "input_image" | "video" | "video_url") => Err(refuse(
                RefusalClass::MediaPart,
                "messages",
                format!("messages.{i}.content.{j}: image/video input not supported by this build"),
            )),
            Some(Py::Str(t)) => Err(bad(format!("unsupported content part type {}", shown(t)))),
            _ => Err(bad("content part has no type".into())),
        },
        _ => Err(bad("content part must be a string or an object".into())),
    }
}

/// System, developer, user and tool content (§4): not stripped; a list gives one segment per part.
fn plain_content(out: &mut Out, c: Option<&Py>, i: usize) -> Result<(), Refusal> {
    match c {
        None | Some(Py::Null) => Ok(()),
        Some(Py::Str(s)) => {
            out.t(s);
            Ok(())
        }
        Some(Py::List(parts)) => {
            for (j, p) in parts.iter().enumerate() {
                out.t(part_text(p, i, j)?);
            }
            Ok(())
        }
        Some(_) => Err(refuse(RefusalClass::Malformed, "messages", format!("messages.{i}.content must be a string, a list of parts or null"))),
    }
}

/// The reasoning of an assistant message (§4): `reasoning_content` when the key is present (even null or ""),
/// else `reasoning`; a part list is joined with no separator; stripped; `None` when empty.
fn reasoning(m: &[(String, Py)], i: usize) -> Result<Option<String>, Refusal> {
    let v = if has(m, "reasoning_content") { get(m, "reasoning_content") } else { get(m, "reasoning") };
    let text = match v {
        None | Some(Py::Null) => return Ok(None),
        Some(Py::Str(s)) => s.clone(),
        Some(Py::List(parts)) => parts.iter().enumerate().map(|(j, p)| part_text(p, i, j)).collect::<Result<Vec<_>, _>>()?.concat(),
        Some(_) => {
            return Err(refuse(RefusalClass::Malformed, "messages", format!("messages.{i}: reasoning must be a string, a list of parts or null")));
        }
    };
    let t = py_strip(&text);
    Ok((!t.is_empty()).then(|| t.to_string()))
}

/// Assistant content (§4): stripped at the outer edges of the joined text; a list keeps its part boundaries and
/// drops parts that become empty (`ext_parts-000`; R4).
fn assistant_content(out: &mut Out, c: Option<&Py>, i: usize) -> Result<(), Refusal> {
    let texts: Vec<&str> = match c {
        None | Some(Py::Null) => return Ok(()),
        Some(Py::Str(s)) => vec![s.as_str()],
        Some(Py::List(parts)) => parts.iter().enumerate().map(|(j, p)| part_text(p, i, j)).collect::<Result<_, _>>()?,
        Some(_) => {
            return Err(refuse(RefusalClass::Malformed, "messages", format!("messages.{i}.content must be a string, a list of parts or null")));
        }
    };
    let joined = texts.concat();
    let start = joined.len() - joined.trim_start_matches(is_py_space).len();
    let end = joined.trim_end_matches(is_py_space).len();
    let mut off = 0;
    for t in texts {
        let (a, b) = (off, off + t.len());
        off = b;
        let (lo, hi) = (a.max(start), b.min(end));
        if lo < hi {
            out.t(&joined[lo..hi]);
        }
    }
    Ok(())
}

/// One assistant message (§4 steps 1-6).
fn assistant(out: &mut Out, m: &[(String, Py)], keep: bool, i: usize) -> Result<(), Refusal> {
    out.s("<|im_start|>assistant\n");
    out.s("<think>");
    if keep && let Some(r) = reasoning(m, i)? {
        out.t(&r);
    }
    out.s("</think>");
    assistant_content(out, get(m, "content"), i)?;
    match get(m, "tool_calls") {
        None | Some(Py::Null) => {}
        Some(Py::List(calls)) => {
            for (k, c) in calls.iter().enumerate() {
                let body = call_body(c, i, k)?;
                out.s("<tool_call>\n");
                out.t(&body);
                out.s("</tool_call>");
            }
        }
        Some(_) => return Err(refuse(RefusalClass::Malformed, "messages", format!("messages.{i}.tool_calls must be a list"))),
    }
    out.s("<|im_end|>");
    out.s("\n");
    Ok(())
}

/// §6: `<function=NAME>\n`, one `<parameter=K>\nV\n</parameter>\n` per argument pair, `</function>\n`.
fn call_body(c: &Py, i: usize, k: usize) -> Result<String, Refusal> {
    let at = || format!("messages.{i}.tool_calls.{k}");
    let c = as_dict(c, at, "messages")?;
    let f = match get(c, "function") {
        Some(f) => as_dict(f, || format!("{}.function", at()), "messages")?,
        None => return Err(refuse(RefusalClass::Malformed, "messages", format!("{}: function is required", at()))),
    };
    let Some(Py::Str(name)) = get(f, "name") else {
        return Err(refuse(RefusalClass::Malformed, "messages", format!("{}.function.name must be a string", at())));
    };
    let pairs = arguments(get(f, "arguments"), &at)?;
    let mut body = format!("<function={name}>\n");
    for (key, v) in &pairs {
        check_value(v, &at)?;
        let val = match v {
            Py::Str(s) => s.clone(),
            other => other.dumps(),
        };
        body.push_str(&format!("<parameter={key}>\n{val}\n</parameter>\n"));
    }
    body.push_str("</function>\n");
    Ok(body)
}

/// D2 and R1 on one argument value, nested values included.
fn check_value(v: &Py, at: &dyn Fn() -> String) -> Result<(), Refusal> {
    match v {
        Py::Int(s) if s.parse::<i64>().is_err() && s.parse::<u64>().is_err() => Err(refuse(
            RefusalClass::IntOutOfRange,
            "messages",
            format!("{}: integer out of range in tool arguments", at()),
        )),
        Py::Float(f) if !f.is_finite() => {
            Err(refuse(RefusalClass::NonFinite, "messages", format!("{}: non-finite number in tool arguments", at())))
        }
        Py::List(a) => a.iter().try_for_each(|x| check_value(x, at)),
        Py::Dict(d) => d.iter().try_for_each(|(_, x)| check_value(x, at)),
        _ => Ok(()),
    }
}

/// §6: the ordered (key, value) pairs of a call's arguments, duplicates kept.
fn arguments(a: Option<&Py>, at: &dyn Fn() -> String) -> Result<Vec<(String, Py)>, Refusal> {
    let scalar = || refuse(RefusalClass::ArgumentsScalar, "messages", format!("{}: tool arguments must be an object, an array of objects or a JSON string of one", at()));
    match a {
        None | Some(Py::Null) => Ok(Vec::new()),
        Some(Py::Dict(d)) => Ok(d.clone()),
        Some(Py::List(items)) => merge_items(items, at),
        Some(Py::Str(s)) => {
            if py_strip(s).is_empty() {
                return Ok(Vec::new());
            }
            match loads(s) {
                None => Err(refuse(
                    RefusalClass::ArgumentsInvalidJson,
                    "messages",
                    format!("{}: tool arguments not valid JSON: {}", at(), shown(s)),
                )),
                Some(Py::Dict(d)) => Ok(d),
                Some(Py::List(items)) => merge_items(&items, at),
                Some(Py::Null) => Ok(Vec::new()),
                Some(_) => Err(scalar()),
            }
        }
        Some(_) => Err(scalar()),
    }
}

/// An array of objects: each object's pairs in order, objects in order, repeated keys kept (`ext_bad-005`).
fn merge_items(items: &[Py], at: &dyn Fn() -> String) -> Result<Vec<(String, Py)>, Refusal> {
    let mut pairs = Vec::new();
    for (n, it) in items.iter().enumerate() {
        match it {
            Py::Dict(d) => pairs.extend(d.iter().cloned()),
            _ => {
                return Err(refuse(
                    RefusalClass::ArgumentsItemNotObject,
                    "messages",
                    format!("{}: tool arguments item {n} must be an object", at()),
                ));
            }
        }
    }
    Ok(pairs)
}

/// §5: a tool's schema text.
fn tool_schema(t: &Py, k: usize) -> Result<String, Refusal> {
    let form = |m: &str| refuse(RefusalClass::ToolForm, "tools", format!("tools.{k}: {m}"));
    let Py::Dict(d) = t else {
        return Err(form("each tool must be an object"));
    };
    if !t.is_finite() {
        return Err(refuse(RefusalClass::NonFinite, "tools", format!("tools.{k}: non-finite number in a tool schema")));
    }
    let pos = |key: &str| d.iter().position(|(x, _)| x == key);
    let wrapped = match (pos("type"), pos("function")) {
        (Some(ti), Some(fi)) => {
            if !matches!(get(d, "type"), Some(Py::Str(s)) if s == "function") {
                return Err(form("type must be \"function\""));
            }
            if ti > fi {
                return Err(form("type must come before function"));
            }
            t.clone()
        }
        (None, Some(_)) => {
            if d.len() != 1 {
                return Err(form("a tool with function and no type must have no other keys"));
            }
            Py::Dict(vec![("type".into(), Py::Str("function".into())), d[0].clone()])
        }
        (_, None) => Py::Dict(vec![("type".into(), Py::Str("function".into())), ("function".into(), t.clone())]),
    };
    Ok(wrapped.dumps())
}

/// §4: the render order of the tool run `dicts[i..j]`. When every message has a `tool_call_id` naming a call of the
/// preceding assistant message, a stable sort by call position; otherwise input order.
fn tool_order(dicts: &[&[(String, Py)]], i: usize, j: usize) -> Vec<usize> {
    let input: Vec<usize> = (i..j).collect();
    let ids: Vec<Option<&str>> = match i.checked_sub(1).map(|p| dicts[p]) {
        Some(prev) if role_of(prev) == Some("assistant") => match get(prev, "tool_calls") {
            Some(Py::List(calls)) => calls
                .iter()
                .map(|c| match c {
                    Py::Dict(c) => match get(c, "id") {
                        Some(Py::Str(s)) => Some(s.as_str()),
                        _ => None,
                    },
                    _ => None,
                })
                .collect(),
            _ => return input,
        },
        _ => return input,
    };
    let mut keyed = Vec::with_capacity(j - i);
    for k in i..j {
        let Some(Py::Str(id)) = get(dicts[k], "tool_call_id") else {
            return input;
        };
        let Some(p) = ids.iter().position(|c| *c == Some(id.as_str())) else {
            return input;
        };
        keyed.push((p, k));
    }
    keyed.sort_by_key(|&(p, _)| p); // stable: equal positions keep input order (`ext_order-002`)
    keyed.into_iter().map(|(_, k)| k).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn py(s: &str) -> Py {
        loads(s).expect("test JSON")
    }

    fn msgs(s: &str) -> Vec<Py> {
        match py(s) {
            Py::List(a) => a,
            _ => panic!("not a list"),
        }
    }

    fn st() -> Settings<'static> {
        Settings { add_generation_prompt: true, ..Settings::default() }
    }

    fn texts(e: &Encoded) -> Vec<(&str, bool)> {
        e.segments.iter().map(|s| (s.text.as_str(), s.special)).collect()
    }

    fn body_of(args: &str) -> Result<String, Refusal> {
        let m = msgs(&format!(r#"[{{"role":"assistant","tool_calls":[{{"function":{{"name":"f","arguments":{args}}}}}]}}]"#));
        let e = encode(&m, None, &Settings::default())?;
        Ok(e.segments.iter().find(|s| s.text.starts_with("<function=")).unwrap().text.clone())
    }

    #[test]
    fn basic_and_effort_line() {
        let e = encode(&msgs(r#"[{"role":"user","content":"Hi"}]"#), None, &st()).unwrap();
        assert_eq!(
            texts(&e),
            vec![
                ("<|im_start|>system\n", true),
                ("Reasoning effort is set to high.", false),
                ("<|im_end|>\n", true),
                ("<|im_start|>user\n", true),
                ("Hi", false),
                ("<|im_end|>\n", true),
                ("<|im_start|>assistant\n", true),
                ("<think>", true),
            ]
        );
    }

    #[test]
    fn effort_rules_and_refusals() {
        let e = |et, re| effective_effort(&Settings { enable_thinking: et, reasoning_effort: re, ..st() });
        assert_eq!(e(None, None), Ok("high"));
        assert_eq!(e(Some(false), None), Ok("off"));
        assert_eq!(e(Some(true), None), Ok("high"));
        assert_eq!(e(None, Some("low")), Ok("low"));
        assert_eq!(e(Some(false), Some("off")), Ok("off"));
        for (et, re) in [(true, "off"), (false, "low"), (false, "high"), (false, "xhigh")] {
            let r = e(Some(et), Some(re)).unwrap_err();
            assert_eq!(r.class, RefusalClass::ThinkingConflict);
            assert!(r.message.contains("enable_thinking") && r.message.contains("reasoning_effort"), "{}", r.message);
        }
        assert_eq!(e(None, Some("medium")).unwrap_err().class, RefusalClass::UnknownEffort);
        // §7: effort off closes the think block in the generation prompt.
        let off = encode(&msgs(r#"[{"role":"user","content":"x"}]"#), None, &Settings { enable_thinking: Some(false), ..st() }).unwrap();
        assert_eq!(off.segments.last().unwrap().text, "</think>");
    }

    #[test]
    fn whitespace_table() {
        // Stripped (spec §4 table, R3), U+001C..U+001F included; U+200B and U+FEFF kept.
        for c in [' ', '\t', '\n', '\r', '\u{0b}', '\u{0c}', '\u{1c}', '\u{1d}', '\u{1e}', '\u{1f}', '\u{85}', '\u{a0}', '\u{1680}', '\u{2000}', '\u{200a}', '\u{2028}', '\u{2029}', '\u{202f}', '\u{205f}', '\u{3000}'] {
            assert!(is_py_space(c), "{c:?}");
        }
        for c in ['\u{200b}', '\u{feff}', 'x'] {
            assert!(!is_py_space(c), "{c:?}");
        }
        let m = vec![Py::Dict(vec![("role".into(), Py::Str("assistant".into())), ("content".into(), Py::Str("\u{0b}\u{0c}A.\u{1c}\u{1d}\u{1e}\u{1f}".into()))])];
        let e = encode(&m, None, &Settings::default()).unwrap();
        assert!(e.segments.iter().any(|s| s.text == "A."));
    }

    #[test]
    fn assistant_list_content_r4() {
        let run = |c: &str| {
            let e = encode(&msgs(&format!(r#"[{{"role":"assistant","content":{c}}}]"#)), None, &Settings::default()).unwrap();
            let i = e.segments.iter().position(|s| s.text == "</think>").unwrap();
            e.segments[i + 1..].iter().filter(|s| !s.special).map(|s| s.text.clone()).collect::<Vec<_>>()
        };
        assert_eq!(run(r#"[{"type":"text","text":"  Part one. "},{"type":"text","text":"Part two.  "}]"#), ["Part one. ", "Part two."]);
        assert_eq!(run(r#"["  only  "]"#), ["only"]);
        assert_eq!(run(r#"["   ", " a ", "b ", "  "]"#), ["a ", "b"]);
        assert!(run(r#"["  ", " "]"#).is_empty());
    }

    #[test]
    fn reasoning_key_presence() {
        let r = |m: &str| {
            let e = encode(&msgs(&format!("[{m}]")), None, &Settings::default()).unwrap();
            let i = e.segments.iter().position(|s| s.text == "<think>").unwrap();
            let s = &e.segments[i + 1];
            (!s.special).then(|| s.text.clone())
        };
        assert_eq!(r(r#"{"role":"assistant","content":"a","reasoning_content":"RC","reasoning":"R"}"#), Some("RC".into()));
        assert_eq!(r(r#"{"role":"assistant","content":"a","reasoning_content":"","reasoning":"R"}"#), None);
        assert_eq!(r(r#"{"role":"assistant","content":"a","reasoning_content":null,"reasoning":"R"}"#), None);
        assert_eq!(r(r#"{"role":"assistant","content":"a","reasoning":["x ", "y"]}"#), Some("x y".into()));
    }

    #[test]
    fn argument_forms() {
        assert_eq!(body_of(r#"{"a":1,"b":"x"}"#).unwrap(), "<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\nx\n</parameter>\n</function>\n");
        assert_eq!(body_of(r#"[{"a":1},{"a":2}]"#).unwrap(), "<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=a>\n2\n</parameter>\n</function>\n");
        assert_eq!(body_of(r#"[{"a":1,"b":2}]"#).unwrap(), "<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>\n");
        for none in [r#""""#, r#""   ""#, "null", r#""null""#, r#""[]""#] {
            assert_eq!(body_of(none).unwrap(), "<function=f>\n</function>\n", "{none}");
        }
        let class = |a: &str| body_of(a).unwrap_err().class;
        assert_eq!(class(r#""{\"a\": 1""#), RefusalClass::ArgumentsInvalidJson);
        assert_eq!(class(r#""42""#), RefusalClass::ArgumentsScalar);
        assert_eq!(class(r#""\"hello\"""#), RefusalClass::ArgumentsScalar);
        assert_eq!(class(r#""true""#), RefusalClass::ArgumentsScalar);
        assert_eq!(class("7"), RefusalClass::ArgumentsScalar);
        assert_eq!(class(r#"[{"a":1},"b"]"#), RefusalClass::ArgumentsItemNotObject);
    }

    #[test]
    fn values_render_as_python_json() {
        let b = body_of(r#"{"t":true,"n":null,"f":0.1,"big":1e20,"tiny":1e-7,"e":1.5e20,"o":{"k":"São 😀","q":"a\"b"},"u":18446744073709551615}"#).unwrap();
        for want in ["\ntrue\n", "\nnull\n", "\n0.1\n", "\n1e+20\n", "\n1e-07\n", "\n1.5e+20\n", "\n{\"k\": \"São 😀\", \"q\": \"a\\\"b\"}\n", "\n18446744073709551615\n"] {
            assert!(b.contains(want), "{want:?} in {b:?}");
        }
        // R1 thresholds of Python's repr.
        assert_eq!(crate::pyjson::float_repr(1e16), "1e+16");
        assert_eq!(crate::pyjson::float_repr(9999999999999998.0), "9999999999999998.0");
        assert_eq!(crate::pyjson::float_repr(0.0001), "0.0001");
        assert_eq!(crate::pyjson::float_repr(0.00009), "9e-05");
    }

    #[test]
    fn d2_and_r1_refusals() {
        assert_eq!(body_of(r#"{"huge":98765432109876543210}"#).unwrap_err().class, RefusalClass::IntOutOfRange);
        assert_eq!(body_of(r#""{\"huge\": 98765432109876543210}""#).unwrap_err().class, RefusalClass::IntOutOfRange);
        assert_eq!(body_of(r#"{"x":[-9223372036854775809]}"#).unwrap_err().class, RefusalClass::IntOutOfRange);
        assert!(body_of(r#"{"x":-9223372036854775808}"#).is_ok());
        assert_eq!(body_of(r#""{\"x\": 1e400}""#).unwrap_err().class, RefusalClass::NonFinite);
        assert_eq!(body_of(r#""{\"x\": NaN}""#).unwrap_err().class, RefusalClass::NonFinite);
    }

    #[test]
    fn d1_media_parts_refused() {
        for p in [r#"{"type":"image_url","image_url":{"url":"data:,"}}"#, r#"{"type":"video","video":"x"}"#] {
            let m = msgs(&format!(r#"[{{"role":"user","content":[{{"type":"text","text":"x"}},{p}]}}]"#));
            let r = encode(&m, None, &st()).unwrap_err();
            assert_eq!(r.class, RefusalClass::MediaPart);
            assert!(r.message.contains("image/video input not supported by this build"));
        }
        let m = msgs(r#"[{"role":"user","content":[{"type":"audio"}]}]"#);
        assert_eq!(encode(&m, None, &st()).unwrap_err().class, RefusalClass::Malformed);
    }

    #[test]
    fn unknown_role_refused() {
        let r = encode(&msgs(r#"[{"role":"critic","content":"x"}]"#), None, &st()).unwrap_err();
        assert_eq!(r.class, RefusalClass::UnknownRole);
    }

    #[test]
    fn tool_forms_r5() {
        let schema = |t: &str| {
            let tools = [py(t)];
            let e = encode(&msgs(r#"[{"role":"user","content":"x"}]"#), Some(&tools[..]), &st())?;
            Ok::<_, Refusal>(e.segments.iter().find(|s| s.text.starts_with("{\"type\"")).unwrap().text.clone())
        };
        assert_eq!(schema(r#"{"type":"function","function":{"name":"a"},"x-meta":1}"#).unwrap(), r#"{"type": "function", "function": {"name": "a"}, "x-meta": 1}"#);
        assert_eq!(schema(r#"{"function":{"name":"a"}}"#).unwrap(), r#"{"type": "function", "function": {"name": "a"}}"#);
        assert_eq!(schema(r#"{"description":"no name"}"#).unwrap(), r#"{"type": "function", "function": {"description": "no name"}}"#);
        for bad in [r#"{"function":{"name":"a"},"type":"function"}"#, r#"{"function":{"name":"a"},"x":1}"#, r#"{"type":"code","function":{"name":"a"}}"#] {
            assert_eq!(schema(bad).unwrap_err().class, RefusalClass::ToolForm, "{bad}");
        }
    }

    #[test]
    fn tool_result_order() {
        let order = |results: &str| {
            let m = msgs(&format!(
                r#"[{{"role":"assistant","tool_calls":[{{"id":"c0","function":{{"name":"f"}}}},{{"id":"c1","function":{{"name":"g"}}}},{{"id":"c2","function":{{"name":"h"}}}}]}},{results}]"#
            ));
            let e = encode(&m, None, &Settings::default()).unwrap();
            e.segments.windows(2).filter(|w| w[0].text == "<|im_start|>tool\n").map(|w| w[1].text.clone()).collect::<Vec<_>>()
        };
        let t = |id: &str, c: &str| format!(r#"{{"role":"tool","tool_call_id":"{id}","content":"{c}"}}"#);
        assert_eq!(order(&[t("c2", "r2"), t("c0", "r0")].join(",")), ["r0", "r2"]);
        assert_eq!(order(&[t("c1", "a"), t("c1", "b"), t("c0", "r0")].join(",")), ["r0", "a", "b"]);
        assert_eq!(order(&[t("c2", "r2"), t("cx", "u"), t("c0", "r0")].join(",")), ["r2", "u", "r0"]);
        assert_eq!(order(&[t("c1", "r1"), r#"{"role":"tool","content":"n"}"#.into(), t("c0", "r0")].join(",")), ["r1", "n", "r0"]);
    }

    /// The v1.1 effort table and the request settings, through the server's request function.
    #[test]
    fn request_settings_and_effort_table() {
        use crate::api::{DefaultEffort, qwen4_prompt};
        use serde_json::{Map, Value, json};
        let none = Map::new();
        let run = |b: Value, d: &Map<String, Value>| {
            let t = b.to_string();
            qwen4_prompt(&b, Some(t.as_bytes()), d, DefaultEffort::default())
        };
        let line = |q: &crate::api::Qwen4Prompt| q.segments[1].text.clone();
        let user = json!([{"role": "user", "content": "x"}]);
        // Every name in the table, top level and in chat_template_kwargs: its mapped level, thinking unless off.
        for (name, level) in [("off", "off"), ("low", "low"), ("high", "high"), ("xhigh", "xhigh"), ("none", "off"), ("minimal", "low"), ("medium", "high"), ("max", "xhigh")] {
            let q = run(json!({"messages": user, "reasoning_effort": name}), &none).unwrap();
            assert_eq!((line(&q), q.thinking), (format!("Reasoning effort is set to {level}."), level != "off"), "{name}");
            let q = run(json!({"messages": user, "chat_template_kwargs": {"reasoning_effort": name}}), &none).unwrap();
            assert_eq!(line(&q), format!("Reasoning effort is set to {level}."), "chat_template_kwargs {name}");
        }
        // A mapped name meets the same conflict rule as its level: none with enable_thinking false is fine (off),
        // minimal (low) with enable_thinking false is the encoder's conflict, as low is.
        let q = run(json!({"messages": user, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": false}}), &none).unwrap();
        assert_eq!((line(&q), q.thinking), ("Reasoning effort is set to off.".to_string(), false));
        let r = run(json!({"messages": user, "reasoning_effort": "minimal", "chat_template_kwargs": {"enable_thinking": false}}), &none).unwrap_err();
        assert_eq!(r.class, RefusalClass::ThinkingConflict);
        // The message gives the fix and names the requested name as well as its level.
        assert!(r.message.contains("Pick one: thinking off") && r.message.ends_with("(reasoning_effort \"minimal\" is mapped to \"low\")"), "{}", r.message);
        // Every effort refusal says what to send instead.
        let r = run(json!({"messages": user, "reasoning_effort": "hgih"}), &none).unwrap_err();
        assert!(r.message.ends_with("Send one of these, or leave reasoning_effort out for the server's default (high)"), "{}", r.message);
        // Any other name is refused, never treated as absent: a typo, the wrong case, empty, Qwen3.8-only spellings.
        for bad in ["hgih", "High", "", "MEDIUM", "default"] {
            let r = run(json!({"messages": user, "reasoning_effort": bad}), &none).unwrap_err();
            assert_eq!((r.class, r.param), (RefusalClass::UnknownEffort, "reasoning_effort"), "{bad:?}");
            assert!(r.message.contains("accepted: off, low, high, xhigh; mapped: none -> off, minimal -> low, medium -> high, max -> xhigh"), "{}", r.message);
        }
        // The refused value is cut to 32 characters in the message.
        let r = run(json!({"messages": user, "reasoning_effort": "m".repeat(100)}), &none).unwrap_err();
        assert!(r.message.contains(&format!("\"{}…\"", "m".repeat(32))), "{}", r.message);
        // A non-string effort is refused.
        assert_eq!(run(json!({"messages": user, "reasoning_effort": 3}), &none).unwrap_err().class, RefusalClass::UnknownEffort);
        // The server-default enable_thinking false (Qwen3.8's) no longer applies to Qwen4 (operator decision 3, 12-15):
        // a request with neither an effort nor enable_thinking gets qwen4_default_effort (built default high).
        let mut d = Map::new();
        d.insert("enable_thinking".into(), json!(false));
        assert_eq!(line(&run(json!({"messages": user, "reasoning_effort": "high"}), &d).unwrap()), "Reasoning effort is set to high.");
        assert_eq!(line(&run(json!({"messages": user}), &d).unwrap()), "Reasoning effort is set to high.");
        // An explicit conflict in the request is still refused.
        let r = run(json!({"messages": user, "reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": false}}), &d).unwrap_err();
        assert_eq!(r.class, RefusalClass::ThinkingConflict);
        // D2 needs the raw body: serde turns the literal into f64, pyjson keeps it an integer.
        let raw = r#"{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":{"n":98765432109876543210}}}]}]}"#;
        let b: Value = serde_json::from_str(raw).unwrap();
        let r = qwen4_prompt(&b, Some(raw.as_bytes()), &none, DefaultEffort::default()).unwrap_err();
        assert_eq!(r.class, RefusalClass::IntOutOfRange);
        assert!(r.message.contains("integer out of range in tool arguments"));
        // add_generation_prompt false: no generation prompt.
        let q = run(json!({"messages": user, "add_generation_prompt": false}), &none).unwrap();
        assert_eq!(q.segments.last().unwrap().text, "<|im_end|>\n");
    }

    /// qwen4_default_effort (REASONING-DEFAULT-SPEC ab19e34c, tests 1-6): when it applies, and when the request's own
    /// fields win.
    #[test]
    fn default_effort_rules() {
        use crate::api::{DefaultEffort, qwen4_prompt};
        use serde_json::{Map, Value, json};
        // The server's defaults as built: enable_thinking false (Qwen3.8's); Qwen4 ignores it.
        let mut d = Map::new();
        d.insert("enable_thinking".into(), json!(false));
        let run = |b: Value, def: &str| {
            let t = b.to_string();
            qwen4_prompt(&b, Some(t.as_bytes()), &d, DefaultEffort::parse(def).unwrap())
        };
        let line = |q: &crate::api::Qwen4Prompt| q.segments[1].text.clone();
        let set = |e: &str| format!("Reasoning effort is set to {e}.");
        let user = json!([{"role": "user", "content": "x"}]);
        assert_eq!(DefaultEffort::default().as_str(), "high");
        for bad in ["", "medium", "High", "none"] {
            assert_eq!(DefaultEffort::parse(bad), None, "{bad}");
        }
        // 1, 2: neither an effort nor enable_thinking: the default, thinking unless it is off.
        for def in EFFORTS {
            let q = run(json!({"messages": user}), def).unwrap();
            assert_eq!((line(&q), q.thinking), (set(def), def != "off"), "{def}");
            // A null effort and a null enable_thinking count as absent.
            let q = run(json!({"messages": user, "reasoning_effort": null, "chat_template_kwargs": {"enable_thinking": null}}), def).unwrap();
            assert_eq!(line(&q), set(def), "{def} (nulls)");
        }
        for def in EFFORTS {
            // 3: the request's enable_thinking false and no effort: off, whatever the default.
            let q = run(json!({"messages": user, "chat_template_kwargs": {"enable_thinking": false}}), def).unwrap();
            assert_eq!((line(&q), q.thinking), (set("off"), false), "{def}: enable_thinking false");
            // 4: the request's enable_thinking true and no effort: the default (ruling d), the encoder's high if it is off.
            let q = run(json!({"messages": user, "chat_template_kwargs": {"enable_thinking": true}}), def).unwrap();
            assert_eq!((line(&q), q.thinking), (set(if def == "off" { "high" } else { def }), true), "{def}: enable_thinking true");
            // 5: an explicit effort, top level or in chat_template_kwargs: that effort, whatever the default.
            for e in EFFORTS {
                let q = run(json!({"messages": user, "reasoning_effort": e}), def).unwrap();
                assert_eq!((line(&q), q.thinking), (set(e), e != "off"), "{def}: reasoning_effort {e}");
                let q = run(json!({"messages": user, "chat_template_kwargs": {"reasoning_effort": e}}), def).unwrap();
                assert_eq!(line(&q), set(e), "{def}: chat_template_kwargs reasoning_effort {e}");
            }
            // 6 (v1.1 effort table): a mapped name is its level whatever the default; never the default instead.
            let q = run(json!({"messages": user, "reasoning_effort": "medium"}), def).unwrap();
            assert_eq!(line(&q), set("high"), "{def}: medium -> high");
            let q = run(json!({"messages": user, "reasoning_effort": "none"}), def).unwrap();
            assert_eq!((line(&q), q.thinking), (set("off"), false), "{def}: none -> off");
            // An unknown name is refused at every default.
            let r = run(json!({"messages": user, "reasoning_effort": "hgih"}), def).unwrap_err();
            assert_eq!(r.class, RefusalClass::UnknownEffort, "{def}");
            // 7: the request's own conflict is still refused.
            let r = run(json!({"messages": user, "reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": false}}), def).unwrap_err();
            assert_eq!(r.class, RefusalClass::ThinkingConflict, "{def}");
        }
    }

    #[test]
    fn preserve_false_keeps_only_after_last_user() {
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"a","reasoning_content":"R0"},{"role":"user","content":"q2"},{"role":"assistant","content":"b","reasoning_content":"R1"}]"#);
        let e = encode(&m, None, &Settings { preserve_thinking: Some(false), ..Settings::default() }).unwrap();
        let t: Vec<&str> = e.segments.iter().map(|s| s.text.as_str()).collect();
        assert!(!t.contains(&"R0") && t.contains(&"R1"));
        let e = encode(&m, None, &Settings::default()).unwrap();
        assert!(e.segments.iter().any(|s| s.text == "R0"), "preserve absent behaves as true");
    }
}
