//! Muse Glimmer chat encoder: a request's messages, tools and effort become an ordered list of [`Segment`]s. The six
//! protocol tokens are special segments; everything between two of them is one plain segment, so its ids are those of the
//! whole text and no text of a caller can become a control token.
//!
//! Written from dgxer's own description of the prompt format, and checked against recorded outputs of the official
//! template (`tests/data/encoder_muse_cases.json`, not distributed: crates/TEST-FIXTURES.md) and against the small set
//! `OWN` of the tests. What this encoder refuses although the template renders it is listed in `DIFFERENT` of the tests,
//! each with its reason.

use std::borrow::Cow;
use std::collections::HashMap;

use crate::encoder_qwen4::{Refusal, RefusalClass, Segment, shown};
use crate::pyjson::{Py, float_repr, loads};

/// The model's effort names and the strength that the prompt states for each. Without a name it is `xhigh`.
pub const EFFORTS: [(&str, u32); 4] = [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)];

/// The request's settings. `None` is "absent"; the caller maps JSON null to `None`.
#[derive(Debug, Clone, Copy)]
pub struct Settings<'a> {
    pub reasoning_effort: Option<&'a str>,
    /// `YYYY-MM-DD`. The template takes today's date; a date that changes makes cached prompts useless, so the caller decides.
    pub current_date: &'a str,
    /// The schema of a `response_format` of type `json_schema`: the prompt then asks for an answer of this form.
    pub schema: Option<&'a Py>,
    pub add_generation_prompt: bool,
    /// How many pictures the request has, with image input on. A part `{"type": "image", "picture": k}` of a user or tool
    /// message is picture k of them. `None`: a picture part is refused.
    pub pictures: Option<usize>,
}

/// An encoded request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Encoded {
    pub segments: Vec<Segment>,
    /// For each picture, in the order of the prompt: the index of its segment, and which picture of the request it is.
    pub pictures: Vec<(usize, usize)>,
}

/// What the template writes for one picture. The server puts the picture's own tokens in its place.
const PICTURE: &str = "<|patch|>";
#[cfg(dgx_muse)]
const _: () = assert!(matches!(crate::vision::PICTURE_TOKEN.as_bytes(), b"<|patch|>"));

const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
/// The message ends and the same side goes on.
const EOM: &str = "<|eom|>";
/// The turn ends.
const EOT: &str = "<|eot|>";

// The sentences, headings and examples in the constants from here to `SCHEMA_HEAD` stand word for word in
// `chat_template.jinja` of meta-models/Muse-Glimmer-1.5-30B-NVFP4, revision 10be8b0abc62ea899ac715f7d9ad29517b203604
// (Apache-2.0). So does the replacement of "reasoning effort" by "reasoning strength" in the caller's system text. The
// model was trained with these words: with others it calls tools in another form. See THIRD_PARTY_NOTICES.md.

const IDENTITY: &str = "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.";
const TOOLS_HEAD: &str = concat!(
    "In this environment you have access to a set of tools you can use to answer the user's question.\n\n",
    "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n",
    "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n",
    "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. ",
    "The output is not expected to be valid XML and is parsed with regular expressions.\n",
    "Here are the functions available in JSONSchema format:\n",
    "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas",
);
const TOOLS_TAIL: &str = concat!(
    "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n",
    "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n",
    "to=example_tool_name_1.example_function_name_1\n\n",
    "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n",
    "to=example_tool_name_2.example_function_name_2\n\n",
    "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n",
    "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n",
    "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n",
    "Tool Use Constraints:\n",
    "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
);
const RECIPIENTS_HEAD: &str = concat!(
    "Use the appropriate recipient for each message:\n\n",
    "- \"self\": private reasoning and tool planning.\n",
    "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
);
const RECIPIENTS_TOOL: &str = "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
const RECIPIENTS_TAIL: &str = "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
const SCHEMA_HEAD: &str = "In your final response to the user's latest message the output must adhere to the following json schema: ";

fn malformed(param: &'static str, message: String) -> Refusal {
    Refusal { class: RefusalClass::Malformed, message, param }
}

/// Breaks every spelling that the model reads as structure: a control token's `<|` and the two media placeholders.
fn esc(s: &str) -> Cow<'_, str> {
    if !s.contains("<|") && !s.contains("<image>") && !s.contains("<video>") {
        return Cow::Borrowed(s);
    }
    Cow::Owned(s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>"))
}

/// [`esc`] for a name in a message header, which is one line.
pub(crate) fn esc_header(s: &str) -> String {
    esc(s).replace(['\r', '\n'], " ")
}

/// [`esc_header`] for a name inside quotes of an ATEM tag.
pub(crate) fn esc_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in esc_header(s).chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            c => out.push(c),
        }
    }
    out
}

/// A message's content: text, and the pictures between it.
#[derive(Default)]
struct Body {
    /// Each picture with the text before it.
    pictures: Vec<(String, usize)>,
    /// The text after the last picture.
    text: String,
}

#[derive(Default)]
struct Out(Vec<Segment>, Vec<(usize, usize)>);

impl Out {
    fn token(&mut self, t: &'static str) {
        self.0.push(Segment { text: t.into(), special: true });
    }

    /// Text joins the text before it: only a protocol token may cut a plain segment.
    fn text(&mut self, t: &str) {
        match self.0.last_mut() {
            _ if t.is_empty() => {}
            Some(s) if !s.special => s.text.push_str(t),
            _ => self.0.push(Segment { text: t.into(), special: false }),
        }
    }

    /// A message whose content can hold pictures; `before` and `after` stand around it in the body.
    fn message_with_pictures(&mut self, header: &str, before: &str, body: &Body, after: &str) {
        self.token(START);
        self.text(header);
        self.token(MESSAGE);
        self.text(before);
        for (text, k) in &body.pictures {
            self.text(text);
            self.1.push((self.0.len(), *k));
            self.token(PICTURE);
        }
        self.text(&body.text);
        self.text(after);
        self.token(EOT);
    }

    fn message(&mut self, header: &str, body: &str, end: &'static str) {
        self.token(START);
        self.text(header);
        self.token(MESSAGE);
        self.text(body);
        self.token(end);
    }
}

type Dict = [(String, Py)];

/// A member that is present and not null.
fn get<'a>(d: &'a Dict, key: &str) -> Option<&'a Py> {
    d.iter().find(|(k, v)| k == key && *v != Py::Null).map(|(_, v)| v)
}

/// A string member; absent, null and empty are `None`.
fn string<'a>(d: &'a Dict, key: &str, at: &str, param: &'static str) -> Result<Option<&'a str>, Refusal> {
    match get(d, key) {
        None => Ok(None),
        Some(Py::Str(s)) => Ok(Some(s.as_str()).filter(|s| !s.is_empty())),
        Some(_) => Err(malformed(param, format!("{at}.{key} must be a string"))),
    }
}

fn dict<'a>(v: &'a Py, at: &str, param: &'static str) -> Result<&'a Dict, Refusal> {
    match v {
        Py::Dict(d) => Ok(d),
        _ => Err(malformed(param, format!("{at} must be an object"))),
    }
}

fn list<'a>(d: &'a Dict, key: &str, at: &str, param: &'static str) -> Result<&'a [Py], Refusal> {
    match get(d, key) {
        None => Ok(&[]),
        Some(Py::List(l)) => Ok(l),
        Some(_) => Err(malformed(param, format!("{at}.{key} must be a list"))),
    }
}

fn finite(v: &Py, at: &str, param: &'static str) -> Result<(), Refusal> {
    match v.is_finite() {
        true => Ok(()),
        false => Err(Refusal { class: RefusalClass::NonFinite, message: format!("{at}: NaN and infinities are not JSON"), param }),
    }
}

/// A message's content as text. The parts of a list follow each other without a separator, and are escaped one by one.
fn content(m: &Dict, at: &str) -> Result<String, Refusal> {
    Ok(body(m, at, None)?.text)
}

/// [`content`] of a message that may hold pictures, where `pictures` says how many the request has.
fn body(m: &Dict, at: &str, pictures: Option<usize>) -> Result<Body, Refusal> {
    let parts = match get(m, "content") {
        None => return Ok(Body::default()),
        Some(Py::Str(s)) => return Ok(Body { text: esc(s).into_owned(), ..Body::default() }),
        Some(Py::List(p)) => p,
        Some(_) => return Err(malformed("messages", format!("{at}.content must be a string, a list of parts or null"))),
    };
    let mut out = Body::default();
    for (j, p) in parts.iter().enumerate() {
        let at = format!("{at}.content.{j}");
        let p = dict(p, &at, "messages")?;
        match string(p, "type", &at, "messages")? {
            Some("text" | "input_text" | "output_text") => out.text.push_str(&esc(string(p, "text", &at, "messages")?.unwrap_or_default())),
            Some("image") if pictures.is_some() => {
                let k = match get(p, "picture") {
                    Some(Py::Int(n)) => n.parse().ok(),
                    _ => None,
                };
                let k = k.filter(|k| pictures.is_some_and(|n| *k < n)).ok_or_else(|| Refusal {
                    class: RefusalClass::Internal,
                    message: format!("internal error: {at} names no picture of the request"),
                    param: "messages",
                })?;
                out.pictures.push((std::mem::take(&mut out.text), k));
            }
            Some("image" | "image_url" | "input_image" | "video" | "video_url" | "input_video") => {
                return Err(Refusal { class: RefusalClass::MediaPart, message: format!("{at}: image/video input not supported by this build"), param: "messages" });
            }
            t => return Err(malformed("messages", format!("{at}: unsupported content part type {}", shown(t.unwrap_or_default())))),
        }
    }
    Ok(out)
}

/// The recipients of messages that are no calls ([`crate::parser_muse`]): a call of a function with such a name could not
/// be told from them.
const OWN_RECIPIENTS: [&str; 4] = ["self", "commentary", "user", "developer"];

/// The names of all tool results together, in bytes. A prompt holds each name twice, whatever the length of the result,
/// so a long name with many results would grow far beyond the request.
const MOST_NAME_BYTES: usize = 16 << 20;

/// The function of a tool: `{"type": "function", "function": {...}}`, or the function itself.
fn function<'a>(t: &'a Py, at: &str) -> Result<(&'a Dict, &'a str), Refusal> {
    let form = |message: String| Refusal { class: RefusalClass::ToolForm, message, param: "tools" };
    let t = dict(t, at, "tools")?;
    if let Some(ty) = string(t, "type", at, "tools")?.filter(|ty| *ty != "function") {
        return Err(form(format!("{at}: unsupported tool type {}, expected function", shown(ty))));
    }
    let f = match get(t, "function") {
        Some(f) => dict(f, &format!("{at}.function"), "tools")?,
        None => t,
    };
    if !matches!(get(f, "defer_loading"), None | Some(Py::Bool(false))) {
        return Err(form(format!("{at}: defer_loading is not supported")));
    }
    let name = string(f, "name", at, "tools")?.ok_or_else(|| form(format!("{at}: a function needs a name")))?;
    if OWN_RECIPIENTS.contains(&name.trim()) {
        return Err(form(format!("{at}: a function cannot have the name {}: Muse addresses its own messages with it", shown(name))));
    }
    Ok((f, name))
}

/// One line for each function: name, description, parameters. A schema that does not say whether other parameters are
/// allowed says no.
fn tool_text(tools: &[Py]) -> Result<String, Refusal> {
    let mut out = TOOLS_HEAD.to_string();
    for (k, t) in tools.iter().enumerate() {
        let at = format!("tools.{k}");
        let (f, name) = function(t, &at)?;
        let description = string(f, "description", &at, "tools")?.unwrap_or_default();
        let parameters = match get(f, "parameters") {
            None => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".into(),
            Some(p) => {
                finite(p, &format!("{at}.parameters"), "tools")?;
                let d = dict(p, &format!("{at}.parameters"), "tools")?;
                let mut json = p.dumps();
                if d.is_empty() {
                    json = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".into();
                } else if !d.iter().any(|(k, _)| k == "additionalProperties") {
                    json.truncate(json.len() - 1);
                    json.push_str(", \"additionalProperties\": false}");
                }
                json
            }
        };
        let quoted = |s: &str| esc(&Py::Str(s.into()).dumps()).into_owned();
        out.push_str(&format!("\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}", quoted(name), quoted(description), esc(&parameters)));
    }
    out.push_str(TOOLS_TAIL);
    Ok(out)
}

/// The first message of every prompt. `instructions` is the text of the request's own first system message.
fn system(instructions: &str, tools: &[Py], s: &Settings) -> Result<String, Refusal> {
    let name = s.reasoning_effort.unwrap_or("xhigh");
    let (_, strength) = EFFORTS.iter().find(|(n, _)| *n == name).ok_or_else(|| Refusal {
        class: RefusalClass::UnknownEffort,
        message: format!("unsupported reasoning_effort value {}, expected one of low, medium, high, xhigh", shown(name)),
        param: "reasoning_effort",
    })?;
    let mut out = format!("{IDENTITY}\n\nCurrent date: {}.", s.current_date);
    let mut part = |t: &str| {
        out.push_str("\n\n");
        out.push_str(t);
    };
    if !instructions.is_empty() {
        part(instructions);
    }
    if !tools.is_empty() {
        part(&tool_text(tools)?);
    }
    if let Some(schema) = s.schema {
        finite(schema, "response_format", "response_format")?;
        part(&format!("{SCHEMA_HEAD}{}", esc(&schema.dumps())));
    }
    if !instructions.to_lowercase().contains("reasoning strength:") {
        part(&format!("Reasoning strength: {strength}."));
    }
    part(RECIPIENTS_HEAD);
    let mut names = "\"self\", \"commentary\"".to_string();
    if let Some(first) = tools.first() {
        out.push_str(RECIPIENTS_TOOL);
        names.push_str(&format!(", \"[func_name] (e.g., {})\"", esc_header(function(first, "tools.0")?.1)));
    }
    out.push_str(RECIPIENTS_TAIL);
    out.push_str(&format!("\n# Valid recipients: {names}, \"user\"."));
    Ok(out)
}

/// A call's name and its arguments. OpenAI clients send the arguments as JSON text; nothing at all is a call without
/// parameters.
fn call<'a>(c: &'a Py, at: &str) -> Result<(&'a str, Cow<'a, Dict>), Refusal> {
    let c = dict(c, at, "messages")?;
    let f = match get(c, "function") {
        Some(f) => dict(f, &format!("{at}.function"), "messages")?,
        None => return Err(malformed("messages", format!("{at}.function is required"))),
    };
    let name = string(f, "name", at, "messages")?.ok_or_else(|| malformed("messages", format!("{at}: a call needs a name")))?;
    let not_object = || Refusal { class: RefusalClass::ArgumentsScalar, message: format!("{at}: tool-call arguments must be a JSON object"), param: "messages" };
    let args = match get(f, "arguments") {
        None => Cow::Borrowed(&[][..]),
        Some(Py::Dict(d)) => Cow::Borrowed(d.as_slice()),
        Some(Py::Str(s)) if s.trim().is_empty() => Cow::Borrowed(&[][..]),
        Some(Py::Str(s)) => match loads(s) {
            Some(Py::Dict(d)) => Cow::Owned(d),
            Some(_) => return Err(not_object()),
            None => return Err(Refusal { class: RefusalClass::ArgumentsInvalidJson, message: format!("{at}: tool-call arguments are not valid JSON"), param: "messages" }),
        },
        Some(_) => return Err(not_object()),
    };
    for (_, v) in args.iter() {
        finite(v, at, "messages")?;
    }
    Ok((name, args))
}

/// A call as the model writes it.
fn atem(name: &str, args: &Dict) -> String {
    let mut out = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", esc_attr(name));
    for (k, v) in args {
        let text = match v {
            Py::Str(s) => Cow::Borrowed(s.as_str()),
            Py::Float(f) => Cow::Owned(float_repr(*f)),
            v => Cow::Owned(v.dumps()),
        };
        out.push_str(&format!("<atem:parameter name=\"{}\">{}</atem:parameter>\n", esc_attr(k), esc(&text)));
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    out
}

fn assistant(out: &mut Out, m: &Dict, at: &str, next_is_assistant: bool) -> Result<(), Refusal> {
    let reasoning = match string(m, "reasoning_content", at, "messages")? {
        Some(r) => Some(r),
        None => string(m, "reasoning", at, "messages")?,
    };
    if let Some(r) = reasoning {
        out.message("assistant to=self", &esc(r), EOM);
    }
    let body = content(m, at)?;
    let calls = list(m, "tool_calls", at, "messages")?;
    if !calls.is_empty() {
        if !body.is_empty() {
            out.message("assistant to=commentary", &body, EOM);
        }
        for (j, c) in calls.iter().enumerate() {
            let (name, args) = call(c, &format!("{at}.tool_calls.{j}"))?;
            let last = j + 1 == calls.len() && !next_is_assistant;
            out.message(&format!("assistant to={}", esc_header(name)), &atem(name, &args), if last { EOT } else { EOM });
        }
    } else if !body.is_empty() || reasoning.is_none() {
        let recipient = string(m, "recipient", at, "messages")?.unwrap_or("user");
        let ends = match recipient {
            "user" => true,
            "self" | "commentary" => false,
            _ => get(m, "end_turn") == Some(&Py::Bool(true)),
        };
        out.message(&format!("assistant to={}", esc_header(recipient)), &body, if ends { EOT } else { EOM });
    }
    Ok(())
}

/// The tool that a result belongs to: its own `name`, else the call with its id (the last one with this id), else the id.
fn result_name<'a>(m: &'a Dict, named: &HashMap<&'a str, &'a str>, at: &str) -> Result<&'a str, Refusal> {
    if let Some(n) = string(m, "name", at, "messages")? {
        return Ok(n);
    }
    let id = string(m, "tool_call_id", at, "messages")?.ok_or_else(|| malformed("messages", format!("{at}: a tool message needs a name or a tool_call_id")))?;
    Ok(named.get(id).copied().unwrap_or(id))
}

/// The function names of all calls of the conversation by the call's id. Of two calls with one id the last one counts.
fn called<'a>(messages: &[&'a Dict]) -> HashMap<&'a str, &'a str> {
    let calls = messages.iter().filter_map(|m| match get(m, "tool_calls") {
        Some(Py::List(c)) => Some(c),
        _ => None,
    });
    calls
        .flatten()
        .filter_map(|c| {
            let Py::Dict(c) = c else { return None };
            let (Some(Py::Str(id)), Some(Py::Dict(f))) = (get(c, "id"), get(c, "function")) else { return None };
            Some((id.as_str(), string(f, "name", "", "messages").ok().flatten()?))
        })
        .collect()
}

/// Encodes a request. `tools`: `None` and an empty list are the same.
pub fn encode(messages: &[Py], tools: Option<&[Py]>, s: &Settings) -> Result<Encoded, Refusal> {
    let all: Vec<&Dict> = messages.iter().enumerate().map(|(i, m)| dict(m, &format!("messages.{i}"), "messages")).collect::<Result<_, _>>()?;
    let mut roles = Vec::with_capacity(all.len());
    for (i, m) in all.iter().enumerate() {
        match string(m, "role", &format!("messages.{i}"), "messages")? {
            Some(r @ ("system" | "developer" | "user" | "assistant" | "tool")) => roles.push(r),
            r => {
                return Err(Refusal {
                    class: RefusalClass::UnknownRole,
                    message: format!("messages.{i}: unsupported message role {}, expected system, developer, user, assistant or tool", shown(r.unwrap_or_default())),
                    param: "messages",
                });
            }
        }
    }
    let own = matches!(roles.first(), Some(&("system" | "developer")));
    let mut instructions = if own { content(all[0], "messages.0")? } else { String::new() };
    // The model knows a strength, not an effort.
    for (from, to) in [("Reasoning effort", "Reasoning strength"), ("Reasoning Effort", "Reasoning Strength"), ("reasoning effort", "reasoning strength"), ("REASONING EFFORT", "REASONING STRENGTH")] {
        if instructions.contains(from) {
            instructions = instructions.replace(from, to);
        }
    }
    let mut out = Out::default();
    out.token("<|begin_of_text|>");
    out.message("system", &system(&instructions, tools.unwrap_or_default(), s)?, EOT);
    let (named, mut name_bytes) = (called(&all), 0);
    for i in usize::from(own)..all.len() {
        let (m, at) = (all[i], format!("messages.{i}"));
        match roles[i] {
            "assistant" => assistant(&mut out, m, &at, roles.get(i + 1) == Some(&"assistant"))?,
            "tool" => {
                let name = result_name(m, &named, &at)?;
                name_bytes += name.len();
                if name_bytes > MOST_NAME_BYTES {
                    return Err(malformed("messages", format!("{at}: the names of the tool results are longer than {MOST_NAME_BYTES} bytes together")));
                }
                let before = format!("<tool_output name=\"{}\">\n", esc_attr(name));
                out.message_with_pictures(&format!("tool {}", esc_header(name)), &before, &body(m, &at, s.pictures)?, "\n</tool_output>");
            }
            "user" => {
                let time = match get(m, "render_timestamp") {
                    Some(Py::Bool(true)) => string(m, "timestamp", &at, "messages")?.map(|t| format!("[{}] ", esc_header(t))),
                    _ => None,
                };
                out.message_with_pictures("user", &time.unwrap_or_default(), &body(m, &at, s.pictures)?, "");
            }
            role => out.message(role, &content(m, &at)?, EOT),
        }
    }
    if s.add_generation_prompt {
        out.token(START);
        out.text("assistant");
    }
    // Every picture of the request stands in the prompt once.
    let mut placed: Vec<usize> = out.1.iter().map(|&(_, k)| k).collect();
    placed.sort_unstable();
    if !placed.iter().copied().eq(0..s.pictures.unwrap_or(0)) {
        return Err(Refusal {
            class: RefusalClass::Internal,
            message: format!("internal error: {} pictures in the prompt, {} in the request", placed.len(), s.pictures.unwrap_or(0)),
            param: "messages",
        });
    }
    Ok(Encoded { segments: out.0, pictures: out.1 })
}

/// The recorded requests and outputs of the official template, by name: `tests/data/encoder_muse_cases.json`. `None`, with
/// a line on stderr, in a source tree that does not have the file; with `DGX_REQUIRE_FIXTURES=1` that is a failure.
#[cfg(test)]
pub(crate) fn recorded() -> Option<Vec<(String, Py)>> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/encoder_muse_cases.json");
    match std::fs::read_to_string(path) {
        Ok(t) => {
            let Some(Py::Dict(all)) = loads(&t) else { panic!("{path} is not a JSON object") };
            Some(all)
        }
        Err(e) if std::env::var_os("DGX_REQUIRE_FIXTURES").is_none() => {
            eprintln!("skipping: {path}: {e} (see crates/TEST-FIXTURES.md; DGX_REQUIRE_FIXTURES=1 makes this fail)");
            None
        }
        Err(e) => panic!("{path}: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requests on which this encoder differs from the official template on purpose: the refusal's class, or for `None`
    /// another recorded case whose prompt it gives.
    const DIFFERENT: &[(&str, Result<&str, RefusalClass>)] = &[
        // An empty effort is not a name. The caller maps null to "absent" before it gets here.
        ("effort/other-4", Err(RefusalClass::UnknownEffort)),
        // The server decodes arguments that come as JSON text; the template cannot.
        ("calls/arguments-as-text", Ok("calls/one")),
        // The template drops what it does not know without a word.
        ("turns/unknown-role", Err(RefusalClass::UnknownRole)),
        ("parts/unknown", Err(RefusalClass::Malformed)),
        // Not built yet.
        ("parts/pictures", Err(RefusalClass::MediaPart)),
        ("extra/video", Err(RefusalClass::MediaPart)),
        ("extra/namespace", Err(RefusalClass::ToolForm)),
        ("extra/deferred", Err(RefusalClass::ToolForm)),
    ];
    /// The text is the template's, the ids are not: the template escapes each part alone, so `<` and `|eot|>` in two parts
    /// become a live control token there. Here they stay text.
    const SAFER_IDS: &[&str] = &["parts/split-control"];
    /// The date and the cutoff are not the request's to set.
    const NOT_SENT: &[&str] = &["date/none", "extra/cutoff"];

    struct Case {
        name: String,
        request: Py,
        text: Option<String>,
    }

    /// The recorded cases, or `None` in a source tree without them.
    fn cases() -> Option<Vec<Case>> {
        let all = recorded()?.into_iter();
        let cases = all
            .map(|(name, c)| {
                let Py::Dict(c) = c else { panic!("{name}") };
                let text = match get(&c, "text") {
                    Some(Py::Str(t)) => Some(t.clone()),
                    _ => None,
                };
                Case { name, request: get(&c, "request").unwrap().clone(), text }
            })
            .collect();
        Some(cases)
    }

    fn run(request: &Py) -> Result<Vec<Segment>, Refusal> {
        run_with(request, None).map(|e| e.segments)
    }

    fn run_with(request: &Py, pictures: Option<usize>) -> Result<Encoded, Refusal> {
        let Py::Dict(r) = request else { panic!() };
        let list = |k: &str| match get(r, k) {
            Some(Py::List(l)) => Some(l.as_slice()),
            _ => None,
        };
        let other;
        let effort = match get(r, "reasoning_effort") {
            None => None,
            Some(Py::Str(s)) => Some(s.as_str()),
            Some(v) => {
                other = v.dumps();
                Some(other.as_str())
            }
        };
        let schema = match get(r, "response_format") {
            Some(Py::Dict(f)) if get(f, "type") == Some(&Py::Str("json_schema".into())) => match get(f, "json_schema") {
                Some(Py::Dict(j)) => get(j, "schema"),
                _ => None,
            },
            _ => None,
        };
        let Some(Py::Str(date)) = get(r, "current_date") else { panic!() };
        let s = Settings { reasoning_effort: effort, current_date: date, schema, add_generation_prompt: get(r, "add_generation_prompt") == Some(&Py::Bool(true)), pictures };
        encode(list("messages").unwrap(), list("tools"), &s)
    }

    fn joined(s: &[Segment]) -> String {
        s.iter().map(|s| s.text.as_str()).collect()
    }

    /// Requests written for this test: name, request, what the prompt holds after the system message, written by hand from
    /// the format's description, and the SHA-256 of the whole prompt, which the official template gave for the request.
    const OWN: &[(&str, &str, &str, &str)] = &[
        (
            "roles",
            r##"{"messages": [{"role": "system", "content": "Answer in one line."}, {"role": "user", "content": "Name a river."}, {"role": "assistant", "content": "The Elbe."}, {"role": "developer", "content": "Now in Czech."}, {"role": "user", "content": "And again?"}], "add_generation_prompt": true, "current_date": "2026-12-28"}"##,
            "<|start|>user<|message|>Name a river.<|eot|><|start|>assistant to=user<|message|>The Elbe.<|eot|><|start|>developer<|message|>Now in Czech.<|eot|><|start|>user<|message|>And again?<|eot|><|start|>assistant",
            "263bc3630eef9543f1f7b9fa0ad54752dd7f1fd6df8440ab324f2b17517c43c7",
        ),
        (
            "reasoning of earlier turns",
            r##"{"messages": [{"role": "user", "content": "2 + 2?"}, {"role": "assistant", "content": "4", "reasoning_content": "Two pairs."}, {"role": "user", "content": "3 + 3?"}], "reasoning_effort": "low", "add_generation_prompt": true, "current_date": "2026-12-28"}"##,
            "<|start|>user<|message|>2 + 2?<|eot|><|start|>assistant to=self<|message|>Two pairs.<|eom|><|start|>assistant to=user<|message|>4<|eot|><|start|>user<|message|>3 + 3?<|eot|><|start|>assistant",
            "012d4d8eb254f0fd60962d5b45d0a5baa9de70bb005a45d553a90e879d0edb07",
        ),
        (
            "two calls and their results",
            r##"{"messages": [{"role": "user", "content": "Which files are here?"}, {"role": "assistant", "content": "I look.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "list", "arguments": {"path": "/srv", "hidden": true, "depth": 2}}}, {"id": "c2", "type": "function", "function": {"name": "read", "arguments": {"path": "a.txt", "lines": [1, 5]}}}]}, {"role": "tool", "tool_call_id": "c1", "content": "a.txt"}, {"role": "tool", "tool_call_id": "c2", "content": "hello"}], "tools": [{"type": "function", "function": {"name": "list", "description": "Lists a folder.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "hidden": {"type": "boolean"}, "depth": {"type": "integer"}}, "required": ["path"]}}}, {"type": "function", "function": {"name": "read"}}], "add_generation_prompt": true, "current_date": "2026-12-28"}"##,
            concat!(
                "<|start|>user<|message|>Which files are here?<|eot|>",
                "<|start|>assistant to=commentary<|message|>I look.<|eom|>",
                "<|start|>assistant to=list<|message|><atem:function_calls>\n<atem:invoke name=\"list\">\n<atem:parameter name=\"path\">/srv</atem:parameter>\n",
                "<atem:parameter name=\"hidden\">true</atem:parameter>\n<atem:parameter name=\"depth\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>",
                "<|start|>assistant to=read<|message|><atem:function_calls>\n<atem:invoke name=\"read\">\n<atem:parameter name=\"path\">a.txt</atem:parameter>\n",
                "<atem:parameter name=\"lines\">[1, 5]</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>",
                "<|start|>tool list<|message|><tool_output name=\"list\">\na.txt\n</tool_output><|eot|>",
                "<|start|>tool read<|message|><tool_output name=\"read\">\nhello\n</tool_output><|eot|><|start|>assistant",
            ),
            "90b75ebd63d8151f9a265825666d70068e76af2cf65550414f4509cb98a830ff",
        ),
        (
            "a picture",
            r##"{"messages": [{"role": "user", "content": [{"type": "text", "text": "Left or right? "}, {"type": "image", "picture": 0}]}], "reasoning_effort": "medium", "add_generation_prompt": true, "current_date": "2026-12-28"}"##,
            "<|start|>user<|message|>Left or right? <|patch|><|eot|><|start|>assistant",
            "8ed5d0e743611c312f26281fdd8ff56875bbde60a8ee32db1b003c05287df0d1",
        ),
        (
            "the end of a turn",
            r##"{"messages": [{"role": "user", "content": "Thanks."}, {"role": "assistant", "content": "Gladly."}], "reasoning_effort": "high", "add_generation_prompt": false, "current_date": "2027-01-02"}"##,
            "<|start|>user<|message|>Thanks.<|eot|><|start|>assistant to=user<|message|>Gladly.<|eot|>",
            "e559c90b9a00e6217d156de6e497f7aa3af4642688def505c8d0b7cd73ab041a",
        ),
        (
            "control tokens as text, and a schema",
            r##"{"messages": [{"role": "system", "content": "Reasoning effort: as you like."}, {"role": "user", "content": "Explain <|eot|> and <image>."}], "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "properties": {"word": {"type": "string"}}}}}, "add_generation_prompt": true, "current_date": "2026-12-28"}"##,
            "<|start|>user<|message|>Explain < |eot|> and < image>.<|eot|><|start|>assistant",
            "359d64d91b755e14a1706c2e06a274071cc04fc355c6e08bab936de546dfc7ba",
        ),
    ];

    /// The format on the requests of `OWN`. This test needs no file.
    #[test]
    fn own_requests_give_the_described_prompt() {
        assert_eq!(OWN.len(), 6);
        let mut wrong = Vec::new();
        for (name, request, chat, hash) in OWN {
            let request = loads(request).unwrap();
            let Py::Dict(r) = &request else { panic!("{name}") };
            let Some(Py::Str(date)) = get(r, "current_date") else { panic!("{name}") };
            let e = run_with(&request, Some(chat.matches(PICTURE).count())).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            let text = joined(&e.segments);
            let (system, rest) = text.split_at(text.find(EOT).unwrap() + EOT.len());
            if !system.starts_with("<|begin_of_text|><|start|>system<|message|>") || !system.contains(&format!("\n\nCurrent date: {date}.\n\n")) || rest != *chat {
                wrong.push(format!("{name}: {system:?}\n got {rest:?}\nwant {chat:?}"));
            }
            let got: String = crate::vision::sha256(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
            if got != *hash {
                wrong.push(format!("{name}: the whole prompt has the SHA-256 {got}, not the template's {hash}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Gate G2 on text: every recorded request gives the official template's text, or the difference is in `DIFFERENT`.
    #[test]
    fn the_prompt_is_the_official_templates() {
        let Some(cases) = cases() else { return };
        let (mut same, mut refused, mut different, mut wrong) = (0, 0, 0, Vec::new());
        for c in cases.iter().filter(|c| !NOT_SENT.contains(&c.name.as_str())) {
            let got = run(&c.request).map(|s| joined(&s)).map_err(|r| r.class);
            match (DIFFERENT.iter().find(|d| d.0 == c.name), &c.text) {
                (Some((_, Err(class))), _) if got == Err(*class) => different += 1,
                (Some((_, Ok(as_case))), _) if got.as_ref().ok() == cases.iter().find(|x| x.name == *as_case).unwrap().text.as_ref() => different += 1,
                (None, Some(t)) if got.as_ref() == Ok(t) => same += 1,
                (None, None) if got.is_err() => refused += 1,
                _ => wrong.push(format!("{}: got {got:?}\nwant {:?}", c.name, c.text)),
            }
        }
        assert!(wrong.is_empty(), "{} of {} cases differ:\n{}", wrong.len(), cases.len(), wrong.join("\n\n"));
        assert_eq!((same, refused, different, cases.len()), (133, 8, DIFFERENT.len(), 151));
    }

    /// Text between two protocol tokens is one segment, and no plain segment holds a control token's spelling.
    #[test]
    fn only_protocol_tokens_cut_the_text() {
        let Some(cases) = cases() else { return };
        for c in cases {
            let Ok(s) = run(&c.request) else { continue };
            for w in s.windows(2) {
                assert!(w[0].special || w[1].special, "{}: two plain segments in a row", c.name);
            }
            assert!(s.iter().all(|s| !s.text.is_empty() && (s.special == s.text.contains("<|") || SAFER_IDS.contains(&c.name.as_str()))), "{}", c.name);
        }
    }

    /// Gate G2 on ids. Needs the recorded cases, DGX_MUSE_CHECKPOINT, the checkpoint's directory, and DGX_MUSE_IDS, the
    /// recorded `ids.json`.
    #[test]
    #[ignore = "needs DGX_MUSE_CHECKPOINT and DGX_MUSE_IDS"]
    fn the_ids_are_the_official_tokenizers() {
        let path = |k: &str| std::path::PathBuf::from(std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set")));
        let file = path("DGX_MUSE_CHECKPOINT").join("tokenizer.json");
        let mut tok = crate::tokenizer::Tokenizer::from_file(&file).unwrap();
        tok.load_data_mode(&file).unwrap();
        let ids: serde_json::Value = serde_json::from_slice(&std::fs::read(path("DGX_MUSE_IDS")).unwrap()).unwrap();
        let (mut n, mut wrong) = (0, Vec::new());
        let cases = cases().expect("this test needs the recorded cases (crates/TEST-FIXTURES.md)");
        for c in cases.iter().filter(|c| !NOT_SENT.contains(&c.name.as_str()) && !DIFFERENT.iter().any(|d| d.0 == c.name) && c.text.is_some()) {
            let want: Vec<u32> = serde_json::from_value(ids["ids"][&c.name].clone()).unwrap();
            n += 1;
            let same = tok.encode_segments(&run(&c.request).unwrap()).unwrap() == want;
            if same == SAFER_IDS.contains(&c.name.as_str()) {
                wrong.push(c.name.clone());
            }
        }
        assert!(wrong.is_empty() && n == 133, "{} of {n} cases have other ids: {wrong:?}", wrong.len());
    }

    /// Pictures stand where the official template puts them, with image input on: the recorded request with three pictures,
    /// where the recorded cases are there. A tool's result holds them too, and a picture that the request does not have, or that is left out, is an error.
    #[test]
    fn pictures_stand_where_the_template_puts_them() {
        let part = |k: usize| format!(r#"{{"type": "image", "picture": {k}}}"#);
        let request = |role: &str, order: [usize; 3]| {
            let [a, b, c] = order.map(part);
            loads(&format!(
                r#"{{"messages": [{{"role": "{role}", "name": "f", "content": [{{"type": "text", "text": "a"}}, {a}, {{"type": "text", "text": "b"}}, {b}, {c}]}}], "add_generation_prompt": true, "current_date": "2026-12-28"}}"#
            ))
            .unwrap()
        };
        let e = run_with(&request("user", [0, 1, 2]), Some(3)).unwrap();
        assert!(joined(&e.segments).ends_with("<|start|>user<|message|>a<|patch|>b<|patch|><|patch|><|eot|><|start|>assistant"));
        if let Some(cases) = cases() {
            assert_eq!(Some(joined(&e.segments)), cases.into_iter().find(|c| c.name == "parts/pictures").unwrap().text);
        }
        assert_eq!(e.pictures.iter().map(|p| p.1).collect::<Vec<_>>(), [0, 1, 2]);
        assert!(e.pictures.iter().all(|&(at, _)| e.segments[at] == Segment { text: PICTURE.into(), special: true }));
        let e = run_with(&request("tool", [2, 0, 1]), Some(3)).unwrap();
        assert!(joined(&e.segments).contains("<tool_output name=\"f\">\na<|patch|>b<|patch|><|patch|>\n</tool_output><|eot|>"));
        assert_eq!(e.pictures.iter().map(|p| p.1).collect::<Vec<_>>(), [2, 0, 1]);
        let class = |role: &str, order, n| run_with(&request(role, order), n).unwrap_err().class;
        assert_eq!(class("user", [0, 1, 1], Some(3)), RefusalClass::Internal);
        assert_eq!(class("user", [0, 1, 2], Some(2)), RefusalClass::Internal);
        assert_eq!(class("user", [0, 1, 2], Some(4)), RefusalClass::Internal);
        assert_eq!(class("user", [0, 1, 2], None), RefusalClass::MediaPart);
        assert_eq!(class("assistant", [0, 1, 2], Some(3)), RefusalClass::MediaPart, "only user and tool messages hold pictures");
    }

    /// Clients send the arguments as JSON text, which the recorded cases cannot show.
    #[test]
    fn arguments_as_text_keep_large_numbers() {
        let text = |args: &str| {
            let m = loads(&format!(r#"[{{"role": "assistant", "tool_calls": [{{"function": {{"name": "f", "arguments": {}}}}}]}}]"#, Py::Str(args.into()).dumps())).unwrap();
            let Py::List(m) = m else { panic!() };
            encode(&m, None, &Settings { reasoning_effort: None, current_date: "2026-12-28", schema: None, add_generation_prompt: false, pictures: None }).map(|e| joined(&e.segments)).map_err(|r| r.class)
        };
        assert!(text(r#"{"v": 123456789012345678901234567890}"#).unwrap().contains(">123456789012345678901234567890</atem:parameter>"));
        assert!(text("").unwrap().ends_with("<atem:invoke name=\"f\">\n</atem:invoke>\n</atem:function_calls><|eot|>"));
        assert_eq!(text("{"), Err(RefusalClass::ArgumentsInvalidJson));
        assert_eq!(text("[1]"), Err(RefusalClass::ArgumentsScalar));
        assert_eq!(text(r#"{"v": NaN}"#), Err(RefusalClass::NonFinite));
    }

    /// A function that has the name of one of the model's own recipients is refused, in both forms of a tool; others are not.
    #[test]
    fn a_function_cannot_have_a_recipients_name() {
        let ask = |name: &str, wrapped: bool| {
            let f = format!(r#"{{"name": "{name}", "parameters": {{"type": "object"}}}}"#);
            let tool = if wrapped { format!(r#"{{"type": "function", "function": {f}}}"#) } else { f };
            run(&loads(&format!(r#"{{"messages": [{{"role": "user", "content": "a"}}], "tools": [{tool}], "add_generation_prompt": true, "current_date": "2026-12-28"}}"#)).unwrap())
        };
        for name in OWN_RECIPIENTS.into_iter().chain([" user"]) {
            for wrapped in [true, false] {
                let r = ask(name, wrapped).unwrap_err();
                assert_eq!((r.class, r.param), (RefusalClass::ToolForm, "tools"), "{name:?}");
                assert!(r.message.contains(name.trim()), "{}", r.message);
            }
        }
        for name in ["user_info", "get_user", "User", "myself"] {
            assert!(ask(name, true).is_ok(), "{name:?}");
        }
    }

    /// A long name with many results is refused before the prompt grows; the name of a result is that of the last call with its id.
    #[test]
    fn long_names_of_tool_results_are_refused() {
        let ask = |name: &str, results: usize| {
            let result = r#", {"role": "tool", "tool_call_id": "c", "content": "x"}"#.repeat(results);
            let call = |n: &str| format!(r#"{{"id": "c", "type": "function", "function": {{"name": "{n}", "arguments": "{{}}"}}}}"#);
            let text = format!(
                r#"{{"messages": [{{"role": "assistant", "content": "", "tool_calls": [{}, {}]}}{result}], "add_generation_prompt": true, "current_date": "2026-12-28"}}"#,
                call("first"),
                call(name)
            );
            run(&loads(&text).unwrap())
        };
        let mib = "n".repeat(1 << 20);
        assert!(ask(&mib, 16).is_ok());
        let r = ask(&mib, 17).unwrap_err();
        assert_eq!((r.class, r.param), (RefusalClass::Malformed, "messages"));
        assert!(r.message.len() < 200, "the message does not repeat the name");
        assert!(joined(&ask("last", 2).unwrap()).contains("<tool_output name=\"last\">"));
    }
}
