//! OpenAI Responses API: `POST /v1/responses` (with `stream: true` as SSE),
//! stateless, beside the chat API in [`crate::api`] and the Anthropic API in
//! [`crate::anthropic`].
//!
//! A request is translated into the OpenAI chat form and goes through the
//! same path as `/v1/chat/completions` ([`crate::api::submit_chat`]: template,
//! sampling, tool-call grammar, engine, [`crate::parser::StreamParser`]); the
//! parsed output is translated back into output items. The translation:
//!
//! * `instructions` becomes the system message. `input` is a string (one user
//!   message) or a list of items:
//!   - `message` items (an item with a `role` and no `type` is one). `user`
//!     content becomes a user message. `system` and `developer` content
//!     before any turn joins the system message; a later one becomes a user
//!     message in place, because the chat template takes a system message
//!     only first. `assistant` content becomes assistant text. Text parts are
//!     `input_text`, `output_text` (and `text`); an `input_image` or
//!     `input_file` part is replaced by the note [`crate::api::omitted`]
//!     writes, as on the chat and Anthropic routes, because the model is served
//!     text-only. A video or audio part is not read: in a function call output
//!     it becomes a note, in a message it is a 400. Parts are joined by a blank
//!     line. With image input on (`--vision`, [`crate::vision`]), an
//!     `input_image` in a user message or a function call output whose
//!     `image_url` is a `data:` URI is kept as an image instead (a remote URL
//!     or a `file_id` is a 400). Without an engine that takes pictures such a
//!     request is answered 501, else the pictures are read.
//!   - `function_call` items (`call_id`, `name`, `arguments`) become tool
//!     calls of the assistant turn; `function_call_output` items become
//!     `tool` messages.
//!   - `reasoning` items become the assistant turn's `reasoning_content`
//!     (their `content` text, else their `summary` text), which the template
//!     renders inside `<think>`.
//!
//!   Consecutive reasoning, assistant message and function-call items form
//!   one assistant turn. The input must not end with an assistant turn
//!   (prefill is not supported).
//! * `tools` of type `function` (the flat Responses shape: `name`,
//!   `description`, `parameters`) become chat function tools; `strict` is
//!   accepted and not enforced (a forced `tool_choice` is). A tool of any
//!   other type is left out of the prompt, with a warning in the log, as on
//!   `/v1/messages`. `tool_choice` `auto`, `none`, `required` and
//!   `{"type": "function", "name": ...}` map to their chat forms.
//!   `parallel_tool_calls` passes through to the chat body.
//! * `reasoning.effort` maps through [`crate::api::template_effort`], as the
//!   chat `reasoning_effort` does: an effort turns thinking on, `none` turns
//!   it off, and without one the server default applies.
//!   `reasoning.summary` is ignored.
//! * `text.format` `json_schema` and `json_object` become the chat
//!   `response_format`; `text` is the default.
//! * `max_output_tokens` becomes `max_tokens`, cut to the room left in the
//!   context; `temperature` and `top_p` pass through. `metadata` is echoed.
//!   `user`, `truncation`, `service_tier`, `prompt_cache_key`,
//!   `stream_options` and other fields are ignored.
//!
//! Differences from OpenAI's hosted API:
//!
//! * Nothing is stored. `previous_response_id`, `conversation`, `prompt`
//!   (a stored prompt template), `item_reference` input items, `store: true`
//!   and `background: true` are rejected with HTTP 400; `store` is echoed as
//!   false. A request that omits `store` is served.
//! * `include` accepts only `reasoning.encrypted_content`. The server has no
//!   key, so a reasoning item's `encrypted_content` is the reasoning text in
//!   plain form behind the prefix [`PLAIN_REASONING_PREFIX`]; sent back, it
//!   restores the reasoning when the item has no `content` or `summary` text.
//!   Content with any other prefix (another server's ciphertext) is ignored.
//! * Reasoning comes back as the model's own text, not a summary: a
//!   `reasoning` item with `summary: []` and `content: [{"type":
//!   "reasoning_text", ...}]`, streamed as `response.reasoning_text.delta`
//!   and `.done` (the event shape for open-weight models), never as
//!   `response.reasoning_summary_text.*`.
//! * Tool calls are parsed when they close, so a streamed call arrives whole:
//!   `response.output_item.added`, one `response.function_call_arguments.delta`
//!   with all the arguments, `.done`, `response.output_item.done`.
//! * The functions inside a `namespace` tool whose name starts with `mcp__` are offered to the model under joined names
//!   ([`Namespaced`]); other namespaces are left out of the prompt. The calls carry
//!   the function's own `name` and its `namespace`, and are read back that way from `input`.
//! * `usage.input_tokens_details.cached_tokens` is the prefix/turn cache hit length. `reasoning_tokens`
//!   counts the generated tokens before `</think>`.
//! * Errors use the chat route's envelope `{"error": {"message", "type",
//!   "param", "code"}}`. An engine error during a stream ends it with
//!   `response.failed` (status `failed`, `error.code` `server_error`).
//! * Hosted tools (web search, file search, computer use, MCP, custom
//!   grammar tools) and the `output_text` convenience field are absent.
//!
//! Stream events, each an SSE frame whose `event:` name equals the data's
//! `type`, with a `sequence_number` counting from 0: `response.created`,
//! `response.in_progress`; per item `response.output_item.added`, then for a
//! reasoning or message item `response.content_part.added`, its deltas
//! (`response.reasoning_text.delta` or `response.output_text.delta`), its
//! `.done`, `response.content_part.done`, and for a function call the
//! arguments events above; then `response.output_item.done`; last
//! `response.completed` or `response.incomplete` (with usage), or
//! `response.failed`. SSE comments keep an idle connection open.
//!
//! The output holds, in order: a reasoning item (when the model reasoned), a
//! message item (when it wrote text, or when it produced neither text nor a
//! call), and a function-call item per call. The response is `incomplete`
//! with `incomplete_details.reason` `max_output_tokens` when the length limit
//! ended generation. Any `model` is served by the loaded model and echoed.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

use crate::api::{ApiError, AppState, CONTEXT_LENGTH_EXCEEDED, ChatFormat, ChatPrep, ChatRun, LeadBreaks, LeftOut, Outcome, ToolChoice, audio_or_video, check_no_audio_or_video, drive, listed, now, omitted, random_hex, render_chat, request_effort, submit_chat, until_closed};
use crate::engine::FinishReason;
#[cfg(not(dgx_muse))]
use crate::parser::{Delta, ParsedCall, StreamParser};
#[cfg(dgx_muse)]
use crate::parser::{Delta, ParsedCall};
#[cfg(dgx_muse)]
use crate::parser_muse::StreamParser;
use crate::vision::{self, ContentPiece};

// The request body limit is router-wide: api::ServerConfig::max_body_bytes (default 64 MiB, DGX_MAX_BODY_BYTES).

/// Prefix of the `encrypted_content` this server writes: the reasoning text
/// follows in plain form (the server has no key to encrypt with).
pub const PLAIN_REASONING_PREFIX: &str = "dgxer-plaintext:";

/// The `include` values this server honours.
const SUPPORTED_INCLUDES: [&str; 1] = ["reasoning.encrypted_content"];

/// Interval of SSE comments on a stream, which keep a client's idle timer
/// from firing during a long prefill or a long tool call (tool calls are sent
/// whole when they close).
/// `DGX_SSE_PING_S` seconds, default 10 ([`crate::api::sse_ping`]).
fn keep_alive_every() -> Duration {
    crate::api::sse_ping()
}

type Result<T> = std::result::Result<T, ApiError>;

fn bad(message: impl Into<String>, param: &str) -> ApiError {
    ApiError::bad_param(message, param)
}

fn parse_body(body: &Bytes) -> Result<Map<String, Value>> {
    match serde_json::from_slice::<Value>(body) {
        Ok(Value::Object(o)) => Ok(o),
        Ok(_) => Err(ApiError::bad("The request body must be a JSON object.")),
        Err(e) => Err(ApiError::bad(format!("The request body is not valid JSON: {e}"))),
    }
}

fn is_set(req: &Map<String, Value>, key: &str) -> bool {
    req.get(key).is_some_and(|v| !v.is_null())
}

/// Rejects what a stateless server cannot do.
fn reject_unsupported(req: &Map<String, Value>) -> Result<()> {
    if is_set(req, "previous_response_id") {
        return Err(bad("previous_response_id is not supported: this server stores no responses; send the whole conversation in `input`", "previous_response_id"));
    }
    if is_set(req, "conversation") {
        return Err(bad("conversation is not supported: this server stores no conversations; send the whole conversation in `input`", "conversation"));
    }
    if is_set(req, "prompt") {
        return Err(bad("prompt (a stored prompt template) is not supported: this server stores no prompts", "prompt"));
    }
    if req.get("store").and_then(Value::as_bool) == Some(true) {
        return Err(bad("store=true is not supported: this server stores no responses; set store to false", "store"));
    }
    if req.get("background").and_then(Value::as_bool) == Some(true) {
        return Err(bad("background=true is not supported: this server runs no background responses", "background"));
    }
    match req.get("include") {
        None | Some(Value::Null) => {}
        Some(Value::Array(a)) => {
            for v in a {
                match v.as_str() {
                    Some(s) if SUPPORTED_INCLUDES.contains(&s) => {}
                    _ => return Err(bad(format!("include: {v} is not supported; this server supports {SUPPORTED_INCLUDES:?}"), "include")),
                }
            }
        }
        Some(_) => return Err(bad("include must be a list of strings", "include")),
    }
    Ok(())
}

fn wants_encrypted_reasoning(req: &Map<String, Value>) -> bool {
    req.get("include").and_then(Value::as_array).is_some_and(|a| a.iter().any(|v| v.as_str() == Some("reasoning.encrypted_content")))
}

// ── request translation ──────────────────────────────────────────────────────

/// The text of a content value (a string or a list of parts); `at` names it
/// in errors. Pictures and files become [`omitted`] notes; `assistant` content
/// also takes `refusal` parts and no media. `images`: the server's image input is on, which the notes say.
fn parts_text(content: &Value, at: &str, assistant: bool, images: bool) -> Result<String> {
    match parts_content(content, at, assistant, images, false)? {
        Value::String(s) => Ok(s),
        v => Ok(v.to_string()), // unreachable: without vision the content is text
    }
}

/// [`parts_text`] as a chat content value. `images`: the server's image input is
/// on. With `keep` too, an `input_image` part is kept as a chat image part, and a content
/// list holding one becomes a chat part list ([`vision::join_pieces`]); its
/// `image_url` must be a `data:` URI, and a `file_id` is a 400 (no stored files).
fn parts_content(content: &Value, at: &str, assistant: bool, images: bool, keep: bool) -> Result<Value> {
    match content {
        Value::String(s) => Ok(Value::String(s.clone())),
        Value::Array(parts) => {
            let mut out = Vec::with_capacity(parts.len());
            for (j, p) in parts.iter().enumerate() {
                // Only a function call output still holds video or audio here: [`chat_messages`] has refused it in
                // a message.
                if let Some(kind) = audio_or_video(p) {
                    out.push(ContentPiece::Text(omitted(kind, images)));
                    continue;
                }
                let ty = p.get("type").and_then(Value::as_str).unwrap_or("");
                match (ty, assistant) {
                    ("input_text" | "output_text" | "text", _) => {
                        let t = p.get("text").and_then(Value::as_str).ok_or_else(|| bad(format!("{at}.{j}.text: Field required"), "input"))?;
                        out.push(ContentPiece::Text(t.to_string()));
                    }
                    ("refusal", true) => out.push(ContentPiece::Text(p.get("refusal").and_then(Value::as_str).unwrap_or_default().to_string())),
                    ("input_image", false) if images && keep => out.push(ContentPiece::Image(input_image(p, &format!("{at}.{j}"))?)),
                    ("input_image", false) => out.push(ContentPiece::Text(omitted("image", images))),
                    ("input_file", false) => out.push(ContentPiece::Text(omitted("file", images))),
                    (t, _) => return Err(bad(format!("{at}.{j}: unsupported content part type '{t}'"), "input")),
                }
            }
            Ok(vision::join_pieces("", out))
        }
        _ => Err(bad(format!("{at}: must be a string or a list of content parts"), "input")),
    }
}

/// An `input_image` part as a chat image part (vision on).
fn input_image(p: &Value, at: &str) -> Result<Value> {
    let url = match p.get("image_url") {
        Some(Value::String(u)) => Some(u.as_str()),
        Some(Value::Object(o)) => o.get("url").and_then(Value::as_str),
        _ => None,
    };
    match url {
        Some(u) => {
            vision::check_inline(u).map_err(|e| bad(format!("{at}.image_url: {e}"), "input"))?;
            Ok(vision::image_url_part(u))
        }
        None if p.get("file_id").is_some_and(|f| !f.is_null()) => Err(bad(
            format!("{at}.file_id: file_id is not supported: this server stores no files; send the image inline as image_url, a data:image/<type>;base64,<data> URI"),
            "input",
        )),
        None => Err(bad(format!("{at}.image_url: Field required"), "input")),
    }
}

/// A system or developer message: joins the system message while no turn
/// precedes it, else becomes a user message in place (the chat template
/// takes a system message only first).
fn push_system(out: &mut Vec<Value>, text: String) {
    if text.is_empty() {
    } else if out.iter().all(|m| m["role"] == "system") {
        match out.first_mut() {
            Some(m) => m["content"] = json!(format!("{}\n\n{text}", m["content"].as_str().unwrap_or_default())),
            None => out.push(json!({"role": "system", "content": text})),
        }
    } else {
        out.push(json!({"role": "user", "content": text}));
    }
}

/// The reasoning text of an input `reasoning` item: its `content` text, else
/// its `summary` text, else this server's plain `encrypted_content`.
fn input_reasoning(obj: &Map<String, Value>) -> Option<String> {
    let texts = |k: &str| -> Vec<String> {
        obj.get(k)
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).map(str::to_string).collect())
            .unwrap_or_default()
    };
    let mut parts = texts("content");
    if parts.is_empty() {
        parts = texts("summary");
    }
    if !parts.is_empty() {
        return Some(parts.join("\n\n"));
    }
    obj.get("encrypted_content")
        .and_then(Value::as_str)
        .and_then(|s| s.strip_prefix(PLAIN_REASONING_PREFIX))
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// The assistant turn being assembled from consecutive reasoning, assistant
/// message and function-call items.
#[derive(Default)]
struct AssistantTurn {
    text: Vec<String>,
    reasoning: Vec<String>,
    calls: Vec<Value>,
}

impl AssistantTurn {
    fn flush(&mut self, out: &mut Vec<Value>) {
        if self.text.is_empty() && self.reasoning.is_empty() && self.calls.is_empty() {
            return;
        }
        let mut m = json!({"role": "assistant", "content": self.text.join("\n\n")});
        if !self.reasoning.is_empty() {
            m["reasoning_content"] = json!(self.reasoning.join("\n\n"));
        }
        if !self.calls.is_empty() {
            m["tool_calls"] = Value::Array(std::mem::take(&mut self.calls));
        }
        out.push(m);
        *self = Self::default();
    }
}

/// What the request's function call outputs lose ([`LeftOut`]).
fn left_out_of_tool_results(req: &Map<String, Value>, images: bool) -> LeftOut {
    let mut left_out = LeftOut::default();
    for item in listed(req.get("input")).filter(|i| i.get("type").and_then(Value::as_str) == Some("function_call_output")) {
        listed(item.get("output")).for_each(|p| left_out.count(p, images));
    }
    left_out
}

/// `instructions` and `input` as OpenAI chat messages. With `vision` (the
/// server's image input), `input_image` parts of user messages and function
/// call outputs become chat image parts instead of notes.
fn chat_messages(req: &Map<String, Value>, images: bool, names: &Namespaced) -> Result<Vec<Value>> {
    let mut out: Vec<Value> = Vec::new();
    match req.get("instructions") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => push_system(&mut out, s.clone()),
        Some(_) => return Err(bad("instructions must be a string", "instructions")),
    }
    let items = match req.get("input") {
        None | Some(Value::Null) => return Err(bad("input is required", "input")),
        Some(Value::String(s)) => {
            out.push(json!({"role": "user", "content": s}));
            return Ok(out);
        }
        Some(Value::Array(items)) => items,
        Some(_) => return Err(bad("input must be a string or a list of items", "input")),
    };
    if items.is_empty() {
        return Err(bad("input must not be empty", "input"));
    }
    let mut turn = AssistantTurn::default();
    for (i, item) in items.iter().enumerate() {
        let at = format!("input.{i}");
        let Some(obj) = item.as_object() else {
            return Err(bad(format!("{at}: must be an object"), "input"));
        };
        let ty = match obj.get("type").and_then(Value::as_str) {
            Some(t) => t,
            None if obj.contains_key("role") => "message",
            None => return Err(bad(format!("{at}.type: Field required"), "input")),
        };
        match ty {
            "message" => {
                let role = obj.get("role").and_then(Value::as_str).unwrap_or("");
                let content = obj.get("content").unwrap_or(&Value::Null);
                let content_at = format!("{at}.content");
                check_no_audio_or_video(Some(content), &content_at, images).map_err(|e| bad(e, "input"))?;
                match role {
                    "user" => {
                        turn.flush(&mut out);
                        out.push(json!({"role": "user", "content": parts_content(content, &content_at, false, images, true)?}));
                    }
                    "system" | "developer" => {
                        turn.flush(&mut out);
                        let text = parts_text(content, &content_at, false, images)?;
                        push_system(&mut out, text);
                    }
                    "assistant" => turn.text.push(parts_text(content, &content_at, true, images)?),
                    r => return Err(bad(format!("{at}.role: must be 'user', 'assistant', 'system' or 'developer', got '{r}'"), "input")),
                }
            }
            "function_call" => {
                let name = obj.get("name").and_then(Value::as_str).ok_or_else(|| bad(format!("{at}.name: Field required"), "input"))?;
                let call_id = obj.get("call_id").and_then(Value::as_str).ok_or_else(|| bad(format!("{at}.call_id: Field required"), "input"))?;
                let arguments = match obj.get("arguments") {
                    None | Some(Value::Null) => "{}".to_string(),
                    Some(Value::String(s)) => s.clone(),
                    Some(v @ Value::Object(_)) => v.to_string(),
                    Some(_) => return Err(bad(format!("{at}.arguments: must be a JSON string"), "input")),
                };
                turn.calls.push(json!({"id": call_id, "type": "function", "function": {"name": names.known_as(obj, name), "arguments": arguments}}));
            }
            "function_call_output" => {
                turn.flush(&mut out);
                let call_id = obj.get("call_id").and_then(Value::as_str).ok_or_else(|| bad(format!("{at}.call_id: Field required"), "input"))?;
                let text = match obj.get("output") {
                    Some(v @ (Value::String(_) | Value::Array(_))) => parts_content(v, &format!("{at}.output"), false, images, true)?,
                    _ => return Err(bad(format!("{at}.output: must be a string or a list of content parts"), "input")),
                };
                out.push(json!({"role": "tool", "tool_call_id": call_id, "content": text}));
            }
            "reasoning" => {
                if let Some(r) = input_reasoning(obj) {
                    turn.reasoning.push(r);
                }
            }
            "item_reference" => return Err(bad(format!("{at}: item_reference is not supported: this server stores no items"), "input")),
            // An item that only the hosted API or another tool of the client writes. A conversation that began there goes on
            // here: a call and its result become their notes.
            t if t.ends_with("_call") => turn.text.push(omitted(t, images)),
            t if t.ends_with("_call_output") => {
                turn.flush(&mut out);
                out.push(json!({"role": "user", "content": omitted(t, images)}));
            }
            t => return Err(bad(format!("{at}: unsupported input item type '{t}'"), "input")),
        }
    }
    if !turn.text.is_empty() || !turn.calls.is_empty() {
        return Err(bad("input: the last item must not be assistant output (assistant prefill is not supported); send a user message or a function_call_output after it", "input"));
    }
    // A trailing reasoning item alone is dropped.
    Ok(out)
}

/// The namespaces whose functions the model gets: Codex names the tools of an MCP server this way. Its own groups, such as those
/// for goals, stay out of the prompt, as before, and are named in the log.
const MCP_NAMESPACE: &str = "mcp__";

/// The namespace that a request may write for its functions outside every namespace.
const DEFAULT_NAMESPACE: &str = "functions";

/// The most bytes of all names of a request's namespaces' functions, each counted with its namespace.
const MAX_NAMES: usize = 128 << 10;

/// The functions of a request's `namespace` tools that are offered ([`MCP_NAMESPACE`]): in Codex, the tools of an MCP server. A model has one list of functions
/// and no namespaces, so each is offered to it under one joined name (`mcp__jira` and `search` give `mcp__jira__search`),
/// and a call of it goes back under its own name and namespace, as two fields.
#[derive(Default)]
struct Namespaced {
    /// By the name that the model knows.
    known: HashMap<String, Joined>,
    /// The name that the model knows, by namespace and own name.
    offered: HashMap<(String, String), String>,
}

struct Joined {
    namespace: String,
    name: String,
}

/// Whether the model gets the functions of the namespace tool `group`.
fn is_offered(group: &Value) -> bool {
    group.get("name").and_then(Value::as_str).is_some_and(|n| n.starts_with(MCP_NAMESPACE))
}

/// The name of a function tool, in the flat shape or in the nested chat shape.
fn tool_name(t: &Value) -> Option<&str> {
    t.get("name").or_else(|| t.get("function").and_then(|f| f.get("name"))).and_then(Value::as_str)
}

fn is_type(t: &Value, ty: &str) -> bool {
    t.get("type").and_then(Value::as_str).unwrap_or("function") == ty
}

impl Namespaced {
    /// An error when two different functions would get the same name: a call of it could belong to either.
    fn of(req: &Map<String, Value>) -> Result<Self> {
        let mut names = Namespaced::default();
        let plain: HashSet<&str> = listed(req.get("tools")).filter(|t| is_type(t, "function")).filter_map(tool_name).collect();
        let mut left = MAX_NAMES;
        for group in listed(req.get("tools")).filter(|t| is_type(t, "namespace") && is_offered(t)) {
            let namespace = group.get("name").and_then(Value::as_str).unwrap_or("");
            for name in listed(group.get("tools")).filter(|t| is_type(t, "function")).filter_map(tool_name) {
                // Each function carries its namespace's name, here and in the prompt.
                left = left
                    .checked_sub(namespace.len() + name.len())
                    .ok_or_else(|| bad(format!("tools: the names of the namespaces' functions, each with its namespace, are longer than {MAX_NAMES} bytes together; send fewer functions or shorter names"), "tools"))?;
                if names.find(namespace, name).is_some() {
                    continue;
                }
                let joined = join(namespace, name);
                let other = names.known.get(&joined).map(|n| format!("'{}' of namespace '{}'", n.name, n.namespace));
                if let Some(other) = other.or_else(|| plain.contains(joined.as_str()).then(|| format!("the function '{joined}'"))) {
                    return Err(bad(format!("tools: '{name}' of namespace '{namespace}' and {other} have the same name for the model, '{joined}'; rename one of them"), "tools"));
                }
                names.offered.insert((namespace.into(), name.into()), joined.clone());
                names.known.insert(joined, Joined { namespace: namespace.into(), name: name.into() });
            }
        }
        Ok(names)
    }

    /// The name that the model knows the function `name` of `namespace` by, when the request offers it.
    fn find(&self, namespace: &str, name: &str) -> Option<&String> {
        self.offered.get(&(namespace.to_string(), name.to_string()))
    }

    /// The name that the model knows the function `v` names by: `name`, joined with the `namespace` beside it if there is one.
    fn known_as(&self, v: &Map<String, Value>, name: &str) -> String {
        match v.get("namespace").and_then(Value::as_str) {
            Some(ns) => self.find(ns, name).cloned().unwrap_or_else(|| join(ns, name)),
            None => name.to_string(),
        }
    }

    /// The function's own name, for a name that the model wrote.
    fn own_name<'a>(&'a self, known: &'a str) -> &'a str {
        self.known.get(known).map_or(known, |n| &n.name)
    }

    /// A `function_call` item with its function's own name, and with its namespace if it has one.
    fn call(&self, id: &str, call_id: &str, known: &str, arguments: &str, status: &str) -> Value {
        let mut item = json!({"type": "function_call", "id": id, "call_id": call_id, "name": self.own_name(known), "arguments": arguments, "status": status});
        if let Some(n) = self.known.get(known) {
            item["namespace"] = json!(n.namespace);
        }
        item
    }
}

fn join(namespace: &str, name: &str) -> String {
    match namespace {
        "" | DEFAULT_NAMESPACE => name.to_string(),
        ns if ns.ends_with('_') || name.starts_with('_') => format!("{ns}{name}"),
        ns => format!("{ns}__{name}"),
    }
}

#[cfg(test)]
#[test]
fn joined_names() {
    for (namespace, name, joined) in [
        ("mcp__jira", "search", "mcp__jira__search"),
        ("mcp__jira__", "search", "mcp__jira__search"),
        ("crm", "_find", "crm_find"),
        ("functions", "shell", "shell"),
        ("", "shell", "shell"),
    ] {
        assert_eq!(join(namespace, name), joined);
    }
}

/// A forced function counts by its namespace and name together, not by the name that the model sees.
#[cfg(test)]
#[test]
fn a_choice_names_an_offered_pair() {
    let req = json!({"tools": [{"type": "namespace", "name": "mcp__a", "tools": [{"type": "function", "name": "b__c"}]}]});
    let names = Namespaced::of(req.as_object().unwrap()).ok().unwrap();
    let choice = |ns: Value, name: &str| chat_tool_choice(&json!({"type": "function", "namespace": ns, "name": name}), &[], &[], &names).ok().flatten().map(|c| c["function"]["name"].clone());
    assert_eq!(choice(json!("mcp__a"), "b__c"), Some(json!("mcp__a__b__c")));
    // joined they give the same text
    assert_eq!(choice(json!("mcp__a__b"), "c"), None);
    assert_eq!(choice(json!("x"), "y"), None);
    for ns in [json!("functions"), json!(""), Value::Null] {
        assert_eq!(choice(ns, "shell"), Some(json!("shell")));
    }
}

/// A function tool in chat form. `at`: its place in the request, for an error.
fn chat_function(t: &Value, at: &str) -> Result<Value> {
    // The flat Responses shape; the nested chat shape is accepted too.
    let f = match t.get("function") {
        Some(f @ Value::Object(_)) if t.get("name").is_none() => f,
        _ => t,
    };
    let name = f.get("name").and_then(Value::as_str).ok_or_else(|| bad(format!("{at}.name: Field required"), "tools"))?;
    let parameters = match f.get("parameters") {
        None | Some(Value::Null) => json!({"type": "object", "properties": {}}),
        Some(p @ Value::Object(_)) => p.clone(),
        Some(_) => return Err(bad(format!("{at}.parameters: must be a JSON schema object"), "tools")),
    };
    let mut func = json!({"name": name, "parameters": parameters});
    if let Some(d) = f.get("description").filter(|d| !d.is_null()) {
        func["description"] = d.clone();
    }
    Ok(func)
}

/// The functions of the namespace tool `group` in chat form. What the namespace says of itself, such as an MCP server's own
/// instructions, stands before the description of its first function. Tools in it that are no functions go to `dropped`.
/// `defer_loading` has no effect: this server has no tool search that could load a function later.
fn namespace_functions(group: &Value, at: &str, names: &Namespaced, dropped: &mut Vec<(String, String)>) -> Result<Vec<Value>> {
    let namespace = group.get("name").and_then(Value::as_str).unwrap_or("");
    // Codex writes this sentence when there is nothing to say.
    let nothing = format!("Tools in the {namespace} namespace.");
    let mut about = group.get("description").and_then(Value::as_str).map(str::trim).filter(|d| !d.is_empty() && *d != nothing);
    let (mut out, mut seen) = (Vec::<Value>::new(), HashSet::new());
    for (i, t) in listed(group.get("tools")).enumerate() {
        if !is_type(t, "function") {
            let ty = t.get("type").and_then(Value::as_str).unwrap_or("");
            dropped.push((ty.to_string(), tool_name(t).unwrap_or(ty).to_string()));
            continue;
        }
        let mut func = chat_function(t, &format!("{at}.tools.{i}"))?;
        let known = names.find(namespace, func["name"].as_str().unwrap_or(""));
        func["name"] = json!(known);
        if !seen.insert(known) {
            continue;
        }
        if let Some(a) = about.take() {
            func["description"] = json!(format!("{a}\n\n{}", func["description"].as_str().unwrap_or("")).trim_end());
        }
        out.push(json!({"type": "function", "function": func}));
    }
    if out.is_empty() {
        dropped.push(("namespace".into(), if namespace.is_empty() { "namespace" } else { namespace }.into()));
    }
    Ok(out)
}

/// The function tools in chat form, those of MCP namespaces under their joined names, and the tools left out because this
/// server does not run them: the type and the name of each (`web_search` and the like; Codex sends it beside its functions).
fn chat_tools(req: &Map<String, Value>, names: &Namespaced) -> Result<(Vec<Value>, Vec<(String, String)>)> {
    let tools = match req.get("tools") {
        None | Some(Value::Null) => return Ok((Vec::new(), Vec::new())),
        Some(Value::Array(t)) => t,
        Some(_) => return Err(bad("tools must be a list", "tools")),
    };
    let mut out = Vec::with_capacity(tools.len());
    let mut dropped = Vec::new();
    for (i, t) in tools.iter().enumerate() {
        let ty = match t.get("type") {
            None | Some(Value::Null) => "function",
            Some(Value::String(s)) => s.as_str(),
            Some(v) => return Err(bad(format!("tools.{i}.type: must be a string, got {v}"), "tools")),
        };
        if ty != "function" {
            // A function under a wrong type is a mistake to report, not a tool to leave out. Codex's `tool_search` has
            // `parameters` too, but no name.
            if t.get("function").is_some() || (t.get("parameters").is_some() && t.get("name").is_some()) {
                return Err(bad(format!("tools.{i}.type: a function tool has the type 'function', got '{ty}'"), "tools"));
            }
            if ty == "namespace" && is_offered(t) {
                out.extend(namespace_functions(t, &format!("tools.{i}"), names, &mut dropped)?);
                continue;
            }
            let name = t.get("name").and_then(Value::as_str).unwrap_or(ty);
            dropped.push((ty.to_string(), name.to_string()));
            continue;
        }
        #[cfg_attr(not(dgx_muse), allow(unused_mut))]
        let mut func = chat_function(t, &format!("tools.{i}"))?;
        // Muse's encoder refuses a deferred function: it must see the flag.
        #[cfg(dgx_muse)]
        {
            if let Some(d) = t.get("defer_loading").or_else(|| t.get("function").and_then(|f| f.get("defer_loading"))) {
                func["defer_loading"] = d.clone();
            }
        }
        out.push(json!({"type": "function", "function": func}));
    }
    Ok((out, dropped))
}

/// `tool_choice` in chat form. A choice that only left-out tools could satisfy (one of them by its type or name, or
/// `required` with no function tool left) becomes auto, as on `/v1/messages`.
fn chat_tool_choice(tc: &Value, tools: &[Value], dropped: &[(String, String)], names: &Namespaced) -> Result<Option<Value>> {
    match tc {
        Value::Null => Ok(None),
        Value::String(s) if s == "required" && tools.is_empty() && !dropped.is_empty() => Ok(Some(json!("auto"))),
        Value::String(s) if matches!(s.as_str(), "auto" | "none" | "required") => Ok(Some(json!(s))),
        Value::Object(o) if o.get("type").and_then(Value::as_str).is_some_and(|ty| ty != "function" && dropped.iter().any(|(t, _)| t == ty)) => Ok(Some(json!("auto"))),
        Value::Object(o) if o.get("type").and_then(Value::as_str) == Some("function") => {
            let name = o
                .get("name")
                .or_else(|| o.get("function").and_then(|f| f.get("name")))
                .and_then(Value::as_str)
                .ok_or_else(|| bad("tool_choice.name: Field required", "tool_choice"))?;
            // Two names that were not offered can join to one that was: the call of another function would be forced.
            let offered = |ns: &str| match ns {
                "" | DEFAULT_NAMESPACE => !names.known.contains_key(name),
                ns => names.find(ns, name).is_some(),
            };
            if let Some(ns) = o.get("namespace").and_then(Value::as_str)
                && !offered(ns)
            {
                return Err(bad(format!("tool_choice: the function '{name}' of the namespace '{ns}' is not in tools"), "tool_choice"));
            }
            Ok(Some(json!({"type": "function", "function": {"name": names.known_as(o, name)}})))
        }
        _ => Err(bad(format!("tool_choice must be \"auto\", \"none\", \"required\" or {{\"type\": \"function\", \"name\": ...}}, got {tc}"), "tool_choice")),
    }
}

/// The Responses request as an OpenAI chat request body for
/// [`crate::api::render_chat`] / [`crate::api::submit_chat`].
pub(crate) fn chat_body(req: &Map<String, Value>, model: ChatFormat, images: bool) -> Result<Value> {
    let mut body = Map::new();
    let names = Namespaced::of(req)?;
    body.insert("messages".into(), Value::Array(chat_messages(req, images, &names)?));
    let (tools, dropped) = chat_tools(req, &names)?;
    if !dropped.is_empty() {
        let names: Vec<&str> = dropped.iter().map(|(_, n)| n.as_str()).collect();
        eprintln!("dgx-server: warning: left out of the prompt, a tool this server does not run: {}", names.join(", "));
    }
    if let Some(tc) = req.get("tool_choice")
        && let Some(c) = chat_tool_choice(tc, &tools, &dropped, &names)? {
            body.insert("tool_choice".into(), c);
        }
    if !tools.is_empty() {
        body.insert("tools".into(), Value::Array(tools));
    }
    if let Some(p) = req.get("parallel_tool_calls").filter(|v| !v.is_null()) {
        body.insert("parallel_tool_calls".into(), p.clone());
    }

    let format = req.get("text").and_then(|t| t.get("format")).filter(|f| !f.is_null());
    if let Some(f) = format {
        match f.get("type").and_then(Value::as_str).unwrap_or("") {
            "text" => {}
            "json_object" => {
                body.insert("response_format".into(), json!({"type": "json_object"}));
            }
            "json_schema" => {
                let schema = f.get("schema").filter(|s| s.is_object()).ok_or_else(|| bad("text.format.schema: Field required", "text.format"))?;
                let name = f.get("name").and_then(Value::as_str).unwrap_or("output");
                body.insert("response_format".into(), json!({"type": "json_schema", "json_schema": {"name": name, "schema": schema}}));
            }
            t => return Err(bad(format!("text.format.type must be text, json_object or json_schema, got '{t}'"), "text.format")),
        }
    }

    let effort = match req.get("reasoning") {
        None | Some(Value::Null) => None,
        Some(Value::Object(r)) => match r.get("effort") {
            None | Some(Value::Null) => None,
            Some(e) => Some(request_effort(model, e).map_err(|accepted| bad(format!("reasoning.effort must be one of {accepted}, got {e}"), "reasoning.effort"))?),
        },
        Some(_) => return Err(bad("reasoning must be an object", "reasoning")),
    };
    if let Some(e) = effort {
        body.insert("reasoning_effort".into(), json!(e));
    }

    match req.get("max_output_tokens") {
        None | Some(Value::Null) => {}
        Some(v) if v.as_u64().is_some_and(|n| n >= 1) => {
            body.insert("max_tokens".into(), v.clone());
        }
        Some(v) => return Err(bad(format!("max_output_tokens must be an integer of at least 1, got {v}"), "max_output_tokens")),
    }
    for k in ["temperature", "top_p"] {
        if let Some(v) = req.get(k).filter(|v| !v.is_null()) {
            body.insert(k.into(), v.clone());
        }
    }
    left_out_of_tool_results(req, images).log();
    Ok(Value::Object(body))
}

// ── response translation ─────────────────────────────────────────────────────

/// Whether tool calls in the output are returned: not with tool_choice
/// none, and not when the request defines no tools.
fn emits_calls(prep: &ChatPrep) -> bool {
    !matches!(prep.tool_choice, ToolChoice::None) && !prep.tools.is_empty()
}

fn item_id(prefix: &str) -> String {
    format!("{prefix}_{}", random_hex())
}

fn reasoning_item(id: &str, text: &str, status: &str, encrypted: bool) -> Value {
    let mut v = json!({"type": "reasoning", "id": id, "summary": [], "content": [{"type": "reasoning_text", "text": text}], "status": status});
    if encrypted {
        v["encrypted_content"] = json!(format!("{PLAIN_REASONING_PREFIX}{text}"));
    }
    v
}

fn message_item(id: &str, text: &str, status: &str) -> Value {
    json!({"type": "message", "id": id, "status": status, "role": "assistant",
           "content": [{"type": "output_text", "text": text, "annotations": []}]})
}

fn call_item(id: &str, call_id: &str, c: &ParsedCall, names: &Namespaced) -> Value {
    names.call(id, call_id, &c.name, c.sent_arguments(), if c.cut { "incomplete" } else { "completed" })
}

/// The response status, `incomplete_details`, and the status of the last
/// output item.
fn final_status(out: &Outcome) -> (&'static str, Value, &'static str) {
    match out.finish {
        FinishReason::Length => ("incomplete", json!({"reason": "max_output_tokens"}), "incomplete"),
        _ => ("completed", Value::Null, "completed"),
    }
}

/// Muse: generated tokens before the first `<|eom|>` of a message to `self`; 0 without one.
#[cfg(dgx_muse)]
fn reasoning_tokens(st: &AppState, _thinking: bool, out: &Outcome) -> usize {
    crate::muse_server::reasoning_tokens(&st.qwen3, &st.tok, &out.token_ids)
}

/// Generated tokens before `</think>` (all of them when thinking never
/// closed); 0 with thinking off.
#[cfg(not(dgx_muse))]
fn reasoning_tokens(st: &AppState, thinking: bool, out: &Outcome) -> usize {
    if !thinking {
        return 0;
    }
    match st.tok.token_to_id("</think>") {
        Some(end) => out.token_ids.iter().position(|&t| t == end).unwrap_or(out.token_ids.len()),
        None => 0,
    }
}

fn usage(prompt_len: usize, cached: usize, output: usize, reasoning: usize) -> Value {
    json!({"input_tokens": prompt_len, "input_tokens_details": {"cached_tokens": cached},
           "output_tokens": output, "output_tokens_details": {"reasoning_tokens": reasoning},
           "total_tokens": prompt_len + output})
}

/// The response object's fields that do not depend on the output, in the
/// hosted API's order; [`response_obj`] fills in the rest.
fn response_base(req: &Map<String, Value>, id: &str, model: &str) -> Map<String, Value> {
    let get = |k: &str| req.get(k).cloned().unwrap_or(Value::Null);
    let or_default = |k: &str, d: Value| req.get(k).filter(|v| !v.is_null()).cloned().unwrap_or(d);
    let reasoning = req.get("reasoning").filter(|r| r.is_object());
    let field = |k: &str| reasoning.and_then(|r| r.get(k)).cloned().unwrap_or(Value::Null);
    let fields: Vec<(&str, Value)> = vec![
        ("id", json!(id)),
        ("object", json!("response")),
        ("created_at", json!(now())),
        ("status", json!("in_progress")),
        ("background", json!(false)),
        ("error", Value::Null),
        ("incomplete_details", Value::Null),
        ("instructions", get("instructions")),
        ("max_output_tokens", get("max_output_tokens")),
        ("model", json!(model)),
        ("output", json!([])),
        ("parallel_tool_calls", or_default("parallel_tool_calls", json!(true))),
        ("previous_response_id", Value::Null),
        ("reasoning", json!({"effort": field("effort"), "summary": field("summary")})),
        ("store", json!(false)),
        ("temperature", get("temperature")),
        ("text", or_default("text", json!({"format": {"type": "text"}}))),
        ("tool_choice", or_default("tool_choice", json!("auto"))),
        ("tools", or_default("tools", json!([]))),
        ("top_p", get("top_p")),
        ("truncation", or_default("truncation", json!("disabled"))),
        ("usage", Value::Null),
        ("metadata", or_default("metadata", json!({}))),
    ];
    fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

fn response_obj(base: &Map<String, Value>, status: &str, output: Vec<Value>, usage: Value, incomplete: Value, error: Value) -> Value {
    let mut r = base.clone();
    r.insert("status".into(), json!(status));
    r.insert("error".into(), error);
    r.insert("incomplete_details".into(), incomplete);
    r.insert("output".into(), Value::Array(output));
    r.insert("usage".into(), usage);
    Value::Object(r)
}

// ── /v1/responses ────────────────────────────────────────────────────────────

pub async fn create(State(st): State<Arc<AppState>>, headers: axum::http::HeaderMap, body: Bytes) -> Response {
    if let Err(e) = crate::api::require_json(&headers) {
        return e.into_response();
    }
    match create_inner(st, body).await {
        Ok(r) => r,
        Err(e) => e.into_response(),
    }
}

async fn create_inner(st: Arc<AppState>, body: Bytes) -> Result<Response> {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    let req = parse_body(&body)?;
    reject_unsupported(&req)?;
    let model = req.get("model").and_then(Value::as_str).unwrap_or(st.cfg.model_name.as_str()).to_string();
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let encrypted = wants_encrypted_reasoning(&req);
    // Rendering and tokenizing a long prompt takes seconds of CPU: on a blocking thread, not a runtime worker
    // (blocking thread). Its errors keep their HTTP status: no byte is sent before this returns.
    let st_b = st.clone();
    let turn = st.prep_turn(body.len()).await?;
    let (_here, left) = crate::intake::watch_client();
    let (run, req) = tokio::task::spawn_blocking(move || -> (Result<ChatRun>, Map<String, Value>) {
        let mut turn = turn;
        let st = st_b;
        let r = (|| {
            let cbody = chat_body(&req, st.cfg.chat_format, st.cfg.vision.enabled)?;
            let prep = render_chat(&st, &cbody, st.cfg.max_model_len)?;
            if prep.prompt.len() >= st.cfg.max_model_len {
                let e = bad(
                    format!("This model's maximum context length is {} tokens. However, your request has {} input tokens.", st.cfg.max_model_len, prep.prompt.len()),
                    "input",
                );
                return Err(ApiError { code: Some(CONTEXT_LENGTH_EXCEEDED), ..e });
            }
            submit_chat(&st, &cbody, prep, true, &mut turn, left)
        })();
        (r, req)
    })
    .await
    .map_err(crate::api::prep_join_error)?;
    let ChatRun { prep, handle, stops, opt, .. } = run?;
    let prompt_len = prep.prompt.len();
    let thinking = prep.thinking;
    let emit_calls = emits_calls(&prep);
    let base = response_base(&req, &item_id("resp"), &model);
    let names = crate::grammar::off_worker(|| Namespaced::of(&req))?;

    if !stream {
        let mut sp = StreamParser::new(opt);
        let out = drive(&st, handle, stops, |p| {
            match p.id {
                Some(i) => sp.push(&st.qwen3, &st.tok, i, &p.text),
                None => sp.push_text(&st.qwen3, &p.text),
            };
            true
        })
        .await;
        if let Some(e) = out.api_error() {
            return Err(e);
        }
        sp.finish(&st.qwen3, "");
        let parsed = sp.result();
        let (status, incomplete, last_status) = final_status(&out);
        let reasoning = parsed.reasoning.as_deref().and_then(|r| LeadBreaks::default().apply(r));
        let text = parsed.content.as_deref().and_then(|t| LeadBreaks::default().apply(&sp.indented(t)));
        let calls: Vec<ParsedCall> = if emit_calls { parsed.tool_calls.unwrap_or_default() } else { Vec::new() };
        let with_message = text.is_some() || calls.is_empty();
        let mut output = Vec::new();
        if let Some(r) = reasoning {
            // The reasoning item is last only when an empty message follows it.
            let s = if text.is_none() && calls.is_empty() { last_status } else { "completed" };
            output.push(reasoning_item(&item_id("rs"), &r, s, encrypted));
        }
        if with_message {
            let s = if calls.is_empty() { last_status } else { "completed" };
            output.push(message_item(&item_id("msg"), text.as_deref().unwrap_or(""), s));
        }
        output.extend(calls.iter().map(|c| call_item(&item_id("fc"), &item_id("call"), c, &names)));
        let u = usage(prompt_len, out.cached_tokens, out.completion_tokens, reasoning_tokens(&st, thinking, &out));
        return Ok(Json(response_obj(&base, status, output, u, incomplete, Value::Null)).into_response());
    }

    // The channel counts the bytes the client has not read; over the budget a send fails like a disconnect, after
    // one `response.failed` event (crate::stream_budget).
    let failed_base = base.clone();
    let (tx, rx) = crate::stream_budget::channel(
        crate::stream_budget::stream_budget_bytes(),
        crate::stream_budget::responses_terminal(move |msg| {
            response_obj(&failed_base, "failed", Vec::new(), Value::Null, Value::Null, json!({"code": "stream_budget_exceeded", "message": msg}))
        }),
    );
    let mut w = ItemWriter {
        tx,
        seq: 0,
        output: Vec::new(),
        open: None,
        think: LeadBreaks::default(),
        text: LeadBreaks::default(),
        emit_calls,
        encrypted,
        names,
        calls_sent: 0,
        message_sent: false,
        #[cfg(dgx_muse)]
        shown: handle.shown(),
    };
    #[cfg(dgx_muse)]
    w.shown.streams();
    let started = response_obj(&base, "in_progress", Vec::new(), Value::Null, Value::Null, Value::Null);
    w.send("response.created", json!({"response": started}));
    w.send("response.in_progress", json!({"response": started}));
    let st2 = st.clone();
    tokio::spawn(async move {
        let mut sp = StreamParser::new(opt);
        let mut alive = true;
        let watch = w.tx.clone();
        let generation = drive(&st2, handle, stops, |p| {
            if !alive || w.tx.is_closed() {
                alive = false;
                return false;
            }
            let d = match p.id {
                Some(i) => sp.push(&st2.qwen3, &st2.tok, i, &p.text),
                None => sp.push_text(&st2.qwen3, &p.text),
            };
            alive = w.delta(d);
            alive
        });
        let Some(out) = until_closed(&watch, generation).await else { return };
        drop(watch);
        if !alive || w.tx.is_closed() {
            return;
        }
        if let Some(e) = &out.error {
            let code = if out.bad_grammar { "invalid_prompt" } else { "server_error" };
            let failed = response_obj(&base, "failed", w.output.clone(), Value::Null, Value::Null, json!({"code": code, "message": e}));
            w.send("response.failed", json!({"response": failed}));
            return;
        }
        let d = sp.finish(&st2.qwen3, "");
        if !w.delta(d) {
            return;
        }
        let (status, incomplete, last_status) = final_status(&out);
        if !w.finish_items(last_status) {
            return;
        }
        let u = usage(prompt_len, out.cached_tokens, out.completion_tokens, reasoning_tokens(&st2, thinking, &out));
        let resp = response_obj(&base, status, w.output.clone(), u, incomplete, Value::Null);
        let name = if status == "incomplete" { "response.incomplete" } else { "response.completed" };
        w.send(name, json!({"response": resp}));
    });
    Ok(Sse::new(rx).keep_alive(KeepAlive::new().interval(keep_alive_every())).into_response())
}

#[derive(Clone, Copy, PartialEq)]
enum ItemKind {
    Reasoning,
    Message,
}

/// The reasoning or message item a stream is writing into.
struct OpenItem {
    kind: ItemKind,
    id: String,
    index: usize,
    text: String,
}

/// Turns parser deltas into Responses stream events: a reasoning or message
/// item stays open while deltas of its kind arrive; a tool call is one
/// function-call item with a single arguments delta. `output` collects the
/// finished items for the final response object.
struct ItemWriter {
    tx: crate::stream_budget::SseTx,
    seq: u64,
    output: Vec<Value>,
    open: Option<OpenItem>,
    think: LeadBreaks,
    text: LeadBreaks,
    emit_calls: bool,
    encrypted: bool,
    names: Namespaced,
    calls_sent: usize,
    message_sent: bool,
    #[cfg(dgx_muse)]
    shown: Arc<crate::engine::Shown>,
}

impl ItemWriter {
    /// Sends one event: `type` and `sequence_number`, then `fields`.
    fn send(&mut self, ty: &str, fields: Value) -> bool {
        let mut m = Map::new();
        m.insert("type".into(), json!(ty));
        m.insert("sequence_number".into(), json!(self.seq));
        if let Value::Object(f) = fields {
            m.extend(f);
        }
        self.seq += 1;
        self.tx.send_event(ty, Value::Object(m).to_string())
    }

    fn open_item(&mut self, kind: ItemKind) -> bool {
        let index = self.output.len();
        let (id, item, part) = match kind {
            ItemKind::Reasoning => {
                let id = item_id("rs");
                let item = json!({"type": "reasoning", "id": id, "summary": [], "content": [], "status": "in_progress"});
                (id, item, json!({"type": "reasoning_text", "text": ""}))
            }
            ItemKind::Message => {
                let id = item_id("msg");
                let item = json!({"type": "message", "id": id, "status": "in_progress", "role": "assistant", "content": []});
                (id, item, json!({"type": "output_text", "text": "", "annotations": []}))
            }
        };
        if kind == ItemKind::Message {
            self.message_sent = true;
        }
        self.open = Some(OpenItem { kind, id: id.clone(), index, text: String::new() });
        self.send("response.output_item.added", json!({"output_index": index, "item": item}))
            && self.send("response.content_part.added", json!({"item_id": id, "output_index": index, "content_index": 0, "part": part}))
    }

    /// Closes the open item, if any, with `status`.
    fn close(&mut self, status: &str) -> bool {
        let Some(o) = self.open.take() else { return true };
        let (done_name, part, item) = match o.kind {
            ItemKind::Reasoning => (
                "response.reasoning_text.done",
                json!({"type": "reasoning_text", "text": o.text}),
                reasoning_item(&o.id, &o.text, status, self.encrypted),
            ),
            ItemKind::Message => (
                "response.output_text.done",
                json!({"type": "output_text", "text": o.text, "annotations": []}),
                message_item(&o.id, &o.text, status),
            ),
        };
        let mut done = json!({"item_id": o.id, "output_index": o.index, "content_index": 0, "text": o.text});
        if o.kind == ItemKind::Message {
            done["logprobs"] = json!([]);
        }
        let ok = self.send(done_name, done)
            && self.send("response.content_part.done", json!({"item_id": o.id, "output_index": o.index, "content_index": 0, "part": part}))
            && self.send("response.output_item.done", json!({"output_index": o.index, "item": item}));
        self.output.push(item);
        ok
    }

    fn piece(&mut self, kind: ItemKind, s: String) -> bool {
        let same = matches!(&self.open, Some(o) if o.kind == kind);
        if !(same || self.close("completed") && self.open_item(kind)) {
            return false;
        }
        let Some(o) = self.open.as_mut() else { return false };
        o.text.push_str(&s);
        let (id, index) = (o.id.clone(), o.index);
        let name = match kind {
            ItemKind::Reasoning => "response.reasoning_text.delta",
            ItemKind::Message => "response.output_text.delta",
        };
        let mut data = json!({"item_id": id, "output_index": index, "content_index": 0, "delta": s});
        if kind == ItemKind::Message {
            data["logprobs"] = json!([]);
        }
        let sent = self.send(name, data);
        #[cfg(dgx_muse)]
        if sent {
            self.shown.text();
        }
        sent
    }

    fn call(&mut self, c: &ParsedCall) -> bool {
        let index = self.output.len();
        let id = item_id("fc");
        let call_id = item_id("call");
        let added = self.names.call(&id, &call_id, &c.name, "", "in_progress");
        let item = call_item(&id, &call_id, c, &self.names);
        let name = item["name"].clone();
        self.calls_sent += 1;
        let ok = self.send("response.output_item.added", json!({"output_index": index, "item": added}))
            && self.send("response.function_call_arguments.delta", json!({"item_id": id, "output_index": index, "delta": c.sent_arguments()}))
            && self.send("response.function_call_arguments.done", json!({"item_id": id, "output_index": index, "name": name, "arguments": c.sent_arguments()}))
            && self.send("response.output_item.done", json!({"output_index": index, "item": item}));
        #[cfg(dgx_muse)]
        if ok {
            self.shown.text();
        }
        self.output.push(item);
        ok
    }

    fn delta(&mut self, d: Delta) -> bool {
        if let Some(r) = d.reasoning.as_deref().and_then(|r| self.think.apply(r))
            && !self.piece(ItemKind::Reasoning, r) {
                return false;
            }
        if let Some(c) = d.content.as_deref().and_then(|c| self.text.apply(c))
            && !self.piece(ItemKind::Message, c) {
                return false;
            }
        if !self.emit_calls || d.tool_calls.is_empty() {
            return true;
        }
        if !self.close("completed") {
            return false;
        }
        d.tool_calls.iter().all(|c| self.call(c))
    }

    /// Ends the output: an empty message item when the model wrote neither
    /// text nor a call (as the non-streaming response has), then closes the
    /// open item with `status`.
    fn finish_items(&mut self, status: &str) -> bool {
        if !self.message_sent && self.calls_sent == 0 && !(self.close(status) && self.open_item(ItemKind::Message)) {
            return false;
        }
        self.close(status)
    }
}
