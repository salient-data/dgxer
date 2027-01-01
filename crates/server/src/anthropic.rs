//! Anthropic Messages API: `POST /v1/messages` (with `stream: true` as SSE)
//! and `POST /v1/messages/count_tokens`, beside the OpenAI API in [`crate::api`],
//! so that Claude Code runs against this server with `ANTHROPIC_BASE_URL`
//! alone.
//!
//! A request is translated into the OpenAI chat form and goes through the
//! same path as `/v1/chat/completions` ([`crate::api::submit_chat`]: template,
//! sampling, tool-call grammar, engine, [`crate::parser::StreamParser`]); the
//! parsed output is translated back into content blocks. The translation:
//!
//! * `system` (a string or text blocks, joined by a blank line) becomes the
//!   system message.
//! * User text blocks become a user message; each `tool_result` block becomes
//!   a `tool` message (text blocks joined, `is_error` prefixed with
//!   "Error: "). The model is served text-only: an image or document block,
//!   in a tool result or not, is replaced by a short note saying it was
//!   omitted, so that a conversation holding one stays usable. With image
//!   input on (`--vision`, [`crate::vision`]), an image block with a `base64`
//!   source (or a `url` source holding a `data:` URI) is kept as a chat image
//!   part instead; a remote `url` source or a `file` source is a 400. Such a
//!   request is counted by `count_tokens`; `/v1/messages` answers it 501 when
//!   the engine takes no pictures, else they are read. A video or audio block is not read: in
//!   a `tool_result` it becomes a note, anywhere else it is a 400.
//! * Assistant `text` blocks become the content, `tool_use` blocks the tool
//!   calls, and `thinking` blocks the message's `reasoning_content`, which the
//!   chat template renders inside `<think>` as it does any prior reasoning;
//!   `redacted_thinking` blocks are dropped. A signature is not checked.
//! * `tools` (`name`, `description`, `input_schema`) become function tools;
//!   server tools (a `type` and no `input_schema`) are left out. `tool_choice`
//!   auto, any, tool and none map to auto, required, the named function and
//!   none; a choice that names a left-out server tool, or `any` when every
//!   tool was left out, becomes auto.
//! * `thinking` enabled or adaptive turns the template's `enable_thinking`
//!   on, disabled turns it off, and without it the server default applies.
//!   `output_config.effort` (or a top-level `effort`) maps through
//!   [`crate::api::template_effort`], as the OpenAI `reasoning_effort` does;
//!   `none` turns thinking off. An effort does not turn thinking on here.
//! * `output_config.format` (or the beta top-level `output_format`) of type
//!   `json_schema` constrains the reply to the schema with the same grammar
//!   as the OpenAI `response_format` `json_schema`.
//! * `max_tokens` is required and is cut to the room left in the context.
//!   `stop_sequences`, `temperature`, `top_p` and `top_k` pass through;
//!   `tool_choice.disable_parallel_tool_use` allows at most one tool call (as
//!   the OpenAI `parallel_tool_calls: false`);
//!   `metadata`, `cache_control`, `service_tier` and other fields are ignored.
//! * A prompt that fills the context is rejected as "prompt is too long: N
//!   tokens > M maximum", the wording Claude Code recognises.
//!
//! `count_tokens` takes the same request without `max_tokens` and also
//! accepts a final assistant message, which `/v1/messages` rejects
//! (assistant prefill is not supported).
//!
//! Any `model` is served by the loaded model and echoed back. The
//! `anthropic-version` and `anthropic-beta` headers and the `?beta=true`
//! query are ignored; `x-api-key` is checked only when the server has an API
//! key ([`crate::auth`]). `usage.cache_read_input_tokens` is the prompt tokens
//! the engine's prefix cache served, and `input_tokens` the rest; the
//! `message_start` event, sent before admission, counts the whole prompt as
//! `input_tokens`, and `message_delta` carries the split. Reasoning comes back as a `thinking` block
//! whose `signature` is the placeholder [`THINKING_SIGNATURE`]. Errors use
//! the Anthropic envelope `{"type": "error", "error": {"type", "message"}}`.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{StatusCode, Uri};
use axum::response::sse::Sse;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{Map, Value, json};
use tokio::sync::oneshot;

use crate::api::{ApiError, AppState, ChatPrep, ChatRun, LeadBreaks, LeftOut, Outcome, ToolChoice, audio_or_video, check_no_audio_or_video, drive, listed, omitted, random_hex, render_chat, submit_chat, template_effort, until_closed};
use crate::engine::FinishReason;
use crate::parser::{Delta, ParsedCall};
use crate::vision::{self, ContentPiece};

/// The `signature` of every thinking block this server returns. Clients send
/// thinking blocks back with it; the server does not check it.
pub const THINKING_SIGNATURE: &str = "dgxer-unsigned-thinking";

/// Interval of `ping` events on a stream, which keep a client's idle timer
/// from firing during a long prefill or a long tool call (tool calls are sent
/// whole when generation ends).
/// `DGX_SSE_PING_S` seconds, default 10 ([`crate::api::sse_ping`]).
fn ping_every() -> Duration {
    crate::api::sse_ping()
}

// The request body limit is router-wide: api::ServerConfig::max_body_bytes (default 64 MiB, DGX_MAX_BODY_BYTES).

// ── errors ───────────────────────────────────────────────────────────────────

#[derive(Debug)]
pub struct AnthropicError {
    status: StatusCode,
    kind: &'static str,
    message: String,
}

impl AnthropicError {
    fn invalid(message: impl Into<String>) -> Self {
        Self { status: StatusCode::BAD_REQUEST, kind: "invalid_request_error", message: message.into() }
    }
    fn body(&self) -> Value {
        json!({"type": "error", "error": {"type": self.kind, "message": self.message}})
    }
}

impl From<ApiError> for AnthropicError {
    fn from(e: ApiError) -> Self {
        let kind = match e.status {
            StatusCode::BAD_REQUEST | StatusCode::UNSUPPORTED_MEDIA_TYPE => "invalid_request_error",
            StatusCode::NOT_FOUND => "not_found_error",
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
            StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
            _ => "api_error",
        };
        let message = match e.param {
            Some(p) if !e.message.contains(&p) => format!("{p}: {}", e.message),
            _ => e.message,
        };
        Self { status: e.status, kind, message }
    }
}

impl IntoResponse for AnthropicError {
    fn into_response(self) -> Response {
        crate::api::with_retry_after(self.status, (self.status, Json(self.body())).into_response())
    }
}

type Result<T> = std::result::Result<T, AnthropicError>;

/// Unmatched routes: the Anthropic `not_found_error` envelope under
/// `/v1/messages`, a bare 404 elsewhere (axum's default).
pub async fn fallback(uri: Uri) -> Response {
    if uri.path().starts_with("/v1/messages") {
        AnthropicError { status: StatusCode::NOT_FOUND, kind: "not_found_error", message: format!("Not found: {}", uri.path()) }.into_response()
    } else {
        StatusCode::NOT_FOUND.into_response()
    }
}

fn parse_body(body: &Bytes) -> Result<Map<String, Value>> {
    match serde_json::from_slice::<Value>(body) {
        Ok(Value::Object(o)) => Ok(o),
        Ok(_) => Err(AnthropicError::invalid("The request body must be a JSON object.")),
        Err(e) => Err(AnthropicError::invalid(format!("The request body is not valid JSON: {e}"))),
    }
}

// ── request translation ──────────────────────────────────────────────────────

fn block_type(b: &Value) -> &str {
    b.get("type").and_then(Value::as_str).unwrap_or("")
}

fn text_of(b: &Value, at: &str) -> Result<String> {
    b.get("text").and_then(Value::as_str).map(str::to_string).ok_or_else(|| AnthropicError::invalid(format!("{at}.text: Field required")))
}

fn system_text(sys: &Value) -> Result<String> {
    match sys {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(blocks) => {
            let mut parts = Vec::new();
            for (j, b) in blocks.iter().enumerate() {
                match block_type(b) {
                    "text" => parts.push(text_of(b, &format!("system.{j}"))?),
                    t => return Err(AnthropicError::invalid(format!("system.{j}: only text blocks are supported in system, got '{t}'"))),
                }
            }
            Ok(parts.join("\n\n"))
        }
        _ => Err(AnthropicError::invalid("system: must be a string or a list of text blocks")),
    }
}

/// An `image` block as a chat `image_url` part (vision on): a `base64` source
/// becomes a `data:` URI, a `url` source must already be one (remote image
/// URLs are not fetched), a `file` source is rejected (no stored files).
fn image_part(b: &Value, at: &str) -> Result<Value> {
    let invalid = AnthropicError::invalid;
    let src = b.get("source").filter(|s| s.is_object()).ok_or_else(|| invalid(format!("{at}.source: Field required")))?;
    let field = |k: &str| src.get(k).and_then(Value::as_str).ok_or_else(|| invalid(format!("{at}.source.{k}: Field required")));
    let url = match block_type(src) {
        "base64" => format!("data:{};base64,{}", field("media_type")?, field("data")?),
        "url" => {
            let u = field("url")?;
            vision::check_inline(u).map_err(|e| invalid(format!("{at}.source.url: {e}")))?;
            u.to_string()
        }
        "file" => return Err(invalid(format!("{at}.source: file sources are not supported: this server stores no files; send the image as a base64 source"))),
        t => return Err(invalid(format!("{at}.source.type: must be base64 or url, got '{t}'"))),
    };
    Ok(vision::image_url_part(&url))
}

/// A block that is not text, as a content piece: with `images` an image block
/// becomes an image part ([`image_part`]); anything else (and every image with
/// vision off) becomes its [`omitted`] note.
fn media_piece(b: &Value, at: &str, images: bool) -> Result<ContentPiece> {
    match block_type(b) {
        "image" if images => Ok(ContentPiece::Image(image_part(b, at)?)),
        t => Ok(ContentPiece::Text(omitted(audio_or_video(b).unwrap_or(t), images))),
    }
}

/// A `tool_result` block's content: its blocks joined by a blank line (a
/// string; a part list when an image is kept, see [`vision::join_pieces`]),
/// prefixed with "Error: " when `is_error`.
fn tool_result_content(b: &Value, at: &str, images: bool) -> Result<Value> {
    let prefix = if b.get("is_error").and_then(Value::as_bool) == Some(true) { "Error: " } else { "" };
    let pieces = match b.get("content") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![ContentPiece::Text(s.clone())],
        Some(Value::Array(items)) => {
            let mut pieces = Vec::new();
            for (k, it) in items.iter().enumerate() {
                let at = format!("{at}.content.{k}");
                pieces.push(match block_type(it) {
                    "text" => ContentPiece::Text(text_of(it, &at)?),
                    _ => media_piece(it, &at, images)?,
                });
            }
            pieces
        }
        Some(_) => return Err(AnthropicError::invalid(format!("{at}.content: must be a string or a list of blocks"))),
    };
    Ok(vision::join_pieces(prefix, pieces))
}

/// The Anthropic `messages` (and `system`) as OpenAI chat messages. With
/// `generation` (not for token counting), a final assistant message is
/// rejected. With `images` (the server's image input), image blocks in user
/// messages and tool results become chat image parts instead of notes.
fn chat_messages(req: &Map<String, Value>, generation: bool, images: bool) -> Result<Vec<Value>> {
    let mut out = Vec::new();
    if let Some(sys) = req.get("system") {
        check_no_audio_or_video(Some(sys), "system", images).map_err(AnthropicError::invalid)?;
        let text = system_text(sys)?;
        if !text.is_empty() {
            out.push(json!({"role": "system", "content": text}));
        }
    }
    let messages = req.get("messages").and_then(Value::as_array).ok_or_else(|| AnthropicError::invalid("messages: Field required"))?;
    if messages.is_empty() {
        return Err(AnthropicError::invalid("messages: at least one message is required"));
    }
    for (i, m) in messages.iter().enumerate() {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        let content = m.get("content").unwrap_or(&Value::Null);
        // Tool results hold theirs one level down, where it becomes a note.
        check_no_audio_or_video(Some(content), &format!("messages.{i}.content"), images).map_err(AnthropicError::invalid)?;
        match (role, content) {
            ("user" | "assistant", Value::String(s)) => out.push(json!({"role": role, "content": s})),
            ("user", Value::Array(blocks)) => user_blocks(blocks, i, &mut out, images)?,
            ("assistant", Value::Array(blocks)) => out.push(assistant_blocks(blocks, i)?),
            ("user" | "assistant", _) => return Err(AnthropicError::invalid(format!("messages.{i}.content: must be a string or a list of blocks"))),
            // Claude Code sends system-role messages inside `messages`. The chat template takes a system message only
            // first, so one before any turn joins the system prompt and a later one becomes a user turn in place.
            ("system", c) => {
                let text = system_text(c).map_err(|e| AnthropicError::invalid(format!("messages.{i}.{}", e.message)))?;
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
            _ => return Err(AnthropicError::invalid(format!("messages.{i}.role: must be 'user', 'assistant' or 'system', got '{role}'"))),
        }
    }
    if generation && messages.last().and_then(|m| m.get("role")).and_then(Value::as_str) == Some("assistant") {
        return Err(AnthropicError::invalid("messages: the last message must be a user message (assistant prefill is not supported)"));
    }
    Ok(out)
}

fn user_blocks(blocks: &[Value], i: usize, out: &mut Vec<Value>, images: bool) -> Result<()> {
    let mut text: Vec<ContentPiece> = Vec::new();
    let flush = |text: &mut Vec<ContentPiece>, out: &mut Vec<Value>| {
        if !text.is_empty() {
            out.push(json!({"role": "user", "content": vision::join_pieces("", std::mem::take(text))}));
        }
    };
    for (j, b) in blocks.iter().enumerate() {
        let at = format!("messages.{i}.content.{j}");
        match block_type(b) {
            "text" => text.push(ContentPiece::Text(text_of(b, &at)?)),
            "tool_result" => {
                flush(&mut text, out);
                let id = b.get("tool_use_id").and_then(Value::as_str).unwrap_or_default();
                out.push(json!({"role": "tool", "tool_call_id": id, "content": tool_result_content(b, &at, images)?}));
            }
            "thinking" | "redacted_thinking" => {}
            "image" | "document" => text.push(media_piece(b, &at, images)?),
            t if hosted_block(t) => text.push(ContentPiece::Text(omitted(t, images))),
            t => return Err(AnthropicError::invalid(format!("{at}: unsupported content block type '{t}'"))),
        }
    }
    flush(&mut text, out);
    Ok(())
}

/// A block that only the hosted API writes: the call or the result of a tool that ran there, such as `server_tool_use` and
/// `web_search_tool_result`. A conversation that began there goes on here: the block becomes its [`omitted`] note.
fn hosted_block(ty: &str) -> bool {
    ty.ends_with("_tool_use") || ty.ends_with("_tool_result") || ty == "container_upload"
}

fn assistant_blocks(blocks: &[Value], i: usize) -> Result<Value> {
    let mut text = Vec::new();
    let mut reasoning = Vec::new();
    let mut calls = Vec::new();
    for (j, b) in blocks.iter().enumerate() {
        let at = format!("messages.{i}.content.{j}");
        match block_type(b) {
            "text" => text.push(text_of(b, &at)?),
            "thinking" => reasoning.push(b.get("thinking").and_then(Value::as_str).unwrap_or_default().to_string()),
            "redacted_thinking" => {}
            "tool_use" => {
                let name = b.get("name").and_then(Value::as_str).ok_or_else(|| AnthropicError::invalid(format!("{at}.name: Field required")))?;
                let input = match b.get("input") {
                    Some(Value::Object(o)) => Value::Object(o.clone()),
                    _ => json!({}),
                };
                calls.push(json!({"id": b.get("id").cloned().unwrap_or(Value::Null), "type": "function",
                                  "function": {"name": name, "arguments": input}}));
            }
            t if hosted_block(t) => text.push(omitted(t, false)),
            t => return Err(AnthropicError::invalid(format!("{at}: unsupported content block type '{t}' in an assistant message"))),
        }
    }
    let mut m = json!({"role": "assistant", "content": text.join("\n\n")});
    if !reasoning.is_empty() {
        m["reasoning_content"] = json!(reasoning.join("\n\n"));
    }
    if !calls.is_empty() {
        m["tool_calls"] = json!(calls);
    }
    Ok(m)
}

/// The function tools, and the names of the server tools left out.
fn chat_tools(req: &Map<String, Value>) -> Result<(Vec<Value>, Vec<String>)> {
    let tools = match req.get("tools") {
        None | Some(Value::Null) => return Ok((Vec::new(), Vec::new())),
        Some(Value::Array(t)) => t,
        Some(_) => return Err(AnthropicError::invalid("tools: must be a list")),
    };
    let mut out = Vec::new();
    let mut dropped = Vec::new();
    for (i, t) in tools.iter().enumerate() {
        // A server tool (web search and the like): nothing this server runs. Not each has a name (`mcp_toolset`).
        let ty = block_type(t);
        if !matches!(ty, "" | "custom") && !t.get("input_schema").is_some_and(Value::is_object) {
            dropped.push(t.get("name").and_then(Value::as_str).unwrap_or(ty).to_string());
            continue;
        }
        let name = t.get("name").and_then(Value::as_str).ok_or_else(|| AnthropicError::invalid(format!("tools.{i}.name: Field required")))?;
        match t.get("input_schema") {
            Some(schema @ Value::Object(_)) => {
                let mut f = json!({"name": name, "parameters": schema});
                if let Some(d) = t.get("description").filter(|d| !d.is_null()) {
                    f["description"] = d.clone();
                }
                // Muse's encoder refuses a deferred function: it must see the flag.
                #[cfg(dgx_muse)]
                {
                    if let Some(d) = t.get("defer_loading") {
                        f["defer_loading"] = d.clone();
                    }
                }
                out.push(json!({"type": "function", "function": f}));
            }
            _ => return Err(AnthropicError::invalid(format!("tools.{i}.input_schema: Field required"))),
        }
    }
    Ok((out, dropped))
}

/// `tool_choice` in OpenAI form. A choice that only left-out server tools
/// could satisfy (`tool` naming one, `any` with no function tool left)
/// becomes auto.
fn chat_tool_choice(tc: &Value, tools: &[Value], dropped: &[String]) -> Result<Option<Value>> {
    if tc.is_null() {
        return Ok(None);
    }
    Ok(Some(match block_type(tc) {
        "auto" => json!("auto"),
        "any" if tools.is_empty() && !dropped.is_empty() => json!("auto"),
        "any" => json!("required"),
        "none" => json!("none"),
        "tool" => {
            let name = tc.get("name").and_then(Value::as_str).ok_or_else(|| AnthropicError::invalid("tool_choice.name: Field required"))?;
            if dropped.iter().any(|d| d == name) {
                json!("auto")
            } else {
                json!({"type": "function", "function": {"name": name}})
            }
        }
        t => return Err(AnthropicError::invalid(format!("tool_choice.type: must be auto, any, tool or none, got '{t}'"))),
    }))
}

/// Both models: a `tool_use` block's `input` that is present and not an object is a 400, as on Anthropic's API
/// (Qwen3.8; Qwen4 since v1.1). [`assistant_blocks`] would otherwise
/// replace it with `{}` and drop every parameter. A missing or null `input` still means no parameters.
fn check_tool_use_inputs(req: &Map<String, Value>) -> Result<()> {
    let Some(Value::Array(msgs)) = req.get("messages") else { return Ok(()) };
    for (i, m) in msgs.iter().enumerate() {
        let Some(Value::Array(blocks)) = m.get("content") else { continue };
        for (j, b) in blocks.iter().enumerate() {
            if block_type(b) == "tool_use" && b.get("input").is_some_and(|v| !v.is_null() && !v.is_object()) {
                return Err(AnthropicError::invalid(format!(
                    "messages.{i}.content.{j}.input: Input should be a valid dictionary (send the tool's arguments as a JSON object, such as {{\"path\": \"a.txt\"}}; omit input or send {{}} for a call with no arguments)"
                )));
            }
        }
    }
    Ok(())
}

/// What the request's tool results lose ([`LeftOut`]).
fn left_out_of_tool_results(req: &Map<String, Value>, images: bool) -> LeftOut {
    let mut left_out = LeftOut::default();
    for result in listed(req.get("messages")).flat_map(|m| listed(m.get("content"))).filter(|b| block_type(b) == "tool_result") {
        listed(result.get("content")).for_each(|b| left_out.count(b, images));
    }
    left_out
}

/// The Anthropic request as an OpenAI chat request body for
/// [`crate::api::submit_chat`] / [`crate::api::render_chat`]; `generation`
/// as in [`chat_messages`].
pub(crate) fn chat_body(st: &AppState, req: &Map<String, Value>, generation: bool) -> Result<Value> {
    let mut body = Map::new();
    check_tool_use_inputs(req)?;
    body.insert("messages".into(), Value::Array(chat_messages(req, generation, st.cfg.vision.enabled)?));
    let (tools, dropped) = chat_tools(req)?;
    if !dropped.is_empty() {
        eprintln!("dgx-server: warning: left out of the prompt, a server or client tool this server does not run: {}", dropped.join(", "));
    }
    if let Some(tc) = req.get("tool_choice")
        && let Some(c) = chat_tool_choice(tc, &tools, &dropped)? {
            body.insert("tool_choice".into(), c);
        }
    // disable_parallel_tool_use: at most one tool call (OpenAI parallel_tool_calls false).
    if req.get("tool_choice").and_then(|tc| tc.get("disable_parallel_tool_use")).and_then(Value::as_bool) == Some(true) {
        body.insert("parallel_tool_calls".into(), json!(false));
    }
    // Structured output: output_config.format, or the beta output_format.
    let format = req.get("output_config").and_then(|o| o.get("format")).filter(|f| !f.is_null()).or_else(|| req.get("output_format").filter(|f| !f.is_null()));
    if let Some(f) = format {
        match block_type(f) {
            "json_schema" => {
                let schema = f.get("schema").filter(|s| s.is_object()).ok_or_else(|| AnthropicError::invalid("output_config.format.schema: Field required"))?;
                body.insert("response_format".into(), json!({"type": "json_schema", "json_schema": {"name": "output", "schema": schema}}));
            }
            t => return Err(AnthropicError::invalid(format!("output_config.format.type: only json_schema is supported, got '{t}'"))),
        }
    }
    if !tools.is_empty() {
        body.insert("tools".into(), Value::Array(tools));
    }

    let thinking = match req.get("thinking") {
        None | Some(Value::Null) => None,
        Some(t) => match block_type(t) {
            "enabled" | "adaptive" => Some(true),
            "disabled" => Some(false),
            other => return Err(AnthropicError::invalid(format!("thinking.type: must be enabled, adaptive or disabled, got '{other}'"))),
        },
    };
    let effort = req.get("output_config").and_then(|o| o.get("effort")).filter(|e| !e.is_null()).or_else(|| req.get("effort").filter(|e| !e.is_null()));
    let effort = match effort {
        None => None,
        Some(e) => Some(checked_effort(st.cfg.chat_format, e)?),
    };
    // enable_thinking goes in chat_template_kwargs so that the effort only
    // picks the level: here thinking follows the `thinking` field (or the
    // server default), not the effort, except that effort none turns it off.
    let qwen4_default = (st.cfg.chat_format == crate::api::ChatFormat::Qwen4).then_some(st.cfg.qwen4_default_effort);
    #[cfg_attr(dgx_muse, allow(unused_variables))]
    let default_thinking = st.cfg.default_template_kwargs.get("enable_thinking").and_then(Value::as_bool).unwrap_or(true);
    // Muse reasons without being asked: a server default written for another model's template does not turn it down.
    #[cfg(dgx_muse)]
    let default_thinking = true;
    let (enable, effort) = thinking_and_effort(thinking, effort, default_thinking, qwen4_default);
    body.insert("chat_template_kwargs".into(), json!({"enable_thinking": enable}));
    if let Some(e) = effort {
        body.insert("reasoning_effort".into(), json!(e));
    }

    if let Some(s) = req.get("stop_sequences").filter(|s| !s.is_null()) {
        body.insert("stop".into(), s.clone());
    }
    for k in ["max_tokens", "temperature", "top_p", "top_k"] {
        if let Some(v) = req.get(k).filter(|v| !v.is_null()) {
            body.insert(k.into(), v.clone());
        }
    }
    left_out_of_tool_results(req, st.cfg.vision.enabled).log();
    Ok(Value::Object(body))
}

// ── response translation ─────────────────────────────────────────────────────

/// The effort an Anthropic request asks for (`output_config.effort` or `effort`), checked for the model, as the
/// chat route checks `reasoning_effort`. Qwen3.8: one of [`crate::api::REASONING_EFFORTS`], forwarded as given (the chat route
/// maps it through [`template_effort`]). Qwen4: a name in [`crate::api::QWEN4_EFFORT_MAP`], forwarded as its encoder
/// level, so "medium" reaches the encoder as "high" instead of being treated as absent. Anything else, or a value
/// that is not a string, is HTTP 400 naming the accepted values.
fn checked_effort(format: crate::api::ChatFormat, e: &Value) -> Result<String> {
    crate::api::request_effort(format, e).map_err(|accepted| {
        AnthropicError::invalid(format!(
            "output_config.effort: unsupported value {e}; accepted: {accepted}. Send one of these as a string, or leave effort out for the server's default"
        ))
    })
}

/// Whether tool calls in the output are returned: not with tool_choice
/// none, and not when the request defines no tools.
/// The forwarded chat body's `enable_thinking` and `reasoning_effort` for an Anthropic request with `thinking` (None:
/// no `thinking` field; Some(true): enabled or adaptive; Some(false): disabled) and `effort` (already checked).
/// `default_thinking`: the server default, used on Qwen3.8 (unchanged). `qwen4_default`: Some on Qwen4
/// (the reasoning-default rules):
/// - neither field: the default effort, thinking unless it is off;
/// - thinking enabled, no effort: the default effort, unless it is off (then none is forwarded: the encoder's high);
/// - an effort, no thinking field: a request for that effort, at any default: thinking unless the effort is none;
/// - thinking disabled: thinking off; with an effort that thinks it stays the encoder's conflict refusal.
fn thinking_and_effort(thinking: Option<bool>, effort: Option<String>, default_thinking: bool, qwen4_default: Option<crate::api::DefaultEffort>) -> (bool, Option<String>) {
    // An effort that turns thinking off: Qwen3.8's "none" (template_effort), or Qwen4's encoder level "off" (what
    // checked_effort forwards for "off" and "none").
    let off = effort.as_deref().is_some_and(|e| e == "off" || template_effort(e).is_some_and(|t| !t.thinking));
    let Some(d) = qwen4_default else {
        return (thinking.unwrap_or(default_thinking) && !off, effort);
    };
    let d_on = d.as_str() != "off";
    match (thinking, effort) {
        // On this route the two fields are independent, and clients send an effort with every request: thinking off wins.
        (Some(false), _) => (false, None),
        (Some(true), None) => (true, crate::api::enabled_without_effort(d).map(str::to_string)),
        (Some(true), Some(e)) | (None, Some(e)) => (!off, Some(e)),
        (None, None) => (d_on, Some(d.as_str().to_string())),
    }
}

fn emits_calls(prep: &ChatPrep) -> bool {
    !matches!(prep.tool_choice, ToolChoice::None) && !prep.tools.is_empty()
}

/// The `input` of a call as JSON text: the arguments object as the parser wrote it. It never becomes a [`Value`], whose
/// numbers hold 64 bits, so a longer whole number keeps every digit. `{}` for what is not a JSON object.
fn tool_input(c: &ParsedCall) -> &str {
    match crate::pyjson::loads(&c.arguments) {
        Some(o @ crate::pyjson::Py::Dict(_)) if o.is_finite() => &c.arguments,
        _ => "{}",
    }
}

/// A `tool_use` block without its input, as a stream starts it.
fn tool_use_block(c: &ParsedCall) -> Value {
    json!({"type": "tool_use", "id": format!("toolu_{}", random_hex()), "name": c.name, "input": {}})
}

/// `object` with one more member, whose value is JSON text.
fn with_member(object: &Value, name: &str, value: &str) -> String {
    let text = object.to_string();
    let open = text.strip_suffix('}').unwrap_or("{");
    format!("{open}{}{}:{value}}}", if open == "{" { "" } else { "," }, json!(name))
}

/// `full`: the answer ended because the context was full, not at the request's own max_tokens ([`context_is_full`]).
fn stop_reason(out: &Outcome, tool_use: bool, full: bool) -> (&'static str, Value) {
    match (out.finish, &out.stop_reason) {
        (FinishReason::Length, _) if full => ("model_context_window_exceeded", Value::Null),
        (FinishReason::Length, _) => ("max_tokens", Value::Null),
        _ if tool_use => ("tool_use", Value::Null),
        (FinishReason::Stop, Some(Value::String(s))) => ("stop_sequence", json!(s)),
        _ => ("end_turn", Value::Null),
    }
}

/// The answer took all the `room` that the prompt left in the context, and the request asked for more. An answer can also end
/// before that without having reached max_tokens, when the page pool is full; that is not the context's end.
fn context_is_full(max_tokens: u64, room: usize, completion: usize) -> bool {
    max_tokens > room as u64 && completion >= room
}

/// Anthropic usage: `input_tokens` counts the prompt tokens the engine
/// prefilled and `cache_read_input_tokens` those its prefix cache served, so
/// that their sum is the prompt length (clients add them up for the context size).
fn usage(prompt_len: usize, cached: usize, output: usize) -> Value {
    let cached = cached.min(prompt_len);
    json!({"input_tokens": prompt_len - cached, "output_tokens": output, "cache_creation_input_tokens": 0, "cache_read_input_tokens": cached})
}

// ── /v1/messages ─────────────────────────────────────────────────────────────

pub async fn messages(State(st): State<Arc<AppState>>, headers: axum::http::HeaderMap, body: Bytes) -> Response {
    if let Err(e) = crate::api::require_json(&headers) {
        return AnthropicError::from(e).into_response();
    }
    match messages_inner(st, body).await {
        Ok(r) => r,
        Err(e) => e.into_response(),
    }
}

/// `thinking.budget_tokens` of a request that thinks: an
/// integer of at least 1 and below max_tokens (which the caller has checked),
/// or absent. There is no floor of 1024 as on Anthropic's hosted API; every
/// request it accepts passes here. A request with thinking disabled ignores
/// the field, as the hosted API does. Enforced by [`crate::api::think_cap`].
fn budget_tokens(req: &Map<String, Value>) -> Result<Option<u32>> {
    // Muse reasons also with thinking disabled, so its caller comes here for such a request too.
    #[cfg(dgx_muse)]
    {
        if req.get("thinking").is_some_and(|t| block_type(t) == "disabled") {
            return Ok(None);
        }
    }
    let Some(v) = req.get("thinking").and_then(|t| t.get("budget_tokens")).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let max = req.get("max_tokens").and_then(Value::as_u64).unwrap_or(0);
    match v.as_u64() {
        Some(b) if b >= 1 && b < max => Ok(Some(b.min(u32::MAX as u64) as u32)),
        _ => Err(AnthropicError::invalid(format!(
            "thinking.budget_tokens: must be an integer of at least 1 and below max_tokens ({max}), got {v}; set budget_tokens below max_tokens, or leave it out"
        ))),
    }
}

async fn messages_inner(st: Arc<AppState>, body: Bytes) -> Result<Response> {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    let req = parse_body(&body)?;
    let max_tokens = match req.get("max_tokens") {
        None | Some(Value::Null) => return Err(AnthropicError::invalid("max_tokens: Field required")),
        Some(v) => match v.as_u64().filter(|n| *n >= 1) {
            Some(n) => n,
            None => return Err(AnthropicError::invalid(format!("max_tokens: must be an integer of at least 1, got {v}"))),
        },
    };
    let model = req.get("model").and_then(Value::as_str).unwrap_or(st.cfg.model_name.as_str()).to_string();
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    // Muse reasons whatever the request says: the reply shows its thinking only to a request that asked for thinking.
    #[cfg(dgx_muse)]
    let thinking_asked = req.get("thinking").is_some_and(|t| matches!(block_type(t), "enabled" | "adaptive"));
    // Rendering and tokenizing a long prompt takes seconds of CPU: on a blocking thread, not a runtime worker
    // (blocking thread). Its errors keep their HTTP status: no byte is sent before this returns.
    let st_b = st.clone();
    let turn = st.prep_turn(body.len()).await?;
    let (_here, left) = crate::intake::watch_client();
    let run = tokio::task::spawn_blocking(move || -> Result<ChatRun> {
        let mut turn = turn;
        let st = st_b;
        let cbody = chat_body(&st, &req, true)?;
        let mut prep = render_chat(&st, &cbody, st.cfg.max_model_len)?;
        if prep.thinking {
            prep.think_budget = budget_tokens(&req)?;
        }
        if prep.prompt.len() >= st.cfg.max_model_len {
            // Claude Code recognises this wording (and then compacts).
            return Err(AnthropicError::invalid(format!("prompt is too long: {} tokens > {} maximum", prep.prompt.len(), st.cfg.max_model_len - 1)));
        }
        Ok(submit_chat(&st, &cbody, prep, true, &mut turn, left)?)
    })
    .await
    .map_err(crate::api::prep_join_error)??;
    let ChatRun { prep, handle, stops, opt, .. } = run;
    let prompt_len = prep.prompt.len();
    let room = st.cfg.max_model_len.saturating_sub(prompt_len);
    let id = format!("msg_{}", random_hex());

    if !stream {
        #[cfg(not(dgx_muse))]
        let mut sp = crate::parser::StreamParser::new(opt);
        #[cfg(dgx_muse)]
        let mut sp = crate::parser_muse::StreamParser::new(opt);
        let out = drive(&st, handle, stops, |p| {
            match p.id {
                Some(i) => sp.push(&st.qwen3, &st.tok, i, &p.text),
                None => sp.push_text(&st.qwen3, &p.text),
            };
            true
        })
        .await;
        if let Some(e) = out.api_error() {
            return Err(e.into());
        }
        sp.finish(&st.qwen3, "");
        let parsed = sp.result();
        #[cfg(dgx_muse)]
        let parsed = crate::parser::Parsed { reasoning: parsed.reasoning.filter(|_| thinking_asked), ..parsed };
        let mut content = Vec::new();
        if let Some(r) = parsed.reasoning.as_deref().and_then(|r| LeadBreaks::default().apply(r)) {
            content.push(json!({"type": "thinking", "thinking": r, "signature": THINKING_SIGNATURE}).to_string());
        }
        if let Some(t) = parsed.content.as_deref().and_then(|t| LeadBreaks::default().apply(&sp.indented(t))) {
            content.push(json!({"type": "text", "text": t}).to_string());
        }
        let calls = if emits_calls(&prep) { parsed.tool_calls.unwrap_or_default() } else { Vec::new() };
        let (reason, seq) = stop_reason(&out, out.asks_for_calls(&sp, &calls), context_is_full(max_tokens, room, out.completion_tokens));
        // `input` is a whole object, so it cannot say that a call is cut: such a call is left out.
        content.extend(calls.iter().filter(|c| !c.cut).map(|c| {
            let mut block = tool_use_block(c);
            block.as_object_mut().map(|b| b.remove("input"));
            with_member(&block, "input", tool_input(c))
        }));
        let resp = json!({"id": id, "type": "message", "role": "assistant", "model": model,
                          "stop_reason": reason, "stop_sequence": seq, "usage": usage(prompt_len, out.cached_tokens, out.completion_tokens)});
        let body = with_member(&resp, "content", &format!("[{}]", content.join(",")));
        return Ok(([(axum::http::header::CONTENT_TYPE, "application/json")], body).into_response());
    }

    // The channel counts the bytes the client has not read; over the budget a send fails like a disconnect, after
    // one `error` event (crate::stream_budget).
    let (tx, rx) = crate::stream_budget::channel(crate::stream_budget::stream_budget_bytes(), crate::stream_budget::anthropic_terminal());
    let start = json!({"type": "message_start", "message": {"id": id, "type": "message", "role": "assistant", "model": model,
        "content": [], "stop_reason": null, "stop_sequence": null, "usage": usage(prompt_len, 0, 0)}});
    tx.send_event("message_start", start.to_string());
    tx.send_event("ping", json!({"type": "ping"}).to_string());
    // Pings until the generation task ends (it drops `done`).
    let (done, mut done_rx) = oneshot::channel::<()>();
    let ptx = tx.clone();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut done_rx => break,
                _ = tokio::time::sleep(ping_every()) => {
                    if !ptx.send_event("ping", json!({"type": "ping"}).to_string()) {
                        break;
                    }
                }
            }
        }
    });
    let st2 = st.clone();
    tokio::spawn(async move {
        let _done = done;
        let mut w = BlockWriter {
            tx,
            next_index: 0,
            open: None,
            think: LeadBreaks::default(),
            text: LeadBreaks::default(),
            calls_sent: 0,
            emit_calls: emits_calls(&prep),
            #[cfg(dgx_muse)]
            shown: handle.shown(),
        };
        #[cfg(dgx_muse)]
        w.shown.streams();
        #[cfg(not(dgx_muse))]
        let mut sp = crate::parser::StreamParser::new(opt);
        #[cfg(dgx_muse)]
        let mut sp = crate::parser_muse::StreamParser::new(opt);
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
            #[cfg(dgx_muse)]
            let d = Delta { reasoning: d.reasoning.filter(|_| thinking_asked), ..d };
            alive = w.delta(d);
            alive
        });
        let Some(out) = until_closed(&watch, generation).await else { return };
        drop(watch);
        if !alive || w.tx.is_closed() {
            return;
        }
        if let Some(e) = &out.error {
            let kind = if out.unavailable { "overloaded_error" } else if out.bad_grammar { "invalid_request_error" } else { "api_error" };
            w.tx.send_event("error", json!({"type": "error", "error": {"type": kind, "message": e}}).to_string());
            return;
        }
        let d = sp.finish(&st2.qwen3, "");
        let run = out.asks_for_calls(&sp, &d.tool_calls);
        #[cfg(dgx_muse)]
        let d = Delta { reasoning: d.reasoning.filter(|_| thinking_asked), ..d };
        if !w.delta(d) {
            return;
        }
        w.close();
        let (reason, seq) = stop_reason(&out, w.calls_sent > 0 && run, context_is_full(max_tokens, room, out.completion_tokens));
        let md = json!({"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": seq},
                        "usage": usage(prompt_len, out.cached_tokens, out.completion_tokens)});
        w.tx.send_event("message_delta", md.to_string());
        w.tx.send_event("message_stop", json!({"type": "message_stop"}).to_string());
    });
    Ok(Sse::new(rx).into_response())
}

#[derive(Clone, Copy, PartialEq)]
enum BlockKind {
    Thinking,
    Text,
}

/// Turns parser deltas into content-block events: a thinking or text block
/// stays open while deltas of its kind arrive; a tool call is one block with
/// a single `input_json_delta`.
struct BlockWriter {
    tx: crate::stream_budget::SseTx,
    next_index: usize,
    open: Option<(usize, BlockKind)>,
    think: LeadBreaks,
    text: LeadBreaks,
    calls_sent: usize,
    emit_calls: bool,
    #[cfg(dgx_muse)]
    shown: Arc<crate::engine::Shown>,
}

impl BlockWriter {
    fn send(&self, name: &str, v: Value) -> bool {
        self.tx.send_event(name, v.to_string())
    }

    fn close(&mut self) -> bool {
        let Some((index, kind)) = self.open.take() else { return true };
        let mut ok = true;
        if kind == BlockKind::Thinking {
            ok &= self.send("content_block_delta", json!({"type": "content_block_delta", "index": index,
                "delta": {"type": "signature_delta", "signature": THINKING_SIGNATURE}}));
        }
        ok && self.send("content_block_stop", json!({"type": "content_block_stop", "index": index}))
    }

    fn start(&mut self, block: Value) -> Option<usize> {
        let index = self.next_index;
        self.next_index += 1;
        self.send("content_block_start", json!({"type": "content_block_start", "index": index, "content_block": block})).then_some(index)
    }

    fn piece(&mut self, kind: BlockKind, s: String) -> bool {
        let index = match self.open {
            Some((i, k)) if k == kind => i,
            _ => {
                if !self.close() {
                    return false;
                }
                let block = match kind {
                    BlockKind::Thinking => json!({"type": "thinking", "thinking": "", "signature": ""}),
                    BlockKind::Text => json!({"type": "text", "text": ""}),
                };
                let Some(i) = self.start(block) else { return false };
                self.open = Some((i, kind));
                i
            }
        };
        let delta = match kind {
            BlockKind::Thinking => json!({"type": "thinking_delta", "thinking": s}),
            BlockKind::Text => json!({"type": "text_delta", "text": s}),
        };
        let sent = self.send("content_block_delta", json!({"type": "content_block_delta", "index": index, "delta": delta}));
        #[cfg(dgx_muse)]
        if sent {
            self.shown.text();
        }
        sent
    }

    fn delta(&mut self, d: Delta) -> bool {
        if let Some(r) = d.reasoning.as_deref().and_then(|r| self.think.apply(r))
            && !self.piece(BlockKind::Thinking, r) {
                return false;
            }
        if let Some(c) = d.content.as_deref().and_then(|c| self.text.apply(c))
            && !self.piece(BlockKind::Text, c) {
                return false;
            }
        if !self.emit_calls || d.tool_calls.is_empty() {
            return true;
        }
        if !self.close() {
            return false;
        }
        for c in &d.tool_calls {
            let input = if c.cut { c.sent_arguments() } else { tool_input(c) };
            let Some(index) = self.start(tool_use_block(c)) else { return false };
            self.calls_sent += 1;
            let ok = self.send("content_block_delta", json!({"type": "content_block_delta", "index": index,
                    "delta": {"type": "input_json_delta", "partial_json": input}}))
                && self.send("content_block_stop", json!({"type": "content_block_stop", "index": index}));
            if !ok {
                return false;
            }
            #[cfg(dgx_muse)]
            self.shown.text();
        }
        true
    }
}

// ── /v1/messages/count_tokens ────────────────────────────────────────────────

pub async fn count_tokens(State(st): State<Arc<AppState>>, headers: axum::http::HeaderMap, body: Bytes) -> Response {
    if let Err(e) = crate::api::require_json(&headers) {
        return AnthropicError::from(e).into_response();
    }
    // Rendering and tokenizing on a blocking thread, not a runtime worker.
    let turn = match st.prep_turn(body.len()).await {
        Ok(t) => t,
        Err(e) => return AnthropicError::from(e).into_response(),
    };
    let run = move || -> Result<Response> {
        let _turn = turn;
        let req = parse_body(&body)?;
        let prep = render_chat(&st, &chat_body(&st, &req, false)?, usize::MAX)?;
        Ok(Json(json!({"input_tokens": prep.prompt.len()})).into_response())
    };
    match tokio::task::spawn_blocking(run).await {
        Ok(r) => r.unwrap_or_else(IntoResponse::into_response),
        Err(e) => AnthropicError::from(crate::api::prep_join_error(e)).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::DefaultEffort;

    /// REASONING-DEFAULT-SPEC item 3: Qwen4's no-`thinking` default follows qwen4_default_effort; Qwen3.8 is unchanged.
    #[test]
    fn thinking_and_effort_defaults() {
        let s = |e: &str| Some(e.to_string());
        let q4 = |d: &str| Some(DefaultEffort::parse(d).unwrap());
        // Qwen4, no thinking field, no effort: enable_thinking true and the default effort forwarded.
        assert_eq!(thinking_and_effort(None, None, false, q4("high")), (true, s("high")));
        assert_eq!(thinking_and_effort(None, None, false, q4("low")), (true, s("low")));
        assert_eq!(thinking_and_effort(None, None, false, q4("off")), (false, s("off")));
        // Qwen4, thinking disabled: false and no effort, as before.
        assert_eq!(thinking_and_effort(Some(false), None, false, q4("high")), (false, None));
        // Ruling d: thinking enabled with no effort: the default effort; the encoder's high only when the default is off.
        assert_eq!(thinking_and_effort(Some(true), None, false, q4("high")), (true, s("high")));
        assert_eq!(thinking_and_effort(Some(true), None, false, q4("low")), (true, s("low")));
        assert_eq!(thinking_and_effort(Some(true), None, false, q4("xhigh")), (true, s("xhigh")));
        assert_eq!(thinking_and_effort(Some(true), None, false, q4("off")), (true, None));
        // Ruling e: an effort with no thinking field is a request for thinking at any default; effort none is off.
        assert_eq!(thinking_and_effort(None, s("low"), false, q4("high")), (true, s("low")));
        assert_eq!(thinking_and_effort(None, s("high"), false, q4("off")), (true, s("high")));
        assert_eq!(thinking_and_effort(None, s("xhigh"), false, q4("off")), (true, s("xhigh")));
        assert_eq!(thinking_and_effort(None, s("none"), false, q4("high")), (false, s("none")));
        // Thinking disabled wins over any effort, which is left out.
        assert_eq!(thinking_and_effort(Some(false), s("high"), false, q4("high")), (false, None));
        assert_eq!(thinking_and_effort(Some(false), s("off"), false, q4("high")), (false, None));
        // Qwen3.8 (no Qwen4 default): the server default decides thinking; no effort is added.
        assert_eq!(thinking_and_effort(None, None, false, None), (false, None));
        assert_eq!(thinking_and_effort(None, None, true, None), (true, None));
        assert_eq!(thinking_and_effort(Some(true), s("medium"), false, None), (true, s("medium")));
        assert_eq!(thinking_and_effort(None, s("none"), true, None), (false, s("none")));
    }

    /// Ruling d on the chat route: enable_thinking true and no effort resolves exactly as the Anthropic route's
    /// forwarded body does, at every qwen4_default_effort (not only the shipped high); explicit efforts are unchanged.
    #[test]
    fn chat_route_effort_matches_anthropic_route() {
        use crate::api::qwen4_prompt;
        use crate::encoder_qwen4::EFFORTS;
        let msgs = json!([{"role": "user", "content": "x"}]);
        let effort_line = |b: &Value, d: DefaultEffort| {
            let q = qwen4_prompt(b, None, &Map::new(), d).unwrap();
            (q.segments[1].text.clone(), q.thinking)
        };
        for def in EFFORTS {
            let d = DefaultEffort::parse(def).unwrap();
            let efforts = std::iter::once(None).chain(EFFORTS.iter().map(|e| Some(*e)));
            for effort in efforts {
                // The chat route as a client sends it.
                let mut chat = json!({"messages": msgs, "chat_template_kwargs": {"enable_thinking": true}});
                if let Some(e) = effort {
                    chat["reasoning_effort"] = json!(e);
                }
                // The Anthropic route: thinking enabled, the same effort, forwarded then encoded.
                let a_effort = effort.filter(|e| *e != "off").map(str::to_string);
                let (enable, fwd) = thinking_and_effort(Some(true), a_effort.clone(), false, Some(d));
                let mut fwd_body = json!({"messages": msgs, "chat_template_kwargs": {"enable_thinking": enable}});
                if let Some(e) = &fwd {
                    fwd_body["reasoning_effort"] = json!(e);
                }
                if effort == Some("off") {
                    continue; // effort off with enable_thinking true is the encoder's conflict, not an Anthropic input
                }
                assert_eq!(effort_line(&chat, d), effort_line(&fwd_body, d), "default {def}, effort {effort:?}");
                if let Some(e) = effort {
                    assert_eq!(effort_line(&chat, d).0, format!("Reasoning effort is set to {e}."), "explicit effort wins at default {def}");
                } else {
                    let want = if def == "off" { "high" } else { def };
                    assert_eq!(effort_line(&chat, d).0, format!("Reasoning effort is set to {want}."), "default {def}");
                }
            }
        }
    }

    /// Rulings d and e end to end on Qwen4, through the route's own effort check: every Anthropic thinking setting
    /// with every effort name the route accepts (Qwen4's table: off, low, high, xhigh, none, minimal, medium, max),
    /// checked, forwarded and encoded at every qwen4_default_effort. None is refused. Thinking disabled is off with every
    /// effort; the effort line is the default for neither field and for enabled-without-effort (high when the default is
    /// off), and otherwise the name's mapped level (v1.1 effort table).
    #[test]
    fn qwen4_forwarded_settings_never_conflict() {
        use crate::api::{ChatFormat, QWEN4_EFFORT_MAP, qwen4_prompt};
        use crate::encoder_qwen4::EFFORTS;
        for def in EFFORTS {
            let d = DefaultEffort::parse(def).unwrap();
            for thinking in [None, Some(true), Some(false)] {
                for (name, level) in std::iter::once((None, None)).chain(QWEN4_EFFORT_MAP.iter().map(|(n, l)| (Some(*n), Some(*l)))) {
                    let effort = name.map(|n| checked_effort(ChatFormat::Qwen4, &json!(n)).unwrap());
                    assert_eq!(effort.as_deref(), level, "the route forwards the mapped level");
                    let (enable, fwd) = thinking_and_effort(thinking, effort.clone(), false, Some(d));
                    let mut b = json!({"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"enable_thinking": enable}});
                    if let Some(e) = &fwd {
                        b["reasoning_effort"] = json!(e);
                    }
                    let got = qwen4_prompt(&b, None, &Map::new(), d);
                    let case = format!("default {def}, thinking {thinking:?}, effort {name:?}");
                    let q = got.unwrap_or_else(|r| panic!("{case}: refused: {}", r.message));
                    let want = match (thinking, level) {
                        (Some(false), _) => "off",
                        (_, Some(l)) => l,
                        (None, None) => def,
                        (Some(true), None) => if def == "off" { "high" } else { def },
                    };
                    assert_eq!(q.segments[1].text, format!("Reasoning effort is set to {want}."), "{case}");
                    assert_eq!(q.thinking, want != "off", "{case}");
                }
            }
        }
    }

    /// v1.1 effort table on /v1/messages: each Qwen4 name maps to its level; Qwen3.8 keeps its
    /// own names as given; a typo, a Qwen4-only name on Qwen3.8 and a non-string are HTTP 400 naming what is accepted.
    #[test]
    fn checked_effort_maps_qwen4_names_and_refuses_the_rest() {
        use crate::api::ChatFormat::{Qwen38, Qwen4};
        let ok = |f, e: &str| checked_effort(f, &json!(e)).unwrap();
        let err = |f, e: Value| checked_effort(f, &e).unwrap_err().message;
        for (name, level) in [("off", "off"), ("low", "low"), ("high", "high"), ("xhigh", "xhigh"), ("none", "off"), ("minimal", "low"), ("medium", "high"), ("max", "xhigh")] {
            assert_eq!(ok(Qwen4, name), level, "Qwen4 {name}");
        }
        for name in crate::api::REASONING_EFFORTS {
            assert_eq!(ok(Qwen38, name), name, "Qwen3.8 {name} is forwarded as given");
        }
        for (f, bad) in [(Qwen4, json!("hgih")), (Qwen4, json!("")), (Qwen4, json!(3)), (Qwen38, json!("hgih")), (Qwen38, json!("off")), (Qwen38, json!(true))] {
            let e = err(f, bad.clone());
            assert!(e.contains("output_config.effort: unsupported value") && e.contains("accepted:"), "{f:?} {bad}: {e}");
        }
        let e = err(Qwen4, json!("hgih"));
        assert!(e.contains("off, low, high, xhigh; mapped: none -> off, minimal -> low, medium -> high, max -> xhigh"), "{e}");
    }
}

#[cfg(test)]
mod tool_use_input_tests {
    use super::*;

    fn req(input: Option<Value>) -> Map<String, Value> {
        let mut b = json!({"type": "tool_use", "id": "t", "name": "f"});
        if let Some(i) = input {
            b["input"] = i;
        }
        json!({"messages": [{"role": "user", "content": "go"}, {"role": "assistant", "content": [{"type": "text", "text": "x"}, b]}]})
            .as_object()
            .unwrap()
            .clone()
    }

    #[test]
    fn a_tool_use_input_that_is_not_an_object_is_refused() {
        for bad in [json!([1]), json!("{\"a\": 1}"), json!(5), json!(true)] {
            let e = check_tool_use_inputs(&req(Some(bad.clone()))).expect_err("refused");
            assert!(e.message.starts_with("messages.1.content.1.input: Input should be a valid dictionary (send the tool's arguments as a JSON object"), "{bad}: {e:?}");
            assert_eq!(e.status, StatusCode::BAD_REQUEST);
        }
        for ok in [Some(json!({"a": 1})), Some(Value::Null), None] {
            check_tool_use_inputs(&req(ok)).unwrap();
        }
    }
}
