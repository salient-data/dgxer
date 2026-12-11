//! OpenAI-compatible HTTP API: `/v1/chat/completions`, `/v1/completions`,
//! `/v1/models`, `/tokenize`, `/detokenize`, `/health`, `/metrics`. The
//! router also mounts the Anthropic Messages API (`/v1/messages`,
//! `/v1/messages/count_tokens`) from [`crate::anthropic`], which reuses this
//! module's chat path.
//!
//! Client-visible behavior: the effective chat-template kwargs (server
//! defaults, then `chat_template_kwargs`, then request fields), HTTP 400 for
//! template rejections, `finish_reason` "tool_calls", the `reasoning` message
//! field, usage counting the EOS token, stop strings excluded from the text,
//! and the Prometheus gauge `vllm:num_requests_running` (a metric name that
//! existing dashboards scrape). `reasoning_effort` is
//! mapped by [`template_effort`] onto the three levels the chat template
//! accepts (low, medium, xhigh), so `minimal`, `high` and `max` are served
//! instead of rejected; an effort given in `chat_template_kwargs` still
//! reaches the template unmapped.
//!
//! Further behavior:
//!
//! * `/health` is 200 only while [`Engine::healthy`] (the GPU engine: its
//!   worker thread runs and has warmed up), else 503. With an API key
//!   ([`crate::auth`]), every other route requires it.
//! * Sampling parameters the engine does not implement are HTTP 400 ("X is
//!   not supported by this server") rather than ignored: `best_of` other than
//!   1, a non-empty `logit_bias`, `echo: true`, and `presence_penalty`,
//!   `frequency_penalty` or `repetition_penalty` other than their neutral
//!   0, 0 and 1 (neutral values and null pass). `prompt_logprobs` stays a 400.
//! * `min_p` (0 to 1) reaches the samplers. `min_tokens` holds off the stop
//!   token ids (a grammar mask that bans them, `min_tokens_mask`) and stop
//!   strings until the completion has that many tokens; the mask makes such a
//!   request a constrained lane in the engine (no drafts), so it decodes
//!   slower. With `ignore_eos` no mask is needed (stop tokens end nothing),
//!   and such a request decodes at full speed; only stop strings wait.
//! * `parallel_tool_calls: false` with tools allows at most one call:
//!   `tool_choice` required compiles a one-call grammar, auto ends the
//!   generation at the first call's `</tool_call>` token (an extra stop
//!   token id, which becomes the `stop_reason`).
//! * `usage.prompt_tokens_details.cached_tokens` (also in the streamed usage
//!   chunk) is the prompt tokens the engine's prefix cache served
//!   ([`RequestHandle::cached_tokens`]).
//! * A streamed request with `logprobs` gets them per chunk: each chunk
//!   carries the logprobs of the tokens behind its delta (chat:
//!   `choices[].logprobs.content[]`; completions: the completions shape),
//!   and the final chunk those of tokens no delta showed (such as the EOS).
//! * Image input ([`crate::vision`]) is off by default: image, audio, video
//!   and file parts become omitted notes. With `--vision`, image parts in
//!   user and tool messages are decoded, checked against the caps and counted
//!   (`/tokenize` includes their tokens); a generation request with one gets
//!   501 until the vision tower is built.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::engine::{Engine, EngineEvent, FinishReason, GenerateRequest, Overloaded, RequestHandle, SamplingParams, TokenLogprobs};
use crate::grammar::{GrammarCompiler, GrammarMatcher, GrammarSpec};
use crate::parser::{Delta, ParseOptions, Parsed, Qwen3Grammar, StreamParser};
use crate::stop::{Piece, StopFilter};
use crate::template::{ChatTemplate, messages_for_template, tools_for_template};
use crate::tokenizer::{Detokenizer, Tokenizer};
use crate::vision::{MediaSpan, VisionConfig, VisionTemplate};

pub struct ServerConfig {
    pub model_name: String,
    pub max_model_len: usize,
    /// `--default-chat-template-kwargs` (the service passes `{"enable_thinking": false}`).
    pub default_template_kwargs: Map<String, Value>,
    /// `generation_config.json` defaults.
    pub default_temperature: f32,
    pub default_top_p: f32,
    pub default_top_k: i32,
    pub eos_token_ids: Vec<u32>,
    /// Request body limit for every route. Default [`DEFAULT_MAX_BODY_BYTES`]; override with
    /// `DGX_MAX_BODY_BYTES`. Above it a route answers 413 with a JSON error.
    pub max_body_bytes: usize,
    /// Image input (`--vision`; off by default). See [`crate::vision`].
    pub vision: VisionConfig,
}

/// 64 MiB: a full 262,144-token prompt is a few MB of JSON, so this leaves room for overhead and tool schemas.
/// Every route uses it, /v1/chat/completions and /v1/completions included: axum's 2 MB default is too small
/// for long prompts.
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 << 20;

/// `DGX_MAX_BODY_BYTES` when set to a positive integer, else [`DEFAULT_MAX_BODY_BYTES`].
pub fn max_body_bytes_from_env() -> usize {
    std::env::var("DGX_MAX_BODY_BYTES").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0).unwrap_or(DEFAULT_MAX_BODY_BYTES)
}

/// Rewrites axum's plain-text 413 (body over the limit) into a JSON error that names the limit.
async fn json_413(limit: usize, r: Response) -> Response {
    if r.status() != StatusCode::PAYLOAD_TOO_LARGE {
        return r;
    }
    let msg = format!("request body is larger than the server's limit of {limit} bytes (set DGX_MAX_BODY_BYTES to change it)");
    let body = json!({"error": {"message": msg, "type": "RequestTooLargeError", "param": null, "code": 413}});
    (StatusCode::PAYLOAD_TOO_LARGE, Json(body)).into_response()
}

pub struct AppState {
    pub cfg: ServerConfig,
    pub engine: Arc<dyn Engine>,
    pub tok: Arc<Tokenizer>,
    pub template: ChatTemplate,
    pub qwen3: Qwen3Grammar,
    pub grammars: GrammarCompiler,
    /// The chat template with a sentinel for its image placeholder; `Some`
    /// exactly when [`ServerConfig::vision`] is enabled.
    pub vision: Option<VisionTemplate>,
    pub prompt_tokens_total: AtomicU64,
    pub generation_tokens_total: AtomicU64,
    pub requests_total: AtomicU64,
}

pub fn router(state: Arc<AppState>) -> Router {
    let limit = state.cfg.max_body_bytes;
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/metrics", get(metrics))
        .route("/tokenize", post(tokenize))
        .route("/detokenize", post(detokenize))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .route("/v1/messages", post(crate::anthropic::messages))
        .route("/v1/messages/count_tokens", post(crate::anthropic::count_tokens))
        .route("/v1/responses", post(crate::responses::create))
        .fallback(crate::anthropic::fallback)
        .layer(DefaultBodyLimit::max(limit))
        .layer(axum::middleware::map_response(move |r: Response| json_413(limit, r)))
        .with_state(state)
}

#[derive(Debug)]
pub struct ApiError {
    pub(crate) status: StatusCode,
    pub(crate) message: String,
    pub(crate) param: Option<String>,
}

impl ApiError {
    pub(crate) fn bad(message: impl Into<String>) -> Self {
        Self { status: StatusCode::BAD_REQUEST, message: message.into(), param: None }
    }
    pub(crate) fn bad_param(message: impl Into<String>, param: &str) -> Self {
        Self { status: StatusCode::BAD_REQUEST, message: message.into(), param: Some(param.into()) }
    }
    /// A failed [`Engine::submit`](crate::engine::Engine::submit): 429 when the
    /// engine's wait queue is full ([`Overloaded`]), else 500.
    pub(crate) fn submit(e: anyhow::Error) -> Self {
        let status = if e.is::<Overloaded>() { StatusCode::TOO_MANY_REQUESTS } else { StatusCode::INTERNAL_SERVER_ERROR };
        Self { status, message: e.to_string(), param: None }
    }
}

/// The `Retry-After` header's seconds on a 429 (wait queue full) or 503 (queue
/// timeout): a hint; the queue drains at the rate requests finish. The default of [`retry_after_s`].
pub const RETRY_AFTER_S: u64 = 5;

/// The `Retry-After` seconds: `DGX_RETRY_AFTER_S`, else [`RETRY_AFTER_S`] (read once).
pub fn retry_after_s() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| dgx_model::env_setting("DGX_RETRY_AFTER_S", RETRY_AFTER_S))
}

/// Seconds between keep-alive events on a streaming response (Anthropic `ping` events, Responses SSE
/// comments), which keep a client's idle timer from firing during a long prefill or a long tool call. The
/// default of [`sse_ping`].
pub const SSE_PING_S: u64 = 10;

/// The keep-alive interval: `DGX_SSE_PING_S` seconds (at least 1), else [`SSE_PING_S`] (read once).
pub fn sse_ping() -> std::time::Duration {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_secs(*V.get_or_init(|| dgx_model::env_setting("DGX_SSE_PING_S", SSE_PING_S).max(1)))
}

/// Adds `Retry-After` to a 429 or 503 response.
pub(crate) fn with_retry_after(status: StatusCode, mut resp: Response) -> Response {
    if matches!(status, StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE) {
        resp.headers_mut().insert(axum::http::header::RETRY_AFTER, axum::http::HeaderValue::from(retry_after_s()));
    }
    resp
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let ty = match self.status {
            StatusCode::BAD_REQUEST => "BadRequestError",
            StatusCode::TOO_MANY_REQUESTS => "RateLimitError",
            StatusCode::SERVICE_UNAVAILABLE => "ServiceUnavailableError",
            StatusCode::NOT_IMPLEMENTED => "NotImplementedError",
            _ => "InternalServerError",
        };
        let body = json!({"error": {"message": self.message, "type": ty, "param": self.param, "code": self.status.as_u16()}});
        with_retry_after(self.status, (self.status, Json(body)).into_response())
    }
}

type ApiResult = Result<Response, ApiError>;

pub(crate) fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// 32 random hex characters (the shape of a uuid4 in hex).
pub fn random_hex() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let mut out = String::new();
    for _ in 0..2 {
        let mut h = RandomState::new().build_hasher();
        h.write_u128(SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
        out.push_str(&format!("{:016x}", h.finish()));
    }
    out
}

/// 200 while the engine can serve, 503 otherwise (loading, or its worker stopped).
async fn health(State(st): State<Arc<AppState>>) -> StatusCode {
    if st.engine.healthy() { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE }
}

async fn models(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{
        "id": st.cfg.model_name, "object": "model", "created": now(), "owned_by": "dgxer",
        "root": st.cfg.model_name, "parent": null, "max_model_len": st.cfg.max_model_len,
        // The checkpoint's vision tower is not built yet. With --vision the server
        // parses and counts images but cannot generate from them (501), so this
        // stays false; it becomes true once the server loads the vision tower
        // and generates from images.
        "vision": false,
        "engine": st.engine.describe()}]}))
}

async fn metrics(State(st): State<Arc<AppState>>) -> String {
    let m = &st.cfg.model_name;
    let mut spec = String::new();
    if let Some(c) = st.engine.spec_counters() {
        use std::fmt::Write;
        for (name, v) in [("num_drafts", c.drafts), ("num_draft_tokens", c.draft_tokens), ("num_accepted_tokens", c.accepted_tokens)] {
            let _ = write!(spec, "# TYPE vllm:spec_decode_{name}_total counter\nvllm:spec_decode_{name}_total{{model_name=\"{m}\"}} {v}\n");
        }
        spec.push_str("# TYPE vllm:spec_decode_num_accepted_tokens_per_pos_total counter\n");
        for (j, v) in c.accepted_per_pos.iter().enumerate() {
            let _ = writeln!(spec, "vllm:spec_decode_num_accepted_tokens_per_pos_total{{model_name=\"{m}\",position=\"{j}\"}} {v}");
        }
    }
    spec + &format!(
        "# HELP vllm:num_requests_running Requests generating now.\n# TYPE vllm:num_requests_running gauge\n\
         vllm:num_requests_running{{model_name=\"{m}\"}} {}\n\
         # HELP vllm:num_requests_waiting Requests admitted, not yet generating.\n# TYPE vllm:num_requests_waiting gauge\n\
         vllm:num_requests_waiting{{model_name=\"{m}\"}} {}\n\
         # TYPE vllm:prompt_tokens_total counter\nvllm:prompt_tokens_total{{model_name=\"{m}\"}} {}\n\
         # TYPE vllm:generation_tokens_total counter\nvllm:generation_tokens_total{{model_name=\"{m}\"}} {}\n\
         # TYPE dgx:requests_total counter\ndgx:requests_total{{model_name=\"{m}\"}} {}\n",
        st.engine.running(),
        st.engine.waiting(),
        st.prompt_tokens_total.load(Ordering::Relaxed),
        st.generation_tokens_total.load(Ordering::Relaxed),
        st.requests_total.load(Ordering::Relaxed),
    )
}

// ── request parsing ──────────────────────────────────────────────────────────

/// The reasoning efforts clients may request, on both APIs (OpenAI
/// `reasoning_effort`, Anthropic `output_config.effort`).
pub const REASONING_EFFORTS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// How a requested reasoning effort reaches the chat template, which accepts
/// only `low`, `medium` and `xhigh`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TemplateEffort {
    /// `reasoning_effort` for the template.
    pub effort: &'static str,
    /// The `enable_thinking` the effort implies when the request does not set it.
    pub thinking: bool,
}

/// Maps a client's reasoning effort to the template's, the same way for the
/// OpenAI and the Anthropic API: `minimal` and `low` -> `low`, `medium` ->
/// `medium`, `high`, `xhigh` and `max` -> `xhigh`. `none` turns thinking off
/// and reaches the template as `none` unchanged, so the template decides
/// if thinking is forced on by `chat_template_kwargs`. Any other value is
/// `None` (HTTP 400).
pub fn template_effort(requested: &str) -> Option<TemplateEffort> {
    let on = |e| Some(TemplateEffort { effort: e, thinking: true });
    match requested {
        "none" => Some(TemplateEffort { effort: "none", thinking: false }),
        "minimal" | "low" => on("low"),
        "medium" => on("medium"),
        "high" | "xhigh" | "max" => on("xhigh"),
        _ => None,
    }
}

#[derive(Clone)]
pub(crate) enum ToolChoice {
    None,
    Auto,
    Required,
    Named(String),
}

pub(crate) struct ChatPrep {
    pub(crate) prompt: Vec<u32>,
    pub(crate) thinking: bool,
    pub(crate) tools: Vec<Value>,
    pub(crate) tool_choice: ToolChoice,
    pub(crate) include_reasoning: bool,
    /// The request's accepted images, in prompt order (vision on only; empty
    /// otherwise). Each span's `<|image_pad|>` tokens are in `prompt`.
    pub(crate) media: Vec<MediaSpan>,
}

/// Renders and tokenizes a chat request (request parameters, chat template,
/// tokenizer) and rejects a prompt that fills the context.
fn prepare_chat(st: &AppState, body: &Value) -> Result<ChatPrep, ApiError> {
    let prep = render_chat(st, body)?;
    if prep.prompt.len() >= st.cfg.max_model_len {
        return Err(ApiError::bad(format!(
            "This model's maximum context length is {} tokens. However, your request has {} input tokens.",
            st.cfg.max_model_len,
            prep.prompt.len()
        )));
    }
    Ok(prep)
}

/// [`prepare_chat`] without the context-length check (token counting).
pub(crate) fn render_chat(st: &AppState, body: &Value) -> Result<ChatPrep, ApiError> {
    let messages = body.get("messages").and_then(Value::as_array).ok_or_else(|| ApiError::bad_param("messages is required", "messages"))?;
    if messages.is_empty() {
        return Err(ApiError::bad_param("messages must not be empty", "messages"));
    }
    let tools: Vec<Value> = match body.get("tools") {
        Some(Value::Array(t)) => t.clone(),
        Some(Value::Null) | None => Vec::new(),
        Some(_) => return Err(ApiError::bad_param("tools must be a list", "tools")),
    };
    let tool_choice = match body.get("tool_choice") {
        None | Some(Value::Null) => {
            if tools.is_empty() {
                ToolChoice::None
            } else {
                ToolChoice::Auto
            }
        }
        Some(Value::String(s)) if s == "none" => ToolChoice::None,
        Some(Value::String(s)) if s == "auto" => ToolChoice::Auto,
        Some(Value::String(s)) if s == "required" => ToolChoice::Required,
        Some(Value::Object(o)) => {
            let name = o.get("function").and_then(|f| f.get("name")).and_then(Value::as_str).ok_or_else(|| ApiError::bad_param("tool_choice.function.name is required", "tool_choice"))?;
            if !tools.iter().any(|t| t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str) == Some(name)) {
                return Err(ApiError::bad_param(format!("Tool '{name}' has not been passed in `tools`."), "tool_choice"));
            }
            ToolChoice::Named(name.to_string())
        }
        Some(_) => return Err(ApiError::bad_param("invalid tool_choice", "tool_choice")),
    };
    if !matches!(tool_choice, ToolChoice::None | ToolChoice::Auto) && tools.is_empty() {
        return Err(ApiError::bad_param("When using `tool_choice`, `tools` must be set.", "tool_choice"));
    }
    let effort = match body.get("reasoning_effort") {
        None | Some(Value::Null) => None,
        Some(Value::String(e)) if template_effort(e).is_some() => template_effort(e),
        Some(e) => {
            return Err(ApiError::bad_param(
                format!("reasoning_effort must be one of {REASONING_EFFORTS:?}, got {e}"),
                "reasoning_effort",
            ));
        }
    };
    // Effective template kwargs: server defaults, then the request's
    // chat_template_kwargs, then the request's own fields (a null value does
    // not override an earlier one).
    let mut kw = st.cfg.default_template_kwargs.clone();
    let user_kw = body.get("chat_template_kwargs").and_then(Value::as_object).cloned().unwrap_or_default();
    for (k, v) in &user_kw {
        kw.insert(k.clone(), v.clone());
    }
    kw.insert("add_generation_prompt".into(), body.get("add_generation_prompt").cloned().unwrap_or(json!(true)));
    // The request's own reasoning_effort is mapped to the template's three
    // levels; one given in chat_template_kwargs reaches the template as is.
    if let Some(e) = effort {
        kw.insert("reasoning_effort".into(), json!(e.effort));
        if !user_kw.contains_key("enable_thinking") {
            kw.insert("enable_thinking".into(), json!(e.thinking));
        }
    }
    let thinking = kw.get("enable_thinking").and_then(Value::as_bool).unwrap_or(true);
    let (msgs, mut media) = match &st.vision {
        Some(_) => vision_content(messages, &st.cfg.vision)?,
        None => (text_only_content(messages)?, Vec::new()),
    };
    let msgs = messages_for_template(&msgs);
    let tmpl_tools = if tools.is_empty() { None } else { Some(tools_for_template(&tools)) };
    let prompt = match &st.vision {
        // A request with images renders with the sentinel template; every other
        // request renders exactly as with vision off.
        Some(v) if !media.is_empty() => {
            let text = v.template.render(&msgs, tmpl_tools.as_ref(), &kw).map_err(|e| ApiError::bad(e.0))?;
            let counts: Vec<usize> = media.iter().map(|m| m.tokens).collect();
            let (prompt, offsets) = st.tok.encode_with_media(&text, &v.sentinel, &counts).map_err(|e| ApiError {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                message: format!("placing the request's images in the prompt failed: {e}"),
                param: None,
            })?;
            for (m, o) in media.iter_mut().zip(offsets) {
                m.offset = o;
            }
            prompt
        }
        _ => {
            let text = st.template.render(&msgs, tmpl_tools.as_ref(), &kw).map_err(|e| ApiError::bad(e.0))?;
            st.tok.encode(&text)
        }
    };
    let include_reasoning = body.get("include_reasoning").and_then(Value::as_bool).unwrap_or(true);
    Ok(ChatPrep { prompt, thinking, tools, tool_choice, include_reasoning, media })
}

/// The text that stands in for content the text-only model cannot read (an
/// image, audio, a document), on both APIs. Rejecting it instead would fail
/// every later turn, since clients resend the history.
pub(crate) fn omitted(kind: &str) -> String {
    match kind {
        "image" | "document" | "audio" | "video" | "file" => format!("[{kind} omitted: this server's model reads text only]"),
        t => format!("[{t} block omitted]"),
    }
}

/// What an OpenAI content part holds: `None` for text, else the kind of
/// media it carries, or an error for a type this server does not know.
fn media_kind(part: &Value) -> Result<Option<&'static str>, String> {
    let ty = part.get("type").and_then(Value::as_str);
    let has = |k: &str| part.get(k).is_some();
    Ok(match ty {
        Some("text") => None,
        Some("image_url" | "image" | "input_image") => Some("image"),
        Some("input_audio" | "audio" | "audio_url") => Some("audio"),
        Some("video_url" | "video") => Some("video"),
        Some("file" | "input_file") => Some("file"),
        Some(t) => return Err(format!("unsupported content part type '{t}'")),
        // An untyped part with text is text, whatever other keys it carries.
        None if has("text") => None,
        None if has("image_url") || has("image") => Some("image"),
        None if has("video") => Some("video"),
        None => return Err("content part has no type".into()),
    })
}

/// The messages with every non-text content part replaced by its
/// [`omitted`] note, as the Anthropic route does: the checkpoint's template
/// would otherwise turn an image part into `<|vision_start|><|image_pad|>`
/// tokens with nothing behind them. A message with a media part becomes one
/// string, its parts joined with blank lines (the Anthropic route's join). A
/// part list of text only keeps its form, each part reduced to `type` and
/// `text`, so the template renders it exactly as it renders text parts.
fn text_only_content(messages: &[Value]) -> Result<Vec<Value>, ApiError> {
    messages.iter().enumerate().map(|(i, m)| text_only_message(i, m)).collect()
}

/// The kinds ([`media_kind`]) of the content parts of message `i`.
fn part_kinds(i: usize, parts: &[Value]) -> Result<Vec<Option<&'static str>>, ApiError> {
    let mut kinds = Vec::with_capacity(parts.len());
    for (j, p) in parts.iter().enumerate() {
        let k = if p.is_object() { media_kind(p) } else { Err("content part must be an object".into()) };
        kinds.push(k.map_err(|e| ApiError::bad_param(format!("messages.{i}.content.{j}: {e}"), "messages"))?);
    }
    Ok(kinds)
}

fn part_text(p: &Value) -> Value {
    p.get("text").cloned().unwrap_or(Value::Null)
}

/// Message `i` of [`text_only_content`].
fn text_only_message(i: usize, m: &Value) -> Result<Value, ApiError> {
    let Some(Value::Array(parts)) = m.get("content") else {
        return Ok(m.clone());
    };
    let kinds = part_kinds(i, parts)?;
    let content = if kinds.iter().all(Option::is_none) {
        Value::Array(parts.iter().map(|p| json!({"type": "text", "text": part_text(p)})).collect())
    } else {
        let pieces: Vec<String> = parts
            .iter()
            .zip(&kinds)
            .map(|(p, k)| match k {
                Some(k) => omitted(k),
                None => match part_text(p) {
                    Value::String(s) => s,
                    Value::Null => String::new(),
                    v => v.to_string(),
                },
            })
            .collect();
        Value::String(pieces.join("\n\n"))
    };
    let mut m = m.clone();
    m["content"] = content;
    Ok(m)
}

/// The URL of an OpenAI image part: `image_url` (a string or `{"url"}`), else
/// `image` (the same forms). An `input_image` part that names a stored file
/// (`file_id`) instead is an error: this server stores no files.
fn image_part_url(p: &Value) -> Result<&str, String> {
    fn url(v: &Value) -> Option<&str> {
        match v {
            Value::String(s) => Some(s.as_str()),
            Value::Object(o) => o.get("url").and_then(Value::as_str),
            _ => None,
        }
    }
    if let Some(u) = p.get("image_url").and_then(url).or_else(|| p.get("image").and_then(url)) {
        return Ok(u);
    }
    if p.get("file_id").is_some_and(|f| !f.is_null()) {
        return Err("file_id is not supported: this server stores no files; send the image inline as a data:image/<type>;base64,<data> URI".into());
    }
    Err("the image part has no image_url".into())
}

/// [`text_only_content`] with vision on. In user and tool messages each image
/// part is decoded and checked ([`crate::vision::parse_image`]) and becomes
/// `{"type": "image"}`, which the template renders as its image placeholder;
/// such a message keeps its part list (text parts reduced to `type` and
/// `text`, other media as text parts holding the omitted note, as video must
/// be sent as frames). Messages without an image, and images in system or
/// assistant messages, are as with vision off. Returns the messages and the
/// accepted images in order, after the per-request media-token cap.
fn vision_content(messages: &[Value], cfg: &VisionConfig) -> Result<(Vec<Value>, Vec<MediaSpan>), ApiError> {
    let mut out = Vec::with_capacity(messages.len());
    let mut media: Vec<MediaSpan> = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        let parts = match m.get("content") {
            Some(Value::Array(parts)) if matches!(role, "user" | "tool") => parts,
            _ => {
                out.push(text_only_message(i, m)?);
                continue;
            }
        };
        let kinds = part_kinds(i, parts)?;
        if !kinds.contains(&Some("image")) {
            out.push(text_only_message(i, m)?);
            continue;
        }
        let mut content = Vec::with_capacity(parts.len());
        for (j, (p, k)) in parts.iter().zip(&kinds).enumerate() {
            content.push(match k {
                None => json!({"type": "text", "text": part_text(p)}),
                Some("image") => {
                    let span = image_part_url(p).and_then(|u| crate::vision::parse_image(u, cfg)).map_err(|e| {
                        ApiError::bad_param(format!("messages.{i}.content.{j}: image {} of the request: {e}", media.len() + 1), "messages")
                    })?;
                    media.push(span);
                    json!({"type": "image"})
                }
                Some(k) => json!({"type": "text", "text": omitted(k)}),
            });
        }
        let mut m = m.clone();
        m["content"] = Value::Array(content);
        out.push(m);
    }
    let total: usize = media.iter().map(|m| m.tokens).sum();
    if let Some(e) = crate::vision::check_media_tokens(total, cfg) {
        return Err(ApiError::bad_param(e, "messages"));
    }
    Ok((out, media))
}

fn stop_strings(body: &Value) -> Result<Vec<String>, ApiError> {
    match body.get("stop") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s.clone()]),
        Some(Value::Array(a)) => a.iter().map(|v| v.as_str().map(str::to_string).ok_or_else(|| ApiError::bad_param("stop must be strings", "stop"))).collect(),
        Some(_) => Err(ApiError::bad_param("stop must be a string or a list of strings", "stop")),
    }
}

/// Sampling parameters of a request. With `clamp_max_tokens`, a `max_tokens`
/// larger than the room left in the context is cut to that room (the
/// Anthropic API, whose clients send a fixed output budget) instead of
/// rejected.
fn sampling(st: &AppState, body: &Value, prompt_len: usize, clamp_max_tokens: bool) -> Result<SamplingParams, ApiError> {
    reject_unsupported(body)?;
    let f = |k: &str| body.get(k).and_then(Value::as_f64);
    if let Some(n) = body.get("n").and_then(Value::as_u64)
        && n != 1 {
            return Err(ApiError::bad_param("only n=1 is supported", "n"));
        }
    let room = st.cfg.max_model_len.saturating_sub(prompt_len) as u64;
    let mut max_tokens = body.get("max_completion_tokens").or_else(|| body.get("max_tokens")).and_then(Value::as_u64).unwrap_or(room);
    if clamp_max_tokens {
        max_tokens = max_tokens.min(room);
    }
    if max_tokens > room {
        return Err(ApiError::bad_param(
            format!("max_tokens ({max_tokens}) plus the prompt ({prompt_len}) exceeds the maximum context length {}", st.cfg.max_model_len),
            "max_tokens",
        ));
    }
    let mut stop_ids = st.cfg.eos_token_ids.clone();
    if let Some(Value::Array(a)) = body.get("stop_token_ids") {
        stop_ids.extend(a.iter().filter_map(Value::as_u64).map(|x| x as u32));
    }
    let top_logprobs = body.get("top_logprobs").and_then(Value::as_u64);
    let logprobs = match body.get("logprobs") {
        Some(Value::Bool(true)) => Some(top_logprobs.unwrap_or(0) as u32),
        Some(Value::Number(n)) => Some(n.as_u64().unwrap_or(0) as u32), // completions API: an int
        _ => None,
    };
    if logprobs.is_some_and(|k| k > 20) {
        return Err(ApiError::bad_param("top_logprobs must be at most 20", "top_logprobs"));
    }
    let min_p = match body.get("min_p") {
        None | Some(Value::Null) => 0.0,
        Some(v) => match v.as_f64() {
            Some(x) if (0.0..=1.0).contains(&x) => x as f32,
            _ => return Err(ApiError::bad_param(format!("min_p must be a number from 0 to 1, got {v}"), "min_p")),
        },
    };
    let min_tokens = match body.get("min_tokens") {
        None | Some(Value::Null) => 0,
        Some(v) => match v.as_u64() {
            Some(n) if n <= max_tokens => n,
            Some(n) => return Err(ApiError::bad_param(format!("min_tokens ({n}) must be at most max_tokens ({max_tokens})"), "min_tokens")),
            None => return Err(ApiError::bad_param(format!("min_tokens must be a non-negative integer, got {v}"), "min_tokens")),
        },
    };
    Ok(SamplingParams {
        temperature: f("temperature").unwrap_or(st.cfg.default_temperature as f64) as f32,
        top_p: f("top_p").unwrap_or(st.cfg.default_top_p as f64) as f32,
        top_k: body.get("top_k").and_then(Value::as_i64).unwrap_or(st.cfg.default_top_k as i64) as i32,
        seed: body.get("seed").and_then(Value::as_u64),
        max_tokens: max_tokens as u32,
        stop_token_ids: stop_ids,
        ignore_eos: body.get("ignore_eos").and_then(Value::as_bool).unwrap_or(false),
        logprobs,
        min_p,
        min_tokens: min_tokens as u32,
    })
}

/// HTTP 400 for sampling parameters this server does not implement, unless
/// they hold their neutral value (or null): a client that relies on one
/// learns it was not applied instead of getting silently different output.
fn reject_unsupported(body: &Value) -> Result<(), ApiError> {
    let unsupported = |k: &str| ApiError::bad_param(format!("{k} is not supported by this server"), k);
    let set = |k: &str| body.get(k).filter(|v| !v.is_null());
    if set("best_of").is_some_and(|v| v.as_u64() != Some(1)) {
        return Err(unsupported("best_of"));
    }
    if set("logit_bias").is_some_and(|v| !v.as_object().is_some_and(Map::is_empty)) {
        return Err(unsupported("logit_bias"));
    }
    if set("echo").is_some_and(|v| v != &Value::Bool(false)) {
        return Err(unsupported("echo"));
    }
    for (k, neutral) in [("presence_penalty", 0.0), ("frequency_penalty", 0.0), ("repetition_penalty", 1.0)] {
        if set(k).is_some_and(|v| v.as_f64() != Some(neutral)) {
            return Err(unsupported(k));
        }
    }
    Ok(())
}

/// `min_tokens` as a token mask: until the completion has that many tokens,
/// the request's stop token ids are banned (on top of its grammar, if any).
/// Nothing for `min_tokens` 0, nor with `ignore_eos`, whose stop tokens end
/// nothing. The mask makes the request a constrained lane in the engine (one
/// token per round, no drafts, for the whole request), so only requests that
/// ask for `min_tokens` pay for it; everything else keeps its grammar as is.
pub(crate) fn min_tokens_mask(grammar: Option<GrammarMatcher>, p: &SamplingParams) -> Option<GrammarMatcher> {
    if p.min_tokens == 0 || p.ignore_eos {
        return grammar;
    }
    Some(grammar.unwrap_or_else(GrammarMatcher::unconstrained).ban_until(p.stop_token_ids.clone(), p.min_tokens))
}

/// `parallel_tool_calls: false` on a request that may call tools: at most one call.
fn one_tool_call(body: &Value, prep: &ChatPrep) -> bool {
    body.get("parallel_tool_calls").and_then(Value::as_bool) == Some(false) && !prep.tools.is_empty() && !matches!(prep.tool_choice, ToolChoice::None)
}

/// The structured-output constraint of a chat request, if any. A forced tool
/// choice wins over response_format: the forced call's argument schema is the
/// constraint, and response_format is ignored.
fn grammar_spec(body: &Value, prep: Option<&ChatPrep>) -> Result<Option<GrammarSpec>, ApiError> {
    if let Some(p) = prep {
        let params_of = |name: &str| {
            p.tools
                .iter()
                .find_map(|t| {
                    let f = t.get("function")?;
                    (f.get("name")?.as_str()? == name).then(|| f.get("parameters").cloned().unwrap_or(json!({})))
                })
                .unwrap_or(json!({}))
        };
        match &p.tool_choice {
            ToolChoice::Named(n) => return Ok(Some(GrammarSpec::NamedTool { name: n.clone(), parameters: params_of(n) })),
            ToolChoice::Required => {
                let all = p
                    .tools
                    .iter()
                    .filter_map(|t| t.get("function")?.get("name")?.as_str().map(str::to_string))
                    .map(|n| {
                        let params = params_of(&n);
                        (n, params)
                    })
                    .collect();
                return Ok(Some(if one_tool_call(body, p) { GrammarSpec::OneOfTools(all) } else { GrammarSpec::AnyTools(all) }));
            }
            _ => {}
        }
    }
    let so = body.get("structured_outputs").cloned().unwrap_or(Value::Null);
    let pick = |k: &str| so.get(k).or_else(|| body.get(format!("guided_{k}"))).filter(|v| !v.is_null()).cloned();
    if let Some(j) = pick("json") {
        let schema = if let Value::String(s) = &j { serde_json::from_str(s).map_err(|e| ApiError::bad(format!("json schema: {e}")))? } else { j };
        return Ok(Some(GrammarSpec::JsonSchema(schema)));
    }
    if let Some(Value::String(r)) = pick("regex") {
        return Ok(Some(GrammarSpec::Regex(r)));
    }
    if let Some(Value::Array(c)) = pick("choice") {
        return Ok(Some(GrammarSpec::Choice(c.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())));
    }
    if let Some(Value::String(g)) = pick("grammar") {
        return Ok(Some(GrammarSpec::Lark(g)));
    }
    match body.get("response_format").and_then(|r| r.get("type")).and_then(Value::as_str) {
        Some("json_object") => Ok(Some(GrammarSpec::JsonObject)),
        Some("json_schema") => {
            let schema = body["response_format"].get("json_schema").and_then(|j| j.get("schema")).cloned().unwrap_or(json!({}));
            Ok(Some(GrammarSpec::JsonSchema(schema)))
        }
        Some("text") | None => Ok(None),
        Some(other) => Err(ApiError::bad_param(format!("unsupported response_format type {other}"), "response_format")),
    }
}

// ── generation driver ────────────────────────────────────────────────────────

/// What a finished generation produced.
pub(crate) struct Outcome {
    pub(crate) completion_tokens: usize,
    pub(crate) token_ids: Vec<u32>,
    pub(crate) logprobs: Vec<(u32, TokenLogprobs)>,
    pub(crate) finish: FinishReason,
    /// The matched stop string (a JSON string) or the stop token id (a number).
    pub(crate) stop_reason: Option<Value>,
    pub(crate) error: Option<String>,
    /// The error is [`EngineEvent::Unavailable`] (the request timed out waiting
    /// for admission): 503 rather than 500.
    pub(crate) unavailable: bool,
    /// Prompt tokens the engine's prefix cache served ([`RequestHandle::cached_tokens`]).
    pub(crate) cached_tokens: usize,
}

impl Outcome {
    /// The error's HTTP status: 503 for a queue timeout, else 500.
    pub(crate) fn error_status(&self) -> StatusCode {
        if self.unavailable { StatusCode::SERVICE_UNAVAILABLE } else { StatusCode::INTERNAL_SERVER_ERROR }
    }

    /// The error response of a non-streaming request whose generation failed.
    pub(crate) fn api_error(&self) -> Option<ApiError> {
        self.error.as_ref().map(|e| ApiError { status: self.error_status(), message: e.clone(), param: None })
    }
}

/// Drives one engine request: applies stop strings, feeds released pieces to
/// `on_piece`, and returns the outcome. `on_piece` returning false (the
/// client is gone) cancels the request at once, as does dropping the future
/// (the handle cancels on drop).
pub(crate) async fn drive(st: &AppState, handle: RequestHandle, stops: Vec<String>, mut on_piece: impl FnMut(Piece) -> bool) -> Outcome {
    drive_full(st, handle, stops, 0, |p, _| on_piece(p)).await
}

/// [`drive`] with `min_tokens` (stop strings are not matched before the
/// completion has that many tokens, counted in tokens) and, with each
/// released piece, its token's id and logprobs (None for a token without).
pub(crate) async fn drive_full(
    st: &AppState,
    mut handle: RequestHandle,
    stops: Vec<String>,
    min_tokens: u32,
    mut on_piece: impl FnMut(Piece, Option<(u32, &TokenLogprobs)>) -> bool,
) -> Outcome {
    let mut det = Detokenizer::new();
    let mut filter = StopFilter::new(stops);
    let mut out = Outcome { completion_tokens: 0, token_ids: Vec::new(), logprobs: Vec::new(), finish: FinishReason::Length, stop_reason: None, error: None, unavailable: false, cached_tokens: 0 };
    // For each token not yet released, in order, its index in out.logprobs: a
    // released piece is the next such token, whole or cut by a stop string.
    let mut unreleased: VecDeque<Option<usize>> = VecDeque::new();
    while let Some(ev) = handle.next().await {
        match ev {
            EngineEvent::Token { id, logprobs } => {
                out.completion_tokens += 1;
                out.token_ids.push(id);
                unreleased.push_back(logprobs.is_some().then_some(out.logprobs.len()));
                if let Some(l) = logprobs {
                    out.logprobs.push((id, l));
                }
                let text = det.push(&st.tok, id);
                let piece = Piece { id: Some(id), text };
                let released = if out.completion_tokens < min_tokens as usize { vec![piece] } else { filter.push(piece) };
                let mut alive = true;
                for p in released {
                    let lp = unreleased.pop_front().flatten().map(|i| (out.logprobs[i].0, &out.logprobs[i].1));
                    alive &= on_piece(p, lp);
                }
                if !alive {
                    out.finish = FinishReason::Cancelled;
                    handle.cancel();
                    break;
                }
                if let Some(s) = &filter.matched {
                    out.finish = FinishReason::Stop;
                    out.stop_reason = Some(json!(s));
                    handle.cancel();
                    break;
                }
            }
            EngineEvent::Finished(r) => {
                out.finish = r;
                if r == FinishReason::Stop
                    && let Some(&last) = out.token_ids.last() {
                        out.stop_reason = Some(json!(last));
                    }
                break;
            }
            EngineEvent::Error(e) => {
                out.error = Some(e);
                break;
            }
            EngineEvent::Unavailable(e) => {
                out.error = Some(e);
                out.unavailable = true;
                break;
            }
        }
    }
    if filter.matched.is_none() && out.finish != FinishReason::Cancelled {
        // Text the detokenizer still holds at the end (an incomplete UTF-8 sequence: a
        // byte-fragment token, e.g. the only token of a max_tokens 1 request), decoded
        // lossily (U+FFFD for invalid bytes), so it is not dropped. It goes through the stop filter like
        // any text; it has no token of its own, so it takes no logprobs entry.
        let tail = det.flush(&st.tok);
        let mut pieces = if tail.is_empty() { Vec::new() } else { filter.push(Piece { id: None, text: tail }) };
        if let Some(s) = &filter.matched {
            out.finish = FinishReason::Stop;
            out.stop_reason = Some(json!(s));
        } else {
            pieces.extend(filter.flush());
        }
        for p in pieces {
            // Only a piece that came from a token has a logprobs entry; the
            // detokenizer's tail and text cut by a stop string have none.
            let lp = if p.id.is_some() { unreleased.pop_front().flatten().map(|i| (out.logprobs[i].0, &out.logprobs[i].1)) } else { None };
            on_piece(p, lp);
        }
    }
    out.cached_tokens = handle.cached_tokens();
    st.generation_tokens_total.fetch_add(out.completion_tokens as u64, Ordering::Relaxed);
    out
}

/// Awaits a streaming request's generation unless its client disconnects
/// first. On a disconnect the generation future is dropped, and with it the
/// request handle, which cancels the request at once, also during a prefill
/// that has not produced a token for `drive` to notice the disconnect on.
pub(crate) async fn until_closed<T>(tx: &mpsc::UnboundedSender<T>, generation: impl std::future::Future<Output = Outcome>) -> Option<Outcome> {
    tokio::select! {
        biased;
        out = generation => Some(out),
        _ = tx.closed() => None,
    }
}

fn finish_str(r: FinishReason) -> &'static str {
    match r {
        FinishReason::Stop | FinishReason::GrammarDone => "stop",
        FinishReason::Length => "length",
        FinishReason::Cancelled => "abort",
    }
}

fn token_str(st: &AppState, id: u32, as_ids: bool) -> String {
    if as_ids { format!("token_id:{id}") } else { st.tok.decode(&[id]) }
}

fn chat_logprobs(st: &AppState, lps: &[(u32, TokenLogprobs)], k: u32, as_ids: bool) -> Value {
    let content: Vec<Value> = lps
        .iter()
        .map(|(id, l)| {
            let t = token_str(st, *id, as_ids);
            let top: Vec<Value> = l
                .top
                .iter()
                .take(k as usize)
                .map(|(tid, lp)| {
                    let tt = token_str(st, *tid, as_ids);
                    json!({"token": tt, "logprob": lp, "bytes": tt.as_bytes()})
                })
                .collect();
            json!({"token": t, "logprob": l.logprob, "bytes": t.as_bytes(), "top_logprobs": top})
        })
        .collect();
    json!({"content": content})
}

fn tool_call_json(c: &crate::parser::ParsedCall, index: Option<usize>) -> Value {
    let mut v = json!({"id": format!("chatcmpl-tool-{}", random_hex()), "type": "function",
                       "function": {"name": c.name, "arguments": c.arguments}});
    if let Some(i) = index {
        v["index"] = json!(i);
    }
    v
}

// ── /v1/chat/completions ─────────────────────────────────────────────────────

/// A chat request admitted to the engine.
pub(crate) struct ChatRun {
    pub(crate) prep: ChatPrep,
    pub(crate) handle: RequestHandle,
    pub(crate) stops: Vec<String>,
    pub(crate) opt: ParseOptions,
    pub(crate) want_lp: Option<u32>,
    /// `min_tokens`, for [`drive_full`] (0: off).
    pub(crate) min_tokens: u32,
}

/// Renders a chat request (OpenAI form), builds its sampling parameters,
/// stop strings, grammar and parser options, and submits it. Both the OpenAI
/// and the Anthropic chat endpoints start generation here.
pub(crate) fn start_chat(st: &AppState, body: &Value, clamp_max_tokens: bool) -> Result<ChatRun, ApiError> {
    let prep = prepare_chat(st, body)?;
    submit_chat(st, body, prep, clamp_max_tokens)
}

/// [`start_chat`] for a request already rendered by [`render_chat`] (whose
/// caller has checked the context length).
pub(crate) fn submit_chat(st: &AppState, body: &Value, prep: ChatPrep, clamp_max_tokens: bool) -> Result<ChatRun, ApiError> {
    let mut params = sampling(st, body, prep.prompt.len(), clamp_max_tokens)?;
    // parallel_tool_calls false under tool_choice auto: the first call's
    // `</tool_call>` ends the generation (required compiles a one-call grammar
    // in grammar_spec; a named tool is one call already).
    if matches!(prep.tool_choice, ToolChoice::Auto) && one_tool_call(body, &prep) {
        params.stop_token_ids.push(st.grammars.tool_call_end);
    }
    let stops = stop_strings(body)?;
    let grammar = match grammar_spec(body, Some(&prep))? {
        Some(spec) => Some(st.grammars.compile(&spec).map_err(|e| ApiError::bad(format!("structured output: {e}")))?),
        None => None,
    };
    let grammar = min_tokens_mask(grammar, &params);
    let min_tokens = params.min_tokens;
    let opt = ParseOptions {
        thinking: prep.thinking,
        tools: prep.tools.clone(),
        suppress_tool_calls: matches!(prep.tool_choice, ToolChoice::None) && !prep.tools.is_empty(),
    };
    let want_lp = params.logprobs;
    // The checks above passed; the engine cannot take images yet.
    if !prep.media.is_empty() {
        return Err(ApiError { status: StatusCode::NOT_IMPLEMENTED, message: crate::vision::not_built_message(&prep.media), param: None });
    }
    st.prompt_tokens_total.fetch_add(prep.prompt.len() as u64, Ordering::Relaxed);
    let handle = st
        .engine
        .clone()
        .submit(GenerateRequest { prompt: prep.prompt.clone(), params, grammar })
        .map_err(ApiError::submit)?;
    Ok(ChatRun { prep, handle, stops, opt, want_lp, min_tokens })
}

async fn chat(State(st): State<Arc<AppState>>, Json(body): Json<Value>) -> ApiResult {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    let ChatRun { prep, handle, stops, opt, want_lp, min_tokens } = start_chat(&st, &body, false)?;
    let as_ids = body.get("return_tokens_as_token_ids").and_then(Value::as_bool).unwrap_or(false);
    let return_ids = body.get("return_token_ids").and_then(Value::as_bool).unwrap_or(false);
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = body.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    let prompt_len = prep.prompt.len();
    let id = format!("chatcmpl-{}", random_hex());
    let created = now();
    let model = st.cfg.model_name.clone();

    if !stream {
        let mut sp = StreamParser::new(opt);
        let out = drive_full(&st, handle, stops, min_tokens, |p, _| {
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
        let msg = chat_message(&prep, parsed);
        let has_calls = msg["tool_calls"].as_array().is_some_and(|a| !a.is_empty());
        let mut choice = json!({
            "index": 0, "message": msg,
            "logprobs": want_lp.filter(|_| prep.include_reasoning).map(|k| chat_logprobs(&st, &out.logprobs, k, as_ids)),
            "finish_reason": resolve_finish(out.finish, has_calls, &prep.tool_choice),
            "stop_reason": out.stop_reason,
        });
        if return_ids {
            choice["token_ids"] = json!(out.token_ids);
        }
        let mut resp = json!({
            "id": id, "object": "chat.completion", "created": created, "model": model, "choices": [choice],
            "usage": {"prompt_tokens": prompt_len, "total_tokens": prompt_len + out.completion_tokens,
                      "completion_tokens": out.completion_tokens, "prompt_tokens_details": {"cached_tokens": out.cached_tokens}},
        });
        if return_ids {
            resp["prompt_token_ids"] = json!(prep.prompt);
        }
        return Ok(Json(resp).into_response());
    }

    // Streaming: a task drives generation and sends SSE events; when the
    // client disconnects, the receiver is dropped, and `until_closed` drops
    // the generation future (or a failed send ends it), which drops the
    // handle and cancels the request.
    let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let st2 = st.clone();
    tokio::spawn(async move {
        let chunk = |delta: Value, finish: Option<Value>, extra: Option<(&str, Value)>| {
            let mut c = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                               "choices": [{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}]});
            if let Some((k, v)) = extra {
                c["choices"][0][k] = v;
            }
            Event::default().data(c.to_string())
        };
        // The role chunk goes out with the first generated piece, on the
        // first engine output, not when the request is accepted. Clients
        // time prefill to the first chunk with `choices` (their
        // time-to-first-response); sending it before prefill
        // makes prefill look instantaneous.
        let mut role_sent = false;
        let role_chunk = chunk(json!({"role": "assistant", "content": ""}), None, None);
        let mut sp = StreamParser::new(opt);
        let mut calls_sent = 0usize;
        let tx2 = tx.clone();
        let include_reasoning = prep.include_reasoning;
        // With logprobs: those of the tokens since the last chunk; each chunk
        // carries the ones behind its delta, the final chunk the rest.
        let mut pending_lp: Vec<(u32, TokenLogprobs)> = Vec::new();
        let send_delta = |d: Delta, calls_sent: &mut usize, pending_lp: &mut Vec<(u32, TokenLogprobs)>| -> bool {
            let mut delta = Map::new();
            if let Some(r) = d.reasoning.filter(|_| include_reasoning) {
                delta.insert("reasoning".into(), json!(r));
            }
            if let Some(c) = d.content {
                delta.insert("content".into(), json!(c));
            }
            if !d.tool_calls.is_empty() && !matches!(prep.tool_choice, ToolChoice::None) {
                let calls: Vec<Value> = d.tool_calls.iter().enumerate().map(|(i, c)| tool_call_json(c, Some(*calls_sent + i))).collect();
                *calls_sent += calls.len();
                delta.insert("tool_calls".into(), json!(calls));
            }
            if delta.is_empty() {
                return true;
            }
            let lp = want_lp.map(|k| ("logprobs", chat_logprobs(&st2, &pending_lp[..], k, as_ids)));
            pending_lp.clear();
            tx2.send(Ok(chunk(Value::Object(delta), None, lp))).is_ok()
        };
        let mut alive = true;
        let generation = drive_full(&st2, handle, stops, min_tokens, |p, lp| {
            if !alive || tx.is_closed() {
                alive = false;
                return false;
            }
            if let (Some(_), Some((tid, l))) = (want_lp, lp) {
                pending_lp.push((tid, l.clone()));
            }
            if !role_sent {
                role_sent = true;
                if tx.send(Ok(role_chunk.clone())).is_err() {
                    alive = false;
                    return false;
                }
            }
            let d = match p.id {
                Some(i) => sp.push(&st2.qwen3, &st2.tok, i, &p.text),
                None => sp.push_text(&st2.qwen3, &p.text),
            };
            alive = send_delta(d, &mut calls_sent, &mut pending_lp);
            alive
        });
        let Some(out) = until_closed(&tx, generation).await else { return };
        if !alive || tx.is_closed() {
            return;
        }
        if let Some(e) = &out.error {
            let _ = tx.send(Ok(Event::default().data(json!({"error": {"message": e, "code": out.error_status().as_u16()}}).to_string())));
            let _ = tx.send(Ok(Event::default().data("[DONE]")));
            return;
        }
        if !role_sent && tx.send(Ok(role_chunk)).is_err() {
            return;
        }
        let d = sp.finish(&st2.qwen3, "");
        send_delta(d, &mut calls_sent, &mut pending_lp);
        let finish = resolve_finish(out.finish, calls_sent > 0, &prep.tool_choice);
        let mut last = chunk(json!({}), Some(json!(finish)), Some(("stop_reason", out.stop_reason.clone().unwrap_or(Value::Null))));
        if let Some(k) = want_lp {
            let mut c = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                               "choices": [{"index": 0, "delta": {}, "finish_reason": finish, "stop_reason": out.stop_reason,
                                            "logprobs": chat_logprobs(&st2, &pending_lp, k, as_ids)}]});
            if return_ids {
                c["choices"][0]["token_ids"] = json!(out.token_ids);
            }
            last = Event::default().data(c.to_string());
        }
        let _ = tx.send(Ok(last));
        if include_usage {
            let u = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [],
                           "usage": {"prompt_tokens": prompt_len, "total_tokens": prompt_len + out.completion_tokens,
                                     "completion_tokens": out.completion_tokens, "prompt_tokens_details": {"cached_tokens": out.cached_tokens}}});
            let _ = tx.send(Ok(Event::default().data(u.to_string())));
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]")));
    });
    Ok(Sse::new(UnboundedReceiverStream::new(rx)).into_response())
}

/// The reported finish reason: "stop" becomes "tool_calls" when the output made tool calls that tool_choice did not name.
fn resolve_finish(r: FinishReason, tool_calls_made: bool, tc: &ToolChoice) -> &'static str {
    let f = finish_str(r);
    if tool_calls_made && f == "stop" && !matches!(tc, ToolChoice::Named(_)) { "tool_calls" } else { f }
}

/// The assistant message of a parsed output: tool calls only when tools may be called; non-null content when one is forced.
fn chat_message(prep: &ChatPrep, p: Parsed) -> Value {
    let reasoning = if prep.include_reasoning { p.reasoning } else { None };
    let calls: Vec<Value> = match prep.tool_choice {
        ToolChoice::None => Vec::new(),
        _ if prep.tools.is_empty() => Vec::new(),
        _ => p.tool_calls.unwrap_or_default().iter().map(|c| tool_call_json(c, None)).collect(),
    };
    let content = match prep.tool_choice {
        ToolChoice::Named(_) | ToolChoice::Required => json!(p.content.unwrap_or_default()),
        _ => json!(p.content),
    };
    json!({"role": "assistant", "content": content, "refusal": null, "annotations": null, "audio": null,
           "function_call": null, "tool_calls": calls, "reasoning": reasoning})
}

// ── /v1/completions ──────────────────────────────────────────────────────────

async fn completions(State(st): State<Arc<AppState>>, Json(body): Json<Value>) -> ApiResult {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    let prompt: Vec<u32> = match body.get("prompt") {
        Some(Value::String(s)) => st.tok.encode(s),
        Some(Value::Array(a)) if a.iter().all(Value::is_u64) => st.tok.without_media(a.iter().map(|v| v.as_u64().unwrap() as u32).collect()),
        Some(Value::Array(a)) if a.len() == 1 && a[0].is_string() => st.tok.encode(a[0].as_str().unwrap()),
        _ => return Err(ApiError::bad_param("prompt must be a string or a list of token ids (one prompt)", "prompt")),
    };
    if body.get("prompt_logprobs").is_some_and(|v| !v.is_null()) {
        return Err(ApiError::bad_param("prompt_logprobs is not supported by this engine", "prompt_logprobs"));
    }
    if prompt.len() >= st.cfg.max_model_len {
        return Err(ApiError::bad(format!("This model's maximum context length is {} tokens.", st.cfg.max_model_len)));
    }
    // An empty prompt is a 400 before any streaming (the engine takes 1 token or more; RC47
    // item 3: a 1-token prompt is served, its token run at position 0).
    if prompt.is_empty() {
        return Err(ApiError::bad_param("prompt must not be empty", "prompt"));
    }
    let params = sampling(&st, &body, prompt.len(), false)?;
    let stops = stop_strings(&body)?;
    let grammar = match grammar_spec(&body, None)? {
        Some(spec) => Some(st.grammars.compile(&spec).map_err(|e| ApiError::bad(format!("structured output: {e}")))?),
        None => None,
    };
    let grammar = min_tokens_mask(grammar, &params);
    let min_tokens = params.min_tokens;
    let want_lp = params.logprobs;
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = body.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    let prompt_len = prompt.len();
    st.prompt_tokens_total.fetch_add(prompt_len as u64, Ordering::Relaxed);
    let handle = st.engine.clone().submit(GenerateRequest { prompt, params, grammar }).map_err(ApiError::submit)?;
    let id = format!("cmpl-{}", random_hex());
    let created = now();
    let model = st.cfg.model_name.clone();
    let lp_json = |st: &AppState, lps: &[(u32, TokenLogprobs)], k: u32| {
        let tokens: Vec<String> = lps.iter().map(|(i, _)| st.tok.decode(&[*i])).collect();
        let tlp: Vec<f32> = lps.iter().map(|(_, l)| l.logprob).collect();
        let top: Vec<Value> = lps
            .iter()
            .map(|(_, l)| Value::Object(l.top.iter().take(k as usize).map(|(t, lp)| (st.tok.decode(&[*t]), json!(lp))).collect()))
            .collect();
        json!({"tokens": tokens, "token_logprobs": tlp, "top_logprobs": top, "text_offset": null})
    };
    if !stream {
        let mut text = String::new();
        let out = drive_full(&st, handle, stops, min_tokens, |p, _| {
            if p.id.is_none_or(|i| !st.cfg.eos_token_ids.contains(&i)) {
                text.push_str(&p.text);
            }
            true
        })
        .await;
        if let Some(e) = out.api_error() {
            return Err(e);
        }
        let resp = json!({"id": id, "object": "text_completion", "created": created, "model": model,
            "choices": [{"index": 0, "text": text, "logprobs": want_lp.map(|k| lp_json(&st, &out.logprobs, k)),
                         "finish_reason": finish_str(out.finish), "stop_reason": out.stop_reason}],
            "usage": {"prompt_tokens": prompt_len, "total_tokens": prompt_len + out.completion_tokens, "completion_tokens": out.completion_tokens,
                      "prompt_tokens_details": {"cached_tokens": out.cached_tokens}}});
        return Ok(Json(resp).into_response());
    }
    let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let st2 = st.clone();
    tokio::spawn(async move {
        let mut alive = true;
        // With logprobs: those of the tokens no chunk has carried yet (an EOS
        // or an empty piece sends none; they go with the next chunk).
        let mut pending_lp: Vec<(u32, TokenLogprobs)> = Vec::new();
        let generation = drive_full(&st2, handle, stops, min_tokens, |p, lp| {
            if !alive || tx.is_closed() {
                alive = false;
                return false;
            }
            if let (Some(_), Some((tid, l))) = (want_lp, lp) {
                pending_lp.push((tid, l.clone()));
            }
            if p.id.is_some_and(|i| st2.cfg.eos_token_ids.contains(&i)) || p.text.is_empty() {
                return true;
            }
            let lps = want_lp.map(|k| lp_json(&st2, &pending_lp, k));
            pending_lp.clear();
            let c = json!({"id": id, "object": "text_completion", "created": created, "model": model,
                           "choices": [{"index": 0, "text": p.text, "logprobs": lps, "finish_reason": null}]});
            alive = tx.send(Ok(Event::default().data(c.to_string()))).is_ok();
            alive
        });
        let Some(out) = until_closed(&tx, generation).await else { return };
        if !alive {
            return;
        }
        if let Some(e) = &out.error {
            let _ = tx.send(Ok(Event::default().data(json!({"error": {"message": e, "code": out.error_status().as_u16()}}).to_string())));
            let _ = tx.send(Ok(Event::default().data("[DONE]")));
            return;
        }
        let lps = want_lp.map(|k| lp_json(&st2, &pending_lp, k));
        let c = json!({"id": id, "object": "text_completion", "created": created, "model": model,
                       "choices": [{"index": 0, "text": "", "logprobs": lps, "finish_reason": finish_str(out.finish), "stop_reason": out.stop_reason}]});
        let _ = tx.send(Ok(Event::default().data(c.to_string())));
        if include_usage {
            let u = json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": [],
                           "usage": {"prompt_tokens": prompt_len, "total_tokens": prompt_len + out.completion_tokens, "completion_tokens": out.completion_tokens,
                                     "prompt_tokens_details": {"cached_tokens": out.cached_tokens}}});
            let _ = tx.send(Ok(Event::default().data(u.to_string())));
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]")));
    });
    Ok(Sse::new(UnboundedReceiverStream::new(rx)).into_response())
}

// ── /tokenize, /detokenize ───────────────────────────────────────────────────

async fn tokenize(State(st): State<Arc<AppState>>, Json(body): Json<Value>) -> ApiResult {
    let tokens = if body.get("messages").is_some() {
        prepare_chat(&st, &body)?.prompt
    } else if let Some(Value::String(p)) = body.get("prompt") {
        st.tok.encode(p)
    } else {
        return Err(ApiError::bad("tokenize needs messages or prompt"));
    };
    Ok(Json(json!({"count": tokens.len(), "max_model_len": st.cfg.max_model_len, "tokens": tokens, "token_strs": null})).into_response())
}

async fn detokenize(State(st): State<Arc<AppState>>, Json(body): Json<Value>) -> ApiResult {
    let ids: Vec<u32> = body
        .get("tokens")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError::bad_param("tokens is required", "tokens"))?
        .iter()
        .filter_map(Value::as_u64)
        .map(|x| x as u32)
        .collect();
    Ok(Json(json!({"prompt": st.tok.decode(&ids)})).into_response())
}
