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
//!   worker thread runs and has warmed up), else 503. After a worker reset
//!   ([`Engine::degraded`]) it is still 200, with the body `degraded: worker reset
//!   at <time>, <reason>` until enough rounds finish clean; an empty body is ok.
//!   With an API key ([`crate::auth`]), every other route requires it.
//! * Sampling parameters the engine does not implement are HTTP 400 ("X is
//!   not supported by this server") rather than ignored: `best_of` other than
//!   1, a non-empty `logit_bias`, `echo: true`, and `presence_penalty`,
//!   `frequency_penalty` or `repetition_penalty` other than their neutral
//!   0, 0 and 1 (neutral values and null pass). `prompt_logprobs` stays a 400.
//! * Integer parameters are checked as sent, never narrowed, defaulted or dropped: `max_tokens` and
//!   `max_completion_tokens` (at least 1; 0 is refused), `top_logprobs` and an integer `logprobs` (0 to 20),
//!   `top_k` (-1 to 2147483647), `seed` (0 to 2^64 - 1), `stop_token_ids` (a list of 0 to 2^32 - 1) and `n` (only 1).
//!   A negative, fractional, string or out-of-range value is HTTP 400 naming the field and the value. A JSON null
//!   is absent, and does not hide the other `max_tokens` alias.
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
//! * Image input ([`crate::vision`]) is off by default: image and file parts
//!   become omitted notes (on Qwen4, image parts only; its chat route refuses
//!   files). Video and audio parts are not read: in a tool result they become
//!   a note, anywhere else they are a 400. With `--vision`, image parts in
//!   user and tool messages are decoded, checked against the caps and counted
//!   (`/tokenize` includes their tokens). A generation request with one goes
//!   to an engine that takes pictures ([`Engine::pictures`]) with their
//!   resized pixels; without such an engine it gets 501.

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderValue, StatusCode};
use axum::response::sse::Sse;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Map, Value, json};

use crate::engine::{Engine, EngineEvent, FinishReason, GenerateRequest, KvPool, Overloaded, RequestHandle, RequestId, SamplingParams, TokenLogprobs};
use crate::grammar::{GrammarCompiler, GrammarMatcher, GrammarSpec};
use crate::intake::{ClientLeft, watch_client};
#[cfg(not(dgx_muse))]
use crate::parser::{Delta, ParseOptions, Parsed, Qwen3Grammar, StreamParser};
#[cfg(dgx_muse)]
use crate::parser::{Delta, ParseOptions, Parsed};
// The names stay, so that the code below is the same for every model.
#[cfg(dgx_muse)]
use crate::parser_muse::{MuseGrammar as Qwen3Grammar, StreamParser};
use crate::pictures::HostBudget;
use crate::pixels::DecodePool;
use crate::stop::{Piece, StopFilter};
use crate::template::{ChatTemplate, messages_for_template, messages_for_template_qwen4, tools_for_template};
use crate::tokenizer::{Detokenizer, Tokenizer};

#[cfg(dgx_muse)]
mod muse_prompt;
#[cfg(dgx_muse)]
pub use muse_prompt::{current_date, muse_effort, pin_current_date};
use crate::vision::{MediaSpan, PICTURE_END, PICTURE_START, PICTURE_TOKEN, VisionConfig, VisionTemplate};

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
    /// How requests become template input: Qwen3.8's preprocessing, or Qwen4's ([`ChatFormat`]).
    pub chat_format: ChatFormat,
    /// Qwen4 only: the effort of a request that sets neither `reasoning_effort` nor `enable_thinking` (setting
    /// `qwen4_default_effort`).
    pub qwen4_default_effort: DefaultEffort,
}

/// The `qwen4_default_effort` setting: one of Qwen4's
/// efforts ([`crate::encoder_qwen4::EFFORTS`]). The built-in default is "high".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DefaultEffort(&'static str);

impl Default for DefaultEffort {
    fn default() -> Self {
        Self("high")
    }
}

impl DefaultEffort {
    /// One of off, low, high, xhigh; anything else is None.
    pub fn parse(s: &str) -> Option<Self> {
        crate::encoder_qwen4::EFFORTS.into_iter().find(|e| *e == s).map(Self)
    }

    pub fn as_str(self) -> &'static str {
        self.0
    }
}

/// Ruling d, for every Qwen4 route: a request with thinking enabled and no effort gets the server's
/// `qwen4_default_effort`, unless that is off (then None: the encoder's own high).
pub fn enabled_without_effort(default_effort: DefaultEffort) -> Option<&'static str> {
    (default_effort.as_str() != "off").then(|| default_effort.as_str())
}

/// The message and tool preprocessing before the chat template renders, chosen by the checkpoint's
/// `config.json` `model_type` ([`ChatFormat::from_model_type`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChatFormat {
    /// `messages_for_template` and `tools_for_template` (Qwen3.8-Flash-Next, `model_type` "qwen4_exp").
    #[default]
    Qwen38,
    /// `messages_for_template_qwen4`, tools as sent (Qwen4-35B-A3B, `model_type` "qwen4_moe").
    Qwen4,
}

impl ChatFormat {
    /// Exactly "qwen4_moe" is Qwen4; every other value keeps Qwen3.8's path (whose own `model_type`,
    /// "qwen4_exp", also starts with "qwen4", so no prefix match).
    pub fn from_model_type(model_type: Option<&str>) -> Self {
        if model_type == Some("qwen4_moe") { Self::Qwen4 } else { Self::Qwen38 }
    }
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
/// `anthropic`: in the form of the Messages API.
async fn json_413(limit: usize, anthropic: bool, r: Response) -> Response {
    if r.status() != StatusCode::PAYLOAD_TOO_LARGE {
        return r;
    }
    let msg = format!("request body is larger than the server's limit of {limit} bytes (set DGX_MAX_BODY_BYTES to change it)");
    let body = if anthropic {
        json!({"type": "error", "error": {"type": "request_too_large", "message": msg}})
    } else {
        json!({"error": {"message": msg, "type": "RequestTooLargeError", "param": null, "code": 413}})
    };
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
    /// The prompt tokens and the cached prompt tokens of the requests that the engine admitted and that ended here: the
    /// sums of the usage objects' `prompt_tokens` and `cached_tokens`.
    pub cache_queries_total: AtomicU64,
    pub cache_hits_total: AtomicU64,
    pub requests_total: AtomicU64,
    /// The tokenizer's id limit (max id + 1): a client-sent token id at or above it is a 400. dgx-serve-cuda sets it
    /// from the tokenizer; tests and tools use `dgx_engine::VOCAB`-sized values (no padding) via [`DEFAULT_REAL_VOCAB`].
    pub real_vocab: usize,
    /// Test hook: a blocking pause, in milliseconds, at the start of every render or tokenize step of a
    /// request (render_chat_raw, /tokenize's prompt, /detokenize), so a test can show those steps run off the runtime
    /// workers. 0 at construction; no setting or flag reaches it (tests set it with [`AppState::set_prep_delay`]).
    pub prep_delay_ms: AtomicU64,
    /// Held while a request with a body above [`LARGE_BODY_BYTES`] is rendered and tokenized: one at a time, because each
    /// needs many times its size in memory.
    pub large_prep: Arc<tokio::sync::Semaphore>,
    /// The places of such requests, the one at work included ([`LARGE_PLACES`]): each holds its body in memory.
    pub large_places: Arc<tokio::sync::Semaphore>,
    /// Where the pictures of a request are decoded, when the engine takes pictures ([`Engine::pictures`]).
    pub decode_pool: DecodePool,
    /// The host memory of all decoded pictures that the engine has not used yet (2 GiB).
    pub picture_memory: HostBudget,
    /// How long a request waits for its share of [`AppState::picture_memory`] and for its turns in
    /// [`AppState::decode_pool`], in all, before a 503 (60 s).
    pub picture_wait: Duration,
}

/// See [`AppState::large_prep`].
const LARGE_BODY_BYTES: usize = 8 << 20;
/// See [`AppState::large_places`].
pub(crate) const LARGE_PLACES: usize = 8;

/// The turn of one large request ([`AppState::prep_turn`]).
pub(crate) struct PrepTurn {
    turn: Option<tokio::sync::OwnedSemaphorePermit>,
    _place: tokio::sync::OwnedSemaphorePermit,
}

impl PrepTurn {
    /// The prompt is made: the next large request may start on its own. The place stays, as this body is still in memory.
    pub(crate) fn rendered(&mut self) {
        self.turn.take();
    }
}

impl AppState {
    /// Sets [`AppState::prep_delay_ms`] (tests only).
    pub fn set_prep_delay(&self, d: std::time::Duration) {
        self.prep_delay_ms.store(d.as_millis() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    /// Waits for its turn when a body of `bytes` is large ([`AppState::large_prep`]). Keep the result until the prompt is
    /// made, on the blocking thread too: that work goes on when the client leaves. A client that leaves here gives up its
    /// place. When all places are taken the answer is 503 with `Retry-After`.
    pub(crate) async fn prep_turn(&self, bytes: usize) -> Result<Option<PrepTurn>, ApiError> {
        if bytes <= LARGE_BODY_BYTES {
            return Ok(None);
        }
        let busy = || ApiError {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: "too many very large requests at the same time; retry later".into(),
            param: None,
            code: None,
        };
        let _place = self.large_places.clone().try_acquire_owned().map_err(|_| busy())?;
        let _turn = self.large_prep.clone().acquire_owned().await.map_err(|_| busy())?;
        Ok(Some(PrepTurn { turn: Some(_turn), _place }))
    }

    fn prep_pause(&self) {
        let ms = self.prep_delay_ms.load(std::sync::atomic::Ordering::Relaxed);
        if ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(ms));
        }
    }
}

/// The padded vocabulary of the engine (`dgx_engine::VOCAB`): [`AppState::real_vocab`] when no tokenizer limit is known.
pub const DEFAULT_REAL_VOCAB: usize = dgx_shapes::PADDED_VOCAB;

/// A 400 for the first prompt id at or above `real_vocab` (those rows of the lm_head and embedding are padding).
pub(crate) fn check_prompt_ids(ids: impl IntoIterator<Item = u64>, real_vocab: usize) -> Result<(), ApiError> {
    match ids.into_iter().find(|&i| i >= real_vocab as u64) {
        Some(i) => Err(ApiError::bad_param(format!("prompt token id {i} is outside the vocabulary (ids are below {real_vocab})"), "prompt")),
        None => Ok(()),
    }
}

#[cfg(test)]
mod request_fields {
    use super::*;

    /// `structured_outputs.json_object` beside a `response_format` does not loosen it.
    #[test]
    fn a_schema_wins_over_any_object() {
        let schema = json!({"type": "object", "required": ["a"]});
        let any = json!({"json_object": true});
        let of = |format: Value| structured_output(&json!({"structured_outputs": any, "response_format": format})).ok().unwrap();
        assert!(matches!(of(json!({"type": "json_schema", "json_schema": {"schema": schema}})), Some(GrammarSpec::JsonSchema(s)) if s == schema));
        for format in [json!({"type": "json_object"}), json!({"type": "text"}), Value::Null] {
            assert!(matches!(of(format), Some(GrammarSpec::JsonObject)));
        }
    }

    /// A default outside the range, from a changed checkpoint file, is an error, as the same value in a request is.
    #[test]
    fn the_default_top_p_is_checked() {
        assert_eq!(top_p(None, 0.5).ok(), Some(0.5));
        assert_eq!(top_p(Some(0.25), 7.0).ok(), Some(0.25));
        assert_eq!(top_p(Some(0.0), 1.0).ok(), Some(1e-6));
        for default in [1.5, -0.1, f32::NAN] {
            assert!(top_p(None, default).is_err(), "{default}");
        }
    }
}

#[cfg(test)]
mod grammar_error_tests {
    use super::*;

    #[test]
    fn grammar_error_status() {
        let e = ApiError::grammar(anyhow::anyhow!("the regex is 70000 bytes; the limit is 65536: shorten it"));
        assert_eq!(e.status, StatusCode::BAD_REQUEST);
        assert_eq!(e.message, "structured output: the regex is 70000 bytes; the limit is 65536: shorten it");
        let e = ApiError::grammar(anyhow::Error::new(crate::grammar::CompilerFailed));
        assert_eq!(e.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(e.message, "structured output: grammar compiler failed");
        let e = ApiError::grammar(anyhow::Error::new(crate::grammar::CompileBusy { waited: std::time::Duration::from_secs(30) }));
        assert_eq!(e.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(e.message, "structured output: the grammar compiler is busy: no compile slot came free in 30 s; retry later");
        let e = ApiError::grammar(anyhow::Error::new(crate::grammar::CompileTimeout { after: std::time::Duration::from_secs(10) }));
        assert_eq!(e.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(e.message, "structured output: the grammar did not compile within 10 s; simplify it, or retry later");
    }
}

#[cfg(test)]
mod refusal_status_tests {
    use super::*;
    use crate::encoder_qwen4::{Settings, encode};

    /// A request's own fault is a 400 and writes no log line. Picture counts that do not match the request's
    /// pictures are the server's fault: a 500 with a log line.
    #[test]
    fn a_wrong_picture_count_is_a_server_error() {
        let messages = [crate::pyjson::loads(r#"{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,"}}]}"#).unwrap()];
        let settings = Settings { pictures: Some(&[]), add_generation_prompt: true, ..Settings::default() };
        let mut log = Vec::new();
        let e = refusal_error(encode(&messages, None, &settings).unwrap_err(), &mut log);
        assert_eq!(e.status, StatusCode::INTERNAL_SERVER_ERROR);
        let message = "internal error: 1 picture parts, 0 picture token counts, 0 of them 0";
        assert_eq!((e.message.as_str(), e.param), (message, None));
        assert_eq!(String::from_utf8(log).unwrap(), format!("dgx-server: error: {message}\n"));

        let mut log = Vec::new();
        let off = Settings { pictures: None, ..settings };
        let e = refusal_error(encode(&messages, None, &off).unwrap_err(), &mut log);
        assert_eq!((e.status, e.param.as_deref()), (StatusCode::BAD_REQUEST, Some("messages")));
        assert!(log.is_empty());
    }
}

#[cfg(test)]
mod prompt_id_tests {
    use super::*;

    #[test]
    fn ids_at_or_above_the_limit_are_rejected() {
        assert!(check_prompt_ids([0u64, 5, 99], 100).is_ok());
        assert!(check_prompt_ids([0u64, 100], 100).is_err());
        // Above u32::MAX: rejected before any `as u32` wrap could turn it into a small id.
        assert!(check_prompt_ids([(1u64 << 32) + 5], 100).is_err());
        assert!(check_prompt_ids(std::iter::empty::<u64>(), 100).is_ok());
    }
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
        .layer(axum::middleware::from_fn(move |req: axum::extract::Request, next: axum::middleware::Next| {
            let anthropic = req.uri().path().starts_with("/v1/messages");
            async move { json_413(limit, anthropic, next.run(req).await).await }
        }))
        .with_state(state)
}

#[derive(Debug)]
pub struct ApiError {
    pub(crate) status: StatusCode,
    pub(crate) message: String,
    pub(crate) param: Option<String>,
    /// The error's `code` when it is a name that clients look for; else `code` is the status.
    pub(crate) code: Option<&'static str>,
}

/// The `code` of a prompt that is longer than the context: clients of `/v1/responses` shorten the conversation on it.
pub(crate) const CONTEXT_LENGTH_EXCEEDED: &str = "context_length_exceeded";

impl ApiError {
    pub(crate) fn bad(message: impl Into<String>) -> Self {
        Self { status: StatusCode::BAD_REQUEST, message: message.into(), param: None, code: None }
    }
    /// A grammar that did not compile: 400 (a limit, a syntax error), or 500 when the compiler itself panicked
    /// (test: grammar_error_status below)
    /// ([`CompilerFailed`](crate::grammar::CompilerFailed)).
    pub(crate) fn grammar(e: anyhow::Error) -> Self {
        let status = if e.is::<crate::grammar::CompilerFailed>() {
            StatusCode::INTERNAL_SERVER_ERROR
        } else if e.is::<crate::grammar::CompileBusy>() || e.is::<crate::grammar::CompileTimeout>() {
            StatusCode::SERVICE_UNAVAILABLE // with Retry-After
        } else {
            StatusCode::BAD_REQUEST
        };
        Self { status, message: format!("structured output: {e}"), param: None, code: None }
    }
    pub(crate) fn bad_param(message: impl Into<String>, param: &str) -> Self {
        Self { status: StatusCode::BAD_REQUEST, message: message.into(), param: Some(param.into()), code: None }
    }
    /// A failed [`Engine::submit`](crate::engine::Engine::submit): 429 when the
    /// engine's wait queue is full ([`Overloaded`]), else 500.
    pub(crate) fn submit(e: anyhow::Error) -> Self {
        let status = if e.is::<Overloaded>() { StatusCode::TOO_MANY_REQUESTS } else { StatusCode::INTERNAL_SERVER_ERROR };
        Self { status, message: e.to_string(), param: None, code: None }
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

/// Seconds between keep-alive events on a streaming response (Anthropic `ping` events; SSE comments on the
/// Responses, chat completions and completions streams), which keep a client's idle timer from firing during
/// a long prefill or a long tool call. The default of [`sse_ping`].
pub const SSE_PING_S: u64 = 10;

/// The keep-alive interval: `DGX_SSE_PING_S` seconds (at least 1), else [`SSE_PING_S`] (read once).
pub fn sse_ping() -> std::time::Duration {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_secs(*V.get_or_init(|| dgx_model::env_setting("DGX_SSE_PING_S", SSE_PING_S).max(1)))
}

/// The response of an OpenAI-style stream (`/v1/chat/completions`, `/v1/completions`): the headers, one
/// `:` comment at once, then a `:` comment after every [`sse_ping`] of silence, as `/v1/responses` sends. Before,
/// these streams sent nothing until the first token, so a long cold prefill could trip a client's or a proxy's idle
/// timeout. The opening comment closes the interval's first wait: without it, the first byte after the headers came
/// a full [`sse_ping`] later. The comments are the
/// `:` lines SSE clients skip; the data events are unchanged.
///
/// The headers go out only after the request is validated, rendered and tokenized (its errors keep their HTTP
/// status: 400, 429, 503), so a long prompt has a silence before the headers that grows with its length.
fn sse_response(rx: crate::stream_budget::SseBody) -> Response {
    use tokio_stream::StreamExt as _;
    let open = tokio_stream::once(Ok::<_, std::convert::Infallible>(axum::response::sse::Event::DEFAULT_KEEP_ALIVE));
    Sse::new(open.chain(rx)).keep_alive(axum::response::sse::KeepAlive::new().interval(sse_ping())).into_response()
}

/// The answer to an encoder's [`Refusal`](crate::encoder_qwen4::Refusal): 400, or for the server's own fault 500
/// with a line in `log`.
fn refusal_error(r: crate::encoder_qwen4::Refusal, log: &mut impl std::io::Write) -> ApiError {
    if r.class != crate::encoder_qwen4::RefusalClass::Internal {
        return ApiError::bad_param(r.message, r.param);
    }
    // A log that cannot be written to does not change the answer.
    let _ = writeln!(log, "dgx-server: error: {}", r.message);
    ApiError { status: StatusCode::INTERNAL_SERVER_ERROR, message: r.message, param: None, code: None }
}

/// A failed [`tokio::task::spawn_blocking`] of request preparation (a panic in it): 500.
pub(crate) fn prep_join_error(e: tokio::task::JoinError) -> ApiError {
    ApiError { status: StatusCode::INTERNAL_SERVER_ERROR, message: format!("request preparation failed: {e}"), param: None, code: None }
}

/// The tokens of a completion prompt, encoded on a blocking thread (a long prompt takes seconds of CPU, which on a
/// runtime worker would stall the other connections' tasks there, keep-alives included). A prompt over the context may
/// come back cut, still over it.
async fn encode_blocking(st: &Arc<AppState>, text: String) -> Result<Vec<u32>, ApiError> {
    let turn = st.prep_turn(text.len()).await?;
    let st = st.clone();
    let run = move || {
        let _turn = turn;
        st.tok.encode_up_to(&text, st.cfg.max_model_len)
    };
    tokio::task::spawn_blocking(run).await.map_err(prep_join_error)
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
            StatusCode::UNSUPPORTED_MEDIA_TYPE => "UnsupportedMediaTypeError",
            _ => "InternalServerError",
        };
        let body = json!({"error": {"message": self.message, "type": ty, "param": self.param, "code": self.code.map_or(json!(self.status.as_u16()), |c| json!(c))}});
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

/// 200 while the engine can serve, 503 otherwise (loading, or its worker stopped). A 200 has an
/// empty body, or after a worker reset the engine's `degraded: ...` line, and while a request waits for KV pages
/// a `waiting for KV pages: ...` line (`dgxer status` shows it). The `x-dgxer-kernels` header names the
/// kernels the engine loaded; the body stays empty, as clients expect.
async fn health(State(st): State<Arc<AppState>>) -> Response {
    let mut r = health_answer(st.engine.healthy(), status_lines(st.engine.degraded(), st.engine.kv_wait())).into_response();
    if let Some(v) = st.engine.kernels().and_then(|k| HeaderValue::from_str(&k).ok()) {
        r.headers_mut().insert(KERNELS_HEADER, v);
    }
    r
}

/// `/health`'s header with the engine's kernels ([`Engine::kernels`](crate::engine::Engine::kernels)); `dgxer status`
/// reads it.
pub const KERNELS_HEADER: &str = "x-dgxer-kernels";

/// /health's body lines: the degraded line, then the KV wait line. None: neither.
pub fn status_lines(degraded: Option<String>, kv_wait: Option<(RequestId, u64)>) -> Option<String> {
    let wait = kv_wait.map(|(id, s)| format!("waiting for KV pages: req {id}, {s} s"));
    match (degraded, wait) {
        (Some(d), Some(w)) => Some(format!("{d}\n{w}")),
        (d, w) => d.or(w),
    }
}

/// /health's answer for the engine's state (see [`health`]).
pub fn health_answer(healthy: bool, degraded: Option<String>) -> (StatusCode, String) {
    if !healthy {
        (StatusCode::SERVICE_UNAVAILABLE, String::new())
    } else {
        (StatusCode::OK, degraded.unwrap_or_default())
    }
}

/// The `/metrics` line of the KV wait: seconds the front request has waited for KV pages, 0 when none waits.
pub fn kv_wait_metrics(w: Option<(RequestId, u64)>) -> String {
    format!(
        "# HELP dgx_kv_wait_seconds Seconds the request at the queue's front has waited for KV pages (0: none waits).\n# TYPE dgx_kv_wait_seconds gauge\n\
         dgx_kv_wait_seconds {}\n",
        w.map_or(0, |(_, s)| s)
    )
}

/// The `/metrics` lines of the KV page pool.
pub fn kv_pool_metrics(p: KvPool) -> String {
    let mut s = String::from(
        "# HELP dgx_kv_pages KV pages of 64 tokens: total; free; evictable (only the prefix cache holds them); promised (reserved for running answers, not used yet); unreserved (free and evictable above the promises).\n# TYPE dgx_kv_pages gauge\n",
    );
    for (state, n) in [("total", p.total), ("free", p.free), ("evictable", p.evictable), ("promised", p.promised), ("unreserved", p.unreserved)] {
        s.push_str(&format!("dgx_kv_pages{{state=\"{state}\"}} {n}\n"));
    }
    s
}

/// The `/metrics` lines of the errors the engine contained.
pub fn robust_metrics(c: &crate::engine::RobustCounters) -> String {
    format!(
        "# HELP dgx_worker_resets_total Times the worker reset itself after a device error with no lane.\n# TYPE dgx_worker_resets_total counter\n\
         dgx_worker_resets_total {}\n\
         # HELP dgx_lane_errors_total Requests stopped for a per-lane device error.\n# TYPE dgx_lane_errors_total counter\n\
         dgx_lane_errors_total{{kind=\"nonfinite\"}} {}\n\
         dgx_lane_errors_total{{kind=\"catchup\"}} {}\n\
         # HELP dgx_nonfinite_cache_rejects_total Finished turns not cached because the insert check found a non-finite value.\n# TYPE dgx_nonfinite_cache_rejects_total counter\n\
         dgx_nonfinite_cache_rejects_total {}\n\
         # HELP dgx_prompt_snap_skipped_total Prompt-end snapshots not cached, by reason.\n# TYPE dgx_prompt_snap_skipped_total counter\n\
         dgx_prompt_snap_skipped_total{{reason=\"rejected\"}} {}\n\
         dgx_prompt_snap_skipped_total{{reason=\"check_busy\"}} {}\n",
        c.worker_resets, c.lane_errors_nonfinite, c.lane_errors_catchup, c.nonfinite_cache_rejects, c.prompt_snap_rejected, c.prompt_snap_check_busy
    )
}

async fn models(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{
        "id": st.cfg.model_name, "object": "model", "created": now(), "owned_by": "dgxer",
        "root": st.cfg.model_name, "parent": null, "max_model_len": st.cfg.max_model_len,
        // True when the engine takes pictures (it has a vision tower). Without one, `--vision` parses and counts
        // images and a generation request with one gets 501.
        "vision": st.engine.pictures().is_some(),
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
         # HELP vllm:prefix_cache_queries_total Prompt tokens looked up in the prefix cache.\n# TYPE vllm:prefix_cache_queries_total counter\n\
         vllm:prefix_cache_queries_total{{model_name=\"{m}\"}} {}\n\
         # HELP vllm:prefix_cache_hits_total Prompt tokens that the prefix cache served.\n# TYPE vllm:prefix_cache_hits_total counter\n\
         vllm:prefix_cache_hits_total{{model_name=\"{m}\"}} {}\n\
         # TYPE dgx:requests_total counter\ndgx:requests_total{{model_name=\"{m}\"}} {}\n\
         # HELP dgx_logprob_nonfinite_total Logprobs that were NaN or +inf (a bug; reported as -9999.0). -inf is not counted.\n# TYPE dgx_logprob_nonfinite_total counter\n\
         dgx_logprob_nonfinite_total {}\n",
        st.engine.running(),
        st.engine.waiting(),
        st.prompt_tokens_total.load(Ordering::Relaxed),
        st.generation_tokens_total.load(Ordering::Relaxed),
        st.cache_queries_total.load(Ordering::Relaxed),
        st.cache_hits_total.load(Ordering::Relaxed),
        st.requests_total.load(Ordering::Relaxed),
        LOGPROB_NONFINITE_TOTAL.load(Ordering::Relaxed),
    ) + &kv_wait_metrics(st.engine.kv_wait())
        + &st.engine.kv_pool().map_or(String::new(), kv_pool_metrics)
        + &robust_metrics(&st.engine.robust_counters())
        + &st.engine.pictures().map_or(String::new(), |_| crate::pictures::metrics_text())
        + &crate::stream_budget::metrics_text()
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
    /// The message and content index of each image in `media`, for errors.
    pub(crate) media_places: Vec<(usize, usize)>,
    /// The client's thinking budget in tokens (`/v1/messages`
    /// `thinking.budget_tokens`, validated there; None elsewhere, and when
    /// thinking is off). See [`think_cap`].
    pub(crate) think_budget: Option<u32>,
}

/// Renders and tokenizes a chat request (request parameters, chat template,
/// tokenizer) and rejects a prompt that fills the context. `raw`: the request
/// body as received, when the route has it (Qwen4 reads numbers from it).
fn prepare_chat(st: &AppState, body: &Value, raw: Option<&[u8]>) -> Result<ChatPrep, ApiError> {
    let prep = render_chat_raw(st, body, raw, st.cfg.max_model_len)?;
    if prep.prompt.len() >= st.cfg.max_model_len {
        return Err(ApiError::bad(format!(
            "This model's maximum context length is {} tokens. However, your request has {} input tokens.",
            st.cfg.max_model_len,
            prep.prompt.len()
        )));
    }
    Ok(prep)
}

/// The prompt ids of a chat request body as `/v1/chat/completions` and `/tokenize` render it, and for each picture,
/// in prompt order, the index of its first `<|image_pad|>` id and how many there are.
pub fn chat_prompt_with_pictures(st: &AppState, raw: &[u8]) -> Result<(Vec<u32>, Vec<(usize, usize)>), String> {
    let body: Value = serde_json::from_slice(raw).map_err(|e| e.to_string())?;
    let prep = prepare_chat(st, &body, Some(raw)).map_err(|e| e.message)?;
    let pictures = prep.media.iter().map(|m| (m.offset, m.tokens)).collect();
    Ok((prep.prompt, pictures))
}

/// [`prepare_chat`] without the context-length check (token counting), for a
/// body built by the server (the Anthropic and Responses routes). `limit` as in [`render_chat_raw`].
pub(crate) fn render_chat(st: &AppState, body: &Value, limit: usize) -> Result<ChatPrep, ApiError> {
    render_chat_raw(st, body, None, limit)
}

/// The Qwen4 prompt of a chat request ([`qwen4_prompt`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4Prompt {
    pub segments: Vec<crate::encoder_qwen4::Segment>,
    /// Whether the generation starts inside a think block (effort other than "off").
    pub thinking: bool,
    /// For each picture given to the encoder, in request order, the index of its segment
    /// ([`crate::encoder_qwen4::Encoded::pictures`]).
    pub pictures: Vec<usize>,
}

/// What the encoder does with a request's picture parts.
#[derive(Debug, Clone, Copy)]
enum Qwen4Pictures<'a> {
    /// The encoder reads the messages as they are, and refuses a picture or video part.
    Refused,
    /// Image input is off: pictures, and the video and audio of tool results, become their omitted notes first
    /// ([`note_pictures`]).
    Noted,
    /// Image input is on: the token count of each picture, in request order ([`qwen4_pictures`]).
    Placed(&'a [usize]),
}

/// Qwen4's accepted `reasoning_effort` names and the encoder level each one becomes (v1.1).
/// The encoder's own four levels are kept as they are. The four OpenAI names that agent clients send
/// are mapped: Qwen4 has no medium, so medium becomes high, Qwen4's default. Both routes read this one table
/// ([`qwen4_effort`]); any other value is HTTP 400 ([`qwen4_effort_accepted`] names the table). It replaces the
/// `qwen4_unknown_effort` setting, which treated an unknown value as absent and so ran it at the default effort.
pub const QWEN4_EFFORT_MAP: [(&str, &str); 8] = [
    ("off", "off"),
    ("low", "low"),
    ("high", "high"),
    ("xhigh", "xhigh"),
    ("none", "off"),
    ("minimal", "low"),
    ("medium", "high"),
    ("max", "xhigh"),
];

/// The Qwen4 encoder level of a requested effort name ([`QWEN4_EFFORT_MAP`]); None for any other name.
pub fn qwen4_effort(requested: &str) -> Option<&'static str> {
    QWEN4_EFFORT_MAP.iter().find(|(name, _)| *name == requested).map(|(_, level)| *level)
}

/// The accepted names, for error messages and the startup line:
/// "off, low, high, xhigh; mapped: none -> off, minimal -> low, medium -> high, max -> xhigh".
pub fn qwen4_effort_accepted() -> String {
    let (same, mapped): (Vec<_>, Vec<_>) = QWEN4_EFFORT_MAP.iter().partition(|(name, level)| name == level);
    let same: Vec<&str> = same.iter().map(|(name, _)| *name).collect();
    let mapped: Vec<String> = mapped.iter().map(|(name, level)| format!("{name} -> {level}")).collect();
    format!("{}; mapped: {}", same.join(", "), mapped.join(", "))
}

/// The effort name that a chat request carries for the name `e` of another route's request: Qwen4's level, or Qwen3.8's
/// name as sent. Err: the names this model accepts.
pub(crate) fn request_effort(format: ChatFormat, e: &Value) -> Result<String, String> {
    let qwen4 = format == ChatFormat::Qwen4;
    let level = match e {
        Value::String(s) if qwen4 => qwen4_effort(s).map(str::to_string),
        Value::String(s) => template_effort(s).is_some().then(|| s.clone()),
        _ => None,
    };
    level.ok_or_else(|| if qwen4 { qwen4_effort_accepted() } else { format!("{REASONING_EFFORTS:?}") })
}

/// Qwen4: a chat request's encoder segments. Messages and tools are read from `raw` with Python's
/// JSON semantics ([`crate::pyjson::loads`]: integers of any size, floats parsed once) when the route kept the body;
/// otherwise from `body`. Settings, each JSON null treated as absent: `reasoning_effort` and
/// `add_generation_prompt` from the request's own fields, then `chat_template_kwargs`; `enable_thinking` from
/// `chat_template_kwargs` only; `preserve_thinking` from `chat_template_kwargs`, then the server defaults `defaults`.
/// The effort name goes through [`QWEN4_EFFORT_MAP`]; a name outside it, or a value that is not a string, is
/// refused (HTTP 400). A request with neither an effort nor `enable_thinking` gets `default_effort` (operator
/// decision 3, 12-15); the server default `enable_thinking` (false, for Qwen3.8) no longer applies to Qwen4.
pub fn qwen4_prompt(
    body: &Value,
    raw: Option<&[u8]>,
    defaults: &Map<String, Value>,
    default_effort: DefaultEffort,
) -> Result<Qwen4Prompt, crate::encoder_qwen4::Refusal> {
    qwen4_request_prompt(body, raw, defaults, default_effort, Qwen4Pictures::Refused)
}

/// [`qwen4_prompt`] with the pictures treated as `pictures` says.
fn qwen4_request_prompt(
    body: &Value,
    raw: Option<&[u8]>,
    defaults: &Map<String, Value>,
    default_effort: DefaultEffort,
    pictures: Qwen4Pictures,
) -> Result<Qwen4Prompt, crate::encoder_qwen4::Refusal> {
    use crate::encoder_qwen4::{Refusal, RefusalClass, Settings, encode, shown};
    use crate::pyjson::{Py, loads};
    let bad = |class: RefusalClass, param: &'static str, m: String| Refusal { class, message: m, param };
    let mut py = raw.and_then(|r| std::str::from_utf8(r).ok()).and_then(loads).unwrap_or_else(|| Py::from_json(body));
    if matches!(pictures, Qwen4Pictures::Noted) {
        note_pictures(&mut py, body);
    }
    mark_unfinished_calls(&mut py);
    let Py::Dict(top) = &py else {
        return Err(bad(RefusalClass::Malformed, "messages", "the request body must be an object".into()));
    };
    let field = |k: &str| top.iter().find(|(x, _)| x == k).map(|(_, v)| v);
    let messages = match field("messages") {
        Some(Py::List(m)) => m.as_slice(),
        _ => return Err(bad(RefusalClass::Malformed, "messages", "messages is required".into())),
    };
    let tools = match field("tools") {
        None | Some(Py::Null) => None,
        Some(Py::List(t)) => Some(t.as_slice()),
        Some(_) => return Err(bad(RefusalClass::Malformed, "tools", "tools must be a list".into())),
    };
    let nonnull = |v: Option<&Value>| v.filter(|v| !v.is_null()).cloned();
    let ctk = body.get("chat_template_kwargs").and_then(Value::as_object);
    let from_ctk = |k: &str| nonnull(ctk.and_then(|c| c.get(k)));
    let request_effort = nonnull(body.get("reasoning_effort")).or_else(|| from_ctk("reasoning_effort"));
    let effort = match &request_effort {
        None => None,
        Some(Value::String(e)) => match qwen4_effort(e) {
            Some(level) => Some(level),
            None => {
                return Err(bad(
                    RefusalClass::UnknownEffort,
                    "reasoning_effort",
                    format!(
                        "unsupported reasoning_effort value {}; accepted: {}. Send one of these, or leave reasoning_effort out for the server's default ({})",
                        shown(e),
                        qwen4_effort_accepted(),
                        default_effort.as_str()
                    ),
                ));
            }
        },
        Some(v) => {
            return Err(bad(
                RefusalClass::UnknownEffort,
                "reasoning_effort",
                format!("reasoning_effort must be a string, got {}; send one of: {}", shown(&v.to_string()), qwen4_effort_accepted()),
            ));
        }
    };
    // The encoder's conflict message names the level; say which requested name it came from (minimal -> low).
    let mapped_from = match &request_effort {
        Some(Value::String(e)) if effort.is_some_and(|l| l != e.as_str()) => Some(format!(" (reasoning_effort {:?} is mapped to {:?})", e, effort.unwrap_or_default())),
        _ => None,
    };
    let flag = |k: &'static str, v: Option<Value>| -> Result<Option<bool>, Refusal> {
        match v {
            None => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(b)),
            Some(_) => Err(bad(RefusalClass::Malformed, "chat_template_kwargs", format!("{k} must be a boolean"))),
        }
    };
    let enable_thinking = from_ctk("enable_thinking");
    // Neither an effort nor enable_thinking: the default effort. enable_thinking true and no effort: the default
    // effort unless it is off (ruling d; [`enabled_without_effort`], shared with the Anthropic route), else the
    // encoder's high. enable_thinking false: the encoder's off, so a request that works cannot meet a conflict.
    let effort = match effort {
        None if enable_thinking.is_none() => Some(default_effort.as_str()),
        None if enable_thinking == Some(Value::Bool(true)) => enabled_without_effort(default_effort),
        e => e,
    };
    let preserve = from_ctk("preserve_thinking").or_else(|| nonnull(defaults.get("preserve_thinking")));
    let agp = nonnull(body.get("add_generation_prompt")).or_else(|| from_ctk("add_generation_prompt"));
    let s = Settings {
        enable_thinking: flag("enable_thinking", enable_thinking)?,
        reasoning_effort: effort,
        preserve_thinking: flag("preserve_thinking", preserve)?,
        add_generation_prompt: flag("add_generation_prompt", agp)?.unwrap_or(true),
        pictures: match pictures {
            Qwen4Pictures::Placed(counts) => Some(counts),
            Qwen4Pictures::Refused | Qwen4Pictures::Noted => None,
        },
    };
    let e = encode(messages, tools, &s).map_err(|mut r| {
        if r.class == RefusalClass::ThinkingConflict
            && let Some(m) = &mapped_from
        {
            r.message.push_str(m);
        }
        r
    })?;
    Ok(Qwen4Prompt { segments: e.segments, thinking: e.effort != "off", pictures: e.pictures })
}

/// Qwen4 with image input off: a message that holds pictures or files, or the video or audio of a tool result
/// ([`chat_audio_and_video`] has refused those anywhere else), gets the content Qwen3.8's chat route
/// gives it ([`text_only_message`]): one string, each such part its [`omitted`] note, the parts joined with blank
/// lines. The parts are read from `body` and the content is replaced in `py`, so the rest of the request keeps
/// Python's JSON semantics. A message with a part Qwen3.8 refuses is left for the encoder.
fn note_pictures(py: &mut crate::pyjson::Py, body: &Value) {
    use crate::pyjson::Py;
    let Py::Dict(top) = py else { return };
    let Some((_, Py::List(messages))) = top.iter_mut().find(|(k, _)| k == "messages") else { return };
    let Some(parsed) = body.get("messages").and_then(Value::as_array) else { return };
    for (i, (m, p)) in messages.iter_mut().zip(parsed).enumerate() {
        let Some(Value::Array(parts)) = p.get("content") else { continue };
        let Ok(kinds) = part_kinds(i, parts) else { continue };
        if kinds.iter().all(Option::is_none) {
            continue;
        }
        let Ok(noted) = text_only_message(i, p, false) else { continue };
        if let Py::Dict(m) = m
            && let Some((_, content)) = m.iter_mut().find(|(k, _)| k == "content")
            && let Some(text) = noted["content"].as_str()
        {
            *content = Py::Str(text.to_string());
        }
    }
}

/// Qwen3.8 only: refuse tool input that [`tools_for_template`] and [`messages_for_template`] would otherwise
/// change silently (a bare tool lost its function, so the model never saw it; unusable call
/// arguments became `{}`, so every parameter was dropped). The checks, each a 400 naming the index:
/// - `tools[i]` must be an object with `type` absent or "function" and a `function` object whose `name` is a
///   non-empty string (the OpenAI schema; the Anthropic and Responses routes always build this form);
/// - `messages[i].tool_calls[j]` of an assistant message must have a `function` object, and its `arguments`
///   must be a JSON object, a string that parses to a JSON object, or absent, null, or blank (no parameters).
///   A JSON array, number, bool, or an unparsable string is refused.
///
/// `arguments` that is already an object (a dict) is accepted, as the template preprocessing has always kept it:
/// the OpenAI schema says string, but other OpenAI-compatible servers accept a dict too. Qwen4's rules differ (its encoder
/// also takes an array of objects) and are enforced by that encoder, so this runs on the Qwen3.8 path only.
///
/// A tool whose `type` is a string other than "function" (OpenAI "custom", or a client-side type an agent client
/// sends) is not malformed: it is returned by index, and the caller leaves it out of the prompt with a warning, as
/// v1 did not offer it to the model either. A non-string `type` is refused.
pub(crate) fn validate_qwen38_tool_input(tools: &[Value], messages: &[Value]) -> Result<Vec<usize>, ApiError> {
    let mut unknown = Vec::new();
    for (i, t) in tools.iter().enumerate() {
        let at = format!("tools[{i}]");
        let Some(o) = t.as_object() else {
            return Err(ApiError::bad_param(format!("{at}: each tool must be an object of the form {{\"type\": \"function\", \"function\": {{\"name\": ..., \"parameters\": ...}}}}"), "tools"));
        };
        match o.get("type") {
            None | Some(Value::Null) => {}
            Some(Value::String(s)) if s == "function" => {}
            Some(Value::String(_)) => {
                unknown.push(i);
                continue;
            }
            Some(ty) => return Err(ApiError::bad_param(format!("{at}.type: must be a string, got {ty}"), "tools")),
        }
        check_function_tool(&at, o)?;
    }
    for (i, m) in messages.iter().enumerate() {
        if m.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(Value::Array(calls)) = m.get("tool_calls") else { continue };
        for (j, c) in calls.iter().enumerate() {
            let at = format!("messages[{i}].tool_calls[{j}]");
            let Some(Value::Object(f)) = c.get("function") else {
                return Err(ApiError::bad_param(format!("{at}.function: Field required"), "messages"));
            };
            let bad_args = |why: &str| ApiError::bad_param(format!("{at}.function.arguments: {why}"), "messages");
            match f.get("arguments") {
                None | Some(Value::Null | Value::Object(_)) => {}
                Some(Value::String(s)) if s.trim().is_empty() => {}
                Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
                    Ok(Value::Object(_)) => {}
                    Ok(_) => return Err(bad_args("must be a JSON object (a string holding a JSON array or scalar is not accepted)")),
                    Err(e) => return Err(bad_args(&format!("is not valid JSON ({e})"))),
                },
                Some(_) => return Err(bad_args("must be a JSON object, or a string holding one")),
            }
        }
    }
    Ok(unknown)
}

/// The arguments, as the model reads them, of a past call that was cut: `sent` is the beginning of a JSON object and ends
/// too early. This server sends the arguments of a cut call like that ([`crate::parser::ParsedCall::sent_arguments`]), and a
/// client may send them back in every later turn, with its own error as the call's result. The model gets what it had
/// written under a name of its own, so that the call does not look like one that was made. None: whole or otherwise broken.
fn unfinished_arguments(sent: &str) -> Option<String> {
    let cut = sent.trim_start().starts_with('{') && serde_json::from_str::<serde::de::IgnoredAny>(sent).is_err_and(|e| e.is_eof());
    cut.then(|| json!({"unfinished_arguments": sent}).to_string())
}

/// `messages` with the arguments of cut calls replaced ([`unfinished_arguments`]). None: there is none.
fn with_unfinished_calls(messages: &[Value]) -> Option<Vec<Value>> {
    let mut out = None;
    for (i, m) in messages.iter().enumerate().filter(|(_, m)| m.get("role").and_then(Value::as_str) == Some("assistant")) {
        for (j, c) in m.get("tool_calls").and_then(Value::as_array).into_iter().flatten().enumerate() {
            if let Some(a) = c.get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str).and_then(unfinished_arguments) {
                out.get_or_insert_with(|| messages.to_vec())[i]["tool_calls"][j]["function"]["arguments"] = json!(a);
            }
        }
    }
    out
}

/// [`with_unfinished_calls`] on the request that Qwen4's encoder reads.
fn mark_unfinished_calls(request: &mut crate::pyjson::Py) {
    use crate::pyjson::Py;
    fn field<'a>(v: &'a mut Py, k: &str) -> Option<&'a mut Py> {
        match v {
            Py::Dict(d) => d.iter_mut().find(|(x, _)| x == k).map(|(_, v)| v),
            _ => None,
        }
    }
    let Some(Py::List(messages)) = field(request, "messages") else { return };
    for m in messages.iter_mut() {
        if !matches!(field(m, "role"), Some(Py::Str(r)) if r == "assistant") {
            continue;
        }
        let Some(Py::List(calls)) = field(m, "tool_calls") else { continue };
        for c in calls {
            if let Some(Py::Str(s)) = field(c, "function").and_then(|f| field(f, "arguments"))
                && let Some(a) = unfinished_arguments(s)
            {
                *s = a;
            }
        }
    }
}

/// A function tool `o` (at `at`, e.g. `tools[2]`) must carry a `function` object whose `name` is a non-empty string;
/// else HTTP 400 naming the index and the form to send. Shared by both models' checks.
fn check_function_tool(at: &str, o: &Map<String, Value>) -> Result<(), ApiError> {
    let Some(Value::Object(f)) = o.get("function") else {
        return Err(ApiError::bad_param(
            format!("{at}.function: Field required (a tool must be {{\"type\": \"function\", \"function\": {{\"name\": ..., \"parameters\": ...}}}}; name, description and parameters directly on the tool are not accepted)"),
            "tools",
        ));
    };
    if !f.get("name").and_then(Value::as_str).is_some_and(|n| !n.is_empty()) {
        return Err(ApiError::bad_param(format!("{at}.function.name: Field required (a non-empty string)"), "tools"));
    }
    Ok(())
}

/// Qwen4: refuse a tool that says `"type": "function"` but has no usable `function` object (v1.1:
/// `{"type": "function"}` alone was accepted, the encoder wrapped it as a function with no name,
/// and the model answered that it could not use the tool). The same 400 as Qwen3.8's [`check_function_tool`].
/// Every other tool form is left to the Qwen4 encoder, which follows the official encoder's rules. Call arguments are the encoder's too (it also takes an array of
/// objects, and refuses invalid JSON and scalars).
pub(crate) fn validate_qwen4_tools(tools: &[Value]) -> Result<(), ApiError> {
    for (i, t) in tools.iter().enumerate() {
        if let Some(o) = t.as_object()
            && o.get("type").and_then(Value::as_str) == Some("function")
        {
            check_function_tool(&format!("tools[{i}]"), o)?;
        }
    }
    Ok(())
}

/// The type of each left-out tool, for the warning line: `tools[2] (type "custom")`.
fn left_out_tools(tools: &[Value], idx: &[usize]) -> String {
    idx.iter().map(|&i| format!("tools[{i}] (type {})", tools[i]["type"])).collect::<Vec<_>>().join(", ")
}

/// [`render_chat`] for a body received as `raw`. Tokenizing may stop once the prompt has `limit` ids: the caller must
/// refuse a prompt of `limit` ids or more, or pass `usize::MAX`.
#[cfg_attr(dgx_muse, allow(unreachable_code))]
pub(crate) fn render_chat_raw(st: &AppState, body: &Value, raw: Option<&[u8]>, limit: usize) -> Result<ChatPrep, ApiError> {
    st.prep_pause();
    let messages = body.get("messages").and_then(Value::as_array).ok_or_else(|| ApiError::bad_param("messages is required", "messages"))?;
    if messages.is_empty() {
        return Err(ApiError::bad_param("messages must not be empty", "messages"));
    }
    let mut tools: Vec<Value> = match body.get("tools") {
        Some(Value::Array(t)) => t.clone(),
        Some(Value::Null) | None => Vec::new(),
        Some(_) => return Err(ApiError::bad_param("tools must be a list", "tools")),
    };
    if st.cfg.chat_format == ChatFormat::Qwen4 {
        validate_qwen4_tools(&tools)?;
        // The encoder shows a tool without a `function` object to the model as a function ([`crate::encoder_qwen4`]). The
        // parser, a named choice and `required` read this list, so it says the same.
        for t in tools.iter_mut().filter(|t| t.is_object() && t.get("function").is_none()) {
            *t = json!({"type": "function", "function": t.take()});
        }
    }
    // Qwen4 reads the messages from the request as received, and marks the cut calls there.
    let marked = if st.cfg.chat_format == ChatFormat::Qwen38 { with_unfinished_calls(messages) } else { None };
    let messages = marked.as_ref().unwrap_or(messages);
    if st.cfg.chat_format == ChatFormat::Qwen38 {
        let unknown = validate_qwen38_tool_input(&tools, messages)?;
        if !unknown.is_empty() {
            eprintln!("dgx-server: warning: left out of the prompt, not a function tool: {}", left_out_tools(&tools, &unknown));
            let mut i = 0;
            tools.retain(|_| {
                i += 1;
                !unknown.contains(&(i - 1))
            });
        }
    }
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
    let include_reasoning = body.get("include_reasoning").and_then(Value::as_bool).unwrap_or(true);
    let left_out = chat_audio_and_video(messages, st.vision.is_some())?;
    // Muse's prompt is built by its own encoder, and nothing below runs. Its `chat_format` stays Qwen3.8's, so that
    // format's checks above (cut calls, the form of tools and arguments) hold for it too.
    #[cfg(dgx_muse)]
    {
        let muse_prompt::Prompt { ids: prompt, media, places: media_places } = muse_prompt::prompt(st, body, raw, limit)?;
        left_out.log();
        return Ok(ChatPrep {
            prompt,
            // Muse always reasons.
            thinking: true,
            tools: std::mem::take(&mut tools),
            tool_choice: tool_choice.clone(),
            include_reasoning,
            media,
            media_places,
            think_budget: None,
        });
    }
    // Qwen4: the encoder's segments, each tokenized under its own flag; no chat template,
    // Qwen4's own effort table ([`QWEN4_EFFORT_MAP`], in qwen4_prompt). With image input off, pictures and the video
    // and audio of tool results become their notes ([`note_pictures`]); with it on, the pictures of user and tool
    // messages are read and placed, and other media parts are notes.
    if st.cfg.chat_format == ChatFormat::Qwen4 {
        let read = match &st.vision {
            Some(_) => Some(qwen4_pictures(messages, &st.cfg.vision)?),
            None => None,
        };
        let counts: Option<Vec<usize>> = read.as_ref().map(|r| r.iter().map(|(m, _)| m.tokens).collect());
        let pictures = counts.as_deref().map_or(Qwen4Pictures::Noted, Qwen4Pictures::Placed);
        let q = qwen4_request_prompt(body, raw, &st.cfg.default_template_kwargs, st.cfg.qwen4_default_effort, pictures)
            .map_err(|r| refusal_error(r, &mut std::io::stderr()))?;
        // The pictures' data is in request order, the prompt's segments need not be: put the data in prompt order.
        let mut placed: Vec<(usize, PlacedPicture)> = q.pictures.iter().copied().zip(read.unwrap_or_default()).collect();
        placed.sort_by_key(|&(at, _)| at);
        let segments: Vec<(usize, usize)> = placed.iter().map(|(at, (m, _))| (*at, m.tokens)).collect();
        let (prompt, offsets) = st.tok.encode_segments_with_pictures(&q.segments, &segments, limit).map_err(|e| ApiError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: format!("encoding the prompt segments failed: {e}"),
            param: None,
            code: None,
        })?;
        let (mut media, media_places): (Vec<MediaSpan>, Vec<(usize, usize)>) = placed.into_iter().map(|(_, picture)| picture).unzip();
        for (m, o) in media.iter_mut().zip(offsets) {
            m.offset = o;
        }
        // A prompt of `limit` ids or more may be cut short; the caller refuses it.
        if prompt.len() < limit {
            check_placed_pictures(&st.tok, &prompt, &media)?;
        }
        left_out.log();
        return Ok(ChatPrep { prompt, thinking: q.thinking, tools, tool_choice, include_reasoning, media, media_places, think_budget: None });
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
    let (msgs, media, media_places) = match &st.vision {
        Some(_) => vision_content(messages, &st.cfg.vision)?,
        None => (text_only_content(messages)?, Vec::new(), Vec::new()),
    };
    let (msgs, tmpl_tools) = match st.cfg.chat_format {
        ChatFormat::Qwen38 => (messages_for_template(&msgs), (!tools.is_empty()).then(|| tools_for_template(&tools))),
        // Qwen4: arguments normalised as Qwen's encoder reads them, tools as sent.
        ChatFormat::Qwen4 => (messages_for_template_qwen4(&msgs), (!tools.is_empty()).then(|| Value::Array(tools.clone()))),
    };
    // The template's messages can stand in another order than the request's: the pictures follow them.
    let media_places = in_prompt_order(&msgs, media_places);
    let mut media = in_prompt_order(&msgs, media);
    // The request's own text is encoded as plain text, not as control tokens (segment.rs). A request whose
    // strings hold no control spelling renders and encodes as a whole, exactly as before.
    let mask = {
        let mut inputs = vec![&msgs];
        inputs.extend(tmpl_tools.as_ref());
        crate::segment::Masker::new(&st.tok.control_strings(), &inputs).map_err(|e| ApiError::bad_param(e.to_string(), "messages"))?
    };
    let (msgs, tmpl_tools) = match &mask {
        Some(m) => (m.mask_messages(&msgs), tmpl_tools.as_ref().map(|t| m.mask_tools(t))),
        None => (msgs, tmpl_tools),
    };
    let encode_err = |e: anyhow::Error| ApiError {
        status: StatusCode::INTERNAL_SERVER_ERROR,
        message: format!("encoding the prompt failed: {e}"),
        param: None,
        code: None,
    };
    let prompt = match &st.vision {
        // A request with images renders with the sentinel template; every other
        // request renders with the chat template, as with vision off.
        Some(v) if !media.is_empty() => {
            let text = v.template.render(&msgs, tmpl_tools.as_ref(), &kw).map_err(|e| ApiError::bad(e.0))?;
            let counts: Vec<usize> = media.iter().map(|m| m.tokens).collect();
            let (prompt, offsets) = st.tok.encode_with_media_masked(&text, &v.sentinel, &counts, mask.as_ref(), limit).map_err(|e| ApiError {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                message: format!("placing the request's images in the prompt failed: {e}"),
                param: None,
                code: None,
            })?;
            for (m, o) in media.iter_mut().zip(offsets) {
                m.offset = o;
            }
            prompt
        }
        _ => {
            let text = st.template.render(&msgs, tmpl_tools.as_ref(), &kw).map_err(|e| ApiError::bad(e.0))?;
            match &mask {
                Some(m) => st.tok.encode_masked(&text, m, limit).map_err(encode_err)?,
                None => st.tok.encode_up_to(&text, limit),
            }
        }
    };
    left_out.log();
    Ok(ChatPrep { prompt, thinking, tools, tool_choice, include_reasoning, media, media_places, think_budget: None })
}

/// What this server takes, as the notes and errors for video and audio word it; `images`: image input is on.
fn accepted(images: bool) -> &'static str {
    if images { "text and images" } else { "text only" }
}

/// The text that stands in for content the model is not given, on all routes: an image where pictures are not read, a
/// document or a file, and the video or audio of a tool result. A client resends its history, so refusing a tool's
/// result would fail every later turn. `images`: image input is on, and the note says what the server does read.
pub(crate) fn omitted(kind: &str, images: bool) -> String {
    match kind {
        "audio" | "video" => format!("[{kind} omitted: this server accepts {}]", accepted(images)),
        "document" | "file" if images => format!("[{kind} omitted: this server accepts {}]", accepted(images)),
        // With image input on, the pictures of user messages and tool results are read, so this one stood elsewhere.
        "image" if images => "[image omitted: this server reads images in user messages and tool results]".into(),
        "image" | "document" | "file" => format!("[{kind} omitted: this server's model reads text only]"),
        t => format!("[{t} block omitted]"),
    }
}

/// `"audio"` or `"video"` for a content part or block that carries one ([`media_kind`]).
pub(crate) fn audio_or_video(part: &Value) -> Option<&'static str> {
    media_kind(part).ok().flatten().filter(|k| matches!(*k, "audio" | "video"))
}

/// The entries of `v` when it is a list.
pub(crate) fn listed(v: Option<&Value>) -> impl Iterator<Item = &Value> {
    v.and_then(Value::as_array).into_iter().flatten()
}

/// The 400 message for the first video or audio part of `content`, a list of parts or blocks outside a tool result,
/// whose part J is named `{at}.J`.
pub(crate) fn check_no_audio_or_video(content: Option<&Value>, at: &str, images: bool) -> Result<(), String> {
    match listed(content).enumerate().find_map(|(j, p)| audio_or_video(p).map(|kind| (j, kind))) {
        Some((j, kind)) => Err(format!("{at}.{j}: {kind} is not accepted; this server accepts {}", accepted(images))),
        None => Ok(()),
    }
}

/// Drops the line breaks at the start of a text across stream pieces: the model writes two after `</think>`. Spaces stay,
/// because an answer can begin with an indented line. For `/v1/messages` and `/v1/responses`.
#[derive(Default)]
pub(crate) struct LeadBreaks {
    started: bool,
}

impl LeadBreaks {
    pub(crate) fn apply(&mut self, s: &str) -> Option<String> {
        // Muse's text goes through as written: it starts with no blank lines of the format's.
        #[cfg(dgx_muse)]
        {
            self.started = true;
        }
        let s = if self.started { s } else { s.trim_start_matches('\n') };
        if s.is_empty() {
            return None;
        }
        self.started = true;
        Some(s.to_string())
    }
}

/// The parts of a request's tool results that became notes, counted by kind for the server's log.
#[derive(Default)]
pub(crate) struct LeftOut(std::collections::BTreeMap<&'static str, usize>);

impl LeftOut {
    /// Counts `part`, a part or block of a tool result: audio, video, and with image input off an image.
    pub(crate) fn count(&mut self, part: &Value, images: bool) {
        let image = || media_kind(part).ok().flatten().filter(|k| *k == "image" && !images);
        if let Some(kind) = audio_or_video(part).or_else(image) {
            *self.0.entry(kind).or_default() += 1;
        }
    }

    /// One line for each kind: the kind and how many, nothing of the parts themselves.
    pub(crate) fn log(&self) {
        for (kind, n) in &self.0 {
            eprintln!("dgx-server: warning: left out of the prompt, {kind} parts of tool results: {n}");
        }
    }
}

/// The chat route's rule for video and audio: a 400 for a part of any message but a tool result, whose parts become
/// notes. Returns what the tool results lose.
fn chat_audio_and_video(messages: &[Value], images: bool) -> Result<LeftOut, ApiError> {
    let mut left_out = LeftOut::default();
    for (i, m) in messages.iter().enumerate() {
        if m.get("role").and_then(Value::as_str) == Some("tool") {
            listed(m.get("content")).for_each(|p| left_out.count(p, images));
        } else {
            for key in ["content", "reasoning_content", "reasoning"] {
                check_no_audio_or_video(m.get(key), &format!("messages.{i}.{key}"), images).map_err(|e| ApiError::bad_param(e, "messages"))?;
            }
        }
    }
    Ok(left_out)
}

/// What an OpenAI content part holds: `None` for text, else the kind of
/// media it carries, or an error for a type this server does not know.
fn media_kind(part: &Value) -> Result<Option<&'static str>, String> {
    part_kind(part.get("type").and_then(Value::as_str), |k| part.get(k).is_some())
}

/// [`media_kind`] from a part's `type` string and the keys it has, for the Qwen4 encoder's own value type.
pub(crate) fn part_kind(ty: Option<&str>, has: impl Fn(&str) -> bool) -> Result<Option<&'static str>, String> {
    Ok(match ty {
        Some("text") => None,
        Some("image_url" | "image" | "input_image") => Some("image"),
        Some("input_audio" | "audio" | "audio_url") => Some("audio"),
        Some("video_url" | "video" | "input_video") => Some("video"),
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
    messages.iter().enumerate().map(|(i, m)| text_only_message(i, m, false)).collect()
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

/// Message `i` of [`text_only_content`]; `images`: image input is on, which the notes for video and audio say.
fn text_only_message(i: usize, m: &Value, images: bool) -> Result<Value, ApiError> {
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
                Some(k) => omitted(k, images),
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

/// The messages for the template, the accepted images and each one's message and content index.
type VisionContent = (Vec<Value>, Vec<MediaSpan>, Vec<(usize, usize)>);

/// [`text_only_content`] with vision on. In user and tool messages each image
/// part is decoded and checked ([`crate::vision::parse_image`]) and becomes
/// `{"type": "image", "picture": k}`, which the template renders as its image placeholder (`k`: its place among
/// the returned images, for [`in_prompt_order`]);
/// such a message keeps its part list (text parts reduced to `type` and
/// `text`, other media as text parts holding the omitted note, as video must
/// be sent as frames). Messages without an image, and images in system or
/// assistant messages, are handled as with vision off, with notes worded for image input on. Returns the messages, the
/// accepted images in request order and the message and content index of each. The
/// first image that takes the request's pixels over the limit ends it; the
/// images after it are not read.
pub(crate) fn vision_content(messages: &[Value], cfg: &VisionConfig) -> Result<VisionContent, ApiError> {
    let mut out = Vec::with_capacity(messages.len());
    let mut media: Vec<MediaSpan> = Vec::new();
    let mut places = Vec::new();
    let mut decoded = 0u64;
    for (i, m) in messages.iter().enumerate() {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        let parts = match m.get("content") {
            Some(Value::Array(parts)) if matches!(role, "user" | "tool") => parts,
            _ => {
                out.push(text_only_message(i, m, true)?);
                continue;
            }
        };
        let kinds = part_kinds(i, parts)?;
        if !kinds.contains(&Some("image")) {
            out.push(text_only_message(i, m, true)?);
            continue;
        }
        let mut content = Vec::with_capacity(parts.len());
        for (j, (p, k)) in parts.iter().zip(&kinds).enumerate() {
            content.push(match k {
                None => json!({"type": "text", "text": part_text(p)}),
                Some("image") => {
                    read_picture(p, i, j, cfg, &mut media, &mut decoded)?;
                    places.push((i, j));
                    json!({"type": "image", "picture": media.len() - 1})
                }
                Some(k) => json!({"type": "text", "text": omitted(k, true)}),
            });
        }
        let mut m = m.clone();
        m["content"] = Value::Array(content);
        out.push(m);
    }
    Ok((out, media, places))
}

/// Reads and checks the picture part `messages.{i}.content.{j}` and appends it to `media`; `decoded` adds up the
/// request's decoded bytes.
fn read_picture(p: &Value, i: usize, j: usize, cfg: &VisionConfig, media: &mut Vec<MediaSpan>, decoded: &mut u64) -> Result<(), ApiError> {
    let span = image_part_url(p)
        .and_then(|u| crate::vision::parse_image(u, cfg))
        .map_err(|e| ApiError::bad_param(format!("messages.{i}.content.{j}: image {} of the request: {e}", media.len() + 1), "messages"))?;
    *decoded += span.decoded_bytes();
    if let Some(e) = crate::vision::check_decoded_bytes(*decoded, cfg) {
        return Err(ApiError::bad_param(e, "messages"));
    }
    media.push(span);
    Ok(())
}

/// A picture and the message and content index of its part in the request.
pub(crate) type PlacedPicture = (MediaSpan, (usize, usize));

/// Qwen4 with image input on: the pictures of the user and tool messages in request order, which is the order the
/// encoder counts them in, each read and checked as [`vision_content`] does. The messages are not rewritten; the
/// encoder reads them as they are.
pub(crate) fn qwen4_pictures(messages: &[Value], cfg: &VisionConfig) -> Result<Vec<PlacedPicture>, ApiError> {
    let (mut media, mut places, mut decoded) = (Vec::new(), Vec::new(), 0u64);
    for (i, m) in messages.iter().enumerate() {
        let Some(Value::Array(parts)) = m.get("content") else { continue };
        if !matches!(m.get("role").and_then(Value::as_str), Some("user" | "tool")) {
            continue;
        }
        for (j, p) in parts.iter().enumerate() {
            if p.is_object() && matches!(media_kind(p), Ok(Some("image"))) {
                read_picture(p, i, j, cfg, &mut media, &mut decoded)?;
                places.push((i, j));
            }
        }
    }
    Ok(media.into_iter().zip(places).collect())
}

/// Each picture in a finished prompt that was built from segments: [`PICTURE_START`] just before its `offset`, its
/// `tokens` [`PICTURE_TOKEN`] ids from there and [`PICTURE_END`] after them. Anything else is a 500 and a log line; such a
/// prompt is never submitted.
pub(crate) fn check_placed_pictures(tok: &Tokenizer, prompt: &[u32], media: &[MediaSpan]) -> Result<(), ApiError> {
    let id = |s: &str| tok.token_to_id(s);
    let (start, pad, end) = (id(PICTURE_START), id(PICTURE_TOKEN), id(PICTURE_END));
    for (k, m) in media.iter().enumerate() {
        let at = |i: usize| prompt.get(i).copied();
        let placed = m.offset > 0
            && at(m.offset - 1) == start
            && prompt.get(m.offset..m.offset + m.tokens).is_some_and(|ids| ids.iter().all(|&i| Some(i) == pad))
            && at(m.offset + m.tokens) == end;
        if !placed || start.is_none() || pad.is_none() || end.is_none() {
            eprintln!("dgx-server: error: picture {} of the request ({} tokens) is not at id {} of the prompt of {} ids", k + 1, m.tokens, m.offset, prompt.len());
            return Err(ApiError { status: StatusCode::INTERNAL_SERVER_ERROR, message: "placing the request's images in the prompt failed".into(), param: None, code: None });
        }
    }
    Ok(())
}

/// What belongs to the request's images (`items`, one for each in request order), in the order their placeholders
/// render: the order of `msgs`, the template's messages, then part order. Each part of `msgs` of type `image` names
/// its place in the request ([`vision_content`]).
pub(crate) fn in_prompt_order<T>(msgs: &Value, items: Vec<T>) -> Vec<T> {
    let mut items: Vec<Option<T>> = items.into_iter().map(Some).collect();
    msgs.as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m.get("content").and_then(Value::as_array))
        .flatten()
        .filter(|p| p.get("type").and_then(Value::as_str) == Some("image"))
        .filter_map(|p| items.get_mut(p.get("picture")?.as_u64()? as usize)?.take())
        .collect()
}

fn stop_strings(body: &Value) -> Result<Vec<String>, ApiError> {
    match body.get("stop") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s.clone()]),
        Some(Value::Array(a)) => a.iter().map(|v| v.as_str().map(str::to_string).ok_or_else(|| ApiError::bad_param("stop must be strings", "stop"))).collect(),
        Some(_) => Err(ApiError::bad_param("stop must be a string or a list of strings", "stop")),
    }
}

/// `v` as an integer in `lo..=hi`: a JSON integer in its own width (i64 or u64), so a float
/// (1.5, 1e30), a string and an out-of-range integer are all None.
fn as_int(v: &Value, lo: i128, hi: i128) -> Option<i128> {
    let Value::Number(n) = v else { return None };
    let x = n.as_i64().map(i128::from).or_else(|| n.as_u64().map(i128::from))?;
    (lo..=hi).contains(&x).then_some(x)
}

/// The optional integer field `name` of the request, checked in the width it was sent in: None when
/// absent or null, HTTP 400 naming the field, the value and what is accepted (`accepted` follows
/// "must be an integer") otherwise. The same error shape as `min_p`.
fn int_param(body: &Value, name: &str, lo: i128, hi: i128, accepted: &str) -> Result<Option<i128>, ApiError> {
    let Some(v) = body.get(name).filter(|v| !v.is_null()) else { return Ok(None) };
    match as_int(v, lo, hi) {
        Some(x) => Ok(Some(x)),
        None => Err(ApiError::bad_param(format!("{name} must be an integer {accepted}, got {v}"), name)),
    }
}

/// Sampling parameters of a request. With `clamp_max_tokens`, a `max_tokens`
/// larger than the room left in the context is cut to that room (the
/// Anthropic API, whose clients send a fixed output budget) instead of
/// rejected.
fn sampling(st: &AppState, body: &Value, prompt_len: usize, clamp_max_tokens: bool) -> Result<SamplingParams, ApiError> {
    reject_unsupported(body)?;
    let number = |k: &str, ok: fn(f64) -> bool, range: &str| match body.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(x) if ok(x) => Ok(Some(x)),
            _ => Err(ApiError::bad_param(format!("{k} must be a number {range}, got {v}"), k)),
        },
    };
    if let Some(v) = body.get("n").filter(|v| !v.is_null())
        && v.as_u64() != Some(1)
    {
        return Err(ApiError::bad_param(format!("only n=1 is supported, got {v}"), "n"));
    }
    let room = st.cfg.max_model_len.saturating_sub(prompt_len) as u64;
    // Both aliases are checked; a JSON null is absent and does not hide the other alias.
    let completion_tokens = int_param(body, "max_completion_tokens", 1, u64::MAX as i128, "of at least 1")?;
    let plain_tokens = int_param(body, "max_tokens", 1, u64::MAX as i128, "of at least 1")?;
    let mut max_tokens = completion_tokens.or(plain_tokens).map_or(room, |n| n as u64);
    if clamp_max_tokens {
        max_tokens = max_tokens.min(room);
    }
    if max_tokens > room {
        // Name the field the client sent: max_completion_tokens wins when both are given.
        let field = if completion_tokens.is_some() { "max_completion_tokens" } else { "max_tokens" };
        return Err(ApiError::bad_param(
            format!("{field} ({max_tokens}) plus the prompt ({prompt_len}) exceeds the maximum context length {}", st.cfg.max_model_len),
            field,
        ));
    }
    let mut stop_ids = st.cfg.eos_token_ids.clone();
    match body.get("stop_token_ids") {
        None | Some(Value::Null) => {}
        Some(Value::Array(a)) => {
            for (i, v) in a.iter().enumerate() {
                match as_int(v, 0, u32::MAX as i128) {
                    Some(x) => stop_ids.push(x as u32),
                    None => {
                        return Err(ApiError::bad_param(format!("stop_token_ids[{i}] must be an integer from 0 to 4294967295, got {v}"), "stop_token_ids"));
                    }
                }
            }
        }
        Some(v) => return Err(ApiError::bad_param(format!("stop_token_ids must be a list of integers from 0 to 4294967295, got {v}"), "stop_token_ids")),
    }
    // Checked in the JSON number's own width, before any narrowing.
    let top_logprobs = int_param(body, "top_logprobs", 0, 20, "from 0 to 20")?;
    let logprobs = match body.get("logprobs") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => None,
        Some(Value::Bool(true)) => Some(top_logprobs.unwrap_or(0) as u32),
        Some(Value::Number(_)) => int_param(body, "logprobs", 0, 20, "from 0 to 20")?.map(|k| k as u32), // completions API: an int
        Some(v) => return Err(ApiError::bad_param(format!("logprobs must be a boolean, or an integer from 0 to 20, got {v}"), "logprobs")),
    };
    let min_p = number("min_p", |x| (0.0..=1.0).contains(&x), "from 0 to 1")?.unwrap_or(0.0) as f32;
    let min_tokens = match body.get("min_tokens") {
        None | Some(Value::Null) => 0,
        Some(v) => match v.as_u64() {
            Some(n) if n <= max_tokens => n,
            Some(n) => return Err(ApiError::bad_param(format!("min_tokens ({n}) must be at most max_tokens ({max_tokens})"), "min_tokens")),
            None => return Err(ApiError::bad_param(format!("min_tokens must be a non-negative integer, got {v}"), "min_tokens")),
        },
    };
    let top_p = top_p(number("top_p", |x| (0.0..=1.0).contains(&x), "from 0 to 1")?, st.cfg.default_top_p)?;
    let temperature = number("temperature", |x| x >= 0.0 && x <= f32::MAX as f64, "of at least 0")?.unwrap_or(st.cfg.default_temperature as f64) as f32;
    let top_k = int_param(body, "top_k", -1, i32::MAX as i128, "from -1 (off) to 2147483647")?;
    let seed = int_param(body, "seed", 0, u64::MAX as i128, "from 0 to 18446744073709551615")?;
    Ok(SamplingParams {
        temperature,
        top_p,
        top_k: top_k.map_or(st.cfg.default_top_k, |k| k as i32),
        seed: seed.map(|s| s as u64),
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

/// Tokens of max_tokens kept for a constrained answer (a forced tool call, a
/// JSON schema, any other grammar) after thinking: thinking ends (only
/// `</think>` is allowed) once fewer than this many are left.
/// Spec forced-tool-calls-after-thinking, open question 2 (value not final).
pub(crate) const CONSTRAINED_RESERVE: u32 = 512;

/// An unforced request's thinking budget is enforced (by a mask) only when it
/// leaves more than this many tokens below max_tokens. See [`think_cap`].
pub(crate) const UNFORCED_THINK_SLACK: u32 = 256;

/// The request's thinking cap in tokens, or None for no thinking phase in its
/// mask:
/// - thinking off: None.
/// - a constrained answer: the client's budget, but at most max_tokens less
///   CONSTRAINED_RESERVE, so that the request reaches its answer. The request
///   is a grammar lane anyway.
/// - free, with a budget: the budget when max_tokens − budget >
///   UNFORCED_THINK_SLACK. A masked lane drafts nothing for the whole request,
///   so this costs speculative decoding, and only such requests pay it.
///   Otherwise None: max_tokens already ends thinking within
///   UNFORCED_THINK_SLACK tokens of the budget, and the request keeps drafting.
/// - free, no budget: None (thinking runs to `</think>` or max_tokens).
pub(crate) fn think_cap(constrained: bool, thinking: bool, budget: Option<u32>, max_tokens: u32) -> Option<u32> {
    if !thinking {
        return None;
    }
    if constrained {
        let room = max_tokens.saturating_sub(CONSTRAINED_RESERVE);
        return Some(budget.map_or(room, |b| b.min(room)));
    }
    let b = budget?;
    (max_tokens.saturating_sub(b) > UNFORCED_THINK_SLACK).then_some(b)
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
                // Of two functions with one name the first counts, as for the reader of a call.
                let mut seen = HashSet::new();
                let functions = p.tools.iter().filter_map(|t| t.get("function"));
                let all = functions
                    .filter_map(|f| {
                        let name = f.get("name")?.as_str().filter(|n| seen.insert(*n))?;
                        Some((name.to_string(), f.get("parameters").cloned().unwrap_or(json!({}))))
                    })
                    .collect();
                return Ok(Some(if one_tool_call(body, p) { GrammarSpec::OneOfTools(all) } else { GrammarSpec::AnyTools(all) }));
            }
            _ => {}
        }
    }
    structured_output(body)
}

/// The fields of `structured_outputs` that are read, and wishes that change nothing about which answers are allowed: about
/// blank space, and about the program that builds the grammar.
const STRUCTURED_FIELDS: [&str; 8] = ["json", "json_object", "regex", "choice", "grammar", "disable_any_whitespace", "disable_fallback", "whitespace_pattern"];

/// The constraint of `structured_outputs`, the `guided_*` fields or `response_format`. A field with a wrong type, a wrong
/// place or an unknown name is a 400: else the client gets free text and takes it for a constrained answer.
fn structured_output(body: &Value) -> Result<Option<GrammarSpec>, ApiError> {
    let set = |k: &str| body.get(k).filter(|v| !v.is_null());
    let so = match set("structured_outputs") {
        None => None,
        Some(Value::Object(o)) => Some(o),
        Some(v) => return Err(ApiError::bad_param(format!("structured_outputs must be an object, got {v}"), "structured_outputs")),
    };
    for (k, v) in so.into_iter().flatten().filter(|(_, v)| !matches!(v, Value::Null | Value::Bool(false))) {
        if !STRUCTURED_FIELDS.contains(&k.as_str()) {
            return Err(ApiError::bad_param(
                format!("structured_outputs.{k} is not supported, got {v}; this server takes json, json_object, regex, choice and grammar"),
                "structured_outputs",
            ));
        }
    }
    // The field's name as the client sent it, for an error, and its value.
    let pick = |k: &str| {
        let own = so.and_then(|o| o.get(k)).filter(|v| !v.is_null()).map(|v| (format!("structured_outputs.{k}"), v));
        own.or_else(|| set(&format!("guided_{k}")).map(|v| (format!("guided_{k}"), v)))
    };
    let wrong = |at: &str, want: &str, v: &Value| ApiError::bad_param(format!("{at} must be {want}, got {v}"), at);
    if let Some((at, j)) = pick("json") {
        let schema = match j {
            Value::String(s) => serde_json::from_str(s).map_err(|e| ApiError::bad(format!("json schema: {e}")))?,
            j => j.clone(),
        };
        if !(schema.is_object() || schema.is_boolean()) {
            return Err(wrong(&at, "a JSON schema (an object, or a string that holds one)", j));
        }
        return Ok(Some(GrammarSpec::JsonSchema(schema)));
    }
    if let Some((at, r)) = pick("regex") {
        return Ok(Some(GrammarSpec::Regex(r.as_str().ok_or_else(|| wrong(&at, "a string", r))?.to_string())));
    }
    if let Some((at, c)) = pick("choice") {
        let all: Option<Vec<String>> = c.as_array().filter(|a| !a.is_empty()).and_then(|a| a.iter().map(|v| v.as_str().map(str::to_string)).collect());
        return Ok(Some(GrammarSpec::Choice(all.ok_or_else(|| wrong(&at, "a list of strings, at least one", c))?)));
    }
    if let Some((at, g)) = pick("grammar") {
        return Ok(Some(GrammarSpec::Lark(g.as_str().ok_or_else(|| wrong(&at, "a string", g))?.to_string())));
    }
    // "Any JSON object" gives way to a `response_format` beside it, which can name a schema.
    let object = match so.and_then(|o| o.get("json_object")) {
        None | Some(Value::Null | Value::Bool(false)) => None,
        Some(Value::Bool(true)) => Some(GrammarSpec::JsonObject),
        Some(v) => return Err(wrong("structured_outputs.json_object", "true or false", v)),
    };
    let Some(format) = set("response_format") else { return Ok(object) };
    match format.get("type").and_then(Value::as_str) {
        Some("json_object") => Ok(Some(GrammarSpec::JsonObject)),
        Some("json_schema") => match response_schema(format) {
            Some(schema @ (Value::Object(_) | Value::Bool(_))) => Ok(Some(GrammarSpec::JsonSchema(schema.clone()))),
            // A named format without a schema: any JSON, as the API that defines it says.
            None if format.get("json_schema").is_some_and(Value::is_object) => Ok(Some(GrammarSpec::JsonSchema(json!({})))),
            _ => Err(ApiError::bad_param("response_format.json_schema.schema must be a JSON schema object", "response_format")),
        },
        Some("text") => Ok(object),
        Some(other) => Err(ApiError::bad_param(format!("unsupported response_format type {other}"), "response_format")),
        None => Err(wrong("response_format", "an object with the type text, json_object or json_schema", format)),
    }
}

/// The request's `top_p`, or the checkpoint's `default`, which nothing has checked before. 0 keeps the best token alone, as
/// many clients mean it. The least value that the sampler gets stands for it: it is far below the share of any token that is
/// the best of the vocabulary.
fn top_p(sent: Option<f64>, default: f32) -> Result<f32, ApiError> {
    match sent.unwrap_or(default as f64) {
        p if (0.0..=1.0).contains(&p) => Ok(p.max(1e-6) as f32),
        p => Err(ApiError::bad_param(format!("top_p must be a number from 0 to 1, got {p}"), "top_p")),
    }
}

/// The schema of a `response_format` of type `json_schema`: in its `json_schema` object, or on the format itself, the form of
/// `/v1/responses` that some clients send here too.
fn response_schema(format: &Value) -> Option<&Value> {
    format.get("json_schema").filter(|j| !j.is_null()).unwrap_or(format).get("schema").filter(|s| !s.is_null())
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
    /// The error is [`EngineEvent::Grammar`] (the client's grammar failed while generating): 400 rather than 500.
    pub(crate) bad_grammar: bool,
    /// Prompt tokens the engine's prefix cache served ([`RequestHandle::cached_tokens`]).
    pub(crate) cached_tokens: usize,
}

impl Outcome {
    /// The error's HTTP status: 503 for a queue timeout, 400 for a grammar that failed while generating, else 500.
    pub(crate) fn error_status(&self) -> StatusCode {
        match (self.unavailable, self.bad_grammar) {
            (true, _) => StatusCode::SERVICE_UNAVAILABLE,
            (_, true) => StatusCode::BAD_REQUEST,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    /// A stop string ended the output inside a tool call. The reply then names the stop string, not a tool call, as the
    /// reason for its end, so that a client does not run the cut call. (`sp` has finished.)
    pub(crate) fn stop_string_cut_a_call(&self, sp: &StreamParser) -> bool {
        matches!(self.stop_reason, Some(Value::String(_))) && sp.in_call()
    }

    /// The reply asks the client to run a call: one of `calls` is whole, and no stop string ended the output inside a call.
    pub(crate) fn asks_for_calls(&self, sp: &StreamParser, calls: &[crate::parser::ParsedCall]) -> bool {
        calls.iter().any(|c| !c.cut) && !self.stop_string_cut_a_call(sp)
    }

    /// The error response of a non-streaming request whose generation failed.
    pub(crate) fn api_error(&self) -> Option<ApiError> {
        self.error.as_ref().map(|e| ApiError { status: self.error_status(), message: e.clone(), param: None, code: None })
    }
}

/// A request's stop strings, and whether its output starts with thinking. They apply to the answer: a stop string that the
/// model writes while it thinks ends nothing, because the client named text of the reply it reads, and ending there would
/// return no answer at all. Thinking ends at `</think>`, or at a `<tool_call>` written without it, as the parser reads it.
/// `/v1/completions` returns raw text, so there the stop strings apply from the first token.
pub(crate) struct Stops {
    pub(crate) strings: Vec<String>,
    pub(crate) after_thinking: bool,
    /// The request offers no tools: a `<tool_call>` is text ([`ParseOptions::no_tools`]) and does not end the thinking.
    #[cfg_attr(dgx_muse, allow(dead_code))]
    pub(crate) no_tools: bool,
    /// The reply reports no calls ([`ParseOptions::suppress_tool_calls`]): the text behind one is the answer.
    #[cfg_attr(dgx_muse, allow(dead_code))]
    pub(crate) no_calls: bool,
    /// Muse, a chat request: its stop strings, logprobs and one-call limit go by where each token stands in the answer
    /// ([`crate::muse_server::Zones`]). With the request's tools. None: raw text.
    #[cfg(dgx_muse)]
    pub(crate) muse: Option<(crate::muse_server::Chat, Vec<Value>)>,
}

/// Drives one engine request: applies stop strings, feeds released pieces to
/// `on_piece`, and returns the outcome. `on_piece` returning false (the
/// client is gone) cancels the request at once, as does dropping the future
/// (the handle cancels on drop).
pub(crate) async fn drive(st: &AppState, handle: RequestHandle, stops: Stops, mut on_piece: impl FnMut(Piece) -> bool) -> Outcome {
    drive_inner(st, handle, stops, 0, false, |p, _| on_piece(p)).await
}

/// What a logprob that is not a finite number is reported as (OpenAI's convention for -inf): never JSON null.
pub(crate) const LOGPROB_FLOOR: f32 = -9999.0;

/// Logprobs that were NaN or +inf (a bug somewhere upstream), since the process started: `/metrics`
/// `dgx_logprob_nonfinite_total`. -inf is not counted: it is a probability of zero.
pub static LOGPROB_NONFINITE_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A finite logprob, as is; -inf (zero probability) becomes [`LOGPROB_FLOOR`]; NaN and +inf (bugs) also become
/// [`LOGPROB_FLOOR`], since JSON cannot carry them, but add one to `bad` so the caller counts and logs them.
pub(crate) fn finite_logprob(x: f32, bad: &mut usize) -> f32 {
    if x.is_finite() {
        x
    } else {
        if x.is_nan() || x == f32::INFINITY {
            *bad += 1;
        }
        LOGPROB_FLOOR
    }
}

/// Applies [`finite_logprob`] to a token's logprob and its alternatives; adds the bug count to `bad`.
fn finite_logprobs(l: &mut TokenLogprobs, bad: &mut usize) {
    l.logprob = finite_logprob(l.logprob, bad);
    for (_, lp) in l.top.iter_mut() {
        *lp = finite_logprob(*lp, bad);
    }
}

/// Adds a request's NaN/+inf logprob count to [`LOGPROB_NONFINITE_TOTAL`]; the one log line for the request, or None
/// when there were none. The caller prints it once per request, never per token.
pub(crate) fn report_nonfinite_logprobs(request_id: u64, bad: usize) -> Option<String> {
    if bad == 0 {
        return None;
    }
    LOGPROB_NONFINITE_TOTAL.fetch_add(bad as u64, Ordering::Relaxed);
    Some(format!("warning: request {request_id}: {bad} logprob value(s) were NaN or +inf and were reported as {LOGPROB_FLOOR}"))
}

#[cfg(test)]
mod logprob_guard_tests {
    use super::*;

    #[test]
    fn only_nan_and_plus_inf_count_as_bugs() {
        let mut bad = 0;
        assert_eq!(finite_logprob(-1.25, &mut bad), -1.25);
        assert_eq!(finite_logprob(0.0, &mut bad), 0.0);
        assert_eq!(finite_logprob(f32::NEG_INFINITY, &mut bad), LOGPROB_FLOOR);
        assert_eq!(bad, 0, "-inf is a zero probability, not a bug");
        assert_eq!(finite_logprob(f32::NAN, &mut bad), LOGPROB_FLOOR);
        assert_eq!(finite_logprob(f32::INFINITY, &mut bad), LOGPROB_FLOOR);
        assert_eq!(bad, 2);
    }

    #[test]
    fn one_nan_is_counted_logged_once_and_the_json_is_valid() {
        let before = LOGPROB_NONFINITE_TOTAL.load(Ordering::Relaxed);
        let mut bad = 0;
        let mut l = TokenLogprobs { logprob: f32::NAN, top: vec![(1, -0.5), (2, f32::NEG_INFINITY)] };
        finite_logprobs(&mut l, &mut bad);
        assert_eq!(bad, 1, "the NaN counts; the -inf alternative does not");
        assert_eq!(l.logprob, LOGPROB_FLOOR);
        assert_eq!(l.top, vec![(1, -0.5), (2, LOGPROB_FLOOR)]);
        // One log line for the request (None when nothing was bad), and the metric moves by the count.
        assert_eq!(report_nonfinite_logprobs(7, 0), None);
        let line = report_nonfinite_logprobs(7, bad).expect("one line");
        assert!(line.contains("request 7") && line.contains("1 logprob"), "{line}");
        assert!(!line.contains('\n'));
        assert_eq!(LOGPROB_NONFINITE_TOTAL.load(Ordering::Relaxed) - before, 1);
        // The JSON a client sees parses and holds a number, never null.
        let s = serde_json::json!({"logprob": l.logprob, "top": l.top}).to_string();
        let v: Value = serde_json::from_str(&s).unwrap();
        assert_eq!(v["logprob"], serde_json::json!(-9999.0));
        assert!(v["top"][1][1].is_number());
    }
}

/// [`drive`] with `min_tokens` (stop strings are not matched before the
/// completion has that many tokens, counted in tokens) and, with each
/// released piece, its token's id and logprobs (None for a token without).
/// The outcome holds every token's logprobs ([`Outcome::logprobs`]), for the
/// non-streaming responses.
pub(crate) async fn drive_full(
    st: &AppState,
    handle: RequestHandle,
    stops: Stops,
    min_tokens: u32,
    on_piece: impl FnMut(Piece, Option<(u32, &TokenLogprobs)>) -> bool,
) -> Outcome {
    drive_inner(st, handle, stops, min_tokens, true, on_piece).await
}

/// [`drive_full`] for a streaming response: the outcome keeps no logprobs ([`Outcome::logprobs`] stays empty). A
/// stream sends each token's logprobs with the piece it releases, so holding them all until the end would grow
/// with the completion (a token with top-20 logprobs is about 1.5 KB in memory). The outcome still holds the token
/// ids, the counts, the finish reason and the error, which the final events need.
pub(crate) async fn drive_stream(
    st: &AppState,
    handle: RequestHandle,
    stops: Stops,
    min_tokens: u32,
    on_piece: impl FnMut(Piece, Option<(u32, &TokenLogprobs)>) -> bool,
) -> Outcome {
    drive_inner(st, handle, stops, min_tokens, false, on_piece).await
}

async fn drive_inner(
    st: &AppState,
    mut handle: RequestHandle,
    stops: Stops,
    min_tokens: u32,
    keep_logprobs: bool,
    mut on_piece: impl FnMut(Piece, Option<(u32, &TokenLogprobs)>) -> bool,
) -> Outcome {
    let mut det = Detokenizer::new();
    #[cfg(not(dgx_muse))]
    let mut thinking = stops.after_thinking;
    // A call stands in the thinking, which goes on behind it.
    #[cfg(not(dgx_muse))]
    let mut thought_calls = false;
    #[cfg(dgx_muse)]
    let mut zones = stops.muse.map(|(chat, tools)| crate::muse_server::Zones::new(chat, tools));
    // Muse: whether thinking came before the answer is known only from the output ([`StopFilter::thought`]).
    #[cfg(dgx_muse)]
    let stops = Stops { after_thinking: false, muse: None, ..stops };
    let mut filter = StopFilter::new(stops.strings, stops.after_thinking);
    let mut out = Outcome { completion_tokens: 0, token_ids: Vec::new(), logprobs: Vec::new(), finish: FinishReason::Length, stop_reason: None, error: None, unavailable: false, bad_grammar: false, cached_tokens: 0 };
    // For each token not yet released, in order, its id and logprobs (None for a token without): a released
    // piece is the next such token, whole or cut by a stop string. Only the tokens the stop filter holds back
    // are here, so it stays short; `out.logprobs` (with `keep_logprobs`) keeps them all.
    let mut unreleased: VecDeque<Option<(u32, TokenLogprobs)>> = VecDeque::new();
    // NaN or +inf logprobs of this request (bugs; see [`report_nonfinite_logprobs`]).
    let (request_id, mut bad_lp) = (handle.id, 0usize);
    #[cfg(dgx_muse)]
    let shown = handle.shown();
    loop {
        let Some(ev) = handle.next().await else {
            // The engine dropped the request without a last event: its worker is gone. The output is not complete.
            out.error = Some("the engine stopped before the request was complete".into());
            break;
        };
        match ev {
            EngineEvent::Token { id, logprobs } => {
                out.completion_tokens += 1;
                out.token_ids.push(id);
                // Non-finite values become LOGPROB_FLOOR before either copy is taken, so the streamed and the
                // kept entries agree.
                let logprobs = logprobs.map(|mut l| {
                    finite_logprobs(&mut l, &mut bad_lp);
                    l
                });
                if keep_logprobs && let Some(l) = &logprobs {
                    out.logprobs.push((id, l.clone()));
                }
                unreleased.push_back(logprobs.map(|l| (id, l)));
                let text = det.push(&st.tok, id);
                let piece = Piece { id: Some(id), text };
                // `</think>` is still thinking; a `<tool_call>` without it is not. Behind that call the model thinks on
                // until `</think>`, by the parser's rule ([`StreamParser::in_hidden_text`]).
                #[cfg(not(dgx_muse))]
                if thinking && !stops.no_tools && st.qwen3.is_call_open(id) {
                    (thinking, thought_calls) = (false, !stops.no_calls);
                }
                #[cfg(not(dgx_muse))]
                let mut released = if thinking {
                    vec![piece]
                } else if out.completion_tokens < min_tokens as usize {
                    filter.pass(piece)
                } else {
                    let marker = st.qwen3.is_marker(id, stops.no_tools);
                    filter.push(piece, marker)
                };
                #[cfg(dgx_muse)]
                let (released, call_done) = {
                    let special = st.tok.special_ids().contains(&id);
                    let early = out.completion_tokens < min_tokens as usize;
                    match zones.as_mut() {
                        Some(z) => {
                            let step = z.push(&st.qwen3, &mut filter, piece, id, special, early);
                            if step.hide_held {
                                unreleased.iter_mut().for_each(|e| *e = None);
                            }
                            if step.hide && let Some(e) = unreleased.back_mut() {
                                *e = None;
                            }
                            (step.released, step.call_done)
                        }
                        // Raw text: stop strings from the first token.
                        None if early => (filter.pass(piece), false),
                        None => (filter.push(piece, special), false),
                    }
                };
                #[cfg(not(dgx_muse))]
                {
                    if st.qwen3.is_think_close(id) {
                        // The answer begins here, also when a call stood in the thinking.
                        if thinking {
                            filter.thought();
                        }
                        (thinking, thought_calls) = (false, false);
                    } else if thought_calls && st.qwen3.is_call_close(id) {
                        // What the filter holds comes before the thinking that follows.
                        released.extend(filter.end_message());
                        thinking = true;
                    }
                }
                let mut alive = true;
                for p in released {
                    let lp = unreleased.pop_front().flatten();
                    alive &= on_piece(p, lp.as_ref().map(|(i, l)| (*i, l)));
                }
                #[cfg(dgx_muse)]
                shown.handled(out.completion_tokens as u32);
                if !alive {
                    out.finish = FinishReason::Cancelled;
                    handle.cancel();
                    break;
                }
                if let Some(s) = &filter.matched {
                    out.finish = FinishReason::Stop;
                    out.stop_reason = Some(json!(s));
                    handle.finish();
                    break;
                }
                // The one call of a one-call request: as a stop token at its end, which Muse does not have.
                #[cfg(dgx_muse)]
                {
                    if call_done {
                        out.finish = FinishReason::Stop;
                        out.stop_reason = st.tok.special_ids().contains(&id).then(|| json!(id));
                        handle.cancel();
                        break;
                    }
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
            EngineEvent::Grammar(e) => {
                out.error = Some(e);
                out.bad_grammar = true;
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
        let tail = Piece { id: None, text: tail };
        #[cfg(not(dgx_muse))]
        let mut pieces = match tail.text.is_empty() {
            true => Vec::new(),
            false if thinking => vec![tail],
            false => filter.push(tail, false),
        };
        #[cfg(dgx_muse)]
        let mut pieces = match zones.as_mut() {
            Some(z) => {
                let step = z.tail(&st.qwen3, &mut filter, tail);
                if step.hide_held {
                    unreleased.iter_mut().for_each(|e| *e = None);
                }
                step.released
            }
            None if tail.text.is_empty() => Vec::new(),
            None => filter.push(tail, false),
        };
        if let Some(s) = &filter.matched {
            out.finish = FinishReason::Stop;
            out.stop_reason = Some(json!(s));
        } else {
            pieces.extend(filter.flush());
        }
        for p in pieces {
            // Only a piece that came from a token has a logprobs entry; the
            // detokenizer's tail and text cut by a stop string have none.
            let lp = if p.id.is_some() { unreleased.pop_front().flatten() } else { None };
            on_piece(p, lp.as_ref().map(|(i, l)| (*i, l)));
        }
    }
    // Muse, a chat reply: the reply's parser may still hold the text that the stop string cut as its first header.
    #[cfg(dgx_muse)]
    {
        if zones.is_some() && filter.matched.is_some() {
            on_piece(Piece { id: Some(crate::parser_muse::STOP_MATCHED), text: String::new() }, None);
        }
    }
    out.cached_tokens = handle.cached_tokens();
    if !out.unavailable {
        st.cache_queries_total.fetch_add(handle.prompt_tokens() as u64, Ordering::Relaxed);
        st.cache_hits_total.fetch_add(out.cached_tokens as u64, Ordering::Relaxed);
    }
    if let Some(line) = report_nonfinite_logprobs(request_id, bad_lp) {
        eprintln!("{line}");
    }
    st.generation_tokens_total.fetch_add(out.completion_tokens as u64, Ordering::Relaxed);
    out
}

/// Awaits a streaming request's generation unless its client disconnects
/// first. On a disconnect the generation future is dropped, and with it the
/// request handle, which cancels the request at once, also during a prefill
/// that has not produced a token for `drive` to notice the disconnect on.
pub(crate) async fn until_closed(tx: &impl crate::stream_budget::ClosedSignal, generation: impl std::future::Future<Output = Outcome>) -> Option<Outcome> {
    tokio::select! {
        biased;
        out = generation => Some(out),
        _ = tx.closed_signal() => None,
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

/// The `logprobs` object of a chat response, streamed or not (the same entries in both). Which tokens have an entry:
/// - a token whose text is returned, whole or in part: a token a stop string cuts, so that part of its text is
///   returned and part is in the stop string, has its entry; a token the stop string removes entirely has none,
///   and neither has a token generated after the stop;
/// - the end-of-turn token has its entry;
/// - with `include_reasoning` false, a token sampled while the model is reasoning has none (its entry names the
///   hidden token and its top alternatives), nor does the `</think>` token.
///
/// The callbacks of [`drive_stream`] apply this: they receive the entry of each released piece.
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
                       "function": {"name": c.name, "arguments": c.sent_arguments()}});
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
    pub(crate) stops: Stops,
    pub(crate) opt: ParseOptions,
    pub(crate) want_lp: Option<u32>,
    /// `min_tokens`, for [`drive_full`] (0: off).
    pub(crate) min_tokens: u32,
}

/// Renders a chat request (OpenAI form), builds its sampling parameters,
/// stop strings, grammar and parser options, and submits it. Both the OpenAI
/// and the Anthropic chat endpoints start generation here.
pub(crate) fn start_chat(
    st: &AppState,
    body: &Value,
    raw: Option<&[u8]>,
    clamp_max_tokens: bool,
    turn: &mut Option<PrepTurn>,
    left: ClientLeft,
) -> Result<ChatRun, ApiError> {
    let prep = prepare_chat(st, body, raw)?;
    submit_chat(st, body, prep, clamp_max_tokens, turn, left)
}

/// [`start_chat`] for a request already rendered by [`render_chat`] (whose
/// caller has checked the context length). It is called from a blocking thread: a request with pictures waits there for
/// their room and their decode, and stops when `left` says that the client has left. It gives back the render's `turn`
/// before that wait.
pub(crate) fn submit_chat(
    st: &AppState,
    body: &Value,
    mut prep: ChatPrep,
    clamp_max_tokens: bool,
    turn: &mut Option<PrepTurn>,
    left: ClientLeft,
) -> Result<ChatRun, ApiError> {
    #[cfg_attr(dgx_muse, allow(unused_mut))]
    let mut params = sampling(st, body, prep.prompt.len(), clamp_max_tokens)?;
    // parallel_tool_calls false under tool_choice auto: the first call's
    // `</tool_call>` ends the generation (required compiles a one-call grammar
    // in grammar_spec; a named tool is one call already).
    if matches!(prep.tool_choice, ToolChoice::Auto) && one_tool_call(body, &prep) {
        // Muse has no token that ends a call: its driver ends the generation ([`Stops::muse`]).
        #[cfg(not(dgx_muse))]
        params.stop_token_ids.push(st.grammars.tool_call_end);
    }
    let stops = Stops {
        strings: stop_strings(body)?,
        after_thinking: prep.thinking,
        no_tools: prep.tools.is_empty(),
        no_calls: matches!(prep.tool_choice, ToolChoice::None),
        #[cfg(dgx_muse)]
        muse: Some((
            crate::muse_server::Chat {
                hide_before_answer: !prep.include_reasoning,
                one_call: matches!(prep.tool_choice, ToolChoice::Auto) && one_tool_call(body, &prep),
            },
            prep.tools.clone(),
        )),
    };
    // A constrained request with thinking on thinks first, then answers: the
    // grammar applies from `</think>`. Thinking is capped by think_cap.
    let spec = grammar_spec(body, Some(&prep))?;
    let cap = think_cap(spec.is_some(), prep.thinking, prep.think_budget, params.max_tokens);
    let bad = ApiError::grammar;
    let grammar = match (spec, cap) {
        (Some(spec), Some(c)) => Some(st.grammars.compile_after_thinking(&spec, c, params.stop_token_ids.clone()).map_err(bad)?),
        (Some(spec), None) => Some(st.grammars.compile(&spec).map_err(bad)?),
        (None, Some(c)) => st.grammars.think_cap_only(c),
        (None, None) => None,
    };
    let grammar = min_tokens_mask(grammar, &params);
    let min_tokens = params.min_tokens;
    let opt = ParseOptions {
        thinking: prep.thinking,
        tools: prep.tools.clone(),
        suppress_tool_calls: matches!(prep.tool_choice, ToolChoice::None) && !prep.tools.is_empty(),
        no_tools: prep.tools.is_empty(),
    };
    let want_lp = params.logprobs;
    // The checks above passed. The pictures come last: reading them is the costly part.
    let pictures = match (prep.media.is_empty(), st.engine.pictures()) {
        (true, _) => Vec::new(),
        (false, Some(index)) => {
            // The wait for the pictures can take a minute, and other large prompts must not wait for it.
            if let Some(turn) = turn {
                turn.rendered();
            }
            crate::intake::pictures(st, &prep.media, &prep.media_places, &index, left)?
        }
        (false, None) => {
            return Err(ApiError { status: StatusCode::NOT_IMPLEMENTED, message: crate::vision::no_tower_message(&prep.media), param: None, code: None });
        }
    };
    // The encoded pictures are not read again, and the answer may take long.
    prep.media = Vec::new();
    st.prompt_tokens_total.fetch_add(prep.prompt.len() as u64, Ordering::Relaxed);
    let handle = st
        .engine
        .clone()
        .submit(GenerateRequest { prompt: prep.prompt.clone(), params, grammar, pictures })
        .map_err(ApiError::submit)?
        .with_prompt_tokens(prep.prompt.len());
    Ok(ChatRun { prep, handle, stops, opt, want_lp, min_tokens })
}

/// Refuses a request that is not sent as JSON with 415, by the rule and in the words of axum's `Json`: `application/json` or
/// `application/*+json`, parameters allowed. For the routes that read the body's bytes themselves; the others use [`JsonRaw`]
/// or `Json`.
pub(crate) fn require_json(headers: &axum::http::HeaderMap) -> Result<(), ApiError> {
    let given = headers.get(axum::http::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("");
    let kind = given.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
    if kind == "application/json" || (kind.starts_with("application/") && kind.ends_with("+json")) {
        return Ok(());
    }
    Err(ApiError {
        status: StatusCode::UNSUPPORTED_MEDIA_TYPE,
        message: "Expected request with `Content-Type: application/json`".into(),
        param: None,
        code: None,
    })
}

/// `Json<Value>` that also keeps the body's bytes. The bytes are read first, then the same `Json` extractor runs on
/// them, so content-type checks are axum's own. A rejection keeps axum's status and text in the JSON error envelope
/// (axum alone answers with plain text); [`json_413`] still rewrites a body over the limit.
pub(crate) struct JsonRaw(pub(crate) Value, pub(crate) axum::body::Bytes);

impl From<axum::extract::rejection::JsonRejection> for ApiError {
    fn from(r: axum::extract::rejection::JsonRejection) -> Self {
        ApiError { status: r.status(), message: r.body_text(), param: None, code: None }
    }
}

impl From<axum::extract::rejection::BytesRejection> for ApiError {
    fn from(r: axum::extract::rejection::BytesRejection) -> Self {
        ApiError { status: r.status(), message: r.body_text(), param: None, code: None }
    }
}

impl<S: Send + Sync> axum::extract::FromRequest<S> for JsonRaw {
    type Rejection = ApiError;

    async fn from_request(req: axum::extract::Request, state: &S) -> Result<Self, Self::Rejection> {
        let (parts, body) = req.into_parts();
        let first = axum::extract::Request::from_parts(parts.clone(), body);
        let bytes = <axum::body::Bytes as axum::extract::FromRequest<S>>::from_request(first, state).await?;
        let again = axum::extract::Request::from_parts(parts, axum::body::Body::from(bytes.clone()));
        let Json(v) = <Json<Value> as axum::extract::FromRequest<S>>::from_request(again, state).await?;
        Ok(JsonRaw(v, bytes))
    }
}

async fn chat(State(st): State<Arc<AppState>>, JsonRaw(body, raw): JsonRaw) -> ApiResult {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    // Rendering and tokenizing a long prompt takes seconds of CPU: on a blocking thread, not a runtime worker.
    let (run, body) = {
        let turn = st.prep_turn(raw.len()).await?;
        let st = st.clone();
        // Dropped with this future, which is how the blocking thread learns that the client left.
        let (_here, left) = watch_client();
        let run = move || {
            let mut turn = turn;
            (start_chat(&st, &body, Some(&raw), false, &mut turn, left), body)
        };
        tokio::task::spawn_blocking(run).await.map_err(prep_join_error)?
    };
    let ChatRun { prep, handle, stops, opt, want_lp, min_tokens } = run?;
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
        // The logprobs entries are collected here, by the rule the streaming path uses (see `chat_logprobs`), so a
        // streamed and a non-streamed response carry the same entries.
        let mut kept_lp: Vec<(u32, TokenLogprobs)> = Vec::new();
        let out = drive_stream(&st, handle, stops, min_tokens, |p, lp| {
            #[cfg(not(dgx_muse))]
            let hidden = !prep.include_reasoning && sp.in_hidden_text();
            // Muse: the driver gives no entry for a token before the answer, and every one after it counts.
            #[cfg(dgx_muse)]
            let hidden = false;
            if let (Some(_), Some((tid, l)), false) = (want_lp, lp, hidden) {
                kept_lp.push((tid, l.clone()));
            }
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
        let run = out.asks_for_calls(&sp, parsed.tool_calls.as_deref().unwrap_or_default());
        let msg = chat_message(&prep, parsed);
        let has_calls = msg["tool_calls"].as_array().is_some_and(|a| !a.is_empty()) && run;
        let mut choice = json!({
            "index": 0, "message": msg,
            "logprobs": want_lp.map(|k| chat_logprobs(&st, &kept_lp, k, as_ids)),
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
    // handle and cancels the request. The channel counts the bytes the client has not read: over the budget
    // (`stream_budget`), a send fails like a disconnect, after one error event and `[DONE]`.
    let (tx, rx) = crate::stream_budget::channel(crate::stream_budget::stream_budget_bytes(), crate::stream_budget::openai_terminal());
    let st2 = st.clone();
    tokio::spawn(async move {
        // The data of one chunk event.
        let chunk = |delta: Value, finish: Option<Value>, extra: Option<(&str, Value)>| {
            let mut c = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                               "choices": [{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}]});
            if let Some((k, v)) = extra {
                c["choices"][0][k] = v;
            }
            c.to_string()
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
        #[cfg(dgx_muse)]
        let shown = handle.shown();
        #[cfg(dgx_muse)]
        shown.streams();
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
            let sent = tx2.send_data(chunk(Value::Object(delta), None, lp));
            #[cfg(dgx_muse)]
            if sent {
                shown.text();
            }
            sent
        };
        let mut alive = true;
        // Streaming keeps no per-token logprobs in the outcome: each chunk carries the ones behind its delta
        // (`pending_lp`), and the final chunk the rest. The outcome keeps the token ids (`return_ids`) and counts.
        let generation = drive_stream(&st2, handle, stops, min_tokens, |p, lp| {
            if !alive || tx.is_closed() {
                alive = false;
                return false;
            }
            // A token sampled while the parser is in reasoning that the request hides (include_reasoning off) has
            // no logprobs entry: the entry names the token and its top alternatives, which are hidden reasoning
            // text. (The non-streaming response sends no logprobs at all for such a request.) This covers the
            // `</think>` token, sampled at a reasoning position, and tokens whose text the parser holds back.
            #[cfg(not(dgx_muse))]
            let hidden = !include_reasoning && sp.in_hidden_text();
            // Muse: as in the non-streaming reply.
            #[cfg(dgx_muse)]
            let hidden = false;
            if let (Some(_), Some((tid, l)), false) = (want_lp, lp, hidden) {
                pending_lp.push((tid, l.clone()));
            }
            // Logprobs held for the next chunk (a tool call or a stop string being held) count against the
            // stream's budget with the queued events.
            if let Some(k) = want_lp
                && !tx.check_held(pending_lp.len() * held_entry_bytes(k))
            {
                alive = false;
                return false;
            }
            if !role_sent {
                role_sent = true;
                if !tx.send_data(role_chunk.clone()) {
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
            tx.send_data(json!({"error": {"message": e, "code": out.error_status().as_u16()}}).to_string());
            tx.send_data("[DONE]".into());
            return;
        }
        if !role_sent && !tx.send_data(role_chunk) {
            return;
        }
        let d = sp.finish(&st2.qwen3, "");
        let run = out.asks_for_calls(&sp, &d.tool_calls);
        send_delta(d, &mut calls_sent, &mut pending_lp);
        let finish = resolve_finish(out.finish, calls_sent > 0 && run, &prep.tool_choice);
        let mut last = chunk(json!({}), Some(json!(finish)), Some(("stop_reason", out.stop_reason.clone().unwrap_or(Value::Null))));
        if let Some(k) = want_lp {
            let mut c = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                               "choices": [{"index": 0, "delta": {}, "finish_reason": finish, "stop_reason": out.stop_reason,
                                            "logprobs": chat_logprobs(&st2, &pending_lp, k, as_ids)}]});
            if return_ids {
                c["choices"][0]["token_ids"] = json!(out.token_ids);
            }
            last = c.to_string();
        }
        tx.send_data(last);
        if include_usage {
            let u = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [],
                           "usage": {"prompt_tokens": prompt_len, "total_tokens": prompt_len + out.completion_tokens,
                                     "completion_tokens": out.completion_tokens, "prompt_tokens_details": {"cached_tokens": out.cached_tokens}}});
            tx.send_data(u.to_string());
        }
        tx.send_data("[DONE]".into());
    });
    Ok(sse_response(rx))
}

/// The serialized size, estimated, of one held token's logprobs with `k` top alternatives in a chat chunk (the token, its
/// logprob and bytes, and per alternative a token string, a logprob and a bytes array: 70 to 100 bytes). For the
/// stream budget; the queued events are counted exactly, these are held and not yet serialized.
fn held_entry_bytes(k: u32) -> usize {
    120 + 90 * k as usize
}

#[cfg(test)]
mod pending_logprobs_tests {
    use super::held_entry_bytes;

    // By the estimate held_entry_bytes(20) = 1,920 bytes, held tool-call logprobs reach the default 16 MiB budget after
    // 16,777,216 / 1,920 = 8,738 tokens at top-20, not at max_tokens. The estimate is above the measured 1,655-byte
    // top-20 event with its envelope (tests/stream_budget.rs), so the held count trips the budget early, not late.
    #[test]
    fn held_entries_reach_the_default_budget_long_before_max_tokens() {
        let budget = crate::stream_budget::DEFAULT_STREAM_BUDGET_BYTES;
        assert!(held_entry_bytes(20) * 8_800 > budget && held_entry_bytes(20) * 8_000 < budget);
        assert!(held_entry_bytes(20) * 262_144 > budget * 20);
        assert!(held_entry_bytes(0) < held_entry_bytes(1));
    }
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

async fn completions(State(st): State<Arc<AppState>>, JsonRaw(body, _): JsonRaw) -> ApiResult {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    let prompt: Vec<u32> = match body.get("prompt") {
        Some(Value::String(s)) => encode_blocking(&st, s.clone()).await?,
        Some(Value::Array(a)) if a.iter().all(Value::is_u64) => {
            check_prompt_ids(a.iter().map(|v| v.as_u64().unwrap()), st.real_vocab)?;
            st.tok.without_media(a.iter().map(|v| v.as_u64().unwrap() as u32).collect())
        }
        Some(Value::Array(a)) if a.len() == 1 && a[0].is_string() => encode_blocking(&st, a[0].as_str().unwrap().to_owned()).await?,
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
    let stops = Stops {
        strings: stop_strings(&body)?,
        after_thinking: false,
        no_tools: true,
        no_calls: true,
        #[cfg(dgx_muse)]
        muse: None,
    };
    let grammar = match grammar_spec(&body, None)? {
        Some(spec) => Some(st.grammars.compile(&spec).map_err(ApiError::grammar)?),
        None => None,
    };
    let grammar = min_tokens_mask(grammar, &params);
    let min_tokens = params.min_tokens;
    let want_lp = params.logprobs;
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = body.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    let prompt_len = prompt.len();
    st.prompt_tokens_total.fetch_add(prompt_len as u64, Ordering::Relaxed);
    let handle = st.engine.clone().submit(GenerateRequest { prompt, params, grammar, pictures: Vec::new() }).map_err(ApiError::submit)?.with_prompt_tokens(prompt_len);
    let id = format!("cmpl-{}", random_hex());
    let created = now();
    let model = st.cfg.model_name.clone();
    // As the chat route: "token_id:<id>" strings in place of decoded text (clients read output ids from here).
    let as_ids = body.get("return_tokens_as_token_ids").and_then(Value::as_bool).unwrap_or(false);
    let lp_json = move |st: &AppState, lps: &[(u32, TokenLogprobs)], k: u32| {
        let tokens: Vec<String> = lps.iter().map(|(i, _)| token_str(st, *i, as_ids)).collect();
        let tlp: Vec<f32> = lps.iter().map(|(_, l)| l.logprob).collect();
        let top: Vec<Value> = lps
            .iter()
            .map(|(_, l)| Value::Object(l.top.iter().take(k as usize).map(|(t, lp)| (token_str(st, *t, as_ids), json!(lp))).collect()))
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
    let (tx, rx) = crate::stream_budget::channel(crate::stream_budget::stream_budget_bytes(), crate::stream_budget::openai_terminal());
    let st2 = st.clone();
    tokio::spawn(async move {
        let mut alive = true;
        // With logprobs: those of the tokens no chunk has carried yet (an EOS
        // or an empty piece sends none; they go with the next chunk).
        let mut pending_lp: Vec<(u32, TokenLogprobs)> = Vec::new();
        #[cfg(dgx_muse)]
        let shown = handle.shown();
        #[cfg(dgx_muse)]
        shown.streams();
        let generation = drive_stream(&st2, handle, stops, min_tokens, |p, lp| {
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
            alive = tx.send_data(c.to_string());
            #[cfg(dgx_muse)]
            if alive {
                shown.text();
            }
            alive
        });
        let Some(out) = until_closed(&tx, generation).await else { return };
        if !alive {
            return;
        }
        if let Some(e) = &out.error {
            tx.send_data(json!({"error": {"message": e, "code": out.error_status().as_u16()}}).to_string());
            tx.send_data("[DONE]".into());
            return;
        }
        let lps = want_lp.map(|k| lp_json(&st2, &pending_lp, k));
        let c = json!({"id": id, "object": "text_completion", "created": created, "model": model,
                       "choices": [{"index": 0, "text": "", "logprobs": lps, "finish_reason": finish_str(out.finish), "stop_reason": out.stop_reason}]});
        tx.send_data(c.to_string());
        if include_usage {
            let u = json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": [],
                           "usage": {"prompt_tokens": prompt_len, "total_tokens": prompt_len + out.completion_tokens, "completion_tokens": out.completion_tokens,
                                     "prompt_tokens_details": {"cached_tokens": out.cached_tokens}}});
            tx.send_data(u.to_string());
        }
        tx.send_data("[DONE]".into());
    });
    Ok(sse_response(rx))
}

// ── /tokenize, /detokenize ───────────────────────────────────────────────────

// Rendering and tokenizing (and decoding) run on a blocking thread, not a runtime worker: a 250K-token prompt takes
// seconds of CPU.
async fn tokenize(State(st): State<Arc<AppState>>, JsonRaw(body, raw): JsonRaw) -> ApiResult {
    let st_b = st.clone();
    let turn = st.prep_turn(raw.len()).await?;
    let tokens = tokio::task::spawn_blocking(move || -> Result<Vec<u32>, ApiError> {
        let _turn = turn;
        if body.get("messages").is_some() {
            Ok(prepare_chat(&st_b, &body, Some(&raw))?.prompt)
        } else if let Some(Value::String(p)) = body.get("prompt") {
            st_b.prep_pause();
            Ok(st_b.tok.encode_up_to(p, usize::MAX))
        } else {
            Err(ApiError::bad("tokenize needs messages or prompt"))
        }
    })
    .await
    .map_err(prep_join_error)??;
    Ok(Json(json!({"count": tokens.len(), "max_model_len": st.cfg.max_model_len, "tokens": tokens, "token_strs": null})).into_response())
}

async fn detokenize(State(st): State<Arc<AppState>>, JsonRaw(body, _): JsonRaw) -> ApiResult {
    let raw: Vec<u64> = body
        .get("tokens")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError::bad_param("tokens is required", "tokens"))?
        .iter()
        .filter_map(Value::as_u64)
        .collect();
    // An id at or above the tokenizer's limit is a 400, not an empty string or a wrapped id.
    check_prompt_ids(raw.iter().copied(), st.real_vocab).map_err(|mut e| {
        e.param = Some("tokens".into());
        e.message = e.message.replace("prompt token id", "token id");
        e
    })?;
    let ids: Vec<u32> = raw.into_iter().map(|x| x as u32).collect();
    let st_b = st.clone();
    let text = tokio::task::spawn_blocking(move || {
        st_b.prep_pause();
        st_b.tok.decode(&ids)
    })
    .await
    .map_err(prep_join_error)?;
    Ok(Json(json!({"prompt": text})).into_response())
}

#[cfg(test)]
mod robust_tests {
    use super::{KvPool, StatusCode, health_answer, kv_pool_metrics, kv_wait_metrics, robust_metrics, status_lines};
    use crate::engine::RobustCounters;

    #[test]
    fn health_keeps_its_codes_and_says_degraded_with_a_200() {
        assert_eq!(health_answer(true, None), (StatusCode::OK, String::new()), "ok is an empty 200, as before");
        assert_eq!(health_answer(false, None), (StatusCode::SERVICE_UNAVAILABLE, String::new()), "warm-up and a stopped worker stay 503");
        let d = "degraded: worker reset at 2026-12-16T00:24:05Z, device error 0x1".to_string();
        assert_eq!(health_answer(true, Some(d.clone())), (StatusCode::OK, d));
        assert_eq!(health_answer(false, Some("degraded: x".into())).0, StatusCode::SERVICE_UNAVAILABLE, "a stopped worker wins");
    }

    #[test]
    fn health_says_a_request_waits_for_kv_pages_and_metrics_count_the_wait() {
        // A deferred front request shows in /health's 200 body (dgxer status prints it) and as a gauge.
        assert_eq!(status_lines(None, None), None);
        assert_eq!(status_lines(None, Some((7, 12))).as_deref(), Some("waiting for KV pages: req 7, 12 s"));
        let d = "degraded: worker reset at t, x".to_string();
        assert_eq!(status_lines(Some(d.clone()), None), Some(d.clone()));
        assert_eq!(status_lines(Some(d.clone()), Some((7, 0))), Some(format!("{d}\nwaiting for KV pages: req 7, 0 s")));
        assert_eq!(health_answer(true, status_lines(None, Some((7, 12)))).0, StatusCode::OK, "a wait is no failure");
        assert!(kv_wait_metrics(None).ends_with("dgx_kv_wait_seconds 0\n"));
        assert!(kv_wait_metrics(Some((7, 12))).ends_with("dgx_kv_wait_seconds 12\n"));
    }

    #[test]
    fn metrics_list_the_page_pool() {
        let m = kv_pool_metrics(KvPool { total: 100, free: 10, evictable: 50, promised: 25, unreserved: 35 });
        let lines: Vec<&str> = m.lines().filter(|l| !l.starts_with('#')).collect();
        assert_eq!(lines, [
            "dgx_kv_pages{state=\"total\"} 100",
            "dgx_kv_pages{state=\"free\"} 10",
            "dgx_kv_pages{state=\"evictable\"} 50",
            "dgx_kv_pages{state=\"promised\"} 25",
            "dgx_kv_pages{state=\"unreserved\"} 35",
        ]);
        assert_eq!(m.matches("# TYPE dgx_kv_pages gauge\n").count(), 1);
    }

    #[test]
    fn metrics_list_the_reset_and_lane_error_counters() {
        let m = robust_metrics(&RobustCounters { worker_resets: 2, lane_errors_nonfinite: 3, lane_errors_catchup: 4, nonfinite_cache_rejects: 5, prompt_snap_rejected: 6, prompt_snap_check_busy: 7 });
        assert!(m.contains("dgx_prompt_snap_skipped_total{reason=\"rejected\"} 6\ndgx_prompt_snap_skipped_total{reason=\"check_busy\"} 7\n"), "{m}");
        assert!(m.contains("# TYPE dgx_nonfinite_cache_rejects_total counter\ndgx_nonfinite_cache_rejects_total 5\n"), "{m}");
        assert!(m.contains("# TYPE dgx_worker_resets_total counter\ndgx_worker_resets_total 2\n"), "{m}");
        assert!(m.contains("dgx_lane_errors_total{kind=\"nonfinite\"} 3\n"), "{m}");
        assert!(m.contains("dgx_lane_errors_total{kind=\"catchup\"} 4\n"), "{m}");
        assert!(robust_metrics(&RobustCounters::default()).contains("dgx_worker_resets_total 0\n"), "present at zero");
    }
}

#[cfg(test)]
mod tool_input_tests {
    use serde_json::json;

    use super::*;

    fn good_tools() -> Vec<Value> {
        vec![
            json!({"type": "function", "function": {"name": "read_file", "description": "Read.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}),
            json!({"function": {"name": "no_type"}}),
        ]
    }

    fn calls(args: Value) -> Vec<Value> {
        vec![
            json!({"role": "user", "content": "go"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "f", "arguments": args}}]}),
        ]
    }

    fn refused(tools: &[Value], msgs: &[Value]) -> ApiError {
        let e = validate_qwen38_tool_input(tools, msgs).expect_err("must be refused");
        assert_eq!(e.status, StatusCode::BAD_REQUEST);
        e
    }

    #[test]
    fn bare_tool_is_refused_with_its_index() {
        let mut t = good_tools();
        t.push(json!({"name": "bare", "description": "d", "parameters": {"type": "object"}}));
        let e = refused(&t, &[]);
        assert!(e.message.starts_with("tools[2].function: Field required"), "{}", e.message);
        assert_eq!(e.param.as_deref(), Some("tools"));
    }

    #[test]
    fn tool_without_a_function_name_is_refused() {
        for f in [json!({"description": "d"}), json!({"name": ""}), json!({"name": 3})] {
            let e = refused(&[json!({"type": "function", "function": f})], &[]);
            assert!(e.message.starts_with("tools[0].function.name"), "{}", e.message);
        }
        assert!(refused(&[json!("read_file")], &[]).message.starts_with("tools[0]"));
        assert!(refused(&[json!({"type": 7, "function": {"name": "x"}})], &[]).message.starts_with("tools[0].type"));
    }

    /// Agent clients send tool types other than "function" (OpenAI "custom", client-side tools): not malformed, so
    /// they are returned for leaving out with a warning, not refused; the function tools around them are still checked.
    #[test]
    fn unknown_tool_types_are_left_out_not_refused() {
        let mut t = good_tools();
        t.insert(1, json!({"type": "custom", "name": "apply_patch", "description": "d"}));
        t.push(json!({"type": "text_editor_20250124", "name": "str_replace_editor"}));
        assert_eq!(validate_qwen38_tool_input(&t, &[]).unwrap(), vec![1, 3]);
        assert_eq!(left_out_tools(&t, &[1, 3]), "tools[1] (type \"custom\"), tools[3] (type \"text_editor_20250124\")");
        t.push(json!({"type": "function", "function": {"name": ""}}));
        assert!(refused(&t, &[]).message.starts_with("tools[4].function.name"));
    }

    /// Qwen4 (v1.1): a tool that says "function" without a usable function object is the same 400 as on
    /// Qwen3.8; the forms the Qwen4 encoder handles itself (no type, other types, bare dicts) pass through.
    #[test]
    fn qwen4_function_tool_without_a_function_is_refused() {
        let e = validate_qwen4_tools(&[json!({"type": "function"})]).expect_err("R1: bare {type: function}");
        assert_eq!((e.status, e.param.as_deref()), (StatusCode::BAD_REQUEST, Some("tools")));
        assert!(e.message.starts_with("tools[0].function: Field required (a tool must be {\"type\": \"function\""), "{}", e.message);
        let e = validate_qwen4_tools(&[good_tools()[0].clone(), json!({"type": "function", "name": "f", "parameters": {}})]).unwrap_err();
        assert!(e.message.starts_with("tools[1].function: Field required"), "{}", e.message);
        for f in [json!({"description": "d"}), json!({"name": ""}), json!({"name": 3}), json!("f")] {
            let e = validate_qwen4_tools(&[json!({"type": "function", "function": f})]).unwrap_err();
            assert!(e.message.starts_with("tools[0].function"), "{f}: {}", e.message);
        }
        // Left to the encoder: good tools, a tool with no type, another type, a non-object.
        validate_qwen4_tools(&good_tools()).unwrap();
        for t in [json!({"description": "no name"}), json!({"type": "custom", "name": "x"}), json!("read_file"), json!({"type": 7})] {
            validate_qwen4_tools(&[t.clone()]).unwrap_or_else(|e| panic!("{t}: {}", e.message));
        }
    }

    #[test]
    fn arguments_that_are_not_a_json_object_are_refused_with_their_index() {
        for bad in [json!("{not json"), json!("[1, 2]"), json!("3"), json!("\"s\""), json!("null"), json!([{"a": 1}]), json!(7), json!(true)] {
            let e = refused(&[], &calls(bad.clone()));
            assert!(e.message.starts_with("messages[1].tool_calls[1].function.arguments:"), "{bad}: {}", e.message);
            assert_eq!(e.param.as_deref(), Some("messages"));
        }
        let m = [json!({"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function"}]})];
        assert!(refused(&[], &m).message.starts_with("messages[0].tool_calls[0].function"));
    }

    /// The thinking cap: an unforced budget is masked only
    /// when max_tokens − budget > UNFORCED_THINK_SLACK (one side of the
    /// boundary each way); a constrained answer always follows thinking under a cap
    /// that leaves CONSTRAINED_RESERVE for it; thinking off has no cap.
    #[test]
    fn think_cap_masks_only_a_budget_that_can_bind() {
        let s = UNFORCED_THINK_SLACK;
        assert_eq!(think_cap(false, true, Some(1000), 1000 + s + 1), Some(1000), "binds: masked");
        assert_eq!(think_cap(false, true, Some(1000), 1000 + s), None, "max_tokens bounds it: drafting kept");
        assert_eq!(think_cap(false, true, None, 4096), None);
        assert_eq!(think_cap(false, false, Some(10), 4096), None);
        let r = CONSTRAINED_RESERVE;
        assert_eq!(think_cap(true, true, None, 4096), Some(4096 - r));
        assert_eq!(think_cap(true, true, Some(100), 4096), Some(100));
        assert_eq!(think_cap(true, true, Some(4000), 4096), Some(4096 - r));
        assert_eq!(think_cap(true, true, None, r - 1), Some(0), "no room: only </think>, then the answer");
        assert_eq!(think_cap(true, false, None, 4096), None);
    }

    #[test]
    fn well_formed_input_is_accepted_and_renders_as_before() {
        for ok in [json!("{\"path\": \"x\"}"), json!({"path": "x"}), json!(""), json!("  "), Value::Null] {
            validate_qwen38_tool_input(&good_tools(), &calls(ok.clone())).unwrap_or_else(|e| panic!("{ok}: {}", e.message));
        }
        // No arguments key at all, a tool message, and a non-assistant message with odd tool_calls are not checked.
        let m = [
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f"}}]}),
            json!({"role": "tool", "tool_call_id": "a", "content": "r"}),
            json!({"role": "user", "content": "x", "tool_calls": [1]}),
        ];
        validate_qwen38_tool_input(&[], &m).unwrap();
        // What the template receives is unchanged by the validation: the tools rebuilt in OpenAI order, string
        // arguments parsed into objects.
        let t = tools_for_template(&good_tools());
        assert_eq!(
            serde_json::to_string(&t).unwrap(),
            "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":\"Read.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}},{\"type\":\"function\",\"function\":{\"name\":\"no_type\",\"description\":null,\"parameters\":null}}]"
        );
        let msgs = messages_for_template(&calls(json!("{\"path\": \"x\"}")));
        assert_eq!(msgs[1]["tool_calls"][1]["function"]["arguments"], json!({"path": "x"}));
        assert_eq!(msgs[1]["tool_calls"][0]["function"]["arguments"], json!({}));
    }
}
