//! The engine's host side that needs no GPU: the OpenAI-compatible HTTP API
//! and the Anthropic Messages API beside it, tokenizer, chat template, qwen3
//! reasoning and tool-call parsing, grammar masks, behind an
//! [`engine::Engine`] trait that [`mock::MockEngine`] implements for tests.

pub mod anthropic;
pub mod api;
pub mod auth;
pub mod encoder_muse;
pub mod encoder_qwen4;
#[cfg(test)]
mod media_order_tests;
pub mod engine;
pub mod grammar;
mod intake;
pub mod mock;
#[cfg(dgx_muse)]
mod muse_server;
pub mod net;
pub mod parser;
pub mod parser_muse;
#[cfg(test)]
mod parser_muse_accept;
pub mod pictures;
pub mod pixels;
pub mod pyjson;
pub mod responses;
pub mod segment;
pub mod stop;
pub mod stream_budget;
pub mod template;
pub mod tokenizer;
mod vocab_env;
pub mod vision;
#[cfg(dgx_muse)]
pub mod vision_muse;
mod work;
mod written_out;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

#[cfg_attr(dgx_muse, allow(unused_imports))]
use serde_json::{Map, Value, json};

/// Loads tokenizer, template and generation defaults from a checkpoint
/// directory and builds the server state around `engine`, with image input
/// off.
pub fn app_state(ckpt: &Path, engine: Arc<dyn engine::Engine>, model_name: &str, max_model_len: usize) -> anyhow::Result<Arc<api::AppState>> {
    app_state_with_vision(ckpt, engine, model_name, max_model_len, vision::VisionConfig::default())
}

/// [`app_state`] with the image-input settings `vision` (the `--vision`
/// flags). With `vision.enabled` the caps are validated and the sentinel
/// template ([`vision::VisionTemplate`]) is built from the chat template.
pub fn app_state_with_vision(
    ckpt: &Path,
    engine: Arc<dyn engine::Engine>,
    model_name: &str,
    max_model_len: usize,
    vision: vision::VisionConfig,
) -> anyhow::Result<Arc<api::AppState>> {
    app_state_with_files(ckpt, ModelFiles::default(), engine, model_name, max_model_len, vision)
}

/// Where the tokenizer and chat template come from (the `tokenizer` and `chat_template` settings). `None`: the
/// checkpoint directory's `tokenizer.json` / `chat_template.jinja`. A checkpoint can ship neither or a wrong one
/// (RedHatAI's Qwen4 NVFP4 snapshot has no tokenizer.json and a placeholder template), so both can be given.
#[derive(Clone, Debug, Default)]
pub struct ModelFiles {
    pub tokenizer: Option<std::path::PathBuf>,
    pub chat_template: Option<std::path::PathBuf>,
    /// Not a file: the `qwen4_default_effort` setting (default "high"), which reaches the server state by the same
    /// path.
    pub qwen4_default_effort: api::DefaultEffort,
}

impl ModelFiles {
    pub fn tokenizer_path(&self, ckpt: &Path) -> std::path::PathBuf {
        self.tokenizer.clone().unwrap_or_else(|| ckpt.join("tokenizer.json"))
    }

    pub fn chat_template_path(&self, ckpt: &Path) -> std::path::PathBuf {
        self.chat_template.clone().unwrap_or_else(|| ckpt.join("chat_template.jinja"))
    }
}

/// The ids that end an answer: those of the checkpoint's `generation_config.json`, else the tokenizer's two end tokens.
fn stop_ids(generation: &Value, tok: &tokenizer::Tokenizer) -> Vec<u32> {
    match &generation["eos_token_id"] {
        Value::Array(a) => a.iter().filter_map(Value::as_u64).map(|x| x as u32).collect(),
        Value::Number(n) => vec![n.as_u64().unwrap_or(0) as u32],
        _ => vec![tok.im_end, tok.endoftext],
    }
}

/// The real vocabulary of the tokenizer read from `path`: one past the largest id it defines
/// ([`tokenizer::Tokenizer::id_limit`]). Logit columns at or above it are padding of the engine's
/// [`api::DEFAULT_REAL_VOCAB`]-wide lm_head. It is the API's limit for prompt ids ([`api::AppState::real_vocab`], through
/// [`app_state_with_files`]); the engine and the worker take [`sampled_vocab`], which is never above it. A limit of zero or
/// wider than the logits fails startup: the padding exclusion is never silently off or clamped.
pub fn real_vocab(tok: &tokenizer::Tokenizer, path: &Path) -> anyhow::Result<usize> {
    let limit = tok.id_limit() as usize;
    anyhow::ensure!(
        limit > 0 && limit <= api::DEFAULT_REAL_VOCAB,
        "{}: the tokenizer's id limit is {limit}, outside 1..={} (the engine's logits width)",
        path.display(),
        api::DEFAULT_REAL_VOCAB
    );
    Ok(limit)
}

/// One past the last id that the model may sample: the tokenizer's id limit ([`real_vocab`]) without the reserved tokens
/// at its end. Qwen4's tokenizer names 248,077 to 248,319 `<|reserved_token_N|>`. They are ids like any other, so a
/// prompt may hold them, but they mean nothing in an answer, and at a high temperature the model did sample them. The
/// engine and the worker take this limit; the API's check of prompt ids takes [`real_vocab`].
pub fn sampled_vocab(tok: &tokenizer::Tokenizer) -> usize {
    let reserved = |id: u32| tok.hf().id_to_token(id).is_some_and(|t| t == format!("<|reserved_token_{id}|>"));
    let mut limit = tok.id_limit();
    while limit > 0 && reserved(limit - 1) {
        limit -= 1;
    }
    limit as usize
}

/// [`app_state_with_vision`] with the tokenizer and chat template taken from `files`.
pub fn app_state_with_files(
    ckpt: &Path,
    files: ModelFiles,
    engine: Arc<dyn engine::Engine>,
    model_name: &str,
    max_model_len: usize,
    vision: vision::VisionConfig,
) -> anyhow::Result<Arc<api::AppState>> {
    // A checkpoint directory without a readable config.json keeps Qwen3.8's path, as before.
    let chat_format = api::ChatFormat::from_model_type(
        std::fs::read(ckpt.join("config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .as_ref()
            .and_then(|c| c["model_type"].as_str()),
    );
    let tokenizer_path = files.tokenizer_path(ckpt);
    let mut tok = tokenizer::Tokenizer::from_file(&tokenizer_path)?;
    // Qwen4 encodes prompts as segments, the non-special ones with no added tokens; Qwen3.8
    // encodes the request's own text the same way (segment.rs).
    tok.load_data_mode(&tokenizer_path)?;
    let rv = real_vocab(&tok, &tokenizer_path)?;
    let tok = Arc::new(tok);
    #[cfg(dgx_muse)]
    anyhow::ensure!(files.chat_template.is_none(), "--chat-template is not used by Muse Glimmer, whose prompt is built in code: start without it");
    // Muse's prompt is built in code (encoder_muse.rs): its chat template is not read.
    #[cfg(dgx_muse)]
    let template_src = String::new();
    #[cfg(not(dgx_muse))]
    let template_path = files.chat_template_path(ckpt);
    #[cfg(not(dgx_muse))]
    let template_src = std::fs::read_to_string(&template_path).map_err(|e| anyhow::anyhow!("{}: {e}", template_path.display()))?;
    let vision_template = if vision.enabled {
        vision.validate()?;
        // Muse's pictures are placed in code, like its whole prompt.
        #[cfg(dgx_muse)]
        let placed = vision::VisionTemplate::unused()?;
        #[cfg(not(dgx_muse))]
        let placed = vision::VisionTemplate::from_source(&template_src)?;
        Some(placed)
    } else {
        None
    };
    let template = template::ChatTemplate::from_source(template_src)?;
    let generation: Value = serde_json::from_slice(&std::fs::read(ckpt.join("generation_config.json"))?)?;
    let eos = stop_ids(&generation, &tok);
    #[cfg_attr(dgx_muse, allow(unused_mut))]
    let mut defaults = Map::new();
    // Muse always reasons, so it takes no default for `enable_thinking`.
    #[cfg(not(dgx_muse))]
    defaults.insert("enable_thinking".into(), json!(false));
    let decode_pool = pixels::DecodePool::default().for_output_limit(vision.max_image_pixels);
    let cfg = api::ServerConfig {
        model_name: model_name.to_string(),
        max_model_len,
        default_template_kwargs: defaults,
        default_temperature: generation["temperature"].as_f64().unwrap_or(1.0) as f32,
        default_top_p: generation["top_p"].as_f64().unwrap_or(1.0) as f32,
        default_top_k: generation["top_k"].as_i64().unwrap_or(-1) as i32,
        eos_token_ids: eos,
        max_body_bytes: api::max_body_bytes_from_env(),
        vision,
        chat_format,
        qwen4_default_effort: files.qwen4_default_effort,
    };
    Ok(Arc::new(api::AppState {
        #[cfg(not(dgx_muse))]
        qwen3: parser::Qwen3Grammar::new(&tok)?,
        #[cfg(dgx_muse)]
        qwen3: parser_muse::MuseGrammar::new(&tok)?,
        grammars: grammar::GrammarCompiler::new(&tok)?,
        cfg,
        engine,
        tok,
        template,
        vision: vision_template,
        prompt_tokens_total: AtomicU64::new(0),
        generation_tokens_total: AtomicU64::new(0),
        cache_queries_total: AtomicU64::new(0),
        cache_hits_total: AtomicU64::new(0),
        requests_total: AtomicU64::new(0),
        real_vocab: rv,
        prep_delay_ms: AtomicU64::new(0),
        large_prep: Arc::new(tokio::sync::Semaphore::new(1)),
        large_places: Arc::new(tokio::sync::Semaphore::new(api::LARGE_PLACES)),
        decode_pool,
        picture_memory: pictures::HostBudget::new(intake::PICTURE_MEMORY_BYTES),
        picture_wait: intake::PICTURE_WAIT,
    }))
}

/// A mock engine configured for this tokenizer: no lane limit, so no request
/// waits, and the default wait-queue limits.
pub fn mock_engine(tok: &tokenizer::Tokenizer, mode: mock::MockMode, per_token_delay: std::time::Duration) -> anyhow::Result<Arc<mock::MockEngine>> {
    mock_engine_queued(tok, mode, per_token_delay, None, engine::QueueLimits::default())
}

/// [`mock_engine`] with at most `lanes` requests generating at once and the
/// wait-queue limits `queue` (tests of 429 and 503).
#[cfg(not(dgx_muse))]
pub fn mock_engine_queued(
    tok: &tokenizer::Tokenizer,
    mode: mock::MockMode,
    per_token_delay: std::time::Duration,
    lanes: Option<usize>,
    queue: engine::QueueLimits,
) -> anyhow::Result<Arc<mock::MockEngine>> {
    let im_start = tok.token_to_id("<|im_start|>").ok_or_else(|| anyhow::anyhow!("no <|im_start|>"))?;
    Ok(mock::MockEngine::new(mock::MockConfig { mode, per_token_delay, im_start, im_end: tok.im_end, user_header: tok.encode("user\n"), lanes, queue }))
}
#[cfg(dgx_muse)]
pub use muse_server::mock_engine_queued;
