//! The engine's host side that needs no GPU: the OpenAI-compatible HTTP API
//! and the Anthropic Messages API beside it, tokenizer, chat template, qwen3
//! reasoning and tool-call parsing, grammar masks, behind an
//! [`engine::Engine`] trait that [`mock::MockEngine`] implements for tests.

pub mod anthropic;
pub mod api;
pub mod auth;
pub mod engine;
pub mod grammar;
pub mod mock;
pub mod parser;
pub mod pyjson;
pub mod responses;
pub mod stop;
pub mod template;
pub mod tokenizer;
mod vocab_env;
pub mod vision;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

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
    let tok = Arc::new(tokenizer::Tokenizer::from_file(&ckpt.join("tokenizer.json"))?);
    let template_path = ckpt.join("chat_template.jinja");
    let template_src = std::fs::read_to_string(&template_path).map_err(|e| anyhow::anyhow!("{}: {e}", template_path.display()))?;
    let vision_template = if vision.enabled {
        vision.validate()?;
        Some(vision::VisionTemplate::from_source(&template_src)?)
    } else {
        None
    };
    let template = template::ChatTemplate::from_source(template_src)?;
    let generation: Value = serde_json::from_slice(&std::fs::read(ckpt.join("generation_config.json"))?)?;
    let eos: Vec<u32> = match &generation["eos_token_id"] {
        Value::Array(a) => a.iter().filter_map(Value::as_u64).map(|x| x as u32).collect(),
        Value::Number(n) => vec![n.as_u64().unwrap_or(0) as u32],
        _ => vec![tok.im_end, tok.endoftext],
    };
    let mut defaults = Map::new();
    defaults.insert("enable_thinking".into(), json!(false));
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
    };
    Ok(Arc::new(api::AppState {
        qwen3: parser::Qwen3Grammar::new(&tok)?,
        grammars: grammar::GrammarCompiler::new(&tok)?,
        cfg,
        engine,
        tok,
        template,
        vision: vision_template,
        prompt_tokens_total: AtomicU64::new(0),
        generation_tokens_total: AtomicU64::new(0),
        requests_total: AtomicU64::new(0),
    }))
}

/// A mock engine configured for this tokenizer: no lane limit, so no request
/// waits, and the default wait-queue limits.
pub fn mock_engine(tok: &tokenizer::Tokenizer, mode: mock::MockMode, per_token_delay: std::time::Duration) -> anyhow::Result<Arc<mock::MockEngine>> {
    mock_engine_queued(tok, mode, per_token_delay, None, engine::QueueLimits::default())
}

/// [`mock_engine`] with at most `lanes` requests generating at once and the
/// wait-queue limits `queue` (tests of 429 and 503).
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
