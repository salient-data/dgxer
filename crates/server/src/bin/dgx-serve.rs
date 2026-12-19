//! OpenAI-compatible server.
//!
//! usage: dgx-serve [--host 127.0.0.1] [--port 8011] [--checkpoint DIR]
//!                  [--model qwen3.8-flash-next] [--max-model-len 262144]
//!                  [--engine mock|cuda] [--packed FILE.dgxw]
//!                  [--mock echo|echo-eos] [--mock-delay-ms 5]
//!                  [--api-key KEY | --api-key-file PATH]
//!                  [--vision] [--vision-max-image-pixels 4194304]
//!                  [--vision-max-media-tokens 16384]
//!
//! `--vision` turns on image input ([`dgx_server::vision`]; off by default):
//! images sent as `data:` URIs are parsed, capped and counted, and a
//! generation request with one is answered 501 until the vision tower is
//! built. The two caps (per image, per request) default to 4 MP and 16,384
//! media tokens.
//!
//! With `--api-key` or `--api-key-file` (the file's contents, trimmed; it wins
//! over `--api-key`), every route but `/health` requires the key
//! ([`dgx_server::auth`]).
//!
//! `--engine cuda` (the GPU engine reading the packed weight file) is not
//! wired into the server yet: it exits 3 with a message, so launchers and
//! recipes can name it today.

use std::time::Duration;

use dgx_server::mock::MockMode;

fn main() -> anyhow::Result<()> {
    let mut host = "127.0.0.1".to_string();
    let mut port = 8011u16;
    let mut ckpt = dgx_model::default_checkpoint_dir();
    let mut model = "qwen3.8-flash-next".to_string();
    let mut max_len = 262_144usize;
    let mut mock = "echo".to_string();
    let mut delay_ms = 5u64;
    let mut engine_kind = "mock".to_string();
    let mut packed: Option<std::path::PathBuf> = None;
    let mut api_key: Option<String> = None;
    let mut api_key_file: Option<std::path::PathBuf> = None;
    let mut vision = dgx_server::vision::VisionConfig::default();
    let mut files = dgx_server::ModelFiles::default();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut v = || args.next().ok_or_else(|| anyhow::anyhow!("{a} needs a value"));
        match a.as_str() {
            "--vision" | "--vision-max-image-pixels" | "--vision-max-media-tokens" => {
                vision.parse_flag(&a, v)?;
            }
            "--host" => host = v()?,
            "--port" => port = v()?.parse()?,
            "--checkpoint" => ckpt = Some(v()?.into()),
            "--chat-template" => files.chat_template = Some(v()?.into()),
            "--tokenizer" => files.tokenizer = Some(v()?.into()),
            "--qwen4-default-effort" => {
                let s = v()?;
                files.qwen4_default_effort = dgx_server::api::DefaultEffort::parse(&s)
                    .ok_or_else(|| anyhow::anyhow!("--qwen4-default-effort must be off, low, high or xhigh, got {s:?}"))?;
            }
            "--model" => model = v()?,
            "--max-model-len" => max_len = v()?.parse()?,
            "--mock" => mock = v()?,
            "--mock-delay-ms" => delay_ms = v()?.parse()?,
            "--engine" => engine_kind = v()?,
            "--packed" => packed = Some(v()?.into()),
            "--api-key" => api_key = Some(v()?),
            "--api-key-file" => api_key_file = Some(v()?.into()),
            _ => anyhow::bail!("unknown argument {a}"),
        }
    }
    let ckpt = ckpt.ok_or_else(|| anyhow::anyhow!("no checkpoint; pass --checkpoint"))?;
    let api_key = dgx_server::auth::load_api_key(api_key, api_key_file.as_deref())?;
    match engine_kind.as_str() {
        "mock" => {}
        "cuda" => {
            eprintln!(
                "dgx-serve: --engine cuda (packed weights {}) is not wired into the server yet; only --engine mock runs",
                packed.as_ref().map_or("<none>".into(), |p| p.display().to_string())
            );
            std::process::exit(3);
        }
        e => anyhow::bail!("unknown engine {e}"),
    }
    let tok = dgx_server::tokenizer::Tokenizer::from_file(&files.tokenizer_path(&ckpt))?;
    let mode = match mock.as_str() {
        "echo" => MockMode::Echo { eos_after_echo: false },
        "echo-eos" => MockMode::Echo { eos_after_echo: true },
        m => anyhow::bail!("unknown mock mode {m}"),
    };
    let engine = dgx_server::mock_engine(&tok, mode, Duration::from_millis(delay_ms))?;
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        let state = dgx_server::app_state_with_files(&ckpt, files, engine, &model, max_len, vision)?;
        let auth = if api_key.is_some() { "API key required" } else { "no API key" };
        let app = dgx_server::auth::protect(dgx_server::api::router(state), api_key);
        let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await?;
        eprintln!("dgx-serve: http://{host}:{port} model {model} engine mock-{mock} ({auth})");
        axum::serve(listener, app).await?;
        anyhow::Ok(())
    })
}
