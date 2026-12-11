//! Engine construction shared by the engine's binaries.

use std::time::Instant;

use anyhow::{Context as _, Result};
use dgx_engine::{Engine, Options, PleRows};
use dgx_gpu::{Context, Module, Stream};
use dgx_kernels::FATBIN;
use dgx_model::{CheckpointIndex, ModelConfig, default_checkpoint_dir};

/// Loads the engine from a packed weight file, with the default checkpoint directory.
#[allow(dead_code)]
pub fn engine_from_dgxw(path: &std::path::Path, opts: Options) -> Result<Engine> {
    let dir = default_checkpoint_dir().context("checkpoint")?;
    engine_from_dgxw_in(&dir, path, opts)
}

/// Loads the engine from a packed weight file; `dir` is the checkpoint snapshot
/// directory (its name is the revision the packed file must match).
pub fn engine_from_dgxw_in(dir: &std::path::Path, path: &std::path::Path, opts: Options) -> Result<Engine> {
    let dir = dir.to_path_buf();
    let rev = dir.file_name().unwrap().to_string_lossy().into_owned();
    let index = CheckpointIndex::open(&dir)?;
    let cfg = ModelConfig::from_file(&dir.join("config.json"))?;
    // Refuse a checkpoint whose config or tensors differ from the compiled shapes, before reading weights
    index.check_engine_shapes(&cfg.text_config).context("checkpoint shapes")?;
    let ctx = Context::new(0)?;
    let module = Module::load(&ctx, FATBIN)?;
    let stream = Stream::new(&ctx)?;
    let t0 = Instant::now();
    let (weights, _) = dgx_loader::dgxw::read(&ctx, &stream, path, &rev, false)?;
    eprintln!("weights loaded in {:.1} s", t0.elapsed().as_secs_f64());
    let tc = &cfg.text_config;
    // Diagnosis only: DGX_PLE_CHECKPOINT=DIR reads the PLE table from another snapshot.
    let ple_index = match std::env::var_os("DGX_PLE_CHECKPOINT") {
        Some(d) => CheckpointIndex::open(std::path::Path::new(&d))?,
        None => CheckpointIndex::open(&dir)?,
    };
    let hasher = dgx_ple::NgramHasher::from_checkpoint(&ple_index, tc.eos_token_id)?;
    let table = dgx_ple::PleTable::open(&ple_index)?;
    let ple = PleRows::new(&ctx, hasher, table, opts.max_ctx.max(opts.max_rows))?;
    let ple_scale = ple.kv_scale();
    let mut eng = Engine::new(ctx, module, weights, tc, ple, ple_scale, opts)?;
    let mut scales = (0..tc.layer_types.len()).map(|l| dgx_moe::input_scales(&index, l)).collect::<dgx_moe::Result<Vec<_>>>()?;
    // Diagnosis only: DGX_MOE_INPUT_SCALE_MULT=k multiplies the prefill MoE's
    // static activation scales, so W4A4 clips only above k times the calibrated amax.
    if let Some(k) = std::env::var("DGX_MOE_INPUT_SCALE_MULT").ok().and_then(|v| v.parse::<f32>().ok()) {
        eprintln!("DGX_MOE_INPUT_SCALE_MULT={k}: prefill MoE input scales x{k}");
        scales.iter_mut().for_each(|s| *s = (s.0 * k, s.1 * k));
    }
    if let Some(k) = std::env::var("DGX_MOE_DN_SCALE_MULT").ok().and_then(|v| v.parse::<f32>().ok()) {
        eprintln!("DGX_MOE_DN_SCALE_MULT={k}: prefill MoE down-projection input scales x{k}");
        scales.iter_mut().for_each(|s| s.1 *= k);
    }
    eng.set_moe_input_scales(scales);
    Ok(eng)
}

