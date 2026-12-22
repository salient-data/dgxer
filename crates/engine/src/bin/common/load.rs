//! Engine construction shared by the engine's binaries.

use std::time::Instant;

use anyhow::{Context as _, Result};
use dgx_engine::{Engine, Options, PleRows};
use dgx_gpu::{Context, Module, Stream};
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
    // Tools: a round may carry a whole context; the PLE overflow reserve is capped (PleRows::new).
    let tokens = opts.max_ctx.max(opts.max_rows);
    engine_from_dgxw_bounded(dir, path, opts, (tokens, false))
}

/// As [`engine_from_dgxw_in`] for a caller that proves no PLE round carries more than `max_round_tokens` tokens (the
/// server: its passes are at most `pass_rows`, its decode rounds at most `max_rows`). The PLE round table and the
/// overflow reserve are sized from that bound, which makes the reader's progress guarantee a proof
/// ([`PleRows::with_round_bound`]).
#[allow(dead_code)]
pub fn engine_from_dgxw_with_round_bound(dir: &std::path::Path, path: &std::path::Path, opts: Options, max_round_tokens: usize) -> Result<Engine> {
    engine_from_dgxw_bounded(dir, path, opts, (max_round_tokens, true))
}

fn engine_from_dgxw_bounded(dir: &std::path::Path, path: &std::path::Path, opts: Options, round: (usize, bool)) -> Result<Engine> {
    let dir = dir.to_path_buf();
    let rev = dir.file_name().unwrap().to_string_lossy().into_owned();
    let index = CheckpointIndex::open(&dir)?;
    let cfg = ModelConfig::from_file(&dir.join("config.json"))?;
    // Refuse a checkpoint whose config or tensors differ from the compiled shapes, before reading weights
    index.check_engine_shapes(&cfg.text_config).context("checkpoint shapes")?;
    // The prefill MoE's activation scales, read before any CUDA call so a naming or convention problem fails fast.
    let mut scales =
        (0..cfg.text_config.layer_types.len()).map(|l| dgx_moe::input_scales(&index, l)).collect::<dgx_moe::Result<Vec<_>>>()?;
    // Option B: compressed-tensors checkpoints get one down scale per expert; ModelOpt gets None.
    let mut dn_e = (0..cfg.text_config.layer_types.len())
        .map(|l| dgx_moe::input_scales_dn_e(&index, l))
        .collect::<dgx_moe::Result<Vec<_>>>()?;
    // DGX_MOE_W4A16, checked here so an invalid value fails before any CUDA call (Prefill::new checks it again).
    let w4a16_line = dgx_moe::prefill::w4a16_line()?;
    // The kernels for the shortest context that holds this engine's (Qwen4 builds carry two modules).
    let kernels = dgx_kernels::module_for(opts.max_ctx)
        .with_context(|| format!("max_ctx {} is above this build's {} tokens", opts.max_ctx, dgx_kernels::CEILING.max_ctx))?;
    eprintln!("kernels: {}", kernels.describe());
    let ctx = Context::new(0)?;
    let module = Module::load(&ctx, kernels.image())?;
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
    let ple = if round.1 { PleRows::with_round_bound(&ctx, hasher, table, round.0)? } else { PleRows::new(&ctx, hasher, table, round.0)? };
    let ple_scale = ple.kv_scale();
    let mut eng = Engine::new(ctx, module, weights, tc, ple, ple_scale, opts)?;
    // Diagnosis only: DGX_MOE_INPUT_SCALE_MULT=k multiplies the prefill MoE's
    // static activation scales, so W4A4 clips only above k times the calibrated amax.
    if let Some(k) = std::env::var("DGX_MOE_INPUT_SCALE_MULT").ok().and_then(|v| v.parse::<f32>().ok()) {
        eprintln!("DGX_MOE_INPUT_SCALE_MULT={k}: prefill MoE input scales x{k}");
        scales.iter_mut().for_each(|s| *s = (s.0 * k, s.1 * k));
        dn_e.iter_mut().flatten().flatten().for_each(|x| *x *= k);
    }
    if let Some(k) = std::env::var("DGX_MOE_DN_SCALE_MULT").ok().and_then(|v| v.parse::<f32>().ok()) {
        eprintln!("DGX_MOE_DN_SCALE_MULT={k}: prefill MoE down-projection input scales x{k}");
        scales.iter_mut().for_each(|s| s.1 *= k);
        dn_e.iter_mut().flatten().flatten().for_each(|x| *x *= k);
    }
    let n_e = dn_e.iter().filter(|d| d.is_some()).count();
    if n_e > 0 {
        eprintln!("prefill MoE: per-expert down scales (option B) on {n_e} of {} layers", dn_e.len());
    }
    // Qwen4 builds only (Qwen3.8's log is unchanged): the routed-expert prefill arithmetic this process runs.
    if let Some(line) = w4a16_line {
        eprintln!("{line}");
    }
    eng.set_moe_input_scales(scales);
    eng.set_moe_dn_scales_e(dn_e)?;
    Ok(eng)
}

