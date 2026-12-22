//! OpenAI-compatible server on the GPU engine.
//!
//! usage: dgx-serve-cuda --settings-json   (prints the settings table as JSON and exits; no other argument)
//!        dgx-serve-cuda [--config FILE] [--print-config] [--host 127.0.0.1] [--port 8011] [--checkpoint DIR]
//!                       [--model qwen3.8-flash-next] [--packed FILE.dgxw]
//!                       [--max-model-len 262144] [--lanes 8] [--snapshots 16]
//!                       [--kv-tokens 600000] [--pass-rows 16384]
//!                       [--prefill-rows-per-round 8192] [--fixed-depth D | --no-spec]
//!                       [--no-pack-admission] [--admit-window-ms 2]
//!                       [--conf-stop P] [--batch-depth D] [--batch-conf-stop P]
//!                       [--cum-stop P] [--api-key KEY | --api-key-file PATH]
//!                       [--kv-bf16] [--vision] [--vision-max-image-pixels 4194304]
//!                       [--vision-max-media-tokens 16384] [--SETTING VALUE ...]
//!
//! Settings ([`dgx_serving::config`], reference SETTINGS.md): every setting has one name `n`, which is
//! the config file key, the environment variable `DGX_` + upper(n) and the flag `--n`
//! (`_` as `-`); a boolean setting also takes `--no-n`. Precedence: command line, then
//! environment, then the config file (`--config FILE`, else `DGX_CONFIG`), then the
//! built-in default. A setting given twice on the command line, a key given twice in the
//! file, and a key the table does not have are errors. `--print-config` prints every
//! setting's value and where it came from, and exits. SETTINGS.md (repository root)
//! lists them all. The server prints one line `dgx-serve-cuda: config: N settings, M
//! non-default: ...` at startup.
//!
//! `--vision` (off by default) turns on image input in the server
//! ([`dgx_server::vision`]): `data:` URI images are parsed, capped and counted,
//! and a generation request with one gets 501 until the vision tower is built;
//! the engine is unchanged.
//!
//! `--max-model-len` (alias `--max-ctx`) is both the server's max_model_len and
//! the engine's context per lane. `--kv-tokens` sizes the KV page pool shared by
//! the lanes (13 KB a token plus 2.1 KB for the MTP layer: 600K tokens are 8.5 GiB); a prompt that does not fit
//! next to the running ones waits, evicting prefix-cache pages first.
//! Packed admission (on by default; `--no-pack-admission`
//! turns it off; `--pack-admission` is still accepted) prefills prompts that arrive together in one packed pass
//! (speculative rounds only), waiting `--admit-window-ms` after an idle wake for
//! the rest of a burst. `--conf-stop` sets the draft confidence stop (default
//! 0.7); while two or more lanes run, `--batch-conf-stop` overrides it and
//! `--batch-depth` sets the draft depth. `--cum-stop` (default 0: off)
//! also stops a lane's drafting once the product of its drafts' probabilities
//! falls below P, at every lane count. Loads the whole model (about 80 GB).
//! `--api-key` / `--api-key-file` (the file's contents, trimmed; the file wins)
//! require that key on every route but `/health` ([`dgx_server::auth`]).
//!
//! BF16-dense option: a `--packed` file built with
//! `weights cold --dense-bf16` holds the dense GEMV weights as FP8x2 (their
//! BF16 values), and the engine picks the `_x2` kernels from the file alone.
//! `--kv-bf16` keeps the target layers' KV cache in BF16 instead of FP8, as
//! the BF16 reference model does. It doubles the KV pool's bytes per token
//! (about 25 KB instead of 13 KB plus the MTP layer's 2.1 KB), so lower
//! `--kv-tokens` to keep the pool's size.
//!
//! Copy drafts (speculative rounds only; environment): a lane whose
//! last K tokens recur earlier in its prompt or output verifies the tokens that
//! followed (up to the width, 15; up to 31 while it runs alone and its previous
//! copy landed whole) instead of MTP drafts, never past the request's
//! max_tokens; sampling stays exact. `DGX_COPY=0` turns them off (the MTP-only
//! round graph); `DGX_COPY_MATCH=K` sets the match length (default 12);
//! `DGX_COPY_WIDTH=W` a fixed width or `W0,WMAX` the first and the widest
//! (default 15,31; at most 31, the engine's rows per sequence - 1);
//! `DGX_COPY_BUCKETS_LOG2` the index size (default 19: 17 MiB per lane at
//! 262,144 tokens). Copy drafts take up to 64 lanes. In a container, list them in
//! tools/serve-engine.sh's PASS_ENV.
//!
//! Waiting queue (environment): `DGX_MAX_WAITING=N` (default 256) bounds
//! the requests submitted and not yet admitted to a lane; over it, every
//! generation route answers 429 with `Retry-After`. `DGX_QUEUE_TIMEOUT_S=S`
//! (default 0: none) ends a request that has waited S seconds for a lane: a
//! non-streaming request gets 503 with `Retry-After`; a streaming one has
//! already received its 200 headers, so its stream ends with the route's error
//! event (chat and completions: an `error` object with code 503; messages: an
//! `error` event of type `overloaded_error`; responses: `response.failed`).

use std::path::PathBuf;

use dgx_engine::Options;

// The three copies of the padded vocabulary width agree (dgx-server does not depend on dgx-engine).
const _: () = assert!(dgx_server::api::DEFAULT_REAL_VOCAB == dgx_engine::VOCAB);
const _: () = assert!(dgx_server::tokenizer::MODEL_VOCAB as usize == dgx_engine::VOCAB);
use dgx_serving::{CudaEngine, WorkerConfig, config};

#[path = "../../../engine/src/bin/common/load.rs"]
mod load;

fn main() -> anyhow::Result<()> {
    // Settings first, before any thread: the command line, the environment and the config file.
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() == 1 && args[0] == config::SETTINGS_JSON_FLAG {
        print!("{}", config::settings_json());
        return Ok(());
    }
    let cfg = config::resolve(&args, &|k: &str| std::env::var(k).ok(), &|p: &std::path::Path| std::fs::read_to_string(p))?;
    if cfg.print {
        print!("{}", cfg.table());
        return Ok(());
    }
    config::check_qwen4_dense_precision(cfg.str("qwen4_dense_precision"), dgx_shapes::IS_QWEN4).map_err(|e| anyhow::anyhow!(e))?;
    // SAFETY: no other thread exists yet (no runtime, no worker, no reader), so writing the environment races
    // with nothing. The engine's readers then see the file's and the command line's values in their DGX_* variables.
    unsafe { cfg.apply_env() };
    eprintln!("dgx-serve-cuda: {}", cfg.summary_line());

    let host = cfg.str("host").to_string();
    let port: u16 = cfg.parse("port")?;
    let ckpt = match cfg.given("checkpoint") {
        Some(p) => Some(PathBuf::from(p)),
        None => dgx_model::default_checkpoint_dir(),
    };
    let model = cfg.str("model").to_string();
    let files = dgx_server::ModelFiles {
        chat_template: cfg.given("chat_template").map(PathBuf::from),
        tokenizer: cfg.given("tokenizer").map(PathBuf::from),
        qwen4_default_effort: dgx_server::api::DefaultEffort::parse(cfg.str("qwen4_default_effort"))
            .ok_or_else(|| anyhow::anyhow!("qwen4_default_effort must be off, low, high or xhigh"))?,
    };
    let packed = match cfg.given("packed") {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(std::env::var("HOME")? + "/.cache/dgxer/qwen38-flash-next.dgxw"),
    };
    // Defaults: 262,144-token context, 8 lanes, 16 snapshots, 600K KV tokens.
    let max_ctx: usize = cfg.parse("max_model_len")?;
    let lanes: usize = cfg.parse("lanes")?;
    let snapshots: usize = cfg.parse("snapshots")?;
    let kv_tokens: usize = cfg.parse("kv_tokens")?;
    let mut wc = WorkerConfig { queue: dgx_server::engine::QueueLimits::from_env()?, ..WorkerConfig::default() };
    // Packed admission is on by default; --no-pack-admission turns it off.
    wc.pack_admission = cfg.flag("pack_admission");
    wc.prefill_rows_per_round = cfg.parse("prefill_rows_per_round")?;
    wc.prefill_first = cfg.flag("prefill_first");
    wc.pass_rows = cfg.parse("pass_rows")?;
    wc.first_round_ahead = cfg.flag("first_round_ahead");
    if let Some(ms) = cfg.given("admit_window_ms") {
        wc.admit_window = std::time::Duration::from_secs_f64(ms.trim().parse::<f64>()? / 1e3);
    }
    wc.prefill_quantum_ms = cfg.parse("prefill_quantum_ms")?;
    // None: production depth (adaptive, up to 8); Some(d): fixed depth d.
    let fixed: Option<u32> = cfg.opt("fixed_depth")?;
    let spec = cfg.flag("spec");
    // Overrides of the drafting rule while two or more lanes run (experiments).
    let batch_depth: Option<u32> = cfg.opt("batch_depth")?;
    let batch_conf: Option<f32> = cfg.opt("batch_conf_stop")?;
    let conf_stop: Option<f32> = cfg.opt("conf_stop")?;
    let cum_stop: Option<f32> = cfg.opt("cum_stop")?;
    // Given (even empty) or not: an empty key is refused by load_api_key, as before.
    let api_key: Option<String> = cfg.given("api_key").map(str::to_string);
    let api_key_file: Option<PathBuf> = cfg.given("api_key_file").map(PathBuf::from);
    let kv_fp8 = !cfg.flag("kv_bf16");
    let mut vision = dgx_server::vision::VisionConfig::default();
    vision.enabled = cfg.flag("vision");
    vision.max_image_pixels = cfg.parse("vision_max_image_pixels")?;
    vision.max_media_tokens = cfg.parse("vision_max_media_tokens")?;

    let ckpt = ckpt.ok_or_else(|| anyhow::anyhow!("no checkpoint; pass --checkpoint"))?;
    // Read before the model loads, so a bad key file fails at once.
    let api_key = dgx_server::auth::load_api_key(api_key, api_key_file.as_deref())?;
    if vision.enabled {
        vision.validate()?;
    }
    let kv_pages = Some(kv_tokens.div_ceil(64).max(max_ctx.div_ceil(64) + 1));
    wc.spec = match (spec, fixed) {
        (false, _) => None,
        (true, None) => Some(dgx_serving::spec_config(&ckpt)?),
        (true, Some(d)) => Some(dgx_serving::spec_config_fixed(&ckpt, d)?),
    };
    if let Some(s) = wc.spec.as_mut() {
        s.batch.depth = batch_depth.unwrap_or(s.batch.depth);
        s.batch.conf_stop = batch_conf.or(s.batch.conf_stop);
        s.stop = conf_stop.unwrap_or(s.stop);
        s.cum_stop = cum_stop.unwrap_or(s.cum_stop);
    }
    // The round runs every lane's verify rows in one forward: DGX_ROUND_ROWS rows (default 64; 32, 40 or 48;
    // above 32, padded row tiers). Without speculation, nonspec_max_rows (default 8).
    let max_rows = if wc.spec.is_some() { dgx_spec::round::round_rows_env() } else { cfg.parse("nonspec_max_rows")? };
    if wc.spec.is_some() {
        // Log the round this server runs in one line, and refuse a copy-flags / row-cap pair whose rounds
        // can never reach the cap (such a pair would otherwise run at 32 rows without saying so).
        use dgx_spec::round::{copy_flags_env, round_config_line, row_reach, RowReach};
        let flags = copy_flags_env();
        let copy_on = dgx_engine::copy_index::CopyConfig::from_env()?.enabled;
        eprintln!("dgx-serve-cuda: {}", round_config_line(flags, max_rows, copy_on));
        match row_reach(flags, max_rows, copy_on) {
            RowReach::Full => {}
            RowReach::MinTierHidesCap => anyhow::bail!(
                "DGX_COPY_FIRST={flags} with DGX_ROUND_ROWS={max_rows}: S2_MIN_TIER (8) with S2_COPY_ROWS (4) trims \
                 every round above 32 rows back to 32, so the {max_rows}-row cap is never used. Drop bit 8 (for \
                 example 119/40) or use 48 or 64 rows."
            ),
            RowReach::CopyOffHidesCap => eprintln!(
                "dgx-serve-cuda: WARNING: copy drafts are off (DGX_COPY=0) and DGX_COPY_FIRST={flags} keeps rows above \
                 32 for copies (S2_COPY_ROWS, 4), so no round uses the {max_rows}-row cap; DGX_ROUND_ROWS=32 runs the \
                 same rounds."
            ),
        }
    }
    // Two limits from the tokenizer.json the server loads. The real vocabulary (dgx_server::real_vocab): the API refuses
    // prompt ids at or above it; the server state reads it again and must agree (checked below). Zero or wider than the
    // logits fails startup. The sampled vocabulary (dgx_server::sampled_vocab): the real one without the reserved ids at
    // its end. The engine stores -inf in logit columns at or above it, and the host sampler (--no-spec) never chooses or
    // reports an id at or above it.
    let (rv, sampled) = {
        let p = files.tokenizer_path(&ckpt);
        let tok = dgx_server::tokenizer::Tokenizer::from_file(&p)?;
        (dgx_server::real_vocab(&tok, &p)?, dgx_server::sampled_vocab(&tok))
    };
    anyhow::ensure!(sampled > 0, "the tokenizer defines reserved ids only");
    wc.real_vocab = sampled;
    eprintln!("dgx-serve-cuda: real vocab {rv} of {} padded", dgx_engine::VOCAB);
    if sampled < rv {
        eprintln!("dgx-serve-cuda: sampled vocab {sampled}: the {} reserved ids above it are never sampled", rv - sampled);
    }
    let opts = Options { max_ctx, lanes, snapshots, kv_pages, max_rows, seq_rows: dgx_serving::seq_rows(wc.spec.as_ref()), kv_fp8, real_vocab: sampled, ..Options::default() };
    // The usable context: the server's max_model_len, from the same function as the worker's checks.
    let seq_rows = opts.seq_rows;
    // The pages a lane holds past its length must cover its rounds in flight (one line on failure).
    dgx_serving::page_reserve_covers(seq_rows, dgx_sched::sched::round_tokens())?;
    let (usable, margin) = (dgx_serving::usable_context(max_ctx, seq_rows), dgx_serving::context_margin(seq_rows));
    let dir = ckpt.clone();
    // The most tokens one PLE round carries: a prefill pass (admit: at most min(pass_rows, max_ctx), or one
    // prompt cut at pass_rows) or a decode round (max_rows). The PLE reserve is sized from it, so no prompt can
    // exhaust it.
    let round_bound = wc.pass_rows.min(max_ctx).max(max_rows);
    let precision = cfg.str("qwen4_dense_precision").to_string();
    let engine = CudaEngine::start(
        move || {
            let e = load::engine_from_dgxw_with_round_bound(&dir, &packed, opts, round_bound)?;
            // The pack's dense format must be the setting's (Qwen4); the manifest is known only once the pack is read.
            config::check_dense_pack(&precision, dgx_shapes::IS_QWEN4, e.weights.manifest.dense_bf16()).map_err(dgx_engine::Error::Other)?;
            Ok(e)
        },
        wc,
    )?;
    if wc.prefill_first {
        eprintln!("dgx-serve-cuda: prefill first (a prompt's passes run to their end while lanes decode)");
    } else {
        eprintln!("dgx-serve-cuda: prefill interleaved, {} row-layers per round", wc.prefill_rows_per_round);
    }
    // Only when on: at defaults the startup lines are unchanged.
    if wc.prefill_quantum_ms > 0.0 {
        eprintln!(
            "dgx-serve-cuda: prefill quantum {} ms per decode round ({})",
            wc.prefill_quantum_ms,
            if wc.prefill_first { "inactive: prefill first" } else { "QSA layers cut between selection groups of 4096 rows" }
        );
    }
    eprintln!("dgx-serve-cuda: first round ahead {}", if wc.first_round_ahead { "on (a started lane's first round queues before the next pass)" } else { "off" });
    eprintln!("dgx-serve-cuda: kv reservation: prompt + min(max_tokens, {}) + a round per request", dgx_sched::sched::reserve_max_new());
    // Its own line, because scripts may match the kv reservation line above as it is.
    eprintln!(
        "dgx-serve-cuda: kv renewal: a lane that has used its reservation renews it by min(tokens to max_tokens, {}) when the pool covers that above every reservation; a request waiting for pages lets later requests that fit go first for {} s",
        dgx_sched::sched::reserve_max_new(),
        dgx_serving::KV_BACKFILL_WINDOW_S
    );
    eprintln!("dgx-serve-cuda: usable context {usable} tokens (max_ctx {max_ctx} less a margin of {margin} for rounds in flight, seq_rows {seq_rows})");
    let desc = dgx_server::engine::Engine::describe(&*engine);
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        let state = dgx_server::app_state_with_files(&ckpt, files, engine, &model, usable, vision)?;
        anyhow::ensure!(state.real_vocab == rv, "the server state's real vocab {} is not the engine's {rv}", state.real_vocab);
        // Qwen4 only (REASONING-DEFAULT-SPEC): the effective default effort, once, so block arm checks can require it.
        if state.cfg.chat_format == dgx_server::api::ChatFormat::Qwen4 {
            eprintln!("dgx-serve-cuda: qwen4 default effort {}", state.cfg.qwen4_default_effort.as_str());
            // The accepted reasoning_effort names and their mapping (v1.1 effort table); any other name is HTTP 400.
            eprintln!("dgx-serve-cuda: qwen4 effort names {}", dgx_server::api::qwen4_effort_accepted());
        }
        let auth = if api_key.is_some() { "API key required" } else { "no API key" };
        let app = dgx_server::auth::protect(dgx_server::api::router(state), api_key);
        let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await?;
        eprintln!("dgx-serve-cuda: http://{host}:{port} model {model} engine {desc} ({auth})");
        axum::serve(listener, app).await?;
        anyhow::Ok(())
    })
}
