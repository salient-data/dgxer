//! dgx-serve-cuda's settings: one table ([`SETTINGS`]) in which every setting has one snake_case name
//! `n` and three spellings: the config file key `n`, the environment variable `DGX_` + upper(n) ([`env_name`]),
//! and the flag `--n` with `_` written `-` ([`flag_name`]). A boolean setting also takes `--no-n`. The flags and
//! variables that existed before the table keep working: the old variables already follow the rule, and the old
//! flags that do not are aliases ([`Setting::aliases`]: `--max-ctx`, `--prefill-interleave`).
//!
//! Precedence: command line, then environment, then the config file (`--config PATH`, else `DGX_CONFIG`), then
//! the built-in default. A setting given twice on the command line (by any of its flags), a key given twice in the
//! file, and a file key the table does not have are errors, so a typo cannot pass silently.
//!
//! [`resolve`] is pure: arguments, an environment lookup and a file reader in, a [`Resolved`] table out, so the
//! tests call it directly. dgx-serve-cuda then calls [`Resolved::apply_env`] before it starts any thread. A setting
//! the engine reads from its `DGX_*` variable ([`Lands::Env`]) gets the config file's or the command line's value
//! written there, so the engine's readers stay as they are. A value that came from the environment is never
//! rewritten, and a default is never written: with no config file and no new flags the environment is untouched.
//!
//! Environment values of the variables that existed before the table ([`Setting::env_existed`]) reach their
//! readers unchanged and are not checked here (each reader checks them as it always has); values of the new
//! variables, and every config file and command-line value, are checked against the setting's [`Kind`].
//!
//! The file is a flat `key = value` subset of TOML ([`parse_file`]): `#` comments, strings in double quotes,
//! integers, floats, `true` / `false`; no tables, arrays or single-quoted strings. It is parsed by hand: the
//! workspace pins every dependency and has no TOML crate.
//!
//! SETTINGS.md (repository root) lists every setting with its default, meaning and source line, and the
//! constants that stay fixed at build time.

use std::path::{Path, PathBuf};

use anyhow::{Context, anyhow, bail};

/// The rows of a round without speculation (`--no-spec`). The default of `nonspec_max_rows`.
pub const NONSPEC_MAX_ROWS: usize = 8;

/// A setting's value type.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    /// `true` / `false` (or `1` / `0`). Written to the environment as `1` / `0`.
    Bool,
    /// A switch whose engine reader tests only whether its variable is set (any value, `0` included, is on):
    /// true writes `1`, false removes the variable.
    Presence,
    /// An integer in `min ..= max`.
    Int { min: i64, max: i64 },
    /// A finite number in `min ..= max`.
    Float { min: f64, max: f64 },
    /// Text, checked by [`Setting::check`] when the setting has one.
    Str,
    /// One of these words.
    Enum(&'static [&'static str]),
}

/// Where a setting's value is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lands {
    /// The engine reads it from its `DGX_*` variable; [`Resolved::apply_env`] writes config file and command-line
    /// values there.
    Env,
    /// dgx-serve-cuda itself uses the value ([`Resolved::str`], [`Resolved::parse`], ...).
    Binary,
}

/// An extra command-line spelling of a setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Alias {
    pub flag: &'static str,
    /// Some(v): the flag takes no value and sets `v`. None: it takes a value, as the canonical flag does.
    pub value: Option<&'static str>,
}

/// One row of [`SETTINGS`].
#[derive(Clone, Copy)]
pub struct Setting {
    /// The canonical name: the config file key.
    pub name: &'static str,
    pub kind: Kind,
    /// The built-in default, as text; empty for a setting that is unset by default (then `doc` says what unset
    /// means). Equal to the literal the code had before the setting existed.
    pub default: &'static str,
    pub lands: Lands,
    /// The `DGX_*` variable existed before this table: its environment value reaches the engine's reader unchanged
    /// and unchecked here.
    pub env_existed: bool,
    pub aliases: &'static [Alias],
    /// Shown as `<set>` in `--print-config` and the startup line.
    pub secret: bool,
    /// Extra check of a [`Kind::Str`] value from the config file, the command line or a new variable.
    pub check: Option<fn(&str) -> Result<(), String>>,
    /// Where the value is read: file:line (function).
    pub read_at: &'static str,
    pub doc: &'static str,
}

const fn row(name: &'static str, kind: Kind, default: &'static str, lands: Lands, read_at: &'static str, doc: &'static str) -> Setting {
    Setting { name, kind, default, lands, env_existed: false, aliases: &[], secret: false, check: None, read_at, doc }
}

impl Setting {
    const fn existed(self) -> Self {
        Setting { env_existed: true, ..self }
    }
    const fn with_aliases(self, aliases: &'static [Alias]) -> Self {
        Setting { aliases, ..self }
    }
    const fn redacted(self) -> Self {
        Setting { secret: true, ..self }
    }
    const fn checked(self, f: fn(&str) -> Result<(), String>) -> Self {
        Setting { check: Some(f), ..self }
    }
}

const fn int(min: i64, max: i64) -> Kind {
    Kind::Int { min, max }
}

const fn float(min: f64, max: f64) -> Kind {
    Kind::Float { min, max }
}

const BIG: i64 = i64::MAX;
const B: Lands = Lands::Binary;
const E: Lands = Lands::Env;

/// `DGX_LANE_CAP`: off, on, or lo,hi,thr (crates/spec/src/driver.rs RoundDriver::new).
fn check_lane_cap(v: &str) -> Result<(), String> {
    let p: Vec<&str> = v.split(',').collect();
    let ok = v == "off" || v == "on" || (p.len() == 3 && p[0].parse::<u32>().is_ok() && p[1].parse::<u32>().is_ok() && p[2].parse::<f32>().is_ok());
    if ok { Ok(()) } else { Err(format!("{v:?}: expected off, on or lo,hi,thr (for example 3,8,2.0)")) }
}

/// `DGX_COPY_WIDTH`: W or W0,WMAX (crates/engine/src/copy_index.rs CopyConfig::from_env; the ranges are checked
/// there at startup).
fn check_copy_width(v: &str) -> Result<(), String> {
    let p: Vec<&str> = v.split(',').collect();
    if (1..=2).contains(&p.len()) && p.iter().all(|w| w.trim().parse::<u32>().is_ok()) {
        Ok(())
    } else {
        Err(format!("{v:?}: expected W or W0,WMAX"))
    }
}

/// `DGX_MOE_W4A16`: unset, 1 or warp (crates/moe/src/prefill.rs; the reader tests only presence and "warp").
fn check_moe_w4a16(v: &str) -> Result<(), String> {
    if v == "1" || v == "warp" { Ok(()) } else { Err(format!("{v:?}: expected \"1\" (on) or \"warp\"; unset or \"\" is off")) }
}

fn check_cpu_list(v: &str) -> Result<(), String> {
    dgx_ple::reader::parse_cpu_list(v).map(|_| ()).ok_or_else(|| format!("{v:?}: expected none or CPU numbers separated by commas"))
}

fn check_cpu(v: &str) -> Result<(), String> {
    dgx_ple::reader::parse_cpu(v).map(|_| ()).ok_or_else(|| format!("{v:?}: expected none or a CPU number"))
}

/// The old flags' value range where the binary parsed a u32 / f32 with no further check (the engine checks later).
const U32: i64 = u32::MAX as i64;

/// Every setting. SETTINGS.md (the repository root) has the same rows; the tests check that each default equals
/// the literal the code had before the setting existed.
pub static SETTINGS: &[Setting] = &[
    // ── server and HTTP ──
    row("host", Kind::Str, "127.0.0.1", B, "crates/serving/src/bin/dgx-serve-cuda.rs:94 (main)", "Address the HTTP server binds."),
    row("port", int(0, 65535), "8011", B, "crates/serving/src/bin/dgx-serve-cuda.rs:95 (main)", "TCP port the HTTP server binds."),
    row("checkpoint", Kind::Str, "", B, "crates/serving/src/bin/dgx-serve-cuda.rs:96 (main); crates/model/src/lib.rs:55 (default_checkpoint_dir)", "Checkpoint directory (config.json, tokenizer). Unset: the Hugging Face cache snapshot of the built-in revision.").existed(),
    row("model", Kind::Str, "qwen3.8-flash-next", B, "crates/serving/src/bin/dgx-serve-cuda.rs:100 (main)", "Model name the API reports and accepts."),
    row("packed", Kind::Str, "", B, "crates/serving/src/bin/dgx-serve-cuda.rs:101 (main)", "Packed weight file (.dgxw). Unset: $HOME/.cache/dgxer/qwen38-flash-next.dgxw."),
    row("max_model_len", int(1, BIG), "262144", B, "crates/serving/src/bin/dgx-serve-cuda.rs:106 (main)", "The server's max_model_len and the engine's context per lane; at most 262,144 (a kernel ceiling, fixed at build).").with_aliases(&[Alias { flag: "--max-ctx", value: None }]),
    row("api_key", Kind::Str, "", B, "crates/serving/src/bin/dgx-serve-cuda.rs:128 (main)", "API key every route but /health requires. Unset: no key. Prefer api_key_file.").redacted(),
    row("api_key_file", Kind::Str, "", B, "crates/serving/src/bin/dgx-serve-cuda.rs:129 (main)", "File holding the API key (trimmed); wins over api_key."),
    row("max_body_bytes", int(1, BIG), "67108864", E, "crates/server/src/api.rs:99 (max_body_bytes_from_env)", "Request body limit for every route, in bytes (64 MiB).").existed(),
    row("retry_after_s", int(0, 86400), "5", E, "crates/server/src/api.rs:175 (retry_after_s)", "Retry-After seconds on a 429 (queue full) or 503 (queue timeout)."),
    row("sse_ping_s", int(1, 3600), "10", E, "crates/server/src/api.rs:186 (sse_ping)", "Seconds between keep-alive events on a stream (Anthropic ping events, Responses SSE comments)."),
    row("max_waiting", int(1, BIG), "256", E, "crates/server/src/engine.rs:198 (QueueLimits::from_env)", "Requests submitted and not yet admitted to a lane; over it, 429.").existed(),
    row("queue_timeout_s", float(0.0, 1e9), "0", E, "crates/server/src/engine.rs:202 (QueueLimits::from_env)", "Seconds a request may wait for a lane before it ends with 503; 0: no timeout.").existed(),
    // ── image input ──
    row("vision", Kind::Bool, "false", B, "crates/serving/src/bin/dgx-serve-cuda.rs:132 (main)", "Accept images (data: URIs) on the chat, Anthropic and Responses routes."),
    row("vision_max_image_pixels", int(1, BIG), "4194304", B, "crates/serving/src/bin/dgx-serve-cuda.rs:133 (main)", "Largest image accepted, in pixels as sent; at least vision_min_pixels."),
    row("vision_max_media_tokens", int(1, BIG), "16384", B, "crates/serving/src/bin/dgx-serve-cuda.rs:134 (main)", "Most image tokens one request may carry."),
    row("vision_min_pixels", int(1, BIG), "65536", E, "crates/server/src/vision.rs:62 (min_pixels)", "Smallest resized image in pixels (the preprocessor's min_pixels); smaller images are scaled up."),
    row("vision_max_aspect", float(1.0, 1e6), "200.0", E, "crates/server/src/vision.rs:68 (max_aspect_ratio)", "Largest accepted ratio of an image's long side to its short side."),
    // ── scheduler and admission ──
    row("lanes", int(1, 64), "8", B, "crates/serving/src/bin/dgx-serve-cuda.rs:107 (main)", "Concurrent sequences (at most MAX_LANES, 64)."),
    row("snapshots", int(0, BIG), "16", B, "crates/serving/src/bin/dgx-serve-cuda.rs:108 (main)", "Prefix-cache snapshot slots (about 59 MB each)."),
    row("kv_tokens", int(0, BIG), "600000", B, "crates/serving/src/bin/dgx-serve-cuda.rs:109 (main)", "KV page pool shared by the lanes, in tokens (at least one lane's context)."),
    row("pass_rows", int(1, BIG), "16384", B, "crates/serving/src/bin/dgx-serve-cuda.rs:115 (main)", "Most prompt rows in one layer-major prefill pass."),
    row("prefill_rows_per_round", int(0, BIG), "8192", B, "crates/serving/src/bin/dgx-serve-cuda.rs:113 (main)", "With prefill_first off: prefill row-layers per decode round."),
    row("prefill_first", Kind::Bool, "true", B, "crates/serving/src/bin/dgx-serve-cuda.rs:114 (main)", "A prompt's passes run to their end while lanes decode; false interleaves them with rounds.").with_aliases(&[Alias { flag: "--prefill-interleave", value: Some("false") }]),
    row("pack_admission", Kind::Bool, "true", B, "crates/serving/src/bin/dgx-serve-cuda.rs:112 (main)", "Prefill prompts that arrive together in one packed pass (speculative rounds only)."),
    row("admit_window_ms", float(0.0, 1e12), "2", B, "crates/serving/src/bin/dgx-serve-cuda.rs:116 (main)", "With pack_admission: milliseconds to wait after an idle wake for the rest of a burst."),
    row("reserve_max_new", int(0, BIG), "16384", E, "crates/sched/src/sched.rs:47 (reserve_max_new)", "Most new tokens admission reserves KV pages for (min(max_tokens, this)); printed in the kv reservation line."),
    row("round_tokens", int(32, 65536), "32", E, "crates/sched/src/sched.rs:34 (round_tokens)", "Page margin ahead of a lane's known length, in tokens: two queued rounds of a draft; at least 32 and 2 x (draft depth + 1)."),
    row("default_lanes", int(1, 64), "6", E, "crates/sched/src/lane.rs:26 (default_lanes)", "Lanes of LaneTable::new / Scheduler::new (library default only; the server passes lanes)."),
    row("turn_cache", Kind::Bool, "true", E, "crates/serving/src/worker.rs:288 (run)", "Cache a finished turn's state as a completion for the conversation's next request.").existed(),
    row("prompt_snap", Kind::Bool, "false", E, "crates/serving/src/worker.rs:231 (prompt_snap_from_env)", "Cache each prompt's end state and turn on keep-turns eviction.").existed(),
    row("nonspec_max_rows", int(1, 64), "8", B, "crates/serving/src/bin/dgx-serve-cuda.rs:156 (main)", "Rows of a round without speculation (spec false)."),
    // ── speculative rounds ──
    row("spec", Kind::Bool, "true", B, "crates/serving/src/bin/dgx-serve-cuda.rs:121 (main)", "Speculative multi-lane rounds (MTP and copy drafts); false (--no-spec) decodes one token per lane per step."),
    row("fixed_depth", int(0, U32), "", B, "crates/serving/src/bin/dgx-serve-cuda.rs:120 (main)", "Every lane drafts this deep, no confidence stop (test mode). Unset: adaptive depth up to 8."),
    row("conf_stop", float(-1e30, 1e30), "", B, "crates/serving/src/bin/dgx-serve-cuda.rs:125 (main)", "Draft confidence stop. Unset: 0.7 (0.0 with fixed_depth)."),
    row("batch_depth", int(0, U32), "", B, "crates/serving/src/bin/dgx-serve-cuda.rs:123 (main)", "Draft depth while two or more lanes run. Unset: the single-lane depth (8)."),
    row("batch_conf_stop", float(-1e30, 1e30), "", B, "crates/serving/src/bin/dgx-serve-cuda.rs:124 (main)", "Confidence stop while two or more lanes run. Unset: conf_stop."),
    row("cum_stop", float(-1e30, 1e30), "", B, "crates/serving/src/bin/dgx-serve-cuda.rs:126 (main)", "Cumulative draft stop (product of the drafts' probabilities). Unset: 0, off."),
    row("round_rows", Kind::Enum(&["32", "40", "48", "64"]), "64", E, "crates/spec/src/round.rs:71 (round_rows_env)", "Verify rows of a round over all lanes; above 32, padded row tiers.").existed(),
    row("copy_first", int(0, 255), "255", E, "crates/spec/src/round.rs:98 (copy_flags_env)", "RoundState::flags bits (copy-first, remainder, S2 copy rows, S2 min tier, probe, shadow, shadow greedy, probe greedy).").existed(),
    row("lane_cap", Kind::Str, "", E, "crates/spec/src/driver.rs:280 (RoundDriver::new)", "Lane-adaptive depth: off, on (3,8,2.0) or lo,hi,thr. Unset: off.").existed().checked(check_lane_cap),
    row("lane_window", int(1, 1024), "8", E, "crates/spec/src/driver.rs:224 (lane_window)", "Rounds of a lane's acceptance the lane cap averages."),
    row("round_soft_ms", float(0.0, 1e6), "", E, "crates/spec/src/driver.rs:76 (SoftCap::from_env)", "Soft row cap budget in ms. Unset or 0: the soft cap is off.").existed(),
    row("round_soft_alpha", float(0.0, 1.0), "0.3", E, "crates/spec/src/driver.rs:78 (SoftCap::from_env)", "Soft row cap: EWMA weight.").existed(),
    row("round_soft_rows", int(0, 64), "48", E, "crates/spec/src/driver.rs:78 (SoftCap::from_env)", "Soft row cap: first tier rows.").existed(),
    row("round_soft_rows2", int(0, 64), "32", E, "crates/spec/src/driver.rs:79 (SoftCap::from_env)", "Soft row cap: second tier rows (0: none).").existed(),
    row("round_soft_probe", int(0, 1_000_000_000), "32", E, "crates/spec/src/driver.rs:79 (SoftCap::from_env)", "Soft row cap: rounds at the second tier before it drops back.").existed(),
    row("soft_48_to_64", float(0.01, 100.0), "1.12", E, "crates/spec/src/driver.rs:68 (soft_48_to_64)", "Soft row cap: a 48-row body's time to a 64-row body's."),
    row("cost_alpha", float(0.0, 1.0), "0.2", E, "crates/spec/src/depth.rs:49 (CostModel::default)", "Depth cost model: EMA weight of a new observation."),
    row("cost_prior", float(0.0, 1.0), "0.7", E, "crates/spec/src/depth.rs:49 (CostModel::default)", "Depth cost model: acceptance probability assumed before any observation (not the confidence stop)."),
    row("rounds_queued", int(1, 2), "2", E, "crates/engine/src/round_forward.rs:62 (rounds_queued)", "Rounds MultiRound keeps queued; not above 2 (the page margin covers two)."),
    row("round_watchdog_s", int(1, 86400), "10", E, "crates/engine/src/round_forward.rs:48 (round_watchdog)", "Seconds SpecRound waits on a stuck round, a drain or the last PLE round before failing."),
    row("round_watchdog_long_s", int(1, 86400), "20", E, "crates/engine/src/round_forward.rs:53 (round_watchdog_long)", "Seconds MultiRound::drain waits for the rounds in flight before failing."),
    // ── copy drafts ──
    row("copy", Kind::Bool, "true", E, "crates/engine/src/copy_index.rs:104 (CopyConfig::from_env)", "Copy drafts (n-gram continuations of the lane's own text) in speculative rounds; up to copy_max_lanes lanes.").existed(),
    row("copy_match", int(1, 32), "12", E, "crates/engine/src/copy_index.rs:107 (CopyConfig::from_env)", "Copy drafts: match length K.").existed(),
    row("copy_width", Kind::Str, "15,31", E, "crates/engine/src/copy_index.rs:110 (CopyConfig::from_env)", "Copy drafts: first width, or W0,WMAX the first and the widest (at most 31).").existed().checked(check_copy_width),
    row("copy_buckets_log2", int(0, 24), "19", E, "crates/engine/src/copy_index.rs:115 (CopyConfig::from_env)", "Copy drafts: log2 of the index buckets per lane (19: 17 MiB a lane at 262,144 tokens).").existed(),
    row("copy_c_min", int(1, 31), "2", E, "crates/engine/src/copy_index.rs:118 (CopyConfig::from_env)", "Copy drafts: shortest continuation proposed; a copy with fewer accepted silences the lane."),
    row("copy_max_lanes", int(1, 64), "32", E, "crates/engine/src/copy_index.rs:50 (copy_max_lanes)", "Copy drafts: most lanes; with copy on and more lanes the server refuses to start (the original limit, 32). Above 32 is not validated and prints a startup line."),
    row("copy_shadow_min_len", int(0, 1_000_000_000), "0", E, "crates/spec/src/round.rs:859 (RoundBufs::new)", "Shadow length gate (0: off).").existed(),
    row("copy_shadow_min_emit", int(0, 1_000_000_000), "0", E, "crates/spec/src/round.rs:860 (RoundBufs::new)", "Shadow emit gate (0: off).").existed(),
    row("copy_sampled_min_len", int(0, 1_000_000_000), "0", E, "crates/spec/src/round.rs:861 (RoundBufs::new)", "Sampled length gate (0: off).").existed(),
    row("copy_probe", int(1, 31), "4", E, "crates/spec/src/round.rs:174 (CopyTuning::from_env)", "Drafts of an unproven copy that is a probe (RoundState::copy_probe; was RND_COPY_PROBE)."),
    row("copy_mtp_reserve", int(0, 31), "2", E, "crates/spec/src/round.rs:175 (CopyTuning::from_env)", "Under copy-first: drafts an MTP lane keeps ahead of copied drafts (was RND_MTP_RESERVE)."),
    row("copy_proven_num", int(0, 1000), "2", E, "crates/spec/src/round.rs:176 (CopyTuning::from_env)", "A copy is proven when it landed at least num/den of its drafts (2/3); at most copy_proven_den."),
    row("copy_proven_den", int(1, 1000), "3", E, "crates/spec/src/round.rs:177 (CopyTuning::from_env)", "Denominator of the proven fraction."),
    row("copy_silent_rounds", int(0, 1000), "2", E, "crates/spec/src/round.rs:178 (CopyTuning::from_env)", "Rounds a lane's copy lookup stays silent after a copy with fewer than copy_c_min accepted."),
    row("min_tier_rows", int(33, 64), "40", E, "crates/spec/src/round.rs:113 (min_tier_rows)", "With copy_first bit 8: rounds of 33 to this many rows trim copied drafts back to 32 (was RND_MIN_TIER_ROWS)."),
    // ── engine forward and MoE ──
    row("kv_bf16", Kind::Bool, "false", B, "crates/serving/src/bin/dgx-serve-cuda.rs:130 (main)", "Keep the target layers' KV cache in BF16 instead of FP8 (doubles its bytes per token)."),
    row("grid_stride", Kind::Bool, "true", E, "crates/engine/src/lib.rs:252 (Engine options)", "Grid-stride forward kernels.").existed(),
    row("hc_fuse", Kind::Bool, "true", E, "crates/engine/src/prefill.rs:486 (prefill)", "Fused hyper-connection kernels in prefill.").existed(),
    row("pf_topk", Kind::Enum(&["rc", "sb", "check"]), "rc", E, "crates/engine/src/prefill.rs:76 (pf_topk_choice)", "Prefill top-512 selector: rc, sb, or check (diagnostic: both, compared).").existed(),
    row("moe_w4a16", Kind::Str, "", E, "crates/moe/src/prefill.rs:239 (MoE prefill buffers)", "W4A16 MoE prefill: unset off, \"1\" on, \"warp\" the warp variant (the reader tests presence: any value is on).").existed().checked(check_moe_w4a16),
    row("moe_w4a16_tiled_min", int(0, BIG), "0", E, "crates/moe/src/prefill.rs:241 (MoE prefill buffers)", "W4A16 MoE prefill: rows from which the tiled kernel runs.").existed(),
    row("moe_residual", Kind::Presence, "false", E, "crates/moe/src/prefill.rs:236 (MoE prefill buffers)", "MoE prefill residual path (presence-tested).").existed(),
    row("moe_static_scale", Kind::Presence, "false", E, "crates/moe/src/prefill.rs:235 (MoE prefill buffers)", "MoE prefill static activation scales instead of per-row scales (presence-tested).").existed(),
    // ── PLE ──
    row("ple_rows", Kind::Str, "", E, "crates/ple/src/table.rs:196 (PleTable::open)", "PLE rows file. Unset: $HOME/.cache/dgxer/ple-<rev>-nvfp4.rows.").existed(),
    row("ple_history_copy", Kind::Presence, "false", E, "crates/spec/src/driver.rs:279 (RoundDriver::new)", "PLE predecessors copied per hashed token instead of read in place (A/B path; presence-tested).").existed(),
    row("ple_cache_bytes", int(0, BIG), "2000000000", E, "crates/ple/src/reader.rs:102 (ReaderConfig::default)", "Pinned PLE row cache, in bytes."),
    row("ple_cache_ways", int(1, 256), "16", E, "crates/ple/src/reader.rs:103 (ReaderConfig::default)", "PLE row cache ways per set."),
    row("ple_rings", int(1, 64), "2", E, "crates/ple/src/reader.rs:104 (ReaderConfig::default)", "io_uring rings of the PLE reader."),
    row("ple_queue_depth", int(1, 32768), "256", E, "crates/ple/src/reader.rs:105 (ReaderConfig::default)", "Reads in flight per ring."),
    row("ple_sqpoll", Kind::Bool, "true", E, "crates/ple/src/reader.rs:106 (ReaderConfig::default)", "Kernel-side submission polling (SQPOLL)."),
    row("ple_sqpoll_idle_ms", int(0, 4_294_967_295), "1000", E, "crates/ple/src/reader.rs:107 (ReaderConfig::default)", "SQPOLL thread idle time before it sleeps, in ms."),
    row("ple_sqpoll_cpus", Kind::Str, "17,18", E, "crates/ple/src/reader.rs:99 (ReaderConfig::default)", "CPUs of the SQPOLL threads, one per ring, or none (host-specific: GB10 X925 cores).").checked(check_cpu_list),
    row("ple_reader_cpu", Kind::Str, "16", E, "crates/ple/src/reader.rs:100 (ReaderConfig::default)", "CPU of the PLE reader thread, or none (host-specific).").checked(check_cpu),
    row("ple_poll_ms", int(1, 1000), "1", E, "crates/ple/src/reader.rs:115 (ReaderConfig::default)", "How long an idle PLE reader waits for a command before it checks its rings again, in ms."),
];

/// The environment variable of setting `name`: `DGX_` + upper(name).
pub fn env_name(name: &str) -> String {
    format!("DGX_{}", name.to_ascii_uppercase())
}

/// The canonical flag of setting `name`: `--` + name with `_` written `-`.
pub fn flag_name(name: &str) -> String {
    format!("--{}", name.replace('_', "-"))
}

/// The row of setting `name`.
pub fn find(name: &str) -> Option<usize> {
    SETTINGS.iter().position(|s| s.name == name)
}

/// One command-line flag: the setting it sets, the value it sets when it takes none, and whether `--flag=value`
/// is accepted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Flag {
    pub flag: String,
    pub setting: usize,
    pub fixed: Option<&'static str>,
    pub inline: bool,
}

/// Every flag of every setting: the canonical one (`--n`; for a boolean `--n` sets true and `--no-n` false),
/// then the aliases.
pub fn flags() -> Vec<Flag> {
    let mut v = Vec::new();
    for (i, s) in SETTINGS.iter().enumerate() {
        let f = flag_name(s.name);
        if matches!(s.kind, Kind::Bool | Kind::Presence) {
            v.push(Flag { flag: format!("--no-{}", &f[2..]), setting: i, fixed: Some("false"), inline: false });
            v.push(Flag { flag: f, setting: i, fixed: Some("true"), inline: true });
        } else {
            v.push(Flag { flag: f, setting: i, fixed: None, inline: true });
        }
        for a in s.aliases {
            v.push(Flag { flag: a.flag.to_string(), setting: i, fixed: a.value, inline: a.value.is_none() });
        }
    }
    v
}

/// Checks `text` against `s` and returns it in canonical form: booleans as `true` / `false`, integers without a
/// sign or leading zeros, everything else trimmed (a string as given). An empty value is accepted only by a
/// setting that is unset by default (empty default), and means unset.
pub fn check_value(s: &Setting, text: &str) -> Result<String, String> {
    let t = text.trim();
    if t.is_empty() && s.default.is_empty() {
        return Ok(String::new());
    }
    match s.kind {
        Kind::Bool | Kind::Presence => {
            dgx_model::parse_flag(t).map(|b| b.to_string()).ok_or_else(|| format!("{}: {text:?} is not true, false, 1 or 0", s.name))
        }
        Kind::Int { min, max } => {
            let v: i64 = t.parse().map_err(|_| format!("{}: {text:?} is not an integer", s.name))?;
            if v < min || v > max {
                return Err(format!("{}: {v} is outside {min} to {max}", s.name));
            }
            Ok(v.to_string())
        }
        Kind::Float { min, max } => {
            let v: f64 = t.parse().map_err(|_| format!("{}: {text:?} is not a number", s.name))?;
            if !v.is_finite() || v < min || v > max {
                return Err(format!("{}: {t} is outside {min} to {max}", s.name));
            }
            // The text, not the f64: a reader that parses it as f32 then gets exactly the value it always did.
            Ok(t.to_string())
        }
        Kind::Str => {
            if let Some(f) = s.check {
                f(text).map_err(|e| format!("{}: {e}", s.name))?;
            }
            Ok(text.to_string())
        }
        Kind::Enum(words) => {
            if words.contains(&t) {
                Ok(t.to_string())
            } else {
                Err(format!("{}: {text:?} is not one of {}", s.name, words.join(", ")))
            }
        }
    }
}

/// Where a value came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    Default,
    File { path: PathBuf, line: usize },
    Env,
    /// The flag that set it.
    Cli(String),
}

/// A setting's resolved value: its text ([`check_value`]'s canonical form, or an existing variable's value as it
/// is) and where it came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Value {
    pub text: String,
    pub source: Source,
}

/// Every setting's value, in [`SETTINGS`] order.
#[derive(Debug, Clone)]
pub struct Resolved {
    pub values: Vec<Value>,
    /// The config file read, if any.
    pub file: Option<PathBuf>,
    /// `--print-config` was given.
    pub print: bool,
}

/// Resolves every setting from the command line `args` (without the program name), the environment (`env`
/// returns a variable's value) and the config file (`--config PATH`, else `DGX_CONFIG`; `read_file` reads it).
///
/// # Errors
/// An unknown argument, a flag without its value, a value its setting does not accept, a setting given twice on
/// the command line, a config file that cannot be read or parsed (a duplicate or unknown key included), a value of
/// a new `DGX_*` variable its setting does not accept, or copy_proven_num above copy_proven_den.
pub fn resolve(args: &[String], env: &dyn Fn(&str) -> Option<String>, read_file: &dyn Fn(&Path) -> std::io::Result<String>) -> anyhow::Result<Resolved> {
    let n = SETTINGS.len();
    let table = flags();
    // 1. The command line.
    let mut cli: Vec<Option<(String, String)>> = vec![None; n];
    let (mut config_arg, mut print): (Option<String>, bool) = (None, false);
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        i += 1;
        let (flag, inline) = match a.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
            _ => (a, None),
        };
        if flag == "--print-config" && inline.is_none() {
            print = true;
            continue;
        }
        if flag == "--config" {
            if config_arg.is_some() {
                bail!("--config given twice");
            }
            let v = match inline {
                Some(v) => v,
                None => {
                    i += 1;
                    args.get(i - 1).cloned().ok_or_else(|| anyhow!("{a} needs a value"))?
                }
            };
            config_arg = Some(v);
            continue;
        }
        let Some(f) = table.iter().find(|f| f.flag == flag) else { bail!("unknown argument {a}") };
        let s = &SETTINGS[f.setting];
        let value = match (f.fixed, inline) {
            (_, Some(v)) if f.inline => v,
            (_, Some(_)) => bail!("{flag} takes no value"),
            (Some(v), None) => v.to_string(),
            (None, None) => {
                i += 1;
                args.get(i - 1).cloned().ok_or_else(|| anyhow!("{a} needs a value"))?
            }
        };
        if let Some((_, first)) = &cli[f.setting] {
            bail!("{} given twice on the command line ({first} and {flag})", s.name);
        }
        let v = check_value(s, &value).map_err(|e| anyhow!("{flag}: {e}"))?;
        cli[f.setting] = Some((v, flag.to_string()));
    }
    // 2. The config file.
    let path = match config_arg {
        Some(p) => Some(PathBuf::from(p)),
        None => env("DGX_CONFIG").filter(|v| !v.trim().is_empty()).map(PathBuf::from),
    };
    let mut file: Vec<Option<(String, usize)>> = vec![None; n];
    if let Some(p) = &path {
        let text = read_file(p).with_context(|| format!("config file {}", p.display()))?;
        for (key, value, line) in parse_file(&text).map_err(|e| anyhow!("{}: {e}", p.display()))? {
            let Some(k) = find(&key) else {
                bail!("{}:{line}: unknown setting {key:?} (dgx-serve-cuda --print-config lists every setting)", p.display())
            };
            let v = check_value(&SETTINGS[k], &value).map_err(|e| anyhow!("{}:{line}: {e}", p.display()))?;
            file[k] = Some((v, line));
        }
    }
    // 3. Each setting: command line, environment, file, default.
    let mut values = Vec::with_capacity(n);
    for (k, s) in SETTINGS.iter().enumerate() {
        let var = env_name(s.name);
        // An existing variable counts when set at all (its reader decides what an empty value means); a new one
        // only when it is not empty, as dgx_model::env_setting reads it.
        let from_env = env(&var).filter(|v| s.env_existed || !v.trim().is_empty());
        let value = if let Some((text, flag)) = cli[k].take() {
            Value { text, source: Source::Cli(flag) }
        } else if let Some(v) = from_env {
            let text = if s.env_existed { v } else { check_value(s, &v).map_err(|e| anyhow!("{var}: {e}"))? };
            Value { text, source: Source::Env }
        } else if let Some((text, line)) = file[k].take() {
            Value { text, source: Source::File { path: path.clone().unwrap_or_default(), line } }
        } else {
            Value { text: s.default.to_string(), source: Source::Default }
        };
        values.push(value);
    }
    let r = Resolved { values, file: path, print };
    let (num, den): (u32, u32) = (r.parse("copy_proven_num")?, r.parse("copy_proven_den")?);
    if num > den {
        bail!("copy_proven_num ({num}) must not exceed copy_proven_den ({den}): a fraction above 1 proves no copy");
    }
    Ok(r)
}

/// The text a setting's value is written to its variable as; None removes the variable.
fn env_text(s: &Setting, text: &str) -> Option<String> {
    match s.kind {
        Kind::Bool => Some(if dgx_model::parse_flag(text) == Some(true) { "1" } else { "0" }.to_string()),
        Kind::Presence => (dgx_model::parse_flag(text) == Some(true)).then(|| "1".to_string()),
        _ if text.is_empty() => None,
        _ => Some(text.to_string()),
    }
}

/// Whether a value means its setting's default (booleans and numbers by value, the rest by text).
fn is_default(s: &Setting, text: &str) -> bool {
    match s.kind {
        Kind::Bool | Kind::Presence => match (dgx_model::parse_flag(text), dgx_model::parse_flag(s.default)) {
            (Some(a), Some(b)) => a == b,
            _ => text == s.default,
        },
        Kind::Float { .. } => match (text.trim().parse::<f64>(), s.default.parse::<f64>()) {
            (Ok(a), Ok(b)) => a == b,
            _ => text.trim() == s.default,
        },
        _ => text == s.default,
    }
}

/// A value as the startup line shows it: `<set>` for a secret; quoted when empty or holding spaces or quotes.
fn shown(s: &Setting, text: &str) -> String {
    if s.secret {
        "<set>".to_string()
    } else if text.is_empty() || text.contains(char::is_whitespace) || text.contains('"') {
        format!("{text:?}")
    } else {
        text.to_string()
    }
}

/// A value as a config file line holds it: booleans and numbers bare, the rest a quoted string.
fn file_value(s: &Setting, text: &str) -> String {
    let bare = match s.kind {
        Kind::Bool | Kind::Presence => dgx_model::parse_flag(text).map(|b| b.to_string()),
        Kind::Int { .. } => text.trim().parse::<i64>().ok().map(|_| text.trim().to_string()),
        Kind::Float { .. } => text.trim().parse::<f64>().ok().filter(|v| v.is_finite()).map(|_| text.trim().to_string()),
        _ => None,
    };
    bare.unwrap_or_else(|| {
        let mut q = String::from('"');
        for c in text.chars() {
            match c {
                '"' => q.push_str("\\\""),
                '\\' => q.push_str("\\\\"),
                '\n' => q.push_str("\\n"),
                '\t' => q.push_str("\\t"),
                '\r' => q.push_str("\\r"),
                c => q.push(c),
            }
        }
        q.push('"');
        q
    })
}

impl Resolved {
    fn at(name: &str) -> usize {
        find(name).unwrap_or_else(|| panic!("no setting named {name}"))
    }

    pub fn value(&self, name: &str) -> &Value {
        &self.values[Self::at(name)]
    }

    /// The value's text ("" for an unset setting).
    pub fn str(&self, name: &str) -> &str {
        &self.value(name).text
    }

    /// The text when the value did not come from the default (even when empty): None means not given anywhere.
    pub fn given(&self, name: &str) -> Option<&str> {
        let v = self.value(name);
        (v.source != Source::Default).then_some(v.text.as_str())
    }

    /// A boolean setting's value.
    pub fn flag(&self, name: &str) -> bool {
        dgx_model::parse_flag(self.str(name)).unwrap_or(false)
    }

    /// The value parsed as `T`.
    pub fn parse<T: std::str::FromStr>(&self, name: &str) -> anyhow::Result<T>
    where
        T::Err: std::fmt::Display,
    {
        let t = self.str(name).trim();
        t.parse::<T>().map_err(|e| anyhow!("{name}={t:?}: {e}"))
    }

    /// The value parsed as `T`, or None when it is unset (empty).
    pub fn opt<T: std::str::FromStr>(&self, name: &str) -> anyhow::Result<Option<T>>
    where
        T::Err: std::fmt::Display,
    {
        if self.str(name).trim().is_empty() { Ok(None) } else { self.parse(name).map(Some) }
    }

    /// The environment changes [`apply_env`](Self::apply_env) makes, in [`SETTINGS`] order: (variable, Some(text)
    /// to set it to, or None to remove it). Only [`Lands::Env`] settings whose value came from the config file or
    /// the command line; never a default or an environment value.
    pub fn env_writes(&self) -> Vec<(String, Option<String>)> {
        SETTINGS
            .iter()
            .zip(&self.values)
            .filter(|(s, v)| s.lands == Lands::Env && matches!(v.source, Source::Cli(_) | Source::File { .. }))
            .map(|(s, v)| (env_name(s.name), env_text(s, &v.text)))
            .collect()
    }

    /// Makes [`env_writes`](Self::env_writes)'s changes.
    ///
    /// # Safety
    /// No other thread may run: `std::env::set_var` and `remove_var` are unsound while another thread reads the
    /// environment. dgx-serve-cuda calls it first thing in `main`.
    pub unsafe fn apply_env(&self) {
        for (k, v) in self.env_writes() {
            match v {
                // SAFETY: the caller guarantees no other thread exists.
                Some(v) => unsafe { std::env::set_var(&k, v) },
                None => unsafe { std::env::remove_var(&k) },
            }
        }
    }

    /// The startup line (after `dgx-serve-cuda: `): `config: N settings, M non-default: name=value ...`, or
    /// `config: N settings, 0 non-default`. Secrets show as `<set>`.
    pub fn summary_line(&self) -> String {
        let changed: Vec<String> = SETTINGS
            .iter()
            .zip(&self.values)
            .filter(|(s, v)| !is_default(s, &v.text))
            .map(|(s, v)| format!("{}={}", s.name, shown(s, &v.text)))
            .collect();
        if changed.is_empty() {
            format!("config: {} settings, 0 non-default", SETTINGS.len())
        } else {
            format!("config: {} settings, {} non-default: {}", SETTINGS.len(), changed.len(), changed.join(" "))
        }
    }

    /// `--print-config`'s output: one line per setting, `name = value` as a config file holds it, then where the
    /// value came from. An unset setting and a secret are commented out.
    pub fn table(&self) -> String {
        let mut out = format!(
            "# dgx-serve-cuda: {} settings. Each line is a config file line, then where its value came from \
             (default, file, env or cli).\n",
            SETTINGS.len()
        );
        for (s, v) in SETTINGS.iter().zip(&self.values) {
            let src = match &v.source {
                Source::Default => "default".to_string(),
                Source::File { path, line } => format!("file {}:{line}", path.display()),
                Source::Env => format!("env {}", env_name(s.name)),
                Source::Cli(f) => format!("cli {f}"),
            };
            let line = if s.secret && !v.text.is_empty() {
                format!("# {} = <set>", s.name)
            } else if v.text.is_empty() {
                format!("# {} = (unset)", s.name)
            } else {
                format!("{} = {}", s.name, file_value(s, &v.text))
            };
            out.push_str(&format!("{line:<44} # {src}\n"));
        }
        out
    }
}

/// Parses a config file into (key, value, line number) in file order: one `key = value` per line, blank lines and
/// `#` comments skipped. A value is a string in double quotes (escapes `\"`, `\\`, `\n`, `\t`, `\r`), `true`,
/// `false`, or a number (`_` between digits is dropped, as TOML allows); a comment may follow it.
///
/// # Errors
/// A line that is not `key = value`, a table header, a key that is not lowercase letters, digits and `_`, a bare
/// word that is not a boolean or a number (a string needs quotes), an unterminated string, or a key given twice.
pub fn parse_file(text: &str) -> Result<Vec<(String, String, usize)>, String> {
    let mut out: Vec<(String, String, usize)> = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let n = i + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            return Err(format!("line {n}: tables are not supported (the file is flat key = value lines)"));
        }
        let (key, rest) = line.split_once('=').ok_or_else(|| format!("line {n}: expected key = value"))?;
        let key = key.trim();
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_') {
            return Err(format!("line {n}: {key:?} is not a setting name (lowercase letters, digits and _)"));
        }
        let value = parse_file_value(rest.trim()).map_err(|e| format!("line {n}: {key}: {e}"))?;
        if let Some((_, _, first)) = out.iter().find(|(k, _, _)| k == key) {
            return Err(format!("line {n}: {key} given twice (first on line {first})"));
        }
        out.push((key.to_string(), value, n));
    }
    Ok(out)
}

/// One value of [`parse_file`].
fn parse_file_value(v: &str) -> Result<String, String> {
    if let Some(body) = v.strip_prefix('"') {
        let mut s = String::new();
        let mut chars = body.chars();
        loop {
            match chars.next() {
                None => return Err("unterminated string".to_string()),
                Some('"') => break,
                Some('\\') => match chars.next() {
                    Some('"') => s.push('"'),
                    Some('\\') => s.push('\\'),
                    Some('n') => s.push('\n'),
                    Some('t') => s.push('\t'),
                    Some('r') => s.push('\r'),
                    Some(c) => return Err(format!("unsupported escape \\{c}")),
                    None => return Err("unterminated string".to_string()),
                },
                Some(c) => s.push(c),
            }
        }
        let rest = chars.as_str().trim();
        if !rest.is_empty() && !rest.starts_with('#') {
            return Err(format!("unexpected {rest:?} after the string"));
        }
        return Ok(s);
    }
    let bare = v.split_once('#').map_or(v, |(a, _)| a).trim();
    if bare.is_empty() {
        return Err("no value".to_string());
    }
    if bare == "true" || bare == "false" {
        return Ok(bare.to_string());
    }
    let numeric = bare.bytes().any(|b| b.is_ascii_digit())
        && bare.bytes().all(|b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.' | b'_' | b'e' | b'E'));
    if !numeric {
        return Err(format!("{bare:?}: a string needs double quotes"));
    }
    Ok(bare.replace('_', ""))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    /// Every setting's built-in value before the table existed, copied from the code it replaces (the audit's
    /// rows): each table default must equal it.
    const C153975A: &[(&str, &str)] = &[
        ("host", "127.0.0.1"),
        ("port", "8011"),
        ("checkpoint", ""),
        ("model", "qwen3.8-flash-next"),
        ("packed", ""),
        ("max_model_len", "262144"),
        ("api_key", ""),
        ("api_key_file", ""),
        ("max_body_bytes", "67108864"),
        ("retry_after_s", "5"),
        ("sse_ping_s", "10"),
        ("max_waiting", "256"),
        ("queue_timeout_s", "0"),
        ("vision", "false"),
        ("vision_max_image_pixels", "4194304"),
        ("vision_max_media_tokens", "16384"),
        ("vision_min_pixels", "65536"),
        ("vision_max_aspect", "200.0"),
        ("lanes", "8"),
        ("snapshots", "16"),
        ("kv_tokens", "600000"),
        ("pass_rows", "16384"),
        ("prefill_rows_per_round", "8192"),
        ("prefill_first", "true"),
        ("pack_admission", "true"),
        ("admit_window_ms", "2"),
        ("reserve_max_new", "16384"),
        ("round_tokens", "32"),
        ("default_lanes", "6"),
        ("turn_cache", "true"),
        ("prompt_snap", "false"),
        ("nonspec_max_rows", "8"),
        ("spec", "true"),
        ("fixed_depth", ""),
        ("conf_stop", ""),
        ("batch_depth", ""),
        ("batch_conf_stop", ""),
        ("cum_stop", ""),
        ("round_rows", "64"),
        ("copy_first", "255"),
        ("lane_cap", ""),
        ("lane_window", "8"),
        ("round_soft_ms", ""),
        ("round_soft_alpha", "0.3"),
        ("round_soft_rows", "48"),
        ("round_soft_rows2", "32"),
        ("round_soft_probe", "32"),
        ("soft_48_to_64", "1.12"),
        ("cost_alpha", "0.2"),
        ("cost_prior", "0.7"),
        ("rounds_queued", "2"),
        ("round_watchdog_s", "10"),
        ("round_watchdog_long_s", "20"),
        ("copy", "true"),
        ("copy_match", "12"),
        ("copy_width", "15,31"),
        ("copy_buckets_log2", "19"),
        ("copy_c_min", "2"),
        ("copy_max_lanes", "32"),
        ("copy_shadow_min_len", "0"),
        ("copy_shadow_min_emit", "0"),
        ("copy_sampled_min_len", "0"),
        ("copy_probe", "4"),
        ("copy_mtp_reserve", "2"),
        ("copy_proven_num", "2"),
        ("copy_proven_den", "3"),
        ("copy_silent_rounds", "2"),
        ("min_tier_rows", "40"),
        ("kv_bf16", "false"),
        ("grid_stride", "true"),
        ("hc_fuse", "true"),
        ("pf_topk", "rc"),
        ("moe_w4a16", ""),
        ("moe_w4a16_tiled_min", "0"),
        ("moe_residual", "false"),
        ("moe_static_scale", "false"),
        ("ple_rows", ""),
        ("ple_history_copy", "false"),
        ("ple_cache_bytes", "2000000000"),
        ("ple_cache_ways", "16"),
        ("ple_rings", "2"),
        ("ple_queue_depth", "256"),
        ("ple_sqpoll", "true"),
        ("ple_sqpoll_idle_ms", "1000"),
        ("ple_sqpoll_cpus", "17,18"),
        ("ple_reader_cpu", "16"),
        ("ple_poll_ms", "1"),
    ];

    fn default_of(name: &str) -> &'static str {
        SETTINGS[find(name).unwrap_or_else(|| panic!("{name}"))].default
    }

    fn args(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    /// resolve() with `env` as the whole environment and `file` as the text of every config file.
    fn run(a: &[&str], env: &[(&str, &str)], file: Option<&str>) -> anyhow::Result<Resolved> {
        let env: HashMap<String, String> = env.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let file = file.map(str::to_string);
        resolve(&args(a), &|k: &str| env.get(k).cloned(), &|_: &Path| file.clone().ok_or_else(|| std::io::Error::other("no such file")))
    }

    #[test]
    fn every_default_equals_the_old_literal() {
        assert_eq!(C153975A.len(), SETTINGS.len(), "one literal per setting");
        for (name, lit) in C153975A {
            assert_eq!(default_of(name), *lit, "{name}");
        }
    }

    /// The defaults also equal the constants the readers fall back to, where the code keeps one.
    #[test]
    fn defaults_equal_the_readers_constants() {
        let d = |n: &str| default_of(n).to_string();
        let f = |n: &str| default_of(n).parse::<f64>().unwrap();
        assert_eq!(d("reserve_max_new"), dgx_sched::sched::RESERVE_MAX_NEW.to_string());
        assert_eq!(d("round_tokens"), dgx_sched::sched::ROUND_TOKENS.to_string());
        assert_eq!(d("default_lanes"), dgx_sched::DEFAULT_LANES.to_string());
        assert_eq!(d("retry_after_s"), dgx_server::api::RETRY_AFTER_S.to_string());
        assert_eq!(d("sse_ping_s"), dgx_server::api::SSE_PING_S.to_string());
        assert_eq!(d("max_body_bytes"), dgx_server::api::DEFAULT_MAX_BODY_BYTES.to_string());
        assert_eq!(d("max_waiting"), dgx_server::engine::QueueLimits::default().max_waiting.to_string());
        assert_eq!(d("vision_min_pixels"), dgx_server::vision::MIN_PIXELS.to_string());
        assert_eq!(f("vision_max_aspect"), dgx_server::vision::MAX_ASPECT_RATIO);
        assert_eq!(d("vision_max_image_pixels"), dgx_server::vision::DEFAULT_MAX_IMAGE_PIXELS.to_string());
        assert_eq!(d("vision_max_media_tokens"), dgx_server::vision::DEFAULT_MAX_MEDIA_TOKENS.to_string());
        assert_eq!(d("lane_window"), dgx_spec::driver::LANE_WINDOW.to_string());
        assert_eq!(f("soft_48_to_64"), dgx_spec::driver::SOFT_48_TO_64);
        assert_eq!(f("cost_alpha"), dgx_spec::depth::COST_ALPHA);
        assert_eq!(f("cost_prior"), dgx_spec::depth::COST_PRIOR);
        assert_eq!(d("round_rows"), dgx_spec::round::SHIPPED_ROWS.to_string());
        assert_eq!(d("copy_first"), dgx_spec::round::SHIPPED_FLAGS.to_string());
        assert_eq!(d("min_tier_rows"), dgx_spec::round::MIN_TIER_ROWS.to_string());
        let t = dgx_spec::round::CopyTuning::default();
        assert_eq!(d("copy_probe"), t.probe.to_string());
        assert_eq!(d("copy_mtp_reserve"), t.mtp_reserve.to_string());
        assert_eq!(d("copy_proven_num"), t.proven_num.to_string());
        assert_eq!(d("copy_proven_den"), t.proven_den.to_string());
        assert_eq!(d("copy_silent_rounds"), t.silent_rounds.to_string());
        assert_eq!(d("min_tier_rows"), t.min_tier_rows.to_string());
        assert_eq!(d("rounds_queued"), dgx_engine::round_forward::ROUNDS_QUEUED.to_string());
        assert_eq!(d("round_watchdog_s"), dgx_engine::round_forward::ROUND_WATCHDOG_S.to_string());
        assert_eq!(d("round_watchdog_long_s"), dgx_engine::round_forward::ROUND_WATCHDOG_LONG_S.to_string());
        let c = dgx_engine::copy_index::CopyConfig::default();
        assert_eq!(d("copy"), c.enabled.to_string());
        assert_eq!(d("copy_match"), c.k.to_string());
        assert_eq!(d("copy_width"), format!("{},{}", c.width, c.max_width));
        assert_eq!(d("copy_buckets_log2"), c.nb_log2.to_string());
        assert_eq!(d("copy_c_min"), c.c_min.to_string());
        assert_eq!(d("copy_max_lanes"), dgx_engine::copy_index::COPY_LANES_DEFAULT.to_string());
        let w = crate::WorkerConfig::default();
        assert_eq!(d("prefill_rows_per_round"), w.prefill_rows_per_round.to_string());
        assert_eq!(d("prefill_first"), w.prefill_first.to_string());
        assert_eq!(d("pass_rows"), w.pass_rows.to_string());
        assert_eq!(w.admit_window, std::time::Duration::from_millis(default_of("admit_window_ms").parse().unwrap()));
        assert_eq!(d("nonspec_max_rows"), NONSPEC_MAX_ROWS.to_string());
        assert_eq!(d("ple_cache_bytes"), dgx_ple::cache::DEFAULT_BYTES.to_string());
        assert_eq!(d("ple_cache_ways"), dgx_ple::cache::WAYS.to_string());
        use dgx_ple::reader as r;
        assert_eq!(d("ple_rings"), r::DEFAULT_RINGS.to_string());
        assert_eq!(d("ple_queue_depth"), r::DEFAULT_QUEUE_DEPTH.to_string());
        assert_eq!(d("ple_sqpoll"), r::DEFAULT_SQPOLL.to_string());
        assert_eq!(d("ple_sqpoll_idle_ms"), r::DEFAULT_SQPOLL_IDLE_MS.to_string());
        assert_eq!(d("ple_sqpoll_cpus"), r::DEFAULT_SQPOLL_CPUS);
        assert_eq!(d("ple_reader_cpu"), r::DEFAULT_READER_CPU);
        assert_eq!(d("ple_poll_ms"), r::DEFAULT_POLL_MS.to_string());
        // The parsed CPU defaults are the literals ReaderConfig had (Some([17, 18]), Some(16)).
        assert_eq!(r::parse_cpu_list(r::DEFAULT_SQPOLL_CPUS), Some(Some(vec![17, 18])));
        assert_eq!(r::parse_cpu(r::DEFAULT_READER_CPU), Some(Some(16)));
    }

    #[test]
    fn every_default_passes_its_own_check() {
        for s in SETTINGS {
            assert_eq!(check_value(s, s.default).as_deref(), Ok(s.default), "{}", s.name);
        }
    }

    #[test]
    fn names_flags_and_variables_are_unique_and_follow_the_rule() {
        let mut names: Vec<&str> = SETTINGS.iter().map(|s| s.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), SETTINGS.len(), "a name twice");
        for s in SETTINGS {
            assert!(s.name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'), "{}", s.name);
            assert_ne!(s.name, "config", "DGX_CONFIG names the config file");
            assert!(!s.read_at.is_empty() && !s.doc.is_empty(), "{}", s.name);
        }
        let all = flags();
        let mut fl: Vec<&str> = all.iter().map(|f| f.flag.as_str()).collect();
        fl.sort_unstable();
        fl.dedup();
        assert_eq!(fl.len(), all.len(), "a flag twice");
        assert!(!fl.contains(&"--config") && !fl.contains(&"--print-config"));
        assert_eq!(env_name("copy_first"), "DGX_COPY_FIRST");
        assert_eq!(flag_name("kv_tokens"), "--kv-tokens");
    }

    /// Every flag dgx-serve-cuda took before this table still parses, with its old meaning.
    #[test]
    fn old_flags_keep_working() {
        let r = run(
            &[
                "--host", "0.0.0.0", "--port", "8100", "--checkpoint", "/ck", "--model", "m", "--packed", "/p.dgxw",
                "--max-ctx", "40960", "--lanes", "64", "--snapshots", "8", "--prefill-rows-per-round", "4096",
                "--prefill-interleave", "--kv-tokens", "770000", "--pass-rows", "8192", "--no-pack-admission",
                "--admit-window-ms", "5", "--fixed-depth", "4", "--no-spec", "--batch-depth", "3", "--batch-conf-stop",
                "0.5", "--conf-stop", "0.6", "--cum-stop", "0.1", "--api-key-file", "/k", "--kv-bf16", "--vision",
                "--vision-max-image-pixels", "1000000", "--vision-max-media-tokens", "2048",
            ],
            &[],
            None,
        )
        .unwrap();
        for (name, want) in [
            ("host", "0.0.0.0"), ("port", "8100"), ("checkpoint", "/ck"), ("model", "m"), ("packed", "/p.dgxw"),
            ("max_model_len", "40960"), ("lanes", "64"), ("snapshots", "8"), ("prefill_rows_per_round", "4096"),
            ("prefill_first", "false"), ("kv_tokens", "770000"), ("pass_rows", "8192"), ("pack_admission", "false"),
            ("admit_window_ms", "5"), ("fixed_depth", "4"), ("spec", "false"), ("batch_depth", "3"),
            ("batch_conf_stop", "0.5"), ("conf_stop", "0.6"), ("cum_stop", "0.1"), ("api_key_file", "/k"),
            ("kv_bf16", "true"), ("vision", "true"), ("vision_max_image_pixels", "1000000"),
            ("vision_max_media_tokens", "2048"),
        ] {
            assert_eq!(r.str(name), want, "{name}");
        }
        assert_eq!(r.value("max_model_len").source, Source::Cli("--max-ctx".into()));
        // --pack-admission (the kit's EXTRA_ARGS) and --prefill-first are still accepted.
        let r = run(&["--pack-admission", "--prefill-first"], &[], None).unwrap();
        assert!(r.flag("pack_admission") && r.flag("prefill_first"));
        // The old error texts.
        assert_eq!(run(&["--bogus"], &[], None).unwrap_err().to_string(), "unknown argument --bogus");
        assert_eq!(run(&["--lanes"], &[], None).unwrap_err().to_string(), "--lanes needs a value");
    }

    /// A bare boolean flag takes no value: the next argument stays a flag.
    #[test]
    fn bare_boolean_flags_do_not_take_the_next_argument() {
        let r = run(&["--vision", "--port", "9000", "--kv-bf16", "--no-spec", "--pack-admission"], &[], None).unwrap();
        assert!(r.flag("vision") && r.flag("kv_bf16") && !r.flag("spec") && r.flag("pack_admission"));
        assert_eq!(r.str("port"), "9000");
        let r = run(&["--vision=false", "--copy=0"], &[], None).unwrap();
        assert!(!r.flag("vision"));
        assert_eq!(r.str("copy"), "false");
        assert!(run(&["--no-vision=true"], &[], None).is_err(), "--no-x takes no value");
        assert!(run(&["--prefill-interleave=1"], &[], None).is_err());
    }

    #[test]
    fn at_defaults_nothing_is_written_and_the_line_says_zero() {
        let r = run(&[], &[], None).unwrap();
        assert!(r.values.iter().all(|v| v.source == Source::Default));
        assert!(r.env_writes().is_empty());
        assert_eq!(r.summary_line(), format!("config: {} settings, 0 non-default", SETTINGS.len()));
    }

    /// Command line over environment over file over default, for a setting the engine reads (copy_first) and
    /// one the binary reads (lanes).
    #[test]
    fn precedence_is_cli_then_env_then_file_then_default() {
        let file = "copy_first = 251\nlanes = 16\nround_tokens = 48\n";
        let r = run(&["--copy-first", "15"], &[("DGX_COPY_FIRST", "127"), ("DGX_LANES", "32"), ("DGX_CONFIG", "/c.toml")], Some(file)).unwrap();
        assert_eq!((r.str("copy_first"), &r.value("copy_first").source), ("15", &Source::Cli("--copy-first".into())));
        assert_eq!((r.str("lanes"), &r.value("lanes").source), ("32", &Source::Env));
        assert_eq!(r.str("round_tokens"), "48");
        assert_eq!(r.value("round_tokens").source, Source::File { path: "/c.toml".into(), line: 3 });
        assert_eq!(r.str("kv_tokens"), "600000");
        assert_eq!(r.value("kv_tokens").source, Source::Default);
        // Written back: the command line's copy_first and the file's round_tokens; not the env value, not lanes
        // (the binary reads it), not a default.
        assert_eq!(
            r.env_writes(),
            vec![("DGX_ROUND_TOKENS".to_string(), Some("48".to_string())), ("DGX_COPY_FIRST".to_string(), Some("15".to_string()))]
        );
        // --config wins over DGX_CONFIG.
        let r = run(&["--config", "/a.toml"], &[("DGX_CONFIG", "/b.toml")], Some("lanes = 4")).unwrap();
        assert_eq!(r.file.as_deref(), Some(Path::new("/a.toml")));
        assert_eq!(r.str("lanes"), "4");
        // File over default only: env unset.
        let r = run(&["--config=/a.toml"], &[], Some("copy = false")).unwrap();
        assert_eq!(r.env_writes(), vec![("DGX_COPY".to_string(), Some("0".to_string()))]);
    }

    #[test]
    fn duplicates_and_unknown_keys_are_refused() {
        let e = run(&["--lanes", "8", "--lanes", "16"], &[], None).unwrap_err().to_string();
        assert!(e.contains("lanes given twice"), "{e}");
        // An alias and the canonical flag are the same setting.
        assert!(run(&["--max-ctx", "1000", "--max-model-len", "2000"], &[], None).is_err());
        assert!(run(&["--prefill-first", "--prefill-interleave"], &[], None).is_err());
        assert!(run(&["--pack-admission", "--no-pack-admission"], &[], None).is_err());
        assert!(run(&["--config", "/a", "--config", "/b"], &[], Some("")).is_err());
        let e = run(&["--config", "/c.toml"], &[], Some("lanes = 8\nlanes = 16\n")).unwrap_err().to_string();
        assert!(e.contains("given twice") && e.contains("line 2"), "{e}");
        let e = run(&["--config", "/c.toml"], &[], Some("# typo\nprompt_snapp = true\n")).unwrap_err().to_string();
        assert!(e.contains("/c.toml:2") && e.contains("unknown setting \"prompt_snapp\""), "{e}");
        assert!(run(&["--config", "/missing"], &[], None).is_err(), "an unreadable file is an error");
        assert!(run(&["--config", "/c.toml"], &[], Some("[engine]\nlanes = 8\n")).is_err(), "no tables");
    }

    #[test]
    fn values_are_checked() {
        assert!(run(&["--lanes", "65"], &[], None).is_err());
        assert!(run(&["--port", "x"], &[], None).is_err());
        assert!(run(&["--round-rows", "56"], &[], None).is_err());
        assert!(run(&["--min-tier-rows", "32"], &[], None).is_err());
        assert!(run(&["--rounds-queued", "3"], &[], None).is_err(), "the page margin covers two rounds");
        assert!(run(&["--round-tokens", "16"], &[], None).is_err());
        assert!(run(&["--lane-cap", "3,8"], &[], None).is_err());
        assert!(run(&["--lane-cap", "3,8,2.0"], &[], None).is_ok());
        assert!(run(&["--copy-width", "15,31"], &[], None).is_ok());
        assert!(run(&["--copy-width", "wide"], &[], None).is_err());
        assert!(run(&["--ple-sqpoll-cpus", "none"], &[], None).is_ok());
        assert!(run(&["--ple-sqpoll-cpus", ""], &[], None).is_err());
        assert!(run(&["--conf-stop", "nan"], &[], None).is_err());
        assert!(run(&["--copy-proven-num", "4"], &[], None).is_err(), "4/3 is above 1");
        assert!(run(&["--copy-proven-num", "3", "--copy-proven-den", "4"], &[], None).is_ok());
        // A new variable is checked; an existing one passes as it is, for its reader to judge as before.
        assert!(run(&[], &[("DGX_LANES", "many")], None).is_err());
        let r = run(&[], &[("DGX_COPY_FIRST", "abc"), ("DGX_LANE_CAP", ""), ("DGX_TURN_CACHE", "yes")], None).unwrap();
        assert_eq!((r.str("copy_first"), r.str("lane_cap"), r.str("turn_cache")), ("abc", "", "yes"));
        assert!(r.env_writes().is_empty(), "environment values are never rewritten");
        // An empty new variable counts as unset.
        let r = run(&[], &[("DGX_LANES", "")], None).unwrap();
        assert_eq!(r.value("lanes").source, Source::Default);
    }

    /// Booleans are written as 1 / 0; a presence-tested switch is set to 1 or removed; an empty string removes.
    #[test]
    fn written_values_suit_their_readers() {
        let r = run(
            &["--turn-cache=false", "--prompt-snap", "--moe-residual", "--no-ple-history-copy", "--lane-cap", "off", "--config", "/c"],
            &[],
            Some("moe_w4a16 = \"warp\"\nple_rows = \"\"\nround_soft_ms = 180\n"),
        )
        .unwrap();
        let w: HashMap<String, Option<String>> = r.env_writes().into_iter().collect();
        assert_eq!(w["DGX_TURN_CACHE"].as_deref(), Some("0"));
        assert_eq!(w["DGX_PROMPT_SNAP"].as_deref(), Some("1"));
        assert_eq!(w["DGX_MOE_RESIDUAL"].as_deref(), Some("1"));
        assert_eq!(w["DGX_PLE_HISTORY_COPY"], None, "false removes a presence-tested variable");
        assert_eq!(w["DGX_LANE_CAP"].as_deref(), Some("off"));
        assert_eq!(w["DGX_MOE_W4A16"].as_deref(), Some("warp"));
        assert_eq!(w["DGX_PLE_ROWS"], None, "an empty string removes the variable");
        assert_eq!(w["DGX_ROUND_SOFT_MS"].as_deref(), Some("180"));
    }

    #[test]
    fn print_config_lists_every_setting_and_hides_the_key() {
        let r = run(&["--print-config", "--api-key", "s3cret", "--lanes", "64"], &[("DGX_COPY", "0")], None).unwrap();
        assert!(r.print);
        let t = r.table();
        assert_eq!(t.lines().count(), SETTINGS.len() + 1);
        for s in SETTINGS {
            assert!(t.lines().any(|l| l.starts_with(&format!("{} = ", s.name)) || l.starts_with(&format!("# {} = ", s.name))), "{}", s.name);
        }
        assert!(t.contains("lanes = 64") && t.contains("# cli --lanes"));
        assert!(t.contains("# env DGX_COPY"));
        assert!(!t.contains("s3cret") && t.contains("# api_key = <set>"));
        let line = r.summary_line();
        assert!(!line.contains("s3cret") && line.contains("api_key=<set>") && line.contains("lanes=64") && line.contains("copy=0"), "{line}");
        assert!(line.starts_with(&format!("config: {} settings, 3 non-default: ", SETTINGS.len())), "{line}");
        // An empty key on the command line is still given (load_api_key then refuses it, as before).
        let r = run(&["--api-key", ""], &[], None).unwrap();
        assert_eq!(r.given("api_key"), Some(""));
    }

    /// The table's own output reads back as a config file with the same values.
    #[test]
    fn print_config_output_is_a_config_file() {
        let r = run(&["--lanes", "64", "--copy-width", "15", "--conf-stop", "0.65", "--no-copy"], &[], None).unwrap();
        let again = run(&["--config", "/t"], &[], Some(&r.table())).unwrap();
        for (k, s) in SETTINGS.iter().enumerate() {
            assert_eq!(again.values[k].text, r.values[k].text, "{}", s.name);
        }
    }

    #[test]
    fn the_file_parser_reads_the_toml_subset() {
        let p = parse_file(
            "# comment\n\nlanes = 64  # trailing\nmodel = \"a # b\"\nple_rows = \"/x/\\\"q\\\"\"\nkv_tokens = 770_000\nvision = true\nconf_stop = 0.65\n",
        )
        .unwrap();
        let got: Vec<(&str, &str, usize)> = p.iter().map(|(k, v, n)| (k.as_str(), v.as_str(), *n)).collect();
        assert_eq!(
            got,
            vec![("lanes", "64", 3), ("model", "a # b", 4), ("ple_rows", "/x/\"q\"", 5), ("kv_tokens", "770000", 6), ("vision", "true", 7), ("conf_stop", "0.65", 8)]
        );
        assert!(parse_file("pf_topk = rc\n").is_err(), "a string needs quotes");
        assert!(parse_file("model = \"open\n").is_err());
        assert!(parse_file("lanes 64\n").is_err());
        assert!(parse_file("Lanes = 64\n").is_err());
        assert!(parse_file("model = 'x'\n").is_err(), "no single-quoted strings");
        assert!(parse_file("model = \"x\" y\n").is_err());
        assert!(parse_file("lanes =\n").is_err());
    }

    /// SETTINGS.md lists every setting; the test fails when the file is absent.
    #[test]
    fn the_reference_doc_lists_every_setting() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../SETTINGS.md");
        let doc = match std::fs::read_to_string(path) {
            Ok(doc) => doc,
            Err(e) => panic!("{path}: {e} (SETTINGS.md is the settings reference and must exist)"),
        };
        for s in SETTINGS {
            assert!(doc.contains(&format!("| `{}` |", s.name)), "{} is not in the doc's table", s.name);
        }
    }

    /// copy_max_lanes: default 32, the original limit; at the default, 33 lanes with copy
    /// on are refused with the original refusal's exact text; 1 to 64 allowed.
    #[test]
    fn copy_max_lanes_defaults_to_the_original_refusal() {
        assert_eq!(default_of("copy_max_lanes"), "32");
        assert_eq!(dgx_engine::copy_index::COPY_LANES_DEFAULT, 32);
        let check = dgx_engine::copy_index::copy_lanes_check;
        assert_eq!(check(33, 32), Err("copy drafts take at most 32 lanes; 33 lanes need DGX_COPY=0".to_string()));
        assert_eq!(check(64, 32), Err("copy drafts take at most 32 lanes; 64 lanes need DGX_COPY=0".to_string()));
        assert_eq!(check(32, 32), Ok(()));
        assert_eq!(check(1, 32), Ok(()));
        assert_eq!(check(64, 64), Ok(()));
        assert!(check(65, 64).is_err());
    }
}
