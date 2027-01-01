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
//! Every environment value, of the variables that existed before the table ([`Setting::env_existed`]) and of the new
//! ones, and every config file and command-line value, is checked against the setting's [`Kind`]: a malformed one
//! stops the server at start, naming the variable. The old readers were lenient (a presence test turned a switch
//! on for any value, `0` included; a number that did not parse fell back to the default), so [`resolve`] cannot
//! leave the raw value to them: for an existing boolean or presence-tested variable [`Resolved::env_writes`]
//! writes the checked value back as `1`, or `0`, or removes the variable, whichever its reader needs.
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
    /// A switch whose engine reader tests only whether its variable is set (so `0` would be on to it; `resolve`
    /// checks the value and the variable is removed for false):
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
    /// The `DGX_*` variable existed before this table. Its environment value is checked like any other; for a
    /// [`Kind::Bool`] or [`Kind::Presence`] one it is also written back in the form its old reader needs.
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
/// The largest `kv_tokens` and `snapshots`. Both are far more than a machine has memory for, so the check at the start
/// refuses much smaller ones. They keep the page numbers within the 32 bits that the scheduler and the page tables have.
/// `snapshots` is not limited to the 1,024 of a Muse server: on Qwen4 these take about 34 GB, which can fit.
pub(crate) const MOST_KV_TOKENS: i64 = 1 << 36;
pub(crate) const MOST_SNAPSHOTS: i64 = 1 << 16;
const B: Lands = Lands::Binary;
const E: Lands = Lands::Env;

/// `max_model_len`: at most the build's MAX_CTX (kernels/shapes.def). The attention kernels size their block ids,
/// masks and score rows for MAX_CTX positions, so a longer context would index past them.
fn check_max_model_len(v: &str) -> Result<(), String> {
    max_model_len_fits(v.trim().parse().map_err(|_| format!("{v:?} is not an integer"))?, dgx_shapes::MAX_CTX)
}

/// [`check_max_model_len`] against a given limit. Values below 1 pass here; the row's range refuses them.
fn max_model_len_fits(v: i64, max_ctx: usize) -> Result<(), String> {
    if v <= max_ctx as i64 {
        Ok(())
    } else {
        Err(format!(
            "{v} is above this build's limit of {max_ctx} tokens (MAX_CTX in kernels/shapes.def, fixed when the kernels are built); \
             set max_model_len to {max_ctx} or less"
        ))
    }
}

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

/// `DGX_MOE_W4A16`: the reader's own rule (dgx_moe::prefill::w4a16_from): unset or "" the model's default (on for
/// Qwen4 builds, off for Qwen3.8), 0/off/false/no, 1/on/true/yes, warp; anything else is refused.
fn check_moe_w4a16(v: &str) -> Result<(), String> {
    dgx_moe::prefill::w4a16_from(Some(v), false).map(|_| ())
}

/// `DGX_PF_TOPK`: the reader's own rule (dgx_engine, pf_topk_from): unset or "" the default of the loaded kernels, rc,
/// sb, check; anything else is refused.
fn check_pf_topk(v: &str) -> Result<(), String> {
    dgx_engine::pf_topk_from(Some(v)).map(|_| ())
}

/// `DGX_SNAP_RETENTION`: the reader's own rule (dgx_sched::sched::Retention::from_setting): unset or "" the model's
/// default, lru, recent2; anything else is refused.
fn check_snap_retention(v: &str) -> Result<(), String> {
    dgx_sched::sched::Retention::from_setting(Some(v), dgx_sched::sched::Retention::Lru).map(|_| ())
}

/// `allowed_hosts`: the reader's own rule (dgx_server::auth::parse_allowed_hosts).
fn check_allowed_hosts(v: &str) -> Result<(), String> {
    dgx_server::auth::parse_allowed_hosts(v).map(|_| ())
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
    row("drafter_checkpoint", Kind::Str, "", B, "crates/serving/src/bin/dgx-serve-cuda.rs (main); crates/muse/src/load.rs (check_drafter_files)", "Muse Glimmer only: checkpoint directory of its drafter. Set it together with drafter_packed. Unset: no drafts."),
    row("drafter_packed", Kind::Str, "", B, "crates/serving/src/bin/dgx-serve-cuda.rs (main); crates/muse/src/load.rs (check_drafter_files)", "Muse Glimmer only: the drafter's packed weight file (.dgxw). Set it together with drafter_checkpoint. Unset: no drafts."),
    row("chat_template", Kind::Str, "", B, "crates/serving/src/bin/dgx-serve-cuda.rs (main); crates/server/src/lib.rs (app_state_with_files)", "Chat template file (Jinja). Unset: chat_template.jinja in the checkpoint directory."),
    row("tokenizer", Kind::Str, "", B, "crates/serving/src/bin/dgx-serve-cuda.rs (main); crates/server/src/lib.rs (app_state_with_files)", "Tokenizer file (Hugging Face tokenizer.json format). Unset: tokenizer.json in the checkpoint directory."),
    row("qwen4_default_effort", Kind::Enum(&["off", "low", "high", "xhigh"]), "high", B, "crates/serving/src/bin/dgx-serve-cuda.rs (main); crates/server/src/api.rs (qwen4_prompt); crates/server/src/anthropic.rs (chat_body)", "Qwen4 only: the reasoning effort when a request sets neither reasoning_effort nor enable_thinking."),
    row("qwen4_dense_precision", Kind::Enum(&["fp8", "bf16"]), "fp8", B, "crates/serving/src/config.rs (check_qwen4_dense_precision); crates/serving/src/bin/dgx-serve-cuda.rs (main)", "Qwen4 only: the precision of the BF16 weights outside the routed experts: the dense weights and the MTP experts. fp8: both packed to FP8 128x128 blocks, the operator-approved 8-bit compression (today's behaviour); bf16: both kept BF16 (the MTP head's dense weights stay FP8), served from a native BF16 dense pack (weights cold --dense-bf16-native); a pack of the other format is refused at startup. A Qwen3.8 build ignores it, as it ignores the other qwen4_ settings."),
    row("max_model_len", int(1, dgx_shapes::MAX_CTX as i64), "262144", B, "crates/serving/src/bin/dgx-serve-cuda.rs:106 (main)", "The server's max_model_len and the engine's context per lane; at most the build's MAX_CTX (a kernel ceiling, fixed at build: 262,144 for Qwen3.8, 1,048,576 for Qwen4); a larger value fails at start.").with_aliases(&[Alias { flag: "--max-ctx", value: None }]).checked(check_max_model_len),
    row("api_key", Kind::Str, "", B, "crates/serving/src/bin/dgx-serve-cuda.rs:128 (main)", "API key every route but /health requires. Unset: no key. Prefer api_key_file.").redacted(),
    row("api_key_file", Kind::Str, "", B, "crates/serving/src/bin/dgx-serve-cuda.rs:129 (main)", "File holding the API key (trimmed); wins over api_key."),
    row("allowed_hosts", Kind::Str, "", B, "crates/serving/src/bin/dgx-serve-cuda.rs (main); crates/server/src/auth.rs (HostNames::new)", "Without an API key: further host names, separated by commas, under which clients may reach the server. IP addresses, localhost, the machine's own name and its .local name always work; any other name gets 403. With a key the server does not check the name.").checked(check_allowed_hosts),
    row("max_body_bytes", int(1, BIG), "67108864", E, "crates/server/src/api.rs:99 (max_body_bytes_from_env)", "Request body limit for every route, in bytes (64 MiB).").existed(),
    row("retry_after_s", int(0, 86400), "5", E, "crates/server/src/api.rs:175 (retry_after_s)", "Retry-After seconds on a 429 (queue full) or 503 (queue timeout)."),
    row("sse_ping_s", int(1, 3600), "10", E, "crates/server/src/api.rs:305 (sse_ping)", "Seconds between keep-alive events on a stream: Anthropic ping events on /v1/messages; SSE comments on /v1/responses, /v1/chat/completions and /v1/completions after that long without an event."),
    row("stream_budget_bytes", int(0, BIG), "16777216", E, "crates/server/src/stream_budget.rs (stream_budget_bytes)", "Per-stream budget of SSE output the client has not read yet, in bytes (16 MiB); over it the request is cancelled with one error event and the stream ends. 0: no budget."),
    row("max_waiting", int(1, BIG), "256", E, "crates/server/src/engine.rs:198 (QueueLimits::from_env)", "Requests submitted and not yet admitted to a lane; over it, 429.").existed(),
    row("queue_timeout_s", float(0.0, 1e9), "0", E, "crates/server/src/engine.rs:202 (QueueLimits::from_env)", "Seconds a request may wait for a lane before it ends with 503; 0: no timeout.").existed(),
    // ── image input ──
    row("vision", Kind::Bool, "false", B, "crates/serving/src/bin/dgx-serve-cuda.rs:132 (main)", "Accept images (data: URIs) on the chat, Anthropic and Responses routes."),
    row("vision_max_image_pixels", int(1, BIG), if dgx_shapes::IS_MUSE { "3211264" } else { "16777216" }, B, "crates/serving/src/bin/dgx-serve-cuda.rs:133 (main)", "Largest image the model sees, in pixels; a larger one is made smaller. At least vision_min_pixels."),
    row("vision_max_decoded_bytes", int(1, BIG), "4294967296", B, "crates/serving/src/bin/dgx-serve-cuda.rs:134 (main)", "Most bytes of pixels one request's images may take together, at 3 bytes a pixel (4 GiB); over it, 400."),
    row("vision_min_pixels", int(1, BIG), "65536", E, "crates/server/src/vision.rs:62 (min_pixels)", "Smallest resized image in pixels (the preprocessor's min_pixels); smaller images are scaled up."),
    row("vision_max_aspect", float(1.0, 1e6), "200.0", E, "crates/server/src/vision.rs:68 (max_aspect_ratio)", "Largest accepted ratio of an image's long side to its short side."),
    row("vision_steps_per_round", int(1, 4), if dgx_shapes::IS_QWEN4 { "2" } else { "1" }, B, "crates/serving/src/bin/dgx-serve-cuda.rs (main)", "Steps of the vision tower queued beside each decode round while a picture is read. More steps read a picture sooner and slow running answers meanwhile. No effect while nothing decodes and no prompt is read. Default 2 on Qwen4 builds, 1 on the others."),
    // ── scheduler and admission ──
    row("lanes", int(1, 64), "8", B, "crates/serving/src/bin/dgx-serve-cuda.rs:107 (main)", "Concurrent sequences (at most MAX_LANES, 64)."),
    row("snapshots", int(0, MOST_SNAPSHOTS), if dgx_shapes::IS_MUSE { "32" } else { "16" }, B, "crates/serving/src/bin/dgx-serve-cuda.rs:108 (main)", "Prefix-cache snapshot slots: about 59 MB each on Qwen3.8, 33 MB on Qwen4, 126 MB on Muse. Default 32 on Muse builds, 16 on the others."),
    row("kv_tokens", int(0, MOST_KV_TOKENS), "600000", B, "crates/serving/src/bin/dgx-serve-cuda.rs:109 (main)", "KV page pool shared by the lanes, in tokens (at least one lane's context)."),
    row("pass_rows", int(dgx_sched::SNAP_EVERY as i64, BIG), if dgx_shapes::IS_MUSE { "2048" } else { "16384" }, B, "crates/serving/src/bin/dgx-serve-cuda.rs:115 (main)", "Most prompt rows in one layer-major prefill pass, at least 2048."),
    row("prefill_rows_per_round", int(0, BIG), if dgx_shapes::IS_QWEN4 { "65536" } else { "8192" }, B, "crates/serving/src/bin/dgx-serve-cuda.rs:113 (main)", "With prefill_first off: prefill row-layers per decode round. Default 65536 on Qwen4 builds, 8192 on Qwen3.8 (worker.rs SERVER_PREFILL_ROWS_PER_ROUND)."),
    row("prefill_first", Kind::Bool, if dgx_shapes::IS_QWEN4 || dgx_shapes::IS_MUSE { "false" } else { "true" }, B, "crates/serving/src/bin/dgx-serve-cuda.rs:114 (main)", "A prompt's passes run to their end while lanes decode; false interleaves them with rounds. Default false on Qwen4 and Muse builds (interleaved), true on Qwen3.8 (worker.rs SERVER_PREFILL_FIRST).").with_aliases(&[Alias { flag: "--prefill-interleave", value: Some("false") }]),
    row("pack_admission", Kind::Bool, "true", B, "crates/serving/src/bin/dgx-serve-cuda.rs:112 (main)", "Prefill prompts that arrive together in one packed pass (speculative rounds only)."),
    row("admit_window_ms", float(0.0, 1e12), "2", B, "crates/serving/src/bin/dgx-serve-cuda.rs:116 (main)", "With pack_admission: milliseconds to wait after an idle wake for the rest of a burst."),
    row("first_round_ahead", Kind::Bool, "false", B, "crates/serving/src/bin/dgx-serve-cuda.rs:122 (main)", "After a pass starts lanes, queue their first round before the next pass opens (speculative rounds only)."),
    row("prefill_quantum_ms", float(0.0, 1e6), if dgx_shapes::IS_MUSE { "500" } else { "0" }, B, "crates/serving/src/bin/dgx-serve-cuda.rs:131 (main)", "With prefill_first off: the GPU time in milliseconds of prefill enqueued between decode rounds, planned per piece from a per-layer cost model and corrected by measured piece times; a long prompt's QSA layers are cut between indexer selection groups to fit. 0: off (rows per round decide)."),
    row("reserve_max_new", int(0, BIG), "16384", E, "crates/sched/src/sched.rs:47 (reserve_max_new)", "Most new tokens admission reserves KV pages for at a time (min(max_tokens, this)); a lane past it renews by the same chunk when the pool covers it. At or above max_ctx every answer is reserved in full; printed in the kv reservation and kv renewal lines."),
    row("round_tokens", int(32, 65536), "32", E, "crates/sched/src/sched.rs:34 (round_tokens)", "Page margin ahead of a lane's known length, in tokens: two queued rounds of a draft; at least 32 and 2 x (draft depth + 1)."),
    row("default_lanes", int(1, 64), "6", E, "crates/sched/src/lane.rs:26 (default_lanes)", "Lanes of LaneTable::new / Scheduler::new (library default only; the server passes lanes)."),
    row("turn_cache", Kind::Bool, "true", E, "crates/serving/src/worker.rs:495 (run)", "Cache a finished turn's state as a completion for the conversation's next request.").existed(),
    row("prompt_snap", Kind::Bool, "false", E, "crates/serving/src/worker.rs:368 (prompt_snap_from_env)", "Cache each prompt's end state and turn on keep-turns eviction.").existed(),
    row("snap_retention", Kind::Str, "", E, "crates/serving/src/worker.rs:383 (retention_from_env)", "Snapshot retention: unset or \"\" the model's default (recent2 on every model: Qwen4 and Muse Glimmer builds since their first release, and Qwen3.8 builds since v1.1 (was lru)); lru least recently used; recent2 each session keeps its two newest snapshots, and sessions with a common beginning count as separate ones. When these fill every slot, a finished turn or a new prompt takes its own session's older one, or the one of another session that costs the fewest tokens to read again (long unused ones count as cheaper). Any other value fails at start.").existed().checked(check_snap_retention),
    row("decode_page_swap", Kind::Bool, "true", E, "crates/serving/src/worker.rs:404 (decode_page_swap_from_env)", "A prefill-written copy of a cached block replaces a page the decode kernels wrote, so restores match; false keeps the old."),
    row("health_clean_rounds", int(1, 1_000_000_000), "100", E, "crates/serving/src/worker.rs:419 (health_clean_rounds_from_env)", "After any worker reset, /health's body says degraded until this many rounds have finished with no device error; 1 to 1,000,000,000."),
    row("cache_insert_check", Kind::Bool, "true", E, "crates/serving/src/worker.rs:342 (insert_check_from_env)", "A finished turn's pages and snapshot are scanned for non-finite values before the prefix cache takes them; false inserts them all unchecked."),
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
    row("copy", Kind::Bool, if dgx_shapes::IS_MUSE { "false" } else { "true" }, E, "crates/engine/src/copy_index.rs:104 (CopyConfig::from_env)", "Copy drafts (n-gram continuations of the lane's own text) in speculative rounds; up to copy_max_lanes lanes.").existed(),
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
    row("kv_bf16", Kind::Bool, if dgx_shapes::IS_MUSE { "true" } else { "false" }, B, "crates/serving/src/bin/dgx-serve-cuda.rs:130 (main)", "Keep the target layers' KV cache in BF16 instead of FP8 (doubles its bytes per token)."),
    row("grid_stride", Kind::Bool, "true", E, "crates/engine/src/lib.rs:252 (Engine options)", "Grid-stride forward kernels.").existed(),
    row("hc_fuse", Kind::Bool, "true", E, "crates/engine/src/prefill.rs:486 (prefill)", "Fused hyper-connection kernels in prefill.").existed(),
    row("pf_topk", Kind::Str, "", E, "crates/engine/src/prefill.rs (pf_topk_choice)", "Prefill top-512 selector: unset or \"\" the default of the loaded kernels (sb for the Qwen models since v1.13; Muse Glimmer has no such selector); rc, the selector before v1.13; sb, the same selection in one pass; check (diagnostic: both, compared); any other value fails at load.").existed().checked(check_pf_topk),
    row("moe_w4a16", Kind::Str, "", E, "crates/moe/src/prefill.rs:308 (MoE prefill buffers)", "W4A16 MoE prefill: unset or \"\" the model's default (on for Qwen4 builds since 2026-12-14, off for Qwen3.8); 0/off/false/no off (W4A4, with option B where the pack has it); 1/on/true/yes on; warp the warp variant; any other value fails at load.").existed().checked(check_moe_w4a16),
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

/// Settings removed before any release shipped them, with the reason. `resolve` refuses each one by name on the
/// command line, in the config file and in the environment, so a setup that still sets one learns why, instead of
/// the value being ignored (an unknown `DGX_*` variable is otherwise not checked).
pub const RETIRED: &[(&str, &str)] = &[(
    "qwen4_unknown_effort",
    "removed in v1.1: Qwen4 now maps the OpenAI reasoning_effort names (none -> off, minimal -> low, medium -> high, \
     max -> xhigh) and answers any other value with HTTP 400 (SETTINGS.md). To start, delete --qwen4-unknown-effort \
     from the command line, qwen4_unknown_effort from the config file and DGX_QWEN4_UNKNOWN_EFFORT from the \
     environment; nothing replaces it",
)];

/// The refusal for a retired setting given as `how` (a flag, a config key or a variable), if `name` is one.
fn retired(name: &str, how: &str) -> Option<anyhow::Error> {
    RETIRED.iter().find(|(r, _)| *r == name).map(|(_, why)| anyhow!("{how}: the setting {name} was {why}"))
}

/// The flag that prints [`settings_json`] and exits. It must be the only argument: dgx-serve-cuda checks for it
/// before it reads the environment or a config file, so the output describes the table, never a resolved value.
pub const SETTINGS_JSON_FLAG: &str = "--settings-json";
/// The flag that prints what the start check asks of MemAvailable with image input, and exits before anything is loaded.
pub const CHECK_MEMORY_FLAG: &str = "--check-memory";

/// The version of [`settings_json`]'s layout. A reader refuses a version it does not know.
pub const SETTINGS_JSON_VERSION: u32 = 1;

/// The settings table as JSON, for tools that write config files (the `dgxer` recipe resolver): this build's
/// model family, every setting's name, type, bounds, default, variable, flags and documentation, and the retired
/// names. Read only: it touches no GPU state and no environment.
pub fn settings_json() -> String {
    use serde_json::{Value as J, json};
    let rows: Vec<J> = SETTINGS
        .iter()
        .map(|s| {
            let kind = match s.kind {
                Kind::Bool => json!({ "type": "bool" }),
                Kind::Presence => json!({ "type": "presence" }),
                Kind::Int { min, max } => json!({ "type": "int", "min": min, "max": max }),
                Kind::Float { min, max } => json!({ "type": "float", "min": min, "max": max }),
                Kind::Str => json!({ "type": "str", "checked": s.check.is_some() }),
                Kind::Enum(words) => json!({ "type": "enum", "values": words }),
            };
            let aliases: Vec<J> = s.aliases.iter().map(|a| json!({ "flag": a.flag, "value": a.value })).collect();
            json!({
                "name": s.name,
                "kind": kind,
                "default": s.default,
                "lands": match s.lands { Lands::Env => "env", Lands::Binary => "binary" },
                "env": env_name(s.name),
                "flag": flag_name(s.name),
                "aliases": aliases,
                "secret": s.secret,
                "doc": s.doc,
            })
        })
        .collect();
    let retired: Vec<&str> = RETIRED.iter().map(|(n, _)| *n).collect();
    let out = json!({
        "version": SETTINGS_JSON_VERSION,
        "family": dgx_shapes::MODEL,
        "settings": rows,
        "retired": retired,
    });
    serde_json::to_string_pretty(&out).expect("the settings table serializes") + "\n"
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
            // A row's own check first: its message says why a value is out of range (max_model_len and MAX_CTX).
            if let Some(f) = s.check {
                f(t).map_err(|e| format!("{}: {e}", s.name))?;
            }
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

/// Existing variables whose reader documents an empty value as unset: `resolve` accepts it for them.
const EMPTY_ENV_MEANS_UNSET: &[&str] = &["snap_retention", "pf_topk", "moe_w4a16", "round_soft_ms"];

/// Existing path variables that an empty value leaves unset, as if absent: v1's tools/prepare-weights.sh writes
/// `DGX_PLE_ROWS=` into an nvfp4 weights.env to clear a value an fp4local weights.env left in the shell, and the
/// readers (dgx_ple::table, dgx_model) have always treated empty as unset. Refusing it would stop v1 setups starting.
const EMPTY_ENV_IS_ABSENT: &[&str] = &["ple_rows", "checkpoint"];

/// The values a setting accepts, for an error message.
fn accepted(s: &Setting) -> String {
    match s.kind {
        Kind::Bool | Kind::Presence => "1, 0, true or false".to_string(),
        Kind::Int { min, max } if max == i64::MAX => format!("an integer, at least {min}"),
        Kind::Int { min, max } => format!("an integer, {min} to {max}"),
        Kind::Float { min, max } => format!("a number, {min} to {max}"),
        Kind::Enum(words) => words.join(", "),
        Kind::Str => "text; see SETTINGS.md".to_string(),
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
    /// `--check-memory` was given.
    pub check_memory: bool,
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
    let mut check_memory = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        i += 1;
        let (flag, inline) = match a.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
            _ => (a, None),
        };
        if flag == SETTINGS_JSON_FLAG {
            bail!("{SETTINGS_JSON_FLAG} takes no other argument");
        }
        if flag == "--print-config" && inline.is_none() {
            print = true;
            continue;
        }
        if flag == CHECK_MEMORY_FLAG && inline.is_none() {
            check_memory = true;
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
        let Some(f) = table.iter().find(|f| f.flag == flag) else {
            if let Some(e) = flag.strip_prefix("--").and_then(|n| retired(&n.replace('-', "_"), flag)) {
                return Err(e);
            }
            bail!("unknown argument {a}")
        };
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
                if let Some(e) = retired(&key, &format!("{}:{line}", p.display())) {
                    return Err(e);
                }
                bail!("{}:{line}: unknown setting {key:?} (dgx-serve-cuda --print-config lists every setting)", p.display())
            };
            let v = check_value(&SETTINGS[k], &value).map_err(|e| anyhow!("{}:{line}: {e}", p.display()))?;
            file[k] = Some((v, line));
        }
    }
    // A retired setting's variable, set to anything but empty, is refused like its flag and its config key.
    for (name, _) in RETIRED {
        let var = env_name(name);
        if env(&var).is_some_and(|v| !v.trim().is_empty()) {
            return Err(retired(name, &var).expect("a RETIRED name"));
        }
    }
    // 3. Each setting: command line, environment, file, default.
    let mut values = Vec::with_capacity(n);
    for (k, s) in SETTINGS.iter().enumerate() {
        let var = env_name(s.name);
        // An existing variable counts when set at all (an empty value is checked below); a new one only when it is
        // not empty, as dgx_model::env_setting reads it.
        let from_env = env(&var)
            .filter(|v| !v.trim().is_empty() || (s.env_existed && !EMPTY_ENV_IS_ABSENT.contains(&s.name)));
        let value = if let Some((text, flag)) = cli[k].take() {
            Value { text, source: Source::Cli(flag) }
        } else if let Some(v) = from_env {
            if s.env_existed && v.trim().is_empty() && !EMPTY_ENV_MEANS_UNSET.contains(&s.name) {
                bail!("{var}: is set but empty; unset it, or give a value ({})", accepted(s));
            }
            let checked = check_value(s, &v).map_err(|e| anyhow!("{var}: {e} (accepted: {})", accepted(s)))?;
            // An existing variable keeps the text it was given (the startup line and --print-config show it as before).
            let text = if s.env_existed { v } else { checked };
            Value { text, source: Source::Env }
        } else if let Some((text, line)) = file[k].take() {
            Value { text, source: Source::File { path: path.clone().unwrap_or_default(), line } }
        } else {
            Value { text: s.default.to_string(), source: Source::Default }
        };
        values.push(value);
    }
    let r = Resolved { values, file: path, print, check_memory };
    let (num, den): (u32, u32) = (r.parse("copy_proven_num")?, r.parse("copy_proven_den")?);
    if num > den {
        bail!("copy_proven_num ({num}) must not exceed copy_proven_den ({den}): a fraction above 1 proves no copy");
    }
    // The PLE row cache must have the sets and ways the reader accepts (dgx_ple::cache::geometry_error): a cache of
    // 0 bytes or a few slots is one the old rounding turned into a single slot, which the reader could not serve.
    // The slot size depends on the table's format, which is not known here: the smallest slot is used, so a
    // setting the reader would accept is never refused; PleReader::start checks the real one.
    let (bytes, ways): (usize, usize) = (r.parse("ple_cache_bytes")?, r.parse("ple_cache_ways")?);
    if let Some(why) = dgx_ple::cache::geometry_error(bytes, ways, dgx_ple::cache::MIN_SLOT_BYTES) {
        bail!("ple_cache_bytes={bytes} with ple_cache_ways={ways}: {why}");
    }
    Ok(r)
}

/// The `qwen4_dense_precision` check at startup, before the pack is read. `fp8` is the default. `bf16` serves a
/// native BF16 dense pack (`weights cold --dense-bf16-native`); [`check_dense_pack`] refuses a pack of the other
/// format once its manifest is read. A Qwen3.8 build ignores the setting, as it ignores every other `qwen4_`
/// setting. The value itself is already checked as an enum by `resolve`.
pub fn check_qwen4_dense_precision(value: &str, _is_qwen4: bool) -> Result<(), String> {
    match value {
        "fp8" | "bf16" => Ok(()),
        other => Err(format!("qwen4_dense_precision must be fp8 or bf16, not {other:?}")),
    }
}

/// The pack check, once the pack's manifest is read: on a Qwen4 build the pack's dense format must be the
/// `qwen4_dense_precision` setting's. `pack_bf16`: the pack holds native BF16 dense weights
/// (`dgx_loader::Manifest::dense_bf16`). A Qwen3.8 build serves the pack it is given.
pub fn check_dense_pack(value: &str, is_qwen4: bool, pack_bf16: bool) -> Result<(), String> {
    match (is_qwen4, value, pack_bf16) {
        (true, "bf16", false) => Err(
            "qwen4_dense_precision=bf16 needs a native BF16 dense pack (weights cold --dense-bf16-native); this pack's dense weights are FP8"
                .to_string(),
        ),
        (true, "fp8", true) => Err("this pack's dense weights are native BF16: serve it with qwen4_dense_precision=bf16, or use an FP8 pack".to_string()),
        _ => Ok(()),
    }
}

/// A Qwen model has no drafter of its own files: its drafts come from its own weights. Refused at startup, so that nobody believes that the files are in use.
pub fn check_no_drafter(cfg: &Resolved) -> anyhow::Result<()> {
    match ["drafter_checkpoint", "drafter_packed"].into_iter().find(|n| !cfg.str(n).is_empty()) {
        Some(name) => Err(anyhow!("{name} = {}: only Muse Glimmer has a drafter with files of its own; leave it unset", cfg.str(name))),
        None => Ok(()),
    }
}

/// The most drafts of a round that Muse Glimmer's drafter gives: 15 places behind the last token.
const MUSE_DRAFTS: u32 = 15;

/// The most sessions that the drafter serves at once, and the most prompt rows of one pass.
const MUSE_DRAFTER_LANES: usize = 8;
const MUSE_PASS_ROWS: usize = 4096;
/// Most saved states of a Muse server. They take more memory than a DGX Spark has, so the check of the memory refuses
/// even fewer.
const MUSE_SNAPSHOTS: usize = 1024;

/// What a Muse Glimmer server cannot do, asked for by name: refused at startup, before anything is loaded, with the
/// reason. The other settings of drafts and of the n-gram table have no effect there.
pub fn check_muse(cfg: &Resolved) -> anyhow::Result<()> {
    let no = |name: &str, why: &str| Err(anyhow!("{name} = {}: Muse Glimmer {why}", cfg.str(name)));
    if cfg.flag("copy") {
        return no("copy", "has no copy drafts; leave copy off");
    }
    if !cfg.flag("kv_bf16") {
        return no("kv_bf16", "keeps its keys and values in BF16 only; leave kv_bf16 on");
    }
    // One of the two files alone is refused where they are read (crates/muse/src/load.rs).
    let drafter = ["drafter_checkpoint", "drafter_packed"].into_iter().any(|n| !cfg.str(n).is_empty());
    match cfg.opt::<u32>("fixed_depth")?.unwrap_or(0) {
        0 => {}
        _ if !drafter => return no("fixed_depth", "drafts only with drafter_checkpoint and drafter_packed; set both, or leave it unset"),
        d if d > MUSE_DRAFTS => return no("fixed_depth", &format!("has a drafter that gives at most {MUSE_DRAFTS} drafts")),
        _ => {}
    }
    if cfg.opt::<u32>("batch_depth")?.is_some_and(|d| d > 0) {
        return no("batch_depth", "drafts equally deep for one lane and for several; leave it unset");
    }
    for name in ["conf_stop", "batch_conf_stop", "cum_stop"] {
        if cfg.opt::<f32>(name)?.is_some_and(|p| p > 0.0) {
            return no(name, "gets all drafts of a round at once, so there are none that it could stop; leave it unset");
        }
    }
    if drafter && !cfg.flag("spec") {
        return no("spec", "drafts only in shared rounds; leave spec on, or unset drafter_checkpoint and drafter_packed");
    }
    if drafter && cfg.parse::<usize>("lanes")? > MUSE_DRAFTER_LANES {
        return no("lanes", &format!("has a drafter for at most {MUSE_DRAFTER_LANES} lanes; set lanes to {MUSE_DRAFTER_LANES} or less, or unset drafter_checkpoint and drafter_packed"));
    }
    if cfg.parse::<usize>("pass_rows")? > MUSE_PASS_ROWS {
        return no("pass_rows", &format!("reads at most {MUSE_PASS_ROWS} rows of a prompt in one pass; set {MUSE_PASS_ROWS} or less"));
    }
    if cfg.parse::<usize>("snapshots")? > MUSE_SNAPSHOTS {
        return no("snapshots", &format!("takes about 126 MB for each saved state; set {MUSE_SNAPSHOTS} or less"));
    }
    let most = dgx_spec::round::EXACT_ROWS;
    if cfg.flag("spec") && cfg.parse::<usize>("lanes")? > most {
        return no("lanes", &format!("decodes at most {most} lanes together"));
    }
    Ok(())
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
    /// the command line, and the checked environment values of existing boolean and presence-tested variables
    /// (so a reader that tests `!= "0"` or only whether the variable is set sees what `false` means); never a
    /// default, and no other environment value.
    pub fn env_writes(&self) -> Vec<(String, Option<String>)> {
        SETTINGS
            .iter()
            .zip(&self.values)
            .filter(|(s, v)| {
                s.lands == Lands::Env
                    && (matches!(v.source, Source::Cli(_) | Source::File { .. })
                        || (v.source == Source::Env && s.env_existed && matches!(s.kind, Kind::Bool | Kind::Presence)))
            })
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
/// The error names the line and the setting, not the value.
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
            return Err(format!("line {n}: what stands before the = is not a setting name (lowercase letters, digits and _)"));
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
                    Some(_) => return Err("a backslash stands only before \", \\, n, t or r".to_string()),
                    None => return Err("unterminated string".to_string()),
                },
                Some(c) => s.push(c),
            }
        }
        let rest = chars.as_str().trim();
        if !rest.is_empty() && !rest.starts_with('#') {
            return Err("something stands after the string".to_string());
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
        return Err("not a number, true or false; a string needs double quotes".to_string());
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
        // Added for Muse Glimmer (v1.13): new; no earlier value.
        ("drafter_checkpoint", ""),
        ("drafter_packed", ""),
        // Added for Qwen4: before these settings the files were always the checkpoint directory's.
        ("chat_template", ""),
        ("tokenizer", ""),
        // Added for Qwen4: new. Before it a Qwen4 chat
        // request with neither reasoning_effort nor enable_thinking got off (the server default enable_thinking false).
        ("qwen4_default_effort", "high"),
        // Added for the NVIDIA checkpoint: new. fp8 is what the Qwen4 pack always did with its BF16 dense weights.
        ("qwen4_dense_precision", "fp8"),
        ("max_model_len", "262144"),
        ("api_key", ""),
        ("api_key_file", ""),
        ("allowed_hosts", ""),
        ("max_body_bytes", "67108864"),
        ("retry_after_s", "5"),
        ("sse_ping_s", "10"),
        // Added for stream budgeting: new; before it a stream had no budget (0).
        ("stream_budget_bytes", "16777216"),
        ("max_waiting", "256"),
        ("queue_timeout_s", "0"),
        ("vision", "false"),
        ("vision_max_image_pixels", if dgx_shapes::IS_MUSE { "3211264" } else { "16777216" }),
        ("vision_max_decoded_bytes", "4294967296"),
        ("vision_min_pixels", "65536"),
        ("vision_max_aspect", "200.0"),
        // Added for v1.12: new. Before it the tower always queued one step beside a round.
        // Since v1.13 two steps on Qwen4.
        ("vision_steps_per_round", if dgx_shapes::IS_QWEN4 { "2" } else { "1" }),
        ("lanes", "8"),
        // Muse (v1.13): eight long sessions need two slots each, and as many again for shared beginnings.
        ("snapshots", if dgx_shapes::IS_MUSE { "32" } else { "16" }),
        ("kv_tokens", "600000"),
        // Muse Glimmer (v1.13): its own values for pass_rows, copy and kv_bf16, new with the model.
        ("pass_rows", if dgx_shapes::IS_MUSE { "2048" } else { "16384" }),
        // Until v1.1 both models prefilled first with 8192 rows per round. Since v1.1 Qwen4 builds interleave at 65536.
        // Qwen3.8 keeps the old values.
        ("prefill_rows_per_round", if dgx_shapes::IS_QWEN4 { "65536" } else { "8192" }),
        // Muse interleaves by time, see prefill_quantum_ms.
        ("prefill_first", if dgx_shapes::IS_QWEN4 || dgx_shapes::IS_MUSE { "false" } else { "true" }),
        ("pack_admission", "true"),
        ("admit_window_ms", "2"),
        // Added for first-round-ahead (12-15): new, off; no earlier value.
        ("first_round_ahead", "false"),
        // Added for the prefill quantum: new, off; no earlier value.
        ("prefill_quantum_ms", if dgx_shapes::IS_MUSE { "500" } else { "0" }),
        ("reserve_max_new", "16384"),
        ("round_tokens", "32"),
        ("default_lanes", "6"),
        ("turn_cache", "true"),
        ("prompt_snap", "false"),
        // DGX_SNAP_RETENTION existed without a row; unset was always the default. Earlier, unset meant lru on
        // both models; since then it is the model's default (recent2 on Qwen4; recent2 on Qwen3.8 too
        // since v1.1).
        ("snap_retention", ""),
        // Added for the decode page swap (12-15): new, on. Before it the cache always kept the first page (false).
        ("decode_page_swap", "true"),
        // Added for v1.1: new; no earlier value.
        ("health_clean_rounds", "100"),
        // Added for v1.1 (12-15): new, on. Before it every finished turn was cached unchecked (false).
        ("cache_insert_check", "true"),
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
        ("copy", if dgx_shapes::IS_MUSE { "false" } else { "true" }),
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
        ("kv_bf16", if dgx_shapes::IS_MUSE { "true" } else { "false" }),
        ("grid_stride", "true"),
        ("hc_fuse", "true"),
        ("pf_topk", ""),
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

    /// A PLE cache the reader cannot serve (0 bytes, one slot, direct-mapped, a handful of sets) stops the server at
    /// start with a message that names both settings, from the command line, the environment and the config file.
    #[test]
    fn ple_cache_geometry_that_cannot_hold_a_token_is_rejected() {
        let why = |a: &[&str], env: &[(&str, &str)], file: Option<&str>| run(a, env, file).err().map(|e| e.to_string());
        let e = why(&["--ple-cache-bytes", "0", "--ple-cache-ways", "1"], &[], None).expect("0 bytes, 1 way is refused");
        assert!(e.contains("ple_cache_bytes=0") && e.contains("ple_cache_ways=1"), "{e}");
        assert!(e.contains("need at least 1 sets"), "{e}");
        // Small ways are slow, not wrong: the overflow region keeps them correct.
        for ways in ["1", "2", "3"] {
            assert!(why(&["--ple-cache-ways", ways], &[], None).is_none(), "{ways} ways");
        }
        // Fewer bytes than one set: the floor is MIN_SETS sets of the smallest slot.
        let (sets, slot) = (dgx_ple::cache::MIN_SETS, dgx_ple::cache::MIN_SLOT_BYTES);
        let floor = (sets * 16 * slot).to_string();
        let below = (sets * 16 * slot - 1).to_string();
        assert!(why(&["--ple-cache-bytes", floor.as_str()], &[], None).is_none(), "the floor itself is accepted");
        let e = why(&["--ple-cache-bytes", below.as_str()], &[], None).expect("one byte below the floor is refused");
        assert!(e.contains("at least") && e.contains(&format!("{}", sets * 16 * slot)), "{e}");
        // The same check applies to the other two sources.
        assert!(why(&[], &[("DGX_PLE_CACHE_BYTES", "0")], None).is_some(), "environment");
        assert!(why(&["--config", "ple.toml"], &[], Some("ple_cache_bytes = 0\n")).is_some(), "config file");
        assert!(why(&[], &[], None).is_none(), "the defaults pass");
    }

    /// Each thing that a Muse server cannot do is refused by its setting's name and with a reason, from the command line,
    /// the environment and the file. The values that it does have are accepted when they are given by name.
    #[test]
    fn a_muse_server_refuses_what_it_cannot_do() {
        const OWN: [&str; 2] = ["--no-copy", "--kv-bf16"]; // the defaults of a Muse build, given by name for the others
        let see = |more: &[&str], env: &[(&str, &str)], file: Option<&str>| {
            let mut a: Vec<&str> = OWN.iter().copied().filter(|o| !more.contains(&o.replace("--no-", "--").as_str()) && !more.contains(&o.replace("--", "--no-").as_str())).collect();
            a.extend(more);
            // A Qwen build's own default is above Muse's limit.
            if !more.contains(&"--pass-rows") {
                a.extend(["--pass-rows", "2048"]);
            }
            check_muse(&run(&a, env, file).unwrap()).map_err(|e| e.to_string())
        };
        assert_eq!(see(&[], &[], None), Ok(()));
        assert_eq!(see(&["--fixed-depth", "0", "--batch-depth", "0", "--cum-stop", "0", "--lanes", "32", "--no-vision"], &[], None), Ok(()));
        assert_eq!(see(&["--vision"], &[], None), Ok(()));
        for d in ["0", "1", "15"] {
            assert_eq!(see(&["--fixed-depth", d, "--drafter-checkpoint", "/d", "--drafter-packed", "/d.dgxw"], &[], None), Ok(()), "with a drafter");
        }
        assert_eq!(see(&["--lanes", "8", "--pass-rows", "4096", "--drafter-checkpoint", "/d", "--drafter-packed", "/d.dgxw"], &[], None), Ok(()), "both limits themselves");
        #[cfg(dgx_muse)]
        {
            assert_eq!(MUSE_DRAFTS, dgx_engine::round_forward::DRAFTER_DEPTH);
            assert_eq!((MUSE_DRAFTER_LANES, MUSE_PASS_ROWS), (dgx_kernels::muse::draft::LANES, dgx_kernels::muse::GEMM_ROWS));
        }
        assert_eq!(see(&["--no-spec", "--lanes", "33"], &[], None), Ok(()), "without shared rounds");
        for (a, name) in [
            (&["--copy"][..], "copy = true"),
            (&["--no-kv-bf16"], "kv_bf16 = false"),
            (&["--fixed-depth", "1"], "fixed_depth = 1"),
            (&["--fixed-depth", "16", "--drafter-checkpoint", "/d", "--drafter-packed", "/d.dgxw"], "fixed_depth = 16"),
            (&["--no-spec", "--drafter-checkpoint", "/d", "--drafter-packed", "/d.dgxw"], "spec = false"),
            (&["--conf-stop", "0.5"], "conf_stop = 0.5"),
            (&["--batch-conf-stop", "0.5"], "batch_conf_stop = 0.5"),
            (&["--batch-depth", "3"], "batch_depth = 3"),
            (&["--cum-stop", "0.5"], "cum_stop = 0.5"),
            (&["--lanes", "33"], "lanes = 33"),
            (&["--lanes", "9", "--drafter-checkpoint", "/d", "--drafter-packed", "/d.dgxw"], "lanes = 9"),
            (&["--lanes", "9", "--fixed-depth", "0", "--drafter-checkpoint", "/d", "--drafter-packed", "/d.dgxw"], "lanes = 9"),
            (&["--pass-rows", "4097"], "pass_rows = 4097"),
            (&["--snapshots", "1025"], "snapshots = 1025"),
            (&["--snapshots", "65536"], "snapshots = 65536"),
        ] {
            let e = see(a, &[], None).expect_err(name);
            assert!(e.starts_with(name) && e.contains("Muse Glimmer"), "{a:?}: {e}");
        }
        assert!(see(&[], &[("DGX_FIXED_DEPTH", "8")], None).is_err(), "environment");
        assert!(see(&["--config", "muse.toml"], &[], Some("batch_depth = 8\n")).is_err(), "config file");
        if dgx_shapes::IS_MUSE {
            assert!(check_muse(&run(&[], &[], None).unwrap()).is_ok(), "a Muse build's own defaults");
        }
    }

    /// A pool or a number of saved states beyond every machine is refused with the setting's name and its limit, from each
    /// source. The limit itself passes here: the check of the memory then speaks.
    #[test]
    fn a_pool_beyond_every_machine_is_refused() {
        for (name, flag, most) in [("kv_tokens", "--kv-tokens", MOST_KV_TOKENS), ("snapshots", "--snapshots", MOST_SNAPSHOTS)] {
            let line = |v: i64| format!("{name} = {v}\n");
            let var = env_name(name);
            assert_eq!(run(&[flag, &most.to_string()], &[], None).unwrap().str(name), most.to_string());
            for over in [most + 1, 18_014_398_509_481_984, i64::MAX] {
                let v = over.to_string();
                for e in [run(&[flag, &v], &[], None), run(&[], &[(var.as_str(), v.as_str())], None), run(&["--config", "/c.toml"], &[], Some(&line(over)))] {
                    let e = format!("{:#}", e.err().unwrap_or_else(|| panic!("{name} = {over} is accepted")));
                    assert!(e.contains(&format!("{name}: {over} is outside 0 to {most}")), "{e}");
                }
            }
        }
        // A page is 64 tokens; the page tables hold a page's number plus one as an i32.
        assert!(MOST_KV_TOKENS / 64 < i64::from(i32::MAX));
    }

    /// The drafter's files are refused by name where no drafter reads them, from each source; unset and empty are the same.
    #[test]
    fn a_qwen_server_refuses_the_drafters_files() {
        let see = |a: &[&str], env: &[(&str, &str)], file: Option<&str>| check_no_drafter(&run(a, env, file).unwrap()).map_err(|e| e.to_string());
        assert_eq!(see(&[], &[], None), Ok(()));
        assert_eq!(see(&["--drafter-packed", ""], &[], None), Ok(()));
        for e in [
            see(&["--drafter-packed", "/d.dgxw"], &[], None),
            see(&[], &[("DGX_DRAFTER_PACKED", "/d.dgxw")], None),
            see(&["--config", "/c.toml"], &[], Some("drafter_packed = \"/d.dgxw\"")),
        ] {
            assert!(e.as_ref().is_err_and(|e| e.starts_with("drafter_packed = /d.dgxw: only Muse Glimmer")), "{e:?}");
        }
        assert!(see(&["--drafter-checkpoint", "/d"], &[], None).unwrap_err().starts_with("drafter_checkpoint = /d:"));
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
        assert_eq!(d("stream_budget_bytes"), dgx_server::stream_budget::DEFAULT_STREAM_BUDGET_BYTES.to_string());
        assert_eq!(d("qwen4_default_effort"), dgx_server::api::DefaultEffort::default().as_str());
        assert_eq!(d("max_body_bytes"), dgx_server::api::DEFAULT_MAX_BODY_BYTES.to_string());
        assert_eq!(d("max_waiting"), dgx_server::engine::QueueLimits::default().max_waiting.to_string());
        assert_eq!(d("vision_min_pixels"), dgx_server::vision::MIN_PIXELS.to_string());
        assert_eq!(f("vision_max_aspect"), dgx_server::vision::MAX_ASPECT_RATIO);
        // Muse Glimmer: 4,096 cells of 28 by 28 pixels, the most that its image processor makes.
        let pixels = if dgx_shapes::IS_MUSE { 4096 * 28 * 28 } else { dgx_server::vision::DEFAULT_MAX_IMAGE_PIXELS };
        assert_eq!(d("vision_max_image_pixels"), pixels.to_string());
        assert_eq!(d("vision_max_decoded_bytes"), dgx_server::vision::DEFAULT_MAX_DECODED_BYTES.to_string());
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
        // The Muse server reads neither: it has no copy drafts, and passes of its own size.
        assert_eq!(d("copy"), (c.enabled && !dgx_shapes::IS_MUSE).to_string());
        assert_eq!(d("copy_match"), c.k.to_string());
        assert_eq!(d("copy_width"), format!("{},{}", c.width, c.max_width));
        assert_eq!(d("copy_buckets_log2"), c.nb_log2.to_string());
        assert_eq!(d("copy_c_min"), c.c_min.to_string());
        assert_eq!(d("copy_max_lanes"), dgx_engine::copy_index::COPY_LANES_DEFAULT.to_string());
        let w = crate::WorkerConfig::default();
        // The server's prefill mode (worker.rs SERVER_PREFILL_*), not WorkerConfig::default (the library default,
        // prefill first with 8192 on both models).
        assert_eq!(d("prefill_rows_per_round"), crate::worker::SERVER_PREFILL_ROWS_PER_ROUND.to_string());
        assert_eq!(d("prefill_first"), crate::worker::SERVER_PREFILL_FIRST.to_string());
        assert_eq!(d("prefill_quantum_ms"), crate::worker::SERVER_PREFILL_QUANTUM_MS);
        assert_eq!((w.prefill_first, w.prefill_rows_per_round), (true, 8192), "the library default is unchanged");
        assert_eq!(d("first_round_ahead"), w.first_round_ahead.to_string());
        assert_eq!(d("vision_steps_per_round"), w.vision_steps_per_round.to_string());
        // Every model by its name, in each build: a change for one moves no other.
        use dgx_shapes::Family::{Muse, Qwen4, Qwen38};
        assert_eq!([Qwen4, Qwen38, Muse].map(crate::worker::vision_steps_default), [2, 1, 1]);
        assert_eq!(d("pass_rows"), if dgx_shapes::IS_MUSE { "2048".to_string() } else { w.pass_rows.to_string() });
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
                "--vision-max-image-pixels", "1000000", "--vision-max-decoded-bytes", "2000000",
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
            ("vision_max_decoded_bytes", "2000000"),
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

    /// v1.1 effort table: qwen4_unknown_effort is gone from the table, and a setup that still
    /// sets it is refused with the reason on every path, not ignored.
    #[test]
    fn retired_qwen4_unknown_effort_is_refused_everywhere() {
        assert!(find("qwen4_unknown_effort").is_none());
        let why = |e: anyhow::Error| e.to_string();
        let e = why(run(&["--qwen4-unknown-effort", "refuse"], &[], None).unwrap_err());
        assert!(e.starts_with("--qwen4-unknown-effort: the setting qwen4_unknown_effort was removed in v1.1") && e.contains("HTTP 400"), "{e}");
        // The refusal says what to delete, on every path, so an upgraded deployment can be fixed from the message.
        assert!(e.contains("To start, delete --qwen4-unknown-effort") && e.contains("DGX_QWEN4_UNKNOWN_EFFORT") && e.ends_with("nothing replaces it"), "{e}");
        let e = why(run(&["--qwen4-unknown-effort=default"], &[], None).unwrap_err());
        assert!(e.contains("qwen4_unknown_effort was removed in v1.1"), "{e}");
        let e = why(run(&["--config", "/c.toml"], &[], Some("lanes = 8\nqwen4_unknown_effort = \"default\"\n")).unwrap_err());
        assert!(e.starts_with("/c.toml:2: the setting qwen4_unknown_effort was removed in v1.1"), "{e}");
        let e = why(run(&[], &[("DGX_QWEN4_UNKNOWN_EFFORT", "default")], None).unwrap_err());
        assert!(e.starts_with("DGX_QWEN4_UNKNOWN_EFFORT: the setting qwen4_unknown_effort was removed in v1.1"), "{e}");
        // An empty variable is absent, as for every new setting.
        assert!(run(&[], &[("DGX_QWEN4_UNKNOWN_EFFORT", "")], None).is_ok());
        // Every retired name is out of the table.
        for (name, _) in RETIRED {
            assert!(find(name).is_none(), "{name} is both retired and a setting");
        }
    }

    #[test]
    fn values_are_checked() {
        assert!(run(&["--lanes", "65"], &[], None).is_err());
        assert!(run(&["--vision-steps-per-round", "4"], &[], None).is_ok());
        for bad in ["0", "5", "1.5"] {
            assert!(run(&["--vision-steps-per-round", bad], &[], None).is_err(), "{bad}");
        }
        // The first pass of a longer prompt ends at a multiple of this, so a smaller one could read nothing.
        assert!(run(&["--pass-rows", "2047"], &[], None).is_err());
        assert!(run(&["--pass-rows", "2048"], &[], None).is_ok());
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
        // A new variable and an existing one are checked alike (see existing_variables_are_checked).
        assert!(run(&[], &[("DGX_LANES", "many")], None).is_err());
        assert!(run(&[], &[("DGX_COPY_FIRST", "abc")], None).is_err());
        assert!(run(&[], &[("DGX_TURN_CACHE", "yes")], None).is_err());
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

    /// moe_w4a16 takes the reader's values (dgx_moe::prefill::w4a16_from) from the command line and a file, and
    /// refuses any other value, naming it (the environment value too: existing_variables_are_checked).
    #[test]
    fn moe_w4a16_takes_the_readers_values() {
        for v in ["0", "off", "false", "no", "1", "on", "true", "yes", "warp"] {
            let r = run(&["--moe-w4a16", v], &[], None).unwrap();
            assert_eq!(r.str("moe_w4a16"), v);
            let r = run(&["--config", "/c"], &[], Some(format!("moe_w4a16 = \"{v}\"\n").as_str())).unwrap();
            assert_eq!(r.str("moe_w4a16"), v);
        }
        let e = run(&["--moe-w4a16", "maybe"], &[], None).unwrap_err().to_string();
        assert!(e.contains("DGX_MOE_W4A16") && e.contains("\"maybe\""), "{e}");
        assert!(run(&["--config", "/c"], &[], Some("moe_w4a16 = \"OFF\"\n")).is_err());
    }

    /// The settings whose variable existed before the table.
    fn existed() -> impl Iterator<Item = &'static Setting> {
        SETTINGS.iter().filter(|s| s.env_existed)
    }

    /// A malformed value of an existing variable stops `resolve`, and the error names the variable. One
    /// presence-tested switch, one flag read as `!= "0"`, an integer, a number, an enum and strings with a check.
    #[test]
    fn existing_variables_are_checked() {
        for (var, bad) in [
            ("DGX_MOE_RESIDUAL", "maybe"),
            ("DGX_PLE_HISTORY_COPY", "off"),
            ("DGX_TURN_CACHE", "false-ish"),
            ("DGX_COPY", "2"),
            ("DGX_MAX_BODY_BYTES", "lots"),
            ("DGX_MAX_BODY_BYTES", "0"),
            ("DGX_MAX_WAITING", "-1"),
            ("DGX_COPY_FIRST", "abc"),
            ("DGX_COPY_FIRST", "300"),
            ("DGX_COPY_SHADOW_MIN_LEN", "x"),
            ("DGX_ROUND_SOFT_MS", "fast"),
            ("DGX_ROUND_SOFT_ROWS", "many"),
            ("DGX_QUEUE_TIMEOUT_S", "nan"),
            ("DGX_ROUND_ROWS", "56"),
            ("DGX_PF_TOPK", "fast"),
            ("DGX_LANE_CAP", "3,8"),
            ("DGX_LANE_CAP", ""),
            ("DGX_COPY_WIDTH", "wide"),
            ("DGX_SNAP_RETENTION", "fifo"),
            ("DGX_MOE_W4A16", "maybe"),
        ] {
            let e = run(&[], &[(var, bad)], None).expect_err(&format!("{var}={bad:?} must be refused")).to_string();
            assert!(e.contains(var), "{var}={bad:?}: the error must name the variable: {e}");
        }
        let e = run(&[], &[("DGX_MOE_RESIDUAL", "maybe")], None).unwrap_err().to_string();
        assert!(e.contains("1, 0, true or false"), "the error lists the accepted values: {e}");
        // A bad environment value that the command line overrides never reaches a reader.
        assert!(run(&["--copy-first", "15"], &[("DGX_COPY_FIRST", "abc")], None).is_ok());
    }

    /// v1's nvfp4 weights.env (tools/prepare-weights.sh) sets `DGX_PLE_ROWS=` to clear a stale value: an empty
    /// path variable is accepted and counts as unset, so a v1 setup still starts.
    #[test]
    fn empty_path_variables_count_as_unset() {
        for var in ["DGX_PLE_ROWS", "DGX_CHECKPOINT"] {
            for v in ["", " "] {
                let r = run(&[], &[(var, v)], None).unwrap_or_else(|e| panic!("{var}={v:?} must start: {e}"));
                let name = if var == "DGX_PLE_ROWS" { "ple_rows" } else { "checkpoint" };
                assert!(!matches!(r.value(name).source, Source::Env), "{var}={v:?} counts as unset");
            }
        }
    }

    /// A presence-tested switch is no longer turned on by `0` or `false`, and the other switches (read as
    /// `!= "0"`) are turned off by `false` as well as `0`: the environment is rewritten to what each reader needs.
    #[test]
    fn false_means_off_for_existing_switches() {
        let w = |var: &str, v: &str| -> Option<Option<String>> {
            let r = run(&[], &[(var, v)], None).unwrap();
            r.env_writes().into_iter().find(|(k, _)| k == var).map(|(_, t)| t)
        };
        for var in ["DGX_MOE_RESIDUAL", "DGX_MOE_STATIC_SCALE", "DGX_PLE_HISTORY_COPY"] {
            assert_eq!(w(var, "0"), Some(None), "{var}=0 removes the presence-tested variable");
            assert_eq!(w(var, "false"), Some(None), "{var}=false removes it");
            assert_eq!(w(var, "1"), Some(Some("1".to_string())), "{var}=1 keeps it on");
            assert_eq!(w(var, "true"), Some(Some("1".to_string())), "{var}=true sets 1");
        }
        for var in ["DGX_TURN_CACHE", "DGX_COPY", "DGX_GRID_STRIDE", "DGX_HC_FUSE", "DGX_PROMPT_SNAP"] {
            assert_eq!(w(var, "false"), Some(Some("0".to_string())), "{var}=false is written as 0");
            assert_eq!(w(var, "0"), Some(Some("0".to_string())), "{var}=0 stays 0");
            assert_eq!(w(var, "true"), Some(Some("1".to_string())), "{var}=true is written as 1");
        }
        // Unset: nothing is written (a default is never written).
        assert!(run(&[], &[], None).unwrap().env_writes().is_empty());
        // Numbers and words are not rewritten.
        assert!(run(&[], &[("DGX_COPY_FIRST", "15"), ("DGX_PF_TOPK", "sb")], None).unwrap().env_writes().is_empty());
    }

    /// Every existing setting still resolves, from the environment, to its default and to each good value its
    /// kind (or reader) accepts, with the same text.
    #[test]
    fn existing_variables_keep_their_defaults_and_good_values() {
        let mut n = 0;
        for s in existed() {
            let var = env_name(s.name);
            let mut good: Vec<String> = match s.kind {
                Kind::Bool | Kind::Presence => ["0", "1", "true", "false"].map(String::from).to_vec(),
                Kind::Int { min, max } => vec![min.to_string(), max.min(1_000_000).to_string()],
                Kind::Float { min, max } => vec![min.to_string(), max.min(1000.0).to_string()],
                Kind::Enum(words) => words.iter().map(|w| w.to_string()).collect(),
                Kind::Str => match s.name {
                    "lane_cap" => ["off", "on", "3,8,2.0"].map(String::from).to_vec(),
                    "copy_width" => ["15", "15,31"].map(String::from).to_vec(),
                    "snap_retention" => ["", "lru", "recent2"].map(String::from).to_vec(),
                    "pf_topk" => ["", "rc", "sb", "check"].map(String::from).to_vec(),
                    "moe_w4a16" => ["", "0", "off", "false", "no", "1", "on", "true", "yes", "warp"].map(String::from).to_vec(),
                    _ => vec!["/some/path".to_string()],
                },
            };
            if !s.default.is_empty() {
                good.push(s.default.to_string());
            }
            for v in &good {
                let r = run(&[], &[(var.as_str(), v.as_str())], None).unwrap_or_else(|e| panic!("{var}={v:?}: {e}"));
                assert_eq!(r.value(s.name).source, Source::Env, "{var}={v:?}");
                if !matches!(s.kind, Kind::Bool | Kind::Presence) {
                    assert_eq!(r.str(s.name).trim(), v.trim(), "{var}={v:?} resolves unchanged");
                }
                n += 1;
            }
            // Unset: the default, from Source::Default.
            let r = run(&[], &[], None).unwrap();
            assert_eq!((r.str(s.name), &r.value(s.name).source), (s.default, &Source::Default), "{var}");
        }
        assert!(n >= 100, "the loop covered the table ({n} values)");
        assert!(existed().count() >= 29);
    }

    #[test]
    fn print_config_lists_every_setting_and_hides_the_key() {
        // The other value than the build's default.
        let copy = if dgx_shapes::IS_MUSE { "1" } else { "0" };
        let r = run(&["--print-config", "--api-key", "s3cret", "--lanes", "64"], &[("DGX_COPY", copy)], None).unwrap();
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
        assert!(!line.contains("s3cret") && line.contains("api_key=<set>") && line.contains("lanes=64") && line.contains(&format!("copy={copy}")), "{line}");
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
        // An error names the line and the setting.
        for (line, says) in [
            ("model = zebra", "line 2: model: "), ("model = 'zebra'", "line 2: model: "), ("model = \"zebra", "line 2: model: "), ("model = \"x\" zebra", "line 2: model: "),
            ("model = \"x\\zebra\"", "line 2: model: "), ("model = 9f3e07zebra", "line 2: model: "), ("model zebra", "line 2: "), ("a-model zebra = 1", "line 2: "), ("[zebra]", "line 2: "),
        ] {
            let e = parse_file(&format!("lanes = 4\n{line}\n")).unwrap_err();
            assert!(e.starts_with(says) && !e.contains("zebra") && !e.contains("9f3e"), "{line}: {e}");
        }
    }

    /// SETTINGS.md lists every setting with this build's default; the test fails when the file is absent.
    #[test]
    fn the_reference_doc_lists_every_setting() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../SETTINGS.md");
        let doc = match std::fs::read_to_string(path) {
            Ok(doc) => doc,
            Err(e) => panic!("{path}: {e} (SETTINGS.md is the settings reference and must exist)"),
        };
        for s in SETTINGS {
            let row = doc.lines().find(|l| l.starts_with(&format!("| `{}` |", s.name))).unwrap_or_else(|| panic!("{} is not in the doc's table", s.name));
            // The third column has the default. Where the models differ it names each one, so this holds in every build.
            let named = row.split(" | ").nth(2).unwrap();
            assert!(s.default.is_empty() || named.contains(&format!("`{}`", s.default)), "{}: this build's default is {}, the doc has {named}", s.name, s.default);
        }
    }

    /// first_round_ahead: off by default; on from its flag, its variable or the config file; the command line wins.
    #[test]
    fn first_round_ahead_is_off_by_default_and_takes_every_spelling() {
        let on = |a: &[&str], env: &[(&str, &str)], file: Option<&str>| run(a, env, file).unwrap().flag("first_round_ahead");
        assert!(!on(&[], &[], None));
        assert!(on(&["--first-round-ahead"], &[], None));
        assert!(on(&[], &[("DGX_FIRST_ROUND_AHEAD", "1")], None));
        assert!(!on(&[], &[("DGX_FIRST_ROUND_AHEAD", "0")], None));
        assert!(on(&["--config", "/c.toml"], &[], Some("first_round_ahead = true")));
        assert!(!on(&["--no-first-round-ahead"], &[("DGX_FIRST_ROUND_AHEAD", "1")], None));
        assert!(run(&[], &[("DGX_FIRST_ROUND_AHEAD", "yes")], None).is_err());
    }

    /// max_model_len: up to the build's MAX_CTX is accepted; one more is refused at start with a message that names
    /// the limit and its source, from the flag, its alias, the environment and the config file; the range the
    /// settings JSON reports ends at MAX_CTX.
    #[test]
    fn max_model_len_above_max_ctx_is_refused_at_start() {
        let mx = dgx_shapes::MAX_CTX;
        let n = |a: &[&str], env: &[(&str, &str)], file: Option<&str>| run(a, env, file).map(|r| r.parse::<usize>("max_model_len").unwrap());
        assert_eq!(n(&["--max-model-len", &mx.to_string()], &[], None).unwrap(), mx);
        assert_eq!(n(&["--max-ctx", "40960"], &[], None).unwrap(), 40960);
        let over = (mx + 1).to_string();
        let file = format!("max_model_len = {over}");
        for e in [
            n(&["--max-model-len", &over], &[], None).unwrap_err(),
            n(&["--max-ctx", &over], &[], None).unwrap_err(),
            n(&[], &[("DGX_MAX_MODEL_LEN", &over)], None).unwrap_err(),
            n(&["--config", "/c.toml"], &[], Some(&file)).unwrap_err(),
        ] {
            let e = format!("{e:#}");
            assert!(e.contains(&format!("max_model_len: {over} is above this build's limit of {mx} tokens")), "{e}");
            assert!(e.contains("MAX_CTX in kernels/shapes.def"), "{e}");
        }
        // Zero and negatives keep the range's own message.
        assert!(format!("{:#}", n(&["--max-model-len", "0"], &[], None).unwrap_err()).contains("is outside 1 to"));
        // The check against other limits (a 512K build).
        assert!(max_model_len_fits(524_288, 524_288).is_ok());
        assert!(max_model_len_fits(524_289, 524_288).unwrap_err().contains("above this build's limit of 524288 tokens"));
        let spec = SETTINGS.iter().find(|s| s.name == "max_model_len").unwrap();
        assert!(matches!(spec.kind, Kind::Int { min: 1, max } if max == mx as i64));
    }

    /// health_clean_rounds: 100 by default; every spelling parses; zero, negative, fractional and
    /// non-numeric values are refused, in the environment, on the command line and in the file; the default
    /// equals the constant the worker's health state uses.
    #[test]
    fn health_clean_rounds_parses_and_rejects_a_bad_value() {
        assert_eq!(default_of("health_clean_rounds"), crate::robust::DEFAULT_CLEAN_ROUNDS.to_string());
        let n = |a: &[&str], env: &[(&str, &str)], file: Option<&str>| run(a, env, file).unwrap().parse::<u32>("health_clean_rounds").unwrap();
        assert_eq!(n(&[], &[], None), 100);
        assert_eq!(n(&["--health-clean-rounds", "7"], &[], None), 7);
        assert_eq!(n(&[], &[("DGX_HEALTH_CLEAN_ROUNDS", "250")], None), 250);
        assert_eq!(n(&["--config", "/c.toml"], &[], Some("health_clean_rounds = 3")), 3);
        for bad in ["0", "-5", "1.5", "many", "", "1000000001"] {
            assert!(run(&["--health-clean-rounds", bad], &[], None).is_err(), "flag {bad:?}");
            // An empty variable counts as unset in the environment (the default applies); the flag and file refuse it.
            if !bad.is_empty() {
                assert!(run(&[], &[("DGX_HEALTH_CLEAN_ROUNDS", bad)], None).is_err(), "env {bad:?}");
            }
        }
        assert!(run(&["--config", "/c.toml"], &[], Some("health_clean_rounds = 0")).is_err());
        assert!(run(&["--config", "/c.toml"], &[], Some("health_clean_rounds = \"x\"")).is_err());
    }

    /// The rows qwen4_default_effort and snap_retention.
    #[test]
    fn qwen4_default_effort_and_snap_retention_rows() {
        // qwen4_default_effort: high by default; each of Qwen4's four efforts; anything else refused.
        assert_eq!(run(&[], &[], None).unwrap().str("qwen4_default_effort"), "high");
        for e in ["off", "low", "high", "xhigh"] {
            assert_eq!(run(&["--qwen4-default-effort", e], &[], None).unwrap().str("qwen4_default_effort"), e);
            assert!(dgx_server::api::DefaultEffort::parse(e).is_some(), "{e}: the server accepts every value the row does");
        }
        for e in ["medium", "none", "High", ""] {
            assert!(run(&["--qwen4-default-effort", e], &[], None).is_err(), "{e:?}");
        }
        // snap_retention: unset by default (the model's default, so nothing is written); lru and recent2 written as is;
        // any other value refused on the command line and in a file.
        let r = run(&[], &[], None).unwrap();
        assert_eq!(r.str("snap_retention"), "");
        assert!(!r.env_writes().iter().any(|(k, _)| k == "DGX_SNAP_RETENTION"));
        for v in ["lru", "recent2"] {
            let w: HashMap<String, Option<String>> = run(&["--snap-retention", v], &[], None).unwrap().env_writes().into_iter().collect();
            assert_eq!(w["DGX_SNAP_RETENTION"].as_deref(), Some(v));
        }
        let w: HashMap<String, Option<String>> = run(&["--snap-retention", ""], &[], None).unwrap().env_writes().into_iter().collect();
        assert_eq!(w["DGX_SNAP_RETENTION"], None, "an empty value removes the variable: the model's default");
        assert!(run(&["--snap-retention", "fifo"], &[], None).is_err());
        assert!(run(&["--config", "/c.toml"], &[], Some("snap_retention = \"Recent2\"")).is_err());
        // The variable existed before the row: its environment value is checked here (the reader,
        // worker.rs retention_from_env, still checks it too).
        assert!(run(&[], &[("DGX_SNAP_RETENTION", "fifo")], None).is_err());
        assert_eq!(run(&[], &[("DGX_SNAP_RETENTION", "recent2")], None).unwrap().str("snap_retention"), "recent2");
    }

    /// qwen4_dense_precision: fp8 by default; bf16 resolves as a value but a Qwen4 build refuses it with the
    /// v1.2 message; a Qwen3.8 build ignores it; a bad value is refused naming the value.
    #[test]
    fn qwen4_dense_precision_default_fp8_and_bf16_needs_a_bf16_pack() {
        assert_eq!(run(&[], &[], None).unwrap().str("qwen4_dense_precision"), "fp8");
        assert_eq!(run(&["--qwen4-dense-precision", "bf16"], &[], None).unwrap().str("qwen4_dense_precision"), "bf16");
        for q4 in [true, false] {
            assert!(check_qwen4_dense_precision("fp8", q4).is_ok());
            assert!(check_qwen4_dense_precision("bf16", q4).is_ok());
        }
        // Qwen4: the pack's format must be the setting's.
        assert!(check_dense_pack("fp8", true, false).is_ok());
        assert!(check_dense_pack("bf16", true, true).is_ok());
        let e = check_dense_pack("bf16", true, false).unwrap_err();
        assert!(e.contains("qwen4_dense_precision=bf16") && e.contains("--dense-bf16-native") && e.contains("FP8"), "{e}");
        let e = check_dense_pack("fp8", true, true).unwrap_err();
        assert!(e.contains("native BF16") && e.contains("qwen4_dense_precision=bf16"), "{e}");
        // Qwen3.8 ignores the setting and serves either pack.
        for (v, b) in [("fp8", false), ("fp8", true), ("bf16", false), ("bf16", true)] {
            assert!(check_dense_pack(v, false, b).is_ok(), "{v} {b}");
        }
        let e = run(&["--qwen4-dense-precision", "int4"], &[], None).unwrap_err().to_string();
        assert!(e.contains("int4"), "{e}");
        assert!(run(&["--config", "/c.toml"], &[], Some("qwen4_dense_precision = \"BF16\"")).is_err());
    }

    /// The snap_retention default this build resolves (worker.rs retention_default, the function retention_from_env
    /// uses). The build script runs it alone with --show-output and requires Recent2 on both qwen4 and qwen38 (qwen38
    /// was Lru until v1.1).
    #[test]
    fn snap_retention_default_of_this_build() {
        let r = crate::worker::retention_default();
        println!("snap_retention default of this build: {r:?} (IS_QWEN4 {})", dgx_shapes::IS_QWEN4);
        assert_eq!(r, dgx_sched::sched::Retention::Recent2);
    }

    /// The prefill mode this build's server resolves with no settings (interleaved on Qwen4 since v1.1; Qwen3.8 unchanged).
    /// The build script runs it alone with --show-output and requires interleaved 65536 on qwen4 and prefill first
    /// 8192 on qwen38. Setting a model's own default value counts as default in the config line, and either mode can
    /// still be chosen on either model.
    #[test]
    fn prefill_mode_default_of_this_build() {
        let r = run(&[], &[], None).unwrap();
        let (first, rows) = (r.flag("prefill_first"), r.parse::<usize>("prefill_rows_per_round").unwrap());
        println!("prefill mode default of this build: prefill_first {first}, prefill_rows_per_round {rows} (IS_QWEN4 {})", dgx_shapes::IS_QWEN4);
        if dgx_shapes::IS_QWEN4 {
            assert_eq!((first, rows), (false, 65536));
        } else if dgx_shapes::IS_MUSE {
            assert_eq!((first, rows, r.parse::<f64>("prefill_quantum_ms").unwrap()), (false, 8192, 500.0));
        } else {
            assert_eq!((first, rows), (true, 8192));
        }
        assert!(r.summary_line().ends_with(" 0 non-default"), "{}", r.summary_line());
        let own = if dgx_shapes::IS_QWEN4 {
            ["--prefill-interleave", "--prefill-rows-per-round", "65536"]
        } else if dgx_shapes::IS_MUSE {
            ["--prefill-interleave", "--prefill-quantum-ms", "500"]
        } else {
            ["--prefill-first", "--prefill-rows-per-round", "8192"]
        };
        assert!(run(&own, &[], None).unwrap().summary_line().ends_with(" 0 non-default"), "the model's own values are its defaults");
        assert!(run(&["--prefill-first"], &[], None).unwrap().flag("prefill_first"));
        assert!(!run(&["--prefill-interleave"], &[], None).unwrap().flag("prefill_first"));
        assert!(!run(&["--no-prefill-first"], &[], None).unwrap().flag("prefill_first"));
        assert!(run(&[], &[("DGX_PREFILL_FIRST", "1")], None).unwrap().flag("prefill_first"));
        assert_eq!(run(&["--prefill-rows-per-round", "8192"], &[], None).unwrap().parse::<usize>("prefill_rows_per_round").unwrap(), 8192);
    }

    /// vision_steps_per_round: 2 on Qwen4, 1 on the other models, and what the user sets wins on every model.
    #[test]
    fn vision_steps_that_are_set_win_over_the_models_default() {
        let steps = |args: &[&str], env: &[(&str, &str)], file: Option<&str>| run(args, env, file).unwrap().parse::<usize>("vision_steps_per_round").unwrap();
        assert_eq!(steps(&[], &[], None), if dgx_shapes::IS_QWEN4 { 2 } else { 1 });
        for n in ["1", "2", "4"] {
            let want = n.parse::<usize>().unwrap();
            assert_eq!(steps(&["--vision-steps-per-round", n], &[], None), want);
            assert_eq!(steps(&[], &[("DGX_VISION_STEPS_PER_ROUND", n)], None), want);
            assert_eq!(steps(&["--config", "a.toml"], &[], Some(&format!("vision_steps_per_round = {n}\n"))), want);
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

    #[test]
    fn settings_json_lists_every_row_in_order() {
        let v: serde_json::Value = serde_json::from_str(&settings_json()).unwrap();
        assert_eq!(v["version"], SETTINGS_JSON_VERSION);
        // `dgxer` compares it with its recipe's [model] family and refuses another model's server.
        let family = match dgx_shapes::FAMILY {
            dgx_shapes::Family::Qwen38 => "qwen38",
            dgx_shapes::Family::Qwen4 => "qwen4",
            dgx_shapes::Family::Muse => "muse",
        };
        assert_eq!(v["family"], family);
        let rows = v["settings"].as_array().unwrap();
        assert_eq!(rows.len(), SETTINGS.len());
        for (row, s) in rows.iter().zip(SETTINGS) {
            assert_eq!(row["name"], s.name);
            assert_eq!(row["default"], s.default);
            assert_eq!(row["env"], env_name(s.name));
            assert_eq!(row["flag"], flag_name(s.name));
            assert_eq!(row["secret"], s.secret);
        }
        let lanes = rows.iter().find(|r| r["name"] == "lanes").unwrap();
        assert_eq!(lanes["kind"], serde_json::json!({ "type": "int", "min": 1, "max": 64 }));
        assert_eq!(v["retired"].as_array().unwrap().len(), RETIRED.len());
    }

    #[test]
    fn settings_json_flag_is_refused_beside_other_arguments() {
        let e = run(&["--settings-json", "--lanes", "4"], &[], None).unwrap_err().to_string();
        assert!(e.contains("--settings-json takes no other argument"), "{e}");
    }
}
