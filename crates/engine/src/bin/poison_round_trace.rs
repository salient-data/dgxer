//! Diagnosis (feature `debug-poison` only): what the speculative round graph does with a lane whose recurrent
//! state holds NaN. A run showed the plain Engine::step path turns the poison into 64 NaN candidates (which
//! the sampler flags), while a server lane emitted token 0 for 64 tokens and was never flagged; this runs
//! the server's path: MultiRound, depth 8, greedy, with dgx-serve-cuda's default engine options (262,144-token
//! context, 8 lanes, 16 snapshots, 600K KV tokens, FP8 KV).
//!
//! Each case prefills its lanes (multi_check's admit order) and poisons lane 2 at the server hook's point
//! (crates/serving/src/worker.rs start_lane: after the prefill and MTP pass, before prefill_guard(false) and
//! MultiRound::start; Engine::debug_poison_lane, layer-0 gdn_state of the lane). Cases:
//!   clean     lane 2 alone, a 50-token prompt, no poison (the control)
//!   neg, pos  lane 2 alone, 50 tokens, BF16 NaN 0xffff / 0x7fc0
//!   e2clean   take 1's qwen4-E2 admission: requests 1-4 on lanes 0-3 in one packed pass (the server's batch
//!             admission), take 1's page rows, no poison
//!   e2mirror  the same with lane 2 (request 3) poisoned with 0xffff (the hook's default sign)
//! The e2 prompts are take 1's token ids from --e2-ids FILE (qwen4-ids output with a "lane" field, admission order);
//! without it, synthetic ids of take 1's lengths (33, 99, 50, 72).
//! Then up to 6 rounds, one at a time (queue 1, drained after each). Per round: the finished round ids; lane 2's tokens,
//! lane errors and the device error word; lane 2's GDN-state NaN count on every GDN layer (the first layer that stays
//! finite brackets where the NaN stops); the other lanes' tokens; the round's row -> sequence map; and for lane 2's
//! first 3 rows (rows whose row_seq is 2): the SampleRow (mode, status, argmax), top_idx[0] and top_logit[0], the full
//! logits row's argmax and max (with the first two, the check that the buffers hold this round's rows), the top-64
//! census, the lm_head input row (block_in) and the full logits row (NaN, -Inf, +Inf, finite, distinct, min, max).
//! With `Options::real_vocab` below the padded vocabulary the -Inf count includes the padded columns (the lm_head stores
//! -inf there): that is padding, not poison.
//!
//! ```text
//! poison_round_trace --checkpoint DIR --dgxw FILE [--e2-ids FILE]
//! ```
//! Needs the whole model: run only inside a GPU take.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context as _, Result};
use dgx_engine::round_forward::MultiRound;
use dgx_engine::{Engine, Options};
use dgx_spec::draft::DraftHead;
use dgx_spec::sample::SampleSeq;

#[path = "common/load.rs"]
mod load;

const LANES: usize = 8;
const DEPTH: u32 = 8;
const POISONED: usize = 2;

fn arg(args: &[String], flag: &str) -> Result<PathBuf> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).map(PathBuf::from).with_context(|| format!("{flag} is required"))
}

/// NaN, -Inf, +Inf, finite distinct, finite min and max of `v`.
fn spread(v: impl Iterator<Item = f32>) -> String {
    let (mut nan, mut ninf, mut pinf) = (0usize, 0usize, 0usize);
    let mut fin: Vec<u32> = Vec::new();
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for x in v {
        if x.is_nan() {
            nan += 1;
        } else if x == f32::NEG_INFINITY {
            ninf += 1;
        } else if x == f32::INFINITY {
            pinf += 1;
        } else {
            fin.push(x.to_bits());
            lo = lo.min(x);
            hi = hi.max(x);
        }
    }
    let n = fin.len();
    fin.sort_unstable();
    fin.dedup();
    format!("NaN {nan}, -Inf {ninf}, +Inf {pinf}, finite {n}, finite distinct {}, finite min {lo:e}, finite max {hi:e}", fin.len())
}

/// Take 1's qwen4-E2 page rows ("[worker] lane L pages [..]"), set after the lane's reset as the server does: with
/// the server's shared page pool the engine's initial rows (lane x pages_per_lane, clamped to the pool) would put
/// lane 3 on one page.
fn set_pages(eng: &mut Engine, lane: usize) -> Result<()> {
    let pages: &[u32] = match lane {
        0 => &[0, 1, 2],
        1 => &[3, 4, 5, 6],
        2 => &[7, 8, 9],
        3 => &[10, 11, 12],
        _ => anyhow::bail!("no page row for lane {lane}"),
    };
    eng.set_page_row(lane, 0, pages)?;
    Ok(())
}

fn prompt(lane: usize, len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| 1000 + 37 * i + 7 * lane as u32).collect()
}

/// multi_check's admit (no overlap), with the poison at the server hook's point.
fn admit(eng: &mut Engine, mr: &mut MultiRound, lane: usize, p: &[u32], poison: Option<bool>) -> Result<()> {
    mr.drain(eng)?;
    eng.lane = lane;
    eng.reset()?;
    set_pages(eng, lane)?;
    mr.prefill_guard(eng, true);
    let n = p.len();
    eng.prefill_begin(&p[..n - 1])?;
    mr.push_prefill_ple(eng);
    while eng.prefill_layer()? {}
    eng.prefill_finish_async()?;
    eng.prefill_mtp_kv(&mr.head.mtp_kv(), p[n - 1])?;
    if let Some(neg) = poison {
        eng.debug_poison_lane(lane, neg)?;
        let (k, of) = eng.debug_count_nan_lane(lane)?;
        println!("poison_round_trace: poisoned lane {lane} ({}): layer-0 gdn_state NaN {k} of {of}", if neg { "0xffff" } else { "0x7fc0" });
    }
    mr.prefill_guard(eng, false);
    eng.lane = 0;
    mr.start(eng, lane, p, SampleSeq { temperature: 0.0, seed: lane as u64, ..Default::default() }, DEPTH)?;
    Ok(())
}

/// The server's batch admission (crates/serving/src/worker.rs admit, begin_packed, the prefill step and
/// finish_prefill / start_lane): every lane reset, one packed pass over all the prompts (no snapshot slots: take 1 had
/// 0), the packed MTP pass, then each lane started in order, the poisoned one right before its start.
fn admit_packed(eng: &mut Engine, mr: &mut MultiRound, prompts: &[(usize, Vec<u32>)], poison: Option<bool>) -> Result<()> {
    mr.drain(eng)?;
    for (lane, _) in prompts {
        eng.lane = *lane;
        eng.reset()?;
        set_pages(eng, *lane)?;
    }
    mr.prefill_guard(eng, true);
    let seqs: Vec<(usize, usize, &[u32], &[i32])> = prompts.iter().map(|(l, p)| (*l, 0, &p[..p.len() - 1], &[][..])).collect();
    eng.prefill_begin_packed(&seqs)?;
    mr.push_prefill_ple(eng);
    eng.lane = prompts[0].0;
    while eng.prefill_layer()? {}
    eng.prefill_finish_async()?;
    let next: Vec<u32> = prompts.iter().map(|(_, p)| p[p.len() - 1]).collect();
    eng.prefill_mtp_kv_packed(&mr.head.mtp_kv(), &next)?;
    eng.lane = 0;
    for (lane, p) in prompts {
        if *lane == POISONED
            && let Some(neg) = poison
        {
            eng.debug_poison_lane(*lane, neg)?;
            let (k, of) = eng.debug_count_nan_lane(*lane)?;
            println!("poison_round_trace: poisoned lane {lane} ({}): layer-0 gdn_state NaN {k} of {of}", if neg { "0xffff" } else { "0x7fc0" });
        }
        mr.prefill_guard(eng, false);
        eng.lane = 0;
        mr.start(eng, *lane, p, SampleSeq { temperature: 0.0, seed: 0, ..Default::default() }, DEPTH)?;
    }
    Ok(())
}

fn stop_all(eng: &mut Engine, mr: &mut MultiRound, lanes: &[usize]) -> Result<()> {
    let t0 = Instant::now();
    let mut last = 0;
    for &l in lanes {
        last = mr.stop(l);
    }
    while mr.applied < last || mr.in_flight() > 0 {
        mr.pump(eng)?;
        mr.poll(eng);
        anyhow::ensure!(t0.elapsed().as_secs() < 60, "STOP ops not applied in 60 s");
    }
    Ok(())
}

fn run_case(eng: &mut Engine, mr: &mut MultiRound, case: &str, lanes: &[(usize, Vec<u32>)], packed: bool, poison: Option<bool>) -> Result<()> {
    let shape: Vec<(usize, usize)> = lanes.iter().map(|(l, p)| (*l, p.len())).collect();
    println!(
        "poison_round_trace: CASE {case}: lanes {shape:?} (lane, prompt tokens), {} admission, poison {poison:?} on lane {POISONED}",
        if packed { "packed" } else { "solo" }
    );
    if packed {
        admit_packed(eng, mr, lanes, poison)?;
    } else {
        for (lane, p) in lanes {
            admit(eng, mr, *lane, p, if *lane == POISONED { poison } else { None })?;
        }
    }
    let mut got: Vec<u32> = Vec::new();
    let others: Vec<usize> = lanes.iter().map(|l| l.0).filter(|&l| l != POISONED).collect();
    for round in 1..=6 {
        mr.pump(eng)?;
        let ev = mr.drain(eng)?;
        let toks = ev.tokens.get(POISONED).cloned().unwrap_or_default();
        got.extend(&toks);
        let lerr: Vec<(usize, u32)> = ev.lane_error.iter().filter(|e| e.0 == POISONED).copied().collect();
        let gdn = eng.debug_count_nan_lane_layers(POISONED)?;
        let oth: Vec<(usize, Vec<u32>)> = others.iter().map(|&l| (l, ev.tokens.get(l).cloned().unwrap_or_default())).collect();
        println!(
            "poison_round_trace: {case} round {round}: rounds {:?}; lane {POISONED} tokens {toks:?}; lane_error {lerr:?}; error {:#x}; gdn NaN per layer {gdn:?} of {}; other lanes {oth:?}",
            ev.rounds,
            ev.error,
            dgx_shapes::NV * dgx_shapes::GDN_DIM * dgx_shapes::GDN_DIM
        );
        // Lane 2's rows of the round just drained (queue 1: the only round in flight), by the round's row -> sequence map.
        let st = mr.bufs.state.to_vec()?;
        let n_rows = st[0].rows as usize;
        let mine: Vec<usize> = (0..n_rows.min(st[0].row_seq.len())).filter(|&r| st[0].row_seq[r] == POISONED as i32).collect();
        println!(
            "poison_round_trace: {case} round {round} rows: {n_rows} in the round; row_seq {:?}; lane {POISONED} rows {mine:?}",
            &st[0].row_seq[..n_rows.min(st[0].row_seq.len())]
        );
        if !mine.is_empty() {
            let rows = mr.bufs.read_rows(n_rows)?;
            let out = eng.read_out(n_rows)?;
            for &r in mine.iter().take(3) {
                let d = &rows[r];
                let (x, l) = eng.debug_lm_row(r)?;
                // The full logits row's first maximum (NaN skipped): with top_idx[r][0] and the SampleRow argmax, the
                // readback check (the buffers still hold this round's target lm_head rows).
                let (mut li, mut lm) = (-1i64, f32::NEG_INFINITY);
                for (i, &v) in l.iter().enumerate() {
                    if !v.is_nan() && (li < 0 || v > lm) {
                        (li, lm) = (i as i64, v);
                    }
                }
                println!(
                    "poison_round_trace: {case} round {round} row {r}: mode {} status {} argmax {}; top0 {} {:e}; logits argmax {li} {lm:e}; top-64 {}; lm_in {}; logits {}",
                    d.mode,
                    d.status,
                    d.argmax,
                    out.top_idx[r][0],
                    out.top_logit[r][0],
                    spread(out.top_logit[r].iter().copied()),
                    spread(x.iter().map(|&b| f32::from_bits((b as u32) << 16))),
                    spread(l.iter().copied())
                );
            }
        }
        if !lerr.is_empty() || ev.error != 0 {
            break;
        }
    }
    println!("poison_round_trace: {case}: lane {POISONED} emitted {} tokens: {:?}", got.len(), &got[..got.len().min(16)]);
    stop_all(eng, mr, &lanes.iter().map(|l| l.0).collect::<Vec<_>>())?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (dir, dgxw) = (arg(&args, "--checkpoint")?, arg(&args, "--dgxw")?);
    // e2mirror: take 1's E2 prompts as the server admitted them (requests 1-4 on lanes 0-3), from --e2-ids (qwen4-ids
    // output with a "lane" field, in admission order); without it, synthetic ids of take 1's qwen4 lengths. Read and
    // checked before the engine loads, so the CPU preflight (which stops at CUDA init) covers it.
    let want: [(usize, usize); 4] = [(0, 33), (1, 99), (2, 50), (3, 72)];
    let e2: Vec<(usize, Vec<u32>)> = match args.iter().position(|a| a == "--e2-ids") {
        Some(i) => {
            let f = args.get(i + 1).context("--e2-ids FILE")?;
            let e2 = std::fs::read_to_string(f)?
                .lines()
                .map(|l| {
                    let v: serde_json::Value = serde_json::from_str(l)?;
                    let lane = v["lane"].as_u64().context("lane")? as usize;
                    let ids = v["prompt_token_ids"].as_array().context("prompt_token_ids")?.iter().map(|t| t.as_u64().map(|x| x as u32).context("id")).collect::<Result<Vec<u32>>>()?;
                    Ok((lane, ids))
                })
                .collect::<Result<Vec<_>>>()?;
            let got: Vec<(usize, usize)> = e2.iter().map(|(l, p)| (*l, p.len())).collect();
            anyhow::ensure!(got == want, "--e2-ids {f}: (lane, tokens) {got:?}, want take 1's {want:?}");
            e2
        }
        None => want.iter().map(|&(l, n)| (l, prompt(l, n))).collect(),
    };
    println!("poison_round_trace: e2 prompts: {} {:?}", if args.iter().any(|a| a == "--e2-ids") { "take 1's ids (--e2-ids)" } else { "synthetic ids" }, want);
    // The server's engine options (dgx-serve-cuda defaults: 262,144-token context, 8 lanes, 16 snapshots, 600K KV
    // tokens, FP8 KV): page and slot layout depend on them.
    let max_ctx: usize = 262_144;
    let kv_pages = Some(600_000usize.div_ceil(64).max(max_ctx.div_ceil(64) + 1));
    let copy = dgx_engine::copy_index::CopyConfig::from_env()?;
    let copy_rows = if copy.enabled { copy.max_width.min(31) as usize + 1 } else { 0 };
    let seq_rows = (DEPTH as usize + 1).max(copy_rows).max(dgx_kernels::QSA_ATTEND_ROWS);   // dgx_serving::seq_rows
    let round_rows = dgx_spec::round::round_rows_env();
    let opts = Options { max_ctx, max_rows: round_rows, lanes: LANES, seq_rows, snapshots: 16, kv_pages, kv_fp8: true, ..Options::default() };
    let mut eng = load::engine_from_dgxw_in(&dir, &dgxw, opts)?;
    let cfg = dgx_model::ModelConfig::from_file(&dir.join("config.json"))?;
    let cs = dgx_engine::rope::cos_sin_table(max_ctx + 16, cfg.text_config.rope_parameters.rope_theta);
    let head = DraftHead::new_pooled(&eng.ctx, &eng.module, &eng.weights, &cs, round_rows, max_ctx)?;
    // As the worker (crates/serving/src/worker.rs: pass_rows 16384, capped at max_ctx): a packed pass's rows fit.
    eng.prefill_reserve(16_384usize.min(max_ctx))?;
    let mut mr = MultiRound::new_with(&mut eng, head, DEPTH, dgx_engine::round_forward::BATCH_DEPTH, 0.0)?;
    mr.queue = 1;
    println!("poison_round_trace: engine lanes {LANES}, depth {DEPTH}, round rows {round_rows}, seq rows {seq_rows}, copy drafts {}", copy.enabled);
    let solo = |n| vec![(POISONED, prompt(POISONED, n))];
    run_case(&mut eng, &mut mr, "clean", &solo(50), false, None)?;
    run_case(&mut eng, &mut mr, "neg", &solo(50), false, Some(true))?;
    run_case(&mut eng, &mut mr, "pos", &solo(50), false, Some(false))?;
    run_case(&mut eng, &mut mr, "e2clean", &e2, true, None)?;
    run_case(&mut eng, &mut mr, "e2mirror", &e2, true, Some(true))?;
    println!("poison_round_trace: END");
    Ok(())
}
