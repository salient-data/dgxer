//! The round graph (crates/spec/src/round.rs) with the toy models of
//! kernels/round.cu, whose next token depends only on (token, position):
//! speculative greedy output must equal the toy's greedy chain, the draft loop
//! must respect caps and the confidence stop, and rounds must run back to back.
//! Rounds of more than 32 rows run padded row tiers, and padding
//! a round into a larger exact body (DGX_ROUND_PAD_MIN's path) changes no token.

use std::sync::Arc;

use dgx_gpu::{Context, Event, Module, Stream, args, LaunchConfig};
use dgx_kernels::names;
use dgx_spec::round::{RoundBufs, layout_matches_device};
use dgx_spec::sample::SampleSeq;

const VOCAB: i32 = 248_320;

fn mix(a: u32, b: u32, c: u32) -> u32 {
    let mut h = a.wrapping_mul(0x9E3779B1)
        ^ b.wrapping_add(0x7F4A7C15).wrapping_mul(0x85EBCA77)
        ^ c.wrapping_add(0x165667B1).wrapping_mul(0xC2B2AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B3C6D);
    h ^= h >> 12;
    h
}

/// The toy target's greedy token after `t` at position `p`.
fn greedy_next(t: i32, p: u32) -> i32 {
    (mix(t as u32, p, 0) % VOCAB as u32) as i32
}

struct Env {
    ctx: Arc<Context>,
    module: Arc<Module>,
    streams: [Stream; 4],
}

/// Serialises the tests: a stream capture fails if another thread synchronises
/// the context meanwhile (DeviceBuffer copies do).
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn env() -> Env {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let streams = [Stream::new(&ctx).unwrap(), Stream::new(&ctx).unwrap(), Stream::new(&ctx).unwrap(), Stream::new(&ctx).unwrap()];
    Env { ctx, module, streams }
}

/// RoundBufs for n lanes with RoundState::flags set here rather than from DGX_COPY_FIRST / SHIPPED_FLAGS, and with
/// the env-read debug knobs (DGX_ROUND_PAD_MIN, DGX_COPY_SHADOW_MIN_LEN/EMIT, DGX_COPY_SAMPLED_MIN_LEN) off. Under the
/// shipped flags 255 the tests written for flags 0 fail (every round is held at 32 rows).
fn bufs(e: &Env, n: usize, flags: u32) -> RoundBufs {
    let mut b = RoundBufs::new(&e.ctx, n, VOCAB).unwrap();
    b.flags = flags;
    b.pad_min = 0;
    b.shadow_min_len = 0;
    b.shadow_min_emit = 0;
    b.sampled_min_len = 0;
    b
}

/// Captures a round graph over the toy models.
fn capture(e: &Env, b: &RoundBufs, wrong_pct: i32) -> dgx_gpu::GraphExec {
    capture_with(e, b, wrong_pct, false)
}

/// With `step0_in_init`, draft 0 comes from `draft_init` (as the MTP catch-up
/// provides it) and the loop's first pass skips the draft model.
fn capture_with(e: &Env, b: &RoundBufs, wrong_pct: i32, step0_in_init: bool) -> dgx_gpu::GraphExec {
    capture_rows(e, b, wrong_pct, step0_in_init, 32)
}

/// [`capture_with`] for a graph of `max_rows` rows (above 32: padded tiers; `b.max_rows` must match).
fn capture_rows(e: &Env, b: &RoundBufs, wrong_pct: i32, step0_in_init: bool, max_rows: usize) -> dgx_gpu::GraphExec {
    let target = e.module.function(names::ROUND_STUB_TARGET).unwrap();
    let draft = e.module.function(names::ROUND_STUB_DRAFT).unwrap();
    let st = b.state.device_ptr();
    let (cl, ci, dl, di, vocab, n) = (b.cand.0.device_ptr(), b.cand.1.device_ptr(), b.dcand.0.device_ptr(), b.dcand.1.device_ptr(), VOCAB, b.n_seqs as u32);
    let mut fwd = |s: &Stream, r: usize| unsafe {
        if r > 0 {
            s.launch(&target, &LaunchConfig::linear(r as u32, 64).with_pdl(true), &mut args![st, cl, ci, vocab]).unwrap();
        }
    };
    let mut drf = |s: &Stream| unsafe {
        s.launch(&draft, &LaunchConfig::linear(n, 64).with_pdl(true), &mut args![st, dl, di, vocab, wrong_pct, 0u64]).unwrap();
    };
    let [a, bb, c, d] = &e.streams;
    let drf0 = |s: &Stream| unsafe {
        s.launch(&draft, &LaunchConfig::linear(n, 64).with_pdl(true), &mut args![st, dl, di, vocab, wrong_pct, 0u64]).unwrap();
    };
    let mut init = |s: &Stream| {
        if step0_in_init {
            drf0(s)
        }
    };
    assert_eq!(b.draft_step0_in_init, step0_in_init);
    b.capture(&e.module, [a, bb, c, d], max_rows, &mut |_, _| {}, &mut |_| {}, &mut fwd, &mut init, &mut drf).unwrap().instantiate().unwrap()
}

fn greedy_params(n: usize) -> Vec<SampleSeq> {
    (0..n).map(|s| SampleSeq { temperature: 0.0, seed: s as u64, ..Default::default() }).collect()
}

/// Runs `rounds` rounds back to back, then returns each sequence's emitted
/// tokens and the drafts accepted per round.
fn run(e: &Env, b: &RoundBufs, exec: &dgx_gpu::GraphExec, rounds: u32) -> (Vec<Vec<i32>>, Vec<usize>) {
    let s = &e.streams[0];
    for _ in 0..rounds {
        exec.launch(s).unwrap();
    }
    s.synchronize().unwrap();
    let mut out = vec![Vec::new(); b.n_seqs];
    let mut per_round = Vec::new();
    for t in 1..=rounds {
        let mut acc = 0;
        for (q, o) in out.iter_mut().enumerate() {
            let toks = b.emitted(t, q).unwrap_or_else(|| panic!("round {t} seq {q}: no ring entry"));
            acc += toks.len() - 1;
            o.extend_from_slice(toks);
        }
        per_round.push(acc);
    }
    (out, per_round)
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn state_layout_matches_device() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    assert!(layout_matches_device(&e.ctx, &e.module, &e.streams[0]).unwrap());
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn speculative_greedy_equals_the_greedy_chain() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    for (n, cap, wrong, step0) in [(1usize, 4u32, 25i32, false), (3, 6, 40, false), (1, 0, 25, false), (2, 15, 10, false), (2, 6, 25, true)] {
        let mut b = bufs(&e, n, 0);
        b.draft_step0_in_init = step0;
        let last: Vec<i32> = (0..n as i32).map(|s| 1000 + 7 * s).collect();
        let len: Vec<u32> = (0..n as u32).map(|s| 50 + 13 * s).collect();
        b.reset(&greedy_params(n), &last, &len, &vec![cap; n], 15, 0.0).unwrap();
        let exec = capture_with(&e, &b, wrong, step0);
        let rounds = 40;
        let (out, per_round) = run(&e, &b, &exec, rounds);
        for s in 0..n {
            let (mut t, mut p) = (last[s], len[s]);
            let want: Vec<i32> = (0..out[s].len())
                .map(|_| {
                    t = greedy_next(t, p);
                    p += 1;
                    t
                })
                .collect();
            assert_eq!(out[s], want, "n {n}, cap {cap}, wrong {wrong}%: sequence {s}");
        }
        let accepted: usize = per_round.iter().sum();
        let tokens: usize = out.iter().map(|o| o.len()).sum();
        eprintln!(
            "{n} seqs, cap {cap}, {wrong}% wrong drafts, draft 0 in init {step0}: {tokens} tokens in {rounds} rounds ({:.2} per sequence-round), {accepted} drafts accepted",
            tokens as f64 / (rounds as usize * n) as f64
        );
        if cap == 0 {
            assert_eq!(tokens, rounds as usize * n, "no drafts: one token per round");
        } else {
            assert!(accepted > 0);
        }
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn draft_loop_respects_caps_and_the_confidence_stop() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    // Sampled drafts (T 1.0 over the toy's 64 candidates) have q < 1, so the
    // cumulative q falls; with stop 0.5 the loop ends early, with stop 0 it
    // runs to the cap. Per-sequence caps differ.
    let e = env();
    let n = 3;
    let params: Vec<SampleSeq> = (0..n).map(|s| SampleSeq { temperature: 1.0, top_k: 8, top_p: 1.0, seed: 99 + s as u64, ..Default::default() }).collect();
    for (stop, caps) in [(0.0f32, [2u32, 5, 9]), (0.5, [9, 9, 9])] {
        let mut b = bufs(&e, n, 0);
        b.reset(&params, &[1, 2, 3], &[10, 20, 30], &caps, 9, stop).unwrap();
        let exec = capture(&e, &b, 0);
        let s = &e.streams[0];
        for round in 1..=12u32 {
            exec.launch(s).unwrap();
            s.synchronize().unwrap();
            let st = b.state.to_vec().unwrap();
            let st = &st[0];
            for q in 0..n {
                let d = st.n_drafts[q];
                assert!(d >= 1 && d <= caps[q], "round {round} seq {q}: {d} drafts, cap {}", caps[q]);
                if stop == 0.0 {
                    assert_eq!(d, caps[q], "stop 0: drafts run to the cap");
                } else if d < caps[q] {
                    assert!(st.cum_q[q] < stop, "stopped early only below the threshold");
                }
            }
            assert!(b.emitted(round, 0).is_some());
        }
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn rounds_run_back_to_back() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    // Graph replays with no host work between them: per-round time of the toy
    // round (glue and graph overhead, models nearly free).
    let e = env();
    let n = 1;
    let mut b = bufs(&e, n, 0);
    b.reset(&greedy_params(n), &[5], &[100], &[4], 4, 0.0).unwrap();
    let exec = capture(&e, &b, 25);
    let s = &e.streams[0];
    for _ in 0..10 {
        exec.launch(s).unwrap();
    }
    s.synchronize().unwrap();
    let (e0, e1) = (Event::new(&e.ctx).unwrap(), Event::new(&e.ctx).unwrap());
    let rounds = 50;
    e0.record(s).unwrap();
    for _ in 0..rounds {
        exec.launch(s).unwrap();
    }
    e1.record(s).unwrap();
    e1.synchronize().unwrap();
    let us = e1.elapsed_ms_since(&e0).unwrap() as f64 * 1e3 / rounds as f64;
    // Device timestamps: round start -> accept -> end.
    let st = b.state.to_vec().unwrap()[0].round as usize;
    let log = b.log.as_slice();
    let row = |t: usize| &log[(t % dgx_spec::round::RING_DEPTH) * 4..][..3];
    let r = row(st);
    eprintln!(
        "toy round (k = 4 drafts): {us:.1} us per round from events; last round {:.1} us to accept, {:.1} us draft loop",
        (r[1] - r[0]) as f64 / 1e3,
        (r[2] - r[1]) as f64 / 1e3
    );
}

/// Lanes: every lane starts off; START ops from the mailbox join
/// lanes at the end of a round, STOP ops remove them, and a gated START waits
/// for its gate word. Each lane's output must equal the toy's greedy chain
/// from where it started, whatever the other lanes do.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn lanes_start_stop_and_gate() {
    use dgx_spec::round::{LaneOp, OP_START, OP_STOP};
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let n = 4;
    let mut b = bufs(&e, n, 0);
    b.reset_lanes(6, 0.0).unwrap();
    b.set_caps(&[4, 6, 2, 5]);
    let exec = capture_with(&e, &b, 30, false);
    let s0 = &e.streams[0];
    let start = |lane: u32, last: i32, len: u32, gate: u32| LaneOp { op: OP_START, lane, state_slot: lane, ple_slot: lane, page_row: lane, len, last_token: last, top_k: 0, gate, seed: lane as u64, ..Default::default() };
    // Per lane: (last token, its position) of the run now in the lane, and its tokens.
    let mut runs: Vec<Vec<(i32, u32, Vec<i32>)>> = vec![Vec::new(); n];
    let mut t = 0u32;
    let round = |b: &RoundBufs, runs: &mut Vec<Vec<(i32, u32, Vec<i32>)>>, t: &mut u32| -> dgx_spec::round::NextRound {
        exec.launch(s0).unwrap();
        s0.synchronize().unwrap();
        *t += 1;
        for (s, r) in runs.iter_mut().enumerate() {
            let toks = b.emitted(*t, s).unwrap_or_else(|| panic!("round {t} lane {s}: no ring entry"));
            if let Some(cur) = r.last_mut() {
                cur.2.extend_from_slice(toks);
            } else {
                assert!(toks.is_empty(), "lane {s} never started but emitted {toks:?}");
            }
        }
        b.next_round(*t).expect("published")
    };
    // Round 1: all off (no rows); it applies the three starts.
    b.post(start(0, 1000, 50, 0));
    b.post(start(1, 2000, 70, 0));
    b.post(start(2, 3000, 90, 0));
    for (s, (l, p)) in [(1000, 50), (2000, 70), (3000, 90)].into_iter().enumerate() {
        runs[s].push((l, p, Vec::new()));
    }
    let nr = round(&b, &mut runs, &mut t);
    assert_eq!((nr.applied, &nr.lane_on[..4]), (3, &[1, 1, 1, 0][..]));
    for _ in 0..8 {
        round(&b, &mut runs, &mut t);
    }
    // A gated start on lane 3 waits; ops after it wait too.
    let g = b.post(start(3, 4000, 33, 1));
    runs[3].push((4000, 33, Vec::new()));
    b.post(LaneOp { op: OP_STOP, lane: 1, ..Default::default() });
    for _ in 0..3 {
        let nr = round(&b, &mut runs, &mut t);
        assert_eq!((nr.applied, nr.lane_on[3], nr.lane_on[1]), (3, 0, 1), "gated op applied early");
    }
    b.gate.copy_from_host(&[0, 0, 0, g]).unwrap();
    let nr = round(&b, &mut runs, &mut t);
    assert_eq!((nr.applied, &nr.lane_on[..4]), (5, &[1, 0, 1, 1][..]));
    // Lane 1 restarts with another sequence.
    b.post(start(1, 5000, 10, 0));
    runs[1].push((5000, 10, Vec::new()));
    for _ in 0..10 {
        round(&b, &mut runs, &mut t);
    }
    for (s, r) in runs.iter().enumerate() {
        for (k, (last, len, toks)) in r.iter().enumerate() {
            let (mut tk, mut p) = (*last, *len);
            let want: Vec<i32> = (0..toks.len())
                .map(|_| {
                    tk = greedy_next(tk, p);
                    p += 1;
                    tk
                })
                .collect();
            assert!(!toks.is_empty(), "lane {s} run {k} emitted nothing");
            assert_eq!(toks, &want, "lane {s} run {k}");
        }
    }
    eprintln!("lanes: {:?} tokens per run", runs.iter().map(|r| r.iter().map(|x| x.2.len()).collect::<Vec<_>>()).collect::<Vec<_>>());
}

/// The toy's greedy chain after (last token, its position), as long as `n`.
fn chain(last: i32, len: u32, n: usize) -> Vec<i32> {
    let (mut t, mut p) = (last, len);
    (0..n)
        .map(|_| {
            t = greedy_next(t, p);
            p += 1;
            t
        })
        .collect()
}

/// Rounds one at a time; per round the state's verify rows R (error bits must stay 0).
fn run_rows(e: &Env, b: &RoundBufs, exec: &dgx_gpu::GraphExec, rounds: u32) -> (Vec<Vec<i32>>, Vec<u32>) {
    let s = &e.streams[0];
    let mut out = vec![Vec::new(); b.n_seqs];
    let mut rows = Vec::new();
    for t in 1..=rounds {
        exec.launch(s).unwrap();
        s.synchronize().unwrap();
        let st = b.state.to_vec().unwrap();
        assert_eq!(st[0].error, 0, "round {t}: device error bits (rows outside the graph's branches)");
        rows.push(st[0].rows);
        for (q, o) in out.iter_mut().enumerate() {
            o.extend_from_slice(b.emitted(t, q).unwrap_or_else(|| panic!("round {t} seq {q}: no ring entry")));
        }
    }
    (out, rows)
}

/// Padded row tiers: 8 lanes of up to 8 rows in a 64-row graph. Rounds of 33 .. 64 rows
/// run the padded tiers (40 rows: the 48-row body with 8 padding rows; 64: the
/// 64-row body); every lane must still emit the toy's greedy chain.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn rounds_above_32_rows_run_padded_tiers() {
    use dgx_spec::round::RowTiers;
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let t64 = RowTiers { max_rows: 64, pad_min: 0 };
    assert_eq!(t64.bodies().len(), 35, "33 exact bodies, then 48 and 64");
    assert_eq!(t64.pick(40), (33, 48));
    assert_eq!(t64.pick(64), (34, 64));
    assert_eq!(RowTiers { max_rows: 32, pad_min: 0 }.bodies(), (0..=32).collect::<Vec<_>>(), "32 rows: the bodies before the tiers");
    let n = 8;
    // Caps 4 (40 rows: tier 48 with 8 padding rows), 7 (64 rows), mixed (48 rows).
    for (caps, want_rows) in [(vec![4u32; n], 40u32), (vec![7; n], 64), (vec![7, 6, 5, 4, 3, 2, 7, 6], 48)] {
        let mut b = bufs(&e, n, 0);
        b.max_rows = 64;
        b.pad_min = 0;
        let last: Vec<i32> = (0..n as i32).map(|s| 1000 + 7 * s).collect();
        let len: Vec<u32> = (0..n as u32).map(|s| 50 + 13 * s).collect();
        b.reset(&greedy_params(n), &last, &len, &caps, 15, 0.0).unwrap();
        let exec = capture_rows(&e, &b, 20, false, 64);
        let rounds = 24;
        let (out, rows) = run_rows(&e, &b, &exec, rounds);
        for s in 0..n {
            assert_eq!(out[s], chain(last[s], len[s], out[s].len()), "caps {caps:?}: lane {s}");
        }
        // Round 1 verifies no drafts (8 rows); every later round drafts to the caps (stop 0).
        assert!(rows[1..].iter().all(|&r| r == want_rows), "caps {caps:?}: rows per round {rows:?}");
        let tokens: usize = out.iter().map(|o| o.len()).sum();
        eprintln!("8 lanes, caps {caps:?}: {want_rows} rows per round, {tokens} tokens in {rounds} rounds");
    }
}

/// Row cap 40 (DGX_ROUND_ROWS=40): 8 lanes in a 40-row graph. Rounds that want 40 rows run the 40-row body;
/// rounds that want 64 are trimmed to 40 by round_lanes and run it too. Every lane still emits the toy's greedy chain.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_40_row_graph_caps_rounds_at_40_and_keeps_the_chain() {
    use dgx_spec::round::RowTiers;
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    assert_eq!(RowTiers { max_rows: 40, pad_min: 0 }.pick(40), (33, 40));
    let n = 8;
    // Caps 4 (40 rows: the 40-row body, no padding), 7 (64 wanted: trimmed to 40), mixed (48 wanted: trimmed to 40).
    for caps in [vec![4u32; n], vec![7; n], vec![7, 6, 5, 4, 3, 2, 7, 6]] {
        let mut b = bufs(&e, n, 0);
        b.max_rows = 40;
        b.pad_min = 0;
        let last: Vec<i32> = (0..n as i32).map(|s| 1000 + 7 * s).collect();
        let len: Vec<u32> = (0..n as u32).map(|s| 50 + 13 * s).collect();
        b.reset(&greedy_params(n), &last, &len, &caps, 15, 0.0).unwrap();
        let exec = capture_rows(&e, &b, 20, false, 40);
        let rounds = 24;
        let (out, rows) = run_rows(&e, &b, &exec, rounds);
        for s in 0..n {
            assert_eq!(out[s], chain(last[s], len[s], out[s].len()), "caps {caps:?}: lane {s}");
        }
        assert!(rows[1..].iter().all(|&r| r == 40), "caps {caps:?}: rows per round {rows:?}");
        let tokens: usize = out.iter().map(|o| o.len()).sum();
        eprintln!("8 lanes in a 40-row graph, caps {caps:?}: {tokens} tokens in {rounds} rounds");
    }
}

/// The padding-identity path (DGX_ROUND_PAD_MIN): rounds of fewer than pad_min rows
/// run the exact pad_min-row body with padding rows. The sampled tokens must equal
/// the unpadded run's, token for token.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn padding_into_an_exact_body_changes_nothing() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let n = 3;
    let params: Vec<SampleSeq> = (0..n).map(|s| SampleSeq { temperature: 1.0, top_k: 8, top_p: 1.0, seed: 7 + s as u64, ..Default::default() }).collect();
    let mut runs = Vec::new();
    for pad_min in [0u32, 24, 32] {
        let mut b = bufs(&e, n, 0);
        b.pad_min = pad_min;
        b.reset(&params, &[11, 22, 33], &[40, 60, 80], &[2, 5, 9], 9, 0.0).unwrap();
        let exec = capture_rows(&e, &b, 30, false, 32);
        let (out, rows) = run_rows(&e, &b, &exec, 20);
        assert!(rows.iter().all(|&r| r <= 3 + 16), "{rows:?}");
        runs.push(out);
    }
    assert_eq!(runs[0], runs[1], "pad_min 24: sampled tokens differ from the unpadded run");
    assert_eq!(runs[0], runs[2], "pad_min 32: sampled tokens differ from the unpadded run");
}

/// 8 greedy lanes over round_stub_target_periodic (period 40) whose prompts repeat the period, so every lane's copy
/// lookup finds a span; `mtp_lands`: MTP drafts with round_stub_draft_periodic (its drafts land) rather than
/// round_stub_draft (they never do, so each lane emits only its bonus token and a shadow span, which needs 2 emitted
/// tokens, can never prove); RoundState::flags `flags`, a `max_rows`-row graph, `rounds` rounds. Checks that every copied
/// draft lands and every lane emits the toy's chain; returns the verify rows per round, the tokens emitted and the
/// final copy statistics (RoundState::cstat).
fn copy_lanes(e: &Env, flags: u32, max_rows: usize, rounds: u32, soft: u32, mtp_lands: bool) -> (Vec<u32>, usize, [u32; dgx_spec::round::CSTAT_WORDS]) {
    let (rows, out, cstat) = copy_lanes_out(e, flags, max_rows, rounds, soft, mtp_lands);
    (rows, out.iter().map(|o| o.len()).sum(), cstat)
}

/// [`copy_lanes`] with each lane's emitted tokens instead of their total.
fn copy_lanes_out(e: &Env, flags: u32, max_rows: usize, rounds: u32, soft: u32, mtp_lands: bool) -> (Vec<u32>, Vec<Vec<i32>>, [u32; dgx_spec::round::CSTAT_WORDS]) {
    use dgx_engine::copy_index::{CopyConfig, CopyIndex};
    use dgx_spec::round::{CopyRound, CSTAT_COMPARED, CSTAT_LOOKUP, CSTAT_PROVED, CSTAT_SHADOWED};
    const CTX: usize = 4096;
    const PERIOD: u32 = 40;
    const BASE: i32 = 5000;
    let n = 8;
    let mut b = bufs(e, n, flags);
    b.max_rows = max_rows as u32;
    b.pad_min = 0;
    let lens: Vec<u32> = (0..n as u32).map(|s| 64 + 9 * s).collect();
    let prompts: Vec<Vec<u32>> = lens.iter().map(|&l| (0..=l).map(|q| (BASE + (q % PERIOD) as i32) as u32).collect()).collect();
    let last: Vec<i32> = prompts.iter().map(|p| *p.last().unwrap() as i32).collect();
    b.reset(&greedy_params(n), &last, &lens, &vec![4; n], 15, 0.0).unwrap();
    let cfg = CopyConfig { nb_log2: 14, ..CopyConfig::default() };
    let mut ix = CopyIndex::new(&e.ctx, &e.module, n, CTX, cfg).unwrap();
    for (s, p) in prompts.iter().enumerate() {
        ix.start_lane(&e.streams[0], s, p).unwrap();
    }
    e.streams[0].synchronize().unwrap();
    let (hist, table, hlen) = ix.ptrs();
    b.copy = Some(CopyRound { hist, table, hlen, ctx_max: CTX as u32, k: cfg.k as u32, nb_log2: cfg.nb_log2, width: 15, c_min: cfg.c_min, seq_max: 31, wide: 31 });
    b.set_soft_rows(soft);
    let target = e.module.function(names::ROUND_STUB_TARGET_PERIODIC).unwrap();
    let draft = e.module.function(if mtp_lands { names::ROUND_STUB_DRAFT_PERIODIC } else { names::ROUND_STUB_DRAFT }).unwrap();
    let st = b.state.device_ptr();
    let (cl, ci, dl, di, vocab, nn) = (b.cand.0.device_ptr(), b.cand.1.device_ptr(), b.dcand.0.device_ptr(), b.dcand.1.device_ptr(), VOCAB, n as u32);
    let (np, per, base) = (n as i32, PERIOD as i32, BASE);
    let mut fwd = |s: &Stream, r: usize| unsafe {
        if r > 0 {
            s.launch(&target, &LaunchConfig::linear(r as u32, 64).with_pdl(true), &mut args![st, cl, ci, vocab, np, per, base]).unwrap();
        }
    };
    let mut drf = |s: &Stream| unsafe {
        if mtp_lands {
            s.launch(&draft, &LaunchConfig::linear(nn, 64).with_pdl(true), &mut args![st, dl, di, vocab, np, per, base]).unwrap();
        } else {
            s.launch(&draft, &LaunchConfig::linear(nn, 64).with_pdl(true), &mut args![st, dl, di, vocab, 25i32, 0u64]).unwrap();
        }
    };
    let [a, bb, c, d] = &e.streams;
    let exec = b.capture(&e.module, [a, bb, c, d], max_rows, &mut |_, _| {}, &mut |_| {}, &mut fwd, &mut |_| {}, &mut drf).unwrap().instantiate().unwrap();
    let s0 = &e.streams[0];
    let mut out = vec![Vec::new(); n];
    let mut rows = Vec::new();
    let mut copied = vec![0u32; n];
    for t in 1..=rounds {
        exec.launch(s0).unwrap();
        s0.synchronize().unwrap();
        let state = b.state.to_vec().unwrap();
        let sv = &state[0];
        assert_eq!(sv.error, 0, "flags {flags}, max_rows {max_rows}, round {t}: device error bits");
        rows.push(sv.rows);
        for (q, o) in out.iter_mut().enumerate() {
            let toks = b.emitted(t, q).unwrap_or_else(|| panic!("round {t} lane {q}: no ring entry"));
            // The drafts copied in round t - 1 are verified in round t: all of them land.
            if copied[q] > 0 {
                assert_eq!(toks.len(), copied[q] as usize + 1, "flags {flags}, max_rows {max_rows}, round {t}, lane {q}: a copied draft was rejected");
            }
            o.extend_from_slice(toks);
        }
        copied = (0..n).map(|q| sv.copy[q]).collect();
    }
    for (q, o) in out.iter().enumerate() {
        let mut p = lens[q];
        let want: Vec<i32> = (0..o.len())
            .map(|_| {
                p += 1;
                BASE + (p % PERIOD) as i32
            })
            .collect();
        assert_eq!(*o, want, "flags {flags}, max_rows {max_rows}: lane {q} is not the greedy chain");
    }
    let tokens: usize = out.iter().map(|o| o.len()).sum();
    let cstat = b.state.to_vec().unwrap()[0].cstat;
    eprintln!("8 copy lanes, flags {flags}, max_rows {max_rows}: rows per round {rows:?}, {tokens} tokens in {rounds} rounds; \
               copy lookups {} shadowed {} compared {} proved {}", cstat[CSTAT_LOOKUP], cstat[CSTAT_SHADOWED], cstat[CSTAT_COMPARED], cstat[CSTAT_PROVED]);
    assert!(rows.iter().all(|&r| r as usize <= max_rows), "flags {flags}, max_rows {max_rows}: {rows:?}");
    (rows, out, cstat)
}

/// Padded row tiers with copy drafts (round_stub_target_periodic), flags 0: 8 lanes
/// that all copy share the rows the round leaves. A 32-row graph gives each 3
/// copied drafts (32 rows a round); a 64-row graph gives each 7 (64 rows, the
/// 64-row tier). Every copied draft lands, and every lane emits the toy's chain.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn eight_copy_lanes_exceed_32_rows() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let r32 = copy_lanes(&e, 0, 32, 16, 0, false);
    let r64 = copy_lanes(&e, 0, 64, 16, 0, false);
    assert!(r64.0.iter().any(|&r| r > 32), "the 64-row graph never verified more than 32 rows: {:?}", r64.0);
    assert!(r64.1 > r32.1, "64 rows a round emit more than 32 ({} vs {} tokens)", r64.1, r32.1);
}

/// Flags 255 and a 64-row graph (the shipped defaults): rows above 32 are for proven copies only
/// (RND_FLAG_S2_COPY_ROWS, RND_FLAG_COPY_PROBE). A greedy lane's unproven copy proposes no drafts but shadows its span
/// (RND_FLAG_COPY_SHADOW); a span that matches the emitted tokens proves the lane, whose copies then get their full
/// window. Here every span matches and MTP drafts land (round_stub_draft_periodic), so lanes must be proven and some
/// rounds must run above 32 rows, as copy-heavy work does on the server (83% of rounds above 32 at 255/64 in one run).
/// With round_stub_draft no draft lands and nothing proves (in one diagnostic run: 120 compared, 0 proved).
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a2_flags_let_proven_copies_exceed_32_rows() {
    use dgx_spec::round::CSTAT_PROVED;
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let (rows, tokens, cstat) = copy_lanes(&e, 255, 64, 16, 0, true);
    let (_, tokens0, _) = copy_lanes(&e, 0, 32, 16, 0, true);
    assert!(cstat[CSTAT_PROVED] > 0, "flags 255: no copy was proven (rows {rows:?})");
    assert!(rows.iter().any(|&r| r > 32), "flags 255, 64 rows: no round above 32 rows: {rows:?}");
    assert!(tokens > tokens0, "flags 255 at 64 rows emit more than flags 0 at 32 ({tokens} vs {tokens0} tokens)");
}

/// Flags 255 and a 64-row graph without copies: MTP drafts get the 32 exact rows only
/// (RND_FLAG_S2_COPY_ROWS), so lanes that want 40 or 64 rows run 32-row rounds, and every lane still emits the toy's
/// greedy chain. (At flags 0 the same caps run 40 and 64 rows: rounds_above_32_rows_run_padded_tiers.)
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a2_flags_keep_mtp_only_rounds_at_32_rows() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let n = 8;
    for caps in [vec![4u32; n], vec![7; n], vec![7, 6, 5, 4, 3, 2, 7, 6]] {
        let mut b = bufs(&e, n, 255);
        b.max_rows = 64;
        let last: Vec<i32> = (0..n as i32).map(|s| 1000 + 7 * s).collect();
        let len: Vec<u32> = (0..n as u32).map(|s| 50 + 13 * s).collect();
        b.reset(&greedy_params(n), &last, &len, &caps, 15, 0.0).unwrap();
        let exec = capture_rows(&e, &b, 20, false, 64);
        let (out, rows) = run_rows(&e, &b, &exec, 24);
        for s in 0..n {
            assert_eq!(out[s], chain(last[s], len[s], out[s].len()), "flags 255, caps {caps:?}: lane {s}");
        }
        assert!(rows[1..].iter().all(|&r| r == 32), "flags 255, caps {caps:?}: rows per round {rows:?}");
    }
}

/// Soft row cap (Mailbox::soft_rows, RoundBufs::set_soft_rows): 8 copy lanes in a 64-row graph at flags 0 run
/// 64-row rounds; with the soft cap at 48 every round runs 48 rows or fewer, copied drafts are trimmed (not rejected:
/// every copied draft still lands), and every lane still emits the toy's chain. At 32 (the second tier) every round
/// runs 32 rows or fewer; a soft cap under 32 is off.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn soft_rows_cap_rounds_and_keep_the_chain() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let (free, tok_free, _) = copy_lanes(&e, 0, 64, 16, 0, false);
    assert!(free.iter().any(|&r| r > 48), "without the soft cap no round ran above 48 rows: {free:?}");
    let (capped, tok_capped, _) = copy_lanes(&e, 0, 64, 16, 48, false);
    assert!(capped.iter().all(|&r| r <= 48), "soft cap 48: {capped:?}");
    assert!(capped[1..].iter().any(|&r| r > 32), "soft cap 48 also held rounds at 32: {capped:?}");
    assert!(tok_capped < tok_free, "48-row rounds emit fewer tokens than 64 ({tok_capped} vs {tok_free})");
    let (exact, tok_exact, _) = copy_lanes(&e, 0, 64, 16, 32, false);
    assert!(exact.iter().all(|&r| r <= 32), "soft cap 32 (the second tier): {exact:?}");
    assert!(tok_exact < tok_capped, "32-row rounds emit fewer tokens than 48 ({tok_exact} vs {tok_capped})");
    let (off, _, _) = copy_lanes(&e, 0, 64, 16, 16, false);
    assert_eq!(off, free, "a soft cap under 32 is off");
}

/// A soft cap of 32 is valid, as are 33 and up: in a 64-row graph, soft caps
/// of 32 and 48 run the same rounds, row for row and token for token per lane, as graphs capped at 32 and 48 rows
/// without a soft cap; a soft cap of 64 (the graph's own cap) or 0 changes nothing. 8 copy lanes at flags 0.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn soft_rows_match_a_graph_of_that_many_rows() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    for cap in [32usize, 48] {
        let (rows_g, out_g, _) = copy_lanes_out(&e, 0, cap, 16, 0, false);
        let (rows_s, out_s, _) = copy_lanes_out(&e, 0, 64, 16, cap as u32, false);
        assert_eq!(rows_s, rows_g, "soft cap {cap} in a 64-row graph vs a {cap}-row graph: rows per round");
        assert_eq!(out_s, out_g, "soft cap {cap} in a 64-row graph vs a {cap}-row graph: tokens per lane");
    }
    let (rows_0, out_0, _) = copy_lanes_out(&e, 0, 64, 16, 0, false);
    let (rows_64, out_64, _) = copy_lanes_out(&e, 0, 64, 16, 64, false);
    assert_eq!((rows_64, out_64), (rows_0, out_0), "soft cap 64 in a 64-row graph is off");
}
