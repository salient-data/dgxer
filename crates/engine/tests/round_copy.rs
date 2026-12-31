//! Copy drafts in the round graph (kernels/round.cu `round_copy`) over
//! the toy models: a periodic target (`round_stub_target_periodic`: the greedy
//! token at position q is BASE + q % PERIOD) repeats every PERIOD tokens, so a
//! lane's last K tokens recur and copies land whole; the draft stub
//! (`round_stub_draft`) disagrees with it, so MTP drafts mostly fail.
//! Greedy output must equal the toy's chain with copy drafts on and off, every
//! copied draft on a periodic lane must be accepted, and a non-periodic lane in
//! the same rounds must keep drafting with MTP. A lone lane's window widens to
//! 31 after a whole copy, and a lane's token budget caps its copies.
//! Copy probe (RND_FLAG_COPY_PROBE): an unproven copy (one that does not
//! follow a copy which landed 2/3 of its drafts) asks for at most 4 drafts; a new
//! request in the slot starts unproven; with the bit off nothing changes.
//! Shadow probe (RND_FLAG_COPY_SHADOW with the probe bit): an unproven copy
//! proposes no drafts and is proven by the tokens MTP then lands; fewer than 2
//! compared tokens never prove; a span that is not history never proves; STOP +
//! START clears it; without the probe bit it does nothing. The emit gate
//! (shadow_min_emit = 7) proves a span only if the lane emitted 7 or more
//! tokens that round: 6 never proves, 7 does, and at 7 tokens the gate changes
//! nothing. Greedy-only shadow (RND_FLAG_SHADOW_GREEDY with the shadow bit): greedy
//! lanes shadow exactly as without the bit; sampled lanes never shadow and probe
//! with 4 drafts exactly as without the shadow bit, also when both share rounds.
//!
//! GPU tests (ignored by default):
//! cargo test --release -p dgx-engine --test round_copy -- --ignored --nocapture

use std::sync::Arc;

use dgx_engine::copy_index::{CopyConfig, CopyIndex};
use dgx_gpu::{Context, LaunchConfig, Module, Stream, args};
use dgx_kernels::names;
use dgx_spec::round::{CSTAT_COMPARED, CSTAT_GATED, CSTAT_H_LAND, CSTAT_H_PROOF, CSTAT_LOOKUP, CSTAT_PROVED, CSTAT_SHADOWED, CSTAT_SHORT, CopyRound, FLAG_COPY_FIRST, FLAG_COPY_PROBE, FLAG_COPY_REMAINDER, FLAG_COPY_SHADOW, FLAG_PROBE_GREEDY, FLAG_S2_COPY_ROWS, FLAG_S2_MIN_TIER, FLAG_SHADOW_GREEDY, LaneOp, OP_START, OP_STOP, RoundBufs, RoundState};
use dgx_spec::sample::{MAX_CAND, SampleSeq};

const VOCAB: i32 = 248_320;
const PERIOD: u32 = 20;
const BASE: i32 = 5000;
const CTX: usize = 4096;

fn mix(a: u32, b: u32, c: u32) -> u32 {
    let mut h = a.wrapping_mul(0x9E3779B1) ^ b.wrapping_add(0x7F4A7C15).wrapping_mul(0x85EBCA77) ^ c.wrapping_add(0x165667B1).wrapping_mul(0xC2B2AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B3C6D);
    h ^= h >> 12;
    h
}

/// The toy target's greedy token after `t` at position `p`, for a lane that is
/// periodic (period `per`) or not.
fn greedy_next(periodic: bool, per: u32, t: i32, p: u32) -> i32 {
    if periodic { BASE + ((p + 1) % per) as i32 } else { (mix(t as u32, p, 0) % VOCAB as u32) as i32 }
}

struct Env {
    ctx: Arc<Context>,
    module: Arc<Module>,
    streams: [Stream; 4],
}

static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn env() -> Env {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let streams = [Stream::new(&ctx).unwrap(), Stream::new(&ctx).unwrap(), Stream::new(&ctx).unwrap(), Stream::new(&ctx).unwrap()];
    Env { ctx, module, streams }
}

/// A lane's prompt through position `len` (its last token is the first verify row).
fn prompt(periodic: bool, per: u32, len: u32, seed: u32) -> Vec<u32> {
    (0..=len).map(|q| if periodic { (BASE + (q % per) as i32) as u32 } else { mix(seed, q, 7) % VOCAB as u32 }).collect()
}

/// Copy drafts in a [`run`]: the first width, the widened one (and the most a
/// sequence verifies), and lane 0's token budget (0: none).
#[derive(Clone, Copy)]
struct Copy {
    width: u32,
    wide: u32,
    room: u32,
}

const S1A: Copy = Copy { width: 15, wide: 15, room: 0 };

struct Run {
    /// Per lane: the emitted tokens.
    out: Vec<Vec<i32>>,
    /// Per round, per lane: (drafts copied for the next round, MTP drafts for it).
    drafts: Vec<Vec<(u32, u32)>>,
    /// Per round, per lane: tokens emitted.
    emitted: Vec<Vec<usize>>,
    /// Per round, per lane: RoundState::copy_proven after the round.
    proven: Vec<Vec<u32>>,
    /// Per round, per lane: RoundState::shadow_n after the round.
    shadow: Vec<Vec<u32>>,
    /// RoundState::cstat after the last round (copy statistics).
    cstat: Vec<u32>,
}

/// Between rounds: after round `t`, with lane 0's copy history length (prompt + emitted tokens), may change the state.
type Poke<'a> = &'a mut dyn FnMut(u32, &mut RoundState, u32);

/// `n` lanes (the first `n_periodic` periodic), MTP cap `cap`, `rounds` rounds
/// run one at a time; copy drafts on or off.
fn run(e: &Env, n: usize, n_periodic: usize, cap: u32, rounds: u32, copy: bool) -> (Vec<Vec<u32>>, Run) {
    run_with(e, n, n_periodic, PERIOD, cap, rounds, copy.then_some(S1A))
}

/// [`run`] with the period of the periodic lanes and the copy settings.
fn run_with(e: &Env, n: usize, n_periodic: usize, per: u32, cap: u32, rounds: u32, copy: Option<Copy>) -> (Vec<Vec<u32>>, Run) {
    run_full(e, n, n_periodic, per, cap, rounds, copy, 0, None)
}

/// [`run_with`] with RoundState flags, and optionally a new request in lane 0 (periodic, its last token at
/// position `len`) posted as STOP + START before round `at + 1`: its prompt replaces lane 0's in the copy index and
/// in the returned prompts, and `Run::out[0]` holds only the new request's tokens (from round `at + 2`).
#[allow(clippy::too_many_arguments)]
fn run_full(e: &Env, n: usize, n_periodic: usize, per: u32, cap: u32, rounds: u32, copy: Option<Copy>, flags: u32, restart: Option<(u32, u32)>) -> (Vec<Vec<u32>>, Run) {
    run_core(e, n, n_periodic, per, cap, rounds, copy, flags, restart, false, None, 0, 0)
}

/// [`run_full`] with the draft stub that follows the periodic target (`landing`: MTP drafts land on periodic lanes),
/// a [`Poke`] after each round, the shadow length gate `min_len` (RoundBufs::shadow_min_len; 0: off) and the shadow emit
/// gate `min_emit` (RoundBufs::shadow_min_emit; 0: off).
#[allow(clippy::too_many_arguments)]
fn run_core(e: &Env, n: usize, n_periodic: usize, per: u32, cap: u32, rounds: u32, copy: Option<Copy>, flags: u32, restart: Option<(u32, u32)>, landing: bool, poke: Option<Poke>, min_len: u32, min_emit: u32) -> (Vec<Vec<u32>>, Run) {
    run_core_t(e, n, n_periodic, per, cap, rounds, copy, flags, restart, landing, poke, min_len, min_emit, &[])
}

/// [`run_core`] with lane s's sampling temperature `temps[s]` (0, greedy, past the end). The stub's best candidate
/// logit is at least 0.05 above the next (round_stub::cand: 0.25 per rank, jitter under 0.2), so at temperature 1e-3 a
/// sampled lane keeps the greedy chain (the next candidate has weight under e^-50) while the kernels treat it as
/// sampled. A sampled lane gets top_k MAX_CAND: with top_k off, sample_prep needs full logits, which the round graph
/// does not pass, so every row reports STATUS_NEED_FULL and the lane emits nothing.
#[allow(clippy::too_many_arguments)]
fn run_core_t(e: &Env, n: usize, n_periodic: usize, per: u32, cap: u32, rounds: u32, copy: Option<Copy>, flags: u32, restart: Option<(u32, u32)>, landing: bool, poke: Option<Poke>, min_len: u32, min_emit: u32, temps: &[f32]) -> (Vec<Vec<u32>>, Run) {
    run_core_r(e, n, n_periodic, per, cap, rounds, copy, flags, restart, landing, poke, min_len, min_emit, temps, 0)
}

/// [`run_core_t`] in a graph of `max_rows` rows (RoundBufs::max_rows, DGX_ROUND_ROWS; 0: 32, as every other run).
#[allow(clippy::too_many_arguments)]
fn run_core_r(e: &Env, n: usize, n_periodic: usize, per: u32, cap: u32, rounds: u32, copy: Option<Copy>, flags: u32, restart: Option<(u32, u32)>, landing: bool, mut poke: Option<Poke>, min_len: u32, min_emit: u32, temps: &[f32], max_rows: u32) -> (Vec<Vec<u32>>, Run) {
    let mut b = RoundBufs::new(&e.ctx, n, VOCAB).unwrap();
    b.flags = flags;
    if max_rows > 0 {
        b.max_rows = max_rows;
        b.pad_min = 0;
    }
    b.shadow_min_len = min_len;
    b.shadow_min_emit = min_emit;
    let lens: Vec<u32> = (0..n as u32).map(|s| 64 + 9 * s).collect();
    let mut prompts: Vec<Vec<u32>> = (0..n).map(|s| prompt(s < n_periodic, per, lens[s], 31 + s as u32)).collect();
    let last: Vec<i32> = prompts.iter().map(|p| *p.last().unwrap() as i32).collect();
    let params: Vec<SampleSeq> = (0..n)
        .map(|s| {
            let t = temps.get(s).copied().unwrap_or(0.0);
            // top_p 1 (off) and top_k MAX_CAND: a sampled lane samples from all the stub's candidates.
            let sampled = t > 0.0;
            SampleSeq { temperature: t, top_k: if sampled { MAX_CAND as i32 } else { 0 }, top_p: if sampled { 1.0 } else { 0.0 }, seed: s as u64, ..Default::default() }
        })
        .collect();
    b.reset(&params, &last, &lens, &vec![cap; n], 15, 0.0).unwrap();
    let mut ix = None;
    if let Some(cp) = copy {
        let cfg = CopyConfig { nb_log2: 14, ..CopyConfig::default() };
        let mut c = CopyIndex::new(&e.ctx, &e.module, n, CTX, cfg).unwrap();
        for (s, p) in prompts.iter().enumerate() {
            c.start_lane(&e.streams[0], s, p).unwrap();
        }
        e.streams[0].synchronize().unwrap();
        let (hist, table, hlen) = c.ptrs();
        b.copy = Some(CopyRound { hist, table, hlen, ctx_max: CTX as u32, k: cfg.k as u32, nb_log2: cfg.nb_log2, width: cp.width, c_min: cfg.c_min, seq_max: cp.wide, wide: cp.wide });
        b.room.as_mut_slice()[0] = cp.room;
        ix = Some(c);
    }
    let target = e.module.function(names::ROUND_STUB_TARGET_PERIODIC).unwrap();
    let draft = e.module.function(if landing { names::ROUND_STUB_DRAFT_PERIODIC } else { names::ROUND_STUB_DRAFT }).unwrap();
    let st = b.state.device_ptr();
    let (cl, ci, dl, di, vocab, nn) = (b.cand.0.device_ptr(), b.cand.1.device_ptr(), b.dcand.0.device_ptr(), b.dcand.1.device_ptr(), VOCAB, n as u32);
    let (np, per, base) = (n_periodic as i32, per as i32, BASE);
    let mut fwd = |s: &Stream, r: usize| unsafe {
        if r > 0 {
            s.launch(&target, &LaunchConfig::linear(r as u32, 64).with_pdl(true), &mut args![st, cl, ci, vocab, np, per, base]).unwrap();
        }
    };
    let mut drf = |s: &Stream| unsafe {
        if landing {
            s.launch(&draft, &LaunchConfig::linear(nn, 64).with_pdl(true), &mut args![st, dl, di, vocab, np, per, base]).unwrap();
        } else {
            s.launch(&draft, &LaunchConfig::linear(nn, 64).with_pdl(true), &mut args![st, dl, di, vocab, 25i32, 0u64]).unwrap();
        }
    };
    let [a, bb, c, d] = &e.streams;
    let exec = b.capture(&e.module, [a, bb, c, d], (max_rows as usize).max(32), &mut |_, _| {}, &mut |_| {}, &mut fwd, &mut |_| {}, &mut drf).unwrap().instantiate().unwrap();
    let mut r = Run { out: vec![Vec::new(); n], drafts: Vec::new(), emitted: Vec::new(), proven: Vec::new(), shadow: Vec::new(), cstat: Vec::new() };
    for t in 1..=rounds {
        if let Some((at, len)) = restart
            && t == at + 1
        {
            let p2 = prompt(true, per as u32, len, 99); // `per` is the i32 kernel argument here
            b.post(LaneOp { op: OP_STOP, lane: 0, ..Default::default() });
            b.post(LaneOp { op: OP_START, lane: 0, state_slot: 0, ple_slot: 0, page_row: 0, len, last_token: *p2.last().unwrap() as i32, seed: 0, ..Default::default() });
            prompts[0] = p2;
        }
        exec.launch(&e.streams[0]).unwrap();
        e.streams[0].synchronize().unwrap();
        let mut state = b.state.to_vec().unwrap();
        let st = &state[0];
        assert_eq!(st.error, 0, "round {t}: device error bits");
        r.drafts.push((0..n).map(|s| if st.copy[s] > 0 { (st.n_drafts[s], 0) } else { (0, st.n_drafts[s]) }).collect());
        r.proven.push(st.copy_proven[..n].to_vec());
        r.shadow.push(st.shadow_n[..n].to_vec());
        r.cstat = st.cstat.to_vec();
        let mut em = Vec::new();
        for (s, o) in r.out.iter_mut().enumerate() {
            let toks = b.emitted(t, s).unwrap_or_else(|| panic!("round {t} lane {s}: no ring entry"));
            em.push(toks.len());
            o.extend_from_slice(toks);
        }
        r.emitted.push(em);
        if let Some(f) = poke.as_mut() {
            let m0 = (prompts[0].len() + r.out[0].len()) as u32;
            f(t, &mut state[0], m0);
            b.state.copy_from_host(&state).unwrap();
        }
        if restart.is_some_and(|(at, _)| t == at + 1) {
            // This round verified the old request's rows (and round_copy appended them to the old history) before
            // round_lanes applied STOP + START: drop them, and restart lane 0's copy history now, as the engine does
            // for a new request, before the new request's first round.
            r.out[0].clear();
            if let Some(c) = ix.as_mut() {
                c.start_lane(&e.streams[0], 0, &prompts[0]).unwrap();
                e.streams[0].synchronize().unwrap();
            }
        }
    }
    drop(ix);
    (prompts, r)
}

/// The toy's greedy chain after each lane's prompt.
fn check_chain(prompts: &[Vec<u32>], n_periodic: usize, out: &[Vec<i32>], what: &str) {
    check_chain_per(prompts, n_periodic, PERIOD, out, what)
}

fn check_chain_per(prompts: &[Vec<u32>], n_periodic: usize, per: u32, out: &[Vec<i32>], what: &str) {
    for (s, o) in out.iter().enumerate() {
        let (mut t, mut p) = (*prompts[s].last().unwrap() as i32, prompts[s].len() as u32 - 1);
        let want: Vec<i32> = (0..o.len())
            .map(|_| {
                t = greedy_next(s < n_periodic, per, t, p);
                p += 1;
                t
            })
            .collect();
        assert_eq!(*o, want, "{what}: lane {s} is not the greedy chain");
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn copies_land_whole_and_greedy_output_is_unchanged() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let rounds = 30;
    let (prompts, on) = run(&e, 1, 1, 6, rounds, true);
    let (_, off) = run(&e, 1, 1, 6, rounds, false);
    check_chain(&prompts, 1, &on.out, "copy on");
    check_chain(&prompts, 1, &off.out, "copy off");
    let n = on.out[0].len().min(off.out[0].len());
    assert_eq!(on.out[0][..n], off.out[0][..n], "copy on and off emit the same tokens");
    // Every copied draft is accepted: round t's copies are verified in round t + 1.
    let mut copied = 0;
    for t in 0..rounds as usize - 1 {
        let (c, _) = on.drafts[t][0];
        if c > 0 {
            copied += 1;
            assert_eq!(on.emitted[t + 1][0], c as usize + 1, "round {}: {c} copied drafts, not all accepted", t + 2);
        }
    }
    assert!(copied >= rounds as usize - 2, "a periodic lane copies every round after the first ({copied} of {rounds})");
    let (t_on, t_off) = (on.out[0].len(), off.out[0].len());
    eprintln!("1 periodic lane, {rounds} rounds: copy on {t_on} tokens ({:.1}/round), off {t_off} ({:.1}/round)", t_on as f64 / rounds as f64, t_off as f64 / rounds as f64);
    assert!(t_on >= 10 * rounds as usize, "copy rounds of 15 drafts: about 16 tokens a round");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_copying_lane_and_an_mtp_lane_share_rounds() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let rounds = 30;
    // Lane 0 periodic (copies), lanes 1 and 2 not (MTP at cap 6). The window may
    // widen to 31 only for a lone lane, so lane 0 copies at most 15 here.
    let (prompts, on) = run_with(&e, 3, 1, PERIOD, 6, rounds, Some(Copy { width: 15, wide: 31, room: 0 }));
    check_chain(&prompts, 1, &on.out, "mixed lanes, copy on");
    let (_, off) = run(&e, 3, 1, 6, rounds, false);
    for s in 0..3 {
        let n = on.out[s].len().min(off.out[s].len());
        assert_eq!(on.out[s][..n], off.out[s][..n], "lane {s}: copy on and off emit the same tokens");
    }
    let mut shared = 0;
    for (t, d) in on.drafts.iter().enumerate() {
        let rows: u32 = d.iter().map(|&(c, m)| 1 + c + m).sum();
        assert!(rows <= 32, "round {}: {rows} rows for the next round", t + 1);
        assert!(d[1].0 == 0 && d[2].0 == 0, "round {}: a non-periodic lane copied", t + 1);
        assert!(d[0].0 <= 15, "round {}: {} copied drafts with three lanes running", t + 1, d[0].0);
        if d[0].0 > 0 && d[1].1 > 0 && d[2].1 > 0 {
            shared += 1;
        }
    }
    assert!(shared >= rounds as usize / 2, "lane 0 copies while lanes 1 and 2 draft with MTP ({shared} of {rounds} rounds)");
    eprintln!("mixed: {} / {} / {} tokens in {rounds} rounds; {shared} rounds with copy and MTP lanes together", on.out[0].len(), on.out[1].len(), on.out[2].len());
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_lone_lane_widens_to_31_after_a_whole_copy() {
    // Period 40: the latest earlier occurrence of the last K tokens is 40 back, so
    // a copy may run 31 tokens. The first copy is 15 wide; once it lands whole,
    // the lone lane copies 31; greedy output stays the toy's chain.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let (rounds, per) = (20, 40);
    let wide = Copy { width: 15, wide: 31, room: 0 };
    let (prompts, on) = run_with(&e, 1, 1, per, 6, rounds, Some(wide));
    check_chain_per(&prompts, 1, per, &on.out, "lone lane, window 15 -> 31");
    let copies: Vec<u32> = on.drafts.iter().map(|d| d[0].0).filter(|&c| c > 0).collect();
    assert_eq!(copies.first(), Some(&15), "the first copy is 15 wide: {copies:?}");
    assert!(copies[1..].iter().all(|&c| c == 31), "after a whole copy a lone lane copies 31: {copies:?}");
    for t in 0..rounds as usize - 1 {
        let (c, _) = on.drafts[t][0];
        if c > 0 {
            assert_eq!(on.emitted[t + 1][0], c as usize + 1, "round {}: {c} copied drafts, not all accepted", t + 2);
        }
    }
    let n = on.out[0].len();
    eprintln!("lone lane, window 15 -> 31: {n} tokens in {rounds} rounds ({:.1}/round)", n as f64 / rounds as f64);
    assert!(n >= 25 * rounds as usize, "copy rounds of 31 drafts: about 32 tokens a round");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_lanes_budget_caps_its_copies() {
    // Budget 70 tokens: no copy may verify past it (copied drafts + the bonus
    // token on top of what the lane has emitted).
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let (rounds, per, room) = (12, 40, 70u32);
    let (prompts, on) = run_with(&e, 1, 1, per, 6, rounds, Some(Copy { width: 15, wide: 31, room }));
    check_chain_per(&prompts, 1, per, &on.out, "budget 70");
    let mut done = 0usize;
    let mut capped = false;
    for t in 0..rounds as usize {
        done += on.emitted[t][0];
        let (c, _) = on.drafts[t][0];
        if c > 0 {
            assert!(done + c as usize + 1 <= room as usize, "round {}: {done} emitted, {c} copied drafts pass the budget {room}", t + 1);
            capped |= done + c as usize + 1 == room as usize;
        }
    }
    assert!(capped, "a copy ends exactly at the budget");
    eprintln!("budget {room}: {} tokens in {rounds} rounds", on.out[0].len());
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn without_the_probe_bit_copies_are_never_probes() {
    // Copy-first on, probe bit off: the first copy is 15 wide and copy_proven stays 0 in every round; greedy output
    // equals the toy's chain and the plain copy-first run.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let rounds = 20;
    let (prompts, on) = run_full(&e, 1, 1, PERIOD, 6, rounds, Some(S1A), FLAG_COPY_FIRST, None);
    check_chain(&prompts, 1, &on.out, "copy-first, no probe");
    let copies: Vec<u32> = on.drafts.iter().map(|d| d[0].0).filter(|&c| c > 0).collect();
    assert_eq!(copies.first(), Some(&15), "without the probe bit the first copy is 15 wide: {copies:?}");
    assert!(on.proven.iter().all(|p| p.iter().all(|&v| v == 0)), "copy_proven set with the probe bit off");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_probe_copies_4_then_the_full_window_once_it_lands() {
    // Probe bit on: the first copy (unproven) asks for 4 drafts; it lands whole, so the lane is proven and copies
    // 15 from then on; every copied draft is accepted and greedy output is the toy's chain.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let rounds = 20;
    let (prompts, on) = run_full(&e, 1, 1, PERIOD, 6, rounds, Some(S1A), FLAG_COPY_FIRST | FLAG_COPY_PROBE, None);
    check_chain(&prompts, 1, &on.out, "probe on");
    let copies: Vec<u32> = on.drafts.iter().map(|d| d[0].0).filter(|&c| c > 0).collect();
    assert_eq!(copies.first(), Some(&4), "the first (unproven) copy is a 4-draft probe: {copies:?}");
    assert!(copies.len() >= 3 && copies[1..].iter().all(|&c| c == 15), "after a landed probe the lane copies 15: {copies:?}");
    for t in 0..rounds as usize - 1 {
        let (c, _) = on.drafts[t][0];
        if c > 0 {
            assert_eq!(on.emitted[t + 1][0], c as usize + 1, "round {}: {c} copied drafts, not all accepted", t + 2);
        }
    }
    assert!(on.proven.iter().any(|p| p[0] == 1), "the lane is never proven");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_new_request_in_the_slot_starts_unproven() {
    // Lane 0 copies 15 (proven) by round 8; STOP + START a new periodic request in the same slot after round 10:
    // copy_proven is 0 in the round that applies the ops, and the new request's first copy is a 4-draft probe.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let (rounds, at) = (20u32, 10u32);
    let (prompts, on) = run_full(&e, 1, 1, PERIOD, 6, rounds, Some(S1A), FLAG_COPY_FIRST | FLAG_COPY_PROBE, Some((at, 300)));
    let before: Vec<u32> = on.drafts[..at as usize].iter().map(|d| d[0].0).filter(|&c| c > 0).collect();
    assert!(before.contains(&15) && on.proven[..at as usize].iter().any(|p| p[0] == 1), "lane 0 is proven before the restart: {before:?}");
    assert_eq!(on.proven[at as usize][0], 0, "copy_proven survives STOP + START");
    let after: Vec<u32> = on.drafts[at as usize..].iter().map(|d| d[0].0).filter(|&c| c > 0).collect();
    assert_eq!(after.first(), Some(&4), "the new request's first copy is a probe: {after:?}");
    check_chain(&prompts, 1, &on.out, "after the restart");
}

const SHADOW: u32 = FLAG_COPY_FIRST | FLAG_COPY_PROBE | FLAG_COPY_SHADOW;

/// The copied-draft counts of lane 0, round by round.
fn copies0(r: &Run) -> Vec<u32> {
    r.drafts.iter().map(|d| d[0].0).collect()
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_shadow_probe_is_proven_by_landed_mtp_tokens_then_copies_15() {
    // Shadow on, MTP drafts land (periodic draft stub, cap 6): the first copy proposes no drafts (the lane drafts MTP),
    // the tokens MTP lands match its span, so the next copy is proven and 15 wide; no copy is ever a 4-draft probe;
    // every copied draft is accepted and greedy output is the toy's chain.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let rounds = 20;
    let (prompts, on) = run_core(&e, 1, 1, PERIOD, 6, rounds, Some(S1A), SHADOW, None, true, None, 0, 0);
    check_chain(&prompts, 1, &on.out, "shadow on, MTP lands");
    let c = copies0(&on);
    let first = c.iter().position(|&x| x > 0).unwrap_or_else(|| panic!("the lane never copies: {c:?}"));
    assert!(first >= 1 && on.shadow[..first].iter().any(|s| s[0] > 0), "no shadow round before the first copy: {c:?}");
    assert!(on.drafts[..first].iter().all(|d| d[0].1 > 0), "the lane drafts MTP while unproven: {:?}", &on.drafts[..first]);
    assert!(c.iter().all(|&x| x == 0 || x == 15), "a shadow lane copies 0 or 15, never a 4-draft probe: {c:?}");
    assert!(c.iter().filter(|&&x| x == 15).count() >= rounds as usize / 2, "the proven lane keeps copying: {c:?}");
    // Copy statistics: the first span was shadowed, compared and proved; landed copies are counted by match length
    // (the periodic lanes match the cap, 32), and the gate (off) dropped nothing.
    let k = &on.cstat;
    assert!(k[CSTAT_LOOKUP] >= k[CSTAT_SHADOWED] && k[CSTAT_SHADOWED] >= 1, "lookups {} shadowed {}", k[CSTAT_LOOKUP], k[CSTAT_SHADOWED]);
    assert!(k[CSTAT_COMPARED] >= k[CSTAT_PROVED] && k[CSTAT_PROVED] >= 1, "compared {} proved {}", k[CSTAT_COMPARED], k[CSTAT_PROVED]);
    assert_eq!(k[CSTAT_GATED], 0, "the gate is off");
    assert_eq!(k[CSTAT_H_PROOF..][..33].iter().sum::<u32>(), k[CSTAT_PROVED], "one proof-length entry per proof");
    let landed: u32 = k[CSTAT_H_LAND..][..33].iter().sum();
    assert!(landed >= c.iter().filter(|&&x| x > 0).count() as u32 - 1, "landed copies counted: {landed}");
    assert_eq!(k[CSTAT_H_LAND + 32], landed, "periodic copies match at the cap (32): {:?}", &k[CSTAT_H_LAND..][..33]);
    for (t, &x) in c.iter().enumerate().take(rounds as usize - 1) {
        if x > 0 {
            assert_eq!(on.emitted[t + 1][0], x as usize + 1, "round {}: {x} copied drafts, not all accepted", t + 2);
        }
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_shadow_probe_never_proves_on_fewer_than_2_compared_tokens() {
    // Shadow on, MTP drafts fail on the periodic lane (round_stub_draft): each round emits only the bonus token, so a
    // shadow span is compared with 1 token and never proves; the lane never copies and drafts MTP every round.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let rounds = 20;
    let (prompts, on) = run_core(&e, 1, 1, PERIOD, 6, rounds, Some(S1A), SHADOW, None, false, None, 0, 0);
    check_chain(&prompts, 1, &on.out, "shadow on, MTP fails");
    assert!(on.emitted.iter().all(|em| em[0] <= 1), "the setup needs 1 token a round: {:?}", on.emitted);
    assert!(on.shadow.iter().any(|s| s[0] > 0), "the lane never has a shadow span (the test would be vacuous)");
    assert!(copies0(&on).iter().all(|&x| x == 0), "a span compared with 1 token proved: {:?}", copies0(&on));
    assert!(on.proven.iter().all(|p| p[0] == 0), "copy_proven set from 1 compared token");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_shadow_span_that_is_not_history_never_proves() {
    // Shadow on, MTP lands. After round 1 (the lane is unproven and does not copy) its shadow span is replaced by one
    // that starts at the history's end (the tokens round 2 appends there would match themselves), or past the context
    // (4 x CTX): round 2 does not prove, nothing faults, and round 2's own real span proves the lane in round 3.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let rounds = 10;
    for past in [false, true] {
        let mut planted = 0;
        let mut poke = |t: u32, st: &mut RoundState, m0: u32| {
            if t == 1 {
                st.shadow_pos[0] = if past { 4 * CTX as u32 } else { m0 };
                st.shadow_n[0] = 15;
                planted += 1;
            }
        };
        let (prompts, on) = run_core(&e, 1, 1, PERIOD, 6, rounds, Some(S1A), SHADOW, None, true, Some(&mut poke), 0, 0);
        assert_eq!(planted, 1);
        check_chain(&prompts, 1, &on.out, "planted span");
        assert_eq!(on.drafts[0][0].0, 0, "past={past}: the lane copied in round 1 (it must be unproven there)");
        assert_eq!(on.proven[1][0], 0, "past={past}: round 2 proved from a span outside the history");
        assert_eq!(on.drafts[1][0].0, 0, "past={past}: the lane copied after the planted span");
        assert!(on.shadow[1][0] > 0, "past={past}: round 2 kept no real span");
        assert!(on.proven[2..].iter().any(|p| p[0] == 1), "past={past}: the lane never proves after the planted span");
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_new_request_clears_the_shadow_state() {
    // Shadow on, MTP lands: lane 0 is proven and copies 15 before the restart; after STOP + START copy_proven and
    // shadow_n are 0, and the new request starts with a shadow round (no copy) before it copies 15 again.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let (rounds, at) = (20u32, 10u32);
    let (prompts, on) = run_core(&e, 1, 1, PERIOD, 6, rounds, Some(S1A), SHADOW, Some((at, 300)), true, None, 0, 0);
    let c = copies0(&on);
    assert!(c[..at as usize].contains(&15) && on.proven[..at as usize].iter().any(|p| p[0] == 1), "lane 0 is proven before the restart: {c:?}");
    assert_eq!(on.proven[at as usize][0], 0, "copy_proven survives STOP + START");
    assert_eq!(on.shadow[at as usize][0], 0, "shadow_n survives STOP + START");
    let after = &c[at as usize..];
    let first = after.iter().position(|&x| x > 0).unwrap_or_else(|| panic!("the new request never copies: {c:?}"));
    assert!(first >= 1 && after[first] == 15, "the new request starts unproven (a shadow round), then copies 15: {c:?}");
    check_chain(&prompts, 1, &on.out, "after the restart");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn the_shadow_bit_without_the_probe_bit_does_nothing() {
    // FLAG_COPY_SHADOW without FLAG_COPY_PROBE: the same drafts, tokens and state as copy-first alone, with either
    // draft stub; shadow_n and copy_proven stay 0.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let rounds = 20;
    for landing in [false, true] {
        let (prompts, a) = run_core(&e, 1, 1, PERIOD, 6, rounds, Some(S1A), FLAG_COPY_FIRST, None, landing, None, 0, 0);
        let (_, b) = run_core(&e, 1, 1, PERIOD, 6, rounds, Some(S1A), FLAG_COPY_FIRST | FLAG_COPY_SHADOW, None, landing, None, 0, 0);
        check_chain(&prompts, 1, &b.out, "shadow bit alone");
        assert_eq!(a.drafts, b.drafts, "landing={landing}: drafts differ with the shadow bit alone");
        assert_eq!(a.out, b.out, "landing={landing}: tokens differ with the shadow bit alone");
        assert!(b.shadow.iter().chain(b.proven.iter()).all(|v| v[0] == 0), "landing={landing}: shadow or proven state set");
        assert_eq!(copies0(&b).iter().find(|&&x| x > 0), Some(&15), "landing={landing}: the first copy is 15 wide");
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_length_gate_above_the_match_never_shadows() {
    // Shadow on, MTP lands; periodic lanes match at the cap (32). Gate 33: every unproven copy is dropped before it is
    // shadowed, so the lane never proves or copies and drafts MTP; gate 32 (the match length) behaves as no gate.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let rounds = 16;
    let (prompts, gated) = run_core(&e, 1, 1, PERIOD, 6, rounds, Some(S1A), SHADOW, None, true, None, 33, 0);
    check_chain(&prompts, 1, &gated.out, "gate 33");
    assert!(copies0(&gated).iter().all(|&x| x == 0), "a gated lane copied: {:?}", copies0(&gated));
    assert!(gated.shadow.iter().all(|v| v[0] == 0) && gated.proven.iter().all(|v| v[0] == 0), "a gated span was shadowed or proved");
    assert!(gated.cstat[CSTAT_GATED] >= rounds / 2 && gated.cstat[CSTAT_SHADOWED] == 0, "gated {} shadowed {}", gated.cstat[CSTAT_GATED], gated.cstat[CSTAT_SHADOWED]);
    let (_, at) = run_core(&e, 1, 1, PERIOD, 6, rounds, Some(S1A), SHADOW, None, true, None, 32, 0);
    let (_, off) = run_core(&e, 1, 1, PERIOD, 6, rounds, Some(S1A), SHADOW, None, true, None, 0, 0);
    assert_eq!(at.drafts, off.drafts, "a gate at the match length changes nothing");
    assert_eq!(at.out, off.out);
    assert_eq!(at.cstat[CSTAT_GATED], 0);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn an_emit_gate_at_7_proves_on_7_emitted_tokens_and_never_on_6() {
    // Shadow on, MTP lands (periodic draft stub): an unproven lane emits cap + 1 tokens a round. Cap 5 (6 tokens) under
    // the gate at 7: every matching span is counted short, the lane never proves or copies and drafts MTP. Cap 6
    // (7 tokens) under the gate at 7: the same drafts and tokens as with the gate off, and nothing is counted short.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let rounds = 16;
    let (prompts, six) = run_core(&e, 1, 1, PERIOD, 5, rounds, Some(S1A), SHADOW, None, true, None, 0, 7);
    check_chain(&prompts, 1, &six.out, "cap 5, gate 7");
    assert_eq!(six.emitted.iter().map(|em| em[0]).max(), Some(6), "the setup needs at most 6 tokens a round, and 6: {:?}", six.emitted);
    assert!(six.shadow.iter().any(|s| s[0] > 0), "the lane never has a shadow span (the test would be vacuous)");
    assert!(copies0(&six).iter().all(|&x| x == 0), "6 emitted tokens proved under the gate at 7: {:?}", copies0(&six));
    assert!(six.proven.iter().all(|p| p[0] == 0), "copy_proven set from 6 emitted tokens");
    let k = &six.cstat;
    assert!(k[CSTAT_SHORT] >= rounds / 2 && k[CSTAT_PROVED] == 0, "short {} proved {}", k[CSTAT_SHORT], k[CSTAT_PROVED]);
    let (_, six_off) = run_core(&e, 1, 1, PERIOD, 5, rounds, Some(S1A), SHADOW, None, true, None, 0, 0);
    assert!(copies0(&six_off).contains(&15) && six_off.cstat[CSTAT_SHORT] == 0, "without the gate 6 tokens prove: {:?}", copies0(&six_off));

    let (prompts, seven) = run_core(&e, 1, 1, PERIOD, 6, rounds, Some(S1A), SHADOW, None, true, None, 0, 7);
    let (_, off) = run_core(&e, 1, 1, PERIOD, 6, rounds, Some(S1A), SHADOW, None, true, None, 0, 0);
    check_chain(&prompts, 1, &seven.out, "cap 6, gate 7");
    let first = copies0(&seven).iter().position(|&x| x > 0).unwrap_or_else(|| panic!("7 emitted tokens never proved: {:?}", copies0(&seven)));
    // Round `first` compared the span with its emitted tokens, proved and copied.
    assert_eq!(seven.emitted[first][0], 7, "the proving round needs 7 tokens: {:?}", &seven.emitted[..=first]);
    assert_eq!(seven.drafts, off.drafts, "a gate at the emitted count changes the drafts");
    assert_eq!(seven.out, off.out);
    assert!(seven.cstat[CSTAT_SHORT] == 0 && seven.cstat[CSTAT_PROVED] >= 1, "short {} proved {}", seven.cstat[CSTAT_SHORT], seven.cstat[CSTAT_PROVED]);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn greedy_only_shadow_shadows_greedy_lanes_and_probes_sampled_ones() {
    // MTP lands (periodic draft stub), cap 6, two periodic lanes, rounds one at a time. With SHADOW | FLAG_SHADOW_GREEDY:
    // (a) two greedy lanes run exactly as under SHADOW (the bit changes nothing for greedy lanes);
    // (b) two sampled lanes (temperature 1e-3) run exactly as under the probe without the shadow bit, and never shadow;
    // (c) a greedy and a sampled lane in the same rounds: the greedy lane shadows and copies 0 or 15, the sampled
    //     lane never shadows and starts with a 4-draft probe.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let rounds = 20;
    let sg = SHADOW | FLAG_SHADOW_GREEDY;
    let probe = FLAG_COPY_FIRST | FLAG_COPY_PROBE;
    let lanes = |r: &Run, s: usize| -> Vec<u32> { r.drafts.iter().map(|d| d[s].0).collect() };

    let (prompts, a) = run_core_t(&e, 2, 2, PERIOD, 6, rounds, Some(S1A), sg, None, true, None, 0, 0, &[0.0, 0.0]);
    let (_, a0) = run_core_t(&e, 2, 2, PERIOD, 6, rounds, Some(S1A), SHADOW, None, true, None, 0, 0, &[0.0, 0.0]);
    // check_chain passes an empty output, so each run first checks that every lane emitted (MTP lands: about 7 tokens
    // a round; a lane whose rows report STATUS_NEED_FULL emits none).
    let emits = |r: &Run, what: &str| assert!(r.out.iter().all(|o| o.len() >= rounds as usize / 2), "{what}: a lane emitted under {} tokens: {:?}", rounds / 2, r.emitted);
    emits(&a, "greedy lanes");
    check_chain(&prompts, 2, &a.out, "greedy lanes, greedy-only shadow");
    assert!((0..2).all(|l| a.shadow.iter().any(|s| s[l] > 0)), "a greedy lane never shadows (the test would be vacuous)");
    assert_eq!((&a.drafts, &a.out, &a.shadow, &a.cstat), (&a0.drafts, &a0.out, &a0.shadow, &a0.cstat), "the bit changed greedy lanes");

    let hot = [1e-3f32, 1e-3];
    let (prompts, b) = run_core_t(&e, 2, 2, PERIOD, 6, rounds, Some(S1A), sg, None, true, None, 0, 0, &hot);
    let (_, b0) = run_core_t(&e, 2, 2, PERIOD, 6, rounds, Some(S1A), probe, None, true, None, 0, 0, &hot);
    emits(&b, "sampled lanes");
    check_chain(&prompts, 2, &b.out, "sampled lanes at 1e-3 keep the greedy chain");
    assert!(b.shadow.iter().all(|s| s[0] == 0 && s[1] == 0), "a sampled lane shadowed");
    assert_eq!(b.cstat[CSTAT_SHADOWED], 0, "shadowed spans counted on sampled lanes");
    assert!(lanes(&b, 0).contains(&4) && lanes(&b, 1).contains(&4), "sampled lanes never probe with 4 drafts: {:?} {:?}", lanes(&b, 0), lanes(&b, 1));
    assert_eq!((&b.drafts, &b.out), (&b0.drafts, &b0.out), "sampled lanes differ from the probe without the shadow bit");

    let (prompts, c) = run_core_t(&e, 2, 2, PERIOD, 6, rounds, Some(S1A), sg, None, true, None, 0, 0, &[0.0, 1e-3]);
    emits(&c, "mixed lanes");
    check_chain(&prompts, 2, &c.out, "mixed lanes");
    assert!(c.shadow.iter().any(|s| s[0] > 0), "the greedy lane never shadows");
    assert!(c.shadow.iter().all(|s| s[1] == 0), "the sampled lane shadowed");
    assert!(lanes(&c, 0).iter().all(|&x| x == 0 || x == 15) && lanes(&c, 0).contains(&15), "greedy lane copies: {:?}", lanes(&c, 0));
    let first = lanes(&c, 1).into_iter().find(|&x| x > 0);
    assert_eq!(first, Some(4), "the sampled lane's first copy is not a 4-draft probe: {:?}", lanes(&c, 1));
}

/// Rows each round verifies: every running lane's bonus row plus its drafts (copied or MTP), from [`Run::drafts`].
fn rows_of(r: &Run) -> Vec<u32> {
    r.drafts.iter().map(|d| d.iter().map(|&(c, m)| 1 + c + m).sum()).collect()
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn greedy_only_probe_runs_sampled_lanes_as_without_the_probe_bit() {
    // Shadow, greedy-only shadow and greedy-only probe. MTP lands (periodic draft stub), cap 6, two periodic lanes, rounds one at a time:
    // (a) greedy lanes run exactly as without FLAG_PROBE_GREEDY (127's greedy lanes: shadow, then 15-wide copies);
    // (b) sampled lanes (temperature 1e-3, top_k 64) run exactly as with copy-first alone (no probe, no shadow);
    // (c) a greedy and a sampled lane in the same rounds: the greedy lane shadows, the sampled lane's first copy is 15.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let rounds = 20;
    let sg = SHADOW | FLAG_SHADOW_GREEDY;
    let a2 = sg | FLAG_PROBE_GREEDY;
    let lanes = |r: &Run, s: usize| -> Vec<u32> { r.drafts.iter().map(|d| d[s].0).collect() };
    let emits = |r: &Run, what: &str| assert!(r.out.iter().all(|o| o.len() >= rounds as usize / 2), "{what}: a lane emitted under {} tokens: {:?}", rounds / 2, r.emitted);

    let (prompts, a) = run_core_t(&e, 2, 2, PERIOD, 6, rounds, Some(S1A), a2, None, true, None, 0, 0, &[0.0, 0.0]);
    let (_, a0) = run_core_t(&e, 2, 2, PERIOD, 6, rounds, Some(S1A), sg, None, true, None, 0, 0, &[0.0, 0.0]);
    emits(&a, "greedy lanes");
    check_chain(&prompts, 2, &a.out, "greedy lanes, A2");
    assert!((0..2).all(|l| a.shadow.iter().any(|s| s[l] > 0)), "a greedy lane never shadows (the test would be vacuous)");
    assert_eq!((&a.drafts, &a.out, &a.shadow, &a.cstat), (&a0.drafts, &a0.out, &a0.shadow, &a0.cstat), "the bit changed greedy lanes");

    let hot = [1e-3f32, 1e-3];
    let (prompts, b) = run_core_t(&e, 2, 2, PERIOD, 6, rounds, Some(S1A), a2, None, true, None, 0, 0, &hot);
    let (_, b0) = run_core_t(&e, 2, 2, PERIOD, 6, rounds, Some(S1A), FLAG_COPY_FIRST, None, true, None, 0, 0, &hot);
    emits(&b, "sampled lanes");
    check_chain(&prompts, 2, &b.out, "sampled lanes at 1e-3 keep the greedy chain");
    assert!(b.shadow.iter().all(|s| s[0] == 0 && s[1] == 0) && b.cstat[CSTAT_SHADOWED] == 0, "a sampled lane shadowed");
    assert!((0..2).all(|l| lanes(&b, l).iter().all(|&x| x != 4) && lanes(&b, l).contains(&15)), "sampled lanes probed or never copied 15: {:?} {:?}", lanes(&b, 0), lanes(&b, 1));
    assert_eq!((&b.drafts, &b.out), (&b0.drafts, &b0.out), "sampled lanes differ from copy-first alone");

    let (prompts, c) = run_core_t(&e, 2, 2, PERIOD, 6, rounds, Some(S1A), a2, None, true, None, 0, 0, &[0.0, 1e-3]);
    emits(&c, "mixed lanes");
    check_chain(&prompts, 2, &c.out, "mixed lanes");
    assert!(c.shadow.iter().any(|s| s[0] > 0) && c.shadow.iter().all(|s| s[1] == 0), "shadow on the wrong lane");
    assert_eq!(lanes(&c, 1).into_iter().find(|&x| x > 0), Some(15), "the sampled lane's first copy is not 15 wide: {:?}", lanes(&c, 1));
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_40_row_cap_with_the_min_tier_bit_keeps_copy_rounds_at_32() {
    // With DGX_ROUND_ROWS=40, round_copy grants copy rows up to 40, and FLAG_S2_MIN_TIER then trims
    // every round of 33..40 rows back to 32, so the 40-row body almost never runs (one served workload: 5350 rounds at
    // 32 rows, 532 at 40). Eight greedy periodic lanes, MTP lands, cap 6, a 40-row graph: without the bit (119) copy rounds run
    // 33..40 rows; with it (127) far fewer do. Every round stays within 40 rows and every lane keeps the greedy chain.
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let e = env();
    let rounds = 24;
    let all = FLAG_COPY_FIRST | FLAG_COPY_REMAINDER | FLAG_S2_COPY_ROWS | FLAG_S2_MIN_TIER | FLAG_COPY_PROBE | FLAG_COPY_SHADOW | FLAG_SHADOW_GREEDY;
    let n = 8;
    let mut above = Vec::new();
    for flags in [all & !FLAG_S2_MIN_TIER, all] {
        let (prompts, r) = run_core_r(&e, n, n, PERIOD, 6, rounds, Some(S1A), flags, None, true, None, 0, 0, &[], 40);
        assert!(r.out.iter().all(|o| o.len() >= rounds as usize / 2), "flags {flags}: a lane emitted under {} tokens: {:?}", rounds / 2, r.emitted);
        check_chain(&prompts, n, &r.out, "8 lanes in a 40-row graph");
        let rows = rows_of(&r);
        assert!(rows.iter().all(|&x| x <= 40), "flags {flags}: a round above 40 rows: {rows:?}");
        let k = rows.iter().filter(|&&x| x > 32).count();
        eprintln!("flags {flags}: rows per round {rows:?} ({k} above 32)");
        above.push(k);
    }
    assert!(above[0] >= rounds as usize / 4, "119 at 40 rows: only {} rounds above 32 (the test would be vacuous)", above[0]);
    assert!(above[1] < above[0], "the min-tier bit did not keep copy rounds at 32: {above:?} rounds above 32 (119, 127)");
}
