//! The round graph without a drafter ([`RoundBufs::drafter`] false): it can be captured and launched in a build that has no
//! `mtp_draft_pick`, its draft loop never runs, and each session gets one token a round.

use std::sync::Arc;

use dgx_gpu::{Context, GraphExec, LaunchConfig, Module, Stream, args};
use dgx_kernels::{names, under_test};
use dgx_spec::round::{LaneOp, NextRound, OP_START, OP_STOP, RoundBufs};

#[path = "round_nodes.rs"]
mod round_nodes;

const VOCAB: i32 = 202_048;
const LANES: usize = 8;

/// The toy target's token after `t` at position `p` (kernels/round.cu, `round_stub`).
fn next(t: i32, p: u32) -> i32 {
    let mut h = (t as u32).wrapping_mul(0x9E3779B1) ^ p.wrapping_add(0x7F4A7C15).wrapping_mul(0x85EBCA77) ^ 0x165667B1u32.wrapping_mul(0xC2B2AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B3C6D);
    h ^= h >> 12;
    (h % VOCAB as u32) as i32
}

struct World {
    ctx: Arc<Context>,
    module: Arc<Module>,
    streams: [Stream; 4],
}

fn world() -> World {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, under_test().image()).unwrap();
    let streams = std::array::from_fn(|_| Stream::new(&ctx).unwrap());
    World { ctx, module, streams }
}

fn bufs(w: &World) -> RoundBufs {
    let mut b = RoundBufs::new(&w.ctx, LANES, VOCAB).unwrap();
    (b.flags, b.pad_min, b.max_rows, b.drafter) = (0, 0, LANES as u32, false);
    b
}

/// As a model without a table is captured: nothing in part one, in the join, in the bodies of 0 rows and in both drafter calls.
fn exec(w: &World, b: &RoundBufs) -> GraphExec {
    let target = w.module.function(names::ROUND_STUB_TARGET).unwrap();
    let (st, cl, ci, vocab) = (b.state.device_ptr(), b.cand.0.device_ptr(), b.cand.1.device_ptr(), VOCAB);
    let mut model = |s: &Stream, r: usize| {
        if r > 0 {
            // SAFETY: the arguments of `round_stub_target`; the buffers outlive the graph.
            unsafe { s.launch(&target, &LaunchConfig::linear(r as u32, 64).with_pdl(true), &mut args![st, cl, ci, vocab]).unwrap() };
        }
    };
    let [s, t, u, v] = &w.streams;
    let g = b.capture(&w.module, [s, t, u, v], LANES, &mut |_, _| {}, &mut |_| {}, &mut model, &mut |_| {}, &mut |_| panic!("a drafter was asked for")).unwrap();
    let e = g.instantiate().unwrap();
    e.upload(s).unwrap();
    e
}

/// Launches round `t` and waits for it: what it publishes, and the draft steps that it made.
fn round(w: &World, b: &RoundBufs, e: &GraphExec, t: u32) -> (NextRound, u32) {
    e.launch(&w.streams[0]).unwrap();
    w.streams[0].synchronize().unwrap();
    (b.next_round(t).unwrap_or_else(|| panic!("round {t} did not publish")), b.state.to_vec().unwrap()[0].step)
}

fn start(lane: usize) -> LaneOp {
    LaneOp { op: OP_START, lane: lane as u32, len: 40 + 9 * lane as u32, last_token: 1000 * (lane as i32 + 1), seed: lane as u64, ..Default::default() }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn single_rows_without_a_drafter() {
    let w = world();
    let mut b = bufs(&w);
    b.reset_lanes(0, 0.0).unwrap();
    let e = exec(&w, &b);
    let mut t = 0;
    let mut turn = |b: &RoundBufs| {
        t += 1;
        let (nr, steps) = round(&w, b, &e, t);
        assert_eq!((nr.error, steps, nr.n_drafts.iter().sum::<u32>()), (0, 0, 0), "round {t}: error, draft steps, drafts");
        (t, nr.lane_on.iter().sum::<u32>())
    };
    for _ in 0..5 {
        assert_eq!(turn(&b).1, 0, "no lane is on");
    }
    // One lane more after every third round, then one less: each number of rows from 1 to 8 runs.
    let mut said = vec![Vec::new(); LANES];
    let mut bodies = [0; LANES + 1];
    let mut on = 0;
    for k in 0..2 * LANES {
        let lane = [5, 0, 7, 2, 1, 6, 3, 4][k % LANES];
        b.post(if k < LANES { start(lane) } else { LaneOp { op: OP_STOP, lane: lane as u32, ..Default::default() } });
        for _ in 0..3 {
            let (t, next_on) = turn(&b);
            bodies[on as usize] += 1;
            let mut rows = 0;
            for (lane, said) in said.iter_mut().enumerate() {
                let toks = b.emitted(t, lane).expect("a ring entry");
                rows += toks.len() as u32;
                said.extend_from_slice(toks);
            }
            assert_eq!(rows, on, "round {t}: one token for each lane that ran");
            on = next_on;
        }
    }
    assert_eq!(on, 0);
    assert!(bodies[1..].iter().all(|&n| n >= 3), "rounds by their number of rows: {bodies:?}");
    for (lane, said) in said.iter().enumerate() {
        let (mut tok, mut p) = (start(lane).last_token, start(lane).len);
        for (i, &got) in said.iter().enumerate() {
            tok = next(tok, p);
            p += 1;
            assert_eq!(got, tok, "lane {lane} token {i}");
        }
        assert!(said.len() >= 21, "lane {lane}: {} tokens", said.len());
    }
    println!("G8-0a: {} rounds, by their number of rows {bodies:?}, no draft step; tokens by lane {:?}", 5 + 6 * LANES, said.iter().map(Vec::len).collect::<Vec<_>>());
}

/// The control: the same graph with a greatest depth of 1. The loop is entered, and the count of steps shows it.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_depth_above_0_enters_the_loop() {
    let w = world();
    let mut b = bufs(&w);
    b.reset_lanes(1, 0.0).unwrap();
    b.set_caps(&[1; LANES]);
    let e = exec(&w, &b);
    b.post(start(0));
    let off = round(&w, &b, &e, 1);
    let on = round(&w, &b, &e, 2);
    println!("G8-0a control: draft steps {} without a lane, {} with one; drafts for the next round {}", off.1, on.1, on.0.n_drafts[0]);
    assert_eq!((off.1, on.1, on.0.n_drafts[0]), (0, 1, 1));
}

/// Where the build has a drafter: without it the body of the loop is shorter by its three kernels and its guard, and nothing else changes.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn only_the_body_of_the_loop_changes() {
    let w = world();
    if w.module.function(names::MTP_DRAFT_PICK).is_err() {
        println!("G8-0b: skipped, this build has no drafter");
        return;
    }
    let mut b = RoundBufs::new(&w.ctx, LANES, VOCAB).unwrap();
    let with = round_nodes::forms(&w.module, &w.streams, &mut b);
    b.drafter = false;
    let without = round_nodes::forms(&w.module, &w.streams, &mut b);
    for ((form, a), (_, z)) in with.iter().zip(&without) {
        // The loop's body stands last. With the guard of step 0 it has the guard's kernel, its node and one empty body more.
        let guard = form.ends_with("step0 true") as usize;
        let body = a.len() - 1 - guard;
        assert_eq!(a[..body], z[..body], "{form}");
        assert_eq!((z.len(), a[body], z[body]), (body + 1, 3 + 2 * guard, 1), "{form}: {a:?} {z:?}");
    }
    println!("G8-0b control: {} forms, the loop's body alone is shorter", with.len());
}
