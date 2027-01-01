//! `MultiRound::poll` reports a lane's STOP as applied only together with the last tokens of that lane.
//!
//! The caller frees a lane once its STOP is applied, and may start another request in it. No later poll may then bring
//! tokens of the request before. Two rounds are queued here, N and N + 1. The STOP is posted when N has published, so
//! N + 1 still runs the lane and applies the STOP at its end. `MultiRound::hold_poll` keeps the host inside the poll of N
//! until N + 1 has published over N's block. The same order without that wait is the comparison.
//!
//! Not reached here: the moment in which N + 1 has written its `applied` but not yet its tag, so that the block shows the
//! new value under N's tag. The test waits for the tag. That moment is excluded by where the value is read, in
//! `RoundDriver::poll` before N + 1 may go on, and no test shows it.
//!
//! Needs the whole model (Qwen3.8 or Qwen4) and the GPU, and the test hook:
//! `DGX_CHECKPOINT=<snapshot dir> DGX_TEST_DGXW=<pack> cargo test --release -p dgx-engine --features debug-poison --test stop_applied -- --ignored --nocapture`

#[path = "../src/bin/common/load.rs"]
#[allow(dead_code)]
mod load;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use dgx_engine::round_forward::{BATCH_DEPTH, CONF_STOP, MultiRound, SINGLE_DEPTH};
use dgx_engine::{Engine, Options};
use dgx_spec::draft::DraftHead;
use dgx_spec::sample::SampleSeq;

const MAX_CTX: usize = 4096;
const PROMPT: usize = 50;
/// No wait of this test may take longer: a round takes far less.
const LIMIT: Duration = Duration::from_secs(20);

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
}

/// Prefills lane 0 with a prompt of its own for each `case`, and starts it. The lane never stops by itself: no device stop
/// is set.
fn start(eng: &mut Engine, mr: &mut MultiRound, case: u32) {
    let prompt: Vec<u32> = (0..PROMPT as u32).map(|i| 1000 + 37 * i + 7 * case).collect();
    mr.drain(eng).unwrap();
    eng.lane = 0;
    eng.reset().unwrap();
    eng.set_page_row(0, 0, &(0..40).collect::<Vec<u32>>()).unwrap();
    mr.prefill_guard(eng, true);
    eng.prefill_begin(&prompt[..PROMPT - 1]).unwrap();
    mr.push_prefill_ple(eng);
    while eng.prefill_layer().unwrap() {}
    eng.prefill_finish_async().unwrap();
    eng.prefill_mtp_kv(&mr.head.mtp_kv(), prompt[PROMPT - 1]).unwrap();
    mr.prefill_guard(eng, false);
    mr.start(eng, 0, &prompt, SampleSeq { temperature: 0.0, ..Default::default() }, SINGLE_DEPTH).unwrap();
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_stop_counts_as_applied_only_with_the_lanes_last_tokens() {
    let (dir, pack) = (env_path("DGX_CHECKPOINT"), env_path("DGX_TEST_DGXW"));
    let rows = dgx_spec::round::round_rows_env();
    let seq_rows = (SINGLE_DEPTH as usize + 1).max(32).max(dgx_kernels::QSA_ATTEND_ROWS);
    let opts = Options { max_ctx: MAX_CTX, max_rows: rows, lanes: 1, seq_rows, kv_pages: Some(200), snapshots: 1, ..Options::default() };
    let mut eng = load::engine_from_dgxw_in(&dir, &pack, opts).expect("load the engine");
    let cfg = dgx_model::ModelConfig::from_file(&dir.join("config.json")).unwrap();
    let table = dgx_engine::rope::cos_sin_table(MAX_CTX + 16, cfg.text_config.rope_parameters.rope_theta);
    let head = DraftHead::new_pooled(&eng.ctx, &eng.module, &eng.weights, &table, rows, MAX_CTX).unwrap();
    eng.prefill_reserve(MAX_CTX).unwrap();
    let mut mr = MultiRound::new_with(&mut eng, head, SINGLE_DEPTH, BATCH_DEPTH, CONF_STOP).unwrap();
    mr.queue = 2;

    let mut early = Vec::new();
    for case in 0..6 {
        let hold = case % 2 == 1;
        let mut tries = 0;
        let (n, stop, first, rest) = loop {
            tries += 1;
            start(&mut eng, &mut mr, case);
            // The lane writes.
            let (t0, mut wrote) = (Instant::now(), 0);
            while wrote < 3 {
                assert!(t0.elapsed() < LIMIT, "case {case}: the lane gives no tokens");
                mr.pump(&mut eng).unwrap();
                wrote += mr.poll(&mut eng).tokens[0].len();
            }
            // Rounds n and n + 1 are queued, and n has published. n + 1 waits for its table rows, which the host submits only
            // when it polls n, so the block stays n's until then.
            mr.pump(&mut eng).unwrap();
            assert_eq!(mr.in_flight(), 2, "case {case}");
            let n = mr.rounds_launched() - 1;
            let t0 = Instant::now();
            while mr.bufs.next_round(n).is_none() {
                assert!(t0.elapsed() < LIMIT, "case {case}: round {n} does not publish");
                std::hint::spin_loop();
            }
            let stop = mr.stop(0);

            let held = mr.held_polls;
            mr.hold_poll = hold.then_some(LIMIT);
            let first = mr.poll(&mut eng);
            mr.hold_poll = None;
            let held = mr.held_polls - held;
            let rest = mr.drain(&mut eng).unwrap();
            // An error leaves a lane without tokens too. It is a failure, and no reason to try again.
            assert_eq!((first.error, rest.error), (0, 0), "case {case}, try {tries}");
            assert!(first.lane_error.is_empty() && rest.lane_error.is_empty(), "case {case}, try {tries}: lane errors {:?}, {:?}", first.lane_error, rest.lane_error);
            // If this thread stood still for a whole round inside the poll, the poll also took round n + 1 or its tokens.
            // Then no tokens are left to come after the STOP, and the case shows nothing.
            if first.rounds == [n] && !rest.tokens[0].is_empty() {
                assert_eq!(held, u32::from(hold), "case {case}: round {} published inside the poll only when it was held", n + 1);
                break (n, stop, first, rest);
            }
            println!("repeat: case {case}, held {hold}, try {tries}: the poll of round {n} gave rounds {:?}; {} tokens came later", first.rounds, rest.tokens[0].len());
            assert!(tries < 3, "case {case}: no try left tokens of the lane for a later poll");
        };
        assert_eq!(rest.rounds, [n + 1], "case {case}");
        println!(
            "case {case}, held {hold}: STOP is op {stop}; round {n}: applied {}, {} tokens; round {}: applied {}, {} tokens",
            first.applied,
            first.tokens[0].len(),
            n + 1,
            rest.applied,
            rest.tokens[0].len()
        );
        // The STOP does not stay open: the poll of its own round reports it, and no further round is needed.
        assert!(rest.applied >= stop, "case {case}: the STOP is applied with round {}", n + 1);
        assert!(!mr.busy(), "case {case}: nothing is left to do");
        if first.applied >= stop {
            early.push((case, hold));
        }
    }
    println!("cases (case, held) that reported the STOP before the lane's last tokens: {early:?}");
    assert!(early.is_empty(), "the STOP counts as applied while tokens of its lane are still to come: {early:?}");
}
