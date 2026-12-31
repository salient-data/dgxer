//! A cached turn whose KV pages a later prefill replaced (`PrefixCache::insert_from`), beside a cold run.
//!
//! The prefix cache keeps a finished turn as the lane's recurrent state in a snapshot plus the turn's KV pages. The decode
//! kernels wrote both for the reply. When a later request prefills the same tokens, its pages take the place of the
//! decode-written ones, and the snapshot stays. A hit then reads prefill-written keys and values beside a state that the
//! decode kernels computed. The two kernels round differently, so a hit on a turn is not bit-equal to a cold run, with or
//! without the replacement. This test shows that the replacement does not move the logits away from the cold run's.
//!
//! Needs the whole model and the GPU:
//! `DGX_CHECKPOINT=<snapshot dir> DGX_TEST_DGXW=<pack> cargo test --release -p dgx-engine --test replaced_pages -- --ignored --nocapture`

#[path = "../src/bin/common/load.rs"]
#[allow(dead_code)]
mod load;

use std::path::PathBuf;

use dgx_engine::{Engine, Options, PAGE};

const CASES: u64 = 10;
const PROMPT: usize = 600;
const REPLY: usize = 150;
const NEXT: usize = 90;

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
}

fn ids(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 33) as u32 % 150_000
        })
        .collect()
}

fn pages(from: u32, tokens: usize) -> Vec<u32> {
    (from..from + tokens.div_ceil(PAGE) as u32 + 1).collect()
}

/// The logits of the last token of `next`, after the turn `tokens` restored from snapshot 0 over the pages `row`.
fn after_hit(e: &mut Engine, tokens: &[u32], next: &[u32], row: &[u32]) -> Vec<f32> {
    e.reset().unwrap();
    e.set_page_row(0, 0, row).unwrap();
    e.restore_snapshot(0, 0).unwrap();
    e.set_ple_prefix(0, tokens);
    e.pos = tokens.len();
    e.prefill(next).unwrap();
    e.logits(0).unwrap()
}

fn top(l: &[f32]) -> usize {
    (0..l.len()).fold(0, |a, i| if l[i] > l[a] { i } else { a })
}

/// KL(p || q) of two rows of logits.
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let log_softmax = |l: &[f32]| {
        let m = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
        let s = l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
        l.iter().map(|&x| x as f64 - s).collect::<Vec<_>>()
    };
    let (p, q) = (log_softmax(p), log_softmax(q));
    p.iter().zip(&q).filter(|(p, _)| p.is_finite()).map(|(p, q)| p.exp() * (p - q)).sum()
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_hit_on_replaced_pages_is_as_near_to_a_cold_run_as_one_on_the_turns_own() {
    let opts = Options { max_ctx: 4096, kv_pages: Some(200), snapshots: 1, ..Options::default() };
    let mut e = load::engine_from_dgxw_in(&env_path("DGX_CHECKPOINT"), &env_path("DGX_TEST_DGXW"), opts).expect("load the engine");
    let (mut own, mut replaced, mut same_top) = (Vec::new(), Vec::new(), [0, 0]);
    for case in 0..CASES {
        let (prompt, next) = (ids(1000 + case, PROMPT), ids(2000 + case, NEXT));
        // The turn: the prompt but its last token by prefill, then the reply by one-row decode steps, greedy.
        let turn_pages = pages(0, PROMPT + REPLY);
        e.reset().unwrap();
        e.set_page_row(0, 0, &turn_pages).unwrap();
        e.prefill(&prompt[..PROMPT - 1]).unwrap();
        let mut tokens = prompt;
        for _ in 0..REPLY {
            let o = e.step(&tokens[tokens.len() - 1..], None).unwrap();
            tokens.push(o.top_idx[0][0]);
        }
        tokens.pop();
        assert_eq!(tokens.len(), e.pos);
        e.save_snapshot(0, 0).unwrap();
        // The same tokens by prefill, on pages of their own, as a later request's.
        let cold_pages = pages(40, tokens.len());
        e.reset().unwrap();
        e.set_page_row(0, 0, &cold_pages).unwrap();
        e.prefill(&tokens).unwrap();
        // The cold run of the follow-up, in one pass on other pages.
        let all: Vec<u32> = tokens.iter().chain(&next).copied().collect();
        e.reset().unwrap();
        e.set_page_row(0, 0, &pages(80, all.len())).unwrap();
        e.prefill(&all).unwrap();
        let cold = e.logits(0).unwrap();
        // A hit gets the full pages and a copy of the partial last one, as the scheduler hands them out.
        let full = tokens.len() / PAGE;
        assert!(!tokens.len().is_multiple_of(PAGE), "a tail page is part of the case");
        let mut hit = |from: &[u32]| {
            e.copy_kv_page(turn_pages[full], 120).unwrap();
            let row: Vec<u32> = from[..full].iter().copied().chain(120..124).collect();
            after_hit(&mut e, &tokens, &next, &row)
        };
        let (a, again, b) = (hit(&turn_pages), hit(&turn_pages), hit(&cold_pages));
        assert!(cold.iter().chain(&a).chain(&b).all(|x| !x.is_nan()));
        assert!(a.iter().zip(&again).all(|(x, y)| x.to_bits() == y.to_bits()), "case {case}: the same hit twice gives other bits");
        let differ = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let (ka, kb) = (kl(&cold, &a), kl(&cold, &b));
        same_top[0] += usize::from(top(&a) == top(&cold));
        same_top[1] += usize::from(top(&b) == top(&cold));
        println!("case {case}: KL from the cold run: the turn's own pages {ka:.3e}, replaced pages {kb:.3e}; {differ} of {} logits differ between the two hits", a.len());
        own.push(ka);
        replaced.push(kb);
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (a, b) = (mean(&own), mean(&replaced));
    // The spread of the paired difference: the replacement may not move the logits away by more than twice its error.
    let d: Vec<f64> = replaced.iter().zip(&own).map(|(b, a)| b - a).collect();
    let error = (d.iter().map(|x| (x - mean(&d)).powi(2)).sum::<f64>() / (d.len() * (d.len() - 1)) as f64).sqrt();
    println!("mean KL from the cold run: own pages {a:.3e}, replaced pages {b:.3e}, difference {:.3e} +- {error:.3e}; same first choice as cold: {} and {} of {CASES}", b - a, same_top[0], same_top[1]);
    assert!(b - a <= 2.0 * error, "replaced pages are farther from a cold run");
}
