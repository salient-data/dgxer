//! Prefix-snapshot check: a prefix-cache hit must decode exactly
//! like a cold run of the same prompt.
//!
//! 1. Cold, lane 0: one prefill pass over a long prompt that snapshots the lane
//!    at every 2,048-token boundary, then greedy decode. The same run with slot -1
//!    everywhere must be identical (the pass rounds the GDN state at every boundary
//!    either way), and so must a cold run on lane 1. Every pass here crosses its
//!    boundaries with a slot list, as the scheduler's passes do.
//! 2. Hit, lane 1, from each snapshot: restore it, point lane 1's page-table row
//!    at lane 0's pages for the reused prefix, prefill only the rest, greedy decode.
//!    It must be bit-identical to the same two passes run without a restore, and
//!    its greedy tokens must equal the cold run's.
//!
//! Prints the greedy tokens and the bits of every step's top logit as
//! fingerprints, and exits non-zero on a mismatch.
//!
//! ```text
//! snap_check [--dgxw FILE] [--prompt-tokens 5000] [--tokens 32]
//! ```
//! Needs the whole model (about 80 GB): run under the GPU lock.

use std::io::BufRead;
use std::path::PathBuf;

use anyhow::{Result, bail};
use dgx_engine::{Engine, Options, SNAP_EVERY, StepOut, snap_boundaries};

#[path = "common/load.rs"]
mod load;

fn arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// One layer-major pass over `tokens` on the current lane, snapshotting into `slots`.
/// An empty `slots` passes -1 for every boundary, as the scheduler does when it keeps
/// no snapshot: the pass still rounds the GDN state at each boundary.
fn prefill(eng: &mut Engine, tokens: &[u32], slots: &[i32]) -> Result<StepOut> {
    let skip = vec![-1; snap_boundaries(eng.pos, tokens.len())];
    eng.prefill_begin_snap(tokens, if slots.is_empty() { &skip } else { slots })?;
    while eng.prefill_layer()? {}
    Ok(eng.prefill_finish()?)
}

/// Greedy tokens and the bits of each step's top logit.
type Greedy = (Vec<u32>, Vec<u32>);

/// Greedy decode of `n` tokens after a prefill output: the tokens and the top-logit bits.
fn decode(eng: &mut Engine, first: &StepOut, n: usize) -> Result<Greedy> {
    let (mut next, mut bits) = (first.top_idx[0][0], vec![first.top_logit[0][0].to_bits()]);
    let mut out = vec![next];
    for _ in 1..n {
        let o = eng.step(&[next], None)?;
        next = o.top_idx[0][0];
        bits.push(o.top_logit[0][0].to_bits());
        out.push(next);
    }
    Ok((out, bits))
}

/// Prefill by 8-row decode steps; the output of the last row as a one-row StepOut.
fn steps(eng: &mut Engine, tokens: &[u32]) -> Result<StepOut> {
    let mut last = None;
    for c in tokens.chunks(8) {
        let mut o = eng.step(c, None)?;
        o.top_idx = vec![o.top_idx[c.len() - 1].clone()];
        o.top_logit = vec![o.top_logit[c.len() - 1].clone()];
        last = Some(o);
    }
    Ok(last.unwrap())
}

fn fnv(v: &[u32]) -> u64 {
    v.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dgxw: PathBuf = arg(&args, "--dgxw", PathBuf::from(std::env::var("HOME")? + "/.cache/dgxer/qwen38-flash-next.dgxw"));
    let n: usize = arg(&args, "--prompt-tokens", 5000);
    let n_tokens: usize = arg(&args, "--tokens", 32);
    let mut prompt: Vec<u32> = Vec::new();
    for l in std::io::BufReader::new(std::fs::File::open("results/kl/reference-bf16.jsonl")?).lines() {
        let v: serde_json::Value = serde_json::from_str(&l?)?;
        if v["category"] == "long" {
            prompt.extend(v["prompt_token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32));
            if prompt.len() >= n {
                break;
            }
        }
    }
    prompt.truncate(n);
    let nb = snap_boundaries(0, n);
    if nb == 0 || n.is_multiple_of(SNAP_EVERY) {
        bail!("--prompt-tokens must cross a {SNAP_EVERY}-token boundary and not end on one");
    }
    let opts = Options { max_ctx: n + n_tokens + 64, lanes: 2, snapshots: nb, ..Options::default() };
    let mut eng = load::engine_from_dgxw(&dgxw, opts)?;
    let (_, ppl) = eng.kv_pages();

    let mut runs: Vec<(String, Greedy)> = Vec::new();
    let mut ok_split = true;
    eng.lane = 0;
    eng.reset()?;
    let slots: Vec<i32> = (0..nb as i32).collect();
    let o = prefill(&mut eng, &prompt, &slots)?;
    runs.push((format!("cold, lane 0, {nb} snapshots"), decode(&mut eng, &o, n_tokens)?));
    eng.reset()?;
    let o = prefill(&mut eng, &prompt, &[])?;
    runs.push(("cold, lane 0, no slots".into(), decode(&mut eng, &o, n_tokens)?));

    eng.lane = 1;
    eng.reset()?;
    let o = prefill(&mut eng, &prompt, &[])?;
    runs.push(("cold, lane 1".into(), decode(&mut eng, &o, n_tokens)?));

    // Lane 0's row is the identity pages 0..ppl; lane 1 reuses the prefix pages.
    for k in 0..nb {
        let b = (k + 1) * SNAP_EVERY;
        // Lane 0's pages and the snapshots hold the cold pass again (earlier runs rewrote them).
        eng.lane = 0;
        eng.reset()?;
        prefill(&mut eng, &prompt, &slots)?;
        // The same two passes without a restore, on lane 1's own pages: the bits a hit must match.
        eng.lane = 1;
        eng.reset()?;
        prefill(&mut eng, &prompt[..b], &[])?;
        let o = prefill(&mut eng, &prompt[b..], &[])?;
        let split = decode(&mut eng, &o, n_tokens)?;
        // The hit: lane 1 reads lane 0's prefix pages and restores snapshot k.
        eng.reset()?;
        eng.set_page_row(1, 0, &(0..(b / 64) as u32).collect::<Vec<_>>())?;
        eng.restore_snapshot(k, 1)?;
        eng.set_ple_prefix(1, &prompt[..b]);
        eng.pos = b;
        let o = prefill(&mut eng, &prompt[b..], &[])?;
        let hit = decode(&mut eng, &o, n_tokens)?;
        eng.set_page_row(1, 0, &(ppl as u32..(ppl + b / 64) as u32).collect::<Vec<_>>())?;
        println!("hit at {b}: {} the two-pass run", if hit == split { "bit-identical to" } else { "DIFFERS from" });
        ok_split &= hit == split;
        runs.push((format!("two passes at {b}, lane 1"), split));
        runs.push((format!("hit at {b}, lane 1"), hit));
    }

    if args.iter().any(|a| a == "--diag") {
        // Where continuation goes wrong: prefill or decode path on either side of b.
        let b = SNAP_EVERY;
        eng.lane = 0;
        for rep in 0..2 {
            eng.reset()?;
            prefill(&mut eng, &prompt[..b], &[])?;
            let o = prefill(&mut eng, &prompt[b..], &[])?;
            runs.push((format!("diag prefill+prefill #{rep}"), decode(&mut eng, &o, n_tokens)?));
        }
        eng.reset()?;
        prefill(&mut eng, &prompt[..b], &[])?;
        let o = steps(&mut eng, &prompt[b..])?;
        runs.push(("diag prefill+steps".into(), decode(&mut eng, &o, n_tokens)?));
        eng.reset()?;
        steps(&mut eng, &prompt[..b])?;
        let o = prefill(&mut eng, &prompt[b..], &[])?;
        runs.push(("diag steps+prefill".into(), decode(&mut eng, &o, n_tokens)?));
        eng.reset()?;
        let o = steps(&mut eng, &prompt)?;
        runs.push(("diag steps only".into(), decode(&mut eng, &o, n_tokens)?));
    }

    let base = runs[0].1.clone();
    let mut ok = true;
    for (name, (toks, bits)) in &runs {
        let same = (toks == &base.0, bits == &base.1);
        let first_diff = bits.iter().zip(&base.1).position(|(a, b)| a != b);
        let dev = bits.iter().zip(&base.1).take_while(|_| true).map(|(a, b)| (f32::from_bits(*a) - f32::from_bits(*b)).abs()).take(toks.iter().zip(&base.0).position(|(a, b)| a != b).unwrap_or(toks.len())).fold(0f32, f32::max);
        println!("    max |top logit - cold| over the steps before any token differs: {dev:.4} (cold step 0 top logit {:.4})", f32::from_bits(base.1[0]));
        ok &= same.0;
        println!(
            "{name:28} tokens {:016x} logits {:016x} tokens {} logit bits {} (first differing step {:?}) first {:?}",
            fnv(toks),
            fnv(bits),
            if same.0 { "same" } else { "DIFFER" },
            if same.1 { "same" } else { "differ" },
            first_diff,
            &toks[..8.min(toks.len())]
        );
    }
    if !ok_split {
        bail!("a hit differs from the same split computed without a restore");
    }
    if !ok {
        bail!("greedy tokens differ from the cold run");
    }
    Ok(())
}
