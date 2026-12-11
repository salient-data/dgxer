//! The multi-sequence forward (`Engine::step_seqs` / `launch_forward_seqs`).
//!
//! 1. Equivalence: three prompts on lanes 0, 1, 2, fed 4 tokens per lane per step,
//!    once one lane at a time through the single-lane path and once all lanes in
//!    one forward. Every row's full logits must be bit-identical.
//! 2. Off lanes: lane 1's whole state (GDN slots, ring, PLE history, KV and
//!    compressed-key pages) must be unchanged by a multi-sequence step in which it
//!    has no rows.
//!
//! `--dense-piece N` runs every dense op of a forward in pieces of N rows: with
//! N = 5 the 12-row multi-sequence forwards split into 5 + 5 + 2 while the 4-row single-lane
//! steps stay whole, so check 1 then also proves the split exact.
//!
//! ```text
//! seqs_check [--dgxw FILE] [--dense-piece N]
//! ```
//! Needs the whole model (about 80 GB): run under the GPU lock.

use std::path::PathBuf;

use anyhow::Result;
use dgx_engine::{Engine, Options, VOCAB};
use dgx_parity::refact::{Index, RefActivations};

#[path = "common/load.rs"]
mod load;

const CHUNK: usize = 4;

fn bits(eng: &Engine, r: usize) -> Result<Vec<Vec<u32>>> {
    let lg = eng.logits_all(r)?;
    Ok((0..r).map(|m| lg[m * VOCAB..(m + 1) * VOCAB].iter().map(|x| x.to_bits()).collect()).collect())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dgxw = args.iter().position(|a| a == "--dgxw").map(|i| PathBuf::from(&args[i + 1]))
        .unwrap_or(PathBuf::from(std::env::var("HOME")? + "/.cache/dgxer/qwen38-flash-next.dgxw"));
    let refdir = PathBuf::from("results/ref-activations");
    let prompts: Vec<Vec<u32>> = Index::open(&refdir)?
        .prompts
        .iter()
        .take(3)
        .map(|e| -> Result<Vec<u32>> {
            let r = RefActivations::open(&refdir.join(&e.file))?;
            Ok(r.i64("prompt_token_ids")?.data.iter().map(|&t| t as u32).collect())
        })
        .collect::<Result<_>>()?;
    let dense_piece = args.iter().position(|a| a == "--dense-piece").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(32);
    let opts = Options { max_ctx: 1024, max_rows: 3 * CHUNK, lanes: 3, graphs: false, dense_piece, ..Options::default() };
    println!("dense ops in pieces of at most {dense_piece} rows");
    let mut eng = load::engine_from_dgxw(&dgxw, opts)?;
    // 1a. One lane at a time.
    let mut single: Vec<Vec<Vec<u32>>> = vec![Vec::new(); 3];
    for (lane, p) in prompts.iter().enumerate() {
        eng.lane = lane;
        eng.reset()?;
        for c in p.chunks(CHUNK) {
            eng.step(c, None)?;
            single[lane].extend(bits(&eng, c.len())?);
        }
    }
    // 1b. All lanes in one forward per step.
    for lane in 0..3 {
        eng.lane = lane;
        eng.reset()?;
    }
    let mut multi: Vec<Vec<Vec<u32>>> = vec![Vec::new(); 3];
    let steps = prompts.iter().map(|p| p.len().div_ceil(CHUNK)).max().unwrap();
    for k in 0..steps {
        let seqs: Vec<(usize, usize, &[u32])> = prompts
            .iter()
            .enumerate()
            .filter(|(_, p)| k * CHUNK < p.len())
            .map(|(lane, p)| (lane, k * CHUNK, &p[k * CHUNK..((k + 1) * CHUNK).min(p.len())]))
            .collect();
        eng.step_seqs(&seqs)?;
        let rows = bits(&eng, seqs.iter().map(|s| s.2.len()).sum())?;
        let mut at = 0;
        for &(lane, _, t) in &seqs {
            multi[lane].extend(rows[at..at + t.len()].iter().cloned());
            at += t.len();
        }
    }
    let mut ok = true;
    for lane in 0..3 {
        let eq = single[lane].iter().zip(&multi[lane]).filter(|(a, b)| a == b).count();
        println!("lane {lane}: {} prompt tokens, {eq}/{} rows bit-identical (multi-sequence vs single-lane forward)", prompts[lane].len(), single[lane].len());
        ok &= eq == single[lane].len();
    }
    // 2. Off lane: lanes 0 and 2 step on (one more token each), lane 1 has no rows.
    let pages1 = prompts[1].len().div_ceil(64);
    let before = eng.lane_fingerprint(1, pages1)?;
    let (p0, p2) = (prompts[0].len(), prompts[2].len());
    let seqs: Vec<(usize, usize, &[u32])> = vec![(0, p0, &prompts[0][..1]), (2, p2, &prompts[2][..1])];
    eng.step_seqs(&seqs)?;
    let after = eng.lane_fingerprint(1, pages1)?;
    println!("off lane 1: state fingerprint {before:016x} before, {after:016x} after a step of lanes 0 and 2");
    ok &= before == after;
    println!("{}", if ok { "PASS" } else { "FAIL" });
    Ok(())
}
