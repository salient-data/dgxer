//! Lane checks. Default mode: greedy decode of the first
//! `--prompts` reference prompts on lane 0 (prefill by 8-row steps, then
//! one-row graph steps), printing each prompt's generated tokens and a
//! fingerprint, so builds can be compared for identical numerics.
//!
//! ```text
//! lane_check [--dgxw FILE] [--prompts 4] [--tokens 64]
//! ```
//! Needs the whole model (about 80 GB): run under the GPU lock.

use std::path::PathBuf;

use anyhow::Result;
use dgx_engine::{Engine, Options};
use dgx_parity::refact::{Index, RefActivations};

#[path = "common/load.rs"]
mod load;

fn arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Greedy decode of `n` tokens after `prompt`; also the bits of every step's first top logit.
fn generate(eng: &mut Engine, prompt: &[u32], n: usize) -> Result<(Vec<u32>, Vec<u32>)> {
    eng.reset()?;
    let (mut next, mut bits) = (0, Vec::new());
    for c in prompt.chunks(8) {
        let o = eng.step(c, None)?;
        next = o.top_idx[c.len() - 1][0];
        bits.push(o.top_logit[c.len() - 1][0].to_bits());
    }
    let mut out = vec![next];
    for _ in 1..n {
        let o = eng.step(&[next], None)?;
        next = o.top_idx[0][0];
        bits.push(o.top_logit[0][0].to_bits());
        out.push(next);
    }
    Ok((out, bits))
}

fn fnv(v: &[u32]) -> u64 {
    v.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dgxw: PathBuf = arg(&args, "--dgxw", PathBuf::from(std::env::var("HOME")? + "/.cache/dgxer/qwen38-flash-next.dgxw"));
    let n_prompts: usize = arg(&args, "--prompts", 4);
    let n_tokens: usize = arg(&args, "--tokens", 64);
    let opts = Options { max_ctx: 4096, ..Options::default() };
    let mut eng = load::engine_from_dgxw(&dgxw, opts)?;
    let refdir = PathBuf::from("results/ref-activations");
    let index = Index::open(&refdir)?;
    for e in index.prompts.iter().take(n_prompts) {
        let r = RefActivations::open(&refdir.join(&e.file))?;
        let ids: Vec<u32> = r.i64("prompt_token_ids")?.data.iter().map(|&t| t as u32).collect();
        let (toks, bits) = generate(&mut eng, &ids, n_tokens)?;
        println!("{:56} tokens {:016x} logits {:016x} first {:?}", e.id, fnv(&toks), fnv(&bits), &toks[..8.min(toks.len())]);
    }
    Ok(())
}
