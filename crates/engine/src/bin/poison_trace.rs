//! Diagnosis (feature `debug-poison` only): what the sampler sees when a lane's recurrent state holds NaN.
//! Prefills a fixed 50-token prompt on lane 0 by 8-row steps, then, per case, fills the lane's first GDN layer state
//! with BF16 NaN (`neg`: 0xffff, `pos`: 0x7fc0; `clean`: no fill), reads the slice back and prints its NaN count, and
//! runs 3 one-row decode steps. Each step prints the first 4 top logits (value and bits), their token ids, the LSE, and
//! a census of the 64 top logits: NaN, -Inf, +Inf, finite, distinct values, and the finite values' distinct count, min
//! and max. A server run saw a poisoned Qwen4 lane emit token 0 for 64 tokens and
//! never fail; this tells NaN logits (the sampler flags them), all -Inf (flagged since then) and all-equal finite
//! logits (no check can flag them) apart.
//!
//! ```text
//! poison_trace --checkpoint DIR --dgxw FILE
//! ```
//! Needs the whole model: run only inside a GPU take.

use std::path::PathBuf;

use anyhow::{Context as _, Result};
use dgx_engine::{Engine, Options, StepOut};

#[path = "common/load.rs"]
mod load;

fn arg(args: &[String], flag: &str) -> Result<PathBuf> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).map(PathBuf::from).with_context(|| format!("{flag} is required"))
}

fn census(case: &str, step: usize, o: &StepOut) {
    let (tl, ti) = (&o.top_logit[0], &o.top_idx[0]);
    let nan = tl.iter().filter(|v| v.is_nan()).count();
    let ninf = tl.iter().filter(|&&v| v == f32::NEG_INFINITY).count();
    let pinf = tl.iter().filter(|&&v| v == f32::INFINITY).count();
    let mut bits: Vec<u32> = tl.iter().map(|v| v.to_bits()).collect();
    bits.sort_unstable();
    bits.dedup();
    let fin: Vec<f32> = tl.iter().copied().filter(|v| v.is_finite()).collect();
    let mut fbits: Vec<u32> = fin.iter().map(|v| v.to_bits()).collect();
    fbits.sort_unstable();
    fbits.dedup();
    let (fmin, fmax) = fin.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    let head: Vec<String> = (0..4).map(|j| format!("{}={:e}/{:#010x}", ti[j], tl[j], tl[j].to_bits())).collect();
    println!(
        "poison_trace: {case} step {step}: top {}; lse {:e}/{:#010x}; top-64 NaN {nan}, -Inf {ninf}, +Inf {pinf}, finite {}, distinct {}, \
         finite distinct {}, finite min {fmin:e}, finite max {fmax:e}",
        head.join(" "),
        o.lse[0],
        o.lse[0].to_bits(),
        fin.len(),
        bits.len(),
        fbits.len()
    );
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (dir, dgxw) = (arg(&args, "--checkpoint")?, arg(&args, "--dgxw")?);
    let mut eng: Engine = load::engine_from_dgxw_in(&dir, &dgxw, Options { max_ctx: 4096, ..Options::default() })?;
    let prompt: Vec<u32> = (0..50u32).map(|i| 1000 + 37 * i).collect();
    for case in ["clean", "neg", "pos"] {
        eng.reset()?;
        let mut next = 0;
        for c in prompt.chunks(8) {
            let o = eng.step(c, None)?;
            next = o.top_idx[c.len() - 1][0];
        }
        if case != "clean" {
            eng.debug_poison_lane(0, case == "neg")?;
        }
        // Proof the fill landed (and, for clean, that the slice holds none): read back before the first decode step.
        let (n, of) = eng.debug_count_nan_lane(0)?;
        println!("poison_trace: {case} poison check: lane 0 layer-0 gdn_state NaN {n} of {of}");
        for step in 1..=3 {
            let o = eng.step(&[next], None)?;
            census(case, step, &o);
            next = o.top_idx[0][0];
        }
    }
    println!("poison_trace: END");
    Ok(())
}
