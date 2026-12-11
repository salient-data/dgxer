//! Debug-mode check of the round graph's rows: with `debug_gdn_round_rows` and
//! `debug_qsa_row_launches` on, a step of R rows must give the same logits,
//! bit for bit, as R one-row steps. Feeds each prompt once in 8-row steps and
//! once one token per step (eager, no graphs), and compares every row's full
//! logits and lm_head input.
//!
//! ```text
//! row_identity [--dgxw FILE] [--prompts 4] [--off]   (--off: production switches, for contrast)
//! ```
//! Needs the whole model (about 80 GB): run under the GPU lock.

use std::path::PathBuf;

use anyhow::Result;
use dgx_engine::{Engine, Options, VOCAB};
use dgx_parity::refact::{Index, RefActivations};

#[path = "common/load.rs"]
mod load;

fn arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Per prompt row: (logits bits, hidden bits).
fn run(eng: &mut Engine, prompt: &[u32], rows: usize) -> Result<Vec<(Vec<u32>, Vec<u32>)>> {
    eng.reset()?;
    let mut out = Vec::new();
    for c in prompt.chunks(rows) {
        eng.step(c, None)?;
        let lg = eng.logits_all(c.len())?;
        for m in 0..c.len() {
            let h = eng.hidden(m)?;
            out.push((lg[m * VOCAB..(m + 1) * VOCAB].iter().map(|x| x.to_bits()).collect(), h.iter().map(|x| x.to_bits()).collect()));
        }
    }
    Ok(out)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dgxw: PathBuf = arg(&args, "--dgxw", PathBuf::from(std::env::var("HOME")? + "/.cache/dgxer/qwen38-flash-next.dgxw"));
    let n: usize = arg(&args, "--prompts", 4);
    let on = !args.iter().any(|a| a == "--off");
    let opts = Options { max_ctx: 2048, graphs: false, debug_gdn_round_rows: on, debug_qsa_row_launches: on, ..Options::default() };
    eprintln!("{opts:?}");
    let mut eng = load::engine_from_dgxw(&dgxw, opts)?;
    let refdir = PathBuf::from("results/ref-activations");
    let (mut rows_eq, mut rows) = (0, 0);
    for e in Index::open(&refdir)?.prompts.iter().take(n) {
        let r = RefActivations::open(&refdir.join(&e.file))?;
        let prompt: Vec<u32> = r.i64("prompt_token_ids")?.data.iter().map(|&t| t as u32).collect();
        let a = run(&mut eng, &prompt, 8)?;
        let b = run(&mut eng, &prompt, 1)?;
        let eq = a.iter().zip(&b).filter(|(x, y)| x == y).count();
        let first = a.iter().zip(&b).position(|(x, y)| x != y);
        println!("{:52} {:4} rows: {eq} bit-identical (logits and hidden){}", e.id, prompt.len(), first.map_or(String::new(), |f| format!(", first difference at row {f}")));
        rows_eq += eq;
        rows += prompt.len();
    }
    println!("debug switches {}: {rows_eq}/{rows} rows of 8-row steps bit-identical to one-row steps", if on { "on" } else { "off" });
    Ok(())
}
