//! Real QSA block selections on a long prompt (input to the prefill design).
//!
//! Runs one prompt of the KL set's `long` category through the engine (prefill
//! by decode, 8-row steps) and records every QSA layer's selected blocks per
//! row. For rows that see more than 512 blocks, reports how much consecutive
//! rows share: the union of the selections of R consecutive rows (R = 8, 16,
//! 64) as a multiple of 512, and the 64-token pages that union touches as a
//! fraction of the visible pages; plus how local the selections are.
//!
//! ```text
//! qsa_stats [--dgxw FILE] [--prompt N (index among long prompts)] [--tokens MAX]
//! ```
//! Needs the whole model (about 80 GB): run under the GPU lock.

use std::collections::{BTreeMap, BTreeSet};
use std::io::BufRead;
use std::path::PathBuf;

use anyhow::Result;
use dgx_engine::{Options, QSA_TOPK, TapData};

#[path = "common/load.rs"]
mod load;

fn arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dgxw: PathBuf = arg(&args, "--dgxw", PathBuf::from(std::env::var("HOME")? + "/.cache/dgxer/qwen38-flash-next.dgxw"));
    let which: usize = arg(&args, "--prompt", 0);
    let max_tokens: usize = arg(&args, "--tokens", 8192);
    let mut prompt: Vec<u32> = Vec::new();
    let mut id = String::new();
    let mut k = 0;
    for l in std::io::BufReader::new(std::fs::File::open("results/kl/reference-bf16.jsonl")?).lines() {
        let v: serde_json::Value = serde_json::from_str(&l?)?;
        if v["category"] == "long" {
            if k == which {
                id = v["id"].as_str().unwrap().to_string();
                prompt = v["prompt_token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
                break;
            }
            k += 1;
        }
    }
    prompt.truncate(max_tokens);
    eprintln!("{id}: {} tokens", prompt.len());
    let opts = Options { max_ctx: prompt.len() + 64, ..Options::default() };
    let mut eng = load::engine_from_dgxw(&dgxw, opts)?;
    // layer -> position -> selected blocks
    let mut sels: BTreeMap<usize, BTreeMap<usize, Vec<i32>>> = BTreeMap::new();
    eng.reset()?;
    let mut pos = 0;
    let t0 = std::time::Instant::now();
    for chunk in prompt.chunks(8) {
        let mut pending: BTreeMap<usize, Vec<i32>> = BTreeMap::new();
        let mut tap = |name: &str, rows: usize, width: usize, data: TapData| -> bool {
            if let TapData::I32(v) = data {
                let l: usize = name.split('.').nth(1).unwrap().parse().unwrap();
                if name.ends_with(".qsa.sel") {
                    pending.insert(l, v.to_vec());
                } else {
                    let sel = pending.remove(&l).unwrap();
                    for m in 0..rows {
                        let n = v[m] as usize;
                        if n == QSA_TOPK && (pos + m + 1) / 4 > QSA_TOPK {
                            sels.entry(l).or_default().insert(pos + m, sel[m * width..m * width + n].to_vec());
                        }
                    }
                }
            }
            false
        };
        eng.step(chunk, Some(&mut tap))?;
        pos += chunk.len();
        if pos % 1024 < 8 {
            eprintln!("  {pos} tokens, {:.0} s", t0.elapsed().as_secs_f64());
        }
    }
    println!("{id}: {} tokens; rows with > 512 visible blocks per layer: {}", prompt.len(), sels.values().next().map_or(0, |m| m.len()));
    println!("layer  R   union/512  pages touched/visible   recent64  first16");
    for (l, rows) in &sels {
        let positions: Vec<usize> = rows.keys().copied().collect();
        // Locality: share of selected blocks among the last 64 visible blocks, and blocks 0..15.
        let (mut recent, mut first, mut total) = (0usize, 0usize, 0usize);
        for (&p, s) in rows {
            let vis = (p + 1) / 4;
            recent += s.iter().filter(|&&b| b as usize + 64 >= vis).count();
            first += s.iter().filter(|&&b| b < 16).count();
            total += s.len();
        }
        for r in [8usize, 16, 64] {
            let (mut u_sum, mut pg_sum, mut n) = (0f64, 0f64, 0usize);
            for g in positions.chunks(r) {
                if g.len() < r {
                    continue;
                }
                let u: BTreeSet<i32> = g.iter().flat_map(|p| rows[p].iter().copied()).collect();
                let pages: BTreeSet<i32> = u.iter().map(|b| b / 16).collect();
                let vis_pages = ((g[g.len() - 1] + 1) / 4).div_ceil(16);
                u_sum += u.len() as f64 / QSA_TOPK as f64;
                pg_sum += pages.len() as f64 / vis_pages as f64;
                n += 1;
            }
            println!(
                "{l:5} {r:3}   {:8.2}   {:8.2}             {:7.3}   {:7.3}",
                u_sum / n as f64,
                pg_sum / n as f64,
                recent as f64 / total as f64,
                first as f64 / total as f64
            );
        }
    }
    Ok(())
}
