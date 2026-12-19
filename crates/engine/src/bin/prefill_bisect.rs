//! Where does the layer-major prefill pass leave the decode path?
//!
//! For one prompt (an entry of a KL-format reference file, by id), runs the
//! prompt (a) by decode in 8-row steps, collecting every sublayer input through
//! the step taps (`layers.{l}.attn_hc.block_input`, `layers.{l}.mlp_hc.block_input`),
//! and (b) as one layer-major prefill pass with `Engine::prefill_capture` on.
//! Prints, per sublayer in order, the cosine between the two paths at the last
//! prompt row and the lowest cosine over all rows (with its row), then the
//! probability each path's final logits give the entry's first generated token.
//! The first sublayer whose cosine falls well below its predecessors' is where
//! the prefill pass's arithmetic departs.
//!
//! ```text
//! prefill_bisect --ref FILE.jsonl [--id ID] [--dgxw FILE] [--kv16] [--rows-of 2,3,4,7,15] [--extra K] [--moe-decode]
//! ```
//! Needs the whole model (about 80 GB): run under the GPU lock.

use std::collections::HashMap;
use std::io::BufRead;
use std::path::PathBuf;

use anyhow::{Result, anyhow};
use dgx_engine::{Options, TapData};

#[path = "common/load.rs"]
mod load;

const HID: usize = dgx_shapes::HIDDEN;

fn arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn bf(b: u16) -> f64 {
    f32::from_bits((b as u32) << 16) as f64
}

fn cosine(a: &[u16], b: &[u16]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (bf(x), bf(y));
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
}

fn prob(logits: &[f32], tok: usize) -> f64 {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = logits.iter().map(|&l| (l as f64 - m).exp()).sum();
    (logits[tok] as f64 - m).exp() / z
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dgxw: PathBuf = arg(&args, "--dgxw", PathBuf::from(std::env::var("HOME")? + "/.cache/dgxer/qwen38-flash-next.dgxw"));
    let reference: PathBuf = arg(&args, "--ref", PathBuf::new());
    let want: String = arg(&args, "--id", String::new());
    // Layers whose first rows' cosines are printed too.
    let show_rows: Vec<usize> = arg(&args, "--rows-of", String::from("2,3,4,7,15")).split(',').filter_map(|x| x.parse().ok()).collect();
    let mut entry = None;
    for l in std::io::BufReader::new(std::fs::File::open(&reference)?).lines() {
        let v: serde_json::Value = serde_json::from_str(&l?)?;
        if want.is_empty() || v["id"] == want.as_str() {
            entry = Some(v);
            break;
        }
    }
    let v = entry.ok_or_else(|| anyhow!("no entry {want:?} in {}", reference.display()))?;
    let mut prompt: Vec<u32> = v["prompt_token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
    // --extra K: append K tokens (the entry's generated ones, then repeats of the
    // last) so the decision row is no longer the pass's last row; it is reported
    // as row `focus`.
    let focus = prompt.len() - 1;
    let extra: usize = arg(&args, "--extra", 0);
    for i in 0..extra {
        let t = v["token_ids"].as_array().unwrap().get(i).and_then(|t| t.as_u64()).unwrap_or(*prompt.last().unwrap() as u64);
        prompt.push(t as u32);
    }
    let tok = v["token_ids"][0].as_u64().unwrap() as usize;
    let n = prompt.len();
    println!("{}: {n} prompt tokens, decision token {tok}", v["id"]);

    let opts = Options { max_ctx: (n + 64).next_multiple_of(64).max(4096), kv_fp8: !args.iter().any(|a| a == "--kv16"), ..Options::default() };
    let mut eng = load::engine_from_dgxw(&dgxw, opts)?;

    // (a) Decode steps, collecting every sublayer input.
    let mut dec: HashMap<String, Vec<u16>> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    eng.reset()?;
    let mut last_rows = 0;
    for c in prompt.chunks(8) {
        let mut tap = |name: &str, rows: usize, width: usize, data: TapData| -> bool {
            if name.starts_with("layers.") && name.ends_with("block_input")
                && let TapData::Bf16(x) = data
            {
                if !dec.contains_key(name) {
                    order.push(name.to_string());
                }
                dec.entry(name.to_string()).or_default().extend_from_slice(&x[..rows * width]);
            }
            false
        };
        eng.step(c, Some(&mut tap))?;
        last_rows = c.len();
    }
    let p_dec = prob(&eng.logits(last_rows - 1)?, tok);

    // (b) One layer-major pass with the capture on.
    eng.reset()?;
    eng.prefill_capture = Some(Vec::new());
    // --moe-decode: the pass's MoE sublayers run on the decode kernels.
    eng.debug_prefill_moe_decode = args.iter().any(|a| a == "--moe-decode");
    eng.prefill(&prompt)?;
    let pf: HashMap<String, Vec<u16>> = eng.prefill_capture.take().unwrap().into_iter().collect();
    let p_pf = prob(&eng.logits(0)?, tok);

    println!("{:40} {:>12} {:>14} {:>8}", "sublayer input", "cos last row", "min cos (row)", "rows");
    for name in &order {
        let (Some(a), Some(b)) = (dec.get(name), pf.get(name)) else {
            println!("{name:40} missing on one path");
            continue;
        };
        let rows = (a.len() / HID).min(b.len() / HID);
        let row = |x: &[u16], r: usize| x[r * HID..(r + 1) * HID].to_vec();
        let last = cosine(&row(a, rows - 1), &row(b, rows - 1));
        let (mut worst, mut at) = (1f64, 0);
        for r in 0..rows {
            let c = cosine(&row(a, r), &row(b, r));
            if c < worst {
                worst = c;
                at = r;
            }
        }
        let fc = cosine(&row(a, focus), &row(b, focus));
        println!("{name:40} {last:12.6} {worst:9.6} ({at:4}) {rows:8}  decision row {focus}: {fc:.6}");
        if show_rows.iter().any(|l| name.starts_with(&format!("layers.{l}."))) {
            let first: Vec<String> = (0..8.min(rows)).map(|r| format!("{:.4}", cosine(&row(a, r), &row(b, r)))).collect();
            let below = (0..rows).filter(|&r| cosine(&row(a, r), &row(b, r)) < 0.999).count();
            println!("{:40} rows 0-7: {}; rows below 0.999: {below}", "", first.join(" "));
            let amax = |x: &[u16]| x.iter().map(|&v| bf(v).abs()).fold(0f64, f64::max);
            let am: Vec<String> = (0..8.min(rows)).map(|r| format!("{:.2}", amax(&row(a, r)))).collect();
            let all = (0..rows).map(|r| amax(&row(a, r))).collect::<Vec<_>>();
            let mut sorted = all.clone();
            sorted.sort_by(|x, y| x.partial_cmp(y).unwrap());
            println!("{:40} decode |x| max rows 0-7: {}; median row {:.2}, p99 row {:.2}", "", am.join(" "), sorted[rows / 2], sorted[rows * 99 / 100]);
        }
    }
    println!("p(token {tok}): decode steps {p_dec:.4}, prefill pass {p_pf:.4}");
    Ok(())
}
