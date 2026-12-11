//! Memory of the serving configuration: MemAvailable after the engine
//! loads and after the prefill pass buffers are reserved.
//!
//! ```text
//! mem_probe [--max-ctx 262144] [--kv-tokens 1000000] [--snapshots 16] [--pass-rows 16384] [--prefill N]
//! ```
//! `--prefill N`: then prefills N tokens of the long KL prompts in passes of
//! `--pass-rows` on lane 0 and reports after each pass.
//! ```text
//! ```
//! Loads the whole model (about 80 GB): run under the GPU lock.

use std::path::PathBuf;

use dgx_engine::Options;

#[path = "../../../engine/src/bin/common/load.rs"]
mod load;

fn arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn avail() -> f64 {
    let m = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    m.lines().find(|l| l.starts_with("MemAvailable")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0) / 1048576.0
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dgxw = PathBuf::from(std::env::var("HOME")? + "/.cache/dgxer/qwen38-flash-next.dgxw");
    let max_ctx: usize = arg(&args, "--max-ctx", 262_144);
    let kv_tokens: usize = arg(&args, "--kv-tokens", 1_000_000);
    let snapshots: usize = arg(&args, "--snapshots", 16);
    let pass_rows: usize = arg(&args, "--pass-rows", 16384);
    println!("before load: {:.1} GiB available", avail());
    let kv_pages = Some(kv_tokens.div_ceil(64).max(max_ctx.div_ceil(64) + 1));
    let mut eng = load::engine_from_dgxw(&dgxw, Options { max_ctx, lanes: 6, snapshots, kv_pages, ..Options::default() })?;
    println!("engine (max_ctx {max_ctx}, {kv_tokens} KV tokens, {snapshots} snapshots): {:.1} GiB available", avail());
    eng.prefill_reserve(pass_rows)?;
    println!("pass buffers ({pass_rows} rows): {:.1} GiB available", avail());
    eng.reset()?;
    eng.prefill_begin_snap(&(1000..1100).collect::<Vec<u32>>(), &[])?;
    while eng.prefill_layer()? {}
    eng.prefill_finish()?;
    println!("after a 100-token prefill: {:.1} GiB available", avail());
    eng.step(&[1000], None)?;
    println!("after one decode step: {:.1} GiB available", avail());
    for lane in 1..6 {
        eng.lane = lane;
        eng.step(&[1000], None)?;
    }
    println!("after a step on each lane: {:.1} GiB available", avail());
    let n: usize = arg(&args, "--prefill", 0);
    if n > 0 {
        let mut p: Vec<u32> = Vec::new();
        for l in std::io::BufRead::lines(std::io::BufReader::new(std::fs::File::open("results/kl/reference-bf16.jsonl")?)) {
            let v: serde_json::Value = serde_json::from_str(&l?)?;
            if v["category"] == "long" {
                p.extend(v["prompt_token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32));
            }
        }
        while p.len() < n {
            p.extend_from_within(..);
        }
        eng.lane = 0;
        eng.reset()?;
        let mut from = 0;
        while from < n {
            let to = (from + pass_rows).min(n) / 2048 * 2048;
            let to = if to <= from { n } else { to };
            let slots = vec![-1; dgx_engine::snap_boundaries(from, to - from)];
            eng.pos = from;
            eng.prefill_begin_snap(&p[from..to], &slots)?;
            while eng.prefill_layer()? {}
            eng.prefill_finish()?;
            println!("prefill pass {from}..{to}: {:.1} GiB available", avail());
            from = to;
        }
    }
    Ok(())
}
