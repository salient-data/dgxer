//! Checks the round graph's MTP draft steps against the same steps run eagerly
//! (a debugging aid): one speculative round on the first reference prompt,
//! then the round's catch-up and draft step 1 recomputed with the DraftHead
//! outside the graph, from the same engine state.
//!
//! ```text
//! round_check [--dgxw FILE] [--depth 2]
//! ```
//! Needs the whole model: run under the GPU lock.

use std::path::PathBuf;

use anyhow::Result;
use dgx_engine::Options;
use dgx_engine::round_forward::{SpecRound, mtp_rows, mtp_step_from_row};
use dgx_spec::draft::DraftHead;
use dgx_spec::sample::SampleSeq;

#[path = "common/load.rs"]
mod load;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let depth: u32 = args.iter().position(|a| a == "--depth").map_or(2, |i| args[i + 1].parse().unwrap());
    let dgxw = PathBuf::from(std::env::var("HOME")? + "/.cache/dgxer/qwen38-flash-next.dgxw");
    let mut eng = load::engine_from_dgxw(&dgxw, Options { max_ctx: 4096, max_rows: 9, ..Options::default() })?;
    let cfg = dgx_model::ModelConfig::from_file(&dgx_model::default_checkpoint_dir().unwrap().join("config.json"))?;
    let cs = dgx_engine::rope::cos_sin_table(4096 + 16, cfg.text_config.rope_parameters.rope_theta);
    let head = DraftHead::new(&eng.ctx, &eng.module, &eng.weights, &cs, 16, 4096)?;
    let v: serde_json::Value = serde_json::from_str(std::fs::read_to_string("results/mtp-ref/requests.jsonl")?.lines().next().unwrap())?;
    let prompt: Vec<u32> = v["prompt_token_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
    let n = prompt.len();
    let mut sr = SpecRound::new(&mut eng, head, &prompt, SampleSeq { temperature: 0.0, ..Default::default() }, depth, 0.0)?;
    sr.driver.adapt = false;
    sr.driver.draft_log_cap = 64;
    let out = sr.generate(&mut eng, 1, &[])?;
    let log = sr.driver.draft_log.clone();
    eprintln!("round 1 emitted {out:?}; drafts after it {:?}", log[0]);
    // Eager recompute from scratch: the prompt plus the first emitted token in
    // 8-row steps with the MTP over the same rows (as prefill), so the last MTP
    // row pairs X(n - 1) with out[0] at n - 1 and drafts position n + 1.
    let head = sr.finish(&mut eng)?;
    let seq: Vec<u32> = prompt.iter().copied().chain([out[0]]).collect();
    eng.reset()?;
    let mut p = 0;
    let mut r = 0;
    while p + 1 < seq.len() {
        r = 8.min(seq.len() - 1 - p);
        eng.step(&seq[p..p + r], None)?;
        let next: Vec<i32> = seq[p + 1..p + 1 + r].iter().map(|&t| t as i32).collect();
        unsafe { mtp_rows(&eng, &head, &next, p, r)? };
        p += r;
    }
    let d0 = head.top_id.to_vec()?[(r - 1) * 64];
    unsafe { mtp_step_from_row(&eng, &head, r - 1, d0, n)? };
    let d1 = head.top_id.to_vec()?[0];
    println!("graph drafts {:?}; eager draft 0 {d0}, eager step-1 draft {d1}; target emitted {out:?}", &log[0].1);
    Ok(())
}
