//! Self-check of the reference activations: for every prompt in
//! `<dir>/index.json`, verify each file's sha256-named entry opens, then
//! recompute every forward's logits from the stored final state with the
//! checkpoint's BF16 lm_head and compare top-1 with the stored logits and the
//! generated tokens. Prints one JSON line per prompt and a summary line;
//! exits 1 if any top-1 differs from the stored logits.
//!
//! usage: refact-check [DIR] [--limit N]   (DIR defaults to the recorded reference-activation directory)

use std::path::PathBuf;

use dgx_parity::refact::{Index, LmHead, RefActivations, self_check};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut dir = PathBuf::from("results/ref-activations");
    let mut limit = usize::MAX;
    while let Some(a) = args.next() {
        if a == "--limit" {
            limit = args.next().ok_or_else(|| anyhow::anyhow!("--limit needs a value"))?.parse()?;
        } else {
            dir = PathBuf::from(a);
        }
    }
    let index = Index::open(&dir)?;
    anyhow::ensure!(index.format == "dgxer-refact-v1", "unknown format {}", index.format);
    let ckpt_dir = dgx_model::default_checkpoint_dir().ok_or_else(|| anyhow::anyhow!("checkpoint not found"))?;
    let ckpt = dgx_model::CheckpointIndex::open(&ckpt_dir)?;
    let lm = LmHead::load(&ckpt)?;
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let (mut fwd, mut ok_stored, mut ok_gen, mut files, mut fin_ok) = (0, 0, 0, 0, 0);
    let mut max_diff = 0f32;
    for e in index.prompts.iter().take(limit) {
        let r = RefActivations::open(&dir.join(&e.file))?;
        anyhow::ensure!(r.metadata().get("prompt_id") == Some(&e.id), "{}: prompt_id mismatch", e.file);
        let c = self_check(&r, &lm, threads)?;
        println!("{}", serde_json::to_string(&c)?);
        files += 1;
        fwd += c.forwards;
        ok_stored += c.top1_match_stored;
        ok_gen += c.top1_match_generated;
        fin_ok += c.final_state_is_logits_input as usize;
        max_diff = max_diff.max(c.max_abs_logit_diff);
    }
    println!(
        "{}",
        serde_json::json!({"summary": true, "prompts": files, "forwards": fwd,
            "top1_match_stored": ok_stored, "top1_match_generated": ok_gen,
            "final_state_is_logits_input": fin_ok, "max_abs_logit_diff": max_diff})
    );
    if ok_stored != fwd {
        std::process::exit(1);
    }
    Ok(())
}
