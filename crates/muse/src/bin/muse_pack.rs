//! `muse_pack write|check CHECKPOINT_DIR FILE [--threads N] [--any-size | --drafter]`: writes Muse Glimmer's packed weight file, or
//! packs again and compares with one. `--any-size` skips the shape gate of the released model, for made-up checkpoints. `--drafter`: the folder is the
//! released drafter's, and the file holds its weights.

use std::path::Path;
use std::time::Instant;

use dgx_model::{
    CheckpointIndex,
    muse::{Sizes, check_drafter},
};
use dgx_muse::{
    load::check_model,
    pack::{
        draft::{DraftSizes, plan_draft},
        plan,
    },
};

const USAGE: &str = "usage: muse_pack write|check CHECKPOINT_DIR FILE [--threads N] [--any-size | --drafter]";

fn main() -> anyhow::Result<()> {
    let (mut words, mut threads, mut any_size, mut drafter) = (Vec::new(), 4, false, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--any-size" => any_size = true,
            "--drafter" => drafter = true,
            "--threads" => threads = args.next().and_then(|n| n.parse().ok()).filter(|&n| n > 0).ok_or_else(|| anyhow::anyhow!(USAGE))?,
            _ if a.starts_with("--") => anyhow::bail!("unknown option {a}; {USAGE}"),
            _ => words.push(a),
        }
    }
    let [mode, dir, file] = words.as_slice() else { anyhow::bail!(USAGE) };
    anyhow::ensure!(!(any_size && drafter), USAGE);
    let (dir, file) = (Path::new(dir), Path::new(file));
    let plan = if drafter {
        check_drafter(&dir.join("config.json"))?;
        |index: &CheckpointIndex, _: &Path| Ok(plan_draft(index, &DraftSizes::RELEASED)?)
    } else if any_size {
        |index: &CheckpointIndex, dir: &Path| Ok(plan(index, &Sizes::from_file(&dir.join("config.json"))?)?)
    } else {
        |index: &CheckpointIndex, dir: &Path| -> anyhow::Result<_> { Ok(plan(index, &(&check_model(dir)?.text_config).into())?) }
    };
    let index = CheckpointIndex::open(dir)?;
    let plan = plan(&index, dir)?;
    let t = Instant::now();
    match mode.as_str() {
        "write" => plan.write(&index, file, threads)?,
        "check" => plan.check(&index, file, threads)?,
        _ => anyhow::bail!(USAGE),
    }
    let (n, bytes, s) = (plan.tensors, plan.manifest.total_bytes(), t.elapsed().as_secs_f64());
    println!("MUSE PACK {mode}: OK: {n} tensors, {} entries, {bytes} bytes in {s:.1} s, revision {}", plan.manifest.entries.len(), plan.revision);
    Ok(())
}
