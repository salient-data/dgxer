//! Loading Muse Glimmer: the counterpart of the Qwen engines' `crates/engine/src/bin/common/load.rs`.

use std::path::Path;
use std::time::Instant;

use anyhow::Context;

use crate::pack::{
    Plan,
    draft::{DraftSizes, plan_draft},
};
use crate::{Engine, Options};

/// Refuses a checkpoint whose config is not the one this build's kernels are compiled for.
pub fn check_model(dir: &Path) -> anyhow::Result<dgx_model::muse::Config> {
    let cfg = dgx_model::muse::Config::from_file(&dir.join("config.json"))?;
    cfg.text_config.check_engine_shapes().context("checkpoint shapes")?;
    Ok(cfg)
}

/// The drafter's checkpoint folder and packed file, checked by their headers before anything is loaded. None: neither is set, and the server runs without
/// drafts. One alone, a missing or incomplete file, or another revision is an error: a server never starts without the drafts that its settings ask for.
pub fn check_drafter_files<'a>(checkpoint: Option<&'a Path>, packed: Option<&'a Path>) -> anyhow::Result<Option<(&'a Path, &'a Path)>> {
    drafter_files(checkpoint, packed, |dir| {
        dgx_model::muse::check_drafter(&dir.join("config.json"))?;
        Ok(plan_draft(&dgx_model::CheckpointIndex::open(dir)?, &DraftSizes::RELEASED)?)
    })
}

fn drafter_files<'a>(checkpoint: Option<&'a Path>, packed: Option<&'a Path>, plan: impl Fn(&Path) -> anyhow::Result<Plan>) -> anyhow::Result<Option<(&'a Path, &'a Path)>> {
    let (dir, file) = match (checkpoint, packed) {
        (None, None) => return Ok(None),
        (Some(dir), Some(file)) => (dir, file),
        (Some(dir), None) => anyhow::bail!("drafter_checkpoint is {}, but drafter_packed is not set: set both, or neither for a server without drafts", dir.display()),
        (None, Some(file)) => anyhow::bail!("drafter_packed is {}, but drafter_checkpoint is not set: set both, or neither for a server without drafts", file.display()),
    };
    let plan = plan(dir).with_context(|| format!("drafter_checkpoint {}", dir.display()))?;
    plan.check_header(file).with_context(|| format!("drafter_packed {}", file.display()))?;
    Ok(Some((dir, file)))
}

/// Loads the engine from a packed weight file. `dir`: the checkpoint, whose folder's name is the revision that the packed file must have. The bound of a
/// round's tokens is for the Qwen models' table.
pub fn engine_from_dgxw_with_round_bound(dir: &Path, packed: &Path, opts: Options, _max_round_tokens: usize) -> anyhow::Result<Engine> {
    engine_with_drafter(dir, packed, None, opts)
}

/// The same with a drafter, `(checkpoint, packed file)` as [`check_drafter_files`] gives them.
pub fn engine_with_drafter(dir: &Path, packed: &Path, drafter: Option<(&Path, &Path)>, opts: Options) -> anyhow::Result<Engine> {
    check_model(dir)?;
    let revision = dir.file_name().context("the checkpoint's folder has no name")?.to_string_lossy().into_owned();
    // Before anything is loaded or allocated: the pool must fit too, which the loader does not count. A server with
    // pictures has asked for the encoder and the pictures in memory before.
    if let Some(text) = crate::size::examine(dir, packed, drafter, &opts, None)?.refusal {
        anyhow::bail!(text);
    }
    let kernels = dgx_kernels::module_for(opts.max_ctx).with_context(|| format!("max_ctx {} is above this build's {} tokens", opts.max_ctx, dgx_kernels::CEILING.max_ctx))?;
    eprintln!("kernels: {}", kernels.describe());
    let ctx = dgx_gpu::Context::new(0)?;
    let module = dgx_gpu::Module::load(&ctx, kernels.image())?;
    let stream = dgx_gpu::Stream::new(&ctx)?;
    let t0 = Instant::now();
    let (weights, _) = dgx_loader::dgxw::read(&ctx, &stream, packed, &revision, false)?;
    eprintln!("weights loaded in {:.1} s", t0.elapsed().as_secs_f64());
    let mut engine = Engine::new(ctx.clone(), module, weights, opts)?;
    if let Some((dir, packed)) = drafter {
        let (t0, revision) = (Instant::now(), dir.file_name().context("the drafter's folder has no name")?.to_string_lossy());
        engine.set_drafter(dgx_loader::dgxw::read(&ctx, &stream, packed, &revision, false)?.0)?;
        eprintln!("drafter loaded in {:.1} s", t0.elapsed().as_secs_f64());
    }
    Ok(engine)
}

/// [`engine_from_dgxw_with_round_bound`] for the test programs, which take the checkpoint from `DGX_CHECKPOINT`.
pub fn engine_from_dgxw(packed: &Path, opts: Options) -> anyhow::Result<Engine> {
    let dir = dgx_model::default_checkpoint_dir().ok_or_else(|| anyhow::anyhow!("set DGX_CHECKPOINT to the checkpoint's directory"))?;
    engine_from_dgxw_with_round_bound(&dir, packed, opts, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::draft::tests::{Z, made_up};
    use crate::pack::tests::save;

    /// Both files or neither; every other case names the setting and the file.
    #[test]
    fn a_drafter_starts_whole_or_not_at_all() {
        let c = save("draft-start", &made_up());
        let (dir, file) = (c.index.dir.clone(), c.root.join("d.dgxw"));
        let plan = |d: &Path| Ok(plan_draft(&dgx_model::CheckpointIndex::open(d)?, &Z)?);
        let check = |d: Option<&Path>, f: Option<&Path>| drafter_files(d, f, plan).map(|x| x.map(|(d, f)| (d.to_owned(), f.to_owned())));
        let refused = |d: Option<&Path>, f: Option<&Path>| format!("{:#}", check(d, f).unwrap_err());
        assert!(check(None, None).unwrap().is_none());
        for (d, f, set, not) in [(Some(&*dir), None, "drafter_checkpoint is", "drafter_packed is not set"), (None, Some(&*file), "drafter_packed is", "drafter_checkpoint is not set")] {
            let e = refused(d, f);
            assert!(e.contains(set) && e.contains(not), "{e}");
        }
        let both = || refused(Some(&dir), Some(&file));
        let named = |e: String, what: &str| assert!(e.contains("drafter_packed") && e.contains("d.dgxw") && e.contains(what), "{what}: {e}");
        named(both(), "No such file");
        plan(&dir).unwrap().write(&c.index, &file, 1).unwrap();
        assert_eq!(check(Some(&dir), Some(&file)).unwrap(), Some((dir.clone(), file.clone())));
        let whole = std::fs::read(&file).unwrap();
        std::fs::write(&file, &whole[..whole.len() - 4096]).unwrap();
        named(both(), "incomplete");
        // A file of the same drafter in another revision.
        let mut other = plan(&dir).unwrap();
        other.revision = "another".into();
        other.write(&c.index, &file, 1).unwrap();
        named(both(), "another");
        let e = refused(Some(&c.root.join("nothing")), Some(&file));
        assert!(e.contains("drafter_checkpoint") && e.contains("nothing"), "{e}");
        // The released form's own check stands before all this: these made-up files have no config.json.
        let e = format!("{:#}", check_drafter_files(Some(&dir), Some(&file)).unwrap_err());
        assert!(e.contains("config.json"), "{e}");
    }
}
