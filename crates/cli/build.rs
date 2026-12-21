//! Sets `DGXER_BUILD_VERSION`, the version `dgxer --version` prints:
//! 1. `DGXER_VERSION` from the environment, which install.sh sets to the release tag it builds;
//! 2. else the tag at HEAD (`git describe --tags --exact-match`);
//! 3. else `git describe --tags --always --dirty` (a development build: the last tag, commits since, the commit);
//! 4. else `dev`.
//! The crate version (the workspace's) is not the release version, so it is never printed alone.

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    let s = String::from_utf8(out.stdout).ok()?.trim().to_string();
    (out.status.success() && !s.is_empty()).then_some(s)
}

fn main() {
    println!("cargo:rerun-if-env-changed=DGXER_VERSION");
    // A new commit or tag at HEAD changes the version: rerun when HEAD (per worktree), the branch HEAD names, or the
    // tags move. HEAD holds only "ref: refs/heads/NAME" on a branch, so a commit changes the branch's ref file (in the
    // common directory, shared by every worktree), not HEAD. Only paths that exist: cargo reruns on every build for
    // a missing one; a packed branch ref is covered by packed-refs.
    let head = git(&["rev-parse", "--absolute-git-dir"]).map(|d| format!("{d}/HEAD"));
    let common = git(&["rev-parse", "--path-format=absolute", "--git-common-dir"]);
    let branch = git(&["symbolic-ref", "-q", "HEAD"]);
    let refs = common.iter().flat_map(|c| {
        [Some(format!("{c}/refs/tags")), Some(format!("{c}/packed-refs")), branch.as_ref().map(|b| format!("{c}/{b}"))]
            .into_iter()
            .flatten()
    });
    for p in head.into_iter().chain(refs) {
        if std::path::Path::new(&p).exists() {
            println!("cargo:rerun-if-changed={p}");
        }
    }
    let v = std::env::var("DGXER_VERSION")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .or_else(|| git(&["describe", "--tags", "--exact-match", "HEAD"]))
        .or_else(|| git(&["describe", "--tags", "--always", "--dirty"]))
        .unwrap_or_else(|| "dev".to_string());
    println!("cargo:rustc-env=DGXER_BUILD_VERSION={v}");
}
