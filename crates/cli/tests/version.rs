//! `dgxer --version` prints the version the build script chose (build.rs: DGXER_VERSION, else the tag at HEAD, else
//! git describe, else "dev"), never the workspace's crate version alone.

use std::process::Command;

#[test]
fn version_is_the_build_version_not_the_crate_version() {
    let out = Command::new(env!("CARGO_BIN_EXE_dgxer")).arg("--version").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert_eq!(text.trim(), format!("dgxer {}", env!("DGXER_BUILD_VERSION")));
    let v = env!("DGXER_BUILD_VERSION");
    // One of the forms build.rs can give: a release tag vX.Y[.Z] or what git describe adds to it, a commit (no tag in
    // the clone), or "dev" (no git). A crate version such as 0.1.0 is none of them, whatever its number.
    let tag = v.strip_prefix('v').is_some_and(|r| r.starts_with(|c: char| c.is_ascii_digit()));
    let c = v.strip_suffix("-dirty").unwrap_or(v);
    let commit = c.len() >= 7 && c.chars().all(|c| c.is_ascii_hexdigit());
    assert!(tag || commit || v == "dev", "dgxer --version prints {v:?}: not a release tag, a commit or dev");
}
