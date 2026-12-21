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
    assert!(!v.is_empty());
    // The release tags are spelled vX.Y[.Z], so the bare crate version is never a correct answer.
    assert_ne!(v, env!("CARGO_PKG_VERSION"), "dgxer --version printed the crate version");
}
