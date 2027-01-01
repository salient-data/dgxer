//! For the tests that start programs.

use std::ffi::OsStr;
use std::process::Command;

/// A command without the variables that the shell of the test run may export: dgxer and a server read `DGX_*`, and dgxer
/// takes a server or weights program from `DGXER_SERVE_BIN_*` and `DGXER_WEIGHTS_BIN_*`. tools/check-recipes.sh sets the
/// first for the serve parity test.
pub fn command(program: impl AsRef<OsStr>) -> Command {
    const READ: [&str; 3] = ["DGX_", "DGXER_SERVE_BIN_", "DGXER_WEIGHTS_BIN_"];
    let mut c = Command::new(program);
    for (k, _) in std::env::vars_os().filter(|(k, _)| READ.iter().any(|p| k.to_string_lossy().starts_with(p))) {
        c.env_remove(k);
    }
    c
}
