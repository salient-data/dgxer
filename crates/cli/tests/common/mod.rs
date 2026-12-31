//! For the tests that start programs.

use std::ffi::OsStr;
use std::process::Command;

/// A command without the DGX_ variables that the shell of the test run may export: dgxer and a server read them.
pub fn command(program: impl AsRef<OsStr>) -> Command {
    let mut c = Command::new(program);
    for (k, _) in std::env::vars_os().filter(|(k, _)| k.to_string_lossy().starts_with("DGX_")) {
        c.env_remove(k);
    }
    c
}
