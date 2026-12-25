//! `dgxer service`: a systemd user unit that runs one recipe's server, starts it again when it fails and, with lingering
//! on, starts it at boot. The command prints the unit; the user installs it.
//!
//! The unit's program is `dgxer start --foreground`. On the native backend the server takes dgxer's place. On the
//! container backend dgxer waits for the container and exits with its code ([`wait_container`]). Either way systemd sees
//! the server's own exit code: 70 and 71 ask for a restart (README, API, Exit codes).

use anyhow::{Context as _, Result, anyhow, bail};
use std::path::Path;

/// The unit's name.
pub const UNIT: &str = "dgxer.service";

/// The unit for `recipe`, run by the `dgxer` at `dgxer`.
///
/// - A user unit cannot wait for the system's Docker service. A start that comes too early fails and is tried again.
/// - `SuccessExitStatus=143`: a container that was stopped ends with 128 + SIGTERM. That is a stop, not a failure.
/// - `ExecStop` also runs after the server ended by itself. It clears the run record; `-` lets it find nothing to stop.
pub fn unit(dgxer: &Path, recipe: &str) -> Result<String> {
    let bin = dgxer.to_str().ok_or_else(|| anyhow!("{} is not text", dgxer.display()))?;
    // systemd gives spaces, quotes, '%', '$' and '\' a meaning in a command line.
    let plain = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_./+@".contains(&b));
    if !bin.starts_with('/') || !plain(bin) {
        bail!("{bin}: a unit needs an absolute path of letters, digits and -_./+@");
    }
    if !crate::recipe::valid_name(recipe) {
        bail!("{recipe:?} is not a recipe name");
    }
    Ok(format!(
        "# Made by dgxer service --recipe {recipe}\n\
         [Unit]\n\
         Description=dgxer server, recipe {recipe}\n\
         StartLimitIntervalSec=3600\n\
         StartLimitBurst=10\n\
         \n\
         [Service]\n\
         Type=exec\n\
         ExecStart={bin} start --foreground --recipe {recipe}\n\
         ExecStop=-{bin} stop --recipe {recipe}\n\
         SuccessExitStatus=143\n\
         Restart=on-failure\n\
         RestartSec=15\n\
         TimeoutStopSec=90\n\
         LimitMEMLOCK=infinity\n\
         \n\
         [Install]\n\
         WantedBy=default.target\n"
    ))
}

/// How to install the unit, as the command says it on stderr, so that stdout holds the unit alone.
pub fn how_to_install(recipe: &str) -> String {
    format!(
        "To install it:\n  \
         mkdir -p ~/.config/systemd/user\n  \
         dgxer service --recipe {recipe} > ~/.config/systemd/user/{UNIT}\n  \
         systemctl --user daemon-reload\n  \
         systemctl --user enable --now {UNIT}\n\
         To start it at boot, before you log in:\n  \
         sudo loginctl enable-linger \"$USER\""
    )
}

/// Waits until the container `id` ends, and returns its exit code.
pub fn wait_container(id: &str) -> Result<i32> {
    let o = std::process::Command::new("docker").args(["wait", id]).output().context("running docker wait")?;
    if !o.status.success() {
        bail!("docker wait failed: {}", String::from_utf8_lossy(&o.stderr).trim());
    }
    let s = String::from_utf8_lossy(&o.stdout);
    s.trim().parse().map_err(|_| anyhow!("docker wait printed {:?}, not an exit code", s.trim()))
}

/// The arguments with which `dgxer update --restart` starts a recorded server again: in the background, also when a unit
/// had started it.
pub fn background_args(args: &[String]) -> Vec<String> {
    let mut v: Vec<String> = args.iter().filter(|a| *a != "--foreground").cloned().collect();
    if !v.iter().any(|a| a == "--detach") {
        v.push("--detach".into());
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value<'a>(unit: &'a str, key: &str) -> Vec<&'a str> {
        unit.lines().filter_map(|l| l.strip_prefix(key)?.strip_prefix('=')).collect()
    }

    #[test]
    fn the_unit_runs_the_recipe_in_the_foreground_and_restarts_a_failure() {
        let u = unit(Path::new("/opt/u/bin/dgxer"), "qwen4-1m").unwrap();
        assert_eq!(value(&u, "ExecStart"), ["/opt/u/bin/dgxer start --foreground --recipe qwen4-1m"]);
        assert_eq!(value(&u, "ExecStop"), ["-/opt/u/bin/dgxer stop --recipe qwen4-1m"]);
        assert_eq!(value(&u, "Restart"), ["on-failure"]);
        assert_eq!(value(&u, "SuccessExitStatus"), ["143"]);
        // Loading the weights is no part of the start for systemd: Type=exec ends the start once the program runs.
        assert_eq!(value(&u, "Type"), ["exec"]);
        assert!(value(&u, "TimeoutStartSec").is_empty());
        assert_eq!(value(&u, "WantedBy"), ["default.target"]);
        // The limit of starts allows Docker several minutes after a boot, and ends a loop.
        let n = |k: &str| value(&u, k)[0].parse::<u64>().unwrap();
        assert!(n("RestartSec") * n("StartLimitBurst") >= 120 && n("StartLimitIntervalSec") > n("RestartSec") * n("StartLimitBurst"));
        for l in u.lines() {
            assert!(!l.starts_with(' ') && !l.ends_with(' '), "{l:?}");
        }
    }

    #[test]
    fn a_path_or_name_that_systemd_would_read_differently_is_refused() {
        for p in ["/a b/dgxer", "/a%h/dgxer", "/a$HOME/dgxer", "/a\"/dgxer", "/a\\/dgxer", "/a\nExecStart=/x", "bin/dgxer", ""] {
            assert!(unit(Path::new(p), "qwen4").is_err(), "{p:?}");
        }
        for r in ["", "Qwen4", "a b", "x\ny", "%i"] {
            assert!(unit(Path::new("/b/dgxer"), r).is_err(), "{r:?}");
        }
    }

    #[test]
    fn a_restart_after_an_update_runs_in_the_background() {
        let v = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(background_args(&v(&["start", "--foreground", "--recipe", "qwen4"])), v(&["start", "--recipe", "qwen4", "--detach"]));
        assert_eq!(background_args(&v(&["start", "--detach"])), v(&["start", "--detach"]));
        assert_eq!(background_args(&v(&["start"])), v(&["start", "--detach"]));
    }

    #[test]
    fn the_install_lines_name_the_unit_and_the_recipe() {
        let h = how_to_install("qwen4");
        assert!(h.contains("dgxer service --recipe qwen4 > ~/.config/systemd/user/dgxer.service"));
        assert!(h.contains("enable --now dgxer.service") && h.contains("enable-linger"));
    }
}
