//! `dgxer service`: a systemd user unit that runs one recipe's server, starts it again when it fails and, with lingering
//! on, starts it at boot. The command prints the unit; the user installs it.
//!
//! The unit's program is `dgxer start --foreground`. On the native backend the server takes dgxer's place. On the
//! container backend dgxer waits for the container and exits with its code ([`wait_container`]). Either way systemd sees
//! the server's own exit code: 70 and 71 ask for a restart (README, API, Exit codes).

use crate::native;
use crate::plan::PATH_KEYS;
use crate::recipe::{is_secret, setting_of};
use anyhow::{Context as _, Result, anyhow, bail};
use std::path::Path;
use std::time::{Duration, Instant};

/// The unit's name.
pub const UNIT: &str = "dgxer.service";

/// The folders of the user's files that this shell sets and that a unit has to know: with another state folder, `dgxer
/// status` and `dgxer stop` in the shell would not find the unit's server, and a path in a setting can name each of them
/// ([`expand_path`](crate::plan::expand_path)).
pub fn folders(env: &dyn Fn(&str) -> Option<String>) -> Vec<(String, String)> {
    let home = env("HOME").unwrap_or_default();
    [("XDG_CONFIG_HOME", ".config"), ("XDG_STATE_HOME", ".local/state"), ("XDG_DATA_HOME", ".local/share"), ("XDG_CACHE_HOME", ".cache")]
        .into_iter()
        .filter_map(|(k, usual)| Some((k.to_string(), env(k).filter(|v| !v.is_empty() && *v != format!("{home}/{usual}"))?)))
        .collect()
}

/// Refuses a `--set` that a unit must not hold: a key, since others may read the file, and a path that starts in this
/// folder, since the unit runs in another one. The name and the value are read as
/// [`Resolved::set`](crate::recipe::Resolved::set) reads them, which drops the spaces around both.
pub fn check_set(assignment: &str) -> Result<()> {
    let (lhs, rhs) = assignment.split_once('=').unwrap_or((assignment, ""));
    let ((section, key), v) = (setting_of(lhs), rhs.trim());
    if ["", "unset"].contains(&v) {
        return Ok(());
    }
    if is_secret(section, key) {
        bail!("a unit is a file that others may read: put the key in a file that only you can read, and pass --set api_key_file=FILE");
    }
    let path = (section == "serve" && PATH_KEYS.contains(&key)) || (section, key) == ("prepare", "out");
    if path && !v.starts_with(['/', '~', '$']) {
        bail!("--set {assignment}: the unit runs in another folder than this one; give the whole path");
    }
    Ok(())
}

/// A word as systemd reads it back unchanged in a unit. `command`: in a command line `$` has a meaning too.
fn word(s: &str, command: bool) -> Result<String> {
    if s.chars().any(char::is_control) {
        bail!("{s:?} holds a character that a unit cannot hold");
    }
    if !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_./+@=:,".contains(&b)) {
        return Ok(s.to_string());
    }
    let s = s.replace('\\', "\\\\").replace('"', "\\\"").replace('%', "%%");
    Ok(format!("\"{}\"", if command { s.replace('$', "$$") } else { s }))
}

/// The unit for `recipe`, run by the `dgxer` at `dgxer` with the further options `more` of `dgxer start` and the
/// variables `vars`.
///
/// - A user unit cannot wait for the system's Docker service. A start that comes too early fails and is tried again.
/// - `SuccessExitStatus=143`: a container that was stopped ends with 128 + SIGTERM. That is a stop, not a failure.
/// - systemd runs `ExecStop` also after the unit's process ended by itself, then without MAINPID. By then the user may have
///   stopped that server and started another one, which is not the unit's to stop.
pub fn unit(dgxer: &Path, recipe: &str, more: &[String], vars: &[(String, String)]) -> Result<String> {
    let mut start = vec![String::new()];
    for m in more {
        start.push(word(m, true)?);
    }
    let mut set = String::new();
    for (k, v) in vars {
        set += &format!("Environment={}\n", word(&format!("{k}={v}"), false)?);
    }
    let stop = |bin: &str| format!("ExecStop=-/bin/sh -c 'test -z \"$$MAINPID\" || exec {bin} stop --recipe {recipe}'\n");
    text(dgxer, recipe, &start.join(" "), &set, &stop)
}

/// The unit that dgxer made up to v1.13 for the same server. It works; only its `ExecStop` stops whatever server runs.
pub fn earlier_unit(dgxer: &Path, recipe: &str) -> Result<String> {
    text(dgxer, recipe, "", "", &|bin| format!("ExecStop=-{bin} stop --recipe {recipe}\n"))
}

fn text(dgxer: &Path, recipe: &str, more: &str, set: &str, stop: &dyn Fn(&str) -> String) -> Result<String> {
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
         {set}\
         ExecStart={bin} start --foreground --recipe {recipe}{more}\n\
         {}\
         SuccessExitStatus=143\n\
         Restart=on-failure\n\
         RestartSec=15\n\
         TimeoutStopSec=90\n\
         LimitMEMLOCK=infinity\n\
         \n\
         [Install]\n\
         WantedBy=default.target\n",
        stop(bin)
    ))
}

/// How to install the unit, as the command says it on stderr, so that stdout holds the unit alone.
pub fn how_to_install(recipe: &str, more: &[String]) -> String {
    let more: String = more.iter().map(|m| format!(" {}", crate::plan::shell_quote(m))).collect();
    format!(
        "To install it:\n  \
         mkdir -p ~/.config/systemd/user\n  \
         dgxer service --recipe {recipe}{more} > ~/.config/systemd/user/{UNIT}\n  \
         systemctl --user daemon-reload\n  \
         systemctl --user enable --now {UNIT}\n\
         To start it at boot, before you log in:\n  \
         sudo loginctl enable-linger \"$USER\""
    )
}

/// How long [`wait_container`] goes on without a word from docker that the container runs.
const DOCKER_AWAY: Duration = Duration::from_secs(600);

/// Whether docker has been without such a word for too long. `since` holds the first look without one, so that a server
/// that ran for days has the whole time too.
fn away_too_long(since: &mut Option<Instant>, runs: bool, now: Instant) -> bool {
    if runs {
        *since = None;
        return false;
    }
    now.duration_since(*since.get_or_insert(now)) >= DOCKER_AWAY
}

/// Waits until the container `id` ends, and returns its exit code. `docker wait` also ends when Docker restarts or when
/// somebody ends that command; while the container runs, or Docker is away for some minutes, the wait goes on.
pub fn wait_container(id: &str) -> Result<i32> {
    let mut away = None;
    let mut said = false;
    loop {
        let o = std::process::Command::new("docker").args(["wait", id]).output().context("running docker wait")?;
        if o.status.success() {
            let s = String::from_utf8_lossy(&o.stdout);
            return s.trim().parse().map_err(|_| anyhow!("docker wait printed {:?}, not an exit code", s.trim()));
        }
        let why = String::from_utf8_lossy(&o.stderr).trim().to_string();
        let state = native::inspect_container(id);
        if let Ok(None) = state {
            bail!("the container is gone, and docker did not say how it ended: {why}");
        }
        // Without "true" it has ended, and the next docker wait says how; or Docker does not answer.
        let runs = state.is_ok_and(|s| s.is_some_and(|l| l.starts_with("true")));
        if away_too_long(&mut away, runs, Instant::now()) {
            bail!("docker wait failed: {why}");
        }
        if !said {
            eprintln!("dgxer: docker wait ended without an exit code ({why}); still waiting for the container");
            said = true;
        }
        std::thread::sleep(Duration::from_secs(1));
    }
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
        let u = unit(Path::new("/opt/u/bin/dgxer"), "qwen4-1m", &[], &[]).unwrap();
        assert_eq!(value(&u, "ExecStart"), ["/opt/u/bin/dgxer start --foreground --recipe qwen4-1m"]);
        assert_eq!(value(&u, "ExecStop"), ["-/bin/sh -c 'test -z \"$$MAINPID\" || exec /opt/u/bin/dgxer stop --recipe qwen4-1m'"]);
        assert!(value(&u, "Environment").is_empty());
        let e = earlier_unit(Path::new("/opt/u/bin/dgxer"), "qwen4-1m").unwrap();
        assert_eq!(value(&e, "ExecStop"), ["-/opt/u/bin/dgxer stop --recipe qwen4-1m"]);
        assert_eq!(value(&e, "ExecStart"), value(&u, "ExecStart"));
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
    fn docker_has_the_whole_time_however_long_the_server_ran() {
        let (t0, s) = (Instant::now(), Duration::from_secs(1));
        let mut since = None;
        // The server ran for a day before the first look without an answer.
        let first = t0 + 86_400 * s;
        assert!(!away_too_long(&mut since, false, first));
        assert!(!away_too_long(&mut since, false, first + DOCKER_AWAY - s));
        assert!(away_too_long(&mut since, false, first + DOCKER_AWAY));
        // Docker's word that it runs ends the count, and the next silence has the whole time again.
        assert!(!away_too_long(&mut since, true, first + DOCKER_AWAY));
        assert!(!away_too_long(&mut since, false, first + 2 * DOCKER_AWAY));
        assert!(!away_too_long(&mut since, false, first + 3 * DOCKER_AWAY - s));
        assert!(away_too_long(&mut since, false, first + 3 * DOCKER_AWAY));
    }

    #[test]
    fn a_path_or_name_that_systemd_would_read_differently_is_refused() {
        for p in ["/a b/dgxer", "/a%h/dgxer", "/a$HOME/dgxer", "/a\"/dgxer", "/a\\/dgxer", "/a\nExecStart=/x", "bin/dgxer", ""] {
            assert!(unit(Path::new(p), "qwen4", &[], &[]).is_err(), "{p:?}");
        }
        for r in ["", "Qwen4", "a b", "x\ny", "%i"] {
            assert!(unit(Path::new("/b/dgxer"), r, &[], &[]).is_err(), "{r:?}");
        }
    }

    #[test]
    fn options_and_folders_reach_systemd_unchanged() {
        let v = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let more = v(&["--image", "127.0.0.1:5000/a@sha256:ab", "--set", "model=a b", "--set", "prepare.out=/w/50%$x\"\\"]);
        let u = unit(Path::new("/b/dgxer"), "qwen4", &more, &[("XDG_STATE_HOME".into(), "/s $a%".into())]).unwrap();
        assert_eq!(
            value(&u, "ExecStart"),
            [r#"/b/dgxer start --foreground --recipe qwen4 --image 127.0.0.1:5000/a@sha256:ab --set "model=a b" --set "prepare.out=/w/50%%$$x\"\\""#]
        );
        assert_eq!(value(&u, "Environment"), [r#""XDG_STATE_HOME=/s $a%%""#]);
        assert!(unit(Path::new("/b/dgxer"), "qwen4", &v(&["--set", "a=b\nExecStart=/x"]), &[]).is_err());
        let env = |k: &str| match k {
            "HOME" => Some("/h".to_string()),
            "XDG_CONFIG_HOME" => Some("/h/.config".into()),
            "XDG_STATE_HOME" => Some("/s".into()),
            "XDG_DATA_HOME" => Some(String::new()),
            "XDG_CACHE_HOME" => Some("/mnt/c".into()),
            _ => None,
        };
        let pair = |k: &str, v: &str| (k.to_string(), v.to_string());
        assert_eq!(folders(&env), [pair("XDG_STATE_HOME", "/s"), pair("XDG_CACHE_HOME", "/mnt/c")]);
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
        let h = how_to_install("qwen4", &[]);
        assert!(h.contains("dgxer service --recipe qwen4 > ~/.config/systemd/user/dgxer.service"));
        assert!(h.contains("enable --now dgxer.service") && h.contains("enable-linger"));
    }
}
