//! `dgxer report` and `dgxer service` as a user runs them. `docker` and `nvidia-smi` are fakes on PATH, and HOME is a
//! scratch directory. Every place that a user, a client or another program can fill holds a word that must not reach the
//! report: the user name, the host name, a key, a prompt, paths, names and environment values.

use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// The planted word. It is part of every path of these tests, too.
const PRIVATE: &str = "zq7canary";

/// Writes an executable file. Another process makes it: a write handle that a parallel test's child inherits would make the file busy.
fn program(p: &Path, text: &str) {
    let t = p.with_extension("text");
    std::fs::write(&t, text).unwrap();
    let o = Command::new("sh").args(["-c", "cp \"$1\" \"$2\" && chmod 755 \"$2\" && rm \"$1\"", "sh"]).arg(&t).arg(p).status().unwrap();
    assert!(o.success(), "{}", p.display());
}

struct Host {
    d: PathBuf,
}

impl Host {
    fn new(name: &str) -> Host {
        let d = std::env::temp_dir().join(format!("{PRIVATE}-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        for s in ["bin", "config/dgxer/recipes", "state/dgxer/run", "work"] {
            std::fs::create_dir_all(d.join(s)).unwrap();
        }
        let h = Host { d };
        h.tool("nvidia-smi", "case \"$*\" in *driver_version\\ *) echo '610.43.02' ;; *) echo 'NVIDIA GB10, 12.1, 610.43.02, [N/A]' ;; esac");
        h.tool(
            "docker",
            &format!(
                r#"case "$1" in
  info) case "$3" in *Runtimes*) echo '{{"nvidia":{{}},"{PRIVATE}":{{}}}}' ;; *) echo 29.1.3-{PRIVATE} ;; esac ;;
  inspect) case "$3" in *OOMKilled*) echo 'exited 70 false' ;; *) echo '{PRIVATE}' ;; esac ;;
  logs) echo 'prompt: {PRIVATE}'; echo "panicked at {PRIVATE}" >&2 ;;
  *) echo 'Error: No such image: {PRIVATE}' >&2; exit 1 ;;
esac"#
            ),
        );
        h
    }

    fn tool(&self, name: &str, body: &str) {
        let p = self.d.join("bin").join(name);
        program(&p, &format!("#!/bin/bash\n{body}\n"));
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_dgxer"))
            .args(args)
            .current_dir(self.d.join("work"))
            .env_clear()
            .env("PATH", format!("{}:/usr/bin:/bin", self.d.join("bin").display()))
            .env("HOME", self.d.join(format!("home-{PRIVATE}")))
            .env("USER", PRIVATE)
            .env("LOGNAME", PRIVATE)
            .env("HOSTNAME", PRIVATE)
            .env("DGX_API_KEY", format!("{PRIVATE}-key"))
            .env("HF_TOKEN", format!("{PRIVATE}-token"))
            .env("XDG_CONFIG_HOME", self.d.join("config"))
            .env("XDG_STATE_HOME", self.d.join("state"))
            .output()
            .unwrap()
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.d);
    }
}

fn reports(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect()
}

fn planted(name: &str) -> Host {
    let h = Host::new(name);
    let weights = h.d.join("weights");
    std::fs::create_dir_all(&weights).unwrap();
    std::fs::write(weights.join("pack.dgxw"), "12345").unwrap();
    std::fs::write(weights.join("weights.env"), format!("MODEL_REV={PRIVATE}\nPACKED={}\n", weights.join("pack.dgxw").display())).unwrap();
    std::fs::write(
        h.d.join(format!("config/dgxer/recipes/{PRIVATE}.toml")),
        format!(
            "[recipe]\nname = \"{PRIVATE}\"\nextends = \"qwen4\"\ndescription = \"{PRIVATE}\"\n[prepare]\nout = \"{}\"\n[serve]\nhost = \"10.9.8.7\"\nport = 8471\nlanes = 3\napi_key = \"{PRIVATE}-key\"\nmodel = \"{PRIVATE}\"\n",
            weights.display()
        ),
    )
    .unwrap();
    // One server record of each kind; neither runs. Their logs hold private lines beside the phrases that are counted.
    let log = h.d.join("server.log");
    std::fs::write(&log, format!("user said {PRIVATE}\nthread 'main' panicked at {PRIVATE}.rs\ndgx-engine: device error for {PRIVATE}\ndgx-engine: device error for {PRIVATE}\n")).unwrap();
    let rec = |recipe: &str, extra: &str| {
        let t = format!(
            r#"{{"recipe":"{recipe}","pid":4000000,"exe":"/{PRIVATE}/dgx-serve-cuda","host":"{PRIVATE}.example","port":8471,"log":{:?},"config":"/{PRIVATE}/x.toml","started":1000{extra},"args":["start","--set","model={PRIVATE}"],"cwd":"/{PRIVATE}"}}"#,
            log.display().to_string()
        );
        std::fs::write(h.d.join(format!("state/dgxer/run/{recipe}.json")), t).unwrap();
    };
    rec(PRIVATE, "");
    rec("qwen4", &format!(r#","container":"{PRIVATE}","image_id":"sha256:{PRIVATE}""#));
    h
}

/// A driver or a Docker that hangs is a case for `dgxer report`: the report is written all the same.
#[test]
fn a_report_is_written_while_the_driver_and_docker_hang() {
    let h = planted("hang");
    for t in ["nvidia-smi", "docker"] {
        h.tool(t, "exec sleep 600");
    }
    let out = h.d.join("hang.txt");
    let t0 = std::time::Instant::now();
    let o = h.run(&["report", "--recipe", PRIVATE, "--backend", "native", "--out", out.to_str().unwrap()]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success() && std::fs::read_to_string(&out).is_ok_and(|t| t.len() > 500), "{err}");
    // Each is asked once for all questions of the report, and Docker once more for the recorded server.
    assert!(t0.elapsed() < std::time::Duration::from_secs(100), "{:?}: {err}", t0.elapsed());
    for t in ["nvidia-smi", "docker"] {
        assert_eq!(err.matches(&format!("{t} did not answer within 20 s")).count(), 1, "{err}");
    }
}

#[test]
fn a_report_holds_none_of_the_planted_text() {
    let h = planted("report");
    for backend in ["native", "container"] {
        let image = format!("registry.example/{PRIVATE}:1");
        let mut args = vec!["report", "--recipe", PRIVATE, "--backend", backend];
        if backend == "container" {
            args.extend(["--image", &image]);
        }
        let out = h.d.join(format!("{backend}.txt"));
        let o = h.run(&[&args[..], &["--out", out.to_str().unwrap()]].concat());
        assert!(o.status.success(), "{backend}: {}", String::from_utf8_lossy(&o.stderr));
        assert!(String::from_utf8_lossy(&o.stdout).contains("Read it before you share it"));
        let t = std::fs::read_to_string(&out).unwrap();
        assert!(!t.to_lowercase().contains(PRIVATE), "{backend}:\n{t}");
        assert!(!t.contains("10.9.8.7") && !t.contains("/home") && !t.contains("/tmp") && !t.contains("registry"), "{backend}:\n{t}");
        // The machine's own names are on no list either.
        for name in ["/etc/hostname", "/proc/sys/kernel/hostname"].iter().filter_map(|p| std::fs::read_to_string(p).ok()) {
            let name = name.trim();
            assert!(name.len() < 4 || !t.contains(name), "{backend}: the host name is in:\n{t}");
        }
        let has = |l: &str| assert!(t.lines().any(|x| x == l), "{backend}: no line {l:?} in:\n{t}");
        has("name: one of the user's own, which extends qwen4-nvfp4");
        has("  host = one other address *");
        has("  lanes = 3 *");
        has("  api_key = (set, not shown) *");
        has("DGX_ variables in the environment: 1");
        has("NVIDIA driver: 610.43.02");
        has("docker: 29.1.3");
        has("packed file: 5 bytes");
        has("  log lines with \"device error\": 2");
        has("  log lines with \"panicked at\": 1");
        has("last qwen4 container: exited, exit code 70, ended for memory: no");
        has(if backend == "native" { "servers run: on the host" } else { "published image: no" });
        assert_eq!(std::fs::metadata(&out).unwrap().permissions().mode() & 0o777, 0o600);
    }
}

#[test]
fn a_report_replaces_no_file_and_its_default_name_is_in_the_current_directory() {
    let h = planted("file");
    let o = h.run(&["report", "--backend", "native"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let f = reports(&h.d.join("work"));
    assert_eq!(f.len(), 1);
    let name = f[0].file_name().unwrap().to_str().unwrap().to_string();
    assert!(name.starts_with("dgxer-report-") && name.ends_with(".txt"), "{name}");
    let o = h.run(&["report", "--backend", "native", "--out", &name]);
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("creating"));
}

#[test]
fn the_unit_goes_to_stdout_alone_and_systemd_accepts_it() {
    let h = Host::new("service");
    // The path of the test's binary may hold characters that a unit refuses; an install's path is plain.
    let prefix = h.d.join("prefix");
    let vdir = prefix.join("share/dgxer/versions/v1.10/qwen4/bin");
    std::fs::create_dir_all(&vdir).unwrap();
    std::fs::create_dir_all(prefix.join("bin")).unwrap();
    // Another process copies: a write handle that a parallel test's child inherits would make the file busy.
    assert!(Command::new("cp").arg(env!("CARGO_BIN_EXE_dgxer")).arg(vdir.join("dgxer")).status().unwrap().success());
    std::os::unix::fs::symlink(vdir.join("dgxer"), prefix.join("bin/dgxer")).unwrap();
    let o = Command::new(prefix.join("bin/dgxer")).args(["service", "--recipe", "qwen4-1m"]).env("XDG_CONFIG_HOME", h.d.join("config")).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let unit = String::from_utf8(o.stdout).unwrap();
    // The command that an update moves, not the installed release's own path.
    let bin = std::fs::canonicalize(&prefix).unwrap().join("bin/dgxer");
    assert!(unit.contains(&format!("ExecStart={} start --foreground --recipe qwen4-1m\n", bin.display())), "{unit}");
    assert!(String::from_utf8_lossy(&o.stderr).contains("systemctl --user enable --now dgxer.service"));
    let f = h.d.join("dgxer.service");
    std::fs::write(&f, &unit).unwrap();
    // systemd's own reader, where the host has it: it reads the file and starts nothing.
    if let Ok(v) = Command::new("systemd-analyze").args(["--user", "verify", "--man=no"]).arg(&f).output() {
        let e = String::from_utf8_lossy(&v.stderr);
        assert!(!e.contains("dgxer.service"), "{e}");
    }
}

#[test]
fn foreground_and_detach_exclude_each_other() {
    let h = Host::new("flags");
    for with in ["--detach", "--dry-run"] {
        let o = h.run(&["start", "--foreground", with]);
        assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("cannot be used with"), "{with}");
    }
}
