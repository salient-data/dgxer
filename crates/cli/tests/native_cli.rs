//! The dgxer binary's native commands, without a GPU: the container backend refuses to run (v1.5), the native dry
//! runs print the per-model build and the native prepare, and `status` and `stop` act on a run record (here for a
//! `sleep` process standing in for a server).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn repo() -> PathBuf {
    std::fs::canonicalize(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).unwrap()
}

/// A scratch directory for XDG_STATE_HOME, XDG_CONFIG_HOME and the working directory (not a source tree).
fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("dgxer-native-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("state")).unwrap();
    std::fs::create_dir_all(d.join("config")).unwrap();
    d
}

fn dgxer(d: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dgxer"))
        .args(args)
        .current_dir(d)
        .env("XDG_STATE_HOME", d.join("state"))
        .env("XDG_CONFIG_HOME", d.join("config"))
        .env_remove("CARGO_TARGET_DIR")
        .output()
        .unwrap()
}

fn text(o: &Output) -> (String, String) {
    (String::from_utf8_lossy(&o.stdout).to_string(), String::from_utf8_lossy(&o.stderr).to_string())
}

#[test]
fn container_backend_runs_nothing_in_this_version() {
    let d = scratch("container");
    for stage in ["build", "prepare", "start"] {
        let o = dgxer(&d, &[stage, "--backend", "container"]);
        let (_, err) = text(&o);
        assert!(!o.status.success(), "{stage}");
        assert!(err.contains("runs from v1.5"), "{stage}: {err}");
    }
    // Its dry run still prints the Docker commands.
    let o = dgxer(&d, &["build", "--backend", "container", "--dry-run"]);
    assert!(o.status.success());
    assert!(text(&o).0.contains("tools/build-engine-image.sh"));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn native_is_the_default_and_its_dry_runs_name_the_per_model_build_and_prepare() {
    let d = scratch("dry");
    let r = repo();
    let o = dgxer(&d, &["build", "--dry-run", "--repo", r.to_str().unwrap()]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "{err}");
    let t = r.join("target-qwen4");
    assert_eq!(
        out.lines().collect::<Vec<_>>(),
        [
            format!("DGX_MODEL=qwen4 CARGO_TARGET_DIR={} cargo build --release --locked -p dgx-serving --bin dgx-serve-cuda", t.display()),
            format!("DGX_MODEL=qwen4 CARGO_TARGET_DIR={} cargo build --release --locked -p dgx-loader --example weights", t.display()),
        ]
    );
    let o = dgxer(&d, &["prepare", "--dry-run", "--repo", r.to_str().unwrap(), "--weights-bin", "/x/w", "--set", "prepare.out=/w/q4"]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "{err}");
    assert_eq!(out.trim(), format!("{}/tools/prepare-weights.sh --native --weights-bin /x/w --checkpoint qwen4 --out /w/q4", r.display()));
    let o = dgxer(&d, &["prepare", "--dry-run", "--recipe", "qwen4-bf16", "--repo", r.to_str().unwrap(), "--weights-bin", "/x/w", "--set", "prepare.out=/w/b"]);
    assert!(text(&o).0.contains("--checkpoint qwen4 --dense bf16 --out /w/b"));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn relative_paths_resolve_from_the_callers_directory() {
    // The prepare command runs in the source tree; a relative --repo, --weights-bin or prepare.out must still name
    // the paths the caller meant.
    let d = scratch("rel");
    let r = repo();
    let link = d.join("src");
    std::os::unix::fs::symlink(&r, &link).unwrap();
    let o = dgxer(&d, &["prepare", "--dry-run", "--repo", "src", "--weights-bin", "bin/w", "--set", "prepare.out=out/q4"]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "{err}");
    assert_eq!(
        out.trim(),
        format!("{0}/src/tools/prepare-weights.sh --native --weights-bin {0}/bin/w --checkpoint qwen4 --out {0}/out/q4", d.display())
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn start_needs_prepared_weights() {
    let d = scratch("start");
    let o = dgxer(&d, &["start", "--set", &format!("prepare.out={}", d.join("w").display())]);
    let (_, err) = text(&o);
    assert!(!o.status.success());
    assert!(err.contains("weights.env not found: run dgxer prepare --recipe qwen4 first"), "{err}");
    assert!(!d.join("state/dgxer/run/qwen4.json").exists());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn start_refuses_a_missing_api_key_file_before_anything_starts() {
    let d = scratch("key");
    let w = d.join("w");
    std::fs::create_dir_all(&w).unwrap();
    std::fs::write(
        w.join("weights.env"),
        format!("MODEL_HOST={0}/hub\nMODEL_REV=8e5a3e908c39c939720386f56dccabdcc4da79d1\nPACKED={0}/w/p.dgxw\n", d.display()),
    )
    .unwrap();
    let run = |extra: &[&str]| {
        let mut args = vec!["start".to_string(), "--set".into(), format!("prepare.out={}", w.display()), "--serve-bin".into(), d.join("no-bin").display().to_string()];
        args.extend(extra.iter().map(|s| s.to_string()));
        Command::new(env!("CARGO_BIN_EXE_dgxer"))
            .args(&args)
            .current_dir(&d)
            .env("HOME", &d)
            .env("XDG_STATE_HOME", d.join("state"))
            .env("XDG_CONFIG_HOME", d.join("config"))
            .env_remove("CARGO_TARGET_DIR")
            .output()
            .unwrap()
    };
    let key = d.join(".config/dgxer/api-key");
    let o = run(&[]);
    let (_, err) = text(&o);
    assert!(!o.status.success());
    assert!(err.contains(&format!("the API key file {} (serve.api_key_file) does not exist", key.display())), "{err}");
    assert!(err.contains(&format!("( umask 077; openssl rand -hex 32 > {} )", key.display())), "{err}");
    assert!(err.contains("--set api_key_file=unset"), "{err}");
    assert!(!d.join("state/dgxer/run/qwen4.json").exists());
    assert!(!w.join("qwen4.serve.toml").exists());
    // Without a key (unset, or empty) the check passes and start goes on to the next one: the serve binary.
    for v in ["api_key_file=unset", "api_key_file="] {
        let o = run(&["--set", v]);
        let (_, err) = text(&o);
        assert!(!o.status.success());
        assert!(!err.contains("API key file"), "{v}: {err}");
        assert!(err.contains("no-bin"), "{v}: {err}");
    }
    // With the file present the check passes too.
    std::fs::create_dir_all(key.parent().unwrap()).unwrap();
    std::fs::write(&key, "k\n").unwrap();
    let (_, err) = text(&run(&[]));
    assert!(!err.contains("API key file"), "{err}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn status_and_stop_act_on_a_run_record() {
    let d = scratch("record");
    let mut child = Command::new("sleep").arg("60").spawn().unwrap();
    let exe = std::fs::read_link(format!("/proc/{}/exe", child.id())).unwrap();
    let rec = serde_json::json!({
        "recipe": "t", "pid": child.id(), "exe": exe.display().to_string(), "host": "127.0.0.1", "port": 1,
        "log": null, "config": "/c.toml", "started": 0
    });
    let dir = d.join("state/dgxer/run");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("t.json"), rec.to_string()).unwrap();

    let o = dgxer(&d, &["status", "--json", "--recipe", "qwen4"]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let s = &v["servers"][0];
    assert_eq!(s["recipe"], "t");
    assert_eq!(s["state"], "running");
    assert_eq!(s["health"], serde_json::Value::Null);
    assert_eq!(v["recipe"]["recipe"], "qwen4");

    let o = dgxer(&d, &["stop", "--recipe", "t", "--timeout", "5"]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "{err}");
    assert!(out.contains(&format!("stopped t (pid {})", child.id())), "{out}");
    let _ = child.wait();
    assert!(!dir.join("t.json").exists());

    // A record whose pid now runs another program is removed without a signal.
    let mut other = Command::new("sleep").arg("60").spawn().unwrap();
    let rec = serde_json::json!({
        "recipe": "u", "pid": other.id(), "exe": "/opt/not/dgx-serve-cuda", "host": "127.0.0.1", "port": 1,
        "log": null, "config": "/c.toml", "started": 0
    });
    std::fs::write(dir.join("u.json"), rec.to_string()).unwrap();
    let o = dgxer(&d, &["stop", "--recipe", "u"]);
    assert!(!o.status.success());
    assert!(text(&o).1.contains("nothing was signalled"));
    assert!(other.try_wait().unwrap().is_none());
    let _ = other.kill();
    let _ = other.wait();
    let _ = std::fs::remove_dir_all(&d);
}
