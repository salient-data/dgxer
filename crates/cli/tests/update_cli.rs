//! `dgxer update` against a fake install, a fake `git` and a fake installer (no network, no build), and the start
//! arguments a run record keeps for `update --restart`.
//!
//! The fake install is install.sh's layout: PREFIX/share/dgxer/versions/v1.4 with qwen4/COMPLETE and src/ (its
//! recipes and its install.sh), `current` -> versions/v1.4, and PREFIX/bin/dgxer, a fake that logs its arguments.
//! The fake git answers `ls-remote --tags` from a file and `show FETCH_HEAD:install.sh` with the fake published
//! installer, which logs its arguments and, for --version v1.5, installs v1.5 the way install.sh would: a new
//! versions/v1.5 with changed recipes, then `current` switched to it.

mod common;

use std::path::{Path, PathBuf};
use std::process::Output;

use common::command;

const TAG_COMMIT: &str = "1111111111111111111111111111111111111111";
const MAIN_COMMIT: &str = "2222222222222222222222222222222222222222";

fn repo() -> PathBuf {
    std::fs::canonicalize(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).unwrap()
}

/// Recipes of the fake releases: the name before v1.11, and the name since.
const RECIPES: [(&str, &str); 3] = [("qwen4", "qwen4-nvfp4"), ("qwen38", "qwen38-fp4local"), ("qwen4-bf16", "qwen4-bf16")];

/// This tree's recipe file `new` as a release before v1.11 had it: the old names in `name` and `extends`.
fn before_v1_11(new: &str) -> String {
    let mut t = std::fs::read_to_string(repo().join(format!("recipes/{new}.toml"))).unwrap();
    for (old, new) in RECIPES {
        for key in ["name", "extends"] {
            t = t.replace(&format!("\n{key} = \"{new}\"\n"), &format!("\n{key} = \"{old}\"\n"));
        }
    }
    t
}

/// Writes an executable file. Another process makes it: a write handle that a parallel test's child inherits would make the file busy.
fn sh(p: &Path, text: &str) {
    let t = p.with_extension("text");
    std::fs::write(&t, text).unwrap();
    let o = command("sh").args(["-c", "cp \"$1\" \"$2\" && chmod 755 \"$2\" && rm \"$1\"", "sh"]).arg(&t).arg(p).status().unwrap();
    assert!(o.success(), "{}", p.display());
}

struct Fake {
    d: PathBuf,
    prefix: PathBuf,
}

impl Fake {
    fn new(name: &str) -> Fake {
        let d = std::env::temp_dir().join(format!("dgxer-update-cli-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let prefix = d.join("p");
        let share = prefix.join("share/dgxer");
        let v14 = share.join("versions/v1.4");
        std::fs::create_dir_all(v14.join("qwen4/bin")).unwrap();
        std::fs::write(v14.join("qwen4/COMPLETE"), "v1.4 x\n").unwrap();
        std::fs::create_dir_all(v14.join("src/recipes")).unwrap();
        for (old, new) in RECIPES {
            std::fs::write(v14.join(format!("src/recipes/{old}.toml")), before_v1_11(new)).unwrap();
        }
        std::os::unix::fs::symlink("versions/v1.4", share.join("current")).unwrap();
        for sub in ["bin", "state", "config", "fakebin", "home"] {
            std::fs::create_dir_all(d.join(sub)).unwrap();
        }
        std::fs::create_dir_all(prefix.join("bin")).unwrap();
        let log = d.join("calls.log");
        // The installed release's own installer: used by --rollback only.
        sh(&v14.join("src/install.sh"), &format!("echo \"installed-installer $*\" >> {}\n", log.display()));
        // PREFIX/bin/dgxer: a fake (the new release's dgxer) that logs; it has no `update --compare`, so update
        // compares the recipes itself.
        sh(&prefix.join("bin/dgxer"), &format!("#!/bin/sh\necho \"bin-dgxer $*\" >> {}\n[ \"$1\" = start ] && exit 0\nexit 2\n", log.display()));
        // The published installer.
        let v15 = share.join("versions/v1.5");
        let installer = format!(
            "#!/bin/sh\n# fake published installer\ndefault_version() {{ echo v1.5; }}\npinned_sha() {{\n\tcase \"$1\" in\n\tv1.5) echo {TAG_COMMIT} ;;\n\tv1.4) echo 3333333333333333333333333333333333333333 ;;\n\t*) return 1 ;;\n\tesac\n}}\n\
             echo \"published-installer $*\" >> {log}\n\
             case \" $* \" in *\" --dry-run \"*) exit 0 ;; esac\n\
             if [ \"$2\" = v1.5 ]; then\n\
               mkdir -p {v15}/qwen4/bin {v15}/src/recipes && echo 'v1.5 y' > {v15}/qwen4/COMPLETE\n\
               cp {v14}/src/recipes/*.toml {v15}/src/recipes/\n\
               sed -i 's/^dense = \"fp8\"$/dense = \"bf16\"/' {v15}/src/recipes/qwen4.toml\n\
               ln -sfn versions/v1.4 {share}/previous && ln -sfn versions/v1.5 {share}/current\n\
             fi\n",
            log = log.display(),
            v15 = v15.display(),
            v14 = v14.display(),
            share = share.display()
        );
        std::fs::write(d.join("published-install.sh"), installer).unwrap();
        std::fs::write(d.join("tags"), format!("{TAG_COMMIT}\trefs/tags/v1.5\n4444444444444444444444444444444444444444\trefs/tags/v1.4\n5555555555555555555555555555555555555555\trefs/tags/v1.6\n")).unwrap();
        sh(
            &d.join("fakebin/git"),
            &format!(
                "#!/bin/sh\necho \"git $*\" >> {log}\n\
                 case \"$1\" in ls-remote) cat {tags}; exit 0 ;; init) mkdir -p \"$4\"; exit 0 ;; esac\n\
                 case \"$3\" in fetch) [ -f {hook} ] && . {hook}; exit 0 ;; rev-parse) [ \"$4\" = FETCH_HEAD ] && echo {MAIN_COMMIT} || echo {TAG_COMMIT}; exit 0 ;; show) cat {inst}; exit 0 ;; esac\n\
                 echo \"fake git: $*\" >&2; exit 1\n",
                log = log.display(),
                tags = d.join("tags").display(),
                hook = d.join("on-fetch").display(),
                inst = d.join("published-install.sh").display()
            ),
        );
        Fake { d, prefix }
    }

    fn dgxer(&self, args: &[&str]) -> Output {
        self.dgxer_env(args, "DGX_API_KEY", None)
    }

    /// [`dgxer`](Self::dgxer) with the variable `name` set to `value`, or without it.
    fn dgxer_env(&self, args: &[&str], name: &str, value: Option<&str>) -> Output {
        let path = format!("{}:{}", self.d.join("fakebin").display(), std::env::var("PATH").unwrap());
        let mut c = command(env!("CARGO_BIN_EXE_dgxer"));
        match value {
            Some(v) => c.env(name, v),
            None => c.env_remove(name),
        };
        c.args(args)
            .current_dir(&self.d)
            .env("PATH", path)
            .env("HOME", self.d.join("home"))
            .env("XDG_STATE_HOME", self.d.join("state"))
            .env("XDG_CONFIG_HOME", self.d.join("config"))
            .env("DGXER_REPO_URL", "https://example.invalid/dgxer.git")
            .output()
            .unwrap()
    }

    fn calls(&self) -> String {
        std::fs::read_to_string(self.d.join("calls.log")).unwrap_or_default()
    }

    fn p(&self) -> String {
        self.prefix.display().to_string()
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.d);
    }
}

fn text(o: &Output) -> (String, String) {
    (String::from_utf8_lossy(&o.stdout).to_string(), String::from_utf8_lossy(&o.stderr).to_string())
}

/// A `sleep` standing in for a running server, with a run record for `recipe`.
fn fake_server(f: &Fake, recipe: &str, args: Option<&[&str]>) -> std::process::Child {
    fake_server_env(f, recipe, args, &[])
}

/// The same, with variables in its environment. Its record is one of a release before v1.12.2: it does not name them.
fn fake_server_env(f: &Fake, recipe: &str, args: Option<&[&str]>, vars: &[(&str, &str)]) -> std::process::Child {
    let child = command("sleep").arg("60").env_remove("DGX_API_KEY").env_remove("DGX_API_KEY_FILE").envs(vars.iter().copied()).spawn().unwrap();
    let exe = std::fs::read_link(format!("/proc/{}/exe", child.id())).unwrap();
    let mut rec = serde_json::json!({
        "recipe": recipe, "pid": child.id(), "exe": exe.display().to_string(), "host": "127.0.0.1", "port": 1,
        "log": null, "config": "/c.toml", "started": 0
    });
    if let Some(a) = args {
        rec["args"] = serde_json::json!(a);
        rec["cwd"] = serde_json::json!(f.d.display().to_string());
    }
    let dir = f.d.join("state/dgxer/run");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(format!("{recipe}.json")), rec.to_string()).unwrap();
    child
}

#[test]
fn update_runs_the_published_installer_and_lists_the_changed_recipes() {
    let f = Fake::new("update");
    // No --version: the target is the published installer's default (v1.5), not the newest tag (v1.6).
    let o = f.dgxer(&["update", "--prefix", &f.p(), "--yes"]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "{out}\n{err}");
    let inst = std::fs::read(f.d.join("published-install.sh")).unwrap();
    assert!(out.contains(&format!("installer: install.sh at https://example.invalid/dgxer.git main, commit {MAIN_COMMIT}, sha256 {}", dgx_cli::sha256::sha256_hex(&inst))), "{out}");
    assert!(out.contains("the installer's commit is v1.5's pin commit"), "{out}");
    let calls = f.calls();
    assert!(calls.contains(&format!("published-installer --version v1.5 --prefix {} --model qwen4 --yes\n", f.p())), "{calls}");
    assert!(calls.contains("git -C ") && calls.contains(" fetch -q --depth 2 https://example.invalid/dgxer.git refs/heads/main"), "{calls}");
    assert!(out.contains("dgxer v1.4 -> v1.5"), "{out}");
    assert!(out.contains("  qwen4-nvfp4: prepare\n"), "{out}");
    assert!(!out.contains("qwen38"), "{out}");
    // The scratch directory the installer was fetched into is gone.
    let left: Vec<_> = std::fs::read_dir(f.prefix.join("share/dgxer")).unwrap().filter_map(|e| e.ok()).filter(|e| e.file_name().to_string_lossy().starts_with(".update-")).collect();
    assert!(left.is_empty());
}

#[test]
fn update_refuses_a_tag_the_installer_does_not_pin() {
    let f = Fake::new("unpinned");
    // v1.6 is tagged, but the published installer pins only v1.4 and v1.5.
    let o = f.dgxer(&["update", "--prefix", &f.p(), "--version", "v1.6"]);
    let (out, err) = text(&o);
    assert!(!o.status.success());
    assert!(err.contains("the published installer does not pin v1.6: it is not a published release yet"), "{err}");
    assert!(!f.calls().contains("published-installer"), "{out}");
    let o = f.dgxer(&["update", "--prefix", &f.p(), "--version", "v1.9"]);
    assert!(text(&o).1.contains("has no tag v1.9"), "{:?}", text(&o));
}

#[test]
fn update_refuses_while_a_server_runs_or_no_builds_is_up() {
    let f = Fake::new("refuse");
    let mut child = fake_server(&f, "t", None);
    let o = f.dgxer(&["update", "--prefix", &f.p(), "--version", "v1.5"]);
    let (_, err) = text(&o);
    assert!(!o.status.success());
    assert!(err.contains("dgxer servers run (t): stop them (dgxer stop --all), or pass --restart"), "{err}");
    let _ = child.kill();
    let _ = child.wait();
    std::fs::create_dir_all(f.d.join("state/dgxer")).unwrap();
    std::fs::write(f.d.join("state/dgxer/NO-BUILDS"), "measuring\n").unwrap();
    let o = f.dgxer(&["update", "--prefix", &f.p(), "--version", "v1.5"]);
    let (_, err) = text(&o);
    assert!(!o.status.success());
    assert!(err.contains("dgxer/NO-BUILDS exists: another job on this machine asked for no builds"), "{err}");
    assert!(!f.calls().contains("installer"), "{}", f.calls());
    // A rollback builds nothing, so the flag does not stop it.
    let o = f.dgxer(&["update", "--prefix", &f.p(), "--rollback"]);
    assert!(o.status.success(), "{:?}", text(&o));
}

#[test]
fn rollback_uses_the_installed_installer_and_no_network() {
    let f = Fake::new("rollback");
    let o = f.dgxer(&["update", "--prefix", &f.p(), "--rollback", "--yes"]);
    assert!(o.status.success(), "{:?}", text(&o));
    let calls = f.calls();
    assert_eq!(calls, format!("installed-installer --rollback --prefix {} --yes\n", f.p()));
}

#[test]
fn check_reads_the_tags_once_and_changes_nothing() {
    let f = Fake::new("check");
    let o = f.dgxer(&["update", "--prefix", &f.p(), "--check"]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "{err}");
    assert!(out.contains(&format!("installed: v1.4 ({})", f.p())), "{out}");
    assert!(out.contains("newest tag: v1.6\nto update: dgxer update (it installs the newest published release"), "{out}");
    assert_eq!(f.calls(), "git ls-remote --tags https://example.invalid/dgxer.git\n");
}

#[test]
fn restart_stops_the_servers_and_starts_them_again_with_their_arguments() {
    let f = Fake::new("restart");
    let mut a = fake_server(&f, "a", Some(&["start", "--recipe", "qwen4", "--set", "port=8101"]));
    let mut b = fake_server(&f, "b", Some(&["start", "--recipe", "b"]));
    let o = f.dgxer(&["update", "--prefix", &f.p(), "--version", "v1.5", "--restart"]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "{out}\n{err}");
    assert!(out.contains("stopped a for the update") && out.contains("stopped b for the update"), "{out}");
    let _ = a.wait();
    let _ = b.wait();
    let calls = f.calls();
    let inst = calls.find("published-installer").unwrap();
    let start = calls.find("bin-dgxer start --recipe qwen4 --set port=8101 --detach\n").expect(&calls);
    assert!(inst < start && calls.contains("bin-dgxer start --recipe b --detach\n"), "{calls}");
}

/// One server whose arguments are not recorded: neither it nor the others stop, and nothing is installed.
#[test]
fn restart_stops_nothing_when_a_server_could_not_be_started_again() {
    for how in [&["--version", "v1.5"][..], &["--rollback"]] {
        let f = Fake::new(if how.len() == 1 { "noargs-back" } else { "noargs" });
        let mut a = fake_server(&f, "a", Some(&["start", "--recipe", "qwen4"]));
        let mut b = fake_server(&f, "b", None);
        let prefix = f.p();
        let o = f.dgxer(&[&["update", "--prefix", &prefix, "--restart"], how].concat());
        let (out, err) = text(&o);
        let run = (a.try_wait().unwrap().is_none(), b.try_wait().unwrap().is_none());
        for c in [&mut a, &mut b] {
            let _ = c.kill();
            let _ = c.wait();
        }
        assert!(!o.status.success() && run == (true, true), "{how:?}: {run:?} {out}\n{err}");
        assert!(err.contains("--restart cannot start the b server again: it was started before v1.5") && err.contains("dgxer stop --recipe b"), "{err}");
        assert!(!f.calls().contains("installer") && !out.contains("stopped"), "{out}\n{}", f.calls());
    }
}

/// A server whose key came from the environment comes back with it or not at all: without the variable, nothing stops.
#[test]
fn restart_needs_the_variable_that_gave_the_server_its_key() {
    let f = Fake::new("envkey");
    let mut a = fake_server(&f, "a", Some(&["start", "--recipe", "qwen4"]));
    let path = f.d.join("state/dgxer/run/a.json");
    let mut rec: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    rec["key_from"] = "DGX_API_KEY".into();
    std::fs::write(&path, rec.to_string()).unwrap();
    let args = ["update", "--prefix", &f.p(), "--version", "v1.5", "--restart"];
    for value in [None, Some(" ")] {
        let o = f.dgxer_env(&args, "DGX_API_KEY", value);
        let (out, err) = text(&o);
        assert!(!o.status.success(), "{out}");
        assert!(err.contains("the a server got its API key from the environment variable DGX_API_KEY, which this shell does not have"), "{err}");
        assert!(a.try_wait().unwrap().is_none() && path.exists(), "the server still runs");
        assert!(!f.calls().contains("installer"), "{}", f.calls());
    }
    let o = f.dgxer_env(&args, "DGX_API_KEY", Some("zebra-4711"));
    let (out, err) = text(&o);
    let _ = a.wait();
    assert!(o.status.success(), "{out}\n{err}");
    assert!(f.calls().contains("bin-dgxer start --recipe qwen4 --detach\n"), "{}", f.calls());
    assert!(!out.contains("zebra") && !err.contains("zebra"), "{out}{err}");
}

/// A record from before v1.12.2 does not name the variable: the running server's environment does.
#[test]
fn restart_asks_the_server_itself_when_its_record_does_not_name_the_variable() {
    let f = Fake::new("oldkey");
    let args = ["update", "--prefix", &f.p(), "--version", "v1.5", "--restart"];
    let mut a = fake_server_env(&f, "a", Some(&["start", "--recipe", "qwen4"]), &[("DGX_API_KEY", "zebra-4711")]);
    let o = f.dgxer(&args);
    let (out, err) = text(&o);
    assert!(!o.status.success(), "{out}");
    assert!(err.contains("the a server got its API key from the environment variable DGX_API_KEY, which this shell does not have"), "{err}");
    assert!(a.try_wait().unwrap().is_none(), "the server still runs");
    assert!(!out.contains("zebra") && !err.contains("zebra"), "{out}{err}");
    // A record that says that no variable gave the key counts, whatever else the server's environment has.
    let path = f.d.join("state/dgxer/run/a.json");
    let mut rec: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    rec["key_from"] = "".into();
    std::fs::write(&path, rec.to_string()).unwrap();
    let o = f.dgxer(&args);
    let _ = a.wait();
    assert!(o.status.success(), "{:?}", text(&o));
}

/// Arguments of an older record that name no setting are neither printed nor used.
#[test]
fn restart_does_not_repeat_a_name_that_is_none() {
    let f = Fake::new("oldname");
    let mut a = fake_server(&f, "a", Some(&["start", "--recipe", "qwen4", "--set", "# x\napi_key=\"zebra-4711\""]));
    let o = f.dgxer(&["update", "--prefix", &f.p(), "--version", "v1.5", "--restart"]);
    let (out, err) = text(&o);
    let runs = a.try_wait().unwrap().is_none();
    let _ = a.kill();
    let _ = a.wait();
    assert!(!o.status.success() && runs, "{out}\n{err}");
    assert!(err.contains("--restart cannot start the a server again: its start arguments set a secret") && !f.calls().contains("bin-dgxer start"), "{err}\n{}", f.calls());
    assert!(!out.contains("zebra") && !err.contains("zebra"), "{out}{err}");
}

/// A free TCP port on 127.0.0.1 (bound, then released).
fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

#[test]
fn a_run_record_keeps_argv_only_never_the_api_key() {
    let f = Fake::new("key");
    let w = f.d.join("w");
    std::fs::create_dir_all(&w).unwrap();
    std::fs::write(
        w.join("weights.env"),
        format!("MODEL_HOST={0}/hub\nMODEL_REV=8e5a3e908c39c939720386f56dccabdcc4da79d1\nPACKED={0}/w/p.dgxw\n", f.d.display()),
    )
    .unwrap();
    std::fs::write(w.join("p.dgxw"), "").unwrap();
    let key = f.d.join("key");
    std::fs::write(&key, "KEY-CONTENT-7f3a\n").unwrap();
    let port = free_port();
    // A serve binary that answers --settings-json with its model and --print-config with an address, and otherwise
    // sleeps (it never answers /health).
    let bin = f.d.join("serve");
    sh(&bin, &format!("#!/bin/sh\n[ \"$1\" = --settings-json ] && {{ echo '{{\"version\": 1, \"family\": \"qwen4\", \"settings\": []}}'; exit 0; }}\nfor a in \"$@\"; do [ \"$a\" = --print-config ] && {{ echo 'host = 127.0.0.1 # default'; echo 'port = {port} # file'; echo '# api_key_file = (unset) # default'; echo '# api_key = <set> # env DGX_API_KEY'; exit 0; }}; done\nexec sleep 30\n"));
    // In the foreground: dgxer writes the record under its own pid, then becomes the "server" (exec), so the record
    // stays while it runs. (A --detach start would drop it: the script's pid runs sleep, not the recorded binary.)
    let argv = ["start", "--set", &format!("prepare.out={}", w.display()), "--serve-bin", &bin.display().to_string(), "--set", &format!("api_key_file={}", key.display())]
        .map(|s| s.to_string());
    let mut child = command(env!("CARGO_BIN_EXE_dgxer"))
        .args(&argv)
        .current_dir(&f.d)
        .env("HOME", f.d.join("home"))
        .env("XDG_STATE_HOME", f.d.join("state"))
        .env("XDG_CONFIG_HOME", f.d.join("config"))
        .env("DGX_API_KEY", "ENV-KEY-91c2")
        .env_remove("CARGO_TARGET_DIR")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let rec_path = f.d.join("state/dgxer/run/qwen4.json");
    let t0 = std::time::Instant::now();
    let rec = loop {
        if let Ok(r) = std::fs::read_to_string(&rec_path) {
            break r;
        }
        if t0.elapsed() > std::time::Duration::from_secs(20) || child.try_wait().unwrap().is_some() {
            let _ = child.kill();
            panic!("no run record within 20 s, or dgxer exited: {:?}", child.wait());
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    let _ = child.kill();
    let _ = child.wait();
    let v: serde_json::Value = serde_json::from_str(&rec).unwrap();
    assert_eq!(v["args"], serde_json::json!(argv));
    assert_eq!(v["cwd"], serde_json::json!(f.d.display().to_string()));
    assert_eq!(v["key_from"], "DGX_API_KEY", "the variable's name, for a restart");
    assert!(!rec.contains("KEY-CONTENT-7f3a") && !rec.contains("ENV-KEY-91c2"), "{rec}");
}

#[test]
fn a_server_that_does_not_stop_stops_the_update_and_the_others_start_again() {
    let f = Fake::new("stopfail");
    let mut a = fake_server(&f, "a", Some(&["start", "--recipe", "qwen4"]));
    // b ignores SIGTERM.
    let mut b = command("sh").args(["-c", "trap '' TERM; while :; do sleep 1; done"]).spawn().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(200));
    let exe = std::fs::read_link(format!("/proc/{}/exe", b.id())).unwrap();
    let rec = serde_json::json!({"recipe": "b", "pid": b.id(), "exe": exe.display().to_string(), "host": "127.0.0.1", "port": 1, "log": null, "config": "/c.toml", "started": 0, "args": ["start", "--recipe", "b"]});
    std::fs::write(f.d.join("state/dgxer/run/b.json"), rec.to_string()).unwrap();
    let o = f.dgxer(&["update", "--prefix", &f.p(), "--version", "v1.5", "--restart", "--timeout", "1"]);
    let (out, err) = text(&o);
    let _ = b.kill();
    let _ = b.wait();
    let _ = a.wait();
    assert!(!o.status.success(), "{out}");
    assert!(out.contains("stopped a for the update"), "{out}");
    assert!(err.contains("b did not stop; the update did not run"), "{err}");
    let calls = f.calls();
    assert!(!calls.contains("published-installer"), "{calls}");
    assert!(calls.contains("bin-dgxer start --recipe qwen4 --detach\n"), "{calls}");
}

/// A server that ends by itself after the update has looked at it: the update did not stop it, so it does not start it.
#[test]
fn restart_starts_only_what_the_update_stopped() {
    let f = Fake::new("ended");
    let mut a = fake_server(&f, "a", Some(&["start", "--recipe", "qwen4"]));
    let mut b = fake_server(&f, "b", Some(&["start", "--recipe", "qwen38"]));
    std::fs::write(f.d.join("on-fetch"), format!("kill -9 {}\n", b.id())).unwrap();
    let o = f.dgxer(&["update", "--prefix", &f.p(), "--version", "v1.5", "--restart"]);
    let (out, err) = text(&o);
    let _ = (a.kill(), a.wait(), b.kill(), b.wait());
    assert!(o.status.success(), "{out}\n{err}");
    assert!(out.contains("stopped a for the update") && out.contains("b no longer ran: it does not start again"), "{out}");
    let calls = f.calls();
    assert!(calls.contains("bin-dgxer start --recipe qwen4 --detach\n") && !calls.contains("start --recipe qwen38"), "{calls}");
}

/// A server that v1.5 started and recorded, and that takes 1.5 s to exit: its main thread ends at SIGTERM, which makes
/// /proc/PID/exe unreadable, and its last thread logs "server-gone" as it ends.
#[test]
fn restart_waits_until_a_v1_5_server_that_is_slow_to_exit_has_gone() {
    let f = Fake::new("slowexit");
    let script = format!(
        "import ctypes, os, platform, signal, threading, time\n\
         go = threading.Event()\n\
         def rest():\n    go.wait(); time.sleep(1.5); open('{}', 'a').write('server-gone\\n'); os._exit(0)\n\
         threading.Thread(target=rest).start()\n\
         def term(*a):\n    go.set(); ctypes.CDLL(None).syscall({{'aarch64': 93, 'x86_64': 60}}[platform.machine()], 0)\n\
         signal.signal(signal.SIGTERM, term)\n\
         print('ready', flush=True)\n\
         while True: time.sleep(0.02)\n",
        f.d.join("calls.log").display()
    );
    let py = std::fs::canonicalize("/usr/bin/python3").unwrap();
    let mut s = command(&py).args(["-I", "-c", &script]).stdout(std::process::Stdio::piped()).spawn().unwrap();
    let mut line = String::new();
    std::io::BufRead::read_line(&mut std::io::BufReader::new(s.stdout.take().unwrap()), &mut line).unwrap();
    assert_eq!(line, "ready\n");
    // The fields and the layout that v1.5's `dgxer start --detach` writes.
    let rec = format!(
        "{{\n  \"recipe\": \"a\",\n  \"pid\": {},\n  \"exe\": \"{}\",\n  \"host\": \"127.0.0.1\",\n  \"port\": 1,\n  \"log\": \"/l\",\n  \"config\": \"/c.toml\",\n  \"started\": 1766374286,\n  \"args\": [\n    \"start\",\n    \"--recipe\",\n    \"qwen4\"\n  ],\n  \"cwd\": \"{}\"\n}}\n",
        s.id(),
        py.display(),
        f.d.display()
    );
    let path = f.d.join("state/dgxer/run/a.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, rec).unwrap();
    let (out, _) = text(&f.dgxer(&["status", "--json"]));
    assert!(out.contains("\"state\": \"running\""), "{out}");
    let o = f.dgxer(&["update", "--prefix", &f.p(), "--version", "v1.5", "--restart"]);
    let (out, err) = text(&o);
    if !o.status.success() {
        let _ = s.kill();
    }
    let _ = s.wait();
    assert!(o.status.success(), "{out}\n{err}");
    assert!(!path.exists());
    let calls = f.calls();
    let at = |what: &str| calls.find(what).unwrap_or_else(|| panic!("no {what} in {calls}"));
    assert!(at("server-gone") < at("published-installer"), "the installer ran while the server still exited: {calls}");
    assert!(at("published-installer") < at("bin-dgxer start --recipe qwen4 --detach\n"), "{calls}");
}

#[test]
fn container_servers_refuse_restart_and_an_unanswered_one_refuses_update() {
    let f = Fake::new("ctr");
    // A fake docker: a running container for the record's id, or (with fake-docker-down) a daemon that does not answer.
    let down = f.d.join("docker-down");
    sh(
        &f.d.join("fakebin/docker"),
        &format!(
            "#!/bin/sh\n[ -e {down} ] && {{ echo 'Cannot connect to the Docker daemon' >&2; exit 1; }}\n[ \"$1\" = inspect ] && {{ echo 'true sha256:img c 4242'; exit 0; }}\nexit 1\n",
            down = down.display()
        ),
    );
    let rec = serde_json::json!({"recipe": "c", "pid": 0, "exe": "dgxer:v1.4", "host": "127.0.0.1", "port": 1, "log": null, "config": "/c.toml", "started": 0, "container": "cid", "image_id": "sha256:img", "args": ["start", "--recipe", "c"]});
    std::fs::create_dir_all(f.d.join("state/dgxer/run")).unwrap();
    std::fs::write(f.d.join("state/dgxer/run/c.json"), rec.to_string()).unwrap();
    let o = f.dgxer(&["update", "--prefix", &f.p(), "--version", "v1.5", "--restart"]);
    let (_, err) = text(&o);
    assert!(!o.status.success());
    assert!(err.contains("--restart cannot restart container servers (c)"), "{err}");
    std::fs::write(&down, "").unwrap();
    let o = f.dgxer(&["update", "--prefix", &f.p(), "--version", "v1.5"]);
    let (_, err) = text(&o);
    assert!(!o.status.success());
    assert!(err.contains("cannot tell whether the c container runs"), "{err}");
    assert!(!f.calls().contains("installer"), "{}", f.calls());
}

/// A renamed recipe is one recipe in both trees, in either direction: neither new nor gone.
#[test]
fn the_new_release_compares_the_recipes_of_two_trees() {
    let f = Fake::new("compare");
    let old = f.prefix.join("share/dgxer/versions/v1.4/src");
    let new = f.d.join("new-src");
    std::fs::create_dir_all(new.join("recipes")).unwrap();
    for r in ["qwen4-nvfp4", "qwen38-fp4local"] {
        std::fs::copy(repo().join(format!("recipes/{r}.toml")), new.join(format!("recipes/{r}.toml"))).unwrap();
    }
    let q38 = std::fs::read_to_string(new.join("recipes/qwen38-fp4local.toml")).unwrap();
    let changed = q38.replace("kernels_gencode = \"sm_121a\"", "kernels_gencode = \"sm_121\"");
    assert_ne!(q38, changed, "qwen38-fp4local.toml has no kernels_gencode line to change");
    std::fs::write(new.join("recipes/qwen38-fp4local.toml"), changed).unwrap();
    let compare = |a: &Path, b: &Path| {
        let o = f.dgxer(&["update", "--compare", &a.display().to_string(), &b.display().to_string()]);
        let (out, err) = text(&o);
        assert!(o.status.success(), "{err}");
        out
    };
    assert_eq!(compare(&old, &new), "qwen38-fp4local: build\nqwen4-bf16: gone in this release\n");
    assert_eq!(compare(&new, &old), "qwen38-fp4local: build\nqwen4-bf16: new in this release\n");
}

/// Before a change to a release that does not know the new names, update names the user's files that extend one. It stops
/// nothing: the installer runs as ever.
#[test]
fn update_names_the_files_that_an_older_release_cannot_read() {
    let f = Fake::new("oldnames");
    let own = f.d.join("config/dgxer/recipes");
    std::fs::create_dir_all(&own).unwrap();
    let file = |name: &str, base: &str| std::fs::write(own.join(format!("{name}.toml")), format!("[recipe]\nname = \"{name}\"\nextends = \"{base}\"\n")).unwrap();
    file("with-the-old", "qwen4");
    let run = || {
        let o = f.dgxer(&["update", "--prefix", &f.p(), "--version", "v1.5", "--dry-run"]);
        assert!(o.status.success(), "{:?}", text(&o));
        assert!(f.calls().contains("published-installer --version v1.5"), "{}", f.calls());
        text(&o).0.lines().filter(|l| l.starts_with("note: ")).map(String::from).collect::<Vec<_>>()
    };
    assert!(run().is_empty());
    file("with-the-new", "qwen4-nvfp4");
    let notes = run();
    assert_eq!(notes.len(), 1, "{notes:?}");
    assert!(notes[0].contains("with-the-new.toml extends qwen4-nvfp4, which v1.5 does not know: write extends = \"qwen4\" there"), "{notes:?}");
}
