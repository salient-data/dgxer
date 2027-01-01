//! A container install's dgxer: it runs from PREFIX/share/dgxer/versions/v1.10-container, whose KIND and IMAGE files make
//! the container backend and that image the default, for every command. No Docker, GPU, network or real install: `docker`
//! and `curl` are fakes on PATH that log their arguments, and the prefix is a scratch directory that holds a copy of the
//! dgxer binary.

mod common;

use std::path::{Path, PathBuf};
use std::process::Output;

use common::command;

const D10: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const D11: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

/// A stand-in's answers to `nvidia-smi`: a GB10, and no program on it.
const GPU: &str = r#"case "$1" in
  --query-gpu=name,compute_cap,driver_version,memory.total) echo 'NVIDIA GB10, 12.1, 580.178.04, [N/A]' ;;
  --query-gpu=*) echo 'NVIDIA GB10, 12.1, 580.178.04, [N/A], [N/A], [N/A]' ;;
  '') echo 'CUDA Version: 13.0 ' ;;
esac"#;

fn image(d: &str) -> String {
    format!("ghcr.io/salient-data/dgxer@sha256:{d}")
}

fn repo() -> PathBuf {
    std::fs::canonicalize(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).unwrap()
}

fn sh(p: &Path, body: &str) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    program(p, &format!("#!/bin/bash\n{body}\n"));
}

/// Writes an executable file. Another process makes it: a write handle that a parallel test's child inherits would make the file busy.
fn program(p: &Path, text: &str) {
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
        let d = std::env::temp_dir().join(format!("dgxer-container-install-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let prefix = d.join("prefix");
        let share = prefix.join("share/dgxer");
        for s in ["state", "config", "bin", "fake"] {
            std::fs::create_dir_all(d.join(s)).unwrap();
        }
        let f = Fake { d: d.clone(), prefix };
        f.install("v1.10-container", &image(D10));
        std::os::unix::fs::symlink("versions/v1.10-container", share.join("current")).unwrap();
        std::fs::create_dir_all(f.prefix.join("bin")).unwrap();
        std::os::unix::fs::symlink(share.join("current/qwen4/bin/dgxer"), f.prefix.join("bin/dgxer")).unwrap();
        let (log, fake) = (d.join("log").display().to_string(), d.join("fake").display().to_string());
        // Images on the host: the lines of fake/images. `inspect` of a container answers fake/state.
        let fp = build_fp(&d);
        sh(
            &d.join("bin/docker"),
            &format!(
                r#"echo "docker $*" >> {log}
F={fake}
last="${{@: -1}}"
[[ -e $F/down ]] && {{ echo "permission denied while trying to connect to the Docker daemon socket" >&2; exit 1; }}
case "$1 $2" in
  "info --format") case "$3" in *Runtimes*) echo '{{"nvidia":{{}},"runc":{{}}}}' ;; *) echo 29.1.3 ;; esac; exit 0 ;;
  "image inspect") grep -qxF "$last" $F/images || {{ echo "Error: No such image: $last" >&2; exit 1; }}
    echo 'sha256:aa {{"dgxer.recipe.qwen4.build_fp":"{fp}","dgxer.model.families":"qwen4,qwen38"}}'; exit 0 ;;
  "inspect -f")
    [[ $3 != *OOMKilled* || ! -s $F/ended ]] || {{ cat $F/ended; exit 0; }}
    # fake/silent: that many calls about a container that was started get no answer.
    n=$(cat $F/silent 2>/dev/null || echo 0)
    [[ ! -s $F/state || $n == 0 ]] || {{ echo $((n - 1)) > $F/silent; echo "Error response from daemon: timeout" >&2; exit 1; }}
    [[ -s $F/state ]] || {{ echo "Error: No such object: $last" >&2; exit 1; }}
    # By its name, the question is only whether it runs and whose it is.
    read -r runs _ label _ < $F/state; [[ $3 == *State.Pid* ]] && cat $F/state || echo "$runs $label"; exit 0 ;;
esac
case "$1" in
  logs) echo "a line of the server's output"; echo "Error: CUDA out of memory" >&2; exit 0 ;;
  stop) sed -i 's/^true /false /' $F/state; exit 0 ;;
  # fake/waits: what each docker wait does. "cut": it ends and the container runs on. "asked N": code N, and dgxer stop
  # has removed the record. "N": the container ends with code N.
  wait) l=$(head -1 $F/waits); sed -i 1d $F/waits; [[ $l != cut ]] || {{ echo "unexpected EOF" >&2; exit 1; }}
    [[ $l != asked* ]] || rm $F/../state/dgxer/run/qwen4.json; sed -i 's/^true /false /' $F/state; echo "${{l#asked }}"; exit 0 ;;
  rm) rm -f $F/state; exit 0 ;;
  run) [[ $2 != -d ]] || {{ [[ -s $F/ended ]] || echo "true sha256:aa qwen4 1" > $F/state; printf 'c%.0s' {{1..64}}; exit 0; }}
    case "$last" in --settings-json) cat $F/settings.json; exit 0 ;; --check-memory) cat $F/memory; exit 0 ;; --print-config) echo 'port = 8000 # default'
      # fake/memory: what the server says of its memory, when it is asked.
      [[ "$*" != *--check-memory* || ! -s $F/memory ]] || cat $F/memory; exit 0 ;; esac ;;
esac
echo "fake docker: unexpected: $*" >&2; exit 9"#
            ),
        );
        std::fs::write(d.join("fake/images"), format!("{}\n", image(D10))).unwrap();
        sh(&d.join("bin/curl"), &format!("echo \"curl $*\" >> {log}\n[[ -s {fake}/install.sh ]] || {{ echo 'curl: (22) 404' >&2; exit 22; }}\ncat {fake}/install.sh"));
        // The GPU's answers are the tests' own, so the programs that run on this machine's GPU change nothing.
        sh(&d.join("bin/nvidia-smi"), &format!("echo \"nvidia-smi $*\" >> {log}\n{GPU}"));
        // A container install asks for no git on the host: any call fails the test.
        sh(&d.join("bin/git"), &format!("echo \"git $*\" >> {log}; exit 9"));
        f
    }

    /// One container install, as install.sh lays it out, with this test's dgxer as its command.
    fn install(&self, dir: &str, image: &str) {
        let v = self.prefix.join("share/dgxer/versions").join(dir);
        for s in ["qwen4/bin", "src/tools", "src/docker"] {
            std::fs::create_dir_all(v.join(s)).unwrap();
        }
        std::fs::write(v.join("KIND"), "container\n").unwrap();
        std::fs::write(v.join("IMAGE"), format!("{image}\n")).unwrap();
        std::fs::write(v.join("qwen4/COMPLETE"), format!("{} c\n", dir.trim_end_matches("-container"))).unwrap();
        std::fs::write(v.join("src/HOST_FILES"), "").unwrap();
        sh(&v.join("src/tools/prepare-weights.sh"), &format!("echo \"prepare-weights $PWD $*\" >> {}", self.d.join("log").display()));
        sh(&v.join("src/install.sh"), &format!("echo \"installed-installer $*\" >> {}", self.d.join("log").display()));
        assert!(command("cp").arg("-r").arg(repo().join("recipes")).arg(v.join("src/recipes")).status().unwrap().success());
        if dir == "v1.10-container" {
            old_names(&v.join("src/recipes"));
        }
        // Copied by another process: a write handle that a parallel test's child inherits would make the file busy.
        assert!(command("cp").arg(env!("CARGO_BIN_EXE_dgxer")).arg(v.join("qwen4/bin/dgxer")).status().unwrap().success());
    }

    fn dgxer(&self, args: &[&str]) -> (bool, String, String) {
        let o = self.cmd(&self.prefix.join("bin/dgxer"), args);
        (o.status.success(), String::from_utf8_lossy(&o.stdout).into(), String::from_utf8_lossy(&o.stderr).into())
    }

    fn cmd(&self, bin: &Path, args: &[&str]) -> Output {
        command(bin)
            .args(args)
            .current_dir(&self.d)
            .env("PATH", format!("{}:/usr/bin:/bin", self.d.join("bin").display()))
            .env("HOME", &self.d)
            .env("XDG_STATE_HOME", self.d.join("state"))
            .env("XDG_CONFIG_HOME", self.d.join("config"))
            .env_remove("CARGO_TARGET_DIR")
            .env_remove("DGXER_INSTALLER_URL")
            .env_remove("DGXER_SERVE_BIN_QWEN4")
            .output()
            .unwrap()
    }

    /// Prepared weights and their checkpoint, as files without content. Returns the setting that names them.
    fn weights(&self) -> String {
        let (w, rev) = (self.d.join("w"), "00b1f612ea8c24739c2fc38d010d92ce54349e22");
        std::fs::create_dir_all(&w).unwrap();
        let env = format!("MODEL_HOST={0}/hub\nMODEL_REV={rev}\nPACKED={0}/w/p.dgxw\nTOKENIZER={0}/w/tokenizer.json\nCHAT_TEMPLATE={0}/w/t.jinja\n", self.d.display());
        std::fs::write(w.join("weights.env"), env).unwrap();
        for n in ["p.dgxw", "tokenizer.json", "t.jinja"] {
            std::fs::write(w.join(n), "").unwrap();
        }
        let snapshot = self.d.join("hub/snapshots").join(rev);
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(snapshot.join("config.json"), "{}").unwrap();
        format!("prepare.out={}", w.display())
    }

    fn log(&self) -> String {
        std::fs::read_to_string(self.d.join("log")).unwrap_or_default()
    }

    /// The published installer: it pins v1.10 and v1.11 and logs its arguments; a run for v1.11 switches `current` to an
    /// install of it that the test has put there.
    fn publish(&self) {
        let share = self.prefix.join("share/dgxer").display().to_string();
        let text = format!(
            "#!/bin/sh\ndefault_version() {{ echo v1.11; }}\npinned_sha() {{\n\tcase \"$1\" in\n\tv1.11) echo {c} ;;\n\tv1.10) echo {c} ;;\n\tv1.9) echo {c} ;;\n\t*) return 1 ;;\n\tesac\n}}\n\
             pinned_digest() {{\n\tcase \"$1\" in\n\tv1.11) echo sha256:{D11} ;;\n\tv1.10) echo sha256:{D10} ;;\n\t*) return 1 ;;\n\tesac\n}}\n\
             main() {{ echo \"published-installer $*\" >> {log}; ln -sfn versions/v1.10-container {share}/previous; ln -sfn versions/v1.11-container {share}/current; }}\nmain \"$@\"\n",
            c = "1".repeat(40),
            log = self.d.join("log").display(),
        );
        std::fs::write(self.d.join("fake/install.sh"), text).unwrap();
        self.install("v1.11-container", &image(D11));
    }

    /// A recorded, running container server of recipe qwen4, started with `args`.
    fn server(&self, args: &[&str]) {
        std::fs::write(self.d.join("fake/state"), "true sha256:aa qwen4 1\n").unwrap();
        let rec = serde_json::json!({"recipe": "qwen4", "pid": 0, "exe": image(D10), "host": "127.0.0.1", "port": 1, "log": null, "config": "/c.toml",
            "started": 1, "container": "c".repeat(64), "image_id": "sha256:aa", "args": args, "cwd": self.d.display().to_string()});
        let dir = self.d.join("state/dgxer/run");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("qwen4.json"), rec.to_string()).unwrap();
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.d);
    }
}

/// Gives this tree's recipes in `dir` the file names and the names in them that a release before v1.11 has.
fn old_names(dir: &Path) {
    for (name, text) in dgx_cli::store::BUILTIN {
        let mut t = text.to_string();
        for (old, new) in dgx_cli::store::RENAMED {
            for key in ["name", "extends"] {
                t = t.replace(&format!("\n{key} = \"{new}\"\n"), &format!("\n{key} = \"{old}\"\n"));
            }
        }
        std::fs::remove_file(dir.join(format!("{name}.toml"))).unwrap();
        std::fs::write(dir.join(format!("{}.toml", dgx_cli::store::builtin_key(name))), t).unwrap();
    }
}

/// The recipe's build fingerprint, which the image's label must carry, from `dgxer recipe lock`.
fn build_fp(d: &Path) -> String {
    let out = d.join("lock.toml");
    let o = command(env!("CARGO_BIN_EXE_dgxer")).args(["recipe", "lock", "qwen4", "--out"]).arg(&out).env("XDG_CONFIG_HOME", d.join("config")).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let t: toml::Table = std::fs::read_to_string(&out).unwrap().parse().unwrap();
    t["fingerprints"]["build"].as_str().unwrap().to_string()
}

#[test]
fn the_container_and_the_installs_image_are_the_default() {
    let f = Fake::new("default");
    let img = image(D10);
    let (ok, out, err) = f.dgxer(&["start", "--dry-run"]);
    assert!(ok, "{err}");
    assert!(out.contains("docker run -d --gpus all --name dgxer-qwen4 ") && out.contains(&format!(" {img} --config ")), "{out}");
    let (ok, out, _) = f.dgxer(&["prepare", "--dry-run", "--redo", "pack"]);
    assert!(ok && out.contains(&format!("--image {img} ")) && out.trim_end().ends_with(" --redo pack"), "{out}");
    // Another image or the native backend only when somebody asks for it.
    let (_, out, _) = f.dgxer(&["start", "--dry-run", "--image", "dgxer:mine"]);
    assert!(out.contains(" dgxer:mine --config ") && !out.contains(&img), "{out}");
    let (_, out, _) = f.dgxer(&["start", "--dry-run", "--backend", "native"]);
    assert!(!out.contains("docker"), "{out}");
    // The same binary outside an install keeps the native default.
    let o = f.cmd(Path::new(env!("CARGO_BIN_EXE_dgxer")), &["start", "--dry-run"]);
    assert!(!String::from_utf8_lossy(&o.stdout).contains("docker"), "{o:?}");
}

#[test]
fn prepare_runs_the_script_that_came_out_of_the_image() {
    let f = Fake::new("prepare");
    // Also from inside another source tree: its script may belong to another release.
    let o = command(f.prefix.join("bin/dgxer"))
        .args(["prepare", "--redo", "pack"])
        .current_dir(repo())
        .env("PATH", format!("{}:/usr/bin:/bin", f.d.join("bin").display()))
        .env("HOME", &f.d)
        .env("XDG_STATE_HOME", f.d.join("state"))
        .env("XDG_CONFIG_HOME", f.d.join("config"))
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let src = f.prefix.join("share/dgxer/versions/v1.10-container/src");
    let log = f.log();
    assert!(log.contains(&format!("prepare-weights {} ", src.display())) && log.contains(&format!("--image {} ", image(D10))) && log.contains("--redo pack"), "{log}");
}

#[test]
fn what_needs_a_source_install_says_so() {
    let f = Fake::new("refuse");
    let (ok, _, err) = f.dgxer(&["build"]);
    assert!(!ok && err.contains("there is nothing to build") && err.contains("install.sh --from-source"), "{err}");
    let (ok, _, err) = f.dgxer(&["start", "--serve-bin", "/x"]);
    assert!(!ok && err.contains("--serve-bin and --weights-bin apply to --backend native only"), "{err}");
    let (ok, _, err) = f.dgxer(&["prepare", "--weights-bin", "/x"]);
    assert!(!ok && err.contains("--serve-bin and --weights-bin apply to --backend native only"), "{err}");
    // An image that is gone: how to get it back, by its digest.
    std::fs::write(f.d.join("fake/images"), "").unwrap();
    let (ok, _, err) = f.dgxer(&["start"]);
    assert!(!ok && err.contains(&format!("docker pull {}", image(D10))), "{err}");
    // No answer from docker is not a missing image.
    std::fs::write(f.d.join("fake/down"), "").unwrap();
    let (ok, _, err) = f.dgxer(&["start"]);
    assert!(!ok && err.contains("docker does not answer") && !err.contains("docker pull"), "{err}");
}

#[test]
fn doctor_and_status_look_at_the_image() {
    let f = Fake::new("doctor");
    let (_, out, _) = f.dgxer(&["doctor"]);
    let line = |n: &str| out.lines().find(|l| l.contains(n)).unwrap_or_else(|| panic!("no {n} line: {out}")).to_string();
    assert!(line(" image").contains(&image(D10)) && line(" docker").contains("29.1.3") && line(" toolkit").contains("knows the NVIDIA runtime"), "{out}");
    for absent in ["serve binary", "packer", "cargo", "nvcc", "python3", "numpy", "source tree"] {
        assert!(!out.contains(absent), "{absent}: {out}");
    }
    // The doctor asked the test's stand-in which programs run on the GPU, not this machine's driver.
    assert!(f.log().contains("nvidia-smi --query-compute-apps="), "{}", f.log());
    let (_, out, _) = f.dgxer(&["status", "--recipe", "qwen4"]);
    assert!(out.contains(&format!("image {}", image(D10))) && !out.contains("dgxer build"), "{out}");
    std::fs::write(f.d.join("fake/down"), "").unwrap();
    let (ok, out, _) = f.dgxer(&["doctor"]);
    assert!(!ok && out.contains("usermod -aG docker"), "{out}");
}

#[test]
fn validate_asks_the_images_server() {
    let f = Fake::new("validate");
    // A settings table that knows each [serve] key of the recipe, with its type.
    let (_, out, _) = f.dgxer(&["recipe", "show", "qwen4", "--resolved", "--json"]);
    let r: serde_json::Value = serde_json::from_str(&out).unwrap();
    let settings: Vec<serde_json::Value> = (r["serve"].as_object().unwrap().iter())
        .map(|(k, v)| {
            let kind = match v {
                serde_json::Value::Bool(_) => serde_json::json!({"type": "bool"}),
                serde_json::Value::Number(n) if n.is_i64() => serde_json::json!({"type": "int", "min": 0, "max": 1i64 << 40}),
                serde_json::Value::Number(_) => serde_json::json!({"type": "float", "min": -1e9, "max": 1e9}),
                _ => serde_json::json!({"type": "str"}),
            };
            serde_json::json!({"name": k, "kind": kind, "default": "", "env": "", "flag": ""})
        })
        .collect();
    let write = |family: &str| {
        let t = serde_json::json!({"version": 1, "family": family, "settings": settings});
        std::fs::write(f.d.join("fake/settings.json"), t.to_string()).unwrap();
    };
    write("qwen4");
    let (ok, out, err) = f.dgxer(&["recipe", "validate", "qwen4"]);
    assert!(ok && out.contains("ok      qwen4") && out.contains(&image(D10)), "{out}{err}");
    let log = f.log();
    let runs: Vec<&str> = log.lines().filter(|l| l.starts_with("docker run ")).collect();
    assert_eq!(runs.len(), 2, "{log}");
    for l in runs {
        assert!(l.contains("--rm --runtime runc -e NVIDIA_VISIBLE_DEVICES=void --network none ") && !l.contains("--gpus"), "{l}");
        assert!(l.contains("--entrypoint /opt/dgxer/qwen4/dgx-serve-cuda "), "{l}");
    }
}

#[test]
fn update_reads_the_published_installer_with_curl_and_pulls() {
    let f = Fake::new("update");
    f.publish();
    let (ok, out, err) = f.dgxer(&["update", "--check"]);
    assert!(ok && out.contains("installed: v1.10 (container)") && out.contains("newest release: v1.11\n"), "{out}{err}");
    let (ok, out, err) = f.dgxer(&["update"]);
    assert!(ok, "{out}{err}");
    assert!(out.contains("dgxer v1.10 (container) -> v1.11 (container)") && out.contains("no recipe's build or prepare settings changed"), "{out}");
    let log = f.log();
    assert!(log.contains(&format!("published-installer --version v1.11 --prefix {} --container\n", f.prefix.display())), "{log}");
    assert!(!log.contains("git "), "{log}");
    assert!(!std::fs::read_dir(f.prefix.join("share/dgxer")).unwrap().any(|e| e.unwrap().file_name().to_string_lossy().starts_with(".update-")));
    // Rolling back uses the installed copy and no network.
    let n = f.log().matches("curl ").count();
    let (ok, _, err) = f.dgxer(&["update", "--rollback"]);
    assert!(ok, "{err}");
    let log = f.log();
    assert!(log.contains("installed-installer --rollback --prefix") && log.matches("curl ").count() == n, "{log}");
}

#[test]
fn update_refuses_a_cut_off_installer_and_a_release_without_an_image() {
    let f = Fake::new("update-refuse");
    let (ok, _, err) = f.dgxer(&["update"]);
    assert!(!ok && err.contains("could not read https://raw.githubusercontent.com/salient-data/dgxer/main/install.sh"), "{err}");
    f.publish();
    // v1.9 is a release without a container install. The running server is not stopped for it.
    f.server(&["start", "--detach"]);
    let (ok, _, err) = f.dgxer(&["update", "--version", "v1.9", "--restart"]);
    assert!(!ok && err.contains("pins no container image for v1.9"), "{err}");
    assert!(std::fs::read_to_string(f.d.join("fake/state")).unwrap().starts_with("true "));
    let p = f.d.join("fake/install.sh");
    let whole = std::fs::read_to_string(&p).unwrap();
    std::fs::write(&p, &whole[..whole.len() - 6]).unwrap();
    let (ok, _, err) = f.dgxer(&["update", "--restart"]);
    assert!(!ok && err.contains("whole install.sh"), "{err}");
    assert!(!f.log().contains("published-installer"), "{}", f.log());
}

#[test]
fn update_restarts_the_container_servers_it_stopped() {
    let f = Fake::new("restart");
    f.publish();
    // The new release's command: logs what it is asked to start.
    sh(&f.prefix.join("share/dgxer/versions/v1.11-container/qwen4/bin/dgxer"), &format!("echo \"new-dgxer $*\" >> {}", f.d.join("log").display()));
    f.server(&["start", "--recipe", "qwen4", "--image", "dgxer:mine"]);
    let (ok, _, err) = f.dgxer(&["update"]);
    assert!(!ok && err.contains("pass --restart"), "{err}");
    let (ok, out, err) = f.dgxer(&["update", "--restart"]);
    assert!(ok, "{out}{err}");
    assert!(out.contains("stopped qwen4-nvfp4 for the update") && out.contains("qwen4-nvfp4: started with --image, so it runs that image again"), "{out}");
    let log = f.log();
    let at = |s: &str| log.find(s).unwrap_or_else(|| panic!("no {s}: {log}"));
    assert!(at("docker stop") < at("published-installer") && at("published-installer") < at("new-dgxer start --recipe qwen4 --image dgxer:mine --detach"), "{log}");
}

/// A release before v1.11 finds a server by the old name: after a rollback its `dgxer stop` reads these files. So a start
/// under the new name writes its record, lock files and settings file under the old one.
#[test]
fn a_start_under_the_new_name_writes_files_with_the_old_one() {
    let f = Fake::new("oldfiles");
    let (out, w) = (f.weights(), f.d.join("w"));
    // No server answers here, so the start gives up after a second and leaves the container and its record.
    let (ok, _, err) = f.dgxer(&["start", "--recipe", "qwen4-nvfp4", "--detach", "--wait", "1", "--set", &out, "--set", "api_key_file=unset"]);
    assert!(!ok && err.contains("it still runs (dgxer stop --recipe qwen4-nvfp4)"), "{err}");
    assert_eq!(names_in(&f.d.join("state/dgxer/run")), ["qwen4.json", "qwen4.start-lock"]);
    for name in ["qwen4", "qwen4-nvfp4"] {
        let (ok, _, err) = f.dgxer(&["start", "--recipe", name, "--detach", "--wait", "1", "--set", &out, "--set", "api_key_file=unset"]);
        assert!(!ok && err.contains("recipe qwen4-nvfp4 already runs ("), "{name}: {err}");
    }
    assert_eq!(names_in(&w), ["p.dgxw", "qwen4.lock.toml", "qwen4.serve.toml", "t.jinja", "tokenizer.json", "weights.env"]);
    let rec: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(f.d.join("state/dgxer/run/qwen4.json")).unwrap()).unwrap();
    assert_eq!((rec["recipe"].as_str(), rec["args"][2].as_str()), (Some("qwen4"), Some("qwen4")), "{rec}");
    assert_eq!(rec["config"].as_str(), w.join("qwen4.serve.toml").to_str());
    assert!(std::fs::read_to_string(w.join("qwen4.lock.toml")).unwrap().contains("\nrecipe = \"qwen4\"\n"));
}

/// A server in a container does not read this shell's variables. A start says so, and does not go on when the variable for
/// the key or the address asks for another server than the recipe gives.
#[test]
fn a_container_start_compares_the_shells_variables_with_the_recipe() {
    let f = Fake::new("shellvars");
    let out = f.weights();
    let (key, other) = (f.d.join("key"), f.d.join("other"));
    std::fs::write(&key, "k\n").unwrap();
    std::fs::write(&other, "o\n").unwrap();
    let own = f.d.join("config/dgxer/recipes");
    std::fs::create_dir_all(&own).unwrap();
    std::fs::write(own.join("open.toml"), "[recipe]\nname = \"open\"\nextends = \"qwen4-nvfp4\"\n[serve]\nhost = \"0.0.0.0\"\napi_key_file = \"unset\"\n").unwrap();
    let kf = format!("api_key_file={}", key.display());
    let (key, other) = (key.display().to_string(), other.display().to_string());
    // Returns whether a container ran, and what the start said.
    let start = |recipe: &str, set: &[&str], vars: &[(&str, &str)]| {
        let _ = std::fs::remove_file(f.d.join("fake/state"));
        let _ = std::fs::remove_dir_all(f.d.join("state/dgxer/run"));
        let _ = std::fs::remove_file(f.d.join("log"));
        let mut args = vec!["start", "--recipe", recipe, "--detach", "--wait", "1", "--set", &out];
        args.extend(set.iter().flat_map(|s| ["--set", s]));
        let mut c = command(f.prefix.join("bin/dgxer"));
        c.args(&args).current_dir(&f.d).env("PATH", format!("{}:/usr/bin:/bin", f.d.join("bin").display())).env("HOME", &f.d);
        c.env("XDG_STATE_HOME", f.d.join("state")).env("XDG_CONFIG_HOME", f.d.join("config")).envs(vars.iter().copied());
        let o = c.output().unwrap();
        (f.log().contains("docker run -d"), String::from_utf8_lossy(&o.stderr).into_owned())
    };
    let open = "api_key_file=unset";
    // Refused before any container runs; the text names the variable and the setting, never a key.
    for (recipe, set, var, value, says) in [
        ("qwen4-nvfp4", &[open][..], "DGX_API_KEY", "s3cret", "--set api_key_file=FILE"),
        ("open", &[], "DGX_API_KEY", "s3cret", "--set api_key_file=FILE"),
        ("qwen4-nvfp4", &[open], "DGX_API_KEY_FILE", key.as_str(), "--set api_key_file="),
        ("qwen4-nvfp4", &[&kf], "DGX_API_KEY_FILE", other.as_str(), "--set api_key_file="),
        ("open", &[], "DGX_HOST", "127.0.0.1", "--set host=127.0.0.1"),
        ("open", &["host=0"], "DGX_HOST", "127.0.0.1", "--set host=127.0.0.1"),
        ("qwen4-nvfp4", &[&kf], "DGX_HOST", "0.0.0.0", "--set host=0.0.0.0"),
    ] {
        let (ran, err) = start(recipe, set, &[(var, value)]);
        assert!(!ran && err.contains(var) && err.contains(says) && !err.contains("s3cret"), "{recipe} {set:?} {var}={value}: ran {ran}: {err}");
    }
    // The variable asks for what the recipe gives, or is empty, or a key file counts more: the start goes on.
    for (set, var, value, says) in [
        (&[open][..], "DGX_HOST", "127.0.0.1", ""),
        (&[open], "DGX_API_KEY", "", ""),
        (&[open], "DGX_HOST", " ", ""),
        (&[&kf], "DGX_API_KEY_FILE", key.as_str(), ""),
        (&[&kf], "DGX_API_KEY", "s3cret", "the key in the file"),
        (&[open], "DGX_LANES", "4", "DGX_LANES"),
    ] {
        let (ran, err) = start("qwen4-nvfp4", set, &[(var, value)]);
        assert!(ran && !err.contains("s3cret"), "{set:?} {var}={value}: ran {ran}: {err}");
        assert!(if says.is_empty() { !err.contains("DGX_") } else { err.contains(var) && err.contains(says) }, "{set:?} {var}={value}: {err}");
    }
}

fn names_in(d: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    v.sort();
    v
}

/// While the server loads, only docker's own word that the container ended ends the start.
#[test]
fn a_start_goes_on_when_docker_does_not_answer() {
    for (silent, says) in [("2", "it still runs"), ("99", "its record stays")] {
        let f = Fake::new(&format!("silent{silent}"));
        let out = f.weights();
        std::fs::write(f.d.join("fake/silent"), silent).unwrap();
        let (ok, _, err) = f.dgxer(&["start", "--recipe", "qwen4", "--detach", "--wait", "3", "--set", &out, "--set", "api_key_file=unset"]);
        assert!(!ok && err.contains(says) && !err.contains("the container exited"), "{silent}: {err}");
        assert_eq!(err.matches("docker did not answer").count(), if silent == "2" { 1 } else { 2 }, "{silent}: {err}");
        assert_eq!(names_in(&f.d.join("state/dgxer/run")), ["qwen4.json", "qwen4.start-lock"], "{silent}");
    }
}

/// `start --foreground`, as the service unit runs it: it stays while the container runs, and its exit code says whether
/// the unit has to start the server again.
#[test]
fn a_foreground_start_stays_with_its_container() {
    let f = Fake::new("stays");
    let out = f.weights();
    let start = |how: &[&str], waits: &str| {
        std::fs::write(f.d.join("fake/waits"), waits).unwrap();
        let _ = std::fs::remove_file(f.d.join("log"));
        let args = [&["start", "--recipe", "qwen4", "--wait", "1", "--set", &out, "--set", "api_key_file=unset"], how].concat();
        let o = f.cmd(&f.prefix.join("bin/dgxer"), &args);
        (o.status.code(), String::from_utf8_lossy(&o.stderr).into_owned(), f.log().matches("docker run -d").count(), f.log().matches("docker wait").count())
    };
    let run = f.d.join("state/dgxer/run");
    // The load takes longer than --wait, docker wait is cut twice, and the server ends with 70: the code is passed on, and
    // the log's end is on stderr.
    let (code, err, runs, waits) = start(&["--foreground"], "cut\ncut\n70\n");
    assert_eq!((code, runs, waits), (Some(70), 1, 3), "{err}");
    assert!(err.contains("this command stays") && err.contains("ended with exit code 70") && err.contains("Error: CUDA out of memory"), "{err}");
    // The next start removes that container, and keeps its log for this user alone.
    let (code, err, runs, _) = start(&["--foreground"], "143\n");
    let kept = run.join("qwen4.previous.log");
    assert!(std::fs::read_to_string(&kept).is_ok_and(|t| t.contains("Error: CUDA out of memory")) && err.contains("qwen4.previous.log"), "{err}");
    assert_eq!(std::os::unix::fs::PermissionsExt::mode(&std::fs::metadata(&kept).unwrap().permissions()) & 0o777, 0o600);
    // It was stopped, but nobody ran dgxer stop: Docker was restarted. That is no clean end.
    assert_eq!((code, runs), (Some(1), 1), "{err}");
    assert!(err.contains("not by dgxer stop"), "{err}");
    let (code, err, runs, _) = start(&["--foreground"], "asked 143\n");
    assert_eq!((code, runs), (Some(143), 1), "{err}");
    // A server that runs already: the unit's next process stays with it, and another start is refused.
    let (code, err, runs, _) = start(&["--detach"], "");
    assert!(code == Some(1) && runs == 1 && err.contains("it still runs"), "{err}");
    // Not with one that has other settings: another port, or another file in the place of the same mount.
    let template = f.d.join("other.jinja");
    std::fs::write(&template, "").unwrap();
    for other in ["port=8124".to_string(), format!("chat_template={}", template.display())] {
        let (code, err, runs, waits) = start(&["--foreground", "--set", &other], "0\n");
        assert_eq!((code, runs, waits), (Some(1), 0, 0), "{other}: {err}");
        assert!(err.contains("already runs with other settings than this command's"), "{other}: {err}");
    }
    let (code, err, runs, waits) = start(&["--foreground"], "0\n");
    assert_eq!((code, runs, waits), (Some(0), 0, 1), "{err}");
    std::fs::write(f.d.join("fake/state"), "true sha256:aa qwen4 1\n").unwrap();
    let (code, err, runs, waits) = start(&["--detach"], "");
    assert!(code == Some(1) && (runs, waits) == (0, 0) && err.contains("already runs"), "{err}");
}

/// The unit names the options that its start needs, and no unit is printed whose start fails.
#[test]
fn a_unit_has_the_options_of_its_start() {
    let f = Fake::new("unit");
    let (ok, out, err) = f.dgxer(&["service", "--recipe", "qwen4", "--set", "port=8123", "--set", "model=my model"]);
    assert!(ok && out.contains(" start --foreground --recipe qwen4 --set port=8123 --set \"model=my model\"\n"), "{out}{err}");
    // The shell's state folder, where dgxer status looks for the record.
    assert!(out.contains(&format!("Environment=XDG_STATE_HOME={}\n", f.d.join("state").display())), "{out}");
    assert!(err.contains("dgxer service --recipe qwen4-nvfp4 --set port=8123 --set 'model=my model' > "), "{err}");
    // Spaces around the name and the value change nothing: a start drops them.
    for (set, says) in [
        ("api_key=s3cret", "api_key_file=FILE"),
        ("api_key =s3cret", "api_key_file=FILE"),
        (" api_key=s3cret", "api_key_file=FILE"),
        (" serve.api_key = s3cret", "api_key_file=FILE"),
        ("\tapi_key\t=s3cret", "api_key_file=FILE"),
        // Names that are no setting.
        ("API_KEY=s3cret", "is not a setting name"),
        ("Api_Key=s3cret", "is not a setting name"),
        ("serve.\"api_key\"=s3cret", "is not a setting name"),
        ("SERVE.api_key=s3cret", "is not a table --set can change"),
        ("chat_template=my.jinja", "the whole path"),
        ("chat_template =my.jinja", "the whole path"),
        ("chat_template= my.jinja", "the whole path"),
        ("prepare.out =w", "the whole path"),
        ("checkpoint=/x", "--backend native"),
    ] {
        let (ok, out, err) = f.dgxer(&["service", "--recipe", "qwen4", "--set", set]);
        assert!(!ok && out.is_empty() && err.contains(says) && !err.contains("s3cret"), "{set}: {out}{err}");
    }
    // A key in this shell reaches neither the unit nor what is said beside it.
    let o = command(&f.prefix.join("bin/dgxer"))
        .args(["service", "--recipe", "qwen4"])
        .current_dir(&f.d)
        .env("PATH", format!("{}:/usr/bin:/bin", f.d.join("bin").display()))
        .env("HOME", &f.d)
        .env("DGX_API_KEY", "s3cret")
        .output()
        .unwrap();
    let (out, err) = (String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    assert!(o.status.success() && err.contains("DGX_API_KEY is set in this shell and not in the unit"), "{o:?}");
    assert!(!out.contains("DGX_API_KEY") && !out.contains("s3cret") && !err.contains("s3cret"), "{o:?}");
    // The files out of the image, without an install: the unit needs the image.
    let files = f.d.join("files");
    assert!(command("cp").arg("-r").arg(f.prefix.join("share/dgxer/versions/v1.10-container/src")).arg(&files).status().unwrap().success());
    std::fs::write(files.join("Cargo.toml"), "").unwrap();
    std::fs::create_dir_all(files.join("bin")).unwrap();
    assert!(command("cp").args(["-L"]).arg(f.prefix.join("bin/dgxer")).arg(files.join("bin/dgxer")).status().unwrap().success());
    let bin = files.join("bin/dgxer");
    let o = f.cmd(&bin, &["service", "--recipe", "qwen4"]);
    assert!(!o.status.success() && o.stdout.is_empty() && String::from_utf8_lossy(&o.stderr).contains("--backend container --image IMAGE"), "{o:?}");
    let o = f.cmd(&bin, &["service", "--recipe", "qwen4", "--backend", "container", "--image", &image(D10)]);
    let out = String::from_utf8_lossy(&o.stdout).into_owned();
    assert!(o.status.success() && out.contains(&format!(" --backend container --image {}\n", image(D10))), "{o:?}");
}

#[test]
fn a_container_that_ends_while_it_starts_shows_its_errors() {
    let f = Fake::new("ended");
    let out = f.weights();
    std::fs::write(f.d.join("fake/ended"), "exited 1 false\n").unwrap();
    let (ok, _, err) = f.dgxer(&["start", "--recipe", "qwen4", "--detach", "--wait", "3", "--set", &out, "--set", "api_key_file=unset"]);
    assert!(!ok && err.contains("the container exited with code 1; docker logs dgxer-qwen4 --tail 20:"), "{err}");
    assert!(err.contains("Error: CUDA out of memory") && err.contains("a line of the server's output"), "{err}");
    assert_eq!(names_in(&f.d.join("state/dgxer/run")), ["qwen4.start-lock"]);
}

/// What the checks before a start say: nothing on a machine without trouble, a warning beside a start that goes on, and an
/// error before any server runs when the driver is too old or the memory is too small.
#[test]
fn a_start_checks_the_machine_first() {
    let gpu = |f: &Fake, driver: &str, programs: &str| {
        let text = format!("case \"$1\" in\n  --query-gpu=*) echo 'NVIDIA GB10, 12.1, {driver}, [N/A], [N/A], [N/A]' ;;\n  --query-compute-apps=*) printf '{programs}' ;;\nesac");
        sh(&f.d.join("bin/nvidia-smi"), &text);
    };
    // The driver, the programs on the GPU, what the server says of its memory; whether a server runs, and what is told.
    let cases = [
        ("healthy", "580.178.04", "", "memory_needed_bytes = 5\n", true, None),
        ("beside", "580.178.04", "7, /usr/bin/python3, 2048\\n", "", true, Some("WARNING: GPU programs: python3 (pid 7)")),
        ("tight", "580.178.04", "", "memory_needed_bytes = 5\nmemory_note = little is left\n", true, Some("WARNING: memory: little is left")),
        ("short", "580.178.04", "", "memory_note = not enough memory\nmemory_note = close other programs\n", true, Some("WARNING: memory: not enough memory\nclose other programs\n")),
        ("full", "580.178.04", "", "memory_refusal = not enough memory\nmemory_refusal = close other programs\n", false, Some("not enough memory\nclose other programs")),
        ("old", "570.86.10", "", "", false, Some("driver: 570.86.10 is below 580")),
    ];
    for (name, driver, programs, memory, runs, says) in cases {
        let f = Fake::new(&format!("before-{name}"));
        gpu(&f, driver, programs);
        std::fs::write(f.d.join("fake/memory"), memory).unwrap();
        // A server that ends at once, so that a start does not wait for it.
        std::fs::write(f.d.join("fake/ended"), "exited 1 false\n").unwrap();
        let out = f.weights();
        let (_, _, err) = f.dgxer(&["start", "--recipe", "qwen4", "--detach", "--wait", "1", "--set", &out, "--set", "api_key_file=unset"]);
        assert_eq!(f.log().contains("docker run -d"), runs, "{name}: {err}");
        match says {
            Some(t) => assert!(err.contains(t), "{name}: {err}"),
            // The machine of the test run may have a warning of its own: only what the stand-ins answer is judged.
            None => assert!(!["WARNING: driver", "WARNING: gpu", "WARNING: GPU programs", "WARNING: memory"].iter().any(|w| err.contains(w)), "{name}: {err}"),
        }
    }
}

/// With image input off, doctor's line on memory is what a start would be told, a refusal or a warning, and the recipe's own
/// number when a start would be told nothing.
#[test]
fn doctor_says_of_the_memory_what_a_start_would_say() {
    for (name, memory, says) in [
        ("fits", "memory_needed_bytes = 5\n", None),
        ("short", "memory_needed_bytes = 5\nmemory_note = not enough memory\nmemory_note = close other programs\n", Some("not enough memory\n      close other programs")),
        ("full", "memory_needed_bytes = 5\nmemory_refusal = not enough memory\nmemory_refusal = close other programs\n", Some("not enough memory\n      close other programs")),
    ] {
        let f = Fake::new(&format!("doctor-memory-{name}"));
        std::fs::write(f.d.join("fake/memory"), memory).unwrap();
        let out = f.weights();
        let (_, said, err) = f.dgxer(&["doctor", "--recipe", "qwen4", "--set", &out, "--set", "vision=false"]);
        assert!(f.log().contains("--check-memory"), "{name}: the server was not asked: {said}{err}");
        match says {
            Some(t) => assert!(said.contains(t), "{name}: {said}{err}"),
            None => assert!(!said.contains("not enough memory") && said.contains(" memory "), "{name}: {said}{err}"),
        }
    }
}

/// The same holds for doctor, which asks the server in a container about the memory: it names the missing file instead.
/// Without the API key file it asks all the same, and mounts none.
#[test]
fn doctor_runs_no_container_without_the_files_it_mounts() {
    for (key, says) in [("chat_template", "serve.chat_template names "), ("api_key_file", " api key: ")] {
        let f = Fake::new(&format!("doctor-gone-{key}"));
        let out = f.weights();
        let gone = f.d.join("gone");
        let (ok, said, err) = f.dgxer(&["doctor", "--recipe", "qwen4", "--set", &out, "--set", &format!("{key}={}", gone.display())]);
        let line = said.lines().find(|l| l.contains(says) && l.contains(&gone.display().to_string()));
        assert!(!ok && line.is_some(), "{key}: {said}{err}");
        assert!(!f.log().contains(&gone.display().to_string()), "{key}: {}", f.log());
        assert_eq!(f.log().contains("--check-memory"), key == "api_key_file", "{key}: {}", f.log());
    }
    // A packed file that weights.env names and that is gone.
    let f = Fake::new("doctor-gone-packed");
    let out = f.weights();
    std::fs::remove_file(f.d.join("w/p.dgxw")).unwrap();
    f.dgxer(&["doctor", "--recipe", "qwen4", "--set", &out]);
    assert!(f.log().contains("docker ") && !f.log().contains("--check-memory"), "{}", f.log());
}

/// Docker makes a folder in the place of a missing file or folder that it mounts, so the start looks first.
#[test]
fn a_start_without_its_input_files_runs_no_container() {
    for (gone, says) in [("hub", "the checkpoint "), ("w/tokenizer.json", "the tokenizer "), ("w/t.jinja", "the chat template ")] {
        let f = Fake::new(&format!("gone-{}", gone.replace('/', "-")));
        let out = f.weights();
        let p = f.d.join(gone);
        if p.is_dir() { std::fs::remove_dir_all(&p).unwrap() } else { std::fs::remove_file(&p).unwrap() }
        let (ok, _, err) = f.dgxer(&["start", "--recipe", "qwen4", "--detach", "--wait", "1", "--set", &out, "--set", "api_key_file=unset"]);
        assert!(!ok && err.contains(says) && err.contains("is missing. dgxer setup --recipe qwen4-nvfp4 downloads"), "{gone}: {err}");
        assert!(!f.log().contains("docker run") && !p.exists(), "{gone}: {}", f.log());
    }
}
