//! A container install's dgxer: it runs from PREFIX/share/dgxer/versions/v1.10-container, whose KIND and IMAGE files make
//! the container backend and that image the default, for every command. No Docker, GPU, network or real install: `docker`
//! and `curl` are fakes on PATH that log their arguments, and the prefix is a scratch directory that holds a copy of the
//! dgxer binary.

use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const D10: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const D11: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn image(d: &str) -> String {
    format!("ghcr.io/salient-data/dgxer@sha256:{d}")
}

fn repo() -> PathBuf {
    std::fs::canonicalize(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).unwrap()
}

fn sh(p: &Path, body: &str) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, format!("#!/bin/bash\n{body}\n")).unwrap();
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o755)).unwrap();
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
  "inspect -f") [[ -s $F/state ]] && {{ cat $F/state; exit 0; }}; echo "Error: No such object: $last" >&2; exit 1 ;;
esac
case "$1" in
  stop) sed -i 's/^true /false /' $F/state; exit 0 ;;
  rm) rm -f $F/state; exit 0 ;;
  run) case "$last" in --settings-json) cat $F/settings.json; exit 0 ;; --print-config) echo 'port = 8000 # default'; exit 0 ;; esac ;;
esac
echo "fake docker: unexpected: $*" >&2; exit 9"#
            ),
        );
        std::fs::write(d.join("fake/images"), format!("{}\n", image(D10))).unwrap();
        sh(&d.join("bin/curl"), &format!("echo \"curl $*\" >> {log}\n[[ -s {fake}/install.sh ]] || {{ echo 'curl: (22) 404' >&2; exit 22; }}\ncat {fake}/install.sh"));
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
        assert!(Command::new("cp").arg("-r").arg(repo().join("recipes")).arg(v.join("src/recipes")).status().unwrap().success());
        // Copied by another process: a write handle that a parallel test's child inherits would make the file busy.
        assert!(Command::new("cp").arg(env!("CARGO_BIN_EXE_dgxer")).arg(v.join("qwen4/bin/dgxer")).status().unwrap().success());
    }

    fn dgxer(&self, args: &[&str]) -> (bool, String, String) {
        let o = self.cmd(&self.prefix.join("bin/dgxer"), args);
        (o.status.success(), String::from_utf8_lossy(&o.stdout).into(), String::from_utf8_lossy(&o.stderr).into())
    }

    fn cmd(&self, bin: &Path, args: &[&str]) -> Output {
        Command::new(bin)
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

/// The recipe's build fingerprint, which the image's label must carry, from `dgxer recipe lock`.
fn build_fp(d: &Path) -> String {
    let out = d.join("lock.toml");
    let o = Command::new(env!("CARGO_BIN_EXE_dgxer")).args(["recipe", "lock", "qwen4", "--out"]).arg(&out).env("XDG_CONFIG_HOME", d.join("config")).output().unwrap();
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
    let o = Command::new(f.prefix.join("bin/dgxer"))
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
    assert!(out.contains("stopped qwen4 for the update") && out.contains("qwen4: started with --image, so it runs that image again"), "{out}");
    let log = f.log();
    let at = |s: &str| log.find(s).unwrap_or_else(|| panic!("no {s}: {log}"));
    assert!(at("docker stop") < at("published-installer") && at("published-installer") < at("new-dgxer start --recipe qwen4 --image dgxer:mine --detach"), "{log}");
}
