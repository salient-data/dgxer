//! The dgxer binary's commands, without a GPU: the container backend against a fake `docker` (its image and build
//! fingerprint checks, and stop and status on a container record), the native dry runs print the per-model build and
//! the native prepare, and `status` and `stop` act on a run record (here for a `sleep` process standing in for a
//! server).

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::command;

fn repo() -> PathBuf {
    std::fs::canonicalize(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).unwrap()
}

/// A scratch directory for XDG_STATE_HOME, XDG_CONFIG_HOME and the working directory (not a source tree).
/// Writes an executable file. Another process makes it: a write handle that a parallel test's child inherits would make the file busy.
fn program(p: &Path, text: &str) {
    let t = p.with_extension("text");
    std::fs::write(&t, text).unwrap();
    let o = command("sh").args(["-c", "cp \"$1\" \"$2\" && chmod 755 \"$2\" && rm \"$1\"", "sh"]).arg(&t).arg(p).status().unwrap();
    assert!(o.success(), "{}", p.display());
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("dgxer-native-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("state")).unwrap();
    std::fs::create_dir_all(d.join("config")).unwrap();
    d
}

fn dgxer(d: &Path, args: &[&str]) -> Output {
    command(env!("CARGO_BIN_EXE_dgxer"))
        .args(args)
        .current_dir(d)
        .env("XDG_STATE_HOME", d.join("state"))
        .env("XDG_CONFIG_HOME", d.join("config"))
        .env_remove("CARGO_TARGET_DIR")
        // Fixed, so the build dry run's remap flags do not depend on the machine running the test.
        .env("CARGO_HOME", "/h/.cargo")
        .env("RUSTUP_HOME", "/h/.rustup")
        .output()
        .unwrap()
}

fn text(o: &Output) -> (String, String) {
    (String::from_utf8_lossy(&o.stdout).to_string(), String::from_utf8_lossy(&o.stderr).to_string())
}

/// A fake `docker` on PATH (no test runs the real one): it logs its arguments to <d>/docker.log and answers from
/// files in <d>/fake: `image` (the `image inspect` line, else "No such image"), `state` (the `inspect` line of a
/// container, else "No such object"), `daemon-down` (every call fails as with the daemon stopped), `hangs` (no call ends). `stop` writes
/// "false" into the state line's first field.
fn fake_docker(d: &Path) -> PathBuf {
    let bin = d.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::create_dir_all(d.join("fake")).unwrap();
    let f = d.join("fake");
    let script = format!(
        r#"#!/bin/bash
echo "$*" >> {log}
F={f}
[[ -e $F/hangs ]] && exec sleep 600
[[ -e $F/daemon-down ]] && {{ echo "Cannot connect to the Docker daemon at unix:///var/run/docker.sock." >&2; exit 1; }}
case "$1 $2" in
  "image inspect") [[ -s $F/image ]] && {{ cat $F/image; exit 0; }}; echo "Error: No such image: ${{@: -1}}" >&2; exit 1 ;;
  "inspect -f") [[ -s $F/state ]] && {{ cat $F/state; exit 0; }}; echo "Error: No such object: ${{@: -1}}" >&2; exit 1 ;;
esac
case "$1" in
  info) echo 29.1.3; exit 0 ;;
  stop) sed -i 's/^true /false /' $F/state; echo "${{@: -1}}"; exit 0 ;;
  rm) exit 0 ;;
esac
echo "fake docker: unexpected: $*" >&2; exit 9
"#,
        log = d.join("docker.log").display(),
        f = f.display()
    );
    let p = bin.join("docker");
    program(&p, &script);
    f
}

fn dgxer_fake(d: &Path, args: &[&str]) -> Output {
    let path = format!("{}:{}", d.join("bin").display(), std::env::var("PATH").unwrap_or_default());
    command(env!("CARGO_BIN_EXE_dgxer"))
        .args(args)
        .current_dir(d)
        .env("PATH", path)
        .env("XDG_STATE_HOME", d.join("state"))
        .env("XDG_CONFIG_HOME", d.join("config"))
        .env_remove("CARGO_TARGET_DIR")
        .output()
        .unwrap()
}

#[test]
fn container_stages_need_the_image_and_its_build_fingerprint() {
    let d = scratch("container");
    let f = fake_docker(&d);
    // No image on the host: prepare and start refuse and say how to get one; nothing is pulled without --pull.
    for stage in ["prepare", "start"] {
        let mut args = vec![stage, "--backend", "container", "--image", "dgxer:t"];
        let r = repo();
        if stage == "prepare" {
            args.extend(["--repo", r.to_str().unwrap()]);
        }
        let o = dgxer_fake(&d, &args);
        let (_, err) = text(&o);
        assert!(!o.status.success(), "{stage}");
        assert!(err.contains("the image dgxer:t is not on this host: build it (dgxer build --backend container) or pass --pull"), "{stage}: {err}");
    }
    let log = std::fs::read_to_string(d.join("docker.log")).unwrap();
    assert!(!log.contains("pull") && !log.contains("run "), "{log}");
    // An image built with other build settings for the model is refused before anything runs.
    std::fs::write(f.join("image"), format!("sha256:aa {{\"dgxer.recipe.qwen4.build_fp\":\"{}\",\"dgxer.model.families\":\"qwen4,qwen38\"}}\n", "0".repeat(64))).unwrap();
    let o = dgxer_fake(&d, &["start", "--backend", "container", "--image", "dgxer:t"]);
    let (_, err) = text(&o);
    assert!(!o.status.success());
    assert!(err.contains("image dgxer:t was built with other build settings for qwen4"), "{err}");
    // --image applies to the container backend only.
    let o = dgxer_fake(&d, &["start", "--image", "dgxer:t"]);
    assert!(text(&o).1.contains("--image and --pull apply to --backend container only"));
    // The dry runs: the image build, and the hardened start with its GPU-hidden settings check.
    let o = dgxer_fake(&d, &["build", "--backend", "container", "--dry-run", "--image", "dgxer:t"]);
    assert_eq!(text(&o).0.trim(), "TAG=dgxer:t tools/build-image.sh");
    let o = dgxer_fake(&d, &["start", "--backend", "container", "--dry-run", "--image", "dgxer:t"]);
    let out = text(&o).0;
    assert!(out.contains("# check (the settings, with the GPU hidden)\ndocker run --rm --runtime runc -e NVIDIA_VISIBLE_DEVICES=void "), "{out}");
    assert!(out.contains("docker run -d --gpus all --name dgxer-qwen4 --label dgxer.run=qwen4 "), "{out}");
    assert!(out.contains(" --read-only ") && out.contains(" --cap-drop ALL ") && out.contains("dgxer:t --config /etc/dgxer/serve.toml"), "{out}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn stop_acts_on_the_recorded_container_and_keeps_the_record_when_docker_cannot_answer() {
    let d = scratch("cstop");
    let f = fake_docker(&d);
    let id = "c".repeat(64);
    let rec = format!(
        r#"{{"recipe":"qwen4","pid":0,"exe":"dgxer:t","host":"127.0.0.1","port":1,"log":null,"config":"/c","started":1,"container":"{id}","image_id":"sha256:aa"}}"#
    );
    let dir = d.join("state/dgxer/run");
    std::fs::create_dir_all(&dir).unwrap();
    let rp = dir.join("qwen4.json");
    std::fs::write(&rp, &rec).unwrap();
    // docker down: stop changes nothing and the record stays.
    std::fs::write(f.join("daemon-down"), "").unwrap();
    std::fs::write(f.join("state"), "true sha256:aa qwen4 999999\n").unwrap();
    let o = dgxer_fake(&d, &["stop", "--recipe", "qwen4"]);
    let (_, err) = text(&o);
    assert!(!o.status.success());
    assert!(err.contains("Cannot connect to the Docker daemon") && err.contains("the record stays"), "{err}");
    assert!(rp.exists());
    std::fs::remove_file(f.join("daemon-down")).unwrap();
    // The same when docker never answers.
    std::fs::write(f.join("hangs"), "").unwrap();
    let o = dgxer_fake(&d, &["stop", "--recipe", "qwen4"]);
    let (_, err) = text(&o);
    assert!(!o.status.success() && err.contains("did not answer within 20 s") && err.contains("the record stays") && rp.exists(), "{err}");
    std::fs::remove_file(f.join("hangs")).unwrap();
    // Another image under the recorded id: not the recorded server; nothing is stopped.
    std::fs::write(f.join("state"), "true sha256:bb qwen4 999999\n").unwrap();
    let o = dgxer_fake(&d, &["status", "--json"]);
    assert!(text(&o).0.contains("not the recorded container"), "{}", text(&o).0);
    // The recorded container: status says running, stop stops it by its id and removes the record.
    std::fs::write(f.join("state"), "true sha256:aa qwen4 999999\n").unwrap();
    let o = dgxer_fake(&d, &["status", "--json"]);
    let out = text(&o).0;
    assert!(out.contains("\"state\": \"running\"") && out.contains(&id), "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["servers"][0]["pid"], 999999, "the container's host pid, not the record's 0: {out}");
    // The table names what a user can use: the container's host pid and the command that shows its log.
    let o = dgxer_fake(&d, &["status"]);
    let (out, _) = text(&o);
    let row = out.lines().find(|l| l.starts_with("qwen4-nvfp4 ")).unwrap_or_else(|| panic!("no row for qwen4-nvfp4: {out}"));
    assert!(row.contains("999999") && row.contains("docker logs cccccccccccc") && !row.contains("null"), "{row}");
    // Its new name finds the record, which a release from before that name may have written.
    let o = dgxer_fake(&d, &["stop", "--recipe", "qwen4-nvfp4"]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "{err}");
    assert!(out.contains("stopped qwen4-nvfp4 (container cccccccccccc)") && !out.contains("pid 0"), "{out}");
    assert!(!rp.exists());
    let log = std::fs::read_to_string(d.join("docker.log")).unwrap();
    assert!(log.contains(&format!("stop -t 60 {id}")) && log.contains(&format!("rm {id}")), "{log}");
    let _ = std::fs::remove_dir_all(&d);
}

/// `docker run --init`: the container's first process is docker's init, and the server is its child. Both the recorded
/// container's server and one in a container without a record run here, each a copy of `sleep` with the server's name
/// under a `bash` in the init's place.
#[test]
fn a_recorded_containers_server_is_not_listed_as_unrecorded() {
    use std::io::BufRead;
    let d = scratch("cinit");
    let f = fake_docker(&d);
    let bin = d.join("dgx-serve-cuda");
    std::fs::copy("/usr/bin/sleep", &bin).unwrap();
    let container = || {
        let mut init = command("bash").args(["-c", "\"$0\" 60 & echo $!; wait"]).arg(&bin).stdout(std::process::Stdio::piped()).spawn().unwrap();
        let mut l = String::new();
        std::io::BufReader::new(init.stdout.take().unwrap()).read_line(&mut l).unwrap();
        let server: u32 = l.trim().parse().unwrap();
        // The child has the shell's executable until its exec.
        while std::fs::read_link(format!("/proc/{server}/exe")).ok().as_deref() != Some(bin.as_path()) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        (init, server)
    };
    let ((mut init, server), (mut other_init, other)) = (container(), container());
    let id = "c".repeat(64);
    let dir = d.join("state/dgxer/run");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("qwen4.json"),
        format!(r#"{{"recipe":"qwen4","pid":0,"exe":"dgxer:t","host":"127.0.0.1","port":1,"log":null,"config":"/c","started":1,"container":"{id}","image_id":"sha256:aa"}}"#),
    )
    .unwrap();
    std::fs::write(f.join("state"), format!("true sha256:aa qwen4 {}\n", init.id())).unwrap();
    let (json, _) = text(&dgxer_fake(&d, &["status", "--json"]));
    let table = text(&dgxer_fake(&d, &["status"])).0;
    let stop = dgxer_fake(&d, &["stop", "--recipe", "qwen38"]);
    for p in [server, other] {
        let _ = command("kill").arg(p.to_string()).status();
    }
    let _ = (init.wait(), other_init.wait());
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    // Real servers may run on this machine too, so only these two are looked at.
    let listed = |p: u32| v["unrecorded"].as_array().unwrap().iter().any(|u| u["pid"] == p);
    assert!(!listed(server), "the recorded container's server: {json}");
    assert!(listed(other), "a server in a container without a record: {json}");
    assert_eq!(v["servers"][0]["pid"], server, "the server's own pid, not its init's: {json}");
    assert!(!table.contains(&format!("without a dgxer record: pid {server} ")) && table.contains(&format!("without a dgxer record: pid {other} ")), "{table}");
    // stop of a recipe that does not run: the same list.
    let err = text(&stop).1;
    assert!(!stop.status.success() && err.contains(&format!("pid {other} ")) && !err.contains(&format!("pid {server} ")), "{err}");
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
    let flags = format!(
        "'--remap-path-prefix=/h/.cargo=/cargo --remap-path-prefix=/h/.rustup=/rustup --remap-path-prefix={}=/dgxer --remap-path-prefix={}=/dgxer/target'",
        r.display(),
        t.display()
    );
    let cf = format!(
        "'-ffile-prefix-map=/h/.cargo=/cargo -ffile-prefix-map=/h/.rustup=/rustup -ffile-prefix-map={}=/dgxer -ffile-prefix-map={}=/dgxer/target'",
        r.display(),
        t.display()
    );
    assert_eq!(
        out.lines().collect::<Vec<_>>(),
        [
            format!("DGX_MODEL=qwen4 CARGO_TARGET_DIR={} RUSTFLAGS={flags} CFLAGS={cf} CXXFLAGS={cf} cargo build --release --locked -p dgx-serving --bin dgx-serve-cuda", t.display()),
            format!("DGX_MODEL=qwen4 CARGO_TARGET_DIR={} RUSTFLAGS={flags} CFLAGS={cf} CXXFLAGS={cf} cargo build --release --locked -p dgx-loader --example weights", t.display()),
        ]
    );
    // A CARGO_ENCODED_RUSTFLAGS in the caller's environment would replace the remap flags: a real build refuses it.
    let o = command(env!("CARGO_BIN_EXE_dgxer"))
        .args(["build", "--repo", r.to_str().unwrap()])
        .current_dir(&d)
        .env("XDG_STATE_HOME", d.join("state"))
        .env("XDG_CONFIG_HOME", d.join("config"))
        .env("CARGO_ENCODED_RUSTFLAGS", "-Copt-level=1")
        // No cargo on PATH: without the refusal this fails at "starting cargo" instead of building.
        .env("PATH", &d)
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(text(&o).1.contains("CARGO_ENCODED_RUSTFLAGS is set"), "{}", text(&o).1);
    let o = dgxer(&d, &["prepare", "--dry-run", "--repo", r.to_str().unwrap(), "--weights-bin", "/x/w", "--set", "prepare.out=/w/q4"]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "{err}");
    assert_eq!(out.trim(), format!("{}/tools/prepare-weights.sh --native --weights-bin /x/w --checkpoint qwen4 --out /w/q4", r.display()));
    let o = dgxer(&d, &["prepare", "--dry-run", "--recipe", "qwen4-bf16", "--repo", r.to_str().unwrap(), "--weights-bin", "/x/w", "--set", "prepare.out=/w/b"]);
    assert!(text(&o).0.contains("--checkpoint qwen4 --dense bf16 --out /w/b"));
    let _ = std::fs::remove_dir_all(&d);
}

/// `--image-binaries` (tools/build-image.sh): the dry run adds dgx-serve and the dgxer CLI after the plain build's two
/// commands, with the same flags; any other stage or backend refuses it.
#[test]
fn image_binaries_adds_two_builds_with_the_same_flags_and_only_for_a_native_build() {
    let d = scratch("image");
    let r = repo();
    let rs = r.to_str().unwrap();
    let plain = text(&dgxer(&d, &["build", "--dry-run", "--repo", rs, "--recipe", "qwen38"])).0;
    let o = dgxer(&d, &["build", "--dry-run", "--repo", rs, "--recipe", "qwen38", "--image-binaries"]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "{err}");
    let lines: Vec<_> = out.lines().collect();
    assert_eq!(lines.len(), 4, "{out}");
    assert_eq!(lines[..2], plain.lines().collect::<Vec<_>>()[..]);
    let env_of = |l: &str| l.split(" cargo build ").next().unwrap().to_string();
    for (l, tail) in lines[2..].iter().zip(["-p dgx-server --bin dgx-serve", "-p dgx-cli --bin dgxer"]) {
        assert!(l.ends_with(&format!("cargo build --release --locked {tail}")), "{l}");
        assert_eq!(env_of(l), env_of(lines[0]));
    }
    for args in [
        &["prepare", "--dry-run", "--image-binaries"][..],
        &["start", "--dry-run", "--image-binaries"],
        &["build", "--dry-run", "--backend", "container", "--image-binaries"],
    ] {
        let o = dgxer(&d, args);
        assert!(!o.status.success(), "{args:?}");
        assert!(text(&o).1.contains("--image-binaries applies to dgxer build --backend native only"), "{args:?}: {}", text(&o).1);
    }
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

/// doctor and the preparation script look for the checkpoint in the same folder, in Hugging Face's order: HF_HUB_CACHE,
/// then HF_HOME/hub, then XDG_CACHE_HOME/huggingface/hub, then ~/.cache/huggingface/hub. An empty variable is unset.
#[test]
fn doctor_and_prepare_use_one_hub_folder() {
    let d = scratch("hub");
    let bin = d.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::os::unix::fs::symlink("/bin/false", bin.join("nvidia-smi")).unwrap(); // no GPU query from a test
    let path = format!("{}:/usr/bin:/bin", bin.display());
    let cases: &[(&[(&str, &str)], &str)] = &[
        (&[("HF_HUB_CACHE", "/a/hub"), ("HF_HOME", "/b"), ("XDG_CACHE_HOME", "/c")], "/a/hub"),
        (&[("HF_HOME", "/b"), ("XDG_CACHE_HOME", "/c")], "/b/hub"),
        (&[("HF_HUB_CACHE", ""), ("HF_HOME", "/b")], "/b/hub"),
        (&[("XDG_CACHE_HOME", "/c")], "/c/huggingface/hub"),
        (&[("HF_HOME", ""), ("XDG_CACHE_HOME", "")], "/nohome/.cache/huggingface/hub"),
        (&[], "/nohome/.cache/huggingface/hub"),
    ];
    for (vars, hub) in cases {
        let want = format!("{hub}/models--nvidia--Qwen4-35B-A3B-NVFP4/snapshots/00b1f612ea8c24739c2fc38d010d92ce54349e22");
        let run = |mut c: Command| {
            for k in ["HF_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"] {
                c.env_remove(k);
            }
            c.env("HOME", "/nohome").env("PATH", &path).envs(vars.iter().copied());
            let (out, err) = text(&c.output().unwrap());
            out + &err
        };
        let mut c = command(env!("CARGO_BIN_EXE_dgxer"));
        c.args(["doctor", "--recipe", "qwen4"]).current_dir(&d).env("XDG_CONFIG_HOME", d.join("config")).env("XDG_STATE_HOME", d.join("state"));
        let doctor = run(c);
        assert!(doctor.contains(&format!("is not in the Hub cache ({want})")), "{vars:?}: doctor: {doctor}");
        let mut c = command("bash");
        c.arg(repo().join("tools/prepare-weights.sh")).args(["--checkpoint", "qwen4", "--dry-run", "--image", "x", "--out"]).arg(d.join("w"));
        let prepare = run(c);
        assert!(prepare.contains(&format!("no Hub snapshot at {want} ")), "{vars:?}: prepare: {prepare}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// A server without an API key answers only to host names that it knows. Where other machines can reach such a server, the
/// doctor names the setting that adds a name, while that setting names none; in no other case does it speak of it.
#[test]
fn doctor_names_allowed_hosts_for_an_open_server_without_a_key() {
    let d = scratch("hosts");
    let bin = d.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::os::unix::fs::symlink("/bin/false", bin.join("nvidia-smi")).unwrap(); // no GPU query from a test
    std::fs::create_dir_all(d.join(".config/dgxer")).unwrap();
    std::fs::write(d.join(".config/dgxer/api-key"), "k\n").unwrap();
    let doctor = |set: &[&str]| {
        let mut c = command(env!("CARGO_BIN_EXE_dgxer"));
        c.args(["doctor", "--recipe", "qwen4"]).args(set.iter().flat_map(|s| ["--set", s]));
        c.current_dir(&d).env("PATH", format!("{}:/usr/bin:/bin", bin.display())).env("HOME", &d);
        c.env("XDG_CONFIG_HOME", d.join("config")).env("XDG_STATE_HOME", d.join("state"));
        let (out, err) = text(&c.output().unwrap());
        out + &err
    };
    for set in [&["host=0.0.0.0", "api_key_file=unset"][..], &["host=0.0.0.0", "api_key_file=unset", "allowed_hosts="]] {
        let out = doctor(set);
        let named: Vec<&str> = out.lines().filter(|l| l.contains("allowed_hosts")).collect();
        assert!(named.len() == 1 && named[0].contains("api key") && named[0].contains("HTTP 403"), "{set:?}: {out}");
        assert!(named[0].contains("allowed_hosts = \"NAME,...\" in [serve]"), "{set:?}: {out}");
    }
    let out = doctor(&["host=0.0.0.0", "api_key_file="]);
    assert!(out.lines().any(|l| l.contains("api key") && l.contains("serve.api_key_file is empty (--set)")) && out.contains("check(s) failed"), "{out}");
    // With a name already set, with a key file, with a key in the settings, or for this machine only: not a word about it.
    let with_a_name = ["host=0.0.0.0", "api_key_file=unset", "allowed_hosts=spark.example,models.example"];
    for set in [&with_a_name[..], &[], &["host=0.0.0.0"], &["api_key_file=unset"], &["host=0.0.0.0", "api_key_file=unset", "api_key=k"]] {
        let out = doctor(set);
        assert!(out.contains("api key") && !out.contains("allowed_hosts"), "{set:?}: {out}");
    }
    let out = doctor(&["api_key_file=unset", "api_key=zebra"]);
    assert!(out.lines().any(|l| l.contains("api key") && l.contains("in the recipe (serve.api_key)")) && !out.contains("zebra"), "{out}");
    let _ = std::fs::remove_dir_all(&d);
}

/// Each built-in recipe's `requires.prepare_disk_gib` is what the preparation script asks for with nothing written yet:
/// its outputs, plus 2% and 4 GiB.
#[test]
fn the_recipes_disk_need_is_the_preparations() {
    let read = |p: &str| std::fs::read_to_string(repo().join(p)).unwrap();
    let rows = |manifest: &str, kinds: &[&str]| -> u64 {
        let t = read(manifest);
        let c = t.lines().map(|l| l.split('\t').collect::<Vec<_>>()).filter(|c| kinds.contains(&c[0]));
        c.filter_map(|c| c[2].parse::<u64>().ok()).sum()
    };
    let q4 = "tools/weights/qwen4-nvfp4-00b1f612.manifest";
    let script = read("tools/prepare-weights.sh");
    let words: Vec<&str> = script.split_whitespace().collect();
    let pack = |bytes: u64| {
        assert!(["DGXW_EST", "DDGXW_EST"].iter().any(|n| words.contains(&format!("{n}={bytes}").as_str())), "prepare-weights.sh no longer estimates a pack at {bytes} bytes");
        bytes
    };
    let need = [
        ("qwen38", rows("tools/weights/fp4local-3c1a551a.manifest", &["decoded", "packed"])),
        ("qwen38-nvfp4", rows("tools/weights/nvfp4-fc694b54.manifest", &["packed"])),
        ("qwen4", rows(q4, &["tokenizer"]) + pack(22_582_132_736)),
        ("qwen4-bf16", rows(q4, &["tokenizer"]) + pack(25_786_580_992)),
        ("qwen4-fp4local", rows("tools/weights/qwen4-fp4local-fffdb878.manifest", &["tokenizer", "packed"]) + pack(22_582_132_736)),
        ("muse-nvfp4", pack(15_673_511_936) + pack(1_872_306_176)),
    ];
    let st = dgx_cli::store::Store::load(None).unwrap();
    for (name, bytes) in need {
        let want = (bytes + bytes / 50 + (4 << 30)).div_ceil(1 << 30) as i64;
        let got = st.resolve(name).unwrap().get("requires", "prepare_disk_gib").and_then(|v| v.as_integer());
        assert_eq!(got, Some(want), "{name}");
    }
}

#[test]
fn start_needs_prepared_weights() {
    let d = scratch("start");
    let o = dgxer(&d, &["start", "--set", &format!("prepare.out={}", d.join("w").display())]);
    let (_, err) = text(&o);
    assert!(!o.status.success());
    assert!(err.contains("weights.env not found: run dgxer prepare --recipe qwen4-nvfp4 first"), "{err}");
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
        command(env!("CARGO_BIN_EXE_dgxer"))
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
    // A path with a space stays one file, so that the shell leaves `keys/my` alone.
    let (_, err) = text(&run(&["--set", "api_key_file=keys/my key"]));
    assert!(err.contains("keys/my key' )") && !err.contains("> keys/my key"), "{err}");
    // Without a key (unset) the check passes and start goes on to the next one: the serve binary.
    let (_, err) = text(&run(&["--set", "api_key_file=unset"]));
    assert!(!err.contains("API key file") && err.contains("no-bin"), "{err}");
    // An empty value, or one that is not text, names no file: start says so and goes no further.
    for (v, what) in [("api_key_file=", "is empty"), ("api_key_file=\"  \"", "is empty"), ("api_key_file=12345", "is a number"), ("api_key_file=true", "is true or false")] {
        let o = run(&["--set", v]);
        let (_, err) = text(&o);
        assert!(!o.status.success());
        assert!(err.contains(&format!("serve.api_key_file {what}")) && err.contains("--set api_key_file=unset"), "{v}: {err}");
        assert!(!err.contains("no-bin"), "{v}: {err}");
    }
    // The same in a recipe file, for start in the foreground, as the service unit runs it, and for the check of the recipe.
    let own = d.join("config/dgxer/recipes");
    std::fs::create_dir_all(&own).unwrap();
    for v in ["\"\"", "12345"] {
        std::fs::write(own.join("mine.toml"), format!("[recipe]\nname = \"mine\"\nextends = \"qwen4-nvfp4\"\n[serve]\napi_key_file = {v}\n")).unwrap();
        for args in [&["start", "--foreground", "--recipe", "mine", "--serve-bin", "/no-bin"][..], &["start", "--dry-run", "--recipe", "mine"], &["recipe", "validate", "mine", "--no-binary"]] {
            let o = dgxer(&d, args);
            let (out, err) = text(&o);
            assert!(o.status.code() == Some(1) && (out.clone() + &err).contains("serve.api_key_file is "), "{v} {args:?}: {out}{err}");
            assert!((out.clone() + &err).contains("mine.toml"), "{v} {args:?}: names the file: {out}{err}");
        }
    }
    // With the file present the check passes too.
    std::fs::create_dir_all(key.parent().unwrap()).unwrap();
    std::fs::write(&key, "k\n").unwrap();
    let (_, err) = text(&run(&[]));
    assert!(!err.contains("API key file"), "{err}");
    let _ = std::fs::remove_dir_all(&d);
}

/// `dgxer start` writes its record, then runs the server in its own place. Until then the record's pid runs `dgxer`, and
/// the start holds its lock. A stop in that window waits for the server and stops it.
#[test]
fn stop_waits_for_a_start_that_has_not_yet_run_its_server() {
    let d = scratch("stoprace");
    let dir = d.join("state/dgxer/run");
    std::fs::create_dir_all(&dir).unwrap();
    // The stand-in for that start: a shell that holds the lock for 2 s and then becomes the server (sleep).
    let mut start = command("bash")
        .args(["-c", r#"exec 9> "$1"; flock 9; echo held; sleep 2; exec sleep 60 9>&-"#, "start"])
        .arg(dir.join("t.start-lock"))
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    std::io::BufRead::read_line(&mut std::io::BufReader::new(start.stdout.take().unwrap()), &mut line).unwrap();
    assert_eq!(line, "held\n");
    let mut probe = command("sleep").arg("60").spawn().unwrap();
    let exe = std::fs::read_link(format!("/proc/{}/exe", probe.id())).unwrap();
    let _ = probe.kill();
    let _ = probe.wait();
    let rec = serde_json::json!({
        "recipe": "t", "pid": start.id(), "exe": exe.display().to_string(), "host": "127.0.0.1", "port": 1,
        "log": null, "config": "/c.toml", "started": 0
    });
    std::fs::write(dir.join("t.json"), rec.to_string()).unwrap();
    let o = dgxer(&d, &["stop", "--recipe", "t", "--timeout", "5"]);
    let (out, err) = text(&o);
    let left = start.try_wait().unwrap().is_none();
    let _ = start.kill();
    let _ = start.wait();
    assert!(o.status.success() && out.contains("stopped t (pid"), "{out}{err}");
    assert!(!left, "the server still runs after dgxer stop");
    assert!(!dir.join("t.json").exists());
    let _ = std::fs::remove_dir_all(&d);
}

/// One CARGO_TARGET_DIR for both models holds the binary of the last build: start names the mismatch.
#[test]
fn start_refuses_a_serve_binary_of_the_other_model() {
    let d = scratch("family");
    let w = d.join("w");
    std::fs::create_dir_all(&w).unwrap();
    std::fs::write(w.join("weights.env"), format!("MODEL_HOST={0}/hub\nMODEL_REV=8e5a3e908c39c939720386f56dccabdcc4da79d1\nPACKED={0}/w/p.dgxw\n", d.display())).unwrap();
    let bin = d.join("dgx-serve-cuda");
    program(&bin, "#!/bin/sh\necho '{\"version\": 1, \"family\": \"qwen38\", \"settings\": []}'\n");
    let o = dgxer(&d, &["start", "--set", &format!("prepare.out={}", w.display()), "--set", "api_key_file=unset", "--serve-bin", bin.to_str().unwrap()]);
    let (_, err) = text(&o);
    assert!(!o.status.success());
    assert!(err.contains("is built for qwen38, the recipe needs qwen4: run dgxer build --recipe qwen4-nvfp4"), "{err}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn status_and_stop_act_on_a_run_record() {
    let d = scratch("record");
    let mut child = command("sleep").arg("60").spawn().unwrap();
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
    let mut other = command("sleep").arg("60").spawn().unwrap();
    let rec = serde_json::json!({
        "recipe": "u", "pid": other.id(), "exe": "/opt/not/dgx-serve-cuda", "host": "127.0.0.1", "port": 1,
        "log": null, "config": "/c.toml", "started": 0
    });
    // The recorded server does not run, which is what stop is for: exit 0, also with --all (a script's cleanup).
    for args in [&["stop", "--recipe", "u"][..], &["stop", "--all"]] {
        std::fs::write(dir.join("u.json"), rec.to_string()).unwrap();
        let o = dgxer(&d, args);
        assert!(o.status.success(), "{args:?}: {}", text(&o).1);
        assert!(text(&o).0.contains("nothing was signalled"), "{args:?}: {}", text(&o).0);
        assert!(!dir.join("u.json").exists());
    }
    // Without a name: no server runs, so the stale record goes. A file that is no record stays, and stop names it.
    std::fs::write(dir.join("u.json"), rec.to_string()).unwrap();
    std::fs::write(dir.join("broken.json"), "{").unwrap();
    let o = dgxer(&d, &["stop"]);
    let (out, err) = text(&o);
    assert!(out.contains("u had exited; removed its record") && !dir.join("u.json").exists(), "{out}{err}");
    assert!(err.contains("broken.json is not a readable run record") && dir.join("broken.json").exists(), "{out}{err}");
    assert!(other.try_wait().unwrap().is_none());
    let _ = other.kill();
    let _ = other.wait();
    let _ = std::fs::remove_dir_all(&d);
}

/// Each renamed recipe: its name before v1.11, which every file that dgxer writes holds, and its name since.
const RENAMED: [(&str, &str); 3] = [("qwen4", "qwen4-nvfp4"), ("qwen4-1m", "qwen4-nvfp4-1m"), ("qwen38", "qwen38-fp4local")];

/// Both names give the same files, commands and unit, down to the byte, and those hold the old name alone: a server, a
/// unit and weights of an older release are found again, and an older release finds them after a rollback.
#[test]
fn both_names_of_a_recipe_give_the_same_files_and_commands() {
    let d = scratch("names");
    let r = repo();
    let rs = r.to_str().unwrap();
    for (old, new) in RENAMED {
        let same = |args: &[&str]| {
            let run = |name: &str| {
                let o = dgxer(&d, &[args, &["--recipe", name]].concat());
                assert!(o.status.success(), "{args:?} {name}: {}", text(&o).1);
                text(&o).0
            };
            let (a, b) = (run(old), run(new));
            assert_eq!(a, b, "{args:?}");
            assert!(!b.contains(new), "{args:?} writes the new name: {b}");
            b
        };
        for backend in ["native", "container"] {
            let out = same(&["start", "--dry-run", "--backend", backend]);
            assert!(out.lines().next().unwrap().ends_with(&format!("/{old}.serve.toml")), "{out}");
            same(&["build", "--dry-run", "--backend", backend, "--repo", rs]);
            same(&["prepare", "--dry-run", "--backend", backend, "--repo", rs]);
        }
        let unit = same(&["service"]);
        assert!(unit.contains(&format!(" start --foreground --recipe {old}\n")) && unit.contains(&format!(" stop --recipe {old}'\n")), "{unit}");
        let lock = |name: &str| {
            let p = d.join("lock.toml");
            let o = dgxer(&d, &["recipe", "lock", name, "--out", p.to_str().unwrap()]);
            assert!(o.status.success(), "{}", text(&o).1);
            std::fs::read_to_string(&p).unwrap()
        };
        assert_eq!(lock(old), lock(new));
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// A server that was started under one name is refused, found and stopped under the other.
#[test]
fn a_server_is_one_under_both_names() {
    let d = scratch("onename");
    let w = d.join("w");
    std::fs::create_dir_all(&w).unwrap();
    std::fs::write(w.join("weights.env"), format!("MODEL_HOST={0}/hub\nMODEL_REV=8e5a3e908c39c939720386f56dccabdcc4da79d1\nPACKED={0}/w/p.dgxw\n", d.display())).unwrap();
    std::fs::write(w.join("p.dgxw"), "").unwrap();
    let bin = d.join("dgx-serve-cuda");
    program(&bin, "#!/bin/sh\necho '{\"version\": 1, \"family\": \"qwen4\", \"settings\": []}'\n");
    let mut child = command("sleep").arg("60").spawn().unwrap();
    let exe = std::fs::read_link(format!("/proc/{}/exe", child.id())).unwrap();
    // The record that a release from before the new names wrote.
    let rec = serde_json::json!({
        "recipe": "qwen4", "pid": child.id(), "exe": exe.display().to_string(), "host": "127.0.0.1", "port": 1,
        "log": null, "config": "/c.toml", "started": 0
    });
    let dir = d.join("state/dgxer/run");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("qwen4.json"), rec.to_string()).unwrap();
    let starts: Vec<Output> = ["qwen4", "qwen4-nvfp4"]
        .iter()
        .map(|n| dgxer(&d, &["start", "--recipe", n, "--set", &format!("prepare.out={}", w.display()), "--set", "api_key_file=unset", "--serve-bin", bin.to_str().unwrap()]))
        .collect();
    let status = dgxer(&d, &["status", "--json"]);
    let connect = dgxer(&d, &["connect", "codex", "--recipe", "qwen4-nvfp4"]);
    let stop = dgxer(&d, &["stop", "--recipe", "qwen4-nvfp4", "--timeout", "5"]);
    let left = child.try_wait().unwrap().is_none();
    let _ = child.kill();
    let _ = child.wait();
    for o in &starts {
        let (_, err) = text(o);
        assert!(!o.status.success() && err.contains("recipe qwen4-nvfp4 already runs (pid"), "{err}");
    }
    // A script reads the same field as before; the new name has a field of its own.
    let v: serde_json::Value = serde_json::from_str(&text(&status).0).unwrap();
    assert_eq!((v["servers"][0]["recipe"].as_str(), v["servers"][0]["display_name"].as_str()), (Some("qwen4"), Some("qwen4-nvfp4")));
    assert!(text(&connect).0.contains("http://127.0.0.1:1/v1"), "{:?}", text(&connect));
    assert!(stop.status.success() && text(&stop).0.contains("stopped qwen4-nvfp4 (pid"), "{:?}", text(&stop));
    assert!(!left, "the server still runs after dgxer stop");
    assert!(!dir.join("qwen4.json").exists());
    let _ = std::fs::remove_dir_all(&d);
}

/// A second recipe's start waits while the first one's server loads (its port does not answer yet), and goes on when that
/// server listens or ends.
#[test]
fn a_start_waits_for_another_server_that_still_loads() {
    let d = scratch("secondload");
    let w = d.join("w");
    std::fs::create_dir_all(&w).unwrap();
    std::fs::write(w.join("weights.env"), format!("MODEL_HOST={0}/hub\nMODEL_REV=00b1f612ea8c24739c2fc38d010d92ce54349e22\nPACKED={0}/w/p.dgxw\n", d.display())).unwrap();
    std::fs::write(w.join("p.dgxw"), "").unwrap();
    let bin = d.join("dgx-serve-cuda");
    program(&bin, "#!/bin/sh\ncase \"$*\" in\n*--settings-json*) echo '{\"version\": 1, \"family\": \"qwen4\", \"settings\": []}' ;;\n*--print-config*) echo 'port = 1 # default' ;;\nesac\n");
    let mut other = command("sleep").arg("60").spawn().unwrap();
    let exe = std::fs::read_link(format!("/proc/{}/exe", other.id())).unwrap();
    // The address is the test's own from here on; nobody listens on it until listen().
    let socket = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = socket.local_addr().unwrap().port();
    drop(socket);
    let dir = d.join("state/dgxer/run");
    std::fs::create_dir_all(&dir).unwrap();
    let rec = serde_json::json!({
        "recipe": "mine", "pid": other.id(), "exe": exe.display().to_string(), "host": "127.0.0.1", "port": port,
        "log": null, "config": "/c.toml", "started": 0
    });
    std::fs::write(dir.join("mine.json"), rec.to_string()).unwrap();
    let out = format!("prepare.out={}", w.display());
    let start = |wait: &str| dgxer(&d, &["start", "--recipe=qwen4-nvfp4", "--wait", wait, "--set", &out, "--set", "api_key_file=unset", "--serve-bin", bin.to_str().unwrap()]);
    let loads = start("1");
    let listening = std::net::TcpListener::bind(("127.0.0.1", port)).map(|_l| start("1"));
    let pid = other.id();
    let ends = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let _ = command("kill").args(["-9", &pid.to_string()]).status();
        let _ = other.wait();
    });
    let ended = start("30");
    ends.join().unwrap();
    let err = text(&loads).1;
    assert!(!loads.status.success() && err.contains(&format!("the mine server (pid {pid}) still loads its weights, and two servers")), "{err}");
    let listening = listening.unwrap();
    assert!(listening.status.success() && !text(&listening).1.contains("waits for it"), "{:?}", text(&listening));
    assert!(ended.status.success() && text(&ended).1.contains("still loads its weights; this start waits for it"), "{:?}", text(&ended));
    let _ = std::fs::remove_dir_all(&d);
}

/// What a start under the new name leaves for a release that knows only the old one: every file has the old name.
#[test]
fn a_native_start_under_the_new_name_writes_files_with_the_old_one() {
    let d = scratch("oldfiles");
    let w = d.join("w");
    std::fs::create_dir_all(&w).unwrap();
    std::fs::write(w.join("weights.env"), format!("MODEL_HOST={0}/hub\nMODEL_REV=00b1f612ea8c24739c2fc38d010d92ce54349e22\nPACKED={0}/w/p.dgxw\n", d.display())).unwrap();
    std::fs::write(w.join("p.dgxw"), "").unwrap();
    // A server that ends at once, so a start in the foreground leaves its record, and one in the background its log.
    let bin = d.join("dgx-serve-cuda");
    program(&bin, "#!/bin/sh\ncase \"$*\" in\n*--settings-json*) echo '{\"version\": 1, \"family\": \"qwen4\", \"settings\": []}' ;;\n*--print-config*) echo 'port = 1 # default' ;;\nesac\n");
    let files = |d: &Path| {
        let mut v: Vec<String> = std::fs::read_dir(d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        v.sort();
        v
    };
    let out = format!("prepare.out={}", w.display());
    let start = ["start", "--recipe=qwen4-nvfp4", "--set", &out, "--set", "api_key_file=unset", "--serve-bin", bin.to_str().unwrap()];
    let run = d.join("state/dgxer/run");
    let o = dgxer(&d, &start);
    assert!(o.status.success(), "{:?}", text(&o));
    assert_eq!(files(&run), ["qwen4.json", "qwen4.start-lock"]);
    assert_eq!(files(&w), ["p.dgxw", "qwen4.lock.toml", "qwen4.serve.toml", "weights.env"]);
    let rec: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(run.join("qwen4.json")).unwrap()).unwrap();
    assert_eq!((rec["recipe"].as_str(), rec["args"][1].as_str()), (Some("qwen4"), Some("--recipe=qwen4")), "{rec}");
    let o = dgxer(&d, &[&start[..], &["--detach", "--wait", "1"]].concat());
    assert!(!o.status.success(), "{:?}", text(&o));
    assert!(files(&run).contains(&"qwen4.log".to_string()) && !files(&run).iter().any(|n| n.contains("nvfp4")), "{:?}", files(&run));
    // The service unit, too.
    let (unit, err) = text(&dgxer(&d, &["service", "--recipe", "qwen4-nvfp4"]));
    assert!(err.contains("will not find its server"), "{err}");
    assert!(unit.contains(" start --foreground --recipe qwen4\n") && unit.contains(" stop --recipe qwen4'\n"), "{unit}{err}");
    // From a source tree the unit's start names that tree. The line that installs the unit does not: this command has no --repo.
    let o = command(env!("CARGO_BIN_EXE_dgxer"))
        .args(["service", "--recipe", "qwen4-nvfp4", "--backend", "native", "--set", "port=8123"])
        .current_dir(repo())
        .env("XDG_STATE_HOME", d.join("state"))
        .env("XDG_CONFIG_HOME", d.join("config"))
        .output()
        .unwrap();
    let (unit, err) = text(&o);
    assert!(unit.contains(&format!(" --set port=8123 --repo {}", repo().display())), "{unit}{err}");
    assert!(err.contains("dgxer service --recipe qwen4-nvfp4 --backend native --set port=8123 > "), "{err}");
    let _ = std::fs::remove_dir_all(&d);
}

/// An API key in a recipe or in `--set` reaches the server's settings file and nothing else: no output shows it, the lock
/// file does not hold it, and only its owner can read a file that does.
#[test]
fn an_inline_api_key_is_shown_nowhere_and_kept_in_private_files() {
    use std::os::unix::fs::PermissionsExt as _;
    const KEY: &str = "zebra-4711-quartz";
    let d = scratch("secret");
    let w = d.join("w");
    std::fs::create_dir_all(&w).unwrap();
    std::fs::write(w.join("weights.env"), format!("MODEL_HOST={0}/hub\nMODEL_REV=00b1f612ea8c24739c2fc38d010d92ce54349e22\nPACKED={0}/w/p.dgxw\n", d.display())).unwrap();
    std::fs::write(w.join("p.dgxw"), "").unwrap();
    // A server that notes the rights of the settings file it is given, and whether the key is in it.
    let (bin, seen) = (d.join("dgx-serve-cuda"), d.join("seen"));
    let body = "case \"$*\" in\n*--settings-json*) echo '{\"version\": 1, \"family\": \"qwen4\", \"settings\": []}'; exit ;;\n*--print-config*) echo 'port = 1 # default' ;;\nesac";
    program(&bin, &format!("#!/bin/sh\n{body}\necho \"$(stat -c %a \"$2\") $(grep -c {KEY} \"$2\")\" >> {}\n", seen.display()));
    let own = d.join("config/dgxer/recipes");
    std::fs::create_dir_all(&own).unwrap();
    std::fs::write(own.join("mine.toml"), format!("[recipe]\nname = \"mine\"\nextends = \"qwen4\"\n[prepare]\nout = \"{}\"\n[serve]\napi_key = \"{KEY}\" # {KEY}\napi_key_file = \"unset\"\n", w.display())).unwrap();
    std::fs::write(own.join("other.toml"), format!("[recipe]\nname = \"other\"\nextends = \"mine\"\n[serve]\napi_key = \"{KEY}-2\"\n")).unwrap();
    // The settings file of an earlier start, readable for everybody.
    let toml = w.join("mine.serve.toml");
    std::fs::write(&toml, "lanes = 1\n".repeat(200)).unwrap();
    std::fs::set_permissions(&toml, std::fs::Permissions::from_mode(0o644)).unwrap();
    let (serve, set, out) = (bin.to_str().unwrap(), format!("api_key={KEY}"), format!("prepare.out={}", w.display()));
    let by_set = ["--recipe", "qwen4", "--set", &out, "--set", "api_key_file=unset", "--set", &set, "--serve-bin", serve];
    let cases: Vec<(Vec<&str>, bool)> = vec![
        (vec!["start", "--recipe", "mine", "--serve-bin", serve], true),
        ([&["start"][..], &by_set].concat(), true),
        (vec!["start", "--recipe", "mine", "--dry-run"], true),
        ([&["start", "--dry-run"][..], &by_set].concat(), true),
        (vec!["start", "--recipe", "mine", "--dry-run", "--backend", "container", "--image", "dgxer:t"], true),
        (vec!["recipe", "show", "mine"], true),
        (vec!["recipe", "show", "mine", "--json"], true),
        (vec!["recipe", "show", "mine", "--resolved", "--origin"], true),
        (vec!["recipe", "show", "mine", "--resolved", "--json", "--origin"], true),
        (vec!["recipe", "show", "mine", "--resolved", "--json"], true),
        (vec!["recipe", "diff", "mine", "other"], true),
        (vec!["recipe", "lock", "mine"], true),
        (vec!["recipe", "validate", "mine", "--no-binary"], true),
        (vec!["status", "--recipe", "mine"], true),
        (vec!["start", "--recipe", "mine", "--set", "servr.api_key=zebra-4711-quartz"], false),
    ];
    for (args, good) in &cases {
        let o = dgxer(&d, args);
        let (out, err) = text(&o);
        assert_eq!(o.status.success(), *good, "{args:?}: {out}{err}");
        assert!(!out.contains(KEY) && !err.contains(KEY), "{args:?} shows the key: {out}{err}");
    }
    let diff = text(&dgxer(&d, &["recipe", "diff", "mine", "other"])).0;
    assert!(diff.contains("serve.api_key: mine (set, not shown) | other (set, not shown)"), "a difference is still named: {diff}");
    let half = text(&dgxer(&d, &["recipe", "diff", "qwen4", "mine"])).0;
    assert!(half.contains("serve.api_key: qwen4-nvfp4 (unset) | mine (set, not shown)") || half.contains("serve.api_key: qwen4 (unset) | mine (set, not shown)"), "{half}");
    // Whoever saves what an output shows has these words for a key: such a file is for its owner alone, too.
    std::fs::write(own.join("words.toml"), format!("[recipe]\nname = \"words\"\nextends = \"qwen4\"\n[prepare]\nout = \"{}\"\n[serve]\napi_key = \"(set, not shown)\"\napi_key_file = \"unset\"\n", w.display())).unwrap();
    let o = dgxer(&d, &["start", "--recipe", "words", "--serve-bin", serve]);
    assert!(o.status.success(), "{:?}", text(&o));
    assert_eq!(std::fs::metadata(w.join("words.serve.toml")).unwrap().permissions().mode() & 0o777, 0o600);
    std::fs::write(&seen, std::fs::read_to_string(&seen).unwrap().replace("600 0\n", "")).unwrap();
    // The server got the key, each time from a file for its owner alone: the settings check and the start of both starts.
    assert_eq!(std::fs::read_to_string(&seen).unwrap(), "600 1\n".repeat(4));
    assert!(!std::fs::read_to_string(&toml).unwrap().contains("lanes = 1\nlanes"), "nothing of the earlier file is left");
    let mut holders = Vec::new();
    for dir in [&w, &d.join("state/dgxer/run")] {
        for e in std::fs::read_dir(dir).unwrap().map(|e| e.unwrap()) {
            if String::from_utf8_lossy(&std::fs::read(e.path()).unwrap()).contains(KEY) {
                assert_eq!(e.metadata().unwrap().permissions().mode() & 0o777, 0o600, "{:?}", e.path());
                holders.push(e.file_name().into_string().unwrap());
            }
        }
    }
    holders.sort();
    assert_eq!(holders, ["mine.serve.toml", "qwen4.serve.toml"]);
    let _ = std::fs::remove_dir_all(&d);
}

/// The server drops the spaces around a setting's name, so such a name would be the secret without looking like it here.
/// It is refused, and the message does not hold the value.
#[test]
fn a_setting_name_with_other_characters_is_refused_without_its_value() {
    const KEY: &str = "zebra-4711-quartz";
    let d = scratch("spelled");
    let own = d.join("config/dgxer/recipes");
    std::fs::create_dir_all(&own).unwrap();
    for lhs in ["serve. api_key", " serve. api_key ", "api-key", "serve.API_KEY", "serve.\tapi_key"] {
        let o = dgxer(&d, &["start", "--dry-run", "--recipe", "qwen4", "--set", &format!("{lhs}={KEY}")]);
        let (out, err) = text(&o);
        assert!(!o.status.success() && err.contains("is not a setting name"), "{lhs:?}: {out}{err}");
        assert!(!out.contains(KEY) && !err.contains(KEY), "{lhs:?} shows the key: {out}{err}");
    }
    let o = dgxer(&d, &["start", "--dry-run", "--recipe", "qwen4", "--set", " serve.lanes =4"]);
    assert!(o.status.success() && text(&o).0.contains("lanes = 4\n"), "spaces around the whole name are taken off: {:?}", text(&o));
    std::fs::write(own.join("mine.toml"), format!("[recipe]\nname = \"mine\"\nextends = \"qwen4\"\n[serve]\n\"api_key \" = \"{KEY}\"\n")).unwrap();
    for args in [&["recipe", "show", "mine"][..], &["recipe", "show", "mine", "--resolved"], &["start", "--dry-run", "--recipe", "mine"], &["recipe", "list"]] {
        let (out, err) = text(&dgxer(&d, args));
        assert!(err.contains("serve.\"api_key \" is not a setting name"), "{args:?}: {out}{err}");
        assert!(!out.contains(KEY) && !err.contains(KEY), "{args:?} shows the key: {out}{err}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// A recipe file that gets a key while `recipe show` runs: whether a key is hidden is decided on the text that is shown. The
/// first read is of a pipe. While it is open, a file with the key takes the pipe's place, for every later read.
#[test]
fn a_key_that_comes_between_two_reads_is_not_shown() {
    let d = scratch("show-race");
    let own = d.join("config/dgxer/recipes");
    std::fs::create_dir_all(&own).unwrap();
    let p = own.join("mine.toml");
    assert!(command("mkfifo").arg(&p).status().unwrap().success());
    let head = "[recipe]\nname = \"mine\"\nextends = \"qwen4\"\n";
    let next = d.join("next.toml");
    std::fs::write(&next, format!("{head}[serve]\napi_key = \"zebra-4711\"\n")).unwrap();
    let writer = std::thread::spawn(move || {
        // Opens when the reader is there.
        let mut pipe = std::fs::File::options().write(true).open(&p).unwrap();
        std::fs::rename(&next, &p).unwrap();
        std::io::Write::write_all(&mut pipe, head.as_bytes()).unwrap();
    });
    let (out, err) = text(&dgxer(&d, &["recipe", "show", "mine"]));
    writer.join().unwrap();
    assert!(out.contains("api_key") && !out.contains("zebra") && !err.contains("zebra"), "{out}{err}");
}

/// The folder in which `recipe validate` keeps the settings, a key among them, goes when the run is stopped. A folder that
/// already has its name stays.
#[test]
fn a_stopped_validate_leaves_no_folder_with_a_key() {
    let d = scratch("stopped");
    let own = d.join("config/dgxer/recipes");
    std::fs::create_dir_all(&own).unwrap();
    std::fs::write(own.join("mine.toml"), "[recipe]\nname = \"mine\"\nextends = \"qwen4\"\n[serve]\napi_key = \"zebra-4711\"\n").unwrap();
    // A stand-in server that knows every setting of the recipe, and then takes its time over the settings file.
    let (out, err) = text(&dgxer(&d, &["recipe", "show", "qwen4", "--resolved", "--json"]));
    let shown: serde_json::Value = serde_json::from_str(&out).unwrap_or_else(|e| panic!("{e}: {out}{err}"));
    let kind = |v: &serde_json::Value| match v {
        serde_json::Value::Bool(_) => serde_json::json!({"type": "bool"}),
        serde_json::Value::Number(n) if n.is_i64() => serde_json::json!({"type": "int", "min": 0, "max": 1i64 << 40}),
        serde_json::Value::Number(_) => serde_json::json!({"type": "float", "min": -1e9, "max": 1e9}),
        _ => serde_json::json!({"type": "str"}),
    };
    let setting = |name: &str, kind| serde_json::json!({"name": name, "kind": kind, "default": "", "env": "", "flag": ""});
    let mut settings: Vec<_> = shown["serve"].as_object().unwrap().iter().filter(|(k, _)| *k != "api_key").map(|(k, v)| setting(k, kind(v))).collect();
    settings.push(setting("api_key", serde_json::json!({"type": "str"})));
    let list = d.join("settings.json");
    std::fs::write(&list, serde_json::json!({"version": 1, "family": "qwen4", "settings": settings}).to_string()).unwrap();
    let bin = d.join("serve");
    program(&bin, &format!("#!/bin/sh\n[ \"$1\" = --settings-json ] && {{ cat {}; exit 0; }}\nexec sleep 20\n", list.display()));
    for (signal, code) in [("TERM", 143), ("INT", 130), ("HUP", 129)] {
        let tmp = d.join(format!("tmp-{signal}"));
        std::fs::create_dir(&tmp).unwrap();
        // Tests that a script started in the background have SIGINT ignored, and so would this run.
        let mut run = command("env")
            .args(["--default-signal=HUP,INT,TERM", "sh", "-c", "mkdir \"$TMPDIR/dgxer-validate-$$\" && exec \"$0\" \"$@\""])
            .args([env!("CARGO_BIN_EXE_dgxer"), "recipe", "validate", "mine", "--serve-bin"])
            .arg(&bin)
            .current_dir(&d)
            .env("TMPDIR", &tmp)
            .env("XDG_STATE_HOME", d.join("state"))
            .env("XDG_CONFIG_HOME", d.join("config"))
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let taken = tmp.join(format!("dgxer-validate-{}", run.id()));
        let file = tmp.join(format!("dgxer-validate-{}-1/serve.toml", run.id()));
        let t0 = std::time::Instant::now();
        while !std::fs::read_to_string(&file).is_ok_and(|t| t.contains("zebra")) {
            assert!(t0.elapsed().as_secs() < 10 && run.try_wait().unwrap().is_none(), "{signal}: no settings file");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(command("kill").args([&format!("-{signal}"), &run.id().to_string()]).status().unwrap().success());
        assert_eq!(run.wait().unwrap().code(), Some(code), "{signal}");
        let left: Vec<_> = std::fs::read_dir(&tmp).unwrap().map(|e| e.unwrap().path()).collect();
        assert_eq!(left, [taken], "{signal}");
    }
}

/// `recipe show` prints a built-in recipe with the name that was asked for, so its text can be saved as a file of that
/// name; the file then stands for the recipe under both names, and the list shows it once.
#[test]
fn a_shown_recipe_can_be_saved_under_either_name() {
    for (old, new) in RENAMED {
        for name in [old, new] {
            let d = scratch(&format!("show-{name}"));
            let shown = text(&dgxer(&d, &["recipe", "show", name])).0;
            assert!(shown.contains(&format!("\nname = \"{name}\"\n")), "{shown}");
            let own = d.join("config/dgxer/recipes");
            std::fs::create_dir_all(&own).unwrap();
            std::fs::write(own.join(format!("{name}.toml")), &shown).unwrap();
            let o = dgxer(&d, &["recipe", "validate", name, "--no-binary"]);
            assert!(o.status.success() && text(&o).0.starts_with("ok "), "{name}: {:?}", text(&o));
            let list: serde_json::Value = serde_json::from_str(&text(&dgxer(&d, &["recipe", "list", "--json"])).0).unwrap();
            let mine: Vec<_> = list.as_array().unwrap().iter().filter(|r| r["from"] != "built-in").collect();
            assert_eq!(mine.len(), 1, "{name}: {list}");
            assert_eq!(mine[0]["name"], name, "{list}");
            let _ = std::fs::remove_dir_all(&d);
        }
    }
}

/// `dgxer connect` names the key of the server that runs: a start can have named another key file than the recipe, or none.
#[test]
fn connect_takes_the_key_of_the_running_server() {
    let d = scratch("connectkey");
    let mut server = command("sleep").arg("60").spawn().unwrap();
    let exe = std::fs::canonicalize(format!("/proc/{}/exe", server.id())).unwrap();
    let run = d.join("state/dgxer/run");
    std::fs::create_dir_all(&run).unwrap();
    let key = |args: Option<&[&str]>| {
        let rec = serde_json::json!({"recipe": "qwen4", "pid": server.id(), "exe": exe.display().to_string(), "host": "127.0.0.1", "port": 18100,
            "log": null, "config": "/c.toml", "started": 0, "args": args, "cwd": "/the/start"});
        std::fs::write(run.join("qwen4.json"), rec.to_string()).unwrap();
        let (out, err) = text(&dgxer(&d, &["connect", "claude"]));
        (out.lines().find_map(|l| l.strip_prefix("export ANTHROPIC_API_KEY=").map(String::from)).unwrap_or_default(), err)
    };
    let recipe = key(Some(&["start", "--recipe", "qwen4"]));
    let named = key(Some(&["start", "--recipe", "qwen4", "--set", "api_key_file=/etc/other-key"]));
    let relative = key(Some(&["start", "--recipe", "qwen4", "--set=serve.api_key_file=keys/own"]));
    let none = key(Some(&["start", "--recipe", "qwen4", "--set", "api_key_file=unset"]));
    let hidden = key(None);
    server.kill().unwrap();
    server.wait().unwrap();
    assert!(recipe.0.starts_with("\"$(cat ") && !recipe.0.contains("other-key"), "{recipe:?}");
    assert_eq!(named.0, "\"$(cat /etc/other-key)\"", "{named:?}");
    assert_eq!(relative.0, "\"$(cat /the/start/keys/own)\"", "{relative:?}");
    assert_eq!(none.0, "none", "{none:?}");
    assert!(hidden.0 == recipe.0 && hidden.1.contains("named settings that dgxer does not keep"), "{hidden:?}");
    assert!(!recipe.1.contains("does not keep"), "{recipe:?}");
    let _ = std::fs::remove_dir_all(&d);
}

/// `dgxer connect claude` gives the limit of the server that runs: a start can have set another context than the recipe.
#[test]
fn connect_takes_the_context_of_the_running_server() {
    let d = scratch("connect");
    let window = |o: &Output| text(o).0.lines().find_map(|l| l.strip_prefix("export CLAUDE_CODE_AUTO_COMPACT_WINDOW=").map(String::from));
    let o = dgxer(&d, &["connect", "claude", "--recipe", "qwen4"]);
    assert_eq!(window(&o).as_deref(), Some("190000"), "{:?}", text(&o));
    let o = dgxer(&d, &["connect", "claude", "--recipe", "qwen4-1m"]);
    assert_eq!(window(&o).as_deref(), Some("970000"), "{:?}", text(&o));
    let cfg = d.join("serve.toml");
    std::fs::write(&cfg, "port = 18100\nmax_model_len = 200000\n").unwrap();
    let mut server = command("sleep").arg("60").spawn().unwrap();
    let exe = std::fs::canonicalize(format!("/proc/{}/exe", server.id())).unwrap();
    let run = d.join("state/dgxer/run");
    std::fs::create_dir_all(&run).unwrap();
    let written = std::fs::metadata(&cfg).unwrap().modified().unwrap().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    let record = |started: u64| {
        let rec = serde_json::json!({"recipe": "qwen4", "pid": server.id(), "exe": exe.display().to_string(), "host": "127.0.0.1", "port": 18100,
            "log": null, "config": cfg.display().to_string(), "started": started});
        std::fs::write(run.join("qwen4.json"), rec.to_string()).unwrap();
    };
    record(written);
    let fits = dgxer(&d, &["connect", "claude"]);
    // The settings file was written again after the start, or is gone: no value rather than a wrong one.
    record(written - 1);
    let changed = dgxer(&d, &["connect", "claude"]);
    record(written);
    std::fs::remove_file(&cfg).unwrap();
    let gone = dgxer(&d, &["connect", "claude"]);
    server.kill().unwrap();
    server.wait().unwrap();
    for o in [&fits, &changed, &gone] {
        assert!(text(o).0.contains("ANTHROPIC_BASE_URL=http://127.0.0.1:18100\n"), "{:?}", text(o));
    }
    assert_eq!(window(&fits).as_deref(), Some("120000"), "{:?}", text(&fits));
    for o in [&changed, &gone] {
        assert!(window(o).is_none() && text(o).0.contains("cannot tell this server's context"), "{:?}", text(o));
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// One bad file in the user's recipe folder: each command that does not use it works, and says once which file it left out.
#[test]
fn a_bad_recipe_file_is_left_out_with_a_warning() {
    for (file, body) in [("qwen4-nvfp4-1m-1_1M", "[recipe]\nname = \"qwen4-nvfp4-1m-1_1M\"\nextends = \"qwen4-nvfp4\"\n"), ("cut", "[recipe\n")] {
        let d = scratch(&format!("bad-{file}"));
        let dir = d.join("config/dgxer/recipes");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{file}.toml")), body).unwrap();
        for args in [&["recipe", "list"][..], &["recipe", "show", "qwen4-nvfp4"], &["status"], &["start", "--recipe", "qwen4-nvfp4", "--dry-run"]] {
            let o = dgxer(&d, args);
            let (_, err) = text(&o);
            assert!(o.status.success(), "{args:?}: {err}");
            assert_eq!(err.lines().filter(|l| l.starts_with("dgxer: left out ") && l.contains(&format!("{file}.toml"))).count(), 1, "{args:?}: {err}");
            assert_eq!(err.matches(&format!("{file}.toml")).count(), 1, "{args:?}: {err}");
        }
        for args in [&["recipe", "show", file][..], &["start", "--recipe", file, "--dry-run"], &["recipe", "validate", "--no-binary"]] {
            let o = dgxer(&d, args);
            let (out, err) = text(&o);
            assert!(!o.status.success() && format!("{out}{err}").contains(&format!("{file}.toml")), "{args:?}: {out}{err}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }
    // Named like a built-in recipe: no silent fall back to it.
    let d = scratch("bad-builtin");
    let dir = d.join("config/dgxer/recipes");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("qwen38.toml"), "[serve").unwrap();
    let o = dgxer(&d, &["start", "--recipe", "qwen38", "--dry-run"]);
    assert!(!o.status.success() && text(&o).1.contains("qwen38.toml"), "{}", text(&o).1);
    assert!(dgxer(&d, &["start", "--recipe", "qwen4", "--dry-run"]).status.success());
    let _ = std::fs::remove_dir_all(&d);
}

/// A serve binary that only prints its memory need or its settings is no server; one without such an option is. Both are
/// copies of `bash` with the server's name, waiting for their input to end.
#[test]
fn a_serve_binary_that_only_answers_is_not_a_running_server() {
    let d = scratch("answers");
    let bin = d.join("dgx-serve-cuda");
    assert!(command("cp").arg("/bin/bash").arg(&bin).status().unwrap().success());
    let run = |arg: &str| command(&bin).args(["-c", "read x; exit 0", "dgx-serve-cuda", "--config", "/c", arg]).stdin(std::process::Stdio::piped()).spawn().unwrap();
    let mut all: Vec<_> = ["--check-memory", "--print-config", "--settings-json", "--port"].iter().map(|a| (*a, run(a))).collect();
    for (_, c) in &all {
        while std::fs::read_link(format!("/proc/{}/exe", c.id())).ok().as_deref() != Some(bin.as_path()) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    let seen = dgx_cli::native::running_servers();
    for (arg, c) in &mut all {
        let found = seen.iter().any(|(p, _)| *p == c.id());
        let _ = c.kill();
        let _ = c.wait();
        assert_eq!(found, *arg == "--port", "{arg}: {seen:?}");
    }
    let _ = std::fs::remove_dir_all(&d);
}
