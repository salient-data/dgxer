//! The dgxer binary's commands, without a GPU: the container backend against a fake `docker` (its image and build
//! fingerprint checks, and stop and status on a container record), the native dry runs print the per-model build and
//! the native prepare, and `status` and `stop` act on a run record (here for a `sleep` process standing in for a
//! server).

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
/// container, else "No such object"), `daemon-down` (every call fails as with the daemon stopped). `stop` writes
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
    std::fs::write(&p, script).unwrap();
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    f
}

fn dgxer_fake(d: &Path, args: &[&str]) -> Output {
    let path = format!("{}:{}", d.join("bin").display(), std::env::var("PATH").unwrap_or_default());
    Command::new(env!("CARGO_BIN_EXE_dgxer"))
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
    let row = out.lines().find(|l| l.starts_with("qwen4 ")).unwrap_or_else(|| panic!("no row for qwen4: {out}"));
    assert!(row.contains("999999") && row.contains("docker logs cccccccccccc") && !row.contains("null"), "{row}");
    let o = dgxer_fake(&d, &["stop", "--recipe", "qwen4"]);
    let (out, err) = text(&o);
    assert!(o.status.success(), "{err}");
    assert!(out.contains("stopped qwen4 (container cccccccccccc)") && !out.contains("pid 0"), "{out}");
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
        let mut init = Command::new("bash").args(["-c", "\"$0\" 60 & echo $!; wait"]).arg(&bin).stdout(std::process::Stdio::piped()).spawn().unwrap();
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
        let _ = Command::new("kill").arg(p.to_string()).status();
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
    let o = Command::new(env!("CARGO_BIN_EXE_dgxer"))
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
        let mut c = Command::new(env!("CARGO_BIN_EXE_dgxer"));
        c.args(["doctor", "--recipe", "qwen4"]).current_dir(&d).env("XDG_CONFIG_HOME", d.join("config")).env("XDG_STATE_HOME", d.join("state"));
        let doctor = run(c);
        assert!(doctor.contains(&format!("is not in the Hub cache ({want})")), "{vars:?}: doctor: {doctor}");
        let mut c = Command::new("bash");
        c.arg(repo().join("tools/prepare-weights.sh")).args(["--checkpoint", "qwen4", "--dry-run", "--image", "x", "--out"]).arg(d.join("w"));
        let prepare = run(c);
        assert!(prepare.contains(&format!("no Hub snapshot at {want} ")), "{vars:?}: prepare: {prepare}");
    }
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
        assert!(words.contains(&format!("DGXW_EST={bytes}").as_str()), "prepare-weights.sh no longer estimates a pack at {bytes} bytes");
        bytes
    };
    let need = [
        ("qwen38", rows("tools/weights/fp4local-3c1a551a.manifest", &["decoded", "packed"])),
        ("qwen38-nvfp4", rows("tools/weights/nvfp4-fc694b54.manifest", &["packed"])),
        ("qwen4", rows(q4, &["tokenizer"]) + pack(22_582_132_736)),
        ("qwen4-bf16", rows(q4, &["tokenizer"]) + pack(25_786_580_992)),
        ("qwen4-fp4local", rows("tools/weights/qwen4-fp4local-fffdb878.manifest", &["tokenizer", "packed"]) + pack(22_582_132_736)),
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

/// `dgxer start` writes its record, then runs the server in its own place. Until then the record's pid runs `dgxer`, and
/// the start holds its lock. A stop in that window waits for the server and stops it.
#[test]
fn stop_waits_for_a_start_that_has_not_yet_run_its_server() {
    let d = scratch("stoprace");
    let dir = d.join("state/dgxer/run");
    std::fs::create_dir_all(&dir).unwrap();
    // The stand-in for that start: a shell that holds the lock for 2 s and then becomes the server (sleep).
    let mut start = Command::new("bash")
        .args(["-c", r#"exec 9> "$1"; flock 9; echo held; sleep 2; exec sleep 60 9>&-"#, "start"])
        .arg(dir.join("t.start-lock"))
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    std::io::BufRead::read_line(&mut std::io::BufReader::new(start.stdout.take().unwrap()), &mut line).unwrap();
    assert_eq!(line, "held\n");
    let mut probe = Command::new("sleep").arg("60").spawn().unwrap();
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
    std::fs::write(&bin, "#!/bin/sh\necho '{\"version\": 1, \"family\": \"qwen38\", \"settings\": []}'\n").unwrap();
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let o = dgxer(&d, &["start", "--set", &format!("prepare.out={}", w.display()), "--set", "api_key_file=unset", "--serve-bin", bin.to_str().unwrap()]);
    let (_, err) = text(&o);
    assert!(!o.status.success());
    assert!(err.contains("is built for qwen38, the recipe needs qwen4: run dgxer build --recipe qwen4"), "{err}");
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
