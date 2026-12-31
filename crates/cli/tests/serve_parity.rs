//! `dgxer start --dry-run` against `tools/serve-engine.sh DRY_RUN=1`, run with the README quickstart's variables
//! and the same `weights.env`. Both server configurations go through the serve binary's `--print-config`, and every
//! setting must resolve to the same value. The docker flags and mounts must also be the same, apart from the
//! recipe's extra serve config mount.
//!
//! The test needs both serve binaries, named by `DGXER_SERVE_BIN_QWEN4` and `DGXER_SERVE_BIN_QWEN38`, and fails
//! without them. It is ignored by a plain `cargo test`; `tools/check-recipes.sh` builds both binaries and runs it.
//! The binaries run with CUDA hidden and only print their configuration.

use dgx_cli::plan::{self, Backend, Context, parse_weights_env};
use dgx_cli::readme::quickstart;
use dgx_cli::settings::{Kind, Printed, Schema, print_config};
use dgx_cli::store::Store;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    std::fs::canonicalize(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).unwrap()
}

fn serve_bin(family: &str) -> PathBuf {
    let var = format!("DGXER_SERVE_BIN_{}", family.to_ascii_uppercase());
    let p = std::env::var_os(&var).unwrap_or_else(|| panic!("{var} is not set: the parity test needs the {family} serve binary"));
    let p = PathBuf::from(p);
    assert!(p.is_file(), "{var}={} is not a file", p.display());
    p
}

/// Splits `printf '%q '` output into words.
fn unquote_words(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                if let Some(n) = chars.next() {
                    cur.push(n);
                }
            }
            ' ' => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

struct Fixture {
    root: PathBuf,
    home: PathBuf,
    weights: PathBuf,
}

fn touch(p: &Path) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, b"x").unwrap();
}

/// A scratch tree: a Hub-style checkpoint directory, a prepared-weights directory with its `weights.env`, and an
/// API key under a scratch HOME.
fn fixture(tag: &str, family: &str, repo: &str, revision: &str, dense: &str) -> Fixture {
    // One directory per call: tests run in parallel and several run the same recipe (each removes its own at the end).
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!("dgxer-parity-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let home = root.join("home");
    let weights = root.join("w");
    let hub = root.join("hub").join(format!("models--{}", repo.replace('/', "--")));
    touch(&hub.join("snapshots").join(revision).join("config.json"));
    touch(&home.join(".config/dgxer/api-key"));
    let pack = weights.join("pack/model.dgxw");
    touch(&pack);
    let mut env = format!("MODEL_HOST={}\nMODEL_REV={revision}\nPACKED={}\n", hub.display(), pack.display());
    if family == "qwen4" {
        let tok = weights.join("tok/tokenizer.json");
        let tpl = hub.join("snapshots").join(revision).join("tokenizer-compat/chat_template.jinja");
        touch(&tok);
        touch(&tpl);
        env.push_str(&format!("DGX_PLE_ROWS=\nTOKENIZER={}\nCHAT_TEMPLATE={}\n", tok.display(), tpl.display()));
    } else {
        touch(&weights.join("pack/rows.bin"));
        env.push_str("DGX_PLE_ROWS=/packed/rows.bin\nTOKENIZER=\nCHAT_TEMPLATE=\n");
    }
    env.push_str(&format!("DENSE_PRECISION={}\n", if dense == "bf16" { "bf16" } else { "" }));
    std::fs::write(weights.join("weights.env"), env).unwrap();
    Fixture { root, home, weights }
}

/// The docker words before the image, the image, and the server's words after it.
fn split_docker(words: &[String], image: &str) -> (Vec<String>, Vec<String>) {
    let i = words.iter().position(|w| w == image).unwrap_or_else(|| panic!("no image {image} in {words:?}"));
    (words[..i].to_vec(), words[i + 1..].to_vec())
}

/// Docker's words as a sorted list of `flag value` and lone-flag entries: the same flags in any order compare equal.
fn flag_set(words: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < words.len() {
        if words[i].starts_with('-') && i + 1 < words.len() && !words[i + 1].starts_with('-') {
            out.push(format!("{} {}", words[i], words[i + 1]));
            i += 2;
        } else {
            out.push(words[i].clone());
            i += 1;
        }
    }
    out.sort();
    out
}

/// Removes `flag VALUE` pairs whose value matches `pred`, returning the removed values.
fn take_pairs(words: &mut Vec<String>, flag: &str, pred: &dyn Fn(&str) -> bool) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < words.len() {
        if words[i] == flag && pred(&words[i + 1]) {
            out.push(words.remove(i + 1));
            words.remove(i);
        } else {
            i += 1;
        }
    }
    out
}

/// Settings as name -> value, booleans written one way (an existing variable keeps the `1` or `0` it was given).
fn normalized(printed: &[Printed], schema: &Schema) -> BTreeMap<String, Option<String>> {
    printed
        .iter()
        .map(|p| {
            let boolish = schema.get(&p.name).is_some_and(|s| matches!(s.kind, Kind::Bool | Kind::Presence));
            let v = p.value.clone().map(|v| match (boolish, v.as_str()) {
                (true, "1") => "true".to_string(),
                (true, "0") => "false".to_string(),
                _ => v,
            });
            (p.name.clone(), v)
        })
        .collect()
}

/// Runs one case and returns the settings that differ (empty when the two configurations agree). `extra` is one
/// `--set` applied to the recipe only, and `script_extra` variables given to the script only (PASS_ENV is appended
/// to), for the negative checks.
fn run_case(recipe: &str, readme_repo: &str, dense: &str, extra: Option<&str>, script_extra: &[(&str, &str)]) -> Vec<String> {
    let readme = std::fs::read_to_string(repo_root().join("README.md")).unwrap();
    let q = quickstart(&readme, readme_repo).unwrap();
    let st = Store::load(None).unwrap();
    let mut r = st.resolve(recipe).unwrap();
    // The README's quickstart downloads the checkpoint that the recipe names.
    assert_eq!((r.str("model", "repo"), r.str("model", "revision")), (Some(readme_repo), Some(q.revision.as_str())), "{recipe}");
    let family = r.family().unwrap().to_string();
    let bin = serve_bin(&family);
    let schema = Schema::from_binary(&bin).unwrap();
    assert_eq!(schema.family, family);
    let fx = fixture(recipe, &family, readme_repo, &q.revision, dense);
    r.set(&format!("prepare.out={}", fx.weights.display())).unwrap();
    if let Some(e) = extra {
        r.set(e).unwrap();
    }

    // The script, with the README's variables and the weights.env sourced as the README does.
    let we_text = std::fs::read_to_string(fx.weights.join("weights.env")).unwrap();
    let we = parse_weights_env(&we_text).unwrap();
    let mut env: BTreeMap<String, String> = BTreeMap::new();
    env.insert("PATH".into(), std::env::var("PATH").unwrap_or_default());
    env.insert("HOME".into(), fx.home.display().to_string());
    for (k, v) in &we {
        env.insert(k.clone(), v.clone());
    }
    for (k, v) in &q.serve_env {
        env.insert(k.clone(), v.replace("$HOME", &fx.home.display().to_string()));
    }
    for (k, v) in script_extra {
        let v = match (*k, env.get(*k)) {
            ("PASS_ENV", Some(old)) if !old.is_empty() => format!("{old} {v}"),
            _ => v.to_string(),
        };
        env.insert(k.to_string(), v);
    }
    env.insert("DRY_RUN".into(), "1".into());
    let out = Command::new("bash").arg("tools/serve-engine.sh").current_dir(repo_root()).env_clear().envs(&env).output().unwrap();
    assert!(out.status.success(), "serve-engine.sh: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout.lines().last().unwrap();
    // One image for every model (v1.5): the README's IMAGE, used by the script and by dgxer alike.
    let image = q.serve_env.iter().find(|(k, _)| k == "IMAGE").map(|(_, v)| v.clone()).expect("README sets IMAGE");
    let (mut s_docker, s_args) = split_docker(&unquote_words(line), &image);
    // PASS_ENV's variables are bare names (-e NAME); -e HOME=/tmp is part of the hardened container and stays.
    let passed = take_pairs(&mut s_docker, "-e", &|v| !v.contains('='));
    let s_env: Vec<(String, String)> = passed.iter().map(|k| (k.clone(), env.get(k).cloned().unwrap_or_default())).collect();
    let s_settings = print_config(&bin, &s_args, &s_env).unwrap();

    // dgxer, from the recipe and the same weights.env.
    let home = fx.home.display().to_string();
    let lookup = move |k: &str| (k == "HOME").then(|| home.clone());
    let ctx = Context { repo: repo_root(), env: &lookup, serve_bin: None, look: &plan::look_at };
    let p = plan::start_plan(&r, &ctx, Backend::Container, Some(&we), &image).unwrap();
    std::fs::write(&p.serve_toml_path, &p.serve_toml).unwrap();
    let (mut c_docker, c_args) = split_docker(&p.cmd.argv, &image);
    assert_eq!(c_args, vec!["--config", plan::C_SERVE_TOML]);
    let mount = format!("{}:{}:ro", p.serve_toml_path.display(), plan::C_SERVE_TOML);
    assert_eq!(take_pairs(&mut c_docker, "-v", &|v| v == mount), vec![mount.clone()]);
    let c_settings = print_config(&bin, &["--config".into(), p.serve_toml_path.display().to_string()], &[]).unwrap();

    // The seccomp profile's path differs (dgxer writes its built-in copy to the state directory; the script names the
    // tree's docker/seccomp-io-uring.json); each names exactly one.
    let sc = |w: &str| w.starts_with("seccomp=");
    assert_eq!(take_pairs(&mut c_docker, "--security-opt", &sc).len(), 1, "{recipe}: dgxer's seccomp");
    assert_eq!(take_pairs(&mut s_docker, "--security-opt", &sc).len(), 1, "{recipe}: the script's seccomp");
    assert_eq!(flag_set(&c_docker), flag_set(&s_docker), "{recipe}: docker flags and mounts");
    let (s, c) = (normalized(&s_settings, &schema), normalized(&c_settings, &schema));
    assert_eq!(s.len(), schema.settings.len(), "{recipe}: the script's --print-config lists every setting");
    let differ: Vec<String> = s
        .iter()
        .filter(|(k, v)| c.get(*k) != Some(v))
        .map(|(k, v)| format!("{k}: serve-engine.sh {v:?}, dgxer {:?}", c.get(k).cloned().flatten()))
        .collect();
    let _ = std::fs::remove_dir_all(&fx.root);
    differ
}

fn assert_same(recipe: &str, readme_repo: &str, dense: &str) {
    let differ = run_case(recipe, readme_repo, dense, None, &[]);
    assert!(differ.is_empty(), "{recipe}: settings differ:\n{}", differ.join("\n"));
}

#[test]
#[ignore = "needs both serve binaries; tools/check-recipes.sh runs it"]
fn qwen38_matches_serve_engine() {
    assert_same("qwen38", "nvidia/Qwen3.8-Flash-Next-FP4-Local", "fp8");
}

#[test]
#[ignore = "needs both serve binaries; tools/check-recipes.sh runs it"]
fn qwen4_matches_serve_engine() {
    assert_same("qwen4", "nvidia/Qwen4-35B-A3B-NVFP4", "fp8");
}

#[test]
#[ignore = "needs both serve binaries; tools/check-recipes.sh runs it"]
fn qwen4_bf16_matches_serve_engine() {
    assert_same("qwen4-bf16", "nvidia/Qwen4-35B-A3B-NVFP4", "bf16");
}

#[test]
#[ignore = "needs both serve binaries; tools/check-recipes.sh runs it"]
fn a_changed_setting_is_caught() {
    let differ = run_case("qwen4", "nvidia/Qwen4-35B-A3B-NVFP4", "fp8", Some("serve.lanes=4"), &[]);
    assert_eq!(differ.len(), 1, "{differ:?}");
    assert!(differ[0].starts_with("lanes: serve-engine.sh Some(\"8\"), dgxer Some(\"4\")"), "{differ:?}");
    let differ = run_case("qwen38", "nvidia/Qwen3.8-Flash-Next-FP4-Local", "fp8", Some("serve.lane_cap=unset"), &[]);
    assert!(differ.iter().any(|d| d.starts_with("lane_cap:")), "{differ:?}");
    // A variable passed to the script's container only (a bare-name -e, which the flag comparison strips as PASS_ENV)
    // still shows: its value reaches the script's settings and not dgxer's.
    let differ = run_case("qwen4", "nvidia/Qwen4-35B-A3B-NVFP4", "fp8", None, &[("PASS_ENV", "DGX_COPY"), ("DGX_COPY", "0")]);
    assert_eq!(differ.len(), 1, "{differ:?}");
    assert!(differ[0].starts_with("copy: serve-engine.sh Some(\"false\"), dgxer Some(\"true\")"), "{differ:?}");
}

/// Muse has no second way to start (tools/serve-engine.sh refuses it), so its server reads the settings file that dgxer
/// writes, natively and for the container, and must resolve every setting in it to the recipe's value.
#[test]
#[ignore = "needs the Muse serve binary; tools/check-recipes.sh runs it"]
fn muse_starts_with_its_recipes_settings() {
    let bin = serve_bin("muse");
    let r = Store::load(None).unwrap().resolve("muse-nvfp4").unwrap();
    let root = std::env::temp_dir().join(format!("dgxer-parity-muse-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join(".config/dgxer")).unwrap();
    std::fs::write(root.join(".config/dgxer/api-key"), "k\n").unwrap();
    let home = root.display().to_string();
    let lookup = move |k: &str| (k == "HOME").then(|| home.clone());
    let ctx = Context { repo: repo_root(), env: &lookup, serve_bin: Some(bin.clone()), look: &plan::look_at };
    let (rev, drev) = (r.str("model", "revision").unwrap(), r.str("model", "drafter_revision").unwrap());
    let we = parse_weights_env(&format!(
        "MODEL_HOST=/hub/muse\nMODEL_REV={rev}\nPACKED=/w/m.dgxw\nDRAFTER_HOST=/hub/draft\nDRAFTER_REV={drev}\nDRAFTER_PACKED=/w/d.dgxw\n"
    ))
    .unwrap();
    for backend in [Backend::Native, Backend::Container] {
        let p = plan::start_plan(&r, &ctx, backend, Some(&we), "dgxer:test").unwrap();
        // The key file as this machine has it: the container's path is a mount.
        let text = p.serve_toml.replace(plan::C_API_KEY, &root.join(".config/dgxer/api-key").display().to_string());
        let file = root.join("serve.toml");
        std::fs::write(&file, &text).unwrap();
        let printed = print_config(&bin, &["--config".into(), file.display().to_string()], &[]).unwrap();
        let wanted: toml::Table = text.parse().unwrap();
        assert!(wanted.contains_key("drafter_checkpoint") && wanted.contains_key("drafter_packed"), "{text}");
        for (k, v) in &wanted {
            let got = &printed.iter().find(|s| s.name == *k).unwrap_or_else(|| panic!("{k}: the server does not print it")).value;
            let want = v.as_str().map_or_else(|| v.to_string(), String::from);
            assert!(k == "api_key_file" || got.as_deref().is_some_and(|g| g.trim_matches('"') == want), "{k}: {got:?}, the recipe says {want:?}");
        }
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn unquotes_printf_q_words() {
    assert_eq!(unquote_words("docker run -v /a\\ b:/c:ro x "), vec!["docker", "run", "-v", "/a b:/c:ro", "x"]);
}
