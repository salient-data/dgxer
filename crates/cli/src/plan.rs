//! What a resolved recipe runs: the build, prepare and start commands, and the serve config file. `--dry-run`
//! prints these; nothing here starts a process.
//!
//! The start plan reads `<prepare.out>/weights.env`, which `tools/prepare-weights.sh` writes, for the paths only
//! the prepare step knows (the checkpoint directory, the pack, the PLE rows, the tokenizer and the chat template).
//! The container backend mounts what it needs and writes container paths into the serve config file, as
//! `tools/serve-engine.sh` does with its command-line flags.

use crate::recipe::{Resolved, revision_group};
use anyhow::{Result, anyhow, bail};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use toml::Value;

/// Container paths, the same as `tools/serve-engine.sh` uses.
pub const C_HFREPO: &str = "/hfrepo";
pub const C_PACKED: &str = "/packed";
pub const C_TOKENIZER: &str = "/run/dgxer/tokenizer.json";
pub const C_TEMPLATE: &str = "/run/dgxer/chat_template.jinja";
pub const C_API_KEY: &str = "/run/dgxer/api-key";
pub const C_SERVE_TOML: &str = "/etc/dgxer/serve.toml";

/// Expands a leading `~/` and `${HOME}`, `${XDG_CONFIG_HOME}`, `${XDG_DATA_HOME}`, `${XDG_CACHE_HOME}`,
/// `${XDG_STATE_HOME}` in a path value. An XDG variable that is unset takes its standard default under `$HOME`.
pub fn expand_path(s: &str, env: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let home = || env("HOME").filter(|h| !h.is_empty()).ok_or_else(|| anyhow!("{s}: HOME is not set"));
    let mut out = if let Some(rest) = s.strip_prefix("~/") { format!("{}/{rest}", home()?) } else { s.to_string() };
    for (var, default) in [
        ("HOME", ""),
        ("XDG_CONFIG_HOME", ".config"),
        ("XDG_DATA_HOME", ".local/share"),
        ("XDG_CACHE_HOME", ".cache"),
        ("XDG_STATE_HOME", ".local/state"),
    ] {
        let token = format!("${{{var}}}");
        if out.contains(&token) {
            let value = match env(var).filter(|v| !v.is_empty()) {
                Some(v) => v,
                None if var == "HOME" => home()?,
                None => format!("{}/{default}", home()?),
            };
            out = out.replace(&token, &value);
        }
    }
    if out.contains("${") {
        bail!("{s}: only ${{HOME}} and the XDG base directory variables may appear in a path");
    }
    Ok(out)
}

/// The `[serve]` keys that hold host paths, which the resolver expands and the container backend remaps.
pub const PATH_KEYS: &[&str] = &["api_key_file", "checkpoint", "packed", "tokenizer", "chat_template", "ple_rows"];

/// Reads a `weights.env`: `KEY=VALUE` lines, `#` comments and blank lines skipped, optional single or double
/// quotes around the value.
pub fn parse_weights_env(text: &str) -> Result<BTreeMap<String, String>> {
    let mut m = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let (k, v) = t.split_once('=').ok_or_else(|| anyhow!("weights.env line {}: expected KEY=VALUE", i + 1))?;
        let v = v.trim();
        let v = v
            .strip_prefix('"')
            .and_then(|x| x.strip_suffix('"'))
            .or_else(|| v.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')))
            .unwrap_or(v);
        m.insert(k.trim().to_string(), v.to_string());
    }
    Ok(m)
}

/// Writes `(key, value)` pairs as a serve config file: one `key = value` per line, in the format the serve
/// binary's `--config` reads (strings in double quotes with `\"`, `\\`, `\n`, `\t`, `\r` escapes; booleans;
/// integers; finite numbers). This is not a TOML writer: the serve config format has no tables.
pub fn serve_file(pairs: &[(String, Value)], header: &str) -> Result<String> {
    let mut out = String::new();
    for line in header.lines() {
        out.push_str(&format!("# {line}\n"));
    }
    for (k, v) in pairs {
        let text = match v {
            Value::String(s) => {
                let mut q = String::from("\"");
                for c in s.chars() {
                    match c {
                        '"' => q.push_str("\\\""),
                        '\\' => q.push_str("\\\\"),
                        '\n' => q.push_str("\\n"),
                        '\t' => q.push_str("\\t"),
                        '\r' => q.push_str("\\r"),
                        c if c.is_control() => bail!("serve.{k}: control character in the value"),
                        c => q.push(c),
                    }
                }
                q.push('"');
                q
            }
            Value::Boolean(b) => b.to_string(),
            Value::Integer(i) => i.to_string(),
            Value::Float(f) if f.is_finite() => {
                let t = format!("{f}");
                if t.contains('.') { t } else { format!("{t}.0") }
            }
            other => bail!("serve.{k}: a {} cannot go in a serve config file", other.type_str()),
        };
        out.push_str(&format!("{k} = {text}\n"));
    }
    Ok(out)
}

/// The backend a start plan is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Native,
    Container,
}

/// Inputs to the plans that come from outside the recipe.
pub struct Context<'a> {
    /// The repository root (for `tools/` and `docker/seccomp-io-uring.json`).
    pub repo: PathBuf,
    /// Environment lookup, for path expansion.
    pub env: &'a dyn Fn(&str) -> Option<String>,
    /// The serve binary for the native backend.
    pub serve_bin: Option<PathBuf>,
}

/// A command to run: environment assignments, then argv.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cmd {
    pub env: Vec<(String, String)>,
    pub argv: Vec<String>,
}

impl Cmd {
    /// One shell line, each word quoted when it needs it.
    pub fn shell(&self) -> String {
        let mut w: Vec<String> = self.env.iter().map(|(k, v)| format!("{k}={}", shell_quote(v))).collect();
        w.extend(self.argv.iter().map(|a| shell_quote(a)));
        w.join(" ")
    }
}

/// Quotes a word for a POSIX shell when it holds anything but safe characters.
pub fn shell_quote(s: &str) -> String {
    if !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_./:=,@+%".contains(&b)) {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

/// The prepared-weights directory, expanded.
pub fn out_dir(r: &Resolved, ctx: &Context) -> Result<PathBuf> {
    let out = r.str("prepare", "out").ok_or_else(|| anyhow!("recipe {}: prepare.out is not set", r.name))?;
    // Absolute, from the caller's working directory: the prepare step runs in the source tree, start reads from here.
    Ok(std::path::absolute(expand_path(out, ctx.env)?)?)
}

/// The image the container backend uses when neither `--image` nor the recipe's `container.image` names one (v15
/// design §3): `dgxer:<release>` for a release build, whose version is a release tag (`v1.5`, `v1.5.1`), else
/// `dgxer:dev`, the tag `tools/build-image.sh` gives a development build.
pub fn default_image(version: &str) -> String {
    let v = version.strip_prefix('v').unwrap_or("");
    let parts: Vec<&str> = v.split('.').collect();
    let release = version.starts_with('v') && (2..=3).contains(&parts.len()) && parts.iter().all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()));
    if release { format!("dgxer:{version}") } else { "dgxer:dev".into() }
}

/// The image a container stage uses: `--image`, else the recipe's `container.image`, else [`default_image`].
pub fn image_ref(r: &Resolved, flag: Option<&str>, version: &str) -> String {
    flag.map(str::to_string).or_else(|| r.str("container", "image").filter(|v| !v.is_empty()).map(str::to_string)).unwrap_or_else(|| default_image(version))
}

/// Where the release image holds a model's binaries: `/opt/dgxer/<family>/<name>` (dgx-serve-cuda, dgx-weights,
/// dgx-serve).
pub fn image_bin(family: &str, name: &str) -> String {
    format!("/opt/dgxer/{family}/{name}")
}

/// The io_uring seccomp profile the server container runs under (docker/seccomp-io-uring.json), built into dgxer so
/// a start needs no source tree; `dgxer start` writes it to [`seccomp_path`] before each container start.
pub const SECCOMP_JSON: &str = include_str!("../../../docker/seccomp-io-uring.json");

/// `${XDG_STATE_HOME:-~/.local/state}/dgxer/seccomp-io-uring.json`.
pub fn seccomp_path(env: &dyn Fn(&str) -> Option<String>) -> Result<PathBuf> {
    let base = match env("XDG_STATE_HOME").filter(|v| v.starts_with('/')) {
        Some(d) => PathBuf::from(d),
        None => PathBuf::from(env("HOME").ok_or_else(|| anyhow!("HOME is not set"))?).join(".local/state"),
    };
    Ok(base.join("dgxer/seccomp-io-uring.json"))
}

/// The calling process's real uid and gid (from /proc/self/status), which the server container runs as: a key file
/// of mode 0600 and the Hugging Face cache stay readable, and nothing in the container runs as root.
pub fn caller_ids() -> Result<(u32, u32)> {
    let s = std::fs::read_to_string("/proc/self/status")?;
    let id = |k: &str| -> Result<u32> {
        let l = s.lines().find(|l| l.starts_with(k)).ok_or_else(|| anyhow!("/proc/self/status has no {k} line"))?;
        Ok(l.split_whitespace().nth(1).ok_or_else(|| anyhow!("/proc/self/status: {l}"))?.parse()?)
    };
    Ok((id("Uid:")?, id("Gid:")?))
}

/// The label `tools/build-image.sh` writes for a model's build fingerprint (crates/cli lock.rs, without a source
/// commit): `dgxer.recipe.<family>.build_fp`.
pub fn build_fp_label(family: &str) -> String {
    format!("dgxer.recipe.{family}.build_fp")
}

/// The container backend refuses an image whose build fingerprint for the recipe's model differs from the recipe's
/// (the v1.2 CLI design): the image was built from other build settings. `labels` are the image's labels; `want` is the recipe's build fingerprint.
pub fn check_image_labels(labels: &BTreeMap<String, String>, image: &str, family: &str, want: &str) -> Result<()> {
    let key = build_fp_label(family);
    match labels.get(&key) {
        Some(v) if v == want => Ok(()),
        Some(v) => bail!(
            "image {image} was built with other build settings for {family} ({key} {}, the recipe's {}): rebuild it with \
             dgxer build --backend container",
            &v[..v.len().min(12)],
            &want[..want.len().min(12)]
        ),
        None => bail!(
            "image {image} has no {key} label: it holds no {family} build from dgxer build --backend container (models: {})",
            labels.get("dgxer.model.families").map(String::as_str).unwrap_or("none named")
        ),
    }
}

/// The container name: `dgxer-<family>`, as in the README.
pub fn container_name(family: &str) -> String {
    format!("dgxer-{family}")
}

/// The build command: the release image (every model in one, tools/build-image.sh) for the container backend, the
/// serve binary for native.
pub fn build_plan(r: &Resolved, backend: Backend, image: &str) -> Result<Cmd> {
    let family = r.family()?.to_string();
    Ok(match backend {
        Backend::Container => Cmd { env: vec![("TAG".into(), image.to_string())], argv: vec!["tools/build-image.sh".into()] },
        Backend::Native => Cmd {
            env: vec![("DGX_MODEL".into(), family)],
            argv: ["cargo", "build", "--release", "-p", "dgx-serving", "--bin", "dgx-serve-cuda"].map(String::from).to_vec(),
        },
    })
}

/// The prepare command, as the README writes it: `--checkpoint` only when it is not the default `fp4local`,
/// `--dense` only for bf16, `--revision` only when the recipe names another revision than the newest accepted one
/// (without it, the script takes the revision the weights directory was prepared from, else the newest one in the Hub
/// cache).
pub fn prepare_plan(r: &Resolved, ctx: &Context, image: &str) -> Result<Cmd> {
    r.family()?;
    let mut argv = vec!["tools/prepare-weights.sh".to_string()];
    let checkpoint = r.str("prepare", "checkpoint").unwrap_or("fp4local");
    if checkpoint != "fp4local" {
        argv.extend(["--checkpoint".into(), checkpoint.into()]);
    }
    if r.str("prepare", "dense") == Some("bf16") {
        argv.extend(["--dense".into(), "bf16".into()]);
    }
    let rev = r.str("model", "revision").unwrap_or("");
    if revision_group(rev).is_none_or(|g| g[0].1 != rev) {
        argv.extend(["--revision".into(), rev.into()]);
    }
    argv.extend(["--image".into(), image.to_string(), "--out".into(), out_dir(r, ctx)?.display().to_string()]);
    Ok(Cmd { env: vec![], argv })
}

/// A start plan: the serve config file's path and text, and the command.
#[derive(Debug, Clone)]
pub struct StartPlan {
    pub serve_toml_path: PathBuf,
    pub serve_toml: String,
    pub cmd: Cmd,
    /// `weights.env` was found and read (a dry run without it shows placeholders).
    pub weights_env_read: bool,
    /// Container backend: the same container with the GPU hidden (runc), not detached and removed after, running the
    /// server's `--print-config`: it checks every setting with the image's own binary before the real start.
    pub check: Option<Cmd>,
    /// Container backend: where the start writes the seccomp profile ([`SECCOMP_JSON`]) before it runs `cmd`.
    pub seccomp: Option<PathBuf>,
}

fn canonical_or(p: &str) -> String {
    std::fs::canonicalize(p).map(|c| c.display().to_string()).unwrap_or_else(|_| p.to_string())
}

/// The start plan for `backend`. `weights_env` is the parsed `<prepare.out>/weights.env`, or None to show
/// placeholders (dry run before the prepare step).
pub fn start_plan(r: &Resolved, ctx: &Context, backend: Backend, weights_env: Option<&BTreeMap<String, String>>, image: &str) -> Result<StartPlan> {
    let family = r.family()?.to_string();
    let out = out_dir(r, ctx)?;
    let placeholder = |k: &str| format!("<{k} from weights.env>");
    let we = |k: &str| -> Option<String> {
        match weights_env {
            Some(m) => m.get(k).cloned().filter(|v| !v.is_empty()),
            None => Some(placeholder(k)),
        }
    };
    // The revision the weights were prepared from, which the pack's header names too: any revision the recipe accepts.
    let mut model_rev = r.str("model", "revision").unwrap_or("").to_string();
    if let Some(m) = weights_env {
        let have = m.get("MODEL_REV").map(String::as_str).unwrap_or("");
        if !r.accepts_revision(have) {
            let want: Vec<String> = r.accepted_revisions().into_iter().map(|(_, v)| v).collect();
            bail!(
                "{}/weights.env is for revision {have:?}, the recipe needs {}: run the prepare step for this recipe",
                out.display(),
                want.join(" or ")
            );
        }
        model_rev = have.to_string();
        let dense = m.get("DENSE_PRECISION").map(String::as_str).filter(|v| !v.is_empty()).unwrap_or("fp8");
        let want = r.str("prepare", "dense").unwrap_or("fp8");
        if dense != want {
            bail!("{}/weights.env is a {dense} pack, the recipe needs {want}: run the prepare step for this recipe", out.display());
        }
    }
    let model_host = we("MODEL_HOST").ok_or_else(|| anyhow!("weights.env has no MODEL_HOST"))?;
    let packed = we("PACKED").ok_or_else(|| anyhow!("weights.env has no PACKED"))?;
    let tokenizer = we("TOKENIZER");
    let template = we("CHAT_TEMPLATE");
    let ple_rows = we("DGX_PLE_ROWS");

    // The recipe's own [serve] keys, paths expanded.
    let mut pairs: Vec<(String, Value)> = Vec::new();
    let mut key_file: Option<String> = None;
    for (k, v) in r.serve() {
        let v = match (PATH_KEYS.contains(&k), v) {
            (true, Value::String(s)) => Value::String(expand_path(s, ctx.env)?),
            _ => v.clone(),
        };
        if k == "api_key_file" {
            // An empty value means no key, as `unset` does.
            key_file = v.as_str().filter(|s| !s.is_empty()).map(String::from);
            continue;
        }
        pairs.push((k.to_string(), v));
    }
    let set = |pairs: &mut Vec<(String, Value)>, k: &str, v: String| {
        if !pairs.iter().any(|(pk, _)| pk == k) {
            pairs.push((k.to_string(), Value::String(v)));
        }
    };
    let serve_toml_path = out.join(format!("{}.serve.toml", r.name));
    let header = format!(
        "Serve settings of recipe {} ({} backend), written by dgxer. dgxer rewrites this file on every start.",
        r.name,
        if backend == Backend::Container { "container" } else { "native" }
    );
    let mut check = None;
    let mut seccomp_file = None;
    let cmd = match backend {
        Backend::Container => {
            let (pack_dir, pack_name) = if weights_env.is_some() {
                let dir = Path::new(&packed).parent().map(|p| p.display().to_string()).unwrap_or_else(|| ".".into());
                let name = Path::new(&packed).file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
                (dir, name)
            } else {
                ("<directory of PACKED from weights.env>".to_string(), "<file name of PACKED from weights.env>".to_string())
            };
            set(&mut pairs, "checkpoint", format!("{C_HFREPO}/snapshots/{model_rev}"));
            set(&mut pairs, "packed", format!("{C_PACKED}/{pack_name}"));
            if let Some(p) = &ple_rows {
                set(&mut pairs, "ple_rows", p.clone());
            }
            let seccomp = seccomp_path(ctx.env)?;
            let (uid, gid) = caller_ids()?;
            // Hardened: a read-only root (a small tmpfs for /tmp, HOME there), no capabilities, no new
            // privileges, the caller's uid:gid. The label lets stop and status check a recorded container is dgxer's.
            // The host's network (the server binds 127.0.0.1 by default, so it is host-local), but its own IPC namespace:
            // the server is one process that uses no shared memory or CUDA IPC (v1.5 dropped --ipc host; both models serve without it).
            // --init: docker's init is PID 1 and forwards SIGTERM. The server has no SIGTERM handler, and the kernel drops an
            // unhandled SIGTERM to a PID namespace's init, so without it `docker stop` waits its whole timeout and then
            // kills (measured: 5.10 s for -t 5 without --init, 0.08 s with it, under the seccomp profile).
            let mut argv: Vec<String> = [
                "--name", &container_name(&family), "--label", &format!("dgxer.run={family}"), "--restart", "no", "--init", "--network",
                "host", "--ulimit", "memlock=-1:-1", "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,size=64m",
                "-e", "HOME=/tmp", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", &format!("{uid}:{gid}"),
                "--security-opt", &format!("seccomp={}", seccomp.display()), "-v", &format!("{model_host}:{C_HFREPO}:ro"), "-v",
                &format!("{pack_dir}:{C_PACKED}:ro"), "--entrypoint", &image_bin(&family, "dgx-serve-cuda"),
            ]
            .map(String::from)
            .to_vec();
            seccomp_file = Some(seccomp);
            if let Some(t) = &tokenizer {
                argv.extend(["-v".into(), format!("{}:{C_TOKENIZER}:ro", canonical_or(t))]);
                set(&mut pairs, "tokenizer", C_TOKENIZER.into());
            }
            if let Some(t) = &template {
                argv.extend(["-v".into(), format!("{}:{C_TEMPLATE}:ro", canonical_or(t))]);
                set(&mut pairs, "chat_template", C_TEMPLATE.into());
            }
            if let Some(k) = &key_file {
                let p = Path::new(k);
                let dir = p.parent().map(|d| canonical_or(&d.display().to_string())).unwrap_or_else(|| ".".into());
                let name = p.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
                argv.extend(["-v".into(), format!("{dir}/{name}:{C_API_KEY}:ro")]);
                pairs.push(("api_key_file".into(), Value::String(C_API_KEY.into())));
            }
            argv.extend(["-v".into(), format!("{}:{C_SERVE_TOML}:ro", serve_toml_path.display()), image.to_string(), "--config".into(), C_SERVE_TOML.into()]);
            let mut c = vec!["docker".to_string(), "run".into(), "--rm".into(), "--runtime".into(), "runc".into(), "-e".into(), "NVIDIA_VISIBLE_DEVICES=void".into()];
            // The check has no name or run label of its own (a running server of the recipe may hold the name).
            c.extend(argv[4..].iter().cloned());
            c.push("--print-config".into());
            check = Some(Cmd { env: vec![], argv: c });
            let mut run = vec!["docker".to_string(), "run".into(), "-d".into(), "--gpus".into(), "all".into()];
            run.extend(argv);
            Cmd { env: vec![], argv: run }
        }
        Backend::Native => {
            set(&mut pairs, "checkpoint", format!("{model_host}/snapshots/{model_rev}"));
            set(&mut pairs, "packed", packed.clone());
            if let Some(p) = &ple_rows {
                // weights.env writes the PLE rows path as the container sees it, beside the pack.
                let host = p.strip_prefix(&format!("{C_PACKED}/")).map(|rest| {
                    Path::new(&packed).parent().map(|d| d.join(rest).display().to_string()).unwrap_or_else(|| rest.to_string())
                });
                set(&mut pairs, "ple_rows", host.unwrap_or_else(|| p.clone()));
            }
            if let Some(t) = &tokenizer {
                set(&mut pairs, "tokenizer", t.clone());
            }
            if let Some(t) = &template {
                set(&mut pairs, "chat_template", t.clone());
            }
            if let Some(k) = &key_file {
                pairs.push(("api_key_file".into(), Value::String(k.clone())));
            }
            let bin = ctx.serve_bin.clone().unwrap_or_else(|| PathBuf::from(format!("dgx-serve-cuda-{family}")));
            Cmd { env: vec![], argv: vec![bin.display().to_string(), "--config".into(), serve_toml_path.display().to_string()] }
        }
    };
    let serve_toml = serve_file(&pairs, &header)?;
    Ok(StartPlan { serve_toml_path, serve_toml, cmd, weights_env_read: weights_env.is_some(), check, seccomp: seccomp_file })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Store;

    fn env(k: &str) -> Option<String> {
        match k {
            "HOME" => Some("/usr/u".into()),
            "XDG_CONFIG_HOME" => Some("/cfg".into()),
            _ => None,
        }
    }

    #[test]
    fn expands_home_and_xdg() {
        assert_eq!(expand_path("~/.config/dgxer/api-key", &env).unwrap(), "/usr/u/.config/dgxer/api-key");
        assert_eq!(expand_path("${XDG_CONFIG_HOME}/k", &env).unwrap(), "/cfg/k");
        assert_eq!(expand_path("${XDG_DATA_HOME}/w", &env).unwrap(), "/usr/u/.local/share/w");
        assert_eq!(expand_path("/data/w", &env).unwrap(), "/data/w");
        assert!(expand_path("${OTHER}/w", &env).is_err());
    }

    #[test]
    fn serve_file_quotes_and_escapes() {
        let pairs = vec![
            ("host".to_string(), Value::String("a\"b\\c".into())),
            ("lanes".to_string(), Value::Integer(8)),
            ("copy".to_string(), Value::Boolean(true)),
            ("ratio".to_string(), Value::Float(2.0)),
        ];
        let t = serve_file(&pairs, "h").unwrap();
        assert_eq!(t, "# h\nhost = \"a\\\"b\\\\c\"\nlanes = 8\ncopy = true\nratio = 2.0\n");
    }

    #[test]
    fn weights_env_parses_quotes_and_empties() {
        let m = parse_weights_env("# c\nMODEL_HOST=/h\nPACKED=\"/p/x.dgxw\"\nDGX_PLE_ROWS=\nTOKENIZER='/t'\n").unwrap();
        assert_eq!(m["MODEL_HOST"], "/h");
        assert_eq!(m["PACKED"], "/p/x.dgxw");
        assert_eq!(m["DGX_PLE_ROWS"], "");
        assert_eq!(m["TOKENIZER"], "/t");
    }

    #[test]
    fn container_plan_maps_paths() {
        let s = Store::load(None).unwrap();
        let r = s.resolve("qwen4").unwrap();
        let ctx = Context { repo: PathBuf::from("/repo"), env: &env, serve_bin: None };
        let we = parse_weights_env(
            "MODEL_HOST=/hub/models--nvidia--Qwen4-35B-NVFP4\nMODEL_REV=8e5a3e908c39c939720386f56dccabdcc4da79d1\n\
             PACKED=/w/pack/q.dgxw\nDGX_PLE_ROWS=\nTOKENIZER=/w/tok/tokenizer.json\nCHAT_TEMPLATE=/hub/t.jinja\nDENSE_PRECISION=\n",
        )
        .unwrap();
        let p = start_plan(&r, &ctx, Backend::Container, Some(&we), "dgxer:dev").unwrap();
        let line = p.cmd.shell();
        assert!(line.contains("-v /hub/models--nvidia--Qwen4-35B-NVFP4:/hfrepo:ro"), "{line}");
        assert!(line.contains("-v /w/pack:/packed:ro"), "{line}");
        assert!(line.contains("dgxer:dev --config /etc/dgxer/serve.toml"), "{line}");
        assert!(line.starts_with("docker run -d --gpus all --name dgxer-qwen4 --label dgxer.run=qwen4 "), "{line}");
        // Hardened: read-only root with a /tmp tmpfs, no capabilities, no new privileges, the caller's uid:gid.
        let (uid, gid) = caller_ids().unwrap();
        for f in [
            "--read-only --tmpfs /tmp:rw,nosuid,nodev,size=64m -e HOME=/tmp".to_string(),
            "--cap-drop ALL".into(),
            "--security-opt no-new-privileges".into(),
            format!("--user {uid}:{gid}"),
            "--security-opt seccomp=/usr/u/.local/state/dgxer/seccomp-io-uring.json".into(),
            "--entrypoint /opt/dgxer/qwen4/dgx-serve-cuda".into(),
        ] {
            assert!(line.contains(&f), "{f}: {line}");
        }
        assert!(line.contains(" --network host ") && !line.contains("--ipc"), "host network, own IPC namespace: {line}");
        // docker's init as PID 1, so `dgxer stop` (docker stop) ends the server at once instead of after its timeout.
        assert!(line.contains(" --restart no --init --network host "), "--init: {line}");
        assert_eq!(p.seccomp, Some(PathBuf::from("/usr/u/.local/state/dgxer/seccomp-io-uring.json")));
        // The check: the same container without the GPU (runc), removed after, printing the settings.
        let c = p.check.as_ref().unwrap().shell();
        assert!(c.starts_with("docker run --rm --runtime runc -e NVIDIA_VISIBLE_DEVICES=void --restart no "), "{c}");
        assert!(c.ends_with("dgxer:dev --config /etc/dgxer/serve.toml --print-config"), "{c}");
        assert!(!c.contains("--gpus") && !c.contains("--name") && !c.contains("dgxer.run"), "{c}");
        assert_eq!(c.split(" --rm --runtime runc -e NVIDIA_VISIBLE_DEVICES=void ").nth(1).unwrap().trim_end_matches(" --print-config"),
                   line.split(" --label dgxer.run=qwen4 ").nth(1).unwrap());
        assert!(line.contains("/usr/u/.config/dgxer/api-key:/run/dgxer/api-key:ro"), "{line}");
        assert!(p.serve_toml.contains("checkpoint = \"/hfrepo/snapshots/8e5a3e908c39c939720386f56dccabdcc4da79d1\"\n"));
        assert!(p.serve_toml.contains("packed = \"/packed/q.dgxw\"\n"));
        assert!(p.serve_toml.contains("api_key_file = \"/run/dgxer/api-key\"\n"));
        assert!(!p.serve_toml.contains("ple_rows"));
        assert_eq!(p.serve_toml_path, PathBuf::from("/data/dgxer-weights-qwen4/qwen4.serve.toml"));

        let mut bad = we.clone();
        bad.insert("DENSE_PRECISION".into(), "bf16".into());
        assert!(start_plan(&r, &ctx, Backend::Container, Some(&bad), "dgxer:dev").unwrap_err().to_string().contains("bf16 pack"));
        let mut bad = we.clone();
        bad.insert("MODEL_REV".into(), "0".repeat(40));
        assert!(start_plan(&r, &ctx, Backend::Container, Some(&bad), "dgxer:dev").unwrap_err().to_string().contains("revision"));
        // Weights of another checkpoint are refused although their revision is an accepted one elsewhere.
        bad.insert("MODEL_REV".into(), "fffdb878884da620f04712f9f7c787ef8c5cd546".into());
        assert!(start_plan(&r, &ctx, Backend::Container, Some(&bad), "dgxer:dev").unwrap_err().to_string().contains("revision"));
        // Weights prepared from the recipe's own revision start too, and the server is given that snapshot.
        let mut newer = we.clone();
        newer.insert("MODEL_REV".into(), r.str("model", "revision").unwrap().into());
        let q = start_plan(&r, &ctx, Backend::Container, Some(&newer), "dgxer:dev").unwrap();
        assert!(q.serve_toml.contains("checkpoint = \"/hfrepo/snapshots/00b1f612ea8c24739c2fc38d010d92ce54349e22\"\n"), "{}", q.serve_toml);

        let p = start_plan(&r, &ctx, Backend::Container, None, "img:x").unwrap();
        assert!(p.cmd.shell().contains("'<directory of PACKED from weights.env>:/packed:ro'"), "{}", p.cmd.shell());
        assert!(p.serve_toml.contains("packed = \"/packed/<file name of PACKED from weights.env>\"\n"), "{}", p.serve_toml);
    }

    #[test]
    fn native_plan_uses_host_paths() {
        let s = Store::load(None).unwrap();
        let r = s.resolve("qwen38").unwrap();
        let ctx = Context { repo: PathBuf::from("/repo"), env: &env, serve_bin: Some(PathBuf::from("/bin/serve")) };
        let we = parse_weights_env(
            "MODEL_HOST=/w/decoded\nMODEL_REV=b9ce18a6887e18c089fdea8509a33e63429a3300\nPACKED=/w/pack/q.dgxw\n\
             DGX_PLE_ROWS=/packed/rows.bin\nTOKENIZER=\nCHAT_TEMPLATE=\nDENSE_PRECISION=\n",
        )
        .unwrap();
        let p = start_plan(&r, &ctx, Backend::Native, Some(&we), "dgxer:dev").unwrap();
        assert!(p.check.is_none() && p.seccomp.is_none());
        assert_eq!(p.cmd.argv, vec!["/bin/serve", "--config", "/data/dgxer-weights/qwen38.serve.toml"]);
        assert!(p.serve_toml.contains("ple_rows = \"/w/pack/rows.bin\"\n"), "{}", p.serve_toml);
        assert!(p.serve_toml.contains("checkpoint = \"/w/decoded/snapshots/b9ce18a6887e18c089fdea8509a33e63429a3300\"\n"));
        assert!(p.serve_toml.contains("lane_cap = \"off\"\n"));
        assert!(!p.serve_toml.contains("tokenizer"));
    }

    #[test]
    fn prepare_plan_matches_readme_form() {
        let s = Store::load(None).unwrap();
        let ctx = Context { repo: PathBuf::from("/repo"), env: &env, serve_bin: None };
        let q38 = prepare_plan(&s.resolve("qwen38").unwrap(), &ctx, "dgxer:dev").unwrap();
        assert_eq!(q38.shell(), "tools/prepare-weights.sh --image dgxer:dev --out /data/dgxer-weights");
        let bf = prepare_plan(&s.resolve("qwen4-bf16").unwrap(), &ctx, "dgxer:dev").unwrap();
        assert_eq!(
            bf.shell(),
            "tools/prepare-weights.sh --checkpoint qwen4 --dense bf16 --image dgxer:dev --out /data/dgxer-weights-qwen4-bf16"
        );
        // A recipe pinned to an earlier revision prepares that one.
        let mut old = s.resolve("qwen4").unwrap();
        old.set("model.revision=8e5a3e908c39c939720386f56dccabdcc4da79d1").unwrap();
        assert_eq!(
            prepare_plan(&old, &ctx, "dgxer:dev").unwrap().shell(),
            "tools/prepare-weights.sh --checkpoint qwen4 --revision 8e5a3e908c39c939720386f56dccabdcc4da79d1 --image dgxer:dev \
             --out /data/dgxer-weights-qwen4"
        );
    }

    /// The image's build fingerprint label must equal the recipe's: a missing or different value is refused.
    #[test]
    fn image_labels_gate_the_build_fingerprint() {
        let fp = "a".repeat(64);
        let mut l = BTreeMap::new();
        l.insert("dgxer.model.families".to_string(), "qwen4,qwen38".to_string());
        l.insert(build_fp_label("qwen4"), fp.clone());
        assert!(check_image_labels(&l, "dgxer:dev", "qwen4", &fp).is_ok());
        let e = check_image_labels(&l, "dgxer:dev", "qwen4", &"b".repeat(64)).unwrap_err().to_string();
        assert!(e.contains("other build settings") && e.contains("dgxer build --backend container"), "{e}");
        let e = check_image_labels(&l, "dgxer:dev", "qwen38", &fp).unwrap_err().to_string();
        assert!(e.contains("no dgxer.recipe.qwen38.build_fp label") && e.contains("models: qwen4,qwen38"), "{e}");
    }

    /// qwen4-bf16 runs from the qwen4 build in the image, so its build fingerprint must equal qwen4's.
    #[test]
    fn a_recipe_shares_its_models_build_fingerprint() {
        let s = Store::load(None).unwrap();
        let fp = |n: &str| crate::lock::fingerprint(&s.resolve(n).unwrap(), "build", &[]);
        assert_eq!(fp("qwen4-bf16"), fp("qwen4"));
        assert_eq!(fp("qwen4-1m"), fp("qwen4"));
        assert_ne!(fp("qwen4"), fp("qwen38"));
    }

    #[test]
    fn default_image_follows_the_release_tag() {
        assert_eq!(default_image("v1.5"), "dgxer:v1.5");
        assert_eq!(default_image("v1.5.1"), "dgxer:v1.5.1");
        for dev in ["v1.4-3-gabc1234", "v1.4-dirty", "abc1234", "dev", "v1", "v1..2", "1.5"] {
            assert_eq!(default_image(dev), "dgxer:dev", "{dev}");
        }
        let s = Store::load(None).unwrap();
        let r = s.resolve("qwen4").unwrap();
        assert_eq!(image_ref(&r, None, "v1.5"), "dgxer:v1.5");
        assert_eq!(image_ref(&r, Some("ghcr.io/x/dgxer:v1.5"), "v1.5"), "ghcr.io/x/dgxer:v1.5");
        let mut r = s.resolve("qwen4").unwrap();
        r.set("container.image=dgxer:mine").unwrap();
        assert_eq!(image_ref(&r, None, "v1.5"), "dgxer:mine");
    }

    /// The start-time check compares the image's build_fp label, which tools/build-image.sh takes from `dgxer recipe
    /// lock --out` (no source commit), with this fingerprint: the two must be the same computation.
    #[test]
    fn the_label_fingerprint_is_the_lock_files() {
        let s = Store::load(None).unwrap();
        for n in ["qwen4", "qwen38", "qwen4-bf16"] {
            let r = s.resolve(n).unwrap();
            let lock = crate::lock::lock_text(&r, &crate::lock::Inputs::default()).unwrap();
            let fp = crate::lock::fingerprint(&r, "build", &[]);
            assert!(lock.contains(&format!("build = \"{fp}\"\n")), "{n}: {lock}");
        }
    }
}
