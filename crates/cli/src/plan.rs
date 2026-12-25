//! What a resolved recipe runs: the build, prepare and start commands, and the serve config file. `--dry-run`
//! prints these; nothing here starts a process.
//!
//! The start plan reads `<prepare.out>/weights.env`, which `tools/prepare-weights.sh` writes, for the paths only
//! the prepare step knows (the checkpoint directory, the pack, the PLE rows, the tokenizer and the chat template).
//! The container backend mounts what it needs and writes container paths into the serve config file, as
//! `tools/serve-engine.sh` does with its command-line flags.

use crate::recipe::{Origin, Resolved, revision_group};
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
    /// What a folder offers for prepared weights ([`look_at`]; tests give their own answers).
    pub look: &'a dyn Fn(&Path) -> Folder,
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

/// What a folder offers as the place for prepared weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Folder {
    /// It holds prepared weights.
    Ready,
    /// It holds an unfinished preparation that this user can go on with.
    Started,
    /// It holds neither, and this user can create or write it.
    Free,
    /// It holds no prepared weights, and this user cannot write it.
    Closed,
}

/// [`Folder`] of `dir` on this host. It creates nothing: status, doctor and the dry runs ask too.
pub fn look_at(dir: &Path) -> Folder {
    if dir.join("weights.env").is_file() {
        return Folder::Ready;
    }
    match (dir.ancestors().find(|p| p.exists()).is_some_and(can_write), dir.join("prepare").is_dir()) {
        (true, true) => Folder::Started,
        (true, false) => Folder::Free,
        (false, _) => Folder::Closed,
    }
}

/// Whether this user can create entries in the directory `dir`.
pub fn can_write(dir: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt as _;
    let Ok(c) = std::ffi::CString::new(dir.as_os_str().as_bytes()) else { return false };
    // SAFETY: `c` is a NUL-terminated string that lives until the call returns.
    dir.is_dir() && unsafe { libc::access(c.as_ptr(), libc::W_OK | libc::X_OK) == 0 }
}

/// The prepared-weights directory of a recipe, and why it is another one than the recipe names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutDir {
    pub path: PathBuf,
    pub why: Option<String>,
}

/// Where a recipe's prepared weights are, or go. A `prepare.out` from `--set` or a user's recipe is used as it is. The
/// built-in recipes name a folder under `/data`, which many users cannot write. Prepared weights there are used. Else,
/// when a preparation was begun in the home folder, or this user cannot write under `/data`, it is the folder of the same
/// name in `${XDG_DATA_HOME:-~/.local/share}`. That is beside install.sh's own `~/.local/share/dgxer`, not in it: an uninstall
/// removes that directory. The recipe's value stays as it is, so the choice changes no fingerprint.
pub fn out_choice(r: &Resolved, ctx: &Context) -> Result<OutDir> {
    let (value, origin) = r.tables.get("prepare").and_then(|t| t.get("out")).ok_or_else(|| anyhow!("recipe {}: prepare.out is not set", r.name))?;
    let out = value.as_str().ok_or_else(|| anyhow!("recipe {}: prepare.out is not a string", r.name))?;
    // Absolute, from the caller's working directory: the prepare step runs in the source tree, start reads from here.
    let named = std::path::absolute(expand_path(out, ctx.env)?)?;
    let built_in = matches!(origin, Origin::Recipe { from, .. } if from == "built-in");
    let data = (ctx.env)("XDG_DATA_HOME")
        .filter(|d| d.starts_with('/'))
        .or_else(|| (ctx.env)("HOME").filter(|h| h.starts_with('/')).map(|h| format!("{h}/.local/share")));
    let (true, Some(data), Some(name)) = (built_in, data, named.file_name()) else { return Ok(OutDir { path: named, why: None }) };
    let home = Path::new(&data).join(name);
    let why = match ((ctx.look)(&named), (ctx.look)(&home)) {
        (Folder::Free | Folder::Started, Folder::Ready | Folder::Started) => format!("a preparation is there, and {} holds no finished one", named.display()),
        (Folder::Closed, _) => format!("{} holds no prepared weights and this user cannot write there", named.display()),
        _ => return Ok(OutDir { path: named, why: None }),
    };
    Ok(OutDir { path: home, why: Some(why) })
}

/// The prepared-weights directory ([`out_choice`]).
pub fn out_dir(r: &Resolved, ctx: &Context) -> Result<PathBuf> {
    Ok(out_choice(r, ctx)?.path)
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

/// The image a container stage uses: `--image`, else the recipe's `container.image`, else `installed` (the image of the
/// container install this dgxer belongs to), else [`default_image`].
pub fn image_ref(r: &Resolved, flag: Option<&str>, installed: Option<&str>, version: &str) -> String {
    let recipe = r.str("container", "image").filter(|v| !v.is_empty());
    flag.or(recipe).or(installed).map(str::to_string).unwrap_or_else(|| default_image(version))
}

/// The backend of a command: `--backend`, else the recipe's `container.backend`, else what this dgxer was installed as:
/// the container for a container install, native for a source install or a source tree.
pub fn backend_for(flag: Option<Backend>, r: &Resolved, container_install: bool) -> Backend {
    flag.unwrap_or_else(|| match r.str("container", "backend") {
        Some("container") => Backend::Container,
        Some("native") => Backend::Native,
        _ if container_install => Backend::Container,
        _ => Backend::Native,
    })
}

/// The repository of the published release images.
pub const IMAGE_REPO: &str = "ghcr.io/salient-data/dgxer";

/// The terms that stand beside every pull of a published image; install.sh shows the same text.
pub const PULL_NOTICE: &str = "\
Salient Data licenses its DGXER contributions under Apache-2.0. By using the NVIDIA components, you agree to the
NVIDIA container license (https://developer.download.nvidia.com/licenses/NVIDIA_Deep_Learning_Container_License.pdf) and
applicable CUDA terms (https://docs.nvidia.com/cuda/archive/13.0.3/eula/index.html). Run NVIDIA proprietary software only
on systems with NVIDIA GPUs. Other components retain their own licenses. See /opt/dgxer/THIRD_PARTY_NOTICES.md and
/opt/dgxer/SOURCES for details.";

/// True for a published release image, named by tag or by digest.
pub fn is_published(image: &str) -> bool {
    image.strip_prefix(IMAGE_REPO).is_some_and(|rest| rest.starts_with(':') || rest.starts_with('@'))
}

/// How to get an image that is not on this host.
pub fn how_to_get(image: &str) -> String {
    if image.starts_with("dgxer:") {
        "build it (dgxer build --backend container) or pass --pull".into()
    } else {
        format!("get it with docker pull {image}, or pass --pull")
    }
}

/// `docker run` of an image's own program without the GPU, network or a writable root, as the caller, removed after.
/// `mounts` are `HOST:CONTAINER` files, read-only.
pub fn image_tool(image: &str, bin: &str, mounts: &[String], args: &[&str]) -> Result<Cmd> {
    let (uid, gid) = caller_ids()?;
    let mut argv: Vec<String> = [
        "docker", "run", "--rm", "--runtime", "runc", "-e", "NVIDIA_VISIBLE_DEVICES=void", "--network", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--user", &format!("{uid}:{gid}"),
    ]
    .map(String::from)
    .to_vec();
    for m in mounts {
        argv.extend(["-v".into(), format!("{m}:ro")]);
    }
    argv.extend(["--entrypoint".into(), bin.to_string(), image.to_string()]);
    argv.extend(args.iter().map(|a| a.to_string()));
    Ok(Cmd { env: vec![], argv })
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
/// cache), `--redo` when a step is to run again.
pub fn prepare_plan(r: &Resolved, ctx: &Context, image: &str, redo: Option<&str>) -> Result<Cmd> {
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
    if let Some(s) = redo {
        argv.extend(["--redo".into(), s.to_string()]);
    }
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

    /// A host on which this user can write every folder and none holds weights.
    fn free(_: &Path) -> Folder {
        Folder::Free
    }

    /// The folder each state of the two folders leads to, for a built-in recipe; and a named folder is never replaced.
    #[test]
    fn the_weights_folder_is_datas_or_the_homes() {
        use Folder::{Closed, Free, Ready, Started};
        const DATA: &str = "/data/dgxer-weights-qwen4";
        const HOME: &str = "/usr/u/.local/share/dgxer-weights-qwen4";
        let st = Store::load(None).unwrap();
        let choose = |r: &Resolved, data: Folder, home: Folder| {
            let look = move |p: &Path| if p.starts_with("/data") { data } else { home };
            out_choice(r, &Context { repo: PathBuf::from("/repo"), env: &env, serve_bin: None, look: &look }).unwrap()
        };
        let r = st.resolve("qwen4").unwrap();
        for (data, home, want) in [
            // Weights that an earlier release prepared in /data are found, whatever the home folder holds.
            (Ready, Free, DATA),
            (Ready, Started, DATA),
            (Ready, Ready, DATA),
            (Ready, Closed, DATA),
            (Started, Free, DATA),
            (Started, Closed, DATA),
            (Free, Free, DATA),
            (Free, Closed, DATA),
            // A preparation in the home folder is found again after /data became writable.
            (Free, Started, HOME),
            (Free, Ready, HOME),
            (Started, Started, HOME),
            (Started, Ready, HOME),
            (Closed, Free, HOME),
            (Closed, Started, HOME),
            (Closed, Ready, HOME),
            (Closed, Closed, HOME),
        ] {
            let o = choose(&r, data, home);
            assert_eq!(o.path, PathBuf::from(want), "{data:?} {home:?}");
            assert_eq!(o.why.is_some(), want == HOME, "{o:?}");
        }
        // Recipes that share weights share the folder, and each other recipe has its own.
        assert_eq!(choose(&st.resolve("qwen4-1m").unwrap(), Closed, Free).path, PathBuf::from(HOME));
        let mut homes: Vec<PathBuf> = ["qwen4", "qwen4-fp4local", "qwen4-bf16", "qwen38", "qwen38-nvfp4"].map(|n| choose(&st.resolve(n).unwrap(), Closed, Free).path).to_vec();
        homes.sort();
        homes.dedup();
        assert_eq!(homes.len(), 5, "{homes:?}");
        // install.sh --uninstall removes PREFIX/share/dgxer, by default ~/.local/share/dgxer: no weights in it.
        assert!(homes.iter().all(|h| !h.starts_with("/usr/u/.local/share/dgxer")), "{homes:?}");
        // The choice is not written into the recipe: the same prepare fingerprint for both folders.
        assert_eq!(r.str("prepare", "out"), Some(DATA));

        // --set, also with the recipe's own value, and a user's recipe.
        let mut set = r.clone();
        set.set(&format!("prepare.out={DATA}")).unwrap();
        assert_eq!(choose(&set, Closed, Ready), OutDir { path: DATA.into(), why: None });
        let file = |out: &str| crate::recipe::RecipeFile::parse(&format!("[recipe]\nname = \"mine\"\nextends = \"qwen4\"\n{out}"), "/cfg/dgxer/recipes/mine.toml", None).unwrap();
        let own = st.resolve_file(&file("[prepare]\nout = \"/mnt/w\"\n")).unwrap();
        assert_eq!(choose(&own, Closed, Ready), OutDir { path: "/mnt/w".into(), why: None });
        // A user's recipe that names no folder has the built-in one's.
        let inherits = st.resolve_file(&file("[serve]\nport = 8101\n")).unwrap();
        assert_eq!(choose(&inherits, Closed, Free).path, PathBuf::from(HOME));
        assert_eq!(choose(&inherits, Ready, Ready).path, PathBuf::from(DATA));
    }

    #[test]
    fn look_at_reads_the_folder_and_creates_nothing() {
        use std::os::unix::fs::PermissionsExt as _;
        let d = std::env::temp_dir().join(format!("dgxer-look-at-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let mode = |p: &Path, m: u32| std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
        // A folder that does not exist, two levels down.
        let w = d.join("data/w");
        assert_eq!(look_at(&w), Folder::Free);
        assert!(!d.join("data").exists());
        std::fs::create_dir_all(w.join("prepare")).unwrap();
        assert_eq!(look_at(&w), Folder::Started);
        // Root can write everywhere, so the closed cases need another user.
        if caller_ids().unwrap().0 != 0 {
            mode(&w, 0o555);
            assert_eq!(look_at(&w), Folder::Closed, "somebody else's unfinished preparation");
            mode(&d.join("data"), 0o555);
            assert_eq!(look_at(&d.join("data/other")), Folder::Closed);
            mode(&w, 0o755);
        }
        std::fs::write(w.join("weights.env"), "").unwrap();
        mode(&w, 0o555);
        assert_eq!(look_at(&w), Folder::Ready, "finished weights count without write access");
        mode(&w, 0o755);
        mode(&d.join("data"), 0o755);
        std::fs::write(d.join("file"), "").unwrap();
        assert_eq!(look_at(&d.join("file/w")), Folder::Closed);
        std::fs::remove_dir_all(&d).unwrap();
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
        let ctx = Context { repo: PathBuf::from("/repo"), env: &env, serve_bin: None, look: &free };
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
        let ctx = Context { repo: PathBuf::from("/repo"), env: &env, serve_bin: Some(PathBuf::from("/bin/serve")), look: &free };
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
        let ctx = Context { repo: PathBuf::from("/repo"), env: &env, serve_bin: None, look: &free };
        let q38 = prepare_plan(&s.resolve("qwen38").unwrap(), &ctx, "dgxer:dev", None).unwrap();
        assert_eq!(q38.shell(), "tools/prepare-weights.sh --image dgxer:dev --out /data/dgxer-weights");
        let redo = prepare_plan(&s.resolve("qwen38").unwrap(), &ctx, "dgxer:dev", Some("pack")).unwrap();
        assert_eq!(redo.shell(), "tools/prepare-weights.sh --image dgxer:dev --out /data/dgxer-weights --redo pack");
        let bf = prepare_plan(&s.resolve("qwen4-bf16").unwrap(), &ctx, "dgxer:dev", None).unwrap();
        assert_eq!(
            bf.shell(),
            "tools/prepare-weights.sh --checkpoint qwen4 --dense bf16 --image dgxer:dev --out /data/dgxer-weights-qwen4-bf16"
        );
        // A recipe pinned to an earlier revision prepares that one.
        let mut old = s.resolve("qwen4").unwrap();
        old.set("model.revision=8e5a3e908c39c939720386f56dccabdcc4da79d1").unwrap();
        assert_eq!(
            prepare_plan(&old, &ctx, "dgxer:dev", None).unwrap().shell(),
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
        assert_eq!(image_ref(&r, None, None, "v1.5"), "dgxer:v1.5");
        assert_eq!(image_ref(&r, Some("ghcr.io/x/dgxer:v1.5"), None, "v1.5"), "ghcr.io/x/dgxer:v1.5");
        // The order: --image, the recipe, the install's own image, the default.
        assert_eq!(image_ref(&r, None, Some("i@sha256:1"), "v1.5"), "i@sha256:1");
        let mut r = s.resolve("qwen4").unwrap();
        r.set("container.image=dgxer:mine").unwrap();
        assert_eq!(image_ref(&r, None, None, "v1.5"), "dgxer:mine");
        assert_eq!(image_ref(&r, None, Some("i@sha256:1"), "v1.5"), "dgxer:mine");
        assert_eq!(image_ref(&r, Some("dgxer:flag"), Some("i@sha256:1"), "v1.5"), "dgxer:flag");
    }

    #[test]
    fn the_backend_comes_from_the_flag_the_recipe_or_the_install() {
        let s = Store::load(None).unwrap();
        let mut r = s.resolve("qwen4").unwrap();
        assert_eq!(backend_for(None, &r, false), Backend::Native);
        assert_eq!(backend_for(None, &r, true), Backend::Container);
        assert_eq!(backend_for(Some(Backend::Native), &r, true), Backend::Native);
        r.set("container.backend=native").unwrap();
        assert_eq!(backend_for(None, &r, true), Backend::Native);
        r.set("container.backend=container").unwrap();
        assert_eq!(backend_for(None, &r, false), Backend::Container);
        assert_eq!(backend_for(Some(Backend::Native), &r, false), Backend::Native);
        assert!(r.set("container.backend=podman").is_err());
    }

    #[test]
    fn the_pull_notice_is_the_installers_and_stands_beside_published_images() {
        let sh = include_str!("../../../install.sh");
        assert!(sh.contains(PULL_NOTICE), "install.sh shows another notice");
        assert!(sh.contains(&format!("image_repo_default() {{ echo {IMAGE_REPO}; }}")));
        assert!(is_published("ghcr.io/salient-data/dgxer:v1.10") && is_published("ghcr.io/salient-data/dgxer@sha256:1"));
        assert!(!is_published("dgxer:dev") && !is_published("ghcr.io/salient-data/dgxer-other:v1"));
        assert!(how_to_get("dgxer:dev").starts_with("build it"));
        assert!(how_to_get("ghcr.io/x/y@sha256:1").starts_with("get it with docker pull ghcr.io/x/y@sha256:1"));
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
