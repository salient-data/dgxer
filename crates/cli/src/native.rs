//! The native backend at run time: where the source tree and the binaries are, the run records that `dgxer start`
//! writes and `dgxer stop` and `dgxer status` read, the health probe, and the host checks of `dgxer doctor`.
//!
//! A run record is `${XDG_STATE_HOME:-~/.local/state}/dgxer/run/<recipe's key>.json`: the server's pid, its executable,
//! the address it serves, its log and config file. `stop` and `status` act on a pid only while `/proc/<pid>/exe`
//! still names the recorded executable, so a pid the kernel has reused for another program is never signalled.

use crate::plan::Cmd;
use crate::settings;
use crate::store;
use anyhow::{Context as _, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// A dgxer source tree (the workspace manifest and the prepare script), or the release image's host files.
pub fn is_repo(dir: &Path) -> bool {
    (dir.join("Cargo.toml").is_file() || is_host_files(dir)) && dir.join("tools/prepare-weights.sh").is_file()
}

/// The files the release image gives the host (`/opt/dgxer/host`, tools/build-image.sh): this command and the prepare
/// script, laid out like a source tree. They serve the container backend; there is nothing to build.
pub fn is_host_files(dir: &Path) -> bool {
    dir.join("HOST_FILES").is_file()
}

/// The source tree the commands use, in order: `explicit` (`--repo`), the current directory when it is a dgxer source
/// tree, then the one beside the running `dgxer`: the installer's copy (`versions/<tag>/<family>/bin/dgxer` ->
/// `versions/<tag>/src`), or the image's host files (`<dir>/bin/dgxer` -> `<dir>`).
pub fn repo_root(explicit: Option<&Path>, cwd: &Path, exe: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if !is_repo(p) {
            bail!("{} is not a dgxer source tree (no Cargo.toml and tools/prepare-weights.sh)", p.display());
        }
        // Absolute: commands run with the tree as their working directory, so a relative path would resolve twice.
        return Ok(std::path::absolute(p)?);
    }
    if is_repo(cwd) {
        return Ok(cwd.to_path_buf());
    }
    if let Some(bin) = exe.and_then(|e| e.parent()) {
        for (dir, host) in [(bin.join("../../src"), false), (bin.join(".."), true)] {
            if is_repo(&dir) && is_host_files(&dir) == host {
                return Ok(std::fs::canonicalize(&dir).unwrap_or(dir));
            }
        }
    }
    bail!("no dgxer source tree: run from a checkout or pass --repo DIR (install.sh keeps one in ~/.local/share/dgxer/current/src)")
}

/// Where a native build of `family` goes: `<repo>/target-<family>`, one per model, because the kernels differ per
/// model and one shared target directory would rebuild them at every switch. `CARGO_TARGET_DIR` wins when set.
pub fn family_target(repo: &Path, family: &str, cargo_target_dir: Option<&str>) -> PathBuf {
    match cargo_target_dir.filter(|d| !d.is_empty()) {
        Some(d) => PathBuf::from(d),
        None => repo.join(format!("target-{family}")),
    }
}

/// The places a native build reads from or writes to, as the compiler sees them.
#[derive(Debug, Clone)]
pub struct BuildPaths {
    /// The source tree, the build's working directory.
    pub repo: PathBuf,
    /// `CARGO_TARGET_DIR`.
    pub target: PathBuf,
    /// Cargo's home (`$CARGO_HOME`, else `~/.cargo`): the registry sources of the dependencies.
    pub cargo_home: PathBuf,
    /// rustup's home (`$RUSTUP_HOME`, else `~/.rustup`): the toolchain.
    pub rustup_home: PathBuf,
}

impl BuildPaths {
    /// The paths of a build of `repo` into `target` under this environment, resolved the way the compiler will see
    /// them: the tree through symlinks (cargo runs in it, and the kernel's working directory has no symlinks).
    pub fn from_env(repo: &Path, target: &Path, env: impl Fn(&str) -> Option<String>) -> Result<Self> {
        let home = || env("HOME").filter(|h| !h.is_empty()).map(PathBuf::from).ok_or_else(|| anyhow!("HOME is not set"));
        let or_home = |k: &str, sub: &str| -> Result<PathBuf> {
            match env(k).filter(|v| !v.is_empty()) {
                Some(v) => Ok(PathBuf::from(v)),
                None => Ok(home()?.join(sub)),
            }
        };
        Ok(BuildPaths { repo: resolved(repo), target: resolved(target), cargo_home: or_home("CARGO_HOME", ".cargo")?, rustup_home: or_home("RUSTUP_HOME", ".rustup")? })
    }
}

/// `p` through symlinks; a path that does not exist yet keeps its last part and resolves its parent.
fn resolved(p: &Path) -> PathBuf {
    if let Ok(c) = std::fs::canonicalize(p) {
        return c;
    }
    match (p.parent().and_then(|d| std::fs::canonicalize(d).ok()), p.file_name()) {
        (Some(d), Some(n)) => d.join(n),
        _ => p.to_path_buf(),
    }
}

/// The RUSTFLAGS of a release build, mapping every build-machine path the binaries would otherwise hold to a
/// fixed prefix: Cargo's home to /cargo, rustup's to /rustup, the tree to /dgxer and the target to /dgxer/target. Two
/// checkouts at different places then build the same bytes, and no binary names the build machine's user or paths.
/// rustc applies the last prefix that matches, so the target, usually inside the tree, comes after it.
pub fn remap_rustflags(p: &BuildPaths) -> Result<String> {
    Ok(remaps(p)?.iter().map(|(from, to)| format!("--remap-path-prefix={from}={to}")).collect::<Vec<_>>().join(" "))
}

/// The same maps for the C and C++ code that build scripts compile with the `cc` crate (onig_sys's Oniguruma, for
/// one): gcc's `-ffile-prefix-map`, which also applies the last match.
pub fn remap_cflags(p: &BuildPaths) -> Result<String> {
    Ok(remaps(p)?.iter().map(|(from, to)| format!("-ffile-prefix-map={from}={to}")).collect::<Vec<_>>().join(" "))
}

/// The four maps, in order; a path holding whitespace is refused, as RUSTFLAGS and CFLAGS split on it.
fn remaps(p: &BuildPaths) -> Result<Vec<(String, &'static str)>> {
    let maps = [(&p.cargo_home, "/cargo"), (&p.rustup_home, "/rustup"), (&p.repo, "/dgxer"), (&p.target, "/dgxer/target")];
    let mut out = Vec::new();
    for (from, to) in maps {
        let s = from.display().to_string();
        if s.chars().any(char::is_whitespace) {
            bail!("{s} contains whitespace, which RUSTFLAGS cannot carry: build from paths without spaces");
        }
        out.push((s, to));
    }
    Ok(out)
}

/// The native build: the serve binary, then the packer that `dgxer prepare` runs. RUSTFLAGS, CFLAGS and CXXFLAGS are
/// set, not appended to, so the caller's own values cannot change the binaries (`CARGO_ENCODED_RUSTFLAGS` would win
/// over RUSTFLAGS; the caller refuses to build while it is set).
///
/// `image` (`dgxer build --image-binaries`, used by tools/build-image.sh) adds the two binaries the release image also
/// ships: the plain API server dgx-serve (its bytes differ per model) and the dgxer CLI itself. All of them
/// share one env, so every binary in the image comes from the same flags.
pub fn build_cmds(family: &str, p: &BuildPaths, image: bool) -> Result<Vec<Cmd>> {
    let cflags = remap_cflags(p)?;
    let env = vec![
        ("DGX_MODEL".to_string(), family.to_string()),
        ("CARGO_TARGET_DIR".to_string(), p.target.display().to_string()),
        ("RUSTFLAGS".to_string(), remap_rustflags(p)?),
        ("CFLAGS".to_string(), cflags.clone()),
        ("CXXFLAGS".to_string(), cflags),
    ];
    let cargo = |rest: &[&str]| Cmd { env: env.clone(), argv: ["cargo", "build", "--release", "--locked"].iter().chain(rest).map(|s| s.to_string()).collect() };
    let [kind, packer] = settings::packer_target(family);
    let mut cmds = vec![cargo(&["-p", "dgx-serving", "--bin", "dgx-serve-cuda"]), cargo(&["-p", settings::packer_package(family), kind, packer])];
    if image {
        cmds.push(cargo(&["-p", "dgx-server", "--bin", "dgx-serve"]));
        cmds.push(cargo(&["-p", "dgx-cli", "--bin", "dgxer"]));
    }
    Ok(cmds)
}

/// Where `build_cmds(family, .., image = true)` leaves each binary the release image ships, by its name in the image.
pub fn image_binaries(target: &Path, family: &str) -> [(&'static str, PathBuf); 4] {
    let r = target.join("release");
    [
        ("dgx-serve-cuda", r.join("dgx-serve-cuda")),
        ("dgx-weights", settings::Tool::Weights.built(target, family)),
        ("dgx-serve", r.join("dgx-serve")),
        ("dgxer", r.join("dgxer")),
    ]
}

/// The native prepare command: tools/prepare-weights.sh --native with the recipe's checkpoint and dense format.
pub fn prepare_cmd(repo: &Path, checkpoint: &str, dense: Option<&str>, out: &Path, weights_bin: &Path, redo: Option<&str>) -> Cmd {
    let mut argv = vec![repo.join("tools/prepare-weights.sh").display().to_string(), "--native".into()];
    argv.extend(["--weights-bin".into(), weights_bin.display().to_string(), "--checkpoint".into(), checkpoint.into()]);
    if dense == Some("bf16") {
        argv.extend(["--dense".into(), "bf16".into()]);
    }
    argv.extend(["--out".into(), out.display().to_string()]);
    if let Some(s) = redo {
        argv.extend(["--redo".into(), s.into()]);
    }
    Cmd { env: vec![], argv }
}

/// The state directory for run records and logs: `${XDG_STATE_HOME:-~/.local/state}/dgxer/run`.
pub fn state_dir(env: &dyn Fn(&str) -> Option<String>) -> Result<PathBuf> {
    let base = match env("XDG_STATE_HOME").filter(|v| v.starts_with('/')) {
        Some(d) => PathBuf::from(d),
        None => PathBuf::from(env("HOME").ok_or_else(|| anyhow!("HOME is not set"))?).join(".local/state"),
    };
    Ok(base.join("dgxer/run"))
}

/// One running (or once running) server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunRecord {
    pub recipe: String,
    pub pid: u32,
    /// The canonical path of the server executable.
    pub exe: String,
    pub host: String,
    pub port: u16,
    pub log: Option<String>,
    pub config: String,
    /// Seconds since the Unix epoch.
    pub started: u64,
    /// Container backend: the container's id, as `docker run -d` printed it. A container record has pid 0 and `exe` =
    /// the image reference; it is live while that container runs the recorded image id under a dgxer run label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container: Option<String>,
    /// Container backend: the image id the container was started from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_id: Option<String>,
    /// Container backend: the sha256 of the options of its `docker run` ([`StartPlan::docker_options`](crate::plan::StartPlan::docker_options)).
    /// None in records written before v1.13.1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub docker_options: Option<String>,
    /// The `dgxer start` arguments (argv after the program name), for `dgxer update --restart`. Only argv: an API key
    /// file's path may appear in it, never a file's contents or an environment value. None in records written
    /// before v1.5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<Vec<String>>,
    /// The directory `dgxer start` ran in, so relative paths in `args` resolve the same way on a restart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    /// The environment variable without which the server, started again, would have another API key or none ([`key_needs`]):
    /// its name, never the value; empty when there is none. None in records written before v1.12.2, and in a container's
    /// record without such a variable ([`key_variable`](Self::key_variable)).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_from: Option<String>,
}

impl RunRecord {
    /// What a message calls the server: `pid N`, or `container <short id>` for the container backend, whose record has
    /// no pid.
    pub fn process(&self) -> String {
        match &self.container {
            Some(id) => format!("container {}", short_id(id)),
            None => format!("pid {}", self.pid),
        }
    }
    /// The environment variable that gave this running server its key. A native record from before v1.12.2 does not say it,
    /// so the server's own environment does: only whether it has one of the two names with a value. An error when it cannot
    /// be read: also when it is empty, as for a process that ends, or when the process is no longer the recorded server.
    pub fn key_variable(&self) -> Result<Option<String>> {
        match (&self.key_from, &self.container) {
            (Some(v), _) => Ok(Some(v.clone()).filter(|v| !v.is_empty())),
            (None, Some(_)) => Ok(None),
            (None, None) => {
                let p = format!("/proc/{}/environ", self.pid);
                // Before and after: a process that ends and gives its id to another one between them is seen.
                let since = start_ticks(self.pid);
                let is_it = || liveness(self) == Liveness::Running && start_ticks(self.pid) == since;
                let before = is_it();
                let env = std::fs::read(&p).with_context(|| format!("reading {p}"))?;
                if !before || env.is_empty() || !is_it() {
                    bail!("pid {} no longer is the recorded server", self.pid);
                }
                Ok(key_name_in(&env))
            }
        }
    }
}

/// The variable of a process's environment that gives a server its key. A key file counts before a key, and an empty
/// variable counts as absent, both as in the server, which trims every kind of blank.
fn key_name_in(environ: &[u8]) -> Option<String> {
    let set = |n: &str| {
        let value = |x: &[u8]| x.strip_prefix(n.as_bytes())?.strip_prefix(b"=".as_slice()).map(|v| !String::from_utf8_lossy(v).trim().is_empty());
        environ.split(|b| *b == 0).any(|x| value(x) == Some(true))
    };
    ["DGX_API_KEY_FILE", "DGX_API_KEY"].into_iter().find(|n| set(n)).map(String::from)
}

/// The first 12 characters of a container id, as `docker ps` shows it.
pub fn short_id(id: &str) -> &str {
    id.get(..12).unwrap_or(id)
}

/// The serve settings the server treats as secret (crates/serving/src/config.rs, `.redacted()`; a test keeps the two
/// lists equal). A start whose arguments set one keeps no arguments in its record.
pub const SECRET_SETTINGS: &[&str] = &["api_key"];

/// The `args` and `cwd` of a record written by the running `dgxer start`.
pub fn start_invocation() -> (Option<Vec<String>>, Option<String>) {
    let args: Vec<String> = std::env::args().skip(1).collect();
    (record_args(with_recipe_key(args, &store::names())), std::env::current_dir().ok().map(|d| d.display().to_string()))
}

/// `args` with the key in the place of the recipe's name: after a rollback, a release that does not know the new names
/// starts the server again with them.
pub fn with_recipe_key(mut args: Vec<String>, names: &store::Names) -> Vec<String> {
    for i in 0..args.len() {
        if let Some(n) = args[i].strip_prefix("--recipe=") {
            args[i] = format!("--recipe={}", names.key(n));
        } else if i > 0 && args[i - 1] == "--recipe" {
            args[i] = names.key(&args[i]).to_string();
        }
    }
    args
}

/// `args` for a run record, or None when one of them sets a secret setting (`--set api_key=...`, `--set=serve.api_key=...`):
/// a record holds no secret value, so such a server is not restarted by `dgxer update --restart`. Nor is one with a `--set`
/// of something that is no setting's name: an older release took it, and it can hide a secret.
pub fn record_args(args: Vec<String>) -> Option<Vec<String>> {
    let bad = args.iter().enumerate().any(|(i, a)| {
        let set = a.strip_prefix("--set=").or((i > 0 && args[i - 1] == "--set").then_some(a));
        set.unwrap_or(a).split_once('=').is_some_and(|(k, _)| {
            let name = crate::recipe::setting_of(k).1;
            SECRET_SETTINGS.contains(&name.trim()) || set.is_some() && !crate::recipe::valid_setting(name)
        })
    });
    (!bad).then_some(args)
}

/// The `--set` values in recorded start arguments, in their order.
pub fn set_args(args: &[String]) -> Vec<String> {
    let after = |i: usize| i > 0 && args[i - 1] == "--set";
    args.iter().enumerate().filter_map(|(i, a)| if after(i) { Some(a.clone()) } else { a.strip_prefix("--set=").map(String::from) }).collect()
}

/// The environment variable that gives a server with these settings its API key, as `--print-config` names the origins.
/// A key file counts before a key, as in the server.
pub fn key_from(printed: &[crate::settings::Printed]) -> Option<String> {
    let of = |name: &str| printed.iter().find(|x| x.name == name && x.source != "default");
    of("api_key_file").or_else(|| of("api_key"))?.source.strip_prefix("env ").map(String::from)
}

/// The environment variable without which a start of `r` would have another API key: the one that gave it (`from`, of
/// [`key_from`]), or, when the recipe itself names the key file, the one in that file's path (`${XDG_CONFIG_HOME}` and the
/// like) that leads to another path than its default. `read`: the key file that the server reads.
pub fn key_needs(r: &crate::recipe::Resolved, from: Option<String>, read: Option<&str>, env: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    let Some(toml::Value::String(file)) = r.get("serve", "api_key_file") else { return from };
    let path = |env: &dyn Fn(&str) -> Option<String>| crate::plan::expand_path(file.trim(), env).ok();
    let real = |p: &str| std::fs::canonicalize(p).ok();
    let own = match from.as_deref() {
        None => true,
        // The variable names the recipe's own file: a start without it reads the same key.
        Some("DGX_API_KEY_FILE") => path(env).and_then(|p| real(&p)).is_some_and(|p| read.and_then(real) == Some(p)),
        Some(_) => false,
    };
    if !own {
        return from;
    }
    ["XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME"].into_iter().find(|v| path(&|k| if k == *v { None } else { env(k) }) != path(env)).map(String::from)
}

impl RunRecord {
    pub fn path(dir: &Path, recipe: &str) -> PathBuf {
        dir.join(format!("{recipe}.json"))
    }
    pub fn write(&self, dir: &Path) -> Result<PathBuf> {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let p = Self::path(dir, &self.recipe);
        let tmp = p.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(self)? + "\n")?;
        std::fs::rename(&tmp, &p)?;
        // It runs again, so no update owes it a start.
        let mut owed = owed_starts(dir);
        if owed.iter().any(|r| r.recipe == self.recipe) {
            owed.retain(|r| r.recipe != self.recipe);
            write_owed_starts(dir, &owed)?;
        }
        Ok(p)
    }
    pub fn read(path: &Path) -> Result<RunRecord> {
        let t = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&t).with_context(|| format!("{} is not a dgxer run record", path.display()))
    }
    /// Removes this server's record in `dir`, and no other: by the time a start gives up, a newer start of the recipe can have
    /// written its own. A start or a stop that holds the lock sees to the record itself.
    pub fn forget(&self, dir: &Path) {
        let Ok(_held) = start_lock(dir, &self.recipe) else { return };
        let p = Self::path(dir, &self.recipe);
        if RunRecord::read(&p).is_ok_and(|r| (r.pid, &r.container, r.started) == (self.pid, &self.container, self.started)) {
            let _ = std::fs::remove_file(&p);
        }
    }
    /// Every record in `dir`, by recipe name.
    pub fn all(dir: &Path) -> Vec<(PathBuf, Result<RunRecord>)> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
            .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "json")).collect())
            .unwrap_or_default();
        v.sort();
        v.into_iter().map(|p| {
            let r = RunRecord::read(&p);
            (p, r)
        }).collect()
    }
}

/// The file that names the servers `dgxer update --restart` stopped and has not started again: an update that is cut off
/// leaves it behind. Beside the directory of the run records, `dir`.
pub fn owed_starts_file(dir: &Path) -> PathBuf {
    dir.with_file_name("update-restart.json")
}

/// The run records in [`owed_starts_file`]; none when it is missing or no such list.
pub fn owed_starts(dir: &Path) -> Vec<RunRecord> {
    std::fs::read(owed_starts_file(dir)).ok().and_then(|t| serde_json::from_slice(&t).ok()).unwrap_or_default()
}

/// Writes [`owed_starts_file`]; an empty list removes it.
pub fn write_owed_starts(dir: &Path, owed: &[RunRecord]) -> Result<()> {
    let p = owed_starts_file(dir);
    if owed.is_empty() {
        return match std::fs::remove_file(&p) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e).with_context(|| format!("removing {}", p.display())),
            _ => Ok(()),
        };
    }
    let tmp = p.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(owed)? + "\n").with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, &p).with_context(|| format!("writing {}", p.display()))
}

/// What `/proc/<pid>` says about a recorded server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Liveness {
    /// The pid runs the recorded executable.
    Running,
    /// The recorded server is on its way out and has not exited: its executable can no longer be read, but a thread is
    /// still there. It can still hold its memory: the kernel drops the link to the executable before the driver has
    /// given back the GPU's memory.
    Exiting,
    /// No process has that pid, or every thread of it has exited.
    Gone,
    /// The pid runs another executable (the server exited and the pid was reused), or its exe cannot be read.
    Other(String),
}

/// One /proc stat file: the command name (the kernel keeps 15 bytes), the state, and the start time in clock ticks.
fn proc_stat(path: &Path) -> std::io::Result<(String, char, u64)> {
    let b = std::fs::read(path)?;
    let s = String::from_utf8_lossy(&b);
    let parse = || {
        let (head, rest) = s.rsplit_once(") ")?;
        let f: Vec<&str> = rest.split_whitespace().collect();
        Some((head.split_once('(')?.1.to_string(), f.first()?.chars().next()?, f.get(19)?.parse().ok()?))
    };
    parse().ok_or_else(|| std::io::ErrorKind::InvalidData.into())
}

/// The error of a /proc read whose process or thread has ended: no such file, or no such process (ESRCH).
fn ended(e: &std::io::Error) -> bool {
    e.kind() == std::io::ErrorKind::NotFound || e.raw_os_error() == Some(3)
}

/// The start time of the process that has this pid: another value means that the pid was reused.
fn start_ticks(pid: u32) -> Option<u64> {
    proc_stat(Path::new(&format!("/proc/{pid}/stat"))).ok().map(|s| s.2)
}

/// No thread of the process is left: the pid is free, or only a zombie that its parent has not collected yet. The
/// state of the main thread alone does not show this: it can be a zombie while other threads still exit. A thread that
/// ends during the look counts as gone; a read that fails for another reason does not.
fn all_threads_exited(pid: u32) -> bool {
    let mut tasks = match std::fs::read_dir(format!("/proc/{pid}/task")) {
        Ok(t) => t,
        Err(e) => return ended(&e),
    };
    tasks.all(|t| match t.and_then(|t| proc_stat(&t.path().join("stat"))) {
        Ok(s) => matches!(s.1, 'Z' | 'X'),
        Err(e) => ended(&e),
    })
}

/// Whether the process, whose exe cannot be read, was started from `exe`: the kernel keeps the command name until the end.
fn command_is(pid: u32, exe: &str) -> bool {
    let name = Path::new(exe).file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
    let kept = String::from_utf8_lossy(&name.as_bytes()[..name.len().min(15)]).to_string();
    !kept.is_empty() && proc_stat(Path::new(&format!("/proc/{pid}/stat"))).is_ok_and(|s| s.0 == kept)
}

/// The executable a pid runs, as the kernel reports it, without the " (deleted)" suffix it adds once the file was
/// replaced (an update) or removed.
pub fn pid_exe(pid: u32) -> std::io::Result<String> {
    let p = std::fs::read_link(format!("/proc/{pid}/exe"))?;
    let s = p.display().to_string();
    Ok(s.strip_suffix(" (deleted)").map(str::to_string).unwrap_or(s))
}

/// The context (`max_model_len`) of the server that `rec` started, from the settings file that it was started with. None when
/// the file is missing, cannot be read, or was written again after the start: it may then not be what the server runs with.
pub fn started_context(rec: &RunRecord) -> Option<usize> {
    let written = std::fs::metadata(&rec.config).ok()?.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
    if written > rec.started {
        return None;
    }
    let set: toml::Table = std::fs::read_to_string(&rec.config).ok()?.parse().ok()?;
    match set.get("max_model_len") {
        Some(v) => usize::try_from(v.as_integer()?).ok(),
        None => Some(crate::clients::DEFAULT_CONTEXT),
    }
}

pub fn liveness(rec: &RunRecord) -> Liveness {
    if rec.container.is_some() {
        return container_state(rec).unwrap_or_else(|e| Liveness::Other(format!("unknown: docker did not answer ({e:#})")));
    }
    let exe = pid_exe(rec.pid);
    // After the exe, not before: a process that exits between the two reads is Gone, not Other.
    if all_threads_exited(rec.pid) {
        return Liveness::Gone;
    }
    match exe {
        Ok(e) if e == rec.exe => Liveness::Running,
        Ok(e) => Liveness::Other(e),
        // NotFound: the process has let go of its memory map. PermissionDenied: another user's process.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && command_is(rec.pid, &rec.exe) => Liveness::Exiting,
        Err(e) => Liveness::Other(format!("(unreadable: {e})")),
    }
}

/// What `docker inspect` says about a recorded container: the line `<running> <image id> <run label> <host pid>`, or
/// an error. "No such object" means the container is gone (Ok(None)); any other failure (the daemon down, no
/// permission) is an error, so a record is never dropped because docker could not answer.
pub fn inspect_container(id: &str) -> Result<Option<String>> {
    let mut inspect = std::process::Command::new("docker");
    inspect.args(["inspect", "-f", "{{.State.Running}} {{.Image}} {{index .Config.Labels \"dgxer.run\"}} {{.State.Pid}}", id]);
    let out = output_within(&mut inspect, ANSWER_LIMIT)
        .map_err(|e| anyhow!("running docker inspect: {e}"))?
        .ok_or_else(|| anyhow!("docker inspect {id} did not answer within {} s", ANSWER_LIMIT.as_secs()))?;
    if out.status.success() {
        return Ok(Some(String::from_utf8_lossy(&out.stdout).trim().to_string()));
    }
    let err = String::from_utf8_lossy(&out.stderr);
    if err.contains("No such object") || err.contains("No such container") {
        return Ok(None);
    }
    bail!("docker inspect {id} failed: {}", err.trim())
}

/// A container record's state: Running when the recorded container (by its id, which `docker run -d` printed) runs
/// the recorded image under a dgxer run label; Gone when it no longer runs or exists; Other when the id answers with
/// another image or no run label (it is not the recorded server). Errors (docker not answering) pass through.
pub fn container_state(rec: &RunRecord) -> Result<Liveness> {
    let id = rec.container.as_deref().unwrap_or("");
    Ok(match inspect_container(id)? {
        None => Liveness::Gone,
        Some(line) => parse_container_state(&line, rec.image_id.as_deref().unwrap_or("")).0,
    })
}

/// [`inspect_container`]'s line read against the recorded image id: the state and, when it runs, its host pid.
pub fn parse_container_state(line: &str, image_id: &str) -> (Liveness, Option<u32>) {
    let f: Vec<&str> = line.split_whitespace().collect();
    match f.as_slice() {
        ["true", img, label, pid] if *img == image_id && !label.is_empty() && *label != "<no" => (Liveness::Running, pid.parse().ok()),
        ["true", img, rest @ ..] => (Liveness::Other(format!("not the recorded container: one from {img} labelled '{}'", rest.join(" "))), None),
        _ => (Liveness::Gone, None),
    }
}

/// The host pid of a recorded container's first process, while it runs (its server: [`server_in_container`]).
pub fn container_pid(rec: &RunRecord) -> Option<u32> {
    let line = inspect_container(rec.container.as_deref()?).ok()??;
    parse_container_state(&line, rec.image_id.as_deref().unwrap_or("")).1
}

/// Stops a recorded container: `docker stop -t <timeout>` (Docker kills it after the timeout, so `force` is implied),
/// then removes it and the record. A container that no longer runs, or is not the recorded one, is not touched; when
/// docker cannot answer, nothing is stopped and the record stays.
pub fn stop_container(rec: &RunRecord, record_path: &Path, timeout: Duration) -> Result<Stopped> {
    let id = rec.container.as_deref().unwrap_or("");
    let short = &id[..id.len().min(12)];
    match container_state(rec).map_err(|e| e.context("nothing was stopped; the record stays"))? {
        Liveness::Gone => {
            let _ = std::fs::remove_file(record_path);
            return Ok(Stopped::NotRunning);
        }
        Liveness::Other(e) => {
            let _ = std::fs::remove_file(record_path);
            bail!("container {short}: {e}, not the recorded server from {}: nothing was stopped, the stale record is removed", rec.exe);
        }
        Liveness::Running | Liveness::Exiting => {}
    }
    let t0 = Instant::now();
    let ok = std::process::Command::new("docker")
        .args(["stop", "-t", &timeout.as_secs().to_string(), id])
        .stdout(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if !ok || container_state(rec).ok() != Some(Liveness::Gone) {
        bail!("docker stop {short} failed; the container may still run (docker ps); the record stays");
    }
    let _ = std::process::Command::new("docker").args(["rm", id]).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status();
    let _ = std::fs::remove_file(record_path);
    Ok(if t0.elapsed() >= timeout { Stopped::Killed } else { Stopped::Exited })
}

/// The address to probe for a server bound to `host`: a wildcard bind is reached on the loopback address.
pub fn probe_host(host: &str) -> &str {
    match host {
        "" | "0.0.0.0" => "127.0.0.1",
        "::" | "[::]" => "::1",
        h => h,
    }
}

/// Connects to `host`:`port` on the first of its addresses that accepts (a name can have several: `localhost` is ::1 and
/// 127.0.0.1, and a server listens on one of them). `timeout` holds for each address.
fn connect(host: &str, port: u16, timeout: Duration) -> Option<TcpStream> {
    connect_any((probe_host(host), port).to_socket_addrs().ok()?, timeout)
}

fn connect_any(addrs: impl IntoIterator<Item = std::net::SocketAddr>, timeout: Duration) -> Option<TcpStream> {
    addrs.into_iter().find_map(|a| TcpStream::connect_timeout(&a, timeout).ok())
}

/// The lock a `dgxer start` of `recipe` holds from its look at the run record until its server's executable runs (exec
/// closes the file) or the start returns. Without it, a second start in that window finds a record whose pid still runs
/// `dgxer`, not the server, and starts another server. An error: another start holds it.
pub fn start_lock(dir: &Path, recipe: &str) -> Result<std::fs::File> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let p = dir.join(format!("{recipe}.start-lock"));
    let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&p).with_context(|| format!("opening {}", p.display()))?;
    match f.try_lock() {
        Ok(()) => Ok(f),
        Err(std::fs::TryLockError::WouldBlock) => bail!("another dgxer start of recipe {} is under way, or a dgxer stop: wait for it, then dgxer status", store::names().shown(recipe)),
        Err(std::fs::TryLockError::Error(e)) => Err(anyhow!(e).context(format!("locking {}", p.display()))),
    }
}

/// Waits until no other recipe's server loads its weights or exits, up to `timeout`, and returns the lock that keeps other
/// starts out of this wait; hold it as long as the [`start_lock`], and take it first. Two servers that load at the same
/// time each find memory that the other one still takes, and then both can run out of it. After the load, the second
/// server's own check sees what is left. A server listens on its port only once it has loaded.
pub fn wait_for_loads(dir: &Path, recipe: &str, timeout: Duration) -> Result<std::fs::File> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let p = dir.with_file_name("load-lock");
    let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&p).with_context(|| format!("opening {}", p.display()))?;
    let names = store::names();
    let t0 = Instant::now();
    let mut said = String::new();
    let mut locked = false;
    loop {
        if !locked {
            locked = match f.try_lock() {
                Ok(()) => true,
                Err(std::fs::TryLockError::WouldBlock) => false,
                Err(std::fs::TryLockError::Error(e)) => return Err(anyhow!(e).context(format!("locking {}", p.display()))),
            };
        }
        let busy = if locked {
            RunRecord::all(dir).into_iter().filter_map(|(_, r)| r.ok()).filter(|r| r.recipe != recipe).find_map(|r| {
                let what = match liveness(&r) {
                    Liveness::Running if !port_in_use(&r.host, r.port) => "still loads its weights",
                    Liveness::Exiting => "is still exiting",
                    _ => return None,
                };
                Some(format!("the {} server ({}) {what}", names.shown(&r.recipe), r.process()))
            })
        } else {
            Some("another dgxer start is under way".to_string())
        };
        let Some(busy) = busy else { return Ok(f) };
        if t0.elapsed() >= timeout {
            bail!("{busy}, and two servers that load at the same time can run out of memory. Waited {} s: start this one when dgxer status shows the other one's health as 200, or stop the other one first", timeout.as_secs());
        }
        if busy != said {
            eprintln!("dgxer: {busy}; this start waits for it");
            said = busy;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// The start locks of `recipe`, or of every recipe that has a lock or a record in `dir`, for `dgxer stop`: it reads the
/// records under them. A start that has written its record but not yet run its server looks like a stale record (its pid
/// runs `dgxer`); a stop in that window would drop the record and leave the server running. Waits up to `timeout` for a
/// start under way. No lock file is made for a recipe that has neither.
pub fn hold_starts(dir: &Path, recipe: Option<&str>, timeout: Duration) -> Result<Vec<(String, std::fs::File)>> {
    let of = |e: std::fs::DirEntry| {
        let n = e.file_name().into_string().ok()?;
        n.strip_suffix(".start-lock").or_else(|| n.strip_suffix(".json")).map(str::to_string)
    };
    let mut names: Vec<String> = std::fs::read_dir(dir).into_iter().flatten().flatten().filter_map(of).filter(|n| recipe.is_none_or(|r| r == n)).collect();
    names.sort();
    names.dedup();
    let t0 = Instant::now();
    let mut held = Vec::new();
    for n in names {
        let f = loop {
            match start_lock(dir, &n) {
                Ok(f) => break f,
                Err(e) if t0.elapsed() >= timeout => return Err(e.context(format!("waited {} s, nothing was stopped", timeout.as_secs()))),
                Err(_) => std::thread::sleep(Duration::from_millis(100)),
            }
        };
        held.push((n, f));
    }
    Ok(held)
}

/// Sets this process's soft limit of locked memory to its hard limit, for the server or packer that it starts: they
/// register the row reader's io_uring buffers, which count against the limit. The container backend passes
/// `--ulimit memlock=-1:-1`. A failure changes nothing.
pub fn raise_memlock() {
    let mut l = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: both calls get a valid pointer to a local rlimit.
    unsafe {
        if libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut l) == 0 && l.rlim_cur < l.rlim_max {
            l.rlim_cur = l.rlim_max;
            libc::setrlimit(libc::RLIMIT_MEMLOCK, &l);
        }
    }
}

/// One `/health` answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Health {
    /// The HTTP status.
    pub code: u16,
    /// The body: the server's `degraded: ...` and `waiting for KV pages: ...` lines, empty when neither applies.
    pub text: String,
    /// The GPU kernels the server loaded (its `x-dgxer-kernels` header; none before v1.7).
    pub kernels: Option<String>,
}

/// `GET /health` once, or None when nothing answers within `timeout`. The body is read to the end of the response, at
/// most 4 KiB.
pub fn health_text(host: &str, port: u16, timeout: Duration) -> Option<Health> {
    let h = probe_host(host);
    let mut s = connect(host, port, timeout)?;
    s.set_read_timeout(Some(timeout)).ok()?;
    s.set_write_timeout(Some(timeout)).ok()?;
    s.write_all(format!("GET /health HTTP/1.0\r\nHost: {h}:{port}\r\nConnection: close\r\n\r\n").as_bytes()).ok()?;
    let mut buf = Vec::new();
    let _ = s.take(4096).read_to_end(&mut buf);
    parse_health(&String::from_utf8_lossy(&buf))
}

fn parse_health(resp: &str) -> Option<Health> {
    let mut w = resp.split_whitespace();
    w.next().filter(|v| v.starts_with("HTTP/"))?;
    let code = w.next()?.parse().ok()?;
    let (head, body) = resp.split_once("\r\n\r\n").unwrap_or((resp, ""));
    let kernels = head.lines().filter_map(|l| l.split_once(':')).find(|(k, _)| k.eq_ignore_ascii_case("x-dgxer-kernels")).map(|(_, v)| v.trim().to_string());
    Some(Health { code, text: body.trim().to_string(), kernels })
}

/// `GET /health` once: the HTTP status, or None when nothing answers within `timeout`.
pub fn health(host: &str, port: u16, timeout: Duration) -> Option<u16> {
    let h = probe_host(host);
    let mut s = connect(host, port, timeout)?;
    s.set_read_timeout(Some(timeout)).ok()?;
    s.set_write_timeout(Some(timeout)).ok()?;
    s.write_all(format!("GET /health HTTP/1.0\r\nHost: {h}:{port}\r\nConnection: close\r\n\r\n").as_bytes()).ok()?;
    let mut buf = [0u8; 64];
    let mut got = 0;
    while got < buf.len() {
        match s.read(&mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => {
                got += n;
                if buf[..got].contains(&b'\n') {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    let line = String::from_utf8_lossy(&buf[..got]);
    let mut w = line.split_whitespace();
    w.next().filter(|v| v.starts_with("HTTP/"))?;
    w.next()?.parse().ok()
}

/// Something already accepts connections on an address a server would bind.
pub fn port_in_use(host: &str, port: u16) -> bool {
    connect(host, port, Duration::from_millis(500)).is_some()
}

/// Sends `signal` (TERM, KILL) to `pid` with kill(1).
fn signal(pid: u32, signal: &str) -> Result<()> {
    let st = std::process::Command::new("kill").args([&format!("-{signal}"), &pid.to_string()]).status().context("running kill")?;
    if !st.success() {
        bail!("kill -{signal} {pid} failed");
    }
    Ok(())
}

/// How `stop` ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stopped {
    /// It exited after SIGTERM, within the timeout.
    Exited,
    /// It ignored SIGTERM for the timeout and was killed (with `force`).
    Killed,
    /// Nothing ran (the record was stale).
    NotRunning,
    /// The server exited earlier and its pid now runs this other executable, which got no signal.
    PidReused(String),
}

/// Stops a recorded server: SIGTERM, wait up to `timeout` for it to exit, then SIGKILL when `force`. Never signals a
/// pid that runs another executable. Removes the record once the server is gone, which means that its last thread has
/// exited and its memory is free: the next server can start at once.
pub fn stop(rec: &RunRecord, record_path: &Path, timeout: Duration, force: bool) -> Result<Stopped> {
    if rec.container.is_some() {
        return stop_container(rec, record_path, timeout);
    }
    match liveness(rec) {
        Liveness::Gone => {
            let _ = std::fs::remove_file(record_path);
            return Ok(Stopped::NotRunning);
        }
        // The server exited earlier and the pid was reused: nothing is signalled.
        Liveness::Other(e) => {
            let _ = std::fs::remove_file(record_path);
            return Ok(Stopped::PidReused(e));
        }
        Liveness::Running | Liveness::Exiting => {}
    }
    let start = start_ticks(rec.pid);
    let exited = || all_threads_exited(rec.pid) || start_ticks(rec.pid).is_some_and(|t| Some(t) != start);
    let wait = |limit: Duration| {
        let t0 = Instant::now();
        while !exited() {
            if t0.elapsed() >= limit {
                return false;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        true
    };
    // One that already exits needs no signal, only the wait.
    if liveness(rec) == Liveness::Running {
        signal(rec.pid, "TERM")?;
    }
    if wait(timeout) {
        let _ = std::fs::remove_file(record_path);
        return Ok(Stopped::Exited);
    }
    if !force {
        if liveness(rec) == Liveness::Exiting {
            bail!("pid {} ({}) is still exiting after {} s and can hold its memory until it is gone; run dgxer stop again to wait longer", rec.pid, rec.exe, timeout.as_secs());
        }
        bail!("pid {} ({}) still runs {} s after SIGTERM; run dgxer stop --force to kill it", rec.pid, rec.exe, timeout.as_secs());
    }
    if liveness(rec) == Liveness::Running {
        signal(rec.pid, "KILL")?;
    }
    if !wait(Duration::from_secs(10)) {
        bail!("pid {} has not exited 10 s after SIGKILL", rec.pid);
    }
    let _ = std::fs::remove_file(record_path);
    Ok(Stopped::Killed)
}

/// Native dgxer servers running now, from /proc: (pid, executable) for every process whose executable is a
/// dgx-serve-cuda binary (installed as dgx-serve-cuda-<model>), recorded or not. One that is exiting counts, because it
/// can still hold its memory; its executable reads "dgx-serve-cuda (exiting)". One that only answers a question
/// ([`only_answers`]) loads nothing and does not count.
pub fn running_servers() -> Vec<(u32, String)> {
    let mut v = Vec::new();
    for e in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else { continue };
        let exe = match pid_exe(pid) {
            Ok(exe) => exe,
            Err(e) => {
                let ours = || command_is(pid, "dgx-serve-cuda") || command_is(pid, "dgx-serve-cuda-");
                if e.kind() == std::io::ErrorKind::NotFound && ours() && !all_threads_exited(pid) {
                    v.push((pid, "dgx-serve-cuda (exiting)".to_string()));
                }
                continue;
            }
        };
        let name = Path::new(&exe).file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
        if (name == "dgx-serve-cuda" || name.starts_with("dgx-serve-cuda-")) && !only_answers(pid) {
            v.push((pid, exe));
        }
    }
    v.sort();
    v
}

/// Whether a serve binary was started to print its settings or its memory need, and then ends.
fn only_answers(pid: u32) -> bool {
    let line = std::fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
    line.split(|b| *b == 0).skip(1).any(|a| [&b"--check-memory"[..], b"--print-config", b"--settings-json"].contains(&a))
}

/// Whether `pid` is `ancestor` or one of its descendants.
fn descends_from(mut pid: u32, ancestor: u32) -> bool {
    while pid > 1 {
        if pid == ancestor {
            return true;
        }
        // /proc/<pid>/stat: "pid (command) state parent ...".
        let parent = std::fs::read(format!("/proc/{pid}/stat"))
            .ok()
            .and_then(|b| String::from_utf8_lossy(&b).rsplit_once(") ")?.1.split_whitespace().nth(1)?.parse().ok());
        pid = parent.unwrap_or(0);
    }
    false
}

/// Of `servers` ([`running_servers`]), the pid of the one that runs in the container whose first process is
/// `container_pid`. That process is docker's init (`docker run --init`); the server is its child.
pub fn server_in_container(servers: &[(u32, String)], container_pid: u32) -> Option<u32> {
    servers.iter().map(|s| s.0).find(|p| descends_from(*p, container_pid))
}

/// Of `servers`, those that belong to none of the records: not a recorded process, nor one in a recorded container.
pub fn unrecorded<'a>(servers: &[(u32, String)], recs: impl IntoIterator<Item = &'a RunRecord>) -> Vec<(u32, String)> {
    let known: Vec<u32> = recs.into_iter().filter_map(|r| if r.container.is_some() { container_pid(r) } else { Some(r.pid) }).collect();
    servers.iter().filter(|(p, _)| !known.iter().any(|k| descends_from(*p, *k))).cloned().collect()
}

/// The last `n` lines of a file, for a failed start.
pub fn tail(path: &Path, n: usize) -> String {
    let t = std::fs::read_to_string(path).unwrap_or_default();
    let lines: Vec<&str> = t.lines().collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

/// Seconds since the Unix epoch.
pub fn now_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

// --- doctor -------------------------------------------------------------------------------------------------------

/// A doctor finding's level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Ok,
    Warn,
    Fail,
}

/// One doctor line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Check {
    pub level: Level,
    pub name: String,
    pub detail: String,
}

impl Check {
    pub fn new(level: Level, name: &str, detail: impl Into<String>) -> Check {
        Check { level, name: name.to_string(), detail: detail.into() }
    }
    pub fn line(&self) -> String {
        let l = match self.level {
            Level::Ok => "ok  ",
            Level::Warn => "WARN",
            Level::Fail => "FAIL",
        };
        format!("{l}  {}: {}", self.name, self.detail)
    }
}

/// The driver version the releases are built and verified with (install.sh's DRIVER_MIN).
pub const DRIVER_MIN: u32 = 580;

/// One GPU from `nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gpu {
    pub name: String,
    pub compute_cap: String,
    pub driver: String,
}

pub fn parse_gpus(csv: &str) -> Vec<Gpu> {
    csv.lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            (f.len() >= 3 && !f[0].is_empty()).then(|| Gpu { name: f[0].into(), compute_cap: f[1].into(), driver: f[2].into() })
        })
        .collect()
}

/// The GPU checks: a compute capability 12.1 GPU (GB10, sm_121a: the kernels are built for it) and a driver at or
/// above [`DRIVER_MIN`].
pub fn gpu_checks(smi: Option<&str>) -> Vec<Check> {
    let Some(csv) = smi else {
        return vec![Check::new(Level::Fail, "gpu", "nvidia-smi did not run: no NVIDIA driver, or no GPU")];
    };
    let gpus = parse_gpus(csv);
    let Some(g) = gpus.first() else {
        return vec![Check::new(Level::Fail, "gpu", "nvidia-smi lists no GPU")];
    };
    let mut v = Vec::new();
    if g.compute_cap == "12.1" {
        v.push(Check::new(Level::Ok, "gpu", format!("{} (compute capability {})", g.name, g.compute_cap)));
    } else {
        v.push(Check::new(Level::Fail, "gpu", format!("{} has compute capability {}; dgxer's kernels need 12.1 (GB10, sm_121a)", g.name, g.compute_cap)));
    }
    v.push(crate::syscheck::driver(&g.driver).check());
    v
}

/// MemAvailable from /proc/meminfo text, in GiB.
pub fn mem_available_gib(meminfo: &str) -> Option<f64> {
    meminfo.lines().find_map(|l| {
        let rest = l.strip_prefix("MemAvailable:")?;
        let kib: f64 = rest.split_whitespace().next()?.parse().ok()?;
        Some(kib / 1048576.0)
    })
}

/// doctor's memory line with image input on. `needed`: the bytes the server's start check asks of MemAvailable, so
/// the line passes exactly when a start would.
pub fn image_memory_check(available_gib: Option<f64>, needed: u64, refusal: Option<&str>) -> Check {
    // The server's own words, with the ways to get room, one a line.
    if let Some(text) = refusal {
        return Check::new(Level::Warn, "memory", text.replace('\n', "\n      "));
    }
    let want = needed as f64 / f64::from(1u32 << 30);
    let Some(g) = available_gib else {
        return Check::new(Level::Warn, "memory", format!("cannot read MemAvailable (the server needs {want:.1} GiB with image input)"));
    };
    if g * f64::from(1u32 << 30) >= needed as f64 {
        Check::new(Level::Ok, "memory", format!("{g:.1} GiB available (the server needs {want:.1} with image input)"))
    } else {
        Check::new(
            Level::Warn,
            "memory",
            format!(
                "{g:.1} GiB available, the server needs {want:.1} with image input and would not start: stop other GPU or \
                 memory-heavy work, or set a smaller kv_tokens or vision_max_image_pixels"
            ),
        )
    }
}

/// How long a question to the driver, to Docker or to a small tool of the system may take. `nvidia-smi` needs some
/// seconds when nothing holds the driver open.
pub const ANSWER_LIMIT: Duration = Duration::from_secs(20);

/// How long a container that only checks something may take: its image can have to come from a cold disk first.
pub const CHECK_LIMIT: Duration = Duration::from_secs(120);

/// `cmd`'s output, as [`std::process::Command::output`] gives it, or None when it has not ended and closed its output
/// within `limit`. The process is killed then; a program that it started itself is not.
pub fn output_within(cmd: &mut std::process::Command, limit: Duration) -> std::io::Result<Option<std::process::Output>> {
    use std::process::Stdio;
    let end = Instant::now() + limit;
    let mut child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    // Nobody waits for the killed process here: one that hangs in the driver does not end by a signal.
    let give_up = |mut child: std::process::Child| {
        let _ = child.kill();
        std::thread::spawn(move || child.wait());
    };
    let (tx, rx) = std::sync::mpsc::channel();
    // One reader for each pipe, so that a full pipe never stops the process. They are not joined: a pipe that another
    // program still holds would keep them.
    let pipes: [Option<Box<dyn std::io::Read + Send>>; 2] = [child.stdout.take().map(|p| Box::new(p) as _), child.stderr.take().map(|p| Box::new(p) as _)];
    for (i, p) in pipes.into_iter().enumerate() {
        let (tx, mut p) = (tx.clone(), p.expect("a piped stream"));
        std::thread::spawn(move || {
            let mut b = Vec::new();
            let r = std::io::Read::read_to_end(&mut p, &mut b).map(|_| b);
            let _ = tx.send((i, r));
        });
    }
    let mut got = [Vec::new(), Vec::new()];
    for _ in 0..2 {
        match rx.recv_timeout(end.saturating_duration_since(Instant::now())) {
            Ok((i, r)) => got[i] = r?,
            Err(_) => {
                give_up(child);
                return Ok(None);
            }
        }
    }
    // Both pipes are closed; the exit follows at once, except in a process that closed them itself and goes on.
    let status = loop {
        if let Some(s) = child.try_wait()? {
            break s;
        }
        if Instant::now() >= end {
            give_up(child);
            return Ok(None);
        }
        std::thread::sleep(Duration::from_millis(1));
    };
    let [stdout, stderr] = got;
    Ok(Some(std::process::Output { status, stdout, stderr }))
}

/// Asks a program of the system: its output, also when it fails, or None when it does not run or does not answer within
/// [`ANSWER_LIMIT`]. A program that did not answer is not asked again for a minute: `dgxer report` has several questions
/// for Docker and for the driver, and each would take the whole limit.
pub fn ask(argv: &[&str]) -> Option<std::process::Output> {
    static SILENT: std::sync::Mutex<Vec<(String, Instant)>> = std::sync::Mutex::new(Vec::new());
    let silent = || SILENT.lock().unwrap_or_else(|e| e.into_inner());
    if silent().iter().any(|(p, since)| p == argv[0] && since.elapsed() < Duration::from_secs(60)) {
        return None;
    }
    let out = output_within(std::process::Command::new(argv[0]).args(&argv[1..]), ANSWER_LIMIT).ok()?;
    if out.is_none() {
        eprintln!("dgxer: {} did not answer within {} s", argv[0], ANSWER_LIMIT.as_secs());
        silent().push((argv[0].to_string(), Instant::now()));
    }
    out
}

/// Asks a program ([`ask`]) and returns its stdout when it exits 0.
pub fn output_of(argv: &[&str]) -> Option<String> {
    let out = ask(argv)?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).to_string())
}

/// The first existing ancestor's free bytes (df), for a path that may not exist yet.
pub fn free_bytes(path: &Path) -> Option<u64> {
    let mut p = path.to_path_buf();
    while !p.exists() {
        p = p.parent()?.to_path_buf();
    }
    let out = output_of(&["df", "-B1", "--output=avail", &p.display().to_string()])?;
    out.lines().nth(1)?.trim().parse().ok()
}

/// The Hugging Face Hub cache, in the order `hf download` and `tools/prepare-weights.sh` use: `HF_HUB_CACHE`,
/// `HF_HOME/hub`, `XDG_CACHE_HOME/huggingface/hub`, `~/.cache/huggingface/hub`. An empty variable counts as unset.
pub fn hub_cache(env: &dyn Fn(&str) -> Option<String>) -> PathBuf {
    let var = |k: &str| env(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    var("HF_HUB_CACHE")
        .or_else(|| var("HF_HOME").map(|h| h.join("hub")))
        .or_else(|| var("XDG_CACHE_HOME").map(|c| c.join("huggingface/hub")))
        .unwrap_or_else(|| var("HOME").unwrap_or_default().join(".cache/huggingface/hub"))
}

/// doctor's disk line. `need` is the recipe's `requires.prepare_disk_gib`: the free space a whole preparation asks for.
pub fn disk_check(free: Option<u64>, need: Option<i64>, prepared: bool, out: &Path) -> Check {
    let Some(free) = free else {
        return Check::new(Level::Warn, "disk", format!("cannot read the free space for {}", out.display()));
    };
    let gib = free as f64 / f64::from(1u32 << 30);
    let have = format!("{gib:.0} GiB free for {}", out.display());
    match need {
        _ if prepared => Check::new(Level::Ok, "disk", have),
        Some(n) if gib < n as f64 => {
            Check::new(Level::Warn, "disk", format!("{have}; a whole preparation needs {n} GiB (less if part of it is done): free some, or set prepare.out to another disk"))
        }
        Some(n) => Check::new(Level::Ok, "disk", format!("{have} (a whole preparation needs {n})")),
        None => Check::new(Level::Ok, "disk", format!("{have} (the recipe does not say what a preparation needs: requires.prepare_disk_gib)")),
    }
}

/// Whether process `pid` holds a listening TCP socket on `port`: a LISTEN row of `/proc/<pid>/net/tcp{,6}` whose
/// inode is one of the process's open descriptors. A process that has ended listens on nothing. None when the
/// descriptors of a live process cannot be read.
fn listens_on(pid: u32, port: u16) -> Option<bool> {
    let mut rows = Vec::new();
    for f in ["tcp", "tcp6"] {
        let t = std::fs::read_to_string(format!("/proc/{pid}/net/{f}")).unwrap_or_default();
        for l in t.lines().skip(1) {
            // sl local_address rem_address st tx:rx tr:tm retrnsmt uid timeout inode ...
            let c: Vec<&str> = l.split_whitespace().collect();
            let on_port = c.get(1).and_then(|a| a.rsplit_once(':')).and_then(|(_, p)| u16::from_str_radix(p, 16).ok()) == Some(port);
            if on_port && c.get(3) == Some(&"0A") && c.len() > 9 {
                rows.push(format!("socket:[{}]", c[9]));
            }
        }
    }
    let fds = match std::fs::read_dir(format!("/proc/{pid}/fd")) {
        Ok(f) => f,
        // The kernel refuses a zombie's descriptors like another user's, so the refusal alone does not say "alive".
        Err(_) => return all_threads_exited(pid).then_some(false),
    };
    Some(fds.flatten().filter_map(|e| std::fs::read_link(e.path()).ok()).any(|t| rows.iter().any(|r| t.as_os_str() == r.as_str())))
}

/// Who answers a starting container's `/health` with 200.
#[derive(Debug, PartialEq, Eq)]
pub enum Answer {
    /// Nobody, or not with 200.
    Nobody,
    /// The container's own server.
    Own,
    /// Another process that took the port while the server loaded its weights.
    Other,
}

/// One probe of a starting container's `/health`; `pid` is the container's host pid ([`container_pid`]), asked for only
/// after a 200. That process is docker's init (`--init`) and the server is its child, so both are looked at. A pid that
/// docker does not name does not count, nor does a process that has ended. Sockets of a live process that cannot be read
/// count as the container's own, as in [`wait_ready`]: docker with remapped or rootless users runs the server under
/// another uid, and there a strict answer would leave a working server "not ready" for the whole wait. The price is
/// that on such a host a service that took the port during the boot reads as ready, until the server fails to bind it
/// and exits, which `dgxer status` shows (README, The container backend).
pub fn container_answer(pid: impl FnOnce() -> Option<u32>, host: &str, port: u16, timeout: Duration) -> Answer {
    if health(host, port, timeout) != Some(200) {
        return Answer::Nobody;
    }
    let Some(init) = pid() else { return Answer::Other };
    let children = std::fs::read_to_string(format!("/proc/{init}/task/{init}/children")).unwrap_or_default();
    let mut pids = std::iter::once(init).chain(children.split_whitespace().filter_map(|c| c.parse().ok()));
    if pids.any(|p| listens_on(p, port).unwrap_or(true)) { Answer::Own } else { Answer::Other }
}

/// Waits until the child's own `/health` answers 200, the child exits, or `timeout` passes. The server binds its port
/// only after the weights are loaded, so another service can take the port during the boot; its 200 does not count.
pub fn wait_ready(child: &mut std::process::Child, host: &str, port: u16, timeout: Duration) -> Result<Duration> {
    let t0 = Instant::now();
    let mut other = false;
    loop {
        if let Some(st) = child.try_wait()? {
            bail!("the server exited during boot ({st})");
        }
        if health(host, port, Duration::from_secs(1)) == Some(200) {
            // Unreadable descriptors (None): the child is alive and something answers, which is all that can be known.
            if listens_on(child.id(), port).unwrap_or(true) {
                return Ok(t0.elapsed());
            }
            if !other {
                eprintln!("dgxer: another process answers /health on {}:{port}, not the server (pid {}); still waiting", probe_host(host), child.id());
            }
            other = true;
        }
        if t0.elapsed() >= timeout {
            if other {
                bail!("another process answers /health on {}:{port}; the server (pid {}) does not listen there after {} s (it keeps running)", probe_host(host), child.id(), timeout.as_secs());
            }
            bail!("no 200 from /health on {}:{port} within {} s (the server is still booting or stuck; it keeps running)", probe_host(host), timeout.as_secs());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn health_text_returns_the_code_and_the_servers_status_lines() {
        // /health's 200 body carries 'waiting for KV pages: ...'; dgxer status prints it under the table.
        let h = |code, text: &str, kernels: Option<&str>| Some(Health { code, text: text.into(), kernels: kernels.map(Into::into) });
        assert_eq!(parse_health("HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n"), h(200, "", None));
        let r = "HTTP/1.1 200 OK\r\ncontent-length: 34\r\n\r\nwaiting for KV pages: req 7, 12 s";
        assert_eq!(parse_health(r), h(200, "waiting for KV pages: req 7, 12 s", None));
        assert_eq!(parse_health("HTTP/1.1 503 Service Unavailable\r\n\r\n"), h(503, "", None));
        assert_eq!(parse_health("garbage"), None);
        // v1.7: the kernels' header, under any case; a body line that looks like it is not the header.
        let r = "HTTP/1.1 200 OK\r\nX-Dgxer-Kernels: qwen4 up to 262144 tokens\r\n\r\ndegraded: x";
        assert_eq!(parse_health(r), h(200, "degraded: x", Some("qwen4 up to 262144 tokens")));
        assert_eq!(parse_health("HTTP/1.1 200 OK\r\n\r\nx-dgxer-kernels: no").unwrap().kernels, None);
    }

    #[test]
    fn a_name_with_several_addresses_is_reached_on_the_one_that_answers() {
        // As localhost: ::1 first, where nothing listens, then 127.0.0.1, where the server does.
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        // A port that this test holds without listening on it: the near end of a connection. A port that was only freed
        // can be another test's listener a moment later.
        let near = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let closed = near.local_addr().unwrap();
        let addrs = [closed, l.local_addr().unwrap()];
        assert!(connect_any(addrs, Duration::from_millis(500)).is_some());
        assert!(connect_any([closed], Duration::from_millis(500)).is_none());
    }

    /// A rolled back release starts a server again with these arguments, and it knows the old names alone.
    #[test]
    fn a_record_holds_the_recipes_key_in_the_start_arguments() {
        let v = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let n = store::Names::default();
        for (given, want) in [
            (&["start", "--recipe", "qwen4-nvfp4", "--detach"][..], &["start", "--recipe", "qwen4", "--detach"][..]),
            (&["start", "--detach", "--recipe=qwen38-fp4local"], &["start", "--detach", "--recipe=qwen38"]),
            (&["start", "--recipe", "qwen4"], &["start", "--recipe", "qwen4"]),
            (&["start", "--recipe", "mine", "--set", "model=qwen4-nvfp4"], &["start", "--recipe", "mine", "--set", "model=qwen4-nvfp4"]),
            (&["start", "--recipe"], &["start", "--recipe"]),
        ] {
            assert_eq!(with_recipe_key(v(given), &n), v(want));
        }
        // A user's own recipe with a new name keeps it.
        let d = tmp("own-name");
        std::fs::write(d.join("qwen4-nvfp4.toml"), "").unwrap();
        let own = store::Names::load(Some(&d));
        assert_eq!(with_recipe_key(v(&["start", "--recipe", "qwen4-nvfp4"]), &own), v(&["start", "--recipe", "qwen4-nvfp4"]));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_second_start_of_a_recipe_waits_for_the_first() {
        let d = tmp("startlock");
        let first = start_lock(&d, "r").unwrap();
        assert!(start_lock(&d, "r").unwrap_err().to_string().contains("another dgxer start of recipe r is under way"));
        start_lock(&d, "other").expect("another recipe has its own lock");
        assert!(RunRecord::all(&d).is_empty(), "a lock file is no run record");
        // The server that `dgxer start` execs into does not inherit the lock: exec closes the file.
        let mut server = std::process::Command::new("sleep").arg("30").spawn().unwrap();
        drop(first);
        // Another test's child holds a copy of the lock file between its fork and its exec, so the lock can be free a
        // moment later. The server above runs for 30 s: a lock that is free within 10 s is not the server's.
        let again = hold_starts(&d, Some("r"), Duration::from_secs(10));
        let running = server.try_wait().unwrap().is_none();
        let _ = server.kill();
        let _ = server.wait();
        assert_eq!(again.expect("free while the server runs").len(), 1);
        assert!(running);
        assert!(hold_starts(&d, Some("never-started"), Duration::ZERO).unwrap().is_empty());
        assert!(!d.join("never-started.start-lock").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_locked_memory_limit_is_raised_to_the_hard_limit() {
        // A child started after raise_memlock has the hard limit as its soft limit.
        raise_memlock();
        let out = output_of(&["cat", "/proc/self/limits"]).unwrap();
        let l: Vec<&str> = out.lines().find_map(|l| l.strip_prefix("Max locked memory")).unwrap().split_whitespace().collect();
        assert_eq!(l[0], l[1], "{out}");
    }

    #[test]
    fn a_process_that_has_ended_listens_on_nothing() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        assert_eq!(listens_on(std::process::id(), port), Some(true));
        // A zombie (not yet collected), whose descriptors the kernel refuses to show, and then a free pid.
        let mut ended = std::process::Command::new("true").spawn().unwrap();
        let t0 = Instant::now();
        while !all_threads_exited(ended.id()) && t0.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(listens_on(ended.id(), port), Some(false), "a zombie");
        ended.wait().unwrap();
        assert_eq!(listens_on(ended.id(), port), Some(false), "a free pid");
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dgxer-native-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn fake_repo(d: &Path) {
        std::fs::create_dir_all(d.join("tools")).unwrap();
        std::fs::write(d.join("Cargo.toml"), "").unwrap();
        std::fs::write(d.join("tools/prepare-weights.sh"), "").unwrap();
    }

    #[test]
    fn repo_root_prefers_the_flag_then_the_checkout_then_the_installed_copy() {
        let d = tmp("repo");
        let (flag, cwd, inst) = (d.join("flag"), d.join("cwd"), d.join("v/v1.4"));
        fake_repo(&flag);
        fake_repo(&cwd);
        fake_repo(&inst.join("src"));
        std::fs::create_dir_all(inst.join("qwen4/bin")).unwrap();
        let exe = inst.join("qwen4/bin/dgxer");
        assert_eq!(repo_root(Some(&flag), &cwd, Some(&exe)).unwrap(), flag);
        assert_eq!(repo_root(None, &cwd, Some(&exe)).unwrap(), cwd);
        let elsewhere = d.join("elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        assert_eq!(repo_root(None, &elsewhere, Some(&exe)).unwrap(), std::fs::canonicalize(inst.join("src")).unwrap());
        assert!(repo_root(None, &elsewhere, None).unwrap_err().to_string().contains("no dgxer source tree"));
        assert!(repo_root(Some(&elsewhere), &cwd, None).unwrap_err().to_string().contains("not a dgxer source tree"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_images_host_files_stand_in_for_a_source_tree() {
        let d = tmp("hostfiles");
        std::fs::create_dir_all(d.join("img/tools")).unwrap();
        std::fs::create_dir_all(d.join("img/bin")).unwrap();
        std::fs::write(d.join("img/tools/prepare-weights.sh"), "").unwrap();
        let (exe, elsewhere) = (d.join("img/bin/dgxer"), d.join("elsewhere"));
        std::fs::create_dir_all(&elsewhere).unwrap();
        assert!(repo_root(None, &elsewhere, Some(&exe)).is_err());
        std::fs::write(d.join("img/HOST_FILES"), "").unwrap();
        let want = std::fs::canonicalize(d.join("img")).unwrap();
        assert_eq!(repo_root(None, &elsewhere, Some(&exe)).unwrap(), want);
        assert_eq!(repo_root(None, &want, None).unwrap(), want);
        assert!(is_host_files(&want));
        // A command built in a source tree (target/release/dgxer) does not take the directory above it.
        fake_repo(&d.join("target"));
        assert!(repo_root(None, &elsewhere, Some(&d.join("target/release/dgxer"))).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn build_goes_to_a_target_per_family() {
        let r = Path::new("/src");
        assert_eq!(family_target(r, "qwen4", None), Path::new("/src/target-qwen4"));
        assert_eq!(family_target(r, "qwen4", Some("")), Path::new("/src/target-qwen4"));
        assert_eq!(family_target(r, "qwen4", Some("/t")), Path::new("/t"));
        let p = BuildPaths { repo: "/src".into(), target: "/src/target-qwen38".into(), cargo_home: "/h/.cargo".into(), rustup_home: "/h/.rustup".into() };
        let c = build_cmds("qwen38", &p, false).unwrap();
        assert_eq!(c.len(), 2);
        let cf = "'-ffile-prefix-map=/h/.cargo=/cargo -ffile-prefix-map=/h/.rustup=/rustup -ffile-prefix-map=/src=/dgxer \
                  -ffile-prefix-map=/src/target-qwen38=/dgxer/target'";
        assert_eq!(
            c[0].shell(),
            format!(
                "DGX_MODEL=qwen38 CARGO_TARGET_DIR=/src/target-qwen38 RUSTFLAGS='--remap-path-prefix=/h/.cargo=/cargo \
                 --remap-path-prefix=/h/.rustup=/rustup --remap-path-prefix=/src=/dgxer --remap-path-prefix=/src/target-qwen38=/dgxer/target' \
                 CFLAGS={cf} CXXFLAGS={cf} cargo build --release --locked -p dgx-serving --bin dgx-serve-cuda"
            )
        );
        assert!(c[1].shell().ends_with("-p dgx-loader --example weights"));
        assert_eq!(c[0].env, c[1].env);
        use crate::settings::Tool;
        for family in crate::update::MODELS {
            assert_eq!(Tool::Serve.built(Path::new("/t"), family), Path::new("/t/release/dgx-serve-cuda"));
            // The packer: what the build command makes is what the command then looks for.
            let c = build_cmds(family, &p, false).unwrap();
            let (command, file) = match *family {
                "muse" => ("-p dgx-muse --bin muse_pack", "/t/release/muse_pack"),
                _ => ("-p dgx-loader --example weights", "/t/release/examples/weights"),
            };
            assert!(c[1].shell().ends_with(command), "{family}: {}", c[1].shell());
            assert_eq!(Tool::Weights.built(Path::new("/t"), family), Path::new(file));
            assert_eq!(image_binaries(Path::new("/t"), family)[1], ("dgx-weights", PathBuf::from(file)));
        }
    }

    /// `--image-binaries`: the release image's two extra binaries (dgx-serve, the dgxer CLI) come after the plain
    /// build's two, with the same env, so every binary in the image is built with the same path maps.
    #[test]
    fn image_build_adds_dgx_serve_and_the_cli_with_the_same_env() {
        let p = BuildPaths { repo: "/src".into(), target: "/src/target-qwen4".into(), cargo_home: "/h/.cargo".into(), rustup_home: "/h/.rustup".into() };
        let plain = build_cmds("qwen4", &p, false).unwrap();
        let c = build_cmds("qwen4", &p, true).unwrap();
        assert_eq!(c.len(), 4);
        assert_eq!(c[..2], plain[..]);
        assert!(c[2].shell().ends_with("cargo build --release --locked -p dgx-server --bin dgx-serve"), "{}", c[2].shell());
        assert!(c[3].shell().ends_with("cargo build --release --locked -p dgx-cli --bin dgxer"), "{}", c[3].shell());
        assert!(c.iter().all(|x| x.env == c[0].env));
        let names: Vec<_> = image_binaries(Path::new("/t"), "qwen4").into_iter().map(|(n, p)| format!("{n}={}", p.display())).collect();
        assert_eq!(
            names,
            [
                "dgx-serve-cuda=/t/release/dgx-serve-cuda",
                "dgx-weights=/t/release/examples/weights",
                "dgx-serve=/t/release/dgx-serve",
                "dgxer=/t/release/dgxer"
            ]
        );
    }

    /// The remap flags make a release binary independent of where the tree, the target, Cargo's registry and
    /// the toolchain live. RUSTFLAGS splits on whitespace, so a path holding any is refused, not silently mangled.
    #[test]
    fn build_remaps_every_build_path_and_refuses_whitespace() {
        let spaced = BuildPaths { repo: "/a b".into(), target: "/t".into(), cargo_home: "/c".into(), rustup_home: "/r".into() };
        let e = build_cmds("qwen4", &spaced, false).unwrap_err().to_string();
        assert!(e.contains("/a b") && e.contains("whitespace"), "{e}");
        // Two trees at different places give the same flags after the prefixes, and the target maps after the tree
        // (rustc applies the last matching prefix, and the target usually sits inside the tree).
        let f = remap_rustflags(&BuildPaths { repo: "/x/y".into(), target: "/x/y/target-qwen4".into(), cargo_home: "/c".into(), rustup_home: "/r".into() }).unwrap();
        assert!(f.ends_with("--remap-path-prefix=/x/y=/dgxer --remap-path-prefix=/x/y/target-qwen4=/dgxer/target"), "{f}");
        // The C code of build scripts gets the same maps through gcc's -ffile-prefix-map (without it, onig_sys's
        // Oniguruma left its registry path in the binaries).
        let p = BuildPaths { repo: "/x/y".into(), target: "/x/y/t".into(), cargo_home: "/c".into(), rustup_home: "/r".into() };
        let c = remap_cflags(&p).unwrap();
        assert_eq!(c, "-ffile-prefix-map=/c=/cargo -ffile-prefix-map=/r=/rustup -ffile-prefix-map=/x/y=/dgxer -ffile-prefix-map=/x/y/t=/dgxer/target");
        let cmds = build_cmds("qwen4", &p, false).unwrap();
        let get = |k: &str| cmds[0].env.iter().find(|(ek, _)| ek == k).map(|(_, v)| v.clone());
        assert_eq!(get("CFLAGS").as_deref(), Some(c.as_str()));
        assert_eq!(get("CXXFLAGS").as_deref(), Some(c.as_str()));
    }

    #[test]
    fn prepare_runs_the_script_natively() {
        let c = prepare_cmd(Path::new("/src"), "qwen4", Some("bf16"), Path::new("/w"), Path::new("/b/dgx-weights-qwen4"), Some("pack"));
        assert_eq!(
            c.shell(),
            "/src/tools/prepare-weights.sh --native --weights-bin /b/dgx-weights-qwen4 --checkpoint qwen4 --dense bf16 --out /w --redo pack"
        );
        let c = prepare_cmd(Path::new("/src"), "qwen4", Some("fp8"), Path::new("/w"), Path::new("/b/w"), None);
        assert!(!c.shell().contains("--dense") && !c.shell().contains("--redo"));
    }

    #[test]
    fn state_dir_follows_xdg() {
        let e = |k: &str| match k {
            "HOME" => Some("/h".to_string()),
            "XDG_STATE_HOME" => Some("/s".to_string()),
            _ => None,
        };
        assert_eq!(state_dir(&e).unwrap(), Path::new("/s/dgxer/run"));
        let e = |k: &str| (k == "HOME").then(|| "/h".to_string());
        assert_eq!(state_dir(&e).unwrap(), Path::new("/h/.local/state/dgxer/run"));
    }

    #[test]
    fn a_start_takes_the_server_off_the_list_of_owed_starts() {
        let d = tmp("owed").join("run");
        std::fs::create_dir_all(&d).unwrap();
        let named = |r: &str| RunRecord { recipe: r.into(), ..record_for(1, "/x") };
        write_owed_starts(&d, &[named("a"), named("b")]).unwrap();
        assert!(RunRecord::all(&d).is_empty());
        named("a").write(&d).unwrap();
        assert_eq!(owed_starts(&d).iter().map(|r| r.recipe.as_str()).collect::<Vec<_>>(), ["b"]);
        named("b").write(&d).unwrap();
        assert!(!owed_starts_file(&d).exists() && owed_starts(&d).is_empty());
    }

    #[test]
    fn a_start_that_gives_up_removes_its_own_record_alone() {
        let d = tmp("forget").join("run");
        let (mine, newer) = (record_for(1, "/x"), record_for(2, "/x"));
        let p = newer.write(&d).unwrap();
        mine.forget(&d);
        assert_eq!(RunRecord::read(&p).unwrap(), newer, "the newer server keeps its record");
        mine.write(&d).unwrap();
        let held = start_lock(&d, "r").unwrap();
        mine.forget(&d);
        assert!(p.exists(), "whoever holds the lock sees to the record");
        drop(held);
        mine.forget(&d);
        assert!(!p.exists());
    }

    fn record_for(pid: u32, exe: &str) -> RunRecord {
        RunRecord { recipe: "r".into(), pid, exe: exe.into(), host: "127.0.0.1".into(), port: 1, log: None, config: "/c".into(), started: 0, container: None, image_id: None, docker_options: None, args: None, cwd: None, key_from: None }
    }

    #[test]
    fn a_key_from_the_environment_is_known_by_its_variable() {
        let from = |lines: &str| key_from(&crate::settings::parse_print_config(lines));
        let (file, none, env) = ("api_key_file = \"/k\" # file /s.toml:3\n", "# api_key_file = (unset) # default\n", "# api_key = <set> # env DGX_API_KEY\n");
        assert_eq!(from(&format!("{none}{env}")).as_deref(), Some("DGX_API_KEY"));
        assert_eq!(from(&format!("{file}{env}")), None, "the recipe's key file counts");
        assert_eq!(from(&format!("api_key_file = \"/k\" # env DGX_API_KEY_FILE\n{env}")).as_deref(), Some("DGX_API_KEY_FILE"));
        assert_eq!(from(&format!("{none}# api_key = <set> # file /s.toml:4\n")), None);
        assert_eq!(from(&format!("{none}# api_key = (unset) # default\n")), None);
    }

    /// The variable that a start needs for the same key: DGX_API_KEY_FILE counts only when it names another file than the
    /// recipe does, and then the variable in the path of the recipe's own file counts.
    #[test]
    fn a_variable_that_names_the_recipes_own_key_file_is_not_needed() {
        let d = tmp("key-needs");
        let own = d.join(".local/share/key");
        std::fs::create_dir_all(own.parent().unwrap()).unwrap();
        std::fs::write(&own, "k").unwrap();
        std::fs::write(d.join("another"), "k").unwrap();
        std::os::unix::fs::symlink(&own, d.join("link")).unwrap();
        let store = crate::store::Store::load(None).unwrap();
        let recipe = |serve: &str| {
            let text = format!("[recipe]\nname = \"mine\"\nextends = \"qwen4\"\n[serve]\n{serve}");
            store.resolve_file(&crate::recipe::RecipeFile::parse(&text, "/cfg/mine.toml", None).unwrap()).unwrap()
        };
        let (names, plain) = (recipe("api_key_file = \"${XDG_DATA_HOME}/key\"\n"), recipe("port = 8101\n"));
        let at = |name: &str| d.join(name).display().to_string();
        let needs = |r: &crate::recipe::Resolved, from: Option<&str>, read: Option<String>, data: Option<String>| {
            let env = |v: &str| match v {
                "HOME" => Some(d.display().to_string()),
                "XDG_DATA_HOME" => data.clone(),
                _ => None,
            };
            key_needs(r, from.map(String::from), read.as_deref(), &env)
        };
        const VAR: Option<&str> = Some("DGX_API_KEY_FILE");
        assert_eq!(needs(&names, VAR, Some(at(".local/share/key")), None), None, "the recipe's own file");
        assert_eq!(needs(&names, VAR, Some(at("link")), None), None, "the same file by another path");
        assert_eq!(needs(&names, VAR, Some(at("another")), None).as_deref(), VAR);
        assert_eq!(needs(&names, VAR, Some(at("gone")), None).as_deref(), VAR);
        assert_eq!(needs(&plain, VAR, Some(at(".local/share/key")), None).as_deref(), VAR, "a recipe without a key file");
        // The recipe's file, with and without the variable in its path.
        assert_eq!(needs(&names, None, None, None), None);
        assert_eq!(needs(&names, None, None, Some(at("data"))).as_deref(), Some("XDG_DATA_HOME"));
        assert_eq!(needs(&names, None, None, Some(at(".local/share"))), None, "the variable has its default value");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_settings_of_a_start_are_read_from_its_arguments() {
        let args = ["start", "--recipe", "qwen4", "--set", "port=1", "--detach", "--set=api_key_file=/k", "--set", "host=::1"].map(String::from);
        assert_eq!(set_args(&args), ["port=1", "api_key_file=/k", "host=::1"]);
        assert!(set_args(&["start".to_string(), "--set".into()]).is_empty());
    }

    /// Every spelling that a release up to v1.12.1 took as a secret setting.
    #[test]
    fn a_record_keeps_no_arguments_with_a_secret_in_any_spelling() {
        for lhs in ["api_key", "serve.api_key", " serve.api_key", "serve. api_key", "serve.api_key ", " api_key "] {
            for args in [vec!["start".to_string(), "--set".into(), format!("{lhs}=zebra")], vec![format!("--set={lhs}=zebra")]] {
                assert_eq!(record_args(args), None, "{lhs:?}");
            }
        }
        let plain = vec!["--set".to_string(), "api_key_file=/k".into(), "--set".into(), "serve.lanes=4".into()];
        assert_eq!(record_args(plain.clone()), Some(plain));
    }

    /// A comment line, then the key's name: no setting's name, and a server read the key from its second line.
    #[test]
    fn arguments_with_a_name_that_is_none_are_not_used_again() {
        for lhs in ["# x\napi_key", "serve.# x\napi_key", "lanes\napi_key", "API_KEY", ""] {
            for args in [vec!["start".to_string(), "--set".into(), format!("{lhs}=zebra")], vec![format!("--set={lhs}=zebra")]] {
                assert_eq!(record_args(args), None, "{lhs:?}");
            }
        }
        let plain: Vec<String> = ["start", "--recipe=my recipe", "--set", "prepare.out=/w=1", "--set=lanes=4", "--image=a:b"].map(String::from).into();
        assert_eq!(record_args(plain.clone()), Some(plain));
    }

    #[test]
    fn an_environment_names_the_keys_variable() {
        let of = |e: &str| key_name_in(e.as_bytes());
        assert_eq!(of("A=1\0DGX_API_KEY=zebra\0B=2\0").as_deref(), Some("DGX_API_KEY"));
        assert_eq!(of("DGX_API_KEY=zebra\0DGX_API_KEY_FILE=/k\0").as_deref(), Some("DGX_API_KEY_FILE"));
        assert_eq!(of("DGX_API_KEY=zebra\0DGX_API_KEY_FILE= \0").as_deref(), Some("DGX_API_KEY"), "an empty one is absent");
        assert_eq!(of("DGX_API_KEY=zebra\0DGX_API_KEY_FILE=\u{a0}\u{2003}\0").as_deref(), Some("DGX_API_KEY"), "so are blanks outside ASCII");
        assert_eq!(of("DGX_API_KEY=\0XDGX_API_KEY=a\0DGX_API_KEYS=a\0A=DGX_API_KEY=a\0"), None);
    }

    #[test]
    fn records_round_trip_and_liveness_checks_the_executable() {
        let d = tmp("rec");
        let mut child = std::process::Command::new("sleep").arg("30").spawn().unwrap();
        let exe = pid_exe(child.id()).unwrap();
        let rec = record_for(child.id(), &exe);
        let p = rec.write(&d).unwrap();
        assert_eq!(RunRecord::read(&p).unwrap(), rec);
        assert_eq!(RunRecord::all(&d).len(), 1);
        assert_eq!(liveness(&rec), Liveness::Running);
        // The same pid with another recorded executable: a reused pid, never signalled.
        let other = record_for(child.id(), "/usr/bin/not-the-server");
        assert!(matches!(liveness(&other), Liveness::Other(_)));
        let p2 = other.write(&tmp("rec2")).unwrap();
        assert_eq!(stop(&other, &p2, Duration::from_secs(1), true).unwrap(), Stopped::PidReused(exe.clone()));
        assert!(!p2.exists());
        assert!(child.try_wait().unwrap().is_none(), "the refused stop must not signal the process");
        // The real record: SIGTERM ends sleep.
        assert_eq!(stop(&rec, &p, Duration::from_secs(5), false).unwrap(), Stopped::Exited);
        assert!(!p.exists());
        let _ = child.wait();
        assert_eq!(liveness(&rec), Liveness::Gone);
        assert_eq!(stop(&rec, &p, Duration::from_secs(1), false).unwrap(), Stopped::NotRunning);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A process that takes `linger` seconds to exit after SIGTERM, like a server that gives back 100 GiB: its main
    /// thread ends at once, which makes /proc/PID/exe unreadable, and another thread lives on. Returns once it is ready.
    fn slow_to_exit(linger: f32) -> (std::process::Child, RunRecord) {
        slow_to_exit_as("", linger)
    }

    /// With `name` as its command name, unless that is empty.
    fn slow_to_exit_as(name: &str, linger: f32) -> (std::process::Child, RunRecord) {
        let script = format!(
            "import ctypes, os, platform, signal, threading, time\n\
             if '{name}': ctypes.CDLL(None).prctl(15, b'{name}', 0, 0, 0)\n\
             go = threading.Event()\n\
             def rest():\n    go.wait(); time.sleep({linger}); os._exit(0)\n\
             threading.Thread(target=rest).start()\n\
             def term(*a):\n    go.set(); ctypes.CDLL(None).syscall({{'aarch64': 93, 'x86_64': 60}}[platform.machine()], 0)\n\
             signal.signal(signal.SIGTERM, term)\n\
             print('ready', flush=True)\n\
             while True: time.sleep(0.02)\n"
        );
        let py = std::fs::canonicalize("/usr/bin/python3").unwrap();
        let mut child = std::process::Command::new(&py).args(["-I", "-c", &script]).stdout(std::process::Stdio::piped()).spawn().unwrap();
        let mut line = String::new();
        std::io::BufRead::read_line(&mut std::io::BufReader::new(child.stdout.take().unwrap()), &mut line).unwrap();
        assert_eq!(line, "ready\n");
        let rec = record_for(child.id(), py.to_str().unwrap());
        assert_eq!(liveness(&rec), Liveness::Running);
        (child, rec)
    }

    /// The states of a process's threads, from /proc: "Z" for a zombie, and so on. Empty when it is gone.
    fn thread_states(pid: u32) -> String {
        let dir = std::fs::read_dir(format!("/proc/{pid}/task")).into_iter().flatten().flatten();
        dir.filter_map(|t| std::fs::read_to_string(t.path().join("stat")).ok()).filter_map(|s| s.rsplit(") ").next()?.chars().next()).collect()
    }

    #[test]
    fn stop_waits_until_every_thread_of_the_server_has_exited() {
        let d = tmp("slow-exit");
        let (mut child, rec) = slow_to_exit(1.5);
        let p = rec.write(&d).unwrap();
        let t0 = Instant::now();
        let r = stop(&rec, &p, Duration::from_secs(20), false).unwrap();
        let (took, states) = (t0.elapsed(), thread_states(rec.pid));
        assert!(states.chars().all(|c| c == 'Z'), "stop returned {r:?} after {took:?} while the server still exits: thread states {states}");
        assert_eq!(r, Stopped::Exited);
        assert!(took >= Duration::from_millis(1400), "{took:?}");
        assert!(!p.exists());
        let _ = child.wait();
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_stop_that_runs_out_of_time_keeps_the_record_and_the_next_one_waits() {
        let d = tmp("slow-exit2");
        let (mut child, rec) = slow_to_exit(2.0);
        let p = rec.write(&d).unwrap();
        let e = stop(&rec, &p, Duration::from_millis(300), false).unwrap_err().to_string();
        assert!(e.contains("still exiting"), "{e}");
        assert!(p.exists());
        assert_eq!(liveness(&rec), Liveness::Exiting);
        // Its executable cannot be read, but its command name can: a pid that runs something else is not "exiting".
        assert!(matches!(liveness(&record_for(rec.pid, "/usr/bin/not-the-server")), Liveness::Other(_)));
        // The second stop sends no signal and waits for the rest of the exit.
        assert_eq!(stop(&rec, &p, Duration::from_secs(20), false).unwrap(), Stopped::Exited);
        assert!(thread_states(rec.pid).chars().all(|c| c == 'Z'));
        assert_eq!(liveness(&rec), Liveness::Gone);
        assert!(!p.exists());
        let _ = child.wait();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A server that is exiting can still hold its memory: it counts as a running one until its last thread has ended.
    #[test]
    fn a_server_that_is_exiting_is_found_until_it_has_ended() {
        let (mut child, rec) = slow_to_exit_as("dgx-serve-cuda", 1.5);
        let found = || running_servers().into_iter().find(|(pid, _)| *pid == rec.pid).map(|(_, exe)| exe);
        // As long as its executable can be read, that counts, and not the command name.
        assert_eq!(found(), None);
        signal(rec.pid, "TERM").unwrap();
        let t0 = Instant::now();
        while pid_exe(rec.pid).is_ok() {
            assert!(t0.elapsed() < Duration::from_secs(1), "its main thread did not end");
            std::thread::sleep(Duration::from_millis(5));
        }
        let (seen, states) = (found(), thread_states(rec.pid));
        assert!(states.chars().any(|c| c != 'Z'), "it ended too early for this test: {states}");
        assert_eq!(seen.as_deref(), Some("dgx-serve-cuda (exiting)"));
        while thread_states(rec.pid).chars().any(|c| c != 'Z') {
            assert!(t0.elapsed() < Duration::from_secs(20), "it did not end");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(found(), None, "not collected yet, and without a thread");
        let _ = child.wait();
    }

    #[test]
    fn stop_kills_with_force_after_the_timeout() {
        let d = tmp("force");
        // A shell that ignores SIGTERM.
        let mut child = std::process::Command::new("sh").args(["-c", "trap '' TERM; while :; do sleep 1; done"]).spawn().unwrap();
        std::thread::sleep(Duration::from_millis(200));
        let rec = record_for(child.id(), &pid_exe(child.id()).unwrap());
        let p = rec.write(&d).unwrap();
        assert!(stop(&rec, &p, Duration::from_millis(500), false).unwrap_err().to_string().contains("--force"));
        assert!(p.exists());
        assert_eq!(stop(&rec, &p, Duration::from_millis(500), true).unwrap(), Stopped::Killed);
        let _ = child.wait();
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn health_reads_the_status_line() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let t = std::thread::spawn(move || {
            for code in ["200 OK", "503 Service Unavailable"] {
                let (mut s, _) = l.accept().unwrap();
                let mut b = [0u8; 256];
                let _ = s.read(&mut b);
                s.write_all(format!("HTTP/1.1 {code}\r\ncontent-length: 0\r\n\r\n").as_bytes()).unwrap();
            }
        });
        assert_eq!(health("0.0.0.0", port, Duration::from_secs(2)), Some(200));
        assert_eq!(health("127.0.0.1", port, Duration::from_secs(2)), Some(503));
        // The thread has ended and dropped the listener: the port closes. A process another test spawns at the same
        // time can hold a copy of the listener's descriptor until its exec closes it, so wait for that briefly.
        t.join().unwrap();
        let closed = (0..40).any(|_| {
            let free = !port_in_use("127.0.0.1", port);
            if !free {
                std::thread::sleep(Duration::from_millis(50));
            }
            free
        });
        assert!(closed, "port {port} still accepts connections 2 s after its listener closed");
        assert_eq!(health("127.0.0.1", port, Duration::from_millis(300)), None);
    }

    /// Answers every connection on `l` with an empty 200, as `/health` does.
    fn answer_200(l: TcpListener) {
        for s in l.incoming() {
            let Ok(mut s) = s else { return };
            let mut b = [0u8; 256];
            let _ = s.read(&mut b);
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n");
        }
    }

    /// Not a test of its own: the child of `wait_ready_wants_the_childs_own_socket`, a server on the port it is given.
    #[test]
    #[ignore = "helper process of wait_ready_wants_the_childs_own_socket"]
    fn health_helper() {
        if let Ok(port) = std::env::var("DGXER_TEST_HEALTH_PORT") {
            answer_200(TcpListener::bind(("127.0.0.1", port.parse().unwrap())).unwrap());
        }
    }

    #[test]
    fn wait_ready_wants_the_childs_own_socket() {
        // Another service took the port while the server was loading its weights, and its /health answers 200.
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || answer_200(l));
        let mut loading = std::process::Command::new("sleep").arg("30").spawn().unwrap();
        let r = wait_ready(&mut loading, "127.0.0.1", port, Duration::from_millis(1200));
        let _ = loading.kill();
        let _ = loading.wait();
        let e = r.expect_err("another process's 200 must not count as ready").to_string();
        assert!(e.contains("another process answers"), "{e}");

        // The child's own 200 does count.
        let free = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let mut server = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "native::tests::health_helper", "--ignored"])
            .env("DGXER_TEST_HEALTH_PORT", free.to_string())
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let r = wait_ready(&mut server, "127.0.0.1", free, Duration::from_secs(20));
        let _ = server.kill();
        let _ = server.wait();
        r.expect("the child's own server is ready");
    }

    #[test]
    fn a_container_is_ready_only_when_its_own_server_answers() {
        let probe = |pid: Option<u32>, port| container_answer(|| pid, "127.0.0.1", port, Duration::from_secs(1));
        // Another service took the port while the container was loading its weights, and its /health answers 200.
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || answer_200(l));
        let mut loading = std::process::Command::new("sleep").arg("30").spawn().unwrap();
        let other = probe(Some(loading.id()), port);
        // docker did not say which process it is: not known to be ours, so not ready yet.
        let unknown = probe(None, port);
        let _ = loading.kill();
        let _ = loading.wait();
        assert_eq!((other, unknown), (Answer::Other, Answer::Other));

        // The container's process is docker's init; the server is its child, and its 200 counts.
        let free = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let mut init = std::process::Command::new("sh")
            .args(["-c", "\"$0\" --exact native::tests::health_helper --ignored & c=$!; trap 'kill $c' TERM; wait $c; wait $c"])
            .arg(std::env::current_exe().unwrap())
            .env("DGXER_TEST_HEALTH_PORT", free.to_string())
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let t0 = Instant::now();
        let mut got = Answer::Nobody;
        while got == Answer::Nobody && t0.elapsed() < Duration::from_secs(20) {
            std::thread::sleep(Duration::from_millis(50));
            got = probe(Some(init.id()), free);
        }
        let _ = signal(init.id(), "TERM");
        let _ = init.wait();
        assert_eq!(got, Answer::Own);
    }

    #[test]
    fn doctor_reads_the_gpu_and_memory() {
        let ok = gpu_checks(Some("NVIDIA GB10, 12.1, 580.95.05, [N/A]\n"));
        assert_eq!(ok.iter().map(|c| c.level).collect::<Vec<_>>(), [Level::Ok, Level::Ok]);
        let old = gpu_checks(Some("NVIDIA H100, 9.0, 550.1, 81559 MiB\n"));
        assert_eq!(old.iter().map(|c| c.level).collect::<Vec<_>>(), [Level::Fail, Level::Fail]);
        assert!(old[0].detail.contains("12.1"));
        assert_eq!(gpu_checks(None)[0].level, Level::Fail);
        assert_eq!(gpu_checks(Some(""))[0].level, Level::Fail);
        let gib = mem_available_gib("MemTotal: 1 kB\nMemAvailable:   104857600 kB\n").unwrap();
        assert!((gib - 100.0).abs() < 1e-9);
        assert_eq!(Check::new(Level::Warn, "memory", "low").line(), "WARN  memory: low");
    }

    /// The server refuses when the bytes it asks for are more than MemAvailable, which /proc/meminfo states in kB.
    #[test]
    fn doctor_passes_with_image_input_exactly_when_the_server_starts() {
        let needed: u64 = 116 << 30;
        let gib = |kb: u64| mem_available_gib(&format!("MemAvailable: {kb} kB\n"));
        assert_eq!(image_memory_check(gib(needed / 1024), needed, None).level, Level::Ok);
        let under = image_memory_check(gib(needed / 1024 - 1), needed, None);
        assert_eq!(under.level, Level::Warn);
        assert!(under.detail.contains("needs 116.0") && under.detail.contains("kv_tokens"), "{}", under.detail);
        assert_eq!(image_memory_check(None, needed, None).level, Level::Warn);
        // What the server says is what doctor says: every line, in order, under the check's name.
        let said = "not enough memory\nTo get room:\npass_rows = 8192\nkv_tokens = 640";
        let told = image_memory_check(gib(needed / 1024 - 1), needed, Some(said));
        assert_eq!(told.line(), "WARN  memory: not enough memory\n      To get room:\n      pass_rows = 8192\n      kv_tokens = 640");
    }

    /// The disk a preparation needs is the recipe's: 50 GiB is enough for one model and not for the other.
    #[test]
    fn doctor_judges_the_disk_by_the_recipes_need() {
        let level = |free_gib: u64, need, prepared| disk_check(Some(free_gib << 30), need, prepared, Path::new("/w")).level;
        assert_eq!(level(50, Some(26), false), Level::Ok);
        assert_eq!(level(50, Some(206), false), Level::Warn);
        assert_eq!(level(206, Some(206), false), Level::Ok);
        assert_eq!(level(1, Some(206), true), Level::Ok);
        assert_eq!(level(1, None, false), Level::Ok);
        assert_eq!(disk_check(None, Some(26), false, Path::new("/w")).level, Level::Warn);
    }

    /// A container record is live only while its container runs the recorded image under a dgxer run label.
    #[test]
    fn container_state_needs_the_image_and_the_label() {
        assert_eq!(parse_container_state("true sha256:ab qwen4 4242\n", "sha256:ab"), (Liveness::Running, Some(4242)));
        assert_eq!(parse_container_state("false sha256:ab qwen4 0", "sha256:ab").0, Liveness::Gone);
        assert!(matches!(parse_container_state("true sha256:cd qwen4 7", "sha256:ab").0, Liveness::Other(_)));
        assert!(matches!(parse_container_state("true sha256:ab <no value> 7", "sha256:ab").0, Liveness::Other(_)));
        assert_eq!(parse_container_state("", "sha256:ab").0, Liveness::Gone);
    }

    /// Records written before the container fields existed still read (both default to None), and a native record
    /// writes neither field.
    #[test]
    fn a_secret_setting_keeps_the_arguments_out_of_the_record() {
        let v = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let plain = v(&["start", "--set", "api_key_file=/k", "--set", "port=8101"]);
        assert_eq!(record_args(plain.clone()), Some(plain));
        for a in [v(&["start", "--set", "api_key=s3"]), v(&["start", "--set=serve.api_key=s3"]), v(&["start", "--set", "serve.api_key=s3"])] {
            assert_eq!(record_args(a.clone()), None, "{a:?}");
        }
        // The server's own list of secret settings is this one.
        let src = include_str!("../../serving/src/config.rs");
        let mut redacted: Vec<&str> = src
            .lines()
            .filter(|l| l.trim_start().starts_with("row(\"") && l.contains(".redacted()"))
            .filter_map(|l| l.trim_start().strip_prefix("row(\"")?.split('"').next())
            .collect();
        redacted.sort();
        assert_eq!(redacted, SECRET_SETTINGS);
    }

    #[test]
    fn old_records_still_read() {
        let old = r#"{"recipe":"qwen4","pid":7,"exe":"/b","host":"127.0.0.1","port":8011,"log":null,"config":"/c","started":1}"#;
        let r: RunRecord = serde_json::from_str(old).unwrap();
        assert_eq!((r.container, r.image_id), (None, None));
        let t = serde_json::to_string(&record_for(1, "/b")).unwrap();
        assert!(!t.contains("container") && !t.contains("image_id"), "{t}");
    }
}
