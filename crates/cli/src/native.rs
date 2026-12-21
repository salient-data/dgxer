//! The native backend at run time: where the source tree and the binaries are, the run records that `dgxer start`
//! writes and `dgxer stop` and `dgxer status` read, the health probe, and the host checks of `dgxer doctor`.
//!
//! A run record is `${XDG_STATE_HOME:-~/.local/state}/dgxer/run/<recipe>.json`: the server's pid, its executable,
//! the address it serves, its log and config file. `stop` and `status` act on a pid only while `/proc/<pid>/exe`
//! still names the recorded executable, so a pid the kernel has reused for another program is never signalled.

use crate::plan::Cmd;
use anyhow::{Context as _, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// A dgxer source tree: the workspace manifest and the prepare script.
pub fn is_repo(dir: &Path) -> bool {
    dir.join("Cargo.toml").is_file() && dir.join("tools/prepare-weights.sh").is_file()
}

/// The source tree the native commands use, in order: `explicit` (`--repo`), the current directory when it is a
/// dgxer source tree, then the installer's copy beside the running `dgxer`
/// (`versions/<tag>/<family>/bin/dgxer` -> `versions/<tag>/src`).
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
    if let Some(src) = exe.and_then(|e| e.parent()).map(|bin| bin.join("../../src")) {
        if is_repo(&src) {
            return Ok(std::fs::canonicalize(&src).unwrap_or(src));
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

/// The native build: the serve binary, then the packer that `dgxer prepare` runs.
pub fn build_cmds(family: &str, target: &Path) -> Vec<Cmd> {
    let env = vec![("DGX_MODEL".to_string(), family.to_string()), ("CARGO_TARGET_DIR".to_string(), target.display().to_string())];
    let cargo = |rest: &[&str]| Cmd { env: env.clone(), argv: ["cargo", "build", "--release", "--locked"].iter().chain(rest).map(|s| s.to_string()).collect() };
    vec![cargo(&["-p", "dgx-serving", "--bin", "dgx-serve-cuda"]), cargo(&["-p", "dgx-loader", "--example", "weights"])]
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
        Ok(p)
    }
    pub fn read(path: &Path) -> Result<RunRecord> {
        let t = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&t).with_context(|| format!("{} is not a dgxer run record", path.display()))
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

/// What `/proc/<pid>/exe` says about a recorded server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Liveness {
    /// The pid runs the recorded executable.
    Running,
    /// No process has that pid.
    Gone,
    /// The pid runs another executable (the server exited and the pid was reused), or its exe cannot be read.
    Other(String),
}

/// The executable a pid runs, as the kernel reports it, without the " (deleted)" suffix it adds once the file was
/// replaced (an update) or removed.
pub fn pid_exe(pid: u32) -> std::io::Result<String> {
    let p = std::fs::read_link(format!("/proc/{pid}/exe"))?;
    let s = p.display().to_string();
    Ok(s.strip_suffix(" (deleted)").map(str::to_string).unwrap_or(s))
}

pub fn liveness(rec: &RunRecord) -> Liveness {
    if !Path::new(&format!("/proc/{}", rec.pid)).exists() {
        return Liveness::Gone;
    }
    match pid_exe(rec.pid) {
        Ok(e) if e == rec.exe => Liveness::Running,
        Ok(e) => Liveness::Other(e),
        Err(e) => Liveness::Other(format!("(unreadable: {e})")),
    }
}

/// The address to probe for a server bound to `host`: a wildcard bind is reached on the loopback address.
pub fn probe_host(host: &str) -> &str {
    match host {
        "" | "0.0.0.0" => "127.0.0.1",
        "::" | "[::]" => "::1",
        h => h,
    }
}

/// `GET /health` once: the HTTP status, or None when nothing answers within `timeout`.
pub fn health(host: &str, port: u16, timeout: Duration) -> Option<u16> {
    let h = probe_host(host);
    let addr = (h, port).to_socket_addrs().ok()?.next()?;
    let mut s = TcpStream::connect_timeout(&addr, timeout).ok()?;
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

/// Something already accepts connections on the address a server would bind.
pub fn port_in_use(host: &str, port: u16) -> bool {
    let h = probe_host(host);
    match (h, port).to_socket_addrs().ok().and_then(|mut a| a.next()) {
        Some(addr) => TcpStream::connect_timeout(&addr, Duration::from_millis(500)).is_ok(),
        None => false,
    }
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
}

/// Stops a recorded server: SIGTERM, wait up to `timeout` for it to exit, then SIGKILL when `force`. Refuses a pid
/// that runs another executable. Removes the record once the server is gone.
pub fn stop(rec: &RunRecord, record_path: &Path, timeout: Duration, force: bool) -> Result<Stopped> {
    match liveness(rec) {
        Liveness::Gone => {
            let _ = std::fs::remove_file(record_path);
            return Ok(Stopped::NotRunning);
        }
        Liveness::Other(e) => {
            let _ = std::fs::remove_file(record_path);
            bail!(
                "pid {} now runs {e}, not the recorded {}: the server exited earlier and the pid was reused; nothing was signalled, the stale record is removed",
                rec.pid,
                rec.exe
            );
        }
        Liveness::Running => {}
    }
    signal(rec.pid, "TERM")?;
    let t0 = Instant::now();
    while t0.elapsed() < timeout {
        if liveness(rec) != Liveness::Running {
            let _ = std::fs::remove_file(record_path);
            return Ok(Stopped::Exited);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    if !force {
        bail!("pid {} ({}) still runs {} s after SIGTERM; run dgxer stop --force to kill it", rec.pid, rec.exe, timeout.as_secs());
    }
    if liveness(rec) == Liveness::Running {
        signal(rec.pid, "KILL")?;
    }
    let t1 = Instant::now();
    while liveness(rec) == Liveness::Running && t1.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(100));
    }
    if liveness(rec) == Liveness::Running {
        bail!("pid {} survived SIGKILL", rec.pid);
    }
    let _ = std::fs::remove_file(record_path);
    Ok(Stopped::Killed)
}

/// Native dgxer servers running now, from /proc: (pid, executable) for every process whose executable is a
/// dgx-serve-cuda binary (installed as dgx-serve-cuda-<model>), recorded or not.
pub fn running_servers() -> Vec<(u32, String)> {
    let mut v = Vec::new();
    for e in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else { continue };
        let Ok(exe) = pid_exe(pid) else { continue };
        let name = Path::new(&exe).file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
        if name == "dgx-serve-cuda" || name.starts_with("dgx-serve-cuda-") {
            v.push((pid, exe));
        }
    }
    v.sort();
    v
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
    let major: Option<u32> = g.driver.split('.').next().and_then(|m| m.parse().ok());
    match major {
        Some(m) if m >= DRIVER_MIN => v.push(Check::new(Level::Ok, "driver", g.driver.clone())),
        Some(_) => v.push(Check::new(Level::Fail, "driver", format!("{} is below {DRIVER_MIN}", g.driver))),
        None => v.push(Check::new(Level::Warn, "driver", format!("cannot read the version {:?}", g.driver))),
    }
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

/// Runs a command and returns its stdout when it exits 0.
pub fn output_of(argv: &[&str]) -> Option<String> {
    let out = std::process::Command::new(argv[0]).args(&argv[1..]).output().ok()?;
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

/// Waits until `/health` answers 200, the child exits, or `timeout` passes.
pub fn wait_ready(child: &mut std::process::Child, host: &str, port: u16, timeout: Duration) -> Result<Duration> {
    let t0 = Instant::now();
    loop {
        if let Some(st) = child.try_wait()? {
            bail!("the server exited during boot ({st})");
        }
        if health(host, port, Duration::from_secs(1)) == Some(200) {
            return Ok(t0.elapsed());
        }
        if t0.elapsed() >= timeout {
            bail!("no 200 from /health on {}:{port} within {} s (the server is still booting or stuck; it keeps running)", probe_host(host), timeout.as_secs());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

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
    fn build_goes_to_a_target_per_family() {
        let r = Path::new("/src");
        assert_eq!(family_target(r, "qwen4", None), Path::new("/src/target-qwen4"));
        assert_eq!(family_target(r, "qwen4", Some("")), Path::new("/src/target-qwen4"));
        assert_eq!(family_target(r, "qwen4", Some("/t")), Path::new("/t"));
        let c = build_cmds("qwen38", Path::new("/src/target-qwen38"));
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].shell(), "DGX_MODEL=qwen38 CARGO_TARGET_DIR=/src/target-qwen38 cargo build --release --locked -p dgx-serving --bin dgx-serve-cuda");
        assert!(c[1].shell().ends_with("-p dgx-loader --example weights"));
        use crate::settings::Tool;
        assert_eq!(Tool::Serve.built(Path::new("/t")), Path::new("/t/release/dgx-serve-cuda"));
        assert_eq!(Tool::Weights.built(Path::new("/t")), Path::new("/t/release/examples/weights"));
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

    fn record_for(pid: u32, exe: &str) -> RunRecord {
        RunRecord { recipe: "r".into(), pid, exe: exe.into(), host: "127.0.0.1".into(), port: 1, log: None, config: "/c".into(), started: 0 }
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
        assert!(stop(&other, &p2, Duration::from_secs(1), true).unwrap_err().to_string().contains("nothing was signalled"));
        assert!(child.try_wait().unwrap().is_none(), "the refused stop must not signal the process");
        // The real record: SIGTERM ends sleep.
        assert_eq!(stop(&rec, &p, Duration::from_secs(5), false).unwrap(), Stopped::Exited);
        assert!(!p.exists());
        let _ = child.wait();
        assert_eq!(liveness(&rec), Liveness::Gone);
        assert_eq!(stop(&rec, &p, Duration::from_secs(1), false).unwrap(), Stopped::NotRunning);
        let _ = std::fs::remove_dir_all(&d);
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
}
