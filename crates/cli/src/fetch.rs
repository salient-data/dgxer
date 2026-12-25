//! The download of a checkpoint for `dgxer setup`: the files that a manifest in `tools/weights/` pins, from the Hugging Face
//! Hub into its normal cache, with the host's `curl`.
//!
//! The cache keeps the layout of `hf download`, which `tools/prepare-weights.sh` needs: `blobs/<sha256>` holds a file and
//! `snapshots/<revision>/<path>` is a relative link to it. A file that is there at its pinned size is not fetched again,
//! whoever put it there. The preparation checks every SHA-256 afterwards, so this module compares sizes only.

use anyhow::{Context as _, Result, anyhow, bail};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub const HUB: &str = "https://huggingface.co";
/// Files fetched at once.
const AT_ONCE: usize = 4;
/// Failures in a row, without a new byte, after which a file is given up.
const TRIES: u32 = 6;

/// One file of a checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubFile {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

/// The `hub` rows of a manifest.
pub fn hub_files(manifest: &str) -> Result<Vec<HubFile>> {
    let mut v = Vec::new();
    for l in manifest.lines().filter(|l| l.starts_with("hub\t")) {
        let f: Vec<&str> = l.split('\t').collect();
        let [_, path, bytes, sha] = f.as_slice() else { bail!("the manifest has a damaged line: {l}") };
        let inside = !path.is_empty() && Path::new(path).components().all(|c| matches!(c, Component::Normal(_)));
        if !inside || sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!("the manifest has a damaged line: {l}");
        }
        v.push(HubFile { path: path.to_string(), bytes: bytes.parse().with_context(|| format!("the manifest has a damaged line: {l}"))?, sha256: sha.to_string() });
    }
    if v.is_empty() {
        bail!("the manifest lists no file");
    }
    Ok(v)
}

/// The manifest's file name for a recipe's `prepare.checkpoint` and a revision, as `tools/prepare-weights.sh` names it.
pub fn manifest_name(checkpoint: &str, revision: &str) -> String {
    let name = if checkpoint == "qwen4" { "qwen4-nvfp4" } else { checkpoint };
    format!("{name}-{}.manifest", revision.get(..8).unwrap_or(revision))
}

/// One checkpoint in the cache.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    pub repo: String,
    pub revision: String,
    /// `<cache>/models--<owner>--<name>`.
    pub dir: PathBuf,
    pub files: Vec<HubFile>,
}

/// The revision that the preparation will take: the newest accepted one whose snapshot folder exists, else the newest.
pub fn pick_revision(cache: &Path, accepted: &[(String, String)]) -> Option<(String, String)> {
    let there = |(repo, rev): &&(String, String)| cache.join(folder(repo)).join("snapshots").join(rev).is_dir();
    accepted.iter().find(there).or(accepted.first()).cloned()
}

/// A repository's folder in the cache.
pub fn folder(repo: &str) -> String {
    format!("models--{}", repo.replace('/', "--"))
}

fn size(p: &Path) -> Option<u64> {
    std::fs::metadata(p).ok().filter(|m| m.is_file()).map(|m| m.len())
}

impl Checkpoint {
    fn link(&self, f: &HubFile) -> PathBuf {
        self.dir.join("snapshots").join(&self.revision).join(&f.path)
    }
    fn blob(&self, f: &HubFile) -> PathBuf {
        self.dir.join("blobs").join(&f.sha256)
    }
    fn part(&self, f: &HubFile) -> PathBuf {
        self.dir.join("blobs").join(format!("{}.dgxer-part", f.sha256))
    }
    /// The files that are not in the snapshot at their size.
    pub fn missing(&self) -> Vec<&HubFile> {
        self.files.iter().filter(|f| size(&self.link(f)) != Some(f.bytes)).collect()
    }
    pub fn total(&self) -> u64 {
        self.files.iter().map(|f| f.bytes).sum()
    }
    /// The bytes that are still to come; what an interrupted download left counts as there.
    pub fn left(&self) -> u64 {
        self.missing().iter().map(|f| f.bytes - self.have(f)).sum()
    }
    /// The bytes of a missing file that are on the disk.
    fn have(&self, f: &HubFile) -> u64 {
        if size(&self.blob(f)) == Some(f.bytes) { f.bytes } else { size(&self.part(f)).unwrap_or(0).min(f.bytes) }
    }

    /// Puts a finished file into the snapshot.
    fn place(&self, f: &HubFile) -> Result<()> {
        let link = self.link(f);
        let up = "../".repeat(f.path.split('/').count() + 1);
        std::fs::create_dir_all(link.parent().expect("inside a folder"))?;
        match std::fs::symlink_metadata(&link) {
            // A link to a file of another size: the link goes, the file stays.
            Ok(m) if m.is_symlink() => std::fs::remove_file(&link)?,
            Ok(_) => bail!("{} is there with another size than this checkpoint's file: move it away, then run dgxer setup again", link.display()),
            Err(_) => {}
        }
        std::os::unix::fs::symlink(format!("{up}blobs/{}", f.sha256), &link).with_context(|| format!("creating {}", link.display()))
    }

    /// Takes a file with wrong content out of the cache, so that it is fetched again.
    pub fn drop_file(&self, f: &HubFile) -> Result<()> {
        let link = self.link(f);
        let real = std::fs::canonicalize(&link).with_context(|| format!("reading {}", link.display()))?;
        // Only inside this checkpoint's folder.
        if !real.starts_with(std::fs::canonicalize(&self.dir)?) {
            bail!("{} lies outside the cache: remove it yourself", real.display());
        }
        std::fs::remove_file(&real)?;
        if real != link {
            let _ = std::fs::remove_file(&link);
        }
        Ok(())
    }
}

/// Where a download comes from, and with what.
pub struct Source {
    /// [`HUB`], or a mirror that `HF_ENDPOINT` names.
    pub base: String,
    /// The token that `hf auth login` left. It is used only after the Hub refused without one, and only for [`HUB`].
    pub token: Option<String>,
}

impl Source {
    pub fn from_env(env: &dyn Fn(&str) -> Option<String>) -> Source {
        let base = env("HF_ENDPOINT").map(|v| v.trim_end_matches('/').to_string()).filter(|v| !v.is_empty()).unwrap_or_else(|| HUB.into());
        let var = |k: &str| env(k).filter(|v| !v.is_empty());
        let home = var("HF_HOME").map(PathBuf::from).or_else(|| var("XDG_CACHE_HOME").map(|c| PathBuf::from(c).join("huggingface"))).or_else(|| var("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface")));
        let file = var("HF_TOKEN_PATH").map(PathBuf::from).or_else(|| home.map(|h| h.join("token")));
        let token = var("HF_TOKEN").or_else(|| file.and_then(|f| std::fs::read_to_string(f).ok())).map(|t| t.trim().to_string());
        // One word of plain characters: it goes into curl's configuration.
        let token = token.filter(|t| !t.is_empty() && base == HUB && t.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'));
        Source { base, token }
    }
}

/// A variable of `huggingface_hub` that forbids every download.
pub fn offline(env: &dyn Fn(&str) -> Option<String>) -> bool {
    ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"].iter().any(|k| env(k).is_some_and(|v| ["1", "on", "yes", "true"].contains(&v.to_lowercase().as_str())))
}

/// A path as a part of an address: every byte except the unreserved ones and `/` in percent form.
fn in_url(path: &str) -> String {
    path.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-._~/".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// What one run of curl meant.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Outcome {
    Done,
    /// Try again after this time; `fresh`: from the first byte.
    Again { wait: Duration, fresh: bool, why: String },
    /// Try again with the token.
    Refused(u16),
    Fatal(String),
}

/// Reads curl's exit code, the HTTP status and `Retry-After`. `right_size`: the file on the disk has its pinned size.
fn outcome(rc: i32, status: u16, retry_after: &str, right_size: bool, attempt: u32, stderr: &str) -> Outcome {
    let pause = Duration::from_secs([2, 5, 10, 20, 30][attempt.min(4) as usize]);
    let again = |wait, fresh, why: &str| Outcome::Again { wait, fresh, why: why.into() };
    match (rc, status) {
        (0, _) if right_size => Outcome::Done,
        // A login page of a network, or a proxy's message.
        (0, _) => again(pause, true, "the answer was not the file: does this network ask for a login in a browser?"),
        (_, 401 | 403) => Outcome::Refused(status),
        (_, 404) => Outcome::Fatal("the Hub does not have this file at this revision (404)".into()),
        (_, 416) | (33, _) => again(Duration::ZERO, true, "the server does not go on in the middle of a file"),
        (_, 429) => again(Duration::from_secs(retry_after.trim().parse::<u64>().unwrap_or(30).clamp(1, 600)), false, "the Hub asks to wait (429)"),
        (_, s) if s >= 500 => again(pause, false, &format!("the server has a problem ({s})")),
        (_, s) if s >= 400 => Outcome::Fatal(format!("the server refused the file ({s})")),
        (23, _) => Outcome::Fatal("the file could not be written: is the disk full?".into()),
        (60 | 77, _) => Outcome::Fatal(format!("the server's certificate is not trusted: {}", crate::term::plain(stderr, 200))),
        _ => again(pause, false, &format!("no connection: {}", crate::term::plain(stderr, 160))),
    }
}

struct Running {
    file: usize,
    child: Child,
}

struct State {
    done: bool,
    attempt: u32,
    /// The bytes that were there at the last failure: progress starts the count of failures again.
    had: u64,
    not_before: Instant,
}

/// How a download goes, for the progress line.
#[derive(Debug, Clone, Default)]
pub struct Progress {
    pub have: u64,
    pub total: u64,
    /// Bytes a second over the last seconds.
    pub rate: f64,
    /// Why some file waits, when one does.
    pub waits: Option<String>,
}

impl Progress {
    pub fn line(&self) -> String {
        let pct = if self.total == 0 { 100 } else { (self.have as u128 * 100 / self.total as u128) as u64 };
        let g = |b: u64| b as f64 / f64::from(1u32 << 30);
        let mut s = format!("  download   {} {pct:>3}%  {:.1} of {:.1} GiB", crate::term::bar(self.have, self.total, 12), g(self.have), g(self.total));
        match &self.waits {
            Some(w) if self.rate < 1e4 => s.push_str(&format!("  waiting: {w}")),
            _ if self.rate >= 1e4 => {
                let left = Duration::from_secs_f64((self.total - self.have) as f64 / self.rate);
                s.push_str(&format!("  {:.0} MB/s  {} left", self.rate / 1e6, about(left)));
            }
            _ => {}
        }
        s
    }
}

/// A time to come, without false precision.
pub fn about(d: Duration) -> String {
    match d.as_secs() {
        s @ 0..=59 => format!("{s} s"),
        s @ 60..=5399 => format!("{} min", s.div_ceil(60)),
        s => format!("{} h {} min", s / 3600, s % 3600 / 60),
    }
}

/// Fetches what is missing. `tick` gets the progress several times a second and answers false to stop; the parts stay then.
/// Returns false when it was stopped.
pub fn fetch(c: &Checkpoint, src: &Source, tick: &mut dyn FnMut(&Progress) -> bool, note: &mut dyn FnMut(&str)) -> Result<bool> {
    let files: Vec<HubFile> = c.missing().into_iter().cloned().collect();
    if files.is_empty() {
        return Ok(true);
    }
    let blobs = c.dir.join("blobs");
    std::fs::create_dir_all(&blobs).with_context(|| format!("creating {}", blobs.display()))?;
    let now = Instant::now();
    let mut st: Vec<State> = files.iter().map(|f| State { done: false, attempt: 0, had: c.have(f), not_before: now }).collect();
    // The largest first, so that the last minutes do not wait for one file.
    let mut order: Vec<usize> = (0..files.len()).collect();
    order.sort_by_key(|i| std::cmp::Reverse(files[*i].bytes));
    let mut running: Vec<Running> = Vec::new();
    let (mut with_token, mut waits) = (false, None);
    let already = c.total() - files.iter().map(|f| f.bytes).sum::<u64>();
    let mut seen: std::collections::VecDeque<(Instant, u64)> = Default::default();

    let end = loop {
        // Collect the ones that ended.
        let mut failed = None;
        let mut i = 0;
        while i < running.len() {
            if running[i].child.try_wait()?.is_none() {
                i += 1;
                continue;
            }
            let r = running.swap_remove(i);
            let (f, s) = (&files[r.file], &mut st[r.file]);
            let o = r.child.wait_with_output()?;
            let said = String::from_utf8_lossy(&o.stdout).to_string();
            let (status, after) = said.split_once('\t').unwrap_or((&said, ""));
            let part = c.part(f);
            let have = size(&part).unwrap_or(0);
            if have > s.had {
                s.attempt = 0;
            }
            s.had = have;
            match outcome(o.status.code().unwrap_or(-1), status.trim().parse().unwrap_or(0), after, have == f.bytes, s.attempt, &String::from_utf8_lossy(&o.stderr)) {
                Outcome::Done => {
                    std::fs::rename(&part, c.blob(f)).with_context(|| format!("writing {}", c.blob(f).display()))?;
                    c.place(f)?;
                    s.done = true;
                    waits = None;
                }
                Outcome::Refused(_) if src.token.is_some() && !with_token => {
                    note("The Hub asks for an account: using the login that hf left on this machine.");
                    with_token = true;
                }
                // Another file met the refusal first; this one goes again with the token.
                Outcome::Refused(_) if with_token && s.attempt == 0 => s.attempt = 1,
                Outcome::Refused(code) => {
                    failed = Some(anyhow!(
                        "the Hub refuses {} ({code}). Accept the model's terms at {HUB}/{} with your account, log in on this machine (hf auth login, or put a token in ~/.cache/huggingface/token), then run dgxer setup again",
                        c.repo, c.repo
                    ));
                }
                Outcome::Fatal(why) => failed = Some(anyhow!("{}: {why}", f.path)),
                Outcome::Again { wait, fresh, why } => {
                    if fresh {
                        let _ = std::fs::remove_file(&part);
                        s.had = 0;
                    }
                    s.attempt += 1;
                    if s.attempt >= TRIES {
                        failed = Some(anyhow!("{}: {why}. What is there stays: run dgxer setup again to go on", f.path));
                    } else {
                        note(&format!("{}: {why}; trying again", f.path));
                        s.not_before = Instant::now() + wait;
                        waits = Some(crate::term::plain(&why, 24));
                    }
                }
            }
        }
        if let Some(e) = failed {
            break Err(e);
        }
        if st.iter().all(|s| s.done) {
            break Ok(true);
        }
        // Start the next ones.
        for &i in &order {
            if running.len() >= AT_ONCE {
                break;
            }
            if st[i].done || st[i].not_before > Instant::now() || running.iter().any(|r| r.file == i) {
                continue;
            }
            let f = &files[i];
            // Whole already: from another download, or only the link is missing.
            let whole = if size(&c.blob(f)) == Some(f.bytes) {
                true
            } else {
                match size(&c.part(f)) {
                    Some(n) if n == f.bytes => {
                        std::fs::rename(c.part(f), c.blob(f))?;
                        true
                    }
                    Some(n) if n > f.bytes => {
                        std::fs::remove_file(c.part(f))?;
                        false
                    }
                    _ => false,
                }
            };
            if whole {
                c.place(f)?;
                st[i].done = true;
                continue;
            }
            running.push(Running { file: i, child: start(c, f, src, with_token)? });
        }
        // Progress.
        let have = already + files.iter().zip(&st).map(|(f, s)| if s.done { f.bytes } else { c.have(f) }).sum::<u64>();
        let t = Instant::now();
        seen.push_back((t, have));
        while seen.len() > 2 && t - seen[0].0 > Duration::from_secs(10) {
            seen.pop_front();
        }
        let dt = (t - seen[0].0).as_secs_f64();
        let rate = if dt > 1.0 { have.saturating_sub(seen[0].1) as f64 / dt } else { 0.0 };
        if !tick(&Progress { have, total: c.total(), rate, waits: waits.clone() }) {
            break Ok(false);
        }
        std::thread::sleep(Duration::from_millis(250));
    };
    for r in &mut running {
        let _ = r.child.kill();
        let _ = r.child.wait();
    }
    end
}

/// One curl for one file. It goes on where the part ends.
fn start(c: &Checkpoint, f: &HubFile, src: &Source, with_token: bool) -> Result<Child> {
    use std::io::Write as _;
    let https = src.base.starts_with("https://");
    let url = format!("{}/{}/resolve/{}/{}", src.base, c.repo, c.revision, in_url(&f.path));
    let token = src.token.as_ref().filter(|_| with_token);
    let mut cmd = Command::new("curl");
    cmd.args(["-sS", "-f", "-L", "--proto", if https { "=https" } else { "=http,https" }, "--proto-redir", if https { "=https" } else { "=http,https" }]);
    if https {
        cmd.arg("--tlsv1.2");
    }
    cmd.args(["--connect-timeout", "20", "--speed-limit", "1000", "--speed-time", "60", "-C", "-", "-w", "%{http_code}\t%header{retry-after}", "-o"]);
    cmd.arg(c.part(f));
    if token.is_some() {
        cmd.args(["-K", "-"]);
    }
    cmd.arg(url);
    cmd.stdin(if token.is_some() { Stdio::piped() } else { Stdio::null() }).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().context("running curl (is it installed?)")?;
    if let Some(t) = token {
        // On standard input, so that the token is in no command line. curl does not send it on to another server.
        child.stdin.take().expect("piped").write_all(format!("header = \"Authorization: Bearer {t}\"\n").as_bytes())?;
    }
    Ok(child)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHA: &str = "18e032207305f8b8c5f544c29edc2d9d239d0aa043a46d50b7ce3529690307d7";

    fn checkpoint(name: &str) -> Checkpoint {
        let dir = std::env::temp_dir().join(format!("dgxer-fetch-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let f = |path: &str, sha: String| HubFile { path: path.into(), bytes: 4, sha256: sha };
        Checkpoint { repo: "nvidia/X".into(), revision: "00b1".into(), dir, files: vec![f("config.json", SHA.into()), f("sub/a.json", SHA.replace('1', "2"))] }
    }

    #[test]
    fn the_shipped_manifests_are_read_and_a_path_outside_is_refused() {
        for (n, files) in [("qwen4-nvfp4-00b1f612", 27), ("fp4local-3c1a551a", 34), ("nvfp4-fc694b54", 25)] {
            let t = std::fs::read_to_string(format!("{}/../../tools/weights/{n}.manifest", env!("CARGO_MANIFEST_DIR"))).unwrap();
            assert_eq!(hub_files(&t).unwrap().len(), files, "{n}");
        }
        for p in ["../x", "/etc/x", "a/../../x", ""] {
            assert!(hub_files(&format!("hub\t{p}\t1\t{SHA}\n")).is_err(), "{p:?}");
        }
        assert!(hub_files("# nothing\n").is_err());
    }

    /// The manifest names are those of tools/prepare-weights.sh, for every built-in recipe.
    #[test]
    fn every_builtin_recipe_has_its_manifest() {
        let st = crate::store::Store::load(None).unwrap();
        for (n, _) in crate::store::BUILTIN {
            let r = st.resolve(n).unwrap();
            for (_, rev) in r.accepted_revisions() {
                let m = manifest_name(r.str("prepare", "checkpoint").unwrap(), &rev);
                assert!(Path::new(&format!("{}/../../tools/weights/{m}", env!("CARGO_MANIFEST_DIR"))).is_file(), "{m}");
            }
        }
    }

    #[test]
    fn a_finished_file_is_linked_as_the_hub_cache_has_it() {
        let c = checkpoint("place");
        std::fs::create_dir_all(c.dir.join("blobs")).unwrap();
        std::fs::write(c.part(&c.files[1]), b"ab").unwrap();
        assert_eq!((c.left(), c.total(), c.missing().len()), (6, 8, 2));
        for f in &c.files {
            std::fs::write(c.blob(f), b"abcd").unwrap();
            c.place(f).unwrap();
        }
        assert_eq!(std::fs::read_link(c.link(&c.files[1])).unwrap(), Path::new(&format!("../../../blobs/{}", c.files[1].sha256)));
        assert_eq!((c.left(), c.missing().len()), (0, 0));
        // A file with wrong content goes, and is missing again.
        c.drop_file(&c.files[0]).unwrap();
        assert_eq!(c.missing(), [&c.files[0]]);
        let _ = std::fs::remove_dir_all(&c.dir);
    }

    #[test]
    fn the_revision_is_the_one_that_the_preparation_takes() {
        let cache = std::env::temp_dir().join(format!("dgxer-fetch-rev-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        let acc = [("n/New".to_string(), "aaa".to_string()), ("n/Old".to_string(), "bbb".to_string())];
        assert_eq!(pick_revision(&cache, &acc).unwrap().1, "aaa");
        std::fs::create_dir_all(cache.join("models--n--Old/snapshots/bbb")).unwrap();
        assert_eq!(pick_revision(&cache, &acc).unwrap().1, "bbb");
        std::fs::create_dir_all(cache.join("models--n--New/snapshots/aaa")).unwrap();
        assert_eq!(pick_revision(&cache, &acc).unwrap().1, "aaa");
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[test]
    fn each_answer_of_a_server_has_its_next_step() {
        let o = |rc, status, after: &str, right| outcome(rc, status, after, right, 0, "curl: (7) no route");
        assert_eq!(o(0, 206, "", true), Outcome::Done);
        assert!(matches!(o(0, 200, "", false), Outcome::Again { fresh: true, .. }));
        assert_eq!(o(22, 403, "", false), Outcome::Refused(403));
        assert!(matches!(o(22, 404, "", false), Outcome::Fatal(_)));
        assert!(matches!(o(22, 416, "", false), Outcome::Again { fresh: true, .. }));
        assert!(matches!(o(33, 200, "", false), Outcome::Again { fresh: true, .. }));
        assert!(matches!(o(22, 429, "7", false), Outcome::Again { wait, fresh: false, .. } if wait == Duration::from_secs(7)));
        assert!(matches!(o(22, 503, "", false), Outcome::Again { fresh: false, .. }));
        assert!(matches!(o(23, 200, "", false), Outcome::Fatal(w) if w.contains("disk")));
        assert!(matches!(o(18, 200, "", false), Outcome::Again { fresh: false, .. }));
        assert!(matches!(o(7, 0, "", false), Outcome::Again { fresh: false, .. }));
    }

    #[test]
    fn a_token_is_for_the_hub_alone() {
        let with = |k: &'static str, v: &'static str| move |q: &str| if q == "HF_TOKEN" { Some("hf_abc".to_string()) } else { (q == k).then(|| v.to_string()) };
        assert_eq!(Source::from_env(&with("X", "")).token.as_deref(), Some("hf_abc"));
        let m = Source::from_env(&with("HF_ENDPOINT", "http://mirror.example/"));
        assert_eq!((m.base.as_str(), m.token), ("http://mirror.example", None));
        // A value that would add a line to curl's configuration is no token.
        assert_eq!(Source::from_env(&|q| (q == "HF_TOKEN").then(|| "a\"\nurl = \"x".to_string())).token, None);
        assert!(offline(&|q| (q == "HF_HUB_OFFLINE").then(|| "1".to_string())));
        assert!(!offline(&|_| None));
    }

    #[test]
    fn the_progress_line_fits_80_columns() {
        let p = Progress { have: 100 << 30, total: 124 << 30, rate: 112.4e6, waits: None };
        assert!(p.line().len() < 80, "{}", p.line());
        assert!(p.line().ends_with("112 MB/s  4 min left"), "{}", p.line());
        let w = Progress { have: 0, total: 0, rate: 0.0, waits: Some("the Hub asks to wait".into()) };
        assert!(w.line().contains("waiting: the Hub"));
    }
}
