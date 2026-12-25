//! `dgxer setup` as a person meets it: the real command on a terminal, with every question, Ctrl-C at each of them, a fix
//! with its undo, and no terminal at all. The lists with arrow keys and the numbered questions have cases of their own.
//!
//! sudo, docker, nvidia-smi, systemctl and timedatectl are stand-ins that come first in PATH. The weights are files of the
//! right size without content, which use no disk space. No case goes past the summary, so no server starts; downloads
//! point to a closed port.

use dgx_cli::{fetch, native, store::Store};
use std::io::{Read as _, Write as _};
use std::os::fd::{FromRawFd as _, OwnedFd};
use std::os::unix::fs::PermissionsExt as _;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const REPO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

/// Setup reads the real memory size and the real servers. On a machine where it would stop there, these cases say so and
/// test nothing.
fn machine_fits() -> bool {
    let kib: u64 = std::fs::read_to_string("/proc/meminfo").unwrap_or_default().lines().find_map(|l| l.strip_prefix("MemTotal:")?.split_whitespace().next()?.parse().ok()).unwrap_or(0);
    if kib < 100 << 20 {
        eprintln!("SKIPPED: this machine has less than 100 GiB of memory");
        return false;
    }
    if !native::running_servers().is_empty() {
        eprintln!("SKIPPED: a dgxer server runs on this machine");
        return false;
    }
    true
}

/// An installed dgxer in a folder of its own, with one recipe, `ready`, whose weights are there.
struct Install {
    dir: PathBuf,
}

impl Drop for Install {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn put(p: &Path, text: &str) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, text).unwrap();
}

impl Install {
    fn new(name: &str) -> Install {
        let dir = std::env::temp_dir().join(format!("dgxer-terminal-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let i = Install { dir: std::fs::canonicalize(&dir).unwrap() };
        let v = i.dir.join("home/.local/share/dgxer/versions/v90.1-container");
        put(&v.join("KIND"), "container\n");
        put(&v.join("IMAGE"), &format!("registry.example/dgxer@sha256:{}\n", "1".repeat(64)));
        std::fs::create_dir_all(v.join("qwen4/bin")).unwrap();
        std::fs::copy(env!("CARGO_BIN_EXE_dgxer"), v.join("qwen4/bin/dgxer")).unwrap();
        std::os::unix::fs::symlink(std::fs::canonicalize(REPO).unwrap(), v.join("src")).unwrap();

        // The checkpoint of the recipe qwen4, at the sizes of its manifest.
        let r = Store::load(None).unwrap().resolve("qwen4").unwrap();
        let (repo, revision) = r.accepted_revisions().first().unwrap().clone();
        let m = Path::new(REPO).join("tools/weights").join(fetch::manifest_name(r.str("prepare", "checkpoint").unwrap(), &revision));
        let home = i.dir.join("home").display().to_string();
        let snapshot = native::hub_cache(&|k| (k == "HOME").then(|| home.clone())).join(fetch::folder(&repo)).join("snapshots").join(&revision);
        for f in fetch::hub_files(&std::fs::read_to_string(m).unwrap()).unwrap() {
            let p = snapshot.join(&f.path);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::File::create(p).unwrap().set_len(f.bytes).unwrap();
        }
        let w = i.dir.join("weights");
        put(&w.join("pack.dgxw"), "x");
        put(&w.join("weights.env"), &format!("MODEL_REV={revision}\nPACKED={}\n", w.join("pack.dgxw").display()));
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let recipe = format!("[recipe]\nname = \"ready\"\nextends = \"qwen4\"\n\n[prepare]\nout = \"{}\"\n\n[serve]\nport = {port}\n", w.display());
        put(&i.dir.join("home/.config/dgxer/recipes/ready.toml"), &recipe);

        // A machine with a changed GPU clock (a fix) and an active memory daemon (a question of its own).
        i.stub("nvidia-smi", "case \"$1\" in --query-gpu=*) echo 'NVIDIA GB10, 12.1, 580.178.04, 1500, 8533, 2418' ;; '') echo 'CUDA Version: 13.0 ' ;; esac");
        i.stub("docker", "case \"$3\" in *ServerVersion*) echo 29.1.3 ;; *Runtimes*) echo '{\"nvidia\":{},\"runc\":{}}' ;; esac");
        i.stub("nvidia-ctk", "echo 'NVIDIA Container Toolkit CLI version 1.18.1'");
        i.stub("systemctl", "case \"$*\" in 'is-active earlyoom') echo active ;; get-default) echo graphical.target ;; *) echo inactive; exit 3 ;; esac");
        i.stub("timedatectl", "echo yes");
        i.stub("sudo", &format!("echo \"$*\" >>'{}'\n[ \"$1\" != tee ] || cat >/dev/null", i.dir.join("sudo.log").display()));
        i
    }

    fn stub(&self, name: &str, body: &str) {
        let p = self.dir.join("stubs").join(name);
        put(&p, &format!("#!/bin/sh\n{body}\n"));
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    fn command(&self, args: &[&str], env: &[(&str, &str)]) -> Command {
        let mut c = Command::new(self.dir.join("home/.local/share/dgxer/versions/v90.1-container/qwen4/bin/dgxer"));
        c.arg("setup").args(args).current_dir(&self.dir).env_clear();
        c.env("HOME", self.dir.join("home")).env("PATH", format!("{}:/usr/bin:/bin", self.dir.join("stubs").display()));
        c.env("HF_ENDPOINT", "http://127.0.0.1:9").env("TERM", "xterm").envs(env.iter().copied());
        c
    }

    fn state(&self) -> PathBuf {
        self.dir.join("home/.local/state/dgxer")
    }

    /// The commands that sudo was asked to run.
    fn sudo(&self) -> Vec<String> {
        std::fs::read_to_string(self.dir.join("sudo.log")).unwrap_or_default().lines().map(String::from).collect()
    }

    /// Nothing was changed, on the system or for the next run.
    fn untouched(&self, screen: &str) {
        assert!(self.sudo().is_empty(), "{:?}\n{screen}", self.sudo());
        for f in ["setup.json", "system-changes.jsonl", "run"] {
            assert!(!self.state().join(f).exists(), "{f}\n{screen}");
        }
        assert!(!self.dir.join("home/.config/dgxer/api-key").exists(), "{screen}");
    }

    /// On a terminal of 80 columns, with numbered questions.
    fn start(&self, args: &[&str], env: &[(&str, &str)]) -> Tty {
        self.start_wide(80, &[&["--plain"], args].concat(), env)
    }

    fn start_wide(&self, columns: u16, args: &[&str], env: &[(&str, &str)]) -> Tty {
        let (mut m, mut s) = (-1, -1);
        let size = libc::winsize { ws_row: 40, ws_col: columns, ws_xpixel: 0, ws_ypixel: 0 };
        // SAFETY: openpty writes two new descriptors, which the two OwnedFd below then own.
        let rc = unsafe { libc::openpty(&mut m, &mut s, std::ptr::null_mut(), std::ptr::null(), &size) };
        assert_eq!(rc, 0, "openpty: {}", std::io::Error::last_os_error());
        let (master, slave) = unsafe { (std::fs::File::from_raw_fd(m), OwnedFd::from_raw_fd(s)) };
        // SAFETY: fcntl on a descriptor that is open here. The child must not hold the master's end.
        unsafe { libc::fcntl(m, libc::F_SETFD, libc::FD_CLOEXEC) };
        let mut c = self.command(args, env);
        c.stdin(slave.try_clone().unwrap()).stdout(slave.try_clone().unwrap()).stderr(slave);
        // SAFETY: setsid and ioctl are async-signal-safe. They make the terminal the child's own, so that Ctrl-C reaches it.
        unsafe {
            c.pre_exec(|| {
                if libc::setsid() < 0 || libc::ioctl(0, libc::TIOCSCTTY, 0) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let before = settings_of(&master);
        let child = c.spawn().unwrap();
        // The command holds copies of the terminal's other end: the reader ends only when they are closed.
        drop(c);
        let screen: Arc<Mutex<String>> = Default::default();
        let (to, mut from) = (screen.clone(), master.try_clone().unwrap());
        let reader = std::thread::spawn(move || {
            let mut b = [0u8; 4096];
            while let Ok(n @ 1..) = from.read(&mut b) {
                to.lock().unwrap().push_str(&String::from_utf8_lossy(&b[..n]));
            }
        });
        Tty { master, screen, child, reader: Some(reader), at: 0, before }
    }
}

/// A running setup and what stands on its screen.
struct Tty {
    master: std::fs::File,
    screen: Arc<Mutex<String>>,
    child: Child,
    reader: Option<std::thread::JoinHandle<()>>,
    /// The end of the last text that was waited for, in the text without its escape sequences.
    at: usize,
    /// The terminal's settings before the start.
    before: Vec<u32>,
}

/// The settings of a terminal: its flags and its control characters.
fn settings_of(master: &std::fs::File) -> Vec<u32> {
    // SAFETY: termios is plain data, and the pointer is valid for the call.
    let t = unsafe {
        let mut t: libc::termios = std::mem::zeroed();
        assert_eq!(libc::tcgetattr(std::os::fd::AsRawFd::as_raw_fd(master), &mut t), 0);
        t
    };
    [t.c_iflag, t.c_oflag, t.c_cflag, t.c_lflag].into_iter().chain(t.c_cc.iter().map(|c| u32::from(*c))).collect()
}

/// `s` without colors and cursor moves. An unfinished sequence at the end is left out with all that follows.
fn stripped(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find("\x1b[") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 2..];
        match after.find(|c: char| ('@'..='~').contains(&c)) {
            Some(e) => rest = &after[e + 1..],
            None => return out,
        }
    }
    out + rest.strip_suffix('\x1b').unwrap_or(rest)
}

const LONG: Duration = Duration::from_secs(30);

impl Tty {
    /// Waits until `text` stands on the screen, after the last text that was waited for.
    fn expect(&mut self, text: &str) {
        let t = Instant::now();
        loop {
            let s = stripped(&self.screen.lock().unwrap());
            if let Some(i) = s[self.at..].find(text) {
                self.at += i + text.len();
                return;
            }
            assert!(t.elapsed() < LONG, "no '{text}' on the screen:\n{s}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn send(&mut self, keys: &str) {
        self.master.write_all(keys.as_bytes()).unwrap();
    }

    /// Waits for the end; returns the exit code and the screen.
    fn end(mut self) -> (i32, String) {
        let t = Instant::now();
        let st = loop {
            if let Some(st) = self.child.try_wait().unwrap() {
                break st;
            }
            assert!(t.elapsed() < LONG, "setup did not end:\n{}", self.screen.lock().unwrap());
            std::thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(settings_of(&self.master), self.before, "the terminal's settings changed:\n{}", self.screen.lock().unwrap());
        self.reader.take().unwrap().join().unwrap();
        let s = self.screen.lock().unwrap().replace('\r', "");
        (st.code().unwrap_or(-1), s)
    }
}

impl Drop for Tty {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Every question on the way to the summary, with an answer that goes on.
const QUESTIONS: &[(&str, &str)] = &[
    ("or none (Enter): ", "\n"),
    ("give up that protection? [y/N] ", "\n"),
    ("  Recipes [", "ready\n"),
    ("Start the server when it is ready? [Y/n] ", "\n"),
    ("Start it at every boot? [y/N] ", "\n"),
    ("Your choice [1]: ", "3\n"),
];

#[test]
fn a_no_at_the_summary_leaves_everything_as_it_was() {
    if !machine_fits() {
        return;
    }
    for (name, env, color) in [("color", &[][..], true), ("nocolor", &[("NO_COLOR", "1")][..], false), ("dumb", &[("TERM", "dumb")][..], false)] {
        let i = Install::new(name);
        let mut t = i.start(&[], env);
        for (q, a) in QUESTIONS {
            t.expect(q);
            t.send(a);
        }
        let (rc, s) = t.end();
        assert_eq!(rc, 4, "{s}");
        i.untouched(&s);
        assert_eq!(s.contains('\x1b'), color, "{name}:\n{s}");
        for want in ["1/4  This machine", "2/4  What do you want to run?", "3/4  Where and how", "4/4  This will happen", "no change, no sudo", "for this machine only", "Stopped at your answer."] {
            assert!(s.contains(want), "no '{want}':\n{s}");
        }
        if !color {
            // A path or a command stays in one piece, whatever its length.
            for l in s.lines().filter(|l| !l.contains('/') && !l.contains("sudo")) {
                assert!(l.chars().count() <= 80, "{} columns: {l}", l.chars().count());
            }
        }
    }
}

#[test]
fn ctrl_c_at_every_question_stops_at_once() {
    if !machine_fits() {
        return;
    }
    let i = Install::new("stop");
    for n in 0..QUESTIONS.len() {
        // Ctrl-C, and Ctrl-D, which ends the input.
        for key in ["\x03", "\x04"] {
            let mut t = i.start(&[], &[]);
            for (q, a) in &QUESTIONS[..n] {
                t.expect(q);
                t.send(a);
            }
            t.expect(QUESTIONS[n].0);
            t.send(key);
            let (rc, s) = t.end();
            assert_eq!(rc, 130, "question {n}, key {key:?}:\n{s}");
            assert!(s.contains("Stopped"), "{s}");
            i.untouched(&s);
        }
    }
}

/// The same questions as lists that move. `ready` is the last row; the row that is marked at the start is the first.
const LISTS: &[(&str, &str)] = &[
    ("◆  Which fixes", "\r"),
    ("give up that protection?", "\r"),
    ("◆  Recipes", " \x1b[B\x1b[B\x1b[B\x1b[B\x1b[B\x1b[B \r"),
    ("◆  Start the server when it is ready?", "\r"),
    ("◆  Start it at every boot?", "\r"),
    ("◆  Your choice", "\x1b[B\x1b[B\r"),
];

#[test]
fn lists_with_arrow_keys_lead_to_the_summary_on_every_terminal() {
    if !machine_fits() {
        return;
    }
    let utf8 = ("LANG", "C.UTF-8");
    for (name, columns, env) in [("wide", 80, &[utf8][..]), ("narrow", 60, &[utf8][..]), ("lists-nocolor", 80, &[utf8, ("NO_COLOR", "1")][..]), ("ascii", 80, &[("LANG", "C")][..])] {
        let i = Install::new(name);
        let mut t = i.start_wide(columns, &[], env);
        for (q, a) in LISTS {
            t.expect(&if name == "ascii" { q.replace('◆', "?") } else { q.to_string() });
            t.send(a);
        }
        let (rc, s) = t.end();
        assert_eq!(rc, 4, "{name}:\n{s}");
        i.untouched(&s);
        let plain = stripped(&s);
        for want in ["  Hardware\n", "  Software\n", "  Memory\n", "  Speed settings\n", "Recipe          Checkpoint", "Nothing has been changed yet.", "ready on port", "Stopped at your answer."] {
            assert!(plain.contains(want), "{name}: no '{want}':\n{plain}");
        }
        assert_eq!(s.is_ascii(), name == "ascii", "{name}:\n{s}");
        if name == "lists-nocolor" {
            for (at, _) in s.match_indices("\x1b[") {
                let e = s[at + 2..].find(|c: char| ('@'..='~').contains(&c)).map(|e| &s[at + 2..at + 3 + e]).unwrap_or("");
                assert!(!(e.ends_with('m') && e.starts_with(['3', '4', '9'])), "a color, {e}:\n{s}");
            }
        }
        assert!(s.rfind("\x1b[?25h") >= s.rfind("\x1b[?25l"), "{name}: the cursor stays hidden:\n{s}");
    }
}

#[test]
fn a_list_stops_at_esc_at_ctrl_c_and_at_a_signal() {
    if !machine_fits() {
        return;
    }
    let i = Install::new("lists-stop");
    for n in 0..LISTS.len() {
        for key in ["\x1b", "\x03", "signal"] {
            let mut t = i.start_wide(80, &[], &[("LANG", "C.UTF-8")]);
            for (q, a) in &LISTS[..n] {
                t.expect(q);
                t.send(a);
            }
            t.expect(LISTS[n].0);
            if key == "signal" {
                // The question is drawn before the terminal is switched: give it that moment.
                std::thread::sleep(Duration::from_millis(100));
                // SAFETY: a signal to a child that runs and was not waited for.
                assert_eq!(unsafe { libc::kill(t.child.id() as i32, libc::SIGTERM) }, 0);
            } else {
                t.send(key);
            }
            let (rc, s) = t.end();
            assert_eq!(rc, 130, "question {n}, key {key:?}:\n{s}");
            assert_eq!(stripped(&s).matches("Stopped").count(), 1, "{s}");
            i.untouched(&s);
        }
    }
}

/// Sends `bytes` zeros for every request, or those after the first byte that was asked for, about 3 MB each second.
fn slow_hub(bytes: usize) -> String {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    std::thread::spawn(move || {
        for s in l.incoming().map_while(|s| s.ok()) {
            std::thread::spawn(move || {
                let mut s = s;
                let mut asked = String::new();
                let mut b = [0u8; 4096];
                while !asked.contains("\r\n\r\n") {
                    match s.read(&mut b) {
                        Ok(n @ 1..) => asked.push_str(&String::from_utf8_lossy(&b[..n])),
                        _ => return,
                    }
                }
                let from: usize = asked.to_lowercase().split_once("range: bytes=").and_then(|(_, r)| r.split('-').next()?.parse().ok()).unwrap_or(0);
                let head = if from > 0 { format!("206 X\r\nContent-Range: bytes {from}-{}/{bytes}", bytes - 1) } else { "200 X".into() };
                let mut left = bytes - from;
                let _ = write!(s, "HTTP/1.1 {head}\r\nContent-Length: {left}\r\nConnection: close\r\n\r\n");
                while left > 0 {
                    let n = left.min(64 << 10);
                    if s.write_all(&vec![0u8; n]).is_err() {
                        return;
                    }
                    left -= n;
                    std::thread::sleep(Duration::from_millis(20));
                }
            });
        }
    });
    url
}

/// The files under a folder whose name ends in `end`, with their sizes.
fn files_ending(d: &Path, end: &str) -> Vec<u64> {
    let mut v = Vec::new();
    for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
        match e.path().is_dir() {
            true => v.extend(files_ending(&e.path(), end)),
            false if e.file_name().to_string_lossy().ends_with(end) => v.push(e.metadata().unwrap().len()),
            false => {}
        }
    }
    v
}

#[test]
fn ctrl_c_in_a_download_keeps_the_part_and_the_next_run_goes_on() {
    if !machine_fits() {
        return;
    }
    let i = Install::new("download");
    // One file of a few MB is missing.
    let r = Store::load(None).unwrap().resolve("qwen4").unwrap();
    let (repo, revision) = r.accepted_revisions().first().unwrap().clone();
    let m = Path::new(REPO).join("tools/weights").join(fetch::manifest_name(r.str("prepare", "checkpoint").unwrap(), &revision));
    let f = fetch::hub_files(&std::fs::read_to_string(m).unwrap()).unwrap().into_iter().filter(|f| f.bytes > 4 << 20).min_by_key(|f| f.bytes).unwrap();
    let home = i.dir.join("home").display().to_string();
    let folder = native::hub_cache(&|k| (k == "HOME").then(|| home.clone())).join(fetch::folder(&repo));
    std::fs::remove_file(folder.join("snapshots").join(&revision).join(&f.path)).unwrap();
    let url = slow_hub(f.bytes as usize);
    let env = [("LANG", "C.UTF-8"), ("HF_ENDPOINT", url.as_str())];

    let begin = |t: &mut Tty| {
        for (q, a) in &LISTS[..5] {
            t.expect(q);
            t.send(a);
        }
        t.expect("  download");
        t.expect(LISTS[5].0);
        t.send("\r");
        t.expect("Downloading [");
    };
    let mut t = i.start_wide(80, &[], &env);
    begin(&mut t);
    t.expect("MiB/s");
    std::thread::sleep(Duration::from_millis(700));
    t.send("\x03");
    let (rc, s) = t.end();
    assert_eq!(rc, 130, "{s}");
    let plain = stripped(&s);
    assert!(plain.contains(" are here and stay.") && plain.contains("Nothing is lost: run dgxer setup again"), "{plain}");
    assert!(s.rfind("\x1b[?25h") >= s.rfind("\x1b[?25l"), "the cursor stays hidden:\n{s}");
    let part = files_ending(&folder, "-part");
    assert!(part.len() == 1 && part[0] > 0 && part[0] < f.bytes, "{part:?}");

    // The stand-in for docker starts no server, so this run ends there.
    let mut t = i.start_wide(80, &[], &env);
    begin(&mut t);
    t.expect(": done in ");
    let (rc, s) = t.end();
    assert_eq!(rc, 1, "{s}");
    assert!(stripped(&s).contains("  failed  "), "{s}");
    assert!(files_ending(&folder, "-part").is_empty());
    assert_eq!(std::fs::metadata(folder.join("snapshots").join(&revision).join(&f.path)).unwrap().len(), f.bytes);
}

#[test]
fn an_answer_can_be_changed_before_the_start() {
    if !machine_fits() {
        return;
    }
    let i = Install::new("change");
    // With numbers: no start, then all answers again.
    let mut t = i.start(&[], &[]);
    for (q, a) in &QUESTIONS[..5] {
        t.expect(q);
        t.send(a);
    }
    t.expect("ready on port");
    t.expect("Your choice [1]: ");
    t.send("2\n");
    t.expect("  *  1  Models (also asks folder and start again)");
    t.expect("What starts now");
    t.expect("Change [1]: ");
    t.send("2\n");
    t.expect("Start the server when it is ready? [Y/n] ");
    t.send("n\n");
    t.expect("4/4  This will happen");
    t.expect("Everything is here already.");
    t.expect("Your choice [1]: ");
    t.send("2\n");
    t.expect("Change [1]: ");
    t.send("1\n");
    t.expect("  Recipes [");
    t.send("ready\n");
    t.expect("Start the server when it is ready? [Y/n] ");
    t.send("\n");
    t.expect("Start it at every boot? [y/N] ");
    t.send("\n");
    t.expect("ready on port");
    t.expect("Your choice [1]: ");
    t.send("3\n");
    let (rc, s) = t.end();
    assert_eq!(rc, 4, "{s}");
    i.untouched(&s);
    // With lists: the start at every boot.
    let mut t = i.start_wide(80, &[], &[("LANG", "C.UTF-8")]);
    for (q, a) in &LISTS[..5] {
        t.expect(q);
        t.send(a);
    }
    t.expect(LISTS[5].0);
    t.send("\x1b[B\r");
    t.expect("◆  Change");
    t.send("\x1b[B\x1b[B\r");
    t.expect("◆  Start it at every boot?");
    t.send("y");
    t.expect("and switch it on");
    t.expect(LISTS[5].0);
    t.send(LISTS[5].1);
    let (rc, s) = t.end();
    assert_eq!(rc, 4, "{s}");
    i.untouched(&s);
}

#[test]
fn a_fix_runs_as_it_was_shown_and_undo_gives_the_old_value_back() {
    if !machine_fits() {
        return;
    }
    let i = Install::new("fix");
    let mut t = i.start(&[], &[]);
    t.expect(QUESTIONS[0].0);
    // The real CPU and disk can have findings of their own, so the clock's number is read from the screen.
    let s = t.screen.lock().unwrap().clone();
    let line = s.lines().find(|l| l.contains(": sudo nvidia-smi -rac")).unwrap_or_else(|| panic!("no fix for the clock:\n{s}"));
    let number = line.trim().strip_prefix("fix").unwrap().split(':').next().unwrap().to_string();
    t.send("y\n");
    t.expect("Please answer a, or numbers");
    t.expect(QUESTIONS[0].0);
    t.send(&format!("{number}\n"));
    t.expect("The old state is recorded.");
    // Agreeing to one fix is no agreement to give up a protection.
    t.expect(QUESTIONS[1].0);
    t.send("\x03");
    let (rc, s) = t.end();
    assert_eq!(rc, 130, "{s}");
    assert_eq!(i.sudo(), ["nvidia-smi -rac"], "{s}");
    let record = i.state().join("system-changes.jsonl");
    assert!(std::fs::read_to_string(&record).unwrap().contains("\"graphics\":1500"));

    let mut t = i.start(&["--undo"], &[]);
    t.expect("undo: sudo nvidia-smi -ac 8533,1500");
    t.expect("Undo all of them? [y/N] ");
    t.send("\n");
    assert_eq!(t.end().0, 4);
    assert_eq!(i.sudo().len(), 1);
    let mut t = i.start(&["--undo"], &[]);
    t.expect("Undo all of them? [y/N] ");
    t.send("y\n");
    let (rc, s) = t.end();
    assert_eq!(rc, 0, "{s}");
    assert_eq!(i.sudo(), ["nvidia-smi -rac", "nvidia-smi -ac 8533,1500"], "{s}");
    assert!(!record.exists());
    let (rc, s) = i.start(&["--undo"], &[]).end();
    assert!(rc == 0 && s.contains("Nothing to undo"), "{s}");
}

#[test]
fn without_a_terminal_it_says_how_to_go_on_and_writes_nothing() {
    let i = Install::new("none");
    let run = |args: &[&str]| {
        let o = i.command(args, &[]).stdin(Stdio::null()).output().unwrap();
        (o.status.code().unwrap_or(-1), String::from_utf8_lossy(&o.stdout).into_owned())
    };
    // --yes alone names no recipe, and nobody chose one.
    for args in [&[][..], &["--yes"][..], &["--recipe", "ready"][..]] {
        let (rc, s) = run(args);
        assert_eq!(rc, 3, "{s}");
        assert_eq!(s.lines().collect::<Vec<_>>(), dgx_cli::setup::unattended_text(), "{args:?}");
        assert!(!i.state().exists(), "{args:?}");
        i.untouched(&s);
    }
    // A change that is still in force is no more taken back without an answer than it was made.
    let record = i.state().join("system-changes.jsonl");
    put(&record, "{\"time\":1,\"change\":\"docker-group\",\"user\":\"ada\"}\n");
    let (rc, s) = run(&["--undo"]);
    assert_eq!(rc, 3, "{s}");
    assert!(s.contains("add --yes to undo them") && record.exists() && i.sudo().is_empty(), "{s}");
    std::fs::remove_dir_all(i.state()).unwrap();

    if !machine_fits() {
        return;
    }
    let (rc, s) = run(&["--yes", "--recipe", "ready", "--dry-run"]);
    assert_eq!(rc, 0, "{s}");
    assert!(s.contains("Dry run: nothing was changed.") && !s.contains('\x1b'), "{s}");
    assert!(!i.state().exists());
    i.untouched(&s);
}
