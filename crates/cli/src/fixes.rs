//! The changes that `dgxer setup` can make to the system, each with its undo.
//!
//! A change runs with sudo, after setup has shown its command and the user has agreed. The record of the changes,
//! `${XDG_STATE_HOME:-~/.local/state}/dgxer/system-changes.jsonl`, has one line for each: the time, the name of the change
//! and the old value. It holds no command. The undo builds the command from the name and from an old value that passes
//! [`Change::check`], so a record that somebody changed cannot put a command of their own behind sudo.

use anyhow::{Context as _, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// One command that runs with sudo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sys {
    /// Writes a value to a file under /sys.
    Write { path: String, value: String },
    /// Runs a program.
    Run(Vec<String>),
}

impl Sys {
    pub fn run(argv: &[&str]) -> Sys {
        Sys::Run(argv.iter().map(|s| s.to_string()).collect())
    }

    /// As a line for a shell, the way setup shows it.
    pub fn shell(&self) -> String {
        match self {
            Sys::Write { path, value } => format!("echo {} | sudo tee {}", crate::plan::shell_quote(value), crate::plan::shell_quote(path)),
            Sys::Run(argv) => format!("sudo {}", argv.iter().map(|a| crate::plan::shell_quote(a)).collect::<Vec<_>>().join(" ")),
        }
    }

    /// Runs it. sudo asks for the password on the terminal; `ask` false forbids that (`sudo -n`).
    pub fn exec(&self, ask: bool) -> Result<()> {
        let mut c = Command::new("sudo");
        if !ask {
            c.arg("-n");
        }
        let st = match self {
            Sys::Write { path, value } => {
                let mut child = c.args(["tee", path]).stdin(Stdio::piped()).stdout(Stdio::null()).spawn().context("running sudo")?;
                // sudo reads a password from the terminal, not from this pipe.
                let sent = child.stdin.take().expect("piped").write_all(format!("{value}\n").as_bytes());
                let st = child.wait()?;
                // A sudo that was refused ends without reading the value: its own failure is the cause to name.
                if st.success() {
                    sent.context("writing the value")?;
                }
                st
            }
            Sys::Run(argv) => c.args(argv).stdout(Stdio::null()).status().context("running sudo")?,
        };
        if !st.success() {
            bail!("{} failed ({st})", self.shell());
        }
        Ok(())
    }
}

/// A change that was made, with what its undo needs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "change", rename_all = "kebab-case")]
pub enum Change {
    CpuGovernor { policy: u32, old: String },
    CpuFrequencyCap { policy: u32, old: u64 },
    ReadAhead { disk: String, old: u64 },
    GpuClock { memory: u32, graphics: u32 },
    ClockLockUnit { unit: String },
    MemoryDaemon { unit: String },
    StartAtBoot { user: String },
    DockerGroup { user: String },
}

/// A name that is safe as one word of a command and as one part of a path.
fn word(s: &str) -> bool {
    !s.is_empty() && !s.starts_with(['-', '.']) && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.@".contains(&b))
}

const CPUFREQ: &str = "/sys/devices/system/cpu/cpufreq";

impl Change {
    /// The old value is one that this change can have recorded.
    pub fn check(&self) -> Result<()> {
        let ok = match self {
            Change::CpuGovernor { old, .. } => word(old),
            Change::CpuFrequencyCap { old, .. } => (100_000..=10_000_000).contains(old),
            Change::ReadAhead { disk, old } => word(disk) && *old <= 1 << 20,
            Change::GpuClock { memory, graphics } => *memory <= 20_000 && (1..=10_000).contains(graphics),
            Change::ClockLockUnit { unit } => word(unit) && unit.ends_with(".service"),
            Change::MemoryDaemon { unit } => ["earlyoom", "systemd-oomd"].contains(&unit.as_str()),
            Change::StartAtBoot { user } | Change::DockerGroup { user } => word(user),
        };
        if !ok {
            bail!("the record of this change is damaged: {self:?}");
        }
        Ok(())
    }

    /// The commands that give the old state back.
    pub fn undo(&self) -> Result<Vec<Sys>> {
        self.check()?;
        Ok(vec![match self {
            Change::CpuGovernor { policy, old } => Sys::Write { path: format!("{CPUFREQ}/policy{policy}/scaling_governor"), value: old.clone() },
            Change::CpuFrequencyCap { policy, old } => Sys::Write { path: format!("{CPUFREQ}/policy{policy}/scaling_max_freq"), value: old.to_string() },
            Change::ReadAhead { disk, old } => Sys::Write { path: format!("/sys/block/{disk}/queue/read_ahead_kb"), value: old.to_string() },
            Change::GpuClock { memory, graphics } => Sys::run(&["nvidia-smi", "-ac", &format!("{memory},{graphics}")]),
            Change::ClockLockUnit { unit } | Change::MemoryDaemon { unit } => Sys::run(&["systemctl", "enable", "--now", unit]),
            Change::StartAtBoot { user } => Sys::run(&["loginctl", "disable-linger", user]),
            Change::DockerGroup { user } => Sys::run(&["gpasswd", "-d", user, "docker"]),
        }])
    }

    /// A restart of the machine undoes it as well.
    pub fn until_restart(&self) -> bool {
        matches!(self, Change::CpuGovernor { .. } | Change::CpuFrequencyCap { .. } | Change::ReadAhead { .. } | Change::GpuClock { .. })
    }

    pub fn title(&self) -> String {
        match self {
            Change::CpuGovernor { policy, old } => format!("CPU governor of policy{policy} (was {old})"),
            Change::CpuFrequencyCap { policy, old } => format!("CPU frequency limit of policy{policy} (was {} MHz)", old / 1000),
            Change::ReadAhead { disk, old } => format!("read-ahead of {disk} (was {old} KiB)"),
            Change::GpuClock { memory, graphics } => format!("GPU clock (was memory {memory}, graphics {graphics} MHz)"),
            Change::ClockLockUnit { unit } => format!("{unit}, which locked the GPU clock, was switched off"),
            Change::MemoryDaemon { unit } => format!("{unit} was switched off"),
            Change::StartAtBoot { user } => format!("services of {user} start at boot"),
            Change::DockerGroup { user } => format!("{user} was added to the docker group"),
        }
    }
}

/// A fix that setup offers for a finding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fix {
    pub commands: Vec<Sys>,
    pub changes: Vec<Change>,
    /// It takes a protection away, so it has a question of its own and is never part of "all".
    pub alone: bool,
}

impl Fix {
    pub fn until_restart(&self) -> bool {
        self.changes.iter().all(Change::until_restart)
    }
}

/// One line of the record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Entry {
    time: u64,
    /// The kernel's id of the boot in which the change was made; empty when install.sh made it.
    #[serde(default)]
    boot: String,
    #[serde(flatten)]
    change: Change,
}

/// The record of the changes.
pub struct Record {
    path: PathBuf,
}

/// This boot's id.
fn boot_id() -> String {
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id").unwrap_or_default().trim().to_string()
}

impl Record {
    /// In dgxer's state directory `dir` (`~/.local/state/dgxer`).
    pub fn at(dir: &Path) -> Record {
        Record { path: dir.join("system-changes.jsonl") }
    }

    fn entries(&self) -> Result<Vec<Entry>> {
        let t = match std::fs::read_to_string(&self.path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
            Err(e) => return Err(anyhow!("reading {}: {e}", self.path.display())),
        };
        let mut v = Vec::new();
        for (i, l) in t.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
            v.push(serde_json::from_str(l).with_context(|| format!("{} line {} is not a record of dgxer", self.path.display(), i + 1))?);
        }
        Ok(v)
    }

    fn save(&self, v: &[Entry]) -> Result<()> {
        if v.is_empty() {
            return match std::fs::remove_file(&self.path) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
                _ => Ok(()),
            };
        }
        if let Some(d) = self.path.parent() {
            std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
        }
        let mut t = String::new();
        for e in v {
            t.push_str(&serde_json::to_string(e)?);
            t.push('\n');
        }
        let tmp = self.path.with_extension("jsonl.tmp");
        std::fs::write(&tmp, t).with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, &self.path).with_context(|| format!("writing {}", self.path.display()))
    }

    /// Records the fix's changes, then runs its commands. A fix that fails is taken back as far as it got.
    pub fn apply(&self, fix: &Fix, run: &mut dyn FnMut(&Sys) -> Result<()>) -> Result<()> {
        for c in &fix.changes {
            c.check()?;
        }
        let before = self.entries()?;
        let boot = boot_id();
        let mut now = before.clone();
        now.extend(fix.changes.iter().map(|c| Entry { time: crate::native::now_secs(), boot: boot.clone(), change: c.clone() }));
        // First the record: a change without one could not be undone.
        self.save(&now)?;
        for (i, c) in fix.commands.iter().enumerate() {
            if let Err(e) = run(c) {
                if i == 0 {
                    self.save(&before)?;
                    return Err(e);
                }
                return Err(e.context("part of this fix was made; dgxer setup --undo takes it back"));
            }
        }
        Ok(())
    }

    /// The changes to undo, the last one first. A change that lasts until a restart, made before one, is already undone.
    pub fn open(&self) -> Result<Vec<Change>> {
        let boot = boot_id();
        let v = self.entries()?;
        Ok(v.into_iter().rev().filter(|e| !(e.change.until_restart() && e.boot != boot)).map(|e| e.change).collect())
    }

    /// Undoes one change and takes it out of the record.
    pub fn undo(&self, c: &Change, run: &mut dyn FnMut(&Sys) -> Result<()>) -> Result<()> {
        for s in c.undo()? {
            run(&s)?;
        }
        let mut v = self.entries()?;
        if let Some(i) = v.iter().rposition(|e| e.change == *c) {
            v.remove(i);
        }
        self.save(&v)
    }

    /// Drops the changes that a restart has undone.
    pub fn forget_restarted(&self) -> Result<()> {
        let boot = boot_id();
        let v = self.entries()?;
        let keep: Vec<Entry> = v.iter().filter(|e| !(e.change.until_restart() && e.boot != boot)).cloned().collect();
        if keep.len() != v.len() { self.save(&keep) } else { Ok(()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dgxer-fixes-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn cap(old: u64) -> Fix {
        let path = format!("{CPUFREQ}/policy0/scaling_max_freq");
        Fix { commands: vec![Sys::Write { path, value: "3900000".into() }], changes: vec![Change::CpuFrequencyCap { policy: 0, old }], alone: false }
    }

    #[test]
    fn a_fix_is_recorded_and_its_undo_writes_the_old_value() {
        let d = dir("undo");
        let r = Record::at(&d);
        let mut ran = Vec::new();
        r.apply(&cap(2_800_000), &mut |s| {
            ran.push(s.shell());
            Ok(())
        })
        .unwrap();
        assert_eq!(ran, ["echo 3900000 | sudo tee /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq"]);
        let open = r.open().unwrap();
        assert_eq!(open.len(), 1);
        ran.clear();
        r.undo(&open[0], &mut |s| {
            ran.push(s.shell());
            Ok(())
        })
        .unwrap();
        assert_eq!(ran, ["echo 2800000 | sudo tee /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq"]);
        assert!(r.open().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_fix_that_fails_at_once_leaves_no_record() {
        let d = dir("fail");
        let r = Record::at(&d);
        assert!(r.apply(&cap(2_800_000), &mut |_| bail!("no")).is_err());
        assert!(r.open().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The record is a file of the user. Nothing in it may become a command.
    #[test]
    fn a_changed_record_cannot_name_a_command() {
        for bad in [
            Change::CpuGovernor { policy: 0, old: "x; rm -rf /".into() },
            Change::CpuGovernor { policy: 0, old: "-a".into() },
            Change::ReadAhead { disk: "../../../etc".into(), old: 128 },
            Change::ReadAhead { disk: "..".into(), old: 128 },
            Change::ClockLockUnit { unit: "/tmp/evil.service".into() },
            Change::ClockLockUnit { unit: "sshd.socket".into() },
            Change::MemoryDaemon { unit: "evil".into() },
            Change::StartAtBoot { user: "a b".into() },
            Change::DockerGroup { user: "--help".into() },
        ] {
            assert!(bad.undo().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_restart_undoes_what_lasts_until_one() {
        let d = dir("boot");
        let r = Record::at(&d);
        let old = |change| Entry { time: 1, boot: "another-boot".into(), change };
        r.save(&[old(Change::ReadAhead { disk: "nvme0n1".into(), old: 64 }), old(Change::MemoryDaemon { unit: "earlyoom".into() })]).unwrap();
        assert_eq!(r.open().unwrap(), [Change::MemoryDaemon { unit: "earlyoom".into() }]);
        r.forget_restarted().unwrap();
        assert_eq!(r.entries().unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// install.sh writes this line itself, with printf.
    #[test]
    fn the_line_of_install_sh_is_read() {
        let d = dir("sh");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("system-changes.jsonl"), "{\"time\":1766580000,\"change\":\"docker-group\",\"user\":\"ada\"}\n").unwrap();
        let open = Record::at(&d).open().unwrap();
        assert_eq!(open, [Change::DockerGroup { user: "ada".into() }]);
        assert_eq!(open[0].undo().unwrap()[0].shell(), "sudo gpasswd -d ada docker");
        let _ = std::fs::remove_dir_all(&d);
    }
}
