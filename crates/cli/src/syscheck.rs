//! The checks of the machine that `dgxer setup` and `dgxer doctor` share. They only read.
//!
//! Each finding is fine, better to change, must change, or a value that is shown without advice. A value becomes advice
//! only when a stock setting was changed and there is support for changing it back: NVIDIA's or the kernel's documents, or a
//! measurement. The support stands beside each check.

use crate::fixes::{Change, Fix, Sys};
use crate::native::{Check, DRIVER_MIN, Level};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Read-only access to the machine, or to a folder that stands in for one.
pub struct Host {
    root: PathBuf,
    /// A stand-in's answers: the command's words joined by spaces -> (exit code, output).
    commands: Option<BTreeMap<String, (i32, String)>>,
}

impl Host {
    pub fn real() -> Host {
        Host { root: "/".into(), commands: None }
    }

    /// The machine in `root`, with the outputs of the commands that it knows.
    pub fn stand_in(root: &Path, commands: BTreeMap<String, (i32, String)>) -> Host {
        Host { root: root.to_path_buf(), commands: Some(commands) }
    }

    fn path(&self, p: &str) -> PathBuf {
        self.root.join(p.trim_start_matches('/'))
    }

    /// A file's text without the spaces around it.
    fn read(&self, p: &str) -> Option<String> {
        let b = std::fs::read(self.path(p)).ok()?;
        Some(String::from_utf8_lossy(&b).trim().to_string())
    }

    fn list(&self, p: &str) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(self.path(p)).into_iter().flatten().flatten().filter_map(|e| e.file_name().into_string().ok()).collect();
        v.sort();
        v
    }

    /// A command's output, also when it exits with an error; None when it does not run.
    fn output(&self, argv: &[&str]) -> Option<(i32, String)> {
        if let Some(c) = &self.commands {
            return c.get(&argv.join(" ")).cloned();
        }
        let o = crate::native::ask(argv)?;
        Some((o.status.code().unwrap_or(-1), String::from_utf8_lossy(&o.stdout).into_owned()))
    }

    /// A command's output when it succeeds.
    fn ok(&self, argv: &[&str]) -> Option<String> {
        self.output(argv).filter(|(rc, _)| *rc == 0).map(|(_, o)| o)
    }
}

/// What a finding means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Fine,
    /// A value without advice.
    Shown,
    Better,
    Must,
}

/// One finding.
#[derive(Debug, Clone)]
pub struct Finding {
    /// A fixed name: `dgxer report` prints it.
    pub name: &'static str,
    pub state: State,
    pub value: String,
    /// Why it matters.
    pub why: &'static str,
    /// What to do, when setup does not do it.
    pub next: String,
    pub fix: Option<Fix>,
}

impl Finding {
    fn new(name: &'static str, state: State, value: impl Into<String>) -> Finding {
        Finding { name, state, value: value.into(), why: "", next: String::new(), fix: None }
    }
    fn why(mut self, why: &'static str) -> Finding {
        self.why = why;
        self
    }
    fn next(mut self, next: impl Into<String>) -> Finding {
        self.next = next.into();
        self
    }
    fn fix(mut self, commands: Vec<Sys>, changes: Vec<Change>) -> Finding {
        self.fix = Some(Fix { commands, changes, alone: false });
        self
    }

    /// As `dgxer doctor` prints it.
    pub fn check(&self) -> Check {
        let level = match self.state {
            State::Fine | State::Shown => Level::Ok,
            State::Better => Level::Warn,
            State::Must => Level::Fail,
        };
        let mut d = self.value.clone();
        if matches!(self.state, State::Better | State::Must) {
            if !self.why.is_empty() {
                d.push_str(&format!(". {}", self.why));
            }
            if self.fix.is_some() {
                d.push_str(" dgxer setup offers a fix.");
            } else if !self.next.is_empty() {
                d.push_str(&format!(" {}", self.next));
            }
        }
        Check::new(level, self.name, d)
    }
}

/// The five facts that setup always prints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Facts {
    pub system: String,
    pub driver: String,
    pub cuda: String,
    pub docker: String,
    pub memory: String,
}

fn na(v: &str) -> bool {
    let v = v.trim().trim_matches(['[', ']']);
    v.is_empty() || v == "N/A" || v == "Not Supported"
}

/// The value of `KEY="value"` in a shell-style file.
fn assigned(text: &str, key: &str) -> Option<String> {
    text.lines().find_map(|l| l.trim().strip_prefix(key)?.strip_prefix('=')).map(|v| v.trim().trim_matches('"').to_string()).filter(|v| !v.is_empty())
}

/// The first version number in `s`.
fn version(s: &str) -> Option<String> {
    let start = s.find(|c: char| c.is_ascii_digit())?;
    let v: String = s[start..].chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
    Some(v.trim_end_matches('.').to_string()).filter(|v| !v.is_empty())
}

struct Gpu {
    name: String,
    cap: String,
    driver: String,
    /// The applications clocks (graphics, memory) and the default graphics clock, where the driver reports them.
    graphics: Option<u32>,
    memory: Option<u32>,
    default: Option<u32>,
}

const GPU_QUERY: &str = "--query-gpu=name,compute_cap,driver_version,clocks.applications.graphics,clocks.applications.memory,clocks.default_applications.graphics";

fn gpu(h: &Host) -> Option<Gpu> {
    let o = h.ok(&["nvidia-smi", GPU_QUERY, "--format=csv,noheader,nounits"])?;
    let f: Vec<&str> = o.lines().next()?.split(',').map(str::trim).collect();
    let mhz = |i: usize| f.get(i).filter(|v| !na(v)).and_then(|v| v.parse::<f64>().ok()).map(|v| v as u32);
    (f.len() >= 3 && !f[0].is_empty()).then(|| Gpu { name: f[0].into(), cap: f[1].into(), driver: f[2].into(), graphics: mhz(3), memory: mhz(4), default: mhz(5) })
}

/// A line of /proc/meminfo in GiB.
fn mem_gib(meminfo: &str, key: &str) -> Option<f64> {
    let kib: f64 = meminfo.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix(':')?.split_whitespace().next()?.parse().ok())?;
    Some(kib / 1048576.0)
}

/// The versions that this release was tested with, for the lines that show them beside the ones found. They change with a
/// release's tests. Another version is no fault: advice against one needs a known fault and its source.
pub const TESTED_DRIVER: &str = "580.196.11";
pub const TESTED_FIRMWARE: &str = "5.36_0ACUM028";
pub const TESTED_DGX_OS: &str = "7.6.0";

/// `shown` with the version that this release was tested with, unless it is that one.
fn beside(shown: String, same: bool, tested: &str) -> String {
    if same { format!("{shown}, as in this release's tests") } else { format!("{shown} (this release was tested with {tested})") }
}

/// The memory that a machine must have: a DGX Spark shows about 121 GiB (install.sh's MEM_MIN_GIB).
pub const MEMORY_MIN_GIB: f64 = 100.0;

/// The facts and the findings of this machine. `docker`: the servers run in containers. `disk_of`: a folder on the disk
/// that will hold the weights.
pub fn look(h: &Host, docker: bool, disk_of: &Path) -> (Facts, Vec<Finding>) {
    look_each(h, docker, disk_of, &mut |_| {})
}

/// As [`look`]; `seen` gets each finding as soon as its check has run.
pub fn look_each(h: &Host, docker: bool, disk_of: &Path, seen: &mut dyn FnMut(&Finding)) -> (Facts, Vec<Finding>) {
    let mut v = Vec::new();
    let mut tell = |v: &[Finding], group: &str| v.iter().filter(|f| crate::screen::group_of(f.name) == Some(group)).for_each(&mut *seen);
    let g = gpu(h);
    platform(h, g.as_ref(), &mut v);
    tell(&v, "Hardware");
    let cuda = h.ok(&["nvidia-smi"]).and_then(|o| version(o.split("CUDA Version:").nth(1)?));
    v.push(Finding::new("cuda", State::Shown, cuda.clone().unwrap_or_else(|| "not reported".into())));
    let docker_fact = if docker { containers(h, &mut v) } else { "not used: dgxer was built on this machine".into() };
    desktop(h, &mut v);
    clock(h, &mut v);
    tell(&v, "Software");
    let memory = memory(h, &mut v);
    daemons(h, &mut v);
    display(h, &mut v);
    tell(&v, "Memory");
    gpu_clocks(h, g.as_ref(), &mut v);
    cpu(h, &mut v);
    tell(&v, "Speed settings");
    if let Some(d) = disk_name(h, disk_of) {
        read_ahead(h, &d, &mut v);
    }
    tell(&v, "Disk");
    // The advice below the results keeps the order of the screen.
    v.sort_by_key(|f| crate::screen::GROUPS.iter().position(|(_, names)| names.contains(&f.name)));
    let facts = Facts { system: system(h), driver: g.map(|g| g.driver).unwrap_or_else(|| "none found".into()), cuda: cuda.unwrap_or_else(|| "not reported".into()), docker: docker_fact, memory };
    (facts, v)
}

/// DGX OS's version. Each update adds its own DGX_OTA_VERSION line to the file, so the last one counts.
fn dgx_os(h: &Host) -> Option<String> {
    let t = h.read("/etc/dgx-release")?;
    t.lines().rev().find_map(|l| assigned(l, "DGX_OTA_VERSION")).or_else(|| assigned(&t, "DGX_SWBUILD_VERSION"))
}

/// DGX OS's release from /etc/dgx-release, else the distribution's name; and the kernel.
fn system(h: &Host) -> String {
    let dgx = dgx_os(h);
    let os = h.read("/etc/os-release").and_then(|t| assigned(&t, "PRETTY_NAME")).unwrap_or_else(|| "unknown".into());
    let kernel = h.read("/proc/sys/kernel/osrelease").unwrap_or_else(|| "unknown".into());
    match dgx {
        Some(d) => format!("DGX OS {d} ({os}), kernel {kernel}"),
        None => format!("{os}, kernel {kernel}"),
    }
}

fn platform(h: &Host, g: Option<&Gpu>, v: &mut Vec<Finding>) {
    v.push(match g {
        None => Finding::new("gpu", State::Must, "nvidia-smi names no GPU").why("dgxer runs on the GB10 GPU of a DGX Spark.").next("Install the NVIDIA driver, then check with nvidia-smi."),
        Some(g) if g.cap != "12.1" => Finding::new("gpu", State::Must, format!("{}, compute capability {}", g.name, g.cap)).why("dgxer's GPU code runs on the GB10 (compute capability 12.1) only."),
        Some(g) => Finding::new("gpu", State::Fine, g.name.clone()),
    });
    if let Some(g) = g {
        v.push(driver(&g.driver));
    }
    let bios = h.read("/sys/class/dmi/id/bios_version").filter(|b| !b.is_empty());
    v.push(Finding::new("firmware", State::Shown, beside(bios.clone().unwrap_or_else(|| "unknown".into()), bios.as_deref() == Some(TESTED_FIRMWARE), TESTED_FIRMWARE)));
    let same = dgx_os(h).as_deref() == Some(TESTED_DGX_OS);
    v.push(Finding::new("system", State::Shown, beside(system(h), same, &format!("DGX OS {TESTED_DGX_OS}"))));
}

/// The driver's version against [`DRIVER_MIN`]. A version that cannot be read is no reason to stop a start.
pub fn driver(found: &str) -> Finding {
    const NEXT: &str = "Update DGX OS, or install a newer NVIDIA driver.";
    match found.split('.').next().and_then(|m| m.parse::<u32>().ok()) {
        Some(m) if m >= DRIVER_MIN => Finding::new("driver", State::Fine, beside(found.into(), found == TESTED_DRIVER, TESTED_DRIVER)),
        Some(_) => Finding::new("driver", State::Must, format!("{found} is below {DRIVER_MIN}")).why("dgxer needs driver 580 or newer.").next(NEXT),
        None => Finding::new("driver", State::Better, format!("cannot read the version {found:?}")).why("dgxer needs driver 580 or newer.").next("Check it with nvidia-smi."),
    }
}

/// Free memory in blocks of 2 MiB or more and all free memory, in GiB, from /proc/buddyinfo: after a zone's name, how many
/// blocks of 1, 2, 4 ... pages are free. Memory that holds files counts as available, and not here.
fn blocks_gib(buddyinfo: &str, page: u64) -> Option<(f64, f64)> {
    let mut total = None;
    for l in buddyinfo.lines() {
        let Some((_, zone)) = l.split_once("zone") else { continue };
        for (order, n) in zone.split_whitespace().skip(1).enumerate() {
            let size = page << order;
            let n: u64 = n.parse().ok()?;
            let (large, free) = total.get_or_insert((0, 0));
            *large += if size >= 2 << 20 { n * size } else { 0 };
            *free += n * size;
        }
    }
    let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
    total.map(|(large, free)| (gib(large), gib(free)))
}

/// The free memory in large blocks and its share of all free memory, which tells two causes of a low number apart: memory
/// that holds files lowers the free memory and leaves the share high, and memory that is broken up lowers the share. It is
/// shown without advice: no measurement says yet below which number a server gets slower.
pub fn memory_blocks(h: &Host) -> Finding {
    // SAFETY: sysconf has no memory-safety preconditions.
    let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(4096);
    let value = match h.read("/proc/buddyinfo").and_then(|t| blocks_gib(&t, page)) {
        Some((gib, free)) => {
            let share = if free > 0.0 { 100.0 * gib / free } else { 0.0 };
            format!("{gib:.0} GiB are free in blocks of 2 MiB or more, {share:.0} % of the free memory")
        }
        None => "not reported".into(),
    };
    Finding::new("memory blocks", State::Shown, value)
}

/// The least free space, in GiB, in a folder that a start writes to: room for the settings files and the server's log.
const START_DISK_GIB: f64 = 1.0;

/// What `dgxer start` looks at before it runs a server: the checks of [`look`] that take milliseconds and that can stop or
/// slow this start. `folders`: where the start writes, each with its free bytes.
pub fn at_start(h: &Host, folders: &[(&Path, Option<u64>)]) -> Vec<Finding> {
    let mut v = Vec::new();
    match gpu(h) {
        Some(g) => {
            v.push(driver(&g.driver));
            gpu_clocks(h, Some(&g), &mut v);
        }
        None => v.push(Finding::new("gpu", State::Better, "nvidia-smi names no GPU").why("So the driver and other GPU programs were not checked.").next("Run dgxer doctor.")),
    }
    for (folder, free) in folders {
        let Some(gib) = free.map(|b| b as f64 / f64::from(1u32 << 30)) else { continue };
        v.push(if gib < START_DISK_GIB {
            Finding::new("disk", State::Better, format!("{:.0} MiB are free for {}", gib * 1024.0, folder.display())).why("A start writes its settings and its log there.").next("Free some space.")
        } else {
            Finding::new("disk", State::Fine, format!("{gib:.0} GiB are free for {}", folder.display()))
        });
    }
    v
}

/// Docker, its NVIDIA runtime and the Container Toolkit. Returns the fact's text.
fn containers(h: &Host, v: &mut Vec<Finding>) -> String {
    let Some(ver) = h.ok(&["docker", "info", "--format", "{{.ServerVersion}}"]).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) else {
        v.push(
            Finding::new("docker", State::Must, "Docker does not answer without sudo")
                .why("The servers run in containers.")
                .next("If Docker runs, join its group and log in again: sudo usermod -aG docker \"$USER\""),
        );
        return "does not answer".into();
    };
    v.push(Finding::new("docker", State::Fine, ver.clone()));
    let runtimes = h.ok(&["docker", "info", "--format", "{{json .Runtimes}}"]).unwrap_or_default();
    let toolkit = h.ok(&["nvidia-ctk", "--version"]).and_then(|o| version(o.split("version").nth(1)?));
    if runtimes.contains("\"nvidia\"") {
        v.push(Finding::new("toolkit", State::Fine, toolkit.clone().unwrap_or_else(|| "the NVIDIA runtime is set up".into())));
    } else {
        // Not run by setup: the restart ends every container on the machine.
        v.push(
            Finding::new("toolkit", State::Must, "Docker does not know the NVIDIA runtime")
                .why("A container needs it to see the GPU.")
                .next("Install the NVIDIA Container Toolkit, then: sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker (this stops running containers)."),
        );
    }
    match toolkit {
        Some(t) => format!("{ver}, NVIDIA Container Toolkit {t}"),
        None => format!("{ver}, NVIDIA Container Toolkit not found"),
    }
}

fn memory(h: &Host, v: &mut Vec<Finding>) -> String {
    let mi = h.read("/proc/meminfo").unwrap_or_default();
    let (Some(total), Some(avail)) = (mem_gib(&mi, "MemTotal"), mem_gib(&mi, "MemAvailable")) else {
        v.push(Finding::new("memory in total", State::Must, "/proc/meminfo cannot be read").why("dgxer needs to know how much memory is free."));
        return "unknown".into();
    };
    v.push(if total < MEMORY_MIN_GIB {
        Finding::new("memory in total", State::Must, format!("{total:.0} GiB")).why("dgxer needs the 128 GB of a DGX Spark.")
    } else {
        Finding::new("memory in total", State::Fine, format!("{total:.0} GiB, {avail:.0} GiB available now"))
    });
    v.push(memory_blocks(h));
    let swaps: Vec<String> = h.read("/proc/swaps").unwrap_or_default().lines().skip(1).filter_map(|l| l.split_whitespace().next().map(String::from)).collect();
    v.push(Finding::new("swap", State::Shown, if swaps.is_empty() { "none".into() } else { swaps.join(", ") }));
    let thp = h.read("/sys/kernel/mm/transparent_hugepage/enabled").unwrap_or_default();
    let thp = thp.split('[').nth(1).and_then(|s| s.split(']').next()).unwrap_or("unknown").to_string();
    v.push(Finding::new("huge pages", State::Shown, thp));
    let vm: Vec<String> = ["min_free_kbytes", "watermark_scale_factor", "watermark_boost_factor"]
        .iter()
        .map(|k| format!("{k} {}", h.read(&format!("/proc/sys/vm/{k}")).unwrap_or_else(|| "unknown".into())))
        .collect();
    v.push(Finding::new("kernel memory settings", State::Shown, vm.join(", ")));
    format!("{total:.0} GiB, {avail:.0} GiB available now")
}

/// systemd units, outside the distribution's own folder, that lock the GPU's clocks. Returns the names of the enabled ones.
fn lock_units(h: &Host) -> Vec<String> {
    let locks = |text: &str| {
        text.lines().any(|l| {
            let l = l.trim_start();
            l.starts_with("ExecStart")
                && l.contains("nvidia-smi")
                && l.split([' ', '=', '\t', '"', '\'']).any(|w| ["-lgc", "--lock-gpu-clocks", "-lmc", "--lock-memory-clocks", "-ac", "--applications-clocks"].contains(&w))
        })
    };
    let mut units = Vec::new();
    for d in ["/etc/systemd/system", "/run/systemd/system", "/usr/local/lib/systemd/system"] {
        for f in h.list(d) {
            let unit = if f.ends_with(".service") && h.read(&format!("{d}/{f}")).is_some_and(|t| locks(&t)) {
                f
            } else if f.ends_with(".service.d") && h.list(&format!("{d}/{f}")).iter().any(|c| c.ends_with(".conf") && h.read(&format!("{d}/{f}/{c}")).is_some_and(|t| locks(&t))) {
                f.trim_end_matches(".d").to_string()
            } else {
                continue;
            };
            if !units.contains(&unit) && h.output(&["systemctl", "is-enabled", &unit]).is_some_and(|(_, o)| o.trim() == "enabled") {
                units.push(unit);
            }
        }
    }
    units
}

/// Support: the driver's own default clock (`nvidia-smi -q -d CLOCK`), and nvidia-smi's manual for the locks.
fn gpu_clocks(h: &Host, g: Option<&Gpu>, v: &mut Vec<Finding>) {
    const WHY: &str = "A changed clock can slow answers.";
    let units = lock_units(h);
    if units.is_empty() {
        v.push(Finding::new("GPU clock lock", State::Fine, "no service locks the clock"));
    }
    for u in units {
        let f = Finding::new("GPU clock lock", State::Better, format!("the service {u} locks the GPU clock")).why(WHY);
        v.push(f.fix(vec![Sys::run(&["systemctl", "disable", "--now", &u]), Sys::run(&["nvidia-smi", "-rgc"])], vec![Change::ClockLockUnit { unit: u }]));
    }
    v.push(match g.map(|g| (g.graphics, g.default, g.memory)) {
        Some((Some(now), Some(default), memory)) if now != default => {
            let f = Finding::new("GPU clock", State::Better, format!("set to {now} MHz, the default is {default} MHz")).why(WHY);
            match memory {
                Some(m) => f.fix(vec![Sys::run(&["nvidia-smi", "-rac"])], vec![Change::GpuClock { memory: m, graphics: now }]),
                // The undo needs the memory clock too, so without one this stays the user's decision.
                None => f.next("To set the default again: sudo nvidia-smi -rac"),
            }
        }
        Some((Some(now), _, _)) => Finding::new("GPU clock", State::Fine, format!("{now} MHz, the default")),
        _ => Finding::new("GPU clock", State::Shown, "not reported by the driver"),
    });
    let others = h.ok(&["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"]).unwrap_or_default();
    let others: Vec<String> = others
        .lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            let name = Path::new(f.get(1)?).file_name()?.to_string_lossy().to_string();
            (!name.starts_with("dgx-serve")).then(|| format!("{name} (pid {})", f[0]))
        })
        .collect();
    v.push(if others.is_empty() {
        Finding::new("GPU programs", State::Fine, "none besides dgxer")
    } else {
        Finding::new("GPU programs", State::Better, others.join(", ")).why("They share the GPU and its memory with dgxer.").next("Stop them if you do not need them.")
    });
}

/// Support: the kernel's documentation of cpufreq. `powersave` holds the lowest frequency, and `scaling_max_freq` is the
/// limit that an administrator set below the hardware's `cpuinfo_max_freq`.
fn cpu(h: &Host, v: &mut Vec<Finding>) {
    const BASE: &str = "/sys/devices/system/cpu/cpufreq";
    const WHY: &str = "The CPU prepares every step of the GPU, so a slow CPU slows answers.";
    let policies: Vec<u32> = h.list(BASE).iter().filter_map(|n| n.strip_prefix("policy")?.parse().ok()).collect();
    if policies.is_empty() {
        v.push(Finding::new("CPU governor", State::Shown, "not reported"));
        return;
    }
    let (mut commands, mut changes, mut slow, mut names) = (vec![], vec![], vec![], vec![]);
    for p in &policies {
        let gov = h.read(&format!("{BASE}/policy{p}/scaling_governor")).unwrap_or_default();
        if !names.contains(&gov) {
            names.push(gov.clone());
        }
        let offered = h.read(&format!("{BASE}/policy{p}/scaling_available_governors")).unwrap_or_default();
        let better = ["schedutil", "performance"].into_iter().find(|g| offered.split_whitespace().any(|o| o == *g));
        if let ("powersave", Some(b)) = (gov.as_str(), better) {
            slow.push(format!("policy{p}"));
            commands.push(Sys::Write { path: format!("{BASE}/policy{p}/scaling_governor"), value: b.into() });
            changes.push(Change::CpuGovernor { policy: *p, old: gov });
        }
    }
    v.push(if slow.is_empty() {
        Finding::new("CPU governor", State::Fine, names.join(", "))
    } else {
        Finding::new("CPU governor", State::Better, format!("powersave on {}: it holds the lowest frequency", slow.join(", "))).why(WHY).fix(commands, changes)
    });

    let (mut commands, mut changes, mut capped) = (vec![], vec![], vec![]);
    for p in &policies {
        let n = |f: &str| h.read(&format!("{BASE}/policy{p}/{f}")).and_then(|t| t.parse::<u64>().ok());
        if let (Some(now), Some(max)) = (n("scaling_max_freq"), n("cpuinfo_max_freq"))
            && now < max
        {
            capped.push(format!("policy{p} at {} of {} MHz", now / 1000, max / 1000));
            commands.push(Sys::Write { path: format!("{BASE}/policy{p}/scaling_max_freq"), value: max.to_string() });
            changes.push(Change::CpuFrequencyCap { policy: *p, old: now });
        }
    }
    v.push(if capped.is_empty() {
        Finding::new("CPU frequency", State::Fine, "not limited")
    } else {
        Finding::new("CPU frequency", State::Better, format!("limited: {}", capped.join(", "))).why(WHY).fix(commands, changes)
    });
}

/// Support: earlyoom's manual (it ends the program with the highest score, as a rule the largest) and systemd-oomd's
/// (it ends a whole group of programs under memory pressure).
fn daemons(h: &Host, v: &mut Vec<Finding>) {
    let mut any = false;
    for d in ["earlyoom", "systemd-oomd"] {
        if h.output(&["systemctl", "is-active", d]).is_some_and(|(_, o)| o.trim() == "active") {
            any = true;
            let mut f = Finding::new("memory daemon", State::Better, format!("{d} is active"))
                .why("When memory runs low it ends a large program, and dgxer's server is the largest. Switching it off removes a protection: a program that uses up all memory can then freeze the machine.")
                .fix(vec![Sys::run(&["systemctl", "disable", "--now", d])], vec![Change::MemoryDaemon { unit: d.into() }]);
            if let Some(x) = &mut f.fix {
                x.alone = true;
            }
            v.push(f);
        }
    }
    if !any {
        v.push(Finding::new("memory daemon", State::Fine, "none active"));
    }
}

/// The disk under a folder that may not exist yet: `nvme0n1` for a file system on one of its partitions.
fn disk_name(h: &Host, dir: &Path) -> Option<String> {
    use std::os::unix::fs::MetadataExt as _;
    if h.commands.is_some() {
        // A stand-in has one disk.
        return h.list("/sys/block").into_iter().next();
    }
    let dev = dir.ancestors().find_map(|p| std::fs::metadata(p).ok())?.dev();
    let real = std::fs::canonicalize(format!("/sys/dev/block/{}:{}", libc::major(dev), libc::minor(dev))).ok()?;
    let disk = if real.join("queue").is_dir() { real } else { real.parent()?.to_path_buf() };
    disk.join("queue").is_dir().then(|| disk.file_name().map(|n| n.to_string_lossy().to_string())).flatten()
}

/// Support: 128 KiB is the kernel's own default (VM_READAHEAD_PAGES), so a smaller value was set by somebody.
fn read_ahead(h: &Host, disk: &str, v: &mut Vec<Finding>) {
    let path = format!("/sys/block/{disk}/queue/read_ahead_kb");
    v.push(match h.read(&path).and_then(|t| t.parse::<u64>().ok()) {
        Some(n) if n < 128 => Finding::new("disk read-ahead", State::Better, format!("{n} KiB on {disk}, the kernel's default is 128 KiB"))
            .why("Preparing the weights reads large files from start to end.")
            .fix(vec![Sys::Write { path, value: "128".into() }], vec![Change::ReadAhead { disk: disk.into(), old: n }]),
        Some(n) => Finding::new("disk read-ahead", State::Fine, format!("{n} KiB on {disk}")),
        None => Finding::new("disk read-ahead", State::Shown, "not reported"),
    });
}

/// Memory that the firmware keeps for the display. The variable: 4 bytes of attributes, the mode, then the size in MiB.
fn display(h: &Host, v: &mut Vec<Finding>) {
    let b = std::fs::read(h.path("/sys/firmware/efi/efivars/NvidiaDispFrmStatus-284e19b9-235f-4aab-ae4c-190456d1bd76")).unwrap_or_default();
    let Some(mib) = b.get(5..9).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]])) else {
        v.push(Finding::new("display memory", State::Shown, "not reported by the firmware"));
        return;
    };
    v.push(if mib > 512 {
        Finding::new("display memory", State::Better, format!("the firmware keeps {mib} MiB for the display"))
            .why("dgxer cannot use that memory.")
            .next("Lower the display memory in the UEFI setup, if you use no large screen. It takes effect at the next start of the machine.")
    } else {
        Finding::new("display memory", State::Fine, format!("{mib} MiB"))
    });
}

fn desktop(h: &Host, v: &mut Vec<Finding>) {
    let t = h.ok(&["systemctl", "get-default"]).map(|s| s.trim().to_string()).unwrap_or_else(|| "unknown".into());
    v.push(match t.as_str() {
        "graphical.target" => Finding::new("start target", State::Shown, "the machine starts with a desktop, which uses some memory (without one: sudo systemctl set-default multi-user.target, from the next start on)"),
        _ => Finding::new("start target", State::Shown, t),
    });
}

fn clock(h: &Host, v: &mut Vec<Finding>) {
    let s = h.ok(&["timedatectl", "show", "-p", "NTPSynchronized", "--value"]).map(|s| s.trim().to_string()).unwrap_or_default();
    v.push(match s.as_str() {
        "yes" => Finding::new("clock", State::Fine, "synchronized"),
        "no" => Finding::new("clock", State::Better, "the clock is not synchronized").why("A wrong time can make downloads fail and logs hard to read.").next("See what is wrong: timedatectl status"),
        _ => Finding::new("clock", State::Shown, "not reported"),
    });
}

/// The GPU memory of the running dgxer servers in GiB, which is most of what they hold. None when the driver names no such
/// server or does not say how much it holds.
pub fn servers_gib() -> Option<f64> {
    servers_gib_on(&Host::real())
}

fn servers_gib_on(h: &Host) -> Option<f64> {
    let o = h.ok(&["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"])?;
    let mib: Vec<f64> = o
        .lines()
        .map(|l| l.split(',').map(str::trim).collect::<Vec<_>>())
        .filter(|f| f.get(1).and_then(|n| Path::new(n).file_name()).is_some_and(|n| n.to_string_lossy().starts_with("dgx-serve")))
        .map(|f| f.get(2).and_then(|m| m.parse().ok()))
        .collect::<Option<_>>()?;
    (!mib.is_empty()).then(|| mib.iter().sum::<f64>() / 1024.0)
}

/// The programs that hold the most memory, for a machine with too little of it: "name (12 GiB)".
pub fn largest_programs(n: usize) -> Vec<String> {
    let mut v: Vec<(u64, String)> = std::fs::read_dir("/proc")
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().bytes().all(|b| b.is_ascii_digit()))
        .filter_map(|e| {
            let t = std::fs::read_to_string(e.path().join("status")).ok()?;
            let get = |k: &str| t.lines().find_map(|l| l.strip_prefix(k)?.strip_prefix(':')).map(|s| s.trim().to_string());
            let kib: u64 = get("VmRSS")?.split_whitespace().next()?.parse().ok()?;
            Some((kib, format!("{} (pid {}, {:.0} GiB)", get("Name")?, e.file_name().to_string_lossy(), kib as f64 / 1048576.0)))
        })
        .filter(|(kib, _)| *kib >= 1 << 20)
        .collect();
    v.sort_by(|a, b| b.0.cmp(&a.0));
    v.into_iter().take(n).map(|(_, s)| s).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A machine in a folder: a DGX Spark with nothing to say about it, then changed by `change`.
    struct Fake {
        dir: PathBuf,
        commands: BTreeMap<String, (i32, String)>,
    }

    impl Fake {
        fn new(name: &str) -> Fake {
            let dir = std::env::temp_dir().join(format!("dgxer-syscheck-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let mut f = Fake { dir, commands: BTreeMap::new() };
            f.file("/etc/os-release", "PRETTY_NAME=\"Ubuntu 24.04.3 LTS\"\n");
            f.file("/etc/dgx-release", "DGX_NAME=\"DGX Spark\"\nDGX_SWBUILD_VERSION=\"7.1.0\"\n\nDGX_OTA_VERSION=\"7.2.0\"\n\nDGX_OTA_VERSION=\"7.2.3\"\n");
            f.file("/proc/sys/kernel/osrelease", "6.11.0-1016-nvidia\n");
            f.file("/proc/meminfo", "MemTotal:       127535188 kB\nMemAvailable:   121634816 kB\n");
            f.file("/proc/buddyinfo", "Node 0, zone      DMA      5     10      5      8      6     10      9      8     11      7      9      8      3     15 \nNode 0, zone   Normal  74195  33736   8804   4515   3106   1562   1102    456    257    150    143     16      7    966 \n");
            f.file("/proc/swaps", "Filename Type Size Used Priority\n/swap.img file 16777212 0 -2\n");
            f.file("/sys/block/nvme0n1/queue/read_ahead_kb", "128\n");
            f.policy(0, "performance", 2_800_000, 2_800_000);
            f.policy(5, "performance", 3_900_000, 3_900_000);
            f.run(&format!("nvidia-smi {GPU_QUERY} --format=csv,noheader,nounits"), "NVIDIA GB10, 12.1, 580.178.04, [N/A], [N/A], [N/A]\n");
            f.run("nvidia-smi", "| NVIDIA-SMI 580.178.04    Driver Version: 580.178.04    CUDA Version: 13.0     |\n");
            f.run("nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits", "");
            f.run("docker info --format {{.ServerVersion}}", "29.1.3\n");
            f.run("docker info --format {{json .Runtimes}}", "{\"nvidia\":{},\"runc\":{}}\n");
            f.run("nvidia-ctk --version", "NVIDIA Container Toolkit CLI version 1.18.1\ncommit: 0\n");
            f.run("systemctl get-default", "graphical.target\n");
            f.run("timedatectl show -p NTPSynchronized --value", "yes\n");
            f
        }
        fn file(&mut self, p: &str, text: &str) {
            let p = self.dir.join(p.trim_start_matches('/'));
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, text).unwrap();
        }
        fn policy(&mut self, n: u32, governor: &str, now: u64, max: u64) {
            let b = format!("/sys/devices/system/cpu/cpufreq/policy{n}");
            self.file(&format!("{b}/scaling_governor"), governor);
            self.file(&format!("{b}/scaling_available_governors"), "conservative ondemand userspace powersave performance schedutil");
            self.file(&format!("{b}/scaling_max_freq"), &now.to_string());
            self.file(&format!("{b}/cpuinfo_max_freq"), &max.to_string());
        }
        fn run(&mut self, argv: &str, out: &str) {
            self.commands.insert(argv.into(), (0, out.into()));
        }
        fn look(&self) -> (Facts, Vec<Finding>) {
            look(&Host::stand_in(&self.dir, self.commands.clone()), true, Path::new("/"))
        }
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn to_change(v: &[Finding]) -> Vec<&'static str> {
        v.iter().filter(|f| matches!(f.state, State::Better | State::Must)).map(|f| f.name).collect()
    }

    #[test]
    fn every_check_stands_in_one_group_and_each_group_comes_once() {
        let mut f = Fake::new("groups");
        f.run("systemctl is-active earlyoom", "active\n");
        let mut told: Vec<&str> = Vec::new();
        let (_, found) = look_each(&Host::stand_in(&f.dir, f.commands.clone()), true, Path::new("/"), &mut |x| told.push(x.name));
        let names: Vec<&str> = found.iter().map(|x| x.name).collect();
        // What is shown while the checks run is what counts below, in the same order.
        assert_eq!(told, names);
        let mut groups: Vec<&str> = names.iter().map(|n| crate::screen::group_of(n).unwrap_or_else(|| panic!("{n} has no group"))).collect();
        groups.dedup();
        let want: Vec<&str> = crate::screen::GROUPS.iter().map(|g| g.0).filter(|g| groups.contains(g)).collect();
        assert_eq!(groups, want);
        assert!(groups.len() >= 4, "{groups:?}");
    }

    #[test]
    fn a_stock_machine_has_nothing_to_change_and_shows_its_five_facts() {
        let (facts, v) = Fake::new("stock").look();
        assert_eq!(to_change(&v), Vec::<&str>::new());
        assert_eq!(facts.system, "DGX OS 7.2.3 (Ubuntu 24.04.3 LTS), kernel 6.11.0-1016-nvidia");
        assert_eq!(facts.driver, "580.178.04");
        assert_eq!(facts.cuda, "13.0");
        assert_eq!(facts.docker, "29.1.3, NVIDIA Container Toolkit 1.18.1");
        assert_eq!(facts.memory, "122 GiB, 116 GiB available now");
    }

    #[test]
    fn every_finding_is_told_once_and_in_order() {
        let f = Fake::new("told");
        let mut told = Vec::new();
        let (_, v) = look_each(&Host::stand_in(&f.dir, f.commands.clone()), true, Path::new("/"), &mut |x| told.push(x.name));
        assert_eq!(told, v.iter().map(|x| x.name).collect::<Vec<_>>());
        assert!(told.len() > 15, "{told:?}");
    }

    #[test]
    fn the_memory_of_the_servers_is_known_only_when_the_driver_says_it() {
        let mut f = Fake::new("held");
        let held = |f: &Fake| servers_gib_on(&Host::stand_in(&f.dir, f.commands.clone()));
        assert_eq!(held(&f), None);
        let q = "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits";
        f.run(q, "7, /usr/bin/python3, 2048\n9, /opt/dgxer/qwen4/dgx-serve-cuda, 40960\n");
        assert_eq!(held(&f), Some(40.0));
        f.run(q, "9, /opt/dgxer/qwen4/dgx-serve-cuda, [N/A]\n");
        assert_eq!(held(&f), None);
    }

    #[test]
    fn free_blocks_are_counted_from_2_mib_on_for_every_page_size() {
        // 4 KiB pages: 2 MiB is the tenth column. The first zone's 512 blocks of 2 MiB and the second's 3 of 4 MiB count.
        let two = "Node 0, zone DMA 9 9 9 9 9 9 9 9 9 512 0\nNode 0, zone Normal 1 0 0 0 0 0 0 0 0 0 3 \n";
        let small = |pages: u32, size: u32| f64::from(pages * size) / f64::from(1u32 << 30);
        let large = 1.0 + 12.0 / 1024.0;
        assert_eq!(blocks_gib(two, 4096), Some((large, large + small(9 * 511 + 1, 4096))));
        // 64 KiB pages: 2 MiB is the sixth.
        assert_eq!(blocks_gib("Node 0, zone Normal 7 7 7 7 7 512", 65536), Some((1.0, 1.0 + small(7 * 31, 65536))));
        assert_eq!(blocks_gib("Node 0, zone Normal 7 7 7", 4096), Some((0.0, small(7 * 7, 4096))));
        assert_eq!((blocks_gib("", 4096), blocks_gib("Node 0, zone Normal 7 x", 4096)), (None, None));
    }

    #[test]
    fn memory_blocks_are_shown_and_never_advice() {
        let f = Fake::new("blocks");
        let h = Host::stand_in(&f.dir, f.commands.clone());
        let shown = memory_blocks(&h);
        assert!(shown.state == State::Shown && shown.value.ends_with(" % of the free memory"), "{shown:?}");
        std::fs::remove_file(f.dir.join("proc/buddyinfo")).unwrap();
        assert_eq!((memory_blocks(&h).state, memory_blocks(&h).value.as_str()), (State::Shown, "not reported"));
    }

    /// Each version found stands beside the tested one, and neither a newer nor an older one is advice by itself.
    #[test]
    fn the_tested_versions_stand_beside_the_found_ones() {
        let mut f = Fake::new("tested");
        let value = |f: &Fake, n: &str| f.look().1.into_iter().find(|x| x.name == n).unwrap().value;
        assert_eq!(value(&f, "driver"), format!("580.178.04 (this release was tested with {TESTED_DRIVER})"));
        assert!(value(&f, "system").ends_with(&format!(" (this release was tested with DGX OS {TESTED_DGX_OS})")), "{}", value(&f, "system"));
        assert_eq!(value(&f, "firmware"), format!("unknown (this release was tested with {TESTED_FIRMWARE})"));
        f.file("/etc/dgx-release", &format!("DGX_OTA_VERSION=\"1.0\"\nDGX_OTA_VERSION=\"{TESTED_DGX_OS}\"\n"));
        f.file("/sys/class/dmi/id/bios_version", &format!("{TESTED_FIRMWARE}\n"));
        for n in ["system", "firmware"] {
            assert!(value(&f, n).ends_with(", as in this release's tests"), "{}", value(&f, n));
        }
        f.run(&format!("nvidia-smi {GPU_QUERY} --format=csv,noheader,nounits"), "NVIDIA GB10, 12.1, 999.1, [N/A], [N/A], [N/A]\n");
        assert_eq!(to_change(&f.look().1), Vec::<&str>::new());
    }

    #[test]
    fn a_start_on_a_healthy_machine_says_nothing_and_each_trouble_is_named() {
        let at = |f: &Fake, free: u64| at_start(&Host::stand_in(&f.dir, f.commands.clone()), &[(Path::new("/w"), Some(free)), (Path::new("/s"), None)]);
        let mut f = Fake::new("start");
        assert_eq!(to_change(&at(&f, 5 << 30)), Vec::<&str>::new());
        assert_eq!(to_change(&at(&f, 5 << 20)), ["disk"]);
        let apps = "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits";
        f.run(apps, "7, /usr/bin/python3, 2048\n9, /opt/dgxer/qwen4/dgx-serve-cuda, 40960\n");
        f.file("/etc/systemd/system/gpu-clock.service", "[Service]\nExecStart=/usr/bin/nvidia-smi -lgc 2418\n");
        f.run("systemctl is-enabled gpu-clock.service", "enabled\n");
        let v = at(&f, 5 << 30);
        assert_eq!(to_change(&v), ["GPU clock lock", "GPU programs"]);
        // Each has one next step.
        assert!(v.iter().filter(|x| x.state == State::Better).all(|x| x.fix.is_some() || !x.next.is_empty()), "{v:?}");
        // Only a driver that is known to be too old stops a start.
        let q = format!("nvidia-smi {GPU_QUERY} --format=csv,noheader,nounits");
        for (says, state) in [("570.1", State::Must), ("580.1", State::Fine), ("[N/A]", State::Better)] {
            f.run(&q, &format!("NVIDIA GB10, 12.1, {says}, [N/A], [N/A], [N/A]\n"));
            assert_eq!(at(&f, 5 << 30).iter().find(|x| x.name == "driver").unwrap().state, state, "{says}");
        }
        f.commands.remove(&q);
        let v = at(&f, 5 << 30);
        assert!(v.iter().all(|x| x.state != State::Must) && to_change(&v) == ["gpu"], "{v:?}");
    }

    #[test]
    fn a_limited_cpu_gets_a_fix_that_knows_the_old_value() {
        let mut f = Fake::new("cap");
        f.policy(5, "powersave", 2_000_000, 3_900_000);
        let (_, v) = f.look();
        assert_eq!(to_change(&v), ["CPU governor", "CPU frequency"]);
        let cap = v.iter().find(|x| x.name == "CPU frequency").unwrap();
        assert!(cap.value.contains("policy5 at 2000 of 3900 MHz"));
        assert_eq!(cap.fix.as_ref().unwrap().changes, [Change::CpuFrequencyCap { policy: 5, old: 2_000_000 }]);
        let gov = v.iter().find(|x| x.name == "CPU governor").unwrap();
        assert_eq!(gov.fix.as_ref().unwrap().changes, [Change::CpuGovernor { policy: 5, old: "powersave".into() }]);
    }

    #[test]
    fn a_memory_daemon_has_a_question_of_its_own() {
        let mut f = Fake::new("oom");
        f.run("systemctl is-active earlyoom", "active\n");
        let (_, v) = f.look();
        assert_eq!(to_change(&v), ["memory daemon"]);
        let d = v.iter().find(|x| x.name == "memory daemon").unwrap();
        assert!(d.fix.as_ref().unwrap().alone);
        assert!(d.why.contains("removes a protection"));
    }

    #[test]
    fn only_an_enabled_unit_that_locks_the_clock_counts() {
        let mut f = Fake::new("lock");
        f.file("/etc/systemd/system/gpu-clock.service", "[Service]\nExecStart=/usr/bin/nvidia-smi -lgc 2418\n");
        f.file("/etc/systemd/system/other.service", "[Service]\nExecStart=/usr/bin/nvidia-smi -q\n");
        assert_eq!(to_change(&f.look().1), Vec::<&str>::new());
        f.run("systemctl is-enabled gpu-clock.service", "enabled\n");
        f.run("systemctl is-enabled other.service", "enabled\n");
        let (_, v) = f.look();
        assert_eq!(to_change(&v), ["GPU clock lock"]);
    }

    #[test]
    fn a_changed_gpu_clock_is_fixed_only_when_its_undo_is_known() {
        let mut f = Fake::new("clock");
        let q = format!("nvidia-smi {GPU_QUERY} --format=csv,noheader,nounits");
        f.run(&q, "NVIDIA GB10, 12.1, 580.178.04, 1500, 8533, 2418\n");
        let (_, v) = f.look();
        let c = v.iter().find(|x| x.name == "GPU clock").unwrap();
        assert_eq!(c.fix.as_ref().unwrap().changes, [Change::GpuClock { memory: 8533, graphics: 1500 }]);
        f.run(&q, "NVIDIA GB10, 12.1, 580.178.04, 1500, [N/A], 2418\n");
        let (_, v) = f.look();
        let c = v.iter().find(|x| x.name == "GPU clock").unwrap();
        assert!(c.state == State::Better && c.fix.is_none() && c.next.contains("-rac"));
    }

    #[test]
    fn what_a_server_cannot_run_without_must_change() {
        let mut f = Fake::new("must");
        f.run(&format!("nvidia-smi {GPU_QUERY} --format=csv,noheader,nounits"), "NVIDIA RTX 6000, 8.9, 570.1, 1, 1, 1\n");
        f.commands.remove("docker info --format {{.ServerVersion}}");
        f.file("/proc/meminfo", "MemTotal: 65535188 kB\nMemAvailable: 61634816 kB\n");
        let (facts, v) = f.look();
        assert_eq!(to_change(&v), ["gpu", "driver", "docker", "memory in total"]);
        assert_eq!(facts.docker, "does not answer");
        assert!(v.iter().filter(|x| x.state == State::Must).all(|x| x.check().level == Level::Fail));
    }
}
