//! `dgxer setup`: from an installed command to a running server that has answered one request.
//!
//! Four steps: this machine (checks, and fixes that the user agrees to), what to run, where and how, and a summary. Nothing
//! is downloaded, written or started before the summary, except a fix. Then: download, prepare, API key, start, one
//! request. Every step looks at what is there, so a second run goes on where the last one ended.
//!
//! The preparation and the start are `dgxer prepare` and `dgxer start`, run as programs of their own: setup adds no second
//! way to do either.

use crate::clients;
use crate::fetch::{self, Checkpoint, Source};
use crate::fixes::{Change, Fix, Record, Sys};
use crate::native::{self, Liveness, RunRecord};
use crate::plan::{self, Context};
use crate::recipe::{RecipeFile, Resolved};
use crate::settings::{self, Tool};
use crate::screen;
use crate::store::{DEFAULT_RECIPE, Store, names, user_dir};
use crate::syscheck::{self, Finding, Host, State};
use crate::term::{self, Busy, Row, Tone, Ui, gib};
use crate::{report, service, update};
use anyhow::{Context as _, Result, anyhow, bail};
use std::io::{BufRead as _, IsTerminal as _, Read as _, Write as _};
use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(clap::Args, Debug, Clone, Default)]
pub struct SetupArgs {
    /// Ask nothing and take every default. It never changes the system (see --system-fixes) and stops no running server.
    #[arg(long, short = 'y')]
    pub yes: bool,
    /// A recipe to download and prepare (several: repeat it). The first one is started.
    #[arg(long)]
    pub recipe: Vec<String>,
    /// Check the machine and print what setup would do; change nothing.
    #[arg(long)]
    pub dry_run: bool,
    /// Make the system changes that setup advises, without a question for each. Only changes that have an undo; those that
    /// take a protection away are left out.
    #[arg(long)]
    pub system_fixes: bool,
    /// Ask with numbers in plain lines, without lists that move (also: DGXER_PLAIN=1).
    #[arg(long)]
    pub plain: bool,
    /// Download and prepare only.
    #[arg(long)]
    pub no_start: bool,
    /// Take back the system changes that setup made.
    #[arg(long, conflicts_with_all = ["recipe", "system_fixes", "no_start"])]
    pub undo: bool,
}

/// Why setup ended before its last step.
enum End {
    /// Something must change first; it was printed.
    Must,
    /// Nobody can be asked, and the options do not answer everything; the ways to go on were printed.
    NoTerminal,
    /// The user said no.
    Declined,
    Stopped,
    Failed(anyhow::Error),
}

impl From<anyhow::Error> for End {
    fn from(e: anyhow::Error) -> End {
        End::Failed(e)
    }
}

type Step<T> = std::result::Result<T, End>;
type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

/// The licenses, as the model cards state them.
const LICENSES: &[(&str, &str)] = &[
    ("nvidia/Qwen4-35B-A3B-NVFP4", "Apache License 2.0"),
    ("nvidia/Qwen4-35B-NVFP4", "Apache License 2.0"),
    ("nvidia/Qwen4-35B-A3B-FP4-Local", "Apache License 2.0"),
    ("nvidia/Qwen3.8-Flash-Next-FP4-Local", "NVIDIA Open Model Agreement"),
    ("nvidia/Qwen3.8-Flash-Next-NVFP4", "NVIDIA Open Model License"),
    ("meta-models/Muse-Glimmer-1.5-30B-NVFP4", "Apache License 2.0"),
    ("meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", "Apache License 2.0"),
];

/// Checkpoints whose publisher asks for a usage policy to be read: the file in the repository.
const POLICIES: &[(&str, &str)] = &[("meta-models/Muse-Glimmer-1.5-30B-NVFP4", "blob/main/USAGE_POLICY.md")];

/// The order of the list, by the recipes' keys; other built-in recipes are not offered, but `--recipe` takes them.
const OFFERED: &[&str] = &["qwen4", "qwen4-fp4local", "qwen4-1m", "qwen38", "qwen38-nvfp4", "muse-nvfp4"];

/// The memory that the pack step needs (tools/prepare-weights.sh, MIN_MEM_GIB). Muse is packed without the GPU.
const PACK_GIB: f64 = 90.0;
const MUSE_PACK_GIB: f64 = 4.0;

/// The space that stays free on each file system after everything that setup writes there. The weights often go to the
/// disk that holds the system, and a full one stops more than dgxer.
const SPARE_GIB: u64 = 20;

/// Runs setup and returns the exit code: 0 done, 1 a step failed, 3 something must change first or
/// nobody can be asked, 4 declined, 130 stopped.
pub fn run(a: &SetupArgs) -> i32 {
    term::catch_signals();
    let env = |k: &str| std::env::var(k).ok();
    let mut ui = Ui::real(!a.yes && !a.dry_run, a.plain, &env);
    match flow(a, &mut ui, &env) {
        Ok(()) => 0,
        // Not 0: a script must not take this for a finished setup.
        Err(End::NoTerminal) => 3,
        Err(End::Must) => {
            ui.blank();
            ui.text("Setup stopped here. When that is done, run dgxer setup again.");
            3
        }
        Err(End::Declined) => {
            ui.blank();
            ui.text("Stopped at your answer. Run dgxer setup again at any time.");
            4
        }
        Err(End::Stopped) => {
            ui.blank();
            ui.text("Stopped. Nothing is lost: run dgxer setup again to go on.");
            130
        }
        Err(End::Failed(e)) => {
            ui.blank();
            ui.item("  failed  ", Tone::Bad, &format!("{e:#}"));
            1
        }
    }
}

/// One recipe with everything that the list and the plan say about it.
struct Candidate {
    r: Resolved,
    ck: Checkpoint,
    /// The drafter's checkpoint, of a recipe that has one.
    drafter: Option<Checkpoint>,
    /// The bytes to download, the drafter's with them.
    download: u64,
    out: PathBuf,
    prepared: bool,
    /// The bytes that the preparation still needs on the disk of `out`.
    prepare: u64,
    /// Why it cannot be chosen.
    closed: Option<String>,
}

impl Candidate {
    /// The recipe's key, for files, commands and comparisons.
    fn name(&self) -> &str {
        &self.r.name
    }

    /// Its name on the screen.
    fn shown(&self) -> &str {
        &self.r.shown
    }

    /// The checkpoints with files to download, and the bytes of each.
    fn downloads(&self) -> Vec<(&Checkpoint, u64)> {
        let drafter = self.drafter.as_ref().map(|d| (d, d.left()));
        let main = self.download.saturating_sub(drafter.map_or(0, |d| d.1));
        std::iter::once((&self.ck, main)).chain(drafter).filter(|(_, b)| *b > 0).collect()
    }

    /// The memory that its preparation needs, in GiB.
    fn pack_gib(&self) -> f64 {
        if self.r.str("model", "family") == Some("muse") { MUSE_PACK_GIB } else { PACK_GIB }
    }
}

/// The names of recorded servers' recipes, as people see them.
fn shown_list(keys: &[String]) -> String {
    let n = names();
    keys.iter().map(|k| n.shown(k)).collect::<Vec<_>>().join(", ")
}

/// What this dgxer is and where its files are.
struct Me<'a> {
    env: Env<'a>,
    exe: PathBuf,
    /// The servers run in containers.
    container: bool,
    /// The folder with `tools/`.
    files: PathBuf,
    /// `~/.local/state/dgxer`.
    state: PathBuf,
    /// This run has the docker group only through `sg` (install.sh added the user a moment ago).
    new_group: bool,
}

fn me(env: Env) -> Result<Me> {
    let exe = std::env::current_exe().context("finding this dgxer's path")?;
    let vdir = update::version_dir_of_exe(&exe);
    let image = vdir.as_deref().map(update::image_of).transpose()?.flatten();
    let files = match (&vdir, &image) {
        (Some(d), Some(_)) => d.join("src"),
        _ => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| ".".into());
            let d = native::repo_root(None, &cwd, Some(&exe))?;
            if native::is_host_files(&d) {
                bail!("dgxer setup needs an installed dgxer: curl -fsSL https://dgxer.com/install.sh | sh");
            }
            d
        }
    };
    let state = native::state_dir(env)?.parent().expect("ends in run").to_path_buf();
    Ok(Me { env, exe, container: image.is_some(), files, state, new_group: env("DGXER_SETUP_NEW_GROUP").is_some() })
}

fn flow(a: &SetupArgs, ui: &mut Ui, env: Env) -> Step<()> {
    let t0 = Instant::now();
    let me = me(env)?;
    let record = Record::at(&me.state);
    if a.undo {
        return undo(a, ui, &record);
    }
    let terminal = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    if !terminal && !a.dry_run && (!a.yes || a.recipe.is_empty()) {
        for l in unattended_text() {
            ui.line(&l);
        }
        return Err(End::NoTerminal);
    }
    let _lock = if a.dry_run { None } else { Some(open_files(&me, ui)?) };
    ui.line("dgxer setup                       Ctrl-C stops; the same command goes on later");
    ui.line(&"-".repeat(78));

    let fixed = machine(a, ui, &me, &record, terminal)?;
    let store = Store::load(user_dir().as_deref())?;
    for b in &store.bad {
        ui.item("  left out ", Tone::Warn, &b.why);
    }
    let mut answers = Answers::default();
    let (chosen, plan) = loop {
        let mut chosen = choose(a, ui, &me, &store, &mut answers)?;
        let plan = settle(a, ui, &me, &store, &mut chosen, &mut answers)?;
        summary(ui, &me, &chosen, &plan);
        ui.blank();
        if a.dry_run {
            ui.text("Dry run: nothing was changed.");
            return Ok(());
        }
        ui.text(if fixed { "Only the fixes above were made. Nothing else has been changed." } else { "Nothing has been changed yet." });
        if !ui.can_ask() {
            break (chosen, plan);
        }
        match ui.menu("Your choice", &["Start", "Change an answer", "Quit"]).ok_or(End::Stopped)? {
            0 => break (chosen, plan),
            1 => change(ui, &chosen, &plan, &mut answers)?,
            _ => return Err(End::Declined),
        }
    };
    ui.blank();
    carry_out(ui, &me, &record, &chosen, &plan, terminal)?;
    Ok(finish(ui, &me, &chosen, &plan, t0.elapsed())?)
}

/// What the user answered. None: not asked yet, so the question comes.
#[derive(Default)]
struct Answers {
    /// The recipes as they were chosen, before a folder or a port made them the user's own.
    recipes: Option<Vec<String>>,
    folder: Option<PathBuf>,
    /// The row of the recipe to start; the inner None: no start.
    start: Option<Option<usize>>,
    port: Option<u16>,
    boot: Option<bool>,
}

/// Asks which answer to give again, and forgets it.
fn change(ui: &mut Ui, chosen: &[Candidate], p: &Plan, answers: &mut Answers) -> Step<()> {
    let mut rows = vec!["Models (also asks folder and start again)"];
    if chosen.iter().any(|c| !c.prepared) {
        rows.push("Folder of the prepared weights");
    }
    rows.push("What starts now");
    if answers.port.is_some() {
        rows.push("Port");
    }
    if p.start.is_some() {
        rows.push("Start at every boot");
    }
    rows.push("Nothing, go back");
    ui.blank();
    match rows[ui.menu("Change", &rows).ok_or(End::Stopped)?].split(' ').next() {
        Some("Models") => *answers = Answers::default(),
        Some("Folder") => answers.folder = None,
        Some("What") => answers.start = None,
        Some("Port") => answers.port = None,
        Some("Start") => answers.boot = None,
        _ => {}
    }
    Ok(())
}

/// What stands on the screen when nobody can be asked.
pub fn unattended_text() -> Vec<String> {
    [
        "There is no terminal to ask on, so nothing was downloaded and nothing on this",
        "system was changed. To go on:",
        "  dgxer setup                                  asks, on a terminal",
        "  dgxer setup --yes --recipe qwen4-nvfp4       asks nothing: downloads, starts",
        "  dgxer setup --dry-run --recipe qwen4-nvfp4   shows what that would do",
    ]
    .map(String::from)
    .to_vec()
}

/// The lock against a second setup, and the log file (mode 600; the last run's stays as setup.log.1).
fn open_files(me: &Me, ui: &mut Ui) -> Result<std::fs::File> {
    std::fs::create_dir_all(&me.state).with_context(|| format!("creating {}", me.state.display()))?;
    let lock = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(me.state.join("setup.lock"))?;
    if lock.try_lock().is_err() {
        bail!("another dgxer setup runs: wait for it, or stop it");
    }
    let p = me.state.join("setup.log");
    let _ = std::fs::rename(&p, me.state.join("setup.log.1"));
    ui.log_to(std::fs::OpenOptions::new().create(true).truncate(true).write(true).mode(0o600).open(&p).with_context(|| format!("opening {}", p.display()))?);
    Ok(lock)
}

// --- 1. this machine ------------------------------------------------------------------------------------------------

fn machine(a: &SetupArgs, ui: &mut Ui, me: &Me, record: &Record, terminal: bool) -> Step<bool> {
    ui.heading("1/4  This machine");
    let mut group = None;
    let (_, found) = syscheck::look_each(&Host::real(), me.container, &native::hub_cache(me.env), &mut |f| {
        let (word, tone) = match f.state {
            State::Fine => ("ok", Tone::Good),
            State::Shown => ("info", Tone::Plain),
            State::Better => ("better", Tone::Warn),
            State::Must => ("must", Tone::Bad),
        };
        let g = screen::group_of(f.name);
        if g != group {
            if group.is_some() {
                ui.blank();
            }
            ui.line(&format!("  {}", g.unwrap_or("Other")));
            group = g;
        }
        ui.check(word, tone, f.name, &f.value);
    });
    ui.blank();
    let of = |s: State| found.iter().filter(move |f| f.state == s);
    ui.text(&format!("{} checks are fine, and {} values are shown without advice.", of(State::Fine).count(), of(State::Shown).count()));
    let better: Vec<&Finding> = of(State::Better).collect();
    let mut offers: Vec<(&Finding, &Fix)> = Vec::new();
    for f in &better {
        ui.item("  better   ", Tone::Warn, &format!("{}: {}", f.name, f.why));
        match &f.fix {
            Some(x) => {
                offers.push((f, x));
                let n = if x.alone { String::new() } else { format!(" {}", offers.iter().filter(|o| !o.1.alone).count()) };
                for (i, c) in x.commands.iter().enumerate() {
                    ui.line(&format!("           {}{}", if i == 0 { format!("fix{n}: ") } else { "       ".into() }, c.shell()));
                }
                if x.until_restart() {
                    ui.line("           It lasts until the next restart of the machine.");
                }
            }
            None => ui.item("           ", Tone::Plain, &f.next),
        }
    }
    let musts: Vec<&Finding> = of(State::Must).collect();
    for f in &musts {
        ui.item("  must     ", Tone::Bad, &format!("{}: {}. {}", f.name, f.value, f.why));
        ui.item("           ", Tone::Plain, &f.next);
    }
    if !musts.is_empty() {
        return Err(End::Must);
    }
    if a.dry_run || offers.is_empty() {
        return Ok(false);
    }
    let group: Vec<_> = offers.iter().filter(|o| !o.1.alone).collect();
    let picked: Vec<usize> = if group.is_empty() {
        vec![]
    } else if a.system_fixes {
        (0..group.len()).collect()
    } else if ui.can_ask() {
        ui.blank();
        ui.text("Each fix runs with sudo as shown. dgxer setup --undo takes it back.");
        let names: Vec<String> = group.iter().map(|(f, _)| f.name.to_string()).collect();
        ui.some_of("Which fixes", &names).ok_or(End::Stopped)?
    } else {
        vec![]
    };
    let mut fixed = false;
    for i in picked {
        fixed |= fix(ui, record, group[i].0.name, group[i].1, terminal);
        // Ctrl-C at sudo's question for the password ends setup, not only that fix.
        if term::stopped() {
            return Err(End::Stopped);
        }
    }
    // Taking a protection away is a question of its own, and never part of a list or an option.
    for (f, x) in offers.iter().filter(|o| o.1.alone) {
        if ui.can_ask() && ui.yes(&format!("{}: switch it off and give up that protection?", f.value), false).ok_or(End::Stopped)? {
            fixed |= fix(ui, record, f.name, x, terminal);
            if term::stopped() {
                return Err(End::Stopped);
            }
        }
    }
    Ok(fixed)
}

/// Makes one agreed change. A failure is said and setup goes on: no fix is needed for a server to run.
fn fix(ui: &mut Ui, record: &Record, name: &str, x: &Fix, terminal: bool) -> bool {
    let _busy = Busy::new();
    let r = record.apply(x, &mut |s: &Sys| {
        ui.line(&format!("  + {}", s.shell()));
        s.exec(terminal)
    });
    match r {
        Ok(()) => {
            ui.item("  done     ", Tone::Good, &format!("{name}. The old state is recorded."));
            true
        }
        Err(e) => {
            ui.item("  not done ", Tone::Warn, &format!("{name}: {e:#}"));
            false
        }
    }
}

fn undo(a: &SetupArgs, ui: &mut Ui, record: &Record) -> Step<()> {
    let open = record.open()?;
    if open.is_empty() {
        record.forget_restarted()?;
        ui.line("Nothing to undo: dgxer setup has made no change that is still in force.");
        return Ok(());
    }
    ui.line("dgxer setup made these changes to the system:");
    for c in &open {
        ui.item("  - ", Tone::Plain, &c.title());
        for s in c.undo()? {
            ui.line(&format!("      undo: {}", s.shell()));
        }
    }
    if a.dry_run {
        return Ok(());
    }
    if !a.yes {
        if !ui.can_ask() {
            ui.line("There is no terminal to ask on: add --yes to undo them.");
            return Err(End::NoTerminal);
        }
        if ui.yes("Undo all of them?", false) != Some(true) {
            return Err(End::Declined);
        }
    }
    let terminal = std::io::stdin().is_terminal();
    let mut failed = 0;
    for c in &open {
        match record.undo(c, &mut |s| s.exec(terminal)) {
            Ok(()) => ui.item("  undone   ", Tone::Good, &c.title()),
            Err(e) => {
                failed += 1;
                ui.item("  not done ", Tone::Bad, &format!("{e:#}"));
            }
        }
    }
    record.forget_restarted()?;
    if failed > 0 { Err(End::Failed(anyhow!("{failed} change(s) are still in force"))) } else { Ok(()) }
}

// --- 2. what to run ---------------------------------------------------------------------------------------------------

/// The bytes of the files under `d`.
fn tree_bytes(d: &Path) -> u64 {
    std::fs::read_dir(d)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => tree_bytes(&e.path()),
            Ok(t) if t.is_file() => e.metadata().map(|m| m.len()).unwrap_or(0),
            _ => 0,
        })
        .sum()
}

fn candidate(me: &Me, r: Resolved) -> Result<Candidate> {
    r.check_cross()?;
    r.check_key_file()?;
    let ctx = Context { repo: me.files.clone(), env: me.env, serve_bin: None, look: &plan::look_at };
    let out = plan::out_dir(&r, &ctx)?;
    let we = std::fs::read_to_string(out.join("weights.env")).ok().and_then(|t| plan::parse_weights_env(&t).ok()).unwrap_or_default();
    let accepted = r.accepted_revisions();
    let from = we.get("MODEL_REV").and_then(|v| accepted.iter().find(|(_, x)| x == v)).cloned();
    let drafter_there = plan::drafter_files(&r, &we).is_ok_and(|d| d.is_none_or(|d| Path::new(&d.packed).is_file()));
    let prepared = from.is_some() && we.get("PACKED").is_some_and(|p| Path::new(p).is_file()) && drafter_there;
    let cache = native::hub_cache(me.env);
    let (repo, revision) = from.or_else(|| fetch::pick_revision(&cache, &accepted)).ok_or_else(|| anyhow!("recipe {} names no checkpoint", r.shown))?;
    let checkpoint = r.str("prepare", "checkpoint").unwrap_or("");
    let pinned = |checkpoint: &str, repo: String, revision: String| -> Result<Checkpoint> {
        let m = me.files.join("tools/weights").join(fetch::manifest_name(checkpoint, &revision));
        let text = std::fs::read_to_string(&m).with_context(|| format!("reading {}", m.display()))?;
        Ok(Checkpoint { dir: cache.join(fetch::folder(&repo)), repo, revision, files: fetch::hub_files(&text)? })
    };
    let ck = pinned(checkpoint, repo, revision)?;
    let drafter = r.drafter().map(|(repo, revision)| pinned(&format!("{checkpoint}-drafter"), repo, revision)).transpose()?;
    // Prepared fp4local weights hold everything; the others are served from the checkpoint too.
    let download = if prepared && checkpoint == "fp4local" { 0 } else { ck.left() + drafter.as_ref().map_or(0, Checkpoint::left) };
    let gib_needed = r.get("requires", "prepare_disk_gib").and_then(|v| v.as_integer()).unwrap_or(0) as u64;
    let prepare = if prepared { 0 } else { (gib_needed << 30).saturating_sub(tree_bytes(&out)) };
    let mut c = Candidate { r, ck, drafter, download, out, prepared, prepare, closed: None };
    c.closed = closed(me, &c)?;
    Ok(c)
}

/// Why this machine cannot run the recipe now, if it cannot.
fn closed(me: &Me, c: &Candidate) -> Result<Option<String>> {
    if !me.container && settings::find_tool(Tool::Serve, c.r.family()?, None, None).is_err() {
        let model = if c.r.family()? == "muse" { "muse" } else { "both" };
        return Ok(Some(format!("not built on this machine: run install.sh --from-source --model {model}")));
    }
    if c.download > 0 && fetch::offline(me.env) {
        return Ok(Some("not downloaded, and HF_HUB_OFFLINE forbids downloads".into()));
    }
    Ok(short_disk(&needs(&[c])))
}

/// What a set of recipes needs on one file system.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Need {
    device: u64,
    at: PathBuf,
    bytes: u64,
}

/// The disk that the recipes need, added up for each file system. Recipes that share a checkpoint or a weights folder count
/// it once.
fn needs(v: &[&Candidate]) -> Vec<Need> {
    let mut parts: Vec<(PathBuf, u64)> = Vec::new();
    for c in v {
        let downloads = c.downloads().into_iter().map(|(ck, b)| (ck.dir.clone(), b));
        for (p, b) in downloads.chain([(c.out.clone(), c.prepare)]) {
            if b > 0 && !parts.iter().any(|(q, _)| *q == p) {
                parts.push((p, b));
            }
        }
    }
    let mut out: Vec<Need> = Vec::new();
    for (p, b) in parts {
        let device = p.ancestors().find_map(|a| std::fs::metadata(a).ok()).map(|m| m.dev()).unwrap_or(0);
        match out.iter_mut().find(|n| n.device == device) {
            Some(n) => n.bytes += b,
            None => out.push(Need { device, at: p, bytes: b }),
        }
    }
    out
}

/// The first file system with too little space, in words.
fn short_disk(v: &[Need]) -> Option<String> {
    v.iter().find_map(|n| Some(format!("{} on the disk of {}", too_little(n.bytes, native::free_bytes(&n.at)?)?, n.at.display())))
}

/// Why `free` bytes do not hold `need` bytes and the space that stays free.
fn too_little(need: u64, free: u64) -> Option<String> {
    (free < need.saturating_add(SPARE_GIB << 30)).then(|| format!("needs {:.0} GiB and {SPARE_GIB} GiB to spare, {:.0} GiB free", in_gib(need).ceil(), in_gib(free).floor()))
}

fn in_gib(b: u64) -> f64 {
    b as f64 / f64::from(1u32 << 30)
}

/// One row of the list, without its number. With it, at most 80 columns.
/// In a narrower window the model comes last, so that a cut leaves the sizes.
fn row(c: &Candidate, narrow: bool) -> String {
    let mut model = c.ck.repo.rsplit('/').next().unwrap_or("").to_string();
    if c.r.get("serve", "max_model_len").and_then(|v| v.as_integer()).is_some_and(|l| l >= 1 << 20) {
        model.push_str(", 1M context");
    }
    let dl = if c.download == 0 { "here".into() } else { gib(c.download) };
    let prep = if c.prepared { "ready".into() } else { format!("{:.0} GiB", in_gib(c.prepare).ceil()) };
    let (name, model) = (term::plain(c.shown(), 15), term::plain(&model, 33));
    if narrow { format!("{name:<15} {dl:>8}  {prep:>8}  {model}") } else { format!("{name:<15} {model:<33} {dl:>10}  {prep:>8}") }
}

/// The row's sentence, for the list that shows one at a time.
fn hint(c: &Candidate) -> String {
    let of = |b: u64, what: &str| if b == 0 { format!("{what}: nothing") } else { format!("{what} {}", gib(b)) };
    format!("{}, {}", of(c.download, "downloads"), if c.prepared { "is prepared already".into() } else { format!("prepares {:.0} GiB in {}", in_gib(c.prepare).ceil(), c.out.display()) })
}

fn choose(a: &SetupArgs, ui: &mut Ui, me: &Me, store: &Store, answers: &mut Answers) -> Step<Vec<Candidate>> {
    if let Some(names) = &answers.recipes {
        // Looked at again: the disk can have less space than before.
        let v = names.iter().map(|n| candidate(me, store.resolve(n)?)).collect::<Result<Vec<_>>>()?;
        match v.iter().find_map(|c| Some(format!("{}: {}", c.shown(), c.closed.as_ref()?))) {
            None => return Ok(v),
            Some(why) => ui.item("  must     ", Tone::Bad, &why),
        }
    }
    if !a.recipe.is_empty() || !ui.can_ask() {
        let names = if a.recipe.is_empty() { vec![DEFAULT_RECIPE.to_string()] } else { a.recipe.clone() };
        let v = names.iter().map(|n| candidate(me, store.resolve(n)?)).collect::<Result<Vec<_>>>()?;
        if let Some((c, why)) = v.iter().find_map(|c| Some((c, c.closed.as_ref()?))) {
            ui.item("  must     ", Tone::Bad, &format!("{}: {why}", c.shown()));
            return Err(End::Must);
        }
        answers.recipes = Some(names);
        return Ok(v);
    }
    ui.heading("2/4  What do you want to run?");
    let own = store.entries.iter().filter(|e| e.file.from != "built-in").map(|e| e.file.name.clone());
    let names: Vec<String> = OFFERED.iter().map(|s| s.to_string()).chain(own.filter(|n| !OFFERED.contains(&n.as_str()))).collect();
    let mut v = Vec::new();
    for n in names.iter().filter(|n| store.bad(n).is_none()) {
        match store.resolve(n).and_then(|r| candidate(me, r)) {
            Ok(c) => v.push(c),
            Err(e) => ui.item("  left out ", Tone::Warn, &format!("{}: {e:#}", store.names.shown(n))),
        }
    }
    let open: Vec<usize> = (0..v.len()).filter(|i| v[*i].closed.is_none()).collect();
    let last: Vec<usize> = last_choice(me).iter().filter_map(|n| v.iter().position(|c| c.name() == n)).filter(|i| open.contains(i)).collect();
    let default = if last.is_empty() { open.first().copied().into_iter().collect() } else { last };
    let narrow = ui.width() < 80;
    let rows: Vec<Row> = v.iter().map(|c| Row { name: c.shown().to_string(), text: row(c, narrow), hint: hint(c), closed: c.closed.clone() }).collect();
    let head = if narrow { format!("{:<15} {:>8}  {:>8}  {}", "Recipe", "Download", "Prepared", "Checkpoint") } else { format!("{:<15} {:<33} {:>10}  {:>8}", "Recipe", "Checkpoint", "Download", "Prepared") };
    ui.list(&head, &rows, &default);
    ui.blank();
    let free = native::free_bytes(&native::hub_cache(me.env)).map(|b| format!("{:.0} GiB of disk are free. ", in_gib(b).floor())).unwrap_or_default();
    let fit = if open.len() == v.len() { "Each of them fits. " } else { "" };
    let several = if ui.moves() { "" } else { "Several recipes: 1 4. " };
    ui.text(&format!("{fit}{free}{several}One server runs at a time."));
    if default.is_empty() {
        ui.item("  must     ", Tone::Bad, "no recipe fits on this machine now: free some disk space");
        return Err(End::Must);
    }
    if default.iter().any(|i| v[*i].name() == DEFAULT_RECIPE) {
        ui.text(&format!("Not sure? Press Enter for {}.", store.names.shown(DEFAULT_RECIPE)));
    }
    let too_much = |p: &[usize]| short_disk(&needs(&p.iter().map(|i| &v[*i]).collect::<Vec<_>>())).map(|why| format!("These do not fit together: {why}. Choose fewer."));
    let picked = ui.choose("Recipes", &rows, &default, &too_much).ok_or(End::Stopped)?;
    answers.recipes = Some(picked.iter().map(|i| v[*i].name().to_string()).collect());
    let mut all: Vec<Option<Candidate>> = v.into_iter().map(Some).collect();
    Ok(picked.into_iter().filter_map(|i| all[i].take()).collect())
}

/// The keys of the recipes of the last run.
fn last_choice(me: &Me) -> Vec<String> {
    let t = std::fs::read_to_string(me.state.join("setup.json")).unwrap_or_default();
    let v: serde_json::Value = serde_json::from_str(&t).unwrap_or_default();
    v["recipes"].as_array().into_iter().flatten().filter_map(|x| x.as_str().map(String::from)).collect()
}

// --- 3. where and how -------------------------------------------------------------------------------------------------

/// A recipe file of the user's own that setup will write.
struct OwnRecipe {
    path: PathBuf,
    text: String,
}

#[derive(Default)]
struct Plan {
    own: Vec<OwnRecipe>,
    /// The index of the recipe to start.
    start: Option<usize>,
    /// It runs already, as this record says.
    running: Option<RunRecord>,
    /// dgxer servers to stop first, by recipe.
    stop: Vec<String>,
    /// The unit file for a start at boot, and the sudo command that it needs.
    unit: Option<PathBuf>,
    linger: Option<Fix>,
    new_key: Option<PathBuf>,
}

fn settle(a: &SetupArgs, ui: &mut Ui, me: &Me, store: &Store, chosen: &mut [Candidate], answers: &mut Answers) -> Step<Plan> {
    let mut p = Plan::default();
    if ui.can_ask() {
        ui.heading("3/4  Where and how");
        weights_place(ui, me, store, chosen, &mut p, answers)?;
    }
    if !a.no_start {
        p.start = Some(0);
        if ui.can_ask() {
            if let Some(s) = answers.start {
                p.start = s;
            } else if chosen.len() == 1 {
                if !ui.yes("Start the server when it is ready?", true).ok_or(End::Stopped)? {
                    p.start = None;
                }
            } else {
                let names: Vec<String> = chosen.iter().map(|c| c.shown().to_string()).collect();
                p.start = ui.one_of("Which one starts now?", &names).ok_or(End::Stopped)?;
            }
            answers.start = Some(p.start);
        }
    }
    servers(a, ui, me, chosen, &mut p)?;
    if let Some(i) = p.start {
        if p.running.is_none() {
            port(ui, me, store, chosen, i, &mut p, answers)?;
        }
        if ui.can_ask() {
            boot(ui, me, &chosen[i], &mut p, answers)?;
        }
        p.new_key = key_file(me.env, &chosen[i].r)?.filter(|k| !k.is_file());
    }
    Ok(p)
}

/// Asks for the folder of the prepared weights. Another one than the recipe's needs a recipe of the user's own.
fn weights_place(ui: &mut Ui, me: &Me, store: &Store, chosen: &mut [Candidate], p: &mut Plan, answers: &mut Answers) -> Step<()> {
    let Some(first) = chosen.iter().find(|c| !c.prepared) else { return Ok(()) };
    let base = first.out.parent().unwrap_or(Path::new("/")).to_path_buf();
    loop {
        let dir = match answers.folder.take() {
            Some(d) => d,
            None => PathBuf::from(plan::expand_path(&ui.ask("Prepared weights go under", &base.display().to_string()).ok_or(End::Stopped)?, me.env)?),
        };
        if dir == base {
            answers.folder = Some(dir);
            return Ok(());
        }
        if !dir.is_absolute() || !dir.ancestors().find(|d| d.exists()).is_some_and(plan::can_write) {
            ui.text("That is not a folder that you can write in. Please give a full path, such as /mnt/big.");
            continue;
        }
        let mut moved = Vec::new();
        for (i, c) in chosen.iter().enumerate().filter(|(_, c)| !c.prepared) {
            let out = dir.join(c.out.file_name().unwrap_or_default());
            let (own, r) = own_recipe(store, c.name(), Some(&out), None)?;
            moved.push((i, own, candidate(me, r)?));
        }
        if let Some(why) = short_disk(&needs(&chosen.iter().enumerate().map(|(i, c)| moved.iter().find(|m| m.0 == i).map(|m| &m.2).unwrap_or(c)).collect::<Vec<_>>())) {
            ui.text(&format!("There is too little space: {why}."));
            continue;
        }
        for (i, own, c) in moved {
            chosen[i] = c;
            p.own.push(own);
        }
        answers.folder = Some(dir);
        return Ok(());
    }
}

/// A recipe of the user's own that extends `base`: `my-qwen4-nvfp4`, or `my-qwen4-nvfp4-2` when that name holds something
/// else. A file that says the same is used again.
fn own_recipe(store: &Store, base: &str, out: Option<&Path>, port: Option<u16>) -> Result<(OwnRecipe, Resolved)> {
    let dir = user_dir().ok_or_else(|| anyhow!("HOME is not set"))?;
    let base = store.names.key(base);
    let shown = store.names.shown(base);
    let root = shown.strip_prefix("my-").unwrap_or(shown);
    for n in 1..100 {
        let name = if n == 1 { format!("my-{root}") } else { format!("my-{root}-{n}") };
        let path = dir.join(format!("{name}.toml"));
        let text = own_text(&name, base, shown, out, port);
        let there = std::fs::read_to_string(&path).ok();
        if name == base || there.as_ref().is_some_and(|t| *t != text) {
            continue;
        }
        let f = RecipeFile::parse(&text, &path.display().to_string(), Some(&name))?;
        let r = store.resolve_file(&f)?;
        return Ok((OwnRecipe { path, text }, r));
    }
    bail!("{} holds too many recipes named my-{root}", dir.display())
}

/// `base` is the parent's key, which a release from before the new names knows too, and `shown` the name that people see.
fn own_text(name: &str, base: &str, shown: &str, out: Option<&Path>, port: Option<u16>) -> String {
    let mut t = format!("# Written by dgxer setup. Everything that is not here comes from the recipe {shown}.\n");
    if shown != base {
        t.push_str(&format!("# {base} is its name before v1.11. It stands here because every release knows it, also after a rollback.\n"));
    }
    t.push_str(&format!("[recipe]\nname = \"{name}\"\nextends = \"{base}\"\n"));
    if let Some(o) = out {
        t.push_str(&format!("\n[prepare]\nout = {}\n", toml::Value::String(o.display().to_string())));
    }
    if let Some(p) = port {
        t.push_str(&format!("\n[serve]\nport = {p}\n"));
    }
    t
}

/// The servers that run now: which of them has to stop.
fn servers(a: &SetupArgs, ui: &mut Ui, me: &Me, chosen: &[Candidate], p: &mut Plan) -> Step<()> {
    let recs: Vec<RunRecord> = RunRecord::all(&me.state.join("run")).into_iter().filter_map(|(_, r)| r.ok()).filter(|r| matches!(native::liveness(r), Liveness::Running | Liveness::Exiting)).collect();
    let packs = chosen.iter().any(|c| !c.prepared);
    if !packs && p.start.is_none() {
        return Ok(());
    }
    let others = native::unrecorded(&native::running_servers(), &recs);
    if !others.is_empty() {
        let l = others.iter().map(|(pid, exe)| format!("pid {pid}, {exe}")).collect::<Vec<_>>().join("; ");
        ui.item("  must     ", Tone::Bad, &format!("a dgxer server runs that dgxer start did not start: {l}. Two do not fit into the memory: stop it first."));
        return Err(End::Must);
    }
    if !packs && p.start.is_some_and(|i| recs.len() == 1 && recs[0].recipe == chosen[i].name() && native::liveness(&recs[0]) == Liveness::Running) {
        p.running = recs.into_iter().next();
        return Ok(());
    }
    p.stop = recs.into_iter().map(|r| r.recipe).collect();
    if a.yes && !p.stop.is_empty() {
        // Somebody may be using it, and nobody can be asked.
        ui.item("  must     ", Tone::Bad, &format!("the server {} runs, and --yes stops no server: run dgxer stop first", shown_list(&p.stop)));
        return Err(End::Must);
    }
    Ok(())
}

fn address(r: &Resolved) -> (String, u16) {
    let port = r.get("serve", "port").and_then(|v| v.as_integer()).and_then(|p| u16::try_from(p).ok()).unwrap_or(8100);
    (r.str("serve", "host").unwrap_or("127.0.0.1").to_string(), port)
}

fn port(ui: &mut Ui, me: &Me, store: &Store, chosen: &mut [Candidate], i: usize, p: &mut Plan, answers: &mut Answers) -> Step<()> {
    let (host, port) = address(&chosen[i].r);
    let ours = RunRecord::all(&me.state.join("run")).into_iter().filter_map(|(_, r)| r.ok()).any(|r| r.port == port && p.stop.contains(&r.recipe));
    if ours || !native::port_in_use(&host, port) {
        return Ok(());
    }
    ui.item("  must     ", Tone::Bad, &format!("another program uses port {port}, so the server cannot listen there. ss -ltnp 'sport = :{port}' shows it."));
    if !ui.can_ask() {
        return Err(End::Must);
    }
    let free = (port.saturating_add(1)..=u16::MAX).find(|q| !native::port_in_use(&host, *q)).unwrap_or(port);
    let new = loop {
        let t = match answers.port.take() {
            Some(q) => q.to_string(),
            None => ui.ask("Another port", &free.to_string()).ok_or(End::Stopped)?,
        };
        match t.parse::<u16>() {
            Ok(q) if q >= 1024 && !native::port_in_use(&host, q) => break q,
            Ok(q) if q >= 1024 => ui.text("That one is in use too."),
            _ => ui.text("Please give a number from 1024 to 65535."),
        }
    };
    answers.port = Some(new);
    let c = &chosen[i];
    // One own recipe holds both changes.
    let old = p.own.iter().position(|o| o.path.file_stem().is_some_and(|s| s == c.name()));
    let (base, out) = match old {
        Some(_) => (c.r.str("recipe", "extends").unwrap_or(DEFAULT_RECIPE).to_string(), Some(c.out.clone())),
        None => (c.name().to_string(), None),
    };
    if let Some(k) = old {
        p.own.remove(k);
    }
    let (own, r) = own_recipe(store, &base, out.as_deref(), Some(new))?;
    p.own.push(own);
    chosen[i] = candidate(me, r)?;
    Ok(())
}

fn user() -> Result<String> {
    native::output_of(&["id", "-un"]).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).ok_or_else(|| anyhow!("id -un does not name this user"))
}

fn unit_path(me: &Me) -> Result<PathBuf> {
    Ok(PathBuf::from(plan::expand_path("${XDG_CONFIG_HOME}/systemd/user", me.env)?).join(service::UNIT))
}

/// The unit's text for a recipe, with the path that an update keeps current.
fn unit_text(me: &Me, recipe: &str) -> Result<String> {
    let bin = update::prefix_of_exe(&me.exe).map(|p| p.join("bin/dgxer")).unwrap_or_else(|| me.exe.clone());
    service::unit(&bin, recipe, &[], &service::folders(me.env))
}

/// The text of an earlier release's unit for the recipe.
fn earlier_unit_text(me: &Me, recipe: &str) -> Result<String> {
    let bin = update::prefix_of_exe(&me.exe).map(|p| p.join("bin/dgxer")).unwrap_or_else(|| me.exe.clone());
    service::earlier_unit(&bin, recipe)
}

fn boot(ui: &mut Ui, me: &Me, c: &Candidate, p: &mut Plan, answers: &mut Answers) -> Step<()> {
    let path = unit_path(me)?;
    let text = unit_text(me, c.name())?;
    match std::fs::read_to_string(&path) {
        Ok(t) if t == text || t == earlier_unit_text(me, c.name())? => {
            ui.text("It is set up to start at every boot already.");
            return Ok(());
        }
        // Another recipe's unit, or one that the user changed: dgxer does not replace it.
        Ok(_) => {
            ui.text(&format!("A service file is there already and stays as it is: {}", path.display()));
            return Ok(());
        }
        Err(_) => {}
    }
    let u = user()?;
    let lingers = Path::new("/var/lib/systemd/linger").join(&u).exists();
    let cmd = Sys::run(&["loginctl", "enable-linger", &u]);
    if !lingers && answers.boot.is_none() {
        ui.text("A start at every boot, before you log in, needs one system change:");
        ui.line(&format!("    {}", cmd.shell()));
    }
    let yes = match answers.boot {
        Some(b) => b,
        None => ui.yes("Start it at every boot?", false).ok_or(End::Stopped)?,
    };
    answers.boot = Some(yes);
    if yes {
        p.unit = Some(path);
        if !lingers {
            p.linger = Some(Fix { commands: vec![cmd], changes: vec![Change::StartAtBoot { user: u }], alone: false });
        }
    }
    Ok(())
}

/// The file of the recipe's API key, or None when it serves without one.
fn key_file(env: Env, r: &Resolved) -> Result<Option<PathBuf>> {
    r.str("serve", "api_key_file").filter(|k| !k.is_empty()).map(|k| Ok(PathBuf::from(plan::expand_path(k, env)?))).transpose()
}

/// Where a client of the server that `r` starts gets its key. A key file counts before a key, as in the server.
fn key_of(env: Env, r: &Resolved) -> Result<clients::Key> {
    Ok(match key_file(env, r)? {
        Some(k) => clients::Key::File(k.display().to_string()),
        None if holds_key(r) => clients::Key::Recipe,
        None => clients::Key::None,
    })
}

/// Whether the recipe holds the API key itself.
pub fn holds_key(r: &Resolved) -> bool {
    r.str("serve", "api_key").is_some_and(|k| !k.is_empty())
}

/// Whether to tell the user about allowed_hosts: other machines can reach a server of `r`, it asks for no key, and that
/// setting names no host yet. Such a server answers only to host names that it knows (SETTINGS.md, "Host names").
pub fn host_names_hint(r: &Resolved) -> bool {
    let set = |k| r.str("serve", k).is_some_and(|v| !v.is_empty());
    !set("allowed_hosts") && !set("api_key") && !set("api_key_file") && report::listens(r.str("serve", "host").unwrap_or("127.0.0.1")) != "this machine only"
}

/// What a client needs to know about the server that a recipe starts.
pub fn server_of(r: &Resolved, env: &dyn Fn(&str) -> Option<String>) -> Result<clients::Server> {
    let (host, port) = address(r);
    let model = r.str("serve", "model").unwrap_or("dgxer").to_string();
    let context = r.get("serve", "max_model_len").and_then(|v| v.as_integer()).and_then(|v| usize::try_from(v).ok()).unwrap_or(clients::DEFAULT_CONTEXT);
    Ok(clients::Server { host, port, model, context: Some(context), key: key_of(env, r)? })
}

// --- 4. the summary ---------------------------------------------------------------------------------------------------

/// The memory that programs can get now, in GiB.
fn memory_available() -> Option<f64> {
    native::mem_available_gib(&std::fs::read_to_string("/proc/meminfo").unwrap_or_default())
}

/// What the summary says when the pack step would find too little memory now: a download of many GiB comes first. `held`:
/// setup stops the running servers before, and this is what they hold, where the driver says it.
fn memory_note(need: f64, free: f64, held: Option<Option<f64>>, programs: &[String]) -> Option<String> {
    let (free, when) = match held {
        None => (free, "now"),
        Some(h) => (free + h?, "after the stop about"),
    };
    if free >= need {
        return None;
    }
    let l = if programs.is_empty() { String::new() } else { format!(" The largest programs: {}.", programs.join(", ")) };
    Some(format!("Preparing needs {need:.0} GiB of free memory; {when} {:.0} GiB are free.{l}", free.floor()))
}

fn summary(ui: &mut Ui, me: &Me, chosen: &[Candidate], p: &Plan) {
    ui.heading("4/4  This will happen");
    let mut say = |k: &str, v: String| ui.item(&format!("  {k:<10} "), Tone::Plain, &v);
    let mut nothing = true;
    let mut seen: Vec<&Path> = Vec::new();
    for (ck, bytes) in chosen.iter().flat_map(Candidate::downloads) {
        if seen.contains(&ck.dir.as_path()) {
            continue;
        }
        seen.push(&ck.dir);
        nothing = false;
        let license = LICENSES.iter().find(|(r, _)| *r == ck.repo).map(|(_, l)| *l).unwrap_or("see its page");
        say("download", format!("{}, {} files, {} to {}", ck.repo, ck.missing().len(), gib(bytes), ck.dir.display()));
        say("", format!("Its license: {license}, {}/{}", fetch::HUB, ck.repo));
        if let Some((repo, file)) = POLICIES.iter().find(|(r, _)| *r == ck.repo) {
            say("", format!("Its usage policy: {}/{repo}/{file}", fetch::HUB));
        }
    }
    let mut seen: Vec<&Path> = Vec::new();
    for c in chosen.iter().filter(|c| !c.prepared) {
        if !seen.contains(&c.out.as_path()) {
            seen.push(&c.out);
            nothing = false;
            say("prepare", format!("{}: up to {:.0} GiB in {}", c.shown(), in_gib(c.prepare).ceil(), c.out.display()));
        }
    }
    if let Some(need) = chosen.iter().filter(|c| !c.prepared).map(Candidate::pack_gib).reduce(f64::max) {
        let programs: Vec<String> = syscheck::largest_programs(10).into_iter().filter(|p| !p.starts_with("dgx-serve")).take(3).collect();
        let held = (!p.stop.is_empty()).then(syscheck::servers_gib);
        if let Some(t) = memory_available().and_then(|free| memory_note(need, free, held, &programs)) {
            say("memory", t);
        }
    }
    for o in &p.own {
        nothing = false;
        say("recipe", format!("write {}", o.path.display()));
    }
    if let Some(k) = &p.new_key {
        say("API key", format!("make a new one in {}", k.display()));
    }
    if !p.stop.is_empty() {
        nothing = false;
        say("stop", format!("the running server {}", shown_list(&p.stop)));
    }
    if let Some(i) = p.start {
        let (host, port) = address(&chosen[i].r);
        let who = if ["127.0.0.1", "localhost", "::1"].contains(&host.as_str()) { "for this machine only" } else { "for other machines too" };
        if let Some(r) = &p.running {
            say("start", format!("nothing: {} runs already on port {}", chosen[i].shown(), r.port));
        } else {
            nothing = false;
            say("start", format!("{} on port {port}, {who}, then one test request", chosen[i].shown()));
        }
    }
    if chosen.iter().any(|c| host_names_hint(&c.r)) {
        say("names", "no key: unknown host names get 403; add allowed_hosts = \"NAME,...\"".into());
    }
    if let Some(u) = &p.unit {
        nothing = false;
        say("boot", format!("write {} and switch it on", u.display()));
    }
    match &p.linger {
        Some(f) => say("system", format!("one change: {}", f.commands[0].shell())),
        None => say("system", "no change, no sudo".into()),
    }
    if nothing {
        say("", "Everything is here already.".into());
    }
    say("log", me.state.join("setup.log").display().to_string());
}

// --- then the work ----------------------------------------------------------------------------------------------------

fn carry_out(ui: &mut Ui, me: &Me, record: &Record, chosen: &[Candidate], p: &Plan, terminal: bool) -> Step<()> {
    let names: Vec<&str> = chosen.iter().map(|c| c.name()).collect();
    std::fs::write(me.state.join("setup.json"), serde_json::json!({ "recipes": names }).to_string() + "\n").context("writing setup.json")?;
    for o in &p.own {
        if let Some(d) = o.path.parent() {
            std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
        }
        std::fs::write(&o.path, &o.text).with_context(|| format!("writing {}", o.path.display()))?;
    }
    for c in chosen {
        for (ck, _) in c.downloads() {
            download(ui, me, ck)?;
        }
    }
    if !p.stop.is_empty() {
        let (ok, tail) = child(ui, me, &["stop", "--all"], &mut |_, _| {}, &mut |ui, t| ui.progress(&format!("  stop       {}", term::duration(t))))?;
        if !ok {
            return Err(End::Failed(anyhow!("the running server did not stop:\n{}", tail.join("\n"))));
        }
        ui.progress_done(&format!("  stop       {} stopped", shown_list(&p.stop)));
    }
    let mut done: Vec<&Path> = Vec::new();
    for c in chosen.iter().filter(|c| !c.prepared) {
        if !done.contains(&c.out.as_path()) {
            done.push(&c.out);
            prepare(ui, me, c)?;
        }
    }
    if let Some(k) = &p.new_key {
        make_key(k)?;
        ui.line(&format!("  API key    made: {}", k.display()));
    }
    let Some(i) = p.start else { return Ok(()) };
    let c = &chosen[i];
    if p.running.is_none() {
        start(ui, me, c, p)?;
    }
    if let Some(f) = &p.linger
        && !fix(ui, record, "start at boot", f, terminal)
    {
        ui.text("The server runs. It will start when you log in, not at boot.");
    }
    test_request(ui, me, c)
}

fn download(ui: &mut Ui, me: &Me, ck: &Checkpoint) -> Step<()> {
    if ck.missing().is_empty() {
        return Ok(());
    }
    let src = Source::from_env(me.env);
    ui.log(&format!("download: {} @ {} from {}", ck.repo, ck.revision, src.base));
    let _busy = Busy::new();
    let t0 = Instant::now();
    let mut notes: Vec<String> = Vec::new();
    // Two closures cannot both hold the screen, so the notes wait for the next tick.
    let notes_cell = std::cell::RefCell::new(&mut notes);
    let r = fetch::fetch(
        ck,
        &src,
        &mut |p| {
            for n in notes_cell.borrow_mut().drain(..) {
                ui.log(&n);
                if n.starts_with("The Hub asks for an account") {
                    ui.text(&n);
                }
            }
            ui.download(p);
            !term::stopped()
        },
        &mut |n| notes_cell.borrow_mut().push(n.to_string()),
    );
    // The last notes say why a download failed.
    for n in notes_cell.into_inner().drain(..) {
        ui.log(&n);
    }
    if !r? {
        ui.text(&format!("{} of {} are here and stay.", gib(ck.total() - ck.left()), gib(ck.total())));
        return Err(End::Stopped);
    }
    ui.progress_done(&format!("  download   {}: done in {}", ck.repo, term::duration(t0.elapsed())));
    Ok(())
}

/// Waits until enough memory is free for the pack step.
fn memory_for_pack(ui: &mut Ui, need: f64) -> Step<()> {
    loop {
        let free = memory_available().unwrap_or(0.0);
        if free >= need {
            return Ok(());
        }
        let l = syscheck::largest_programs(3);
        ui.item("  must     ", Tone::Bad, &format!("{free:.0} GiB of memory are free, and preparing the weights needs {need:.0} GiB."));
        if !l.is_empty() {
            ui.item("           ", Tone::Plain, &format!("The largest programs: {}.", l.join(", ")));
        }
        if !ui.can_ask() {
            return Err(End::Must);
        }
        match ui.ask("Close some of them, then press Enter (q stops)", "") {
            Some(t) if t != "q" => {}
            _ => return Err(End::Must),
        }
    }
}

/// What each step of tools/prepare-weights.sh does, in words.
fn step_words(step: &str) -> &'static str {
    match step {
        "hub-verify" => "checking the download",
        "decode" => "decoding the weights",
        "ple" => "writing the n-gram table",
        "tokenizer" => "converting the tokenizer",
        "pack" => "packing for the GPU",
        "drafter-verify" => "checking the drafter",
        "drafter-pack" => "packing the drafter",
        _ => "working",
    }
}

/// How long a step takes, as measured on a DGX Spark with each of the offered recipes.
fn usually(words: &str) -> &'static str {
    match words {
        "checking the download" | "packing for the GPU" => " (usually under 2 min)",
        "decoding the weights" => " (usually about 3 min)",
        "writing the n-gram table" => " (usually under 1 min)",
        _ => "",
    }
}

/// A line of the script's log about a step: `== step pack: start 2026-...` gives ("pack", "start 2026-...").
fn step_line(l: &str) -> Option<(&str, &str)> {
    l.strip_prefix("== step ")?.split_once(": ")
}

fn prepare(ui: &mut Ui, me: &Me, c: &Candidate) -> Step<()> {
    memory_for_pack(ui, c.pack_gib())?;
    if run_prepare(ui, me, c)?.is_ok() {
        return Ok(());
    }
    // One repair: a file of the download with wrong content is fetched again, once.
    let steps = std::fs::read_to_string(c.out.join("prepare/steps.tsv")).unwrap_or_default();
    let failed = |step: &str| steps.lines().last().is_some_and(|l| l.starts_with(&format!("{step}\tfailed")));
    let wrong = if failed("hub-verify") { Some(&c.ck) } else { c.drafter.as_ref().filter(|_| failed("drafter-verify")) };
    if let Some(ck) = wrong {
        ui.line("  prepare    the download does not match; looking for the wrong files");
        let bad = wrong_files(ui, ck)?;
        if !bad.is_empty() {
            for f in &bad {
                ui.log(&format!("wrong content: {}", f.path));
                ck.drop_file(f)?;
            }
            ui.line(&format!("  prepare    {} file(s) are wrong; fetching them again", bad.len()));
            download(ui, me, ck)?;
            if run_prepare(ui, me, c)?.is_ok() {
                return Ok(());
            }
        }
    }
    Err(End::Failed(anyhow!("preparing {} failed. The last lines are above, and everything is in {}. Run dgxer setup again to go on from the last finished step", c.shown(), me.state.join("setup.log").display())))
}

/// Runs `dgxer prepare`. The inner error: it failed, and its last lines are on the screen.
fn run_prepare(ui: &mut Ui, me: &Me, c: &Candidate) -> Step<std::result::Result<(), ()>> {
    let now = std::cell::RefCell::new(None::<(&'static str, Instant)>);
    let (ok, tail) = child(
        ui,
        me,
        &["prepare", "--recipe", c.name()],
        &mut |ui, l| {
            let Some((step, what)) = step_line(l) else { return };
            if what.starts_with("start") {
                *now.borrow_mut() = Some((step_words(step), Instant::now()));
            } else if what.starts_with("hashing") {
                *now.borrow_mut() = Some(("checking the weights that are there", Instant::now()));
            } else if let Some((w, t)) = now.borrow_mut().take()
                && what.starts_with("done")
            {
                ui.progress_done(&format!("  prepare    {w}: done in {}", term::duration(t.elapsed())));
            }
        },
        &mut |ui, _| {
            match *now.borrow() {
                Some((w, t)) => ui.progress(&format!("  prepare    {w} ... {}{}", term::duration(t.elapsed()), usually(w))),
                None => ui.progress("  prepare    beginning ..."),
            }
        },
    )?;
    if !ok {
        ui.progress_done("  prepare    failed. The last lines:");
        for l in tail.iter().rev().take(12).rev() {
            ui.line(&format!("    {}", term::plain(l, 400)));
        }
    }
    Ok(if ok { Ok(()) } else { Err(()) })
}

/// The files of the checkpoint whose SHA-256 is not the pinned one, found with sha256sum.
fn wrong_files<'a>(ui: &mut Ui, ck: &'a Checkpoint) -> Step<Vec<&'a fetch::HubFile>> {
    let _busy = Busy::new();
    let mut bad = Vec::new();
    for f in &ck.files {
        if term::stopped() {
            return Err(End::Stopped);
        }
        ui.progress(&format!("  prepare    reading {}", f.path));
        let p = ck.dir.join("snapshots").join(&ck.revision).join(&f.path);
        let got = Command::new("sha256sum").arg(&p).output().context("running sha256sum")?;
        if !String::from_utf8_lossy(&got.stdout).trim_start_matches('\\').starts_with(&f.sha256) {
            bad.push(f);
        }
    }
    Ok(bad)
}

/// Makes a new API key: 32 random bytes as text, in a file for this user alone. A file that is there is never replaced.
fn make_key(path: &Path) -> Result<()> {
    if let Some(d) = path.parent()
        && !d.is_dir()
    {
        std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
        std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o700))?;
    }
    let mut b = [0u8; 32];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut b).context("reading /dev/urandom")?;
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    let mut f = std::fs::OpenOptions::new().create_new(true).write(true).mode(0o600).open(path).with_context(|| format!("creating {}", path.display()))?;
    f.write_all(format!("{hex}\n").as_bytes())?;
    Ok(())
}

fn start(ui: &mut Ui, me: &Me, c: &Candidate, p: &Plan) -> Step<()> {
    let _busy = Busy::new();
    let t0 = Instant::now();
    if let Some(path) = &p.unit {
        std::fs::create_dir_all(path.parent().expect("a file in a folder")).with_context(|| format!("creating the folder of {}", path.display()))?;
        std::fs::write(path, unit_text(me, c.name())?).with_context(|| format!("writing {}", path.display()))?;
        user_systemd(ui, &["daemon-reload"])?;
        if !me.new_group {
            user_systemd(ui, &["enable", "--now", service::UNIT])?;
            return wait_for_unit(ui, c, t0);
        }
        // The user's service manager started before the user joined the docker group, so it cannot start containers yet.
        user_systemd(ui, &["enable", service::UNIT])?;
        ui.text("From your next login on, the service starts the server. This time setup starts it.");
    }
    let (ok, tail) = child(ui, me, &["start", "--recipe", c.name(), "--detach"], &mut |_, _| {}, &mut |ui, t| ui.progress(&format!("  start      loading the weights ... {}", term::duration(t))))?;
    if !ok {
        for l in tail.iter().rev().take(20).rev() {
            ui.line(&format!("    {}", term::plain(l, 400)));
        }
        return Err(End::Failed(anyhow!("the server did not start. The weights are ready: when the cause is gone, run dgxer start --recipe {} --detach", c.shown())));
    }
    ui.progress_done(&format!("  start      {} is ready after {}", c.shown(), term::duration(t0.elapsed())));
    Ok(())
}

fn user_systemd(ui: &mut Ui, args: &[&str]) -> Result<()> {
    ui.log(&format!("systemctl --user {}", args.join(" ")));
    let o = Command::new("systemctl").arg("--user").args(args).output().context("running systemctl")?;
    if !o.status.success() {
        bail!("systemctl --user {} failed: {}", args.join(" "), String::from_utf8_lossy(&o.stderr).trim());
    }
    Ok(())
}

fn wait_for_unit(ui: &mut Ui, c: &Candidate, t0: Instant) -> Step<()> {
    let (host, port) = address(&c.r);
    loop {
        if term::stopped() {
            ui.text("The service goes on starting the server; dgxer status shows it.");
            return Err(End::Stopped);
        }
        if native::health(&host, port, Duration::from_secs(1)) == Some(200) {
            ui.progress_done(&format!("  start      {} is ready after {}, started by its service", c.shown(), term::duration(t0.elapsed())));
            return Ok(());
        }
        let failed = Command::new("systemctl").args(["--user", "is-failed", "--quiet", service::UNIT]).status().is_ok_and(|s| s.success());
        if failed || t0.elapsed() > Duration::from_secs(1800) {
            return Err(End::Failed(anyhow!("the service did not start the server. Its messages: journalctl --user -u dgxer -n 30")));
        }
        ui.progress(&format!("  start      loading the weights ... {}", term::duration(t0.elapsed())));
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// Runs this dgxer with `args`, with its whole output in the log file. Returns whether it succeeded, and its last lines.
fn child(ui: &mut Ui, me: &Me, args: &[&str], on_line: &mut dyn FnMut(&mut Ui, &str), on_tick: &mut dyn FnMut(&mut Ui, Duration)) -> Step<(bool, Vec<String>)> {
    let _busy = Busy::new();
    ui.log(&format!("+ dgxer {}", args.join(" ")));
    let (r, w) = std::io::pipe().context("making a pipe")?;
    let mut cmd = Command::new(&me.exe);
    cmd.args(args).stdin(Stdio::null()).stdout(w.try_clone().context("making a pipe")?).stderr(w);
    let mut ch = cmd.spawn().with_context(|| format!("running {}", me.exe.display()))?;
    // The command holds the pipe's writing end: the reader ends only when that is closed.
    drop(cmd);
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for l in std::io::BufReader::new(r).split(b'\n').map_while(|l| l.ok()) {
            if tx.send(String::from_utf8_lossy(&l).into_owned()).is_err() {
                return;
            }
        }
    });
    let t0 = Instant::now();
    let mut tail: std::collections::VecDeque<String> = Default::default();
    // The step's line stands on the screen at once.
    on_tick(ui, Duration::ZERO);
    loop {
        match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(l) => {
                ui.log(&format!("  {l}"));
                on_line(ui, &l);
                tail.push_back(l);
                if tail.len() > 40 {
                    tail.pop_front();
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                // A server that was started can keep the pipe open; the command's own end is what counts.
                if ch.try_wait().context("waiting for dgxer")?.is_some() {
                    break;
                }
            }
            Err(_) => break,
        }
        if term::stopped() {
            if args[0] == "prepare" && me.container {
                // The program in the container is its first process and can ignore Ctrl-C.
                let _ = Command::new("docker").args(["stop", "-t", "5", "dgxer-prep"]).stdout(Stdio::null()).stderr(Stdio::null()).status();
            }
            let _ = Command::new("kill").arg(ch.id().to_string()).stderr(Stdio::null()).status();
            let _ = ch.wait();
            return Err(End::Stopped);
        }
        on_tick(ui, t0.elapsed());
    }
    let st = ch.wait().context("waiting for dgxer")?;
    Ok((st.success(), tail.into()))
}

/// The text of a chat answer: the HTTP status, then the reply.
fn read_answer(resp: &str) -> Result<String> {
    let (head, body) = resp.split_once("\r\n\r\n").ok_or_else(|| anyhow!("the server closed the connection without an answer"))?;
    let status = head.split_whitespace().nth(1).unwrap_or("");
    if status != "200" {
        bail!("the server answered with status {status}: {}", term::plain(body, 300));
    }
    let v: serde_json::Value = serde_json::from_str(body).context("the server's answer is not JSON")?;
    let c = &v["choices"][0];
    if c.is_null() {
        bail!("the server's answer holds no reply");
    }
    let text = c["message"]["content"].as_str().unwrap_or("").trim();
    if text.is_empty() {
        bail!("the server's reply holds no text (finish_reason: {})", term::plain(c["finish_reason"].as_str().unwrap_or("none"), 40));
    }
    Ok(text.to_string())
}

/// The record of the server that runs `recipe` now. Its address counts, not the recipe's: a start can have named another.
fn running(state: &Path, recipe: &str) -> Result<RunRecord> {
    let rec = RunRecord::read(&RunRecord::path(&state.join("run"), recipe))?;
    if native::liveness(&rec) != Liveness::Running {
        bail!("the server of recipe {} no longer runs", names().shown(recipe));
    }
    Ok(rec)
}

/// One chat request, with the key, to the running server of `c`.
fn ask(env: Env, state: &Path, c: &Candidate) -> Result<String> {
    let key = match key_of(env, &c.r)? {
        clients::Key::File(k) => Some(std::fs::read_to_string(&k).with_context(|| format!("reading {k}"))?),
        clients::Key::Recipe => c.r.str("serve", "api_key").map(String::from),
        clients::Key::None => None,
    };
    let key = key.map(|k| format!("Authorization: Bearer {}\r\n", k.trim())).unwrap_or_default();
    let body = serde_json::json!({
        "model": "dgxer", "max_tokens": 2048, "reasoning_effort": "low",
        "messages": [{ "role": "user", "content": "Say hello in one short sentence." }],
    })
    .to_string();
    let rec = running(state, c.name())?;
    let mut s = std::net::TcpStream::connect((native::probe_host(&rec.host), rec.port)).context("connecting to the server")?;
    s.set_read_timeout(Some(Duration::from_secs(180)))?;
    s.write_all(format!("POST /v1/chat/completions HTTP/1.0\r\nHost: localhost\r\n{key}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes())?;
    let mut b = Vec::new();
    s.take(4 << 20).read_to_end(&mut b).context("reading the answer")?;
    read_answer(&String::from_utf8_lossy(&b))
}

fn test_request(ui: &mut Ui, me: &Me, c: &Candidate) -> Step<()> {
    let _busy = Busy::new();
    ui.progress("  test       one request ...");
    let reply = ask(me.env, &me.state, c).map_err(|e| e.context("the server runs, but the test request failed"))?;
    ui.progress_done("  test       the server answered:");
    // The model's own text: shown, not kept.
    ui.unlogged(&format!("             \"{}\"", term::plain(&reply, 60)));
    Ok(())
}

/// What setup says when the shell does not find `dgxer`, and the line for ~/.profile. Only an installed dgxer has a folder that belongs on the
/// `PATH`; one that was built from source and never installed has none, and then there is no such line.
fn not_found_note(exe: &Path) -> (String, Option<String>) {
    let bin = update::prefix_of_exe(exe).map(|p| p.join("bin")).filter(|b| b.join("dgxer").exists());
    match bin {
        Some(b) => ("Your shell does not find dgxer yet. Add this line to ~/.profile and log in again:".into(), Some(format!("export PATH=\"{}:$PATH\"", b.display()))),
        None => (format!("Your shell does not find dgxer by its name. This one is {}; call it by that path.", exe.display()), None),
    }
}

fn finish(ui: &mut Ui, me: &Me, chosen: &[Candidate], p: &Plan, took: Duration) -> Result<()> {
    ui.blank();
    let path = (me.env)("PATH").unwrap_or_default();
    if let Some(i) = p.start {
        let c = &chosen[i];
        let mut s = server_of(&c.r, me.env)?;
        let r = running(&me.state, c.name())?;
        (s.host, s.port) = (r.host.clone(), r.port);
        s.context = native::started_context(&r);
        ui.line(&format!("  Running: {} at {}, model {}. Setup took {}.", c.shown(), s.url(), s.model, term::duration(took)));
        let (here, other): (Vec<_>, Vec<_>) = clients::TOOLS.iter().partition(|(t, _)| clients::on_path(t, &path));
        for (t, name) in &here {
            ui.blank();
            ui.line(&format!("  {name} (found on this machine):"));
            for l in s.block(t).unwrap_or_default().lines() {
                ui.line(&format!("    {l}").trim_end().to_string());
            }
        }
        if !other.is_empty() {
            ui.blank();
            ui.text(&format!("{}: {}", other.iter().map(|o| o.1).collect::<Vec<_>>().join(", "), other.iter().map(|o| format!("dgxer connect {}", o.0)).collect::<Vec<_>>().join(", ")));
        }
        ui.blank();
        ui.line("  A first request of your own:");
        ui.line(&format!("    {}", s.first_request()));
        let port = s.port;
        if ["127.0.0.1", "localhost", "::1"].contains(&s.host.as_str()) {
            ui.blank();
            ui.line("  From another computer: open this there, and use the same address on it.");
            ui.line(&format!("    ssh -L {port}:127.0.0.1:{port} USER@THIS-MACHINE"));
        }
    } else {
        ui.line(&format!("  Ready. Setup took {}. To start:", term::duration(took)));
        for c in chosen {
            ui.line(&format!("    dgxer start --recipe {} --detach", c.shown()));
        }
    }
    ui.blank();
    ui.line("  dgxer status    dgxer stop    dgxer setup    dgxer update");
    ui.line(&format!("  The log of this run: {}", me.state.join("setup.log").display()));
    if !clients::on_path("dgxer", &path) {
        ui.blank();
        let (text, line) = not_found_note(&me.exe);
        ui.text(&text);
        if let Some(l) = line {
            ui.line(&format!("    {l}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn some(name: &str, download: u64, prepare: u64, ck: &str, out: &str) -> Candidate {
        let r = Store::load(None).unwrap().resolve(name).unwrap();
        let ck = Checkpoint { repo: r.str("model", "repo").unwrap().into(), revision: "0".into(), dir: ck.into(), files: vec![] };
        Candidate { r, ck, drafter: None, download, out: out.into(), prepared: prepare == 0, prepare, closed: None }
    }

    #[test]
    fn every_row_of_the_list_fits_80_columns() {
        for n in OFFERED {
            let l = term::numbered(10, true, &row(&some(n, 124 << 30, 206 << 30, "/", "/"), false));
            assert!(l.chars().count() <= 80, "{l}");
            // At 60 columns both sizes stand before the cut.
            let l = term::numbered(10, true, &row(&some(n, 124 << 30, 206 << 30, "/", "/"), true));
            assert!(l.find("206 GiB").is_some_and(|i| i + 7 <= 50), "{l}");
        }
        assert!(row(&some("qwen4-1m", 0, 0, "/", "/"), false).contains(", 1M context"));
        assert!(row(&some("qwen4", 0, 0, "/", "/"), false).trim_end().ends_with("here     ready"));
        for l in unattended_text() {
            assert!(l.len() <= 80);
        }
    }

    #[test]
    fn disk_is_added_up_once_for_a_shared_folder() {
        let (a, b) = (some("qwen4", 40, 26, "/ck", "/w"), some("qwen4-1m", 40, 26, "/ck", "/w"));
        let n = needs(&[&a, &b]);
        assert_eq!(n.len(), 1);
        assert_eq!(n[0].bytes, 66);
        let c = some("qwen38", 95, 206, "/ck2", "/w2");
        assert_eq!(needs(&[&a, &c])[0].bytes, 66 + 301);
        // A prepared recipe writes nothing, so it runs on a full disk too.
        assert_eq!(short_disk(&needs(&[&some("qwen4", 0, 0, "/ck", "/w")])), None);
        let huge = needs(&[&some("qwen38", 0, u64::MAX, "/ck", "/w")]);
        assert!(short_disk(&huge).unwrap().starts_with("needs "));
    }

    /// The drafter's download counts on the disk and is listed, also when the model itself is here already.
    #[test]
    fn a_drafter_is_downloaded_and_counted_too() {
        let mut c = some("muse-nvfp4", 100, 50, "/ck", "/w");
        let file = |path: &str, bytes| fetch::HubFile { path: path.into(), bytes, sha256: "0".repeat(64) };
        c.drafter = Some(Checkpoint { repo: "meta-models/x-assistant".into(), revision: "0".into(), dir: "/draft".into(), files: vec![file("a", 7), file("b", 3)] });
        let list = |c: &Candidate| c.downloads().iter().map(|(ck, b)| (ck.dir.display().to_string(), *b)).collect::<Vec<_>>();
        assert_eq!(list(&c), [("/ck".to_string(), 90), ("/draft".to_string(), 10)]);
        assert_eq!(needs(&[&c])[0].bytes, 150);
        c.download = 10;
        assert_eq!(list(&c), [("/draft".to_string(), 10)]);
        assert_eq!((c.pack_gib(), some("qwen4", 0, 0, "/ck", "/w").pack_gib()), (MUSE_PACK_GIB, PACK_GIB));
    }

    #[test]
    fn a_choice_leaves_some_space_on_the_disk() {
        let g = |n: u64| n << 30;
        assert_eq!(too_little(g(70), g(90)), None);
        assert_eq!(too_little(g(70), g(90) - 1).unwrap(), "needs 70 GiB and 20 GiB to spare, 89 GiB free");
        assert_eq!(too_little(g(70), g(61)).unwrap(), "needs 70 GiB and 20 GiB to spare, 61 GiB free");
        // The folder is named, so that the user knows which disk is meant.
        let why = short_disk(&needs(&[&some("qwen4", 0, 1 << 60, "/ck", "/w")])).unwrap();
        assert!(why.ends_with(" GiB free on the disk of /w"), "{why}");
    }

    #[test]
    fn too_little_memory_is_said_before_the_download() {
        let p = ["python3 (pid 7, 30 GiB)".to_string()];
        assert_eq!(memory_note(PACK_GIB, 90.0, None, &p), None);
        assert_eq!(memory_note(PACK_GIB, 89.9, None, &p).unwrap(), "Preparing needs 90 GiB of free memory; now 89 GiB are free. The largest programs: python3 (pid 7, 30 GiB).");
        assert_eq!(memory_note(PACK_GIB, 61.0, None, &[]).unwrap(), "Preparing needs 90 GiB of free memory; now 61 GiB are free.");
        // A server that setup stops gives its memory back first.
        assert_eq!(memory_note(PACK_GIB, 70.0, Some(Some(40.0)), &p), None);
        assert!(memory_note(PACK_GIB, 30.0, Some(Some(40.0)), &[]).unwrap().contains("after the stop about 70 GiB are free"));
        // Nobody says how much that is: no warning that may be wrong. The look before the pack step stays.
        assert_eq!(memory_note(PACK_GIB, 30.0, Some(None), &p), None);
    }

    /// The README and the help name the space and the memory that setup asks for.
    #[test]
    fn the_readme_and_the_help_name_what_must_be_free() {
        for f in ["../../README.md", "src/main.rs"] {
            let t = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(f)).unwrap();
            let t = t.lines().map(|l| l.trim().trim_start_matches("///").trim()).collect::<Vec<_>>().join(" ");
            for want in [format!("{SPARE_GIB} GiB to spare on each disk"), format!("{PACK_GIB:.0} GiB of free memory"), format!("({MUSE_PACK_GIB:.0} GiB for Muse)")] {
                assert!(t.contains(&want), "{f}: {want}");
            }
        }
    }

    #[test]
    fn a_recipe_of_the_users_own_resolves_and_keeps_an_odd_path() {
        let st = Store::load(None).unwrap();
        let t = own_text("my-qwen4-nvfp4", "qwen4", "qwen4-nvfp4", Some(Path::new("/mnt/a \"b\"/w")), Some(8101));
        // Every release can read the file: it says the old name, and explains it.
        assert!(t.contains("\nextends = \"qwen4\"\n") && t.contains("comes from the recipe qwen4-nvfp4.\n# qwen4 is its name before v1.11."), "{t}");
        assert!(!own_text("my-qwen4-bf16", "qwen4-bf16", "qwen4-bf16", None, None).contains("before v1.11"));
        let r = st.resolve_file(&RecipeFile::parse(&t, "/x/my-qwen4-nvfp4.toml", Some("my-qwen4-nvfp4")).unwrap()).unwrap();
        r.check_cross().unwrap();
        assert_eq!(r.str("prepare", "out"), Some("/mnt/a \"b\"/w"));
        assert_eq!(address(&r), ("127.0.0.1".to_string(), 8101));
        assert_eq!(r.str("model", "family"), Some("qwen4"));
    }

    #[test]
    fn the_lines_of_the_preparation_name_their_step() {
        for step in ["hub-verify", "decode", "ple", "pack"] {
            assert!(!usually(step_words(step)).is_empty(), "{step}");
        }
        assert_eq!(step_line("== step pack: start 2026-12-24T07:00:00-06:00"), Some(("pack", "start 2026-12-24T07:00:00-06:00")));
        assert_eq!(step_line("== step hub-verify: done in 41 s 2026-12-24T07:00:00-06:00").unwrap().1.get(..4), Some("done"));
        assert_eq!(step_line("   docker run"), None);
        // Every step that the script knows has words of its own.
        let sh = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools/prepare-weights.sh")).unwrap();
        for l in sh.lines().filter_map(|l| l.split_once("STEPS=(")) {
            for s in l.1.split(')').next().unwrap().split_whitespace() {
                assert_ne!(step_words(s), "working", "{s}");
            }
        }
    }

    #[test]
    fn an_answer_is_read_and_an_error_is_said() {
        let ok = "HTTP/1.0 200 OK\r\ncontent-type: application/json\r\n\r\n{\"choices\":[{\"message\":{\"content\":\" Hello! \"}}]}";
        assert_eq!(read_answer(ok).unwrap(), "Hello!");
        assert!(read_answer("HTTP/1.0 401 Unauthorized\r\n\r\n{\"error\":\"no key\"}").unwrap_err().to_string().contains("401"));
        assert!(read_answer("").is_err());
        assert!(read_answer("HTTP/1.0 200 OK\r\n\r\n{}").is_err());
        // A reply without text is no answer, whatever the status says.
        for (content, finish, want) in [("\"\"", "\"length\"", "length"), ("\" \\n\"", "\"stop\"", "stop"), ("null", "null", "none")] {
            let r = format!("HTTP/1.0 200 OK\r\n\r\n{{\"choices\":[{{\"message\":{{\"content\":{content}}},\"finish_reason\":{finish}}}]}}");
            assert_eq!(read_answer(&r).unwrap_err().to_string(), format!("the server's reply holds no text (finish_reason: {want})"));
        }
    }

    /// The request goes to the address in the run record, with the key of the recipe's file or of the recipe itself.
    #[test]
    fn the_test_request_goes_to_the_server_that_runs() {
        use std::net::TcpListener;
        let d = std::env::temp_dir().join(format!("dgxer-setup-ask-{}", std::process::id()));
        std::fs::create_dir_all(d.join("run")).unwrap();
        std::fs::write(d.join("key"), "from-the-file\n").unwrap();
        let (other, server) = (TcpListener::bind("127.0.0.1:0").unwrap(), TcpListener::bind("127.0.0.1:0").unwrap());
        other.set_nonblocking(true).unwrap();
        let port = |l: &TcpListener| l.local_addr().unwrap().port();
        let key_file = format!("api_key_file=\"{}\"", d.join("key").display());
        for (set, key) in [(key_file.as_str(), Some("from-the-file")), ("api_key=\"from-the-recipe\"", Some("from-the-recipe")), ("lanes=4", None)] {
            let mut c = some("qwen4", 0, 0, "/ck", "/w");
            for s in ["api_key_file=unset", &format!("port={}", port(&other)), set] {
                c.r.set(s).unwrap();
            }
            let exe = std::env::current_exe().unwrap().canonicalize().unwrap().display().to_string();
            let rec = serde_json::json!({"recipe": c.name(), "pid": std::process::id(), "exe": exe, "host": "127.0.0.1", "port": port(&server), "log": null, "config": "", "started": 0});
            std::fs::write(RunRecord::path(&d.join("run"), c.name()), rec.to_string()).unwrap();
            let got = std::thread::scope(|t| {
                let h = t.spawn(|| {
                    let (mut s, _) = server.accept().unwrap();
                    let (mut got, mut b) = (Vec::new(), [0; 4096]);
                    while !String::from_utf8_lossy(&got).contains("short sentence") {
                        let n = s.read(&mut b).unwrap();
                        assert!(n > 0);
                        got.extend_from_slice(&b[..n]);
                    }
                    s.write_all(b"HTTP/1.0 200 OK\r\n\r\n{\"choices\":[{\"message\":{\"content\":\"Hello.\"}}]}").unwrap();
                    String::from_utf8(got).unwrap()
                });
                assert_eq!(ask(&|_| None, &d, &c).unwrap(), "Hello.");
                h.join().unwrap()
            });
            match key {
                Some(k) => assert!(got.contains(&format!("\r\nAuthorization: Bearer {k}\r\n")), "{set}"),
                None => assert!(!got.contains("Authorization")),
            }
            assert_eq!(other.accept().unwrap_err().kind(), std::io::ErrorKind::WouldBlock, "only the server is asked");
        }
        std::fs::remove_file(RunRecord::path(&d.join("run"), some("qwen4", 0, 0, "/ck", "/w").name())).unwrap();
        assert!(ask(&|_| None, &d, &some("qwen4", 0, 0, "/ck", "/w")).is_err(), "no record, no request");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_key_is_made_once_and_for_this_user_alone() {
        let d = std::env::temp_dir().join(format!("dgxer-setup-key-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let k = d.join("dgxer/api-key");
        make_key(&k).unwrap();
        let t = std::fs::read_to_string(&k).unwrap();
        assert_eq!(t.trim().len(), 64);
        assert_eq!(std::fs::metadata(&k).unwrap().permissions().mode() & 0o777, 0o600);
        assert!(make_key(&k).is_err());
        assert_eq!(std::fs::read_to_string(&k).unwrap(), t);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A line for the `PATH` always names a folder that holds dgxer; without one there is no line, and never an empty entry, which would stand for the
    /// current directory.
    #[test]
    fn the_path_line_names_a_folder_or_is_not_there() {
        let d = std::env::temp_dir().join(format!("dgxer-path-note-{}", std::process::id()));
        let exe = d.join("share/dgxer/versions/v1.13-container/qwen4/bin/dgxer");
        for p in [&exe, &d.join("bin/dgxer")] {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, "").unwrap();
        }
        let (text, line) = not_found_note(&exe);
        assert!(text.contains("Add this line"), "{text}");
        assert_eq!(line, Some(format!("export PATH=\"{}:$PATH\"", d.join("bin").display())));
        std::fs::remove_file(d.join("bin/dgxer")).unwrap();
        for exe in [exe.as_path(), Path::new("/srv/dgxer/target/release/dgxer"), Path::new("/usr/local/bin/dgxer")] {
            let (text, line) = not_found_note(exe);
            assert_eq!(line, None, "{}", exe.display());
            assert!(text.contains(&format!("This one is {};", exe.display())) && !text.contains("PATH"), "{text}");
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The licenses that the summary names are those of the README's table.
    #[test]
    fn the_licenses_are_the_readmes() {
        let md = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../README.md")).unwrap();
        for (repo, l) in LICENSES.iter().filter(|(r, _)| *r != "nvidia/Qwen4-35B-NVFP4") {
            let policy = POLICIES.iter().find(|(r, _)| r == repo).map(|(r, f)| format!("{}/{r}/{f}", fetch::HUB));
            assert!(policy.is_none_or(|p| md.contains(&p)), "{repo}: the README has no link to its usage policy");
            assert!(md.lines().any(|x| x.starts_with(&format!("| [`{repo}`]")) && x.contains(l)), "{repo}: {l}");
        }
        for n in OFFERED {
            let r = Store::load(None).unwrap().resolve(n).unwrap();
            for repo in [r.str("model", "repo"), r.str("model", "drafter_repo")].into_iter().flatten() {
                assert!(LICENSES.iter().any(|(x, _)| *x == repo), "{n}: {repo}");
            }
        }
    }
}
