//! dgxer: build, prepare and serve dgxer models from recipes.
//!
//! A recipe is a named TOML file holding every choice for one configuration: the model and checkpoint, the
//! build, the weight preparation and the serve settings. Built-in recipes: qwen4 (the default), qwen38 and
//! qwen4-bf16 (experimental). User recipes live in `${XDG_CONFIG_HOME:-~/.config}/dgxer/recipes/NAME.toml` and may
//! extend another recipe. `build`, `prepare` and `start` run a recipe on the native backend (the host's own binaries;
//! `stop`, `status` and `doctor` go with them); with `--dry-run` they print the commands instead, for either backend.
//! The container backend prints its commands only (`--dry-run`); it runs them from v1.5.

use anyhow::{Context as _, Result, anyhow, bail};
use clap::{Parser, Subcommand, ValueEnum};
use dgx_cli::native::{self, Level, Liveness, RunRecord, Stopped};
use dgx_cli::plan::{self, Backend, Cmd as PlanCmd, Context};
use dgx_cli::recipe::{RecipeFile, Resolved, SECTIONS, stage_of, value_text};
use dgx_cli::settings::Tool;
use dgx_cli::store::{DEFAULT_RECIPE, Store, user_dir};
use dgx_cli::{aligned, lock, settings};
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Parser)]
#[command(name = "dgxer", version = env!("DGXER_BUILD_VERSION"), about = "Build, prepare and serve dgxer models from recipes")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// List, show, compare, check and lock recipes.
    Recipe {
        #[command(subcommand)]
        cmd: RecipeCmd,
    },
    /// Build a recipe's serve binary and packer from source (native), or print the commands (--dry-run).
    Build(StageArgs),
    /// Prepare a recipe's weights: verify the checkpoint, convert, pack (native), or print the command (--dry-run).
    Prepare(StageArgs),
    /// Start a recipe's server (native), or print its config file and command (--dry-run).
    Start(StageArgs),
    /// Stop a server that dgxer start started.
    Stop {
        /// The recipe whose server to stop. Default: the only one running.
        #[arg(long)]
        recipe: Option<String>,
        /// Stop every recorded server.
        #[arg(long, conflicts_with = "recipe")]
        all: bool,
        /// Seconds to wait for the server to exit after SIGTERM.
        #[arg(long, default_value_t = 60)]
        timeout: u64,
        /// After the timeout, kill it (SIGKILL).
        #[arg(long)]
        force: bool,
    },
    /// Show the servers dgxer started (health, address, log), and a recipe's stages: binary, weights, lock.
    Status {
        /// Also show this recipe's stages. Default: the default recipe when no server is recorded.
        #[arg(long)]
        recipe: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Check the host for a recipe: GPU, driver, memory, binaries, checkpoint, weights, disk, port.
    Doctor {
        #[arg(long, default_value = DEFAULT_RECIPE)]
        recipe: String,
        #[arg(long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
        #[arg(long)]
        repo: Option<PathBuf>,
        #[arg(long)]
        serve_bin: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum RecipeCmd {
    /// List the built-in and user recipes.
    List {
        #[arg(long)]
        json: bool,
    },
    /// Show a recipe: its file, or with --resolved every key after `extends` and --set.
    Show {
        name: String,
        #[arg(long)]
        resolved: bool,
        /// With --resolved: the recipe that set each key.
        #[arg(long)]
        origin: bool,
        #[arg(long)]
        json: bool,
        /// Override a key: section.key=value, or key=value for a [serve] key.
        #[arg(long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
    },
    /// Compare two resolved recipes, grouped by stage.
    Diff { a: String, b: String },
    /// Check a recipe (by name or file): its layout, its tables against each other, and its [serve] keys with the
    /// serve binary's own rules.
    Validate {
        /// A recipe name or a path to a .toml file. Default: every recipe.
        target: Option<String>,
        #[arg(long)]
        serve_bin: Option<PathBuf>,
        /// Skip the serve-binary checks (the layout and cross-table checks still run).
        #[arg(long)]
        no_binary: bool,
    },
    /// Write a recipe's lock file: the resolved recipe and its stage fingerprints.
    Lock {
        name: String,
        /// Default: <prepare.out>/<name>.lock.toml.
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value = "")]
        source_commit: String,
        /// Record this serve binary's SHA-256.
        #[arg(long)]
        serve_bin: Option<PathBuf>,
        #[arg(long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum BackendArg {
    Container,
    Native,
}

#[derive(clap::Args)]
struct StageArgs {
    /// The recipe. Default: qwen4.
    #[arg(long, default_value = DEFAULT_RECIPE)]
    recipe: String,
    /// native: the host's own binaries. container: Docker images; this version prints their commands only
    /// (--dry-run).
    #[arg(long, value_enum, default_value = "native")]
    backend: BackendArg,
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
    /// Print the commands and files; run nothing.
    #[arg(long)]
    dry_run: bool,
    /// The dgxer source tree (for tools/, docker/ and native builds). Default: the current directory when it is
    /// one, else the copy install.sh keeps beside the running dgxer.
    #[arg(long)]
    repo: Option<PathBuf>,
    /// The serve binary. Default: a native build in the source tree, else the installed dgx-serve-cuda-<model>.
    #[arg(long)]
    serve_bin: Option<PathBuf>,
    /// prepare: the packer. Default: a native build in the source tree, else the installed dgx-weights-<model>.
    #[arg(long)]
    weights_bin: Option<PathBuf>,
    /// prepare: run this step again even though it is marked done (hub-verify, decode, ple, tokenizer, pack).
    #[arg(long)]
    redo: Option<String>,
    /// start: run the server in the background, logging to the state directory, and return once /health
    /// answers 200. Without it the server runs in the foreground in place of dgxer.
    #[arg(long)]
    detach: bool,
    /// start --detach: seconds to wait for /health.
    #[arg(long, default_value_t = 1800)]
    wait: u64,
}

fn env(k: &str) -> Option<String> {
    std::env::var(k).ok()
}

fn store() -> Result<Store> {
    Store::load(user_dir().as_deref())
}

fn resolve(store: &Store, name: &str, sets: &[String]) -> Result<Resolved> {
    let mut r = store.resolve(name)?;
    for s in sets {
        r.set(s)?;
    }
    Ok(r)
}

fn main() {
    if let Err(e) = run(Cli::parse()) {
        eprintln!("dgxer: {e:#}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.cmd {
        Cmd::Recipe { cmd } => recipe_cmd(cmd),
        Cmd::Build(a) => stage_cmd("build", a),
        Cmd::Prepare(a) => stage_cmd("prepare", a),
        Cmd::Start(a) => stage_cmd("start", a),
        Cmd::Stop { recipe, all, timeout, force } => stop_cmd(recipe.as_deref(), all, Duration::from_secs(timeout), force),
        Cmd::Status { recipe, json } => status_cmd(recipe.as_deref(), json),
        Cmd::Doctor { recipe, set, repo, serve_bin } => doctor_cmd(&recipe, &set, repo.as_deref(), serve_bin.as_deref()),
    }
}

fn cwd() -> PathBuf {
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

/// The source tree for a native command ([`native::repo_root`]).
fn repo_for(explicit: Option<&Path>) -> Result<PathBuf> {
    native::repo_root(explicit, &cwd(), std::env::current_exe().ok().as_deref())
}

/// Runs a planned command in `dir`, with the terminal attached; fails when it exits nonzero.
fn run_cmd(c: &PlanCmd, dir: &Path) -> Result<()> {
    eprintln!("dgxer: running {}", c.shell());
    let st = std::process::Command::new(&c.argv[0])
        .args(&c.argv[1..])
        .envs(c.env.iter().map(|(k, v)| (k, v)))
        .current_dir(dir)
        .status()
        .with_context(|| format!("starting {}", c.argv[0]))?;
    if !st.success() {
        bail!("{} exited with {st}", c.argv[0]);
    }
    Ok(())
}

/// The `DGX_*` variables of this environment: the server reads them as its environment layer, so the config check
/// before a start sees them too.
fn dgx_env() -> Vec<(String, String)> {
    std::env::vars().filter(|(k, _)| k.starts_with("DGX_")).collect()
}

/// A printed setting's value without TOML string quotes.
fn printed(p: &[settings::Printed], name: &str) -> Option<String> {
    p.iter().find(|x| x.name == name).and_then(|x| x.value.clone()).map(|v| v.trim_matches('"').to_string())
}

fn recipe_cmd(cmd: RecipeCmd) -> Result<()> {
    let st = store()?;
    match cmd {
        RecipeCmd::List { json } => {
            let mut rows = Vec::new();
            for e in &st.entries {
                let r = st.resolve(&e.file.name)?;
                rows.push((e, r));
            }
            if json {
                let v: Vec<serde_json::Value> = rows
                    .iter()
                    .map(|(e, r)| {
                        serde_json::json!({
                            "name": e.file.name, "from": e.file.from, "shadows_builtin": e.shadows_builtin,
                            "family": r.str("model", "family"), "experimental": r.experimental(),
                            "extends": r.str("recipe", "extends"), "description": r.str("recipe", "description"),
                        })
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&v)?);
            } else {
                let mut table = vec![["NAME".to_string(), "FAMILY".to_string(), "SOURCE".to_string(), "DESCRIPTION".to_string()]];
                for (e, r) in rows {
                    let mut src = if e.file.from == "built-in" { "built-in".to_string() } else { "user".to_string() };
                    if e.shadows_builtin {
                        src.push_str(" (shadows built-in)");
                    }
                    let mut d = r.str("recipe", "description").unwrap_or("").to_string();
                    if r.experimental() && !d.contains("experimental") {
                        d.push_str(" (experimental)");
                    }
                    table.push([e.file.name.clone(), r.str("model", "family").unwrap_or("?").to_string(), src, d]);
                }
                print!("{}", aligned(&table));
            }
            Ok(())
        }
        RecipeCmd::Show { name, resolved, origin, json, set } => {
            if !resolved {
                if origin || !set.is_empty() {
                    bail!("--origin and --set need --resolved");
                }
                let f = st.find(&name).ok_or_else(|| anyhow!("no recipe named {name}"))?;
                let text = dgx_cli::store::BUILTIN.iter().find(|(n, _)| *n == name && f.from == "built-in").map(|(_, t)| t.to_string());
                let text = match text {
                    Some(t) => t,
                    None => std::fs::read_to_string(&f.from).with_context(|| format!("reading {}", f.from))?,
                };
                if json {
                    println!("{}", serde_json::to_string_pretty(&f.table)?);
                } else {
                    print!("{text}");
                }
                return Ok(());
            }
            let r = resolve(&st, &name, &set)?;
            if json {
                let mut m = serde_json::Map::new();
                for (section, keys) in &r.tables {
                    let mut t = serde_json::Map::new();
                    for (k, (v, o)) in keys {
                        let val = serde_json::to_value(v)?;
                        t.insert(k.clone(), if origin { serde_json::json!({"value": val, "origin": o.to_string()}) } else { val });
                    }
                    m.insert(section.clone(), serde_json::Value::Object(t));
                }
                println!("{}", serde_json::to_string_pretty(&serde_json::Value::Object(m))?);
                return Ok(());
            }
            println!("# recipe {} resolved (extends chain: {})", r.name, r.chain.join(" -> "));
            for section in SECTIONS {
                let Some(keys) = r.tables.get(*section) else { continue };
                println!("\n[{section}]");
                for (k, (v, o)) in keys {
                    let line = format!("{k} = {}", value_text(v));
                    if origin { println!("{line:<52} # {o}") } else { println!("{line}") }
                }
            }
            Ok(())
        }
        RecipeCmd::Diff { a, b } => {
            let ra = st.resolve(&a)?;
            let rb = st.resolve(&b)?;
            let mut n = 0;
            for section in SECTIONS {
                let empty = Default::default();
                let ta = ra.tables.get(*section).unwrap_or(&empty);
                let tb = rb.tables.get(*section).unwrap_or(&empty);
                let mut keys: Vec<&String> = ta.keys().chain(tb.keys()).collect();
                keys.sort();
                keys.dedup();
                for k in keys {
                    if *section == "recipe" && (k == "name" || k == "extends" || k == "description") {
                        continue;
                    }
                    let va = ta.get(k).map(|(v, _)| value_text(v)).unwrap_or_else(|| "(unset)".into());
                    let vb = tb.get(k).map(|(v, _)| value_text(v)).unwrap_or_else(|| "(unset)".into());
                    if va != vb {
                        println!("{:<8} {section}.{k}: {a} {va} | {b} {vb}", stage_of(section));
                        n += 1;
                    }
                }
            }
            if n == 0 {
                println!("{a} and {b} resolve to the same settings");
            }
            Ok(())
        }
        RecipeCmd::Validate { target, serve_bin, no_binary } => {
            let targets: Vec<Resolved> = match &target {
                Some(t) if t.ends_with(".toml") || Path::new(t).is_file() => {
                    let text = std::fs::read_to_string(t).with_context(|| format!("reading {t}"))?;
                    let f = RecipeFile::parse(&text, t, None)?;
                    vec![st.resolve_file(&f)?]
                }
                Some(name) => vec![st.resolve(name)?],
                None => st.entries.iter().map(|e| st.resolve(&e.file.name)).collect::<Result<_>>()?,
            };
            let mut failed = 0;
            for r in &targets {
                match validate(r, serve_bin.as_deref(), no_binary) {
                    Ok(note) => println!("ok      {}{note}", r.name),
                    Err(e) => {
                        println!("FAILED  {}: {e:#}", r.name);
                        failed += 1;
                    }
                }
            }
            if failed > 0 {
                bail!("{failed} of {} recipes failed validation", targets.len());
            }
            Ok(())
        }
        RecipeCmd::Lock { name, out, source_commit, serve_bin, set } => {
            let r = resolve(&st, &name, &set)?;
            r.check_cross()?;
            let mut inputs = lock::Inputs { source_commit, ..Default::default() };
            if let Some(b) = &serve_bin {
                let bytes = std::fs::read(b).with_context(|| format!("reading {}", b.display()))?;
                inputs.serve_bin_sha256 = dgx_cli::sha256::sha256_hex(&bytes);
            }
            let text = lock::lock_text(&r, &inputs)?;
            let ctx = Context { repo: PathBuf::from("."), env: &env, serve_bin: None };
            let path = match out {
                Some(p) => p,
                None => plan::out_dir(&r, &ctx)?.join(format!("{}.lock.toml", r.name)),
            };
            std::fs::write(&path, text).with_context(|| format!("writing {}", path.display()))?;
            println!("wrote {}", path.display());
            Ok(())
        }
    }
}

/// Validates one resolved recipe. Returns a note for the ok line.
fn validate(r: &Resolved, serve_bin: Option<&Path>, no_binary: bool) -> Result<String> {
    r.check_cross()?;
    if no_binary {
        return Ok(" (layout and cross-table checks; serve binary not consulted)".into());
    }
    let family = r.family()?;
    let (bin, schema) = settings::load_for(family, serve_bin)?;
    for (k, v) in r.serve() {
        schema.check(k, v)?;
    }
    let mut pairs = Vec::new();
    for (k, v) in r.serve() {
        let v = match (plan::PATH_KEYS.contains(&k), v) {
            (true, toml::Value::String(s)) => toml::Value::String(plan::expand_path(s, &env)?),
            _ => v.clone(),
        };
        pairs.push((k.to_string(), v));
    }
    let text = plan::serve_file(&pairs, &format!("validation of recipe {}", r.name))?;
    let tmp = std::env::temp_dir().join(format!("dgxer-validate-{}-{}.toml", r.name, std::process::id()));
    std::fs::write(&tmp, text)?;
    let res = settings::print_config(&bin, &["--config".into(), tmp.display().to_string()], &[]);
    let _ = std::fs::remove_file(&tmp);
    res?;
    Ok(format!(" ({} serve keys checked by {})", pairs.len(), bin.display()))
}

fn stage_cmd(stage: &str, mut a: StageArgs) -> Result<()> {
    // A relative binary path (one with a directory part) is made absolute: commands run in the source tree.
    for p in [&mut a.weights_bin, &mut a.serve_bin].into_iter().flatten() {
        if p.is_relative() && p.components().count() > 1 {
            *p = std::path::absolute(&*p)?;
        }
    }
    let st = store()?;
    let r = resolve(&st, &a.recipe, &a.set)?;
    r.check_cross()?;
    if r.experimental() {
        eprintln!("dgxer: recipe {} is experimental", r.name);
    }
    let backend = match a.backend {
        BackendArg::Container => Backend::Container,
        BackendArg::Native => Backend::Native,
    };
    if backend == Backend::Container && !a.dry_run {
        bail!(
            "{stage} --backend container runs from v1.5; this version runs the native backend (the default), and \
             --backend container --dry-run prints the container commands"
        );
    }
    let family = r.family()?.to_string();
    // A dry run works without a source tree (it shows the paths it would use); a native run needs one for build and
    // prepare.
    let repo = match (backend, stage) {
        (Backend::Native, "build" | "prepare") if !a.dry_run => Some(repo_for(a.repo.as_deref())?),
        (Backend::Native, _) => repo_for(a.repo.as_deref()).ok(),
        _ => None,
    };
    let target = repo.as_deref().map(|p| native::family_target(p, &family, env("CARGO_TARGET_DIR").as_deref()));
    let ctx_repo = repo.clone().or_else(|| a.repo.clone()).unwrap_or_else(|| PathBuf::from("."));
    if backend == Backend::Native && !a.dry_run {
        let ctx = Context { repo: ctx_repo, env: &env, serve_bin: None };
        return match stage {
            "build" => native_build(&family, repo.as_deref().unwrap(), target.as_deref().unwrap()),
            "prepare" => native_prepare(&r, &ctx, &a, repo.as_deref().unwrap(), target.as_deref()),
            _ => native_start(&r, &ctx, &a, target.as_deref()),
        };
    }
    // --dry-run.
    let serve_bin = match backend {
        Backend::Native => {
            Some(settings::find_tool(Tool::Serve, &family, a.serve_bin.as_deref(), target.as_deref()).unwrap_or_else(|_| PathBuf::from(format!("dgx-serve-cuda-{family}"))))
        }
        Backend::Container => a.serve_bin.clone(),
    };
    let ctx = Context { repo: ctx_repo.clone(), env: &env, serve_bin };
    match (stage, backend) {
        ("build", Backend::Container) => println!("{}", plan::build_plan(&r, backend)?.shell()),
        ("build", Backend::Native) => {
            let t = target.unwrap_or_else(|| native::family_target(&ctx_repo, &family, env("CARGO_TARGET_DIR").as_deref()));
            for c in native::build_cmds(&family, &t) {
                println!("{}", c.shell());
            }
        }
        ("prepare", Backend::Container) => println!("{}", plan::prepare_plan(&r, &ctx)?.shell()),
        ("prepare", Backend::Native) => {
            let wb = settings::find_tool(Tool::Weights, &family, a.weights_bin.as_deref(), target.as_deref())
                .unwrap_or_else(|_| PathBuf::from(format!("dgx-weights-{family}")));
            println!("{}", native_prepare_cmd(&r, &ctx, &ctx_repo, &wb, a.redo.as_deref())?.shell());
        }
        _ => {
            let out = plan::out_dir(&r, &ctx)?;
            let wpath = out.join("weights.env");
            let we = match std::fs::read_to_string(&wpath) {
                Ok(t) => Some(plan::parse_weights_env(&t)?),
                Err(_) => {
                    eprintln!("dgxer: {} not found; showing placeholders (run the prepare step first)", wpath.display());
                    None
                }
            };
            let p = plan::start_plan(&r, &ctx, backend, we.as_ref())?;
            println!("# {}", p.serve_toml_path.display());
            print!("{}", p.serve_toml);
            println!("# start");
            println!("{}", p.cmd.shell());
        }
    }
    Ok(())
}

/// `dgxer build --backend native`: the serve binary and the packer, into `<repo>/target-<family>`.
fn native_build(family: &str, repo: &Path, target: &Path) -> Result<()> {
    for c in native::build_cmds(family, target) {
        run_cmd(&c, repo)?;
    }
    for t in [Tool::Serve, Tool::Weights] {
        println!("built {}", t.built(target).display());
    }
    println!("dgxer prepare and dgxer start use these binaries when run in {} (or with --repo {})", repo.display(), repo.display());
    Ok(())
}

fn native_prepare_cmd(r: &Resolved, ctx: &Context, repo: &Path, weights_bin: &Path, redo: Option<&str>) -> Result<PlanCmd> {
    let checkpoint = r.str("prepare", "checkpoint").unwrap_or("fp4local");
    Ok(native::prepare_cmd(repo, checkpoint, r.str("prepare", "dense"), &plan::out_dir(r, ctx)?, weights_bin, redo))
}

/// `dgxer prepare --backend native`: tools/prepare-weights.sh --native, with the packer built for the recipe's model.
fn native_prepare(r: &Resolved, ctx: &Context, a: &StageArgs, repo: &Path, target: Option<&Path>) -> Result<()> {
    let family = r.family()?;
    let wb = settings::find_tool(Tool::Weights, family, a.weights_bin.as_deref(), target)?;
    let c = native_prepare_cmd(r, ctx, repo, &wb, a.redo.as_deref())?;
    run_cmd(&c, repo)?;
    println!("prepared {}: dgxer start --recipe {} serves it", plan::out_dir(r, ctx)?.display(), r.name);
    Ok(())
}

/// `dgxer start --backend native`: writes the serve config file and the lock file, checks the settings with the serve
/// binary, then runs the server: in place of dgxer (the default), or in the background with --detach. Either way
/// it records the server for `dgxer stop` and `dgxer status`.
fn native_start(r: &Resolved, ctx: &Context, a: &StageArgs, target: Option<&Path>) -> Result<()> {
    let family = r.family()?;
    let out = plan::out_dir(r, ctx)?;
    let wpath = out.join("weights.env");
    let text = std::fs::read_to_string(&wpath)
        .with_context(|| format!("{} not found: run dgxer prepare --recipe {} first", wpath.display(), r.name))?;
    let we = plan::parse_weights_env(&text)?;
    // The server refuses to boot when its key file is missing; say so here, before anything starts.
    if let Some(missing) = missing_api_key_file(r)? {
        bail!("{}", api_key_help(&missing));
    }
    let found = settings::find_tool(Tool::Serve, family, a.serve_bin.as_deref(), target)?;
    let bin = std::fs::canonicalize(&found).with_context(|| format!("serve binary {}", found.display()))?;
    let ctx = Context { repo: ctx.repo.clone(), env: ctx.env, serve_bin: Some(bin.clone()) };
    let p = plan::start_plan(r, &ctx, Backend::Native, Some(&we))?;
    if let Some(pk) = we.get("PACKED").filter(|v| !v.is_empty()) {
        if !Path::new(pk).is_file() {
            bail!("the packed weights {pk} (from {}) are missing: run dgxer prepare --recipe {}", wpath.display(), r.name);
        }
    }
    let dir = native::state_dir(&env)?;
    let rp = RunRecord::path(&dir, &r.name);
    if let Ok(old) = RunRecord::read(&rp) {
        if native::liveness(&old) == Liveness::Running {
            bail!("recipe {} already runs (pid {}, {}:{}): dgxer stop --recipe {} first", r.name, old.pid, old.host, old.port, r.name);
        }
    }
    let _ = std::fs::remove_file(&rp);
    std::fs::write(&p.serve_toml_path, &p.serve_toml).with_context(|| format!("writing {}", p.serve_toml_path.display()))?;
    let cfg = p.serve_toml_path.display().to_string();
    // The serve binary checks every setting (its own rules, max_model_len against its MAX_CTX included) and reports
    // the address it will bind, before anything boots.
    let pc = settings::print_config(&bin, &["--config".into(), cfg.clone()], &dgx_env())?;
    let host = printed(&pc, "host").unwrap_or_else(|| "127.0.0.1".into());
    let port: u16 = printed(&pc, "port").and_then(|v| v.parse().ok()).ok_or_else(|| anyhow!("{} --print-config shows no port", bin.display()))?;
    if native::port_in_use(&host, port) {
        bail!("something already listens on {}:{port}; stop it or set serve.port", native::probe_host(&host));
    }
    let bytes = std::fs::read(&bin).with_context(|| format!("reading {}", bin.display()))?;
    let inputs = lock::Inputs { serve_bin_sha256: dgx_cli::sha256::sha256_hex(&bytes), ..Default::default() };
    let lock_path = out.join(format!("{}.lock.toml", r.name));
    std::fs::write(&lock_path, lock::lock_text(r, &inputs)?).with_context(|| format!("writing {}", lock_path.display()))?;
    let mut rec = RunRecord {
        recipe: r.name.clone(),
        pid: 0,
        exe: bin.display().to_string(),
        host: host.clone(),
        port,
        log: None,
        config: cfg.clone(),
        started: native::now_secs(),
    };
    let mut cmd = std::process::Command::new(&bin);
    cmd.args(["--config", &cfg]);
    if !a.detach {
        // exec keeps the pid: the record names this process, which becomes the server.
        rec.pid = std::process::id();
        rec.write(&dir)?;
        eprintln!("dgxer: starting {} --config {cfg} (pid {}; serving {host}:{port}; dgxer stop --recipe {} stops it)", bin.display(), rec.pid, r.name);
        let err = cmd.exec();
        let _ = std::fs::remove_file(&rp);
        return Err(anyhow!(err).context(format!("running {}", bin.display())));
    }
    std::fs::create_dir_all(&dir)?;
    let log = dir.join(format!("{}.log", r.name));
    let f = std::fs::OpenOptions::new().create(true).append(true).open(&log).with_context(|| format!("opening {}", log.display()))?;
    // Its own process group: a Ctrl-C at this terminal does not reach the background server.
    cmd.stdin(std::process::Stdio::null()).stdout(f.try_clone()?).stderr(f).process_group(0);
    let mut child = cmd.spawn().with_context(|| format!("starting {}", bin.display()))?;
    rec.pid = child.id();
    rec.log = Some(log.display().to_string());
    if let Err(e) = rec.write(&dir) {
        // Without a record, dgxer stop cannot find the server: stop it now instead of leaving it running.
        let _ = child.kill();
        let _ = child.wait();
        return Err(e.context(format!("writing the run record; stopped the server (pid {})", rec.pid)));
    }
    eprintln!("dgxer: started {} (pid {}, log {}); waiting for /health on {}:{port}", bin.display(), rec.pid, log.display(), native::probe_host(&host));
    match native::wait_ready(&mut child, &host, port, Duration::from_secs(a.wait)) {
        Ok(t) => {
            println!("ready in {} s: http://{}:{port} (recipe {}, pid {}; dgxer stop --recipe {} stops it)", t.as_secs(), native::probe_host(&host), r.name, rec.pid, r.name);
            Ok(())
        }
        Err(e) => {
            if !matches!(native::liveness(&rec), Liveness::Running) {
                let _ = std::fs::remove_file(&rp);
            }
            Err(e.context(format!("last lines of {}:\n{}", log.display(), native::tail(&log, 20))))
        }
    }
}

/// The recipe's API key file, expanded, when it is set (not empty) and does not exist.
fn missing_api_key_file(r: &Resolved) -> Result<Option<String>> {
    let Some(k) = r.str("serve", "api_key_file").filter(|k| !k.is_empty()) else { return Ok(None) };
    let p = plan::expand_path(k, &env)?;
    Ok((!Path::new(&p).is_file()).then_some(p))
}

/// What to do about a missing API key file: create it as the README does, or serve without a key.
fn api_key_help(path: &str) -> String {
    let dir = Path::new(path).parent().map(|d| d.display().to_string()).unwrap_or_else(|| ".".into());
    format!(
        "the API key file {path} (serve.api_key_file) does not exist, and the server will not start without it. \
         Create it:\n  install -d -m 0700 {dir}; ( umask 077; openssl rand -hex 32 > {path} )\n\
         or serve without a key (keep the server on 127.0.0.1): --set api_key_file=unset"
    )
}

fn stop_cmd(recipe: Option<&str>, all: bool, timeout: Duration, force: bool) -> Result<()> {
    let dir = native::state_dir(&env)?;
    let recs: Vec<(PathBuf, RunRecord)> = RunRecord::all(&dir).into_iter().filter_map(|(p, r)| r.ok().map(|r| (p, r))).collect();
    let pick: Vec<&(PathBuf, RunRecord)> = match recipe {
        Some(n) => recs.iter().filter(|(_, r)| r.recipe == n).collect(),
        None => {
            let live: Vec<_> = recs.iter().filter(|(_, r)| native::liveness(r) == Liveness::Running).collect();
            if all || live.len() <= 1 { if all { recs.iter().collect() } else { live } } else {
                let names: Vec<&str> = live.iter().map(|(_, r)| r.recipe.as_str()).collect();
                bail!("several servers run ({}): pass --recipe NAME or --all", names.join(", "));
            }
        }
    };
    if pick.is_empty() {
        let unrecorded = native::running_servers();
        if unrecorded.is_empty() {
            println!("no dgxer server is running{}", recipe.map(|n| format!(" for recipe {n}")).unwrap_or_default());
            return Ok(());
        }
        let l: Vec<String> = unrecorded.iter().map(|(p, e)| format!("pid {p} ({e})")).collect();
        bail!("no recorded server{}; these run without a dgxer record and are left alone: {}", recipe.map(|n| format!(" for recipe {n}")).unwrap_or_default(), l.join(", "));
    }
    let mut failed = false;
    for (p, r) in pick {
        match native::stop(r, p, timeout, force) {
            Ok(Stopped::Exited) => println!("stopped {} (pid {})", r.recipe, r.pid),
            Ok(Stopped::Killed) => println!("killed {} (pid {}) after {} s", r.recipe, r.pid, timeout.as_secs()),
            Ok(Stopped::NotRunning) => println!("{} was not running (pid {} gone); removed its record", r.recipe, r.pid),
            Err(e) => {
                eprintln!("dgxer: {}: {e:#}", r.recipe);
                failed = true;
            }
        }
    }
    if failed {
        bail!("not every server stopped");
    }
    Ok(())
}

fn status_cmd(recipe: Option<&str>, json: bool) -> Result<()> {
    let dir = native::state_dir(&env)?;
    let mut servers = Vec::new();
    let mut recorded_pids = Vec::new();
    for (p, r) in RunRecord::all(&dir) {
        let Ok(r) = r else {
            servers.push(serde_json::json!({ "record": p.display().to_string(), "error": "unreadable record" }));
            continue;
        };
        let state = match native::liveness(&r) {
            Liveness::Running => "running".to_string(),
            Liveness::Gone => "exited".to_string(),
            Liveness::Other(e) => format!("exited (pid now runs {e})"),
        };
        let health = (state == "running").then(|| native::health(&r.host, r.port, Duration::from_secs(2))).flatten();
        recorded_pids.push(r.pid);
        servers.push(serde_json::json!({
            "recipe": r.recipe, "state": state, "pid": r.pid, "exe": r.exe, "address": format!("{}:{}", r.host, r.port),
            "health": health, "uptime_s": native::now_secs().saturating_sub(r.started), "log": r.log, "config": r.config,
        }));
    }
    let unrecorded: Vec<serde_json::Value> = native::running_servers()
        .into_iter()
        .filter(|(p, _)| !recorded_pids.contains(p))
        .map(|(p, e)| serde_json::json!({ "pid": p, "exe": e }))
        .collect();
    let name = recipe.map(str::to_string).or_else(|| servers.is_empty().then(|| DEFAULT_RECIPE.to_string()));
    let stages = match &name {
        Some(n) => Some(recipe_stages(n)?),
        None => None,
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "servers": servers, "unrecorded": unrecorded, "recipe": stages }))?);
        return Ok(());
    }
    if servers.is_empty() {
        println!("no server recorded by dgxer start");
    } else {
        let mut t = vec![["RECIPE", "STATE", "PID", "ADDRESS", "HEALTH", "UPTIME", "LOG"].map(String::from)];
        for s in &servers {
            let g = |k: &str| s.get(k).map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())).unwrap_or_default();
            let h = match s.get("health").and_then(|v| v.as_u64()) {
                Some(c) => c.to_string(),
                None => "-".into(),
            };
            t.push([g("recipe"), g("state"), g("pid"), g("address"), h, format!("{} s", g("uptime_s")), g("log")]);
        }
        print!("{}", aligned(&t));
    }
    for u in &unrecorded {
        println!("also running without a dgxer record: pid {} ({})", u["pid"], u["exe"].as_str().unwrap_or(""));
    }
    if let Some(s) = stages {
        println!("recipe {}:", s["recipe"].as_str().unwrap_or(""));
        for (k, v) in s["stages"].as_object().into_iter().flatten() {
            println!("  {k:<8} {}", v.as_str().unwrap_or(""));
        }
    }
    Ok(())
}

/// A recipe's stages for `status`: the serve binary it would use, its prepared weights, and whether the lock file
/// written at the last start still matches the recipe (a changed stage is named).
fn recipe_stages(name: &str) -> Result<serde_json::Value> {
    let st = store()?;
    let r = resolve(&st, name, &[])?;
    let family = r.family()?.to_string();
    let repo = repo_for(None).ok();
    let target = repo.as_deref().map(|p| native::family_target(p, &family, env("CARGO_TARGET_DIR").as_deref()));
    let ctx = Context { repo: repo.clone().unwrap_or_else(|| PathBuf::from(".")), env: &env, serve_bin: None };
    let build = match settings::find_tool(Tool::Serve, &family, None, target.as_deref()) {
        Ok(b) => format!("serve binary {}", b.display()),
        Err(_) => "no serve binary: run dgxer build".to_string(),
    };
    let out = plan::out_dir(&r, &ctx)?;
    let prepare = match std::fs::read_to_string(out.join("weights.env")).ok().map(|t| plan::parse_weights_env(&t)) {
        Some(Ok(we)) => {
            let rev_ok = we.get("MODEL_REV").map(String::as_str) == r.str("model", "revision");
            let pk = we.get("PACKED").cloned().unwrap_or_default();
            match (rev_ok, Path::new(&pk).is_file()) {
                (true, true) => format!("prepared in {} ({pk})", out.display()),
                (false, _) => format!("{} is for another revision: run dgxer prepare", out.display()),
                (true, false) => format!("{pk} is missing: run dgxer prepare"),
            }
        }
        _ => format!("not prepared ({} has no weights.env): run dgxer prepare", out.display()),
    };
    let lock_path = out.join(format!("{}.lock.toml", r.name));
    let lock = match std::fs::read_to_string(&lock_path).ok().and_then(|t| t.parse::<toml::Table>().ok()) {
        Some(t) => {
            let fp = t.get("fingerprints").and_then(|v| v.as_table());
            let changed: Vec<&str> = ["build", "prepare", "start"]
                .into_iter()
                .filter(|s| fp.and_then(|f| f.get(*s)).and_then(|v| v.as_str()) != Some(lock::fingerprint(&r, s, &[]).as_str()))
                .collect();
            if changed.is_empty() {
                format!("{} matches the recipe", lock_path.display())
            } else {
                format!("changed since the last start: {} ({})", changed.join(", "), lock_path.display())
            }
        }
        None => "no lock file yet (dgxer start writes one)".to_string(),
    };
    Ok(serde_json::json!({ "recipe": r.name, "stages": { "build": build, "prepare": prepare, "lock": lock } }))
}

fn doctor_cmd(recipe: &str, sets: &[String], repo: Option<&Path>, serve_bin: Option<&Path>) -> Result<()> {
    let st = store()?;
    let r = resolve(&st, recipe, sets)?;
    r.check_cross()?;
    let family = r.family()?.to_string();
    let mut checks: Vec<native::Check> = Vec::new();
    let c = |l, n: &str, d: String| native::Check::new(l, n, d);
    let arch = std::env::consts::ARCH;
    checks.push(if std::env::consts::OS == "linux" && arch == "aarch64" {
        c(Level::Ok, "platform", "Linux aarch64".into())
    } else {
        c(Level::Fail, "platform", format!("{} {arch}; dgxer runs on Linux aarch64 (DGX Spark)", std::env::consts::OS))
    });
    let smi = native::output_of(&["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader"]);
    checks.extend(native::gpu_checks(smi.as_deref()));
    let want_mem = r.tables.get("requires").and_then(|t| t.get("mem_available_gib")).and_then(|(v, _)| v.as_integer()).unwrap_or(100);
    match native::mem_available_gib(&std::fs::read_to_string("/proc/meminfo").unwrap_or_default()) {
        Some(g) if g >= want_mem as f64 => checks.push(c(Level::Ok, "memory", format!("{g:.1} GiB available (the recipe wants {want_mem})"))),
        Some(g) => checks.push(c(Level::Warn, "memory", format!("{g:.1} GiB available, the recipe wants {want_mem}: stop other GPU or memory-heavy work"))),
        None => checks.push(c(Level::Warn, "memory", "cannot read MemAvailable".into())),
    }
    let src = repo_for(repo).ok();
    let target = src.as_deref().map(|p| native::family_target(p, &family, env("CARGO_TARGET_DIR").as_deref()));
    let serve = settings::find_tool(Tool::Serve, &family, serve_bin, target.as_deref());
    match &serve {
        Ok(b) => match settings::Schema::from_binary(b) {
            Ok(s) if s.family == family => checks.push(c(Level::Ok, "serve binary", b.display().to_string())),
            Ok(s) => checks.push(c(Level::Fail, "serve binary", format!("{} is built for {}, the recipe needs {family}", b.display(), s.family))),
            Err(e) => checks.push(c(Level::Fail, "serve binary", format!("{}: {e:#}", b.display()))),
        },
        Err(e) => checks.push(c(Level::Fail, "serve binary", format!("{e:#}"))),
    }
    match settings::find_tool(Tool::Weights, &family, None, target.as_deref()) {
        Ok(b) => checks.push(c(Level::Ok, "packer", b.display().to_string())),
        Err(_) => checks.push(c(Level::Warn, "packer", format!("no dgx-weights for {family}: dgxer prepare needs it (dgxer build builds it)"))),
    }
    match &src {
        Some(p) => checks.push(c(Level::Ok, "source tree", p.display().to_string())),
        None => checks.push(c(Level::Warn, "source tree", "none found: dgxer build and prepare need one (--repo DIR)".into())),
    }
    for (tool, why) in [("cargo", "dgxer build"), ("nvcc", "dgxer build")] {
        if native::output_of(&[tool, "--version"]).is_none() {
            checks.push(c(Level::Warn, tool, format!("not found: {why} needs it")));
        } else {
            checks.push(c(Level::Ok, tool, "found".into()));
        }
    }
    let checkpoint = r.str("prepare", "checkpoint").unwrap_or("fp4local");
    match native::output_of(&["python3", "--version"]) {
        Some(v) => checks.push(c(Level::Ok, "python3", v.trim().to_string())),
        None => checks.push(c(Level::Warn, "python3", "not found: dgxer prepare needs it".into())),
    }
    if checkpoint == "fp4local" && native::output_of(&["python3", "-c", "import numpy"]).is_none() {
        checks.push(c(Level::Warn, "numpy", "not importable: the fp4local prepare's ple step needs NumPy".into()));
    }
    let hub = env("HF_HUB_CACHE")
        .or_else(|| env("HF_HOME").map(|h| format!("{h}/hub")))
        .or_else(|| env("HOME").map(|h| format!("{h}/.cache/huggingface/hub")))
        .unwrap_or_default();
    let repo_id = r.str("model", "repo").unwrap_or("");
    let rev = r.str("model", "revision").unwrap_or("");
    let snap = PathBuf::from(&hub).join(format!("models--{}", repo_id.replace('/', "--"))).join("snapshots").join(rev);
    checks.push(if snap.is_dir() {
        c(Level::Ok, "checkpoint", snap.display().to_string())
    } else {
        c(Level::Warn, "checkpoint", format!("{repo_id} @ {rev} is not in the Hub cache ({}): dgxer prepare needs it", snap.display()))
    });
    let ctx = Context { repo: src.clone().unwrap_or_else(|| PathBuf::from(".")), env: &env, serve_bin: None };
    let out = plan::out_dir(&r, &ctx)?;
    let prepared = out.join("weights.env").is_file();
    checks.push(if prepared {
        c(Level::Ok, "weights", format!("prepared in {}", out.display()))
    } else {
        c(Level::Warn, "weights", format!("not prepared in {}: run dgxer prepare", out.display()))
    });
    match native::free_bytes(&out) {
        Some(b) => {
            let gib = b as f64 / f64::from(1u32 << 30);
            let need = if prepared { 0.0 } else { 40.0 };
            checks.push(if gib >= need { c(Level::Ok, "disk", format!("{gib:.0} GiB free for {}", out.display())) } else { c(Level::Warn, "disk", format!("{gib:.0} GiB free for {}; a preparation writes about 25-40 GiB", out.display())) });
        }
        None => checks.push(c(Level::Warn, "disk", format!("cannot read the free space for {}", out.display()))),
    }
    match (r.str("serve", "api_key_file").filter(|k| !k.is_empty()), missing_api_key_file(&r)?) {
        (_, Some(p)) => checks.push(c(Level::Fail, "api key", api_key_help(&p).replace('\n', " "))),
        (Some(k), None) => checks.push(c(Level::Ok, "api key", plan::expand_path(k, &env)?)),
        (None, None) => checks.push(c(Level::Warn, "api key", "none: every route is open; keep the server on 127.0.0.1".into())),
    }
    let port = r.tables.get("serve").and_then(|t| t.get("port")).and_then(|(v, _)| v.as_integer());
    let host = r.str("serve", "host").unwrap_or("127.0.0.1").to_string();
    if let Some(p) = port.and_then(|p| u16::try_from(p).ok()) {
        checks.push(if native::port_in_use(&host, p) {
            c(Level::Warn, "port", format!("{}:{p} is in use (dgxer status shows whether it is a dgxer server)", native::probe_host(&host)))
        } else {
            c(Level::Ok, "port", format!("{}:{p} is free", native::probe_host(&host)))
        });
    }
    let running = native::running_servers();
    if !running.is_empty() {
        let l: Vec<String> = running.iter().map(|(p, e)| format!("pid {p} {e}")).collect();
        checks.push(c(Level::Warn, "servers", format!("already running: {} (the pack step refuses to run beside one)", l.join(", "))));
    }
    for k in &checks {
        println!("{}", k.line());
    }
    let fails = checks.iter().filter(|k| k.level == Level::Fail).count();
    let warns = checks.iter().filter(|k| k.level == Level::Warn).count();
    println!("{} checks: {} ok, {warns} warnings, {fails} failures", checks.len(), checks.len() - warns - fails);
    if fails > 0 {
        bail!("{fails} check(s) failed");
    }
    Ok(())
}
