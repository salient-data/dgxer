//! dgxer: build, prepare and serve dgxer models from recipes.
//!
//! A recipe is a named TOML file holding every choice for one configuration: the model and checkpoint, the
//! build, the weight preparation and the serve settings. Built-in recipes: qwen4 (the default), qwen38 and
//! qwen4-bf16 (experimental). User recipes live in `${XDG_CONFIG_HOME:-~/.config}/dgxer/recipes/NAME.toml` and may
//! extend another recipe. `build`, `prepare` and `start` are dry runs only in this version: they print the commands a
//! recipe runs and run nothing; execution arrives in v1.4.

use anyhow::{Context as _, Result, anyhow, bail};
use clap::{Parser, Subcommand, ValueEnum};
use dgx_cli::plan::{self, Backend, Context};
use dgx_cli::recipe::{RecipeFile, Resolved, SECTIONS, stage_of, value_text};
use dgx_cli::store::{DEFAULT_RECIPE, Store, user_dir};
use dgx_cli::{lock, settings};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "dgxer", version, about = "Build, prepare and serve dgxer models from recipes")]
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
    /// Print the build command for a recipe (dry run only; execution arrives in v1.4).
    Build(StageArgs),
    /// Print the weight-preparation command for a recipe (dry run only; execution arrives in v1.4).
    Prepare(StageArgs),
    /// Print the serve config file and the start command for a recipe (dry run only; execution arrives in v1.4).
    Start(StageArgs),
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
    #[arg(long, value_enum, default_value = "container")]
    backend: BackendArg,
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
    /// Print the commands and files; run nothing. Required: this version has no execution (it arrives in v1.4).
    #[arg(long)]
    dry_run: bool,
    /// The repository root (for tools/ and docker/). Default: the current directory.
    #[arg(long)]
    repo: Option<PathBuf>,
    #[arg(long)]
    serve_bin: Option<PathBuf>,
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
    }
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
                println!("{:<16} {:<8} {:<12} DESCRIPTION", "NAME", "FAMILY", "SOURCE");
                for (e, r) in rows {
                    let mut src = if e.file.from == "built-in" { "built-in".to_string() } else { "user".to_string() };
                    if e.shadows_builtin {
                        src.push_str(" (shadows built-in)");
                    }
                    let mut d = r.str("recipe", "description").unwrap_or("").to_string();
                    if r.experimental() && !d.contains("experimental") {
                        d.push_str(" (experimental)");
                    }
                    println!("{:<16} {:<8} {:<12} {d}", e.file.name, r.str("model", "family").unwrap_or("?"), src);
                }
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

fn stage_cmd(stage: &str, a: StageArgs) -> Result<()> {
    if !a.dry_run {
        bail!("{stage} is a dry run only in this version (execution arrives in v1.4): add --dry-run");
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
    let repo = a.repo.clone().unwrap_or_else(|| PathBuf::from("."));
    let ctx = Context { repo, env: &env, serve_bin: a.serve_bin.clone() };
    match stage {
        "build" => println!("{}", plan::build_plan(&r, backend)?.shell()),
        "prepare" => println!("{}", plan::prepare_plan(&r, &ctx)?.shell()),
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
