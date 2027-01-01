//! The serve binary's settings table, read from `dgx-serve-cuda --settings-json`, and the two calls `dgxer` makes
//! to that binary: the table itself, and `--config FILE --print-config` to check a resolved `[serve]` table with
//! the binary's own rules.

use crate::{native, plan};
use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Duration;

/// The `--settings-json` layout version this crate reads.
pub const SCHEMA_VERSION: u32 = 1;

/// How long the serve binary may take to answer `--settings-json` or `--print-config`. A released server answers at
/// once; the first run after an install also reads the binary from disk. `dgxer start` holds its start lock meanwhile.
const ANSWER_LIMIT: Duration = Duration::from_secs(60);

/// `cmd`'s output, or an error that names `bin` and `what` when it does not answer within `limit` ([`native::output_within`]).
fn answer_within(cmd: &mut Command, bin: &Path, what: &str, limit: Duration) -> Result<Output> {
    native::output_within(cmd, limit)
        .with_context(|| format!("running {} {what}", bin.display()))?
        .ok_or_else(|| anyhow!("{} did not answer {what} within {} s: is it dgxer's serve binary?", bin.display(), limit.as_secs_f32()))
}

/// A setting's value type, as `--settings-json` writes it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Kind {
    Bool,
    Presence,
    Int { min: i64, max: i64 },
    Float { min: f64, max: f64 },
    Str {
        #[serde(default)]
        checked: bool,
    },
    Enum { values: Vec<String> },
}

/// One row of the settings table.
#[derive(Debug, Clone, Deserialize)]
pub struct Setting {
    pub name: String,
    pub kind: Kind,
    pub default: String,
    pub env: String,
    pub flag: String,
    #[serde(default)]
    pub secret: bool,
    #[serde(default)]
    pub doc: String,
}

/// The settings table of one serve binary.
#[derive(Debug, Clone, Deserialize)]
pub struct Schema {
    pub version: u32,
    /// The model family the binary was built for: `qwen4` or `qwen38`.
    pub family: String,
    pub settings: Vec<Setting>,
    #[serde(default)]
    pub retired: Vec<String>,
}

impl Schema {
    /// Parses `--settings-json` output.
    pub fn parse(text: &str) -> Result<Schema> {
        let s: Schema = serde_json::from_str(text).context("the serve binary's --settings-json output")?;
        if s.version != SCHEMA_VERSION {
            bail!("the serve binary writes settings layout {}, this dgxer reads {SCHEMA_VERSION}", s.version);
        }
        Ok(s)
    }

    /// Runs `bin --settings-json` and parses its output.
    pub fn from_binary(bin: &Path) -> Result<Schema> {
        Schema::from_command(Command::new(bin).env("CUDA_VISIBLE_DEVICES", "").arg("--settings-json"), bin)
    }

    /// Runs `--settings-json` of `family`'s server in `image`, without the GPU, and parses its output.
    pub fn from_image(image: &str, family: &str) -> Result<Schema> {
        let c = plan::image_tool(image, &plan::image_bin(family, "dgx-serve-cuda"), &[], &["--settings-json"])?;
        Schema::from_command(Command::new(&c.argv[0]).args(&c.argv[1..]), Path::new(image))
    }

    fn from_command(cmd: &mut Command, bin: &Path) -> Result<Schema> {
        let out = answer_within(cmd, bin, "--settings-json", ANSWER_LIMIT)?;
        if !out.status.success() {
            bail!(
                "{} --settings-json failed ({}): {}",
                bin.display(),
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        Schema::parse(&String::from_utf8_lossy(&out.stdout))
    }

    pub fn get(&self, name: &str) -> Option<&Setting> {
        self.settings.iter().find(|s| s.name == name)
    }

    /// Checks a recipe value against its setting's type and bounds. The binary checks the rest (string formats,
    /// cross-setting rules) when [`print_config`] reads the written file.
    pub fn check(&self, name: &str, value: &toml::Value) -> Result<()> {
        if self.retired.iter().any(|r| r == name) {
            bail!("serve.{name} is a retired setting (dgx-serve-cuda --print-config explains why)");
        }
        let s = self.get(name).ok_or_else(|| anyhow!("serve.{name} is not a setting of this serve binary"))?;
        let ok = match (&s.kind, value) {
            (Kind::Bool | Kind::Presence, toml::Value::Boolean(_)) => true,
            (Kind::Int { min, max }, toml::Value::Integer(i)) => {
                if i < min || i > max {
                    bail!("serve.{name} = {i} is outside {min}..={max}");
                }
                true
            }
            (Kind::Float { min, max }, toml::Value::Float(f)) => {
                if !f.is_finite() || f < min || f > max {
                    bail!("serve.{name} = {f} is outside {min}..={max}");
                }
                true
            }
            (Kind::Float { min, max }, toml::Value::Integer(i)) => {
                let f = *i as f64;
                if f < *min || f > *max {
                    bail!("serve.{name} = {i} is outside {min}..={max}");
                }
                true
            }
            (Kind::Str { .. }, toml::Value::String(_)) => true,
            (Kind::Enum { values }, toml::Value::String(v)) => {
                if !values.iter().any(|w| w == v) {
                    bail!("serve.{name} = {v:?} is not one of {}", values.join(", "));
                }
                true
            }
            _ => false,
        };
        if !ok {
            bail!("serve.{name} has the wrong type: {} expected, {} given", kind_word(&s.kind), value.type_str());
        }
        Ok(())
    }
}

fn kind_word(k: &Kind) -> &'static str {
    match k {
        Kind::Bool | Kind::Presence => "a boolean",
        Kind::Int { .. } => "an integer",
        Kind::Float { .. } => "a number",
        Kind::Str { .. } | Kind::Enum { .. } => "a string",
    }
}

/// A per-model binary that dgxer runs: the serve binary or the packer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tool {
    /// dgx-serve-cuda.
    Serve,
    /// dgx-weights, which `dgxer prepare` runs to pack the weights: one program for the Qwen models, another for Muse
    /// ([`packer_target`]).
    Weights,
}

impl Tool {
    /// The installed name (install.sh links it as `<name>-<family>`).
    pub fn name(self) -> &'static str {
        match self {
            Tool::Serve => "dgx-serve-cuda",
            Tool::Weights => "dgx-weights",
        }
    }
    fn option(self) -> &'static str {
        match self {
            Tool::Serve => "--serve-bin",
            Tool::Weights => "--weights-bin",
        }
    }
    fn var(self, family: &str) -> String {
        let f = family.to_ascii_uppercase();
        match self {
            Tool::Serve => format!("DGXER_SERVE_BIN_{f}"),
            Tool::Weights => format!("DGXER_WEIGHTS_BIN_{f}"),
        }
    }
    /// Where a native build of `family` leaves it under a target directory.
    pub fn built(self, target: &Path, family: &str) -> PathBuf {
        match self {
            Tool::Serve => target.join("release/dgx-serve-cuda"),
            Tool::Weights => match packer_target(family) {
                ["--example", name] => target.join("release/examples").join(name),
                [_, name] => target.join("release").join(name),
            },
        }
    }
}

/// The cargo target that is installed as `dgx-weights` for `family`: the kind and the name. [`packer_package`] holds it.
pub fn packer_target(family: &str) -> [&'static str; 2] {
    if family == "muse" { ["--bin", "muse_pack"] } else { ["--example", "weights"] }
}

/// The cargo package of [`packer_target`].
pub fn packer_package(family: &str) -> &'static str {
    if family == "muse" { "dgx-muse" } else { "dgx-loader" }
}

/// Where to find the serve binary of `family`: [`find_tool`] for [`Tool::Serve`], without a source tree.
pub fn find_serve_bin(family: &str, explicit: Option<&Path>) -> Result<PathBuf> {
    find_tool(Tool::Serve, family, explicit, None)
}

/// Where to find `tool` for `family`, in order: `explicit` (the `--serve-bin` or `--weights-bin` option), then the
/// variable `DGXER_SERVE_BIN_<FAMILY>` or `DGXER_WEIGHTS_BIN_<FAMILY>`, then a native build in `build_target`
/// (`dgxer build`'s `<repo>/target-<family>`, when the command has a source tree), then the installer's
/// `versions/<tag>/<family>/bin/<name>` next to the running `dgxer`'s own model directory, then `<name>-<family>`
/// beside the running `dgxer` and on `PATH`.
pub fn find_tool(tool: Tool, family: &str, explicit: Option<&Path>, build_target: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    let var = tool.var(family);
    if let Some(p) = std::env::var_os(&var).filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(p));
    }
    if let Some(t) = build_target {
        let b = tool.built(t, family);
        if b.is_file() {
            return Ok(b);
        }
    }
    let name = format!("{}-{family}", tool.name());
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(d) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        // The installer's layout: versions/<tag>/<family>/bin/ holds each family's binaries without a suffix.
        let installed = d.join("../..").join(family).join("bin").join(tool.name());
        if installed.is_file() {
            return Ok(installed);
        }
        dirs.push(d);
    }
    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    for d in dirs {
        let p = d.join(&name);
        if p.is_file() {
            return Ok(p);
        }
    }
    let what = match tool {
        Tool::Serve => "serve binary",
        Tool::Weights => "dgx-weights binary",
    };
    bail!("no {what} for {family}: run dgxer build --backend native, pass {}, set {var}, or put {name} beside dgxer or on PATH", tool.option())
}

/// Loads the schema of `family`'s serve binary and checks that the binary was built for that family.
pub fn load_for(family: &str, explicit: Option<&Path>) -> Result<(PathBuf, Schema)> {
    let bin = find_serve_bin(family, explicit)?;
    let schema = Schema::from_binary(&bin)?;
    if schema.family != family {
        bail!("{} is built for {}, the recipe needs {family}", bin.display(), schema.family);
    }
    Ok((bin, schema))
}

/// One line of `--print-config`: the setting, its value as a config file holds it (None when unset or a secret),
/// and where the value came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Printed {
    pub name: String,
    pub value: Option<String>,
    pub source: String,
}

/// Parses `--print-config` output: `name = value  # source`, or `# name = (unset)  # source` and
/// `# name = <set>  # source` for unset and secret values.
pub fn parse_print_config(text: &str) -> Vec<Printed> {
    let mut out = Vec::new();
    for line in text.lines() {
        let (body, source) = match line.rsplit_once(" # ") {
            Some((b, s)) => (b.trim_end(), s.trim().to_string()),
            None => continue,
        };
        let (commented, body) = match body.strip_prefix("# ") {
            Some(b) => (true, b),
            None => (false, body),
        };
        let Some((name, value)) = body.split_once(" = ") else { continue };
        let name = name.trim();
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_') {
            continue;
        }
        let value = if commented { None } else { Some(value.trim().to_string()) };
        out.push(Printed { name: name.to_string(), value, source });
    }
    out
}

/// Runs `bin [args] --print-config` with exactly the environment `env` (nothing inherited, CUDA hidden), and returns its parsed
/// lines. The binary applies every rule it applies at startup, so an error here is the error a start would give.
pub fn print_config(bin: &Path, args: &[String], env: &[(String, String)]) -> Result<Vec<Printed>> {
    let mut cmd = Command::new(bin);
    cmd.env_clear().env("CUDA_VISIBLE_DEVICES", "").args(args).arg("--print-config");
    for (k, v) in env {
        cmd.env(k, v);
    }
    printed_by(&mut cmd, bin)
}

/// [`print_config`] by `family`'s server in `image`, without the GPU: it reads the config file `file` and no variable of
/// this environment.
pub fn print_config_in_image(image: &str, family: &str, file: &Path) -> Result<Vec<Printed>> {
    let mount = format!("{}:{}", file.display(), plan::C_SERVE_TOML);
    let c = plan::image_tool(image, &plan::image_bin(family, "dgx-serve-cuda"), &[mount], &["--config", plan::C_SERVE_TOML, "--print-config"])?;
    printed_by(Command::new(&c.argv[0]).args(&c.argv[1..]), Path::new(image))
}

/// What a server says of its memory before a start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Memory {
    /// The start fits, or the server is of a release that does not say.
    Fits,
    /// The start goes on, with too little memory or with little left; the text can have several lines.
    Tight(String),
    /// The server would refuse, with the ways to get room.
    Refuses(String),
    /// The settings are good and the question about the memory failed.
    Unknown(String),
}

/// The settings that a server prints, and what it says of its memory, asked in one run. `ask(true)` runs the server with
/// `--check-memory --print-config`, `ask(false)` with `--print-config` alone. An error is the server's refusal of the settings.
pub fn ask_before_start(server: &str, ask: &dyn Fn(bool) -> Result<Output>) -> Result<(Vec<Printed>, Memory)> {
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    let both = ask(true)?;
    if both.status.success() {
        let out = text(&both.stdout);
        let memory = match (plan::memory_refusal(&out), plan::memory_note(&out)) {
            (Some(why), _) => Memory::Refuses(why),
            (None, Some(note)) => Memory::Tight(note),
            (None, None) => Memory::Fits,
        };
        return Ok((parse_print_config(&out), memory));
    }
    // Which of the two failed? The settings alone say it.
    let alone = ask(false)?;
    if !alone.status.success() {
        bail!("{server} rejects the settings: {}", text(&alone.stderr).trim());
    }
    Ok((parse_print_config(&text(&alone.stdout)), Memory::Unknown(plan::memory_check_failure(&text(&both.stderr)))))
}

/// [`ask_before_start`] of the serve binary `bin` with the config file `config`, with exactly the environment `env`.
pub fn ask_binary(bin: &Path, config: &str, env: &[(String, String)]) -> Result<(Vec<Printed>, Memory)> {
    ask_before_start(&bin.display().to_string(), &|memory| {
        let mut cmd = Command::new(bin);
        cmd.env_clear().env("CUDA_VISIBLE_DEVICES", "").args(["--config", config]);
        cmd.args(memory.then_some("--check-memory")).arg("--print-config").envs(env.iter().cloned());
        answer_within(&mut cmd, bin, "--print-config", ANSWER_LIMIT)
    })
}

/// [`ask_before_start`] of the server in `image`, by the start plan's check command `check`, which ends in `--print-config`.
pub fn ask_image(image: &str, check: &plan::Cmd) -> Result<(Vec<Printed>, Memory)> {
    ask_before_start(&format!("{image}'s server"), &|memory| {
        let (last, front) = check.argv[1..].split_last().context("an empty check command")?;
        let mut cmd = Command::new(&check.argv[0]);
        cmd.args(front).args(memory.then_some("--check-memory")).arg(last);
        let limit = crate::native::CHECK_LIMIT;
        crate::native::output_within(&mut cmd, limit)
            .context("running docker for the settings check")?
            .ok_or_else(|| anyhow!("docker did not finish the settings check within {} s; no server was started", limit.as_secs()))
    })
}

fn printed_by(cmd: &mut Command, bin: &Path) -> Result<Vec<Printed>> {
    let out = answer_within(cmd, bin, "--print-config", ANSWER_LIMIT)?;
    if !out.status.success() {
        bail!("{} rejects the settings: {}", bin.display(), String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(parse_print_config(&String::from_utf8_lossy(&out.stdout)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A server's answer: its exit code and what it wrote.
    fn answer(code: i32, out: &str, err: &str) -> Output {
        use std::os::unix::process::ExitStatusExt as _;
        Output { status: std::process::ExitStatus::from_raw(code << 8), stdout: out.into(), stderr: err.into() }
    }

    #[test]
    fn the_question_before_a_start_tells_settings_from_memory() {
        const SET: &str = "port = 8000 # default\n";
        let ask = |both: Output, alone: Option<Output>| ask_before_start("the server", &move |memory| Ok(if memory { both.clone() } else { alone.clone().expect("no second run") }));
        let port = |p: &[Printed]| p[0].value.clone();
        // An older server prints its settings and nothing of its memory.
        for (more, memory) in [
            ("", Memory::Fits),
            ("memory_needed_bytes = 5\n", Memory::Fits),
            ("memory_needed_bytes = 5\nmemory_note = little is left\n", Memory::Tight("little is left".into())),
            ("memory_refusal = too much\nmemory_refusal = close programs\n", Memory::Refuses("too much\nclose programs".into())),
        ] {
            let (p, m) = ask(answer(0, &format!("{SET}{more}"), ""), None).unwrap();
            assert_eq!((port(&p).as_deref(), p.len(), m), (Some("8000"), 1, memory), "{more}");
        }
        // The question about the memory failed, the settings are good: the start goes on.
        let (p, m) = ask(answer(1, SET, "loading\nError: no config.json"), Some(answer(0, SET, ""))).unwrap();
        assert_eq!((port(&p).as_deref(), m), (Some("8000"), Memory::Unknown("Error: no config.json".into())));
        // Both fail: the settings are the reason.
        let e = ask(answer(1, "", "Error: lanes"), Some(answer(1, "", "Error: lanes is 0\n"))).unwrap_err().to_string();
        assert_eq!(e, "the server rejects the settings: Error: lanes is 0");
    }

    const SAMPLE: &str = r#"{
      "version": 1, "family": "qwen4",
      "settings": [
        {"name": "lanes", "kind": {"type": "int", "min": 1, "max": 64}, "default": "8", "lands": "binary",
         "env": "DGX_LANES", "flag": "--lanes", "aliases": [], "secret": false, "doc": "d"},
        {"name": "copy", "kind": {"type": "bool"}, "default": "true", "lands": "env",
         "env": "DGX_COPY", "flag": "--copy", "aliases": [], "secret": false, "doc": "d"},
        {"name": "qwen4_dense_precision", "kind": {"type": "enum", "values": ["fp8", "bf16"]}, "default": "fp8",
         "lands": "binary", "env": "DGX_QWEN4_DENSE_PRECISION", "flag": "--qwen4-dense-precision", "aliases": [],
         "secret": false, "doc": "d"},
        {"name": "lane_cap", "kind": {"type": "str", "checked": true}, "default": "", "lands": "env",
         "env": "DGX_LANE_CAP", "flag": "--lane-cap", "aliases": [], "secret": false, "doc": "d"}
      ],
      "retired": ["qwen4_unknown_effort"]
    }"#;

    /// A binary that never answers: the call ends at the limit with an error that names it, also when a program it
    /// started still holds the pipe. One that answers late, but in time, is waited for.
    #[test]
    fn a_binary_that_does_not_answer_ends_the_call() {
        use std::os::unix::fs::PermissionsExt as _;
        let d = std::env::temp_dir().join(format!("dgxer-answer-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let bin = |name: &str, body: &str| {
            let p = d.join(name);
            std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
            p
        };
        for (name, body) in [("hangs", "exec sleep 20"), ("child-hangs", "sleep 20")] {
            let p = bin(name, body);
            let t0 = std::time::Instant::now();
            let e = answer_within(&mut Command::new(&p), &p, "--settings-json", Duration::from_millis(500)).unwrap_err().to_string();
            assert!(t0.elapsed() < Duration::from_secs(10), "{name}: {:?}", t0.elapsed());
            assert!(e.contains(&p.display().to_string()) && e.contains("--settings-json") && e.contains("did not answer"), "{e}");
        }
        let p = bin("late", "sleep 0.3; echo out; echo err >&2; exit 3");
        let o = answer_within(&mut Command::new(&p), &p, "--print-config", Duration::from_secs(20)).unwrap();
        assert_eq!((o.status.code(), o.stdout.as_slice(), o.stderr.as_slice()), (Some(3), &b"out\n"[..], &b"err\n"[..]));
        // More output than a pipe holds: the call reads while it waits.
        let p = bin("much", "head -c 300000 /dev/zero");
        assert_eq!(answer_within(&mut Command::new(&p), &p, "--print-config", Duration::from_secs(20)).unwrap().stdout.len(), 300_000);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn checks_types_bounds_and_names() {
        let s = Schema::parse(SAMPLE).unwrap();
        assert_eq!(s.family, "qwen4");
        assert!(s.check("lanes", &toml::Value::Integer(8)).is_ok());
        assert!(s.check("lanes", &toml::Value::Integer(65)).unwrap_err().to_string().contains("outside 1..=64"));
        assert!(s.check("lanes", &toml::Value::String("8".into())).unwrap_err().to_string().contains("wrong type"));
        assert!(s.check("copy", &toml::Value::Boolean(false)).is_ok());
        assert!(s.check("qwen4_dense_precision", &toml::Value::String("bf16".into())).is_ok());
        assert!(s.check("qwen4_dense_precision", &toml::Value::String("fp4".into())).is_err());
        assert!(s.check("lane_cap", &toml::Value::String("off".into())).is_ok());
        assert!(s.check("no_such", &toml::Value::Boolean(true)).unwrap_err().to_string().contains("not a setting"));
        assert!(s.check("qwen4_unknown_effort", &toml::Value::Boolean(true)).unwrap_err().to_string().contains("retired"));
    }

    #[test]
    fn refuses_an_unknown_layout_version() {
        let t = SAMPLE.replace("\"version\": 1", "\"version\": 2");
        assert!(Schema::parse(&t).unwrap_err().to_string().contains("layout 2"));
    }

    #[test]
    fn parses_print_config_lines() {
        let text = "# dgx-serve-cuda: 3 settings. Each line is a config file line, then where its value came from.\n\
                    lanes = 8                                    # default\n\
                    host = \"0.0.0.0\"                             # file /etc/dgxer/serve.toml:2\n\
                    # api_key = <set>                            # env DGX_API_KEY\n\
                    # lane_cap = (unset)                         # default\n";
        let p = parse_print_config(text);
        assert_eq!(p.len(), 4);
        assert_eq!(p[0], Printed { name: "lanes".into(), value: Some("8".into()), source: "default".into() });
        assert_eq!(p[1].value.as_deref(), Some("\"0.0.0.0\""));
        assert_eq!(p[1].source, "file /etc/dgxer/serve.toml:2");
        assert_eq!(p[2].value, None);
        assert_eq!(p[3].name, "lane_cap");
    }
}
