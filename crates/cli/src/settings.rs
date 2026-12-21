//! The serve binary's settings table, read from `dgx-serve-cuda --settings-json`, and the two calls `dgxer` makes
//! to that binary: the table itself, and `--config FILE --print-config` to check a resolved `[serve]` table with
//! the binary's own rules.

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The `--settings-json` layout version this crate reads.
pub const SCHEMA_VERSION: u32 = 1;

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
        let out = Command::new(bin)
            .env("CUDA_VISIBLE_DEVICES", "")
            .arg("--settings-json")
            .output()
            .with_context(|| format!("running {} --settings-json", bin.display()))?;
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
    /// dgx-weights (the cargo example `weights`), which `dgxer prepare` runs to pack the weights.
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
    /// Where a native build leaves it under a target directory.
    pub fn built(self, target: &Path) -> PathBuf {
        match self {
            Tool::Serve => target.join("release/dgx-serve-cuda"),
            Tool::Weights => target.join("release/examples/weights"),
        }
    }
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
        let b = tool.built(t);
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
    let out = cmd.output().with_context(|| format!("running {} --print-config", bin.display()))?;
    if !out.status.success() {
        bail!("{} rejects the settings: {}", bin.display(), String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(parse_print_config(&String::from_utf8_lossy(&out.stdout)))
}

#[cfg(test)]
mod tests {
    use super::*;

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
