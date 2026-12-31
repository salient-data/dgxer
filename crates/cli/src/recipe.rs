//! Recipe files: their layout, the `extends` merge, and the checks that need no serve binary.
//!
//! A recipe is a TOML file with these tables:
//!
//! - `[recipe]`: `name`, `extends` (one parent recipe), `description`, `experimental`;
//! - `[model]`: `family` (`qwen4`, `qwen38` or `muse`, the build's model), `repo` and `revision` (the checkpoint),
//!   `drafter_repo` and `drafter_revision` (Muse only: the checkpoint of the model that drafts for it);
//! - `[build]`: `kernels_gencode`;
//! - `[prepare]`: `checkpoint` (the `prepare-weights.sh --checkpoint` value), `dense` (`fp8` or `bf16`), `out` (the
//!   prepared-weights directory; for a built-in recipe's `/data` folder see `plan::out_choice`);
//! - `[serve]`: settings of the serve binary, named as in its settings table (`dgx-serve-cuda --print-config`);
//! - `[requires]`: `gpu_arch`, `mem_available_gib`, `prepare_disk_gib` (free space for a whole preparation).
//!
//! Merging: a recipe that names a parent in `extends` starts from the parent's resolved tables, and each of its own
//! keys replaces the parent's. The string `"unset"` removes an inherited key. `name` and `extends` are never
//! inherited. A cycle is an error.

use anyhow::{Result, anyhow, bail};
use std::collections::BTreeMap;
use toml::{Table, Value};

/// The tables a recipe may hold, in the order `show` prints them.
pub const SECTIONS: &[&str] = &["recipe", "model", "build", "prepare", "serve", "requires", "container"];

/// A key's allowed values outside `[serve]` (whose keys come from the serve binary's table).
#[derive(Debug, Clone, Copy)]
enum Allowed {
    Str,
    Bool,
    Int,
    OneOf(&'static [&'static str]),
    Hex40,
}

const KEYS: &[(&str, &str, Allowed)] = &[
    ("recipe", "name", Allowed::Str),
    ("recipe", "extends", Allowed::Str),
    ("recipe", "description", Allowed::Str),
    ("recipe", "experimental", Allowed::Bool),
    ("model", "family", Allowed::OneOf(crate::update::MODELS)),
    ("model", "repo", Allowed::Str),
    ("model", "revision", Allowed::Hex40),
    ("model", "drafter_repo", Allowed::Str),
    ("model", "drafter_revision", Allowed::Hex40),
    ("build", "kernels_gencode", Allowed::Str),
    ("prepare", "checkpoint", Allowed::OneOf(&["fp4local", "nvfp4", "qwen4", "qwen4-fp4local", "muse"])),
    ("prepare", "dense", Allowed::OneOf(&["fp8", "bf16"])),
    ("prepare", "out", Allowed::Str),
    ("requires", "gpu_arch", Allowed::Str),
    ("requires", "mem_available_gib", Allowed::Int),
    ("requires", "prepare_disk_gib", Allowed::Int),
    ("container", "backend", Allowed::OneOf(&["native", "container"])),
    ("container", "image", Allowed::Str),
];

/// Checkpoint revisions that stand in for each other, as (repository, revision), the newest first. A recipe that names
/// one of them starts from weights prepared from any of them, so an update that moves a recipe to a newer revision
/// asks for no download and no new pack. `checkpoint_revs` in tools/prepare-weights.sh holds the same lists.
pub const REVISION_GROUPS: &[&[(&str, &str)]] = &[
    &[
        ("nvidia/Qwen3.8-Flash-Next-FP4-Local", "3c1a551a78413644741ed0057952b51e4d9df940"),
        ("nvidia/Qwen3.8-Flash-Next-FP4-Local", "b9ce18a6887e18c089fdea8509a33e63429a3300"),
    ],
    &[("nvidia/Qwen3.8-Flash-Next-NVFP4", "fc694b54fb0174e0913e6adf86691ef85a4ead47")],
    &[
        ("nvidia/Qwen4-35B-A3B-NVFP4", "00b1f612ea8c24739c2fc38d010d92ce54349e22"),
        ("nvidia/Qwen4-35B-NVFP4", "8e5a3e908c39c939720386f56dccabdcc4da79d1"),
    ],
    &[("nvidia/Qwen4-35B-A3B-FP4-Local", "fffdb878884da620f04712f9f7c787ef8c5cd546")],
    &[("meta-models/Muse-Glimmer-1.5-30B-NVFP4", "10be8b0abc62ea899ac715f7d9ad29517b203604")],
    &[("meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", "29586efd3008f8df8f0c6fd573ec283e3cd85e43")],
];

/// The [`REVISION_GROUPS`] entry that holds `revision`.
pub fn revision_group(revision: &str) -> Option<&'static [(&'static str, &'static str)]> {
    REVISION_GROUPS.iter().find(|g| g.iter().any(|(_, r)| *r == revision)).copied()
}

/// The value that removes an inherited key.
pub const UNSET: &str = "unset";

/// Where a resolved key's value came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Origin {
    /// A recipe file: the recipe's name and where it was loaded from (`built-in` or a path).
    Recipe { name: String, from: String },
    /// A `--set key=value` on the command line.
    Set,
}

impl std::fmt::Display for Origin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Origin::Recipe { name, from } => write!(f, "recipe {name} ({from})"),
            Origin::Set => write!(f, "--set"),
        }
    }
}

/// One recipe as read from its file, before merging.
#[derive(Debug, Clone)]
pub struct RecipeFile {
    pub name: String,
    /// `built-in` or the file's path.
    pub from: String,
    pub table: Table,
}

impl RecipeFile {
    /// Parses and checks the layout of one recipe file. `expected_name`, when given, must equal `recipe.name`
    /// (a user recipe's file is named after it).
    pub fn parse(text: &str, from: &str, expected_name: Option<&str>) -> Result<RecipeFile> {
        // One line of text: the number of the line and the parser's message.
        let table: Table = text.parse().map_err(|e: toml::de::Error| {
            let line = e.span().map(|s| format!("line {}: ", text.as_bytes()[..s.start.min(text.len())].iter().filter(|&&b| b == b'\n').count() + 1));
            anyhow!("{from}: {}{}", line.unwrap_or_default(), e.message().trim())
        })?;
        check_layout(&table).map_err(|e| anyhow!("{from}: {e}"))?;
        let name = table
            .get("recipe")
            .and_then(|r| r.get("name"))
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("{from}: recipe.name is missing"))?
            .to_string();
        if !valid_name(&name) {
            bail!("{from}: recipe.name {name:?} must be lowercase letters, digits, '-' and '.', starting with a letter");
        }
        if let Some(want) = expected_name
            && want != name
        {
            bail!("{from}: the file is named {want}.toml but recipe.name is {name:?}");
        }
        Ok(RecipeFile { name, from: from.to_string(), table })
    }

    pub fn extends(&self) -> Option<&str> {
        self.table.get("recipe").and_then(|r| r.get("extends")).and_then(Value::as_str)
    }
}

/// A recipe name: lowercase letters, digits, `-` and `.`, starting with a letter.
pub fn valid_name(n: &str) -> bool {
    n.chars().next().is_some_and(|c| c.is_ascii_lowercase())
        && n.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '.')
}

/// The name of a server setting, as the server's config file takes it: lowercase letters, digits and `_`.
pub fn valid_setting(n: &str) -> bool {
    !n.is_empty() && n.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// The table and the key that the left side of a `--set` assignment names; a key alone is one of `[serve]`.
pub fn setting_of(lhs: &str) -> (&str, &str) {
    let lhs = lhs.trim();
    lhs.split_once('.').unwrap_or(("serve", lhs))
}

fn check_layout(t: &Table) -> Result<()> {
    for (section, v) in t {
        if !SECTIONS.contains(&section.as_str()) {
            bail!("unknown table [{section}] (allowed: {})", SECTIONS.join(", "));
        }
        let Some(inner) = v.as_table() else { bail!("{section} must be a table") };
        for (key, value) in inner {
            if matches!(value, Value::Table(_) | Value::Array(_)) {
                bail!("{section}.{key}: nested tables and arrays are not allowed");
            }
            if section == "serve" {
                // The server drops spaces around a name. With them the name would pass every rule here as another setting.
                if !valid_setting(key) {
                    bail!("serve.{key:?} is not a setting name (lowercase letters, digits and _)");
                }
                continue;
            }
            let Some((_, _, allowed)) = KEYS.iter().find(|(s, k, _)| s == section && k == key) else {
                let known: Vec<&str> = KEYS.iter().filter(|(s, _, _)| s == section).map(|(_, k, _)| *k).collect();
                bail!("unknown key {section}.{key} (allowed: {})", known.join(", "));
            };
            if value.as_str() == Some(UNSET) {
                if section == "recipe" && (key == "name" || key == "extends") {
                    bail!("{section}.{key} cannot be \"unset\"");
                }
                continue;
            }
            check_allowed(section, key, value, *allowed)?;
        }
    }
    Ok(())
}

fn check_allowed(section: &str, key: &str, v: &Value, a: Allowed) -> Result<()> {
    let ok = match a {
        Allowed::Str => v.is_str(),
        Allowed::Bool => v.is_bool(),
        Allowed::Int => v.is_integer(),
        Allowed::OneOf(words) => {
            if let Some(s) = v.as_str() {
                if !words.contains(&s) {
                    bail!("{section}.{key} = {s:?} is not one of {}", words.join(", "));
                }
                true
            } else {
                false
            }
        }
        Allowed::Hex40 => {
            if let Some(s) = v.as_str() {
                if s.len() != 40 || !s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
                    bail!("{section}.{key} must be a full 40-character lowercase commit hash");
                }
                true
            } else {
                false
            }
        }
    };
    if !ok {
        bail!("{section}.{key} has the wrong type ({} given)", v.type_str());
    }
    Ok(())
}

/// A merged recipe: every table's keys with the origin of each value.
#[derive(Debug, Clone)]
pub struct Resolved {
    /// The recipe's key: what the files that dgxer writes say.
    pub name: String,
    /// The name that people see; another one than the key for a built-in recipe that was renamed ([`crate::store`]).
    pub shown: String,
    /// The `extends` chain, root first, ending with this recipe.
    pub chain: Vec<String>,
    /// section -> key -> (value, origin), sorted by key.
    pub tables: BTreeMap<String, BTreeMap<String, (Value, Origin)>>,
}

impl Resolved {
    pub fn get(&self, section: &str, key: &str) -> Option<&Value> {
        self.tables.get(section).and_then(|t| t.get(key)).map(|(v, _)| v)
    }

    pub fn str(&self, section: &str, key: &str) -> Option<&str> {
        self.get(section, key).and_then(Value::as_str)
    }

    pub fn family(&self) -> Result<&str> {
        self.str("model", "family").ok_or_else(|| anyhow!("recipe {}: model.family is not set", self.shown))
    }

    /// The checkpoints whose prepared weights this recipe starts from, as (repository, revision): the recipe's own
    /// first, then the rest of its [`REVISION_GROUPS`] entry, the newest first.
    pub fn accepted_revisions(&self) -> Vec<(String, String)> {
        let own = (self.str("model", "repo").unwrap_or("").to_string(), self.str("model", "revision").unwrap_or("").to_string());
        let rest = revision_group(&own.1).unwrap_or(&[]).iter().filter(|(_, r)| *r != own.1);
        let rest: Vec<_> = rest.map(|(p, r)| (p.to_string(), r.to_string())).collect();
        std::iter::once(own).chain(rest).collect()
    }

    /// Whether weights prepared from `revision` fit this recipe.
    pub fn accepts_revision(&self, revision: &str) -> bool {
        !revision.is_empty() && self.accepted_revisions().iter().any(|(_, r)| r == revision)
    }

    /// The checkpoint of the drafting model, as (repository, revision). [`check_cross`](Self::check_cross) sees to it that
    /// a recipe has both or none.
    pub fn drafter(&self) -> Option<(String, String)> {
        Some((self.str("model", "drafter_repo")?.to_string(), self.str("model", "drafter_revision")?.to_string()))
    }

    pub fn experimental(&self) -> bool {
        self.get("recipe", "experimental").and_then(Value::as_bool).unwrap_or(false)
    }

    /// The `[serve]` table, sorted by key.
    pub fn serve(&self) -> Vec<(&str, &Value)> {
        self.tables.get("serve").map(|t| t.iter().map(|(k, (v, _))| (k.as_str(), v)).collect()).unwrap_or_default()
    }

    /// Applies one `--set` assignment: `section.key=value`, or `key=value` for a `[serve]` key. The value is read
    /// as a TOML value when it parses as one (`8`, `true`, `"text"`), else as a string; `unset` removes the key.
    pub fn set(&mut self, assignment: &str) -> Result<()> {
        let (lhs, rhs) = assignment.split_once('=').ok_or_else(|| anyhow!("--set: expected key=value"))?;
        let (section, key) = setting_of(lhs);
        // An error names the setting, not the value.
        let shown = format!("{}=...", lhs.trim());
        if !SECTIONS.contains(&section) || section == "recipe" {
            bail!("--set {shown}: {section} is not a table --set can change");
        }
        let rhs = rhs.trim();
        let value: Value = format!("v = {rhs}")
            .parse::<Table>()
            .ok()
            .and_then(|t| t.get("v").cloned())
            .unwrap_or_else(|| Value::String(rhs.to_string()));
        let mut probe = Table::new();
        let mut inner = Table::new();
        inner.insert(key.to_string(), value.clone());
        probe.insert(section.to_string(), Value::Table(inner));
        check_layout(&probe).map_err(|e| anyhow!("--set {shown}: {e}"))?;
        let t = self.tables.entry(section.to_string()).or_default();
        if value.as_str() == Some(UNSET) {
            t.remove(key);
        } else {
            t.insert(key.to_string(), (value, Origin::Set));
        }
        Ok(())
    }

    /// `serve.api_key_file` is absent (`unset`: a server without a key) or names a file.
    pub fn check_key_file(&self) -> Result<()> {
        let Some((v, from)) = self.tables.get("serve").and_then(|t| t.get("api_key_file")) else { return Ok(()) };
        let what = match v {
            Value::String(s) if !s.trim().is_empty() => return Ok(()),
            Value::String(_) => "is empty",
            Value::Integer(_) | Value::Float(_) => "is a number",
            Value::Boolean(_) => "is true or false",
            _ => "is not text",
        };
        bail!(
            "serve.api_key_file {what} ({from}). It must name the file that holds the API key. For a server without a key, write \
             api_key_file = \"unset\" in the recipe, or start with --set api_key_file=unset"
        )
    }

    /// A recipe with a drafter does not turn its files off: the server reads an empty name as "no drafter" and would start
    /// without one.
    pub fn check_drafter_files(&self) -> Result<()> {
        if self.drafter().is_none() {
            return Ok(());
        }
        for k in ["drafter_checkpoint", "drafter_packed"] {
            let Some((v, from)) = self.tables.get("serve").and_then(|t| t.get(k)) else { continue };
            if v.as_str().is_some_and(|s| s.trim().is_empty()) {
                bail!(
                    "recipe {}: serve.{k} is empty ({from}), so the server would start without its drafter. Leave the setting out: \
                     dgxer then names the prepared drafter's files",
                    self.shown
                );
            }
        }
        Ok(())
    }

    /// Checks between tables that need no serve binary.
    pub fn check_cross(&self) -> Result<()> {
        let n = &self.shown;
        for (s, k) in [("model", "family"), ("model", "repo"), ("model", "revision"), ("prepare", "checkpoint")] {
            if self.get(s, k).is_none() {
                bail!("recipe {n}: {s}.{k} is not set");
            }
        }
        let family = self.family()?;
        let checkpoint = self.str("prepare", "checkpoint").unwrap_or("");
        let fits = match family {
            "qwen4" => checkpoint == "qwen4" || checkpoint == "qwen4-fp4local",
            "qwen38" => checkpoint == "fp4local" || checkpoint == "nvfp4",
            _ => checkpoint == family,
        };
        if !fits {
            bail!("recipe {n}: prepare.checkpoint {checkpoint} does not fit model.family {family}");
        }
        let has = |k: &str| self.get("model", k).is_some();
        match (has("drafter_repo"), has("drafter_revision")) {
            (false, false) if family != "muse" => {}
            (false, false) => bail!("recipe {n}: muse needs its drafter: model.drafter_repo and model.drafter_revision"),
            _ if family != "muse" => bail!("recipe {n}: model.drafter_repo and model.drafter_revision are for muse only"),
            (true, true) => {}
            (true, false) => bail!("recipe {n}: model.drafter_repo needs model.drafter_revision"),
            (false, true) => bail!("recipe {n}: model.drafter_revision needs model.drafter_repo"),
        }
        self.check_drafter_files()?;
        let dense = self.str("prepare", "dense").unwrap_or("fp8");
        let serve_dense = self.str("serve", "qwen4_dense_precision").unwrap_or("fp8");
        if family == "qwen4" {
            if dense != serve_dense {
                bail!("recipe {n}: prepare.dense is {dense} but serve.qwen4_dense_precision is {serve_dense}; they must match");
            }
            if dense != "fp8" && checkpoint != "qwen4" {
                bail!("recipe {n}: prepare.dense {dense} is for prepare.checkpoint qwen4 only");
            }
        } else {
            if dense != "fp8" {
                bail!("recipe {n}: prepare.dense {dense} is for qwen4 only");
            }
            if self.get("serve", "qwen4_dense_precision").is_some() {
                bail!("recipe {n}: serve.qwen4_dense_precision is for qwen4 only");
            }
        }
        Ok(())
    }
}

/// Merges a chain of recipe files, root first, into one [`Resolved`].
pub fn merge(chain: &[&RecipeFile]) -> Result<Resolved> {
    let last = chain.last().ok_or_else(|| anyhow!("empty recipe chain"))?;
    let mut tables: BTreeMap<String, BTreeMap<String, (Value, Origin)>> = BTreeMap::new();
    for (i, file) in chain.iter().enumerate() {
        let is_last = i + 1 == chain.len();
        for (section, inner) in &file.table {
            let inner = inner.as_table().expect("checked layout");
            let t = tables.entry(section.clone()).or_default();
            for (key, value) in inner {
                if section == "recipe" && (key == "name" || key == "extends") && !is_last {
                    continue;
                }
                if value.as_str() == Some(UNSET) {
                    t.remove(key);
                } else {
                    let origin = Origin::Recipe { name: file.name.clone(), from: file.from.clone() };
                    t.insert(key.clone(), (value.clone(), origin));
                }
            }
        }
    }
    Ok(Resolved { name: last.name.clone(), shown: last.name.clone(), chain: chain.iter().map(|f| f.name.clone()).collect(), tables })
}

/// The stage each table belongs to, for `diff` and fingerprints.
pub fn stage_of(section: &str) -> &'static str {
    match section {
        "model" | "build" => "build",
        "prepare" => "prepare",
        "serve" => "start",
        "requires" => "host",
        _ => "recipe",
    }
}

/// Whether the value of this setting is a secret, which no output shows.
pub fn is_secret(section: &str, key: &str) -> bool {
    section == "serve" && crate::native::SECRET_SETTINGS.contains(&key)
}

/// The value as an output may show it.
pub fn shown_value(section: &str, key: &str, v: &Value) -> Value {
    if is_secret(section, key) { crate::report::HIDDEN.into() } else { v.clone() }
}

/// A recipe file's table as an output may show it. None: it holds no secret, so the file's own text can be shown.
pub fn shown_table(table: &Table) -> Option<Table> {
    let mut t = table.clone();
    let mut any = false;
    for (section, keys) in t.iter_mut() {
        for (k, v) in keys.as_table_mut().into_iter().flatten().filter(|(k, _)| is_secret(section, k)) {
            *v = shown_value(section, k, v);
            any = true;
        }
    }
    any.then_some(t)
}

/// Renders a value as TOML text (`8`, `true`, `"text"`).
pub fn value_text(v: &Value) -> String {
    match v {
        Value::String(s) => format!("{s:?}"),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(text: &str) -> RecipeFile {
        RecipeFile::parse(text, "test", None).unwrap()
    }

    #[test]
    fn a_syntax_error_names_the_line() {
        for line in ["model = zebra", "model = \"zebra", "model = \"x\" zebra", "model zebra", "model = \"\\zebra\"", "model = [zebra", "model = 9f3e07zebra", "model = 0x9g07zebra", "model = 1e5zebra", "model = 1979-05-27zebra"] {
            let e = RecipeFile::parse(&format!("[recipe]\nname = \"a\"\n[serve]\n{line}\n"), "a.toml", None).unwrap_err().to_string();
            assert!(e.starts_with("a.toml: line 4: ") && !e.contains("zebra") && !e.contains("9f3e") && !e.contains('\n'), "{line}: {e}");
        }
        let mut r = crate::store::Store::load(None).unwrap().resolve("qwen4").unwrap();
        for set in ["model=[\"zebra\"]", "serve.model={ a = \"zebra\" }", "modle=[\"zebra\"]"] {
            let e = r.set(set).unwrap_err().to_string();
            assert!(!e.contains("zebra"), "{e}");
        }
    }

    const BASE: &str = r#"
[recipe]
name = "base"
description = "the base"
[model]
family = "qwen4"
repo = "org/model"
revision = "0123456789abcdef0123456789abcdef01234567"
[prepare]
checkpoint = "qwen4"
dense = "fp8"
[serve]
lanes = 8
port = 8100
copy = true
"#;

    #[test]
    fn child_keys_replace_and_unset_removes() {
        let base = file(BASE);
        let child = file("[recipe]\nname = \"child\"\nextends = \"base\"\n[serve]\nlanes = 4\ncopy = \"unset\"\n");
        let r = merge(&[&base, &child]).unwrap();
        assert_eq!(r.name, "child");
        assert_eq!(r.chain, vec!["base", "child"]);
        assert_eq!(r.get("serve", "lanes"), Some(&Value::Integer(4)));
        assert_eq!(r.get("serve", "port"), Some(&Value::Integer(8100)));
        assert_eq!(r.get("serve", "copy"), None);
        assert_eq!(r.str("recipe", "name"), Some("child"));
        assert_eq!(r.str("recipe", "extends"), Some("base"));
        let (_, o) = &r.tables["serve"]["lanes"];
        assert_eq!(o, &Origin::Recipe { name: "child".into(), from: "test".into() });
        let (_, o) = &r.tables["serve"]["port"];
        assert_eq!(o, &Origin::Recipe { name: "base".into(), from: "test".into() });
        r.check_cross().unwrap();
    }

    #[test]
    fn layout_errors_name_the_key() {
        let e = |t: &str| RecipeFile::parse(t, "f", None).unwrap_err().to_string();
        assert!(e("[recipe]\nname = \"a\"\n[servve]\nx = 1\n").contains("unknown table [servve]"));
        assert!(e("[recipe]\nname = \"a\"\n[model]\nfamly = \"qwen4\"\n").contains("unknown key model.famly"));
        assert!(e("[recipe]\nname = \"a\"\n[model]\nfamily = \"qwen5\"\n").contains("not one of qwen4, qwen38"));
        assert!(e("[recipe]\nname = \"a\"\n[model]\nrevision = \"abc\"\n").contains("40-character"));
        assert!(e("[recipe]\nname = \"a\"\n[serve]\nx = [1]\n").contains("nested tables and arrays"));
        assert!(e("[recipe]\nname = \"A\"\n").contains("lowercase"));
        assert!(e("[model]\nfamily = \"qwen4\"\n").contains("recipe.name is missing"));
        assert!(e("[recipe]\nname = \"a\"\nextends = \"unset\"\n").contains("cannot be \"unset\""));
        let wrong = RecipeFile::parse("[recipe]\nname = \"a\"\n", "f", Some("b")).unwrap_err().to_string();
        assert!(wrong.contains("named b.toml"));
    }

    #[test]
    fn set_reads_toml_values_and_defaults_to_serve() {
        let mut r = merge(&[&file(BASE)]).unwrap();
        r.set("lanes=2").unwrap();
        r.set("serve.lane_cap=off").unwrap();
        r.set("prepare.out=/data/w").unwrap();
        r.set("copy=unset").unwrap();
        assert_eq!(r.get("serve", "lanes"), Some(&Value::Integer(2)));
        assert_eq!(r.str("serve", "lane_cap"), Some("off"));
        assert_eq!(r.str("prepare", "out"), Some("/data/w"));
        assert_eq!(r.get("serve", "copy"), None);
        assert_eq!(r.tables["serve"]["lanes"].1, Origin::Set);
        assert!(r.set("recipe.name=x").is_err());
        assert!(r.set("model.family=qwen5").is_err());
        assert!(r.set("lanes").is_err());
    }

    #[test]
    fn cross_checks() {
        let mut r = merge(&[&file(BASE)]).unwrap();
        r.set("prepare.dense=bf16").unwrap();
        assert!(r.check_cross().unwrap_err().to_string().contains("must match"));
        r.set("serve.qwen4_dense_precision=bf16").unwrap();
        r.check_cross().unwrap();
        r.set("prepare.checkpoint=qwen4-fp4local").unwrap();
        assert!(r.check_cross().unwrap_err().to_string().contains("prepare.checkpoint qwen4 only"));
        r.set("prepare.checkpoint=fp4local").unwrap();
        assert!(r.check_cross().unwrap_err().to_string().contains("does not fit"));
    }

    #[test]
    fn a_drafter_is_named_in_full_and_only_for_muse() {
        const REV: &str = "89abcdef0123456789abcdef0123456789abcdef";
        let muse = BASE.replace("\"qwen4\"", "\"muse\"").replace("dense = \"fp8\"\n", "");
        let r = |set: &[&str]| {
            let mut r = merge(&[&file(&muse)]).unwrap();
            set.iter().for_each(|s| r.set(s).unwrap());
            r
        };
        let (repo, rev) = ("model.drafter_repo=org/drafter", format!("model.drafter_revision=\"{REV}\""));
        let rev = rev.as_str();
        let whole = r(&[repo, rev]);
        whole.check_cross().unwrap();
        assert_eq!(whole.drafter(), Some(("org/drafter".to_string(), REV.to_string())));
        assert_eq!(r(&[]).drafter(), None);
        let err = |r: Resolved| r.check_cross().unwrap_err().to_string();
        assert!(err(r(&[])).contains("muse needs its drafter"));
        assert!(err(r(&[repo])).ends_with("model.drafter_repo needs model.drafter_revision"));
        assert!(err(r(&[rev])).ends_with("model.drafter_revision needs model.drafter_repo"));
        assert!(merge(&[&file(&muse)]).unwrap().set("model.drafter_revision=main").is_err(), "a branch is no revision");
        for (family, checkpoint) in [("qwen4", "qwen4"), ("qwen38", "fp4local")] {
            let own = [format!("model.family={family}"), format!("prepare.checkpoint={checkpoint}")];
            let own = [own[0].as_str(), own[1].as_str()];
            r(&own).check_cross().unwrap();
            for d in [&[repo][..], &[rev], &[repo, rev]] {
                assert!(err(r(&[&own, d].concat())).ends_with("are for muse only"), "{family} {d:?}");
            }
        }
        for checkpoint in ["qwen4", "fp4local"] {
            assert!(err(r(&[&format!("prepare.checkpoint={checkpoint}")])).contains("does not fit model.family muse"));
        }
        // Another drafter asks for a new preparation, and for nothing else.
        let other = r(&[repo, &rev.replace("89ab", "ffff")]);
        for (stage, same) in [("build", true), ("prepare", false), ("start", true)] {
            assert_eq!(crate::lock::fingerprint(&whole, stage, &[]) == crate::lock::fingerprint(&other, stage, &[]), same, "{stage}");
        }
    }

    #[test]
    fn a_recipe_accepts_its_revision_group() {
        let mut r = merge(&[&file(BASE)]).unwrap();
        // A revision of no group: only itself.
        assert_eq!(r.accepted_revisions(), [("org/model".to_string(), "0123456789abcdef0123456789abcdef01234567".to_string())]);
        assert!(!r.accepts_revision("") && !r.accepts_revision("8e5a3e908c39c939720386f56dccabdcc4da79d1"));
        // Either member of a group accepts the other, whichever one the recipe names.
        let [new, old] = REVISION_GROUPS[2] else { panic!("two Qwen4 NVFP4 revisions") };
        for (own, other) in [(new, old), (old, new)] {
            r.set(&format!("model.repo={}", own.0)).unwrap();
            r.set(&format!("model.revision=\"{}\"", own.1)).unwrap();
            let want = [own, other].map(|(p, v)| (p.to_string(), v.to_string()));
            assert_eq!(r.accepted_revisions(), want);
            assert!(r.accepts_revision(own.1) && r.accepts_revision(other.1));
            assert!(!r.accepts_revision(REVISION_GROUPS[0][0].1), "another checkpoint's revision");
        }
    }

    /// The groups are the lists tools/prepare-weights.sh accepts, in the same order.
    #[test]
    fn the_prepare_script_accepts_the_same_revisions() {
        let sh = include_str!("../../../tools/prepare-weights.sh");
        let body = sh.split("checkpoint_revs() {").nth(1).unwrap().split("\n}").next().unwrap();
        let mut listed: Vec<(&str, &str)> = body
            .split("echo \"")
            .skip(1)
            .map(|l| l.split('"').next().unwrap().split_once(' ').unwrap())
            .map(|(rev, repo)| (repo, rev))
            .collect();
        // Muse's drafter is no checkpoint of its own there: the script names it beside Muse.
        let line = sh.lines().map(str::trim).find(|l| l.starts_with("DREV=") && !l.starts_with("DREV=\"")).unwrap();
        let word = |k: &str| line.split_whitespace().find_map(|w| w.strip_prefix(k)).unwrap();
        listed.push((word("DREPO="), word("DREV=")));
        assert_eq!(listed, REVISION_GROUPS.concat());
    }
}
