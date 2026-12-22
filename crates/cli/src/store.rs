//! Where recipes come from: the built-in set compiled into `dgxer`, and the user's recipe directory
//! `${XDG_CONFIG_HOME:-~/.config}/dgxer/recipes/`. A user recipe with a built-in's name shadows the built-in.

use crate::recipe::{RecipeFile, Resolved, merge};
use anyhow::{Context, Result, anyhow, bail};
use std::path::{Path, PathBuf};

/// The built-in recipes: (name, file text). The files live in the repository's `recipes/` directory.
pub const BUILTIN: &[(&str, &str)] = &[
    ("qwen4", include_str!("../../../recipes/qwen4.toml")),
    ("qwen38", include_str!("../../../recipes/qwen38.toml")),
    ("qwen4-1m", include_str!("../../../recipes/qwen4-1m.toml")),
    ("qwen4-bf16", include_str!("../../../recipes/qwen4-bf16.toml")),
    ("qwen4-fp4local", include_str!("../../../recipes/qwen4-fp4local.toml")),
    ("qwen38-nvfp4", include_str!("../../../recipes/qwen38-nvfp4.toml")),
];

/// The recipe used when none is named.
pub const DEFAULT_RECIPE: &str = "qwen4";

/// The user's recipe directory: `$XDG_CONFIG_HOME/dgxer/recipes`, else `$HOME/.config/dgxer/recipes`.
pub fn user_dir() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|h| PathBuf::from(h).join(".config")))?;
    Some(base.join("dgxer").join("recipes"))
}

/// The `*.toml` files in `dir`, sorted.
fn toml_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "toml"))
        .collect();
    paths.sort();
    Ok(paths)
}

/// One listed recipe.
#[derive(Debug, Clone)]
pub struct Entry {
    pub file: RecipeFile,
    /// The recipe shadows a built-in of the same name.
    pub shadows_builtin: bool,
}

/// Every recipe that can be named: built-ins first, then user recipes, which replace a built-in of the same name.
#[derive(Debug, Clone)]
pub struct Store {
    pub entries: Vec<Entry>,
}

impl Store {
    /// Loads the built-ins and the recipes in `user` (a missing directory holds none). Every `*.toml` file there
    /// must parse and be named after its recipe.
    pub fn load(user: Option<&Path>) -> Result<Store> {
        let builtin: Vec<(String, String)> = BUILTIN.iter().map(|(n, t)| (n.to_string(), t.to_string())).collect();
        Self::load_with(&builtin, user)
    }

    /// As [`load`](Self::load), with the built-ins read from another source tree's `recipes/` directory instead of
    /// the ones compiled in (`dgxer update` compares two installed releases).
    pub fn load_tree(recipes: &Path, user: Option<&Path>) -> Result<Store> {
        let mut builtin = Vec::new();
        for p in toml_files(recipes)? {
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
            builtin.push((stem, std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?));
        }
        if builtin.is_empty() {
            bail!("{} holds no recipe", recipes.display());
        }
        Self::load_with(&builtin, user)
    }

    fn load_with(builtin: &[(String, String)], user: Option<&Path>) -> Result<Store> {
        let mut entries: Vec<Entry> = Vec::new();
        for (name, text) in builtin {
            let f = RecipeFile::parse(text, "built-in", Some(name))?;
            entries.push(Entry { file: f, shadows_builtin: false });
        }
        if let Some(dir) = user
            && dir.is_dir()
        {
            for p in toml_files(dir)? {
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
                let text = std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
                let f = RecipeFile::parse(&text, &p.display().to_string(), Some(&stem))?;
                if let Some(i) = entries.iter().position(|e| e.file.name == f.name) {
                    entries[i] = Entry { file: f, shadows_builtin: true };
                } else {
                    entries.push(Entry { file: f, shadows_builtin: false });
                }
            }
        }
        Ok(Store { entries })
    }

    pub fn find(&self, name: &str) -> Option<&RecipeFile> {
        self.entries.iter().find(|e| e.file.name == name).map(|e| &e.file)
    }

    /// Resolves recipe `name`: follows `extends` to the root, then merges root first.
    pub fn resolve(&self, name: &str) -> Result<Resolved> {
        let first = self.find(name).ok_or_else(|| anyhow!("no recipe named {name} (dgxer recipe list shows them)"))?;
        self.resolve_file(first)
    }

    /// Resolves a recipe file that may not be in the store (`dgxer recipe validate FILE`); its parents come from
    /// the store.
    pub fn resolve_file(&self, file: &RecipeFile) -> Result<Resolved> {
        let mut chain: Vec<&RecipeFile> = vec![file];
        let mut cur = file;
        while let Some(parent) = cur.extends() {
            if chain.iter().any(|f| f.name == parent) {
                let names: Vec<&str> = chain.iter().rev().map(|f| f.name.as_str()).collect();
                bail!("recipe {}: extends cycle: {} -> {parent}", file.name, names.join(" -> "));
            }
            cur = self.find(parent).ok_or_else(|| anyhow!("recipe {}: extends {parent}, which does not exist", cur.name))?;
            chain.push(cur);
        }
        chain.reverse();
        merge(&chain)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_parse_resolve_and_cross_check() {
        let s = Store::load(None).unwrap();
        for (name, _) in BUILTIN {
            let r = s.resolve(name).unwrap();
            r.check_cross().unwrap();
            assert_eq!(&r.name, name);
        }
        let bf = s.resolve("qwen4-bf16").unwrap();
        assert!(bf.experimental());
        assert_eq!(bf.chain, vec!["qwen4", "qwen4-bf16"]);
        assert_eq!(bf.str("prepare", "dense"), Some("bf16"));
        assert!(!s.resolve("qwen4").unwrap().experimental());
    }

    /// qwen4-1m is qwen4 with three serve settings changed: the same weights directory, checkpoint and build.
    #[test]
    fn the_1m_recipe_changes_three_serve_settings_only() {
        let s = Store::load(None).unwrap();
        let (base, long) = (s.resolve("qwen4").unwrap(), s.resolve("qwen4-1m").unwrap());
        for (k, v) in [("max_model_len", 1_048_576), ("kv_tokens", 1_200_000), ("prefill_quantum_ms", 500)] {
            assert_eq!(long.get("serve", k), Some(&toml::Value::Integer(v)), "{k}");
        }
        // The default recipe leaves the pacing off, and its context is unchanged.
        assert_eq!(base.get("serve", "prefill_quantum_ms"), None);
        assert_eq!(base.get("serve", "max_model_len"), Some(&toml::Value::Integer(262_144)));
        let own = toml::from_str::<toml::Table>(BUILTIN.iter().find(|b| b.0 == "qwen4-1m").unwrap().1).unwrap();
        assert_eq!(own.keys().collect::<Vec<_>>(), ["recipe", "serve"]);
        assert_eq!(own["serve"].as_table().unwrap().len(), 3);
    }

    /// The second checkpoint of each model changes the checkpoint and its weights directory only: the same build and
    /// the same serve settings. Every built-in recipe names the newest revision of its group.
    #[test]
    fn the_second_checkpoints_change_only_the_checkpoint() {
        let s = Store::load(None).unwrap();
        for (name, base) in [("qwen4-fp4local", "qwen4"), ("qwen38-nvfp4", "qwen38")] {
            let (r, b) = (s.resolve(name).unwrap(), s.resolve(base).unwrap());
            assert_eq!(r.serve(), b.serve(), "{name}: serve settings");
            assert_eq!(r.family().unwrap(), b.family().unwrap());
            for k in ["checkpoint", "out"] {
                assert_ne!(r.str("prepare", k), b.str("prepare", k), "{name}: prepare.{k}");
            }
            assert!(!r.accepts_revision(b.str("model", "revision").unwrap()));
        }
        for (name, _) in BUILTIN {
            let r = s.resolve(name).unwrap();
            let own = (r.str("model", "repo").unwrap(), r.str("model", "revision").unwrap());
            assert_eq!(crate::recipe::revision_group(own.1).unwrap()[0], own, "{name}");
        }
    }

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dgxer-store-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn user_recipes_shadow_and_extend() {
        let d = scratch("shadow");
        std::fs::write(d.join("qwen38.toml"), BUILTIN[1].1.replace("max_model_len = 262144", "max_model_len = 131072")).unwrap();
        std::fs::write(d.join("long.toml"), "[recipe]\nname = \"long\"\nextends = \"qwen4\"\n[serve]\nkv_tokens = 1200000\n").unwrap();
        let s = Store::load(Some(&d)).unwrap();
        let e = s.entries.iter().find(|e| e.file.name == "qwen38").unwrap();
        assert!(e.shadows_builtin);
        assert_eq!(s.resolve("qwen38").unwrap().get("serve", "max_model_len"), Some(&toml::Value::Integer(131072)));
        let long = s.resolve("long").unwrap();
        assert_eq!(long.get("serve", "kv_tokens"), Some(&toml::Value::Integer(1_200_000)));
        assert_eq!(long.str("model", "family"), Some("qwen4"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn cycles_and_missing_parents_are_errors() {
        let d = scratch("cycle");
        std::fs::write(d.join("a.toml"), "[recipe]\nname = \"a\"\nextends = \"b\"\n").unwrap();
        std::fs::write(d.join("b.toml"), "[recipe]\nname = \"b\"\nextends = \"a\"\n").unwrap();
        std::fs::write(d.join("c.toml"), "[recipe]\nname = \"c\"\nextends = \"nope\"\n").unwrap();
        let s = Store::load(Some(&d)).unwrap();
        assert!(s.resolve("a").unwrap_err().to_string().contains("extends cycle"));
        assert!(s.resolve("c").unwrap_err().to_string().contains("does not exist"));
        assert!(s.resolve("zzz").unwrap_err().to_string().contains("no recipe named zzz"));
        let _ = std::fs::remove_dir_all(&d);
    }
}
