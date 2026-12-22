//! The lock file: a resolved recipe and the fingerprints of its three stages, so a run can be repeated and a
//! stale stage named. `dgxer recipe lock` writes it; later steps of `dgxer build / prepare / start` add the
//! artifact hashes they produce.
//!
//! A stage fingerprint is the SHA-256 of a canonical text: one `section.key = value` line per resolved key of the
//! tables that stage reads, sorted, then the stage's extra inputs. `build` reads `[model].family` and `[build]`;
//! `prepare` reads `[model]` and `[prepare]`; `start` reads `[serve]`.

use crate::recipe::{Resolved, revision_group, value_text};
use crate::sha256::sha256_hex;
use anyhow::Result;
use toml::{Table, Value};

/// The lock layout version.
pub const LOCK_VERSION: i64 = 1;

/// Canonical text of the keys a stage reads.
pub fn stage_text(r: &Resolved, stage: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    let oldest = r.str("model", "revision").and_then(revision_group).and_then(|g| g.last()).copied();
    for (section, keys) in &r.tables {
        let take = match stage {
            "build" => section == "build" || section == "model",
            "prepare" => section == "model" || section == "prepare",
            "start" => section == "serve",
            _ => false,
        };
        if !take {
            continue;
        }
        for (k, (v, _)) in keys {
            if stage == "build" && section == "model" && k != "family" {
                continue;
            }
            // Revisions that stand in for each other give one text, the oldest one's, so moving a recipe to a newer
            // one of them does not mark its prepared weights as stale.
            if let (true, Some((repo, rev))) = (section == "model", oldest)
                && let Some(old) = [("repo", repo), ("revision", rev)].iter().find(|(n, _)| n == k).map(|(_, v)| v)
            {
                lines.push(format!("{section}.{k} = {old:?}"));
                continue;
            }
            lines.push(format!("{section}.{k} = {}", value_text(v)));
        }
    }
    lines.sort();
    lines.join("\n") + "\n"
}

/// The fingerprint of `stage`: SHA-256 of its canonical text and its extra inputs (`name = value` lines, for
/// example the source commit).
pub fn fingerprint(r: &Resolved, stage: &str, inputs: &[(&str, &str)]) -> String {
    let mut text = stage_text(r, stage);
    for (k, v) in inputs {
        text.push_str(&format!("input.{k} = {v:?}\n"));
    }
    sha256_hex(text.as_bytes())
}

/// Facts about the run that are not in the recipe. Empty fields are left out of the lock.
#[derive(Debug, Clone, Default)]
pub struct Inputs {
    pub source_commit: String,
    pub serve_bin_sha256: String,
    pub pack_sha256: String,
}

/// The lock file's text.
pub fn lock_text(r: &Resolved, inputs: &Inputs) -> Result<String> {
    let mut lock = Table::new();
    let mut head = Table::new();
    head.insert("version".into(), Value::Integer(LOCK_VERSION));
    head.insert("recipe".into(), Value::String(r.name.clone()));
    head.insert("chain".into(), Value::Array(r.chain.iter().map(|c| Value::String(c.clone())).collect()));
    lock.insert("lock".into(), Value::Table(head));

    let src: Vec<(&str, &str)> = if inputs.source_commit.is_empty() { vec![] } else { vec![("source_commit", inputs.source_commit.as_str())] };
    let mut fp = Table::new();
    fp.insert("build".into(), Value::String(fingerprint(r, "build", &src)));
    fp.insert("prepare".into(), Value::String(fingerprint(r, "prepare", &[])));
    fp.insert("start".into(), Value::String(fingerprint(r, "start", &[])));
    lock.insert("fingerprints".into(), Value::Table(fp));

    let mut art = Table::new();
    for (k, v) in [
        ("source_commit", &inputs.source_commit),
        ("serve_bin_sha256", &inputs.serve_bin_sha256),
        ("pack_sha256", &inputs.pack_sha256),
    ] {
        if !v.is_empty() {
            art.insert(k.into(), Value::String(v.clone()));
        }
    }
    if !art.is_empty() {
        lock.insert("artifacts".into(), Value::Table(art));
    }

    let mut resolved = Table::new();
    for (section, keys) in &r.tables {
        if section == "recipe" {
            continue;
        }
        let t: Table = keys.iter().map(|(k, (v, _))| (k.clone(), v.clone())).collect();
        resolved.insert(section.clone(), Value::Table(t));
    }
    lock.insert("resolved".into(), Value::Table(resolved));
    Ok(format!("# dgxer recipe lock: recipe {}. Written by dgxer; do not edit.\n{}", r.name, toml::to_string(&lock)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Store;

    #[test]
    fn fingerprints_follow_their_stage_only() {
        let s = Store::load(None).unwrap();
        let a = s.resolve("qwen4").unwrap();
        let mut b = a.clone();
        b.set("serve.lanes=4").unwrap();
        assert_eq!(fingerprint(&a, "build", &[]), fingerprint(&b, "build", &[]));
        assert_eq!(fingerprint(&a, "prepare", &[]), fingerprint(&b, "prepare", &[]));
        assert_ne!(fingerprint(&a, "start", &[]), fingerprint(&b, "start", &[]));
        let bf = s.resolve("qwen4-bf16").unwrap();
        assert_eq!(fingerprint(&a, "build", &[]), fingerprint(&bf, "build", &[]), "same family, same build");
        assert_ne!(fingerprint(&a, "prepare", &[]), fingerprint(&bf, "prepare", &[]));
        assert_ne!(fingerprint(&a, "build", &[("source_commit", "x")]), fingerprint(&a, "build", &[]));
    }

    /// A recipe moved to a newer revision of the same group keeps its prepare fingerprint; the lock still records the
    /// revision itself.
    #[test]
    fn a_newer_accepted_revision_keeps_the_prepare_fingerprint() {
        let s = Store::load(None).unwrap();
        let new = s.resolve("qwen4").unwrap();
        let mut old = new.clone();
        old.set("model.repo=nvidia/Qwen4-35B-NVFP4").unwrap();
        old.set("model.revision=8e5a3e908c39c939720386f56dccabdcc4da79d1").unwrap();
        assert_ne!(new.str("model", "revision"), old.str("model", "revision"));
        assert_eq!(fingerprint(&new, "prepare", &[]), fingerprint(&old, "prepare", &[]));
        assert!(stage_text(&new, "prepare").contains("model.revision = \"8e5a3e908c39c939720386f56dccabdcc4da79d1\"\n"));
        assert!(lock_text(&new, &Inputs::default()).unwrap().contains("00b1f612ea8c24739c2fc38d010d92ce54349e22"));
        let mut other = new.clone();
        other.set(&format!("model.revision=\"{}\"", "1".repeat(40))).unwrap();
        assert_ne!(fingerprint(&new, "prepare", &[]), fingerprint(&other, "prepare", &[]));
    }

    #[test]
    fn lock_round_trips_as_toml() {
        let s = Store::load(None).unwrap();
        let r = s.resolve("qwen4-bf16").unwrap();
        let t = lock_text(&r, &Inputs { source_commit: "abc".into(), ..Default::default() }).unwrap();
        let parsed: Table = t.parse().unwrap();
        assert_eq!(parsed["lock"]["recipe"].as_str(), Some("qwen4-bf16"));
        assert_eq!(parsed["lock"]["chain"].as_array().unwrap().len(), 2);
        assert_eq!(parsed["resolved"]["prepare"]["dense"].as_str(), Some("bf16"));
        assert_eq!(parsed["artifacts"]["source_commit"].as_str(), Some("abc"));
        assert_eq!(parsed["fingerprints"]["start"].as_str().unwrap().len(), 64);
        assert!(parsed["artifacts"].get("pack_sha256").is_none());
    }
}
