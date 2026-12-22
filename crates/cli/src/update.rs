//! `dgxer update`: the pieces that need no process, network or install. The command itself
//! (main.rs, update_cmd) runs git and the installer.
//!
//! An install made by install.sh looks like this:
//! - `PREFIX/share/dgxer/versions/<tag>/`: one release, with `src/` (its source tree) and one directory per model,
//!   `<model>/bin/` plus `<model>/COMPLETE`;
//! - `PREFIX/share/dgxer/current` and `previous`: symlinks to `versions/<tag>`;
//! - `PREFIX/bin/<name>[-<model>]`: symlinks into `current`.
//!
//! An update runs the published installer: install.sh from the repository's main branch, which pins every published
//! release tag. A tagged tree's own install.sh cannot pin its own tag (its commit is not known until it is tagged), so
//! the target release's copy would refuse it. The installer builds the new release beside the old one and switches
//! `current` only after the build succeeds; `--rollback` switches back without a rebuild.

use crate::lock;
use crate::store::Store;
use anyhow::{Result, anyhow, bail};
use std::path::{Path, PathBuf};

/// install.sh's default repository; `DGXER_REPO_URL` replaces it, for both.
pub const REPO_URL_DEFAULT: &str = "https://github.com/salient-data/dgxer.git";

/// The models install.sh builds, in its order (the first one held is the default).
pub const MODELS: &[&str] = &["qwen4", "qwen38"];

/// What is installed under one prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Install {
    pub prefix: PathBuf,
    /// `PREFIX/share/dgxer`.
    pub share: PathBuf,
    /// The tag `current` points to.
    pub current: String,
    /// The tag `previous` points to, if any.
    pub previous: Option<String>,
    /// The models the current release holds (a `COMPLETE` file each).
    pub models: Vec<String>,
}

/// The prefix of an installed dgxer binary: `exe` as the kernel reports it (symlinks resolved), when it lies at
/// `PREFIX/share/dgxer/versions/<tag>/<model>/bin/<name>`.
pub fn prefix_of_exe(exe: &Path) -> Option<PathBuf> {
    let parts: Vec<&std::ffi::OsStr> = exe.iter().collect();
    let n = parts.len();
    if n < 8 || parts[n - 2] != "bin" || parts[n - 5] != "versions" || parts[n - 6] != "dgxer" || parts[n - 7] != "share" {
        return None;
    }
    if !MODELS.iter().any(|m| parts[n - 3] == *m) {
        return None;
    }
    Some(parts[..n - 7].iter().collect())
}

/// The tag a `current`/`previous` link names: its target is `versions/<tag>`.
fn link_tag(link: &Path) -> Option<String> {
    let t = std::fs::read_link(link).ok()?;
    let t = t.to_str()?;
    t.strip_prefix("versions/").filter(|s| !s.is_empty() && !s.contains('/')).map(String::from)
}

/// Reads the install under `prefix`.
pub fn read_install(prefix: &Path) -> Result<Install> {
    let share = prefix.join("share/dgxer");
    let current = link_tag(&share.join("current")).ok_or_else(|| {
        anyhow!("{} names no installed release: install.sh installs dgxer there (or pass the --prefix it used)", share.join("current").display())
    })?;
    let vdir = share.join("versions").join(&current);
    let models: Vec<String> = MODELS.iter().filter(|m| vdir.join(m).join("COMPLETE").is_file()).map(|m| m.to_string()).collect();
    if models.is_empty() {
        bail!("{} holds no built model", vdir.display());
    }
    Ok(Install { prefix: prefix.to_path_buf(), share: share.clone(), current, previous: link_tag(&share.join("previous")), models })
}

impl Install {
    /// A release's source tree.
    pub fn src(&self, tag: &str) -> PathBuf {
        self.share.join("versions").join(tag).join("src")
    }
    /// install.sh's --model value for the models the current release holds.
    pub fn model_arg(&self) -> &'static str {
        match (self.models.iter().any(|m| m == "qwen4"), self.models.iter().any(|m| m == "qwen38")) {
            (true, true) => "both",
            (false, true) => "qwen38",
            _ => "qwen4",
        }
    }
    /// The dgxer binary the current release links as PREFIX/bin/dgxer.
    pub fn dgxer_bin(&self) -> PathBuf {
        self.prefix.join("bin/dgxer")
    }
}

/// A release tag's version: `vX.Y` or `vX.Y.Z`.
pub fn version_key(tag: &str) -> Option<(u64, u64, u64)> {
    let v: Vec<&str> = tag.strip_prefix('v')?.split('.').collect();
    let num = |s: &str| (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.parse::<u64>().ok()).flatten();
    match v.as_slice() {
        [a, b] => Some((num(a)?, num(b)?, 0)),
        [a, b, c] => Some((num(a)?, num(b)?, num(c)?)),
        _ => None,
    }
}

/// The release tags in `git ls-remote --tags` output, with the commit each points to (the peeled `^{}` line for an
/// annotated tag), newest first.
pub fn release_tags(ls_remote: &str) -> Vec<(String, String)> {
    let mut tags: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    let mut peeled: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    for line in ls_remote.lines() {
        let Some((sha, r)) = line.split_once('\t') else { continue };
        let Some(name) = r.strip_prefix("refs/tags/") else { continue };
        match name.strip_suffix("^{}") {
            Some(n) => peeled.insert(n.to_string(), sha.to_string()),
            None => tags.insert(name.to_string(), sha.to_string()),
        };
    }
    let mut v: Vec<(String, String)> = tags
        .into_iter()
        .filter(|(n, _)| version_key(n).is_some())
        .map(|(n, s)| {
            let c = peeled.get(&n).cloned().unwrap_or(s);
            (n, c)
        })
        .collect();
    v.sort_by_key(|(n, _)| std::cmp::Reverse(version_key(n)));
    v
}

/// The commit install.sh's `pinned_sha` lists for `tag`, read from the script's text.
pub fn installer_pin(install_sh: &str, tag: &str) -> Option<String> {
    let body = install_sh.split("pinned_sha() {").nth(1)?.split("\n}").next()?;
    body.lines().find_map(|l| {
        let (t, rest) = l.trim().split_once(") echo ")?;
        let sha = rest.trim_end_matches(";;").trim();
        (t == tag && sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit())).then(|| sha.to_string())
    })
}

/// install.sh's `default_version` (the newest release it installs by default), read from its text.
pub fn installer_default(install_sh: &str) -> Option<String> {
    let l = install_sh.lines().find(|l| l.trim_start().starts_with("default_version()"))?;
    let v = l.split("echo ").nth(1)?.split(';').next()?.trim();
    version_key(v).map(|_| v.to_string())
}

/// One line on where the published installer's commit stands relative to `tag`'s release: the commit right after
/// the tag that pins it (its parent is the tagged commit), a later release's, or neither. Informational only.
pub fn installer_position(install_sh: &str, main_parent: Option<&str>, tag: &str, tag_commit: &str) -> String {
    if main_parent == Some(tag_commit) {
        return format!("the installer's commit is {tag}'s pin commit (its parent is the {tag} tag)");
    }
    match installer_default(install_sh) {
        Some(d) if version_key(&d) > version_key(tag) => format!("the installer's commit belongs to a later release ({d})"),
        Some(d) => format!("note: the installer's commit is neither {tag}'s pin commit nor a later release's (its default is {d}); it pins {tag}, so the update goes ahead"),
        None => format!("note: the installer names no default release; it pins {tag}, so the update goes ahead"),
    }
}

/// The NO-BUILDS flag `dgxer update` honours: `${XDG_STATE_HOME:-~/.local/state}/dgxer/NO-BUILDS`. While it exists,
/// update builds nothing (another job on the machine is being measured and needs the CPU and memory bandwidth).
pub fn no_builds_flag(env: &dyn Fn(&str) -> Option<String>) -> Result<PathBuf> {
    let base = match env("XDG_STATE_HOME").filter(|v| v.starts_with('/')) {
        Some(d) => PathBuf::from(d),
        None => PathBuf::from(env("HOME").filter(|h| !h.is_empty()).ok_or_else(|| anyhow!("HOME is not set"))?).join(".local/state"),
    };
    Ok(base.join("dgxer/NO-BUILDS"))
}

/// The installer's arguments for an update to `tag`.
pub fn installer_args(inst: &Install, tag: &str, yes: bool, dry_run: bool) -> Vec<String> {
    let mut a = vec!["--version".to_string(), tag.to_string(), "--prefix".into(), inst.prefix.display().to_string(), "--model".into(), inst.model_arg().into()];
    if yes {
        a.push("--yes".into());
    }
    if dry_run {
        a.push("--dry-run".into());
    }
    a
}

/// The recipes whose build or prepare fingerprint (lock.rs) differs between two source trees: lines of
/// `<recipe>: <stage>[, <stage>]`, or `<recipe>: could not compare (...)`. A recipe in only one tree is listed as
/// new or gone. `user` is the user's recipe directory, read on both sides.
pub fn compare_trees(old: &Path, new: &Path, user: Option<&Path>) -> Result<Vec<String>> {
    let a = Store::load_tree(&old.join("recipes"), user).map_err(|e| anyhow!("the old release's recipes: {e:#}"))?;
    let b = Store::load_tree(&new.join("recipes"), user).map_err(|e| anyhow!("the new release's recipes: {e:#}"))?;
    let mut names: Vec<String> = a.entries.iter().chain(&b.entries).map(|e| e.file.name.clone()).collect();
    names.sort();
    names.dedup();
    let mut out = Vec::new();
    for n in names {
        match (a.find(&n).is_some(), b.find(&n).is_some()) {
            (false, true) => out.push(format!("{n}: new in this release")),
            (true, false) => out.push(format!("{n}: gone in this release")),
            _ => match (a.resolve(&n), b.resolve(&n)) {
                (Ok(ra), Ok(rb)) => {
                    let changed: Vec<&str> = ["build", "prepare"].into_iter().filter(|s| lock::fingerprint(&ra, s, &[]) != lock::fingerprint(&rb, s, &[])).collect();
                    if !changed.is_empty() {
                        out.push(format!("{n}: {}", changed.join(", ")));
                    }
                }
                (Err(e), _) | (_, Err(e)) => out.push(format!("{n}: could not compare ({e:#})")),
            },
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prefix_comes_from_an_installed_binary_only() {
        let p = prefix_of_exe(Path::new("/opt/x/share/dgxer/versions/v1.5/qwen4/bin/dgxer"));
        assert_eq!(p, Some(PathBuf::from("/opt/x")));
        assert_eq!(prefix_of_exe(Path::new("/home/u/repo/target/release/dgxer")), None);
        assert_eq!(prefix_of_exe(Path::new("/opt/x/share/dgxer/versions/v1.5/other/bin/dgxer")), None);
    }

    #[test]
    fn tags_sort_by_version_and_peel() {
        let ls = "a1\trefs/tags/v1.2\nb1\trefs/tags/v1.10\nb2\trefs/tags/v1.10^{}\nc1\trefs/tags/v1.1.1\nd1\trefs/tags/nightly\n";
        let t = release_tags(ls);
        assert_eq!(t, vec![("v1.10".into(), "b2".into()), ("v1.2".into(), "a1".into()), ("v1.1.1".into(), "c1".into())]);
        assert_eq!(version_key("v1.5"), Some((1, 5, 0)));
        assert_eq!(version_key("v1.5.1"), Some((1, 5, 1)));
        assert_eq!(version_key("v1.5-rc1"), None);
    }

    #[test]
    fn the_installer_pin_and_default_come_from_its_text() {
        let s = include_str!("../../../install.sh");
        assert_eq!(installer_pin(s, "v1.3").as_deref(), Some("8cadef71872322302236dd9384dade296c2fd7d6"));
        assert_eq!(installer_pin(s, "v9.9"), None);
        assert!(installer_default(s).is_some());
        let fake = "default_version() { echo v1.6; }\npinned_sha() {\n\tcase \"$1\" in\n\tv1.6) echo 0123456789012345678901234567890123456789 ;;\n\t*) return 1 ;;\n\tesac\n}\n";
        assert_eq!(installer_pin(fake, "v1.6").as_deref(), Some("0123456789012345678901234567890123456789"));
        assert!(installer_position(fake, Some("c"), "v1.6", "c").contains("pin commit"));
        assert!(installer_position(fake, Some("x"), "v1.5", "c").contains("later release (v1.6)"));
        assert!(installer_position(fake, Some("x"), "v1.6", "c").starts_with("note: "));
    }
}
