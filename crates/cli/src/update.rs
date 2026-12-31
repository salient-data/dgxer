//! `dgxer update`: the pieces that need no process, network or install. The command itself
//! (main.rs, update_cmd) runs git or curl, and the installer.
//!
//! An install made by install.sh looks like this:
//! - `PREFIX/share/dgxer/versions/<tag>/`: one release built from source, with `src/` (its source tree) and one
//!   directory per model, `<model>/bin/` plus `<model>/COMPLETE`;
//! - `PREFIX/share/dgxer/versions/<tag>-container/`: one release that runs from its container image: `KIND`
//!   ("container"), `IMAGE` (repository@digest), `src/` (the files the host needs, copied out of the image) and
//!   `qwen4/` with the dgxer command alone. The image serves every model; `qwen4/` is there so that an older release's
//!   install.sh can switch to this directory;
//! - `PREFIX/share/dgxer/current` and `previous`: symlinks to one of these directories each;
//! - `PREFIX/bin/<name>[-<model>]`: symlinks into `current`.
//!
//! An update runs the published installer: install.sh from the repository's main branch, which pins every published
//! release's commit and image digest. A tagged tree's own install.sh cannot pin its own release (neither is known until
//! it is tagged and its image uploaded), so the target release's copy would refuse it. The installer puts the new release
//! beside the old one and switches `current` only after everything else succeeded; `--rollback` switches back without a
//! rebuild.

use crate::lock;
use crate::store::Store;
use anyhow::{Result, anyhow, bail};
use std::path::{Path, PathBuf};

/// install.sh's default repository; `DGXER_REPO_URL` replaces it, for both.
pub const REPO_URL_DEFAULT: &str = "https://github.com/salient-data/dgxer.git";

/// The models install.sh builds, in its order (the first one held is the default).
pub const MODELS: &[&str] = &["qwen4", "qwen38", "muse"];

/// The published installer, which a container install reads with curl (it does not ask for git on the host);
/// `DGXER_INSTALLER_URL` replaces it.
pub const INSTALLER_URL_DEFAULT: &str = "https://raw.githubusercontent.com/salient-data/dgxer/main/install.sh";

/// What install.sh adds to a release's tag for the directory of its container install.
const CONTAINER_SUFFIX: &str = "-container";

/// The release tag of a directory under `versions/`: `v1.10` for `v1.10` and for `v1.10-container`.
pub fn tag_of(dir: &str) -> &str {
    dir.strip_suffix(CONTAINER_SUFFIX).unwrap_or(dir)
}

/// A directory under `versions/` as people read it: `v1.10`, or `v1.10 (container)`, as install.sh writes it.
pub fn shown(dir: &str) -> String {
    if tag_of(dir) == dir { dir.to_string() } else { format!("{} (container)", tag_of(dir)) }
}

/// The image (repository@digest) of the container install at `vdir`, or None when `vdir` is not one.
pub fn image_of(vdir: &Path) -> Result<Option<String>> {
    if !std::fs::read_to_string(vdir.join("KIND")).is_ok_and(|k| k.trim() == "container") {
        return Ok(None);
    }
    let p = vdir.join("IMAGE");
    let image = std::fs::read_to_string(&p).map_err(|e| anyhow!("{}: {e}: install this release again", p.display()))?;
    let image = image.trim();
    let digest = image.split_once("@sha256:").map(|(_, d)| d).unwrap_or("");
    if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("{} names no image by its digest: install this release again", p.display());
    }
    Ok(Some(image.to_string()))
}

/// What is installed under one prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Install {
    pub prefix: PathBuf,
    /// `PREFIX/share/dgxer`.
    pub share: PathBuf,
    /// The directory under `versions/` that `current` points to ([`tag_of`] gives its release).
    pub current: String,
    /// The directory `previous` points to, if any.
    pub previous: Option<String>,
    /// The models the current release holds (a `COMPLETE` file each).
    pub models: Vec<String>,
    /// The image the current release runs from; None for a release built from source.
    pub image: Option<String>,
}

/// The release directory (`PREFIX/share/dgxer/versions/<dir>`) of an installed dgxer binary.
pub fn version_dir_of_exe(exe: &Path) -> Option<PathBuf> {
    prefix_of_exe(exe)?;
    exe.ancestors().nth(3).map(Path::to_path_buf)
}

/// The prefix of an installed dgxer binary: `exe` as the kernel reports it (symlinks resolved), when it lies at
/// `PREFIX/share/dgxer/versions/<dir>/<model>/bin/<name>`.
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

/// The directory a `current`/`previous` link names: its target is `versions/<dir>`.
fn link_dir(link: &Path) -> Option<String> {
    let t = std::fs::read_link(link).ok()?;
    let t = t.to_str()?;
    t.strip_prefix("versions/").filter(|s| !s.is_empty() && !s.contains('/')).map(String::from)
}

/// Reads the install under `prefix`.
pub fn read_install(prefix: &Path) -> Result<Install> {
    let share = prefix.join("share/dgxer");
    let current = link_dir(&share.join("current")).ok_or_else(|| {
        anyhow!("{} names no installed release: install.sh installs dgxer there (or pass the --prefix it used)", share.join("current").display())
    })?;
    let vdir = share.join("versions").join(&current);
    let models: Vec<String> = MODELS.iter().filter(|m| vdir.join(m).join("COMPLETE").is_file()).map(|m| m.to_string()).collect();
    if models.is_empty() {
        bail!("{} holds no built model", vdir.display());
    }
    let image = image_of(&vdir)?;
    Ok(Install { prefix: prefix.to_path_buf(), share: share.clone(), current, previous: link_dir(&share.join("previous")), models, image })
}

impl Install {
    /// The source tree of the release at `versions/<dir>`, or a container install's host files.
    pub fn src(&self, dir: &str) -> PathBuf {
        self.share.join("versions").join(dir).join("src")
    }
    /// install.sh's --model value for the models the current release holds: their list, or `both` for the two that the word
    /// means. Installers up to v1.12 know no list, and no other models.
    pub fn model_arg(&self) -> String {
        let list = self.models.join(",");
        if list == "qwen4,qwen38" { "both".into() } else { list }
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

/// The image digest install.sh's `pinned_digest` lists for `tag`, read from the script's text. None: that release has no
/// container install.
pub fn installer_digest(install_sh: &str, tag: &str) -> Option<String> {
    let body = install_sh.split("pinned_digest() {").nth(1)?.split("\n}").next()?;
    body.lines().find_map(|l| {
        let (t, rest) = l.trim().split_once(") echo ")?;
        let d = rest.trim_end_matches(";;").trim();
        let hex = d.strip_prefix("sha256:")?;
        (t == tag && hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())).then(|| d.to_string())
    })
}

/// True when `text` is a whole install.sh: its last line, the only one that runs anything, is there.
pub fn installer_is_whole(text: &str) -> bool {
    text.starts_with("#!/bin/sh\n") && text.ends_with("\nmain \"$@\"\n")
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
    let mut a = vec!["--version".to_string(), tag.to_string(), "--prefix".into(), inst.prefix.display().to_string()];
    match inst.image {
        // The image serves every model.
        Some(_) => a.push("--container".into()),
        // Nothing says "from source": install.sh keeps the kind of the install it finds.
        None => a.extend(["--model".into(), inst.model_arg()]),
    }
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
/// new or gone; a built-in recipe under its old name in one tree and its new name in the other is one recipe. `user` is
/// the user's recipe directory, read on both sides.
pub fn compare_trees(old: &Path, new: &Path, user: Option<&Path>) -> Result<Vec<String>> {
    let a = Store::load_tree(&old.join("recipes"), user).map_err(|e| anyhow!("the old release's recipes: {e:#}"))?;
    let b = Store::load_tree(&new.join("recipes"), user).map_err(|e| anyhow!("the new release's recipes: {e:#}"))?;
    let bad = a.bad.iter().chain(&b.bad).map(|b| b.name.clone());
    let mut names: Vec<String> = a.entries.iter().chain(&b.entries).map(|e| e.file.name.clone()).chain(bad).collect();
    names.sort();
    names.dedup();
    let mut out = Vec::new();
    for n in names {
        let shown = b.names.shown(&n);
        if let Some(bad) = b.bad(&n).or(a.bad(&n)) {
            out.push(format!("{shown}: could not compare ({})", bad.why));
            continue;
        }
        match (a.find(&n).is_some(), b.find(&n).is_some()) {
            (false, true) => out.push(format!("{shown}: new in this release")),
            (true, false) => out.push(format!("{shown}: gone in this release")),
            _ => match (a.resolve(&n), b.resolve(&n)) {
                (Ok(ra), Ok(rb)) => {
                    let changed: Vec<&str> = ["build", "prepare"].into_iter().filter(|s| lock::fingerprint(&ra, s, &[]) != lock::fingerprint(&rb, s, &[])).collect();
                    if !changed.is_empty() {
                        out.push(format!("{shown}: {}", changed.join(", ")));
                    }
                }
                (Err(e), _) | (_, Err(e)) => out.push(format!("{shown}: could not compare ({e:#})")),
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

    /// A container install's directory has a suffix; its release, its text and its image do not come from the name alone.
    #[test]
    fn a_container_install_is_read_from_its_files() {
        assert_eq!((tag_of("v1.10-container"), tag_of("v1.10")), ("v1.10", "v1.10"));
        assert_eq!((shown("v1.10-container"), shown("v1.10")), ("v1.10 (container)".into(), "v1.10".into()));
        assert_eq!(version_key(tag_of("v1.10-container")), Some((1, 10, 0)));
        let exe = Path::new("/opt/x/share/dgxer/versions/v1.10-container/qwen4/bin/dgxer");
        assert_eq!(version_dir_of_exe(exe), Some(PathBuf::from("/opt/x/share/dgxer/versions/v1.10-container")));
        assert_eq!(prefix_of_exe(exe), Some(PathBuf::from("/opt/x")));
        assert_eq!(version_dir_of_exe(Path::new("/home/u/repo/target/release/dgxer")), None);

        let p = std::env::temp_dir().join(format!("dgxer-install-kind-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        let v = p.join("share/dgxer/versions");
        for (dir, image) in [("v1.10-container", Some(format!("ghcr.io/x/dgxer@sha256:{}\n", "a".repeat(64)))), ("v1.10", None)] {
            std::fs::create_dir_all(v.join(dir).join("qwen4")).unwrap();
            std::fs::write(v.join(dir).join("qwen4/COMPLETE"), "v1.10 c\n").unwrap();
            if let Some(i) = &image {
                std::fs::write(v.join(dir).join("KIND"), "container\n").unwrap();
                std::fs::write(v.join(dir).join("IMAGE"), i).unwrap();
            }
        }
        std::os::unix::fs::symlink("versions/v1.10-container", p.join("share/dgxer/current")).unwrap();
        std::os::unix::fs::symlink("versions/v1.10", p.join("share/dgxer/previous")).unwrap();
        let i = read_install(&p).unwrap();
        assert_eq!((i.current.as_str(), i.previous.as_deref()), ("v1.10-container", Some("v1.10")));
        assert_eq!(i.image, Some(format!("ghcr.io/x/dgxer@sha256:{}", "a".repeat(64))));
        let px = p.display().to_string();
        assert_eq!(installer_args(&i, "v1.11", true, false), ["--version", "v1.11", "--prefix", &px, "--container", "--yes"]);
        let source = Install { image: None, current: "v1.10".into(), ..i };
        assert_eq!(installer_args(&source, "v1.11", false, true), ["--version", "v1.11", "--prefix", &px, "--model", "qwen4", "--dry-run"]);
        let of = |models: &[&str]| Install { models: models.iter().map(|m| m.to_string()).collect(), ..source.clone() }.model_arg();
        assert_eq!([of(&["qwen4"]), of(&["qwen38"]), of(&["muse"])], ["qwen4", "qwen38", "muse"]);
        assert_eq!(of(&["qwen4", "qwen38"]), "both", "an installer up to v1.12 knows no list");
        assert_eq!([of(&["qwen4", "muse"]), of(&["qwen4", "qwen38", "muse"])], ["qwen4,muse", "qwen4,qwen38,muse"]);
        assert_eq!(image_of(&v.join("v1.10")).unwrap(), None);
        // An IMAGE file that names a tag is refused: a tag can move.
        std::fs::write(v.join("v1.10-container/IMAGE"), "ghcr.io/x/dgxer:v1.10\n").unwrap();
        assert!(image_of(&v.join("v1.10-container")).unwrap_err().to_string().contains("by its digest"));
        std::fs::remove_dir_all(&p).unwrap();
    }

    #[test]
    fn the_installer_digest_comes_from_its_own_table() {
        let d = format!("sha256:{}", "b".repeat(64));
        let s = format!(
            "#!/bin/sh\npinned_sha() {{\n\tcase \"$1\" in\n\tv1.10) echo {} ;;\n\t*) return 1 ;;\n\tesac\n}}\npinned_digest() {{\n\tcase \"$1\" in\n\tv1.10) echo {d} ;;\n\t*) return 1 ;;\n\tesac\n}}\nmain \"$@\"\n",
            "1".repeat(40)
        );
        assert_eq!(installer_digest(&s, "v1.10"), Some(d));
        assert_eq!(installer_digest(&s, "v1.9"), None);
        assert_eq!(installer_pin(&s, "v1.10"), Some("1".repeat(40)));
        assert!(installer_is_whole(&s) && !installer_is_whole(&s[..s.len() - 5]) && !installer_is_whole("<html></html>\n"));
        let ours = include_str!("../../../install.sh");
        assert!(installer_is_whole(ours) && ours.contains("pinned_digest() {"));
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
