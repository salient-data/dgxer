//! install.sh against `dgxer build`: every cargo command install.sh runs must carry the environment and the
//! arguments `native::build_cmds` gives the same binary, so a binary installed from source and one built with
//! `dgxer build` or for the release image come from the same flags.
//!
//! install.sh's commands are read from its dry-run golden files (tools/tests/install-golden), which
//! tools/tests/test_install.sh keeps equal to install.sh's real output. A dry run fetches nothing, so the clone does
//! not exist and install.sh's paths stay as written; this test builds `BuildPaths` from those same paths.

use dgx_cli::native::{build_cmds, BuildPaths};
use dgx_cli::plan::Cmd;
use std::collections::BTreeMap;
use std::path::PathBuf;

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

/// One `would run: env -C DIR K=V ... cargo build ...` line: the directory, the variables and cargo's argv. A value
/// holds spaces (RUSTFLAGS lists four maps), so a word that is not `NAME=` continues the previous value.
fn parse(line: &str) -> (String, BTreeMap<String, String>, Vec<String>) {
    let rest = line.strip_prefix("would run: env -C ").expect("an env -C line");
    let (dir, rest) = rest.split_once(' ').unwrap();
    let (vars, cargo) = rest.split_once(" cargo build ").expect("a cargo build line");
    let mut env = BTreeMap::new();
    let mut last: Option<String> = None;
    for w in vars.split(' ') {
        let name = w.split_once('=').map(|(k, _)| k).filter(|k| !k.is_empty() && k.chars().all(|c| c.is_ascii_uppercase() || c == '_'));
        match (name, &last) {
            (Some(k), _) => {
                env.insert(k.to_string(), w[k.len() + 1..].to_string());
                last = Some(k.to_string());
            }
            (None, Some(k)) => {
                let v = env.get_mut(k).unwrap();
                v.push(' ');
                v.push_str(w);
            }
            (None, None) => panic!("a word before any variable: {w}"),
        }
    }
    let argv = ["cargo", "build"].iter().map(|s| s.to_string()).chain(cargo.split(' ').map(String::from)).collect();
    (dir.to_string(), env, argv)
}

/// The differences between one install.sh line and the `build_cmds` command with the same argv. install.sh also sets
/// DGXER_VERSION (the release it installs, read by crates/cli/build.rs); every other variable must match exactly.
fn differences(line: &str, family: &str, home: &str) -> Vec<String> {
    let (dir, mut env, argv) = parse(line);
    env.remove("DGXER_VERSION");
    let Some(target) = env.get("CARGO_TARGET_DIR").cloned() else { return vec!["no CARGO_TARGET_DIR".into()] };
    let p = BuildPaths {
        repo: PathBuf::from(&dir),
        target: PathBuf::from(target),
        cargo_home: PathBuf::from(format!("{home}/.cargo")),
        rustup_home: PathBuf::from(format!("{home}/.rustup")),
    };
    let cmds: Vec<Cmd> = build_cmds(family, &p, true).unwrap();
    let Some(cmd) = cmds.iter().find(|c| c.argv == argv) else { return vec![format!("dgxer build has no command {argv:?}")] };
    let want: BTreeMap<String, String> = cmd.env.iter().cloned().collect();
    let mut out = Vec::new();
    for k in want.keys().chain(env.keys()).collect::<std::collections::BTreeSet<_>>() {
        if want.get(k) != env.get(k) {
            out.push(format!("{k}: install.sh {:?}, dgxer build {:?}", env.get(k), want.get(k)));
        }
    }
    out
}

fn cargo_lines(golden: &str) -> Vec<String> {
    let text = std::fs::read_to_string(format!("{ROOT}/tools/tests/install-golden/{golden}")).unwrap();
    let lines: Vec<String> = text.lines().filter(|l| l.starts_with("would run: env -C ") && l.contains(" cargo build ")).map(String::from).collect();
    assert!(!lines.is_empty(), "{golden} has no cargo build line");
    lines
}

#[test]
fn install_sh_builds_with_the_flags_of_dgxer_build() {
    // The default (qwen4, under ~/.local/share) and a qwen38 install under --prefix.
    for (golden, family, n) in [("dry-default.out", "qwen4", 3), ("dry-qwen38-prefix.out", "qwen38", 3)] {
        let lines = cargo_lines(golden);
        assert_eq!(lines.len(), n, "{golden}: {lines:#?}");
        for l in &lines {
            let d = differences(l, family, "<W>/home");
            assert!(d.is_empty(), "{golden}: {d:#?}\n{l}");
        }
    }
}

#[test]
fn a_changed_map_is_caught() {
    let l = cargo_lines("dry-default.out").remove(0);
    // The version directory of the installer's default release (it moves with every release's pin commit).
    let (src, env, _) = parse(&l);
    let vdir = src.strip_suffix("/src").expect("a src directory").to_string();
    assert_eq!(env["CARGO_TARGET_DIR"], format!("{vdir}/.target-qwen4"));
    // The tree's map moved after the target's: rustc applies the last match, so the target would map to /dgxer/....
    let tree = format!("--remap-path-prefix={vdir}/src=/dgxer");
    let target = format!("--remap-path-prefix={vdir}/.target-qwen4=/dgxer/target");
    assert!(l.contains(&format!("{tree} {target}")), "{l}");
    let swapped = l.replace(&format!("{tree} {target}"), &format!("{target} {tree}"));
    let d = differences(&swapped, "qwen4", "<W>/home");
    assert_eq!(d.len(), 1, "{d:#?}");
    assert!(d[0].starts_with("RUSTFLAGS: "), "{d:#?}");
    // CXXFLAGS dropped on install.sh's side.
    let cut = l.split(" CXXFLAGS=").next().unwrap().to_string() + " cargo build " + l.split(" cargo build ").nth(1).unwrap();
    let d = differences(&cut, "qwen4", "<W>/home");
    let want = format!("-ffile-prefix-map=<W>/home/.cargo=/cargo -ffile-prefix-map=<W>/home/.rustup=/rustup -ffile-prefix-map={vdir}/src=/dgxer -ffile-prefix-map={vdir}/.target-qwen4=/dgxer/target");
    assert_eq!(d, vec![format!("CXXFLAGS: install.sh None, dgxer build Some({want:?})")]);
}

#[test]
fn install_bins_are_the_image_binaries() {
    // tools/install-bins.txt (what install.sh builds from this tree) names exactly the commands of
    // build_cmds(.., image = true) (what the release image ships), so the two install the same set of binaries.
    for family in dgx_cli::update::MODELS {
        let own = format!("{ROOT}/tools/install-bins-{family}.txt");
        let list = if std::path::Path::new(&own).is_file() { own } else { format!("{ROOT}/tools/install-bins.txt") };
        install_bins_of(family, &std::fs::read_to_string(list).unwrap());
    }
}

fn install_bins_of(family: &str, text: &str) {
    let rows: Vec<Vec<&str>> = (text.lines().filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))).map(|l| l.split_whitespace().collect()).collect();
    // Installers of earlier releases read each line as four words.
    assert!(rows.iter().all(|w| w.len() == 4), "{family}: {rows:?}");
    let mut names: Vec<&str> = rows.iter().map(|w| w[3]).collect();
    names.sort();
    assert_eq!(names, ["dgx-serve", "dgx-serve-cuda", "dgx-weights", "dgxer"], "{family}");
    let mut from_list: Vec<Vec<String>> = rows
        .iter()
        .map(|w| {
            let flag = match w[0] {
                "bin" => "--bin",
                "example" => "--example",
                k => panic!("unknown kind {k}"),
            };
            ["cargo", "build", "--release", "--locked", "-p", w[1], flag, w[2]].iter().map(|s| s.to_string()).collect()
        })
        .collect();
    let p = BuildPaths { repo: "/r".into(), target: "/r/t".into(), cargo_home: "/c".into(), rustup_home: "/u".into() };
    let mut from_cli: Vec<Vec<String>> = build_cmds(family, &p, true).unwrap().into_iter().map(|c| c.argv).collect();
    from_list.sort();
    from_cli.sort();
    assert_eq!(from_list, from_cli, "{family}");
}

/// Every published release tag with the commit it points to in the public repository (salient-data/dgxer), read from
/// its tags on 2026-12-28. A release adds its row with its pin commit; the staged install.sh must pin every row at
/// that commit (the v1.4 rule: a missing pin is fixed at the root, on the trunk). The tag v1 predates install.sh.
const PUBLISHED: &[(&str, &str)] = &[
    ("v1.1", "e3aeffeffb48cfc2a7e9b46fae9923489c6f9973"),
    ("v1.1.1", "a491300bdb06bb209f59301f891763befed982a7"),
    ("v1.2", "aa77e41c8a2ed93b42b8e0eb3d4e6f3f28c98608"),
    ("v1.3", "8cadef71872322302236dd9384dade296c2fd7d6"),
    ("v1.4", "d8b9849974ac3b765f54d24f7421db54b3e03b9a"),
    ("v1.5", "1c56acf3e7306bd2e6d2d492a0b13730a98c26c2"),
    ("v1.6", "9e86cfeb338d237b3b32907f4de5d382de1c3ece"),
    ("v1.7", "6a3cf90e53f48bcfb5ed610ef09803a38edbb7b1"),
    ("v1.8", "b4c731ed8ca311820eebd375bbfc9ca8056fdb04"),
    ("v1.9", "5681f96f5155d06c219d7b0e48f93baf9984b213"),
    ("v1.10", "592c99c1df42e41d05d31d5bf7f4e9dd5ff2583f"),
    ("v1.11", "248c7682cd54588639f2f30bbb12e11ac7cd7003"),
    ("v1.12", "ae84916a1b45e6476e6b58bcddec8117182f6607"),
    ("v1.12.2", "6cecea46b6487dceb9d446c4fbb67722d9c078b2"),
    ("v1.12.1", "ed6f87728e5ca40cfb9e510db146a37ec164ef67"),
    ("v1.13", "872874a33b16a939ed6f1af2df7f2e7de9518fed"),
];

#[test]
fn install_sh_pins_every_published_release() {
    let s = std::fs::read_to_string(format!("{ROOT}/install.sh")).unwrap();
    for (tag, commit) in PUBLISHED {
        assert_eq!(dgx_cli::update::installer_pin(&s, tag).as_deref(), Some(*commit), "install.sh's pin for {tag}");
    }
    // The default is the newest published release or a later one (a release's own pin commit moves it forward).
    let d = dgx_cli::update::installer_default(&s).expect("install.sh names a default release");
    let newest = PUBLISHED.iter().filter_map(|(t, _)| dgx_cli::update::version_key(t)).max().unwrap();
    assert!(dgx_cli::update::version_key(&d).unwrap() >= newest, "default {d} is older than a published release");
}
