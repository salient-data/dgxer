//! The built-in recipes against the README: the same checkpoint, the same prepare command, and the same serve
//! choices as the quickstart commands. The serve settings are compared value by value through the serve binaries
//! in `serve_parity.rs`; this file needs no binary.

use dgx_cli::plan::{self, Context};
use dgx_cli::readme::{quickstart, recipe_quickstart};
use dgx_cli::store::Store;
use std::path::PathBuf;

fn readme() -> String {
    std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../README.md")).unwrap()
}

fn env(k: &str) -> Option<String> {
    (k == "HOME").then(|| "/usr/u".to_string())
}

fn ctx() -> Context<'static> {
    Context { repo: PathBuf::from("."), env: &env, serve_bin: None }
}

/// The release that the README's image names carry (`dgxer:v1.7` -> `v1.7`): the same one everywhere. No test repeats it.
fn readme_release(text: &str) -> String {
    let tag = |s: &str| s.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '.').collect::<String>().trim_end_matches('.').to_string();
    let mut all: Vec<String> = text.split("dgxer:").skip(1).map(tag).filter(|t| t.starts_with('v') && t.contains('.')).collect();
    all.sort();
    all.dedup();
    assert_eq!(all.len(), 1, "the README names images of these releases: {all:?}");
    all.remove(0)
}

/// Recipe name, then the README quickstart's checkpoint repository.
const CASES: &[(&str, &str)] = &[
    ("qwen38", "nvidia/Qwen3.8-Flash-Next-FP4-Local"),
    ("qwen38-nvfp4", "nvidia/Qwen3.8-Flash-Next-NVFP4"),
    ("qwen4", "nvidia/Qwen4-35B-A3B-NVFP4"),
    ("qwen4-fp4local", "nvidia/Qwen4-35B-A3B-FP4-Local"),
];

#[test]
fn checkpoint_and_prepare_match_the_readme() {
    let text = readme();
    let st = Store::load(None).unwrap();
    for (name, repo) in CASES {
        let q = quickstart(&text, repo).unwrap();
        let r = st.resolve(name).unwrap();
        assert_eq!(r.str("model", "repo"), Some(*repo), "{name}: repo");
        assert_eq!(r.str("model", "revision"), Some(q.revision.as_str()), "{name}: revision");
        assert_eq!(r.str("prepare", "out"), Some(q.weights_dir.as_str()), "{name}: weights directory");
        let image = q.prepare_args.iter().skip_while(|a| *a != "--image").nth(1).expect("README passes --image").clone();
        let p = plan::prepare_plan(&r, &ctx(), &image).unwrap();
        assert_eq!(p.argv[0], "tools/prepare-weights.sh");
        // One image for every model (v1.5): prepare and serve name the same one.
        let serve = q.serve_env.iter().find(|(k, _)| k == "IMAGE").map(|(_, v)| v.as_str());
        assert_eq!(serve, Some(image.as_str()), "{name}: the prepare and serve images");
        assert_eq!(p.argv[1..], q.prepare_args[..], "{name}: prepare-weights.sh arguments");
    }
}

/// The Quickstart runs doctor, prepare and start for each recipe, on the revision that the recipe pins, and the
/// README defines wait_dgxer once.
#[test]
fn the_recipe_quickstart_matches_the_recipes() {
    let text = readme();
    let st = Store::load(None).unwrap();
    for (name, repo) in CASES {
        let (rev, cmds) = recipe_quickstart(&text, repo).unwrap();
        assert_eq!(st.resolve(name).unwrap().str("model", "revision"), Some(rev.as_str()), "{name}: revision");
        assert_eq!(cmds, [format!("dgxer doctor --recipe {name}"), format!("dgxer prepare --recipe {name}"), format!("dgxer start --recipe {name} --detach")]);
    }
    assert_eq!(text.matches("wait_dgxer() {").count(), 1, "one copy of wait_dgxer");
}

/// "Run the container image" pulls the published image of the release that the README names, copies the host files out of
/// the directory that the image build fills, and downloads the revision that the recipe pins.
#[test]
fn the_container_image_section_matches_the_release_and_the_recipe() {
    let text = readme();
    let section = text.split("\n## Run the container image\n").nth(1).expect("the section").split("\n## ").next().unwrap();
    let rel = readme_release(&text);
    let r = Store::load(None).unwrap().resolve("qwen4").unwrap();
    let (repo, rev) = (r.str("model", "repo").unwrap(), r.str("model", "revision").unwrap());
    for want in [
        format!("\nIMAGE=ghcr.io/salient-data/dgxer:{rel}\n"),
        "\ndocker run --rm --entrypoint tar \"$IMAGE\" -C /opt/dgxer/host -ch . | tar x -C dgxer\n".to_string(),
        format!("\nhf download {repo} --revision {rev}\n"),
        "\nbin/dgxer prepare --backend container --image \"$IMAGE\" --recipe qwen4\n".to_string(),
        "\nbin/dgxer start --backend container --image \"$IMAGE\" --recipe qwen4 --detach\n".to_string(),
        format!("`ghcr.io/salient-data/dgxer:{rel}-sources`"),
    ] {
        assert!(section.contains(&want), "the section lacks {want:?}");
    }
    let build = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools/build-image.sh")).unwrap();
    assert!(build.contains("-C /opt/dgxer/host -ch . | tar x -C dgxer"), "the image's USAGE names the same command");
}

#[test]
fn bf16_prepare_matches_the_readme() {
    let text = readme();
    let start = text.find("`tools/prepare-weights.sh --checkpoint qwen4 --dense bf16").expect("README names the BF16 prepare command");
    let rest = &text[start + 1..];
    let cmd = &rest[..rest.find('`').unwrap()];
    let st = Store::load(None).unwrap();
    let image = cmd.split(" --image ").nth(1).and_then(|r| r.split(' ').next()).expect("the command passes --image");
    let p = plan::prepare_plan(&st.resolve("qwen4-bf16").unwrap(), &ctx(), image).unwrap();
    assert_eq!(p.shell(), cmd);
}

#[test]
fn serve_choices_match_the_readme() {
    let text = readme();
    let st = Store::load(None).unwrap();
    for (name, repo) in CASES {
        let q = quickstart(&text, repo).unwrap();
        let r = st.resolve(name).unwrap();
        let family = r.family().unwrap();
        let get = |k: &str| q.serve_env.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
        assert_eq!(get("NAME"), Some(plan::container_name(family).as_str()), "{name}: container name");
        assert_eq!(get("IMAGE"), Some(plan::default_image(&readme_release(&text)).as_str()), "{name}: image (the release image)");
        assert_eq!(get("ENGINE"), Some("cuda"));
        assert_eq!(get("MAXLEN").map(|v| v.parse::<i64>().unwrap()), r.get("serve", "max_model_len").and_then(|v| v.as_integer()));
        assert_eq!(get("BIND_HOST"), r.str("serve", "host"), "{name}: host");
        assert_eq!(
            get("API_KEY_FILE").map(|v| v.replace("$HOME", "~")),
            r.str("serve", "api_key_file").map(String::from),
            "{name}: API key file"
        );
    }
}
