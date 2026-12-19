//! Generates `$OUT_DIR/shapes.rs` from `kernels/shapes.def`: one `pub const NAME: usize` per row,
//! taking the column `DGX_MODEL` selects (`qwen38` or `qwen4`; required, no default). The CUDA
//! kernels read the same file through `kernels/shapes.cuh`, so Rust and the kernels cannot disagree
//! as long as both build with the same `DGX_MODEL`.

use std::env;
use std::fs;
use std::path::PathBuf;

const MODELS: [&str; 2] = ["qwen38", "qwen4"];

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let def = manifest_dir.join("../../kernels/shapes.def").canonicalize().unwrap();
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("shapes.rs");
    println!("cargo:rerun-if-env-changed=DGX_MODEL");
    println!("cargo:rerun-if-changed={}", def.display());

    // A missing or unknown DGX_MODEL is a user error, not a bug: one line on stderr and exit 1, no panic or backtrace note.
    let model = env::var("DGX_MODEL").unwrap_or_default();
    let Some(col) = MODELS.iter().position(|m| *m == model) else {
        let got = if model.is_empty() { "DGX_MODEL is not set".to_string() } else { format!("DGX_MODEL={model:?} is not a model dgxer builds") };
        eprintln!("{got}: build with DGX_MODEL=qwen38 or DGX_MODEL=qwen4");
        std::process::exit(1);
    };

    let text = fs::read_to_string(&def).unwrap();
    let mut body = format!(
        "/// The model this build serves (`DGX_MODEL`).\npub const MODEL: &str = {model:?};\n"
    );
    let mut rows = 0;
    for (n, line) in text.lines().enumerate() {
        let line = line.split("//").next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let inner = line
            .strip_prefix("DGX_SHAPE(")
            .and_then(|s| s.strip_suffix(')'))
            .unwrap_or_else(|| panic!("{}:{}: expected DGX_SHAPE(NAME, qwen38, qwen4), got {line:?}", def.display(), n + 1));
        let f: Vec<&str> = inner.split(',').map(str::trim).collect();
        assert_eq!(f.len(), 1 + MODELS.len(), "{}:{}: expected a name and {} values", def.display(), n + 1, MODELS.len());
        let v: usize = f[1 + col].parse().unwrap_or_else(|_| panic!("{}:{}: {:?} is not an integer", def.display(), n + 1, f[1 + col]));
        body += &format!("/// `{}` for {model} (kernels/shapes.def).\npub const {}: usize = {v};\n", f[0], f[0]);
        rows += 1;
    }
    assert!(rows > 0, "{} has no DGX_SHAPE rows", def.display());
    fs::write(out, body).unwrap();
}
