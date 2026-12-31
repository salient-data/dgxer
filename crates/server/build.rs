//! Sets `cfg(dgx_muse)` when `DGX_MODEL` names Muse Glimmer: tests that hold only for the Qwen models are then not compiled.

fn main() {
    println!("cargo:rerun-if-env-changed=DGX_MODEL");
    println!("cargo:rustc-check-cfg=cfg(dgx_muse)");
    if std::env::var("DGX_MODEL").is_ok_and(|m| m == "muse") {
        println!("cargo:rustc-cfg=dgx_muse");
    }
}
