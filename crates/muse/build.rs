//! Sets `cfg(dgx_muse)` when `DGX_MODEL` names Muse Glimmer. In a build for another model this crate is empty: `dgx-serving`
//! depends on it always, and Muse's kernels are not there. `dgx-shapes` refuses a missing or unknown `DGX_MODEL`.

fn main() {
    println!("cargo:rerun-if-env-changed=DGX_MODEL");
    println!("cargo:rustc-check-cfg=cfg(dgx_muse)");
    if std::env::var("DGX_MODEL").is_ok_and(|m| m == "muse") {
        println!("cargo:rustc-cfg=dgx_muse");
    }
}
