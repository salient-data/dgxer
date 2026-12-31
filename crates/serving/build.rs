//! Sets `cfg(dgx_muse)` when `DGX_MODEL` names Muse Glimmer: the crate then takes `dgx-muse` as its engine instead of
//! `dgx-engine` (`src/lib.rs`). `dgx-shapes` refuses a missing or unknown `DGX_MODEL`.

fn main() {
    println!("cargo:rerun-if-env-changed=DGX_MODEL");
    println!("cargo:rustc-check-cfg=cfg(dgx_muse)");
    if std::env::var("DGX_MODEL").is_ok_and(|m| m == "muse") {
        println!("cargo:rustc-cfg=dgx_muse");
    }
}
