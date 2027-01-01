//! `muse_pack write|check CHECKPOINT_DIR FILE [--threads N] [--any-size | --drafter]`: writes Muse Glimmer's packed weight file, or
//! packs again and compares with one. `--any-size` skips the shape gate of the released model, for made-up checkpoints. `--drafter`: the folder is the
//! released drafter's, and the file holds its weights.
//!
//! It checks the names, types and sizes of the checkpoint's tensors, not their contents: a damaged shard of the right size gives a damaged file without
//! an error. `tools/prepare-weights.sh` compares the SHA-256 of every shard before, and of the packed file after.

// Muse's kernels and engine exist only in a build for Muse. In a build for another model the program says so and fails.
#[cfg(dgx_muse)]
include!("check/muse_pack.rs");
#[cfg(not(dgx_muse))]
fn main() -> std::process::ExitCode {
    eprintln!("this program works only in a build with DGX_MODEL=muse");
    std::process::ExitCode::FAILURE
}
