//! The model as the engine sees it: typed configuration and the checkpoint
//! index. Later: packed weight file, loader, forward graph builder.

pub mod config;
pub mod index;
pub mod muse;

pub use config::{ModelConfig, TextConfig};
pub use dgx_shapes::VISION_MAX_GRID;
pub use index::{CheckpointIndex, Component, Shard, TensorEntry};

use std::path::PathBuf;

/// Checkpoint revision the engine is built for.
pub const CHECKPOINT_REPO: &str = "nvidia/Qwen3.8-Flash-Next-NVFP4";
pub const CHECKPOINT_REVISION_PREFIX: &str = "fc694b54";

/// A setting from environment variable `name` (a `DGX_*` name), else `default` when it is unset or empty.
/// dgx-serve-cuda writes the values its config file and command line set into these variables at startup
/// (crates/serving/src/config.rs), so a reader deep in the engine needs no other path.
///
/// # Panics
/// On a value that does not parse as `T`: a typo never runs silently with the default. dgx-serve-cuda checks
/// every value at startup, so in the server this fires only in other binaries.
pub fn env_setting<T: std::str::FromStr>(name: &str, default: T) -> T {
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => {
            v.trim().parse().unwrap_or_else(|_| panic!("{name}={v:?}: expected a {}", std::any::type_name::<T>()))
        }
        _ => default,
    }
}

/// A boolean setting: [`parse_flag`] of environment variable `name`, else `default` when it is unset or empty.
///
/// # Panics
/// On any other value.
pub fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => parse_flag(&v).unwrap_or_else(|| panic!("{name}={v:?}: expected 1, 0, true or false")),
        _ => default,
    }
}

/// A boolean setting's value: `1` or `true` is true, `0` or `false` is false (surrounding spaces ignored).
pub fn parse_flag(v: &str) -> Option<bool> {
    match v.trim() {
        "1" | "true" => Some(true),
        "0" | "false" => Some(false),
        _ => None,
    }
}

/// The Hugging Face Hub cache, in the order `hf download` uses: `HF_HUB_CACHE`, `HF_HOME/hub`,
/// `XDG_CACHE_HOME/huggingface/hub`, `~/.cache/huggingface/hub`. An empty variable counts as unset.
/// `tools/prepare-weights.sh` and `dgxer doctor` use the same order.
pub fn hub_cache() -> Option<PathBuf> {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    var("HF_HUB_CACHE")
        .or_else(|| var("HF_HOME").map(|h| h.join("hub")))
        .or_else(|| var("XDG_CACHE_HOME").map(|c| c.join("huggingface/hub")))
        .or_else(|| var("HOME").map(|h| h.join(".cache/huggingface/hub")))
}

/// The checkpoint directory: `$DGX_CHECKPOINT` if set, else the Hugging Face
/// cache snapshot whose revision starts with [`CHECKPOINT_REVISION_PREFIX`].
pub fn default_checkpoint_dir() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DGX_CHECKPOINT") {
        return Some(PathBuf::from(p));
    }
    let snapshots = hub_cache()?.join(format!("models--{}/snapshots", CHECKPOINT_REPO.replace('/', "--")));
    std::fs::read_dir(snapshots)
        .ok()?
        .filter_map(|e| e.ok())
        .find(|e| e.file_name().to_string_lossy().starts_with(CHECKPOINT_REVISION_PREFIX))
        .map(|e| e.path())
}
