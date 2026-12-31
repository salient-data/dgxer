//! What a Muse Glimmer server asks before it loads anything. The sums are those of [`dgx_engine::size`], which counts the conversations, the drafter and the
//! pictures too.

use std::path::Path;

use anyhow::Result;
use dgx_engine::size::{Examined, Sight, examine};
use dgx_engine::{Options, PAGE};
use dgx_server::vision::VisionConfig;

/// The pages of a pool of `kv_tokens` tokens. Never under one full context of `max_ctx` tokens and its open page.
pub fn kv_pages(kv_tokens: usize, max_ctx: usize) -> usize {
    kv_tokens.div_ceil(PAGE).max(max_ctx.div_ceil(PAGE) + 1)
}

/// The settings of image input that the sums follow; None with image input off.
pub fn sight(vision: &VisionConfig) -> Option<Sight> {
    vision.enabled.then(|| Sight { patches: vision.most_patches(), reading: vision.host_bytes() })
}

/// Refuses a start with pictures that does not fit in memory, or whose checkpoint lacks the encoder. The sum, or None with image input off: the loader then
/// asks for itself.
pub fn check(vision: &VisionConfig, dir: &Path, packed: &Path, drafter: Option<(&Path, &Path)>, opts: &Options) -> Result<Option<Examined>> {
    let Some(sight) = sight(vision) else { return Ok(None) };
    dgx_engine::vision_weights::Weights::open(dir)?;
    let sum = examine(dir, packed, drafter, opts, Some(sight))?;
    match &sum.refusal {
        Some(text) => anyhow::bail!("{text}"),
        None => Ok(Some(sum)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pool_is_never_under_one_context() {
        assert_eq!((kv_pages(1_000_000, 262_144), kv_pages(64, 262_144)), (15_625, 4097));
    }

    #[test]
    fn the_largest_picture_is_the_encoders() {
        assert!(sight(&VisionConfig::default()).is_none());
        let s = sight(&VisionConfig { enabled: true, ..VisionConfig::default() }).unwrap();
        assert_eq!(s.patches, dgx_engine::vision::MOST_PATCHES);
        assert!(s.reading > 6 << 30);
    }
}
