//! The drafter's weights (DFlash2 for Muse Glimmer) as a packed file of their own, by the same rule: codes and scales only change their place. The entries
//! stand below. The embedding and the output head are the big model's, so they are not in it.

use std::collections::{HashMap, HashSet};

use dgx_loader::{Error, Manifest, Region, Result};
use dgx_model::CheckpointIndex;

use super::{Builder, Plan};

/// What the sizes of the drafter's weights follow from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftSizes {
    pub vocab: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    /// Layers of the big model whose states it reads.
    pub taps: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Outputs of a convolution's projection: 2 sides x 2 taps x groups.
    pub conv: usize,
    /// Values in a row of the selector's tables.
    pub rank: usize,
}

impl DraftSizes {
    /// The released drafter's.
    pub const RELEASED: Self = Self { vocab: 202_048, hidden: 6656, intermediate: 19_968, layers: 5, taps: 5, heads: 32, kv_heads: 8, head_dim: 128, conv: 1664, rank: 256 };
}

/// Plans the packed file of a drafter's checkpoint. Every tensor must be there with its type and shape, and none that has no place in the file.
pub fn plan_draft(index: &CheckpointIndex, z: &DraftSizes) -> Result<Plan> {
    let revision = index.dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut b = Builder { index, used: HashSet::new(), manifest: Manifest::default(), content: HashMap::new() };
    let (h, i, q, v) = (z.hidden, z.intermediate, z.heads * z.head_dim, z.kv_heads * z.head_dim);
    let global = b.tiles("D.fc".into(), z.taps * h, &[("fc".into(), h)])?;
    b.copy("D.fc.scale2".into(), Region::Dense, vec![global]);
    for l in 0..z.layers {
        let (attn, mlp) = (|n: &str| format!("layers.{l}.self_attn.{n}_proj"), |n: &str| format!("layers.{l}.mlp.{n}_proj"));
        // k and v stand first: a prompt pass and the ring need these two alone, and their rows are a whole number of tiles.
        let globals = vec![
            b.tiles(format!("D{l}.attn.in"), h, &[(attn("k"), v), (attn("v"), v), (attn("q"), q)])?,
            b.tiles(format!("D{l}.attn.out"), q, &[(attn("o"), h)])?,
            b.tiles(format!("D{l}.mlp.in"), h, &[(mlp("gate"), i), (mlp("up"), i)])?,
            b.tiles(format!("D{l}.mlp.out"), i, &[(mlp("down"), h)])?,
        ];
        b.copy(format!("D{l}.scale2"), Region::Dense, globals);
        let mut list = |names: [&str; 2], shape: &[usize]| names.map(|n| b.tensor(format!("layers.{l}.{n}.weight"), "BF16", &[shape])).into_iter().collect::<Result<Vec<_>>>();
        let norms = list(["input_layernorm", "post_attention_layernorm"], &[h])?;
        let heads = list(["self_attn.q_norm", "self_attn.k_norm"], &[z.head_dim])?;
        let kernels = list(["attention_conv.kernel_projection", "mlp_conv.kernel_projection"], &[z.conv, h])?;
        b.copy(format!("D{l}.norms"), Region::Dense, norms);
        b.copy(format!("D{l}.head_norms"), Region::Dense, heads);
        for (name, src) in ["attn", "mlp"].into_iter().zip(kernels) {
            b.copy(format!("D{l}.{name}.conv"), Region::Dense, vec![src]);
        }
        let bases = ["attention_conv", "mlp_conv"].map(|n| b.tensor(format!("layers.{l}.{n}.base_kernel"), "BF16", &[&[2, 2, h]])).into_iter().collect::<Result<_>>()?;
        b.copy(format!("D{l}.conv_base"), Region::Dense, bases);
    }
    let norms = ["hidden_norm.weight", "norm.weight"].map(|n| b.tensor(n.into(), "BF16", &[&[h]])).into_iter().collect::<Result<_>>()?;
    b.copy("D.norms".into(), Region::Dense, norms);
    for (entry, name, shape) in [
        ("D.select.hidden", "hidden_projection.weight", [z.rank, h]),
        ("D.select.pred", "predecessor_codebook", [z.vocab, z.rank]),
        ("D.select.succ", "successor_codebook", [z.vocab, z.rank]),
    ] {
        let src = b.tensor(format!("candidate_selector.{name}"), "BF16", &[&shape])?;
        b.copy(entry.into(), Region::Dense, vec![src]);
    }
    if let Some(t) = index.tensors.iter().find(|t| !b.used.contains(&t.name)) {
        return Err(Error::Tensor(t.name.clone(), "has no place in the drafter's packed file".into()));
    }
    Ok(Plan { manifest: b.manifest, revision, tensors: b.used.len(), content: b.content })
}

#[cfg(test)]
pub(crate) mod tests;
