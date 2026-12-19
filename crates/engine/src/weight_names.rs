//! Every packed-weight name the engine's main-model forward looks up, for checking a
//! `.dgxw` before any GPU work (a check tool not distributed with this release).
//!
//! The list is transcribed from the lookups in lib.rs and prefill.rs (`w()` and `rs()`):
//! decode forward (lib.rs `forward`, `hc_rows`, `gemv_in`, `proj_out`, `gdn`, `qsa`,
//! `ple_layer_at`), prefill (prefill.rs dense weight maps, `pf_hc`, `pf_combine`, `pf_gemm`,
//! `prefill_gdn`, `prefill_qsa`, `prefill_ple`, `prefill_moe`, `prefill_end`). Of the MTP layer
//! (`mtp.*`, used with speculation on) only the dense weights the prefill buffers map are listed
//! (`mtp_maps`); the MTP forward's own lookups are not. Because the list is
//! transcribed, [`Engine::record_weight_names`](crate::Engine::record_weight_names) records
//! what `w()` and `rs()` actually ask for, so a run can diff the two.

use dgx_model::config::LayerType;

/// One looked-up name and whether `rs()` asks for its `_rowscales` companion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightName {
    pub name: String,
    /// `rs(name)` is called (Qwen4 builds): its `{name}_rowscales` entry should exist when the
    /// checkpoint weight is FP8 per-channel. `rs()` returns 0 for a missing entry, silently.
    pub rowscales: bool,
}

fn n(v: &mut Vec<WeightName>, name: String, rowscales: bool) {
    v.push(WeightName { name, rowscales });
}

/// The names for a model with `layer_types` and the PLE block before layer `ple_layer`. With `mtp_maps`
/// (the pack has `mtp.fc_hidden`), also the MTP dense weights whose TMA maps the prefill buffers build
/// whether or not speculation is on (prefill.rs `prefill_buffers`, prefill/mtp.rs `dense_weights`).
pub fn weight_names(layer_types: &[LayerType], ple_layer: Option<usize>, mtp_maps: bool) -> Vec<WeightName> {
    let mut v = Vec::new();
    n(&mut v, "embed".into(), false);
    // A dense GEMV/GEMM weight: the weight, its block scales, and rs() on Qwen4.
    let dense = |v: &mut Vec<WeightName>, w: String| {
        n(v, format!("{w}_scales"), false);
        n(v, w, true);
    };
    for (l, t) in layer_types.iter().enumerate() {
        if Some(l) == ple_layer {
            let p = format!("L{l}.ple");
            n(&mut v, format!("{p}.kv"), true);
            for s in ["norm_key", "norm_query", "norm_conv", "conv_w"] {
                n(&mut v, format!("{p}.{s}"), false);
            }
        }
        for mix in ["hc_attn", "hc_mlp"] {
            let p = format!("L{l}.{mix}");
            for s in ["norm", "down", "down_scales", "up", "up_scales"] {
                n(&mut v, format!("{p}.{s}"), false);
            }
        }
        let blk = match t {
            LayerType::LinearAttention => {
                for s in ["conv_w", "A_log", "dt_bias", "norm"] {
                    n(&mut v, format!("L{l}.gdn.{s}"), false);
                }
                "gdn"
            }
            LayerType::FullAttention => {
                for s in ["q_norm", "k_norm", "iq_norm", "ik_norm"] {
                    n(&mut v, format!("L{l}.qsa.{s}"), false);
                }
                "qsa"
            }
        };
        dense(&mut v, format!("L{l}.{blk}.in"));
        dense(&mut v, format!("L{l}.{blk}.out"));
        for s in ["router", "experts", "scale2"] {
            n(&mut v, format!("L{l}.moe.{s}"), false);
        }
        n(&mut v, format!("L{l}.moe.shared"), true);
        dense(&mut v, format!("L{l}.moe.shared_gu"));
        dense(&mut v, format!("L{l}.moe.shared_down"));
    }
    for s in ["norm", "down", "down_scales", "up", "up_scales"] {
        n(&mut v, format!("final.hc.{s}"), false);
    }
    n(&mut v, "lm_head".into(), false);
    n(&mut v, "lm_head_scales".into(), false);
    if mtp_maps {
        for w in ["mtp.fc_embedding", "mtp.fc_hidden", "mtp.L0.hc_attn.down", "mtp.L0.hc_attn.up", "mtp.L0.qsa.in"] {
            n(&mut v, w.into(), false);
            n(&mut v, format!("{w}_scales"), false);
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_and_cover_each_layer() {
        let t = [LayerType::LinearAttention, LayerType::LinearAttention, LayerType::LinearAttention, LayerType::FullAttention];
        let v = weight_names(&t, Some(1), true);
        let mut s: Vec<&str> = v.iter().map(|w| w.name.as_str()).collect();
        s.sort();
        let len = s.len();
        s.dedup();
        assert_eq!(s.len(), len, "duplicate names");
        assert!(s.contains(&"L1.ple.kv") && !s.contains(&"L0.ple.kv"));
        assert!(s.contains(&"L3.qsa.in") && s.contains(&"L2.gdn.out") && !s.contains(&"L3.gdn.in"));
        assert_eq!(v.iter().filter(|w| w.rowscales).count(), 4 * 5 + 1);
    }
}
