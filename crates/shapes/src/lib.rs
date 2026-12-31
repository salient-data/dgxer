//! The model shapes this build serves, generated from the shape file of the model named by `DGX_MODEL` at build time
//! (`kernels/shapes.def` for both Qwen models, `kernels/muse/shapes.def` for Muse Glimmer). The CUDA kernels compile with the same values, so every Rust size
//! that mirrors a kernel takes its value from here.

include!(concat!(env!("OUT_DIR"), "/shapes.rs"));

/// Longest side of a picture, in patches, that the vision tower takes: the rows of its rope table. The tower's kernels
/// and the server, which refuses a longer picture when its request arrives, both take it from here.
pub const VISION_MAX_GRID: usize = 8192;

/// Query heads per KV head (GQA group).
pub const GROUP: usize = NQ / NKV;
/// GDN value heads per key head.
pub const GDN_RATIO: usize = NV / NK;
/// GDN conv width: q, k and v.
pub const GDN_QKV: usize = 2 * NK * GDN_DIM + NV * GDN_DIM;
/// GDN value (and z) width.
pub const GDN_VDIM: usize = NV * GDN_DIM;
/// Hyper-connection stream width.
pub const XW: usize = HC * HIDDEN;
/// Experts one warp lane scans in the per-lane top-k kernels.
pub const EXP_PER_LANE: usize = NEXP / 32;
/// Values in one PLE row (one n-gram head's slice of the embedding): 160 for Qwen3.8, 128 for Qwen4.
pub const PLE_HEAD: usize = PLE_DIM / NGRAM_HEADS;
/// Whether the PLE table's rows are plain BF16 (Qwen4) rather than FP8 with a table scale (Qwen3.8).
pub const PLE_BF16: bool = IS_QWEN4;
/// Bytes of one PLE row as the gather kernel copies it and `ple_kv` reads it (kernels/shapes.cuh
/// PLE_ROW_BYTES): 160 for Qwen3.8 (FP8), 256 for Qwen4 (BF16).
pub const PLE_ROW_BYTES: usize = if PLE_BF16 { 2 * PLE_HEAD } else { PLE_HEAD };
const _: () = assert!(IS_MUSE || PLE_HEAD == if IS_QWEN4 { 128 } else { 160 }, "PLE row values");
const _: () = assert!(IS_MUSE || PLE_ROW_BYTES == if IS_QWEN4 { 256 } else { 160 }, "PLE row bytes");

/// Where this model's test fixtures sit under a crate's `tests/data/`: "" for Qwen3.8 (its fixtures
/// stay where they always were), "qwen4/" for Qwen4 and "muse/" for Muse Glimmer. Tests build a fixture path as
/// `{manifest dir}/tests/data/{FIXTURE_SUBDIR}{name}` (crates/TEST-FIXTURES.md).
pub const FIXTURE_SUBDIR: &str = match FAMILY {
    Family::Qwen38 => "",
    Family::Qwen4 => "qwen4/",
    Family::Muse => "muse/",
};

/// Width of a logits row: `vocab_size` of the config, padding included.
pub const PADDED_VOCAB: usize = match FAMILY {
    Family::Qwen38 | Family::Qwen4 => 248_320,
    Family::Muse => 202_048,
};

/// Whether `MODEL` is `name`. A const fn, because `==` on `&str` is not usable in a const.
pub const fn model_is(name: &str) -> bool {
    let (a, b) = (MODEL.as_bytes(), name.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}
/// This build serves Qwen4. Kernel-mirroring consts use it to pin each model's hand-derived value
/// beside the formula that computes it (`const _: () = assert!(...)`).
pub const IS_QWEN4: bool = model_is("qwen4");
/// This build serves Muse Glimmer: `dgx-muse` is its engine, and `dgx-engine` is empty.
pub const IS_MUSE: bool = model_is("muse");

/// The models this source can be built for. A choice between models is a `match` on [`FAMILY`], not an `if IS_QWEN4`: a
/// further model then fails to compile where it needs a value, and never takes another model's without anyone noticing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Qwen38,
    Qwen4,
    Muse,
}

/// The model this build serves.
pub const FAMILY: Family = if IS_MUSE {
    Family::Muse
} else if IS_QWEN4 {
    Family::Qwen4
} else {
    assert!(model_is("qwen38"), "a model without a Family");
    Family::Qwen38
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derived_values_divide() {
        assert_eq!(NQ % NKV, 0);
        assert_eq!(NV % NK, 0);
        assert_eq!(NEXP % 32, 0);
        assert_eq!(HIDDEN % 256, 0);
        assert_eq!(INTER % 128, 0);
    }

    #[test]
    fn qwen38_values_match_v1() {
        if MODEL == "qwen38" {
            assert_eq!((HIDDEN, RANK, NQ, NV, NEXP, TOPK, INTER), (2560, 320, 24, 48, 512, 10, 640));
            assert_eq!((GDN_QKV, XW, GROUP, GDN_RATIO), (10240, 10240, 12, 3));
        }
    }
}
