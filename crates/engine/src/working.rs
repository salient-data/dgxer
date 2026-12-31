//! What an engine takes beside the packed weights, the key-value pool and the vision tower, before there is an engine
//! to ask: for the check at the server's start.

use dgx_model::config::LayerType;

use crate::{GDN_CONV, GDN_PEND, GDN_STATE, Options, PLE_TOKEN_BYTES, prefill};

/// What a running server holds beyond every size computed here and in [`pool_bytes`](crate::pool_bytes).
///
/// **Measured, not explained.** 2026-12-25, a Qwen3.8 NVFP4 server with image input, 8 lanes, 16 snapshots and a pool
/// of 1M tokens: idle, it held 102.24 GiB. The computed sizes and the packed weights come to 97.28 GiB, so 4.96 GiB
/// stay open. This constant and the 1 GiB of load staging, which the start check also counts and which is freed by
/// then, cover them. Checked on Qwen4 with the same settings the same day: 47.9 GiB held against 48.0 computed with
/// this constant and the staging.
///
/// Part of it, measured on a Qwen4 server on 2026-12-25: 1.48 GiB of the process's own memory and about 0.3 GiB of
/// pinned buffers besides the row cache. The GPU context, the kernel module and the allocator's rounding are
/// candidates for the rest; none is shown.
pub const PROCESS_BYTES: u64 = 4 << 30;

/// [`working_bytes`] by part, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Working {
    /// The prompt pass buffers, and the slots set aside for the rows of one round.
    pub passes: u64,
    /// The lanes' recurrent state.
    pub lanes: u64,
    /// The pinned n-gram row cache.
    pub row_cache: u64,
    /// [`PROCESS_BYTES`].
    pub process: u64,
}

impl Working {
    pub fn total(&self) -> u64 {
        self.passes + self.lanes + self.row_cache + self.process
    }
}

/// Bytes of the prompt pass buffers for passes of `pass_rows` rows, of the lanes' recurrent state, of the pinned
/// n-gram row cache (of the size `ple_cache_bytes` gives it) and [`PROCESS_BYTES`]. `bf16`: the pack's dense format. The
/// snapshots are in [`pool_bytes`](crate::pool_bytes).
pub fn working_bytes(layer_types: &[LayerType], opts: &Options, pass_rows: usize, bf16: bool) -> u64 {
    working(layer_types, opts, pass_rows, bf16, dgx_ple::ReaderConfig::default().cache_bytes as u64).total()
}

/// The parts of [`working_bytes`], with a row cache of `row_cache` bytes.
pub fn working(layer_types: &[LayerType], opts: &Options, pass_rows: usize, bf16: bool, row_cache: u64) -> Working {
    let lanes = opts.lanes.max(1);
    let cap = pass_rows.min(opts.max_ctx);
    let ng = layer_types.iter().filter(|t| matches!(t, LayerType::LinearAttention)).count();
    let passes = prefill::pass_bytes(cap, opts.max_ctx, opts.ix_fp8, bf16) + dgx_moe::prefill::buffer_bytes(cap.min(dgx_moe::prefill::MAX_PREFILL_ROWS));
    // Two bytes an element: each recurrent layer's state, convolution tail and pending rows, per lane.
    let state = 2 * (ng * lanes * (GDN_STATE + GDN_CONV + GDN_PEND)) as u64;
    // The slots set aside for the rows of one round (the most a prompt pass or a decode round has).
    let slots = (cap.max(opts.max_rows) * PLE_TOKEN_BYTES) as u64;
    Working { passes: passes + slots, lanes: state, row_cache, process: PROCESS_BYTES }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lines that size what [`working_bytes`] counts. A runtime comparison needs a GPU; this one reads the source.
    const PASS: &[&str] = &[
        "let swt_buf: DeviceBuffer<f32> = zeros(ctx, total.max(1))?;",
        "tokens: zeros(ctx, cap)?,",
        "x: zeros(ctx, cap * XW)?,",
        "block_in: zeros(ctx, cap * HID)?,",
        "inj_attn: zeros(ctx, cap * dgx_shapes::HC)?,",
        "inj_mlp: zeros(ctx, cap * dgx_shapes::HC)?,",
        "proj: zeros(ctx, cap * GDN_PROJ)?,",
        "core: zeros(ctx, cap * CORE)?,",
        "q: zeros(ctx, cap * dgx_shapes::NQ * dgx_shapes::HEAD_DIM)?,",
        "iq: zeros(ctx, cap * 4 * 128 * ix_elem)?,",
        "scores: zeros(ctx, cap.min(SCORE_ROWS) * score_stride)?,",
        "mask: zeros(ctx, cap * mask_words)?,",
        "mask_check: if pf_topk_setting()? == Some(PfTopk::Check) { Some(zeros(ctx, cap.min(SCORE_ROWS) * mask_words)?) } else { None },",
        "sh_h: zeros(ctx, cap * SHARED_INTER)?,",
        "shared_y: zeros(ctx, cap * HID)?,",
        "y_moe: zeros(ctx, cap * HID)?,",
        "fq: zeros(ctx, cap * XW)?,",
        "sx: zeros(ctx, pfk::sx_floats(cap, XW))?,",
        "qa: zeros(ctx, cap * dense::HC_RANK)?,",
        "sxa: zeros(ctx, pfk::sx_floats(cap, dense::HC_RANK))?,",
        "act: zeros(ctx, cap * dense::HC_RANK)?,",
        "rrms: zeros(ctx, cap * dgx_shapes::HC)?,",
        "xn16: if bf16 { Some(zeros(ctx, cap * XW)?) } else { None },",
        "y: zeros(ctx, cap * HID)?,",
        "e8: zeros(ctx, cap * crate::PLE_TOKEN_BYTES)?,",
        "key: zeros(ctx, cap * XW)?,",
        "value: zeros(ctx, cap * HID)?,",
        "gated: zeros(ctx, cap * XW)?,",
        "normed: zeros(ctx, cap * XW)?,",
        "ple_seq: zeros(ctx, cap + 3 * lanes + 1)?,",
        "snap_slot: zeros(ctx, cap / crate::SNAP_EVERY + lanes + 1)?,",
        "qsa_seqs: zeros(ctx, 4 * lanes)?,",
    ];
    /// The element types, the other sizes of the passes, the lanes' state and the row cache.
    const PASS_TERMS: &[&str] = &[
        "tokens: DeviceBuffer<i32>,",
        "x: DeviceBuffer<u16>,",
        "iq: DeviceBuffer<u8>,",
        "scores: DeviceBuffer<f32>,",
        "mask: DeviceBuffer<u32>,",
        "fq: DeviceBuffer<u8>,",
        "sx: DeviceBuffer<f32>,",
        "qa: DeviceBuffer<u8>,",
        "sxa: DeviceBuffer<f32>,",
        "act: DeviceBuffer<u16>,",
        "rrms: DeviceBuffer<f32>,",
        "e8: DeviceBuffer<u8>,",
        "ple_seq: DeviceBuffer<u32>,",
        "moe: moepf::Prefill::new(ctx, cap.min(moepf::MAX_PREFILL_ROWS))?,",
        "let vis_max = self.opts.max_ctx / 4 + 1;",
        "let score_stride = vis_max.div_ceil(64) * 64;",
        "let mask_words = vis_max.div_ceil(32);",
    ];
    const ENGINE: &[&str] = &[
        "gdn_state: zeros(&ctx, ng * lanes * GDN_STATE)?,",
        "gdn_conv: zeros(&ctx, ng * lanes * GDN_CONV)?,",
        "gdn_pend: zeros(&ctx, ng * lanes * GDN_PEND)?,",
        "gdn_state: DeviceBuffer<u16>,",
        "gdn_conv: DeviceBuffer<u16>,",
        "gdn_pend: DeviceBuffer<u16>,",
    ];

    #[test]
    fn the_engine_allocates_what_working_bytes_counts() {
        let has = |source: &str, line: &str| source.lines().any(|l| l.trim() == line);
        let passes = include_str!("prefill.rs");
        let body = passes.split("fn prefill_buffers(&mut self, cap: usize)").nth(1).unwrap();
        let body = body.split("\n    }\n").next().unwrap();
        let found: Vec<&str> = body.lines().map(str::trim).filter(|l| l.contains("zeros(ctx")).collect();
        assert_eq!(found, PASS, "a pass buffer changed: see prefill::pass_bytes");
        for line in PASS_TERMS {
            assert!(has(passes, line), "prefill.rs no longer has `{line}`: see prefill::pass_bytes");
        }
        for line in ENGINE {
            assert!(has(include_str!("lib.rs"), line), "lib.rs no longer has `{line}`: see working_bytes");
        }
        assert!(has(include_str!("ple_rows.rs"), "Self::start(ctx, hasher, table, max_round_tokens, max_round_tokens * NUM_HEADS)"), "the round reserve changed: see working_bytes");
    }

    #[test]
    fn longer_passes_and_more_lanes_take_more() {
        let layers = [LayerType::LinearAttention, LayerType::FullAttention];
        let opts = Options { max_ctx: 262_144, lanes: 8, ..Options::default() };
        let base = working_bytes(&layers, &opts, 16_384, false);
        assert!(base > PROCESS_BYTES);
        assert!(working_bytes(&layers, &opts, 32_768, false) > base);
        assert!(working_bytes(&layers, &Options { lanes: 16, ..opts }, 16_384, false) > base);
        assert!(working_bytes(&layers, &opts, 16_384, true) > base);
        // A pass is at most the context.
        let short = Options { max_ctx: 4096, ..opts };
        assert_eq!(working_bytes(&layers, &short, 4096, false), working_bytes(&layers, &short, 1 << 20, false));
    }
}
