//! The forward pass: one sequence, R rows per step (decode at R = 1;
//! prefill by repeated steps), every kernel on one stream, capturable into a
//! CUDA graph.
//!
//! Per step, with the residual `X` [R][10240] (4 hyper-connection streams):
//!
//! ```text
//! fwd_embed                                   X = embed[token] x 4 streams
//! per layer l:
//!   (layer 1) ple_gather, ple_kv, ple_gate, ple_conv   X += PLE(X)
//!   hc_pre (attn)                             block_in, inj = mix(X)
//!   GDN: gemv_in (gdn.in), gdn_step           -> core [R][6144]
//!   QSA: gemv_in (qsa.in), qsa_prep, qsa_select_score, qsa_select_topk,
//!        qsa_attend, qsa_attend_merge         -> core [R][6144]
//!   gemv_proj_out                             X += out_proj(core) * 2 sigmoid(inj / 4)
//!   hc_pre (mlp)                              block_in, inj = mix(X)
//!   moe_route, moe_experts                    -> y [R][2560] f32
//!   fwd_combine                               X += bf16(y) * 2 sigmoid(inj / 4)
//! hc_pre (final mixer, no injection)          block_in
//! gemv_lm_head                                logits, top-64 ids and logits, lse
//! (after the step) ple_commit                 PLE conv history
//! ```
//!
//! Every pending hyper-connection combine is materialised right after its
//! block rather than fused into the next mix; the BF16 rounding points are the
//! same either way.
//!
//! The PLE rows come from the PLE reader subsystem ([`PleRows`]): the
//! host submits each step's rows before launch, and the forward waits for them
//! just before `ple_gather`, so the reads overlap the embedding and layer 0.

pub mod copy_index;
pub mod ple_rows;
pub mod media;
mod prefill;
pub use prefill::{PREFILL_SELECT_ROWS, PfTopk, PrefillCursor, pf_topk_check_totals, pf_topk_from, pf_topk_setting};
pub mod staging;
pub mod rope;
pub mod weight_names;
pub mod round_forward;
pub mod vision;

use std::sync::Arc;

use dgx_gpu::{CondKind, Context, DeviceBuffer, Event, Function, GraphExec, HostBuffer, LaunchConfig, Module, Stream, args, sys::CUdeviceptr};
use dgx_kernels::{KernelModule, dense, names};
use dgx_loader::Weights;
use dgx_model::{TextConfig, config::LayerType};
use dgx_moe::{MoeKernels, MoeScratch};

pub use ple_rows::PleRows;
mod pool;
mod insert_check;
use insert_check::{PAGE_GROUPS, Paged};
pub use pool::pool_bytes;
mod working;
pub use working::{PROCESS_BYTES, Working, working, working_bytes};

pub const HID: usize = dgx_shapes::HIDDEN;
pub const XW: usize = dgx_shapes::XW;
/// Columns of a GDN layer's `gdn.in` output: q, k, v (GDN_QKV), z (GDN_VDIM), then a and b (NV each).
/// Qwen3.8: 10240 + 6144 + 96 = 16480.
pub const GDN_PROJ: usize = dgx_shapes::GDN_QKV + dgx_shapes::GDN_VDIM + 2 * dgx_shapes::NV;
/// Columns of a QSA layer's `qsa.in` output (qsa.cu IK_OFF + ID): q and its output gate (NQ x 2 x HEAD_DIM), k and v
/// (NKV x HEAD_DIM each), the indexer's 4 query heads and one key, 128 wide each. Qwen3.8: 13952.
pub const QSA_PROJ: usize = dgx_shapes::NQ * 2 * dgx_shapes::HEAD_DIM + 2 * dgx_shapes::NKV * dgx_shapes::HEAD_DIM + 4 * 128 + 128;
/// Width of the attention output fed to `gemv_proj_out` (GDN: NV x GDN_DIM; QSA: NQ x HEAD_DIM; equal, as
/// gemv.cu asserts). Qwen3.8: 6144.
pub const CORE: usize = dgx_shapes::GDN_VDIM;
const _: () = assert!(dgx_shapes::NQ * dgx_shapes::HEAD_DIM == CORE);
/// Elements of one KV head set of one token (NKV x HEAD_DIM; 512 for both models); a KV page holds K and V of
/// PAGE tokens of it.
const KV_ROW: usize = dgx_shapes::NKV * dgx_shapes::HEAD_DIM;
/// Shared-memory row stride of the FP8 `ple_kv`'s e8 tokens (ple::E8_STRIDE = H + 64 in kernels/ple.cu; 2624 for
/// Qwen3.8). The Qwen4 BF16 `ple_kv` stages nothing in shared memory (32 tokens of 4096 bytes would exceed the
/// 101,376-byte per-block limit, inferred from prefill.cu's largest smem and not queried; ple.cu kv_body), so 0.
const PLE_E8_STRIDE: usize = if dgx_shapes::PLE_BF16 { 0 } else { HID + 64 };
/// Shared-memory token stride of `ple_kv_nvfp4` (ple::NV_STRIDE in kernels/ple.cu; Qwen3.8 only, never used at Qwen4).
const PLE_NV_STRIDE: usize = 1552;
/// Bytes of one e8 token in the PLE gather buffer: NGRAM_HEADS rows of PLE_ROW_BYTES (ple::TOKEN_BYTES in kernels/ple.cu).
/// Qwen3.8: 16 x 160 = 2560 (FP8); Qwen4: 16 x 256 = 4096 (BF16). The NVFP4 tokens are smaller (1536) and use the same buffer.
const PLE_TOKEN_BYTES: usize = dgx_shapes::NGRAM_HEADS * dgx_shapes::PLE_ROW_BYTES;
const _: () = assert!(dgx_shapes::IS_MUSE || PLE_TOKEN_BYTES == if dgx_shapes::IS_QWEN4 { 4096 } else { 2560 }, "PLE token bytes");
/// Threads of `ple_gather`, one uint4 each: NGRAM_HEADS x (PLE_ROW_BYTES / 16) = 160 (Qwen3.8), 256 (Qwen4).
pub(crate) const PLE_GATHER_THREADS: u32 = (dgx_shapes::NGRAM_HEADS * dgx_shapes::PLE_ROW_BYTES / 16) as u32;
const _: () = assert!(dgx_shapes::IS_MUSE || PLE_GATHER_THREADS == if dgx_shapes::IS_QWEN4 { 256 } else { 160 }, "ple_gather threads");
/// Bytes of one e8 token of FP8 rows at Qwen4 (`ple_gather_f8`): NGRAM_HEADS rows of PLE_HEAD (128) bytes = 2048
/// (ple::TOKEN_BYTES_F8). The e8 buffer is sized for the larger BF16 token ([`PLE_TOKEN_BYTES`]) and holds either.
const PLE_TOKEN_BYTES_F8: usize = dgx_shapes::NGRAM_HEADS * dgx_shapes::PLE_HEAD;
/// Threads of `ple_gather_f8` (Qwen4 only), one uint4 each: NGRAM_HEADS x PLE_HEAD / 16 = 128.
pub(crate) const PLE_F8_GATHER_THREADS: u32 = (dgx_shapes::NGRAM_HEADS * dgx_shapes::PLE_HEAD / 16) as u32;
const _: () = assert!(PLE_TOKEN_BYTES_F8 <= PLE_TOKEN_BYTES, "the FP8 token fits the e8 buffer");
/// Threads of `ple_gather_nvfp4` (Qwen3.8 only): 16 rows x 96 bytes / 16.
pub(crate) const PLE_NV_GATHER_THREADS: u32 = 96;
pub const VOCAB: usize = 248320;
/// Blocks a QSA row selects (the indexer's top-k).
pub const QSA_TOPK: usize = 512;
pub const LM_TOPK: usize = dense::LM_TOPK;
/// Most rows in one forward over all its sequences. Each sequence keeps at most 32
/// (`Options::seq_rows`); dense ops above `Options::dense_piece` rows run in pieces.
pub const FWD_MAX_ROWS: usize = 64;
/// One lane's GDN state: NV value heads x GDN_DIM x GDN_DIM BF16 (48 x 128 x 128).
const GDN_STATE: usize = dgx_shapes::NV * dgx_shapes::GDN_DIM * dgx_shapes::GDN_DIM;
/// Conv history: 3 columns of GDN_QKV channels.
const GDN_CONV: usize = 3 * dgx_shapes::GDN_QKV;
/// Pending rows: 32 rows of GDN_QKV + 2 NV (gdn.cu PEND_W: x, a, b; 10336).
const GDN_PEND: usize = 32 * (dgx_shapes::GDN_QKV + 2 * dgx_shapes::NV);
pub const PAGE: usize = 64;
const EPS: f32 = 1e-6;
/// Grid x of `gdn_step` and `gdn_chunk_fwd`: one block per value head (gdn.cu: NV).
const GDN_GRID_X: u32 = dgx_shapes::NV as u32;
/// Grid x of `qsa_attend_merge*`: one block per query row of a kv head (qsa.cu QROWS = ATT_ROWS x GROUP).
const QSA_MERGE_GRID_X: u32 = dgx_kernels::QSA_QROWS as u32;
/// Grid y of the `qsa_attend*` and merge kernels: one per kv head.
const NKV_GRID: u32 = dgx_shapes::NKV as u32;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Gpu(#[from] dgx_gpu::Error),
    #[error(transparent)]
    Moe(#[from] dgx_moe::Error),
    #[error(transparent)]
    Loader(#[from] dgx_loader::Error),
    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Engine options.
#[derive(Clone, Debug)]
pub struct Options {
    /// Longest sequence, in tokens (KV pages and score buffers are sized for it).
    pub max_ctx: usize,
    /// Most rows per step.
    pub max_rows: usize,
    /// FP8 E4M3 KV cache (else BF16).
    pub kv_fp8: bool,
    /// FP8 indexer keys and queries (else BF16).
    pub ix_fp8: bool,
    /// Launch with programmatic dependent launch.
    pub pdl: bool,
    /// Replay untapped steps from a captured CUDA graph per row count.
    pub graphs: bool,
    /// Debug (speculation tests): gdn_step rounds the state to BF16 after every row, as a
    /// one-row step does. Production keeps it FP32 across a launch's rows.
    pub debug_gdn_round_rows: bool,
    /// Debug (speculation tests): QSA attention runs one launch per row (one sequence).
    /// With both debug switches, R rows match R one-row steps bit for bit.
    pub debug_qsa_row_launches: bool,
    /// Lanes: sequences with their own recurrent state (GDN state, conv, pending
    /// rows, indexer ring, PLE history) and page-table row.
    pub lanes: usize,
    /// KV pages in the shared pool (each PAGE tokens of every QSA layer);
    /// `None`: `lanes` x (`max_ctx` / PAGE + 1), a full context per lane.
    pub kv_pages: Option<usize>,
    /// Prefix-cache snapshots of one lane's recurrent state (about 59 MB each).
    pub snapshots: usize,
    /// Most verify rows of one sequence in a forward: draft depth + 1, or a copy window
    /// + 1, at most 32 (GDN pending rows, tokens per sequence per round). Above 9
    /// QSA attention runs each sequence of a forward with more than 9 rows as two
    /// pieces, above 18 as four (`fwd_qsa_pieces`).
    pub seq_rows: usize,
    /// Rows per dense launch (hc_pre, gemv_in, proj_out, lm_head), at most `dense::MAX_ROWS` (32).
    /// A forward with more rows (up to `FWD_MAX_ROWS`) runs each dense op as
    /// pieces of this many rows. Splitting is exact: the dense kernels sum in an order that does
    /// not depend on the row count. Tests set it lower to exercise the split at 32 rows or fewer.
    pub dense_piece: usize,
    /// One past the last id that may be sampled (the tokenizer's ids without its reserved ones), at most [`VOCAB`]. The lm_head stores -inf in logit columns at or above
    /// it, so a padded id is never sampled, listed or counted in the log-sum-exp. `VOCAB`: no padding (the default
    /// for tests and tools; the server sets it from the tokenizer at startup).
    pub real_vocab: usize,
    /// Prompts may hold pictures ([`Engine::set_lane_media`]). Off: the text kernels and no memory for pictures.
    pub vision: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { max_ctx: 16384, max_rows: 8, kv_fp8: true, ix_fp8: false, pdl: true, graphs: true, debug_gdn_round_rows: false, debug_qsa_row_launches: false, lanes: 1, kv_pages: None, snapshots: 0, seq_rows: dgx_kernels::QSA_ATTEND_ROWS, dense_piece: dense::MAX_ROWS, real_vocab: VOCAB, vision: false }
    }
}

/// A named intermediate tensor offered to a [`Tap`] (eager steps only): `rows`
/// rows of `width` elements, BF16 bits or f32.
pub enum TapData<'a> {
    /// A BF16 tensor; the tap may overwrite it and return true to write it
    /// back (per-layer parity feeds the reference state into a layer).
    Bf16(&'a mut [u16]),
    F32(&'a [f32]),
    /// Integer outputs: a QSA layer's selected blocks (`layers.{l}.qsa.sel`,
    /// [rows][512], the first `layers.{l}.qsa.n_sel` of each row valid).
    I32(&'a [i32]),
}

pub type Tap<'a> = dyn FnMut(&str, usize, usize, TapData) -> bool + 'a;

struct Kernels {
    embed: Function,
    combine: Function,
    /// The dense GEMVs: the FP8 kernels, or their `_x2` variants on a BF16-dense
    /// (FP8x2) pack (same arguments, `hc_smem` bytes of shared memory for hc_pre).
    hc_pre: [Function; 3],
    hc_smem: u32,
    gemv_in: [Function; 3],
    /// rc48-l64iqa (F): `gemv_in_m64g8`, one weight pass for 33-64 rows instead of two 32-row launches; None on
    /// an FP8x2 pack (the x2 GEMVs have no 64-row variant).
    gemv_in_m64: Option<Function>,
    proj_out: [Function; 3],
    lm_head: [Function; 3],
    /// The names `hc_pre`, `gemv_in`, `gemv_in_m64`, `proj_out` and `lm_head` were loaded from.
    dense_names: DenseNames,
    gdn: Function,
    /// rc48-l64w: `gdn_step_gs`, `qsa_attend_*_gs` and `qsa_attend_merge_gs`, used by forwards of fewer rows than
    /// sequences (the speculative round's, with idle lanes) unless `DGX_GRID_STRIDE=0` (`gs` false).
    gdn_gs: Function,
    qsa_attend_gs: Function,
    qsa_merge_gs: Function,
    gs: bool,
    qsa_prep: Function,
    qsa_score: Function,
    qsa_topk: Function,
    qsa_attend: Function,
    /// `qsa_attend_*_p2` or `_p4` (by [`Options::seq_rows`]) and `fwd_qsa_pieces`, for forwards with
    /// more than 9 rows of one sequence; `pieces` per sequence.
    qsa_attend_pc: Function,
    pieces: usize,
    qsa_pieces: Function,
    /// The SWITCH between the fused and the piece path (`fwd_qsa_choose`).
    qsa_choose: Function,
    qsa_merge: Function,
    qsa_rows: Function,
    ple_gather: Function,
    /// NVFP4 PLE tables (FP4-Local): `ple_gather_nvfp4`, `ple_kv_nvfp4`. Compiled only into the Qwen3.8 kernels,
    /// so None in a Qwen4 build.
    ple_gather_nv: Option<Function>,
    ple_kv_nv: Option<Function>,
    /// NVFP4 PLE rows in a Qwen4 build (FP4-Local): `ple_gather_nvfp4_bf16`, which writes the BF16 tokens that
    /// `ple_kv` reads. None in a Qwen3.8 build. Chosen by [`ple_rows::PleRows::nvfp4_at_qwen4`].
    ple_gather_nv_bf16: Option<Function>,
    /// FP8 E4M3 PLE rows in a Qwen4 build (the NVIDIA checkpoint): `ple_gather_f8`, `ple_kv_f8`. Compiled only
    /// into the Qwen4 kernels, so None in a Qwen3.8 build (its plain kernels already read FP8 rows). Chosen per
    /// checkpoint from the table's format ([`ple_rows::PleRows::fp8_at_qwen4`]).
    ple_gather_f8: Option<Function>,
    ple_kv_f8: Option<Function>,
    ple_round_done: Function,
    ple_kv: Function,
    ple_gate: Function,
    ple_conv: Function,
    ple_commit: Function,
    nonfinite_scan: Function,
    moe: MoeKernels,
    score_smem: u32,
    attend_smem: u32,
}

/// The kernel names [`Kernels`]' dense handles were loaded from (per row variant m8 / m16 / m32), so the bf16 dense
/// mode's dispatch log names the handle each launch uses.
struct DenseNames {
    hc_pre: [&'static std::ffi::CStr; 3],
    gemv_in: [&'static std::ffi::CStr; 3],
    gemv_in_m64: Option<&'static std::ffi::CStr>,
    proj_out: [&'static std::ffi::CStr; 3],
    lm_head: [&'static std::ffi::CStr; 3],
}

/// Which decode dense GEMV and hc_pre kernels the weights' target entries need: the FP8 kernels, their `_x2`
/// variants (an FP8x2 pack, [`Manifest::dense_x2`](dgx_loader::Manifest::dense_x2)) or their `_bf16` variants (a
/// native BF16 pack, the bf16 dense mode, [`Manifest::dense_bf16`](dgx_loader::Manifest::dense_bf16)). All take the
/// same arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseKernels {
    Fp8,
    X2,
    Bf16,
}

impl DenseKernels {
    /// The kernels a pack's manifest needs.
    pub fn of(m: &dgx_loader::Manifest) -> Self {
        if m.dense_bf16() {
            DenseKernels::Bf16
        } else if m.dense_x2() {
            DenseKernels::X2
        } else {
            DenseKernels::Fp8
        }
    }
}

impl Kernels {
    /// `dk`: the format of the weights' target dense GEMV entries ([`DenseKernels::of`]).
    fn load(m: &Arc<Module>, km: &KernelModule, o: &Options, dk: DenseKernels) -> Result<Self> {
        let f = |n: &std::ffi::CStr| m.function(n);
        let three = |a: [&std::ffi::CStr; 3]| -> Result<[Function; 3]> { Ok([f(a[0])?, f(a[1])?, f(a[2])?]) };
        let (hc_names, hc_smem) = match dk {
            DenseKernels::X2 => (names::HC_PRE_X2, dense::HC_PRE_X2_SMEM_BYTES),
            DenseKernels::Bf16 => (names::HC_PRE_BF16, dense::HC_PRE_SMEM_BYTES),
            DenseKernels::Fp8 => (names::HC_PRE, dense::HC_PRE_SMEM_BYTES),
        };
        // The names each dense handle is loaded from, kept beside the handles (DenseNames) for the dispatch log.
        let dense_names = DenseNames {
            hc_pre: hc_names,
            gemv_in: match dk {
                DenseKernels::X2 => names::GEMV_IN_X2,
                DenseKernels::Bf16 => names::GEMV_IN_BF16,
                DenseKernels::Fp8 => names::GEMV_IN,
            },
            gemv_in_m64: match dk {
                DenseKernels::X2 => None,
                DenseKernels::Bf16 => Some(names::GEMV_IN_BF16_M64G8),
                DenseKernels::Fp8 => Some(names::GEMV_IN_M64G8),
            },
            proj_out: match dk {
                DenseKernels::X2 => names::GEMV_PROJ_OUT_X2,
                DenseKernels::Bf16 => names::GEMV_PROJ_OUT_BF16,
                DenseKernels::Fp8 => names::GEMV_PROJ_OUT,
            },
            lm_head: match dk {
                DenseKernels::X2 => names::GEMV_LM_HEAD_X2,
                DenseKernels::Bf16 => names::GEMV_LM_HEAD_BF16,
                DenseKernels::Fp8 => names::GEMV_LM_HEAD,
            },
        };
        let hc_pre = three(hc_names)?;
        for k in &hc_pre {
            k.set_max_dynamic_shared_mem(hc_smem)?;
        }
        let gdn = f(names::GDN_STEP)?;
        gdn.set_max_dynamic_shared_mem(dgx_kernels::GDN_STEP_SMEM)?;
        let gdn_gs = f(names::GDN_STEP_GS)?;
        gdn_gs.set_max_dynamic_shared_mem(dgx_kernels::GDN_STEP_SMEM)?;
        let (prep, score, score_smem, attend, attend_smem) = match (o.kv_fp8, o.ix_fp8) {
            (kv8, ix8) => (
                match (kv8, ix8, o.vision) {
                    (true, true, false) => names::QSA_PREP_KV8_IX8,
                    (true, false, false) => names::QSA_PREP_KV8_IX16,
                    (false, true, false) => names::QSA_PREP_KV16_IX8,
                    (false, false, false) => names::QSA_PREP_KV16_IX16,
                    (true, true, true) => names::QSA_PREP_MM_KV8_IX8,
                    (true, false, true) => names::QSA_PREP_MM_KV8_IX16,
                    (false, true, true) => names::QSA_PREP_MM_KV16_IX8,
                    (false, false, true) => names::QSA_PREP_MM_KV16_IX16,
                },
                if ix8 { names::QSA_SELECT_SCORE_IX8 } else { names::QSA_SELECT_SCORE_IX16 },
                if ix8 { dgx_kernels::QSA_SELECT_SCORE_IX8_SMEM } else { dgx_kernels::QSA_SELECT_SCORE_IX16_SMEM },
                if kv8 { names::QSA_ATTEND_KV8 } else { names::QSA_ATTEND_KV16 },
                if kv8 { km.attend_kv8_smem } else { km.attend_kv16_smem },
            ),
        };
        let pieces = dgx_kernels::qsa_pieces(o.seq_rows).max(2);
        let qsa_attend_pc = f(match (pieces, o.kv_fp8) {
            (2, true) => names::QSA_ATTEND_KV8_P2,
            (2, false) => names::QSA_ATTEND_KV16_P2,
            (_, true) => names::QSA_ATTEND_KV8_P4,
            (_, false) => names::QSA_ATTEND_KV16_P4,
        })?;
        qsa_attend_pc.set_max_dynamic_shared_mem(attend_smem)?;
        let qsa_score = f(score)?;
        qsa_score.set_max_dynamic_shared_mem(score_smem)?;
        let qsa_attend = f(attend)?;
        qsa_attend.set_max_dynamic_shared_mem(attend_smem)?;
        let qsa_attend_gs = f(if o.kv_fp8 { names::QSA_ATTEND_KV8_GS } else { names::QSA_ATTEND_KV16_GS })?;
        qsa_attend_gs.set_max_dynamic_shared_mem(attend_smem)?;
        let ple_kv = f(names::PLE_KV)?;
        if PLE_E8_STRIDE > 0 {
            // (Qwen4's BF16 ple_kv uses no dynamic shared memory, so its attribute is left alone.)
            ple_kv.set_max_dynamic_shared_mem((o.max_rows.min(dense::MAX_ROWS).div_ceil(8) * 8 * PLE_E8_STRIDE) as u32)?;
        }
        // Qwen4 expands NVFP4 rows to BF16 tokens in the gather and has no NVFP4 key/value kernel.
        let ple_gather_nv_bf16 = if dgx_shapes::IS_QWEN4 { Some(f(names::PLE_GATHER_NVFP4_BF16)?) } else { None };
        let (ple_gather_nv, ple_kv_nv) = if dgx_shapes::PLE_BF16 {
            (None, None)
        } else {
            let kv_nv = f(names::PLE_KV_NVFP4)?;
            kv_nv.set_max_dynamic_shared_mem((o.max_rows.min(dense::MAX_ROWS).div_ceil(8) * 8 * PLE_NV_STRIDE) as u32)?;
            (Some(f(names::PLE_GATHER_NVFP4)?), Some(kv_nv))
        };
        let (ple_gather_f8, ple_kv_f8) = if dgx_shapes::IS_QWEN4 {
            // (ple_kv_f8 reads its tokens from global memory like the BF16 ple_kv: no dynamic shared memory.)
            (Some(f(names::PLE_GATHER_F8)?), Some(f(names::PLE_KV_F8)?))
        } else {
            (None, None)
        };
        Ok(Self {
            embed: f(names::FWD_EMBED)?,
            combine: f(names::FWD_COMBINE)?,
            hc_pre,
            hc_smem,
            gemv_in: three(dense_names.gemv_in)?,
            gemv_in_m64: match dense_names.gemv_in_m64 {
                Some(n) => Some(f(n)?),
                None => None,
            },
            proj_out: three(dense_names.proj_out)?,
            lm_head: three(dense_names.lm_head)?,
            dense_names,
            gdn,
            gdn_gs,
            qsa_attend_gs,
            qsa_merge_gs: f(names::QSA_ATTEND_MERGE_GS)?,
            gs: std::env::var("DGX_GRID_STRIDE").map_or(true, |v| v.trim() != "0"),
            qsa_prep: f(prep)?,
            qsa_score,
            qsa_topk: f(names::QSA_SELECT_TOPK)?,
            qsa_attend,
            qsa_attend_pc,
            pieces,
            qsa_pieces: f(names::FWD_QSA_PIECES)?,
            qsa_choose: f(names::FWD_QSA_CHOOSE)?,
            qsa_merge: f(names::QSA_ATTEND_MERGE)?,
            qsa_rows: f(names::FWD_QSA_ROWS)?,
            ple_gather: f(names::PLE_GATHER)?,
            ple_gather_nv,
            ple_kv_nv,
            ple_gather_nv_bf16,
            ple_gather_f8,
            ple_kv_f8,
            ple_round_done: f(names::PLE_ROUND_DONE)?,
            ple_kv,
            ple_gate: f(names::PLE_GATE)?,
            ple_conv: f(names::PLE_CONV)?,
            ple_commit: f(names::PLE_COMMIT)?,
            nonfinite_scan: f(names::NONFINITE_SCAN)?,
            // A bf16 dense pack's shared experts are T16: moe_experts_w16 (MoeKernels::w16).
            moe: if dk == DenseKernels::Bf16 { MoeKernels::load(m)?.with_bf16(m)? } else { MoeKernels::load(m)? },
            score_smem,
            attend_smem,
        })
    }
}

#[track_caller] // DGX_MEM_TRACE names the line that called zeros, not this one.
fn zeros<T: Copy>(ctx: &Arc<Context>, n: usize) -> Result<DeviceBuffer<T>> {
    let mut b = DeviceBuffer::alloc(ctx, n.max(1))?;
    b.memset_u8(0)?;
    Ok(b)
}

/// Activations and scratch, sized for `max_rows`.
/// One lane's asynchronous insert check: its region lists and flag word in mapped host memory, which the
/// scan kernels read and write, and the event recorded after its scans.
struct NfLane {
    regions: HostBuffer<u32>,
    flag: HostBuffer<u32>,
    done: Event,
}

struct Buffers {
    x: DeviceBuffer<u16>,
    block_in: DeviceBuffer<u16>,
    inj_attn: DeviceBuffer<u16>,
    inj_mlp: DeviceBuffer<u16>,
    inj_final: DeviceBuffer<u16>,
    proj: DeviceBuffer<u16>,
    core: DeviceBuffer<u16>,
    // hc_pre scratch (barrier zeroed once).
    hc_p: DeviceBuffer<f32>,
    hc_rrms: DeviceBuffer<f32>,
    hc_act: DeviceBuffer<u16>,
    hc_bar: DeviceBuffer<u32>,
    // proj_out scratch (counters zeroed once).
    po_part: DeviceBuffer<f32>,
    po_ctr: DeviceBuffer<u32>,
    // lm_head.
    logits: DeviceBuffer<f32>,
    lm_key: DeviceBuffer<u32>,
    lm_idx: DeviceBuffer<u32>,
    lm_stats: DeviceBuffer<f32>,
    lm_ctr: DeviceBuffer<u32>,
    top_logit: DeviceBuffer<f32>,
    top_idx: DeviceBuffer<u32>,
    lse: DeviceBuffer<f32>,
    // QSA.
    q: DeviceBuffer<u16>,
    iq: DeviceBuffer<u8>,
    scores: DeviceBuffer<f32>,
    score_stride: usize,
    sel: DeviceBuffer<i32>,
    n_sel: DeviceBuffer<i32>,
    topk_scratch: DeviceBuffer<i32>,
    part: DeviceBuffer<f32>,
    /// Debug: per-row QSA descriptors (int4 per row).
    qsa_rows: DeviceBuffer<i32>,
    /// `fwd_qsa_pieces` output: [pieces x lanes] int4.
    qsa_pieces: DeviceBuffer<i32>,
    // PLE.
    e8: DeviceBuffer<u8>,
    key: DeviceBuffer<u16>,
    value: DeviceBuffer<u16>,
    gated: DeviceBuffer<u16>,
    normed: DeviceBuffer<u16>,
    hist: DeviceBuffer<u16>,
}

/// Sequence state for every layer: per lane, the GDN slots, indexer ring and
/// page-table row; the KV and compressed-key caches as one pool of pages.
///
/// Layouts: gdn_state [gdn layer][lane][GDN_STATE] (likewise gdn_conv,
/// gdn_pend); ring [qsa layer][lane][16][128]; kv [qsa layer][page][...];
/// table [lane][pages_per_lane] physical page ids; snapshots
/// [snapshot][gdn layer][GDN_STATE] and so on, one lane's recurrent state each.
struct State {
    gdn_state: DeviceBuffer<u16>,
    gdn_conv: DeviceBuffer<u16>,
    gdn_pend: DeviceBuffer<u16>,
    kv: DeviceBuffer<u8>,
    ck: DeviceBuffer<u8>,
    ring: DeviceBuffer<u16>,
    table: DeviceBuffer<i32>,
    /// Pages in the pool.
    pages: usize,
    /// Width of a page-table row.
    pages_per_lane: usize,
    lanes: usize,
    snap_state: DeviceBuffer<u16>,
    snap_conv: DeviceBuffer<u16>,
    snap_ring: DeviceBuffer<u16>,
    snap_hist: DeviceBuffer<u16>,
    snapshots: usize,
    /// [`Engine::cached_state_finite`]'s region list (page or snapshot-slot indices) and its flag word.
    nf_regions: DeviceBuffer<u32>,
    nf_flag: DeviceBuffer<u32>,
    /// The asynchronous insert checks' slots, two per lane ([`Engine::cached_state_check_start`]).
    nf_lane: Vec<NfLane>,
    /// [`Engine::sync_bounded`]'s event.
    sync_ev: Event,
    /// The MTP layer's attention state (when the checkpoint has one), BF16 KV and
    /// indexer keys indexed by the same physical pages as the target's, so the
    /// prefix cache shares them with the target's: kv [pages][2][64][512],
    /// ck [pages][16][128], ring [lanes][RING / 128][128]; snapshots of the ring have the same shape.
    mtp: bool,
    mtp_kv: DeviceBuffer<u16>,
    mtp_ck: DeviceBuffer<u16>,
    mtp_ring: DeviceBuffer<u16>,
    snap_mtp_ring: DeviceBuffer<u16>,
}

/// Elements of one lane's slot in the per-lane buffers.
const RING: usize = dgx_kernels::QSA_RING_ROWS * 128;
const HIST: usize = 9 * XW;

/// Prefix-cache snapshot spacing: a prefill pass can snapshot a lane's state
/// after every row whose position is a multiple of this.
pub const SNAP_EVERY: usize = 2048;

/// Snapshot boundaries a pass of `n` rows from `pos0` crosses: positions
/// p in (pos0, pos0 + n] with p % SNAP_EVERY == 0.
pub fn snap_boundaries(pos0: usize, n: usize) -> usize {
    (pos0 + n) / SNAP_EVERY - pos0 / SNAP_EVERY
}

/// Which sequences a forward serves: `n_seq` sequences addressed through their
/// descriptors from `lane`'s state (the single-sequence forward: 1, the current lane;
/// the multi-sequence forward: n, 0).
#[derive(Clone, Copy)]
struct Fwd {
    n_seq: u32,
    lane: usize,
}

/// Host-written, device-mapped step inputs.
struct HostIn {
    tokens: HostBuffer<i32>,
    gdn_seqs: HostBuffer<i32>,
    qsa_seqs: HostBuffer<i32>,
    ple_seq: HostBuffer<u32>,
    /// [`Engine::fold_lane`]'s GDN descriptor, apart from the rounds' `gdn_seqs`. Device
    /// memory written by a staged (stream-ordered) upload: folds enqueued back to
    /// back must each read their own lane, which a host-mapped word rewritten
    /// before the earlier fold's kernels run would not give.
    fold_seq: DeviceBuffer<i32>,
}

/// Output of one step, read back from the device.
#[derive(Clone, Debug)]
pub struct StepOut {
    /// Per row: the 64 most likely tokens, most likely first (ties by lower id).
    pub top_idx: Vec<[u32; LM_TOPK]>,
    pub top_logit: Vec<[f32; LM_TOPK]>,
    pub lse: Vec<f32>,
}

/// The record of `module`, one of this build's kernel modules, for an engine with a context of `max_ctx` tokens. The
/// record follows from the image the module was loaded from, so its sizes are those the kernels were compiled with;
/// [`KernelModule::check`] confirms it on the module the driver holds.
fn kernel_module(module: &Arc<Module>, max_ctx: usize) -> Result<&'static KernelModule> {
    dgx_kernels::loaded(module.image(), module.function(names::QSA_UNION_TEST).is_ok(), max_ctx).map_err(Error::Other)
}

pub struct Engine {
    pub ctx: Arc<Context>,
    pub module: Arc<Module>,
    /// The record of `module`: the context it serves and its kernels' sizes.
    pub kernels: &'static KernelModule,
    pub stream: Stream,
    /// Captures the bodies of the QSA path SWITCH while `stream` captures a forward.
    qsa_branch: Stream,
    pub weights: Weights,
    opts: Options,
    k: Kernels,
    /// The dense kernels the pack needs ([`DenseKernels::of`]); prefill dispatches on it too.
    dk: DenseKernels,
    moe: MoeScratch,
    layer_types: Vec<LayerType>,
    gdn_index: Vec<Option<usize>>,
    qsa_index: Vec<Option<usize>>,
    ple_layer: Option<usize>,
    b: Buffers,
    st: State,
    host: HostIn,
    cos_sin: DeviceBuffer<u16>,
    media: Option<media::MediaState>,
    pub ple: PleRows,
    ple_scale: f32,
    /// Tokens in the sequence so far.
    pub pos: usize,
    /// Speculative rounds (round_forward): GDN deferred commit, and no PLE
    /// wait or ple_commit inside the forward (the round graph does both).
    pub spec: bool,
    /// Seconds spent in host-side step preparation (PLE row reads), cumulative.
    pub prepare_secs: f64,
    /// Captured forward per lane and row count (index lane * (max_rows + 1) + r), made
    /// on first use: the lane's state and page-row pointers are baked into the graph.
    graphs: Vec<Option<GraphExec>>,
    /// Layer-major prefill buffers, allocated by the first prefill.
    pf: Option<prefill::Prefill>,
    /// Milliseconds per phase of the last prefill, when DGX_PREFILL_PROFILE is set.
    pub prefill_profile: Vec<(String, f64)>,
    /// Diagnosis: when Some, every layer of a prefill pass appends its
    /// sublayer inputs ("layers.{l}.attn_hc.block_input", "layers.{l}.mlp_hc.block_input":
    /// the pass's rows x 2560 BF16 bits), named as the decode step's taps. Synchronizes
    /// the stream per sublayer: never set it while serving.
    pub prefill_capture: Option<Vec<(String, Vec<u16>)>>,
    /// Diagnosis: a prefill pass computes its MoE sublayers (router,
    /// routed experts and shared expert) with the decode kernels, 32 rows at a
    /// time, through a host round trip. Very slow; never set it while serving.
    pub debug_prefill_moe_decode: bool,
    /// Non-blocking uploads for the prefill and lane setup (see staging.rs).
    staging: staging::Staging,
    /// The open layer-major prefill pass, between prefill_begin and prefill_finish.
    pass: Option<prefill::Pass>,
    /// Per layer, the routed experts' activation input_scale (gate/up, down);
    /// the prefill MoE (W4A4) needs them. Set by [`set_moe_input_scales`](Self::set_moe_input_scales).
    moe_input_scales: Vec<(f32, f32)>,
    /// Option B, per layer: the down projection's activation scale per expert on the device
    /// (`dgx_moe::input_scales_dn_e`), or None to use the per-layer scale. Set by
    /// [`set_moe_dn_scales_e`](Self::set_moe_dn_scales_e); empty means None for every layer.
    moe_dn_e: Vec<Option<DeviceBuffer<f32>>>,
    /// With [`record_weight_names`](Self::record_weight_names): every name `w()` and `rs()`
    /// looked up since (rs() names carry the `_rowscales` suffix).
    names_seen: Option<std::sync::Mutex<std::collections::BTreeSet<String>>>,
    /// The lane `step`, `reset` and the prefill run on (0 unless the scheduler
    /// sets it). The speculative round keeps 0 and addresses lanes through its
    /// descriptors.
    pub lane: usize,
}

impl Engine {
    pub fn new(
        ctx: Arc<Context>,
        module: Arc<Module>,
        weights: Weights,
        cfg: &TextConfig,
        ple: PleRows,
        ple_scale: f32,
        opts: Options,
    ) -> Result<Self> {
        let max_rows = opts.max_rows;
        let stream = Stream::new(&ctx)?;
        let dk = DenseKernels::of(&weights.manifest);
        let kernels = kernel_module(&module, opts.max_ctx)?;
        let k = Kernels::load(&module, kernels, &opts, dk)?;
        let r = opts.max_rows;
        // Rows of one forward, over all its sequences, up to FWD_MAX_ROWS: the dense kernels take
        // up to 32 per launch and run larger forwards in `dense_piece`-row pieces. QSA attends at
        // most `seq_rows` rows per sequence, which the caller keeps to.
        assert!(r <= FWD_MAX_ROWS, "{r} rows per forward");
        assert!((1..=dense::MAX_ROWS).contains(&opts.dense_piece), "dense_piece {} (1..=32)", opts.dense_piece);
        assert!(opts.seq_rows <= 32, "{} rows per sequence (GDN pending rows, tokens per round)", opts.seq_rows);
        let layer_types = cfg.layer_types.clone();
        let (mut ng, mut nq) = (0, 0);
        let mut gdn_index = vec![None; layer_types.len()];
        let mut qsa_index = vec![None; layer_types.len()];
        for (l, t) in layer_types.iter().enumerate() {
            match t {
                LayerType::LinearAttention => {
                    gdn_index[l] = Some(ng);
                    ng += 1;
                }
                LayerType::FullAttention => {
                    qsa_index[l] = Some(nq);
                    nq += 1;
                }
            }
        }
        let ple_layer = cfg.ple_layer_ids.first().map(|&i| i - 1);
        let lanes = opts.lanes.max(1);
        let pages_per_lane = opts.max_ctx.div_ceil(PAGE) + 1;
        let pages = opts.kv_pages.unwrap_or(lanes * pages_per_lane);
        let n_snap = opts.snapshots;
        let kv_elem = if opts.kv_fp8 { 1 } else { 2 };
        let ix_elem = if opts.ix_fp8 { 1 } else { 2 };
        let score_stride = (opts.max_ctx / 4).div_ceil(64) * 64;
        let b = Buffers {
            x: zeros(&ctx, r * XW)?,
            block_in: zeros(&ctx, r * HID)?,
            inj_attn: zeros(&ctx, r * dgx_shapes::HC)?,
            inj_mlp: zeros(&ctx, r * dgx_shapes::HC)?,
            inj_final: zeros(&ctx, r * dgx_shapes::HC)?,
            proj: zeros(&ctx, r * GDN_PROJ)?,
            core: zeros(&ctx, r * CORE)?,
            hc_p: zeros(&ctx, dense::HC_P_FLOATS)?,
            hc_rrms: zeros(&ctx, dense::HC_RRMS_FLOATS)?,
            hc_act: zeros(&ctx, dense::HC_ACT_ELEMS)?,
            hc_bar: zeros(&ctx, 1)?,
            po_part: zeros(&ctx, dense::PROJ_OUT_PARTIAL_FLOATS)?,
            po_ctr: zeros(&ctx, dense::PROJ_OUT_COUNTERS)?,
            logits: zeros(&ctx, r * VOCAB)?,
            lm_key: zeros(&ctx, dense::LM_CAND)?,
            lm_idx: zeros(&ctx, dense::LM_CAND)?,
            lm_stats: zeros(&ctx, 2 * dense::LM_STATS)?,
            lm_ctr: zeros(&ctx, 1)?,
            top_logit: zeros(&ctx, r * LM_TOPK)?,
            top_idx: zeros(&ctx, r * LM_TOPK)?,
            lse: zeros(&ctx, r)?,
            q: zeros(&ctx, r * dgx_shapes::NQ * dgx_shapes::HEAD_DIM)?,
            iq: zeros(&ctx, r * 4 * 128 * ix_elem)?,
            scores: zeros(&ctx, r * score_stride)?,
            score_stride,
            sel: zeros(&ctx, r * 512)?,
            n_sel: zeros(&ctx, r)?,
            topk_scratch: zeros(&ctx, r * dgx_kernels::QSA_TOPK_SCRATCH_PER_ROW)?,
            // Two or four pieces per sequence when one may verify more than 9 rows.
            part: zeros(&ctx, lanes * dgx_kernels::qsa_pieces(opts.seq_rows) * dgx_kernels::QSA_ATTEND_PART_PER_SEQ)?,
            qsa_rows: zeros(&ctx, r * 4)?,
            qsa_pieces: zeros(&ctx, 4 * lanes * 4)?,
            // e8: r tokens of NGRAM_HEADS x PLE_ROW_BYTES (2560 B for Qwen3.8, 4096 B for Qwen4)
            e8: zeros(&ctx, r * PLE_TOKEN_BYTES)?,
            key: zeros(&ctx, r * XW)?,
            value: zeros(&ctx, r * HID)?,
            gated: zeros(&ctx, r * XW)?,
            normed: zeros(&ctx, r * XW)?,
            hist: zeros(&ctx, lanes * HIST)?,
        };
        let staging = staging::Staging::new(&ctx)?;
        let mtp = weights.ptr("mtp.fc_hidden").is_some();
        // In host memory, a few MB for all lanes: not in pool_bytes.
        let lane_list = insert_check::list_len(nq, ng, pages_per_lane, n_snap);
        let st = State {
            gdn_state: zeros(&ctx, ng * lanes * GDN_STATE)?,
            gdn_conv: zeros(&ctx, ng * lanes * GDN_CONV)?,
            gdn_pend: zeros(&ctx, ng * lanes * GDN_PEND)?,
            kv: zeros(&ctx, nq * pages * 2 * PAGE * KV_ROW * kv_elem)?,
            ck: zeros(&ctx, nq * pages * 16 * 128 * ix_elem)?,
            ring: zeros(&ctx, nq * lanes * RING)?,
            table: {
                // Lane l starts with pages l * pages_per_lane .. (identity at lane 0, as before);
                // the scheduler rewrites rows from its page pool (set_page_row).
                let w = lanes * pages_per_lane;
                let mut t = DeviceBuffer::<i32>::alloc(&ctx, w)?;
                t.copy_from_host(&(0..w as i32).map(|i| i.min(pages as i32 - 1)).collect::<Vec<_>>())?;
                t
            },
            pages,
            pages_per_lane,
            lanes,
            snap_state: zeros(&ctx, (n_snap * ng * GDN_STATE).max(1))?,
            snap_conv: zeros(&ctx, (n_snap * ng * GDN_CONV).max(1))?,
            snap_ring: zeros(&ctx, (n_snap * nq * RING).max(1))?,
            snap_hist: zeros(&ctx, (n_snap * HIST).max(1))?,
            snapshots: n_snap,
            // Every region list of one check, end to end: the paged buffers, then each snapshot's slots.
            nf_regions: zeros(&ctx, insert_check::list_len(nq, ng, pages, n_snap))?,
            nf_flag: zeros(&ctx, 1)?,
            // Two check slots per lane (a finished turn, a prompt end); each covers at most one lane's page row
            // (pages_per_lane) and all snapshots.
            sync_ev: Event::new(&ctx)?,
            nf_lane: (0..2 * lanes)
                .map(|_| -> Result<NfLane> {
                    Ok(NfLane { regions: HostBuffer::alloc_zeroed(&ctx, lane_list)?, flag: HostBuffer::alloc_zeroed(&ctx, 1)?, done: Event::new(&ctx)? })
                })
                .collect::<Result<Vec<_>>>()?,
            mtp,
            mtp_kv: zeros(&ctx, if mtp { pages * 2 * PAGE * KV_ROW } else { 1 })?,
            mtp_ck: zeros(&ctx, if mtp { pages * 16 * 128 } else { 1 })?,
            mtp_ring: zeros(&ctx, if mtp { lanes * RING } else { 1 })?,
            snap_mtp_ring: zeros(&ctx, if mtp { (n_snap * RING).max(1) } else { 1 })?,
        };
        let host = HostIn {
            tokens: HostBuffer::alloc_zeroed(&ctx, r)?,
            gdn_seqs: HostBuffer::alloc_zeroed(&ctx, 4 * lanes)?,
            qsa_seqs: HostBuffer::alloc_zeroed(&ctx, 4 * lanes)?,
            ple_seq: HostBuffer::alloc_zeroed(&ctx, r + 3 * lanes)?,
            fold_seq: DeviceBuffer::<i32>::alloc(&ctx, 4)?,
        };
        let mut cos_sin = DeviceBuffer::<u16>::alloc(&ctx, (opts.max_ctx + 16) * 64)?;
        let table = rope::cos_sin_table(opts.max_ctx + 16, cfg.rope_parameters.rope_theta);
        cos_sin.copy_from_host(&table)?;
        let media = if opts.vision { Some(media::MediaState::new(&ctx, module.function(names::FWD_EMBED_MEDIA)?, table, lanes, opts.max_ctx)?) } else { None };
        let moe = MoeScratch::new(&ctx, r)?;
        let qsa_branch = Stream::new(&ctx)?;
        Ok(Self {
            ctx,
            module,
            kernels,
            stream,
            qsa_branch,
            weights,
            opts,
            k,
            dk,
            moe,
            layer_types,
            gdn_index,
            qsa_index,
            ple_layer,
            b,
            st,
            host,
            cos_sin,
            media,
            ple,
            ple_scale,
            pos: 0,
            spec: false,
            prepare_secs: 0.0,
            graphs: (0..lanes * (max_rows + 1)).map(|_| None).collect(),
            pf: None,
            prefill_profile: Vec::new(),
            prefill_capture: None,
            debug_prefill_moe_decode: false,
            staging,
            pass: None,
            moe_input_scales: Vec::new(),
            moe_dn_e: Vec::new(),
            names_seen: None,
            lane: 0,
        })
    }

    pub fn options(&self) -> &Options {
        &self.opts
    }

    /// Starts a new sequence on the current lane: clears its recurrent state, the
    /// PLE history and context.
    /// Stream-ordered, without a host wait (rounds of other lanes may be queued).
    pub fn reset(&mut self) -> Result<()> {
        self.clear_lane(self.lane)?;
        self.ple.reset(self.lane);
        self.pos = 0;
        self.pass = None;
        Ok(())
    }

    /// Lanes of per-sequence state.
    pub fn lanes(&self) -> usize {
        self.st.lanes
    }

    /// A hash of everything lane `lane` owns (tests): its GDN state, conv window and
    /// pending rows in every GDN layer, its indexer-key ring in every QSA layer, its PLE
    /// history, and the first `n_pages` pages of its page-table row in the KV and
    /// compressed-key pools of every QSA layer.
    pub fn lane_fingerprint(&self, lane: usize, n_pages: usize) -> Result<u64> {
        self.stream.synchronize()?;
        let mut h = 0xcbf29ce484222325u64;
        let mut eat = |b: &[u8]| {
            for &x in b {
                h = (h ^ x as u64).wrapping_mul(0x100000001b3);
            }
        };
        let lanes = self.st.lanes;
        let bytes16 = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        for (buf, n) in [(&self.st.gdn_state, GDN_STATE), (&self.st.gdn_conv, GDN_CONV), (&self.st.gdn_pend, GDN_PEND)] {
            let all = buf.to_vec()?;
            for g in 0..all.len() / (lanes * n) {
                eat(&bytes16(&all[(g * lanes + lane) * n..][..n]));
            }
        }
        let ring = self.st.ring.to_vec()?;
        for qi in 0..ring.len() / (lanes * RING) {
            eat(&bytes16(&ring[(qi * lanes + lane) * RING..][..RING]));
        }
        eat(&bytes16(&self.b.hist.to_vec()?[lane * HIST..][..HIST]));
        let table = self.st.table.to_vec()?;
        let row = &table[lane * self.st.pages_per_lane..][..n_pages];
        let (kv_elem, ix_elem, pages) = (if self.opts.kv_fp8 { 1 } else { 2 }, if self.opts.ix_fp8 { 1 } else { 2 }, self.st.pages);
        let (kv, ck) = (self.st.kv.to_vec()?, self.st.ck.to_vec()?);
        let (kvp, ckp) = (2 * PAGE * KV_ROW * kv_elem, 16 * 128 * ix_elem);
        for qi in 0..kv.len() / (pages * kvp) {
            for &p in row {
                eat(&kv[(qi * pages + p as usize) * kvp..][..kvp]);
                eat(&ck[(qi * pages + p as usize) * ckp..][..ckp]);
            }
        }
        Ok(h)
    }

    /// [`lane_fingerprint`](Self::lane_fingerprint) over exactly the first `rows` written rows, copying only lane
    /// `lane`'s slots and pages (tests): the GDN state, conv window and pending rows, the indexer ring and PLE
    /// history as there, then in every QSA layer the KV rows 0..rows of every KV head (page layout
    /// [NKV][PAGE][2 HEAD_DIM], qsa_prefill.cu) and the compressed keys of complete 4-row groups (16 a page). Bytes
    /// past `rows` in the last page (stale from an earlier use of the page) are not hashed, and the pool is never
    /// copied whole. At a multiple of PAGE rows it eats the same bytes in the same order as lane_fingerprint.
    /// Not cleared by reset: gdn_pend (hashed whole, as there).
    pub fn lane_fingerprint_rows(&self, lane: usize, rows: usize) -> Result<u64> {
        self.stream.synchronize()?;
        let mut h = 0xcbf29ce484222325u64;
        let mut eat = |b: &[u8]| {
            for &x in b {
                h = (h ^ x as u64).wrapping_mul(0x100000001b3);
            }
        };
        let lanes = self.st.lanes;
        let bytes16 = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let slot = |buf: &DeviceBuffer<u16>, n: usize, g: usize| -> Result<Vec<u16>> {
            let mut v = vec![0u16; n];
            buf.copy_range_to_host((g * lanes + lane) * n, &mut v)?;
            Ok(v)
        };
        for (buf, n) in [(&self.st.gdn_state, GDN_STATE), (&self.st.gdn_conv, GDN_CONV), (&self.st.gdn_pend, GDN_PEND)] {
            for g in 0..buf.len() / (lanes * n) {
                eat(&bytes16(&slot(buf, n, g)?));
            }
        }
        for qi in 0..self.st.ring.len() / (lanes * RING) {
            eat(&bytes16(&slot(&self.st.ring, RING, qi)?));
        }
        let mut hist = vec![0u16; HIST];
        self.b.hist.copy_range_to_host(lane * HIST, &mut hist)?;
        eat(&bytes16(&hist));
        let n_pages = rows.div_ceil(PAGE);
        let mut row = vec![0i32; n_pages];
        self.st.table.copy_range_to_host(lane * self.st.pages_per_lane, &mut row)?;
        let (kv_elem, ix_elem, pages) = (if self.opts.kv_fp8 { 1 } else { 2 }, if self.opts.ix_fp8 { 1 } else { 2 }, self.st.pages);
        // A page is [NKV][PAGE][2 HEAD_DIM] (K | V per head row): qsa_prefill.cu's ((page NKV + h) PAGE + row) ROWB,
        // ROWB = 2 HD esz; the same bytes as the pool's 2 PAGE KV_ROW per page.
        let (nkv, rowb) = (dgx_shapes::NKV, 2 * dgx_shapes::HEAD_DIM * kv_elem);
        let (kvp, ckp) = (2 * PAGE * KV_ROW * kv_elem, 16 * 128 * ix_elem);
        debug_assert_eq!(kvp, nkv * PAGE * rowb);
        let ck_e = ckp / 16;
        for qi in 0..self.st.kv.len() / (pages * kvp) {
            for (i, &p) in row.iter().enumerate() {
                let used = (rows - i * PAGE).min(PAGE);
                let base = (qi * pages + p as usize) * kvp;
                for head in 0..nkv {
                    let mut v = vec![0u8; used * rowb];
                    self.st.kv.copy_range_to_host(base + head * PAGE * rowb, &mut v)?;
                    eat(&v);
                }
                let groups = used / 4;
                if groups > 0 {
                    let mut c = vec![0u8; groups * ck_e];
                    self.st.ck.copy_range_to_host((qi * pages + p as usize) * ckp, &mut c)?;
                    eat(&c);
                }
            }
        }
        Ok(h)
    }

    /// A hash of lane `lane`'s MTP layer state (tests): its indexer-key ring and the
    /// first `n_pages` pages of its page-table row in the MTP KV and compressed-key
    /// pools. 0 without the engine's MTP pool.
    pub fn mtp_fingerprint(&self, lane: usize, n_pages: usize) -> Result<u64> {
        if !self.st.mtp {
            return Ok(0);
        }
        self.stream.synchronize()?;
        let mut h = 0xcbf29ce484222325u64;
        let mut eat = |v: &[u16]| {
            for x in v.iter().flat_map(|x| x.to_le_bytes()) {
                h = (h ^ x as u64).wrapping_mul(0x100000001b3);
            }
        };
        eat(&self.st.mtp_ring.to_vec()?[lane * RING..][..RING]);
        let table = self.st.table.to_vec()?;
        let (kv, ck) = (self.st.mtp_kv.to_vec()?, self.st.mtp_ck.to_vec()?);
        let (kvp, ckp) = (2 * PAGE * KV_ROW, 16 * 128);
        for &p in &table[lane * self.st.pages_per_lane..][..n_pages] {
            eat(&kv[p as usize * kvp..][..kvp]);
            eat(&ck[p as usize * ckp..][..ckp]);
        }
        Ok(h)
    }

    /// A hash of prefix-cache snapshot `snap` (tests): its GDN state and conv, QSA
    /// rings, PLE history and MTP ring.
    pub fn snapshot_fingerprint(&self, snap: usize) -> Result<u64> {
        assert!(snap < self.st.snapshots);
        self.stream.synchronize()?;
        let mut h = 0xcbf29ce484222325u64;
        let mut eat = |v: &[u16]| {
            for x in v.iter().flat_map(|x| x.to_le_bytes()) {
                h = (h ^ x as u64).wrapping_mul(0x100000001b3);
            }
        };
        let n_snap = self.st.snapshots;
        for buf in [&self.st.snap_state, &self.st.snap_conv, &self.st.snap_ring, &self.st.snap_hist, &self.st.snap_mtp_ring] {
            let all = buf.to_vec()?;
            // [slot][layer][...]: one slot is a contiguous block (a 1-element buffer: no pool).
            let per = all.len() / n_snap;
            eat(&all[snap * per..][..per]);
        }
        Ok(h)
    }

    /// Prefix-cache snapshot slots.
    pub fn snapshots(&self) -> usize {
        self.st.snapshots
    }

    /// Pages in the KV pool, and the width of a lane's page-table row.
    pub fn kv_pages(&self) -> (usize, usize) {
        (self.st.pages, self.st.pages_per_lane)
    }

    /// Recurrent state of layer `g` (GDN index) for `lane`: (state, conv, pending)
    /// (lane 0: the base of the layer's slots).
    fn gdn_ptrs_at(&self, g: usize, lane: usize) -> (CUdeviceptr, CUdeviceptr, CUdeviceptr) {
        let i = (g * self.st.lanes + lane) as u64;
        (
            self.st.gdn_state.device_ptr() + i * (GDN_STATE * 2) as u64,
            self.st.gdn_conv.device_ptr() + i * (GDN_CONV * 2) as u64,
            self.st.gdn_pend.device_ptr() + i * (GDN_PEND * 2) as u64,
        )
    }

    /// Caches of QSA layer `qi` and the current lane's ring and page-table row:
    /// (kv, ck, ring, table, table width).
    fn qsa_ptrs(&self, qi: usize) -> (CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr, i32) {
        self.qsa_ptrs_at(qi, self.lane)
    }

    /// As [`qsa_ptrs`](Self::qsa_ptrs) for `lane` (lane 0: ring slot 0 and page-table row 0).
    fn qsa_ptrs_at(&self, qi: usize, lane: usize) -> (CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr, i32) {
        let kv_elem = if self.opts.kv_fp8 { 1 } else { 2 };
        let ix_elem = if self.opts.ix_fp8 { 1 } else { 2 };
        let pages = self.st.pages;
        (
            self.st.kv.device_ptr() + (qi * pages * 2 * PAGE * KV_ROW * kv_elem) as u64,
            self.st.ck.device_ptr() + (qi * pages * 16 * 128 * ix_elem) as u64,
            self.st.ring.device_ptr() + ((qi * self.st.lanes + lane) * RING * 2) as u64,
            self.st.table.device_ptr() + (lane * self.st.pages_per_lane * 4) as u64,
            self.st.pages_per_lane as i32,
        )
    }

    /// The MTP layer's attention state for the current lane, as [`qsa_ptrs`](Self::qsa_ptrs)
    /// gives the target's: (kv, ck, ring, page-table row, row width); BF16 KV and keys.
    /// None without an MTP layer.
    pub fn mtp_kv_ptrs(&self) -> Option<(CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr, i32)> {
        self.mtp_kv_ptrs_at(self.lane)
    }

    /// As [`mtp_kv_ptrs`](Self::mtp_kv_ptrs) for `lane`.
    pub fn mtp_kv_ptrs_at(&self, lane: usize) -> Option<(CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr, i32)> {
        self.st.mtp.then(|| {
            (
                self.st.mtp_kv.device_ptr(),
                self.st.mtp_ck.device_ptr(),
                self.st.mtp_ring.device_ptr() + (lane * RING * 2) as u64,
                self.st.table.device_ptr() + (lane * self.st.pages_per_lane * 4) as u64,
                self.st.pages_per_lane as i32,
            )
        })
    }

    /// The MTP ring snapshots, [snapshot][16][128] BF16: (base, elements per snapshot).
    pub fn snap_mtp_ring(&self) -> (CUdeviceptr, usize) {
        (self.st.snap_mtp_ring.device_ptr(), RING)
    }

    /// Lane `lane`'s PLE history (lane 0: the base of the buffer).
    fn hist_ptr_at(&self, lane: usize) -> CUdeviceptr {
        self.b.hist.device_ptr() + (lane * HIST * 2) as u64
    }

    fn lane_copies(&self, lane: usize, snap: Option<usize>, to_snap: bool) -> Result<()> {
        use dgx_gpu::sys::{CUresult::CUDA_SUCCESS, cuMemcpyDtoDAsync_v2, cuMemsetD8Async};
        let s = self.stream.raw();
        let lanes = self.st.lanes;
        let n_gdn = self.gdn_index.iter().flatten().count();
        let n_qsa = self.qsa_index.iter().flatten().count();
        // (lane buffer, per-layer elements, layers, snapshot buffer)
        let parts = [
            (&self.st.gdn_state, GDN_STATE, n_gdn, &self.st.snap_state),
            (&self.st.gdn_conv, GDN_CONV, n_gdn, &self.st.snap_conv),
            (&self.st.ring, RING, n_qsa, &self.st.snap_ring),
            (&self.b.hist, HIST, 1, &self.st.snap_hist),
            (&self.st.mtp_ring, RING, self.st.mtp as usize, &self.st.snap_mtp_ring),
        ];
        for (buf, n, layers, sb) in parts {
            for l in 0..layers {
                let lp = buf.device_ptr() + ((l * lanes + lane) * n * 2) as u64;
                let rc = unsafe {
                    match snap {
                        None => cuMemsetD8Async(lp, 0, n * 2, s),
                        Some(k) => {
                            let sp = sb.device_ptr() + ((k * layers + l) * n * 2) as u64;
                            if to_snap { cuMemcpyDtoDAsync_v2(sp, lp, n * 2, s) } else { cuMemcpyDtoDAsync_v2(lp, sp, n * 2, s) }
                        }
                    }
                };
                if rc != CUDA_SUCCESS {
                    return Err(Error::Other(format!("lane copy: {rc:?}")));
                }
            }
        }
        // Pending GDN rows are not state: they are read only for the rows a
        // round replays, which a fresh or restored lane does not have.
        Ok(())
    }

    /// Zeroes lane `lane`'s recurrent state (GDN state, conv, ring, PLE history).
    pub fn clear_lane(&self, lane: usize) -> Result<()> {
        assert!(lane < self.st.lanes);
        self.lane_copies(lane, None, false)
    }

    /// Folds lane `lane`'s `replay` pending GDN rows into its state, for a
    /// lane the rounds stopped on the device: its state slot then holds the state
    /// as of its committed length, as a snapshot needs. One gdn_step per GDN
    /// layer with no new rows (deferred commit, `commit` 0: it writes the state as
    /// of the replayed rows). Stream-ordered after the rounds; the lane must be off.
    pub fn fold_lane(&mut self, lane: usize, replay: u32) -> Result<()> {
        assert!(lane < self.st.lanes && replay as usize <= 32);
        if replay == 0 {
            return Ok(());
        }
        // {row_start, n_rows, state slot, n_replay}: slot = lane, as save_snapshot assumes.
        self.staging.upload(&self.stream, self.host.fold_seq.device_ptr(), &[0i32, 0, lane as i32, replay as i32])?;
        let (pp, stride, sp, flags) = (self.b.proj.device_ptr(), GDN_PROJ as i32, self.host.fold_seq.device_ptr(), 0i32);
        let op = self.b.core.device_ptr();
        let cfg = self.cfg((GDN_GRID_X, 1, 1), 256, dgx_kernels::GDN_STEP_SMEM);
        for l in 0..self.gdn_index.len() {
            let Some(g) = self.gdn_index[l] else { continue };
            let p = format!("L{l}.gdn");
            let (stp, cvp, pep) = self.gdn_ptrs_at(g, 0);
            let (cw, al, dt, nw) = (self.w(&format!("{p}.conv_w")), self.w(&format!("{p}.A_log")), self.w(&format!("{p}.dt_bias")), self.w(&format!("{p}.norm")));
            unsafe { self.stream.launch(&self.k.gdn, &cfg, &mut args![pp, stride, sp, flags, stp, cvp, pep, cw, al, dt, nw, op])? };
        }
        Ok(())
    }

    /// Copies KV page `src` to page `dst` in every paged cache: each QSA layer's
    /// keys/values and compressed keys, and the MTP layer's (for a cached
    /// completion's partial last page, copied before a follow-up turn writes into
    /// it). Stream-ordered.
    pub fn copy_kv_page(&self, src: u32, dst: u32) -> Result<()> {
        use dgx_gpu::sys::{CUresult::CUDA_SUCCESS, cuMemcpyDtoDAsync_v2};
        let (src, dst) = (src as usize, dst as usize);
        assert!(src < self.st.pages && dst < self.st.pages && src != dst);
        let kv_elem = if self.opts.kv_fp8 { 1 } else { 2 };
        let ix_elem = if self.opts.ix_fp8 { 1 } else { 2 };
        let (kv_page, ck_page) = (2 * PAGE * KV_ROW * kv_elem, 16 * 128 * ix_elem);
        let n_qsa = self.qsa_index.iter().flatten().count();
        // (base, bytes per page) of every paged buffer, per layer.
        let mut parts: Vec<(u64, usize)> = Vec::new();
        for qi in 0..n_qsa {
            let (kv, ck, _, _, _) = self.qsa_ptrs_at(qi, 0);
            parts.push((kv, kv_page));
            parts.push((ck, ck_page));
        }
        if self.st.mtp {
            parts.push((self.st.mtp_kv.device_ptr(), 2 * PAGE * KV_ROW * 2));
            parts.push((self.st.mtp_ck.device_ptr(), 16 * 128 * 2));
        }
        let s = self.stream.raw();
        for (base, bytes) in parts {
            let rc = unsafe { cuMemcpyDtoDAsync_v2(base + (dst * bytes) as u64, base + (src * bytes) as u64, bytes, s) };
            if rc != CUDA_SUCCESS {
                return Err(Error::Other(format!("KV page copy: {rc:?}")));
            }
        }
        Ok(())
    }

    /// The prefix cache's insert check (non-finite containment): whether every element of what the cache is about to
    /// take is finite. That is the first `rows` rows in the KV pages `pages` (each QSA layer's keys/values and compressed
    /// keys, and the MTP layer's) and every snapshot of `snaps` (GDN state and conv, the QSA rings, the MTP ring). Runs
    /// after the work already on the stream and waits for it. Rows past `rows` are not read: they can hold a value of an
    /// earlier request, and nothing reads them before they are written. The PLE history (token-derived) is not scanned.
    pub fn cached_state_finite(&mut self, pages: &[u32], rows: usize, snaps: &[usize]) -> Result<bool> {
        let scans = self.nf_scans(pages, rows, snaps);
        // One upload of every list, end to end (synchronous; the previous check's scans finished before it returned).
        let all: Vec<u32> = scans.iter().flat_map(|s| s.3.iter().copied()).collect();
        if all.is_empty() {
            return Ok(true);
        }
        self.st.nf_flag.memset_u8(0)?;
        self.st.nf_regions.copy_from_host(&all)?;
        self.nf_launch(&scans, self.st.nf_regions.device_ptr(), self.st.nf_flag.device_ptr())?;
        self.stream.synchronize()?;
        Ok(self.st.nf_flag.to_vec()?[0] == 0)
    }

    /// [`cached_state_finite`](Self::cached_state_finite) without waiting (the worker's insert check): enqueues
    /// the scans of `rows` rows in `pages` and of snapshots `snaps` on the stream after the work already there (the lane's last round, its
    /// fold and snapshot copy), with check slot `slot`'s own region list and flag word in mapped host memory, then
    /// records the slot's event. [`cached_state_check_poll`](Self::cached_state_check_poll) reads the answer once the
    /// event has completed. There are two slots per lane ([`check_slots`](Self::check_slots)): the worker uses slot `lane`
    /// for a finished turn and slot `lanes + lane` for a prompt end. One check per slot at a time: false (nothing
    /// enqueued) if the slot's previous check is still running. `pages` must fit one lane's page row (at most
    /// `pages_per_lane` pages).
    pub fn cached_state_check_start(&mut self, slot: usize, pages: &[u32], rows: usize, snaps: &[usize]) -> Result<bool> {
        assert!(slot < self.st.nf_lane.len());
        let scans = self.nf_scans(pages, rows, snaps);
        let n: usize = scans.iter().map(|s| s.3.len()).sum();
        let nl = &mut self.st.nf_lane[slot];
        if !nl.done.query()? {
            return Ok(false);
        }
        assert!(n <= nl.regions.len(), "slot {slot}: {n} regions exceed the slot's list of {}", nl.regions.len());
        let mut off = 0;
        for s in &scans {
            nl.regions.as_mut_slice()[off..off + s.3.len()].copy_from_slice(&s.3);
            off += s.3.len();
        }
        nl.flag.as_mut_slice()[0] = 0;
        // The host's stores reach the mapped memory before the launches below read it.
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let (rp, flag) = (nl.regions.device_ptr(), nl.flag.device_ptr());
        self.nf_launch(&scans, rp, flag)?;
        self.st.nf_lane[slot].done.record(&self.stream)?;
        Ok(true)
    }

    /// The number of insert-check slots: two per lane.
    pub fn check_slots(&self) -> usize {
        self.st.nf_lane.len()
    }

    /// Waits for the work on the stream, at most `limit` (worker reset: a hung kernel must end in the
    /// reset-failed exit, never a hang). An `Err` on a CUDA error or at the limit.
    pub fn sync_bounded(&self, limit: std::time::Duration) -> Result<()> {
        self.st.sync_ev.record(&self.stream)?;
        let t0 = std::time::Instant::now();
        while !self.st.sync_ev.query()? {
            if t0.elapsed() > limit {
                return Err(Error::Other(format!("the stream did not finish within {} s", limit.as_secs())));
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        Ok(())
    }

    /// Slot `slot`'s insert check ([`cached_state_check_start`](Self::cached_state_check_start)), without waiting:
    /// None while it runs; Some(true) if every scanned element was finite, Some(false) if one was not.
    pub fn cached_state_check_poll(&self, slot: usize) -> Result<Option<bool>> {
        let nl = &self.st.nf_lane[slot];
        if !nl.done.query()? {
            return Ok(None);
        }
        // SAFETY: the event has completed, so no kernel writes the flag any more.
        let f = unsafe { std::ptr::read_volatile(nl.flag.as_slice().as_ptr()) };
        Ok(Some(f == 0))
    }

    /// The insert check's scans: (base, bytes per region, kind, region list), empty lists dropped. One scan covers every
    /// layer of a buffer.
    fn nf_scans(&self, pages: &[u32], rows: usize, snaps: &[usize]) -> Vec<(u64, usize, u32, Vec<u32>)> {
        // Kind 0: FP8, 1: BF16.
        let form = |fp8: bool| if fp8 { (0u32, 1) } else { (1, 2) };
        let n_qsa = self.qsa_index.iter().flatten().count();
        let n_gdn = self.gdn_index.iter().flatten().count();
        let mut scans: Vec<(u64, usize, u32, Vec<u32>)> = Vec::new();
        let mut paged = |layers: usize, kv: u64, ck: u64, (kv_kind, kv_elem): (u32, usize), (ix_kind, ix_elem): (u32, usize)| {
            let r = Paged::new(layers, self.st.pages, pages, rows);
            scans.push((kv, 2 * PAGE * KV_ROW * kv_elem, kv_kind, r.whole.clone()));
            scans.push((ck, PAGE_GROUPS * 128 * ix_elem, ix_kind, r.whole));
            scans.push((kv, 2 * dgx_shapes::HEAD_DIM * kv_elem, kv_kind, r.rows));
            scans.push((ck, 128 * ix_elem, ix_kind, r.groups));
        };
        paged(n_qsa, self.st.kv.device_ptr(), self.st.ck.device_ptr(), form(self.opts.kv_fp8), form(self.opts.ix_fp8));
        if self.st.mtp {
            paged(1, self.st.mtp_kv.device_ptr(), self.st.mtp_ck.device_ptr(), form(false), form(false));
        }
        assert!(snaps.iter().all(|&k| k < self.st.snapshots));
        let slots = |layers: usize| snaps.iter().flat_map(|&k| (0..layers).map(move |l| (k * layers + l) as u32)).collect::<Vec<_>>();
        scans.push((self.st.snap_state.device_ptr(), GDN_STATE * 2, 1, slots(n_gdn)));
        scans.push((self.st.snap_conv.device_ptr(), GDN_CONV * 2, 1, slots(n_gdn)));
        scans.push((self.st.snap_ring.device_ptr(), RING * 2, 1, slots(n_qsa)));
        if self.st.mtp {
            scans.push((self.st.snap_mtp_ring.device_ptr(), RING * 2, 1, slots(1)));
        }
        scans.retain(|s| !s.3.is_empty());
        scans
    }

    /// Enqueues `scans` on the stream: their region lists end to end at device address `rp0`, the flag word at `flag`.
    fn nf_launch(&self, scans: &[(u64, usize, u32, Vec<u32>)], rp0: u64, flag: u64) -> Result<()> {
        let mut off = 0usize;
        for (base, bytes, kind, regions) in scans {
            assert!(bytes % 16 == 0 && base % 16 == 0, "nonfinite_scan reads 16-byte vectors");
            let (base, bytes, kind) = (*base, *bytes as u64, *kind);
            let (rp, n) = (rp0 + (off * 4) as u64, regions.len() as u32);
            off += regions.len();
            let ys = (bytes / 16 / 256).clamp(1, 8) as u32;
            let cfg = LaunchConfig { pdl: false, ..self.cfg((n, ys, 1), 256, 0) };
            unsafe { self.stream.launch(&self.k.nonfinite_scan, &cfg, &mut args![base, bytes, rp, n, kind, flag])? };
        }
        Ok(())
    }

    /// Test builds only (feature `debug-poison`; engine poison test): fills lane `lane`'s first GDN layer state
    /// with BF16 NaN (`negative`: 0xffff, else 0x7fc0), stream-ordered. The lane's next round reads it, so its output turns non-finite and the
    /// sampler fails that request alone; every other lane's state is untouched.
    #[cfg(feature = "debug-poison")]
    pub fn debug_poison_lane(&self, lane: usize, negative: bool) -> Result<()> {
        use dgx_gpu::sys::{CUresult::CUDA_SUCCESS, cuMemsetD16Async};
        assert!(lane < self.st.lanes);
        let lp = self.st.gdn_state.device_ptr() + (lane * GDN_STATE * 2) as u64;
        // BF16 NaN with the sign bit set (0xffff) or clear (0x7fc0, the quiet NaN): the take runs both, since a NaN's
        // sign decides where an order-preserving key ranks it.
        let nan: u16 = if negative { 0xffff } else { 0x7fc0 };
        let rc = unsafe { cuMemsetD16Async(lp, nan, GDN_STATE, self.stream.raw()) };
        if rc != CUDA_SUCCESS {
            return Err(Error::Other(format!("debug_poison_lane: {rc:?}")));
        }
        Ok(())
    }

    /// Test builds only (feature `debug-poison`; poison_trace): waits for the stream, then counts the BF16 NaNs in the
    /// slice [`debug_poison_lane`](Self::debug_poison_lane) fills (lane `lane`'s first GDN layer state). Returns (NaN
    /// count, slice length): after the fill, both equal GDN_STATE unless the fill did not land.
    /// Test builds only (feature `debug-poison`; poison_round_trace): waits for the stream, then copies row `row` of the
    /// last forward's lm_head input (`block_in`, the final norm's BF16 output, HID values) and of its full FP32 logits
    /// (VOCAB values). Read only when no round is in flight.
    #[cfg(feature = "debug-poison")]
    pub fn debug_lm_row(&self, row: usize) -> Result<(Vec<u16>, Vec<f32>)> {
        self.stream.synchronize()?;
        let (mut x, mut l) = (vec![0u16; HID], vec![0f32; VOCAB]);
        self.b.block_in.copy_range_to_host(row * HID, &mut x)?;
        self.b.logits.copy_range_to_host(row * VOCAB, &mut l)?;
        Ok((x, l))
    }

    /// Test builds only (feature `debug-poison`; poison_round_trace): waits for the stream, then counts BF16 NaN in
    /// lane `lane`'s GDN state on every GDN layer ([gdn layer][lane][GDN_STATE], as `lane_copies`): one count per GDN
    /// layer, in layer order, each out of GDN_STATE.
    #[cfg(feature = "debug-poison")]
    pub fn debug_count_nan_lane_layers(&self, lane: usize) -> Result<Vec<usize>> {
        assert!(lane < self.st.lanes);
        self.stream.synchronize()?;
        let n_gdn = self.gdn_index.iter().flatten().count();
        let mut h = vec![0u16; GDN_STATE];
        let mut v = Vec::with_capacity(n_gdn);
        for l in 0..n_gdn {
            self.st.gdn_state.copy_range_to_host((l * self.st.lanes + lane) * GDN_STATE, &mut h)?;
            v.push(h.iter().filter(|&&b| b & 0x7f80 == 0x7f80 && b & 0x007f != 0).count());
        }
        Ok(v)
    }

    #[cfg(feature = "debug-poison")]
    pub fn debug_count_nan_lane(&self, lane: usize) -> Result<(usize, usize)> {
        assert!(lane < self.st.lanes);
        self.stream.synchronize()?;
        let mut h = vec![0u16; GDN_STATE];
        self.st.gdn_state.copy_range_to_host(lane * GDN_STATE, &mut h)?;
        Ok((h.iter().filter(|&&b| b & 0x7f80 == 0x7f80 && b & 0x007f != 0).count(), GDN_STATE))
    }

    /// Test builds only (feature `debug-poison`; insert-check reject test): fills the first 16 bytes of page
    /// `page` in the first QSA layer's KV with `byte`, stream-ordered. 0xff (FP8 NaN code, BF16 NaN) on a finished
    /// lane's page before its insert check, so no request reads it and the check must reject the turn; 0 after the
    /// reject, so the page returns to the pool clean.
    #[cfg(feature = "debug-poison")]
    pub fn debug_fill_page(&self, page: u32, byte: u8) -> Result<()> {
        use dgx_gpu::sys::{CUresult::CUDA_SUCCESS, cuMemsetD8Async};
        assert!((page as usize) < self.st.pages);
        let kv_elem = if self.opts.kv_fp8 { 1 } else { 2 };
        let (kv, _, _, _, _) = self.qsa_ptrs_at(0, 0);
        let p = kv + (page as usize * 2 * PAGE * KV_ROW * kv_elem) as u64;
        let rc = unsafe { cuMemsetD8Async(p, byte, 16, self.stream.raw()) };
        if rc != CUDA_SUCCESS {
            return Err(Error::Other(format!("debug_fill_page: {rc:?}")));
        }
        Ok(())
    }

    /// Copies lane `lane`'s recurrent state into snapshot `snap` (stream-ordered).
    pub fn save_snapshot(&self, lane: usize, snap: usize) -> Result<()> {
        assert!(lane < self.st.lanes && snap < self.st.snapshots);
        self.lane_copies(lane, Some(snap), true)
    }

    /// Copies snapshot `snap` into lane `lane`'s recurrent state (stream-ordered).
    pub fn restore_snapshot(&self, snap: usize, lane: usize) -> Result<()> {
        assert!(lane < self.st.lanes && snap < self.st.snapshots);
        self.lane_copies(lane, Some(snap), false)
    }

    /// Sets lane `lane`'s PLE n-gram context to follow `prefix` (after a restore:
    /// the tokens the restored state covers, of which the last two matter).
    pub fn set_ple_prefix(&mut self, lane: usize, prefix: &[u32]) {
        assert!(lane < self.st.lanes);
        self.ple.set_prefix(lane, prefix);
    }

    /// Writes lane `lane`'s page-table row from `start` (physical pages of the pool).
    /// Rows a running round reads must only grow past the lane's length.
    pub fn set_page_row(&mut self, lane: usize, start: usize, pages: &[u32]) -> Result<()> {
        assert!(lane < self.st.lanes && start + pages.len() <= self.st.pages_per_lane);
        assert!(pages.iter().all(|&p| (p as usize) < self.st.pages), "page outside the pool");
        let v: Vec<i32> = pages.iter().map(|&p| p as i32).collect();
        let dst = self.st.table.device_ptr() + ((lane * self.st.pages_per_lane + start) * 4) as u64;
        // Stream-ordered: rounds queued before it see the old row (only grown past their length).
        self.staging.upload(&self.stream, dst, &v)
    }

    /// The routed experts' checkpoint input_scale per layer (`dgx_moe::input_scales`),
    /// needed before the first prefill.
    pub fn set_moe_input_scales(&mut self, scales: Vec<(f32, f32)>) {
        assert_eq!(scales.len(), self.layer_types.len(), "one (gate/up, down) pair per layer");
        self.moe_input_scales = scales;
    }

    /// Option B: per layer, the routed experts' per-expert down scales (`dgx_moe::input_scales_dn_e`, each
    /// [`dgx_moe::NUM_EXPERTS`] long) or None; uploaded once. Layers with Some run moe_pf_gu_e / moe_pf_dn_e.
    pub fn set_moe_dn_scales_e(&mut self, scales: Vec<Option<Vec<f32>>>) -> Result<()> {
        assert_eq!(scales.len(), self.layer_types.len(), "one entry per layer");
        let mut bufs = Vec::with_capacity(scales.len());
        for s in scales {
            bufs.push(match s {
                Some(v) => {
                    assert_eq!(v.len(), dgx_moe::NUM_EXPERTS, "one down scale per expert");
                    let mut b = DeviceBuffer::<f32>::alloc(&self.ctx, v.len())?;
                    b.copy_from_host(&v)?;
                    Some(b)
                }
                None => None,
            });
        }
        self.moe_dn_e = bufs;
        Ok(())
    }

    fn w(&self, name: &str) -> CUdeviceptr {
        self.note_name(name);
        self.weights.ptr(name).unwrap_or_else(|| panic!("weight {name} not loaded"))
    }

    fn note_name(&self, name: &str) {
        if let Some(s) = &self.names_seen {
            s.lock().unwrap().insert(name.to_string());
        }
    }

    /// Starts recording every weight name the forward looks up (diagnosis: compared with
    /// [`weight_names::weight_names`] by a check tool not distributed with this release).
    pub fn record_weight_names(&mut self) {
        self.names_seen = Some(Default::default());
    }

    /// The names recorded since [`record_weight_names`](Self::record_weight_names).
    pub fn recorded_weight_names(&self) -> Vec<String> {
        self.names_seen.as_ref().map(|s| s.lock().unwrap().iter().cloned().collect()).unwrap_or_default()
    }

    /// The layer types and the PLE layer, for [`weight_names::weight_names`].
    pub fn layout(&self) -> (&[LayerType], Option<usize>) {
        (self.layer_types.as_slice(), self.ple_layer)
    }

    /// The per-channel FP8 row scales of weight `name` (`{name}_rowscales`, Qwen4 checkpoints), or 0 when it has
    /// none. Always 0 in Qwen3.8 builds, whose kernels take no row-scale parameter (kernels/shapes.cuh DGX_RS_*).
    /// [`dgx_kernels::bf16_reached`] for `kernel` on a bf16 dense pack; nothing otherwise.
    pub(crate) fn bf16_reached(&self, kernel: &'static std::ffi::CStr) {
        if self.dk == DenseKernels::Bf16 {
            dgx_kernels::bf16_reached(kernel);
        }
    }

    pub(crate) fn rs(&self, name: &str) -> CUdeviceptr {
        if !dgx_shapes::IS_QWEN4 {
            return 0;
        }
        let rn = format!("{name}{}", dgx_loader::plan::ROWSCALES_SUFFIX);
        self.note_name(&rn);
        self.weights.ptr(&rn).unwrap_or(0)
    }

    fn cfg(&self, grid: (u32, u32, u32), block: u32, smem: u32) -> LaunchConfig {
        LaunchConfig { grid, block: (block, 1, 1), shared_mem_bytes: smem, pdl: self.opts.pdl }
    }

    /// Writes the host-side inputs of a step of `tokens` at position `pos`.
    fn prepare(&mut self, tokens: &[u32]) -> Result<()> {
        let r = tokens.len();
        assert!(r >= 1 && r <= self.opts.max_rows, "{r} rows");
        assert!(self.pos + r <= self.opts.max_ctx, "context full");
        for (i, &t) in tokens.iter().enumerate() {
            self.host.tokens.as_mut_slice()[i] = t as i32;
        }
        // One sequence: descriptor 0 (the step forward launches with n_seq = 1).
        self.host.gdn_seqs.as_mut_slice()[..4].copy_from_slice(&[0, r as i32, 0, 0]);
        self.host.qsa_seqs.as_mut_slice()[..4].copy_from_slice(&[0, r as i32, self.pos as i32, 0]);
        // PLE: row_seq [r] = 0, then seq_row_start [1] = 0, seq_hist_slot [1] = 0, commit_rows [1] = r.
        let ps = self.host.ple_seq.as_mut_slice();
        ps[..r].fill(0);
        ps[r] = 0;
        ps[r + 1] = 0;
        ps[r + 2] = r as u32;
        self.ple.submit(self.lane, tokens)?;
        Ok(())
    }

    /// Waits for the work queued on the engine stream, as `stream.synchronize()` does, unless the PLE reader fails
    /// first. A forward or prefill pass waits on the device for the reader's round
    /// (`ple.wait_round`); once the reader has failed, that wait never passes, so a blocking sync would never
    /// return and the worker would never send its requests their errors. This
    /// polls the stream ([`dgx_ple::wait`]) and returns `Error::Other("PLE reader: ...")` on a failure; the serving
    /// worker's check_reader then fails every request and exits for a restart.
    pub fn sync(&self) -> Result<()> {
        match dgx_ple::wait::wait_unless_failed(|| self.stream.query(), || self.ple.failed())? {
            Ok(()) => Ok(()),
            Err(why) => Err(Error::Other(format!("PLE reader: {why}"))),
        }
    }

    /// Writes the multi-sequence step inputs (see [`launch_forward_seqs`](Self::launch_forward_seqs))
    /// for `seqs` = (lane, position of the first token, tokens), and submits their PLE rows
    /// as one round. Lanes not listed get n_rows = 0. Returns the row count.
    pub fn prepare_seqs(&mut self, seqs: &[(usize, usize, &[u32])]) -> Result<usize> {
        let lanes = self.st.lanes;
        let r: usize = seqs.iter().map(|s| s.2.len()).sum();
        assert!(r >= 1 && r <= self.opts.max_rows, "{r} rows");
        self.sync()?;
        let (mut gs, mut qs) = (vec![0i32; 4 * lanes], vec![0i32; 4 * lanes]);
        let mut row_seq = vec![0u32; r];
        let (mut srs, mut slot, mut commit) = (vec![0u32; lanes], vec![0u32; lanes], vec![0u32; lanes]);
        for lane in 0..lanes {
            gs[4 * lane + 2] = lane as i32;
            qs[4 * lane + 3] = lane as i32;
            slot[lane] = lane as u32;
        }
        let mut row = 0;
        for &(lane, pos, toks) in seqs {
            let n = toks.len();
            assert!(lane < lanes && n <= 9 && pos + n <= self.opts.max_ctx);
            gs[4 * lane..4 * lane + 4].copy_from_slice(&[row as i32, n as i32, lane as i32, 0]);
            qs[4 * lane..4 * lane + 4].copy_from_slice(&[row as i32, n as i32, pos as i32, lane as i32]);
            row_seq[row..row + n].fill(lane as u32);
            srs[lane] = row as u32;
            commit[lane] = n as u32;
            for (i, &t) in toks.iter().enumerate() {
                self.host.tokens.as_mut_slice()[row + i] = t as i32;
            }
            row += n;
        }
        self.host.gdn_seqs.as_mut_slice().copy_from_slice(&gs);
        self.host.qsa_seqs.as_mut_slice().copy_from_slice(&qs);
        let ps = self.host.ple_seq.as_mut_slice();
        ps[..r].copy_from_slice(&row_seq);
        ps[r..r + lanes].copy_from_slice(&srs);
        ps[r + lanes..r + 2 * lanes].copy_from_slice(&slot);
        ps[r + 2 * lanes..r + 3 * lanes].copy_from_slice(&commit);
        let rounds: Vec<(usize, &[u32])> = seqs.iter().map(|&(lane, _, t)| (lane, t)).collect();
        self.ple.submit_seqs(&rounds)?;
        Ok(r)
    }

    /// One eager step of several lanes in one forward: rows of `seqs` in order
    /// (see [`prepare_seqs`](Self::prepare_seqs)). Does not move [`pos`](Self::pos).
    pub fn step_seqs(&mut self, seqs: &[(usize, usize, &[u32])]) -> Result<StepOut> {
        let r = self.prepare_seqs(seqs)?;
        unsafe { self.launch_forward_seqs(r, self.st.lanes)? };
        self.sync()?;
        self.read_out(r)
    }

    /// Runs one step of `tokens` (consecutive positions of the sequence) and
    /// returns the lm_head top-64 per row. With `tap`, runs eagerly and hands
    /// every named intermediate to it.
    pub fn step(&mut self, tokens: &[u32], mut tap: Option<&mut Tap>) -> Result<StepOut> {
        let t0 = std::time::Instant::now();
        self.prepare(tokens)?;
        self.prepare_secs += t0.elapsed().as_secs_f64();
        let r = tokens.len();
        if tap.is_none() && self.opts.graphs {
            let gi = self.lane * (self.opts.max_rows + 1) + r;
            if self.graphs[gi].is_none() {
                // Every launch argument is a fixed buffer or depends only on the lane and r;
                // per-step inputs are host-mapped (tokens, positions, PLE slots).
                self.stream.begin_capture()?;
                let captured = unsafe { self.launch_forward(r, &mut None) };
                let g = self.stream.end_capture()?;
                captured?;
                self.graphs[gi] = Some(g.instantiate()?);
            }
            self.graphs[gi].as_ref().unwrap().launch(&self.stream)?;
        } else {
            unsafe { self.launch_forward(r, &mut tap)? };
        }
        self.sync()?;
        self.pos += r;
        self.read_out(r)
    }

    /// Reads the lm_head outputs of the last step's `r` rows.
    pub fn read_out(&self, r: usize) -> Result<StepOut> {
        let mut ti = vec![0u32; r * LM_TOPK];
        let mut tl = vec![0f32; r * LM_TOPK];
        let mut lse = vec![0f32; r];
        self.b.top_idx.copy_to_host(&mut ti)?;
        self.b.top_logit.copy_to_host(&mut tl)?;
        self.b.lse.copy_to_host(&mut lse)?;
        Ok(StepOut {
            top_idx: ti.chunks_exact(LM_TOPK).map(|c| c.try_into().unwrap()).collect(),
            top_logit: tl.chunks_exact(LM_TOPK).map(|c| c.try_into().unwrap()).collect(),
            lse,
        })
    }

    /// The full logits of the last step's first `r` rows, [r][VOCAB].
    pub fn logits_all(&self, r: usize) -> Result<Vec<f32>> {
        let mut v = vec![0f32; r * VOCAB];
        self.b.logits.copy_to_host(&mut v)?;
        Ok(v)
    }

    /// The lm_head input (final mixer output) of the last step's row `m`; after
    /// a prefill, row 0 is the pass's last row.
    pub fn hidden(&self, m: usize) -> Result<Vec<f32>> {
        let all = self.b.block_in.to_vec()?;
        Ok(all[m * HID..(m + 1) * HID].iter().map(|&b| f32::from_bits((b as u32) << 16)).collect())
    }

    /// The full logits of the last step's row `m` (eager steps).
    pub fn logits(&self, m: usize) -> Result<Vec<f32>> {
        let all = self.b.logits.to_vec()?;
        Ok(all[m * VOCAB..(m + 1) * VOCAB].to_vec())
    }

    fn tap_bf16(&self, tap: &mut Option<&mut Tap>, name: &str, buf: &DeviceBuffer<u16>, rows: usize, width: usize, ld: usize) -> Result<()> {
        if let Some(t) = tap.as_mut() {
            self.stream.synchronize()?;
            let mut all = buf.to_vec()?;
            let mut v: Vec<u16> = (0..rows).flat_map(|m| all[m * ld..m * ld + width].to_vec()).collect();
            if t(name, rows, width, TapData::Bf16(&mut v)) {
                for m in 0..rows {
                    all[m * ld..m * ld + width].copy_from_slice(&v[m * width..(m + 1) * width]);
                }
                let n = rows * ld;
                // SAFETY: `buf` holds at least `rows * ld` elements; the stream is idle.
                let rc = unsafe { dgx_gpu::sys::cuMemcpyHtoD_v2(buf.device_ptr(), all.as_ptr().cast(), n * 2) };
                assert_eq!(rc, dgx_gpu::sys::CUresult::CUDA_SUCCESS, "tap write-back");
            }
        }
        Ok(())
    }

    /// Taps `layers.{l}.attn_out` (proj_out's GEMV result, which the kernel
    /// combines into X directly): runs proj_out once on a zeroed X with
    /// injection logits 0 (gate 2σ(0) = 1), so stream 0 holds bf16(attn_out),
    /// then restores X and the logits. Eager taps only.
    unsafe fn tap_attn_out(&self, tap: &mut Option<&mut Tap>, l: usize, r: usize, w: &str) -> Result<()> {
        if tap.is_none() {
            return Ok(());
        }
        use dgx_gpu::sys::{CUresult::CUDA_SUCCESS, cuMemcpyHtoD_v2, cuMemsetD8_v2};
        self.stream.synchronize()?;
        let (x, inj) = (self.b.x.to_vec()?, self.b.inj_attn.to_vec()?);
        let (xp, ip) = (self.b.x.device_ptr(), self.b.inj_attn.device_ptr());
        unsafe {
            assert_eq!(cuMemsetD8_v2(xp, 0, x.len() * 2), CUDA_SUCCESS);
            assert_eq!(cuMemsetD8_v2(ip, 0, inj.len() * 2), CUDA_SUCCESS);
            self.proj_out(r, w)?;
        }
        self.stream.synchronize()?;
        let probe = self.b.x.to_vec()?;
        unsafe {
            assert_eq!(cuMemcpyHtoD_v2(xp, x.as_ptr().cast(), x.len() * 2), CUDA_SUCCESS);
            assert_eq!(cuMemcpyHtoD_v2(ip, inj.as_ptr().cast(), inj.len() * 2), CUDA_SUCCESS);
        }
        let mut v: Vec<u16> = (0..r).flat_map(|m| probe[m * XW..m * XW + HID].to_vec()).collect();
        if let Some(t) = tap.as_mut() {
            t(&format!("layers.{l}.attn_out"), r, HID, TapData::Bf16(&mut v));
        }
        Ok(())
    }

    fn tap_f32(&self, tap: &mut Option<&mut Tap>, name: &str, buf: &DeviceBuffer<f32>, rows: usize, width: usize) -> Result<()> {
        if let Some(t) = tap.as_mut() {
            self.stream.synchronize()?;
            let all = buf.to_vec()?;
            t(name, rows, width, TapData::F32(&all[..rows * width]));
        }
        Ok(())
    }

    /// `hc_pre` of the mixer `name` (`L{l}.hc_attn`, ...) into block_in and `inj`.
    unsafe fn hc(&self, r: usize, name: &str, strips: i32, inj: CUdeviceptr) -> Result<()> {
        for (r0, n) in self.dense_pieces(r) {
            unsafe { self.hc_rows(r0, n, name, strips, inj)? };
        }
        Ok(())
    }

    /// Row pieces of a dense op over `r` rows: (first row, rows), each at most `dense_piece`.
    fn dense_pieces(&self, r: usize) -> impl Iterator<Item = (usize, usize)> {
        let p = self.opts.dense_piece;
        (0..r).step_by(p).map(move |r0| (r0, p.min(r - r0)))
    }

    /// `hc` over rows r0..r0+r of the step's rows.
    unsafe fn hc_rows(&self, r0: usize, r: usize, name: &str, strips: i32, inj: CUdeviceptr) -> Result<()> {
        let v = dense::variant(r);
        let (xp, ldx, mm) = (self.b.x.device_ptr() + (r0 * XW * 2) as u64, XW as i32, r as i32);
        let inj = inj + (r0 * dgx_shapes::HC * 2) as u64;
        let (np, wd, sd) = (self.w(&format!("{name}.norm")), self.w(&format!("{name}.down")), self.w(&format!("{name}.down_scales")));
        let (wu, su) = (self.w(&format!("{name}.up")), self.w(&format!("{name}.up_scales")));
        let (bp, ldb, eps) = (self.b.block_in.device_ptr() + (r0 * HID * 2) as u64, HID as i32, EPS);
        let (pp, rp, ap, barp) = (self.b.hc_p.device_ptr(), self.b.hc_rrms.device_ptr(), self.b.hc_act.device_ptr(), self.b.hc_bar.device_ptr());
        let cfg = self.cfg((dense::GRID, 1, 1), dense::HC_PRE_THREADS, self.k.hc_smem);
        self.bf16_reached(self.k.dense_names.hc_pre[v]);
        unsafe {
            self.stream.launch(
                &self.k.hc_pre[v],
                &cfg,
                &mut args![xp, ldx, mm, np, wd, sd, strips, wu, su, bp, ldb, inj, eps, pp, rp, ap, barp],
            )?
        };
        Ok(())
    }

    unsafe fn gemv_in(&self, r: usize, w: &str, n: usize, ldo: usize) -> Result<()> {
        let (wp, sp, strips) = (self.w(w), self.w(&format!("{w}_scales")), dense::strips(n) as i32);
        let (q4, rs) = (dgx_shapes::IS_QWEN4, self.rs(w));
        // rc48-l64iqa (F): 33-64 rows in one launch, one DRAM pass over the weight (F64: 0.629 / 0.647 x the two
        // 32-row launches on gdn_in / qsa_in). Each row's sum is gemv_in_m32's, and the pieces' variants (m8 / m16 /
        // m32) give the same per-row sums, so the outputs are bit-identical to the pieces below. Only with the default
        // 32-row pieces, so a test's smaller dense_piece keeps its piece path.
        if let Some(k64) = self.k.gemv_in_m64.as_ref()
            && r > dense::MAX_ROWS
            && r <= 2 * dense::MAX_ROWS
            && self.opts.dense_piece == dense::MAX_ROWS
        {
            let (xp, op) = (self.b.block_in.device_ptr(), self.b.proj.device_ptr());
            let (ldx, mm, ldo) = (HID as i32, r as i32, ldo as i32);
            let cfg = self.cfg((dense::GRID, 1, 1), dense::IN_THREADS, 0);
            self.bf16_reached(self.k.dense_names.gemv_in_m64.expect("gemv_in_m64 is loaded from gemv_in_m64's name"));
            unsafe { dgx_gpu::launch_plus!(self.stream, k64, &cfg, q4, rs; wp, sp, strips, xp, ldx, mm, op, ldo)? };
            return Ok(());
        }
        for (r0, r) in self.dense_pieces(r) {
            self.bf16_reached(self.k.dense_names.gemv_in[dense::variant(r)]);
            let xp = self.b.block_in.device_ptr() + (r0 * HID * 2) as u64;
            let op = self.b.proj.device_ptr() + (r0 * ldo * 2) as u64;
            let (ldx, mm, ldo) = (HID as i32, r as i32, ldo as i32);
            let cfg = self.cfg((dense::GRID, 1, 1), dense::IN_THREADS, 0);
            unsafe { dgx_gpu::launch_plus!(self.stream, &self.k.gemv_in[dense::variant(r)], &cfg, q4, rs; wp, sp, strips, xp, ldx, mm, op, ldo)? };
        }
        Ok(())
    }

    unsafe fn proj_out(&self, r: usize, w: &str) -> Result<()> {
        let (wp, sp) = (self.w(w), self.w(&format!("{w}_scales")));
        let (q4, rs) = (dgx_shapes::IS_QWEN4, self.rs(w));
        for (r0, r) in self.dense_pieces(r) {
            self.bf16_reached(self.k.dense_names.proj_out[dense::variant(r)]);
            let (xp, ldx, mm) = (self.b.core.device_ptr() + (r0 * CORE * 2) as u64, CORE as i32, r as i32);
            let (big, ldbig) = (self.b.x.device_ptr() + (r0 * XW * 2) as u64, XW as i32);
            let (ip, ldi) = (self.b.inj_attn.device_ptr() + (r0 * dgx_shapes::HC * 2) as u64, dgx_shapes::HC as i32);
            let (part, ctr) = (self.b.po_part.device_ptr(), self.b.po_ctr.device_ptr());
            let cfg = self.cfg((dense::proj_out_grid(self.k.dense_names.proj_out[dense::variant(r)]), 1, 1), dense::PROJ_OUT_THREADS, 0);
            unsafe {
                dgx_gpu::launch_plus!(self.stream, &self.k.proj_out[dense::variant(r)], &cfg, q4, rs;
                    wp, sp, xp, ldx, mm, big, ldbig, ip, ldi, part, ctr)?
            };
        }
        Ok(())
    }

    unsafe fn gdn(&self, r: usize, l: usize, f: Fwd) -> Result<()> {
        let g = self.gdn_index[l].unwrap();
        let p = format!("L{l}.gdn");
        let (pp, stride, sp, commit) = (self.b.proj.device_ptr(), GDN_PROJ as i32, self.host.gdn_seqs.device_ptr(), (!self.spec) as i32 | if self.opts.debug_gdn_round_rows { 2 } else { 0 });
        let (stp, cvp, pep) = self.gdn_ptrs_at(g, f.lane);
        let (cw, al, dt, nw) = (self.w(&format!("{p}.conv_w")), self.w(&format!("{p}.A_log")), self.w(&format!("{p}.dt_bias")), self.w(&format!("{p}.norm")));
        let op = self.b.core.device_ptr();
        // rc48-l64w: a forward of r < n_seq rows (a round with idle lanes) runs min(r, n_seq) block rows that stride
        // over the sequences, instead of one block row per sequence (each sequence's arithmetic is unchanged).
        let g = (r as u32).clamp(1, f.n_seq);
        if self.k.gs && g < f.n_seq {
            let cfg = self.cfg((GDN_GRID_X, g, 1), 256, dgx_kernels::GDN_STEP_SMEM);
            let ns = f.n_seq as i32;
            unsafe { self.stream.launch(&self.k.gdn_gs, &cfg, &mut args![pp, stride, sp, commit, stp, cvp, pep, cw, al, dt, nw, op, ns])? };
        } else {
            let cfg = self.cfg((GDN_GRID_X, f.n_seq, 1), 256, dgx_kernels::GDN_STEP_SMEM);
            unsafe { self.stream.launch(&self.k.gdn, &cfg, &mut args![pp, stride, sp, commit, stp, cvp, pep, cw, al, dt, nw, op])? };
        }
        Ok(())
    }

    unsafe fn qsa(&self, r: usize, l: usize, f: Fwd) -> Result<()> {
        let qi = self.qsa_index[l].unwrap();
        let p = format!("L{l}.qsa");
        let (kv, ck, ring, tbl, tw) = self.qsa_ptrs_at(qi, f.lane);
        let (proj, stride, seqs, ns) = (self.b.proj.device_ptr(), QSA_PROJ as i32, self.host.qsa_seqs.device_ptr(), f.n_seq as i32);
        let cs = self.cos_sin.device_ptr();
        let (qn, kn, iqn, ikn) = (self.w(&format!("{p}.q_norm")), self.w(&format!("{p}.k_norm")), self.w(&format!("{p}.iq_norm")), self.w(&format!("{p}.ik_norm")));
        let (ks, vs) = (1f32, 1f32);
        let (qo, iqo) = (self.b.q.device_ptr(), self.b.iq.device_ptr());
        let (scp, sst) = (self.b.scores.device_ptr(), self.b.score_stride as i32);
        let (selp, nsp, tkp) = (self.b.sel.device_ptr(), self.b.n_sel.device_ptr(), self.b.topk_scratch.device_ptr());
        let (partp, core) = (self.b.part.device_ptr(), self.b.core.device_ptr());
        unsafe {
            let cfg = self.cfg((f.n_seq + r as u32, 1, 1), 256, 0);
            match self.rope_entries() {
                None => self.stream.launch(&self.k.qsa_prep, &cfg, &mut args![proj, stride, seqs, ns, tbl, tw, cs, qn, kn, iqn, ikn, ks, vs, qo, iqo, kv, ck, ring])?,
                Some(e) => {
                    let e = e + (f.lane * 16) as u64;
                    self.stream.launch(&self.k.qsa_prep, &cfg, &mut args![proj, stride, seqs, ns, tbl, tw, cs, qn, kn, iqn, ikn, ks, vs, qo, iqo, kv, ck, ring, e])?
                }
            }
            self.stream.launch(
                &self.k.qsa_score,
                &self.cfg((48, 1, 1), 256, self.k.score_smem),
                &mut args![iqo, seqs, ns, tbl, tw, ck, scp, sst],
            )?;
            self.stream.launch(&self.k.qsa_topk, &self.cfg((8, r as u32, 1), 256, 0), &mut args![scp, sst, seqs, ns, selp, nsp, tkp])?;
            if self.opts.debug_qsa_row_launches {
                assert_eq!(f.n_seq, 1, "debug_qsa_row_launches covers one sequence");
                // Debug: attention one row per launch, as r one-row steps run it (the split
                // boundaries then depend on that row's selection only). One sequence only:
                // the per-row descriptors index the page table as sequence 0.
                // qsa_attend and qsa_attend_merge read their descriptors before
                // griddepcontrol.wait (they are host-written in production), so the launches
                // that read fwd_qsa_rows' output go without PDL.
                let rows_d = self.b.qsa_rows.device_ptr();
                self.stream.launch(&self.k.qsa_rows, &self.cfg((1, 1, 1), 32, 0), &mut args![seqs, ns, rows_d])?;
                let nopdl = |grid, smem| LaunchConfig { pdl: false, ..self.cfg(grid, 256, smem) };
                for row in 0..r {
                    let sr = rows_d + (row * 16) as u64;
                    self.stream.launch(
                        &self.k.qsa_attend,
                        &nopdl((24, NKV_GRID, 1), self.k.attend_smem),
                        &mut args![qo, proj, stride, sr, tbl, tw, kv, selp, nsp, ks, vs, partp, core],
                    )?;
                    self.stream.launch(&self.k.qsa_merge, &nopdl((QSA_MERGE_GRID_X, NKV_GRID, 1), 0), &mut args![partp, proj, stride, sr, vs, core])?;
                }
            } else {
                let g = (r as u32).clamp(1, f.n_seq);
                let fused = |s: &Stream| -> Result<()> {
                    if self.k.gs && g < f.n_seq {
                        // rc48-l64w: grid-stride over the sequences, as in gdn() (one descriptor per sequence here).
                        s.launch(
                            &self.k.qsa_attend_gs,
                            &self.cfg((24, NKV_GRID, g), 256, self.k.attend_smem),
                            &mut args![qo, proj, stride, seqs, tbl, tw, kv, selp, nsp, ks, vs, partp, core, ns],
                        )?;
                        return Ok(s.launch(&self.k.qsa_merge_gs, &self.cfg((QSA_MERGE_GRID_X, NKV_GRID, g), 256, 0), &mut args![partp, proj, stride, seqs, vs, core, ns])?);
                    }
                    s.launch(
                        &self.k.qsa_attend,
                        &self.cfg((24, NKV_GRID, f.n_seq), 256, self.k.attend_smem),
                        &mut args![qo, proj, stride, seqs, tbl, tw, kv, selp, nsp, ks, vs, partp, core],
                    )?;
                    Ok(s.launch(&self.k.qsa_merge, &self.cfg((QSA_MERGE_GRID_X, NKV_GRID, f.n_seq), 256, 0), &mut args![partp, proj, stride, seqs, vs, core])?)
                };
                // A sequence may have more rows than one attention piece serves.
                let (pieces, np) = (self.b.qsa_pieces.device_ptr(), self.k.pieces as i32);
                let z = self.k.pieces as u32 * f.n_seq;
                let piecewise = |s: &Stream| -> Result<()> {
                    s.launch(&self.k.qsa_pieces, &self.cfg((1, 1, 1), 32, 0), &mut args![seqs, ns, np, pieces])?;
                    s.launch(
                        &self.k.qsa_attend_pc,
                        &self.cfg((24, NKV_GRID, z), 256, self.k.attend_smem),
                        &mut args![qo, proj, stride, pieces, tbl, tw, kv, selp, nsp, ks, vs, partp, core],
                    )?;
                    Ok(s.launch(&self.k.qsa_merge, &self.cfg((QSA_MERGE_GRID_X, NKV_GRID, z), 256, 0), &mut args![partp, proj, stride, pieces, vs, core])?)
                };
                let att = dgx_kernels::QSA_ATTEND_ROWS;
                if self.opts.seq_rows <= att || r <= att {
                    fused(&self.stream)?;
                } else if self.stream.is_capturing() {
                    // A round of several lanes with at most 9 rows each would take the
                    // piece path with empty pieces. The rows per sequence are written on the
                    // device, so a SWITCH on them picks the path: pieces only when some
                    // sequence has more than 9 rows. The fused path gives the same output as
                    // the pieces for such rounds (qsa_attend_pieces).
                    let h = self.stream.conditional_handle(0)?;
                    let (hh, att_i) = (h.0, att as i32);
                    self.stream.launch(&self.k.qsa_choose, &self.cfg((1, 1, 1), 32, 0), &mut args![seqs, ns, att_i, hh])?;
                    let bodies = self.stream.add_conditional(h, CondKind::Switch(2))?;
                    let b = &self.qsa_branch;
                    for (i, body) in bodies.iter().enumerate() {
                        b.begin_capture_into(body)?;
                        if i == 0 { fused(b)? } else { piecewise(b)? }
                        b.end_capture_into()?;
                    }
                } else {
                    // Eager launches cannot read the device-written rows: pieces, as before.
                    piecewise(&self.stream)?;
                }
            }
        }
        Ok(())
    }

    unsafe fn ple_layer(&self, r: usize, l: usize, f: Fwd) -> Result<()> {
        unsafe { self.ple_layer_at(r, l, self.b.x.device_ptr(), f) }
    }

    /// The PLE layer for `r` rows whose residual starts at `xp` (row stride XW).
    unsafe fn ple_layer_at(&self, r: usize, l: usize, xp: CUdeviceptr, f: Fwd) -> Result<()> {
        let p = format!("L{l}.ple");
        let (cache, slots, e8) = (self.ple.cache_ptr(), self.ple.slots_ptr(), self.b.e8.device_ptr());
        let (tab, n) = (self.ple.table_ptr(), (r * dgx_shapes::NGRAM_HEADS) as u32);
        let (scale, w, key, value) = (self.ple_scale, self.w(&format!("{p}.kv")), self.b.key.device_ptr(), self.b.value.device_ptr());
        let nv = self.ple.nvfp4();
        // ple_kv takes at most 32 rows (4 tiles of 8; at Qwen3.8 also its shared memory, ceil(rows/8)*8 token strides):
        // larger forwards run it in dense_piece-row pieces. Token bytes in e8: NVFP4 1536, FP8 2560, BF16 (Qwen4) 4096.
        // Qwen4 FP8 rows (NVIDIA checkpoint) take 2048 bytes a token (the *_f8 kernels). Qwen4 NVFP4 rows (FP4-Local)
        // are BF16 tokens after the gather, which therefore takes the table's scale.
        let f8 = self.ple.fp8_at_qwen4();
        let tok = if nv { PLE_NV_STRIDE - 16 } else if f8 { PLE_TOKEN_BYTES_F8 } else { PLE_TOKEN_BYTES };
        // One uint4 per thread over 16 heads x 96-byte (NVFP4), 160-byte (FP8), 128-byte (FP8, Qwen4) or 256-byte (BF16) rows.
        let no_nv = || Error::Other("the NVFP4 PLE kernels are not in this build's module".into());
        let no_f8 = || Error::Other("the Qwen4 FP8-row PLE kernels are not in this build's module".into());
        let nv4 = self.ple.nvfp4_at_qwen4();
        let (gather, gather_threads, kv) = if nv4 {
            (self.k.ple_gather_nv_bf16.as_ref().ok_or_else(no_nv)?, PLE_GATHER_THREADS, &self.k.ple_kv)
        } else if nv {
            (
                self.k.ple_gather_nv.as_ref().ok_or_else(no_nv)?,
                PLE_NV_GATHER_THREADS,
                self.k.ple_kv_nv.as_ref().ok_or_else(no_nv)?,
            )
        } else if f8 {
            (self.k.ple_gather_f8.as_ref().ok_or_else(no_f8)?, PLE_F8_GATHER_THREADS, self.k.ple_kv_f8.as_ref().ok_or_else(no_f8)?)
        } else {
            (&self.k.ple_gather, PLE_GATHER_THREADS, &self.k.ple_kv)
        };
        let (nk, nq, nc) = (self.w(&format!("{p}.norm_key")), self.w(&format!("{p}.norm_query")), self.w(&format!("{p}.norm_conv")));
        let (gated, normed, eps) = (self.b.gated.device_ptr(), self.b.normed.device_ptr(), EPS);
        let (hist, cw) = (self.hist_ptr_at(f.lane), self.w(&format!("{p}.conv_w")));
        // ple_seq: row_seq [r], seq_row_start [n], seq_hist_slot [n], commit_rows [n].
        let (ps, n_seq) = (self.host.ple_seq.device_ptr(), f.n_seq as usize);
        let (row_seq, srs, slot) = (ps, ps + (r * 4) as u64, ps + ((r + n_seq) * 4) as u64);
        unsafe {
            // Join the reader's round: every row's slot written, then release it.
            if !self.spec {
                self.ple.wait_round(&self.stream)?;
            }
            let gcfg = self.cfg((r as u32, 1, 1), gather_threads, 0);
            if nv4 {
                self.stream.launch(gather, &gcfg, &mut args![cache, slots, e8, scale])?;
            } else {
                self.stream.launch(gather, &gcfg, &mut args![cache, slots, e8])?;
            }
            self.stream.launch(&self.k.ple_round_done, &self.cfg((1, 1, 1), 32, 0), &mut args![tab, n])?;
            for (r0, rr) in self.dense_pieces(r) {
                let kv_smem = (rr.div_ceil(8) * 8 * if nv { PLE_NV_STRIDE } else { PLE_E8_STRIDE }) as u32;
                let (e8p, kp, vp, rows) = (e8 + (r0 * tok) as u64, key + (r0 * XW * 2) as u64, value + (r0 * HID * 2) as u64, rr as u32);
                // 48 blocks x T_PLE_KV_WARPS warps cover the (C + H) / 16 tiles of ple_kv (ple.cu KV_WARPS: 17 for Qwen3.8, 14 for Qwen4).
                // kv_smem is 0 at Qwen4 (PLE_E8_STRIDE = 0: the BF16 kernel reads e8 from global memory).
                // Qwen4: the row scales of the per-channel FP8 [key; value] projections last (0 = none).
                let (q4, rs) = (dgx_shapes::IS_QWEN4, self.rs(&format!("{p}.kv")));
                dgx_gpu::launch_plus!(self.stream, kv, &self.cfg((48, 1, 1), dgx_shapes::T_PLE_KV_WARPS as u32 * 32, kv_smem), q4, rs;
                    e8p, scale, w, kp, vp, rows)?;
            }
            self.stream.launch(
                &self.k.ple_gate,
                &self.cfg((r as u32, dgx_shapes::HC as u32, 1), 256, 0),
                &mut args![key, value, xp, nk, nq, nc, gated, normed, eps],
            )?;
            self.stream.launch(
                &self.k.ple_conv,
                &self.cfg((r as u32, (XW / 512) as u32, 1), 256, 0),
                &mut args![normed, gated, hist, cw, row_seq, srs, slot, xp],
            )?;
        }
        Ok(())
    }

    unsafe fn ple_commit(&self, r: usize) -> Result<()> {
        unsafe { self.ple_commit_f(r, self.fwd1()) }
    }

    unsafe fn ple_commit_f(&self, r: usize, f: Fwd) -> Result<()> {
        let (ps, n_seq) = (self.host.ple_seq.device_ptr(), f.n_seq as usize);
        let (normed, srs, slot, n, hist) = (
            self.b.normed.device_ptr(),
            ps + (r * 4) as u64,
            ps + ((r + n_seq) * 4) as u64,
            ps + ((r + 2 * n_seq) * 4) as u64,
            self.hist_ptr_at(f.lane),
        );
        unsafe { self.stream.launch(&self.k.ple_commit, &self.cfg((f.n_seq, (XW / 512) as u32, 1), 256, 0), &mut args![normed, srs, slot, n, hist])? };
        Ok(())
    }

    /// The single-sequence forward: one sequence, the current lane's slots.
    fn fwd1(&self) -> Fwd {
        Fwd { n_seq: 1, lane: self.lane }
    }

    /// Launches the whole forward for `r` rows of the current lane (inputs already written).
    unsafe fn launch_forward(&self, r: usize, tap: &mut Option<&mut Tap>) -> Result<()> {
        unsafe { self.launch_forward_f(r, self.fwd1(), tap) }
    }

    /// Launches one forward for `r` rows of `n_seq` sequences (one weight pass for all
    /// of them). The descriptors are in the multi-sequence layout (see
    /// [`prepare_seqs`](Self::prepare_seqs)): gdn_seqs[s] = {row_start, n_rows, slot = lane,
    /// n_replay}, qsa_seqs[s] = {row_start, n_rows, pos0, ring slot = lane}, ple_seq =
    /// row_seq[r], seq_row_start[n], seq_hist_slot[n], commit_rows[n]; sequence s uses
    /// page-table row s. Every state base is lane 0's, so the descriptors' slots address
    /// the lanes. A sequence with n_rows = 0 and n_replay = 0 is left untouched.
    ///
    /// # Safety
    /// The descriptors and the r tokens must be written (host or device) before the launch.
    pub unsafe fn launch_forward_seqs(&self, r: usize, n_seq: usize) -> Result<()> {
        assert!(n_seq >= 1 && n_seq <= self.st.lanes && r <= self.opts.max_rows);
        unsafe { self.launch_forward_f(r, Fwd { n_seq: n_seq as u32, lane: 0 }, &mut None) }
    }

    unsafe fn launch_forward_f(&self, r: usize, f: Fwd, tap: &mut Option<&mut Tap>) -> Result<()> {
        let pdl = self.opts.pdl;
        let (tok, emb, xp, ldx) = (self.host.tokens.device_ptr(), self.w("embed"), self.b.x.device_ptr(), XW as i32);
        unsafe { self.stream.launch(&self.k.embed, &self.cfg((r as u32, dgx_shapes::HC as u32, 1), (HID / 8) as u32, 0), &mut args![tok, emb, xp, ldx])? };
        for l in 0..self.layer_types.len() {
            if Some(l) == self.ple_layer {
                self.tap_bf16(tap, &format!("layers.{l}.ple.in"), &self.b.x, r, XW, XW)?;
                unsafe { self.ple_layer(r, l, f)? };
                self.tap_bf16(tap, &format!("layers.{l}.ple.out"), &self.b.x, r, XW, XW)?;
            }
            self.tap_bf16(tap, &format!("layers.{l}.attn_hc.state"), &self.b.x, r, XW, XW)?;
            unsafe { self.hc(r, &format!("L{l}.hc_attn"), dense::HC_DOWN_STRIPS as i32, self.b.inj_attn.device_ptr())? };
            self.tap_bf16(tap, &format!("layers.{l}.attn_hc.block_input"), &self.b.block_in, r, HID, HID)?;
            self.tap_bf16(tap, &format!("layers.{l}.attn_hc.injection"), &self.b.inj_attn, r, dgx_shapes::HC, dgx_shapes::HC)?;
            match self.layer_types[l] {
                LayerType::LinearAttention => unsafe {
                    self.gemv_in(r, &format!("L{l}.gdn.in"), GDN_PROJ, GDN_PROJ)?;
                    self.gdn(r, l, f)?;
                    self.tap_attn_out(tap, l, r, &format!("L{l}.gdn.out"))?;
                    self.proj_out(r, &format!("L{l}.gdn.out"))?;
                },
                LayerType::FullAttention => unsafe {
                    self.gemv_in(r, &format!("L{l}.qsa.in"), QSA_PROJ, QSA_PROJ)?;
                    self.qsa(r, l, f)?;
                    if let Some(t) = tap.as_mut() {
                        self.stream.synchronize()?;
                        let (sel, n_sel) = (self.b.sel.to_vec()?, self.b.n_sel.to_vec()?);
                        t(&format!("layers.{l}.qsa.sel"), r, QSA_TOPK, TapData::I32(&sel[..r * QSA_TOPK]));
                        t(&format!("layers.{l}.qsa.n_sel"), r, 1, TapData::I32(&n_sel[..r]));
                    }
                    self.tap_attn_out(tap, l, r, &format!("L{l}.qsa.out"))?;
                    self.proj_out(r, &format!("L{l}.qsa.out"))?;
                },
            }
            self.tap_bf16(tap, &format!("layers.{l}.mlp_hc.state"), &self.b.x, r, XW, XW)?;
            unsafe { self.hc(r, &format!("L{l}.hc_mlp"), dense::HC_DOWN_STRIPS as i32, self.b.inj_mlp.device_ptr())? };
            self.tap_bf16(tap, &format!("layers.{l}.mlp_hc.block_input"), &self.b.block_in, r, HID, HID)?;
            self.tap_bf16(tap, &format!("layers.{l}.mlp_hc.injection"), &self.b.inj_mlp, r, dgx_shapes::HC, dgx_shapes::HC)?;
            let x_in = self.b.block_in.device_ptr();
            unsafe {
                self.moe.route_raw(&self.stream, &self.k.moe, self.w(&format!("L{l}.moe.router")), x_in, r, pdl)?;
                self.moe.experts_raw_rs(
                    &self.stream,
                    false,
                    &self.k.moe,
                    self.w(&format!("L{l}.moe.experts")),
                    self.w(&format!("L{l}.moe.scale2")),
                    self.w(&format!("L{l}.moe.shared")),
                    x_in,
                    r,
                    pdl,
                    self.rs(&format!("L{l}.moe.shared")),
                    0,
                )?;
            }
            self.tap_f32(tap, &format!("layers.{l}.mlp_out"), &self.moe.out, r, HID)?;
            let (yp, ip, ldi) = (self.moe.out.device_ptr(), self.b.inj_mlp.device_ptr(), dgx_shapes::HC as i32);
            unsafe { self.stream.launch(&self.k.combine, &self.cfg((r as u32, (HID / 256) as u32, 1), 256, 0), &mut args![xp, ldx, yp, ip, ldi])? };
        }
        self.tap_bf16(tap, "final_mixer.state", &self.b.x, r, XW, XW)?;
        unsafe { self.hc(r, "final.hc", dense::HC_DOWN_STRIPS_FINAL as i32, self.b.inj_final.device_ptr())? };
        self.tap_bf16(tap, "final_mixer.block_input", &self.b.block_in, r, HID, HID)?;
        let (wp, sp, vocab) = (self.w("lm_head"), self.w("lm_head_scales"), VOCAB as i32);
        // Columns at or above the tokenizer's id limit come out as -inf (kernels/gemv.cu lm_head_body).
        let real_vocab = self.opts.real_vocab.min(VOCAB) as i32;
        for (r0, r) in self.dense_pieces(r) {
            self.bf16_reached(self.k.dense_names.lm_head[dense::variant(r)]);
            let (bi, ldb, mm) = (self.b.block_in.device_ptr() + (r0 * HID * 2) as u64, HID as i32, r as i32);
            let (lg, ldl) = (self.b.logits.device_ptr() + (r0 * VOCAB * 4) as u64, VOCAB as i32);
            let (ck, ci, stp, ctr) = (self.b.lm_key.device_ptr(), self.b.lm_idx.device_ptr(), self.b.lm_stats.device_ptr(), self.b.lm_ctr.device_ptr());
            let tl = self.b.top_logit.device_ptr() + (r0 * LM_TOPK * 4) as u64;
            let ti = self.b.top_idx.device_ptr() + (r0 * LM_TOPK * 4) as u64;
            let lse = self.b.lse.device_ptr() + (r0 * 4) as u64;
            unsafe {
                self.stream.launch(
                    &self.k.lm_head[dense::variant(r)],
                    &self.cfg((dense::GRID, 1, 1), dense::LM_HEAD_THREADS, 0),
                    &mut args![wp, sp, vocab, bi, ldb, mm, lg, ldl, ck, ci, stp, ctr, tl, ti, lse, real_vocab],
                )?;
            }
        }
        unsafe {
            if self.ple_layer.is_some() && !self.spec {
                self.ple_commit_f(r, f)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
extern crate self as dgx_engine;
#[cfg(test)]
#[path = "bin/common/load.rs"]
#[allow(dead_code)]
mod load;

/// The insert check on the GPU: it reads the rows and snapshots that the cache takes, all of them and nothing else.
#[cfg(test)]
mod insert_check_gpu {
    use super::*;

    /// Sets `n` BF16 or 2 x `n` FP8 elements at `at`, after the work on the stream.
    fn fill(e: &Engine, at: u64, n: usize, bits: u16) {
        let rc = unsafe { dgx_gpu::sys::cuMemsetD16Async(at, bits, n, e.stream.raw()) };
        assert_eq!(rc, dgx_gpu::sys::CUresult::CUDA_SUCCESS);
    }

    /// Both forms of the check, which must agree.
    fn finite(e: &mut Engine, pages: &[u32], rows: usize, snaps: &[usize]) -> bool {
        let now = e.cached_state_finite(pages, rows, snaps).unwrap();
        assert!(e.cached_state_check_start(0, pages, rows, snaps).unwrap());
        e.stream.synchronize().unwrap();
        assert_eq!(e.cached_state_check_poll(0).unwrap(), Some(now));
        now
    }

    /// NaN in both formats: 0xffff as BF16, and as two FP8 codes.
    const NAN: u16 = 0xffff;

    #[test]
    #[ignore = "launches CUDA: run under the GPU lock"]
    fn it_reads_what_the_cache_takes_and_nothing_else() {
        let path = |name: &str| std::path::PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")));
        let opts = Options { max_ctx: 40_960, snapshots: 4, ..Options::default() };
        let mut e = load::engine_from_dgxw_in(&path("DGX_CHECKPOINT"), &path("DGX_TEST_DGXW"), opts).unwrap();
        // 150 rows: two full pages, 22 rows in page 9, five complete groups there. Page 4 is a round's margin.
        let (pages, rows) = ([7u32, 3, 9, 4], 150);
        assert!(finite(&mut e, &pages, rows, &[0, 1, 2, 3]), "all zero");
        let (nq, ng) = (e.qsa_index.iter().flatten().count(), e.gdn_index.iter().flatten().count());
        let (kv, ix) = (if e.opts.kv_fp8 { 1 } else { 2 }, if e.opts.ix_fp8 { 1 } else { 2 });
        // (name, base, layers, bytes of a head's row, bytes of a key)
        let mut paged = vec![("target", e.st.kv.device_ptr(), e.st.ck.device_ptr(), nq, 2 * dgx_shapes::HEAD_DIM * kv, 128 * ix)];
        if e.st.mtp {
            paged.push(("draft", e.st.mtp_kv.device_ptr(), e.st.mtp_ck.device_ptr(), 1, 2 * dgx_shapes::HEAD_DIM * 2, 256));
        }
        let (mut cases, pool) = (0, e.st.pages);
        for (name, kvp, ckp, layers, row, key) in paged {
            for l in [0, layers / 2, layers - 1] {
                let page = |p: usize| (l * pool + p) as u64;
                for h in 0..dgx_shapes::NKV {
                    // (page, row in the page, whether the cache takes it): the last element of the row's keys and values.
                    for (p, r, takes) in [(7, 0, true), (3, 63, true), (9, 0, true), (9, 21, true), (9, 22, false), (9, 63, false), (4, 0, false), (5, 0, false)] {
                        for end in [row / 2, row] {
                            let at = kvp + (page(p) * (dgx_shapes::NKV * PAGE) as u64 + (h * PAGE + r) as u64) * row as u64 + end as u64 - 2;
                            fill(&e, at, 1, NAN);
                            assert_eq!(finite(&mut e, &pages, rows, &[]), !takes, "{name} layer {l}, KV head {h}, page {p}, row {r}, end {end}");
                            fill(&e, at, 1, 0);
                            cases += 1;
                        }
                    }
                }
                for (p, g, takes) in [(7, 0, true), (3, 15, true), (9, 4, true), (9, 5, false), (4, 0, false)] {
                    let at = ckp + (page(p) * insert_check::PAGE_GROUPS as u64 + g) * key as u64;
                    fill(&e, at, 1, NAN);
                    assert_eq!(finite(&mut e, &pages, rows, &[]), !takes, "{name} layer {l}, page {p}, compressed key {g}");
                    fill(&e, at, 1, 0);
                    cases += 1;
                }
            }
        }
        // A snapshot of the prefill (2) beside the turn's own (0).
        let mut parts = vec![("state", e.st.snap_state.device_ptr(), ng, GDN_STATE), ("conv", e.st.snap_conv.device_ptr(), ng, GDN_CONV), ("ring", e.st.snap_ring.device_ptr(), nq, RING)];
        if e.st.mtp {
            parts.push(("draft ring", e.st.snap_mtp_ring.device_ptr(), 1, RING));
        }
        for (name, base, layers, n) in parts {
            for l in [0, layers - 1] {
                let at = base + (((2 * layers + l + 1) * n - 1) * 2) as u64;
                fill(&e, at, 1, NAN);
                for (snaps, ok) in [(&[0usize, 1, 3][..], true), (&[0, 2], false), (&[2, 0], false), (&[2], false)] {
                    assert_eq!(finite(&mut e, &pages, rows, snaps), ok, "{name}, layer {l}, snapshots {snaps:?}");
                    cases += 1;
                }
                fill(&e, at, 1, 0);
            }
        }
        assert!(finite(&mut e, &pages, rows, &[0, 1, 2, 3]), "every fill was taken back");
        println!("insert check: {cases} cases, {nq} attention and {ng} GDN layers");

        // The time beside the check of before: one launch a layer, whole pages with the margin, one snapshot.
        let long: Vec<u32> = (0..514).collect();
        let before = |e: &Engine| {
            let mut s = Vec::new();
            for l in 0..nq {
                let (k, c, _, _, _) = e.qsa_ptrs_at(l, 0);
                s.push((k, 2 * PAGE * KV_ROW * kv, 1 - e.opts.kv_fp8 as u32, long.clone()));
                s.push((c, 16 * 128 * ix, 1 - e.opts.ix_fp8 as u32, long.clone()));
            }
            if e.st.mtp {
                s.push((e.st.mtp_kv.device_ptr(), 2 * PAGE * KV_ROW * 2, 1, long.clone()));
                s.push((e.st.mtp_ck.device_ptr(), 16 * 128 * 2, 1, long.clone()));
            }
            s.extend(e.nf_scans(&[], 0, &[0]));
            s
        };
        let time = |e: &mut Engine, scans: &[(u64, usize, u32, Vec<u32>)]| {
            let all: Vec<u32> = scans.iter().flat_map(|s| s.3.iter().copied()).collect();
            e.st.nf_regions.copy_from_host(&all).unwrap();
            let mut t: Vec<f64> = (0..21)
                .map(|_| {
                    e.stream.synchronize().unwrap();
                    let t0 = std::time::Instant::now();
                    e.nf_launch(scans, e.st.nf_regions.device_ptr(), e.st.nf_flag.device_ptr()).unwrap();
                    e.stream.synchronize().unwrap();
                    t0.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            t.remove(0);
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        };
        let rows = 512 * PAGE + 22;
        let lists = [("before", before(&e)), ("now", e.nf_scans(&long, rows, &[0])), ("now, 4 snapshots", e.nf_scans(&long, rows, &[0, 1, 2, 3])), ("before", before(&e)), ("now", e.nf_scans(&long, rows, &[0]))];
        let t: Vec<f64> = lists.iter().map(|(_, s)| time(&mut e, s)).collect();
        for ((name, s), t) in lists.iter().zip(&t) {
            println!("insert check of {rows} rows, {name}: {} launches, {t:.3} ms (median of 20)", s.len());
        }
        assert!(t[1].min(t[4]) <= 1.1 * t[0].min(t[3]), "the check got slower: {t:?}");
    }
}

#[cfg(test)]
mod kernel_load {
    use super::*;

    /// The decode kernel table loads, with every shared memory attribute it sets, for both KV formats and
    /// both dense packings, without weights. Before the fix, Qwen3.8 with BF16 KV failed here (qsa_attend_kv16_gs).
    #[test]
    #[ignore = "launches CUDA: run under the GPU lock"]
    fn kernels_load_for_both_kv_formats() {
        let ctx = Context::new(0).unwrap();
        for m in dgx_kernels::MODULES {
            println!("module: {}", m.describe());
            let module = Module::load(&ctx, m.image()).unwrap();
            let km = kernel_module(&module, m.max_ctx).unwrap();
            assert!(std::ptr::eq(km, m));
            let mut bad = Vec::new();
            // The FP8 and x2 lines keep their existing text (gssmem/fx-check.py parses them); the bf16 lines follow.
            for kv_fp8 in [true, false] {
                for x2 in [false, true] {
                    let o = Options { kv_fp8, ..Options::default() };
                    let r = Kernels::load(&module, km, &o, if x2 { DenseKernels::X2 } else { DenseKernels::Fp8 });
                    println!("Kernels::load kv_fp8 {kv_fp8} x2 {x2}: {}", match &r { Ok(_) => "ok".to_string(), Err(e) => format!("{e:#}") });
                    if r.is_err() {
                        bad.push((kv_fp8, if x2 { "x2" } else { "fp8" }));
                    }
                }
            }
            for kv_fp8 in [true, false] {
                let o = Options { kv_fp8, ..Options::default() };
                let r = Kernels::load(&module, km, &o, DenseKernels::Bf16);
                println!("Kernels::load kv_fp8 {kv_fp8} bf16: {}", match &r { Ok(_) => "ok".to_string(), Err(e) => format!("{e:#}") });
                if r.is_err() {
                    bad.push((kv_fp8, "bf16"));
                }
            }
            assert!(bad.is_empty(), "Kernels::load failed for (kv_fp8, dense) {bad:?}");
        }
    }
}
