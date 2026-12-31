//! One MTP draft step for M sequences (one row each), every kernel on one
//! stream and graph-capturable:
//!
//! ```text
//! mtp_pre_fc                 e = GemmaRMS(embed[token]), h = GemmaRMS(hidden) (4 streams)
//! gemv_in x 2                fe = fc_embedding(e), fh = fc_hidden(h)
//! mtp_combine                X_s = fh_s + fe
//! hc_pre (attn)              block_in, inj = mix(X)
//! gemv_in (qsa.in), qsa_prep, qsa_select_score, qsa_select_topk,
//! qsa_attend, qsa_attend_merge, gemv_proj_out        X += attn
//! hc_pre (mlp), moe_route, moe_experts_t8, fwd_combine  X += MoE (FP8 experts)
//! hc_pre (hc_final, no injection)                    block_in = the sample hidden
//! mtp_head                   draft logits, top 64
//! sample_prep, mtp_draft_pick   the draft token and q, written for sample_accept
//! ```
//!
//! X after `fwd_combine` is the MTP's multi-stream output: the next step's
//! `hidden` (draft steps chain on the MTP's own output). The first step's hidden is the target's
//! pre-final-mixer state of the row being continued.
//!
//! Weights come from the loader's `mtp.*` entries plus `embed`: the routed
//! experts in T8 (`mtp.L0.moe.experts`) and the NVFP4 draft head
//! (`mtp.draft_head`, `mtp.draft_head_gscale`), which the loader builds as
//! [`DraftHead::build_head`] does.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Function, HostBuffer, LaunchConfig, Module, Stream, args, sys::CUdeviceptr};
use dgx_kernels::{dense, names};
use dgx_loader::Weights;
use dgx_model::CheckpointIndex;
use dgx_moe::{MoeKernels, MoeScratch};

use crate::mtp::{DRAFT_BASE, DRAFT_ROWS, DRAFT_VALID, HEAD_BYTES, SLICES, SPECIAL0};
use crate::sample::{MAX_CAND, SampleRow, SampleSeq};

const H: usize = dgx_shapes::HIDDEN;
const XW: usize = dgx_shapes::XW;
/// Columns of a QSA layer's `qsa.in` output (qsa.cu IK_OFF + ID): mirrors `dgx_engine::QSA_PROJ` (13952 for Qwen3.8).
const QSA_PROJ: usize = dgx_shapes::NQ * 2 * dgx_shapes::HEAD_DIM + 2 * dgx_shapes::NKV * dgx_shapes::HEAD_DIM + 4 * 128 + 128;
/// Attention output width (NV x GDN_DIM = NQ x HEAD_DIM; 6144 for Qwen3.8), mirrors `dgx_engine::CORE`.
const CORE: usize = dgx_shapes::GDN_VDIM;
/// Elements of one KV head set of one token (NKV x HEAD_DIM).
const KV_ROW: usize = dgx_shapes::NKV * dgx_shapes::HEAD_DIM;
/// Grid x of `qsa_attend_merge` and grid y of the attend and merge kernels (kv heads).
const QSA_MERGE_GRID_X: u32 = dgx_kernels::QSA_QROWS as u32;
const NKV_GRID: u32 = dgx_shapes::NKV as u32;
const PAGE: usize = 64;
const EPS: f32 = 1e-6;
/// Most rows of one step ([`DraftHead::enqueue_rows`]): the catch-up after a round of
/// up to 64 verify rows (padded row tiers). The dense ops and the draft head run steps
/// above `dense::MAX_ROWS` (32) as 32-row pieces, which is exact (their sums do not
/// depend on the row count); steps of up to 32 rows launch as before.
pub const MAX_STEP_ROWS: usize = 64;

/// Row pieces of a dense op over `m` rows: (first row, rows), each at most 32.
fn pieces(m: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..m).step_by(dense::MAX_ROWS).map(move |r0| (r0, dense::MAX_ROWS.min(m - r0)))
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Gpu(#[from] dgx_gpu::Error),
    #[error(transparent)]
    Moe(#[from] dgx_moe::Error),
    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, Error>;

#[track_caller] // DGX_MEM_TRACE names the line that called zeros, not this one.
fn zeros<T: Copy>(ctx: &Arc<Context>, n: usize) -> Result<DeviceBuffer<T>> {
    let mut b = DeviceBuffer::alloc(ctx, n.max(1))?;
    b.memset_u8(0)?;
    Ok(b)
}

/// Bytes of weights one draft step streams at M = 1 (each routed expert of the
/// row once): the denominator of its bandwidth.
pub fn step_weight_bytes(w: &Weights) -> u64 {
    let e = |n: &str| w.manifest.get(n).map_or(0, |e| e.bytes);
    let dense: u64 = [
        "mtp.fc_embedding", "mtp.fc_hidden", "mtp.L0.qsa.in", "mtp.L0.qsa.out", "mtp.L0.hc_attn.down", "mtp.L0.hc_attn.up",
        "mtp.L0.hc_mlp.down", "mtp.L0.hc_mlp.up", "mtp.hc_final.down", "mtp.hc_final.up", "mtp.L0.moe.router",
        "mtp.L0.moe.shared",
    ]
    .iter()
    .map(|n| e(n) + e(&format!("{n}_scales")))
    .sum();
    dense + dgx_shapes::TOPK as u64 * dgx_moe::SHARED_BYTES as u64 + HEAD_BYTES as u64
}

struct Kernels {
    pre_fc: Function,
    combine_mtp: Function,
    gemv_in: [Function; 3],
    hc_pre: [Function; 3],
    proj_out: [Function; 3],
    qsa_prep: Function,
    qsa_score: Function,
    qsa_topk: Function,
    qsa_attend: Function,
    qsa_attend_p2: Function,
    qsa_attend_p4: Function,
    /// Dynamic shared memory of the three attend kernels, from the loaded module's record.
    attend_smem: u32,
    qsa_pieces: Function,
    qsa_merge: Function,
    fwd_combine: Function,
    head: [Function; 2],
    sample_prep: Function,
    pick: Function,
    moe: MoeKernels,
}

/// The MTP draft head: weights in engine layout, scratch for up to
/// `max_seqs` sequences, and one MTP KV cache per sequence.
pub struct DraftHead {
    pub ctx: Arc<Context>,
    k: Kernels,
    w: Vec<(String, CUdeviceptr)>,
    /// Routed experts in T8 (512 x SHARED_BYTES), the draft head's NVFP4
    /// tiles and its global scale: loader entries.
    experts: CUdeviceptr,
    /// Set when the checkpoint's MTP experts are NVFP4 (FP4-Local): `experts`
    /// then holds T4 tiles (512 x EXPERT_BYTES) and this their f32 [512][3]
    /// global scales (`mtp.L0.moe.scale2`); they run on the W4A16 decode kernel.
    experts_scale2: Option<CUdeviceptr>,
    /// Per-channel FP8 row scales of the T8 routed experts (`mtp.L0.moe.experts_rowscales`, Qwen4 builds), or 0.
    experts_rs: CUdeviceptr,
    head: CUdeviceptr,
    gscale: CUdeviceptr,
    max_seqs: usize,
    /// Attention pieces `part` and `qsa_pieces` hold: max_seqs, or more after [`reserve_pieces`](Self::reserve_pieces).
    piece_cap: usize,
    pages: usize,
    // Activations.
    /// Draft input tokens [M] (the previous step's draft, or the last accepted token).
    pub tokens: DeviceBuffer<i32>,
    /// Multi-stream state [M][10240]: the step's `hidden` input, then its output.
    pub x: DeviceBuffer<u16>,
    e_norm: DeviceBuffer<u16>,
    h_norm: DeviceBuffer<u16>,
    fe: DeviceBuffer<u16>,
    fh: DeviceBuffer<u16>,
    block_in: DeviceBuffer<u16>,
    inj_attn: DeviceBuffer<u16>,
    inj_mlp: DeviceBuffer<u16>,
    inj_final: DeviceBuffer<u16>,
    proj: DeviceBuffer<u16>,
    core: DeviceBuffer<u16>,
    hc_p: DeviceBuffer<f32>,
    hc_rrms: DeviceBuffer<f32>,
    hc_act: DeviceBuffer<u16>,
    hc_bar: DeviceBuffer<u32>,
    po_part: DeviceBuffer<f32>,
    po_ctr: DeviceBuffer<u32>,
    moe: MoeScratch,
    // QSA state and scratch.
    q: DeviceBuffer<u16>,
    iq: DeviceBuffer<u8>,
    scores: DeviceBuffer<f32>,
    score_stride: usize,
    sel: DeviceBuffer<i32>,
    n_sel: DeviceBuffer<i32>,
    topk_scratch: DeviceBuffer<i32>,
    part: DeviceBuffer<f32>,
    /// `fwd_qsa_pieces` output, [4 max_seqs] int4.
    qsa_pieces: DeviceBuffer<i32>,
    /// Most rows of one sequence in an [`enqueue_rows`](Self::enqueue_rows) step: the
    /// catch-up after a round verifies up to draft depth + 1 per sequence. Above 9
    /// (copy drafts) attention runs such steps as two pieces per sequence, above 18 as four.
    pub seq_rows: usize,
    kv: DeviceBuffer<u8>,
    ck: DeviceBuffer<u8>,
    ring_keys: DeviceBuffer<u16>,
    table: DeviceBuffer<i32>,
    cos_sin: DeviceBuffer<u16>,
    /// QSA sequences {row_start, 1, pos, slot} per sequence: written by the
    /// host ([`set_positions`](Self::set_positions)) or by the round graph
    /// (`round_draft_inputs`).
    pub qsa_seqs: DeviceBuffer<i32>,
    // Head and sampling.
    logits: DeviceBuffer<f32>,
    cand_key: DeviceBuffer<u32>,
    cand_idx: DeviceBuffer<u32>,
    head_ctr: DeviceBuffer<u32>,
    pub top_logit: DeviceBuffer<f32>,
    pub top_id: DeviceBuffer<i32>,
    row_seq: DeviceBuffer<u32>,
    /// Draft sampling parameters (crate::mtp::draft_seqs), one per sequence.
    pub draft_seqs: DeviceBuffer<SampleSeq>,
    pub rows: DeviceBuffer<SampleRow>,
    /// The prompt pass's input tokens [max_ctx] and QSA sequence {0, rows,
    /// pos0, slot} (written on the stream by the engine's pass).
    pf_tokens: DeviceBuffer<i32>,
    pf_seqs: DeviceBuffer<i32>,
    /// An external MTP KV (use_kv_pool), else the head's own.
    pool: Option<(CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr, usize)>,
    /// The lanes' rotary entries for prompts with pictures (use_rope_entries), one per sequence.
    rope_entries: Option<CUdeviceptr>,
}

/// What the engine's layer-major MTP pass over a prompt needs from
/// the head: the MTP KV of sequence slot 0 and scratch for the pass's inputs.
pub struct MtpKv {
    pub kv: CUdeviceptr,
    pub ck: CUdeviceptr,
    pub ring: CUdeviceptr,
    pub table: CUdeviceptr,
    pub pages: usize,
    pub cos_sin: CUdeviceptr,
    /// [max_ctx] i32: the pass's next tokens.
    pub tokens: CUdeviceptr,
    pub max_rows: usize,
    /// 4 x i32: the pass's QSA sequence.
    pub seqs: CUdeviceptr,
}

impl DraftHead {
    /// Scratch for `max_seqs` sequences of up to `max_ctx` tokens. `weights`
    /// must hold the loader's `mtp.*` entries and `embed`; `cos_sin` is the
    /// QSA RoPE table.
    pub fn new(
        ctx: &Arc<Context>,
        module: &Arc<Module>,
        weights: &Weights,
        cos_sin: &[u16],
        max_seqs: usize,
        max_ctx: usize,
    ) -> Result<Self> {
        Self::with_kv(ctx, module, weights, cos_sin, max_seqs, max_ctx, true)
    }

    /// [`new`](Self::new) without the head's own MTP KV: the caller supplies
    /// it with [`use_kv_pool`](Self::use_kv_pool) (the engine's MTP page pool)
    /// before the first step.
    pub fn new_pooled(ctx: &Arc<Context>, module: &Arc<Module>, weights: &Weights, cos_sin: &[u16], max_seqs: usize, max_ctx: usize) -> Result<Self> {
        Self::with_kv(ctx, module, weights, cos_sin, max_seqs, max_ctx, false)
    }

    /// Uses an external MTP KV: `kv` [pages][2][64][512] BF16, `ck`
    /// [pages][16][128] BF16, `ring` [seqs][16][128] BF16 (sequence s's ring at
    /// slot s) and `table` [seqs][tw] (sequence s's pages at row s).
    pub fn use_kv_pool(&mut self, kv: CUdeviceptr, ck: CUdeviceptr, ring: CUdeviceptr, table: CUdeviceptr, tw: usize) {
        self.pool = Some((kv, ck, ring, table, tw));
    }

    /// Prompts may hold pictures: sequence s takes its rotary rows as entry s of `entries` says, the engine's
    /// `Engine::rope_entries`. Call it before the first step: a captured step keeps its kernel.
    pub fn use_rope_entries(&mut self, module: &Arc<Module>, entries: CUdeviceptr) -> Result<()> {
        self.k.qsa_prep = module.function(names::QSA_PREP_MM_KV16_IX16)?;
        self.rope_entries = Some(entries);
        Ok(())
    }

    /// (kv, ck, ring, table, table width) of the MTP KV in use.
    fn kv_ptrs(&self) -> (CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr, usize) {
        self.pool.unwrap_or((self.kv.device_ptr(), self.ck.device_ptr(), self.ring_keys.device_ptr(), self.table.device_ptr(), self.pages))
    }

    #[allow(clippy::too_many_arguments)]
    fn with_kv(ctx: &Arc<Context>, module: &Arc<Module>, weights: &Weights, cos_sin: &[u16], max_seqs: usize, max_ctx: usize, own_kv: bool) -> Result<Self> {
        assert!((1..=MAX_STEP_ROWS).contains(&max_seqs), "max_seqs counts rows: at most {MAX_STEP_ROWS}");
        let f = |n: &std::ffi::CStr| module.function(n);
        let three = |a: [&std::ffi::CStr; 3]| -> Result<[Function; 3]> { Ok([f(a[0])?, f(a[1])?, f(a[2])?]) };
        let hc_pre = three(names::HC_PRE)?;
        for k in &hc_pre {
            k.set_max_dynamic_shared_mem(dense::HC_PRE_SMEM_BYTES)?;
        }
        let qsa_score = f(names::QSA_SELECT_SCORE_IX16)?;
        qsa_score.set_max_dynamic_shared_mem(dgx_kernels::QSA_SELECT_SCORE_IX16_SMEM)?;
        // The MTP layer's KV cache is BF16: an FP8 MTP cache lowers draft
        // acceptance.
        let attend_smem = dgx_kernels::loaded(module.image(), module.function(names::QSA_UNION_TEST).is_ok(), max_ctx).map_err(Error::Other)?.attend_kv16_smem;
        let attend = |n: &std::ffi::CStr| -> Result<Function> {
            let a = f(n)?;
            a.set_max_dynamic_shared_mem(attend_smem)?;
            Ok(a)
        };
        let qsa_attend = attend(names::QSA_ATTEND_KV16)?;
        let qsa_attend_p2 = attend(names::QSA_ATTEND_KV16_P2)?;
        let qsa_attend_p4 = attend(names::QSA_ATTEND_KV16_P4)?;
        let k = Kernels {
            pre_fc: f(names::MTP_PRE_FC)?,
            combine_mtp: f(names::MTP_COMBINE)?,
            gemv_in: three(names::GEMV_IN)?,
            hc_pre,
            proj_out: three(names::GEMV_PROJ_OUT)?,
            qsa_prep: f(names::QSA_PREP_KV16_IX16)?,
            qsa_score,
            qsa_topk: f(names::QSA_SELECT_TOPK)?,
            qsa_attend,
            qsa_attend_p2,
            qsa_attend_p4,
            attend_smem,
            qsa_pieces: f(names::FWD_QSA_PIECES)?,
            qsa_merge: f(names::QSA_ATTEND_MERGE)?,
            fwd_combine: f(names::FWD_COMBINE)?,
            head: [f(names::MTP_HEAD[0])?, f(names::MTP_HEAD[1])?],
            sample_prep: f(names::SAMPLE_PREP)?,
            pick: f(names::MTP_DRAFT_PICK)?,
            // A bf16 dense pack's MTP experts and shared expert are T16: moe_experts_t16 (MoeKernels::w16).
            moe: if weights.manifest.dense_bf16() { MoeKernels::load(module)?.with_bf16(module)? } else { MoeKernels::load(module)? },
        };
        let w: Vec<(String, CUdeviceptr)> =
            weights.manifest.entries.iter().filter_map(|e| weights.ptr(&e.name).map(|p| (e.name.clone(), p))).collect();
        let get = |n: &str| w.iter().find(|(m, _)| m == n).map(|x| x.1).ok_or_else(|| Error::Other(format!("weight {n} not loaded")));

        let experts = get("mtp.L0.moe.experts")?;
        let experts_scale2 = get("mtp.L0.moe.scale2").ok();
        let experts_rs =
            if dgx_shapes::IS_QWEN4 { get(&format!("mtp.L0.moe.experts{}", dgx_loader::plan::ROWSCALES_SUFFIX)).unwrap_or(0) } else { 0 };
        let head = get("mtp.draft_head")?;
        let gscale = get("mtp.draft_head_gscale")?;

        let m = max_seqs;
        let pages = max_ctx.div_ceil(PAGE) + 1;
        let score_stride = (max_ctx / 4).div_ceil(64) * 64;
        // Without its own KV the head keeps one-element placeholders.
        let (kv_seqs, kv_pages) = if own_kv { (m, pages) } else { (1, 1) };
        let mut table = DeviceBuffer::<i32>::alloc(ctx, kv_seqs * kv_pages)?;
        table.copy_from_host(&(0..(kv_seqs * kv_pages) as i32).collect::<Vec<_>>())?;
        let mut cs = DeviceBuffer::<u16>::alloc(ctx, cos_sin.len())?;
        cs.copy_from_host(cos_sin)?;
        let mut row_seq = DeviceBuffer::<u32>::alloc(ctx, m)?;
        row_seq.copy_from_host(&(0..m as u32).collect::<Vec<_>>())?;
        Ok(Self {
            ctx: ctx.clone(),
            k,
            w,
            experts,
            experts_scale2,
            experts_rs,
            head,
            gscale,
            max_seqs,
            piece_cap: m,
            pages,
            tokens: zeros(ctx, m)?,
            x: zeros(ctx, m * XW)?,
            e_norm: zeros(ctx, m * H)?,
            h_norm: zeros(ctx, dgx_shapes::HC * m * H)?,
            fe: zeros(ctx, m * H)?,
            fh: zeros(ctx, dgx_shapes::HC * m * H)?,
            block_in: zeros(ctx, m * H)?,
            inj_attn: zeros(ctx, m * dgx_shapes::HC)?,
            inj_mlp: zeros(ctx, m * dgx_shapes::HC)?,
            inj_final: zeros(ctx, m * dgx_shapes::HC)?,
            proj: zeros(ctx, m * QSA_PROJ)?,
            core: zeros(ctx, m * CORE)?,
            hc_p: zeros(ctx, dense::HC_P_FLOATS)?,
            hc_rrms: zeros(ctx, dense::HC_RRMS_FLOATS)?,
            hc_act: zeros(ctx, dense::HC_ACT_ELEMS)?,
            hc_bar: zeros(ctx, 1)?,
            po_part: zeros(ctx, dense::PROJ_OUT_PARTIAL_FLOATS)?,
            po_ctr: zeros(ctx, dense::PROJ_OUT_COUNTERS)?,
            moe: MoeScratch::new(ctx, m)?,
            q: zeros(ctx, m * dgx_shapes::NQ * dgx_shapes::HEAD_DIM)?,
            iq: zeros(ctx, m * 4 * 128 * 2)?,
            scores: zeros(ctx, m * score_stride)?,
            score_stride,
            sel: zeros(ctx, m * 512)?,
            n_sel: zeros(ctx, m)?,
            topk_scratch: zeros(ctx, m * dgx_kernels::QSA_TOPK_SCRATCH_PER_ROW)?,
            part: zeros(ctx, m * dgx_kernels::QSA_ATTEND_PART_PER_SEQ)?,
            qsa_pieces: zeros(ctx, 4 * m * 4)?,
            seq_rows: dgx_kernels::QSA_ATTEND_ROWS,
            kv: zeros(ctx, kv_seqs * kv_pages * 2 * PAGE * KV_ROW * 2)?,
            ck: zeros(ctx, kv_seqs * kv_pages * 16 * 128 * 2)?,
            ring_keys: zeros(ctx, kv_seqs * dgx_kernels::QSA_RING_ROWS * 128)?,
            pool: None,
            rope_entries: None,
            table,
            cos_sin: cs,
            qsa_seqs: zeros(ctx, 4 * m)?,
            pf_tokens: zeros(ctx, max_ctx)?,
            pf_seqs: zeros(ctx, 4)?,
            logits: zeros(ctx, m * DRAFT_ROWS)?,
            // mtp_head scratch [rows][48][64] per launch of at most 32 rows; a step of
            // more rows gives each 32-row piece its own region.
            cand_key: zeros(ctx, m.max(32) * 48 * 64)?,
            cand_idx: zeros(ctx, m.max(32) * 48 * 64)?,
            head_ctr: zeros(ctx, 1)?,
            top_logit: zeros(ctx, m * MAX_CAND)?,
            top_id: zeros(ctx, m * MAX_CAND)?,
            row_seq,
            draft_seqs: zeros(ctx, m)?,
            rows: zeros(ctx, m)?,
        })
    }

    /// Room in the catch-up's attention pieces for `lanes` sequences of [`seq_rows`](Self::seq_rows) rows:
    /// `part` and `qsa_pieces` grow to max(max_seqs, pieces x lanes). Call after setting `seq_rows` and
    /// before capturing a graph that uses them (MultiRound::new_batch does both).
    pub fn reserve_pieces(&mut self, lanes: usize) -> Result<()> {
        let need = (dgx_kernels::qsa_pieces(self.seq_rows) * lanes).max(self.max_seqs);
        if need > self.piece_cap {
            self.part = zeros(&self.ctx, need * dgx_kernels::QSA_ATTEND_PART_PER_SEQ)?;
            self.qsa_pieces = zeros(&self.ctx, 4 * 4 * need)?;
            self.piece_cap = need;
        }
        Ok(())
    }

    /// The draft head from the checkpoint: rows in draft order, quantised to
    /// NVFP4 (mtp_head_amax, mtp_head_quant) and tiled (moe_pack_nvfp4).
    pub fn build_head(
        ctx: &Arc<Context>,
        module: &Arc<Module>,
        stream: &Stream,
        index: &CheckpointIndex,
    ) -> Result<(DeviceBuffer<u8>, DeviceBuffer<f32>)> {
        let lm = index.get("lm_head.weight").ok_or_else(|| Error::Other("lm_head.weight missing".into()))?;
        let file = File::open(index.shard_path(lm)).map_err(|e| Error::Other(e.to_string()))?;
        let mut host = HostBuffer::<u8>::alloc_zeroed(ctx, DRAFT_VALID * H * 2)?;
        let buf = host.as_mut_slice();
        let io = |e: std::io::Error| Error::Other(format!("lm_head: {e}"));
        file.read_exact_at(&mut buf[..DRAFT_BASE * H * 2], lm.offset).map_err(io)?;
        file.read_exact_at(&mut buf[DRAFT_BASE * H * 2..], lm.offset + (SPECIAL0 * H * 2) as u64).map_err(io)?;
        let amax = zeros::<u32>(ctx, 1)?;
        let w4 = zeros::<u8>(ctx, DRAFT_ROWS * H / 2)?;
        let s4 = zeros::<u8>(ctx, DRAFT_ROWS * H / 16)?;
        let g = zeros::<f32>(ctx, 1)?;
        let tiles = zeros::<u8>(ctx, HEAD_BYTES)?;
        let f = |n: &std::ffi::CStr| module.function(n);
        let (r, a, wp, sp, gp, t) = (host.device_ptr(), amax.device_ptr(), w4.device_ptr(), s4.device_ptr(), g.device_ptr(), tiles.device_ptr());
        let (null, ns, kk) = (0u64, SLICES as i32, H as i32);
        unsafe {
            stream.launch(&f(names::MTP_HEAD_AMAX)?, &LaunchConfig::linear(48 * 8, 256), &mut args![r, a])?;
            stream.launch(&f(names::MTP_HEAD_QUANT)?, &LaunchConfig::linear(48 * 16, 256), &mut args![r, a, wp, sp, gp])?;
            stream.launch(&f(c"moe_pack_nvfp4")?, &LaunchConfig::linear(48 * 16, 256), &mut args![t, wp, sp, null, null, ns, kk])?;
        }
        stream.synchronize()?;
        drop(host);
        Ok((tiles, g))
    }

    fn w(&self, n: &str) -> CUdeviceptr {
        self.w.iter().find(|(m, _)| m == n).unwrap_or_else(|| panic!("weight {n} not loaded")).1
    }

    /// The per-channel FP8 row scales of weight `n` (`{n}_rowscales`), or 0; always 0 in Qwen3.8 builds, whose
    /// kernels take no row-scale parameter (kernels/shapes.cuh DGX_RS_*).
    fn rs(&self, n: &str) -> CUdeviceptr {
        if !dgx_shapes::IS_QWEN4 {
            return 0;
        }
        let name = format!("{n}{}", dgx_loader::plan::ROWSCALES_SUFFIX);
        self.w.iter().find(|(m, _)| *m == name).map_or(0, |x| x.1)
    }

    /// Most rows (and sequences) of one step.
    pub fn max_seqs(&self) -> usize {
        self.max_seqs
    }

    /// The head's full draft logits of its last call: (pointer, row stride),
    /// [m][stride] f32, pad rows -inf.
    pub fn logits_ptr(&self) -> (CUdeviceptr, usize) {
        (self.logits.device_ptr(), DRAFT_ROWS)
    }

    /// The MTP KV of sequence slot 0 and the prompt pass's scratch.
    pub fn mtp_kv(&self) -> MtpKv {
        let (kv, ck, ring, table, pages) = self.kv_ptrs();
        MtpKv {
            kv,
            ck,
            ring,
            table,
            pages,
            cos_sin: self.cos_sin.device_ptr(),
            tokens: self.pf_tokens.device_ptr(),
            max_rows: self.pf_tokens.len(),
            seqs: self.pf_seqs.device_ptr(),
        }
    }

    fn cfg(grid: (u32, u32, u32), block: u32, smem: u32) -> LaunchConfig {
        LaunchConfig { grid, block: (block, 1, 1), shared_mem_bytes: smem, pdl: true }
    }

    /// Sets sequence s's MTP attention position for the next step (synchronous).
    pub fn set_positions(&mut self, pos: &[i32]) -> Result<()> {
        let q: Vec<i32> = pos.iter().enumerate().flat_map(|(s, &p)| [s as i32, 1, p, s as i32]).collect();
        self.qsa_seqs.copy_from_host(&q)?;
        Ok(())
    }

    /// hc_pre over `m` rows, in 32-row pieces above 32.
    unsafe fn hc(&self, s: &Stream, m: usize, name: &str, strips: i32, inj: CUdeviceptr) -> Result<()> {
        let (np, wd, sd) = (self.w(&format!("{name}.norm")), self.w(&format!("{name}.down")), self.w(&format!("{name}.down_scales")));
        let (wu, su) = (self.w(&format!("{name}.up")), self.w(&format!("{name}.up_scales")));
        let (pp, rp, ap, barp) = (self.hc_p.device_ptr(), self.hc_rrms.device_ptr(), self.hc_act.device_ptr(), self.hc_bar.device_ptr());
        let cfg = Self::cfg((dense::GRID, 1, 1), dense::HC_PRE_THREADS, dense::HC_PRE_SMEM_BYTES);
        for (r0, n) in pieces(m) {
            let (xp, ldx, mm) = (self.x.device_ptr() + (r0 * XW * 2) as u64, XW as i32, n as i32);
            let (bp, ldb, eps) = (self.block_in.device_ptr() + (r0 * H * 2) as u64, H as i32, EPS);
            let inj = inj + (r0 * dgx_shapes::HC * 2) as u64;
            unsafe {
                s.launch(&self.k.hc_pre[dense::variant(n)], &cfg, &mut args![xp, ldx, mm, np, wd, sd, strips, wu, su, bp, ldb, inj, eps, pp, rp, ap, barp])?
            };
        }
        Ok(())
    }

    /// gemv_in over `m` rows of `x` (row stride H) into `out` (row stride `ldo`), in 32-row pieces above 32.
    unsafe fn gemv_in(&self, s: &Stream, m: usize, w: &str, n: usize, x: CUdeviceptr, out: CUdeviceptr, ldo: usize) -> Result<()> {
        let (wp, sp, strips) = (self.w(w), self.w(&format!("{w}_scales")), dense::strips(n) as i32);
        let (q4, rs) = (dgx_shapes::IS_QWEN4, self.rs(w));
        let cfg = Self::cfg((dense::GRID, 1, 1), dense::IN_THREADS, 0);
        for (r0, rows) in pieces(m) {
            let (x, out) = (x + (r0 * H * 2) as u64, out + (r0 * ldo * 2) as u64);
            let (ldx, mm, ldo) = (H as i32, rows as i32, ldo as i32);
            unsafe { dgx_gpu::launch_plus!(s, &self.k.gemv_in[dense::variant(rows)], &cfg, q4, rs; wp, sp, strips, x, ldx, mm, out, ldo)? };
        }
        Ok(())
    }

    /// Enqueues one draft step for `m` sequences, sampling included: the
    /// model ([`enqueue_model`](Self::enqueue_model)), then sample_prep and
    /// mtp_draft_pick. `step` is the device word holding the draft index j.
    /// Outputs go to the verify round's SampleDraft arrays (`tokens_out`,
    /// `q_ids`, `q_p`, row `target_seqs[s].row_start + j`), `next_tok` (may be
    /// this head's own [`tokens`](Self::tokens)), `cum_q` and `ring`.
    ///
    /// # Safety
    /// Every pointer must be valid for `m` sequences until the work completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_step(
        &self,
        s: &Stream,
        m: usize,
        target_seqs: CUdeviceptr,
        step: CUdeviceptr,
        tokens_out: CUdeviceptr,
        q_ids: CUdeviceptr,
        q_p: CUdeviceptr,
        next_tok: CUdeviceptr,
        cum_q: CUdeviceptr,
        ring: CUdeviceptr,
        ring_stride: i32,
    ) -> Result<()> {
        let mm = m as u32;
        unsafe {
            self.enqueue_model(s, m, self.top_logit.device_ptr(), self.top_id.device_ptr())?;
            let (ds, rs, tl, ti, nc, null, vocab, rows) = (self.draft_seqs.device_ptr(), self.row_seq.device_ptr(), self.top_logit.device_ptr(), self.top_id.device_ptr(), MAX_CAND as i32, 0u64, 248_320i32, self.rows.device_ptr());
            s.launch(&self.k.sample_prep, &Self::cfg((mm, 1, 1), 512, 0), &mut args![ds, rs, tl, ti, nc, null, vocab, null, rows])?;
            s.launch(&self.k.pick, &Self::cfg((mm, 1, 1), 64, 0), &mut args![target_seqs, rows, step, tokens_out, q_ids, q_p, next_tok, cum_q, ring, ring_stride, 0u64])?;
        }
        Ok(())
    }

    /// Enqueues the MTP model for `m` sequences: inputs [`tokens`](Self::tokens),
    /// [`x`](Self::x) (updated in place to the step's multi-stream output) and
    /// [`qsa_seqs`](Self::qsa_seqs); the draft head's top 64 per sequence go to
    /// `top_logit` / `top_id` ([m][64]).
    ///
    /// # Safety
    /// The pointers must hold m x 64 values and stay valid until the work completes.
    pub unsafe fn enqueue_model(&self, s: &Stream, m: usize, top_logit: CUdeviceptr, top_id: CUdeviceptr) -> Result<()> {
        unsafe { self.enqueue_rows(s, m, m, top_logit, top_id) }
    }

    /// [`enqueue_model`](Self::enqueue_model) over `m` rows that belong to
    /// `n_seq` sequences ([`qsa_seqs`](Self::qsa_seqs) gives each sequence's
    /// rows, at most [`seq_rows`](Self::seq_rows), or none for a lane that is off): the catch-up step over
    /// a round's accepted rows, which writes their MTP KV in one pass over the
    /// weights.
    ///
    /// # Safety
    /// As for `enqueue_model`.
    pub unsafe fn enqueue_rows(&self, s: &Stream, m: usize, n_seq: usize, top_logit: CUdeviceptr, top_id: CUdeviceptr) -> Result<()> {
        assert!(m >= 1 && m <= self.max_seqs && n_seq >= 1 && n_seq <= self.max_seqs);
        let (mm, nsq) = (m as u32, n_seq as u32);
        unsafe {
            // Pre-fc, fc, combine.
            let a = (self.tokens.device_ptr(), self.w("embed"), self.w("mtp.pre_fc_norm_embedding"), self.x.device_ptr(), self.w("mtp.pre_fc_norm_hidden"));
            let (eps, oe, oh) = (EPS, self.e_norm.device_ptr(), self.h_norm.device_ptr());
            s.launch(&self.k.pre_fc, &Self::cfg((mm, 1, 1), 256, 0), &mut args![a.0, a.1, a.2, a.3, a.4, eps, oe, oh])?;
            self.gemv_in(s, m, "mtp.fc_embedding", H, oe, self.fe.device_ptr(), H)?;
            // fc_hidden runs on HC (4) rows per token; gemv_in takes 32 rows at a time.
            self.gemv_in(s, dgx_shapes::HC * m, "mtp.fc_hidden", H, oh, self.fh.device_ptr(), H)?;
            let (fe, fh, xp) = (self.fe.device_ptr(), self.fh.device_ptr(), self.x.device_ptr());
            s.launch(&self.k.combine_mtp, &Self::cfg((mm, (H / 256) as u32, 1), 256, 0), &mut args![fe, fh, xp])?;

            // Attention block.
            self.hc(s, m, "mtp.L0.hc_attn", dense::HC_DOWN_STRIPS as i32, self.inj_attn.device_ptr())?;
            self.gemv_in(s, m, "mtp.L0.qsa.in", QSA_PROJ, self.block_in.device_ptr(), self.proj.device_ptr(), QSA_PROJ)?;
            let p = "mtp.L0.qsa";
            let (proj, stride, seqs, ns, tbl, tw) =
                (self.proj.device_ptr(), QSA_PROJ as i32, self.qsa_seqs.device_ptr(), n_seq as i32, self.kv_ptrs().3, self.kv_ptrs().4 as i32);
            let cs = self.cos_sin.device_ptr();
            let (qn, kn, iqn, ikn) = (self.w(&format!("{p}.q_norm")), self.w(&format!("{p}.k_norm")), self.w(&format!("{p}.iq_norm")), self.w(&format!("{p}.ik_norm")));
            let (ks, vs) = (1f32, 1f32);
            let (kv, ck, ring_k, _, _) = self.kv_ptrs();
            let (qo, iqo) = (self.q.device_ptr(), self.iq.device_ptr());
            let (scp, sst) = (self.scores.device_ptr(), self.score_stride as i32);
            let (selp, nsp, tkp) = (self.sel.device_ptr(), self.n_sel.device_ptr(), self.topk_scratch.device_ptr());
            let (partp, core) = (self.part.device_ptr(), self.core.device_ptr());
            let cfg = Self::cfg((nsq + mm, 1, 1), 256, 0);
            match self.rope_entries {
                None => s.launch(&self.k.qsa_prep, &cfg, &mut args![proj, stride, seqs, ns, tbl, tw, cs, qn, kn, iqn, ikn, ks, vs, qo, iqo, kv, ck, ring_k])?,
                Some(e) => s.launch(&self.k.qsa_prep, &cfg, &mut args![proj, stride, seqs, ns, tbl, tw, cs, qn, kn, iqn, ikn, ks, vs, qo, iqo, kv, ck, ring_k, e])?,
            }
            s.launch(&self.k.qsa_score, &Self::cfg((48, 1, 1), 256, dgx_kernels::QSA_SELECT_SCORE_IX16_SMEM), &mut args![iqo, seqs, ns, tbl, tw, ck, scp, sst])?;
            s.launch(&self.k.qsa_topk, &Self::cfg((8, mm, 1), 256, 0), &mut args![scp, sst, seqs, ns, selp, nsp, tkp])?;
            if self.seq_rows > dgx_kernels::QSA_ATTEND_ROWS && m > dgx_kernels::QSA_ATTEND_ROWS {
                // A sequence may have more rows than one attention piece serves (copy drafts);
                // `part` holds piece_cap pieces (reserve_pieces).
                let np = dgx_kernels::qsa_pieces(self.seq_rows);
                assert!(np * n_seq <= self.piece_cap, "{n_seq} sequences in pieces need {} part slots; the head has {} (reserve_pieces)", np * n_seq, self.piece_cap);
                let (pieces, npi, z) = (self.qsa_pieces.device_ptr(), np as i32, np as u32 * nsq);
                let attend = if np == 4 { &self.k.qsa_attend_p4 } else { &self.k.qsa_attend_p2 };
                s.launch(&self.k.qsa_pieces, &Self::cfg((1, 1, 1), 32, 0), &mut args![seqs, ns, npi, pieces])?;
                s.launch(attend, &Self::cfg((24, NKV_GRID, z), 256, self.k.attend_smem), &mut args![qo, proj, stride, pieces, tbl, tw, kv, selp, nsp, ks, vs, partp, core])?;
                s.launch(&self.k.qsa_merge, &Self::cfg((QSA_MERGE_GRID_X, NKV_GRID, z), 256, 0), &mut args![partp, proj, stride, pieces, vs, core])?;
            } else {
                s.launch(&self.k.qsa_attend, &Self::cfg((24, NKV_GRID, nsq), 256, self.k.attend_smem), &mut args![qo, proj, stride, seqs, tbl, tw, kv, selp, nsp, ks, vs, partp, core])?;
                s.launch(&self.k.qsa_merge, &Self::cfg((QSA_MERGE_GRID_X, NKV_GRID, nsq), 256, 0), &mut args![partp, proj, stride, seqs, vs, core])?;
            }
            let (wp, sp) = (self.w("mtp.L0.qsa.out"), self.w("mtp.L0.qsa.out_scales"));
            let (q4, rs) = (dgx_shapes::IS_QWEN4, self.rs("mtp.L0.qsa.out"));
            let (ldc, ldbig, ldi, pp, ctr) = (CORE as i32, XW as i32, dgx_shapes::HC as i32, self.po_part.device_ptr(), self.po_ctr.device_ptr());
            for (r0, n) in pieces(m) {
                let (core, big, ip, ni) = (core + (r0 * CORE * 2) as u64, xp + (r0 * XW * 2) as u64, self.inj_attn.device_ptr() + (r0 * dgx_shapes::HC * 2) as u64, n as i32);
                let cfg = Self::cfg((dense::proj_out_grid(names::GEMV_PROJ_OUT[dense::variant(n)]), 1, 1), dense::PROJ_OUT_THREADS, 0);
                dgx_gpu::launch_plus!(s, &self.k.proj_out[dense::variant(n)], &cfg, q4, rs; wp, sp, core, ldc, ni, big, ldbig, ip, ldi, pp, ctr)?;
            }

            // MoE block (FP8 routed experts, or NVFP4 with experts_scale2).
            self.hc(s, m, "mtp.L0.hc_mlp", dense::HC_DOWN_STRIPS as i32, self.inj_mlp.device_ptr())?;
            let x_in = self.block_in.device_ptr();
            self.moe.route_raw(s, &self.k.moe, self.w("mtp.L0.moe.router"), x_in, m, true)?;
            // NVFP4 experts (W4A16 kernel) or T8; row scales for a per-channel FP8 shared expert or T8 experts (Qwen4).
            let (t8, s2) = (self.experts_scale2.is_none(), self.experts_scale2.unwrap_or(0));
            let (rs_sh, rs_exp) = (self.rs("mtp.L0.moe.shared"), if t8 { self.experts_rs } else { 0 });
            self.moe.experts_raw_rs(s, t8, &self.k.moe, self.experts, s2, self.w("mtp.L0.moe.shared"), x_in, m, true, rs_sh, rs_exp)?;
            let (yp, ip2) = (self.moe.out.device_ptr(), self.inj_mlp.device_ptr());
            s.launch(&self.k.fwd_combine, &Self::cfg((mm, (H / 256) as u32, 1), 256, 0), &mut args![xp, ldbig, yp, ip2, ldi])?;

            // Final mixer, draft head, sampling.
            self.hc(s, m, "mtp.hc_final", dense::HC_DOWN_STRIPS_FINAL as i32, self.inj_final.device_ptr())?;
            for (r0, n) in pieces(m) {
                let (x, ni) = (self.block_in.device_ptr() + (r0 * H * 2) as u64, n as i32);
                let lg = self.logits.device_ptr() + (r0 * DRAFT_ROWS * 4) as u64;
                let (ck, ci) = (self.cand_key.device_ptr() + (r0 * 48 * 64 * 4) as u64, self.cand_idx.device_ptr() + (r0 * 48 * 64 * 4) as u64);
                let (tl, ti) = (top_logit + (r0 * MAX_CAND * 4) as u64, top_id + (r0 * MAX_CAND * 4) as u64);
                let h = (self.head, self.gscale, x, ni, lg, ck, ci, self.head_ctr.device_ptr(), tl, ti);
                s.launch(&self.k.head[usize::from(n > 16)], &Self::cfg((48, 1, 1), 256, 0), &mut args![h.0, h.1, h.2, h.3, h.4, h.5, h.6, h.7, h.8, h.9])?;
            }
        }
        Ok(())
    }
}
