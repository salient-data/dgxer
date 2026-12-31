//! Layer-major prefill of one sequence: every layer runs over all
//! the pass's rows before the next layer starts, so each layer's weights are
//! streamed once per pass, not once per 8-row step. A packed pass
//! ([`Engine::prefill_begin_packed`]) holds several sequences on their own lanes:
//! the row-wise phases run once over all rows, GDN, QSA, the PLE conv and commit
//! and the snapshots per sequence.
//!
//! ```text
//! embed (all rows)
//! per layer:
//!   (layer 1) PLE: one reader round for all rows (submitted at the start of
//!             the pass), gather, ple_pf_kv (tensor cores), gate, conv, commit
//!   hc_pre attn                       pf_hc_norm_quant, pf_hc_down, pf_quant, pf_hc_up
//!   in-projection                     pf_quant, pf_gemm_bf16
//!   GDN: gdn_chunk_fwd                all rows (chunked WY form)
//!   QSA: qsa_prep, qsa_pf_score/topk/attend   all rows
//!   out-projection                    pf_quant, pf_gemm_bf16 -> y (BF16 [M][2560])
//!   hc_pre mlp                        pf_hc_combine_norm_quant (X += y 2 sigmoid(inj / 4)), ...
//!   shared expert                     pf_quant, pf_gemm_swiglu, pf_quant, pf_gemm_bf16 -> shared_y (BF16)
//!   MoE                               moe_pf_router/topk, plan, moe_pf_gu, moe_pf_dn, moe_pf_finalize
//!                                     -> y_moe = bf16(sum_k w_k y_k + sw shared_y), BF16 [M][2560]
//!   (y_moe's combine X += y_moe 2 sigmoid(inj_mlp / 4) runs in the next layer's
//!    hc_attn, before layer 1's PLE, or on the last row before the final mixer;
//!    by default pf_moe_finalize_hc does the finalize, that combine and the
//!    next mixer's norm in one pass, so y_moe never reaches DRAM; DGX_HC_FUSE=0 splits them)
//! final mixer + lm_head               the last row only, decode kernels
//! ```
//! A row that prefill writes is not equal to the row that decode writes for the same token. Two roundings
//! separate them:
//!
//! - The dense GEMMs quantise activations to FP8 per row per 128 inputs (one E4M3 scale per group, amax / 448)
//!   and read the decode path's packed FP8 weights through TMA. The decode kernels read BF16 activations on the
//!   same weights. With a bf16 dense pack, prefill reads BF16 activations too.
//! - The routed experts run W4A16 by default on Qwen4 builds (BF16 activations, as decode; the `moe_w4a16`
//!   setting, `DGX_MOE_W4A16`, read by `dgx_moe::prefill::w4a16_setting`) and W4A4 by default on Qwen3.8 or when
//!   that setting is off (activations quantised to NVFP4 with the checkpoint's input_scale as the global scale).
//!
//! So a lane restored from a finished turn, whose reply rows decode wrote, continues from a state that differs
//! from a cold prefill of the same tokens. The layout and the positions of the sequence state (GDN slots, conv
//! windows, KV and indexer caches, PLE history and reader context) are those the decode path leaves, so
//! [`Engine::step`] continues from the new position.
use std::collections::HashMap;

use dgx_gpu::{DeviceBuffer, Function, LaunchConfig, args, memtrace, sys::CUdeviceptr};
use dgx_kernels::{dense, names, prefill as pfk};
use dgx_model::config::LayerType;
use dgx_moe::{MoeLayerRef, prefill as moepf};

use crate::{CORE, EPS, Engine, Error, GDN_CONV, GDN_PROJ, GDN_STATE, HID, HIST, PAGE, QSA_PROJ, RING, Result, SNAP_EVERY, StepOut, XW, zeros};

// The MTP layer's KV pass over a finished prefill pass.
mod mtp;

/// Rows the QSA indexer scores at a time: the score buffer is [rows][max_ctx / 4]
/// f32 (256 KB a row at 262,144 tokens), so a long pass scores in blocks.
const SCORE_ROWS: usize = 4096;

/// The prefill top-512 selector. `DGX_PF_TOPK` unset or empty: the default of the loaded kernels
/// ([`dgx_kernels::KernelModule::pf_topk_sb`]); `rc`: `qsa_pf_topk`; `sb`: the one-pass `qsa_pf_topk_sb`, which
/// writes the same masks; `check` (diagnostic): `qsa_pf_topk`'s masks are used, and on every score block the other
/// also runs into a scratch buffer and every row is compared on the host (it synchronizes the
/// stream per block, so never time a run with it; totals: [`pf_topk_check_totals`]).
/// Any other value is an error, so a typo cannot silently select either.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PfTopk {
    Rc,
    Sb,
    Check,
}

static CHECK_ROWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CHECK_BAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `DGX_PF_TOPK=check`: (sparse rows compared, rows whose alternative mask differed).
pub fn pf_topk_check_totals() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (CHECK_ROWS.load(Relaxed), CHECK_BAD.load(Relaxed))
}

/// The selector that a value of `DGX_PF_TOPK` names; None (unset or empty): the default of the loaded kernels.
pub fn pf_topk_from(v: Option<&str>) -> std::result::Result<Option<PfTopk>, String> {
    match v {
        None | Some("") => Ok(None),
        Some("rc") => Ok(Some(PfTopk::Rc)),
        Some("sb") => Ok(Some(PfTopk::Sb)),
        Some("check") => Ok(Some(PfTopk::Check)),
        Some(v) => Err(format!("DGX_PF_TOPK={v:?}: expected unset, \"rc\", \"sb\" or \"check\"")),
    }
}

/// `DGX_PF_TOPK`, read once.
pub fn pf_topk_setting() -> Result<Option<PfTopk>> {
    static SETTING: std::sync::OnceLock<std::result::Result<Option<PfTopk>, String>> = std::sync::OnceLock::new();
    let s = SETTING.get_or_init(|| match std::env::var("DGX_PF_TOPK") {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(format!("DGX_PF_TOPK: {e}")),
        Ok(v) => pf_topk_from(Some(&v)),
    });
    s.clone().map_err(Error::Other)
}

/// The selector for an engine on `kernels`, and what the log says of it.
fn pf_topk_choice(setting: Option<PfTopk>, kernels: &dgx_kernels::KernelModule) -> (PfTopk, &'static str) {
    match setting {
        None if kernels.pf_topk_sb => (PfTopk::Sb, "qsa_pf_topk_sb (sb)"),
        None | Some(PfTopk::Rc) => (PfTopk::Rc, "qsa_pf_topk (rc)"),
        Some(PfTopk::Sb) => (PfTopk::Sb, "qsa_pf_topk_sb (DGX_PF_TOPK=sb)"),
        Some(PfTopk::Check) => (PfTopk::Check, "qsa_pf_topk (rc), qsa_pf_topk_sb compared on every row (DGX_PF_TOPK=check, diagnostic)"),
    }
}

#[cfg(test)]
mod pf_topk_tests {
    use super::*;

    #[test]
    fn the_kernels_decide_unless_the_setting_does() {
        for m in dgx_kernels::MODULES {
            let unset = if m.pf_topk_sb { PfTopk::Sb } else { PfTopk::Rc };
            for (v, want) in [(None, unset), (Some(""), unset), (Some("rc"), PfTopk::Rc), (Some("sb"), PfTopk::Sb), (Some("check"), PfTopk::Check)] {
                assert_eq!(pf_topk_choice(pf_topk_from(v).unwrap(), m).0, want, "{v:?}, {}", m.describe());
            }
        }
        for v in ["SB", " sb", "1", "fast"] {
            assert!(pf_topk_from(Some(v)).is_err_and(|e| e.contains(&format!("{v:?}"))), "{v}");
        }
    }
}

/// Diagnostic dump of indexer score rows and their selection masks, for sizing and
/// testing selectors on real scores. `DGX_PF_SCORE_DUMP=<file>` appends, for every
/// `DGX_PF_SCORE_DUMP_EVERY`-th prompt position (default 1,024) that sees more than 512 blocks,
/// one record: b"PFSD", layer, position, vis, mask_words (u32 each), vis f32 scores, then the
/// row's mask_words u32 mask words as the selector wrote them. Off unless set; it synchronizes
/// the stream per score block, so never time a run with it.
pub(crate) struct ScoreDump {
    file: std::sync::Mutex<std::io::BufWriter<std::fs::File>>,
    every: usize,
}

pub(crate) fn score_dump() -> Option<&'static ScoreDump> {
    static DUMP: std::sync::OnceLock<Option<ScoreDump>> = std::sync::OnceLock::new();
    DUMP.get_or_init(|| {
        let path = std::env::var_os("DGX_PF_SCORE_DUMP")?;
        let every = std::env::var("DGX_PF_SCORE_DUMP_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(1024usize).max(1);
        let f = std::fs::OpenOptions::new().create(true).append(true).open(&path).expect("DGX_PF_SCORE_DUMP: open");
        eprintln!("dgxer: DGX_PF_SCORE_DUMP={} every {every} positions (diagnostic; synchronizes per score block)", std::path::Path::new(&path).display());
        Some(ScoreDump { file: std::sync::Mutex::new(std::io::BufWriter::new(f)), every })
    })
    .as_ref()
}

impl Engine {
    /// DGX_PF_TOPK=check: compares the alternative's masks (Prefill::mask_check) with the default kernel's for rows
    /// `[0, rows)` of the score block just selected (row r at `pos0 + r`, its default mask at pass row `mrow0 + r`).
    fn pf_topk_compare(&self, pf: &Prefill, pos0: usize, rows: usize, mrow0: usize, layer: usize) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        self.stream.synchronize()?;
        let mw = pf.mask_words;
        let mut rc = vec![0u32; rows * mw];
        pf.mask.copy_range_to_host(mrow0 * mw, &mut rc)?;
        let mut sb = vec![0u32; rows * mw];
        pf.mask_check.as_ref().unwrap().copy_range_to_host(0, &mut sb)?;
        let (mut n, mut bad, mut first) = (0u64, 0u64, None);
        for r in 0..rows {
            if (pos0 + r + 1) / 4 <= crate::QSA_TOPK {
                continue;
            }
            n += 1;
            if rc[r * mw..(r + 1) * mw] != sb[r * mw..(r + 1) * mw] {
                bad += 1;
                first.get_or_insert(pos0 + r);
            }
        }
        CHECK_ROWS.fetch_add(n, Relaxed);
        CHECK_BAD.fetch_add(bad, Relaxed);
        if bad > 0 {
            eprintln!("DGX_PF_TOPK=check: layer {layer} block at {pos0}: {bad} of {n} rows differ (first at position {})", first.unwrap());
        }
        Ok(())
    }
}

impl ScoreDump {
    /// Rows `[0, rows)` of the score block just selected: row r is at `pos0 + r`, its mask at pass row `mrow0 + r`.
    fn rows_io(&self, e: &Engine, pf: &Prefill, layer: usize, pos0: usize, rows: usize, mrow0: usize) -> std::result::Result<(), Box<dyn std::error::Error>> {
        use std::io::Write;
        e.stream.synchronize()?;
        let mut f = self.file.lock().unwrap();
        for r in 0..rows {
            let pos = pos0 + r;
            let vis = (pos + 1) / 4;
            if pos % self.every != 0 || vis <= crate::QSA_TOPK {
                continue;
            }
            let mut sc = vec![0f32; vis];
            pf.scores.copy_range_to_host(r * pf.score_stride, &mut sc)?;
            let mut mk = vec![0u32; pf.mask_words];
            pf.mask.copy_range_to_host((mrow0 + r) * pf.mask_words, &mut mk)?;
            f.write_all(b"PFSD")?;
            for v in [layer, pos, vis, pf.mask_words] {
                f.write_all(&(v as u32).to_le_bytes())?;
            }
            for v in &sc {
                f.write_all(&v.to_le_bytes())?;
            }
            for v in &mk {
                f.write_all(&v.to_le_bytes())?;
            }
        }
        f.flush()?;
        Ok(())
    }

    fn rows(&self, e: &Engine, pf: &Prefill, layer: usize, pos0: usize, rows: usize, mrow0: usize) -> Result<()> {
        self.rows_io(e, pf, layer, pos0, rows, mrow0).map_err(|x| Error::Other(format!("DGX_PF_SCORE_DUMP: {x}")))
    }
}

/// Column of the raw indexer keys in a QSA projection row (qsa.cu IK_OFF).
/// It is the last 128-wide block of the row: QSA_PROJ - 128 (13824 for Qwen3.8).
const QSA_IK_OFF: usize = QSA_PROJ - 128;

/// Shared expert intermediate size.
const SHARED_INTER: usize = dgx_shapes::SHARED_INTER;

/// Bytes [`Engine::prefill_reserve`] allocates on the device for passes of up to `cap` rows, without the routed
/// experts' buffers ([`moepf::buffer_bytes`]) and without the weights' transposed scales, which follow the pack.
/// `bf16`: the pack's dense format. `prefill_buffers` does not call this; a test in working.rs fails when its
/// allocations change.
pub(crate) fn pass_bytes(cap: usize, max_ctx: usize, ix_fp8: bool, bf16: bool) -> u64 {
    let vis_max = max_ctx / 4 + 1;
    let (score_stride, mask_words) = (vis_max.div_ceil(64) * 64, vis_max.div_ceil(32));
    let ix_elem = if ix_fp8 { 1 } else { 2 };
    // Elements a row, by their size. One byte: the FP8 activations, the index keys (four heads of 128) and the
    // n-gram rows.
    let ones = XW + dense::HC_RANK + 4 * 128 * ix_elem + crate::PLE_TOKEN_BYTES;
    let twos = XW + HID + 2 * dgx_shapes::HC + GDN_PROJ + CORE + dgx_shapes::NQ * dgx_shapes::HEAD_DIM // the layer's rows
        + SHARED_INTER + 2 * HID // the shared expert
        + dense::HC_RANK + HID // the dense scratch
        + XW + HID + XW + XW // the n-gram layer
        + if bf16 { XW } else { 0 };
    // Four bytes: the token id, the selection mask, the RMS values and the n-gram sequence words.
    let fours = 1 + mask_words + dgx_shapes::HC + 1;
    let rows = cap * (ones + 2 * twos + 4 * fours);
    let scores = 4 * cap.min(SCORE_ROWS) * score_stride;
    let scales = 4 * (pfk::sx_floats(cap, XW) + pfk::sx_floats(cap, dense::HC_RANK));
    (rows + scores + scales) as u64
}

pub(crate) struct Prefill {
    cap: usize,
    /// Rows of the last finished pass (pf.x holds their final X), and its
    /// sequences (snap_slot holds their snapshot slots).
    rows: usize,
    seqs: Vec<Seq>,
    tokens: DeviceBuffer<i32>,
    x: DeviceBuffer<u16>,
    block_in: DeviceBuffer<u16>,
    inj_attn: DeviceBuffer<u16>,
    inj_mlp: DeviceBuffer<u16>,
    proj: DeviceBuffer<u16>,
    core: DeviceBuffer<u16>,
    q: DeviceBuffer<u16>,
    iq: DeviceBuffer<u8>,
    scores: DeviceBuffer<f32>,
    score_stride: usize,
    mask: DeviceBuffer<u32>,
    /// DGX_PF_TOPK=check: the alternative's masks for one score block, [SCORE_ROWS][mask_words].
    mask_check: Option<DeviceBuffer<u32>>,
    mask_words: usize,
    /// Routed-expert buffers (up to moepf::MAX_PREFILL_ROWS rows per call).
    moe: moepf::Prefill,
    /// Shared expert: h [cap][640] and shared_y [cap][2560], BF16.
    sh_h: DeviceBuffer<u16>,
    shared_y: DeviceBuffer<u16>,
    /// The MoE output [cap][2560] BF16, pending until the next layer's hc_attn combines it
    /// (unfused path only).
    y_moe: DeviceBuffer<u16>,
    /// The MoE finalize runs fused with the next hc_pre's combine, norm and FP8
    /// quantisation (pf_moe_finalize_hc), so y_moe never reaches DRAM; DGX_HC_FUSE=0
    /// keeps the separate moe_pf_finalize + pf_hc_combine_norm_quant (bit-identical).
    hc_fuse: bool,
    k: PfKernels,
    // Dense-path scratch: FP8 activations and scales (K up to 10240), the hc rank-320
    // activations, row RMS, the attention block output y.
    fq: DeviceBuffer<u8>,
    sx: DeviceBuffer<f32>,
    qa: DeviceBuffer<u8>,
    sxa: DeviceBuffer<f32>,
    act: DeviceBuffer<u16>,
    rrms: DeviceBuffer<f32>,
    /// The bf16 dense mode's hc norm outputs, BF16 [cap][10240] (the FP8 path's `fq` and `sx`); None otherwise.
    xn16: Option<DeviceBuffer<u16>>,
    y: DeviceBuffer<u16>,
    /// Per dense weight: transposed scales and the TMA map (weights are fixed).
    dense: HashMap<String, DenseW>,
    _swt: DeviceBuffer<f32>,
    // PLE for all rows.
    e8: DeviceBuffer<u8>,
    key: DeviceBuffer<u16>,
    value: DeviceBuffer<u16>,
    gated: DeviceBuffer<u16>,
    normed: DeviceBuffer<u16>,
    /// ple_conv / ple_commit inputs: row_seq [rows] (the row's sequence), then per
    /// sequence seq_row_start, hist slot (its lane), commit rows.
    /// Device memory, uploaded in stream order: a queued earlier pass may still read it.
    ple_seq: DeviceBuffer<u32>,
    /// The open pass's snapshot slot per boundary (-1 skips one), its sequences' lists
    /// one after another.
    snap_slot: DeviceBuffer<i32>,
    /// The open pass's QSA sequence descriptors (int4 per sequence, row_start 0: the
    /// launches take the sequence's rows by pointer offset), its own so that decode
    /// steps between its layers do not race them.
    qsa_seqs: DeviceBuffer<i32>,
}

/// One sequence of a pass: its lane, first row in the pass, rows, start
/// position, and its snapshot boundaries (slot-list entries snap0 .. snap0 + snaps).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Seq {
    lane: usize,
    row0: usize,
    n: usize,
    pos0: usize,
    snaps: usize,
    snap0: usize,
}

impl Seq {
    /// The sequence's snapshot slot list.
    fn slots(&self, pf: &Prefill) -> CUdeviceptr {
        pf.snap_slot.device_ptr() + (self.snap0 * 4) as u64
    }
}

struct DenseW {
    /// Transposed scales; 0 for a BF16 entry (`bf16`), which has none.
    swt: CUdeviceptr,
    strips: usize,
    k: usize,
    map: dgx_gpu::sys::CUtensorMap,
    /// A BF16 strip entry (a bf16 dense pack's target weights, not the MTP head's): `map` is
    /// `weight_map_bf16`'s, and its GEMMs run the w16 kernels ([`PfW16`]) on BF16 activations.
    bf16: bool,
}

/// The bf16 dense mode's prefill kernels: BF16 activations through `act_map_bf16`, BF16-packed weights, no
/// activation quantisation and no scales. Each takes the arguments of its FP8 counterpart in [`PfKernels`] less the
/// FP8 activations' and weights' scales.
struct PfW16 {
    gemm: Named,
    swiglu: Named,
    hc_norm: Named,
    hc_combine: Named,
    moe_finalize_hc: Named,
    hc_down: Named,
    hc_up: Named,
}

/// A kernel handle and the name it was loaded from, which the dispatch log prints.
struct Named {
    f: Function,
    name: &'static std::ffi::CStr,
}

struct PfKernels {
    ple_kv: Function,
    /// `ple_pf_kv_nvfp4`: compiled only into the Qwen3.8 kernels, so None in a Qwen4 build.
    ple_kv_nv: Option<Function>,
    /// `ple_pf_kv_f8`: FP8 E4M3 PLE rows in a Qwen4 build; compiled only into the Qwen4 kernels, so None at Qwen3.8.
    ple_kv_f8: Option<Function>,
    quant: Function,
    gemm: Function,
    swiglu: Function,
    hc_norm: Function,
    hc_combine: Function,
    moe_finalize_hc: Function,
    hc_down: Function,
    hc_up: Function,
    gdn_chunk: Function,
    snap_rows: Function,
    pf_score: Function,
    pf_topk: Function,
    /// Dynamic shared bytes of `pf_topk`: 0 for `qsa_pf_topk`, the one-pass selector's otherwise.
    pf_topk_smem: u32,
    /// DGX_PF_TOPK=check: the alternative, run into `Prefill::mask_check` beside the default kernel.
    pf_topk_sb_check: Option<Function>,
    pf_attend: Function,
    attend_rows: usize,
    attend_smem: u32,
    moe: moepf::PrefillKernels,
    /// Set on a bf16 dense pack: its target entries' GEMMs and the hc norms run these.
    w16: Option<PfW16>,
}

/// An open layer-major pass: its rows, sequences, next layer and timing.
pub(crate) struct Pass {
    n: usize,
    seqs: Vec<Seq>,
    /// Opened by [`prefill_begin_packed`](Engine::prefill_begin_packed): leaves
    /// [`Engine::pos`] alone.
    packed: bool,
    next: usize,
    /// Layer `next` is a QSA layer cut by [`prefill_layer_rows`](Engine::prefill_layer_rows): everything before
    /// its selection and the selection's first rows (this many) are enqueued. None between layers.
    sub: Option<usize>,
    prof: Option<Prof>,
    /// DGX_MEM_TRACE: MemAvailable samples at the pass's begin, after each layer is enqueued, and at its end.
    mem: Option<memtrace::AvailMin>,
}

/// Rows per indexer selection group of a prefill pass. A QSA layer scores and selects its rows this many at a
/// time (the kernels are per row), and [`Engine::prefill_layer_rows`] cuts a layer only between groups, so a cut
/// layer launches the same kernels over the same rows as an uncut one.
pub const PREFILL_SELECT_ROWS: usize = SCORE_ROWS;

/// Where the open prefill pass stands ([`Engine::prefill_cursor`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillCursor {
    /// Rows in the pass.
    pub rows: usize,
    /// Position of the first sequence's first row.
    pub pos0: usize,
    /// The next layer to run.
    pub next_layer: usize,
    /// Selection rows of `next_layer` already enqueued (zero unless that layer is cut).
    pub next_row: usize,
    /// One sequence: only such a pass's QSA layers can be cut.
    pub solo: bool,
}

/// Per-phase timing of a pass (DGX_PREFILL_PROFILE=1): events between phases,
/// summed by phase name after the pass.
pub(crate) struct Prof {
    marks: Vec<(&'static str, dgx_gpu::Event)>,
}

impl Prof {
    fn mark(prof: &mut Option<Prof>, eng: &Engine, phase: &'static str) -> Result<()> {
        if let Some(p) = prof {
            let e = dgx_gpu::Event::new(&eng.ctx)?;
            e.record(&eng.stream)?;
            p.marks.push((phase, e));
        }
        Ok(())
    }

    /// Milliseconds per phase (the time from a mark to the next is the mark's phase).
    fn totals(&self) -> Result<Vec<(String, f64)>> {
        let mut out: Vec<(String, f64)> = Vec::new();
        for w in self.marks.windows(2) {
            let ms = w[1].1.elapsed_ms_since(&w[0].1)? as f64;
            match out.iter_mut().find(|(n, _)| n == w[0].0) {
                Some(e) => e.1 += ms,
                None => out.push((w[0].0.to_string(), ms)),
            }
        }
        Ok(out)
    }
}

/// Prefill launches go without programmatic dependent launch: an early-launched
/// prefill kernel holds SM slots and shared memory while it waits, which
/// starves the previous kernel's tail (8K prefill: 1.68 s without, 1.77 s with).
fn pf_cfg_of(grid: (u32, u32, u32), block: u32, smem: u32) -> LaunchConfig {
    LaunchConfig { grid, block: (block, 1, 1), shared_mem_bytes: smem, pdl: false }
}

fn ptr16(b: &DeviceBuffer<u16>, elems: usize) -> CUdeviceptr {
    b.device_ptr() + (elems * 2) as u64
}

impl Engine {
    /// Allocates the prefill buffers for passes of up to `cap` rows.
    fn prefill_buffers(&mut self, cap: usize) -> Result<()> {
        if self.pf.as_ref().is_some_and(|p| p.cap >= cap) {
            return Ok(());
        }
        let ctx = &self.ctx;
        // A packed pass holds at most one sequence per lane.
        let lanes = self.st.lanes.max(1);
        let ix_elem = if self.opts.ix_fp8 { 1 } else { 2 };
        let vis_max = self.opts.max_ctx / 4 + 1;
        let score_stride = vis_max.div_ceil(64) * 64;
        let mask_words = vis_max.div_ceil(32);
        let f = |n: &std::ffi::CStr| self.module.function(n);
        let gdn_chunk = f(names::GDN_CHUNK_FWD)?;
        gdn_chunk.set_max_dynamic_shared_mem(dgx_kernels::GDN_CHUNK_SMEM)?;
        let pf_score = f(if self.opts.ix_fp8 { names::QSA_PF_SCORE_IX8 } else { names::QSA_PF_SCORE_IX16 })?;
        pf_score.set_max_dynamic_shared_mem(dgx_kernels::QSA_PF_SCORE_SMEM)?;
        // The rows per attend CTA are qsa_prefill.cu AttCfg::ROWS (shapes.def T_QSA_PF_ROWS_*; 8 and 4 for both models;
        // CWARPS = ROWS x GROUP / 16 is 6 and 3 for Qwen3.8, 4 and 2 for Qwen4).
        let (attend, attend_rows, attend_smem) = if self.opts.kv_fp8 {
            (names::QSA_PF_ATTEND_KV8, dgx_shapes::T_QSA_PF_ROWS_KV8, dgx_kernels::QSA_PF_ATTEND_KV8_SMEM)
        } else {
            (names::QSA_PF_ATTEND_KV16, dgx_shapes::T_QSA_PF_ROWS_KV16, dgx_kernels::QSA_PF_ATTEND_KV16_SMEM)
        };
        let pf_attend = f(attend)?;
        pf_attend.set_max_dynamic_shared_mem(attend_smem)?;
        let (topk, topk_name) = pf_topk_choice(pf_topk_setting()?, self.kernels);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| eprintln!("dgxer: prefill top-512 selector {topk_name}"));
        let topk_sb = || -> Result<Function> {
            let k = f(names::QSA_PF_TOPK_SB)?;
            k.set_max_dynamic_shared_mem(self.kernels.pf_topk_sb_smem)?;
            Ok(k)
        };
        let (pf_topk, pf_topk_smem, pf_topk_sb_check) = match topk {
            PfTopk::Rc => (f(names::QSA_PF_TOPK)?, 0, None),
            PfTopk::Check => (f(names::QSA_PF_TOPK)?, 0, Some(topk_sb()?)),
            PfTopk::Sb => (topk_sb()?, self.kernels.pf_topk_sb_smem, None),
        };
        // A bf16 dense pack: its target strip entries are BF16 (the MTP head's stay FP8, dgx_loader::plan).
        let bf16 = self.dk == crate::DenseKernels::Bf16;
        let is16 = |name: &str| bf16 && !name.starts_with("mtp.");
        let gemm_fn = |n: &std::ffi::CStr| -> Result<Function> {
            let g = f(n)?;
            g.set_max_dynamic_shared_mem(pfk::GEMM_SMEM_BYTES)?;
            Ok(g)
        };
        let ple_kv = f(names::PLE_PF_KV)?;
        ple_kv.set_max_dynamic_shared_mem(dgx_kernels::PLE_PF_KV_SMEM)?;
        let ple_kv_nv = if dgx_shapes::PLE_BF16 {
            None
        } else {
            let k = f(names::PLE_PF_KV_NVFP4)?;
            k.set_max_dynamic_shared_mem(dgx_kernels::PLE_PF_KV_SMEM)?;
            Some(k)
        };
        let ple_kv_f8 = if dgx_shapes::IS_QWEN4 {
            let k = f(names::PLE_PF_KV_F8)?;
            k.set_max_dynamic_shared_mem(dgx_kernels::PLE_PF_KV_SMEM)?;
            Some(k)
        } else {
            None
        };
        let k = PfKernels {
            ple_kv,
            ple_kv_nv,
            ple_kv_f8,
            quant: f(names::PF_QUANT)?,
            gemm: gemm_fn(names::PF_GEMM_BF16)?,
            swiglu: gemm_fn(names::PF_GEMM_SWIGLU)?,
            hc_norm: f(names::PF_HC_NORM_QUANT)?,
            hc_combine: f(names::PF_HC_COMBINE_NORM_QUANT)?,
            moe_finalize_hc: f(names::PF_MOE_FINALIZE_HC)?,
            hc_down: gemm_fn(names::PF_HC_DOWN)?,
            hc_up: {
                let g = f(names::PF_HC_UP)?;
                g.set_max_dynamic_shared_mem(pfk::UP_SMEM_BYTES)?;
                g
            },
            gdn_chunk,
            snap_rows: f(names::FWD_SNAP_ROWS)?,
            pf_score,
            pf_topk,
            pf_topk_smem,
            pf_topk_sb_check,
            pf_attend,
            attend_rows,
            attend_smem,
            moe: moepf::PrefillKernels::load(&self.module)?,
            w16: if bf16 {
                let gemm16 = |n: &'static std::ffi::CStr| -> Result<Named> { Ok(Named { f: gemm_fn(n)?, name: n }) };
                let plain16 = |n: &'static std::ffi::CStr| -> Result<Named> { Ok(Named { f: f(n)?, name: n }) };
                Some(PfW16 {
                    gemm: gemm16(names::PF_GEMM_BF16_W16)?,
                    swiglu: gemm16(names::PF_GEMM_SWIGLU_W16)?,
                    hc_norm: plain16(names::PF_HC_NORM_W16)?,
                    hc_combine: plain16(names::PF_HC_COMBINE_NORM_W16)?,
                    moe_finalize_hc: plain16(names::PF_MOE_FINALIZE_HC_W16)?,
                    hc_down: gemm16(names::PF_HC_DOWN_W16)?,
                    hc_up: {
                        let g = plain16(names::PF_HC_UP_W16)?;
                        g.f.set_max_dynamic_shared_mem(pfk::UP_SMEM_BYTES)?;
                        g
                    },
                })
            } else {
                None
            },
        };
        // Every dense weight the pass multiplies: (entry, strips, K, TMA box strips).
        let mut ws: Vec<(String, usize, usize, u32)> = Vec::new();
        for l in 0..self.layer_types.len() {
            for mix in ["hc_attn", "hc_mlp"] {
                ws.push((format!("L{l}.{mix}.down"), dense::HC_DOWN_STRIPS, XW, 32));
                ws.push((format!("L{l}.{mix}.up"), dgx_shapes::HC * pfk::HC_STRIPS_PER_STREAM, dense::HC_RANK, 8));
            }
            let (blk, n_in) = match self.layer_types[l] {
                LayerType::LinearAttention => ("gdn", GDN_PROJ),
                LayerType::FullAttention => ("qsa", QSA_PROJ),
            };
            ws.push((format!("L{l}.{blk}.in"), dense::strips(n_in), HID, 32));
            ws.push((format!("L{l}.{blk}.out"), HID / 8, CORE, 32));
            ws.push((format!("L{l}.moe.shared_gu"), 2 * SHARED_INTER / 8, HID, 16));
            ws.push((format!("L{l}.moe.shared_down"), HID / 8, SHARED_INTER, 32));
        }
        // The MTP layer's prompt pass (prefill/mtp.rs): fc_embedding, fc_hidden, hc_attn, qsa.in.
        if self.weights.ptr("mtp.fc_hidden").is_some() {
            ws.extend(mtp::dense_weights());
        }
        let total: usize = ws.iter().filter(|w| !is16(&w.0)).map(|w| pfk::swt_floats(w.1, w.2)).sum();
        let swt_buf: DeviceBuffer<f32> = zeros(ctx, total.max(1))?;
        let scales_t = f(names::PF_SCALES_T)?;
        let mut dense_w = HashMap::new();
        let mut at = 0usize;
        for (name, strips, kk, boxs) in ws {
            if is16(&name) {
                // SAFETY: the packed weight lives as long as the engine.
                let map = unsafe { pfk::weight_map_bf16(self.w(&name), strips, kk, boxs) }
                    .map_err(|e| Error::Other(format!("weight map {name}: {e:?}")))?;
                dense_w.insert(name, DenseW { swt: 0, strips, k: kk, map, bf16: true });
                continue;
            }
            let swt = swt_buf.device_ptr() + (at * 4) as u64;
            at += pfk::swt_floats(strips, kk);
            let (sp, si, ksb, swp, ldsw) = (self.w(&format!("{name}_scales")), strips as i32, pfk::ksb(kk) as i32, swt, pfk::ldsw(strips) as i32);
            unsafe { self.stream.launch(&scales_t, &LaunchConfig::linear(48, 256), &mut args![sp, si, ksb, swp, ldsw])? };
            // SAFETY: the packed weight lives as long as the engine.
            let map = unsafe { pfk::weight_map(self.w(&name), strips, kk, boxs) }.map_err(|e| Error::Other(format!("weight map {name}: {e:?}")))?;
            dense_w.insert(name, DenseW { swt, strips, k: kk, map, bf16: false });
        }
        self.stream.synchronize()?;
        self.pf = None;  // free the old buffers first
        self.pf = Some(Prefill {
            cap,
            rows: 0,
            seqs: Vec::new(),
            tokens: zeros(ctx, cap)?,
            x: zeros(ctx, cap * XW)?,
            block_in: zeros(ctx, cap * HID)?,
            inj_attn: zeros(ctx, cap * dgx_shapes::HC)?,
            inj_mlp: zeros(ctx, cap * dgx_shapes::HC)?,
            proj: zeros(ctx, cap * GDN_PROJ)?,
            core: zeros(ctx, cap * CORE)?,
            q: zeros(ctx, cap * dgx_shapes::NQ * dgx_shapes::HEAD_DIM)?,
            iq: zeros(ctx, cap * 4 * 128 * ix_elem)?,
            scores: zeros(ctx, cap.min(SCORE_ROWS) * score_stride)?,
            score_stride,
            mask: zeros(ctx, cap * mask_words)?,
            mask_check: if pf_topk_setting()? == Some(PfTopk::Check) { Some(zeros(ctx, cap.min(SCORE_ROWS) * mask_words)?) } else { None },
            mask_words,
            moe: moepf::Prefill::new(ctx, cap.min(moepf::MAX_PREFILL_ROWS))?,
            sh_h: zeros(ctx, cap * SHARED_INTER)?,
            shared_y: zeros(ctx, cap * HID)?,
            y_moe: zeros(ctx, cap * HID)?,
            hc_fuse: std::env::var_os("DGX_HC_FUSE").is_none_or(|v| v != "0"),
            k,
            fq: zeros(ctx, cap * XW)?,
            sx: zeros(ctx, pfk::sx_floats(cap, XW))?,
            qa: zeros(ctx, cap * dense::HC_RANK)?,
            sxa: zeros(ctx, pfk::sx_floats(cap, dense::HC_RANK))?,
            act: zeros(ctx, cap * dense::HC_RANK)?,
            rrms: zeros(ctx, cap * dgx_shapes::HC)?,
            xn16: if bf16 { Some(zeros(ctx, cap * XW)?) } else { None },
            y: zeros(ctx, cap * HID)?,
            dense: dense_w,
            _swt: swt_buf,
            // e8: cap tokens of NGRAM_HEADS x PLE_ROW_BYTES (2560 B for Qwen3.8, 4096 B for Qwen4)
            e8: zeros(ctx, cap * crate::PLE_TOKEN_BYTES)?,
            key: zeros(ctx, cap * XW)?,
            value: zeros(ctx, cap * HID)?,
            gated: zeros(ctx, cap * XW)?,
            normed: zeros(ctx, cap * XW)?,
            ple_seq: zeros(ctx, cap + 3 * lanes + 1)?,
            // A sequence of n rows crosses at most n / SNAP_EVERY + 1 boundaries.
            snap_slot: zeros(ctx, cap / crate::SNAP_EVERY + lanes + 1)?,
            qsa_seqs: zeros(ctx, 4 * lanes)?,
        });
        Ok(())
    }

    /// Prefills `tokens` (the next positions of the sequence) layer by layer and
    /// returns the lm_head output of the last row: [`prefill_begin`](Self::prefill_begin),
    /// [`prefill_layer`](Self::prefill_layer) for every layer, [`prefill_finish`](Self::prefill_finish).
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<StepOut> {
        self.prefill_begin(tokens)?;
        while self.prefill_layer()? {}
        self.prefill_finish()
    }

    /// Starts a layer-major pass over `tokens`: uploads them, submits the PLE round,
    /// embeds. The pass then advances one layer per [`prefill_layer`](Self::prefill_layer)
    /// call; between calls the stream may run other work (decode rounds of other
    /// sequences), since the pass keeps its activations in its own buffers and its
    /// sequence state (GDN slots, KV, PLE history) is not touched by other sequences.
    pub fn prefill_begin(&mut self, tokens: &[u32]) -> Result<()> {
        self.prefill_begin_snap(tokens, &[])
    }

    /// [`prefill_begin`](Self::prefill_begin) that also snapshots the lane's
    /// recurrent state (GDN state and conv, QSA ring, PLE history) at every
    /// boundary the pass crosses ([`snap_boundaries`](crate::snap_boundaries)):
    /// `slots[k]` is the snapshot slot of boundary k, or -1 to skip it. An empty
    /// `slots` writes none; otherwise it has one entry per boundary and the pass
    /// starts at a multiple of 64.
    pub fn prefill_begin_snap(&mut self, tokens: &[u32], slots: &[i32]) -> Result<()> {
        self.open_pass(&[(self.lane, self.pos, tokens, slots)], false)
    }

    /// Starts one layer-major pass over several sequences (batch admission):
    /// `seqs` = (lane, position of the first token, tokens, snapshot slots as in
    /// [`prefill_begin_snap`](Self::prefill_begin_snap)), one per lane, rows in the
    /// order given. The row-wise work (embedding, dense GEMMs, MoE, PLE gather and
    /// gate) runs once over all rows; GDN, QSA, the PLE conv and the snapshots run
    /// per sequence, on its rows and its lane's state. Each sequence ends as a solo
    /// pass over its tokens would leave it. Unlike a solo pass, it leaves
    /// [`pos`](Self::pos) alone, and its lm_head output (the last row of the last
    /// sequence) is not meant to be read: it is for the speculative path, whose
    /// first round verifies each prompt's last token.
    pub fn prefill_begin_packed(&mut self, seqs: &[(usize, usize, &[u32], &[i32])]) -> Result<()> {
        if seqs.iter().enumerate().any(|(i, s)| seqs[..i].iter().any(|t| t.0 == s.0)) {
            return Err(Error::Other("a packed pass takes each lane once".into()));
        }
        self.open_pass(seqs, true)
    }

    fn open_pass(&mut self, seqs: &[(usize, usize, &[u32], &[i32])], packed: bool) -> Result<()> {
        if seqs.is_empty() || seqs.len() > self.st.lanes.max(1) {
            return Err(Error::Other(format!("a pass over {} sequences", seqs.len())));
        }
        if self.pass.is_some() {
            return Err(Error::Other("a prefill pass is already open".into()));
        }
        let (mut list, mut tokens, mut slot_list) = (Vec::with_capacity(seqs.len()), Vec::new(), Vec::new());
        for &(lane, pos0, toks, slots) in seqs {
            let n = toks.len();
            if n == 0 {
                return Err(Error::Other("empty prefill".into()));
            }
            if pos0 + n > self.opts.max_ctx {
                return Err(Error::Other("context full".into()));
            }
            if lane >= self.st.lanes.max(1) {
                return Err(Error::Other(format!("lane {lane} outside the engine's {}", self.st.lanes)));
            }
            let snaps = if slots.is_empty() { 0 } else { crate::snap_boundaries(pos0, n) };
            if !slots.is_empty() {
                if slots.len() != snaps || !pos0.is_multiple_of(PAGE) {
                    return Err(Error::Other(format!("{} snapshot slots for {snaps} boundaries from position {pos0}", slots.len())));
                }
                if slots.iter().any(|&s| s >= self.st.snapshots as i32 || s < -1) {
                    return Err(Error::Other("snapshot slot outside the pool".into()));
                }
            }
            list.push(Seq { lane, row0: tokens.len(), n, pos0, snaps, snap0: slot_list.len() });
            tokens.extend_from_slice(toks);
            slot_list.extend_from_slice(&slots[..snaps]);
        }
        let n = tokens.len();
        // One PLE round carries the whole pass (prefill_start): refuse a pass the reader's round table and overflow
        // reserve are not sized for, before any buffer or wait exists.
        if self.ple_layer.is_some() && n > self.ple.max_round_tokens() {
            return Err(Error::Other(format!("a pass of {n} rows exceeds the PLE round bound of {} tokens", self.ple.max_round_tokens())));
        }
        // DGX_MEM_TRACE: the mark comes before prefill_buffers, so a pass that grows the buffers shows the growth.
        let mem = memtrace::enabled().then(|| {
            memtrace::global().mark();
            let mut a = memtrace::AvailMin::default();
            a.add(memtrace::mem_available_kib());
            a
        });
        self.prefill_buffers(n)?;
        // The pass's own inputs, uploaded in stream order (no host wait: rounds may be queued).
        {
            let pf = self.pf.as_ref().unwrap();
            let (sl, sq) = (pf.snap_slot.device_ptr(), pf.qsa_seqs.device_ptr());
            if !slot_list.is_empty() {
                self.staging.upload(&self.stream, sl, &slot_list)?;
            }
            // QSA sees one sequence per launch: {row_start 0, n rows, pos0, ring slot 0 (the lane's ring)}.
            let qs: Vec<i32> = list.iter().flat_map(|s| [0, s.n as i32, s.pos0 as i32, 0]).collect();
            self.staging.upload(&self.stream, sq, &qs)?;
        }
        let mut pf = self.pf.take().unwrap();
        let mut prof = std::env::var_os("DGX_PREFILL_PROFILE").map(|_| Prof { marks: Vec::new() });
        let r = unsafe { self.prefill_start(&mut pf, &tokens, seqs, &list, &mut prof) };
        self.pf = Some(pf);
        r?;
        self.pass = Some(Pass { n, seqs: list, packed, next: 0, sub: None, prof, mem });
        Ok(())
    }

    /// The final multi-stream X of the last finished pass ([rows][4 x 2560] BF16)
    /// and its row count; valid until the next [`prefill_begin`](Self::prefill_begin)
    /// or [`prefill_mtp_kv`](Self::prefill_mtp_kv), which replaces it with the MTP
    /// layer's input.
    pub fn prefill_x(&self) -> Option<(CUdeviceptr, usize)> {
        self.pf.as_ref().filter(|p| p.rows > 0 && self.pass.is_none()).map(|p| (p.x.device_ptr(), p.rows))
    }

    fn pf_cfg(&self, grid: (u32, u32, u32), block: u32, smem: u32) -> LaunchConfig {
        pf_cfg_of(grid, block, smem)
    }

    /// The snapshot slot list of the last finished pass (device i32 per boundary,
    /// -1: none) and its length; None if the pass had no slot list. Valid until
    /// the next [`prefill_begin`](Self::prefill_begin).
    pub fn prefill_snap_slots(&self) -> Option<(CUdeviceptr, usize)> {
        let snaps = self.pf.as_ref().map_or(0, |p| p.seqs.iter().map(|s| s.snaps).sum());
        self.pf.as_ref().filter(|_| snaps > 0 && self.pass.is_none()).map(|p| (p.snap_slot.device_ptr(), snaps))
    }

    /// Allocates the pass buffers for passes of up to `cap` rows now, so that no
    /// later pass reallocates (which waits for the stream).
    pub fn prefill_reserve(&mut self, cap: usize) -> Result<()> {
        if !memtrace::enabled() {
            return self.prefill_buffers(cap);
        }
        memtrace::global().mark();
        self.prefill_buffers(cap)?;
        self.mem_boot_lines(cap);
        Ok(())
    }

    /// Whether decode steps may run between this pass's layers: the pass has
    /// joined its PLE round (a step submits its own round).
    pub fn prefill_can_interleave(&self) -> bool {
        self.pass.as_ref().is_some_and(|p| self.ple_layer.is_none_or(|l| p.next > l))
    }

    /// Drops the open pass (a cancelled request); its lane's state is then undefined.
    pub fn prefill_abort(&mut self) -> Result<()> {
        // Its queued layers finish in stream order before anything reuses the buffers.
        self.pass = None;
        Ok(())
    }

    /// Where the open pass stands; None when no pass is open.
    pub fn prefill_cursor(&self) -> Option<PrefillCursor> {
        self.pass.as_ref().map(|p| PrefillCursor {
            rows: p.n,
            pos0: p.seqs.first().map_or(0, |s| s.pos0),
            next_layer: p.next,
            next_row: p.sub.unwrap_or(0),
            solo: p.seqs.len() == 1,
        })
    }

    /// Whether layer `l` is a QSA (full-attention) layer.
    pub fn layer_is_qsa(&self, l: usize) -> bool {
        self.layer_types.get(l) == Some(&LayerType::FullAttention)
    }

    /// The layer of a prefill pass that waits for the pass's n-gram table rows (PLE); None: the model has no table.
    pub fn table_layer(&self) -> Option<usize> {
        self.ple_layer
    }

    /// Layers per prefill pass.
    pub fn layer_count(&self) -> usize {
        self.layer_types.len()
    }

    /// Records an event on the engine stream, for timing enqueued work without waiting for it.
    pub fn stream_event(&self) -> Result<dgx_gpu::Event> {
        let e = dgx_gpu::Event::new(&self.ctx)?;
        e.record(&self.stream)?;
        Ok(e)
    }

    /// Advances the open pass's next layer through row `row_end` of its indexer selection; returns whether layers
    /// remain. Only a QSA layer of a one-sequence pass is cut: the first call enqueues everything before the
    /// selection (the input mixer, the in-projection, the QSA prep) and the selection groups below `row_end`; a
    /// later call the next groups; the call that reaches the pass's last row also enqueues attention and the rest
    /// of the layer. `row_end` is a multiple of [`PREFILL_SELECT_ROWS`] or at least the pass's rows, and beyond the
    /// rows already done. Any other layer, and a QSA layer asked for all of its rows at once, runs whole as
    /// [`prefill_layer`](Self::prefill_layer) runs it.
    pub fn prefill_layer_rows(&mut self, row_end: usize) -> Result<bool> {
        let (n, l, solo, sub) = {
            let p = self.pass.as_ref().ok_or_else(|| Error::Other("no prefill pass open".into()))?;
            (p.n, p.next, p.seqs.len() == 1, p.sub)
        };
        if l >= self.layer_types.len() {
            return Err(Error::Other(format!("prefill pass at layer {l} of {}", self.layer_types.len())));
        }
        if sub.is_none() && (row_end >= n || !solo || !self.layer_is_qsa(l)) {
            return self.prefill_layer();
        }
        let end = row_end.min(n);
        let start = sub.unwrap_or(0);
        if end <= start || (end < n && !end.is_multiple_of(SCORE_ROWS)) {
            return Err(Error::Other(format!("prefill layer {l}: selection rows {start}..{row_end} of {n} (groups of {SCORE_ROWS})")));
        }
        let mut pass = self.pass.take().unwrap();
        let pf = self.pf.take().unwrap();
        let r = unsafe { self.prefill_layer_part(&pf, &mut pass, l, start, end) };
        self.pf = Some(pf);
        if pass.sub.is_none() {
            pass.next += 1;
            if let Some(m) = pass.mem.as_mut() {
                m.add(memtrace::mem_available_kib());
            }
        }
        let more = pass.next < self.layer_types.len();
        self.pass = Some(pass);
        r?;
        Ok(more)
    }

    /// [`prefill_layer_rows`](Self::prefill_layer_rows)'s cut QSA layer `l` of a one-sequence pass: selection rows
    /// `start..end`, with the layer's front before the first rows and its back after the last.
    unsafe fn prefill_layer_part(&mut self, pf: &Prefill, pass: &mut Pass, l: usize, start: usize, end: usize) -> Result<()> {
        let (n, sq) = (pass.n, pass.seqs[0]);
        // A failed launch leaves the layer where it stood.
        unsafe {
            if pass.sub.is_none() {
                self.layer_front(pf, n, &pass.seqs, l, &mut pass.prof)?;
                self.qsa_prep_seq(pf, &sq, pf.qsa_seqs.device_ptr(), l, &mut pass.prof)?;
                pass.sub = Some(0);
            }
            self.qsa_select_seq(pf, &sq, l, start, end, &mut pass.prof)?;
            pass.sub = Some(end);
            if end >= n {
                self.qsa_attend_seq(pf, &sq, l, &mut pass.prof)?;
                self.layer_back(pf, n, l, &mut pass.prof)?;
                pass.sub = None;
            }
        }
        Ok(())
    }

    /// Runs the open pass's next layer; returns whether layers remain. A layer that
    /// [`prefill_layer_rows`](Self::prefill_layer_rows) has cut is finished from where it stands.
    pub fn prefill_layer(&mut self) -> Result<bool> {
        if self.pass.as_ref().is_some_and(|p| p.sub.is_some()) {
            return self.prefill_layer_rows(usize::MAX);
        }
        let mut pass = self.pass.take().ok_or_else(|| Error::Other("no prefill pass open".into()))?;
        let pf = self.pf.take().unwrap();
        let r = unsafe { self.prefill_one_layer(&pf, pass.n, &pass.seqs, pass.next, &mut pass.prof) };
        self.pf = Some(pf);
        pass.next += 1;
        if let Some(m) = pass.mem.as_mut() {
            // At host enqueue, not at kernel run time: a 1 s MemAvailable sampler stays the authority.
            m.add(memtrace::mem_available_kib());
        }
        let more = pass.next < self.layer_types.len();
        self.pass = Some(pass);
        r?;
        Ok(more)
    }

    /// Ends the open pass after its last layer: final mixer and lm_head on the last
    /// row; the sequence advances by the pass's rows (not for a packed pass).
    pub fn prefill_finish(&mut self) -> Result<StepOut> {
        let prof = self.prefill_end_pass()?;
        self.sync()?;
        if let Some(p) = &prof {
            self.prefill_profile = p.totals()?;
        }
        self.read_out(1)
    }

    /// [`prefill_finish`](Self::prefill_finish) without waiting for the pass or
    /// reading its output: everything is enqueued in stream order, for a prompt
    /// whose last token the speculative round verifies itself. With DGX_PREFILL_PROFILE set it does wait, and prints
    /// the pass's milliseconds per phase: the server ends its passes here, and only the bench reads `prefill_profile`.
    pub fn prefill_finish_async(&mut self) -> Result<()> {
        if let Some(p) = self.prefill_end_pass()? {
            self.sync()?;
            self.prefill_profile = p.totals()?;
            let rows = self.pf.as_ref().map_or(0, |p| p.rows);
            let t: Vec<String> = self.prefill_profile.iter().map(|(k, ms)| format!("{k} {ms:.1}")).collect();
            eprintln!("prefill profile: rows {rows} ms: {}", t.join(", "));
        }
        Ok(())
    }

    fn prefill_end_pass(&mut self) -> Result<Option<Prof>> {
        let mut pass = self.pass.take().ok_or_else(|| Error::Other("no prefill pass open".into()))?;
        if pass.next < self.layer_types.len() {
            return Err(Error::Other(format!("prefill pass at layer {} of {}", pass.next, self.layer_types.len())));
        }
        let mut pf = self.pf.take().unwrap();
        let r = unsafe { self.prefill_end(&pf, pass.n, &mut pass.prof) };
        pf.rows = pass.n;
        pf.seqs = std::mem::take(&mut pass.seqs);
        if !pass.packed {
            self.pos = pf.seqs[0].pos0 + pass.n;
        }
        let cap = pf.cap;
        self.pf = Some(pf);
        r?;
        if let Some(mut m) = pass.mem.take() {
            m.add(memtrace::mem_available_kib());
            let (seqs, lane, pos0) = self.pf.as_ref().map_or((0, 0, 0), |p| (p.seqs.len(), p.seqs.first().map_or(0, |s| s.lane), p.seqs.first().map_or(0, |s| s.pos0)));
            self.mem_pass_line(pass.n, seqs, lane, pos0, cap, &m);
        }
        Ok(pass.prof)
    }

    /// DGX_MEM_TRACE: one `[mem-pf]` line per finished pass. `peak_above_*` is the highest live
    /// allocation level since the pass began, minus the level at its begin: runtime growth during the pass. The
    /// reserved pass buffers are in the `[mem-boot]` line, not here.
    /// `t` is the PLE trace clock (the `[loop-t]` lines' clock), taken when the pass's last layer and end are enqueued;
    /// `lane` and `pos0` are the first sequence's, so a parser can place each pass of a long prompt by position.
    fn mem_pass_line(&self, rows: usize, seqs: usize, lane: usize, pos0: usize, cap: usize, avail: &memtrace::AvailMin) {
        let m = memtrace::global().since_mark();
        let kib = |k: Option<u64>| k.map_or("na".to_string(), |k| memtrace::mib(k << 10));
        let cu_free = self.ctx.mem_info().map_or("na".to_string(), |(f, _)| memtrace::mib(f as u64));
        eprintln!(
            "[mem-pf] t {:.3} rows {rows} seqs {seqs} lane {lane} pos0 {pos0} cap {cap} live_dev_mib {} live_host_mib {} peak_above_dev_mib {} peak_above_host_mib {} allocs {} frees {} largest_new {} avail_first_mib {} avail_min_mib {} avail_samples {} cu_free_mib {cu_free}",
            dgx_ple::trace::ms(),
            memtrace::mib(m.now.device),
            memtrace::mib(m.now.host),
            memtrace::mib(m.peak_above.device),
            memtrace::mib(m.peak_above.host),
            m.allocs,
            m.frees,
            m.largest_new.map_or("none".to_string(), |b| b.describe()),
            kib(avail.first_kib),
            kib(avail.min_kib),
            avail.samples,
        );
    }

    /// DGX_MEM_TRACE: the `[mem-boot]` line after [`prefill_reserve`](Self::prefill_reserve), and up to 8
    /// `[mem-owner]` lines (live bytes summed per allocating source line, largest first).
    fn mem_boot_lines(&self, cap: usize) {
        let t = memtrace::global();
        let m = t.since_mark();
        let largest = |k| t.largest_live(k).map_or("none".to_string(), |b: memtrace::Block| b.describe());
        let avail = memtrace::mem_available_kib().map_or("na".to_string(), |k| memtrace::mib(k << 10));
        let cu_free = self.ctx.mem_info().map_or("na".to_string(), |(f, _)| memtrace::mib(f as u64));
        eprintln!(
            "[mem-boot] pass_cap {cap} pass_buffers_dev_mib {} pass_buffers_host_mib {} pass_largest {} live_dev_mib {} live_host_mib {} largest_dev {} largest_host {} avail_mib {avail} cu_free_mib {cu_free}",
            memtrace::mib(m.now.device.saturating_sub(m.at_mark.device)),
            memtrace::mib(m.now.host.saturating_sub(m.at_mark.host)),
            m.largest_new.map_or("none".to_string(), |b| b.describe()),
            memtrace::mib(m.now.device),
            memtrace::mib(m.now.host),
            largest(memtrace::Kind::Device),
            largest(memtrace::Kind::Host),
        );
        for (bytes, blocks, kind, file, line) in t.top_owners(8) {
            eprintln!("[mem-owner] {} mib {} blocks {blocks} {file}:{line}", kind.name(), memtrace::mib(bytes));
        }
    }

    unsafe fn prefill_start(&mut self, pf: &mut Prefill, tokens: &[u32], seqs: &[(usize, usize, &[u32], &[i32])], list: &[Seq], prof: &mut Option<Prof>) -> Result<()> {
        let n = tokens.len();
        let tp = pf.tokens.device_ptr();
        self.staging.upload(&self.stream, tp, &tokens.iter().map(|&t| t as i32).collect::<Vec<_>>())?;
        if self.ple_layer.is_some() {
            // One PLE round for every row, now, so cold reads overlap the embedding and layer 0.
            // row_seq [n], then seq_row_start, seq_hist_slot (the lane, against lane 0's
            // history) and commit_rows per sequence.
            let k = list.len();
            let mut ps = vec![0u32; n + 3 * k];
            for (i, s) in list.iter().enumerate() {
                ps[s.row0..s.row0 + s.n].fill(i as u32);
                ps[n + i] = s.row0 as u32;
                ps[n + k + i] = s.lane as u32;
                ps[n + 2 * k + i] = s.n as u32;
            }
            let pp = pf.ple_seq.device_ptr();
            self.staging.upload(&self.stream, pp, &ps)?;
            let rounds: Vec<(usize, &[u32])> = seqs.iter().map(|s| (s.0, s.2)).collect();
            self.ple.submit_seqs(&rounds)?;
        }
        let pf: &Prefill = pf;
        let (xp, ldx) = (pf.x.device_ptr(), XW as i32);
        Prof::mark(prof, self, "embed")?;
        unsafe {
            let (tp, emb) = (pf.tokens.device_ptr(), self.w("embed"));
            self.stream.launch(&self.k.embed, &self.pf_cfg((n as u32, dgx_shapes::HC as u32, 1), (HID / 8) as u32, 0), &mut args![tp, emb, xp, ldx])?;
            for s in list {
                self.embed_media(s.lane, s.pos0, s.n, xp + (s.row0 * XW * 2) as u64)?;
            }
        }
        Ok(())
    }

    /// Layer l of the pass: its front, its mixer (GDN or QSA) and its back.
    unsafe fn prefill_one_layer(&mut self, pf: &Prefill, n: usize, seqs: &[Seq], l: usize, prof: &mut Option<Prof>) -> Result<()> {
        unsafe {
            self.layer_front(pf, n, seqs, l, prof)?;
            match self.layer_types[l] {
                LayerType::LinearAttention => {
                    Prof::mark(prof, self, "gdn")?;
                    self.prefill_gdn(pf, seqs, l)?
                }
                LayerType::FullAttention => self.prefill_qsa(pf, seqs, l, prof)?,
            }
            self.layer_back(pf, n, l, prof)
        }
    }

    /// The block name of layer l's weights: "gdn" or "qsa".
    fn layer_blk(&self, l: usize) -> &'static str {
        match self.layer_types[l] {
            LayerType::LinearAttention => "gdn",
            LayerType::FullAttention => "qsa",
        }
    }

    /// Layer l up to its mixer: the pending MoE combine and PLE (at the PLE layer), the input mixer (hc_attn) and
    /// the mixer's in-projection into proj.
    unsafe fn layer_front(&mut self, pf: &Prefill, n: usize, seqs: &[Seq], l: usize, prof: &mut Option<Prof>) -> Result<()> {
        // Layer l-1's y_moe is pending: X += y_moe 2 sigmoid(inj_mlp / 4). Fused,
        // layer l-1's MoE finalize already combined it and wrote this layer's hc_attn norm
        // outputs, so hc_attn starts at its down GEMM (unless the PLE layer changes X first).
        let fused = self.hc_fused(pf);
        let moe_pending = (l > 0 && !fused).then(|| (pf.y_moe.device_ptr(), pf.inj_mlp.device_ptr()));
        if Some(l) == self.ple_layer {
            Prof::mark(prof, self, "ple")?;
            // PLE reads and adds into X, so X takes the pending combine first
            // (the norm outputs are scratch, overwritten by hc_attn).
            if let Some(p) = moe_pending {
                unsafe { self.pf_combine(pf, 0, n, p, &format!("L{l}.hc_attn.norm"))? };
            }
            unsafe { self.prefill_ple(pf, n, seqs, l)? };
        }
        Prof::mark(prof, self, "hc_pre")?;
        let pending = if Some(l) == self.ple_layer { None } else { moe_pending };
        let norm_done = fused && l > 0 && Some(l) != self.ple_layer;
        unsafe { self.pf_hc(pf, n, &format!("L{l}.hc_attn"), pf.inj_attn.device_ptr(), pending, norm_done)? };
        self.capture_block_in(pf, n, &format!("layers.{l}.attn_hc.block_input"))?;
        let blk = self.layer_blk(l);
        Prof::mark(prof, self, "dense in/out")?;
        unsafe { self.pf_gemm(pf, n, &format!("L{l}.{blk}.in"), pf.block_in.device_ptr(), HID, pf.proj.device_ptr()) }
    }

    /// Layer l after its mixer: the out-projection of core, the MLP mixer (hc_mlp), the shared expert and the
    /// routed experts (fused with the next mixer's norm).
    unsafe fn layer_back(&mut self, pf: &Prefill, n: usize, l: usize, prof: &mut Option<Prof>) -> Result<()> {
        let fused = self.hc_fused(pf);
        let blk = self.layer_blk(l);
        unsafe {
            // y = core W_out^T; the combine X += y 2 sigmoid(inj_attn / 4) runs in hc_mlp.
            Prof::mark(prof, self, "dense in/out")?;
            self.pf_gemm(pf, n, &format!("L{l}.{blk}.out"), pf.core.device_ptr(), CORE, pf.y.device_ptr())?;
            Prof::mark(prof, self, "hc_pre")?;
            let attn = (pf.y.device_ptr(), pf.inj_attn.device_ptr());
            self.pf_hc(pf, n, &format!("L{l}.hc_mlp"), pf.inj_mlp.device_ptr(), Some(attn), false)?;
            self.capture_block_in(pf, n, &format!("layers.{l}.mlp_hc.block_input"))?;
            if self.debug_prefill_moe_decode {
                self.pf_moe_by_decode(pf, n, l)?;
            } else {
                Prof::mark(prof, self, "moe shared")?;
                self.pf_shared_expert(pf, n, l)?;
                Prof::mark(prof, self, "moe")?;
                // Fused: the next mixer's norm (layer l+1's hc_attn, or the final mixer).
                let next = if l + 1 < self.layer_types.len() { format!("L{}.hc_attn.norm", l + 1) } else { "final.hc.norm".to_string() };
                self.pf_moe(pf, n, l, fused.then_some(next.as_str()))?;
            }
        }
        Ok(())
    }

    /// [`debug_prefill_moe_decode`](Engine::debug_prefill_moe_decode): y_moe of the
    /// pass's n rows from the decode MoE (route_raw + experts_raw, W4A16 routed
    /// experts and the shared expert), in pieces of the step's max_rows (at most 32),
    /// rounded to BF16 as the prefill path's finalize rounds its sum.
    unsafe fn pf_moe_by_decode(&mut self, pf: &Prefill, n: usize, l: usize) -> Result<()> {
        let piece = self.opts.max_rows.min(32);
        for r0 in (0..n).step_by(piece) {
            let r = piece.min(n - r0);
            let x_in = ptr16(&pf.block_in, r0 * HID);
            unsafe {
                self.moe.route_raw(&self.stream, &self.k.moe, self.w(&format!("L{l}.moe.router")), x_in, r, false)?;
                self.moe.experts_raw_rs(
                    &self.stream,
                    false,
                    &self.k.moe,
                    self.w(&format!("L{l}.moe.experts")),
                    self.w(&format!("L{l}.moe.scale2")),
                    self.w(&format!("L{l}.moe.shared")),
                    x_in,
                    r,
                    false,
                    self.rs(&format!("L{l}.moe.shared")),
                    0,
                )?;
            }
            self.sync()?;
            let out = self.moe.out.to_vec()?;
            let bf: Vec<u16> = out[..r * HID]
                .iter()
                .map(|&v| {
                    let b = v.to_bits();
                    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
                })
                .collect();
            self.staging.upload(&self.stream, ptr16(&pf.y_moe, r0 * HID), &bf)?;
            self.sync()?;
        }
        Ok(())
    }

    /// [`prefill_capture`](Engine::prefill_capture): block_in's n rows, if capturing.
    fn capture_block_in(&mut self, pf: &Prefill, n: usize, name: &str) -> Result<()> {
        if self.prefill_capture.is_none() {
            return Ok(());
        }
        self.stream.synchronize()?;
        let mut v = pf.block_in.to_vec()?;
        v.truncate(n * HID);
        self.prefill_capture.as_mut().unwrap().push((name.to_string(), v));
        Ok(())
    }

    /// Shared expert over all n rows of block_in: shared_y = (silu(x Wg^T) * (x Wu^T)) Wd^T,
    /// FP8 activations per row per 128 inputs, BF16 h and shared_y.
    unsafe fn pf_shared_expert(&self, pf: &Prefill, m: usize, l: usize) -> Result<()> {
        let gu = &pf.dense[&format!("L{l}.moe.shared_gu")];
        if gu.bf16 {
            // The bf16 dense mode: block_in's BF16 rows straight into pf_gemm_swiglu_w16.
            let w16 = pf.k.w16.as_ref().expect("a BF16 entry needs the w16 kernels");
            let x = pf.block_in.device_ptr();
            let amap = unsafe { pfk::act_map_bf16(x, m, HID, HID, pfk::TILE_M as u32) }.map_err(|e| Error::Other(format!("act map: {e:?}")))?;
            let (bmap, mm, kk, st, band) = (gu.map, m as i32, HID as i32, gu.strips as i32, pfk::band_for(HID));
            let (hp, ldh) = (pf.sh_h.device_ptr(), SHARED_INTER as i32);
            let cfg = self.pf_cfg((pfk::swiglu_grid(m, gu.strips), 1, 1), pfk::GEMM_THREADS, pfk::GEMM_SMEM_BYTES);
            let (q4, rs) = (dgx_shapes::IS_QWEN4, self.rs(&format!("L{l}.moe.shared_gu")));
            self.bf16_reached(w16.swiglu.name);
            unsafe {
                dgx_gpu::launch_plus!(self.stream, &w16.swiglu.f, &cfg, q4, rs; amap, bmap, mm, kk, st, hp, ldh, band)?;
                return self.pf_gemm(pf, m, &format!("L{l}.moe.shared_down"), pf.sh_h.device_ptr(), SHARED_INTER, pf.shared_y.device_ptr());
            }
        }
        let (x, ldx, mm, kk, q, sx, ldsx) = (pf.block_in.device_ptr(), HID as i32, m as i32, HID as i32, pf.fq.device_ptr(), pf.sx.device_ptr(), pfk::ldsx(m) as i32);
        unsafe {
            self.stream.launch(&pf.k.quant, &self.pf_cfg((pfk::quant_grid(m, HID), 1, 1), pfk::QUANT_THREADS, 0), &mut args![x, ldx, mm, kk, q, sx, ldsx])?;
            let amap = pfk::act_map(q, m, HID).map_err(|e| Error::Other(format!("act map: {e:?}")))?;
            let (bmap, swt, ldsw, st, band) = (gu.map, gu.swt, pfk::ldsw(gu.strips) as i32, gu.strips as i32, pfk::band_for(HID));
            let (hp, ldh) = (pf.sh_h.device_ptr(), SHARED_INTER as i32);
            let cfg = self.pf_cfg((pfk::swiglu_grid(m, gu.strips), 1, 1), pfk::GEMM_THREADS, pfk::GEMM_SMEM_BYTES);
            let (q4, rs) = (dgx_shapes::IS_QWEN4, self.rs(&format!("L{l}.moe.shared_gu")));
            dgx_gpu::launch_plus!(self.stream, &pf.k.swiglu, &cfg, q4, rs; amap, bmap, sx, ldsx, mm, kk, swt, ldsw, st, hp, ldh, band)?;
            self.pf_gemm(pf, m, &format!("L{l}.moe.shared_down"), pf.sh_h.device_ptr(), SHARED_INTER, pf.shared_y.device_ptr())?;
        }
        Ok(())
    }

    /// Routed experts over all n rows of block_in, in pieces of at most
    /// MAX_PREFILL_ROWS rows: y_moe = bf16(sum_k w_k y_k + sw shared_y). With
    /// `fuse_norm` y_moe goes straight into X += y_moe 2 sigmoid(inj_mlp / 4)
    /// and that norm's FP8 outputs and RMS, through pf_moe_finalize_hc.
    unsafe fn pf_moe(&self, pf: &Prefill, n: usize, l: usize, fuse_norm: Option<&str>) -> Result<()> {
        let &(input_scale_gu, input_scale_dn) =
            self.moe_input_scales.get(l).ok_or_else(|| Error::Other("MoE input scales not set (Engine::set_moe_input_scales)".into()))?;
        let layer = MoeLayerRef {
            router: self.w(&format!("L{l}.moe.router")),
            experts: self.w(&format!("L{l}.moe.experts")),
            scale2: self.w(&format!("L{l}.moe.scale2")),
            shared: self.w(&format!("L{l}.moe.shared")),
            input_scale_gu,
            input_scale_dn,
            input_scale_dn_e: self.moe_dn_e.get(l).and_then(|b| b.as_ref()).map(|b| b.device_ptr()),
        };
        let piece = moepf::MAX_PREFILL_ROWS;
        for r0 in (0..n).step_by(piece) {
            let rows = piece.min(n - r0);
            let shared = Some((ptr16(&pf.shared_y, r0 * HID), HID));
            // A null out skips moe_pf_finalize; the fused kernel below replaces it.
            let out = if fuse_norm.is_some() { 0 } else { ptr16(&pf.y_moe, r0 * HID) };
            unsafe {
                pf.moe.route(&self.stream, &pf.k.moe, &layer, ptr16(&pf.block_in, r0 * HID), rows, false)?;
                if pf.moe.w4a16 {
                    let x = ptr16(&pf.block_in, r0 * HID);
                    pf.moe.run_routed16_into(&self.stream, &pf.k.moe, &layer, x, rows, shared, out, HID)?;
                } else {
                    pf.moe.run_routed_into(&self.stream, &pf.k.moe, &layer, rows, shared, out, HID)?;
                }
                if let Some(norm) = fuse_norm {
                    self.pf_finalize_hc(pf, n, r0, rows, norm)?;
                }
            }
        }
        Ok(())
    }

    /// The final mixer and lm_head for the pass's last row, into the decode buffers (row 0).
    unsafe fn prefill_end(&self, pf: &Prefill, n: usize, prof: &mut Option<Prof>) -> Result<()> {
        let ldx = XW as i32;
        Prof::mark(prof, self, "final + lm_head")?;
        unsafe {
            // The last layer's y_moe, on every row: the final mixer reads the last
            // row, and the MTP catch-up of a speculative round reads them all (prefill_x).
            // Fused, the last layer's MoE finalize already combined them.
            if !self.hc_fused(pf) {
                let p = (ptr16(&pf.y_moe, 0), pf.inj_mlp.device_ptr());
                self.pf_combine(pf, 0, n, p, "final.hc.norm")?;
            }
            let name = "final.hc";
            let (xl, mm) = (ptr16(&pf.x, (n - 1) * XW), 1i32);
            let (np, wd, sd) = (self.w(&format!("{name}.norm")), self.w(&format!("{name}.down")), self.w(&format!("{name}.down_scales")));
            let (wu, su, strips) = (self.w(&format!("{name}.up")), self.w(&format!("{name}.up_scales")), dense::HC_DOWN_STRIPS_FINAL as i32);
            let (bp, ldb, inj, eps) = (self.b.block_in.device_ptr(), HID as i32, self.b.inj_final.device_ptr(), EPS);
            let (pp, rp, ap, barp) = (self.b.hc_p.device_ptr(), self.b.hc_rrms.device_ptr(), self.b.hc_act.device_ptr(), self.b.hc_bar.device_ptr());
            let cfg = self.pf_cfg((dense::GRID, 1, 1), dense::HC_PRE_THREADS, self.k.hc_smem);
            self.bf16_reached(self.k.dense_names.hc_pre[0]);
            self.bf16_reached(self.k.dense_names.lm_head[0]);
            self.stream.launch(&self.k.hc_pre[0], &cfg, &mut args![xl, ldx, mm, np, wd, sd, strips, wu, su, bp, ldb, inj, eps, pp, rp, ap, barp])?;
            let (wp, sp, vocab) = (self.w("lm_head"), self.w("lm_head_scales"), crate::VOCAB as i32);
            let (lg, ldl) = (self.b.logits.device_ptr(), crate::VOCAB as i32);
            let (ck, ci, stp, ctr) = (self.b.lm_key.device_ptr(), self.b.lm_idx.device_ptr(), self.b.lm_stats.device_ptr(), self.b.lm_ctr.device_ptr());
            let (tl, ti, lse) = (self.b.top_logit.device_ptr(), self.b.top_idx.device_ptr(), self.b.lse.device_ptr());
            // real_vocab is the kernel's 16th parameter (gemv.cu, gemv_lm_head*): the decode launch passes it
            // (lib.rs, `real_vocab` as there); without it the driver reads past the argument array.
            let real_vocab = self.opts.real_vocab.min(crate::VOCAB) as i32;
            self.stream.launch(
                &self.k.lm_head[0],
                &self.pf_cfg((dense::GRID, 1, 1), dense::LM_HEAD_THREADS, 0),
                &mut args![wp, sp, vocab, bp, ldb, mm, lg, ldl, ck, ci, stp, ctr, tl, ti, lse, real_vocab],
            )?;
        }
        Prof::mark(prof, self, "end")?;
        Ok(())
    }

    /// hc_pre of mixer `name` over all m rows: block_in and `inj` ([m][4]). With
    /// `pending = Some((y, inj_y))`, first X += y 2 sigmoid(inj_y / 4) (a block's
    /// pending BF16 output [m][2560]: attention's y with inj_attn, or y_moe with inj_mlp).
    /// With `norm_done` the norm outputs are already in place (pf_moe_finalize_hc).
    unsafe fn pf_hc(
        &self,
        pf: &Prefill,
        m: usize,
        name: &str,
        inj: CUdeviceptr,
        pending: Option<(CUdeviceptr, CUdeviceptr)>,
        norm_done: bool,
    ) -> Result<()> {
        if pf.dense[&format!("{name}.down")].bf16 {
            return unsafe { self.pf_hc_w16(pf, m, name, inj, pending, norm_done) };
        }
        let (xp, ldx, mm, eps) = (pf.x.device_ptr(), XW as i32, m as i32, EPS);
        let np = self.w(&format!("{name}.norm"));
        let (q, sx, ldsx, rr) = (pf.fq.device_ptr(), pf.sx.device_ptr(), pfk::ldsx(m) as i32, pf.rrms.device_ptr());
        let norm_cfg = self.pf_cfg((m as u32, 1, 1), pfk::HC_NORM_THREADS, 0);
        unsafe {
            if norm_done {
                debug_assert!(pending.is_none());
            } else if let Some((yp, ip)) = pending {
                let ldy = HID as i32;
                self.stream.launch(&pf.k.hc_combine, &norm_cfg, &mut args![xp, ldx, mm, yp, ldy, ip, np, eps, q, sx, ldsx, rr])?;
            } else {
                self.stream.launch(&pf.k.hc_norm, &norm_cfg, &mut args![xp, ldx, mm, np, eps, q, sx, ldsx, rr])?;
            }
            let d = &pf.dense[&format!("{name}.down")];
            let amap = pfk::act_map(q, m, d.k).map_err(|e| Error::Other(format!("act map: {e:?}")))?;
            let (bmap, swt, ldsw, st, band) = (d.map, d.swt, pfk::ldsw(d.strips) as i32, d.strips as i32, pfk::band_for(d.k));
            let (ap, ldact) = (pf.act.device_ptr(), dense::HC_RANK as i32);
            let gcfg = |tiles: usize| self.pf_cfg((pfk::gemm_grid(m, tiles), 1, 1), pfk::GEMM_THREADS, pfk::GEMM_SMEM_BYTES);
            self.stream.launch(&pf.k.hc_down, &gcfg(pfk::n_tiles(d.strips)), &mut args![amap, bmap, sx, ldsx, mm, swt, ldsw, st, ap, ldact, inj, band])?;
            let (qa, sxa, kr) = (pf.qa.device_ptr(), pf.sxa.device_ptr(), dense::HC_RANK as i32);
            self.stream.launch(&pf.k.quant, &self.pf_cfg((pfk::quant_grid(m, dense::HC_RANK), 1, 1), pfk::QUANT_THREADS, 0), &mut args![ap, ldact, mm, kr, qa, sxa, ldsx])?;
            let u = &pf.dense[&format!("{name}.up")];
            let amap = pfk::act_map_rows(qa, m, u.k, pfk::UP_TILE_M as u32).map_err(|e| Error::Other(format!("act map: {e:?}")))?;
            let (bmap, swt, ldsw, band) = (u.map, u.swt, pfk::ldsw(u.strips) as i32, pfk::band_for(u.k));
            let (bp, ldb) = (pf.block_in.device_ptr(), HID as i32);
            let up_cfg = self.pf_cfg((pfk::up_grid(m), 1, 1), pfk::GEMM_THREADS, pfk::UP_SMEM_BYTES);
            self.stream.launch(&pf.k.hc_up, &up_cfg, &mut args![amap, bmap, sxa, ldsx, mm, swt, ldsw, xp, ldx, rr, np, bp, ldb, band])?;
        }
        Ok(())
    }

    /// [`pf_hc`](Self::pf_hc) for a mixer with BF16 weights (a bf16 dense pack's target mixers): the norm writes BF16
    /// outputs (xn16) and the rank-320 activations go to the up GEMM as BF16, with no quantisation. With `norm_done`
    /// xn16 already holds the norm outputs (pf_moe_finalize_hc_w16).
    unsafe fn pf_hc_w16(
        &self,
        pf: &Prefill,
        m: usize,
        name: &str,
        inj: CUdeviceptr,
        pending: Option<(CUdeviceptr, CUdeviceptr)>,
        norm_done: bool,
    ) -> Result<()> {
        let w16 = pf.k.w16.as_ref().expect("a BF16 entry needs the w16 kernels");
        let xn = pf.xn16.as_ref().expect("the bf16 dense mode allocates xn16").device_ptr();
        let (xp, ldx, mm, eps) = (pf.x.device_ptr(), XW as i32, m as i32, EPS);
        let (np, rr) = (self.w(&format!("{name}.norm")), pf.rrms.device_ptr());
        let norm_cfg = self.pf_cfg((m as u32, 1, 1), pfk::HC_NORM_THREADS, 0);
        let (d, u) = (&pf.dense[&format!("{name}.down")], &pf.dense[&format!("{name}.up")]);
        debug_assert!(d.bf16 && u.bf16 && d.k == XW);
        unsafe {
            if norm_done {
                debug_assert!(pending.is_none());
            } else if let Some((yp, ip)) = pending {
                let ldy = HID as i32;
                self.bf16_reached(w16.hc_combine.name);
                self.stream.launch(&w16.hc_combine.f, &norm_cfg, &mut args![xp, ldx, mm, yp, ldy, ip, np, eps, xn, rr])?;
            } else {
                self.bf16_reached(w16.hc_norm.name);
                self.stream.launch(&w16.hc_norm.f, &norm_cfg, &mut args![xp, ldx, mm, np, eps, xn, rr])?;
            }
            let amap = pfk::act_map_bf16(xn, m, d.k, XW, pfk::TILE_M as u32).map_err(|e| Error::Other(format!("act map: {e:?}")))?;
            let (bmap, st, band) = (d.map, d.strips as i32, pfk::band_for(d.k));
            let (ap, ldact) = (pf.act.device_ptr(), dense::HC_RANK as i32);
            let gcfg = self.pf_cfg((pfk::gemm_grid(m, pfk::n_tiles(d.strips)), 1, 1), pfk::GEMM_THREADS, pfk::GEMM_SMEM_BYTES);
            self.bf16_reached(w16.hc_down.name);
            self.stream.launch(&w16.hc_down.f, &gcfg, &mut args![amap, bmap, mm, st, ap, ldact, inj, band])?;
            let amap = pfk::act_map_bf16(ap, m, u.k, dense::HC_RANK, pfk::UP_TILE_M as u32)
                .map_err(|e| Error::Other(format!("act map: {e:?}")))?;
            let (bmap, band) = (u.map, pfk::band_for(u.k));
            let (bp, ldb) = (pf.block_in.device_ptr(), HID as i32);
            let up_cfg = self.pf_cfg((pfk::up_grid(m), 1, 1), pfk::GEMM_THREADS, pfk::UP_SMEM_BYTES);
            self.bf16_reached(w16.hc_up.name);
            self.stream.launch(&w16.hc_up.f, &up_cfg, &mut args![amap, bmap, mm, xp, ldx, rr, np, bp, ldb, band])?;
        }
        Ok(())
    }

    /// Whether the MoE finalize runs fused with the next hc_pre: DGX_HC_FUSE is
    /// not 0 and y_moe comes from the prefill MoE, not the decode-MoE debug path.
    fn hc_fused(&self, pf: &Prefill) -> bool {
        pf.hc_fuse && !self.debug_prefill_moe_decode
    }

    /// pf_moe_finalize_hc for MoE rows r0 .. r0+rows of the pass's n (after the
    /// piece's experts): X += y_moe 2 sigmoid(inj_mlp / 4), then norm `norm`'s FP8
    /// outputs and RMS for those rows (scales at the pass's ldsx).
    unsafe fn pf_finalize_hc(&self, pf: &Prefill, n: usize, r0: usize, rows: usize, norm: &str) -> Result<()> {
        let (y, po, w, sw) = pf.moe.finalize_inputs();
        let (sy, ldsy) = (ptr16(&pf.shared_y, r0 * HID), HID as i32);
        let (xp, ldx, mm, eps) = (ptr16(&pf.x, r0 * XW), XW as i32, rows as i32, EPS);
        let ip = pf.inj_mlp.device_ptr() + (r0 * dgx_shapes::HC * 2) as u64;
        let np = self.w(norm);
        let rr = pf.rrms.device_ptr() + (r0 * dgx_shapes::HC * 4) as u64;
        let cfg = self.pf_cfg((rows as u32, 1, 1), pfk::HC_NORM_THREADS, 0);
        // The bf16 dense mode: every target mixer is BF16, so the norm outputs go to xn16 as BF16.
        if let Some(w16) = pf.k.w16.as_ref() {
            let xn = pf.xn16.as_ref().expect("the bf16 dense mode allocates xn16").device_ptr() + (r0 * XW * 2) as u64;
            self.bf16_reached(w16.moe_finalize_hc.name);
            unsafe { self.stream.launch(&w16.moe_finalize_hc.f, &cfg, &mut args![y, po, w, sy, ldsy, sw, xp, ldx, mm, ip, np, eps, xn, rr])? };
            return Ok(());
        }
        let q = pf.fq.device_ptr() + (r0 * XW) as u64;
        let (sx, ldsx) = (pf.sx.device_ptr() + (r0 * 4) as u64, pfk::ldsx(n) as i32);
        unsafe { self.stream.launch(&pf.k.moe_finalize_hc, &cfg, &mut args![y, po, w, sy, ldsy, sw, xp, ldx, mm, ip, np, eps, q, sx, ldsx, rr])? };
        Ok(())
    }

    /// X rows r0 .. r0+m += y 2 sigmoid(inj / 4) for `pending = (y, inj)` (row r of y
    /// and inj at r), through pf_hc_combine_norm_quant with norm `norm`; its FP8
    /// outputs and RMS land in scratch the next hc_pre overwrites.
    unsafe fn pf_combine(&self, pf: &Prefill, r0: usize, m: usize, pending: (CUdeviceptr, CUdeviceptr), norm: &str) -> Result<()> {
        let (xp, ldx, mm, eps) = (ptr16(&pf.x, r0 * XW), XW as i32, m as i32, EPS);
        let (yp, ldy, ip) = (pending.0 + (r0 * HID * 2) as u64, HID as i32, pending.1 + (r0 * dgx_shapes::HC * 2) as u64);
        let (np, q, sx, ldsx, rr) = (self.w(norm), pf.fq.device_ptr(), pf.sx.device_ptr(), pfk::ldsx(m) as i32, pf.rrms.device_ptr());
        let cfg = self.pf_cfg((m as u32, 1, 1), pfk::HC_NORM_THREADS, 0);
        // The bf16 dense mode: BF16 norm outputs into xn16 (scratch here, as in the FP8 path).
        if let Some(w16) = pf.k.w16.as_ref() {
            let xn = pf.xn16.as_ref().expect("the bf16 dense mode allocates xn16").device_ptr();
            self.bf16_reached(w16.hc_combine.name);
            unsafe { self.stream.launch(&w16.hc_combine.f, &cfg, &mut args![xp, ldx, mm, yp, ldy, ip, np, eps, xn, rr])? };
            return Ok(());
        }
        unsafe { self.stream.launch(&pf.k.hc_combine, &cfg, &mut args![xp, ldx, mm, yp, ldy, ip, np, eps, q, sx, ldsx, rr])? };
        Ok(())
    }

    /// out [m][N] = x [m][K] W^T (BF16 out, N = 8 x the weight's strips) for dense weight `w`.
    unsafe fn pf_gemm(&self, pf: &Prefill, m: usize, w: &str, x: CUdeviceptr, kx: usize, out: CUdeviceptr) -> Result<()> {
        let d = &pf.dense[w];
        debug_assert_eq!(d.k, kx);
        if d.bf16 {
            // The bf16 dense mode: x's BF16 rows straight into pf_gemm_bf16_w16.
            let w16 = pf.k.w16.as_ref().expect("a BF16 entry needs the w16 kernels");
            let amap = unsafe { pfk::act_map_bf16(x, m, kx, kx, pfk::TILE_M as u32) }.map_err(|e| Error::Other(format!("act map: {e:?}")))?;
            let (bmap, mm, kk, st, ldo, band) = (d.map, m as i32, kx as i32, d.strips as i32, (d.strips * 8) as i32, pfk::band_for(kx));
            let cfg = self.pf_cfg((pfk::gemm_grid(m, pfk::n_tiles(d.strips)), 1, 1), pfk::GEMM_THREADS, pfk::GEMM_SMEM_BYTES);
            let (q4, rs) = (dgx_shapes::IS_QWEN4, self.rs(w));
            self.bf16_reached(w16.gemm.name);
            unsafe { dgx_gpu::launch_plus!(self.stream, &w16.gemm.f, &cfg, q4, rs; amap, bmap, mm, kk, st, out, ldo, band)? };
            return Ok(());
        }
        let (mm, kk, q, sx, ldsx) = (m as i32, kx as i32, pf.fq.device_ptr(), pf.sx.device_ptr(), pfk::ldsx(m) as i32);
        let ldx = kx as i32;
        unsafe {
            self.stream.launch(&pf.k.quant, &self.pf_cfg((pfk::quant_grid(m, kx), 1, 1), pfk::QUANT_THREADS, 0), &mut args![x, ldx, mm, kk, q, sx, ldsx])?;
            let amap = pfk::act_map(q, m, kx).map_err(|e| Error::Other(format!("act map: {e:?}")))?;
            let (bmap, swt, ldsw, st, ldo, band) = (d.map, d.swt, pfk::ldsw(d.strips) as i32, d.strips as i32, (d.strips * 8) as i32, pfk::band_for(kx));
            let cfg = self.pf_cfg((pfk::gemm_grid(m, pfk::n_tiles(d.strips)), 1, 1), pfk::GEMM_THREADS, pfk::GEMM_SMEM_BYTES);
            let (q4, rs) = (dgx_shapes::IS_QWEN4, self.rs(w));
            dgx_gpu::launch_plus!(self.stream, &pf.k.gemm, &cfg, q4, rs; amap, bmap, sx, ldsx, mm, kk, swt, ldsw, st, out, ldo, band)?;
        }
        Ok(())
    }

    /// The chunked GDN over each sequence's rows (proj holds [n][GDN_PROJ]) and
    /// its lane's state; core out. One launch per sequence: a chunk restarts at the
    /// sequence's first row, as in a solo pass.
    unsafe fn prefill_gdn(&self, pf: &Prefill, seqs: &[Seq], l: usize) -> Result<()> {
        let g = self.gdn_index[l].unwrap();
        let p = format!("L{l}.gdn");
        let (cw, al, dt, nw) = (self.w(&format!("{p}.conv_w")), self.w(&format!("{p}.A_log")), self.w(&format!("{p}.dt_bias")), self.w(&format!("{p}.norm")));
        let ng = self.gdn_index.iter().flatten().count();
        let cfg = self.pf_cfg((crate::GDN_GRID_X, 1, 1), 256, dgx_kernels::GDN_CHUNK_SMEM);
        for s in seqs {
            let (pp, stride, tt) = (ptr16(&pf.proj, s.row0 * GDN_PROJ), GDN_PROJ as i32, s.n as i32);
            let (stp, cvp, _) = self.gdn_ptrs_at(g, s.lane);
            let (op, p0) = (ptr16(&pf.core, s.row0 * CORE), s.pos0 as i32);
            // Snapshot pools are [slot][gdn layer][...]; snap_every 0 reads neither pool nor slot list.
            let (snp, se, nslot, sst, scv, cst) = if s.snaps > 0 {
                let (st, cv) = (ptr16(&self.st.snap_state, g * GDN_STATE), ptr16(&self.st.snap_conv, g * GDN_CONV));
                (st, SNAP_EVERY as i32, s.slots(pf), (ng * GDN_STATE) as i64, cv, (ng * GDN_CONV) as i64)
            } else {
                (0u64, 0i32, 0u64, 0i64, 0u64, 0i64)
            };
            unsafe { self.stream.launch(&pf.k.gdn_chunk, &cfg, &mut args![pp, stride, tt, cvp, cw, al, dt, nw, stp, op, snp, p0, se, nslot, sst, scv, cst])? };
        }
        Ok(())
    }

    /// QSA over each sequence's rows, on its lane's ring and page-table row: prep
    /// (q, indexer q, KV and compressed-key append), indexer scores and top-512 for
    /// rows past 512 blocks, then attention into core.
    unsafe fn prefill_qsa(&self, pf: &Prefill, seqs: &[Seq], l: usize, prof: &mut Option<Prof>) -> Result<()> {
        for (i, s) in seqs.iter().enumerate() {
            unsafe { self.prefill_qsa_seq(pf, s, pf.qsa_seqs.device_ptr() + (16 * i) as u64, l, prof)? };
        }
        Ok(())
    }

    /// [`prefill_qsa`](Self::prefill_qsa) of one sequence, its QSA descriptor at `seqs`.
    unsafe fn prefill_qsa_seq(&self, pf: &Prefill, sq: &Seq, seqs: CUdeviceptr, l: usize, prof: &mut Option<Prof>) -> Result<()> {
        unsafe {
            self.qsa_prep_seq(pf, sq, seqs, l, prof)?;
            self.qsa_select_seq(pf, sq, l, 0, sq.n, prof)?;
            self.qsa_attend_seq(pf, sq, l, prof)
        }
    }

    /// The QSA prep of one sequence (q, indexer q, KV and compressed-key append) and its snapshot rings.
    unsafe fn qsa_prep_seq(&self, pf: &Prefill, sq: &Seq, seqs: CUdeviceptr, l: usize, prof: &mut Option<Prof>) -> Result<()> {
        let qi = self.qsa_index[l].unwrap();
        let p = format!("L{l}.qsa");
        let (n, pos0, snaps) = (sq.n, sq.pos0, sq.snaps);
        let (kv, ck, ring, tbl, tw) = self.qsa_ptrs_at(qi, sq.lane);
        let (proj, stride, ns) = (ptr16(&pf.proj, sq.row0 * QSA_PROJ), QSA_PROJ as i32, 1i32);
        let cs = self.cos_sin.device_ptr();
        let (qn, kn, iqn, ikn) = (self.w(&format!("{p}.q_norm")), self.w(&format!("{p}.k_norm")), self.w(&format!("{p}.iq_norm")), self.w(&format!("{p}.ik_norm")));
        let (ks, vs) = (1f32, 1f32);
        let iq_row = (4 * 128 * if self.opts.ix_fp8 { 1 } else { 2 }) as u64;
        let (qo, iqo) = (ptr16(&pf.q, sq.row0 * dgx_shapes::NQ * dgx_shapes::HEAD_DIM), pf.iq.device_ptr() + sq.row0 as u64 * iq_row);
        unsafe {
            Prof::mark(prof, self, "qsa prep")?;
            let cfg = self.pf_cfg((1 + n as u32, 1, 1), 256, 0);
            match self.rope_entries() {
                None => self.stream.launch(&self.k.qsa_prep, &cfg, &mut args![proj, stride, seqs, ns, tbl, tw, cs, qn, kn, iqn, ikn, ks, vs, qo, iqo, kv, ck, ring])?,
                Some(e) => {
                    let e = e + (sq.lane * 16) as u64;
                    self.stream.launch(&self.k.qsa_prep, &cfg, &mut args![proj, stride, seqs, ns, tbl, tw, cs, qn, kn, iqn, ikn, ks, vs, qo, iqo, kv, ck, ring, e])?
                }
            }
            if snaps > 0 {
                // The ring at each boundary: raw indexer keys of the 16 rows before it, in the ring's slots. A
                // boundary ends a compressed group, so the round after it reads none of them.
                let nq = self.qsa_index.iter().flatten().count();
                let dst = ptr16(&self.st.snap_ring, qi * RING);
                self.snap_rows(pf, snaps, pos0, sq.slots(pf), proj, QSA_PROJ, QSA_IK_OFF, 128, 16, dgx_kernels::QSA_RING_ROWS, dst, nq * RING)?;
            }
        }
        Ok(())
    }

    /// Indexer scores and top-512 selection of one sequence's rows `from..to` (`from` a multiple of SCORE_ROWS),
    /// for the rows that see more than 512 blocks, SCORE_ROWS rows at a time from row 0 of the sequence (both
    /// kernels are per row: row r is at pos0 + r).
    unsafe fn qsa_select_seq(&self, pf: &Prefill, sq: &Seq, l: usize, from: usize, to: usize, prof: &mut Option<Prof>) -> Result<()> {
        let qi = self.qsa_index[l].unwrap();
        let (n, pos0) = (sq.n, sq.pos0);
        let (_, ck, _, tbl, _) = self.qsa_ptrs_at(qi, sq.lane);
        let iq_row = (4 * 128 * if self.opts.ix_fp8 { 1 } else { 2 }) as u64;
        let iqo = pf.iq.device_ptr() + sq.row0 as u64 * iq_row;
        let (scp, sst, mw) = (pf.scores.device_ptr(), pf.score_stride as i32, pf.mask_words as i32);
        let mp = pf.mask.device_ptr() + (sq.row0 * pf.mask_words * 4) as u64;
        let to = to.min(n);
        unsafe {
            Prof::mark(prof, self, "qsa select")?;
            let mut r0 = from;
            while r0 < to {
                let rows = SCORE_ROWS.min(n - r0);
                let vis_blk = (pos0 + r0 + rows) / 4;
                if vis_blk > crate::QSA_TOPK {
                    let (iqb, tb, pb, mb) = (iqo + r0 as u64 * iq_row, rows as i32, (pos0 + r0) as i32, mp + (r0 * pf.mask_words * 4) as u64);
                    self.stream.launch(
                        &pf.k.pf_score,
                        &self.pf_cfg((rows.div_ceil(16) as u32, vis_blk.div_ceil(128) as u32, 1), 256, dgx_kernels::QSA_PF_SCORE_SMEM),
                        &mut args![iqb, tb, pb, tbl, ck, scp, sst],
                    )?;
                    self.stream.launch(&pf.k.pf_topk, &self.pf_cfg((rows as u32, 1, 1), 256, pf.k.pf_topk_smem), &mut args![scp, sst, tb, pb, mb, mw])?;
                    if let (Some(k), Some(chk)) = (&pf.k.pf_topk_sb_check, &pf.mask_check) {
                        let cp = chk.device_ptr();
                        self.stream.launch(k, &self.pf_cfg((rows as u32, 1, 1), 256, self.kernels.pf_topk_sb_smem), &mut args![scp, sst, tb, pb, cp, mw])?;
                        self.pf_topk_compare(pf, pos0 + r0, rows, sq.row0 + r0, l)?;
                    }
                    if let Some(d) = score_dump() {
                        d.rows(self, pf, l, pos0 + r0, rows, sq.row0 + r0)?;
                    }
                }
                r0 += rows;
            }
        }
        Ok(())
    }

    /// Attention of all of one sequence's rows into core, over the masks its selection wrote.
    unsafe fn qsa_attend_seq(&self, pf: &Prefill, sq: &Seq, l: usize, prof: &mut Option<Prof>) -> Result<()> {
        let qi = self.qsa_index[l].unwrap();
        let (n, pos0) = (sq.n, sq.pos0);
        let (kv, _, _, tbl, _) = self.qsa_ptrs_at(qi, sq.lane);
        let (proj, stride) = (ptr16(&pf.proj, sq.row0 * QSA_PROJ), QSA_PROJ as i32);
        let (ks, vs) = (1f32, 1f32);
        let qo = ptr16(&pf.q, sq.row0 * dgx_shapes::NQ * dgx_shapes::HEAD_DIM);
        let mw = pf.mask_words as i32;
        let mp = pf.mask.device_ptr() + (sq.row0 * pf.mask_words * 4) as u64;
        let (tt, p0) = (n as i32, pos0 as i32);
        let core = ptr16(&pf.core, sq.row0 * CORE);
        unsafe {
            Prof::mark(prof, self, "qsa attend")?;
            self.stream.launch(
                &pf.k.pf_attend,
                &self.pf_cfg((n.div_ceil(pf.k.attend_rows) as u32, crate::NKV_GRID, 1), 256, pf.k.attend_smem),
                &mut args![qo, proj, stride, tt, p0, tbl, kv, mp, mw, ks, vs, core],
            )?;
        }
        Ok(())
    }

    /// PLE for all n rows (the round submitted at the start of the pass): join the
    /// round, gather, key/value projection, gate, conv into X, commit each
    /// sequence's history (its lane's slot of the history buffer).
    unsafe fn prefill_ple(&self, pf: &Prefill, n: usize, seqs: &[Seq], l: usize) -> Result<()> {
        let p = format!("L{l}.ple");
        let (cache, slots, e8) = (self.ple.cache_ptr(), self.ple.slots_ptr(), pf.e8.device_ptr());
        let (tab, nr) = (self.ple.table_ptr(), (n * dgx_shapes::NGRAM_HEADS) as u32);
        let (scale, w, key, value, rows) = (self.ple_scale, self.w(&format!("{p}.kv")), pf.key.device_ptr(), pf.value.device_ptr(), n as i32);
        let (xp, nk, nq, nc) = (pf.x.device_ptr(), self.w(&format!("{p}.norm_key")), self.w(&format!("{p}.norm_query")), self.w(&format!("{p}.norm_conv")));
        let (gated, normed, eps) = (pf.gated.device_ptr(), pf.normed.device_ptr(), EPS);
        let (hist, cw) = (self.hist_ptr_at(0), self.w(&format!("{p}.conv_w")));
        let (ps, k) = (pf.ple_seq.device_ptr(), seqs.len());
        let (row_seq, srs, slot, commit) = (ps, ps + (n * 4) as u64, ps + ((n + k) * 4) as u64, ps + ((n + 2 * k) * 4) as u64);
        unsafe {
            if !self.spec {
                self.ple.wait_round(&self.stream)?;
            }
            let nv = self.ple.nvfp4();
            // One uint4 per thread over 16 heads x 96-byte (NVFP4), 160-byte (FP8), 128-byte (FP8, Qwen4) or 256-byte (BF16, Qwen4) rows.
            // Qwen4 NVFP4 rows are BF16 tokens after the gather, which takes the table's scale (as in ple_layer_at).
            let no_nv = || Error::Other("the NVFP4 PLE kernels are not in this build's module".into());
            let no_f8 = || Error::Other("the Qwen4 FP8-row PLE kernels are not in this build's module".into());
            let nv4 = self.ple.nvfp4_at_qwen4();
            let (gather, gather_threads, kv) = if nv4 {
                (self.k.ple_gather_nv_bf16.as_ref().ok_or_else(no_nv)?, crate::PLE_GATHER_THREADS, &pf.k.ple_kv)
            } else if nv {
                (
                    self.k.ple_gather_nv.as_ref().ok_or_else(no_nv)?,
                    crate::PLE_NV_GATHER_THREADS,
                    pf.k.ple_kv_nv.as_ref().ok_or_else(no_nv)?,
                )
            } else if self.ple.fp8_at_qwen4() {
                (
                    self.k.ple_gather_f8.as_ref().ok_or_else(no_f8)?,
                    crate::PLE_F8_GATHER_THREADS,
                    pf.k.ple_kv_f8.as_ref().ok_or_else(no_f8)?,
                )
            } else {
                (&self.k.ple_gather, crate::PLE_GATHER_THREADS, &pf.k.ple_kv)
            };
            let gcfg = self.pf_cfg((n as u32, 1, 1), gather_threads, 0);
            if nv4 {
                self.stream.launch(gather, &gcfg, &mut args![cache, slots, e8, scale])?;
            } else {
                self.stream.launch(gather, &gcfg, &mut args![cache, slots, e8])?;
            }
            self.stream.launch(&self.k.ple_round_done, &self.pf_cfg((1, 1, 1), 32, 0), &mut args![tab, nr])?;
            // y: (C + H) / 16 output tiles over 8 tiles per CTA (ple_prefill.cu OUT_TILES): 100 for Qwen3.8, 80 for Qwen4.
            // Qwen4: the row scales of the per-channel FP8 [key; value] projections last (0 = none).
            let (q4, rs) = (dgx_shapes::IS_QWEN4, self.rs(&format!("{p}.kv")));
            dgx_gpu::launch_plus!(self.stream, kv,
                &self.pf_cfg((n.div_ceil(256) as u32, ((XW + HID) / 128) as u32, 1), 256, dgx_kernels::PLE_PF_KV_SMEM), q4, rs;
                e8, scale, rows, w, key, value)?;
            self.stream.launch(&self.k.ple_gate, &self.pf_cfg((n as u32, dgx_shapes::HC as u32, 1), 256, 0), &mut args![key, value, xp, nk, nq, nc, gated, normed, eps])?;
            self.stream.launch(
                &self.k.ple_conv,
                &self.pf_cfg((n as u32, (XW / 512) as u32, 1), 256, 0),
                &mut args![normed, gated, hist, cw, row_seq, srs, slot, xp],
            )?;
            self.stream.launch(&self.k.ple_commit, &self.pf_cfg((k as u32, (XW / 512) as u32, 1), 256, 0), &mut args![normed, srs, slot, commit, hist])?;
            for s in seqs.iter().filter(|s| s.snaps > 0) {
                // The history at each boundary: the 9 normed rows before it, oldest first.
                let src = ptr16(&pf.normed, s.row0 * XW);
                self.snap_rows(pf, s.snaps, s.pos0, s.slots(pf), src, XW, 0, XW, 9, 0, self.st.snap_hist.device_ptr(), HIST)?;
            }
        }
        Ok(())
    }

    /// fwd_snap_rows: for each of a sequence's `snaps` boundaries (its slot list at
    /// `slot`, its row 0 at `src` and position `pos0`), copies the `rows` rows before
    /// it (columns col0..col0 + width of `src`, row stride `ld`) to
    /// `dst + slot * dst_stride`, at position % ring_mod (ring_mod > 0) or in order.
    #[allow(clippy::too_many_arguments)]
    unsafe fn snap_rows(&self, pf: &Prefill, snaps: usize, pos0: usize, slot: CUdeviceptr, src: CUdeviceptr, ld: usize, col0: usize, width: usize, rows: usize, ring_mod: usize, dst: CUdeviceptr, dst_stride: usize) -> Result<()> {
        let (ld, col0, width, p0, se) = (ld as i32, col0 as i32, width as i32, pos0 as i32, SNAP_EVERY as i32);
        let (nr, rm, ds) = (rows as i32, ring_mod as i32, dst_stride as i64);
        unsafe { self.stream.launch(&pf.k.snap_rows, &self.pf_cfg((snaps as u32, rows as u32, 1), 128, 0), &mut args![src, ld, col0, width, p0, se, slot, nr, rm, dst, ds])? };
        Ok(())
    }
}
