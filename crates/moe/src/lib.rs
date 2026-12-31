//! Host side of the MoE kernels in `kernels/moe.cu`: weight packing from the
//! checkpoint, scratch buffers, launches, and plan readback.
//!
//! One MoE block is two launches on one stream, both graph-capturable:
//! [`MoeScratch::route`] (router, top-10, plan) and [`MoeScratch::experts`]
//! (all planned experts plus the shared expert). The weight layouts are
//! documented at the top of `kernels/moe.cu`.

use std::ffi::CStr;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Function, LaunchConfig, Module, Stream, args, sys::CUdeviceptr};
use dgx_model::CheckpointIndex;

pub const HIDDEN: usize = dgx_shapes::HIDDEN;
pub const INTER: usize = dgx_shapes::INTER;
pub const NUM_EXPERTS: usize = dgx_shapes::NEXP;
pub const TOP_K: usize = dgx_shapes::TOPK;
/// Ranks per row in the plan: TOP_K routed plus the shared expert (rank TOP_K).
pub const RANKS: usize = TOP_K + 1;
// moe.cu: the shared expert is laid out like a routed one, and its slices need whole 128-K tiles.
const _: () = assert!(dgx_shapes::SHARED_INTER == INTER && HIDDEN % 128 == 0 && INTER % 128 == 0);
/// Gate-up slices (16 intermediate values each; MOE_A_UNITS in moe.cu) and down slices (32 output rows each;
/// MOE_B_UNITS). Qwen3.8: 40 and 80.
pub const A_UNITS: usize = INTER / 16;
pub const B_UNITS: usize = HIDDEN / 32;
/// 128 x 128 block scales of one shared-expert matrix (`moe_fp8_block_scales`): Qwen3.8 5 x 20 = 100, Qwen4 4 x 16 = 64.
pub const SHARED_SCALE_BLOCKS: usize = (INTER / 128) * (HIDDEN / 128);
/// Row scales of one per-channel FP8 T8 expert (Qwen4 shared or MTP routed): gate rows, up rows, down rows, f32
/// (moe.cu MOE_RS_STRIDE).
pub const T8_RS_FLOATS: usize = 2 * INTER + HIDDEN;
/// K tiles of a gate-up slice (input HIDDEN) and of a down slice (input INTER): 128 K per T4 (NVFP4) tile and
/// 64 per T8 (FP8) tile (MOE_KT4_GU, MOE_KT4_DN, MOE_KT8_GU, MOE_KT8_DN in moe.cu). Qwen3.8: 20, 5, 40, 10.
pub(crate) const KT4_GU: usize = HIDDEN / 128;
pub(crate) const KT4_DN: usize = INTER / 128;
pub(crate) const KT8_GU: usize = HIDDEN / 64;
pub(crate) const KT8_DN: usize = INTER / 64;
/// Router outputs: NUM_EXPERTS experts plus the shared-expert gate.
pub const ROUTER_OUT: usize = NUM_EXPERTS + 1;
/// Most rows one `moe_experts` / `moe_experts_t8` launch takes (MOE_MAX_ROWS
/// in moe.cu). Launches of up to this many rows use these kernels.
pub const NARROW_EXPERT_ROWS: usize = 32;
/// Most rows one expert launch takes: above [`NARROW_EXPERT_ROWS`] the
/// `*_w64` instances run (MOE_MAX_ROWS_WIDE in moe.cu). Each row's output is
/// bit-identical to running it in a launch of at most 32 rows.
pub const MAX_EXPERT_ROWS: usize = 64;
/// Most rows `moe_route` and `moe_plan_from_topk` take.
pub const MAX_ROUTE_ROWS: usize = 2048;
/// `item_expert` value of the shared expert (always item 0).
pub const SHARED_ITEM: i32 = NUM_EXPERTS as i32;

const MAX_ITEMS: usize = NUM_EXPERTS + 1;
const MAX_MEMBERS: usize = MAX_ROUTE_ROWS * RANKS;
/// Router outputs per `moe_route` block (MOE_ROUTE_NB in moe.cu).
// shapes.def T_MOE_ROUTE_NB: ROUTE_NB x 48 blocks >= ROUTER_OUT and ROUTE_NB <= 16.
// Qwen3.8: ceil(513 / 48) = 11. Qwen4: ceil(257 / 48) = 6.
const ROUTE_NB: u32 = dgx_shapes::T_MOE_ROUTE_NB as u32;
const _: () = assert!(ROUTE_NB as usize * 48 >= ROUTER_OUT && ROUTE_NB <= 16, "moe_route: ROUTE_NB covers the router outputs");
/// BF16 row stride of `moe_route`'s shared-memory rows: HIDDEN plus 64 bytes of padding (MOE_ROUTE_SROW).
const ROUTE_SROW: u32 = (HIDDEN + 32) as u32;
/// Dynamic shared memory of `moe_route` (MOE_ROUTE_SMEM in moe.cu): (11 + 4) * 2592 * 2 = 77760 for
/// Qwen3.8, (6 + 4) * 2080 * 2 = 41600 for Qwen4.
const ROUTE_SMEM: u32 = (ROUTE_NB + 4) * ROUTE_SROW * 2;
const _: () = assert!(dgx_shapes::IS_MUSE || ROUTE_SMEM == if dgx_shapes::IS_QWEN4 { 41600 } else { 77760 }, "moe_route shared memory mirror");

/// `moe_route`'s dynamic shared memory for `rows` rows: the router rows plus
/// min(4, rows) staged activation rows.
fn route_smem(rows: usize) -> u32 {
    (ROUTE_NB + rows.min(4) as u32) * ROUTE_SROW * 2
}
/// A logits row: ROUTER_OUT floats rounded up to 8 (MOE_LOGIT_STRIDE in moe.cu; 520 for Qwen3.8).
const LOGIT_STRIDE: usize = ROUTER_OUT.div_ceil(8) * 8;

/// Packed bytes of one routed expert (gate-up then down); equal to the
/// checkpoint's NVFP4 weight and block-scale bytes.
pub const EXPERT_BYTES: usize = EXPERT_GU_BYTES + B_UNITS * KT4_DN * 144 * 16;
pub const EXPERT_GU_BYTES: usize = A_UNITS * KT4_GU * 144 * 16;
/// Packed bytes of the FP8 shared expert (gate-up then down).
pub const SHARED_BYTES: usize = SHARED_GU_BYTES + B_UNITS * KT8_DN * 129 * 16;
pub const SHARED_GU_BYTES: usize = A_UNITS * KT8_GU * 129 * 16;

// MoePlan and MoeSync, as int32 offsets; `layout_matches_device` checks them.
const PLAN_HDR: usize = 4;
const PLAN_ITEM_EXPERT: usize = PLAN_HDR;
const PLAN_ITEM_START: usize = PLAN_ITEM_EXPERT + MAX_ITEMS;
const PLAN_ITEM_COUNT: usize = PLAN_ITEM_START + MAX_ITEMS;
const PLAN_TOPK_ID: usize = PLAN_ITEM_COUNT + MAX_ITEMS + 3;
const PLAN_TOPK_W: usize = PLAN_TOPK_ID + MAX_ROUTE_ROWS * TOP_K;
const PLAN_SHARED_W: usize = PLAN_TOPK_W + MAX_ROUTE_ROWS * TOP_K;
const PLAN_MEMBER_ROW: usize = PLAN_SHARED_W + MAX_ROUTE_ROWS;
const PLAN_MEMBER_RANK: usize = PLAN_MEMBER_ROW + MAX_MEMBERS;
const PLAN_WORDS: usize = PLAN_MEMBER_RANK + MAX_MEMBERS;
const SYNC_READY: usize = 128;
const SYNC_SLICE_DONE: usize = SYNC_READY + MAX_ITEMS + 3 + 32 + 64;
const SYNC_HANDOFF: usize = SYNC_SLICE_DONE + B_UNITS;
/// Top-k hand-off copies (u64 words, 48 copies): ho_id, ho_w [48][32 * 10] and
/// ho_sw [48][32] for rows 0..31, then the same for rows 32..63.
const HANDOFF_WORDS: usize = 2 * 48 * (2 * MAX_EXPERT_ROWS * TOP_K + MAX_EXPERT_ROWS);
const SYNC_HANDOFF_HI: usize = SYNC_HANDOFF + 2 * 48 * (2 * NARROW_EXPERT_ROWS * TOP_K + NARROW_EXPERT_ROWS);
/// MOE_A_SPLIT in moe.cu.
const A_SPLIT: usize = 2;
/// shp scratch of an expert instance for `r` rows (MOE_SHP_TOTAL_R in moe.cu):
/// shared gate-up partials [4][40][r][32], routed gate-up K-half partials
/// [r * 10 members][40][A_SPLIT][32], then one counter and one flag per
/// (routed item, slice). The `*_w64` instances get their own region after
/// the 32-row one, so neither instance's counters overlap the other's
/// partials.
const fn shp_floats(r: usize) -> usize {
    4 * A_UNITS * r * 32 + r * TOP_K * A_UNITS * A_SPLIT * 32 + 2 * (r * TOP_K) * A_UNITS
}
const SYNC_WORDS: usize = SYNC_HANDOFF + HANDOFF_WORDS;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Gpu(#[from] dgx_gpu::Error),
    #[error(transparent)]
    Index(#[from] dgx_model::index::IndexError),
    #[error("{0}: {1}")]
    Io(String, std::io::Error),
    #[error("tensor {0}: expected {1} bytes, found {2}")]
    Shape(String, usize, u64),
    #[error("{0}: {1}")]
    Scale(String, String),
    /// An invalid setting value (the message names the variable and the value).
    #[error("{0}")]
    Setting(String),
}

pub type Result<T> = std::result::Result<T, Error>;

pub mod prefill;

pub mod names {
    use std::ffi::CStr;
    pub const ROUTE: &CStr = c"moe_route";
    pub const PLAN_FROM_TOPK: &CStr = c"moe_plan_from_topk";
    pub const EXPERTS: &CStr = c"moe_experts";
    pub const EXPERTS_T8: &CStr = c"moe_experts_t8";
    pub const EXPERTS_W64: &CStr = c"moe_experts_w64";
    pub const EXPERTS_T8_W64: &CStr = c"moe_experts_t8_w64";
    pub const PACK_NVFP4: &CStr = c"moe_pack_nvfp4";
    pub const FP8_BLOCK_SCALES: &CStr = c"moe_fp8_block_scales";
    pub const FP8_BLOCK_SCALES_POW2: &CStr = c"moe_fp8_block_scales_pow2";
    pub const PACK_FP8: &CStr = c"moe_pack_fp8";
    pub const LAYOUT: &CStr = c"moe_layout";
    /// bf16 dense mode: T16 (BF16) shared expert, NVFP4 routed experts.
    pub const EXPERTS_W16: &CStr = c"moe_experts_w16";
    pub const EXPERTS_W16_W64: &CStr = c"moe_experts_w16_w64";
    /// bf16 dense mode: T16 shared and routed experts (the MTP head's).
    pub const EXPERTS_T16: &CStr = c"moe_experts_t16";
    pub const EXPERTS_T16_W64: &CStr = c"moe_experts_t16_w64";
    pub const PACK_BF16: &CStr = c"moe_pack_bf16";
}

/// Bytes of one expert in the T16 (BF16) layout: gate-up [`INTER`] / 16 slices x HIDDEN / 32 tiles, then down
/// HIDDEN / 32 slices x [`INTER`] / 32 tiles, 2048 bytes per tile (kernels/moe.cu, MOE_SH16_GU_U4 + MOE_SH16_DN_U4):
/// exactly the expert's BF16 weights, 3 x HIDDEN x INTER x 2 bytes.
pub const SHARED16_BYTES: usize = 3 * HIDDEN * INTER * 2;

/// The host's T16 layout of one expert (kernels/moe.cu `moe_pack_bf16`): gate-up then down, [`SHARED16_BYTES`]
/// bytes. `g` and `u` are the BF16 bit patterns of gate and up, [INTER][HIDDEN] row-major; `d` of down,
/// [HIDDEN][INTER]. The host reference of the family 5 kernel test and of the bf16 pack check (pack_verify_bf16).
pub fn host_t16(g: &[u16], u: &[u16], d: &[u16]) -> Vec<u8> {
    assert!(g.len() == INTER * HIDDEN && u.len() == INTER * HIDDEN && d.len() == HIDDEN * INTER, "host_t16 shapes");
    let mut out = Vec::with_capacity(SHARED16_BYTES);
    let mut part = |lo: &[u16], hi: Option<&[u16]>, slices: usize, k: usize| {
        for s in 0..slices {
            for kt in 0..k / 32 {
                for idx in 0..128 {
                    let (j, l) = (idx / 32, idx % 32);
                    let r = 8 * j + (l >> 2);
                    let row: &[u16] = match hi {
                        Some(hi) => &(if r < 16 { lo } else { hi })[(16 * s + (r & 15)) * k..][..k],
                        None => &lo[(32 * s + r) * k..][..k],
                    };
                    for v in &row[kt * 32 + 8 * (l & 3)..][..8] {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
    };
    part(g, Some(u), INTER / 16, HIDDEN);
    part(d, None, HIDDEN / 32, INTER);
    assert_eq!(out.len(), SHARED16_BYTES);
    out
}

/// The bf16 dense mode's expert kernels: [`MoeKernels`]' four instances with a T16 shared expert, and the T16
/// pack. Loaded separately, so an FP8 engine needs none of them.
pub struct MoeKernels16 {
    /// NVFP4 routed experts, T16 shared expert: up to 32 rows, and 33 to [`MAX_EXPERT_ROWS`].
    pub experts_w16: Function,
    pub experts_w16_w64: Function,
    /// T16 routed and shared experts (the MTP head's).
    pub experts_t16: Function,
    pub experts_t16_w64: Function,
    pack_bf16: Function,
}

impl MoeKernels16 {
    pub fn load(module: &Arc<Module>) -> Result<Self> {
        let f = |n: &CStr| module.function(n);
        let k = Self {
            experts_w16: f(names::EXPERTS_W16)?,
            experts_w16_w64: f(names::EXPERTS_W16_W64)?,
            experts_t16: f(names::EXPERTS_T16)?,
            experts_t16_w64: f(names::EXPERTS_T16_W64)?,
            pack_bf16: f(names::PACK_BF16)?,
        };
        // The same shared-memory carveout as MoeKernels::load gives the FP8 instances (moe_route must fit beside them).
        for func in [&k.experts_w16, &k.experts_w16_w64, &k.experts_t16, &k.experts_t16_w64] {
            // SAFETY: valid function handle; a plain attribute write.
            let r = unsafe {
                dgx_gpu::sys::cuFuncSetAttribute(
                    func.raw(),
                    dgx_gpu::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                )
            };
            assert_eq!(r, dgx_gpu::sys::CUresult::CUDA_SUCCESS, "cuFuncSetAttribute(carveout)");
        }
        Ok(k)
    }

    /// The instance for `rows` rows: `t16` picks T16 routed experts, more than 32 rows the 64-row instance.
    pub fn experts_for(&self, t16: bool, rows: usize) -> &Function {
        self.experts_named(t16, rows).0
    }

    /// [`experts_for`](Self::experts_for) with the name the instance was loaded from (the dispatch log's).
    pub fn experts_named(&self, t16: bool, rows: usize) -> (&Function, &'static CStr) {
        match (t16, rows > NARROW_EXPERT_ROWS) {
            (false, false) => (&self.experts_w16, names::EXPERTS_W16),
            (false, true) => (&self.experts_w16_w64, names::EXPERTS_W16_W64),
            (true, false) => (&self.experts_t16, names::EXPERTS_T16),
            (true, true) => (&self.experts_t16_w64, names::EXPERTS_T16_W64),
        }
    }

    /// Packs one expert's BF16 weights (gate [INTER][HIDDEN], up [INTER][HIDDEN], down [HIDDEN][INTER], device
    /// pointers) into the T16 layout at `dst` ([`SHARED16_BYTES`]).
    ///
    /// # Safety
    /// The pointers must hold those shapes and `dst` [`SHARED16_BYTES`] bytes, valid until the kernels complete.
    pub unsafe fn pack_expert(&self, stream: &Stream, dst: CUdeviceptr, gate: CUdeviceptr, up: CUdeviceptr, down: CUdeviceptr) -> Result<()> {
        let gu_bytes = (INTER / 16) * (HIDDEN / 32) * 2048;
        let launch = |dst: CUdeviceptr, lo: CUdeviceptr, hi: CUdeviceptr, slices: usize, k: usize| -> Result<()> {
            let total = slices * (k / 32) * 128;
            let cfg = LaunchConfig::linear(total.div_ceil(256) as u32, 256);
            let (s, kk) = (slices as i32, k as i32);
            unsafe { stream.launch(&self.pack_bf16, &cfg, &mut args![dst, lo, hi, s, kk])? };
            Ok(())
        };
        launch(dst, gate, up, INTER / 16, HIDDEN)?;
        launch(dst + gu_bytes as u64, down, 0, HIDDEN / 32, INTER)
    }
}

pub struct MoeKernels {
    pub route: Function,
    pub plan_from_topk: Function,
    pub experts: Function,
    /// `moe_experts` with FP8 T8 routed experts (the MTP head's).
    pub experts_t8: Function,
    /// `moe_experts` and `moe_experts_t8` for 33 to [`MAX_EXPERT_ROWS`] rows.
    pub experts_w64: Function,
    pub experts_t8_w64: Function,
    pack_nvfp4: Function,
    fp8_block_scales: Function,
    pack_fp8: Function,
    layout: Function,
    /// Blocks for `moe_experts`; a multiple of 48 (blocks b and b + 48 share
    /// top-k hand-off copy b).
    pub expert_blocks: u32,
    /// Threads per `moe_experts` block, a multiple of 32, at most 256 (the
    /// kernel's register cap allows no more).
    pub expert_threads: u32,
    /// Blocks and threads of `moe_experts` for one row. A one-row moe_route
    /// takes less shared memory (see `route_smem`), so two 128-thread
    /// blocks fit beside it on each SM; smaller blocks leave the SMs sooner
    /// at the end of a layer and let the next layer's blocks start earlier.
    pub one_row_blocks: u32,
    pub one_row_threads: u32,
    /// The bf16 dense mode's expert kernels ([`with_bf16`](Self::with_bf16)): when set, every experts launch
    /// (`experts`, `experts_raw`, `experts_raw_t8`, `experts_raw_rs`) runs [`MoeKernels16::experts_for`]`(t8, rows)`
    /// in place of the FP8 instance: `moe_experts_w16` (NVFP4 routed, T16 shared) or, where the FP8 path runs the T8
    /// kernel (the MTP head), `moe_experts_t16`. None (the default) keeps the FP8 kernels.
    pub w16: Option<MoeKernels16>,
}

impl MoeKernels {
    /// These kernels with the bf16 dense mode's expert kernels selected ([`w16`](Self::w16)), for a pack whose shared
    /// experts and MTP experts are T16 (`dgx_loader::Manifest::dense_bf16`).
    pub fn with_bf16(mut self, module: &Arc<Module>) -> Result<Self> {
        self.w16 = Some(MoeKernels16::load(module)?);
        Ok(self)
    }

    pub fn load(module: &Arc<Module>) -> Result<Self> {
        let f = |n: &CStr| module.function(n);
        let route = f(names::ROUTE)?;
        route.set_max_dynamic_shared_mem(ROUTE_SMEM)?;
        let experts = f(names::EXPERTS)?;
        let experts_t8 = f(names::EXPERTS_T8)?;
        let experts_w64 = f(names::EXPERTS_W64)?;
        let experts_t8_w64 = f(names::EXPERTS_T8_W64)?;
        // A moe_experts block holds its plan in static shared memory (15.5 KB
        // for 32 rows, 18 KB for the 64-row instances), and a moe_route block
        // (73 KB) must fit beside it under PDL: keep the SM configured for
        // maximum shared memory while either runs.
        for func in [&route, &experts, &experts_t8, &experts_w64, &experts_t8_w64] {
            // SAFETY: valid function handle; a plain attribute write.
            let r = unsafe {
                dgx_gpu::sys::cuFuncSetAttribute(
                    func.raw(),
                    dgx_gpu::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                )
            };
            assert_eq!(r, dgx_gpu::sys::CUresult::CUDA_SUCCESS, "cuFuncSetAttribute(carveout)");
        }
        Ok(Self {
            route,
            plan_from_topk: f(names::PLAN_FROM_TOPK)?,
            experts,
            experts_t8,
            experts_w64,
            experts_t8_w64,
            pack_nvfp4: f(names::PACK_NVFP4)?,
            fp8_block_scales: f(names::FP8_BLOCK_SCALES)?,
            pack_fp8: f(names::PACK_FP8)?,
            layout: f(names::LAYOUT)?,
            expert_blocks: 48,
            expert_threads: 256,
            one_row_blocks: 96,
            one_row_threads: 128,
            w16: None,
        })
    }

    /// True if the device structs match this crate's offsets.
    pub fn layout_matches_device(&self, ctx: &Arc<Context>, stream: &Stream) -> Result<bool> {
        let out = DeviceBuffer::<i32>::alloc(ctx, 11)?;
        let p = out.device_ptr();
        unsafe { stream.launch(&self.layout, &LaunchConfig::linear(1, 1), &mut args![p])? };
        stream.synchronize()?;
        let v = out.to_vec()?;
        let want = [
            PLAN_WORDS * 4,
            PLAN_TOPK_ID * 4,
            PLAN_MEMBER_ROW * 4,
            SYNC_WORDS * 4,
            SYNC_READY * 4,
            SYNC_SLICE_DONE * 4,
            SYNC_HANDOFF * 4,
            SYNC_HANDOFF_HI * 4,
            shp_floats(NARROW_EXPERT_ROWS),
            shp_floats(MAX_EXPERT_ROWS),
            MAX_EXPERT_ROWS,
        ];
        Ok(v.iter().zip(want).all(|(&a, b)| a as usize == b))
    }
}

/// One layer's MoE weights in engine layout.
pub struct MoeLayer {
    /// Router [512][2560] BF16, then the shared-expert gate as row 512.
    pub router: DeviceBuffer<u16>,
    /// 512 packed NVFP4 experts, [`EXPERT_BYTES`] each.
    pub experts: DeviceBuffer<u8>,
    /// weight_scale_2 per expert: gate, up, down.
    pub scale2: DeviceBuffer<f32>,
    /// The shared expert, packed FP8 with 128x128 block scales.
    pub shared: DeviceBuffer<u8>,
    /// Activation input_scale of gate/up and of down (the checkpoint has one
    /// value per layer for all experts); W4A4 prefill quantises with 1/x.
    pub input_scale_gu: f32,
    pub input_scale_dn: f32,
}

/// One layer's MoE weights as device pointers (e.g. into a packed weight
/// file's regions), in the layouts [`MoeLayer`] holds.
#[derive(Debug, Clone, Copy)]
pub struct MoeLayerRef {
    /// [`ROUTER_OUT`] x 2560 BF16, shared-expert gate last.
    pub router: CUdeviceptr,
    /// 512 packed NVFP4 experts, [`EXPERT_BYTES`] each.
    pub experts: CUdeviceptr,
    /// weight_scale_2 per expert: gate, up, down (f32).
    pub scale2: CUdeviceptr,
    /// Packed FP8 shared expert ([`SHARED_BYTES`]).
    pub shared: CUdeviceptr,
    /// Checkpoint `...mlp.experts.0.gate_proj.input_scale` (same for every
    /// expert and for up_proj) and `...mlp.experts.0.down_proj.input_scale`.
    pub input_scale_gu: f32,
    pub input_scale_dn: f32,
    /// Option B: [`NUM_EXPERTS`] f32 down-projection scales, one per expert ([`input_scales_dn_e`]); when set,
    /// the prefill experts run moe_pf_gu_e / moe_pf_dn_e and `input_scale_dn` is unused.
    pub input_scale_dn_e: Option<CUdeviceptr>,
}

impl MoeLayer {
    pub fn as_ref(&self) -> MoeLayerRef {
        MoeLayerRef {
            router: self.router.device_ptr(),
            experts: self.experts.device_ptr(),
            scale2: self.scale2.device_ptr(),
            shared: self.shared.device_ptr(),
            input_scale_gu: self.input_scale_gu,
            input_scale_dn: self.input_scale_dn,
            input_scale_dn_e: None,
        }
    }
}

/// How a checkpoint stores the routed experts' activation scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputScaleFormat {
    /// ModelOpt (Qwen3.8 NVFP4): `experts.0.{gate,down}_proj.input_scale`, one value per layer shared by every
    /// expert, amax / (448 x 6).
    ModelOpt,
    /// compressed-tensors (RedHatAI Qwen4 NVFP4): `experts.E.{gate,up,down}_proj.input_global_scale` per expert,
    /// the reciprocal convention, (448 x 6) / amax.
    CompressedTensors,
}

/// The activation-scale format of `layer`'s routed experts: ModelOpt when `experts.0.gate_proj.input_scale`
/// exists, else compressed-tensors.
pub fn input_scale_format(index: &CheckpointIndex, layer: usize) -> InputScaleFormat {
    let pre = format!("model.language_model.layers.{layer}.mlp.experts.0.");
    if index.get(&format!("{pre}gate_proj.input_scale")).is_some() { InputScaleFormat::ModelOpt } else { InputScaleFormat::CompressedTensors }
}

/// Every checkpoint tensor [`input_scales`] reads for `layer`, in its format.
pub fn input_scale_names(index: &CheckpointIndex, layer: usize) -> Vec<String> {
    let pre = format!("model.language_model.layers.{layer}.mlp.experts.");
    match input_scale_format(index, layer) {
        InputScaleFormat::ModelOpt => vec![format!("{pre}0.gate_proj.input_scale"), format!("{pre}0.down_proj.input_scale")],
        InputScaleFormat::CompressedTensors => (0..NUM_EXPERTS)
            .flat_map(|e| ["gate", "up", "down"].map(|p| format!("{pre}{e}.{p}_proj.input_global_scale")))
            .collect(),
    }
}

/// compressed-tensors only: every expert's down_proj `input_global_scale` of `layer` (empty for ModelOpt), to
/// report how far the one per-layer down scale of [`input_scales`] is from each expert's own.
pub fn down_input_global_scales(index: &CheckpointIndex, layer: usize) -> Result<Vec<f32>> {
    if input_scale_format(index, layer) == InputScaleFormat::ModelOpt {
        return Ok(Vec::new());
    }
    let pre = format!("model.language_model.layers.{layer}.mlp.experts.");
    (0..NUM_EXPERTS).map(|e| read_f32(index, &format!("{pre}{e}.down_proj.input_global_scale"))).collect()
}

/// Reads the two activation input scales of `layer` (W4A4 prefill), in ModelOpt's convention (amax / 2688).
///
/// compressed-tensors stores one reciprocal scale per expert and projection. Gate and up must hold one value
/// for the whole layer (else an error); it becomes 1 / value. Down varies per expert, but the engine takes one
/// static down scale per layer (it quantises the SwiGLU output with it, without a per-row floor), so the layer
/// gets the largest per-expert scale, 1 / min(value): no expert's activations clip, and experts with a smaller
/// range get coarser E4M3 block scales.
pub fn input_scales(index: &CheckpointIndex, layer: usize) -> Result<(f32, f32)> {
    let pre = format!("model.language_model.layers.{layer}.mlp.experts.");
    let (gu, dn) = match input_scale_format(index, layer) {
        InputScaleFormat::ModelOpt => {
            (read_f32(index, &format!("{pre}0.gate_proj.input_scale"))?, read_f32(index, &format!("{pre}0.down_proj.input_scale"))?)
        }
        InputScaleFormat::CompressedTensors => {
            let g0 = read_f32(index, &format!("{pre}0.gate_proj.input_global_scale"))?;
            let mut dn_min = f32::INFINITY;
            for e in 0..NUM_EXPERTS {
                for p in ["gate", "up"] {
                    let name = format!("{pre}{e}.{p}_proj.input_global_scale");
                    let v = read_f32(index, &name)?;
                    if v.to_bits() != g0.to_bits() {
                        return Err(Error::Scale(name, format!("{v}, but expert 0's gate_proj has {g0}: one gate/up scale per layer is required")));
                    }
                }
                dn_min = dn_min.min(read_f32(index, &format!("{pre}{e}.down_proj.input_global_scale"))?);
            }
            let (gu, dn) = (1.0 / g0, 1.0 / dn_min);
            // Convention check: a global scale is 2688 / amax, so above 1 for any amax below 2688; read without the
            // reciprocal (as ModelOpt's), every value seen here (gate 688, down 4.6 and up) would land above 1.
            for (what, v) in [("gate/up", gu), ("down", dn)] {
                if !(v.is_finite() && (1e-6..=1.0).contains(&v)) {
                    return Err(Error::Scale(format!("layer {layer} {what} input scale"), format!("{v} is outside [1e-6, 1]")));
                }
            }
            (gu, dn)
        }
    };
    Ok((gu, dn))
}

/// Option B: the down projection's activation scale per expert of `layer`, in ModelOpt's convention
/// (1 / `input_global_scale`), for the per-expert prefill kernels (moe_pf_gu_e / moe_pf_dn_e). `None` for
/// ModelOpt checkpoints: they keep the one per-layer scale of [`input_scales`] (Qwen3.8 unchanged, including
/// FP4-Local, whose down scales also differ per expert). Each value passes the same [1e-6, 1] convention check.
pub fn input_scales_dn_e(index: &CheckpointIndex, layer: usize) -> Result<Option<Vec<f32>>> {
    if input_scale_format(index, layer) == InputScaleFormat::ModelOpt {
        return Ok(None);
    }
    let gs = down_input_global_scales(index, layer)?;
    let v: Vec<f32> = gs.iter().map(|&g| 1.0 / g).collect();
    for (e, &x) in v.iter().enumerate() {
        if !(x.is_finite() && (1e-6..=1.0).contains(&x)) {
            return Err(Error::Scale(format!("layer {layer} expert {e} down input scale"), format!("{x} is outside [1e-6, 1]")));
        }
    }
    Ok(Some(v))
}

fn read_tensor(index: &CheckpointIndex, name: &str, bytes: usize) -> Result<Vec<u8>> {
    let t = index.get(name).ok_or_else(|| dgx_model::index::IndexError::Missing(name.into()))?;
    if t.bytes != bytes as u64 {
        return Err(Error::Shape(name.into(), bytes, t.bytes));
    }
    let path = index.shard_path(t);
    let io = |e| Error::Io(path.display().to_string(), e);
    let f = File::open(path).map_err(io)?;
    let mut buf = vec![0u8; bytes];
    f.read_exact_at(&mut buf, t.offset).map_err(io)?;
    Ok(buf)
}

fn read_f32(index: &CheckpointIndex, name: &str) -> Result<f32> {
    let b = read_tensor(index, name, 4)?;
    Ok(f32::from_le_bytes(b.try_into().unwrap()))
}

fn as_u16(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn grid_for(items: usize) -> LaunchConfig {
    LaunchConfig::linear((items.div_ceil(256) as u32).min(48 * 32), 256)
}

impl MoeLayer {
    /// Reads layer `layer`'s router, experts and shared expert from the
    /// checkpoint and packs them on the GPU. Allocates about 1.43 GB.
    pub fn from_checkpoint(
        ctx: &Arc<Context>,
        stream: &Stream,
        k: &MoeKernels,
        index: &CheckpointIndex,
        layer: usize,
    ) -> Result<Self> {
        let pre = format!("model.language_model.layers.{layer}.mlp.");
        let mut router = DeviceBuffer::<u16>::alloc(ctx, ROUTER_OUT * HIDDEN)?;
        let mut rw = as_u16(&read_tensor(index, &format!("{pre}gate.weight"), NUM_EXPERTS * HIDDEN * 2)?);
        rw.extend(as_u16(&read_tensor(index, &format!("{pre}shared_expert_gate.weight"), HIDDEN * 2)?));
        router.copy_from_host(&rw)?;

        let experts = DeviceBuffer::<u8>::alloc(ctx, NUM_EXPERTS * EXPERT_BYTES)?;
        let mut scale2 = DeviceBuffer::<f32>::alloc(ctx, NUM_EXPERTS * 3)?;
        // Staging: gate w, gate s, up w, up s, down w, down s.
        let (wb, sb) = (INTER * HIDDEN / 2, INTER * HIDDEN / 16);
        let mut stage = DeviceBuffer::<u8>::alloc(ctx, 3 * (wb + sb))?;
        let base = stage.device_ptr();
        let off = [0, wb, wb + sb, 2 * wb + sb, 2 * (wb + sb), 3 * wb + 2 * sb].map(|o| base + o as u64);
        let mut s2 = Vec::with_capacity(NUM_EXPERTS * 3);
        let mut host = vec![0u8; 3 * (wb + sb)];
        for e in 0..NUM_EXPERTS {
            let ep = format!("{pre}experts.{e}.");
            let mut at = 0;
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                for (suffix, n) in [("weight", wb), ("weight_scale", sb)] {
                    host[at..at + n].copy_from_slice(&read_tensor(index, &format!("{ep}{proj}.{suffix}"), n)?);
                    at += n;
                }
                s2.push(read_f32(index, &format!("{ep}{proj}.weight_scale_2"))?);
            }
            stream.synchronize()?;
            stage.copy_from_host(&host)?;
            let dst = experts.device_ptr() + (e * EXPERT_BYTES) as u64;
            let dst_dn = dst + EXPERT_GU_BYTES as u64;
            let null: CUdeviceptr = 0;
            let (gu_slices, dn_slices, k_gu, k_dn) = (A_UNITS as i32, B_UNITS as i32, HIDDEN as i32, INTER as i32);
            unsafe {
                stream.launch(
                    &k.pack_nvfp4,
                    &grid_for(EXPERT_GU_BYTES / 16),
                    &mut args![dst, off[0], off[1], off[2], off[3], gu_slices, k_gu],
                )?;
                stream.launch(
                    &k.pack_nvfp4,
                    &grid_for((EXPERT_BYTES - EXPERT_GU_BYTES) / 16),
                    &mut args![dst_dn, off[4], off[5], null, null, dn_slices, k_dn],
                )?;
            }
        }
        stream.synchronize()?;
        scale2.copy_from_host(&s2)?;

        let shared = DeviceBuffer::<u8>::alloc(ctx, SHARED_BYTES)?;
        let n = INTER * HIDDEN;
        let mut sw = DeviceBuffer::<u16>::alloc(ctx, 3 * n)?;
        let mut h = Vec::with_capacity(3 * n);
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            h.extend(as_u16(&read_tensor(index, &format!("{pre}shared_expert.{proj}.weight"), n * 2)?));
        }
        sw.copy_from_host(&h)?;
        // One f32 per 128 x 128 block of each of the three weights: INTER / 128 x HIDDEN / 128 (100 for Qwen3.8).
        const BLOCK_SCALES: usize = (INTER / 128) * (HIDDEN / 128);
        let scales = DeviceBuffer::<f32>::alloc(ctx, 3 * BLOCK_SCALES)?;
        let w = |i: usize| sw.device_ptr() + (i * n * 2) as u64;
        let s = |i: usize| scales.device_ptr() + (i * BLOCK_SCALES * 4) as u64;
        let (h32, i32_) = (HIDDEN as i32, INTER as i32);
        unsafe {
            for (i, (rows, cols)) in [(i32_, h32), (i32_, h32), (h32, i32_)].into_iter().enumerate() {
                let cfg = LaunchConfig { grid: ((cols / 128) as u32, (rows / 128) as u32, 1), ..LaunchConfig::linear(1, 256) };
                let (wp, sp) = (w(i), s(i));
                stream.launch(&k.fp8_block_scales, &cfg, &mut args![wp, rows, cols, sp])?;
            }
            let dst = shared.device_ptr();
            let dst_dn = dst + SHARED_GU_BYTES as u64;
            let null: CUdeviceptr = 0;
            let (w0, s0, w1, s1, w2, s2p) = (w(0), s(0), w(1), s(1), w(2), s(2));
            let (gu_slices, dn_slices) = (A_UNITS as i32, B_UNITS as i32);
            stream.launch(&k.pack_fp8, &grid_for(SHARED_GU_BYTES / 16), &mut args![dst, w0, s0, w1, s1, gu_slices, h32])?;
            stream.launch(
                &k.pack_fp8,
                &grid_for((SHARED_BYTES - SHARED_GU_BYTES) / 16),
                &mut args![dst_dn, w2, s2p, null, null, dn_slices, i32_],
            )?;
        }
        stream.synchronize()?;
        let input_scale_gu = read_f32(index, &format!("{pre}experts.0.gate_proj.input_scale"))?;
        let input_scale_dn = read_f32(index, &format!("{pre}experts.0.down_proj.input_scale"))?;
        Ok(Self { router, experts, scale2, shared, input_scale_gu, input_scale_dn })
    }
}

/// Plan and scratch buffers for one MoE stream.
pub struct MoeScratch {
    pub plan: DeviceBuffer<i32>,
    pub sync: DeviceBuffer<i32>,
    logits: DeviceBuffer<f32>,
    hbuf: DeviceBuffer<u16>,
    part: DeviceBuffer<f32>,
    /// Gate-up partials and counters: the 32-row instances' region
    /// (`shp_floats(32)`), then, if `max_expert_rows` > 32, the 64-row one.
    shp: DeviceBuffer<f32>,
    /// Expert output, [rows][2560] FP32.
    pub out: DeviceBuffer<f32>,
    max_route_rows: usize,
    /// Most rows `experts` takes: 32, or [`MAX_EXPERT_ROWS`] when
    /// `max_route_rows` > 32.
    max_expert_rows: usize,
}

/// A plan read back from the device.
#[derive(Debug, Clone)]
pub struct Plan {
    pub rows: usize,
    /// (expert id or [`SHARED_ITEM`], first member, member count)
    pub items: Vec<(i32, usize, usize)>,
    pub topk_id: Vec<i32>,
    pub topk_w: Vec<f32>,
    pub shared_w: Vec<f32>,
    /// (row, rank) per member.
    pub members: Vec<(i32, i32)>,
}

impl MoeScratch {
    /// `max_route_rows` bounds `route` and `plan_from_topk`; `experts` takes
    /// at most min(`max_route_rows`, [`MAX_EXPERT_ROWS`]) rows. The expert
    /// buffers are sized for 32 rows, or for [`MAX_EXPERT_ROWS`] when
    /// `max_route_rows` > 32.
    pub fn new(ctx: &Arc<Context>, max_route_rows: usize) -> Result<Self> {
        assert!((1..=MAX_ROUTE_ROWS).contains(&max_route_rows));
        let max_expert_rows = if max_route_rows > NARROW_EXPERT_ROWS { MAX_EXPERT_ROWS } else { NARROW_EXPERT_ROWS };
        let shp_len =
            shp_floats(NARROW_EXPERT_ROWS) + if max_expert_rows > NARROW_EXPERT_ROWS { shp_floats(MAX_EXPERT_ROWS) } else { 0 };
        let mut sync = DeviceBuffer::<i32>::alloc(ctx, SYNC_WORDS)?;
        sync.memset_u8(0)?;
        let mut plan = DeviceBuffer::<i32>::alloc(ctx, PLAN_WORDS)?;
        plan.memset_u8(0)?;
        // moe_route's top-k warps poll the logits until no word is the
        // all-ones NaN that marks "not written" (MOE_EMPTY).
        let mut logits = DeviceBuffer::<f32>::alloc(ctx, max_route_rows * LOGIT_STRIDE)?;
        logits.memset_u8(0xFF)?;
        Ok(Self {
            plan,
            sync,
            logits,
            hbuf: DeviceBuffer::alloc(ctx, max_expert_rows * RANKS * INTER)?,
            part: DeviceBuffer::alloc(ctx, max_expert_rows * RANKS * HIDDEN)?,
            shp: {
                // Per instance: shared gate-up partials, then routed gate-up
                // K-part partials and their counters (which must start at
                // zero).
                let mut b = DeviceBuffer::alloc(ctx, shp_len)?;
                b.memset_u8(0)?;
                b
            },
            out: DeviceBuffer::alloc(ctx, max_expert_rows * HIDDEN)?,
            max_route_rows,
            max_expert_rows,
        })
    }

    /// Most rows [`experts`](Self::experts) takes with this scratch.
    pub fn max_expert_rows(&self) -> usize {
        self.max_expert_rows.min(self.max_route_rows)
    }

    /// Router, top-10 and plan for `rows` BF16 rows at `x` ([rows][2560]).
    ///
    /// # Safety
    /// `x` must hold `rows` rows and stay valid until the kernel completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn route(
        &self,
        stream: &Stream,
        k: &MoeKernels,
        layer: &MoeLayer,
        x: CUdeviceptr,
        rows: usize,
        pdl: bool,
    ) -> Result<()> {
        unsafe { self.route_raw(stream, k, layer.router.device_ptr(), x, rows, pdl) }
    }

    /// [`route`](Self::route) with the router given as a device pointer
    /// ([`ROUTER_OUT`] x 2560 BF16, shared gate last).
    ///
    /// # Safety
    /// As for `route`, and `router` must hold the full router.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn route_raw(
        &self,
        stream: &Stream,
        k: &MoeKernels,
        router: CUdeviceptr,
        x: CUdeviceptr,
        rows: usize,
        pdl: bool,
    ) -> Result<()> {
        assert!(rows >= 1 && rows <= self.max_route_rows);
        let rows_i = rows as i32;
        let wr = router;
        let wsg = wr + (NUM_EXPERTS * HIDDEN * 2) as u64;
        let (lp, pp, sp) = (self.logits.device_ptr(), self.plan.device_ptr(), self.sync.device_ptr());
        let cfg = LaunchConfig { shared_mem_bytes: route_smem(rows), ..LaunchConfig::linear(48, 128) }.with_pdl(pdl);
        unsafe { stream.launch(&k.route, &cfg, &mut args![x, rows_i, wr, wsg, lp, pp, sp])? };
        Ok(())
    }

    /// Plan from given routing: ids and weights [rows][10], shared weights [rows].
    ///
    /// # Safety
    /// The pointers must hold `rows` rows and stay valid until the kernel completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn plan_from_topk(
        &self,
        stream: &Stream,
        k: &MoeKernels,
        ids: CUdeviceptr,
        w: CUdeviceptr,
        sw: CUdeviceptr,
        rows: usize,
        pdl: bool,
    ) -> Result<()> {
        assert!(rows >= 1 && rows <= self.max_route_rows);
        let rows_i = rows as i32;
        let (pp, sp) = (self.plan.device_ptr(), self.sync.device_ptr());
        let cfg = LaunchConfig::linear(1, 256).with_pdl(pdl);
        unsafe { stream.launch(&k.plan_from_topk, &cfg, &mut args![ids, w, sw, rows_i, pp, sp])? };
        Ok(())
    }

    /// Runs every planned expert for `rows` rows (at most
    /// [`max_expert_rows`](Self::max_expert_rows)) of `x` into
    /// [`out`](Self::out). Must directly follow [`route`](Self::route) or
    /// [`plan_from_topk`](Self::plan_from_topk) for the same rows on `stream`.
    ///
    /// # Safety
    /// `x` must hold `rows` rows and stay valid until the kernel completes.
    pub unsafe fn experts(
        &self,
        stream: &Stream,
        k: &MoeKernels,
        layer: &MoeLayer,
        x: CUdeviceptr,
        rows: usize,
        pdl: bool,
    ) -> Result<()> {
        let (we, s2, ws) = (layer.experts.device_ptr(), layer.scale2.device_ptr(), layer.shared.device_ptr());
        unsafe { self.experts_raw(stream, k, we, s2, ws, x, rows, pdl) }
    }

    /// [`experts`](Self::experts) with the weights given as device pointers:
    /// packed routed experts, scale-2 table, packed shared expert.
    ///
    /// # Safety
    /// As for `experts`, and the pointers must hold one layer's packed weights.
    /// [`experts_raw`](Self::experts_raw) for FP8 routed experts in the T8
    /// layout of the shared expert ([`SHARED_BYTES`] per expert, same order),
    /// e.g. the MTP head's. `s2` may be 0 (every scale 1).
    ///
    /// # Safety
    /// As for `experts_raw`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn experts_raw_t8(
        &self,
        stream: &Stream,
        k: &MoeKernels,
        we: CUdeviceptr,
        s2: CUdeviceptr,
        ws: CUdeviceptr,
        x: CUdeviceptr,
        rows: usize,
        pdl: bool,
    ) -> Result<()> {
        unsafe { self.launch_experts(stream, true, k, we, s2, ws, x, rows, pdl, (0, 0)) }
    }

    /// [`experts_raw`](Self::experts_raw) (`t8` false) or [`experts_raw_t8`](Self::experts_raw_t8) (`t8` true) with
    /// the per-channel FP8 row scales of a Qwen4 checkpoint: `rs_sh` the shared expert's
    /// ([`T8_RS_FLOATS`] f32: gate rows, up rows, down rows), `rs_exp` the T8 routed experts' (that many per
    /// expert, in expert order); 0 for none. Qwen3.8 builds have no row-scale parameter and require both 0.
    ///
    /// # Safety
    /// As for `experts_raw`; nonzero pointers must hold the row scales above.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn experts_raw_rs(
        &self,
        stream: &Stream,
        t8: bool,
        k: &MoeKernels,
        we: CUdeviceptr,
        s2: CUdeviceptr,
        ws: CUdeviceptr,
        x: CUdeviceptr,
        rows: usize,
        pdl: bool,
        rs_sh: CUdeviceptr,
        rs_exp: CUdeviceptr,
    ) -> Result<()> {
        assert!(dgx_shapes::IS_QWEN4 || (rs_sh == 0 && rs_exp == 0), "row scales need a Qwen4 build");
        unsafe { self.launch_experts(stream, t8, k, we, s2, ws, x, rows, pdl, (rs_sh, rs_exp)) }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn experts_raw(
        &self,
        stream: &Stream,
        k: &MoeKernels,
        we: CUdeviceptr,
        s2: CUdeviceptr,
        ws: CUdeviceptr,
        x: CUdeviceptr,
        rows: usize,
        pdl: bool,
    ) -> Result<()> {
        unsafe { self.launch_experts(stream, false, k, we, s2, ws, x, rows, pdl, (0, 0)) }
    }

    /// Up to 32 rows run `moe_experts` / `moe_experts_t8` (`t8`) on the first
    /// shp region; 33 or more run the `*_w64` instances on the second.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_experts(
        &self,
        stream: &Stream,
        t8: bool,
        k: &MoeKernels,
        we: CUdeviceptr,
        s2: CUdeviceptr,
        ws: CUdeviceptr,
        x: CUdeviceptr,
        rows: usize,
        pdl: bool,
        rs: (CUdeviceptr, CUdeviceptr),
    ) -> Result<()> {
        // The bf16 dense mode: T16 shared (and T16 routed where the FP8 path takes T8), through experts_with, the
        // launch the bf16 expert test gated; no row scales.
        if let Some(w16) = &k.w16 {
            assert!(rs == (0, 0), "the bf16 dense mode's expert kernels take no row scales");
            let (f, name) = w16.experts_named(t8, rows);
            dgx_kernels::bf16_reached(name);
            return unsafe { self.experts_with(stream, k, f, we, s2, ws, x, rows, pdl) };
        }
        let max = self.max_expert_rows.min(self.max_route_rows);
        assert!((1..=max).contains(&rows), "{rows} expert rows, scratch takes {max}");
        let rows_i = rows as i32;
        let wide = rows > NARROW_EXPERT_ROWS;
        let f = match (t8, wide) {
            (false, false) => &k.experts,
            (true, false) => &k.experts_t8,
            (false, true) => &k.experts_w64,
            (true, true) => &k.experts_t8_w64,
        };
        let (pp, sp) = (self.plan.device_ptr(), self.sync.device_ptr());
        let sh = self.shp.device_ptr() + if wide { (shp_floats(NARROW_EXPERT_ROWS) * 4) as u64 } else { 0 };
        let (hb, pt, out) = (self.hbuf.device_ptr(), self.part.device_ptr(), self.out.device_ptr());
        let (blocks, threads) = if rows == 1 { (k.one_row_blocks, k.one_row_threads) } else { (k.expert_blocks, k.expert_threads) };
        let cfg = LaunchConfig::linear(blocks, threads).with_pdl(pdl);
        // Qwen4 builds take the two row-scale pointers after `rows` (moe.cu, DGX_RS_ONLY).
        let (rs_sh, rs_exp) = rs;
        unsafe {
            if dgx_shapes::IS_QWEN4 {
                stream.launch(f, &cfg, &mut args![x, pp, sp, we, s2, ws, hb, pt, sh, out, rows_i, rs_sh, rs_exp])?
            } else {
                stream.launch(f, &cfg, &mut args![x, pp, sp, we, s2, ws, hb, pt, sh, out, rows_i])?
            }
        };
        Ok(())
    }

    /// [`experts_raw`](Self::experts_raw) with a given expert kernel `f` (one of [`MoeKernels16`]'s, as
    /// [`MoeKernels16::experts_for`] picks it for `rows`): the bf16 dense mode's launch. Same scratch, plan, grid and
    /// parameters; no row scales.
    ///
    /// # Safety
    /// As for `experts_raw`; `f` must be a moe_experts instance for this row count (64-row instance above 32 rows).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn experts_with(
        &self,
        stream: &Stream,
        k: &MoeKernels,
        f: &Function,
        we: CUdeviceptr,
        s2: CUdeviceptr,
        ws: CUdeviceptr,
        x: CUdeviceptr,
        rows: usize,
        pdl: bool,
    ) -> Result<()> {
        let max = self.max_expert_rows.min(self.max_route_rows);
        assert!((1..=max).contains(&rows), "{rows} expert rows, scratch takes {max}");
        let rows_i = rows as i32;
        let wide = rows > NARROW_EXPERT_ROWS;
        let (pp, sp) = (self.plan.device_ptr(), self.sync.device_ptr());
        let sh = self.shp.device_ptr() + if wide { (shp_floats(NARROW_EXPERT_ROWS) * 4) as u64 } else { 0 };
        let (hb, pt, out) = (self.hbuf.device_ptr(), self.part.device_ptr(), self.out.device_ptr());
        let (blocks, threads) = if rows == 1 { (k.one_row_blocks, k.one_row_threads) } else { (k.expert_blocks, k.expert_threads) };
        let cfg = LaunchConfig::linear(blocks, threads).with_pdl(pdl);
        let (rs_sh, rs_exp): (CUdeviceptr, CUdeviceptr) = (0, 0);
        unsafe {
            if dgx_shapes::IS_QWEN4 {
                stream.launch(f, &cfg, &mut args![x, pp, sp, we, s2, ws, hb, pt, sh, out, rows_i, rs_sh, rs_exp])?
            } else {
                stream.launch(f, &cfg, &mut args![x, pp, sp, we, s2, ws, hb, pt, sh, out, rows_i])?
            }
        };
        Ok(())
    }

    /// The expert intermediate h (SwiGLU output, BF16) of the last expert launch, [members][INTER] in plan member
    /// order (the shared expert's member r is row r). Synchronous; for kernel tests.
    pub fn read_hbuf(&self) -> Result<Vec<u16>> {
        Ok(self.hbuf.to_vec()?)
    }

    /// Reads the plan back (synchronous).
    pub fn read_plan(&self) -> Result<Plan> {
        let v = self.plan.to_vec()?;
        let (n_items, rows) = (v[0] as usize, v[2] as usize);
        let f = |i: usize| f32::from_bits(v[i] as u32);
        let items = (0..n_items)
            .map(|i| (v[PLAN_ITEM_EXPERT + i], v[PLAN_ITEM_START + i] as usize, v[PLAN_ITEM_COUNT + i] as usize))
            .collect();
        let n_members = v[1] as usize;
        Ok(Plan {
            rows,
            items,
            topk_id: v[PLAN_TOPK_ID..PLAN_TOPK_ID + rows * TOP_K].to_vec(),
            topk_w: (0..rows * TOP_K).map(|i| f(PLAN_TOPK_W + i)).collect(),
            shared_w: (0..rows).map(|i| f(PLAN_SHARED_W + i)).collect(),
            members: (0..n_members).map(|i| (v[PLAN_MEMBER_ROW + i], v[PLAN_MEMBER_RANK + i])).collect(),
        })
    }
}

impl Plan {
    /// Distinct routed experts.
    pub fn distinct(&self) -> usize {
        self.items.len() - 1
    }
}
