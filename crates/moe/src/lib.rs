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

pub const HIDDEN: usize = 2560;
pub const INTER: usize = 640;
pub const NUM_EXPERTS: usize = 512;
pub const TOP_K: usize = 10;
/// Ranks per row in the plan: 10 routed plus the shared expert (rank 10).
pub const RANKS: usize = TOP_K + 1;
/// Router outputs: 512 experts plus the shared-expert gate.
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

const MAX_ITEMS: usize = 513;
const MAX_MEMBERS: usize = MAX_ROUTE_ROWS * RANKS;
/// Dynamic shared memory of `moe_route` (MOE_ROUTE_SMEM in moe.cu).
const ROUTE_SMEM: u32 = (11 + 4) * 2592 * 2;

/// `moe_route`'s dynamic shared memory for `rows` rows: the router rows plus
/// min(4, rows) staged activation rows.
fn route_smem(rows: usize) -> u32 {
    (11 + rows.min(4) as u32) * 2592 * 2
}
const LOGIT_STRIDE: usize = 520;

/// Packed bytes of one routed expert (gate-up then down); equal to the
/// checkpoint's NVFP4 weight and block-scale bytes.
pub const EXPERT_BYTES: usize = EXPERT_GU_BYTES + 80 * 5 * 144 * 16;
pub const EXPERT_GU_BYTES: usize = 40 * 20 * 144 * 16;
/// Packed bytes of the FP8 shared expert (gate-up then down).
pub const SHARED_BYTES: usize = SHARED_GU_BYTES + 80 * 10 * 129 * 16;
pub const SHARED_GU_BYTES: usize = 40 * 40 * 129 * 16;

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
const SYNC_HANDOFF: usize = SYNC_SLICE_DONE + 80;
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
    4 * 40 * r * 32 + r * TOP_K * 40 * A_SPLIT * 32 + 2 * (r * TOP_K) * 40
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
}

impl MoeKernels {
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
        }
    }
}

/// Reads the two activation input scales of `layer` (W4A4 prefill).
pub fn input_scales(index: &CheckpointIndex, layer: usize) -> Result<(f32, f32)> {
    let pre = format!("model.language_model.layers.{layer}.mlp.experts.0.");
    Ok((read_f32(index, &format!("{pre}gate_proj.input_scale"))?, read_f32(index, &format!("{pre}down_proj.input_scale"))?))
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
            let (gu_slices, dn_slices, k_gu, k_dn) = (40i32, 80i32, HIDDEN as i32, INTER as i32);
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
        let scales = DeviceBuffer::<f32>::alloc(ctx, 3 * 100)?;
        let w = |i: usize| sw.device_ptr() + (i * n * 2) as u64;
        let s = |i: usize| scales.device_ptr() + (i * 100 * 4) as u64;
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
            let (gu_slices, dn_slices) = (40i32, 80i32);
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
        unsafe { self.launch_experts(stream, true, k, we, s2, ws, x, rows, pdl) }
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
        unsafe { self.launch_experts(stream, false, k, we, s2, ws, x, rows, pdl) }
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
    ) -> Result<()> {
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
        unsafe { stream.launch(f, &cfg, &mut args![x, pp, sp, we, s2, ws, hb, pt, sh, out, rows_i])? };
        Ok(())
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
