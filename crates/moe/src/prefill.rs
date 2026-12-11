//! Host side of the prefill expert path in `kernels/moe_prefill.cu`: W4A4
//! NVFP4 grouped GEMMs for a layer pass over many rows (64 .. 16K), and its
//! W8A8 FP8 variant in `kernels/moe_prefill_fp8.cu` for the MTP layer's
//! routed experts (decode T8 tiles, [`Prefill::new_fp8`]).

use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Function, LaunchConfig, Module, Stream, args, sys::CUdeviceptr};

use dgx_model::CheckpointIndex;

use crate::{HIDDEN, INTER, MoeLayerRef, NUM_EXPERTS, ROUTER_OUT, Result, SHARED_BYTES, TOP_K};

/// Most rows one prefill pass takes.
pub const MAX_PREFILL_ROWS: usize = 16384;
const ROWS_PER_BLOCK: usize = 256;
const NEXP: usize = 512;
/// MoePfPlan in int32 words.
const PLAN_WORDS: usize = 4 + 4 * NEXP + NEXP + 1;
const LOGIT_STRIDE: usize = 520;
/// moe_pf_router column tiles: 192 router outputs each, 513 outputs.
const ROUTER_TILES: u32 = (NUM_EXPERTS as u32 + 1).div_ceil(192);
/// moe_pf_router dynamic shared memory: 4 stages x (128 + 192) rows x 64 bytes.
const ROUTER_SMEM: u32 = 4 * (128 + 192) * 64;
/// Dynamic shared memory of moe_pf_gu / moe_pf_dn (MOE_PF_SMEM).
const GEMM_SMEM: u32 = 3 * (8 * 144 * 16 + 128 * 80 + 128 * 8);
/// Default [`Prefill::w4a16_tiled_min`].
const W4A16_TILED_MIN: usize = 0;
/// Dynamic shared memory of moe_pf16t_gu / moe_pf16t_dn (MOE_PF16T_SMEM).
const GEMM16_SMEM: u32 = 3 * (8 * 80 * 16 + 128 * 128);
/// Dynamic shared memory of moe_pf8_gu / moe_pf8_dn (MOE_PF8_SMEM).
const GEMM8_SMEM: u32 = 3 * (8 * 129 * 16 + 128 * 64 + 128 * 8);
/// FP8 activation scale groups (128 inputs) per row of x and of h.
const GROUPS_X: usize = HIDDEN / 128;
const GROUPS_H: usize = INTER / 128;

pub struct PrefillKernels {
    count: Function,
    scan: Function,
    place: Function,
    quant_x: Function,
    row_scale: Function,
    quant_x2: Function,
    gu16: Function,
    dn16: Function,
    gu16t: Function,
    dn16t: Function,
    gu: Function,
    dn: Function,
    finalize: Function,
    router: Function,
    topk: Function,
    quant_x8: Function,
    gu8: Function,
    dn8: Function,
    /// Blocks of the GEMM kernels; a multiple of 48.
    pub gemm_blocks: u32,
}

impl PrefillKernels {
    pub fn load(module: &Arc<Module>) -> Result<Self> {
        let f = |n: &std::ffi::CStr| module.function(n);
        let gu = f(c"moe_pf_gu")?;
        let dn = f(c"moe_pf_dn")?;
        gu.set_max_dynamic_shared_mem(GEMM_SMEM)?;
        dn.set_max_dynamic_shared_mem(GEMM_SMEM)?;
        let router = f(c"moe_pf_router")?;
        router.set_max_dynamic_shared_mem(ROUTER_SMEM)?;
        let gu16t = f(c"moe_pf16t_gu")?;
        let dn16t = f(c"moe_pf16t_dn")?;
        gu16t.set_max_dynamic_shared_mem(GEMM16_SMEM)?;
        dn16t.set_max_dynamic_shared_mem(GEMM16_SMEM)?;
        let gu8 = f(c"moe_pf8_gu")?;
        let dn8 = f(c"moe_pf8_dn")?;
        gu8.set_max_dynamic_shared_mem(GEMM8_SMEM)?;
        dn8.set_max_dynamic_shared_mem(GEMM8_SMEM)?;
        Ok(Self {
            count: f(c"moe_pf_count")?,
            scan: f(c"moe_pf_scan")?,
            place: f(c"moe_pf_place")?,
            quant_x: f(c"moe_pf_quant_x")?,
            row_scale: f(c"moe_pf_row_scale")?,
            quant_x2: f(c"moe_pf_quant_x2")?,
            gu16: f(c"moe_pf16_gu")?,
            dn16: f(c"moe_pf16_dn")?,
            gu16t,
            dn16t,
            gu,
            dn,
            finalize: f(c"moe_pf_finalize")?,
            router,
            topk: f(c"moe_pf_topk")?,
            quant_x8: f(c"moe_pf8_quant_x")?,
            gu8,
            dn8,
            gemm_blocks: 48,
        })
    }
}

/// The MTP layer's routed experts for the FP8 path: its router and its 512
/// experts in the decode T8 layout ([`crate::SHARED_BYTES`] each).
#[derive(Clone, Copy, Debug)]
pub struct Fp8LayerRef {
    /// [`crate::ROUTER_OUT`] x 2560 BF16, shared-expert gate last (`mtp.L0.moe.router`).
    pub router: CUdeviceptr,
    /// 512 experts, T8 (`mtp.L0.moe.experts`).
    pub experts: CUdeviceptr,
}

/// The MTP layer's router and the routed experts `experts` (checkpoint ids),
/// packed by `mtp_pack_expert` into consecutive T8 slots (slot i = experts[i]),
/// for tests and benchmarks; the engine takes both from the loader.
pub fn mtp_experts_from_checkpoint(
    ctx: &Arc<Context>,
    stream: &Stream,
    module: &Arc<Module>,
    index: &CheckpointIndex,
    experts: &[usize],
) -> Result<(DeviceBuffer<u16>, DeviceBuffer<u8>)> {
    const PRE: &str = "mtp.layers.0.mlp.";
    let mut router = DeviceBuffer::<u16>::alloc(ctx, ROUTER_OUT * HIDDEN)?;
    let mut rw = crate::as_u16(&crate::read_tensor(index, &format!("{PRE}gate.weight"), NUM_EXPERTS * HIDDEN * 2)?);
    rw.extend(crate::as_u16(&crate::read_tensor(index, &format!("{PRE}shared_expert_gate.weight"), HIDDEN * 2)?));
    router.copy_from_host(&rw)?;
    let pack = module.function(c"mtp_pack_expert")?;
    let packed = DeviceBuffer::<u8>::alloc(ctx, experts.len().max(1) * SHARED_BYTES)?;
    let (w_gu, w_dn, s_gu, s_dn) = (INTER * HIDDEN, HIDDEN * INTER, 5 * 20 * 2, 20 * 5 * 2);
    let mut stage: Vec<DeviceBuffer<u8>> =
        [w_gu, w_gu, w_dn, s_gu, s_gu, s_dn].iter().map(|&n| DeviceBuffer::<u8>::alloc(ctx, n)).collect::<std::result::Result<_, _>>()?;
    for (slot, &e) in experts.iter().enumerate() {
        let ep = format!("{PRE}experts.{e}.");
        let names = ["gate_proj.weight", "up_proj.weight", "down_proj.weight", "gate_proj.weight_scale_inv", "up_proj.weight_scale_inv", "down_proj.weight_scale_inv"];
        for (buf, name) in stage.iter_mut().zip(names) {
            let n = buf.len();
            buf.copy_from_host(&crate::read_tensor(index, &format!("{ep}{name}"), n)?)?;
        }
        let dst = packed.device_ptr() + (slot * SHARED_BYTES) as u64;
        let [g, u, d, sg, su, sd] = [0, 1, 2, 3, 4, 5].map(|i| stage[i].device_ptr());
        unsafe { stream.launch(&pack, &LaunchConfig::linear(96, 256), &mut args![dst, g, u, d, sg, su, sd])? };
        stream.synchronize()?;  // the staging buffers are reused
    }
    Ok((router, packed))
}

/// Buffers for prefill passes of up to `max_rows` rows.
pub struct Prefill {
    max_rows: usize,
    /// Built by [`new_fp8`](Self::new_fp8): xq, xs, hq, hs hold FP8 activations.
    fp8: bool,
    block_cnt: DeviceBuffer<i32>,
    block_base: DeviceBuffer<i32>,
    pub plan: DeviceBuffer<i32>,
    pub member_row: DeviceBuffer<i32>,
    member_rank: DeviceBuffer<i32>,
    pos_of: DeviceBuffer<i32>,
    xq: DeviceBuffer<u8>,
    xs: DeviceBuffer<u8>,
    hq: DeviceBuffer<u8>,
    hs: DeviceBuffer<u8>,
    y: DeviceBuffer<u16>,
    /// MoE output y_moe, [rows][2560] BF16, unless a caller's buffer is
    /// given to [`run_routed_into`](Self::run_routed_into).
    pub out: DeviceBuffer<u16>,
    logits: DeviceBuffer<f32>,
    /// Routing written by [`route`](Self::route): ids and weights [rows][10],
    /// shared-expert gate [rows].
    pub topk_id: DeviceBuffer<i32>,
    pub topk_w: DeviceBuffer<f32>,
    pub shared_w: DeviceBuffer<f32>,
    /// Per-row activation scale of the NVFP4 path, [rows] f32 (moe_pf_row_scale,
    /// one per row): max(input_scale, row amax / 2688), so no row clips.
    row_in: DeviceBuffer<f32>,
    /// False (DGX_MOE_STATIC_SCALE set): the checkpoint's static input_scale for
    /// every row, which clips outlier rows; kept for A/B runs.
    pub row_scales: bool,
    /// Residual activation level (DGX_MOE_RESIDUAL set): the gate-up GEMM also runs
    /// over q2 = NVFP4(x - q1), so activations carry about 6 bits more precision.
    pub residual: bool,
    xq2: DeviceBuffer<u8>,
    xs2: DeviceBuffer<u8>,
    /// W4A16 routed experts (DGX_MOE_W4A16 set): BF16 activations against the
    /// NVFP4 weights, the decode path's arithmetic, in the tiled GEMMs
    /// moe_pf16t_gu / moe_pf16t_dn.
    pub w4a16: bool,
    /// With `w4a16`: the one-warp-per-unit kernels moe_pf16_gu / moe_pf16_dn
    /// instead (DGX_MOE_W4A16=warp), bit-identical and slower; for A/B runs.
    pub w4a16_warp: bool,
    /// With `w4a16`: passes of fewer rows run the warp kernels, which waste
    /// less of a 128-member unit on small passes (bit-identical either way).
    /// DGX_MOE_W4A16_TILED_MIN overrides the default.
    pub w4a16_tiled_min: usize,
    /// moe_pf16_gu's SwiGLU output, [members][640] BF16.
    h16: DeviceBuffer<u16>,
}

impl Prefill {
    /// Buffers for the NVFP4 path ([`route`](Self::route), [`run_routed`](Self::run_routed), [`run`](Self::run)).
    pub fn new(ctx: &Arc<Context>, max_rows: usize) -> Result<Self> {
        Self::alloc(ctx, max_rows, false)
    }

    /// Buffers for the FP8 path ([`route_fp8`](Self::route_fp8), [`run_routed_fp8_into`](Self::run_routed_fp8_into)).
    pub fn new_fp8(ctx: &Arc<Context>, max_rows: usize) -> Result<Self> {
        Self::alloc(ctx, max_rows, true)
    }

    fn alloc(ctx: &Arc<Context>, max_rows: usize, fp8: bool) -> Result<Self> {
        assert!((1..=MAX_PREFILL_ROWS).contains(&max_rows));
        let nblk = max_rows.div_ceil(ROWS_PER_BLOCK);
        let members = max_rows * TOP_K;
        // Activation bytes per row: NVFP4 codes + E4M3 scales, or FP8 + float2 {scale, 1/scale} per 128.
        let (xq_b, xs_b, hq_b, hs_b) =
            if fp8 { (HIDDEN, GROUPS_X * 8, INTER, GROUPS_H * 8) } else { (HIDDEN / 2, HIDDEN / 16, INTER / 2, INTER / 16) };
        Ok(Self {
            max_rows,
            fp8,
            block_cnt: DeviceBuffer::alloc(ctx, nblk * NEXP)?,
            block_base: DeviceBuffer::alloc(ctx, nblk * NEXP)?,
            plan: DeviceBuffer::alloc(ctx, PLAN_WORDS)?,
            member_row: DeviceBuffer::alloc(ctx, members)?,
            member_rank: DeviceBuffer::alloc(ctx, members)?,
            pos_of: DeviceBuffer::alloc(ctx, members)?,
            xq: DeviceBuffer::alloc(ctx, max_rows * xq_b)?,
            xs: DeviceBuffer::alloc(ctx, max_rows * xs_b)?,
            hq: DeviceBuffer::alloc(ctx, members * hq_b)?,
            hs: DeviceBuffer::alloc(ctx, members * hs_b)?,
            y: DeviceBuffer::alloc(ctx, members * HIDDEN)?,
            out: DeviceBuffer::alloc(ctx, max_rows * HIDDEN)?,
            logits: DeviceBuffer::alloc(ctx, max_rows * LOGIT_STRIDE)?,
            topk_id: DeviceBuffer::alloc(ctx, members)?,
            topk_w: DeviceBuffer::alloc(ctx, members)?,
            shared_w: DeviceBuffer::alloc(ctx, max_rows)?,
            row_in: DeviceBuffer::alloc(ctx, max_rows)?,
            row_scales: std::env::var_os("DGX_MOE_STATIC_SCALE").is_none(),
            residual: !fp8 && std::env::var_os("DGX_MOE_RESIDUAL").is_some(),
            xq2: DeviceBuffer::alloc(ctx, if fp8 { 1 } else { max_rows * xq_b })?,
            xs2: DeviceBuffer::alloc(ctx, if fp8 { 1 } else { max_rows * xs_b })?,
            w4a16: !fp8 && std::env::var_os("DGX_MOE_W4A16").is_some(),
            w4a16_warp: std::env::var_os("DGX_MOE_W4A16").is_some_and(|v| v == "warp"),
            w4a16_tiled_min: std::env::var("DGX_MOE_W4A16_TILED_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(W4A16_TILED_MIN),
            h16: DeviceBuffer::alloc(ctx, if fp8 { 1 } else { members * INTER })?,
        })
    }

    /// Router, softmax, top-10 and renormalisation for `rows` BF16 rows at
    /// `x`, into [`topk_id`](Self::topk_id), [`topk_w`](Self::topk_w) and
    /// [`shared_w`](Self::shared_w); also quantises the rows for
    /// [`run_routed`](Self::run_routed).
    ///
    /// # Safety
    /// `x` must hold `rows` rows and stay valid until the kernels complete.
    pub unsafe fn route(&self, stream: &Stream, k: &PrefillKernels, layer: &MoeLayerRef, x: CUdeviceptr, rows: usize, pdl: bool) -> Result<()> {
        assert!(rows >= 1 && rows <= self.max_rows && !self.fp8);
        let rows_i = rows as i32;
        let (wr, lg) = (layer.router, self.logits.device_ptr());
        let (id, w, sw) = (self.topk_id.device_ptr(), self.topk_w.device_ptr(), self.shared_w.device_ptr());
        let (xq, xs, in_gu) = (self.xq.device_ptr(), self.xs.device_ptr(), layer.input_scale_gu);
        let grid = LaunchConfig { grid: (ROUTER_TILES, rows.div_ceil(128) as u32, 1), shared_mem_bytes: ROUTER_SMEM, ..LaunchConfig::linear(1, 512) }
            .with_pdl(pdl);
        let topk = LaunchConfig::linear((rows.div_ceil(8) as u32).min(48 * 32), 256).with_pdl(true);
        unsafe {
            let ri = self.launch_row_scale(stream, k, x, rows, in_gu, pdl)?;
            // With the residual level the rows are quantised by moe_pf_quant_x2 instead.
            let (rq, rs) = if self.residual || self.w4a16 { (0 as CUdeviceptr, 0 as CUdeviceptr) } else { (xq, xs) };
            stream.launch(&k.router, &grid.with_pdl(true), &mut args![x, rows_i, wr, lg, in_gu, ri, rq, rs])?;
            if self.residual && !self.w4a16 {
                self.launch_quant_x2(stream, k, x, rows, in_gu, ri)?;
            }
            stream.launch(&k.topk, &topk, &mut args![lg, rows_i, id, w, sw])?;
        }
        Ok(())
    }

    /// What moe_pf_finalize reads after [`run_routed_into`](Self::run_routed_into)
    /// or [`run_routed16_into`](Self::run_routed16_into): the expert outputs y
    /// (BF16 [members][2560]), pos_of and the top-k weights ([rows][10]) and
    /// shared_w ([rows]).
    pub fn finalize_inputs(&self) -> (CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr) {
        (self.y.device_ptr(), self.pos_of.device_ptr(), self.topk_w.device_ptr(), self.shared_w.device_ptr())
    }

    /// Routed experts for the `rows` rows last given to [`route`](Self::route),
    /// with its routing, into [`out`](Self::out).
    ///
    /// # Safety
    /// The rows given to `route` must stay valid until the kernels complete.
    pub unsafe fn run_routed(&self, stream: &Stream, k: &PrefillKernels, layer: &MoeLayerRef, rows: usize) -> Result<()> {
        unsafe { self.run_routed_into(stream, k, layer, rows, None, self.out.device_ptr(), HIDDEN) }
    }

    /// As [`run_routed`](Self::run_routed), writing y_moe (BF16) to `out`
    /// with row stride `ld_out` elements. With `shared = Some((ptr, ld))`, adds
    /// shared_w[r] x shared expert output [rows][ld] BF16 before rounding.
    /// With `out` null the finalize is not launched: the caller runs its own
    /// over [`finalize_inputs`](Self::finalize_inputs) (a finalize fused with the next hc_pre).
    ///
    /// # Safety
    /// As `run_routed`; `out` (and `shared`) must hold `rows` rows.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_routed_into(
        &self,
        stream: &Stream,
        k: &PrefillKernels,
        layer: &MoeLayerRef,
        rows: usize,
        shared: Option<(CUdeviceptr, usize)>,
        out: CUdeviceptr,
        ld_out: usize,
    ) -> Result<()> {
        let (ids, w) = (self.topk_id.device_ptr(), self.topk_w.device_ptr());
        unsafe { self.experts(stream, k, layer, None, ids, w, rows, true, shared, out, ld_out) }
    }

    /// [`run_routed_into`](Self::run_routed_into) on the W4A16 path: the rows
    /// given to [`route`](Self::route) must be passed again as `x` (BF16
    /// [rows][2560]), since this path reads them unquantised.
    ///
    /// # Safety
    /// As `run_routed_into`; `x` must hold `rows` rows.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_routed16_into(
        &self,
        stream: &Stream,
        k: &PrefillKernels,
        layer: &MoeLayerRef,
        x: CUdeviceptr,
        rows: usize,
        shared: Option<(CUdeviceptr, usize)>,
        out: CUdeviceptr,
        ld_out: usize,
    ) -> Result<()> {
        assert!(rows >= 1 && rows <= self.max_rows && !self.fp8);
        assert!(ld_out >= HIDDEN && ld_out % 8 == 0);
        let rows_i = rows as i32;
        let (ids, w) = (self.topk_id.device_ptr(), self.topk_w.device_ptr());
        let (sy, ld_sy) = shared.map_or((0, 0i32), |(p, ld)| (p, ld as i32));
        let (swp, ld_o) = (self.shared_w.device_ptr(), ld_out as i32);
        let (pp, mr, po) = (self.plan.device_ptr(), self.member_row.device_ptr(), self.pos_of.device_ptr());
        let (h, y, we, s2) = (self.h16.device_ptr(), self.y.device_ptr(), layer.experts, layer.scale2);
        let grid = LaunchConfig::linear(48 * 8, 256).with_pdl(true);
        let gemm = LaunchConfig { shared_mem_bytes: GEMM16_SMEM, ..LaunchConfig::linear(k.gemm_blocks, 512) }.with_pdl(true);
        let wide = |n: usize| LaunchConfig::linear((n.div_ceil(256) as u32).min(48 * 16), 256).with_pdl(true);
        unsafe {
            self.plan(stream, k, ids, rows, true)?;
            if self.w4a16_warp || rows < self.w4a16_tiled_min {
                stream.launch(&k.gu16, &grid, &mut args![pp, mr, x, we, s2, h])?;
                stream.launch(&k.dn16, &grid, &mut args![pp, h, we, s2, y])?;
            } else {
                stream.launch(&k.gu16t, &gemm, &mut args![pp, mr, x, we, s2, h])?;
                stream.launch(&k.dn16t, &gemm, &mut args![pp, h, we, s2, y])?;
            }
            if out != 0 {
                stream.launch(&k.finalize, &wide(rows * HIDDEN / 8), &mut args![y, po, w, rows_i, sy, ld_sy, swp, out, ld_o])?;
            }
        }
        Ok(())
    }

    /// Routed experts for `rows` BF16 rows at `x` ([rows][2560]) with top-k
    /// lists `ids` (i32) and `w` (f32), [rows][10], into [`out`](Self::out).
    ///
    /// # Safety
    /// The pointers must hold `rows` rows and stay valid until the kernels complete.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(
        &self,
        stream: &Stream,
        k: &PrefillKernels,
        layer: &MoeLayerRef,
        x: CUdeviceptr,
        ids: CUdeviceptr,
        w: CUdeviceptr,
        rows: usize,
        pdl: bool,
    ) -> Result<()> {
        unsafe { self.experts(stream, k, layer, Some(x), ids, w, rows, pdl, None, self.out.device_ptr(), HIDDEN) }
    }

    /// The MTP layer's routing for `rows` BF16 rows at `x` (as [`route`](Self::route)),
    /// and the rows quantised to FP8 for [`run_routed_fp8_into`](Self::run_routed_fp8_into).
    ///
    /// # Safety
    /// `x` must hold `rows` rows and stay valid until the kernels complete.
    pub unsafe fn route_fp8(&self, stream: &Stream, k: &PrefillKernels, layer: &Fp8LayerRef, x: CUdeviceptr, rows: usize, pdl: bool) -> Result<()> {
        assert!(rows >= 1 && rows <= self.max_rows && self.fp8);
        let rows_i = rows as i32;
        let (wr, lg, null, zero) = (layer.router, self.logits.device_ptr(), 0 as CUdeviceptr, 0f32);
        let (id, w, sw) = (self.topk_id.device_ptr(), self.topk_w.device_ptr(), self.shared_w.device_ptr());
        let (xq, xs) = (self.xq.device_ptr(), self.xs.device_ptr());
        let grid = LaunchConfig { grid: (ROUTER_TILES, rows.div_ceil(128) as u32, 1), shared_mem_bytes: ROUTER_SMEM, ..LaunchConfig::linear(1, 512) }
            .with_pdl(pdl);
        let topk = LaunchConfig::linear((rows.div_ceil(8) as u32).min(48 * 32), 256).with_pdl(true);
        let quant = LaunchConfig::linear((rows * GROUPS_X).div_ceil(8) as u32, 256).with_pdl(true);
        unsafe {
            stream.launch(&k.router, &grid, &mut args![x, rows_i, wr, lg, zero, null, null, null])?;
            stream.launch(&k.topk, &topk, &mut args![lg, rows_i, id, w, sw])?;
            stream.launch(&k.quant_x8, &quant, &mut args![x, rows_i, xq, xs])?;
        }
        Ok(())
    }

    /// FP8 routed experts for the `rows` rows last given to [`route_fp8`](Self::route_fp8),
    /// with its routing: y_moe (BF16) to `out` with row stride `ld_out`; with
    /// `shared = Some((ptr, ld))`, plus shared_w[r] x the shared expert's
    /// output [rows][ld] BF16 before rounding.
    ///
    /// # Safety
    /// As [`run_routed_into`](Self::run_routed_into).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_routed_fp8_into(
        &self,
        stream: &Stream,
        k: &PrefillKernels,
        layer: &Fp8LayerRef,
        rows: usize,
        shared: Option<(CUdeviceptr, usize)>,
        out: CUdeviceptr,
        ld_out: usize,
    ) -> Result<()> {
        assert!(rows >= 1 && rows <= self.max_rows && self.fp8);
        assert!(ld_out >= HIDDEN && ld_out % 8 == 0);
        let rows_i = rows as i32;
        let (ids, w) = (self.topk_id.device_ptr(), self.topk_w.device_ptr());
        let (sy, ld_sy) = shared.map_or((0, 0i32), |(p, ld)| (p, ld as i32));
        let (swp, ld_o) = (self.shared_w.device_ptr(), ld_out as i32);
        let (pp, mr, po) = (self.plan.device_ptr(), self.member_row.device_ptr(), self.pos_of.device_ptr());
        let (xq, xs, hq, hs, y, we) = (self.xq.device_ptr(), self.xs.device_ptr(), self.hq.device_ptr(), self.hs.device_ptr(), self.y.device_ptr(), layer.experts);
        let gemm = LaunchConfig { shared_mem_bytes: GEMM8_SMEM, ..LaunchConfig::linear(k.gemm_blocks, 512) }.with_pdl(true);
        let wide = LaunchConfig::linear(((rows * HIDDEN / 8).div_ceil(256) as u32).min(48 * 16), 256).with_pdl(true);
        unsafe {
            self.plan(stream, k, ids, rows, true)?;
            stream.launch(&k.gu8, &gemm, &mut args![xq, xs, pp, mr, we, hq, hs])?;
            stream.launch(&k.dn8, &gemm, &mut args![hq, hs, pp, we, y])?;
            stream.launch(&k.finalize, &wide, &mut args![y, po, w, rows_i, sy, ld_sy, swp, out, ld_o])?;
        }
        Ok(())
    }

    /// FP8 routed experts for `rows` BF16 rows at `x` with given top-k lists
    /// `ids` (indexes into `layer.experts`) and `w`, [rows][10], into [`out`](Self::out)
    /// (no shared expert). For tests.
    ///
    /// # Safety
    /// The pointers must hold `rows` rows and stay valid until the kernels complete.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_fp8(&self, stream: &Stream, k: &PrefillKernels, layer: &Fp8LayerRef, x: CUdeviceptr, ids: CUdeviceptr, w: CUdeviceptr, rows: usize) -> Result<()> {
        assert!(rows >= 1 && rows <= self.max_rows && self.fp8);
        let rows_i = rows as i32;
        let (pp, mr, po) = (self.plan.device_ptr(), self.member_row.device_ptr(), self.pos_of.device_ptr());
        let (xq, xs, hq, hs, y, we) = (self.xq.device_ptr(), self.xs.device_ptr(), self.hq.device_ptr(), self.hs.device_ptr(), self.y.device_ptr(), layer.experts);
        let (null, zero, swp, out, ld_o) = (0 as CUdeviceptr, 0i32, self.shared_w.device_ptr(), self.out.device_ptr(), HIDDEN as i32);
        let gemm = LaunchConfig { shared_mem_bytes: GEMM8_SMEM, ..LaunchConfig::linear(k.gemm_blocks, 512) }.with_pdl(true);
        let wide = LaunchConfig::linear(((rows * HIDDEN / 8).div_ceil(256) as u32).min(48 * 16), 256).with_pdl(true);
        let quant = LaunchConfig::linear((rows * GROUPS_X).div_ceil(8) as u32, 256).with_pdl(true);
        unsafe {
            self.plan(stream, k, ids, rows, false)?;
            stream.launch(&k.quant_x8, &quant, &mut args![x, rows_i, xq, xs])?;
            stream.launch(&k.gu8, &gemm, &mut args![xq, xs, pp, mr, we, hq, hs])?;
            stream.launch(&k.dn8, &gemm, &mut args![hq, hs, pp, we, y])?;
            stream.launch(&k.finalize, &wide, &mut args![y, po, w, rows_i, null, zero, swp, out, ld_o])?;
        }
        Ok(())
    }

    /// moe_pf_count / scan / place for the top-k lists `ids` of `rows` rows.
    /// moe_pf_row_scale into `row_in` when row scales are on; returns the
    /// pointer the quantisers and the gate-up GEMM take (null: static scale).
    unsafe fn launch_row_scale(&self, stream: &Stream, k: &PrefillKernels, x: CUdeviceptr, rows: usize, in_gu: f32, pdl: bool) -> Result<CUdeviceptr> {
        if !self.row_scales {
            return Ok(0);
        }
        let (rows_i, ri) = (rows as i32, self.row_in.device_ptr());
        unsafe { stream.launch(&k.row_scale, &LaunchConfig::linear(rows as u32, 256).with_pdl(pdl), &mut args![x, rows_i, in_gu, ri])? };
        Ok(ri)
    }

    /// moe_pf_quant_x2: both activation levels (xq/xs and xq2/xs2) of `rows` rows.
    unsafe fn launch_quant_x2(&self, stream: &Stream, k: &PrefillKernels, x: CUdeviceptr, rows: usize, in_gu: f32, ri: CUdeviceptr) -> Result<()> {
        let rows_i = rows as i32;
        let (xq, xs, xq2, xs2) = (self.xq.device_ptr(), self.xs.device_ptr(), self.xq2.device_ptr(), self.xs2.device_ptr());
        let cfg = LaunchConfig::linear(((rows * HIDDEN / 16).div_ceil(256) as u32).min(48 * 16), 256).with_pdl(true);
        unsafe { stream.launch(&k.quant_x2, &cfg, &mut args![x, rows_i, in_gu, ri, xq, xs, xq2, xs2])? };
        Ok(())
    }

    unsafe fn plan(&self, stream: &Stream, k: &PrefillKernels, ids: CUdeviceptr, rows: usize, pdl: bool) -> Result<()> {
        let rows_i = rows as i32;
        let nblk = rows.div_ceil(ROWS_PER_BLOCK) as u32;
        let nblk_i = nblk as i32;
        let (bc, bb, pp) = (self.block_cnt.device_ptr(), self.block_base.device_ptr(), self.plan.device_ptr());
        let (mr, mk, po) = (self.member_row.device_ptr(), self.member_rank.device_ptr(), self.pos_of.device_ptr());
        unsafe {
            stream.launch(&k.count, &LaunchConfig::linear(nblk, 256).with_pdl(pdl), &mut args![ids, rows_i, bc])?;
            stream.launch(&k.scan, &LaunchConfig::linear(1, 512).with_pdl(true), &mut args![bc, nblk_i, pp, bb])?;
            stream.launch(&k.place, &LaunchConfig::linear(nblk, 256).with_pdl(true), &mut args![ids, rows_i, bb, mr, mk, po])?;
        }
        Ok(())
    }

    /// `x`: rows to quantise first, or None if `route` has quantised them.
    #[allow(clippy::too_many_arguments)]
    unsafe fn experts(
        &self,
        stream: &Stream,
        k: &PrefillKernels,
        layer: &MoeLayerRef,
        x: Option<CUdeviceptr>,
        ids: CUdeviceptr,
        w: CUdeviceptr,
        rows: usize,
        pdl: bool,
        shared: Option<(CUdeviceptr, usize)>,
        out: CUdeviceptr,
        ld_out: usize,
    ) -> Result<()> {
        assert!(rows >= 1 && rows <= self.max_rows && !self.fp8);
        assert!(ld_out >= HIDDEN && ld_out % 8 == 0);
        let rows_i = rows as i32;
        let (sy, ld_sy) = shared.map_or((0, 0i32), |(p, ld)| (p, ld as i32));
        let (swp, ld_o) = (self.shared_w.device_ptr(), ld_out as i32);
        let (pp, mr, po) = (self.plan.device_ptr(), self.member_row.device_ptr(), self.pos_of.device_ptr());
        let (xq, xs, hq, hs) = (self.xq.device_ptr(), self.xs.device_ptr(), self.hq.device_ptr(), self.hs.device_ptr());
        let y = self.y.device_ptr();
        let (we, s2) = (layer.experts, layer.scale2);
        let (in_gu, in_dn) = (layer.input_scale_gu, layer.input_scale_dn);
        let gemm = LaunchConfig { shared_mem_bytes: GEMM_SMEM, ..LaunchConfig::linear(k.gemm_blocks, 512) }.with_pdl(true);
        let wide = |n: usize| LaunchConfig::linear((n.div_ceil(256) as u32).min(48 * 16), 256).with_pdl(true);
        unsafe {
            self.plan(stream, k, ids, rows, pdl)?;
            // The row scales were written by route() when it quantised the rows.
            let mut ri = if self.row_scales { self.row_in.device_ptr() } else { 0 as CUdeviceptr };
            if let Some(x) = x {
                ri = self.launch_row_scale(stream, k, x, rows, in_gu, true)?;
                if self.residual {
                    self.launch_quant_x2(stream, k, x, rows, in_gu, ri)?;
                } else {
                    stream.launch(&k.quant_x, &wide(rows * HIDDEN / 16), &mut args![x, rows_i, in_gu, ri, xq, xs])?;
                }
            }
            let (xq2, xs2) = if self.residual { (self.xq2.device_ptr(), self.xs2.device_ptr()) } else { (0, 0) };
            stream.launch(&k.gu, &gemm, &mut args![xq, xs, pp, mr, we, s2, in_gu, in_dn, hq, hs, ri, xq2, xs2])?;
            stream.launch(&k.dn, &gemm, &mut args![hq, hs, pp, we, s2, in_dn, y])?;
            if out != 0 {
                stream.launch(&k.finalize, &wide(rows * HIDDEN / 8), &mut args![y, po, w, rows_i, sy, ld_sy, swp, out, ld_o])?;
            }
        }
        Ok(())
    }
}
