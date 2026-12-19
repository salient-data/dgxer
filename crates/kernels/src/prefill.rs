//! Shapes, buffer sizes and TMA tensor maps for the FP8 prefill kernels in
//! `kernels/prefill.cu` (symbols `pf_*` in [`crate::names`]).
//!
//! A prefill GEMM `y = x W^T` reads:
//! - the packed FP8 weight `W` (strip layout, `kernels/stream.cuh`) through a
//!   3-D tensor map ([`weight_map`]), and its scales transposed by
//!   `pf_scales_t` into `swT [2][KSB][ldsw]` (scale, then 1 / scale);
//! - the activations quantised by `pf_quant` (or `pf_hc_norm_quant`) into
//!   FP8 `q [M][K]` through a 2-D tensor map ([`act_map`]), with scales
//!   `sx [2][KSB][ldsx]`.
//!
//! Every GEMM kernel runs [`GEMM_THREADS`] threads with [`GEMM_SMEM_BYTES`]
//! of dynamic shared memory, one CTA per 128 x 256 output tile
//! ([`gemm_grid`]).

use cudarc::driver::sys;

pub const GEMM_THREADS: u32 = 256;
/// `sizeof(pf::Smem)`.
pub const GEMM_SMEM_BYTES: u32 = 101_376;
/// `pf_hc_up` / `pf_hc_up_q`: 64-row tiles, 2 stages, two CTAs per SM
/// (`sizeof(pf::Smem<64, 2>)`); its activation map is [`act_map_rows`] with 64.
pub const UP_SMEM_BYTES: u32 = 43_008;
pub const UP_TILE_M: usize = 64;
pub const TILE_M: usize = 128;
pub const TILE_STRIPS: usize = 32;
/// Activation quantisation group and weight scale block along K.
pub const QK: usize = 128;
/// Default tile band (M tiles that share L2 while weights stream).
pub const BAND: i32 = 32;

/// Tile band for a GEMM with K inputs: the band's FP8 activations (band x 128
/// rows x K bytes) stay within about 8 MB of the 24 MB L2 while the weights
/// stream past. Measured at M = 8192: proj_out (K 6144) 2.4 -> 1.6 ms and
/// hc_pre down (K 10240) 0.97 -> 0.61 ms against a band of 32.
pub fn band_for(k: usize) -> i32 {
    ((8usize << 20) / (TILE_M * k)).clamp(2, 32) as i32
}

pub const QUANT_THREADS: u32 = 256;
pub const HC_NORM_THREADS: u32 = 256;
/// Column strips per hyper-connection stream (HIDDEN / 8; Qwen3.8: 320).
pub const HC_STRIPS_PER_STREAM: usize = dgx_shapes::HIDDEN / crate::dense::STRIP_ROWS;

/// Scale blocks along K.
pub fn ksb(k: usize) -> usize {
    k.div_ceil(QK)
}

/// Row stride of the activation scales `sx`: M rounded up to a tile.
pub fn ldsx(m: usize) -> usize {
    m.div_ceil(TILE_M) * TILE_M
}

/// Floats in `sx` for M rows and K inputs.
pub fn sx_floats(m: usize, k: usize) -> usize {
    2 * ksb(k) * ldsx(m)
}

/// Row stride of the transposed weight scales `swT`: strips rounded up to a tile.
pub fn ldsw(strips: usize) -> usize {
    strips.div_ceil(TILE_STRIPS) * TILE_STRIPS
}

/// Floats in `swT`.
pub fn swt_floats(strips: usize, k: usize) -> usize {
    2 * ksb(k) * ldsw(strips)
}

/// `pf_quant` grid for M rows and K inputs (one warp per row per 128 inputs).
pub fn quant_grid(m: usize, k: usize) -> u32 {
    (m * ksb(k)).div_ceil(8) as u32
}

/// GEMM grid: output tiles. `n_tiles` is `strips.div_ceil(32)` for the plain
/// kernels and 40 for `pf_hc_up`.
pub fn gemm_grid(m: usize, n_tiles: usize) -> u32 {
    (m.div_ceil(TILE_M) * n_tiles) as u32
}

/// `pf_hc_up` / `pf_hc_up_q` grid: 64-row tiles x 40 column tiles.
pub fn up_grid(m: usize) -> u32 {
    (m.div_ceil(UP_TILE_M) * (HC_STRIPS_PER_STREAM / 8)) as u32
}

/// `pf_gemm_swiglu` grid for a gate_up weight of `strips` strips (gate then up):
/// 16 gate/up strip pairs per tile.
pub fn swiglu_grid(m: usize, strips: usize) -> u32 {
    (m.div_ceil(TILE_M) * (strips / 2).div_ceil(16)) as u32
}

pub fn n_tiles(strips: usize) -> usize {
    strips.div_ceil(TILE_STRIPS)
}

/// Tensor map over quantised activations `q [M][K]` (bytes): 64 x 128 boxes,
/// 64-byte swizzle.
///
/// # Safety
/// `q` must be a device pointer to at least `m * k` bytes, 16-byte aligned,
/// valid for as long as the map is used.
pub unsafe fn act_map(q: sys::CUdeviceptr, m: usize, k: usize) -> Result<sys::CUtensorMap, sys::CUresult> {
    // SAFETY: as act_map_rows.
    unsafe { act_map_rows(q, m, k, TILE_M as u32) }
}

/// [`act_map`] with boxes of `rows` rows (64 for `pf_hc_up` and `pf_hc_up_q`).
///
/// # Safety
/// As [`act_map`].
pub unsafe fn act_map_rows(q: sys::CUdeviceptr, m: usize, k: usize, rows: u32) -> Result<sys::CUtensorMap, sys::CUresult> {
    assert!(k.is_multiple_of(64) && q.is_multiple_of(16));
    let dims = [k as u64, m as u64];
    let strides = [k as u64];
    let boxd = [64u32, rows];
    // SAFETY: the caller guarantees `q`.
    unsafe {
        encode(sys::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8, q, &dims, &strides, &boxd,
               sys::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B)
    }
}

/// Tensor map over a packed weight with `strips` strips and `k` inputs:
/// boxes of `box_strips` strips x one 512-byte chunk (32 for the plain GEMMs,
/// 8 for `pf_hc_up`).
///
/// # Safety
/// `w` must be a device pointer to the packed weight, valid while the map is used.
pub unsafe fn weight_map(w: sys::CUdeviceptr, strips: usize, k: usize, box_strips: u32)
    -> Result<sys::CUtensorMap, sys::CUresult> {
    assert!(k.is_multiple_of(64) && w.is_multiple_of(16));
    let kch = (k / 64) as u64;
    let dims = [128u64, kch, strips as u64];
    let strides = [512u64, kch * 512];
    let boxd = [128u32, 1, box_strips];
    // SAFETY: the caller guarantees `w`.
    unsafe {
        encode(sys::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT32, w, &dims, &strides, &boxd,
               sys::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE)
    }
}

unsafe fn encode(dtype: sys::CUtensorMapDataType, ptr: sys::CUdeviceptr, dims: &[u64], strides: &[u64], boxd: &[u32],
                 swizzle: sys::CUtensorMapSwizzle) -> Result<sys::CUtensorMap, sys::CUresult> {
    // SAFETY: CUtensorMap is plain data; the driver fills it.
    let mut map: sys::CUtensorMap = unsafe { std::mem::zeroed() };
    let es = [1u32; 3];
    let r = unsafe {
        sys::cuTensorMapEncodeTiled(
            &mut map,
            dtype,
            dims.len() as u32,
            ptr as *mut std::ffi::c_void,
            dims.as_ptr(),
            strides.as_ptr(),
            boxd.as_ptr(),
            es.as_ptr(),
            sys::CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle,
            sys::CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            sys::CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    if r == sys::CUresult::CUDA_SUCCESS { Ok(map) } else { Err(r) }
}
