//! BF16-weight prefill GEMMs (bf16 dense mode, family 3, gemm_tile's BF mode): `pf_gemm_bf16_w16`, `pf_proj_out_w16` and
//! `pf_gemm_swiglu_w16`, on synthetic BF16 weights packed by `gemv_pack_bf16` (no checkpoint needed). Checks:
//!
//! - precision, against the float64 product of the BF16 values: the prefill gate (`prefill_gate`: G1
//!   the base tolerance, G2 the FP32 accumulation bound 2 (K + 64) 2^-24 sum|w x| on every output, G3 at most one BF16
//!   step wherever |y| >= 1e-3 sum|w x|), at production K (`dense::IN_K`, `dense::PROJ_OUT_K`) and at K = 320 (10
//!   k-tiles: a short pipeline). An earlier version used dense_bf16's 1-ulp gate, which a correct single-accumulator sum cannot
//!   meet on heavily cancelling outputs; `emulation_of_a_correct_kernel_passes_the_prefill_gate` (CPU) checks the
//!   gate against a host FP32 sequential sum on each test's own data;
//! - shapes: M not a multiple of the 128-row tile (64, 100, 129, 300), a partial last N tile (101 strips = 3 x 32
//!   + 5), PAIRS with S/2 not a multiple of 16 (75 strips per half);
//! - every output row is the same bits for every M (the summation order is fixed: K in input order);
//! - `pf_gemm_swiglu_w16`'s h equals bf16(silu(g) u) computed on the host from g, u taken from
//!   `pf_gemm_bf16_w16` on the same packed weight (same rows, same order, so the same FP32 sums), within one BF16
//!   step (the device's __expf and division against float64);
//! - `pf_proj_out_w16` with a zero residual and zero injection (each stream's gate 2 sigmoid(0) = 1) stores
//!   bf16(y) in all streams;
//! - Qwen4 builds: a row scale (`DGX_RS_PARAM`) multiplies the K-complete FP32 sum before the BF16 store
//!   (the gate on y rs). Qwen3.8 builds have no row-scale parameter; the test reports that and passes.
//!
//! Report only: how many `pf_gemm_bf16_w16` outputs differ from `gemv_in_bf16`'s on the same rows (the two sum in
//! different orders). Needs a GPU; GPU memory stays under 1 GB.

use std::ffi::CStr;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::{dense, dense::bf16w, names, prefill as pf};

mod bf16_gate;
use bf16_gate::*;

const IN_K: usize = dense::IN_K;
const PO_K: usize = dense::PROJ_OUT_K;
const PO_N: usize = dense::PROJ_OUT_N;
const HC: usize = dgx_shapes::HC;
/// M values: below one tile, not a tile multiple, one row past a tile, several tiles.
const MS: [usize; 5] = [64, 100, 128, 129, 300];
/// 101 strips: three full 32-strip N tiles and a partial one of 5.
const ROWS: usize = 808;

static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Env {
    ctx: Arc<Context>,
    module: Arc<Module>,
    stream: Stream,
    _serial: std::sync::MutexGuard<'static, ()>,
}

fn env() -> Env {
    let serial = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = Context::new(0).expect("CUDA context");
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).expect("load fatbin");
    let stream = Stream::new(&ctx).unwrap();
    Env { ctx, module, stream, _serial: serial }
}

fn upload<T: Copy>(ctx: &Arc<Context>, v: &[T]) -> DeviceBuffer<T> {
    let mut b = DeviceBuffer::alloc(ctx, v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}

fn zeros<T: Copy>(ctx: &Arc<Context>, n: usize) -> DeviceBuffer<T> {
    let mut b = DeviceBuffer::alloc(ctx, n.max(1)).unwrap();
    b.memset_u8(0).unwrap();
    b
}

fn gemm_cfg(grid: u32) -> LaunchConfig {
    LaunchConfig { grid: (grid, 1, 1), block: (pf::GEMM_THREADS, 1, 1), shared_mem_bytes: pf::GEMM_SMEM_BYTES, pdl: true }
}

fn function(e: &Env, name: &CStr) -> dgx_gpu::Function {
    let f = e.module.function(name).unwrap();
    f.set_max_dynamic_shared_mem(pf::GEMM_SMEM_BYTES).unwrap();
    f
}

// --- data ------------------------------------------------------------------------

/// xorshift64*, standard normal by Box-Muller (as tests/dense_bf16.rs).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn u(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f32 {
        ((-2.0 * self.u().ln()).sqrt() * (2.0 * std::f64::consts::PI * self.u()).cos()) as f32
    }
    /// BF16 values, normal times `scale`, every 997th one 30 times larger (outliers, as in real weights).
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|i| bf16_bits(self.normal() * scale * if i % 997 == 0 { 30.0 } else { 1.0 })).collect()
    }
}

/// gemv_pack_bf16 of a row-major BF16 [rows][k] matrix: (packed bytes, strips).
fn pack_bf16(e: &Env, w: &[u16], rows: usize, k: usize) -> (DeviceBuffer<u8>, usize) {
    let strips = dense::strips(rows);
    let wd = zeros::<u8>(&e.ctx, bf16w::packed_bytes(strips, k));
    let src = upload(&e.ctx, w);
    let f = e.module.function(names::GEMV_PACK_BF16).unwrap();
    let cfg = LaunchConfig { grid: dense::pack_grid(rows, k), block: (dense::PACK_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
    let (sp, n, kk, lds, dp, s0) = (src.device_ptr(), rows as i32, k as i32, k as i64, wd.device_ptr(), 0i32);
    unsafe { e.stream.launch(&f, &cfg, &mut args![sp, n, kk, lds, dp, s0]).unwrap() };
    e.stream.synchronize().unwrap();
    (wd, strips)
}

// --- runs ----------------------------------------------------------------------------

/// pf_gemm_bf16_w16 of x [m][k] (BF16, row stride k) with a packed weight: out [m][strips * 8]. `rs` is the
/// row-scale pointer (Qwen4 builds; 0 = none).
fn gemm_run(e: &Env, w: &DeviceBuffer<u8>, strips: usize, k: usize, x: &DeviceBuffer<u16>, m: usize, rs: u64) -> Vec<u16> {
    let n = strips * 8;
    let out = zeros::<u16>(&e.ctx, m * n);
    let f = function(e, names::PF_GEMM_BF16_W16);
    let amap = unsafe { pf::act_map_bf16(x.device_ptr(), m, k, k, pf::TILE_M as u32).unwrap() };
    let bmap = unsafe { pf::weight_map_bf16(w.device_ptr(), strips, k, 32).unwrap() };
    let (mm, kk, ss, op, ldo, band) = (m as i32, k as i32, strips as i32, out.device_ptr(), n as i32, pf::band_for(k));
    unsafe {
        dgx_gpu::launch_plus!(e.stream, &f, &gemm_cfg(pf::gemm_grid(m, pf::n_tiles(strips))), dgx_shapes::IS_QWEN4, rs;
            amap, bmap, mm, kk, ss, op, ldo, band)
        .unwrap()
    };
    e.stream.synchronize().unwrap();
    out.to_vec().unwrap()
}

/// Runs `gemm_run` for every M in MS on rows 0..M of x [300][k]; asserts every row is the same bits for every
/// M; returns the M = 300 output.
fn gemm_all_m(what: &str, e: &Env, w: &DeviceBuffer<u8>, strips: usize, k: usize, x: &DeviceBuffer<u16>) -> Vec<u16> {
    let n = strips * 8;
    let full = gemm_run(e, w, strips, k, x, 300, 0);
    for m in MS {
        let got = gemm_run(e, w, strips, k, x, m, 0);
        assert!(got[..] == full[..m * n], "{what} M={m}: rows differ from the M=300 run's");
    }
    println!("{what}: rows bit-identical for M in {MS:?}");
    full
}

// --- each test's data (shared with the CPU emulation below) -------------------------------------

/// pf_gemm_bf16_w16 tests: W [ROWS][k], x [300][k].
fn gemm_data(k: usize, seed: u64) -> (Vec<u16>, Vec<u16>) {
    let mut rng = Rng(seed);
    let w = rng.bf16s(ROWS * k, 0.02);
    (w, rng.bf16s(300 * k, 1.0))
}

/// The row-scale test: W [ROWS][IN_K], x [129][IN_K], row scales [ROWS] in [0.5, 2).
fn rs_data() -> (Vec<u16>, Vec<u16>, Vec<f32>) {
    let mut rng = Rng(23);
    let w = rng.bf16s(ROWS * IN_K, 0.02);
    let xh = rng.bf16s(129 * IN_K, 1.0);
    let rs: Vec<f32> = (0..ROWS).map(|_| (0.5 + 1.5 * rng.u()) as f32).collect();
    (w, xh, rs)
}

/// The proj_out test: W [PO_N][PO_K], x [129][PO_K].
fn po_data() -> (Vec<u16>, Vec<u16>) {
    let mut rng = Rng(24);
    let w = rng.bf16s(PO_N * PO_K, 0.02);
    (w, rng.bf16s(129 * PO_K, 1.0))
}

/// The SwiGLU tests: gate_proj [inter][IN_K] then up_proj [inter][IN_K], x [300][IN_K].
fn swiglu_data(inter: usize, seed: u64) -> (Vec<u16>, Vec<u16>) {
    let mut rng = Rng(seed);
    let w = rng.bf16s(2 * inter * IN_K, 0.02);
    (w, rng.bf16s(300 * IN_K, 1.0))
}

// --- pf_gemm_bf16_w16 --------------------------------------------------------------------------

fn gemm_case(what: &str, k: usize, seed: u64) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let e = env();
    let (w, xh) = gemm_data(k, seed);
    let x = upload(&e.ctx, &xh);
    let (wd, strips) = pack_bf16(&e, &w, ROWS, k);
    assert_eq!(strips, 101);
    let got = gemm_all_m(what, &e, &wd, strips, k, &x);
    let (y, s) = product_f64(&w, &xh, ROWS, k, 300);
    prefill_gate(what, &got, &y, &s, k, ROWS);
    (w, xh, got)
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_gemm_w16_matches_the_f64_product() {
    let (w, xh, got) = gemm_case("pf_gemm_bf16_w16 K in", IN_K, 21);
    // Report only: against gemv_in_bf16_m32 on rows 0-31 (a different summation order).
    let e = env();
    let (wd, strips) = pack_bf16(&e, &w, ROWS, IN_K);
    let x = upload(&e.ctx, &xh[..32 * IN_K]);
    let out = zeros::<u16>(&e.ctx, 32 * ROWS);
    let f = e.module.function(names::GEMV_IN_BF16[2]).unwrap();
    let cfg = LaunchConfig { grid: (dense::GRID, 1, 1), block: (dense::IN_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
    let (wp, sp, st, xp, ldx, mm, op, ldo) =
        (wd.device_ptr(), 0u64, strips as i32, x.device_ptr(), IN_K as i32, 32i32, out.device_ptr(), ROWS as i32);
    unsafe { dgx_gpu::launch_plus!(e.stream, &f, &cfg, dgx_shapes::IS_QWEN4, 0u64; wp, sp, st, xp, ldx, mm, op, ldo).unwrap() };
    e.stream.synchronize().unwrap();
    let dec = out.to_vec().unwrap();
    let differ = (0..32 * ROWS).filter(|&i| got[i] != dec[i]).count();
    let far = (0..32 * ROWS).filter(|&i| !within_one_step(got[i], dec[i])).count();
    println!("pf_gemm_bf16_w16 vs gemv_in_bf16 (report only): {differ} of {} outputs differ, {far} by more than one BF16 step", 32 * ROWS);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_gemm_w16_short_k_matches_the_f64_product() {
    gemm_case("pf_gemm_bf16_w16 K 320", 320, 22);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_gemm_w16_row_scale() {
    if !dgx_shapes::IS_QWEN4 {
        println!("pf_gemm_bf16_w16 row scale: not a Qwen4 build (no row-scale parameter)");
        return;
    }
    let e = env();
    let (k, m) = (IN_K, 129);
    let (w, xh, rs) = rs_data();
    let x = upload(&e.ctx, &xh);
    let (wd, strips) = pack_bf16(&e, &w, ROWS, k);
    let rsd = upload(&e.ctx, &rs);
    let got = gemm_run(&e, &wd, strips, k, &x, m, rsd.device_ptr());
    let (ys, ss) = scaled_product(&w, &xh, &rs, m);
    prefill_gate("pf_gemm_bf16_w16 row scale", &got, &ys, &ss, k, ROWS);
}

/// The float64 product and scale of the row-scale test, both times the row scale.
fn scaled_product(w: &[u16], xh: &[u16], rs: &[f32], m: usize) -> (Vec<f64>, Vec<f64>) {
    let (y, s) = product_f64(w, xh, ROWS, IN_K, m);
    ((0..m * ROWS).map(|i| y[i] * rs[i % ROWS] as f64).collect(), (0..m * ROWS).map(|i| s[i] * rs[i % ROWS] as f64).collect())
}

// --- pf_proj_out_w16 ---------------------------------------------------------------------------

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_proj_out_w16_matches_the_f64_product() {
    let e = env();
    let mmax = 129;
    let (w, xh) = po_data();
    let x = upload(&e.ctx, &xh);
    let (wd, strips) = pack_bf16(&e, &w, PO_N, PO_K);
    let f = function(&e, names::PF_PROJ_OUT_W16);
    let bmap = unsafe { pf::weight_map_bf16(wd.device_ptr(), strips, PO_K, 32).unwrap() };
    // A zero residual and zero injection: each stream's gate is 2 sigmoid(0) = 1, so every stream gets bf16(y).
    let inj = zeros::<u16>(&e.ctx, mmax * HC);
    let run = |m: usize| -> Vec<u16> {
        let xo = zeros::<u16>(&e.ctx, m * HC * PO_N);
        let amap = unsafe { pf::act_map_bf16(x.device_ptr(), m, PO_K, PO_K, pf::TILE_M as u32).unwrap() };
        let (mm, kk, ss, xp, ldx, ip, ldi, band) =
            (m as i32, PO_K as i32, strips as i32, xo.device_ptr(), (HC * PO_N) as i32, inj.device_ptr(), HC as i32, pf::band_for(PO_K));
        unsafe {
            dgx_gpu::launch_plus!(e.stream, &f, &gemm_cfg(pf::gemm_grid(m, pf::n_tiles(strips))), dgx_shapes::IS_QWEN4, 0u64;
                amap, bmap, mm, kk, ss, xp, ldx, ip, ldi, band)
            .unwrap()
        };
        e.stream.synchronize().unwrap();
        xo.to_vec().unwrap()
    };
    let full = run(mmax);
    for m in [64, 100] {
        assert!(run(m)[..] == full[..m * HC * PO_N], "pf_proj_out_w16 M={m}: rows differ from the M={mmax} run's");
    }
    println!("pf_proj_out_w16: rows bit-identical for M in [64, 100, {mmax}]");
    let (y, s) = product_f64(&w, &xh, PO_N, PO_K, mmax);
    for st in 0..HC {
        let stream: Vec<u16> = (0..mmax).flat_map(|r| full[r * HC * PO_N + st * PO_N..][..PO_N].to_vec()).collect();
        prefill_gate(&format!("pf_proj_out_w16 stream {st}"), &stream, &y, &s, PO_K, PO_N);
    }
}

// --- pf_gemm_swiglu_w16 ------------------------------------------------------------------------

fn swiglu_case(inter: usize, seed: u64) {
    let e = env();
    let (k, m) = (IN_K, 300);
    // gate_proj [inter][k] then up_proj [inter][k]: S/2 = inter / 8 strips each.
    let (w, xh) = swiglu_data(inter, seed);
    let x = upload(&e.ctx, &xh);
    let (wd, strips) = pack_bf16(&e, &w, 2 * inter, k);
    assert_eq!(strips, 2 * inter / 8);
    let what = format!("pf_gemm_swiglu_w16 inter {inter}");
    let f = function(&e, names::PF_GEMM_SWIGLU_W16);
    let bmap = unsafe { pf::weight_map_bf16(wd.device_ptr(), strips, k, 16).unwrap() };
    let run = |m: usize| -> Vec<u16> {
        let h = zeros::<u16>(&e.ctx, m * inter);
        let amap = unsafe { pf::act_map_bf16(x.device_ptr(), m, k, k, pf::TILE_M as u32).unwrap() };
        let (mm, kk, ss, hp, ldh, band) = (m as i32, k as i32, strips as i32, h.device_ptr(), inter as i32, pf::band_for(k));
        unsafe {
            dgx_gpu::launch_plus!(e.stream, &f, &gemm_cfg(pf::swiglu_grid(m, strips)), dgx_shapes::IS_QWEN4, 0u64;
                amap, bmap, mm, kk, ss, hp, ldh, band)
            .unwrap()
        };
        e.stream.synchronize().unwrap();
        h.to_vec().unwrap()
    };
    let full = run(m);
    for mm in MS {
        assert!(run(mm)[..] == full[..mm * inter], "{what} M={mm}: rows differ from the M={m} run's");
    }
    println!("{what}: rows bit-identical for M in {MS:?}");
    // g and u from the plain GEMM on the same packed weight: columns 0..inter are g, inter.. are u.
    let gu = gemm_run(&e, &wd, strips, k, &x, m, 0);
    let (y, s) = product_f64(&w, &xh, 2 * inter, k, m);
    prefill_gate(&format!("{what} g u"), &gu, &y, &s, k, 2 * inter);
    let (mut exact, mut step) = (0usize, 0usize);
    for r in 0..m {
        for j in 0..inter {
            let (g, u) = (bf(gu[r * 2 * inter + j]) as f64, bf(gu[r * 2 * inter + inter + j]) as f64);
            let want = bf16_rn_f64(g / (1.0 + (-g).exp()) * u);
            let got = full[r * inter + j];
            assert!(within_one_step(got, want), "{what} h[{r}][{j}]: {} (0x{got:04x}), host {} (0x{want:04x}), g {g}, u {u}", bf(got), bf(want));
            if got == want || (got & 0x7fff == 0 && want & 0x7fff == 0) { exact += 1 } else { step += 1 }
        }
    }
    println!("{what}: h {} outputs, {exact} equal to bf16(silu(g) u) on the host from pf_gemm_bf16_w16's g, u, {step} one BF16 step", m * inter);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_swiglu_w16_matches_the_host() {
    swiglu_case(640, 25);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_swiglu_w16_partial_pairs() {
    // 75 strips per half: the last PAIRS tile holds 11 of its 16 pairs.
    swiglu_case(600, 26);
}

// --- the "a correct kernel passes" dry (CPU only) ---------------------------------------------------

/// A required condition: each GPU test's own data through `emulate_f32_sequential`,
/// gated by the same `prefill_gate`; every gate must pass, or the gate (not a kernel) is mis-specified. CPU only: run it
/// with (`--ignored --exact emulation_of_a_correct_kernel_passes_the_prefill_gate`).
#[test]
#[ignore = "CPU emulation dry (no GPU): run on its own, outside takes"]
fn emulation_of_a_correct_kernel_passes_the_prefill_gate() {
    for (what, k, seed) in [("pf_gemm_bf16_w16 K in (emulation)", IN_K, 21u64), ("pf_gemm_bf16_w16 K 320 (emulation)", 320, 22)] {
        let (w, xh) = gemm_data(k, seed);
        let (y, s) = product_f64(&w, &xh, ROWS, k, 300);
        prefill_gate(what, &emulate_f32_sequential(&w, &xh, ROWS, k, 300, None), &y, &s, k, ROWS);
    }
    if dgx_shapes::IS_QWEN4 {
        let (w, xh, rs) = rs_data();
        let (ys, ss) = scaled_product(&w, &xh, &rs, 129);
        prefill_gate("pf_gemm_bf16_w16 row scale (emulation)", &emulate_f32_sequential(&w, &xh, ROWS, IN_K, 129, Some(&rs)), &ys, &ss, IN_K, ROWS);
    }
    let (w, xh) = po_data();
    let (y, s) = product_f64(&w, &xh, PO_N, PO_K, 129);
    // Every stream of the zero-residual, zero-injection test stores bf16(y): one gate covers all HC streams.
    prefill_gate("pf_proj_out_w16 (emulation)", &emulate_f32_sequential(&w, &xh, PO_N, PO_K, 129, None), &y, &s, PO_K, PO_N);
    for (inter, seed) in [(640usize, 25u64), (600, 26)] {
        let (w, xh) = swiglu_data(inter, seed);
        let (y, s) = product_f64(&w, &xh, 2 * inter, IN_K, 300);
        prefill_gate(&format!("pf_gemm_swiglu_w16 inter {inter} g u (emulation)"), &emulate_f32_sequential(&w, &xh, 2 * inter, IN_K, 300, None), &y, &s, IN_K, 2 * inter);
    }
}
