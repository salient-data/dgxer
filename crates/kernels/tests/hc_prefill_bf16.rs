//! The BF16-weight prefill path of hc_pre (bf16 dense mode, family 4): `pf_hc_norm_w16`, `pf_hc_combine_norm_w16`,
//! `pf_moe_finalize_hc_w16` (xn stored as BF16 instead of FP8), `pf_hc_down_w16` and `pf_hc_up_w16` (gemm_tile's BF
//! mode), on synthetic data and BF16 weights packed by `gemv_pack_bf16` (no checkpoint needed). Checks:
//!
//! - the norm kernels against their FP8 twins on the same inputs: rrms and the written-back residual X bit-identical
//!   (the same code, so any difference is a W16-mode bug), and every xn equal bit for bit to
//!   bf16(y + y w), y = x rrms, computed on the host in FP32 (as the kernel: y rounded, then one fused multiply-add);
//! - `pf_hc_down_w16` (with and without the inject rows): the plain GEMM `pf_gemm_bf16_w16` on the same packed weight
//!   gives the same FP32 sums in the same order, so its BF16 outputs T pass the prefill gate (tests/bf16_gate) against
//!   the float64 product, `inj` equals T's inject columns bit for bit, and `act` is bf16(silu(T / HC)) within one BF16
//!   step of the host's float64 value (the device's __expf and division);
//! - `pf_hc_up_w16` (STREAMS tiles, 64-row tiles, two stages): the gate g from `pf_gemm_bf16_w16` on the up weight
//!   passes the prefill gate (K = RANK), and block_in = bf16(1/HC sum_s sigmoid(g_s) xn_s) passes the mix gate
//!   (tests/bf16_gate) against the host's float64 value from those g and the device's rrms (an earlier "within one
//!   BF16 step" check cannot hold where the 4 terms cancel: block_in[40][1606] on Qwen3.8 is 1.85e-7 of sum|terms|);
//! - on CPU, `emulation_of_a_correct_kernel_passes_the_prefill_gate`: a correct FP32 kernel emulated on the T, act, g
//!   and block_in tests' own data passes the same checks;
//! - every output row is the same bits for every M (64, 100, 129: tiles of 128 and of 64 rows, partial last tiles).
//!
//! Shapes are the build's (`dgx_shapes::HIDDEN`, `HC`, `RANK`, `TOPK`), so the tests run on both models. Needs a GPU;
//! GPU memory stays under 1 GB.

use std::ffi::CStr;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::{dense, dense::bf16w, names, prefill as pf};

mod bf16_gate;
use bf16_gate::*;

const HS: usize = dgx_shapes::HIDDEN;
const HC: usize = dgx_shapes::HC;
const HD: usize = dgx_shapes::XW;
const RANK: usize = dgx_shapes::RANK;
const TOPK: usize = dgx_shapes::TOPK;
const MS: [usize; 3] = [64, 100, 129];
const MMAX: usize = 129;
const EPS: f32 = 1e-6;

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

fn up_cfg(grid: u32) -> LaunchConfig {
    LaunchConfig { grid: (grid, 1, 1), block: (pf::GEMM_THREADS, 1, 1), shared_mem_bytes: pf::UP_SMEM_BYTES, pdl: true }
}

fn norm_cfg(m: usize) -> LaunchConfig {
    LaunchConfig::linear(m as u32, pf::HC_NORM_THREADS)
}

fn function(e: &Env, name: &CStr, smem: u32) -> dgx_gpu::Function {
    let f = e.module.function(name).unwrap();
    f.set_max_dynamic_shared_mem(smem).unwrap();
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
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|i| bf16_bits(self.normal() * scale * if i % 997 == 0 { 30.0 } else { 1.0 })).collect()
    }
    /// A residual [m][HD]: stream s at scale 1, 4, 12, 40 (as tests/prefill.rs's residual).
    fn residual(&mut self, m: usize) -> Vec<u16> {
        let sc = [1.0f32, 4.0, 12.0, 40.0];
        (0..m * HD).map(|i| bf16_bits(self.normal() * sc[(i % HD) / HS % 4])).collect()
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

fn same_bf16(a: u16, b: u16) -> bool {
    a == b || (a & 0x7fff == 0 && b & 0x7fff == 0)
}

/// The hc_down tests' data: W [rows][HD] (rows = RANK + HC with the inject rows), x [MMAX][HD].
fn down_data(inject: bool, seed: u64) -> (Vec<u16>, Vec<u16>, usize) {
    let mut rng = Rng(seed);
    let rows = if inject { RANK + HC } else { RANK };
    let w = rng.bf16s(rows * HD, 0.01);
    (w, rng.bf16s(MMAX * HD, 1.0), rows)
}

/// The kernel's xn: bf16(y + y w) with y = x rrms rounded to FP32, then one fused multiply-add.
fn xn_host(x: u16, r: f32, w: u16) -> u16 {
    let y = bf(x) * r;
    bf16_bits(y.mul_add(bf(w), y))
}

/// Asserts xn [m][HD] equals xn_host of X and rrms for every output; returns the count.
fn check_xn(what: &str, xn: &[u16], x: &[u16], rrms: &[f32], norm: &[u16], m: usize) -> usize {
    for r in 0..m {
        for c in 0..HD {
            let want = xn_host(x[r * HD + c], rrms[r * HC + c / HS], norm[c]);
            let got = xn[r * HD + c];
            assert!(same_bf16(got, want), "{what} xn[{r}][{c}]: 0x{got:04x}, host 0x{want:04x}");
        }
    }
    m * HD
}

// --- the norm kernels against their FP8 twins -----------------------------------------------------

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_hc_norm_w16_matches_the_quant_path() {
    let e = env();
    let mut rng = Rng(41);
    let m = MMAX;
    let x = rng.residual(m);
    let norm = rng.bf16s(HD, 0.1);
    let (xd, nd) = (upload(&e.ctx, &x), upload(&e.ctx, &norm));
    let (q, sx, r1) = (zeros::<u8>(&e.ctx, m * HD), zeros::<f32>(&e.ctx, pf::sx_floats(m, HD)), zeros::<f32>(&e.ctx, m * HC));
    let (xn, r2) = (zeros::<u16>(&e.ctx, m * HD), zeros::<f32>(&e.ctx, m * HC));
    let fq = e.module.function(names::PF_HC_NORM_QUANT).unwrap();
    let fw = e.module.function(names::PF_HC_NORM_W16).unwrap();
    let (xp, ldx, mm, np, eps) = (xd.device_ptr(), HD as i32, m as i32, nd.device_ptr(), EPS);
    let (qp, sp, lds, rp1, xnp, rp2) = (q.device_ptr(), sx.device_ptr(), pf::ldsx(m) as i32, r1.device_ptr(), xn.device_ptr(), r2.device_ptr());
    unsafe {
        e.stream.launch(&fq, &norm_cfg(m), &mut args![xp, ldx, mm, np, eps, qp, sp, lds, rp1]).unwrap();
        e.stream.launch(&fw, &norm_cfg(m), &mut args![xp, ldx, mm, np, eps, xnp, rp2]).unwrap();
    }
    e.stream.synchronize().unwrap();
    let (rr1, rr2) = (r1.to_vec().unwrap(), r2.to_vec().unwrap());
    assert!(rr1.iter().zip(&rr2).all(|(a, b)| a.to_bits() == b.to_bits()), "pf_hc_norm_w16: rrms differs from pf_hc_norm_quant's");
    assert!(xd.to_vec().unwrap() == x, "pf_hc_norm_w16: X changed");
    let n = check_xn("pf_hc_norm_w16", &xn.to_vec().unwrap(), &x, &rr2, &norm, m);
    println!("pf_hc_norm_w16: rrms bit-identical to pf_hc_norm_quant over {} rows; xn {n} outputs equal to the host's bf16(y + y w)", m);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_hc_combine_norm_w16_matches_the_quant_path() {
    let e = env();
    let mut rng = Rng(42);
    let m = MMAX;
    let x = rng.residual(m);
    let norm = rng.bf16s(HD, 0.1);
    let b = rng.bf16s(m * HS, 2.0);
    let inj = rng.bf16s(m * HC, 3.0);
    let (nd, bd, id) = (upload(&e.ctx, &norm), upload(&e.ctx, &b), upload(&e.ctx, &inj));
    let fq = e.module.function(names::PF_HC_COMBINE_NORM_QUANT).unwrap();
    let fw = e.module.function(names::PF_HC_COMBINE_NORM_W16).unwrap();
    let mut total = 0;
    for with_inj in [true, false] {
        let (x1, x2) = (upload(&e.ctx, &x), upload(&e.ctx, &x));
        let (q, sx, r1) = (zeros::<u8>(&e.ctx, m * HD), zeros::<f32>(&e.ctx, pf::sx_floats(m, HD)), zeros::<f32>(&e.ctx, m * HC));
        let (xn, r2) = (zeros::<u16>(&e.ctx, m * HD), zeros::<f32>(&e.ctx, m * HC));
        let ip = if with_inj { id.device_ptr() } else { 0u64 };
        let (ldx, mm, bp, ldb, np, eps) = (HD as i32, m as i32, bd.device_ptr(), HS as i32, nd.device_ptr(), EPS);
        let (xp1, xp2, qp, sp, lds, rp1, xnp, rp2) =
            (x1.device_ptr(), x2.device_ptr(), q.device_ptr(), sx.device_ptr(), pf::ldsx(m) as i32, r1.device_ptr(), xn.device_ptr(), r2.device_ptr());
        unsafe {
            e.stream.launch(&fq, &norm_cfg(m), &mut args![xp1, ldx, mm, bp, ldb, ip, np, eps, qp, sp, lds, rp1]).unwrap();
            e.stream.launch(&fw, &norm_cfg(m), &mut args![xp2, ldx, mm, bp, ldb, ip, np, eps, xnp, rp2]).unwrap();
        }
        e.stream.synchronize().unwrap();
        let (xa, xb) = (x1.to_vec().unwrap(), x2.to_vec().unwrap());
        let (rr1, rr2) = (r1.to_vec().unwrap(), r2.to_vec().unwrap());
        assert!(xa == xb, "pf_hc_combine_norm_w16 (inj {with_inj}): written-back X differs from pf_hc_combine_norm_quant's");
        assert!(xa != x, "pf_hc_combine_norm_w16 (inj {with_inj}): X did not absorb b");
        assert!(rr1.iter().zip(&rr2).all(|(a, b)| a.to_bits() == b.to_bits()), "pf_hc_combine_norm_w16 (inj {with_inj}): rrms differs");
        total += check_xn("pf_hc_combine_norm_w16", &xn.to_vec().unwrap(), &xb, &rr2, &norm, m);
    }
    println!("pf_hc_combine_norm_w16: X and rrms bit-identical to pf_hc_combine_norm_quant with and without inj; xn {total} outputs equal to the host's bf16(y + y w)");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_moe_finalize_hc_w16_matches_the_fp8_kernel() {
    let e = env();
    let mut rng = Rng(43);
    let n = MMAX;
    let members = n * TOPK;
    let y = rng.bf16s(members * HS, 2.0);
    let pos: Vec<i32> = (0..members).map(|i| ((i as u64 * 7919 + 13) % members as u64) as i32).collect();
    let w: Vec<f32> = (0..members).map(|_| (0.02 + 0.2 * rng.u()) as f32).collect();
    let sy = rng.bf16s(n * HS, 1.0);
    let sw: Vec<f32> = (0..n).map(|_| rng.u() as f32).collect();
    let x = rng.residual(n);
    let inj = rng.bf16s(n * HC, 3.0);
    let norm = rng.bf16s(HD, 0.1);
    let (yd, pd, wd, syd, swd, id, nd) =
        (upload(&e.ctx, &y), upload(&e.ctx, &pos), upload(&e.ctx, &w), upload(&e.ctx, &sy), upload(&e.ctx, &sw), upload(&e.ctx, &inj), upload(&e.ctx, &norm));
    let fq = e.module.function(names::PF_MOE_FINALIZE_HC).unwrap();
    let fw = e.module.function(names::PF_MOE_FINALIZE_HC_W16).unwrap();
    let mut total = 0;
    for shared in [true, false] {
        let (x1, x2) = (upload(&e.ctx, &x), upload(&e.ctx, &x));
        let (q, sx, r1) = (zeros::<u8>(&e.ctx, n * HD), zeros::<f32>(&e.ctx, pf::sx_floats(n, HD)), zeros::<f32>(&e.ctx, n * HC));
        let (xn, r2) = (zeros::<u16>(&e.ctx, n * HD), zeros::<f32>(&e.ctx, n * HC));
        let (syp, ldsy) = if shared { (syd.device_ptr(), HS as i32) } else { (0u64, 0i32) };
        let (yp, po, wp, swp, ldx, mm, ip, np, eps) =
            (yd.device_ptr(), pd.device_ptr(), wd.device_ptr(), swd.device_ptr(), HD as i32, n as i32, id.device_ptr(), nd.device_ptr(), EPS);
        let (xp1, xp2, qp, sp, lds, rp1, xnp, rp2) =
            (x1.device_ptr(), x2.device_ptr(), q.device_ptr(), sx.device_ptr(), pf::ldsx(n) as i32, r1.device_ptr(), xn.device_ptr(), r2.device_ptr());
        unsafe {
            e.stream.launch(&fq, &norm_cfg(n), &mut args![yp, po, wp, syp, ldsy, swp, xp1, ldx, mm, ip, np, eps, qp, sp, lds, rp1]).unwrap();
            e.stream.launch(&fw, &norm_cfg(n), &mut args![yp, po, wp, syp, ldsy, swp, xp2, ldx, mm, ip, np, eps, xnp, rp2]).unwrap();
        }
        e.stream.synchronize().unwrap();
        let (xa, xb) = (x1.to_vec().unwrap(), x2.to_vec().unwrap());
        let (rr1, rr2) = (r1.to_vec().unwrap(), r2.to_vec().unwrap());
        assert!(xa == xb, "pf_moe_finalize_hc_w16 (shared {shared}): written-back X differs from pf_moe_finalize_hc's");
        assert!(xa != x, "pf_moe_finalize_hc_w16 (shared {shared}): X did not absorb the MoE output");
        assert!(rr1.iter().zip(&rr2).all(|(a, b)| a.to_bits() == b.to_bits()), "pf_moe_finalize_hc_w16 (shared {shared}): rrms differs");
        total += check_xn("pf_moe_finalize_hc_w16", &xn.to_vec().unwrap(), &xb, &rr2, &norm, n);
    }
    println!("pf_moe_finalize_hc_w16: X and rrms bit-identical to pf_moe_finalize_hc with and without the shared expert; xn {total} outputs equal to the host's bf16(y + y w)");
}

// --- pf_hc_down_w16 ------------------------------------------------------------------------------

/// pf_gemm_bf16_w16 of x [m][k] with a packed weight: out [m][strips * 8].
fn gemm_run(e: &Env, w: &DeviceBuffer<u8>, strips: usize, k: usize, x: &DeviceBuffer<u16>, m: usize) -> Vec<u16> {
    let n = strips * 8;
    let out = zeros::<u16>(&e.ctx, m * n);
    let f = function(e, names::PF_GEMM_BF16_W16, pf::GEMM_SMEM_BYTES);
    let amap = unsafe { pf::act_map_bf16(x.device_ptr(), m, k, k, pf::TILE_M as u32).unwrap() };
    let bmap = unsafe { pf::weight_map_bf16(w.device_ptr(), strips, k, 32).unwrap() };
    let (mm, kk, ss, op, ldo, band) = (m as i32, k as i32, strips as i32, out.device_ptr(), n as i32, pf::band_for(k));
    unsafe {
        dgx_gpu::launch_plus!(e.stream, &f, &gemm_cfg(pf::gemm_grid(m, pf::n_tiles(strips))), dgx_shapes::IS_QWEN4, 0u64;
            amap, bmap, mm, kk, ss, op, ldo, band)
        .unwrap()
    };
    e.stream.synchronize().unwrap();
    out.to_vec().unwrap()
}

fn down_case(what: &str, inject: bool, seed: u64) {
    let e = env();
    let (w, xh, rows) = down_data(inject, seed);
    let x = upload(&e.ctx, &xh);
    let (wd, strips) = pack_bf16(&e, &w, rows, HD);
    let f = function(&e, names::PF_HC_DOWN_W16, pf::GEMM_SMEM_BYTES);
    let bmap = unsafe { pf::weight_map_bf16(wd.device_ptr(), strips, HD, 32).unwrap() };
    let run_band = |m: usize, band: i32| -> (Vec<u16>, Vec<u16>) {
        let (act, inj) = (zeros::<u16>(&e.ctx, m * RANK), zeros::<u16>(&e.ctx, m * HC));
        let amap = unsafe { pf::act_map_bf16(x.device_ptr(), m, HD, HD, pf::TILE_M as u32).unwrap() };
        let (mm, ss, ap, lda, ip) = (m as i32, strips as i32, act.device_ptr(), RANK as i32, inj.device_ptr());
        unsafe { e.stream.launch(&f, &gemm_cfg(pf::gemm_grid(m, pf::n_tiles(strips))), &mut args![amap, bmap, mm, ss, ap, lda, ip, band]).unwrap() };
        e.stream.synchronize().unwrap();
        (act.to_vec().unwrap(), inj.to_vec().unwrap())
    };
    let run = |m: usize| run_band(m, pf::BAND);
    let (act, inj) = run(MMAX);
    for m in MS {
        let (a, i) = run(m);
        assert!(a[..] == act[..m * RANK] && i[..] == inj[..m * HC], "{what} M={m}: rows differ from the M={MMAX} run's");
    }
    println!("{what}: rows bit-identical for M in {MS:?}");
    // The engine's band (prefill.rs pf_hc_w16: band_for(K), 8 on Qwen4 and 6 on Qwen3.8 at K = HC x HIDDEN): the band
    // only orders the tiles, so every M's outputs must equal the band-32 run's bit for bit, and the gates below (run
    // at band 32) hold at the engine's band too.
    let prod = pf::band_for(HD);
    for m in std::iter::once(MMAX).chain(MS) {
        let (a, i) = run_band(m, prod);
        assert!(a[..] == act[..m * RANK] && i[..] == inj[..m * HC], "{what} M={m}: band {prod} differs from band {}", pf::BAND);
    }
    println!("{what}: band {prod} (the engine's, band_for({HD})) bit-identical to band {} for M in {MMAX} and {MS:?}", pf::BAND);
    // T: the same sums from the plain GEMM.
    let n = strips * 8;
    let t = gemm_run(&e, &wd, strips, HD, &x, MMAX);
    let tv: Vec<u16> = (0..MMAX).flat_map(|r| t[r * n..r * n + rows].to_vec()).collect();
    let (y, s) = product_f64(&w, &xh, rows, HD, MMAX);
    prefill_gate(&format!("{what} T"), &tv, &y, &s, HD, rows);
    let (exact, step) = act_check(what, &act, &t, n, MMAX);
    for r in 0..MMAX {
        if inject {
            for i in 0..HC {
                assert!(same_bf16(inj[r * HC + i], t[r * n + RANK + i]), "{what} inj[{r}][{i}] is not T's inject column");
            }
        }
    }
    println!(
        "{what}: act {} outputs, {exact} equal to bf16(silu(T / HC)) on the host, {step} one BF16 step; inj {} outputs equal to T",
        MMAX * RANK,
        if inject { MMAX * HC } else { 0 }
    );
}

/// Asserts every act [m][RANK] is within one BF16 step of the host's bf16(silu(T / HC)) in float64 from T [m][ld] (the
/// BF16 sums the kernel's epilogue reads); returns (exact, one step).
fn act_check(what: &str, act: &[u16], t: &[u16], ld: usize, m: usize) -> (usize, usize) {
    let (mut exact, mut step) = (0usize, 0usize);
    for r in 0..m {
        for j in 0..RANK {
            let tt = bf(t[r * ld + j]) as f64 / HC as f64;
            let want = bf16_rn_f64(tt / (1.0 + (-tt).exp()));
            let got = act[r * RANK + j];
            assert!(within_one_step(got, want), "{what} act[{r}][{j}]: 0x{got:04x}, host 0x{want:04x} (T {})", bf(t[r * ld + j]));
            if same_bf16(got, want) { exact += 1 } else { step += 1 }
        }
    }
    (exact, step)
}

/// A correct FP32 kernel's act, in pf_hc_down's order: t = T (1/HC), t / (1 + expf(-t)), rounded to BF16. [m][RANK].
fn act_emulated(t: &[u16], ld: usize, m: usize) -> Vec<u16> {
    let mut out = vec![0u16; m * RANK];
    for r in 0..m {
        for j in 0..RANK {
            let tt = bf(t[r * ld + j]) * (1.0 / HC as f32);
            out[r * RANK + j] = bf16_bits(tt / (1.0 + (-tt).exp()));
        }
    }
    out
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_hc_down_w16_with_inject() {
    down_case("pf_hc_down_w16 inject", true, 44);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_hc_down_w16_final_mixer() {
    down_case("pf_hc_down_w16 final", false, 45);
}

// --- pf_hc_up_w16 --------------------------------------------------------------------------------

/// The hc_up test's GEMM data: the up weight [HD][RANK] and act [MMAX][RANK], plus the generator for the rest.
fn up_data() -> (Rng, Vec<u16>, Vec<u16>) {
    let mut rng = Rng(46);
    let up = rng.bf16s(HD * RANK, 0.05);
    let acth = rng.bf16s(MMAX * RANK, 0.5);
    (rng, up, acth)
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_hc_up_w16_matches_the_host() {
    let e = env();
    let what = "pf_hc_up_w16";
    let (mut rng, up, acth) = up_data();
    let x = rng.residual(MMAX);
    let norm = rng.bf16s(HD, 0.1);
    let (act, xd, nd) = (upload(&e.ctx, &acth), upload(&e.ctx, &x), upload(&e.ctx, &norm));
    let (wd, strips) = pack_bf16(&e, &up, HD, RANK);
    assert_eq!(strips, HC * pf::HC_STRIPS_PER_STREAM);
    // rrms from pf_hc_norm_w16 on X (its xn is not used: pf_hc_up recomputes xn from X and rrms).
    let rr = zeros::<f32>(&e.ctx, MMAX * HC);
    let xn = zeros::<u16>(&e.ctx, MMAX * HD);
    let fnorm = e.module.function(names::PF_HC_NORM_W16).unwrap();
    let (xp, ldx, mmx, np, eps, xnp, rp) = (xd.device_ptr(), HD as i32, MMAX as i32, nd.device_ptr(), EPS, xn.device_ptr(), rr.device_ptr());
    unsafe { e.stream.launch(&fnorm, &norm_cfg(MMAX), &mut args![xp, ldx, mmx, np, eps, xnp, rp]).unwrap() };
    e.stream.synchronize().unwrap();
    let rrh = rr.to_vec().unwrap();
    let f = function(&e, names::PF_HC_UP_W16, pf::UP_SMEM_BYTES);
    let bmap = unsafe { pf::weight_map_bf16(wd.device_ptr(), strips, RANK, 8).unwrap() };
    let run = |m: usize| -> Vec<u16> {
        let bi = zeros::<u16>(&e.ctx, m * HS);
        let amap = unsafe { pf::act_map_bf16(act.device_ptr(), m, RANK, RANK, pf::UP_TILE_M as u32).unwrap() };
        // The engine runs pf_hc_up_w16 at band_for(RANK) (prefill.rs pf_hc_w16): 32 on both models, the band tested here.
        assert_eq!(pf::band_for(RANK), pf::BAND, "the engine's hc_up band is not the tested one");
        let (mm, bp, ldb, band) = (m as i32, bi.device_ptr(), HS as i32, pf::BAND);
        unsafe { e.stream.launch(&f, &up_cfg(pf::up_grid(m)), &mut args![amap, bmap, mm, xp, ldx, rp, np, bp, ldb, band]).unwrap() };
        e.stream.synchronize().unwrap();
        bi.to_vec().unwrap()
    };
    let full = run(MMAX);
    for m in MS {
        assert!(run(m)[..] == full[..m * HS], "{what} M={m}: rows differ from the M={MMAX} run's");
    }
    println!("{what}: rows bit-identical for M in {MS:?}");
    // g: the same sums from the plain GEMM over the whole up weight (N = HD).
    let g = gemm_run(&e, &wd, strips, RANK, &act, MMAX);
    let (y, s) = product_f64(&up, &acth, HD, RANK, MMAX);
    prefill_gate(&format!("{what} g"), &g, &y, &s, RANK, HD);
    // block_in under the mix gate: the host's float64 mix from the device's g and rrms.
    let (mix, sm, sxn) = mix_host(&g, &x, &rrh, &norm, MMAX);
    mix_gate(&format!("{what} block_in"), &full, &mix, &sm, &sxn, HS);
}

/// The host's float64 block_in from g [m][HD] and rrms [m][HC]: (mix, s, sxn), each [m][HS], with mix = 1/HC sum_s
/// sigmoid(g_s) xn_s, s = 1/HC sum_s |sigmoid(g_s) xn_s| and sxn = 1/HC sum_s |xn_s|; xn_s as the kernel (xn_host).
fn mix_host(g: &[u16], x: &[u16], rrh: &[f32], norm: &[u16], m: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (mut mix, mut s, mut sxn) = (vec![0f64; m * HS], vec![0f64; m * HS], vec![0f64; m * HS]);
    for r in 0..m {
        for j in 0..HS {
            let (mut a, mut b, mut c) = (0f64, 0f64, 0f64);
            for st in 0..HC {
                let col = st * HS + j;
                let xn = bf(xn_host(x[r * HD + col], rrh[r * HC + st], norm[col])) as f64;
                let t = xn / (1.0 + (-(bf(g[r * HD + col]) as f64)).exp());
                (a, b, c) = (a + t, b + t.abs(), c + xn.abs());
            }
            let k = r * HS + j;
            (mix[k], s[k], sxn[k]) = (a / HC as f64, b / HC as f64, c / HC as f64);
        }
    }
    (mix, s, sxn)
}

/// A correct FP32 kernel's block_in, in pf_hc_up's order: mix = fmaf(1 / (1 + expf(-g)), xn, mix) over the streams,
/// times 1/HC, rounded to BF16. [m][HS].
fn block_in_emulated(g: &[u16], x: &[u16], rrh: &[f32], norm: &[u16], m: usize) -> Vec<u16> {
    let mut out = vec![0u16; m * HS];
    for r in 0..m {
        for j in 0..HS {
            let mut mix = 0f32;
            for st in 0..HC {
                let col = st * HS + j;
                let xn = bf(xn_host(x[r * HD + col], rrh[r * HC + st], norm[col]));
                mix = (1.0 / (1.0 + (-bf(g[r * HD + col])).exp())).mul_add(xn, mix);
            }
            out[r * HS + j] = bf16_bits(mix * (1.0 / HC as f32));
        }
    }
    out
}

/// The host's FP32 rrms [m][HC] of X [m][HD] (as hc_norm_body: 1 / sqrt(mean of squares + eps) per stream).
fn rrms_host(x: &[u16], m: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * HC];
    for r in 0..m {
        for st in 0..HC {
            let ss: f32 = (0..HS).map(|k| bf(x[r * HD + st * HS + k]).powi(2)).sum();
            out[r * HC + st] = 1.0 / (ss / HS as f32 + EPS).sqrt();
        }
    }
    out
}

// --- the "a correct kernel passes" dry (CPU only) ---------------------------------------------------

/// A required condition (extended to every numeric assertion with a
/// tolerance): each test's own data through the host emulation of a correct FP32 kernel, under the same checks: the T
/// and g GEMMs (a single-accumulator sum) under `prefill_gate`, act (pf_hc_down's epilogue order) under `act_check`,
/// block_in (pf_hc_up's epilogue order, from the emulated g and the host's FP32 rrms) under `mix_gate`. Every check must
/// pass. The norm kernels' xn checks compare with the host's own FP32 formula bit for bit (xn_host), so their emulation
/// is the check itself. CPU only (`--ignored --exact emulation_of_a_correct_kernel_passes_the_prefill_gate`).
#[test]
#[ignore = "CPU emulation dry (no GPU): run on its own, outside takes"]
fn emulation_of_a_correct_kernel_passes_the_prefill_gate() {
    for (what, inject, seed) in [("pf_hc_down_w16 inject", true, 44u64), ("pf_hc_down_w16 final", false, 45)] {
        let (w, xh, rows) = down_data(inject, seed);
        let (y, s) = product_f64(&w, &xh, rows, HD, MMAX);
        let t = emulate_f32_sequential(&w, &xh, rows, HD, MMAX, None);
        prefill_gate(&format!("{what} T (emulation)"), &t, &y, &s, HD, rows);
        let (exact, step) = act_check(what, &act_emulated(&t, rows, MMAX), &t, rows, MMAX);
        println!("{what} act (emulation): {} outputs, {exact} equal to bf16(silu(T / HC)) on the host, {step} one BF16 step", MMAX * RANK);
    }
    let (mut rng, up, acth) = up_data();
    let (y, s) = product_f64(&up, &acth, HD, RANK, MMAX);
    let g = emulate_f32_sequential(&up, &acth, HD, RANK, MMAX, None);
    prefill_gate("pf_hc_up_w16 g (emulation)", &g, &y, &s, RANK, HD);
    let x = rng.residual(MMAX);
    let norm = rng.bf16s(HD, 0.1);
    let rrh = rrms_host(&x, MMAX);
    let (mix, sm, sxn) = mix_host(&g, &x, &rrh, &norm, MMAX);
    mix_gate("pf_hc_up_w16 block_in (emulation)", &block_in_emulated(&g, &x, &rrh, &norm, MMAX), &mix, &sm, &sxn, HS);
}
