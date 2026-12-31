//! FP8 prefill kernels (pf_*) against `tests/data/prefill_ref.bin`, a NumPy
//! reference (see crates/TEST-FIXTURES.md), and against the decode kernels (gemv_*,
//! hc_pre_*) on the same rows, for M in {64, 512, 2048, 8192}.
//!
//! Activations are generated here by the same integer hash and float32
//! arithmetic as the Python reference; the fixture holds expected outputs for
//! the sampled row ids `rows`. Checks:
//! - NumPy (exact emulation of the FP8 activation quantisation): BF16 output
//!   rounding plus FP32 accumulation, tolerances stated per test;
//! - decode kernels (BF16 activations): the FP8 activation-quantisation error,
//!   per row relative L2 error and cosine, tolerances stated per test;
//! - every sampled row is bit-identical for every M.
//!
//! Needs the checkpoint; peak GPU memory is about 0.9 GB (M = 8192, gdn_in).

use std::collections::HashMap;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, args, sys};
use dgx_kernels::{dense, names, prefill as pf};
use dgx_model::CheckpointIndex;

const H: usize = dgx_shapes::HIDDEN;
const I: usize = dgx_shapes::INTER;
const RANK: usize = dgx_shapes::RANK;
const MS: [usize; 4] = [64, 512, 2048, 8192];

/// The row counts under test: MS up to DGX_TEST_MAX_M (tools/sanitize.sh sets
/// 512, because racecheck takes many minutes per 8K-row GEMM).
fn ms() -> Vec<usize> {
    let cap = std::env::var("DGX_TEST_MAX_M").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    MS.into_iter().filter(|&m| m <= cap).collect()
}
const L: &str = "model.language_model.";

// --- fixture (same format as dense_ref.bin) -----------------------------------

struct Array {
    dtype: u32,
    data: Vec<u8>,
}

impl Array {
    fn f32s(&self) -> Vec<f32> {
        assert_eq!(self.dtype, 0);
        self.data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    fn u16s(&self) -> Vec<u16> {
        assert_eq!(self.dtype, 1);
        self.data.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
    }
    fn u32s(&self) -> Vec<u32> {
        assert_eq!(self.dtype, 3);
        self.data.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }
}

fn fixture() -> HashMap<String, Array> {
    let path = format!("{}/tests/data/{}prefill_ref.bin", env!("CARGO_MANIFEST_DIR"), dgx_shapes::FIXTURE_SUBDIR);
    let b = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}; see crates/TEST-FIXTURES.md"));
    assert_eq!(&b[..4], b"DGXF");
    let u32_at = |p: &mut usize| {
        let v = u32::from_le_bytes(b[*p..*p + 4].try_into().unwrap());
        *p += 4;
        v
    };
    let mut p = 4;
    let n = u32_at(&mut p);
    let mut out = HashMap::new();
    for _ in 0..n {
        let nl = u32_at(&mut p) as usize;
        let name = String::from_utf8(b[p..p + nl].to_vec()).unwrap();
        p += nl;
        let dtype = u32_at(&mut p);
        let ndim = u32_at(&mut p) as usize;
        let numel: usize =
            (0..ndim).map(|i| u64::from_le_bytes(b[p + 8 * i..p + 8 * i + 8].try_into().unwrap()) as usize).product();
        p += 8 * ndim;
        let nb = numel * [4, 2, 1, 4, 4, 8][dtype as usize];
        out.insert(name, Array { dtype, data: b[p..p + nb].to_vec() });
        p += nb;
    }
    out
}

// --- activations, as the Python reference -------------------------------------

fn h32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    x
}

fn bf16_bits(f: f32) -> u16 {
    let x = f.to_bits();
    ((x + 0x7fff + ((x >> 16) & 1)) >> 16) as u16
}

fn bf(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

/// BF16 activations for rows 0..m, `k` columns (prefill_ref.gen).
fn gen_act(seed: u32, m: usize, k: usize, base: f32) -> Vec<u16> {
    let cs: Vec<f32> = (0..k as u32).map(|c| if h32(c ^ seed.wrapping_mul(7).wrapping_add(1)) % 97 == 0 { 16.0 } else { 1.0 }).collect();
    let mut out = vec![0u16; m * k];
    for r in 0..m {
        let rs = 0.5f32 + (h32(r as u32 ^ seed.wrapping_mul(13).wrapping_add(5)) >> 8) as f32 * (1.0 / 16777216.0) * 1.5f32;
        for c in 0..k {
            let idx = (r * k + c) as u32;
            let u = (h32(idx ^ seed) >> 8) as f32 * (1.0 / 16777216.0);
            let a = (u - 0.5) * 3.4641016f32 * cs[c] * rs * base;
            out[r * k + c] = bf16_bits(a);
        }
    }
    out
}

/// BF16 residual [m][XW]: 4 streams with bases 1, 4, 12, 40.
fn residual(seed: u32, m: usize) -> Vec<u16> {
    let parts: Vec<Vec<u16>> = [1.0f32, 4.0, 12.0, 40.0].iter().enumerate().map(|(s, &b)| gen_act(seed + s as u32, m, dgx_shapes::HIDDEN, b)).collect();
    let mut out = vec![0u16; m * dgx_shapes::XW];
    for r in 0..m {
        for s in 0..4 {
            out[r * dgx_shapes::XW + s * dgx_shapes::HIDDEN..r * dgx_shapes::XW + (s + 1) * dgx_shapes::HIDDEN].copy_from_slice(&parts[s][r * dgx_shapes::HIDDEN..(r + 1) * dgx_shapes::HIDDEN]);
        }
    }
    out
}

// --- GPU and checkpoint ---------------------------------------------------------

static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Env {
    ctx: Arc<Context>,
    module: Arc<Module>,
    stream: Stream,
    ckpt: CheckpointIndex,
    _serial: std::sync::MutexGuard<'static, ()>,
}

fn env() -> Env {
    let serial = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = Context::new(0).expect("CUDA context");
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).expect("load fatbin");
    let stream = Stream::new(&ctx).unwrap();
    let ckpt = CheckpointIndex::open(&dgx_model::default_checkpoint_dir().expect("checkpoint")).expect("index");
    Env { ctx, module, stream, ckpt, _serial: serial }
}

fn upload<T: Copy>(ctx: &Arc<Context>, v: &[T]) -> DeviceBuffer<T> {
    let mut b = DeviceBuffer::alloc(ctx, v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}

fn zeros<T: Copy>(ctx: &Arc<Context>, n: usize) -> DeviceBuffer<T> {
    let mut b = DeviceBuffer::alloc(ctx, n).unwrap();
    b.memset_u8(0).unwrap();
    b
}

fn read_all(e: &Env, name: &str) -> Vec<u16> {
    let t = e.ckpt.get(name).unwrap_or_else(|| panic!("no tensor {name}"));
    let f = std::fs::File::open(e.ckpt.shard_path(t)).unwrap();
    let mut b = vec![0u8; t.bytes as usize];
    f.read_exact_at(&mut b, t.offset).unwrap();
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

/// A packed FP8 weight (gemv_pack_fp8) plus its transposed scales (pf_scales_t).
struct Packed {
    w: DeviceBuffer<u8>,
    s: DeviceBuffer<f32>,
    swt: DeviceBuffer<f32>,
    strips: usize,
    k: usize,
}

fn pack(e: &Env, tensors: &[&str]) -> Packed {
    let rows: Vec<usize> = tensors.iter().map(|n| e.ckpt.get(n).unwrap().shape[0]).collect();
    let k = e.ckpt.get(tensors[0]).unwrap().shape[1];
    let first = dense::segment_strips(&rows);
    let strips = first.last().unwrap() + dense::strips(*rows.last().unwrap());
    let w = zeros::<u8>(&e.ctx, dense::packed_bytes(strips, k));
    let s = zeros::<f32>(&e.ctx, dense::scale_count(strips, k));
    let f = e.module.function(names::GEMV_PACK_FP8).unwrap();
    for (i, name) in tensors.iter().enumerate() {
        let host = read_all(e, name);
        let stage = upload(&e.ctx, &host);
        let (src, n, kk, lds, dst, sc, strip0) =
            (stage.device_ptr(), rows[i] as i32, k as i32, k as i64, w.device_ptr(), s.device_ptr(), first[i] as i32);
        let cfg = LaunchConfig { grid: dense::pack_grid(rows[i], k), block: (dense::PACK_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
        unsafe { e.stream.launch(&f, &cfg, &mut args![src, n, kk, lds, dst, sc, strip0]).unwrap() };
        e.stream.synchronize().unwrap();
    }
    let ksb = pf::ksb(k);
    let ldsw = pf::ldsw(strips);
    let swt = zeros::<f32>(&e.ctx, pf::swt_floats(strips, k));
    let f = e.module.function(names::PF_SCALES_T).unwrap();
    let (sp, st, kb, tp, ld) = (s.device_ptr(), strips as i32, ksb as i32, swt.device_ptr(), ldsw as i32);
    unsafe { e.stream.launch(&f, &LaunchConfig::linear(64, 256), &mut args![sp, st, kb, tp, ld]).unwrap() };
    e.stream.synchronize().unwrap();
    Packed { w, s, swt, strips, k }
}

fn up_cfg(grid: u32) -> LaunchConfig {
    LaunchConfig { grid: (grid, 1, 1), block: (pf::GEMM_THREADS, 1, 1), shared_mem_bytes: pf::UP_SMEM_BYTES, pdl: true }
}

fn gemm_cfg(grid: u32) -> LaunchConfig {
    LaunchConfig { grid: (grid, 1, 1), block: (pf::GEMM_THREADS, 1, 1), shared_mem_bytes: pf::GEMM_SMEM_BYTES, pdl: true }
}

/// FP8 activations of x [m][k] (BF16): q, sx.
fn quantise(e: &Env, x: &DeviceBuffer<u16>, ldx: usize, m: usize, k: usize) -> (DeviceBuffer<u8>, DeviceBuffer<f32>) {
    let q = zeros::<u8>(&e.ctx, m * k);
    let sx = zeros::<f32>(&e.ctx, pf::sx_floats(m, k));
    let f = e.module.function(names::PF_QUANT).unwrap();
    let (xp, ld, mm, kk, qp, sp, lds) = (x.device_ptr(), ldx as i32, m as i32, k as i32, q.device_ptr(), sx.device_ptr(), pf::ldsx(m) as i32);
    unsafe {
        e.stream.launch(&f, &LaunchConfig::linear(pf::quant_grid(m, k), pf::QUANT_THREADS), &mut args![xp, ld, mm, kk, qp, sp, lds]).unwrap()
    };
    (q, sx)
}

fn function(e: &Env, name: &std::ffi::CStr) -> dgx_gpu::Function {
    let f = e.module.function(name).unwrap();
    f.set_max_dynamic_shared_mem(pf::GEMM_SMEM_BYTES).unwrap();
    f
}

/// Per-row relative L2 error and cosine of a against b.
fn row_err(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut d, mut nb, mut na, mut dot) = (0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        d += ((x - y) as f64).powi(2);
        nb += (y as f64).powi(2);
        na += (x as f64).powi(2);
        dot += x as f64 * y as f64;
    }
    ((d / nb).sqrt(), dot / (na.sqrt() * nb.sqrt()))
}

fn rms(v: &[f32]) -> f32 {
    (v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt() as f32
}

/// Runs a decode kernel over `rows` in chunks of up to 32; `run(chunk_rows, out)`.
fn chunks(rows: &[usize]) -> Vec<Vec<usize>> {
    rows.chunks(32).map(|c| c.to_vec()).collect()
}

// --- gdn_in, qsa_in -------------------------------------------------------------

fn gemm_bf16_case(tag: &str, tensors: &[String], seed: u32) {
    let e = env();
    let fx = fixture();
    let rows_all: Vec<usize> = fx["rows"].u32s().iter().map(|&r| r as usize).collect();
    let yref = fx[&format!("{tag}.y")].f32s();
    let tensors: Vec<&str> = tensors.iter().map(String::as_str).collect();
    let p = pack(&e, &tensors);
    let (n, k) = (p.strips * 8, p.k);
    let f = function(&e, names::PF_GEMM_BF16);
    let fdec = e.module.function(names::GEMV_IN[2]).unwrap();
    let bmap = unsafe { pf::weight_map(p.w.device_ptr(), p.strips, k, 32).unwrap() };
    let mut seen: HashMap<usize, Vec<u16>> = HashMap::new();
    for m in ms() {
        let x = gen_act(seed, m, k, 1.0);
        let xd = upload(&e.ctx, &x);
        let (q, sx) = quantise(&e, &xd, k, m, k);
        let out = zeros::<u16>(&e.ctx, m * n);
        let amap = unsafe { pf::act_map(q.device_ptr(), m, k).unwrap() };
        let (sp, lds, mm, kk, wt, ldw, ss, op, ldo, band) =
            (sx.device_ptr(), pf::ldsx(m) as i32, m as i32, k as i32, p.swt.device_ptr(), pf::ldsw(p.strips) as i32,
             p.strips as i32, out.device_ptr(), n as i32, pf::BAND);
        unsafe {
            // Qwen4 builds take a row-scale pointer last (kernels/shapes.cuh DGX_RS_PARAM); 0 = none.
            dgx_gpu::launch_plus!(e.stream, &f, &gemm_cfg(pf::gemm_grid(m, pf::n_tiles(p.strips))), dgx_shapes::IS_QWEN4, 0u64;
                amap, bmap, sp, lds, mm, kk, wt, ldw, ss, op, ldo, band)
            .unwrap()
        };
        e.stream.synchronize().unwrap();
        let got = out.to_vec().unwrap();
        let rows: Vec<usize> = rows_all.iter().copied().filter(|&r| r < m).collect();
        // NumPy: half a BF16 ulp (<= 2^-8 |ref|) + 2e-4 x the row RMS (FP32 accumulation).
        let mut worst = 0f32;
        for &r in &rows {
            let i = rows_all.iter().position(|&x| x == r).unwrap();
            let yr = &yref[i * n..(i + 1) * n];
            let atol = 2e-4 * rms(yr);
            for j in 0..n {
                let (g, w) = (bf(got[r * n + j]), yr[j]);
                let tol = w.abs() / 256.0 + atol;
                assert!((g - w).abs() <= tol, "{tag} M={m} row {r} col {j}: got {g}, ref {w}, tol {tol}");
                worst = worst.max((g - w).abs() / tol);
            }
            let row = got[r * n..(r + 1) * n].to_vec();
            if let Some(prev) = seen.get(&r) {
                assert_eq!(prev, &row, "{tag}: row {r} differs between M values");
            } else {
                seen.insert(r, row);
            }
        }
        // Decode kernel on the same rows (BF16 activations): the FP8 activation
        // quantisation error, per row relative L2 <= 0.04 and cosine >= 0.999.
        let (mut max_rel, mut min_cos) = (0f64, 1f64);
        for c in chunks(&rows) {
            let xs: Vec<u16> = c.iter().flat_map(|&r| x[r * k..(r + 1) * k].iter().copied()).collect();
            let xsd = upload(&e.ctx, &xs);
            let od = zeros::<u16>(&e.ctx, c.len() * n);
            let (wp, sp2, st, xp, ldx, mm2, op2, ldo2) =
                (p.w.device_ptr(), p.s.device_ptr(), p.strips as i32, xsd.device_ptr(), k as i32, c.len() as i32, od.device_ptr(), n as i32);
            let cfg = LaunchConfig { grid: (dense::GRID, 1, 1), block: (dense::IN_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
            unsafe { dgx_gpu::launch_plus!(e.stream, &fdec, &cfg, dgx_shapes::IS_QWEN4, 0u64; wp, sp2, st, xp, ldx, mm2, op2, ldo2).unwrap() };
            e.stream.synchronize().unwrap();
            let dec = od.to_vec().unwrap();
            for (i, &r) in c.iter().enumerate() {
                let a: Vec<f32> = got[r * n..(r + 1) * n].iter().map(|&u| bf(u)).collect();
                let b: Vec<f32> = dec[i * n..(i + 1) * n].iter().map(|&u| bf(u)).collect();
                let (rel, cos) = row_err(&a, &b);
                assert!(rel <= 0.04 && cos >= 0.999, "{tag} M={m} row {r}: vs decode rel {rel:.4} cos {cos:.6}");
                max_rel = max_rel.max(rel);
                min_cos = min_cos.min(cos);
            }
        }
        println!("{tag} M={m}: NumPy worst error / tolerance {worst:.3}; vs decode max rel L2 {max_rel:.4}, min cosine {min_cos:.6}");
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_gdn_in_matches_reference_and_decode() {
    let g = format!("{L}layers.0.linear_attn.");
    let t: Vec<String> = ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"].iter().map(|n| format!("{g}{n}.weight")).collect();
    gemm_bf16_case("gdn_in", &t, 101);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_qsa_in_matches_reference_and_decode() {
    let a = format!("{L}layers.3.self_attn.");
    let t: Vec<String> = ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"].iter().map(|n| format!("{a}{n}.weight")).collect();
    gemm_bf16_case("qsa_in", &t, 102);
}

// --- proj_out -----------------------------------------------------------------------

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_proj_out_matches_reference_and_decode() {
    let e = env();
    let fx = fixture();
    let rows_all: Vec<usize> = fx["rows"].u32s().iter().map(|&r| r as usize).collect();
    let want = fx["proj_out.Xout"].u16s();
    let yref = fx["proj_out.y"].f32s();
    let p = pack(&e, &[&format!("{L}layers.0.linear_attn.out_proj.weight")]);
    let k = p.k;
    const W: usize = dgx_shapes::XW;
    let f = function(&e, names::PF_PROJ_OUT);
    let fdec = e.module.function(names::GEMV_PROJ_OUT[2]).unwrap();
    let bmap = unsafe { pf::weight_map(p.w.device_ptr(), p.strips, k, 32).unwrap() };
    let partial = zeros::<f32>(&e.ctx, dense::PROJ_OUT_PARTIAL_FLOATS);
    let counters = zeros::<u32>(&e.ctx, dense::PROJ_OUT_COUNTERS);
    let mut seen: HashMap<usize, Vec<u16>> = HashMap::new();
    for m in ms() {
        let x = gen_act(103, m, k, 0.5);
        let x_res = residual(113, m);
        let inj = gen_act(123, m, 4, 3.0);
        let xd = upload(&e.ctx, &x);
        let (q, sx) = quantise(&e, &xd, k, m, k);
        let res = upload(&e.ctx, &x_res);
        let injd = upload(&e.ctx, &inj);
        let amap = unsafe { pf::act_map(q.device_ptr(), m, k).unwrap() };
        let (sp, lds, mm, kk, wt, ldw, ss, rp, ldr, ip, ldi, band) =
            (sx.device_ptr(), pf::ldsx(m) as i32, m as i32, k as i32, p.swt.device_ptr(), pf::ldsw(p.strips) as i32,
             p.strips as i32, res.device_ptr(), W as i32, injd.device_ptr(), 4i32, pf::BAND);
        unsafe {
            dgx_gpu::launch_plus!(e.stream, &f, &gemm_cfg(pf::gemm_grid(m, pf::n_tiles(p.strips))), dgx_shapes::IS_QWEN4, 0u64;
                amap, bmap, sp, lds, mm, kk, wt, ldw, ss, rp, ldr, ip, ldi, band)
            .unwrap()
        };
        e.stream.synchronize().unwrap();
        let got = res.to_vec().unwrap();
        let rows: Vec<usize> = rows_all.iter().copied().filter(|&r| r < m).collect();
        // NumPy: one BF16 ulp of the result + 2^-6 |y| (y may round one ulp
        // apart, times the gate <= 2) + 2e-4 x the RMS of y.
        for &r in &rows {
            let i = rows_all.iter().position(|&x| x == r).unwrap();
            let yr = &yref[i * H..(i + 1) * H];
            let atol = 2e-4 * rms(yr);
            for j in 0..W {
                let (g, w) = (bf(got[r * W + j]), bf(want[i * W + j]));
                let ulp = f32::from_bits(((w.abs().max(f32::MIN_POSITIVE).to_bits() >> 23) - 7) << 23);
                let tol = ulp + yr[j % H].abs() / 64.0 + atol;
                assert!((g - w).abs() <= tol, "proj_out M={m} row {r} col {j}: got {g}, want {w}, tol {tol}");
            }
            let row = got[r * W..(r + 1) * W].to_vec();
            if let Some(prev) = seen.get(&r) { assert_eq!(prev, &row, "proj_out: row {r} differs between M values"); } else { seen.insert(r, row); }
        }
        // Decode on the same rows: compare the residual updates X_out - X; per
        // row relative L2 <= 0.08 (FP8 activations plus BF16 rounding of X_out).
        let mut max_rel = 0f64;
        for c in chunks(&rows) {
            let xs: Vec<u16> = c.iter().flat_map(|&r| x[r * k..(r + 1) * k].iter().copied()).collect();
            let rs: Vec<u16> = c.iter().flat_map(|&r| x_res[r * W..(r + 1) * W].iter().copied()).collect();
            let is: Vec<u16> = c.iter().flat_map(|&r| inj[r * 4..r * 4 + 4].iter().copied()).collect();
            let (xsd, rsd, isd) = (upload(&e.ctx, &xs), upload(&e.ctx, &rs), upload(&e.ctx, &is));
            let (wp, sp2, xp, ldx, mm2, rp2, ldr2, ip2, ldi2, pp, cp) =
                (p.w.device_ptr(), p.s.device_ptr(), xsd.device_ptr(), k as i32, c.len() as i32, rsd.device_ptr(), W as i32,
                 isd.device_ptr(), 4i32, partial.device_ptr(), counters.device_ptr());
            let cfg = LaunchConfig { grid: (dense::proj_out_grid(names::GEMV_PROJ_OUT[2]), 1, 1), block: (dense::PROJ_OUT_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
            unsafe { dgx_gpu::launch_plus!(e.stream, &fdec, &cfg, dgx_shapes::IS_QWEN4, 0u64; wp, sp2, xp, ldx, mm2, rp2, ldr2, ip2, ldi2, pp, cp).unwrap() };
            e.stream.synchronize().unwrap();
            let dec = rsd.to_vec().unwrap();
            for (i, &r) in c.iter().enumerate() {
                let a: Vec<f32> = (0..W).map(|j| bf(got[r * W + j]) - bf(x_res[r * W + j])).collect();
                let b: Vec<f32> = (0..W).map(|j| bf(dec[i * W + j]) - bf(x_res[r * W + j])).collect();
                let (rel, _) = row_err(&a, &b);
                assert!(rel <= 0.08, "proj_out M={m} row {r}: vs decode rel {rel:.4}");
                max_rel = max_rel.max(rel);
            }
        }
        println!("proj_out M={m}: NumPy ok; vs decode max rel L2 of the update {max_rel:.4}");
    }
}

// --- hc_pre ---------------------------------------------------------------------------------

fn hc_case(tag: &str, prefix: &str, seed: u32, inject: bool) {
    let e = env();
    let fx = fixture();
    let rows_all: Vec<usize> = fx["rows"].u32s().iter().map(|&r| r as usize).collect();
    let want_bi = fx[&format!("{tag}.block_in")].u16s();
    let want_inj = if inject { fx[&format!("{tag}.inj")].u16s() } else { vec![] };
    let mut down = vec![format!("{prefix}input_mix_weight_down.weight")];
    if inject {
        down.push(format!("{prefix}block_inject_weight.weight"));
    }
    let pd = pack(&e, &down.iter().map(String::as_str).collect::<Vec<_>>());
    let pu = pack(&e, &[&format!("{prefix}input_mix_weight_up.weight")]);
    let norm = upload(&e.ctx, &read_all(&e, &format!("{prefix}hc_norm.weight")));
    const W: usize = dgx_shapes::XW;
    let fnq = e.module.function(names::PF_HC_NORM_QUANT).unwrap();
    let fdown = function(&e, names::PF_HC_DOWN);
    let fup = function(&e, names::PF_HC_UP);
    let fupq = function(&e, names::PF_HC_UP_Q);
    let want_q8 = fx[&format!("{tag}.block_in_q8")].u16s();
    let fdec = e.module.function(names::HC_PRE[2]).unwrap();
    fdec.set_max_dynamic_shared_mem(dense::HC_PRE_SMEM_BYTES).unwrap();
    let dmap = unsafe { pf::weight_map(pd.w.device_ptr(), pd.strips, W, 32).unwrap() };
    let umap = unsafe { pf::weight_map(pu.w.device_ptr(), pu.strips, RANK, 8).unwrap() };
    let mut seen: HashMap<usize, Vec<u16>> = HashMap::new();
    for m in ms() {
        let x = residual(seed, m);
        let xd = upload(&e.ctx, &x);
        let q = zeros::<u8>(&e.ctx, m * W);
        let sx = zeros::<f32>(&e.ctx, pf::sx_floats(m, W));
        let rr = zeros::<f32>(&e.ctx, m * 4);
        let act = zeros::<u16>(&e.ctx, m * RANK);
        let inj = zeros::<u16>(&e.ctx, m * 4);
        let bi = zeros::<u16>(&e.ctx, m * H);
        let (xp, ldx, mm, np, eps, qp, sp, lds, rp) =
            (xd.device_ptr(), W as i32, m as i32, norm.device_ptr(), 1e-6f32, q.device_ptr(), sx.device_ptr(), pf::ldsx(m) as i32, rr.device_ptr());
        unsafe {
            e.stream.launch(&fnq, &LaunchConfig::linear(m as u32, pf::HC_NORM_THREADS), &mut args![xp, ldx, mm, np, eps, qp, sp, lds, rp]).unwrap();
            let amap = pf::act_map(q.device_ptr(), m, W).unwrap();
            let (wt, ldw, ss, ap, lda, ip, band) =
                (pd.swt.device_ptr(), pf::ldsw(pd.strips) as i32, pd.strips as i32, act.device_ptr(), RANK as i32, inj.device_ptr(), pf::BAND);
            e.stream
                .launch(&fdown, &gemm_cfg(pf::gemm_grid(m, pf::n_tiles(pd.strips))), &mut args![amap, dmap, sp, lds, mm, wt, ldw, ss, ap, lda, ip, band])
                .unwrap();
        }
        let (qa, sxa) = quantise(&e, &act, RANK, m, RANK);
        unsafe {
            let amap = pf::act_map_rows(qa.device_ptr(), m, RANK, pf::UP_TILE_M as u32).unwrap();
            let (sp2, lds2, wt, ldw, bp, ldb, band) =
                (sxa.device_ptr(), pf::ldsx(m) as i32, pu.swt.device_ptr(), pf::ldsw(pu.strips) as i32, bi.device_ptr(), H as i32, pf::BAND);
            e.stream
                .launch(&fup, &up_cfg(pf::up_grid(m)),
                        &mut args![amap, umap, sp2, lds2, mm, wt, ldw, xp, ldx, rp, np, bp, ldb, band])
                .unwrap();
        }
        // Experimental variant: the mix takes xn from its FP8 copy.
        let biq = zeros::<u16>(&e.ctx, m * H);
        unsafe {
            let amap = pf::act_map_rows(qa.device_ptr(), m, RANK, pf::UP_TILE_M as u32).unwrap();
            let (sp2, lds2, wt, ldw, qxp, sxp, bp, ldb, band) = (sxa.device_ptr(), pf::ldsx(m) as i32, pu.swt.device_ptr(),
                pf::ldsw(pu.strips) as i32, q.device_ptr(), sx.device_ptr(), biq.device_ptr(), H as i32, pf::BAND);
            e.stream
                .launch(&fupq, &up_cfg(pf::up_grid(m)),
                        &mut args![amap, umap, sp2, lds2, mm, wt, ldw, qxp, sxp, bp, ldb, band])
                .unwrap();
        }
        e.stream.synchronize().unwrap();
        let got = bi.to_vec().unwrap();
        let goti = inj.to_vec().unwrap();
        let gotq = biq.to_vec().unwrap();
        let rows: Vec<usize> = rows_all.iter().copied().filter(|&r| r < m).collect();
        // NumPy (same FP8 quantisation points): 2^-6 |ref| + 0.02 x the row RMS;
        // a one-ulp BF16 difference upstream can move an FP8 code.
        let mut worst = 0f32;
        let (mut qbad, mut qworst) = (0usize, 0f32);
        for &r in &rows {
            let i = rows_all.iter().position(|&x| x == r).unwrap();
            let wr: Vec<f32> = want_bi[i * H..(i + 1) * H].iter().map(|&u| bf(u)).collect();
            let atol = 0.02 * rms(&wr);
            for j in 0..H {
                let (g, w) = (bf(got[r * H + j]), wr[j]);
                let tol = w.abs() / 64.0 + atol;
                assert!((g - w).abs() <= tol, "{tag} M={m} row {r} col {j}: got {g}, want {w}, tol {tol}");
                worst = worst.max((g - w).abs() / tol);
            }
            // pf_hc_up_q against its NumPy reference: 2^-6 |ref| + 0.03 x the row
            // RMS; an xn byte can flip by one FP8 step between GPU and NumPy.
            let wq: Vec<f32> = want_q8[i * H..(i + 1) * H].iter().map(|&u| bf(u)).collect();
            let atolq = 0.03 * rms(&wq);
            for j in 0..H {
                let (g, w) = (bf(gotq[r * H + j]), wq[j]);
                let e_ = (g - w).abs() / (w.abs() / 64.0 + atolq);
                if e_ > 1.0 { qbad += 1; }
                qworst = qworst.max(e_);
            }
            if inject {
                let wi: Vec<f32> = want_inj[i * 4..i * 4 + 4].iter().map(|&u| bf(u)).collect();
                for j in 0..4 {
                    let (g, w) = (bf(goti[r * 4 + j]), wi[j]);
                    assert!((g - w).abs() <= w.abs() / 64.0 + 0.01 * rms(&wi), "{tag} inj M={m} row {r}: got {g}, want {w}");
                }
            }
            let row = got[r * H..(r + 1) * H].to_vec();
            if let Some(prev) = seen.get(&r) { assert_eq!(prev, &row, "{tag}: row {r} differs between M values"); } else { seen.insert(r, row); }
        }
        assert_eq!(qbad, 0, "{tag} M={m}: pf_hc_up_q outside tolerance (worst ratio {qworst:.2})");
        println!("{tag} M={m}: up_q worst error / tolerance {qworst:.3}");
        // Decode hc_pre on the same rows: per row relative L2 <= 0.10, cosine
        // >= 0.997. The final mixer is the most sensitive to the FP8
        // quantisation of xn and of the SiLU output (worst row 0.066 / 0.998).
        let (mut max_rel, mut min_cos) = (0f64, 1f64);
        let pbuf = zeros::<f32>(&e.ctx, dense::HC_P_FLOATS);
        let rrd = zeros::<f32>(&e.ctx, dense::HC_RRMS_FLOATS);
        let actd = zeros::<u16>(&e.ctx, dense::HC_ACT_ELEMS);
        let bar = zeros::<u32>(&e.ctx, 1);
        for c in chunks(&rows) {
            let xs: Vec<u16> = c.iter().flat_map(|&r| x[r * W..(r + 1) * W].iter().copied()).collect();
            let xsd = upload(&e.ctx, &xs);
            let bid = zeros::<u16>(&e.ctx, c.len() * H);
            let injd = zeros::<u16>(&e.ctx, c.len() * 4);
            let (xp2, ldx2, mm2, np2, wd, sd, ds, wu, su, bp, ldb, ip, eps2, pp, rp2, ap, barp) =
                (xsd.device_ptr(), W as i32, c.len() as i32, norm.device_ptr(), pd.w.device_ptr(), pd.s.device_ptr(), pd.strips as i32,
                 pu.w.device_ptr(), pu.s.device_ptr(), bid.device_ptr(), H as i32, injd.device_ptr(), 1e-6f32, pbuf.device_ptr(),
                 rrd.device_ptr(), actd.device_ptr(), bar.device_ptr());
            let cfg = LaunchConfig { grid: (dense::GRID, 1, 1), block: (dense::HC_PRE_THREADS, 1, 1), shared_mem_bytes: dense::HC_PRE_SMEM_BYTES, pdl: false };
            unsafe {
                e.stream
                    .launch(&fdec, &cfg, &mut args![xp2, ldx2, mm2, np2, wd, sd, ds, wu, su, bp, ldb, ip, eps2, pp, rp2, ap, barp])
                    .unwrap()
            };
            e.stream.synchronize().unwrap();
            let dec = bid.to_vec().unwrap();
            for (i, &r) in c.iter().enumerate() {
                let a: Vec<f32> = got[r * H..(r + 1) * H].iter().map(|&u| bf(u)).collect();
                let b: Vec<f32> = dec[i * H..(i + 1) * H].iter().map(|&u| bf(u)).collect();
                let (rel, cos) = row_err(&a, &b);
                assert!(rel <= 0.10 && cos >= 0.997, "{tag} M={m} row {r}: vs decode rel {rel:.4} cos {cos:.6}");
                max_rel = max_rel.max(rel);
                min_cos = min_cos.min(cos);
            }
        }
        println!("{tag} M={m}: NumPy worst error / tolerance {worst:.3}; vs decode max rel L2 {max_rel:.4}, min cosine {min_cos:.6}");
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_hc_pre_attn_matches_reference_and_decode() {
    hc_case("hc_attn", &format!("{L}layers.0.attn_hyper_connection."), 140, true);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_hc_pre_final_mixer_matches_reference_and_decode() {
    hc_case("hc_final", &format!("{L}hyper_connection_mixer."), 150, false);
}

// --- shared expert -------------------------------------------------------------------------

/// pf_gemm_swiglu (gate_up + SwiGLU) -> pf_quant -> pf_gemm_bf16 (down) on
/// layer 0's shared expert against NumPy with the same FP8 quantisation
/// points. h: 2^-6 |ref| + 1e-3 x the row RMS (g and u round to BF16 before
/// SiLU); y: 2^-6 |ref| + 0.01 x the row RMS (an h byte can flip one FP8 step).
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_shared_expert_matches_reference() {
    let e = env();
    let fx = fixture();
    let rows_all: Vec<usize> = fx["rows"].u32s().iter().map(|&r| r as usize).collect();
    let want_h = fx["shared.h"].u16s();
    let want_y = fx["shared.y"].f32s();
    let pre = format!("{L}layers.0.mlp.shared_expert.");
    let pgu = pack(&e, &[&format!("{pre}gate_proj.weight"), &format!("{pre}up_proj.weight")]);
    let pd = pack(&e, &[&format!("{pre}down_proj.weight")]);
    let fsw = function(&e, names::PF_GEMM_SWIGLU);
    let fg = function(&e, names::PF_GEMM_BF16);
    let gumap = unsafe { pf::weight_map(pgu.w.device_ptr(), pgu.strips, H, 16).unwrap() };
    let dmap = unsafe { pf::weight_map(pd.w.device_ptr(), pd.strips, I, 32).unwrap() };
    let mut seen: HashMap<usize, Vec<u16>> = HashMap::new();
    for m in ms() {
        let x = gen_act(160, m, H, 1.0);
        let xd = upload(&e.ctx, &x);
        let (q, sx) = quantise(&e, &xd, H, m, H);
        let h = zeros::<u16>(&e.ctx, m * I);
        let y = zeros::<u16>(&e.ctx, m * H);
        unsafe {
            let amap = pf::act_map(q.device_ptr(), m, H).unwrap();
            let (sp, lds, mm, kk, wt, ldw, ss, hp, ldh, band) = (sx.device_ptr(), pf::ldsx(m) as i32, m as i32, H as i32,
                pgu.swt.device_ptr(), pf::ldsw(pgu.strips) as i32, pgu.strips as i32, h.device_ptr(), I as i32, pf::band_for(H));
            dgx_gpu::launch_plus!(e.stream, &fsw, &gemm_cfg(pf::swiglu_grid(m, pgu.strips)), dgx_shapes::IS_QWEN4, 0u64; amap, gumap, sp, lds, mm, kk, wt, ldw, ss, hp, ldh, band).unwrap();
        }
        let (qh, sxh) = quantise(&e, &h, I, m, I);
        unsafe {
            let amap = pf::act_map(qh.device_ptr(), m, I).unwrap();
            let (sp, lds, mm, kk, wt, ldw, ss, yp, ldy, band) = (sxh.device_ptr(), pf::ldsx(m) as i32, m as i32, I as i32,
                pd.swt.device_ptr(), pf::ldsw(pd.strips) as i32, pd.strips as i32, y.device_ptr(), H as i32, pf::band_for(I));
            dgx_gpu::launch_plus!(e.stream, &fg, &gemm_cfg(pf::gemm_grid(m, pf::n_tiles(pd.strips))), dgx_shapes::IS_QWEN4, 0u64; amap, dmap, sp, lds, mm, kk, wt, ldw, ss, yp, ldy, band).unwrap();
        }
        e.stream.synchronize().unwrap();
        let (gh, gy) = (h.to_vec().unwrap(), y.to_vec().unwrap());
        let (mut wh, mut wy) = (0f32, 0f32);
        for (i, &r) in rows_all.iter().enumerate().filter(|&(_, &r)| r < m) {
            let hr: Vec<f32> = want_h[i * I..(i + 1) * I].iter().map(|&u| bf(u)).collect();
            let ah = 1e-3 * rms(&hr);
            for j in 0..I {
                let (g, w) = (bf(gh[r * I + j]), hr[j]);
                let t = w.abs() / 64.0 + ah;
                assert!((g - w).abs() <= t, "shared h M={m} row {r} col {j}: got {g}, want {w}");
                wh = wh.max((g - w).abs() / t);
            }
            let yr = &want_y[i * H..(i + 1) * H];
            let ay = 0.01 * rms(yr);
            for j in 0..H {
                let (g, w) = (bf(gy[r * H + j]), yr[j]);
                let t = w.abs() / 64.0 + ay;
                assert!((g - w).abs() <= t, "shared y M={m} row {r} col {j}: got {g}, want {w}");
                wy = wy.max((g - w).abs() / t);
            }
            let row = gy[r * H..(r + 1) * H].to_vec();
            if let Some(prev) = seen.get(&r) { assert_eq!(prev, &row, "shared: row {r} differs between M values"); } else { seen.insert(r, row); }
        }
        println!("shared M={m}: h worst error / tolerance {wh:.3}, y {wy:.3}");
    }
}

// --- combine + norm --------------------------------------------------------------------------

/// pf_hc_combine_norm_quant on the proj_out reference rows: X absorbs
/// bf16(y) * 2 sigmoid(inj / 4) as the NumPy reference does (proj_out.Xout
/// within one BF16 ulp plus 4e-6 |y| for the gate's rounding), and its
/// FP8 xn, scales and RMS equal pf_hc_norm_quant run on the combined X.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_hc_combine_matches_reference() {
    let e = env();
    let fx = fixture();
    let rows: Vec<usize> = fx["rows"].u32s().iter().map(|&r| r as usize).collect();
    let want = fx["proj_out.Xout"].u16s();
    let y: Vec<u16> = fx["proj_out.y"].f32s().iter().map(|&v| bf16_bits(v)).collect();
    const W: usize = dgx_shapes::XW;
    let full = residual(113, 8192);
    let inj_full = gen_act(123, 8192, 4, 3.0);
    let n = rows.len();
    let x: Vec<u16> = rows.iter().flat_map(|&r| full[r * W..(r + 1) * W].iter().copied()).collect();
    let inj: Vec<u16> = rows.iter().flat_map(|&r| inj_full[r * 4..r * 4 + 4].iter().copied()).collect();
    let norm = upload(&e.ctx, &read_all(&e, &format!("{L}layers.0.attn_hyper_connection.hc_norm.weight")));
    let (xd, yd, id) = (upload(&e.ctx, &x), upload(&e.ctx, &y), upload(&e.ctx, &inj));
    let (q1, s1, r1) = (zeros::<u8>(&e.ctx, n * W), zeros::<f32>(&e.ctx, pf::sx_floats(n, W)), zeros::<f32>(&e.ctx, n * 4));
    let (q2, s2, r2) = (zeros::<u8>(&e.ctx, n * W), zeros::<f32>(&e.ctx, pf::sx_floats(n, W)), zeros::<f32>(&e.ctx, n * 4));
    let fc = e.module.function(names::PF_HC_COMBINE_NORM_QUANT).unwrap();
    let fnq = e.module.function(names::PF_HC_NORM_QUANT).unwrap();
    let cfg = LaunchConfig::linear(n as u32, pf::HC_NORM_THREADS);
    let (xp, ldx, mm, yp, ldy, ip, np, eps, lds) =
        (xd.device_ptr(), W as i32, n as i32, yd.device_ptr(), H as i32, id.device_ptr(), norm.device_ptr(), 1e-6f32, pf::ldsx(n) as i32);
    unsafe {
        let (qp, sp, rp) = (q1.device_ptr(), s1.device_ptr(), r1.device_ptr());
        e.stream.launch(&fc, &cfg, &mut args![xp, ldx, mm, yp, ldy, ip, np, eps, qp, sp, lds, rp]).unwrap();
        let (qp, sp, rp) = (q2.device_ptr(), s2.device_ptr(), r2.device_ptr());
        e.stream.launch(&fnq, &cfg, &mut args![xp, ldx, mm, np, eps, qp, sp, lds, rp]).unwrap();
    }
    e.stream.synchronize().unwrap();
    let got = xd.to_vec().unwrap();
    for i in 0..n * W {
        let (g, w) = (bf(got[i]), bf(want[i]));
        let ulp = f32::from_bits(((w.abs().max(f32::MIN_POSITIVE).to_bits() >> 23) - 7) << 23);
        // One ulp, plus the gate's rounding (__expf) when X + y g cancels.
        let tol = ulp + 4e-6 * bf(y[(i / W) * H + (i % W) % H]).abs();
        assert!((g - w).abs() <= tol, "combine row {} col {}: got {g}, want {w}", rows[i / W], i % W);
    }
    assert!(q1.to_vec().unwrap() == q2.to_vec().unwrap(), "combine: FP8 xn differs from norm_quant on the combined X");
    assert!(s1.to_vec().unwrap() == s2.to_vec().unwrap() && r1.to_vec().unwrap() == r2.to_vec().unwrap(), "combine: scales differ");
}

/// pf_moe_finalize_hc against moe_pf_finalize followed by
/// pf_hc_combine_norm_quant: X, FP8 xn, scales and row RMS bit-identical, with and
/// without the shared expert, for passes of 1, 77, 300 and 8192 rows. The fused
/// kernel runs in pieces of at most 128 rows with its pointers offset as the engine
/// launches it (a pass larger than moepf::MAX_PREFILL_ROWS), the unfused pair over
/// the whole pass.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_moe_finalize_hc_matches_unfused() {
    let e = env();
    const W: usize = dgx_shapes::XW;
    const K: usize = dgx_shapes::TOPK;
    let norm = upload(&e.ctx, &read_all(&e, &format!("{L}layers.0.attn_hyper_connection.hc_norm.weight")));
    let ffin = e.module.function(c"moe_pf_finalize").unwrap();
    let ffc = e.module.function(names::PF_HC_COMBINE_NORM_QUANT).unwrap();
    let ffused = e.module.function(names::PF_MOE_FINALIZE_HC).unwrap();
    for (n, shared) in [(1usize, true), (77, true), (300, false), (300, true), (8192, true)] {
        let tag = format!("{n} rows, shared {shared}");
        // Expert outputs: TOPK per row in a shuffled member order, as the plan places them.
        let members = n * K;
        let y = gen_act(301, members, H, 2.0);
        let pos: Vec<i32> = (0..members).map(|i| ((i as u64 * 7919 + 13) % members as u64) as i32).collect();
        let w: Vec<f32> = (0..members).map(|i| 0.02 + (h32(i as u32 ^ 0x5bd1) >> 8) as f32 * (1.0 / 16777216.0) * 0.2).collect();
        let sy = gen_act(302, n, H, 1.0);
        let sw: Vec<f32> = (0..n).map(|r| (h32(r as u32 ^ 0x1234) >> 8) as f32 * (1.0 / 16777216.0)).collect();
        let x0 = residual(303, n);
        let inj = gen_act(304, n, 4, 3.0);
        let (yd, pd, wd, syd, swd, id) = (upload(&e.ctx, &y), upload(&e.ctx, &pos), upload(&e.ctx, &w), upload(&e.ctx, &sy), upload(&e.ctx, &sw), upload(&e.ctx, &inj));
        let (x1, x2) = (upload(&e.ctx, &x0), upload(&e.ctx, &x0));
        let ymoe = zeros::<u16>(&e.ctx, n * H);
        let (q1, s1, r1) = (zeros::<u8>(&e.ctx, n * W), zeros::<f32>(&e.ctx, pf::sx_floats(n, W)), zeros::<f32>(&e.ctx, n * 4));
        let (q2, s2, r2) = (zeros::<u8>(&e.ctx, n * W), zeros::<f32>(&e.ctx, pf::sx_floats(n, W)), zeros::<f32>(&e.ctx, n * 4));
        let (np, eps, lds, ldx) = (norm.device_ptr(), 1e-6f32, pf::ldsx(n) as i32, W as i32);
        let (syp, ldsy) = if shared { (syd.device_ptr(), H as i32) } else { (0, 0i32) };
        unsafe {
            // Unfused: moe_pf_finalize -> y_moe, then the combine over the whole pass.
            let (yp, po, wp, rows, swp, out, ldo) = (yd.device_ptr(), pd.device_ptr(), wd.device_ptr(), n as i32, swd.device_ptr(), ymoe.device_ptr(), H as i32);
            let wide = LaunchConfig::linear(((n * H / 8).div_ceil(256) as u32).min(48 * 16), 256);
            e.stream.launch(&ffin, &wide, &mut args![yp, po, wp, rows, syp, ldsy, swp, out, ldo]).unwrap();
            let (xp, mm, ldb, ip) = (x1.device_ptr(), n as i32, H as i32, id.device_ptr());
            let (qp, sp, rp) = (q1.device_ptr(), s1.device_ptr(), r1.device_ptr());
            e.stream.launch(&ffc, &LaunchConfig::linear(n as u32, pf::HC_NORM_THREADS), &mut args![xp, ldx, mm, out, ldb, ip, np, eps, qp, sp, lds, rp]).unwrap();
            // Fused, in pieces of 128 rows.
            for r0 in (0..n).step_by(128) {
                let rows = 128.min(n - r0);
                let po = pd.device_ptr() + (r0 * K * 4) as u64;
                let wp = wd.device_ptr() + (r0 * K * 4) as u64;
                let swp = swd.device_ptr() + (r0 * 4) as u64;
                let syo = if shared { syp + (r0 * H * 2) as u64 } else { 0 };
                let xp = x2.device_ptr() + (r0 * W * 2) as u64;
                let ip = id.device_ptr() + (r0 * 4 * 2) as u64;
                let qp = q2.device_ptr() + (r0 * W) as u64;
                let sp = s2.device_ptr() + (r0 * 4) as u64;
                let rp = r2.device_ptr() + (r0 * 4 * 4) as u64;
                let (yp, mm) = (yd.device_ptr(), rows as i32);
                e.stream
                    .launch(&ffused, &LaunchConfig::linear(rows as u32, pf::HC_NORM_THREADS), &mut args![yp, po, wp, syo, ldsy, swp, xp, ldx, mm, ip, np, eps, qp, sp, lds, rp])
                    .unwrap();
            }
        }
        e.stream.synchronize().unwrap();
        assert!(x1.to_vec().unwrap() == x2.to_vec().unwrap(), "{tag}: X differs");
        assert!(q1.to_vec().unwrap() == q2.to_vec().unwrap(), "{tag}: FP8 xn differs");
        assert!(s1.to_vec().unwrap() == s2.to_vec().unwrap(), "{tag}: scales differ");
        assert!(r1.to_vec().unwrap() == r2.to_vec().unwrap(), "{tag}: row RMS differs");
        assert!(x0 != x2.to_vec().unwrap(), "{tag}: X unchanged");
        println!("{tag}: X, FP8 xn, scales and row RMS bit-identical to moe_pf_finalize + pf_hc_combine_norm_quant");
    }
}

#[allow(dead_code)]
fn _uses(_: sys::CUresult) {}
