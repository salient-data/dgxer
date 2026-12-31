//! G0 tests for per-channel FP8 row scales in the dense, prefill and PLE kernels of a Qwen4 build.
//! The design, the thresholds and the predeclared counts were fixed before the tests were written;
//! the thresholds are the constants below.
//!
//! All data is synthetic: no checkpoint and no fixture file.
//! - Linear families (`gemv_in_*`, `gemv_proj_out_*`, `pf_gemm_bf16`, `pf_proj_out`, `ple_kv`, `ple_pf_kv`): exact-sum
//!   fixtures. Weight codes and activations are integers in [-15, 15], so every product and partial sum is an
//!   integer under 2^24 and any summation order gives the same FP32 sum. Row scales are BF16 values in [0.5, 2) that
//!   are not powers of two. The CPU reference is `bf16(f32(sum) * rs)`, bit-exact.
//! - `pf_gemm_swiglu`: a differential on the GPU. Row n gets scale 2^k(n), k = n mod 7, against a null row scale
//!   with row n's E4M3 exponents raised by k(n). Both must agree bit for bit.
//! - Controls per family: the null-scale launch must differ from the scaled one; for the linear families the CPU
//!   checks that a multiply after the BF16 rounding, and a row-scale array rotated by one row, would both be caught.
//!
//! The CPU tests (not ignored) check every generator premise on the data the GPU tests use. The GPU tests are
//! ignored by default (they launch CUDA) and skip outside a Qwen4 build. Each prints one line,
//! `G0 <family>: compared N, mismatches M, ...`, that the take's pass rule reads.

use std::sync::{Arc, Mutex};

use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::{dense, names, prefill as pf};

const H: usize = dgx_shapes::HIDDEN;
/// The PLE key width (one key per hyper-connection stream).
const PLE_C: usize = dgx_shapes::HC * dgx_shapes::HIDDEN;

/// Predeclared thresholds. Fractions are of the outputs compared, unless stated.
const MIN_NULL_DIFFERS: f64 = 0.90;
const MIN_AFTER_ROUNDING: f64 = 0.10;
const MIN_ROTATION: f64 = 0.90;
const MIN_CURVED: f64 = 0.30;
const MIN_CONTROL_DIFFERS: f64 = 0.90;
const MIN_ROTATED_GPU_DIFFERS: f64 = 0.50;
/// Differential period: odd, and not 3 (2 * INTER + HIDDEN = 3072 = 3 * 2^10 at Qwen4).
const P: usize = 7;

// --- numbers -----------------------------------------------------------------------------------

struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9) | 1)
    }
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    /// Uniform in [-max, max].
    fn int(&mut self, max: i32) -> i32 {
        self.below((2 * max + 1) as u32) as i32 - max
    }
}

fn bf(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

/// f32 -> BF16, round to nearest even (as `__float2bfloat16_rn`).
fn bf16_rn(f: f32) -> u16 {
    assert!(f.is_finite(), "{f}");
    let u = f.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

/// A finite, normal BF16 value or zero (no subnormal, infinity or NaN).
fn bf16_normal(u: u16) -> bool {
    let e = (u >> 7) & 0xFF;
    (e != 0 || u & 0x7F == 0) && e != 0xFF
}

/// The value of an E4M3 (fn) code; NaN codes are refused.
fn e4m3(c: u8) -> f32 {
    let (e, m) = ((c >> 3) & 15, c & 7);
    assert!(!(e == 15 && m == 7), "E4M3 NaN code {c:#04x}");
    let v = if e == 0 { m as f32 / 8.0 * 2f32.powi(-6) } else { (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7) };
    if c & 0x80 != 0 { -v } else { v }
}

/// The E4M3 code of an integer in [-16, 16] (exact).
fn e4m3_int(v: i32) -> u8 {
    assert!(v.abs() <= 16);
    if v == 0 {
        return 0;
    }
    (1u8..=0xFE).find(|&c| c != 0x7F && c != 0x80 && e4m3(c) == v as f32).unwrap()
}

/// A BF16 row scale in [0.5, 2) that is not a power of two.
fn rs_nonpow2(r: &mut Rng) -> f32 {
    loop {
        let u = 0x3F00u16 + r.below(256) as u16;
        if u & 0x7F != 0 {
            return bf(u);
        }
    }
}

fn dot(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(&p, &q)| p as i32 * q as i32).sum()
}

// --- linear fixtures ---------------------------------------------------------------------------

/// Integer weight codes [n][k] (E4M3 of integers in [-wmax, wmax]) and non-power-of-two row scales [n].
struct Lin {
    n: usize,
    k: usize,
    w: Vec<i8>,
    codes: Vec<u8>,
    rs: Vec<f32>,
}

/// E4M3 codes of the integers -16..=16, indexed by v + 16.
fn int_codes() -> Vec<u8> {
    (-16..=16).map(e4m3_int).collect()
}

fn lin(seed: u32, n: usize, k: usize, wmax: i32) -> Lin {
    let mut r = Rng::new(seed);
    let w: Vec<i8> = (0..n * k).map(|_| r.int(wmax) as i8).collect();
    let t = int_codes();
    let codes = w.iter().map(|&v| t[(v as i32 + 16) as usize]).collect();
    let rs = (0..n).map(|_| rs_nonpow2(&mut r)).collect();
    Lin { n, k, w, codes, rs }
}

/// Integer activations [m][k] in [-xmax, xmax].
fn acts(seed: u32, m: usize, k: usize, xmax: i32) -> Vec<i8> {
    let mut r = Rng::new(seed);
    (0..m * k).map(|_| r.int(xmax) as i8).collect()
}

/// The exactness premise, on the data: every |product| summed over K stays under 2^24, so every partial sum of
/// any order is an exact FP32 integer.
fn assert_exact_premise(tag: &str, l: &Lin, x: &[i8]) {
    let wmax = l.w.iter().map(|v| v.unsigned_abs() as u64).max().unwrap();
    let xmax = x.iter().map(|v| v.unsigned_abs() as u64).max().unwrap();
    assert!(l.k as u64 * wmax * xmax < 1 << 24, "{tag}: K {} x {wmax} x {xmax} reaches 2^24", l.k);
}

/// Integer sums [m][n].
fn sums(l: &Lin, x: &[i8], m: usize) -> Vec<i32> {
    let mut s = vec![0; m * l.n];
    for r in 0..m {
        let xr = &x[r * l.k..(r + 1) * l.k];
        for j in 0..l.n {
            s[r * l.n + j] = dot(xr, &l.w[j * l.k..(j + 1) * l.k]);
        }
    }
    s
}

/// The kernel's result: one FP32 multiply of the exact sum, then BF16 round to nearest even.
fn lin_expect(s: i32, rs: f32) -> u16 {
    bf16_rn(s as f32 * rs)
}

/// CPU discrimination of the expected values `want(i, rs_index)`: the fraction of outputs a multiply after the
/// BF16 rounding would change, and the fraction a row-scale array rotated by one row would change.
#[derive(Default)]
struct Disc {
    total: usize,
    after: usize,
    rot: usize,
}

impl Disc {
    fn add(&mut self, s: &[i32], rs: &[f32], m: usize, n: usize) {
        for r in 0..m {
            for j in 0..n {
                let v = s[r * n + j];
                let want = lin_expect(v, rs[j]);
                self.total += 1;
                self.after += (bf16_rn(bf(bf16_rn(v as f32)) * rs[j]) != want) as usize;
                self.rot += (lin_expect(v, rs[(j + 1) % n]) != want) as usize;
            }
        }
    }
    fn fractions(&self) -> (f64, f64) {
        (self.after as f64 / self.total as f64, self.rot as f64 / self.total as f64)
    }
}

// --- the power-of-two differential --------------------------------------------------------------

/// Rows of E4M3 codes for the differential: `eff` (the comparison run, null row scale) has exponent fields 7..10;
/// `base` (the scaled run) is `eff` with each row's field lowered by k(n) = (n0 + n) mod 7, and `pow2[n]` = 2^k(n).
struct Diff {
    k: usize,
    eff: Vec<u8>,
    base: Vec<u8>,
    pow2: Vec<f32>,
}

fn diff_rows(seed: u32, n: usize, k: usize, n0: usize) -> Diff {
    let mut r = Rng::new(seed);
    let (mut eff, mut base, mut pow2) = (Vec::with_capacity(n * k), Vec::with_capacity(n * k), Vec::with_capacity(n));
    for j in 0..n {
        let kj = ((n0 + j) % P) as u8;
        pow2.push(2f32.powi(kj as i32));
        for _ in 0..k {
            let (s, e, m) = ((r.below(2) as u8) << 7, 7 + r.below(4) as u8, r.below(8) as u8);
            let (fe, fb) = (e, e - kj);
            // Conditions: both codes normal, no NaN, no saturation (fields 1..14).
            assert!((1..=14).contains(&fe) && (1..=14).contains(&fb), "row {j}: fields {fe} / {fb}");
            let (ce, cb) = (s | (fe << 3) | m, s | (fb << 3) | m);
            assert_eq!(e4m3(ce), e4m3(cb) * 2f32.powi(kj as i32));
            eff.push(ce);
            base.push(cb);
        }
    }
    Diff { k, eff, base, pow2 }
}

/// FP8 activation codes [m][k] with exponent field 1: +-(1 + m/8) 2^-6, normal.
fn small_act_codes(seed: u32, m: usize, k: usize) -> Vec<u8> {
    let mut r = Rng::new(seed);
    (0..m * k).map(|_| ((r.below(2) as u8) << 7) | (1 << 3) | r.below(8) as u8).collect()
}

/// Fraction of gate rows with k(n) != 0 whose sum (in the comparison's units) lies in [0.25, 8], where silu is
/// curved, so a multiply after SwiGLU would differ from one before it.
fn curved_fraction(x: &[u8], m: usize, d: &Diff, gate_rows: usize, n0: usize) -> f64 {
    let xv: Vec<f64> = x.iter().map(|&c| e4m3(c) as f64).collect();
    let (mut tot, mut curved) = (0usize, 0usize);
    for r in 0..m {
        for j in 0..gate_rows {
            if (n0 + j) % P == 0 {
                continue;
            }
            let g: f64 = (0..d.k).map(|i| xv[r * d.k + i] * e4m3(d.eff[j * d.k + i]) as f64).sum();
            tot += 1;
            curved += (0.25..=8.0).contains(&g.abs()) as usize;
        }
    }
    curved as f64 / tot as f64
}

// --- GPU ---------------------------------------------------------------------------------------

/// Serialises the GPU tests in this file.
static GPU: Mutex<()> = Mutex::new(());

struct Env {
    ctx: Arc<Context>,
    module: Arc<Module>,
    stream: Stream,
    _serial: std::sync::MutexGuard<'static, ()>,
}

fn env() -> Option<Env> {
    if !dgx_shapes::IS_QWEN4 {
        println!("skipped: not a Qwen4 build");
        return None;
    }
    let serial = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = Context::new(0).expect("CUDA context");
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).expect("load fatbin");
    let stream = Stream::new(&ctx).unwrap();
    Some(Env { ctx, module, stream, _serial: serial })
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

struct Packed {
    w: DeviceBuffer<u8>,
    s: DeviceBuffer<f32>,
    strips: usize,
    k: usize,
}

/// Packs segments of E4M3 codes ([rows][k] each), concatenated along N, with gemv_pack_fp8_codes (the loader's
/// per-channel packer: codes unchanged, every block scale 1).
fn pack_codes(e: &Env, segs: &[(&[u8], usize)], k: usize) -> Packed {
    let rows: Vec<usize> = segs.iter().map(|s| s.1).collect();
    let first = dense::segment_strips(&rows);
    let strips = first.last().unwrap() + dense::strips(*rows.last().unwrap());
    let w = zeros::<u8>(&e.ctx, dense::packed_bytes(strips, k));
    let s = zeros::<f32>(&e.ctx, dense::scale_count(strips, k));
    let f = e.module.function(names::GEMV_PACK_FP8_CODES).unwrap();
    for (i, (codes, n)) in segs.iter().enumerate() {
        assert_eq!(codes.len(), n * k);
        let src = upload(&e.ctx, codes);
        let (sp, nn, kk, lds, dst, sc, s0) = (src.device_ptr(), *n as i32, k as i32, k as i64, w.device_ptr(), s.device_ptr(), first[i] as i32);
        let cfg = LaunchConfig { grid: dense::pack_grid(*n, k), block: (dense::PACK_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
        unsafe { e.stream.launch(&f, &cfg, &mut args![sp, nn, kk, lds, dst, sc, s0]).unwrap() };
        e.stream.synchronize().unwrap();
    }
    assert!(s.to_vec().unwrap().iter().all(|&v| v == 1.0), "gemv_pack_fp8_codes: a block scale is not 1");
    Packed { w, s, strips, k }
}

/// The prefill kernels' transposed weight scales (pf_scales_t).
fn scales_t(e: &Env, p: &Packed) -> DeviceBuffer<f32> {
    let swt = zeros::<f32>(&e.ctx, pf::swt_floats(p.strips, p.k));
    let f = e.module.function(names::PF_SCALES_T).unwrap();
    let (sp, st, kb, tp, ld) = (p.s.device_ptr(), p.strips as i32, pf::ksb(p.k) as i32, swt.device_ptr(), pf::ldsw(p.strips) as i32);
    unsafe { e.stream.launch(&f, &LaunchConfig::linear(64, 256), &mut args![sp, st, kb, tp, ld]).unwrap() };
    e.stream.synchronize().unwrap();
    swt
}

fn gemm_fn(e: &Env, name: &std::ffi::CStr) -> dgx_gpu::Function {
    let f = e.module.function(name).unwrap();
    f.set_max_dynamic_shared_mem(pf::GEMM_SMEM_BYTES).unwrap();
    f
}

fn gemm_cfg(grid: u32) -> LaunchConfig {
    LaunchConfig { grid: (grid, 1, 1), block: (pf::GEMM_THREADS, 1, 1), shared_mem_bytes: pf::GEMM_SMEM_BYTES, pdl: true }
}

/// Counts and prints the outputs that differ from `want` (the first 5 in full).
fn mismatches(tag: &str, got: &[u16], want: &[u16]) -> usize {
    assert_eq!(got.len(), want.len());
    let bad: Vec<usize> = (0..got.len()).filter(|&i| got[i] != want[i]).collect();
    for &i in bad.iter().take(5) {
        println!("{tag}: output {i}: got {:#06x} ({}), want {:#06x} ({})", got[i], bf(got[i]), want[i], bf(want[i]));
    }
    bad.len()
}

fn differs(a: &[u16], b: &[u16]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

fn abnormal(v: &[u16]) -> usize {
    v.iter().filter(|&&u| !bf16_normal(u)).count()
}

/// Prints the family's line and asserts its pass rule: no mismatch, and every fraction at least its threshold.
fn finish(family: &str, compared: usize, bad: usize, fractions: &[(&str, f64, f64)]) {
    let mut line = format!("G0 {family}: compared {compared}, mismatches {bad}");
    for (name, v, min) in fractions {
        line += &format!(", {name} {v:.4} (min {min})");
    }
    println!("{line}");
    assert_eq!(bad, 0, "{family}: {bad} mismatches");
    for (name, v, min) in fractions {
        assert!(v >= min, "{family}: {name} {v} below {min}");
    }
}

// --- linear families: decode ---------------------------------------------------------------------

const GEMV_IN_ROWS: usize = 1000;
const GEMV_IN_MS: [usize; 4] = [1, 13, 32, 64];

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn g0_gemv_in() {
    let Some(e) = env() else { return };
    let (n, k) = (GEMV_IN_ROWS, H);
    let l = lin(11, n, k, 15);
    let p = pack_codes(&e, &[(&l.codes[..], n)], k);
    let rsd = upload(&e.ctx, &l.rs);
    let (mut compared, mut bad, mut null_bad, mut null_diff, mut disc) = (0, 0, 0, 0, Disc::default());
    for m in GEMV_IN_MS {
        let x = acts(100 + m as u32, m, k, 15);
        assert_exact_premise("gemv_in", &l, &x);
        let xd = upload(&e.ctx, &x.iter().map(|&v| bf16_rn(v as f32)).collect::<Vec<u16>>());
        let s = sums(&l, &x, m);
        let want: Vec<u16> = (0..m * n).map(|i| lin_expect(s[i], l.rs[i % n])).collect();
        let want_null: Vec<u16> = s.iter().map(|&v| bf16_rn(v as f32)).collect();
        let f = e.module.function(if m <= 32 { names::GEMV_IN[dense::variant(m)] } else { names::GEMV_IN_M64G8 }).unwrap();
        let run = |rs: u64| {
            let out = zeros::<u16>(&e.ctx, m * n);
            let cfg = LaunchConfig { grid: (dense::GRID, 1, 1), block: (dense::IN_THREADS, 1, 1), shared_mem_bytes: 0, pdl: true };
            let (wp, sp, st, xp, ldx, mm, op, ldo) = (p.w.device_ptr(), p.s.device_ptr(), p.strips as i32, xd.device_ptr(), k as i32, m as i32, out.device_ptr(), n as i32);
            unsafe { dgx_gpu::launch_plus!(e.stream, &f, &cfg, true, rs; wp, sp, st, xp, ldx, mm, op, ldo).unwrap() };
            e.stream.synchronize().unwrap();
            out.to_vec().unwrap()
        };
        let (got, null) = (run(rsd.device_ptr()), run(0));
        bad += mismatches(&format!("gemv_in M={m}"), &got, &want);
        null_bad += mismatches(&format!("gemv_in M={m} null"), &null, &want_null);
        null_diff += differs(&got, &null);
        compared += m * n;
        disc.add(&s, &l.rs, m, n);
    }
    assert_eq!(null_bad, 0, "gemv_in: the null-scale launch is not the exact sum");
    let (after, rot) = disc.fractions();
    finish("gemv_in", compared, bad, &[("null-differs", null_diff as f64 / compared as f64, MIN_NULL_DIFFERS), ("after-rounding", after, MIN_AFTER_ROUNDING), ("rotation", rot, MIN_ROTATION)]);
}

const PROJ_OUT_MS: [usize; 3] = [1, 13, 32];
/// inj = 256 makes the hyper-connection gate 2 / (1 + __expf(-64)) = 2 exactly, so X_out = 0 + 2 y = 2 y.
const INJ_256: u16 = 0x4380;

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn g0_gemv_proj_out() {
    let Some(e) = env() else { return };
    let (n, k, hc) = (dense::PROJ_OUT_N, dense::PROJ_OUT_K, dgx_shapes::HC);
    assert_eq!(bf(INJ_256), 256.0);
    let l = lin(21, n, k, 15);
    let p = pack_codes(&e, &[(&l.codes[..], n)], k);
    let rsd = upload(&e.ctx, &l.rs);
    let partial = zeros::<f32>(&e.ctx, dense::PROJ_OUT_PARTIAL_FLOATS);
    let counters = zeros::<u32>(&e.ctx, dense::PROJ_OUT_COUNTERS);
    let (mut compared, mut bad, mut null_bad, mut null_diff, mut disc) = (0, 0, 0, 0, Disc::default());
    for m in PROJ_OUT_MS {
        let x = acts(200 + m as u32, m, k, 15);
        assert_exact_premise("gemv_proj_out", &l, &x);
        let xd = upload(&e.ctx, &x.iter().map(|&v| bf16_rn(v as f32)).collect::<Vec<u16>>());
        let inj = upload(&e.ctx, &vec![INJ_256; m * hc]);
        let s = sums(&l, &x, m);
        let expand = |y: &dyn Fn(usize) -> u16| -> Vec<u16> {
            (0..m * hc * n).map(|i| bf16_rn(2.0 * bf(y((i / (hc * n)) * n + i % n)))).collect()
        };
        let want = expand(&|i| lin_expect(s[i], l.rs[i % n]));
        let want_null = expand(&|i| bf16_rn(s[i] as f32));
        let f = e.module.function(names::GEMV_PROJ_OUT[dense::variant(m)]).unwrap();
        let run = |rs: u64| {
            let xo = zeros::<u16>(&e.ctx, m * hc * n);
            let cfg = LaunchConfig { grid: (dense::proj_out_grid(names::GEMV_PROJ_OUT[dense::variant(m)]), 1, 1), block: (dense::PROJ_OUT_THREADS, 1, 1), shared_mem_bytes: 0, pdl: true };
            let (wp, sp, xp, ldx, mm, op, ldo, ip, ldi, pp, cp) = (
                p.w.device_ptr(), p.s.device_ptr(), xd.device_ptr(), k as i32, m as i32, xo.device_ptr(), (hc * n) as i32,
                inj.device_ptr(), hc as i32, partial.device_ptr(), counters.device_ptr(),
            );
            unsafe { dgx_gpu::launch_plus!(e.stream, &f, &cfg, true, rs; wp, sp, xp, ldx, mm, op, ldo, ip, ldi, pp, cp).unwrap() };
            e.stream.synchronize().unwrap();
            assert!(counters.to_vec().unwrap().iter().all(|&c| c == 0), "gemv_proj_out: counters not reset");
            xo.to_vec().unwrap()
        };
        let (got, null) = (run(rsd.device_ptr()), run(0));
        bad += mismatches(&format!("gemv_proj_out M={m}"), &got, &want);
        null_bad += mismatches(&format!("gemv_proj_out M={m} null"), &null, &want_null);
        null_diff += differs(&got, &null);
        compared += m * hc * n;
        disc.add(&s, &l.rs, m, n);
    }
    assert_eq!(null_bad, 0, "gemv_proj_out: the null-scale launch is not 2 x the exact sum");
    let (after, rot) = disc.fractions();
    finish("gemv_proj_out", compared, bad, &[("null-differs", null_diff as f64 / compared as f64, MIN_NULL_DIFFERS), ("after-rounding", after, MIN_AFTER_ROUNDING), ("rotation", rot, MIN_ROTATION)]);
}

// --- linear families: prefill ------------------------------------------------------------------------

const PF_ROWS: usize = 1000; // 125 strips: the last 32-strip tile is partial
const PF_MS: [usize; 3] = [1, 100, 300];

/// Host-written FP8 activations (E4M3 of integers) with every activation scale 1, so the GEMM's activation scale
/// and its group rescaling are exact.
struct PfActs {
    q: DeviceBuffer<u8>,
    sx: DeviceBuffer<f32>,
}

fn pf_acts(e: &Env, x: &[i8], m: usize, k: usize) -> PfActs {
    let t = int_codes();
    let codes: Vec<u8> = x.iter().map(|&v| t[(v as i32 + 16) as usize]).collect();
    pf_codes(e, &codes, m, k)
}

/// The prefill GEMMs read FP8 activations in pf_quant's permuted storage: stored byte b of each 16-input group G
/// holds input 16 G + PF_PERM[b] (kernels/prefill.cu, `PERM`). Q4T1 wrote them in natural order, so every sum paired
/// inputs with the wrong weights.
const PF_PERM: [usize; 16] = [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15];

/// Natural-order codes [m][k] in the permuted storage order.
fn pf_permute(codes: &[u8], m: usize, k: usize) -> Vec<u8> {
    assert!(k.is_multiple_of(16) && codes.len() == m * k);
    (0..m * k).map(|i| codes[(i & !15) + PF_PERM[i & 15]]).collect()
}

fn pf_codes(e: &Env, codes: &[u8], m: usize, k: usize) -> PfActs {
    PfActs { q: upload(&e.ctx, &pf_permute(codes, m, k)), sx: upload(&e.ctx, &vec![1f32; pf::sx_floats(m, k)]) }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn g0_pf_gemm_bf16() {
    let Some(e) = env() else { return };
    let (n, k) = (PF_ROWS, H);
    let l = lin(31, n, k, 15);
    let p = pack_codes(&e, &[(&l.codes[..], n)], k);
    let swt = scales_t(&e, &p);
    let bmap = unsafe { pf::weight_map(p.w.device_ptr(), p.strips, k, 32).unwrap() };
    let rsd = upload(&e.ctx, &l.rs);
    let f = gemm_fn(&e, names::PF_GEMM_BF16);
    let (mut compared, mut bad, mut null_bad, mut null_diff, mut disc) = (0, 0, 0, 0, Disc::default());
    for m in PF_MS {
        let x = acts(300 + m as u32, m, k, 15);
        assert_exact_premise("pf_gemm_bf16", &l, &x);
        let a = pf_acts(&e, &x, m, k);
        let amap = unsafe { pf::act_map(a.q.device_ptr(), m, k).unwrap() };
        let s = sums(&l, &x, m);
        let want: Vec<u16> = (0..m * n).map(|i| lin_expect(s[i], l.rs[i % n])).collect();
        let want_null: Vec<u16> = s.iter().map(|&v| bf16_rn(v as f32)).collect();
        let run = |rs: u64| {
            let out = zeros::<u16>(&e.ctx, m * n);
            let (sp, lds, mm, kk, wt, ldw, ss, op, ldo, band) =
                (a.sx.device_ptr(), pf::ldsx(m) as i32, m as i32, k as i32, swt.device_ptr(), pf::ldsw(p.strips) as i32, p.strips as i32, out.device_ptr(), n as i32, pf::BAND);
            unsafe {
                dgx_gpu::launch_plus!(e.stream, &f, &gemm_cfg(pf::gemm_grid(m, pf::n_tiles(p.strips))), true, rs;
                    amap, bmap, sp, lds, mm, kk, wt, ldw, ss, op, ldo, band).unwrap()
            };
            e.stream.synchronize().unwrap();
            out.to_vec().unwrap()
        };
        let (got, null) = (run(rsd.device_ptr()), run(0));
        bad += mismatches(&format!("pf_gemm_bf16 M={m}"), &got, &want);
        null_bad += mismatches(&format!("pf_gemm_bf16 M={m} null"), &null, &want_null);
        null_diff += differs(&got, &null);
        compared += m * n;
        disc.add(&s, &l.rs, m, n);
    }
    assert_eq!(null_bad, 0, "pf_gemm_bf16: the null-scale launch is not the exact sum");
    let (after, rot) = disc.fractions();
    finish("pf_gemm_bf16", compared, bad, &[("null-differs", null_diff as f64 / compared as f64, MIN_NULL_DIFFERS), ("after-rounding", after, MIN_AFTER_ROUNDING), ("rotation", rot, MIN_ROTATION)]);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn g0_pf_proj_out() {
    let Some(e) = env() else { return };
    let (n, k, hc) = (dense::PROJ_OUT_N, dense::PROJ_OUT_K, dgx_shapes::HC);
    let l = lin(41, n, k, 15);
    let p = pack_codes(&e, &[(&l.codes[..], n)], k);
    let swt = scales_t(&e, &p);
    let bmap = unsafe { pf::weight_map(p.w.device_ptr(), p.strips, k, 32).unwrap() };
    let rsd = upload(&e.ctx, &l.rs);
    let f = gemm_fn(&e, names::PF_PROJ_OUT);
    let (mut compared, mut bad, mut null_bad, mut null_diff, mut disc) = (0, 0, 0, 0, Disc::default());
    for m in PF_MS {
        let x = acts(400 + m as u32, m, k, 15);
        assert_exact_premise("pf_proj_out", &l, &x);
        let a = pf_acts(&e, &x, m, k);
        let amap = unsafe { pf::act_map(a.q.device_ptr(), m, k).unwrap() };
        let inj = upload(&e.ctx, &vec![INJ_256; m * hc]);
        let s = sums(&l, &x, m);
        let expand = |y: &dyn Fn(usize) -> u16| -> Vec<u16> {
            (0..m * hc * n).map(|i| bf16_rn(2.0 * bf(y((i / (hc * n)) * n + i % n)))).collect()
        };
        let want = expand(&|i| lin_expect(s[i], l.rs[i % n]));
        let want_null = expand(&|i| bf16_rn(s[i] as f32));
        let run = |rs: u64| {
            let xo = zeros::<u16>(&e.ctx, m * hc * n);
            let (sp, lds, mm, kk, wt, ldw, ss, xp, ldx, ip, ldi, band) = (
                a.sx.device_ptr(), pf::ldsx(m) as i32, m as i32, k as i32, swt.device_ptr(), pf::ldsw(p.strips) as i32, p.strips as i32,
                xo.device_ptr(), (hc * n) as i32, inj.device_ptr(), hc as i32, pf::BAND,
            );
            unsafe {
                dgx_gpu::launch_plus!(e.stream, &f, &gemm_cfg(pf::gemm_grid(m, pf::n_tiles(p.strips))), true, rs;
                    amap, bmap, sp, lds, mm, kk, wt, ldw, ss, xp, ldx, ip, ldi, band).unwrap()
            };
            e.stream.synchronize().unwrap();
            xo.to_vec().unwrap()
        };
        let (got, null) = (run(rsd.device_ptr()), run(0));
        bad += mismatches(&format!("pf_proj_out M={m}"), &got, &want);
        null_bad += mismatches(&format!("pf_proj_out M={m} null"), &null, &want_null);
        null_diff += differs(&got, &null);
        compared += m * hc * n;
        disc.add(&s, &l.rs, m, n);
    }
    assert_eq!(null_bad, 0, "pf_proj_out: the null-scale launch is not 2 x the exact sum");
    let (after, rot) = disc.fractions();
    finish("pf_proj_out", compared, bad, &[("null-differs", null_diff as f64 / compared as f64, MIN_NULL_DIFFERS), ("after-rounding", after, MIN_AFTER_ROUNDING), ("rotation", rot, MIN_ROTATION)]);
}

// --- SwiGLU family: pf_gemm_swiglu (differential) -------------------------------------------------

/// The shared expert's gate_up: gate rows then up rows, INTER each; row scales [gate; up].
const SWI_NH: usize = dgx_shapes::INTER;
/// Strips per TMA box of pf_gemm_swiglu's weight map: half of a 32-strip tile.
const SWIGLU_BOX: u32 = 16;

fn swiglu_fixture() -> (Diff, Vec<Vec<u8>>) {
    let d = diff_rows(51, 2 * SWI_NH, H, 0);
    let xs = PF_MS.iter().map(|&m| small_act_codes(500 + m as u32, m, H)).collect();
    (d, xs)
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn g0_pf_gemm_swiglu() {
    let Some(e) = env() else { return };
    let (d, xs) = swiglu_fixture();
    let k = H;
    let seg = |c: &[u8]| -> Packed { pack_codes(&e, &[(&c[..SWI_NH * k], SWI_NH), (&c[SWI_NH * k..], SWI_NH)], k) };
    let (pb, pe) = (seg(&d.base), seg(&d.eff));
    let (sb, se) = (scales_t(&e, &pb), scales_t(&e, &pe));
    let rot: Vec<f32> = (0..2 * SWI_NH).map(|j| d.pow2[(j + 1) % (2 * SWI_NH)]).collect();
    let (pow2d, rotd) = (upload(&e.ctx, &d.pow2), upload(&e.ctx, &rot));
    let f = gemm_fn(&e, names::PF_GEMM_SWIGLU);
    let (mut compared, mut bad, mut ctrl_diff, mut rot_diff, mut abn) = (0, 0, 0, 0, 0);
    for (mi, &m) in PF_MS.iter().enumerate() {
        let a = pf_codes(&e, &xs[mi], m, k);
        let amap = unsafe { pf::act_map(a.q.device_ptr(), m, k).unwrap() };
        let run = |p: &Packed, swt: &DeviceBuffer<f32>, rs: u64| {
            // pf_gemm_swiglu loads two boxes per tile (16 gate strips, then the 16 matching up strips), so its weight
            // map has 16-strip boxes (BPolicy<PAIRS>::BOX; prefill_bench.rs and the engine's shared_gu map do the same).
            // A 32-strip box overruns the stage's 32-strip B buffer (Q4T1: CUDA_ERROR_ILLEGAL_ADDRESS).
            let bmap = unsafe { pf::weight_map(p.w.device_ptr(), p.strips, k, SWIGLU_BOX).unwrap() };
            let h = zeros::<u16>(&e.ctx, m * SWI_NH);
            let (sp, lds, mm, kk, wt, ldw, ss, hp, ldh, band) =
                (a.sx.device_ptr(), pf::ldsx(m) as i32, m as i32, k as i32, swt.device_ptr(), pf::ldsw(p.strips) as i32, p.strips as i32, h.device_ptr(), SWI_NH as i32, pf::BAND);
            unsafe {
                dgx_gpu::launch_plus!(e.stream, &f, &gemm_cfg(pf::swiglu_grid(m, p.strips)), true, rs;
                    amap, bmap, sp, lds, mm, kk, wt, ldw, ss, hp, ldh, band).unwrap()
            };
            e.stream.synchronize().unwrap();
            h.to_vec().unwrap()
        };
        let scaled = run(&pb, &sb, pow2d.device_ptr());
        let shifted = run(&pe, &se, 0);
        let control = run(&pb, &sb, 0);
        let rotated = run(&pb, &sb, rotd.device_ptr());
        bad += mismatches(&format!("pf_gemm_swiglu M={m}"), &scaled, &shifted);
        ctrl_diff += differs(&scaled, &control);
        rot_diff += differs(&rotated, &shifted);
        abn += abnormal(&scaled);
        compared += m * SWI_NH;
    }
    assert_eq!(abn, 0, "pf_gemm_swiglu: {abn} outputs not normal in BF16");
    let c = compared as f64;
    finish("pf_gemm_swiglu", compared, bad, &[("control-differs", ctrl_diff as f64 / c, MIN_CONTROL_DIFFERS), ("rotated-differs", rot_diff as f64 / c, MIN_ROTATED_GPU_DIFFERS)]);
}

// --- linear families: PLE key/value --------------------------------------------------------------

/// The [key; value] weights as dgx_ple::kv_weights::tile lays them out: [tile][kb][j][lane][8] of the C + H rows.
fn ple_tile(w: &[u16], rows: usize, k: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(w.len());
    for t in 0..rows / 16 {
        for kb in 0..k / 64 {
            for j in 0..4 {
                for lane in 0..32 {
                    let (g, q) = (lane / 4, lane % 4);
                    let r = 16 * t + g + 8 * (j / 2);
                    out.extend_from_slice(&w[r * k + 64 * kb + 16 * q + 8 * (j % 2)..][..8]);
                }
            }
        }
    }
    out
}

/// [key_proj; value_proj] (C + H rows, K = H) as integer codes widened to BF16 (the loader's PleKv job), with the
/// row scales [C + H].
fn ple_fixture() -> Lin {
    lin(61, PLE_C + H, H, 15)
}

struct PleRun {
    w: DeviceBuffer<u16>,
    rs: DeviceBuffer<f32>,
}

fn ple_upload(e: &Env, l: &Lin) -> PleRun {
    let wb: Vec<u16> = l.codes.iter().map(|&c| bf16_rn(e4m3(c))).collect();
    PleRun { w: upload(&e.ctx, &ple_tile(&wb, l.n, l.k)), rs: upload(&e.ctx, &l.rs) }
}

/// Runs a PLE kv kernel through `launch(rs, e8, key, value, rows)` for each batch of rows and checks key and value.
fn ple_case(family: &str, e: &Env, l: &Lin, rs: u64, batches: &[usize], seed: u32, launch: &dyn Fn(u64, u64, u64, u64, usize)) {
    let (mut compared, mut bad, mut null_bad, mut null_diff, mut disc) = (0, 0, 0, 0, Disc::default());
    for &rows in batches {
        let x = acts(seed + rows as u32, rows, H, 15);
        assert_exact_premise(family, l, &x);
        let e8 = upload(&e.ctx, &x.iter().map(|&v| bf16_rn(v as f32)).collect::<Vec<u16>>());
        let s = sums(l, &x, rows);
        let n = l.n;
        // Outputs: key [rows][C] then value [rows][H]; merged row j < C is key j, else value j - C.
        let order = |r: usize, j: usize| r * n + j;
        let gather = |f: &dyn Fn(usize, usize) -> u16| -> Vec<u16> {
            let mut v = Vec::with_capacity(rows * n);
            for r in 0..rows {
                v.extend((0..PLE_C).map(|j| f(r, j)));
            }
            for r in 0..rows {
                v.extend((PLE_C..n).map(|j| f(r, j)));
            }
            v
        };
        let want = gather(&|r, j| lin_expect(s[order(r, j)], l.rs[j]));
        let want_null = gather(&|r, j| bf16_rn(s[order(r, j)] as f32));
        let run = |rs: u64| {
            let (key, value) = (zeros::<u16>(&e.ctx, rows * PLE_C), zeros::<u16>(&e.ctx, rows * H));
            launch(rs, e8.device_ptr(), key.device_ptr(), value.device_ptr(), rows);
            e.stream.synchronize().unwrap();
            let mut v = key.to_vec().unwrap();
            v.extend(value.to_vec().unwrap());
            v
        };
        let (got, null) = (run(rs), run(0));
        bad += mismatches(&format!("{family} rows={rows}"), &got, &want);
        null_bad += mismatches(&format!("{family} rows={rows} null"), &null, &want_null);
        null_diff += differs(&got, &null);
        compared += rows * n;
        disc.add(&s, &l.rs, rows, n);
    }
    assert_eq!(null_bad, 0, "{family}: the null-scale launch is not the exact sum");
    let (after, rot) = disc.fractions();
    finish(family, compared, bad, &[("null-differs", null_diff as f64 / compared as f64, MIN_NULL_DIFFERS), ("after-rounding", after, MIN_AFTER_ROUNDING), ("rotation", rot, MIN_ROTATION)]);
}

const PLE_KV_ROWS: [usize; 2] = [1, 32];
const PLE_PF_KV_ROWS: [usize; 1] = [300];

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn g0_ple_kv() {
    let Some(e) = env() else { return };
    assert!(dgx_shapes::PLE_BF16, "Qwen4 PLE rows are BF16");
    let l = ple_fixture();
    let pr = ple_upload(&e, &l);
    let f = e.module.function(names::PLE_KV).unwrap();
    let wp = pr.w.device_ptr();
    let launch = |rs: u64, e8: u64, key: u64, value: u64, rows: usize| {
        // 48 blocks x T_PLE_KV_WARPS warps; the BF16 kernel reads e8 from global memory (no shared memory).
        let cfg = LaunchConfig { grid: (48, 1, 1), block: (dgx_shapes::T_PLE_KV_WARPS as u32 * 32, 1, 1), shared_mem_bytes: 0, pdl: true };
        let (scale, rr) = (1f32, rows as u32);
        unsafe { dgx_gpu::launch_plus!(e.stream, &f, &cfg, true, rs; e8, scale, wp, key, value, rr).unwrap() };
    };
    ple_case("ple_kv", &e, &l, pr.rs.device_ptr(), &PLE_KV_ROWS, 600, &launch);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn g0_ple_pf_kv() {
    let Some(e) = env() else { return };
    assert!(dgx_shapes::PLE_BF16, "Qwen4 PLE rows are BF16");
    let l = ple_fixture();
    let pr = ple_upload(&e, &l);
    let f = e.module.function(names::PLE_PF_KV).unwrap();
    f.set_max_dynamic_shared_mem(dgx_kernels::PLE_PF_KV_SMEM).unwrap();
    let wp = pr.w.device_ptr();
    let launch = |rs: u64, e8: u64, key: u64, value: u64, rows: usize| {
        let cfg = LaunchConfig {
            grid: (rows.div_ceil(256) as u32, ((PLE_C + H) / 128) as u32, 1),
            block: (256, 1, 1),
            shared_mem_bytes: dgx_kernels::PLE_PF_KV_SMEM,
            pdl: true,
        };
        let (scale, rr) = (1f32, rows as i32);
        unsafe { dgx_gpu::launch_plus!(e.stream, &f, &cfg, true, rs; e8, scale, rr, wp, key, value).unwrap() };
    };
    ple_case("ple_pf_kv", &e, &l, pr.rs.device_ptr(), &PLE_PF_KV_ROWS, 700, &launch);
}

// --- CPU tests: generators, premises, discrimination ----------------------------------------------

#[test]
fn g0_cpu_e4m3_integers_and_scales() {
    for v in -16..=16 {
        assert_eq!(e4m3(e4m3_int(v)), v as f32, "{v}");
        assert!(bf16_normal(bf16_rn(v as f32)));
        assert_eq!(bf(bf16_rn(v as f32)), v as f32);
    }
    let mut r = Rng::new(1);
    for _ in 0..10000 {
        let s = rs_nonpow2(&mut r);
        assert!((0.5..2.0).contains(&s) && s.to_bits() & 0x7F_FFFF != 0, "{s}");
    }
    // The hyper-connection gate premise: inj = 256 is exact in BF16, and 1 + exp(-64) rounds to 1 in FP32.
    assert_eq!(bf(INJ_256), 256.0);
    assert_eq!(1f32 + (-64f32).exp(), 1.0);
    // PF_PERM is the kernel's PERM (kernels/prefill.cu), and a permutation of 0..16.
    let src = include_str!("../../../kernels/prefill.cu");
    let line = src.lines().find(|l| l.starts_with("__constant__ unsigned char PERM[16] = {")).expect("PERM in prefill.cu");
    let kernel: Vec<usize> = line[line.find('{').unwrap() + 1..line.find('}').unwrap()].split(',').map(|v| v.trim().parse().unwrap()).collect();
    assert_eq!(kernel, PF_PERM.to_vec());
    let mut seen = PF_PERM.to_vec();
    seen.sort_unstable();
    assert_eq!(seen, (0..16).collect::<Vec<_>>());
    let p = pf_permute(&(0..32u8).collect::<Vec<_>>(), 1, 32);
    assert_eq!(&p[..8], &[0, 1, 8, 9, 2, 3, 10, 11]);
    assert_eq!(p[16], 16);
}

/// Premises and discrimination for every linear family, on its first rows (the GPU tests recheck on all rows).
#[test]
fn g0_cpu_linear_premises_and_discrimination() {
    let cases: [(&str, u32, usize, usize, u32, usize); 5] = [
        ("gemv_in", 11, GEMV_IN_ROWS, H, 100, GEMV_IN_MS[0]),
        ("gemv_proj_out", 21, dense::PROJ_OUT_N, dense::PROJ_OUT_K, 200, PROJ_OUT_MS[0]),
        ("pf_gemm_bf16", 31, PF_ROWS, H, 300, PF_MS[0]),
        ("pf_proj_out", 41, dense::PROJ_OUT_N, dense::PROJ_OUT_K, 400, PF_MS[0]),
        ("ple_kv", 61, PLE_C + H, H, 600, PLE_KV_ROWS[0]),
    ];
    for (tag, seed, n, k, xseed, m) in cases {
        let l = lin(seed, n, k, 15);
        let x = acts(xseed + m as u32, m, k, 15);
        assert_exact_premise(tag, &l, &x);
        let s = sums(&l, &x, m);
        assert!(s.iter().all(|&v| v.unsigned_abs() < 1 << 24));
        let mut d = Disc::default();
        d.add(&s, &l.rs, m, n);
        let (after, rot) = d.fractions();
        println!("{tag}: after-rounding {after:.4}, rotation {rot:.4} ({} outputs)", d.total);
        assert!(after >= MIN_AFTER_ROUNDING && rot >= MIN_ROTATION, "{tag}: after {after}, rotation {rot}");
    }
}

#[test]
fn g0_cpu_swiglu_premises() {
    // diff_rows asserts every code normal (fields 1..14) and eff = base x 2^k exactly.
    let (d, xs) = swiglu_fixture();
    assert!(d.pow2.iter().all(|&s| bf16_normal(bf16_rn(s)) && bf(bf16_rn(s)) == s));
    for x in &xs {
        assert!(x.iter().all(|&c| (c >> 3) & 15 == 1));
    }
    let cf = curved_fraction(&xs[1][..8 * H], 8, &d, SWI_NH, 0);
    println!("pf_gemm_swiglu: curved fraction {cf:.4} (first 8 rows of M = {})", PF_MS[1]);
    assert!(cf >= MIN_CURVED, "{cf}");
}
