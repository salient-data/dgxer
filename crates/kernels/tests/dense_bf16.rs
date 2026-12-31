//! Native BF16 weights, the bf16 dense mode: `gemv_pack_bf16` and the `_bf16` kernels, family 1
//! (`gemv_in_bf16_m{8,16,32}`, `gemv_in_bf16_m64g8`, `gemv_proj_out_bf16_m{8,16,32}`) and family 2
//! (`gemv_lm_head_bf16_m{8,16,32}`, `hc_pre_bf16_m{8,16,32}`), on synthetic BF16 weights (no checkpoint needed).
//! Checks:
//!
//! - the packer's output equals the host reference (`dgx_kernels::dense::bf16w::pack`) bit for bit;
//! - layout and math: on weights whose values are E4M3 values times a power of two with a block maximum of
//!   448 x that power (so the FP8 pack is exact, block scale the power), every `_bf16` kernel's output is
//!   bit-identical to its FP8 kernel's: the hyper-connection epilogue of `gemv_proj_out`, lm_head's logits, top-64
//!   and log-sum-exp, and hc_pre's block_in and injection included (the FP8 kernels are checked against the
//!   checkpoint reference in tests/dense.rs);
//! - `gemv_in_bf16_m64g8` is bit-identical to `gemv_in_bf16_m32` on each 32-row half, and every `gemv_in_bf16`
//!   output row is the same bits for every M (the summation order is fixed by the layout);
//! - precision, against the float64 product of the BF16 values: `gemv_in_bf16` and `gemv_proj_out_bf16` (zero
//!   residual, zero injection, so the epilogue stores bf16(y)) within half a BF16 ulp plus 1e-4 rms (the base gate),
//!   and the 1-ulp gate: every output is the BF16 rounding of the float64 product or one BF16 step from it,
//!   and every such step is explained by the FP32 accumulation bound 2 (K + 64) 2^-24 sum|w x| (the float64 product
//!   lies within the bound of the midpoint between the two); `gemv_lm_head_bf16`'s FP32 logits within that bound.
//!
//! Shapes are the build's (`dense::IN_K`, `dense::PROJ_OUT_K`, `dense::PROJ_OUT_N`, `dgx_shapes::HC`), so the
//! tests run on both models. Row scales (Qwen4's `DGX_RS_PARAM`) are 0: none. Needs a GPU; GPU memory stays under
//! 1 GB.

use std::ffi::CStr;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::{dense, dense::bf16w, dense::x2, names};

/// Every variant twice: m8 (1, 5, 8), m16 (9, 16), m32 (17, 32).
const MS: [usize; 7] = [1, 5, 8, 9, 16, 17, 32];
const MS64: [usize; 4] = [33, 40, 57, 64];
const IN_K: usize = dense::IN_K;
const PO_K: usize = dense::PROJ_OUT_K;
const PO_N: usize = dense::PROJ_OUT_N;
const HC: usize = dgx_shapes::HC;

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

fn cfg(threads: u32) -> LaunchConfig {
    LaunchConfig { grid: (dense::GRID, 1, 1), block: (threads, 1, 1), shared_mem_bytes: 0, pdl: true }
}

/// The launch of the `gemv_proj_out_*` kernel `name`.
fn cfg_po(name: &CStr) -> LaunchConfig {
    LaunchConfig { grid: (dense::proj_out_grid(name), 1, 1), ..cfg(dense::PROJ_OUT_THREADS) }
}

// --- data ------------------------------------------------------------------------

fn bf(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

fn bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

/// xorshift64*, standard normal by Box-Muller.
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
    /// A `[rows][k]` BF16 weight whose values are finite E4M3 values with magnitude <= 16, times 2^`exp`, except
    /// W[r][c] = 448 x 2^`exp` at every r % 128 == 0, c % 128 == 0: each 128 x 128 block's maximum is 448 x 2^exp,
    /// so gemv_pack_fp8_pow2 packs it exactly with block scale 2^exp (codes the E4M3 values).
    fn e4m3_weight(&mut self, rows: usize, k: usize, exp: i32) -> Vec<u16> {
        let p = 2f32.powi(exp);
        (0..rows * k)
            .map(|i| {
                let (r, c) = (i / k, i % k);
                if r % 128 == 0 && c % 128 == 0 {
                    return bf16_bits(448.0 * p);
                }
                loop {
                    let code = (self.next() >> 56) as u8;
                    let v = x2::e4m3_value(code);
                    if v.is_finite() && v.abs() <= 16.0 {
                        return bf16_bits(v * p);
                    }
                }
            })
            .collect()
    }
}

fn rms(v: &[f32]) -> f32 {
    (v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt() as f32
}

// --- packing ---------------------------------------------------------------------

/// A weight on the device: bytes (FP8 codes or the BF16 strip layout), FP8 scales (unused by the BF16 kernels),
/// strips.
struct Dev {
    w: DeviceBuffer<u8>,
    s: DeviceBuffer<f32>,
    strips: usize,
}

fn pack_launch() -> impl Fn(usize, usize) -> LaunchConfig {
    |rows, k| LaunchConfig { grid: dense::pack_grid(rows, k), block: (dense::PACK_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false }
}

/// gemv_pack_bf16 of a row-major BF16 [rows][k] matrix.
fn pack_bf16(e: &Env, w: &[u16], rows: usize, k: usize) -> Dev {
    let strips = dense::strips(rows);
    let wd = zeros::<u8>(&e.ctx, bf16w::packed_bytes(strips, k));
    let src = upload(&e.ctx, w);
    let f = e.module.function(names::GEMV_PACK_BF16).unwrap();
    let (sp, n, kk, lds, dp, s0) = (src.device_ptr(), rows as i32, k as i32, k as i64, wd.device_ptr(), 0i32);
    unsafe { e.stream.launch(&f, &pack_launch()(rows, k), &mut args![sp, n, kk, lds, dp, s0]).unwrap() };
    e.stream.synchronize().unwrap();
    Dev { w: wd, s: zeros::<f32>(&e.ctx, 1), strips }
}

/// gemv_pack_fp8_pow2 of a row-major BF16 [rows][k] matrix made by `Rng::e4m3_weight(.., exp)`: every block
/// scale must be 2^exp.
fn pack_fp8(e: &Env, w: &[u16], rows: usize, k: usize, exp: i32) -> Dev {
    let strips = dense::strips(rows);
    let (wd, sd) = (zeros::<u8>(&e.ctx, dense::packed_bytes(strips, k)), zeros::<f32>(&e.ctx, dense::scale_count(strips, k)));
    let src = upload(&e.ctx, w);
    let f = e.module.function(names::GEMV_PACK_FP8_POW2).unwrap();
    let (sp, n, kk, lds, dp, scp, s0) = (src.device_ptr(), rows as i32, k as i32, k as i64, wd.device_ptr(), sd.device_ptr(), 0i32);
    unsafe { e.stream.launch(&f, &pack_launch()(rows, k), &mut args![sp, n, kk, lds, dp, scp, s0]).unwrap() };
    e.stream.synchronize().unwrap();
    let want = 2f32.powi(exp);
    assert!(sd.to_vec().unwrap().iter().all(|&s| s == want), "the E4M3 weight did not pack with block scale 2^{exp}");
    Dev { w: wd, s: sd, strips }
}

fn pack_case(rows: usize, k: usize, seed: u64) {
    let e = env();
    let w = Rng(seed).bf16s(rows * k, 0.02);
    let got: Vec<u8> = pack_bf16(&e, &w, rows, k).w.to_vec().unwrap();
    let want = bf16w::pack(&w, rows, k);
    let want_bytes: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(got.len(), want_bytes.len(), "K {k}: packed size");
    let first = got.iter().zip(&want_bytes).position(|(a, b)| a != b);
    assert!(first.is_none(), "K {k}: gemv_pack_bf16 differs from bf16w::pack at byte {}", first.unwrap_or(0));
    println!("pack_bf16 rows {rows} K {k}: {} bytes equal to the host reference", got.len());
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pack_bf16_matches_host_in_k() {
    pack_case(300, IN_K, 1);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pack_bf16_matches_host_k320() {
    // K % 128 == 64: the last pack block covers one chunk.
    pack_case(300, 320, 2);
}

// --- runs ----------------------------------------------------------------------------

/// A gemv_in-family launch (`f` takes M <= its variant's rows; m64g8 up to 64) on x [64][IN_K]; out [m][8 strips].
fn gemv_in_run(e: &Env, f: &CStr, w: &Dev, x: &DeviceBuffer<u16>, m: usize) -> Vec<u16> {
    let n = w.strips * 8;
    let out = zeros::<u16>(&e.ctx, m * n);
    let f = e.module.function(f).unwrap();
    let (wp, sp, st, xp, ldx, mm, op, ldo) =
        (w.w.device_ptr(), w.s.device_ptr(), w.strips as i32, x.device_ptr(), IN_K as i32, m as i32, out.device_ptr(), n as i32);
    // Qwen4 builds take a row-scale pointer last (kernels/shapes.cuh DGX_RS_PARAM); 0 = none.
    unsafe { dgx_gpu::launch_plus!(e.stream, &f, &cfg(dense::IN_THREADS), dgx_shapes::IS_QWEN4, 0u64; wp, sp, st, xp, ldx, mm, op, ldo).unwrap() };
    e.stream.synchronize().unwrap();
    out.to_vec().unwrap()
}

/// Scratch and inputs of a gemv_proj_out-family test.
struct Po {
    x: DeviceBuffer<u16>,
    inj: DeviceBuffer<u16>,
    partial: DeviceBuffer<f32>,
    counters: DeviceBuffer<u32>,
}

/// A gemv_proj_out-family launch on the residual `res` ([m][HC * PO_N], updated in place); returns it.
fn proj_out_run(e: &Env, po: &Po, name: &CStr, w: &Dev, res: &[u16], m: usize) -> Vec<u16> {
    let rd = upload(&e.ctx, &res[..m * HC * PO_N]);
    let f = e.module.function(name).unwrap();
    let (wp, sp, xp, ldx, mm, rp, ldr, ip, ldi, pp, cp) = (
        w.w.device_ptr(), w.s.device_ptr(), po.x.device_ptr(), PO_K as i32, m as i32, rd.device_ptr(), (HC * PO_N) as i32,
        po.inj.device_ptr(), HC as i32, po.partial.device_ptr(), po.counters.device_ptr(),
    );
    unsafe {
        dgx_gpu::launch_plus!(e.stream, &f, &cfg_po(name), dgx_shapes::IS_QWEN4, 0u64; wp, sp, xp, ldx, mm, rp, ldr, ip, ldi, pp, cp).unwrap()
    };
    e.stream.synchronize().unwrap();
    assert!(po.counters.to_vec().unwrap().iter().all(|&c| c == 0), "counters not reset");
    rd.to_vec().unwrap()
}

fn po_inputs(e: &Env, rng: &mut Rng, inj_scale: f32) -> Po {
    Po {
        x: upload(&e.ctx, &rng.bf16s(32 * PO_K, 1.0)),
        inj: upload(&e.ctx, &if inj_scale == 0.0 { vec![0u16; 32 * HC] } else { rng.bf16s(32 * HC, inj_scale) }),
        partial: zeros::<f32>(&e.ctx, dense::PROJ_OUT_PARTIAL_FLOATS),
        counters: zeros::<u32>(&e.ctx, dense::PROJ_OUT_COUNTERS),
    }
}

// --- layout and math: bit-identical to the FP8 kernels on FP8-exact weights ---------

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn gemv_in_bf16_equals_fp8_on_exact_weights() {
    let e = env();
    let mut rng = Rng(3);
    let rows = 2048;
    let w = rng.e4m3_weight(rows, IN_K, 0);
    let (w8, wb) = (pack_fp8(&e, &w, rows, IN_K, 0), pack_bf16(&e, &w, rows, IN_K));
    let x = upload(&e.ctx, &rng.bf16s(64 * IN_K, 1.0));
    for m in MS {
        let v = dense::variant(m);
        let want = gemv_in_run(&e, names::GEMV_IN[v], &w8, &x, m);
        let got = gemv_in_run(&e, names::GEMV_IN_BF16[v], &wb, &x, m);
        assert!(got == want, "gemv_in_bf16 M={m}: differs from gemv_in on an FP8-exact weight");
    }
    for m in MS64 {
        let want = gemv_in_run(&e, names::GEMV_IN_M64G8, &w8, &x, m);
        let got = gemv_in_run(&e, names::GEMV_IN_BF16_M64G8, &wb, &x, m);
        assert!(got == want, "gemv_in_bf16_m64g8 M={m}: differs from gemv_in_m64g8 on an FP8-exact weight");
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn proj_out_bf16_equals_fp8_on_exact_weights() {
    let e = env();
    let mut rng = Rng(4);
    let w = rng.e4m3_weight(PO_N, PO_K, 0);
    let (w8, wb) = (pack_fp8(&e, &w, PO_N, PO_K, 0), pack_bf16(&e, &w, PO_N, PO_K));
    let po = po_inputs(&e, &mut rng, 2.0);
    let res = rng.bf16s(32 * HC * PO_N, 1.0);
    for m in MS {
        let v = dense::variant(m);
        let want = proj_out_run(&e, &po, names::GEMV_PROJ_OUT[v], &w8, &res, m);
        let got = proj_out_run(&e, &po, names::GEMV_PROJ_OUT_BF16[v], &wb, &res, m);
        assert!(got == want, "gemv_proj_out_bf16 M={m}: differs from gemv_proj_out on an FP8-exact weight");
    }
}

// --- fixed summation order: M-invariant rows, m64g8 halves ------------------------------

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn gemv_in_bf16_rows_do_not_depend_on_m() {
    let e = env();
    let mut rng = Rng(5);
    let rows = 1024;
    let wb = pack_bf16(&e, &rng.bf16s(rows * IN_K, 0.02), rows, IN_K);
    let x = upload(&e.ctx, &rng.bf16s(64 * IN_K, 1.0));
    let full = gemv_in_run(&e, names::GEMV_IN_BF16[2], &wb, &x, 32);
    for m in MS {
        let got = gemv_in_run(&e, names::GEMV_IN_BF16[dense::variant(m)], &wb, &x, m);
        assert!(got[..] == full[..m * rows], "gemv_in_bf16 M={m}: rows differ from the M=32 run's");
    }
    // m64g8: rows 0-31 as gemv_in_bf16_m32 on rows 0-31, rows 32.. as gemv_in_bf16_m32 on rows 32...
    let x_hi = upload(&e.ctx, &x.to_vec().unwrap()[32 * IN_K..]);
    for m in MS64 {
        let got = gemv_in_run(&e, names::GEMV_IN_BF16_M64G8, &wb, &x, m);
        let hi = gemv_in_run(&e, names::GEMV_IN_BF16[2], &wb, &x_hi, m - 32);
        assert!(got[..32 * rows] == full[..], "gemv_in_bf16_m64g8 M={m}: rows 0-31 differ from gemv_in_bf16_m32");
        assert!(got[32 * rows..] == hi[..], "gemv_in_bf16_m64g8 M={m}: rows 32.. differ from gemv_in_bf16_m32");
    }
}

// --- precision against the float64 product -----------------------------------------------

/// Asserts |got - y| <= |y| / 256 + 1e-4 rms(y) for each output (half a BF16 ulp plus FP32 accumulation order);
/// returns the worst error / tolerance.
fn check_close(what: &str, got: &[u16], want: &[f32]) -> f32 {
    let atol = 1e-4 * rms(want);
    let mut worst = 0f32;
    for (i, (&g, &y)) in got.iter().zip(want).enumerate() {
        let (g, tol) = (bf(g), y.abs() / 256.0 + atol);
        assert!((g - y).abs() <= tol, "{what} output {i}: {g}, float64 product {y}, tol {tol}");
        worst = worst.max((g - y).abs() / tol);
    }
    worst
}

/// The float64 product y[r][n] = sum_c W[n][c] x[r][c] of BF16 W [rows][k] and x [m][k], and s[r][n] = sum_c
/// |W[n][c] x[r][c]| (the scale of the FP32 accumulation error), both [m][rows].
fn product_f64(w: &[u16], x: &[u16], rows: usize, k: usize, m: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut y, mut s) = (vec![0f64; m * rows], vec![0f64; m * rows]);
    for r in 0..m {
        for n in 0..rows {
            let (wr, xr) = (&w[n * k..][..k], &x[r * k..][..k]);
            let (mut a, mut b) = (0f64, 0f64);
            for c in 0..k {
                let p = bf(wr[c]) as f64 * bf(xr[c]) as f64;
                a += p;
                b += p.abs();
            }
            (y[r * rows + n], s[r * rows + n]) = (a, b);
        }
    }
    (y, s)
}

/// The BF16 bits of `y` rounded to nearest, ties to even, directly from float64 (no double rounding).
fn bf16_rn_f64(y: f64) -> u16 {
    let sign = if y.is_sign_negative() { 0x8000u16 } else { 0 };
    let a = y.abs();
    let t = ((a as f32).to_bits() >> 16) as u16;
    let (mut best, mut bd) = (t, f64::INFINITY);
    for c in [t.saturating_sub(1), t, t + 1] {
        let d = (bf(c) as f64 - a).abs();
        if d < bd || (d == bd && c % 2 == 0) {
            (best, bd) = (c, d);
        }
    }
    best | sign
}

/// The FP32 accumulation error bound for a K-term sum with scale s: 2 (K + 64) 2^-24 s (each of the at most
/// K + 64 additions, chunk partials and epilogue included, errs by at most 2^-23 of the running magnitude, which
/// is at most s; 2^-23 rather than 2^-24 allows for the tensor core's truncating accumulation).
fn acc_bound(k: usize, s: f64) -> f64 {
    2.0 * (k as f64 + 64.0) * 2f64.powi(-24) * s
}

/// The 1-ulp gate: every output is bf16_rn(y) or one BF16 step from it, and a step is allowed only when y lies
/// within the accumulation bound of the midpoint between the two. Prints the gate line; returns the step count.
fn ulp_gate(what: &str, got: &[u16], y: &[f64], s: &[f64], k: usize) -> usize {
    let mut steps = 0;
    for i in 0..got.len() {
        let (g, r) = (got[i], bf16_rn_f64(y[i]));
        let (gm, rm) = (g & 0x7fff, r & 0x7fff);
        if g == r || (gm == 0 && rm == 0) {
            continue;
        }
        let adjacent = if gm == 0 || rm == 0 { gm.max(rm) == 1 } else { (g & 0x8000) == (r & 0x8000) && gm.abs_diff(rm) == 1 };
        let mid = (bf(g) as f64 + bf(r) as f64) / 2.0;
        let (off, bound) = ((y[i] - mid).abs(), acc_bound(k, s[i]));
        assert!(
            adjacent && off <= bound,
            "{what} output {i}: {} (0x{g:04x}), BF16 rounding of the float64 product {} (0x{r:04x}, y {}); \
             adjacent {adjacent}, |y - midpoint| {off:.3e}, accumulation bound {bound:.3e}",
            bf(g), bf(r), y[i]
        );
        steps += 1;
    }
    println!(
        "{what}: 1-ulp gate: {} outputs, {steps} one BF16 step from the rounded float64 product, each within the FP32 accumulation bound",
        got.len()
    );
    steps
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn gemv_in_bf16_matches_the_f64_product() {
    let e = env();
    let mut rng = Rng(8);
    let (rows, m) = (1024, 8);
    let w = rng.bf16s(rows * IN_K, 0.02);
    let xh = rng.bf16s(64 * IN_K, 1.0);
    let x = upload(&e.ctx, &xh);
    let got = gemv_in_run(&e, names::GEMV_IN_BF16[dense::variant(m)], &pack_bf16(&e, &w, rows, IN_K), &x, m);
    let (y, s) = product_f64(&w, &xh, rows, IN_K, m);
    let want: Vec<f32> = y.iter().map(|&v| v as f32).collect();
    let worst = check_close("gemv_in_bf16", &got, &want);
    ulp_gate("gemv_in_bf16", &got, &y, &s, IN_K);
    println!("gemv_in_bf16: worst error / tolerance {worst:.3}");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn proj_out_bf16_matches_the_f64_product() {
    let e = env();
    let mut rng = Rng(9);
    let m = 8;
    let w = rng.bf16s(PO_N * PO_K, 0.02);
    let wb = pack_bf16(&e, &w, PO_N, PO_K);
    // A zero residual and zero injection: each stream's gate is 2 sigmoid(0) = 1, so every stream gets bf16(y).
    let po = po_inputs(&e, &mut rng, 0.0);
    let xh = po.x.to_vec().unwrap();
    let got = proj_out_run(&e, &po, names::GEMV_PROJ_OUT_BF16[dense::variant(m)], &wb, &vec![0u16; 32 * HC * PO_N], m);
    let (y64, s64) = product_f64(&w, &xh, PO_N, PO_K, m);
    let y: Vec<f32> = y64.iter().map(|&v| v as f32).collect();
    let mut worst = 0f32;
    for s in 0..HC {
        let stream: Vec<u16> = (0..m).flat_map(|r| got[r * HC * PO_N + s * PO_N..][..PO_N].to_vec()).collect();
        worst = worst.max(check_close(&format!("gemv_proj_out_bf16 stream {s}"), &stream, &y));
        ulp_gate(&format!("gemv_proj_out_bf16 stream {s}"), &stream, &y64, &s64, PO_K);
    }
    println!("gemv_proj_out_bf16: worst error / tolerance {worst:.3} over {HC} streams");
}

// --- family 2: lm_head ---------------------------------------------------------------------

/// A small vocabulary: 48 blocks of 32 strips (256 logits each, above the 64 candidates per block).
const VOCAB: usize = 48 * 256;
const LM_K: usize = dense::LM_HEAD_K;

/// One lm_head-family launch: (logits [m][VOCAB], top-64 values [m][64], ids [m][64], lse [m]).
fn lm_run(e: &Env, f: &CStr, w: &Dev, x: &DeviceBuffer<u16>, m: usize) -> (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>) {
    let k = dense::LM_TOPK;
    let (ck, ci) = (zeros::<u32>(&e.ctx, dense::LM_CAND), zeros::<u32>(&e.ctx, dense::LM_CAND));
    let (st, counter) = (zeros::<f32>(&e.ctx, 2 * dense::LM_STATS), zeros::<u32>(&e.ctx, 1));
    let logits = zeros::<f32>(&e.ctx, m * VOCAB);
    let (tv, ti, lse) = (zeros::<f32>(&e.ctx, m * k), zeros::<u32>(&e.ctx, m * k), zeros::<f32>(&e.ctx, m));
    let f = e.module.function(f).unwrap();
    let (wp, sp, v, xp, ldx, mm, lp, ldl, ckp, cip, stp, cp, tvp, tip, lsp, rv) = (
        w.w.device_ptr(), w.s.device_ptr(), VOCAB as i32, x.device_ptr(), LM_K as i32, m as i32, logits.device_ptr(),
        VOCAB as i32, ck.device_ptr(), ci.device_ptr(), st.device_ptr(), counter.device_ptr(), tv.device_ptr(),
        ti.device_ptr(), lse.device_ptr(), VOCAB as i32,
    );
    let c = LaunchConfig { grid: (dense::GRID, 1, 1), block: (dense::LM_HEAD_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
    unsafe { e.stream.launch(&f, &c, &mut args![wp, sp, v, xp, ldx, mm, lp, ldl, ckp, cip, stp, cp, tvp, tip, lsp, rv]).unwrap() };
    e.stream.synchronize().unwrap();
    assert_eq!(counter.to_vec().unwrap(), vec![0], "counter not reset");
    (logits.to_vec().unwrap(), tv.to_vec().unwrap(), ti.to_vec().unwrap(), lse.to_vec().unwrap())
}

fn same_f32(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn lm_head_bf16_equals_fp8_on_exact_weights() {
    let e = env();
    let mut rng = Rng(10);
    let w = rng.e4m3_weight(VOCAB, LM_K, -6);
    let (w8, wb) = (pack_fp8(&e, &w, VOCAB, LM_K, -6), pack_bf16(&e, &w, VOCAB, LM_K));
    let x = upload(&e.ctx, &rng.bf16s(32 * LM_K, 1.0));
    for m in MS {
        let v = dense::variant(m);
        let want = lm_run(&e, names::GEMV_LM_HEAD[v], &w8, &x, m);
        let got = lm_run(&e, names::GEMV_LM_HEAD_BF16[v], &wb, &x, m);
        assert!(same_f32(&got.0, &want.0), "gemv_lm_head_bf16 M={m}: logits differ from gemv_lm_head");
        assert!(same_f32(&got.1, &want.1) && got.2 == want.2, "gemv_lm_head_bf16 M={m}: top-64 differs from gemv_lm_head");
        assert!(same_f32(&got.3, &want.3), "gemv_lm_head_bf16 M={m}: lse differs from gemv_lm_head");
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn lm_head_bf16_matches_the_f64_product() {
    let e = env();
    let mut rng = Rng(11);
    let m = 8;
    let w = rng.bf16s(VOCAB * LM_K, 0.02);
    let xh = rng.bf16s(32 * LM_K, 1.0);
    let x = upload(&e.ctx, &xh);
    let (logits, tv, ti, _) = lm_run(&e, names::GEMV_LM_HEAD_BF16[dense::variant(m)], &pack_bf16(&e, &w, VOCAB, LM_K), &x, m);
    let (y, s) = product_f64(&w, &xh, VOCAB, LM_K, m);
    let mut worst = 0f64;
    for i in 0..m * VOCAB {
        let (err, bound) = ((logits[i] as f64 - y[i]).abs(), acc_bound(LM_K, s[i]));
        assert!(err <= bound, "gemv_lm_head_bf16 logit {i}: {}, float64 product {}, accumulation bound {bound:.3e}", logits[i], y[i]);
        worst = worst.max(err / bound);
    }
    // The top-64 are the 64 largest logits of the kernel's own output, in descending order (ties: lower id).
    for r in 0..m {
        let row = &logits[r * VOCAB..][..VOCAB];
        let mut ids: Vec<u32> = (0..VOCAB as u32).collect();
        ids.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
        assert_eq!(&ti[r * 64..][..64], &ids[..64], "gemv_lm_head_bf16 row {r}: top-64 ids");
        assert!(ti[r * 64..][..64].iter().zip(&tv[r * 64..][..64]).all(|(&i, &v)| row[i as usize] == v), "row {r}: top-64 values");
    }
    println!("gemv_lm_head_bf16: logits within the FP32 accumulation bound, worst error / bound {worst:.3}; top-64 exact");
}

// --- family 2: hc_pre ----------------------------------------------------------------------

const HC_D: usize = dense::HC_STREAMS * dense::HC_HIDDEN;

/// One hc_pre-family launch with `down_strips` (HC_DOWN_STRIPS: with the injection strip; HC_DOWN_STRIPS_FINAL:
/// the final mixer): (block_in [m][HIDDEN], inj [m][HC]).
#[allow(clippy::too_many_arguments)]
fn hc_run(e: &Env, f: &CStr, smem: u32, down: &Dev, up: &Dev, down_strips: usize, x: &DeviceBuffer<u16>, nw: &DeviceBuffer<u16>, m: usize) -> (Vec<u16>, Vec<u16>) {
    let (pbuf, rr) = (zeros::<f32>(&e.ctx, dense::HC_P_FLOATS), zeros::<f32>(&e.ctx, dense::HC_RRMS_FLOATS));
    let (act, bar) = (zeros::<u16>(&e.ctx, dense::HC_ACT_ELEMS), zeros::<u32>(&e.ctx, 1));
    let (bi, inj) = (zeros::<u16>(&e.ctx, m * dense::HC_HIDDEN), zeros::<u16>(&e.ctx, m * dense::HC_STREAMS));
    let f = e.module.function(f).unwrap();
    f.set_max_dynamic_shared_mem(smem).unwrap();
    let (xp, ldx, mm, np, wdp, sdp, strips, wup, sup, bp, ldb, ip, eps, pp, rp, ap, barp) = (
        x.device_ptr(), HC_D as i32, m as i32, nw.device_ptr(), down.w.device_ptr(), down.s.device_ptr(), down_strips as i32,
        up.w.device_ptr(), up.s.device_ptr(), bi.device_ptr(), dense::HC_HIDDEN as i32, inj.device_ptr(), 1e-6f32,
        pbuf.device_ptr(), rr.device_ptr(), act.device_ptr(), bar.device_ptr(),
    );
    let c = LaunchConfig { grid: (dense::GRID, 1, 1), block: (dense::HC_PRE_THREADS, 1, 1), shared_mem_bytes: smem, pdl: false };
    unsafe {
        e.stream.launch(&f, &c, &mut args![xp, ldx, mm, np, wdp, sdp, strips, wup, sup, bp, ldb, ip, eps, pp, rp, ap, barp]).unwrap()
    };
    e.stream.synchronize().unwrap();
    assert_eq!(bar.to_vec().unwrap(), vec![0], "barrier counter not reset");
    (bi.to_vec().unwrap(), inj.to_vec().unwrap())
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn hc_pre_bf16_equals_fp8_on_exact_weights() {
    let e = env();
    let mut rng = Rng(12);
    // Down: RANK rows plus HC injection rows (the layer mixers' layout, padded to the strip by the packers);
    // magnitudes 2^-9 x E4M3 (<= 0.875) keep lora, act and the gates in their working range. Up: D x RANK, 2^-6.
    let (rank, dr) = (dense::HC_RANK, dense::HC_RANK + dense::HC_STREAMS);
    let wd = rng.e4m3_weight(dr, HC_D, -9);
    let wu = rng.e4m3_weight(HC_D, rank, -6);
    let (d8, db) = (pack_fp8(&e, &wd, dr, HC_D, -9), pack_bf16(&e, &wd, dr, HC_D));
    let (u8_, ub) = (pack_fp8(&e, &wu, HC_D, rank, -6), pack_bf16(&e, &wu, HC_D, rank));
    assert_eq!((d8.strips, db.strips, ub.strips), (dense::HC_DOWN_STRIPS, dense::HC_DOWN_STRIPS, HC_D / 8));
    let x = upload(&e.ctx, &rng.bf16s(32 * HC_D, 1.0));
    let nw = upload(&e.ctx, &rng.bf16s(HC_D, 0.1));
    let mut nonzero = 0usize;
    for (strips, what) in [(dense::HC_DOWN_STRIPS, "with injection"), (dense::HC_DOWN_STRIPS_FINAL, "final mixer")] {
        for m in MS {
            let v = dense::variant(m);
            let want = hc_run(&e, names::HC_PRE[v], dense::HC_PRE_SMEM_BYTES, &d8, &u8_, strips, &x, &nw, m);
            let got = hc_run(&e, names::HC_PRE_BF16[v], dense::HC_PRE_SMEM_BYTES, &db, &ub, strips, &x, &nw, m);
            assert!(got.0 == want.0, "hc_pre_bf16 M={m} ({what}): block_in differs from hc_pre");
            if strips == dense::HC_DOWN_STRIPS {
                assert!(got.1 == want.1, "hc_pre_bf16 M={m} ({what}): inj differs from hc_pre");
            }
            nonzero += want.0.iter().filter(|&&b| b & 0x7fff != 0).count();
        }
    }
    // The comparison means something only if the outputs are not all zero.
    assert!(nonzero > 0, "hc_pre: every block_in output is zero");
    println!("hc_pre_bf16: block_in and inj bit-identical to hc_pre over {} M values x 2 mixers; {nonzero} nonzero outputs", MS.len());
}
