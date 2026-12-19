//! FP8x2 weights, the BF16-dense option: `gemv_pack_fp8x2` and the
//! `_x2` GEMVs, on synthetic BF16 weights (no checkpoint needed). Checks:
//!
//! - the packer's hi term is byte-identical to `gemv_pack_fp8_pow2`, its codes
//!   and scales equal the host reference (`dgx_kernels::dense::x2`), and the two
//!   terms rebuild every BF16 weight as that reference states;
//! - every `_x2` kernel reads the lo term where the layout puts it: with the
//!   FP8 weight as the lo term and a zero hi term (and the other way round) its
//!   output is bit-identical to the FP8 kernel's;
//! - `gemv_in_x2` on a packed BF16 weight matches the float64 product to BF16
//!   output rounding, at least 8 times closer than the one-term FP8 weight.
//!
//! Needs a GPU; GPU memory stays under 1 GB.
//!
//! Qwen3.8 builds only: the BF16-dense x2 option and these tests' shapes (`dense::HC_DOWN_STRIPS`, the 324 x 10240
//! down projection) are Qwen3.8's. On a `DGX_MODEL=qwen4` build every test prints [`NA_QWEN4`] and returns before
//! touching CUDA, and `dense_x2_model_scope` (no GPU, not ignored) says which case applies.

use std::ffi::CStr;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::{FATBIN, dense, dense::x2, names};

const MS: [usize; 5] = [1, 5, 8, 17, 32];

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
    let module = Module::load(&ctx, FATBIN).expect("load fatbin");
    let stream = Stream::new(&ctx).unwrap();
    Env { ctx, module, stream, _serial: serial }
}

/// The line every test prints, then returns, on a Qwen4 build (run-fixes.sh reads it as N/A).
const NA_QWEN4: &str = "dense_x2: N/A on DGX_MODEL=qwen4 (the BF16-dense x2 option is Qwen3.8-only)";

/// True (after printing [`NA_QWEN4`]) on a Qwen4 build: the calling test must return.
fn na_on_qwen4() -> bool {
    if dgx_shapes::IS_QWEN4 {
        println!("{NA_QWEN4}");
    }
    dgx_shapes::IS_QWEN4
}

#[test]
fn dense_x2_model_scope() {
    if !na_on_qwen4() {
        println!("dense_x2: runs on DGX_MODEL=qwen38 (7 GPU tests, ignored unless --ignored)");
    }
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

fn cfg(threads: u32, smem: u32) -> LaunchConfig {
    LaunchConfig { grid: (dense::GRID, 1, 1), block: (threads, 1, 1), shared_mem_bytes: smem, pdl: true }
}

/// The `gemv_proj_out_*` launch: PROJ_OUT_GRID blocks (48 at Qwen3.8, as GRID; 32 at Qwen4).
fn cfg_po(threads: u32, smem: u32) -> LaunchConfig {
    LaunchConfig { grid: (dense::PROJ_OUT_GRID, 1, 1), ..cfg(threads, smem) }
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
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f32 {
        ((-2.0 * self.u().ln()).sqrt() * (2.0 * std::f64::consts::PI * self.u()).cos()) as f32
    }
    /// BF16 values, normal times `scale`, every 997th one 30 times larger (outliers, as in real weights).
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|i| bf16_bits(self.normal() * scale * if i % 997 == 0 { 30.0 } else { 1.0 })).collect()
    }
}

fn rms(v: &[f32]) -> f32 {
    (v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt() as f32
}

// --- packing ---------------------------------------------------------------------

/// A packed weight on the host: codes, scales, strips (one term, or both for x2).
struct Packed {
    codes: Vec<u8>,
    scales: Vec<f32>,
    strips: usize,
}

impl Packed {
    fn upload(&self, e: &Env) -> (DeviceBuffer<u8>, DeviceBuffer<f32>) {
        (upload(&e.ctx, &self.codes), upload(&e.ctx, &self.scales))
    }

    /// An x2 weight with this FP8 weight as one term and an all-zero term
    /// (codes 0, scales 1) as the other: `lo` puts the FP8 weight second.
    fn with_zero_term(&self, lo: bool) -> Packed {
        let (zc, zs) = (vec![0u8; self.codes.len()], vec![1f32; self.scales.len()]);
        let (codes, scales) = if lo {
            ([zc, self.codes.clone()].concat(), [zs, self.scales.clone()].concat())
        } else {
            ([self.codes.clone(), zc].concat(), [self.scales.clone(), zs].concat())
        };
        Packed { codes, scales, strips: self.strips }
    }
}

/// Packs a row-major BF16 [rows][k] matrix with `f` (gemv_pack_fp8 or gemv_pack_fp8_pow2).
fn pack1(e: &Env, f: &CStr, w: &[u16], rows: usize, k: usize) -> Packed {
    let strips = dense::strips(rows);
    let (wd, sd) = (zeros::<u8>(&e.ctx, dense::packed_bytes(strips, k)), zeros::<f32>(&e.ctx, dense::scale_count(strips, k)));
    let src = upload(&e.ctx, w);
    let f = e.module.function(f).unwrap();
    let (sp, n, kk, lds, dp, scp, s0) = (src.device_ptr(), rows as i32, k as i32, k as i64, wd.device_ptr(), sd.device_ptr(), 0i32);
    let c = LaunchConfig { grid: dense::pack_grid(rows, k), block: (dense::PACK_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
    unsafe { e.stream.launch(&f, &c, &mut args![sp, n, kk, lds, dp, scp, s0]).unwrap() };
    e.stream.synchronize().unwrap();
    Packed { codes: wd.to_vec().unwrap(), scales: sd.to_vec().unwrap(), strips }
}

/// Packs a row-major BF16 [rows][k] matrix with gemv_pack_fp8x2 (both terms, hi first).
fn pack2(e: &Env, w: &[u16], rows: usize, k: usize) -> Packed {
    let strips = dense::strips(rows);
    let (wd, sd) = (zeros::<u8>(&e.ctx, x2::packed_bytes(strips, k)), zeros::<f32>(&e.ctx, x2::scale_count(strips, k)));
    let src = upload(&e.ctx, w);
    let f = e.module.function(names::GEMV_PACK_FP8X2).unwrap();
    let (dp, scp) = (wd.device_ptr(), sd.device_ptr());
    let (dlo, slo) = (dp + dense::packed_bytes(strips, k) as u64, scp + (dense::scale_count(strips, k) * 4) as u64);
    let (sp, n, kk, lds, s0) = (src.device_ptr(), rows as i32, k as i32, k as i64, 0i32);
    let c = LaunchConfig { grid: dense::pack_grid(rows, k), block: (dense::PACK_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
    unsafe { e.stream.launch(&f, &c, &mut args![sp, n, kk, lds, dp, scp, dlo, slo, s0]).unwrap() };
    e.stream.synchronize().unwrap();
    Packed { codes: wd.to_vec().unwrap(), scales: sd.to_vec().unwrap(), strips }
}

/// The code of W[r][k] in a strip-layout weight with `kch` chunks per strip (kernels/stream.cuh).
fn code_at(codes: &[u8], kch: usize, r: usize, k: usize) -> u8 {
    let (s, g) = (r / 8, r % 8);
    let (c, kk) = (k / 64, k % 64);
    let (t, p) = (kk / 16, kk % 16);
    let (q, j) = ((p % 8) / 2, (p / 8) * 2 + p % 2);
    codes[((s * kch + c) * 32 + 4 * g + q) * 16 + 4 * t + j]
}

fn scale_at(scales: &[f32], ksb: usize, r: usize, k: usize) -> f32 {
    scales[(r / 8) * ksb + k / 128]
}

fn pack_case(rows: usize, k: usize, seed: u64) {
    let e = env();
    let w = Rng(seed).bf16s(rows * k, 0.02);
    let one = pack1(&e, names::GEMV_PACK_FP8_POW2, &w, rows, k);
    let two = pack2(&e, &w, rows, k);
    let (nb, ns) = (dense::packed_bytes(one.strips, k), dense::scale_count(one.strips, k));
    assert!(two.codes[..nb] == one.codes[..], "K {k}: the hi term differs from gemv_pack_fp8_pow2");
    assert!(two.scales[..ns] == one.scales[..], "K {k}: the hi scales differ from gemv_pack_fp8_pow2");
    let (hi, lo, s_hi, s_lo) = (&two.codes[..nb], &two.codes[nb..], &two.scales[..ns], &two.scales[ns..]);
    let (kch, ksb) = (k / 64, k.div_ceil(128));
    let mut inexact = 0;
    for r in 0..rows {
        for c in 0..k {
            let v = bf(w[r * k + c]);
            let (sh, sl) = (scale_at(s_hi, ksb, r, c), scale_at(s_lo, ksb, r, c));
            let got = sh * x2::e4m3_value(code_at(hi, kch, r, c)) + sl * x2::e4m3_value(code_at(lo, kch, r, c));
            if v.abs() >= sh * 2f32.powi(-6) {
                assert_eq!(got, v, "K {k} W[{r}][{c}]: two terms do not rebuild the BF16 value");
            } else {
                assert!((got - v).abs() <= sh * 2f32.powi(-14), "K {k} W[{r}][{c}]: {got} vs {v}");
            }
            inexact += (got != v) as usize;
        }
    }
    // The device terms equal the host reference's, block by block (values compared,
    // so a negative zero code matches the reference's zero).
    for rb in 0..rows.div_ceil(128) {
        for kb in 0..ksb {
            let (r0, r1, k0, k1) = (rb * 128, (rb * 128 + 128).min(rows), kb * 128, (kb * 128 + 128).min(k));
            let blk: Vec<f32> = (r0..r1).flat_map(|r| (k0..k1).map(move |c| (r, c))).map(|(r, c)| bf(w[r * k + c])).collect();
            let sp = x2::split(&blk);
            assert_eq!((sp.s_hi, sp.s_lo), (scale_at(s_hi, ksb, r0, k0), scale_at(s_lo, ksb, r0, k0)), "K {k} block ({rb}, {kb})");
            let mut i = 0;
            for r in r0..r1 {
                for c in k0..k1 {
                    assert_eq!(x2::e4m3_value(sp.q_hi[i]), x2::e4m3_value(code_at(hi, kch, r, c)), "K {k} hi W[{r}][{c}]");
                    assert_eq!(x2::e4m3_value(sp.q_lo[i]), x2::e4m3_value(code_at(lo, kch, r, c)), "K {k} lo W[{r}][{c}]");
                    i += 1;
                }
            }
        }
    }
    println!("K {k}: {inexact} of {} weights not exact (all below s_hi 2^-6)", rows * k);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pack_fp8x2_rebuilds_bf16_k2560() {
    if na_on_qwen4() {
        return;
    }
    pack_case(300, 2560, 1);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pack_fp8x2_rebuilds_bf16_k320() {
    if na_on_qwen4() {
        return;
    }
    // K % 128 == 64: the last scale block is 128 x 64.
    pack_case(300, 320, 2);
}

// --- the x2 kernels read both terms ------------------------------------------------

fn gemv_in_run(e: &Env, f: &CStr, w: &Packed, x: &DeviceBuffer<u16>, m: usize) -> Vec<u16> {
    let (wd, sd) = w.upload(e);
    let n = w.strips * 8;
    let out = zeros::<u16>(&e.ctx, m * n);
    let f = e.module.function(f).unwrap();
    let (wp, sp, st, xp, ldx, mm, op, ldo) =
        (wd.device_ptr(), sd.device_ptr(), w.strips as i32, x.device_ptr(), 2560i32, m as i32, out.device_ptr(), n as i32);
    // Qwen4 builds take a row-scale pointer last (kernels/shapes.cuh DGX_RS_PARAM); 0 = none.
    unsafe { dgx_gpu::launch_plus!(e.stream, &f, &cfg(dense::IN_THREADS, 0), dgx_shapes::IS_QWEN4, 0u64; wp, sp, st, xp, ldx, mm, op, ldo).unwrap() };
    e.stream.synchronize().unwrap();
    out.to_vec().unwrap()
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn gemv_in_x2_reads_both_terms() {
    if na_on_qwen4() {
        return;
    }
    let e = env();
    let mut rng = Rng(3);
    let (rows, k) = (2048, 2560);
    let w1 = pack1(&e, names::GEMV_PACK_FP8, &rng.bf16s(rows * k, 0.02), rows, k);
    let x = upload(&e.ctx, &rng.bf16s(32 * k, 1.0));
    for m in MS {
        let want = gemv_in_run(&e, names::GEMV_IN[dense::variant(m)], &w1, &x, m);
        for lo in [false, true] {
            let got = gemv_in_run(&e, names::GEMV_IN_X2[dense::variant(m)], &w1.with_zero_term(lo), &x, m);
            assert!(got == want, "gemv_in_x2 M={m}: FP8 weight as the {} term differs from gemv_in", if lo { "lo" } else { "hi" });
        }
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn proj_out_x2_reads_both_terms() {
    if na_on_qwen4() {
        return;
    }
    let e = env();
    let mut rng = Rng(4);
    const W: usize = 10240;
    let w1 = pack1(&e, names::GEMV_PACK_FP8, &rng.bf16s(2560 * 6144, 0.02), 2560, 6144);
    let x = upload(&e.ctx, &rng.bf16s(32 * 6144, 1.0));
    let x_res = rng.bf16s(32 * W, 1.0);
    let inj = upload(&e.ctx, &rng.bf16s(32 * 4, 2.0));
    let partial = zeros::<f32>(&e.ctx, dense::PROJ_OUT_PARTIAL_FLOATS);
    let counters = zeros::<u32>(&e.ctx, dense::PROJ_OUT_COUNTERS);
    let run = |f: &CStr, w: &Packed, m: usize| -> Vec<u16> {
        let (wd, sd) = w.upload(&e);
        let res = upload(&e.ctx, &x_res[..m * W]);
        let f = e.module.function(f).unwrap();
        let (wp, sp, xp, ldx, mm, rp, ldr, ip, ldi, pp, cp) = (
            wd.device_ptr(), sd.device_ptr(), x.device_ptr(), 6144i32, m as i32, res.device_ptr(), W as i32,
            inj.device_ptr(), 4i32, partial.device_ptr(), counters.device_ptr(),
        );
        unsafe {
            dgx_gpu::launch_plus!(e.stream, &f, &cfg_po(dense::PROJ_OUT_THREADS, 0), dgx_shapes::IS_QWEN4, 0u64;
                wp, sp, xp, ldx, mm, rp, ldr, ip, ldi, pp, cp)
            .unwrap()
        };
        e.stream.synchronize().unwrap();
        assert!(counters.to_vec().unwrap().iter().all(|&c| c == 0), "counters not reset");
        res.to_vec().unwrap()
    };
    for m in MS {
        let want = run(names::GEMV_PROJ_OUT[dense::variant(m)], &w1, m);
        for lo in [false, true] {
            let got = run(names::GEMV_PROJ_OUT_X2[dense::variant(m)], &w1.with_zero_term(lo), m);
            assert!(got == want, "gemv_proj_out_x2 M={m}: FP8 weight as the {} term differs", if lo { "lo" } else { "hi" });
        }
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn lm_head_x2_reads_both_terms() {
    if na_on_qwen4() {
        return;
    }
    let e = env();
    let mut rng = Rng(5);
    // A small vocabulary: 48 blocks of 32 strips (256 logits each, above the 64 candidates per block).
    let vocab = 48 * 256;
    let w1 = pack1(&e, names::GEMV_PACK_FP8, &rng.bf16s(vocab * 2560, 0.02), vocab, 2560);
    let x = upload(&e.ctx, &rng.bf16s(32 * 2560, 1.0));
    let k = dense::LM_TOPK;
    let ck = zeros::<u32>(&e.ctx, dense::LM_CAND);
    let ci = zeros::<u32>(&e.ctx, dense::LM_CAND);
    let st = zeros::<f32>(&e.ctx, 2 * dense::LM_STATS);
    let counter = zeros::<u32>(&e.ctx, 1);
    let run = |f: &CStr, w: &Packed, m: usize| -> (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>) {
        let (wd, sd) = w.upload(&e);
        let logits = zeros::<f32>(&e.ctx, m * vocab);
        let (tv, ti, lse) = (zeros::<f32>(&e.ctx, m * k), zeros::<u32>(&e.ctx, m * k), zeros::<f32>(&e.ctx, m));
        let f = e.module.function(f).unwrap();
        let (wp, sp, v, xp, ldx, mm, lp, ldl, ckp, cip, stp, cp, tvp, tip, lsp, rv) = (
            wd.device_ptr(), sd.device_ptr(), vocab as i32, x.device_ptr(), 2560i32, m as i32, logits.device_ptr(),
            vocab as i32, ck.device_ptr(), ci.device_ptr(), st.device_ptr(), counter.device_ptr(), tv.device_ptr(),
            ti.device_ptr(), lse.device_ptr(), vocab as i32,
        );
        unsafe {
            e.stream
                .launch(&f, &cfg(dense::LM_HEAD_THREADS, 0), &mut args![wp, sp, v, xp, ldx, mm, lp, ldl, ckp, cip, stp, cp, tvp, tip, lsp, rv])
                .unwrap()
        };
        e.stream.synchronize().unwrap();
        assert_eq!(counter.to_vec().unwrap(), vec![0], "counter not reset");
        (logits.to_vec().unwrap(), tv.to_vec().unwrap(), ti.to_vec().unwrap(), lse.to_vec().unwrap())
    };
    for m in MS {
        let want = run(names::GEMV_LM_HEAD[dense::variant(m)], &w1, m);
        for lo in [false, true] {
            let got = run(names::GEMV_LM_HEAD_X2[dense::variant(m)], &w1.with_zero_term(lo), m);
            let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            let which = if lo { "lo" } else { "hi" };
            assert!(same(&got.0, &want.0), "gemv_lm_head_x2 M={m} ({which}): logits differ");
            assert!(same(&got.1, &want.1) && got.2 == want.2, "gemv_lm_head_x2 M={m} ({which}): top-64 differs");
            assert!(same(&got.3, &want.3), "gemv_lm_head_x2 M={m} ({which}): lse differs");
        }
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn hc_pre_x2_reads_both_terms() {
    if na_on_qwen4() {
        return;
    }
    let e = env();
    let mut rng = Rng(6);
    // Down: 320 rows plus 4 injection rows (41 strips, the layer mixers' layout); up: 10240 x 320.
    let down = pack1(&e, names::GEMV_PACK_FP8, &rng.bf16s(324 * 10240, 0.01), 324, 10240);
    let up = pack1(&e, names::GEMV_PACK_FP8, &rng.bf16s(10240 * 320, 0.05), 10240, 320);
    assert_eq!((down.strips, up.strips), (dense::HC_DOWN_STRIPS, 1280));
    let xd = upload(&e.ctx, &rng.bf16s(32 * 10240, 1.0));
    let nd = upload(&e.ctx, &rng.bf16s(10240, 0.1));
    let pbuf = zeros::<f32>(&e.ctx, dense::HC_P_FLOATS);
    let rr = zeros::<f32>(&e.ctx, dense::HC_RRMS_FLOATS);
    let act = zeros::<u16>(&e.ctx, dense::HC_ACT_ELEMS);
    let bar = zeros::<u32>(&e.ctx, 1);
    let run = |f: &CStr, smem: u32, wd: &Packed, wu: &Packed, m: usize| -> (Vec<u16>, Vec<u16>) {
        let ((dw, ds), (uw, us)) = (wd.upload(&e), wu.upload(&e));
        let f = e.module.function(f).unwrap();
        f.set_max_dynamic_shared_mem(smem).unwrap();
        let (bi, inj) = (zeros::<u16>(&e.ctx, m * 2560), zeros::<u16>(&e.ctx, m * 4));
        let (xp, ldx, mm, np, wdp, sdp, strips, wup, sup, bp, ldb, ip, eps, pp, rp, ap, barp) = (
            xd.device_ptr(), 10240i32, m as i32, nd.device_ptr(), dw.device_ptr(), ds.device_ptr(),
            dense::HC_DOWN_STRIPS as i32, uw.device_ptr(), us.device_ptr(), bi.device_ptr(), 2560i32,
            inj.device_ptr(), 1e-6f32, pbuf.device_ptr(), rr.device_ptr(), act.device_ptr(), bar.device_ptr(),
        );
        unsafe {
            e.stream
                .launch(
                    &f,
                    &cfg(dense::HC_PRE_THREADS, smem),
                    &mut args![xp, ldx, mm, np, wdp, sdp, strips, wup, sup, bp, ldb, ip, eps, pp, rp, ap, barp],
                )
                .unwrap()
        };
        e.stream.synchronize().unwrap();
        assert_eq!(bar.to_vec().unwrap(), vec![0], "barrier counter not reset");
        (bi.to_vec().unwrap(), inj.to_vec().unwrap())
    };
    for m in MS {
        let v = dense::variant(m);
        let want = run(names::HC_PRE[v], dense::HC_PRE_SMEM_BYTES, &down, &up, m);
        for lo in [false, true] {
            let got =
                run(names::HC_PRE_X2[v], dense::HC_PRE_X2_SMEM_BYTES, &down.with_zero_term(lo), &up.with_zero_term(lo), m);
            assert!(got == want, "hc_pre_x2 M={m}: FP8 weights as the {} terms differ from hc_pre", if lo { "lo" } else { "hi" });
        }
    }
}

// --- precision ---------------------------------------------------------------------------

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn gemv_in_x2_matches_the_bf16_product() {
    if na_on_qwen4() {
        return;
    }
    let e = env();
    let mut rng = Rng(8);
    let (rows, k, m) = (1024, 2560, 8);
    let w = rng.bf16s(rows * k, 0.02);
    let xh = rng.bf16s(m * k, 1.0);
    let x = upload(&e.ctx, &xh);
    let got2 = gemv_in_run(&e, names::GEMV_IN_X2[dense::variant(m)], &pack2(&e, &w, rows, k), &x, m);
    let got1 = gemv_in_run(&e, names::GEMV_IN[dense::variant(m)], &pack1(&e, names::GEMV_PACK_FP8_POW2, &w, rows, k), &x, m);
    let (mut e1, mut e2, mut worst) = (0f64, 0f64, 0f32);
    for r in 0..m {
        let want: Vec<f32> = (0..rows)
            .map(|n| (0..k).map(|c| bf(w[n * k + c]) as f64 * bf(xh[r * k + c]) as f64).sum::<f64>() as f32)
            .collect();
        let atol = 1e-4 * rms(&want);
        for n in 0..rows {
            let (g2, g1, y) = (bf(got2[r * rows + n]), bf(got1[r * rows + n]), want[n]);
            // Half a BF16 ulp of the output (<= 2^-8 |y|) plus FP32 accumulation order.
            let tol = y.abs() / 256.0 + atol;
            assert!((g2 - y).abs() <= tol, "row {r} col {n}: x2 {g2}, BF16 product {y}, tol {tol}");
            worst = worst.max((g2 - y).abs() / tol);
            e1 += ((g1 - y) as f64).powi(2);
            e2 += ((g2 - y) as f64).powi(2);
        }
    }
    let ratio = (e1 / e2).sqrt();
    println!("gemv_in: x2 worst error / tolerance {worst:.3}; FP8 / x2 RMS error {ratio:.1}");
    assert!(ratio > 8.0, "the x2 weight is only {ratio:.1} times closer to the BF16 product than FP8");
}
