//! G0 tests for per-channel FP8 row scales in the expert kernels of a Qwen4 build: the shared expert
//! and the T8 routed experts at decode (`moe_experts`, `moe_experts_t8`, their `_w64` instances), and the FP8
//! prefill experts (`moe_pf8_gu`, `moe_pf8_dn`). The design, the thresholds and the predeclared counts are in the
//! design notes, which are not distributed with this release.
//!
//! All data is synthetic: no checkpoint and no fixture file. Experts are packed with mtp_pack_expert and block
//! scales of BF16 1.0, as the loader's T8Codes job packs a per-channel checkpoint.
//! - SwiGLU families (decode gate-up via `swiglu_store`, `moe_pf8_gu`): a GPU differential. Row n of an expert gets
//!   scale 2^k(n), k = (global row index) mod 7, against a null row scale with row n's E4M3 exponents raised by k(n).
//!   The down rows take part too. Outputs must agree bit for bit.
//! - Linear families: decode down (`unit_b`) in its own launch, where gate/up row scales are 1 and every gate sum is
//!   32, so SwiGLU returns g * u exactly (1 + expf(-32) rounds to 1) and h is an integer; and `moe_pf8_dn` over
//!   host-written integer h codes with h scales 1. Down row scales are non-power-of-two BF16. Bit-exact against the
//!   CPU.
//! Decode outputs are read through the expert output `out` with routing weight 1 on rank 0 and 0 elsewhere (the
//! shared test: shared weight 1, routed 0), so `out` is that rank's FP32 down output exactly.

use std::sync::{Arc, Mutex};

use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, args, sys};
use dgx_moe::prefill::{Fp8LayerRef, Prefill, PrefillKernels};
use dgx_moe::{EXPERT_BYTES, HIDDEN as H, INTER as I, MoeKernels, MoeScratch, NUM_EXPERTS, SHARED_BYTES, SHARED_SCALE_BLOCKS, T8_RS_FLOATS, TOP_K};

/// Predeclared thresholds.
const MIN_NULL_DIFFERS: f64 = 0.90;
const MIN_AFTER_ROUNDING: f64 = 0.10;
const MIN_ROTATION: f64 = 0.90;
const MIN_CURVED: f64 = 0.30;
const MIN_CONTROL_DIFFERS: f64 = 0.90;
const MIN_ROTATED_GPU_DIFFERS: f64 = 0.50;
/// Differential period: odd, and not 3 (2 * INTER + HIDDEN = 3072 = 3 * 2^10 at Qwen4).
const P: usize = 7;
/// T8 experts packed for the routed tests (slots).
const NE: usize = 12;
/// Decode expert rows: one-row, narrow and wide (`_w64`) instances.
const DECODE_ROWS: [usize; 5] = [1, 7, 32, 33, 64];
/// Prefill rows.
const PF_ROWS: usize = 300;
/// Slot order of the prefill tests' routing (a non-identity permutation of the slots).
const SLOTS: [i32; NE] = [7, 2, 11, 0, 5, 9, 3, 10, 1, 6, 8, 4];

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
    fn int(&mut self, max: i32) -> i32 {
        self.below((2 * max + 1) as u32) as i32 - max
    }
}

fn bf(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

fn bf16_rn(f: f32) -> u16 {
    assert!(f.is_finite(), "{f}");
    let u = f.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

fn bf16_normal(u: u16) -> bool {
    let e = (u >> 7) & 0xFF;
    (e != 0 || u & 0x7F == 0) && e != 0xFF
}

fn f32_normal(v: f32) -> bool {
    v == 0.0 || v.is_normal()
}

fn e4m3(c: u8) -> f32 {
    let (e, m) = ((c >> 3) & 15, c & 7);
    assert!(!(e == 15 && m == 7), "E4M3 NaN code {c:#04x}");
    let v = if e == 0 { m as f32 / 8.0 * 2f32.powi(-6) } else { (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7) };
    if c & 0x80 != 0 { -v } else { v }
}

/// E4M3 codes of the integers -16..=16, indexed by v + 16.
fn int_codes() -> Vec<u8> {
    (-16..=16)
        .map(|v: i32| if v == 0 { 0 } else { (1u8..=0xFE).find(|&c| c != 0x7F && c != 0x80 && e4m3(c) == v as f32).unwrap() })
        .collect()
}

fn rs_nonpow2(r: &mut Rng) -> f32 {
    loop {
        let u = 0x3F00u16 + r.below(256) as u16;
        if u & 0x7F != 0 {
            return bf(u);
        }
    }
}

// --- experts -----------------------------------------------------------------------------------

/// One expert's E4M3 codes (gate [I][H], up [I][H], down [H][I]) and row scales [gate; up; down].
#[derive(Clone)]
struct Expert {
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
    rs: Vec<f32>,
}

/// The exact-sum expert (unit_b and moe_pf8_dn): gate code 2 at input 0 only (gate sum = 2 x x[0] = 32), up codes
/// in [-3, 3] at inputs 1..=28 only (|up sum| <= 252, so h = 32 u has at most 8 significant bits), down codes in
/// [-dmax, dmax]; gate/up row scales 1, down row scales non-power-of-two.
fn exact_expert(seed: u32, dmax: i32) -> Expert {
    let (mut r, t) = (Rng::new(seed), int_codes());
    let code = |v: i32| t[(v + 16) as usize];
    let mut gate = vec![0u8; I * H];
    let mut up = vec![0u8; I * H];
    for j in 0..I {
        gate[j * H] = code(2);
        for k in 1..=UP_INPUTS {
            up[j * H + k] = code(r.int(3));
        }
    }
    let down = (0..H * I).map(|_| code(r.int(dmax))).collect();
    let mut rs = vec![1f32; T8_RS_FLOATS];
    for v in &mut rs[2 * I..] {
        *v = rs_nonpow2(&mut r);
    }
    Expert { gate, up, down, rs }
}

const UP_INPUTS: usize = 28;

/// Decode activations for the exact experts: x[0] = 16, the rest integers in [-3, 3] (BF16, exact).
fn exact_x(seed: u32, rows: usize) -> Vec<u16> {
    let mut r = Rng::new(seed);
    (0..rows * H).map(|i| bf16_rn(if i % H == 0 { 16.0 } else { r.int(3) as f32 })).collect()
}

/// An expert's code values as f32.
struct ExpertF {
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

fn values(ex: &Expert) -> ExpertF {
    let t: Vec<f32> = (0..=255u8).map(|c| if c & 0x7F == 0x7F { f32::NAN } else { e4m3(c) }).collect();
    let v = |c: &[u8]| c.iter().map(|&b| t[b as usize]).collect::<Vec<f32>>();
    ExpertF { gate: v(&ex.gate), up: v(&ex.up), down: v(&ex.down) }
}

/// The CPU reference of one exact expert for one row: the integer down sums [H], with the premises asserted:
/// gate sum 32, |up sum| <= 256 (h = 32 u exact in BF16), every down partial sum under 2^24. The kernel's FP32
/// output for row scales rs is `sum * rs[2 I + c]` (one FP32 multiply).
fn exact_sums(ex: &ExpertF, x: &[f32]) -> Vec<f32> {
    let mut h = vec![0f32; I];
    for j in 0..I {
        let g: f32 = x.iter().zip(&ex.gate[j * H..(j + 1) * H]).map(|(a, b)| a * b).sum();
        assert_eq!(g, 32.0, "gate sum premise");
        let u: f32 = x.iter().zip(&ex.up[j * H..(j + 1) * H]).map(|(a, b)| a * b).sum();
        assert!(u.abs() <= 256.0 && u.fract() == 0.0, "up sum premise: {u}");
        h[j] = 32.0 * u;
        assert_eq!(bf(bf16_rn(h[j])), h[j]);
    }
    let dmax = ex.down.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
    let bound: f64 = h.iter().map(|v| v.abs() as f64).sum::<f64>() * dmax;
    assert!(bound < (1u64 << 24) as f64, "down partial-sum premise: {bound}");
    (0..H).map(|c| h.iter().zip(&ex.down[c * I..(c + 1) * I]).map(|(a, b)| a * b).sum()).collect()
}

/// `sums` times the down row scales of `rs` ([gate; up; down]).
fn scaled(sums: &[f32], rs: &[f32]) -> Vec<f32> {
    sums.iter().enumerate().map(|(c, &s)| s * rs[2 * I + c]).collect()
}

/// The differential expert: eff (null row scale) and base (scaled) codes, base = eff with each row's exponent field
/// lowered by k = (n0 + row) mod 7, and pow2 = 2^k per row [gate; up; down].
struct DiffExpert {
    eff: Expert,
    base: Expert,
    pow2: Vec<f32>,
}

fn diff_expert(seed: u32, n0: usize) -> DiffExpert {
    let mut r = Rng::new(seed);
    let (mut eff, mut base) = (Vec::new(), Vec::new());
    let mut pow2 = Vec::with_capacity(T8_RS_FLOATS);
    for (rows, k, at) in [(I, H, 0), (I, H, I), (H, I, 2 * I)] {
        let (mut e, mut b) = (Vec::with_capacity(rows * k), Vec::with_capacity(rows * k));
        for j in 0..rows {
            let kj = ((n0 + at + j) % P) as u8;
            pow2.push(2f32.powi(kj as i32));
            for _ in 0..k {
                let (s, fe, m) = ((r.below(2) as u8) << 7, 7 + r.below(4) as u8, r.below(8) as u8);
                let fb = fe - kj;
                // Conditions: both codes normal, no NaN, no saturation (fields 1..14).
                assert!((1..=14).contains(&fe) && (1..=14).contains(&fb));
                let (ce, cb) = (s | (fe << 3) | m, s | (fb << 3) | m);
                assert_eq!(e4m3(ce), e4m3(cb) * 2f32.powi(kj as i32));
                e.push(ce);
                b.push(cb);
            }
        }
        eff.push(e);
        base.push(b);
    }
    let ones = vec![1f32; T8_RS_FLOATS];
    let mk = |v: &mut Vec<Vec<u8>>| Expert { down: v.pop().unwrap(), up: v.pop().unwrap(), gate: v.pop().unwrap(), rs: ones.clone() };
    DiffExpert { eff: mk(&mut eff), base: mk(&mut base), pow2 }
}

/// Small activations: +-(1 + m/8) 2^-6 (BF16, exact).
fn small_x(seed: u32, rows: usize) -> Vec<u16> {
    let mut r = Rng::new(seed);
    (0..rows * H).map(|_| bf16_rn((1.0 + r.below(8) as f32 / 8.0) * 2f32.powi(-6) * if r.below(2) == 0 { 1.0 } else { -1.0 })).collect()
}

/// Fraction of (row, gate) pairs with k != 0 whose gate sum lies in [0.25, 8] (silu curved there).
fn curved_fraction(x: &[u16], rows: usize, d: &DiffExpert, n0: usize) -> f64 {
    let (mut tot, mut curved) = (0usize, 0usize);
    for r in 0..rows {
        let xr: Vec<f64> = x[r * H..(r + 1) * H].iter().map(|&u| bf(u) as f64).collect();
        for j in 0..I {
            if (n0 + j) % P == 0 {
                continue;
            }
            let g: f64 = (0..H).map(|k| xr[k] * e4m3(d.eff.gate[j * H + k]) as f64).sum();
            tot += 1;
            curved += (0.25..=8.0).contains(&g.abs()) as usize;
        }
    }
    curved as f64 / tot as f64
}

// --- GPU ---------------------------------------------------------------------------------------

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

/// Reads `n` values at a raw device pointer.
fn read<T: Copy + Default>(p: sys::CUdeviceptr, n: usize) -> Vec<T> {
    let mut v = vec![T::default(); n];
    let r = unsafe { sys::cuMemcpyDtoH_v2(v.as_mut_ptr().cast(), p, n * std::mem::size_of::<T>()) };
    assert_eq!(r, sys::CUresult::CUDA_SUCCESS);
    v
}

fn write<T: Copy>(p: sys::CUdeviceptr, v: &[T]) {
    let r = unsafe { sys::cuMemcpyHtoD_v2(p, v.as_ptr().cast(), std::mem::size_of_val(v)) };
    assert_eq!(r, sys::CUresult::CUDA_SUCCESS);
}

/// Packs experts into consecutive T8 slots (SHARED_BYTES each) with mtp_pack_expert and BF16 1.0 block scales.
fn pack_experts(e: &Env, xs: &[&Expert]) -> DeviceBuffer<u8> {
    let out = zeros::<u8>(&e.ctx, xs.len() * SHARED_BYTES);
    let ones = upload(&e.ctx, &vec![0x3F80u16; SHARED_SCALE_BLOCKS]);
    let f = e.module.function(dgx_kernels::names::MTP_PACK_EXPERT).unwrap();
    for (i, x) in xs.iter().enumerate() {
        let (g, u, d) = (upload(&e.ctx, &x.gate), upload(&e.ctx, &x.up), upload(&e.ctx, &x.down));
        let (dst, gp, up, dp, one) = (out.device_ptr() + (i * SHARED_BYTES) as u64, g.device_ptr(), u.device_ptr(), d.device_ptr(), ones.device_ptr());
        let cfg = LaunchConfig::linear(((SHARED_BYTES / 16).div_ceil(256) as u32).min(48 * 32), 256);
        unsafe { e.stream.launch(&f, &cfg, &mut args![dst, gp, up, dp, one, one, one]).unwrap() };
        e.stream.synchronize().unwrap();
    }
    out
}

fn concat_rs(xs: &[&[f32]]) -> Vec<f32> {
    xs.iter().flat_map(|v| v.iter().copied()).collect()
}

/// Routing for `rows` rows: ids [rows][TOP_K] (distinct per row), weight 1 on rank 0 and 0 elsewhere.
fn routing(rows: usize, id: impl Fn(usize, usize) -> i32) -> (Vec<i32>, Vec<f32>) {
    let ids: Vec<i32> = (0..rows * TOP_K).map(|i| id(i / TOP_K, i % TOP_K)).collect();
    for r in 0..rows {
        let mut v = ids[r * TOP_K..(r + 1) * TOP_K].to_vec();
        v.sort_unstable();
        v.dedup();
        assert_eq!(v.len(), TOP_K, "row {r}: repeated expert");
    }
    let w = (0..rows * TOP_K).map(|i| if i % TOP_K == 0 { 1.0 } else { 0.0 }).collect();
    (ids, w)
}

struct Decode {
    k: MoeKernels,
    sc: MoeScratch,
}

impl Decode {
    fn new(e: &Env) -> Self {
        Decode { k: MoeKernels::load(&e.module).unwrap(), sc: MoeScratch::new(&e.ctx, *DECODE_ROWS.iter().max().unwrap()).unwrap() }
    }

    /// One decode MoE pass: plan_from_topk, then experts_raw_rs; returns out [rows][H] (FP32).
    #[allow(clippy::too_many_arguments)]
    fn run(&self, e: &Env, t8: bool, w: (u64, u64, u64), x: &[u16], ids: &[i32], wt: &[f32], sw: &[f32], rs: (u64, u64)) -> Vec<f32> {
        let rows = sw.len();
        let (xd, idd, wd, swd) = (upload(&e.ctx, x), upload(&e.ctx, ids), upload(&e.ctx, wt), upload(&e.ctx, sw));
        unsafe {
            self.sc.plan_from_topk(&e.stream, &self.k, idd.device_ptr(), wd.device_ptr(), swd.device_ptr(), rows, false).unwrap();
            self.sc.experts_raw_rs(&e.stream, t8, &self.k, w.0, w.1, w.2, xd.device_ptr(), rows, false, rs.0, rs.1).unwrap();
        }
        e.stream.synchronize().unwrap();
        self.sc.out.to_vec().unwrap()[..rows * H].to_vec()
    }
}

fn fmismatch(tag: &str, got: &[f32], want: &[f32]) -> usize {
    let bad: Vec<usize> = (0..got.len()).filter(|&i| got[i].to_bits() != want[i].to_bits()).collect();
    for &i in bad.iter().take(5) {
        println!("{tag}: output {i}: got {} ({:#010x}), want {} ({:#010x})", got[i], got[i].to_bits(), want[i], want[i].to_bits());
    }
    bad.len()
}

fn fdiffers(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn mismatches(tag: &str, got: &[u16], want: &[u16]) -> usize {
    let bad: Vec<usize> = (0..got.len()).filter(|&i| got[i] != want[i]).collect();
    for &i in bad.iter().take(5) {
        println!("{tag}: output {i}: got {:#06x} ({}), want {:#06x} ({})", got[i], bf(got[i]), want[i], bf(want[i]));
    }
    bad.len()
}

fn differs<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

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

/// The row-scale array with each segment of `len` floats rotated by one row.
fn rotated(rs: &[f32], len: usize) -> Vec<f32> {
    rs.chunks(len).flat_map(|c| (0..c.len()).map(move |i| c[(i + 1) % c.len()])).collect()
}

// --- decode: shared expert ------------------------------------------------------------------------

/// Routed experts of the shared tests: zero NVFP4 weights and scale-2 table (weight 0 on every rank).
fn zero_routed(e: &Env) -> (DeviceBuffer<u8>, DeviceBuffer<f32>) {
    (zeros::<u8>(&e.ctx, TOP_K * EXPERT_BYTES), zeros::<f32>(&e.ctx, NUM_EXPERTS * 3))
}

fn shared_routing(rows: usize) -> (Vec<i32>, Vec<f32>, Vec<f32>) {
    let (ids, _) = routing(rows, |_, j| j as i32);
    (ids, vec![0.0; rows * TOP_K], vec![1.0; rows])
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn g0_moe_shared_down_exact() {
    let Some(e) = env() else { return };
    let dec = Decode::new(&e);
    let ex = exact_expert(71, 3);
    let exf = values(&ex);
    let ws = pack_experts(&e, &[&ex]);
    let (we, s2) = zero_routed(&e);
    let rsd = upload(&e.ctx, &ex.rs);
    let rs_rot = concat_rs(&[&ex.rs[..2 * I], &rotated(&ex.rs[2 * I..], H)]);
    let (mut compared, mut bad, mut null_diff, mut rot, mut rot_tot) = (0, 0, 0, 0, 0);
    for rows in DECODE_ROWS {
        let x = exact_x(800 + rows as u32, rows);
        let (ids, wt, sw) = shared_routing(rows);
        let w = (we.device_ptr(), s2.device_ptr(), ws.device_ptr());
        let got = dec.run(&e, false, w, &x, &ids, &wt, &sw, (rsd.device_ptr(), 0));
        let null = dec.run(&e, false, w, &x, &ids, &wt, &sw, (0, 0));
        let (mut want, mut want_rot) = (Vec::new(), Vec::new());
        for r in 0..rows {
            let xr: Vec<f32> = x[r * H..(r + 1) * H].iter().map(|&u| bf(u)).collect();
            let s = exact_sums(&exf, &xr);
            want.extend(scaled(&s, &ex.rs));
            want_rot.extend(scaled(&s, &rs_rot));
        }
        bad += fmismatch(&format!("moe_shared_down rows={rows}"), &got, &want);
        null_diff += fdiffers(&got, &null);
        rot += fdiffers(&want, &want_rot);
        rot_tot += want.len();
        compared += rows * H;
    }
    let c = compared as f64;
    finish("moe_shared_down", compared, bad, &[("null-differs", null_diff as f64 / c, MIN_NULL_DIFFERS), ("rotation", rot as f64 / rot_tot as f64, MIN_ROTATION)]);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn g0_moe_shared_swiglu_diff() {
    let Some(e) = env() else { return };
    let dec = Decode::new(&e);
    let d = diff_expert(72, 0);
    let (wb, wf) = (pack_experts(&e, &[&d.base]), pack_experts(&e, &[&d.eff]));
    let (we, s2) = zero_routed(&e);
    let (pow2, rot) = (upload(&e.ctx, &d.pow2), upload(&e.ctx, &rotated(&d.pow2, T8_RS_FLOATS)));
    let (mut compared, mut bad, mut ctrl, mut rotd, mut abn) = (0, 0, 0, 0, 0);
    for rows in DECODE_ROWS {
        let x = small_x(900 + rows as u32, rows);
        let (ids, wt, sw) = shared_routing(rows);
        let run = |ws: &DeviceBuffer<u8>, rs: u64| dec.run(&e, false, (we.device_ptr(), s2.device_ptr(), ws.device_ptr()), &x, &ids, &wt, &sw, (rs, 0));
        let scaled = run(&wb, pow2.device_ptr());
        let shifted = run(&wf, 0);
        bad += fmismatch(&format!("moe_shared_swiglu rows={rows}"), &scaled, &shifted);
        ctrl += fdiffers(&scaled, &run(&wb, 0));
        rotd += fdiffers(&run(&wb, rot.device_ptr()), &shifted);
        abn += scaled.iter().filter(|v| !f32_normal(**v)).count();
        compared += rows * H;
    }
    assert_eq!(abn, 0, "moe_shared_swiglu: {abn} outputs not finite and normal");
    let c = compared as f64;
    finish("moe_shared_swiglu", compared, bad, &[("control-differs", ctrl as f64 / c, MIN_CONTROL_DIFFERS), ("rotated-differs", rotd as f64 / c, MIN_ROTATED_GPU_DIFFERS)]);
}

// --- decode: T8 routed experts ---------------------------------------------------------------------

/// T8 routing: row r takes experts (3r + j) mod NE, so rank 0 visits experts 0, 3, 6, 9.
fn t8_routing(rows: usize) -> (Vec<i32>, Vec<f32>, Vec<f32>) {
    let (ids, w) = routing(rows, |r, j| ((3 * r + j) % NE) as i32);
    (ids, w, vec![0.0; rows])
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn g0_moe_t8_down_exact() {
    let Some(e) = env() else { return };
    let dec = Decode::new(&e);
    let exs: Vec<Expert> = (0..NE).map(|i| exact_expert(100 + i as u32, 3)).collect();
    let exfs: Vec<ExpertF> = exs.iter().map(values).collect();
    let we = pack_experts(&e, &exs.iter().collect::<Vec<_>>());
    let rs_all = concat_rs(&exs.iter().map(|x| &x.rs[..]).collect::<Vec<_>>());
    let rsd = upload(&e.ctx, &rs_all);
    let ws = zeros::<u8>(&e.ctx, SHARED_BYTES);
    let (mut compared, mut bad, mut null_diff, mut rot, mut rot_tot) = (0, 0, 0, 0, 0);
    for rows in DECODE_ROWS {
        let x = exact_x(1000 + rows as u32, rows);
        let (ids, wt, sw) = t8_routing(rows);
        let w = (we.device_ptr(), 0, ws.device_ptr());
        let got = dec.run(&e, true, w, &x, &ids, &wt, &sw, (0, rsd.device_ptr()));
        let null = dec.run(&e, true, w, &x, &ids, &wt, &sw, (0, 0));
        let (mut want, mut want_rot) = (Vec::new(), Vec::new());
        for r in 0..rows {
            let ei = ids[r * TOP_K] as usize;
            let ex = &exs[ei];
            let xr: Vec<f32> = x[r * H..(r + 1) * H].iter().map(|&u| bf(u)).collect();
            let s = exact_sums(&exfs[ei], &xr);
            want.extend(scaled(&s, &ex.rs));
            want_rot.extend(scaled(&s, &concat_rs(&[&ex.rs[..2 * I], &rotated(&ex.rs[2 * I..], H)])));
        }
        bad += fmismatch(&format!("moe_t8_down rows={rows}"), &got, &want);
        null_diff += fdiffers(&got, &null);
        rot += fdiffers(&want, &want_rot);
        rot_tot += want.len();
        compared += rows * H;
    }
    let c = compared as f64;
    finish("moe_t8_down", compared, bad, &[("null-differs", null_diff as f64 / c, MIN_NULL_DIFFERS), ("rotation", rot as f64 / rot_tot as f64, MIN_ROTATION)]);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn g0_moe_t8_swiglu_diff() {
    let Some(e) = env() else { return };
    let dec = Decode::new(&e);
    let ds: Vec<DiffExpert> = (0..NE).map(|i| diff_expert(200 + i as u32, i * T8_RS_FLOATS)).collect();
    let wb = pack_experts(&e, &ds.iter().map(|d| &d.base).collect::<Vec<_>>());
    let wf = pack_experts(&e, &ds.iter().map(|d| &d.eff).collect::<Vec<_>>());
    let pow2_all = concat_rs(&ds.iter().map(|d| &d.pow2[..]).collect::<Vec<_>>());
    let (pow2, rot) = (upload(&e.ctx, &pow2_all), upload(&e.ctx, &rotated(&pow2_all, T8_RS_FLOATS)));
    let ws = zeros::<u8>(&e.ctx, SHARED_BYTES);
    let (mut compared, mut bad, mut ctrl, mut rotd, mut abn) = (0, 0, 0, 0, 0);
    for rows in DECODE_ROWS {
        let x = small_x(1100 + rows as u32, rows);
        let (ids, wt, sw) = t8_routing(rows);
        let run = |we: &DeviceBuffer<u8>, rs: u64| dec.run(&e, true, (we.device_ptr(), 0, ws.device_ptr()), &x, &ids, &wt, &sw, (0, rs));
        let scaled = run(&wb, pow2.device_ptr());
        let shifted = run(&wf, 0);
        bad += fmismatch(&format!("moe_t8_swiglu rows={rows}"), &scaled, &shifted);
        ctrl += fdiffers(&scaled, &run(&wb, 0));
        rotd += fdiffers(&run(&wb, rot.device_ptr()), &shifted);
        abn += scaled.iter().filter(|v| !f32_normal(**v)).count();
        compared += rows * H;
    }
    assert_eq!(abn, 0, "moe_t8_swiglu: {abn} outputs not finite and normal");
    let c = compared as f64;
    finish("moe_t8_swiglu", compared, bad, &[("control-differs", ctrl as f64 / c, MIN_CONTROL_DIFFERS), ("rotated-differs", rotd as f64 / c, MIN_ROTATED_GPU_DIFFERS)]);
}

// --- prefill: moe_pf8_gu (differential) and moe_pf8_dn (exact) ---------------------------------------

fn pf_routing() -> (Vec<i32>, Vec<f32>) {
    routing(PF_ROWS, |r, j| SLOTS[(r + j) % NE])
}

struct Pf {
    k: PrefillKernels,
    p: Prefill,
}

impl Pf {
    fn new(e: &Env) -> Self {
        Pf { k: PrefillKernels::load(&e.module).unwrap(), p: Prefill::new_fp8(&e.ctx, PF_ROWS).unwrap() }
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn g0_moe_pf8_gu_diff() {
    let Some(e) = env() else { return };
    let pf = Pf::new(&e);
    let ds: Vec<DiffExpert> = (0..NE).map(|i| diff_expert(300 + i as u32, i * T8_RS_FLOATS)).collect();
    let wb = pack_experts(&e, &ds.iter().map(|d| &d.base).collect::<Vec<_>>());
    let wf = pack_experts(&e, &ds.iter().map(|d| &d.eff).collect::<Vec<_>>());
    let pow2_all = concat_rs(&ds.iter().map(|d| &d.pow2[..]).collect::<Vec<_>>());
    let (pow2, rot) = (upload(&e.ctx, &pow2_all), upload(&e.ctx, &rotated(&pow2_all, T8_RS_FLOATS)));
    let x = upload(&e.ctx, &small_x(1200, PF_ROWS));
    let (ids, wt) = pf_routing();
    let (idd, wd) = (upload(&e.ctx, &ids), upload(&e.ctx, &wt));
    let members = PF_ROWS * TOP_K;
    let (hq, _, y, _) = pf.p.fp8_h_buffers();
    let run = |we: &DeviceBuffer<u8>, rs: u64| -> (Vec<u8>, Vec<u16>, Vec<u16>) {
        let layer = Fp8LayerRef { router: 0, experts: we.device_ptr(), rowscales: rs };
        unsafe { pf.p.run_fp8(&e.stream, &pf.k, &layer, x.device_ptr(), idd.device_ptr(), wd.device_ptr(), PF_ROWS).unwrap() };
        e.stream.synchronize().unwrap();
        (read::<u8>(hq, members * I), read::<u16>(y, members * H), pf.p.out.to_vec().unwrap()[..PF_ROWS * H].to_vec())
    };
    let scaled = run(&wb, pow2.device_ptr());
    let shifted = run(&wf, 0);
    let control = run(&wb, 0);
    let rotated_run = run(&wb, rot.device_ptr());
    let bad_h = differs(&scaled.0, &shifted.0);
    let bad = mismatches("moe_pf8 y", &scaled.1, &shifted.1) + mismatches("moe_pf8 out", &scaled.2, &shifted.2);
    println!("moe_pf8_gu: h codes differing {bad_h} of {}", members * I);
    let abn = scaled.1.iter().filter(|&&u| !bf16_normal(u)).count();
    assert_eq!(abn, 0, "moe_pf8_gu: {abn} outputs not normal in BF16");
    let c = (members * H) as f64;
    finish("moe_pf8_gu", members * H, bad + bad_h, &[("control-differs", differs(&scaled.1, &control.1) as f64 / c, MIN_CONTROL_DIFFERS), ("rotated-differs", differs(&rotated_run.1, &shifted.1) as f64 / c, MIN_ROTATED_GPU_DIFFERS)]);
}

/// h codes for moe_pf8_dn: integers in [-15, 15] per member, and the CPU's view of them.
fn pf_h(members: usize) -> Vec<i8> {
    let mut r = Rng::new(1300);
    (0..members * I).map(|_| r.int(15) as i8).collect()
}

/// A member's h codes in T8 byte order: byte b of each 4-value word holds value 4w + [0, 2, 1, 3][b].
fn t8_order(h: &[i8], t: &[u8]) -> Vec<u8> {
    const PERM: [usize; 4] = [0, 2, 1, 3];
    (0..h.len()).map(|i| t[(h[(i & !3) + PERM[i & 3]] as i32 + 16) as usize]).collect()
}

/// The down-only experts of the moe_pf8_dn test: down codes in [-15, 15], gate and up zero.
fn dn_experts() -> Vec<Expert> {
    (0..NE)
        .map(|i| {
            let mut x = exact_expert(400 + i as u32, 15);
            x.gate.fill(0);
            x.up.fill(0);
            x
        })
        .collect()
}

/// The integer down sums [members][H] for h and each member's expert.
fn dn_sums(h: &[i8], member_expert: &[usize], exs: &[Expert]) -> Vec<i32> {
    let downs: Vec<Vec<i8>> = exs.iter().map(|x| x.down.iter().map(|&c| e4m3(c) as i8).collect()).collect();
    let mut sums = Vec::with_capacity(member_expert.len() * H);
    for (p, &ex) in member_expert.iter().enumerate() {
        let hp = &h[p * I..(p + 1) * I];
        for c in 0..H {
            sums.push(hp.iter().zip(&downs[ex][c * I..(c + 1) * I]).map(|(&a, &b)| a as i32 * b as i32).sum());
        }
    }
    sums
}

/// y = bf16(f32(sum) x rs_of(expert)[c]), [members][H].
fn dn_y(sums: &[i32], member_expert: &[usize], rs_of: &dyn Fn(usize) -> Vec<f32>) -> Vec<u16> {
    let rs: Vec<Vec<f32>> = (0..NE).map(rs_of).collect();
    sums.iter().enumerate().map(|(i, &s)| bf16_rn(s as f32 * rs[member_expert[i / H]][i % H])).collect()
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn g0_moe_pf8_dn_exact() {
    let Some(e) = env() else { return };
    let pf = Pf::new(&e);
    let exs = dn_experts();
    let we = pack_experts(&e, &exs.iter().collect::<Vec<_>>());
    let rs_all = concat_rs(&exs.iter().map(|x| &x.rs[..]).collect::<Vec<_>>());
    let rsd = upload(&e.ctx, &rs_all);
    let (ids, _) = pf_routing();
    let idd = upload(&e.ctx, &ids);
    let members = PF_ROWS * TOP_K;
    let (hq, hs, y, pos_of) = pf.p.fp8_h_buffers();
    // The member order of this routing (the plan is deterministic): member pos_of[r][j] is row r, rank j.
    let layer0 = Fp8LayerRef { router: 0, experts: we.device_ptr(), rowscales: 0 };
    unsafe { pf.p.plan_and_dn8(&e.stream, &pf.k, &layer0, idd.device_ptr(), PF_ROWS).unwrap() };
    e.stream.synchronize().unwrap();
    let pos: Vec<i32> = read(pos_of, PF_ROWS * TOP_K);
    let mut member_expert = vec![usize::MAX; members];
    for (i, &p) in pos.iter().enumerate() {
        assert_eq!(member_expert[p as usize], usize::MAX, "member {p} twice");
        member_expert[p as usize] = ids[i] as usize;
    }
    let h = pf_h(members);
    write(hq, &t8_order(&h, &int_codes()));
    write(hs, &vec![1f32; members * (I / 128) * 2]);
    // Pageable host-to-device copies may still be in flight when they return; the kernels run on another stream.
    assert_eq!(unsafe { sys::cuCtxSynchronize() }, sys::CUresult::CUDA_SUCCESS);
    let run = |rs: u64| -> Vec<u16> {
        let layer = Fp8LayerRef { router: 0, experts: we.device_ptr(), rowscales: rs };
        unsafe { pf.p.plan_and_dn8(&e.stream, &pf.k, &layer, idd.device_ptr(), PF_ROWS).unwrap() };
        e.stream.synchronize().unwrap();
        read::<u16>(y, members * H)
    };
    let (got, null) = (run(rsd.device_ptr()), run(0));
    let sums = dn_sums(&h, &member_expert, &exs);
    let want = dn_y(&sums, &member_expert, &|ex| exs[ex].rs[2 * I..].to_vec());
    let want_null = dn_y(&sums, &member_expert, &|_| vec![1f32; H]);
    let want_rot = dn_y(&sums, &member_expert, &|ex| rotated(&exs[ex].rs[2 * I..], H));
    assert_eq!(mismatches("moe_pf8_dn null", &null, &want_null), 0, "moe_pf8_dn: the null-scale launch is not the exact sum");
    let bad = mismatches("moe_pf8_dn", &got, &want);
    let after = (0..want.len())
        .filter(|&i| bf16_rn(bf(bf16_rn(sums[i] as f32)) * exs[member_expert[i / H]].rs[2 * I + i % H]) != want[i])
        .count();
    let c = want.len() as f64;
    finish("moe_pf8_dn", want.len(), bad, &[
        ("null-differs", differs(&got, &null) as f64 / c, MIN_NULL_DIFFERS),
        ("after-rounding", after as f64 / c, MIN_AFTER_ROUNDING),
        ("rotation", differs(&want, &want_rot) as f64 / c, MIN_ROTATION),
    ]);
}

// --- CPU tests: generators, premises, discrimination ----------------------------------------------

#[test]
fn g0_cpu_exact_expert_premises() {
    // exact_sums asserts the gate, up and down premises on every row it computes.
    let ex = exact_expert(71, 3);
    let exf = values(&ex);
    let x = exact_x(800 + 64, 64);
    let mut rot = 0;
    let rs_rot = concat_rs(&[&ex.rs[..2 * I], &rotated(&ex.rs[2 * I..], H)]);
    for r in 0..4 {
        let xr: Vec<f32> = x[r * H..(r + 1) * H].iter().map(|&u| bf(u)).collect();
        let s = exact_sums(&exf, &xr);
        rot += fdiffers(&scaled(&s, &ex.rs), &scaled(&s, &rs_rot));
    }
    let f = rot as f64 / (4 * H) as f64;
    println!("moe down (exact): rotation {f:.4}");
    assert!(f >= MIN_ROTATION);
    for i in 0..NE {
        let exf = values(&exact_expert(100 + i as u32, 3));
        let x = exact_x(1000 + 64, 64);
        for r in 0..4 {
            let xr: Vec<f32> = x[r * H..(r + 1) * H].iter().map(|&u| bf(u)).collect();
            exact_sums(&exf, &xr);
        }
    }
    // moe_pf8_dn: |h| <= 15, |down| <= 15, K = INTER, so every partial sum is under 2^24.
    assert!(15 * 15 * I < 1 << 24);
    let t = int_codes();
    for v in -16..=16 {
        assert_eq!(e4m3(t[(v + 16) as usize]), v as f32);
    }
    let h: Vec<i8> = (0..8).collect();
    let o = t8_order(&h, &t);
    assert_eq!(o.iter().map(|&c| e4m3(c) as i8).collect::<Vec<_>>(), vec![0, 2, 1, 3, 4, 6, 5, 7]);
}

#[test]
fn g0_cpu_diff_premises() {
    // diff_expert asserts every code normal (fields 1..14) and eff = base x 2^k exactly.
    // (expert seed, slot, the GPU test's activation seed): the first 8 rows of the data each GPU test uses.
    for (seed, i, xseed) in [(72u32, 0usize, 900 + 64u32), (203, 3, 1100 + 64), (305, 5, 1200)] {
        let d = diff_expert(seed, i * T8_RS_FLOATS);
        assert!(d.pow2.iter().all(|&s| bf16_normal(bf16_rn(s)) && bf(bf16_rn(s)) == s));
        let cf = curved_fraction(&small_x(xseed, 8), 8, &d, i * T8_RS_FLOATS);
        println!("diff expert seed {seed}: curved fraction {cf:.4}");
        assert!(cf >= MIN_CURVED, "{cf}");
    }
}
