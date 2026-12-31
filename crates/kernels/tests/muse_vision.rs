//! The picture encoder's kernels of Muse Glimmer (kernels/muse/vision.cu).
//!
//! Position table, norm and rotary step use only steps that IEEE 754 fixes, so the CPU here computes the same bits, and all of them are compared. Attention
//! and product are held against f64: each tolerance comes from the error analysis beside it, with U = 2^-24 and B = 2^-8, the largest relative error of one rounding to BF16. Both also have cases with one
//! right answer in bits.
//!
//! Every check runs twice: on the GPU's output (ignored tests), and without a GPU on an emulation, where the right kernel must pass and each planted fault
//! must fail. Every test asserts how many values it compared.
#![cfg(dgx_muse)]

mod common;

use std::ffi::CStr;
use std::sync::Arc;
use std::time::Instant;

use common::*;
use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::muse::vision::*;
use dgx_kernels::vision::{Epilogue, gemm_grid};

const U: f64 = 1.0 / (1u64 << 24) as f64;
const B: f64 = 1.0 / 256.0;
/// A value no kernel writes, for rows that must stay untouched.
const UNTOUCHED: u16 = 0x1234;

struct Rng(u64);

impl Rng {
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32) / (1u32 << 23) as f32 - 1.0
    }
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|_| f32_to_bf16(self.unit() * scale)).collect()
    }
    /// Integers in [-max, max] as BF16 (exact for max <= 256).
    fn ints(&mut self, n: usize, max: i32) -> Vec<u16> {
        (0..n).map(|_| f32_to_bf16((self.unit() * max as f32).round())).collect()
    }
}

fn val(b: u16) -> f64 {
    bf16_to_f32(b) as f64
}
fn round(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}
fn within(what: &str, i: usize, got: f64, want: f64, tol: f64) -> Result<(), String> {
    if (got - want).abs() <= tol { Ok(()) } else { Err(format!("{what} element {i}: {got} against {want}, tolerance {tol}")) }
}
fn pass(r: Result<usize, String>) -> usize {
    r.unwrap_or_else(|e| panic!("{e}"))
}
fn same(what: &str, got: &[u16], want: &[u16]) -> usize {
    assert_eq!(got.len(), want.len(), "{what}");
    let wrong = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let first = got.iter().zip(want).position(|(a, b)| a != b);
    assert!(wrong == 0, "{what}: {wrong} of {} values differ, first {first:?}", got.len());
    got.len()
}

/// erf by its series; for |x| <= 4 the cancellation costs under 1e-8, beyond it erf is +-1 to 2e-8.
fn erf(x: f64) -> f64 {
    if x.abs() >= 4.0 {
        return x.signum();
    }
    let (mut term, mut sum) = (x, x);
    for n in 1..90 {
        term *= -x * x / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}
fn gelu(v: f64) -> f64 {
    0.5 * v * (1.0 + erf(v * std::f64::consts::FRAC_1_SQRT_2))
}
fn gelu_tanh(v: f64) -> f64 {
    0.5 * v * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v * v * v)).tanh())
}

struct Gpu {
    ctx: Arc<Context>,
    module: Arc<Module>,
    stream: Stream,
}

impl Gpu {
    fn new() -> Self {
        let (ctx, module) = setup();
        let stream = Stream::new(&ctx).unwrap();
        Self { ctx, module, stream }
    }
    fn up<T: Copy>(&self, v: &[T]) -> DeviceBuffer<T> {
        upload(&self.ctx, v)
    }
    fn launch(&self, name: &CStr, grid: (u32, u32), threads: u32, a: &mut [*mut std::ffi::c_void]) {
        let cfg = LaunchConfig { grid: (grid.0, grid.1, 1), block: (threads, 1, 1), shared_mem_bytes: 0, pdl: false };
        unsafe { self.stream.launch(&self.module.function(name).unwrap(), &cfg, a).unwrap() };
        self.stream.synchronize().unwrap();
    }
    /// What the launch leaves in a buffer of `n` values; it must not write past them.
    fn output(&self, n: usize, run: impl FnOnce(&DeviceBuffer<u16>)) -> Vec<u16> {
        let y = self.up(&vec![UNTOUCHED; n + 8]);
        run(&y);
        let mut got = y.to_vec().unwrap();
        assert!(got[n..].iter().all(|&v| v == UNTOUCHED), "wrote past the output");
        got.truncate(n);
        got
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    /// One value on the way is rounded to BF16 once more.
    Rounded,
    /// Each row is made from the next one's input.
    Shifted,
    /// Rows and columns exchanged: of the position table, or in the rotary step.
    Swapped,
    /// The position table's neighbour outside is moved to its edge.
    Edge,
    /// Epsilon 1e-6.
    Epsilon,
    /// Places of the rotary step from 0.
    FromZero,
    /// The scale of heads of 72.
    Scale,
    /// Keys of the next group.
    Group,
    /// gelu with tanh.
    Tanh,
    /// The product without its factor.
    Factor,
}

// ------------------------------------------------------------------------------------------------------------------------------------------ position table

/// Sides 32 (the table itself), smaller, larger, 1:many.
const POS_CASES: [(usize, usize); 5] = [(32, 32), (6, 10), (2, 2), (60, 46), (2, 300)];
const POS_PATCHES: usize = 1024 + 60 + 4 + 2760 + 600;

fn pos_table() -> Vec<u16> {
    Rng(3).bf16s(SIDE * SIDE * HIDDEN, 1.0)
}

/// The kernel's steps, or with `f64` in place of FP32 the formula itself: value `d` of a patch before the last rounding.
fn pos_emulated(table: &[f32], ids: &[u32], (h, w): (usize, usize), fault: Fault) -> Vec<u16> {
    let place = |i: u32, n: usize| ((i as f32 + 0.5) * SIDE as f32) / n as f32 - 0.5;
    let mut out = Vec::with_capacity(ids.len() * HIDDEN);
    for m in 0..ids.len() {
        let id = ids[if fault == Fault::Shifted { (m + 1) % ids.len() } else { m }];
        let (u, v) = (place(id & 0xffff, h), place(id >> 16, w));
        let (dr, dc) = (u - u.floor(), v - v.floor());
        let corners = corners(u.floor() as i32, v.floor() as i32, fault);
        let weight = [(1.0 - dr) * (1.0 - dc), (1.0 - dr) * dc, dr * (1.0 - dc), dr * dc];
        for d in 0..HIDDEN {
            let sum = corners.iter().zip(weight).fold(0f32, |s, (at, a)| at.map_or(s, |at| a.mul_add(table[at * HIDDEN + d], s)));
            out.push(f32_to_bf16(if fault == Fault::Rounded { round(sum * 1.5) / 1.5 } else { sum }));
        }
    }
    out
}

fn corners(r: i32, c: i32, fault: Fault) -> [Option<usize>; 4] {
    std::array::from_fn(|k| {
        let (mut rk, mut ck) = (r + (k as i32 >> 1), c + (k as i32 & 1));
        if fault == Fault::Edge {
            (rk, ck) = (rk.clamp(0, 31), ck.clamp(0, 31));
        }
        if fault == Fault::Swapped {
            (rk, ck) = (ck, rk);
        }
        ((0..32).contains(&rk) && (0..32).contains(&ck)).then(|| (rk * 32 + ck) as usize)
    })
}

/// Against the formula in f64. Each place is within 3 U (|u| + 1) of its value, so each weight within 8 U (34); four products and sums add 5 U each, then one
/// rounding: |got - want| <= d + B (|want| + d) with d = 300 U sum |e|. Near a whole place the floor may differ; the formula is continuous there.
fn pos_check(table: &[f32], ids: &[u32], (h, w): (usize, usize), got: &[u16]) -> Result<usize, String> {
    for (m, &id) in ids.iter().enumerate() {
        let place = |i: u32, n: usize| (i as f64 + 0.5) * SIDE as f64 / n as f64 - 0.5;
        let (u, v) = (place(id & 0xffff, h), place(id >> 16, w));
        let (dr, dc) = (u - u.floor(), v - v.floor());
        let at = corners(u.floor() as i32, v.floor() as i32, Fault::None);
        let weight = [(1.0 - dr) * (1.0 - dc), (1.0 - dr) * dc, dr * (1.0 - dc), dr * dc];
        for d in 0..HIDDEN {
            let e: [f64; 4] = std::array::from_fn(|k| at[k].map_or(0.0, |a| table[a * HIDDEN + d] as f64));
            let want: f64 = (0..4).map(|k| weight[k] * e[k]).sum();
            let t = 300.0 * U * 4.0;
            within("place", m * HIDDEN + d, val(got[m * HIDDEN + d]), want, t + B * (want.abs() + t))?;
        }
    }
    Ok(ids.len())
}

#[test]
fn the_position_checks_pass_the_emulation_and_fail_each_fault() {
    let table: Vec<f32> = pos_table().iter().map(|&v| bf16_to_f32(v)).collect();
    let mut patches = 0;
    for hw in POS_CASES {
        let ids = Order::new(hw.0, hw.1).ids;
        let right = pos_emulated(&table, &ids, hw, Fault::None);
        patches += pass(pos_check(&table, &ids, hw, &right));
        for f in [Fault::Shifted, Fault::Swapped, Fault::Edge, Fault::Rounded] {
            let wrong = pos_emulated(&table, &ids, hw, f);
            // Up to 32 patches a side, no neighbour outside the table has a weight.
            let inside = f == Fault::Edge && hw.0 <= SIDE && hw.1 <= SIDE;
            assert_eq!(wrong == right, inside, "{hw:?} {f:?}: bits");
            if f != Fault::Rounded && !inside {
                assert!(pos_check(&table, &ids, hw, &wrong).is_err(), "{hw:?} {f:?} passes");
            }
        }
        if hw == (32, 32) {
            let at = |m: usize| ((ids[m] & 0xffff) * 32 + (ids[m] >> 16)) as usize;
            assert!((0..1024).all(|m| (0..HIDDEN).all(|d| bf16_to_f32(right[m * HIDDEN + d]) == table[at(m) * HIDDEN + d])));
        }
    }
    assert_eq!(patches, POS_PATCHES);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn the_position_table_has_the_emulations_bits() {
    let g = Gpu::new();
    let bits = pos_table();
    let (table, dt) = (bits.iter().map(|&v| bf16_to_f32(v)).collect::<Vec<_>>(), g.up(&bits));
    let mut values = 0;
    for (h, w) in POS_CASES {
        let ids = Order::new(h, w).ids;
        let (di, n) = (g.up(&ids), ids.len() * HIDDEN);
        let got = g.output(n, |y| {
            let (t, i, y) = (dt.device_ptr(), di.device_ptr(), y.device_ptr());
            g.launch(POS, (elem_grid(n), 1), THREADS, &mut args![t, i, ids.len() as i32, h as i32, w as i32, y]);
        });
        values += same(&format!("place {h} x {w}"), &got, &pos_emulated(&table, &ids, (h, w), Fault::None));
    }
    println!("P2 position table: {values} values, 0 differ");
    assert_eq!(values, POS_PATCHES * HIDDEN);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------- norm

const NORM_ROWS: usize = 13;

struct NormCase {
    x: Vec<u16>,
    w: Vec<u16>,
    b: Vec<u16>,
    to: Vec<i32>,
}

/// Rows of rising size and mean. Row 12 has a variance of about 1e-5, so that epsilon counts as much as the row itself.
fn norm_case() -> NormCase {
    let mut rng = Rng(2);
    let x = (0..NORM_ROWS * HIDDEN)
        .map(|i| match i / HIDDEN {
            12 => f32_to_bf16(rng.unit() * 0.0055),
            r => f32_to_bf16(rng.unit() * 0.25 * (r + 1) as f32 + (r as f32 - 6.0)),
        })
        .collect();
    NormCase { x, w: rng.bf16s(HIDDEN, 2.0), b: rng.bf16s(HIDDEN, 1.0), to: (0..NORM_ROWS).map(|r| (r * 5 % NORM_ROWS) as i32).collect() }
}

fn norm_emulated(c: &NormCase, fault: Fault) -> Vec<u16> {
    let butterfly = |mut v: [f32; 32]| {
        for o in [16, 8, 4, 2, 1] {
            v = std::array::from_fn(|l| v[l] + v[l ^ o]);
        }
        v[0]
    };
    let lane = |l: usize| (0..HIDDEN / 128).flat_map(move |j| (0..4).map(move |i| 128 * j + 4 * l + i));
    let mut out = vec![0u16; NORM_ROWS * HIDDEN];
    for r in 0..NORM_ROWS {
        let from = if fault == Fault::Shifted { (r + 1) % NORM_ROWS } else { r };
        let row: Vec<f32> = c.x[from * HIDDEN..][..HIDDEN].iter().map(|&v| bf16_to_f32(v)).collect();
        let mean = butterfly(std::array::from_fn(|l| lane(l).fold(0f32, |a, k| a + row[k]))) / HIDDEN as f32;
        let var = butterfly(std::array::from_fn(|l| lane(l).fold(0f32, |a, k| (row[k] - mean).mul_add(row[k] - mean, a))));
        let inv = 1.0 / (var / HIDDEN as f32 + if fault == Fault::Epsilon { 1e-6 } else { 1e-5 }).sqrt();
        for k in 0..HIDDEN {
            let v = (row[k] - mean) * inv;
            let v = if fault == Fault::Rounded { round(v) } else { v };
            out[c.to[r] as usize * HIDDEN + k] = f32_to_bf16(v.mul_add(bf16_to_f32(c.w[k]), bf16_to_f32(c.b[k])));
        }
    }
    out
}

/// d = 1536. The FP32 mean is within dm = U sum |x| of the true one. With v = x - mean, the variance's relative error is at most (d + 4) U + dm^2 / var, the
/// root and the quotient add 2 U, so r is within rel = (d + 8) U + dm^2 / var. Then y = v r w + b is within |w| r dm + |v r w| (rel + 4 U) + U (|v r w| + |b|)
/// before the rounding to BF16.
fn norm_check(c: &NormCase, got: &[u16]) -> Result<usize, String> {
    let d = HIDDEN as f64;
    for r in 0..NORM_ROWS {
        let row = &c.x[r * HIDDEN..][..HIDDEN];
        let mean = row.iter().map(|&v| val(v)).sum::<f64>() / d;
        let var = row.iter().map(|&v| (val(v) - mean).powi(2)).sum::<f64>() / d;
        let inv = 1.0 / (var + 1e-5).sqrt();
        let dm = U * row.iter().map(|&v| val(v).abs()).sum::<f64>();
        let rel = (d + 8.0) * U + dm * dm / var;
        for i in 0..HIDDEN {
            let t = (val(row[i]) - mean) * inv * val(c.w[i]);
            let want = t + val(c.b[i]);
            let e = val(c.w[i]).abs() * inv * dm + t.abs() * (rel + 4.0 * U) + U * (t.abs() + val(c.b[i]).abs());
            let at = c.to[r] as usize * HIDDEN + i;
            within(&format!("norm row {r}"), at, val(got[at]), want, e + B * (want.abs() + e))?;
        }
    }
    Ok(NORM_ROWS)
}

#[test]
fn the_norm_checks_pass_the_emulation_and_fail_each_fault() {
    let c = norm_case();
    let right = norm_emulated(&c, Fault::None);
    assert_eq!(pass(norm_check(&c, &right)), NORM_ROWS);
    for f in [Fault::Shifted, Fault::Epsilon, Fault::Rounded] {
        let wrong = norm_emulated(&c, f);
        let r = norm_check(&c, &wrong);
        println!("norm {f:?}: {r:?}");
        assert!(r.is_err() && wrong != right, "norm {f:?} passes");
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn the_norm_has_the_emulations_bits() {
    let g = Gpu::new();
    let mut c = norm_case();
    let (x, w, b) = (g.up(&c.x), g.up(&c.w), g.up(&c.b));
    let mut values = 0;
    for listed in [true, false] {
        let to = g.up(&c.to);
        let got = g.output(NORM_ROWS * HIDDEN, |y| {
            let (x, w, b, to, y) = (x.device_ptr(), w.device_ptr(), b.device_ptr(), if listed { to.device_ptr() } else { 0 }, y.device_ptr());
            g.launch(NORM, (norm_grid(NORM_ROWS), 1), THREADS, &mut args![x, w, b, to, NORM_ROWS as i32, y]);
        });
        if !listed {
            c.to = (0..NORM_ROWS as i32).collect();
        }
        values += same(&format!("norm, listed {listed}"), &got, &norm_emulated(&c, Fault::None));
    }
    println!("P2 norm: {values} values, 0 differ");
    assert_eq!(values, 2 * NORM_ROWS * HIDDEN);
}

// --------------------------------------------------------------------------------------------------------------------------------------------- rotary step

const TURN_HW: (usize, usize) = (34, 36);

fn turn_emulated(qkv: &[u16], ids: &[u32], turn: &[[f32; 2]], fault: Fault) -> Vec<u16> {
    let mut out = qkv.to_vec();
    for (m, &id) in ids.iter().enumerate() {
        let (row, col) = ((id & 0xffff) as usize, (id >> 16) as usize);
        for head in 0..2 * HEADS {
            for n in 0..HEAD_DIM / 2 {
                let first = n < FREQS;
                let p = if first != (fault == Fault::Swapped) { col } else { row };
                let [c, s] = match fault {
                    Fault::FromZero if p == 0 => [1.0, 0.0],
                    Fault::FromZero => turn[(p - 1) * FREQS + n % FREQS],
                    _ => turn[p * FREQS + n % FREQS],
                };
                let i = m * QKV + head * HEAD_DIM + n;
                let (a, b) = (bf16_to_f32(qkv[i]), bf16_to_f32(qkv[i + HEAD_DIM / 2]));
                out[i] = f32_to_bf16(a.mul_add(c, -(b * s)));
                out[i + HEAD_DIM / 2] = f32_to_bf16(b.mul_add(c, a * s));
            }
        }
    }
    out
}

fn turn_case() -> (Vec<u16>, Vec<u32>, Vec<[f32; 2]>) {
    let ids = Order::new(TURN_HW.0, TURN_HW.1).ids;
    (Rng(4).bf16s(ids.len() * QKV, 2.0), ids, turn_table(TURN_HW.0.max(TURN_HW.1)))
}

/// Against f64: an angle's functions are the nearest FP32, two products and a sum add 3 U, then one rounding.
#[test]
fn the_rotary_emulation_is_the_formula_and_each_fault_differs() {
    let (qkv, ids, turn) = turn_case();
    let right = turn_emulated(&qkv, &ids, &turn, Fault::None);
    let mut values = 0;
    for (m, &id) in ids.iter().enumerate().step_by(7) {
        for head in 0..2 * HEADS {
            for n in 0..HEAD_DIM / 2 {
                let p = if n < FREQS { id >> 16 } else { id & 0xffff } as f64 + 1.0;
                let (s, c) = (p * 10000f64.powf(-((2 * (n % FREQS)) as f64) / 48.0)).sin_cos();
                let i = m * QKV + head * HEAD_DIM + n;
                let (a, b) = (val(qkv[i]), val(qkv[i + 48]));
                let e = 4.0 * U * (a.abs() + b.abs());
                for (at, want) in [(i, a * c - b * s), (i + 48, b * c + a * s)] {
                    pass(within("turn", at, val(right[at]), want, e + B * (want.abs() + e)).map(|_| 1));
                    values += 1;
                }
            }
        }
        assert_eq!(right[m * QKV + 2 * HIDDEN..][..HIDDEN], qkv[m * QKV + 2 * HIDDEN..][..HIDDEN], "the values do not turn");
    }
    assert_eq!(values, ids.len().div_ceil(7) * 2 * HIDDEN);
    for f in [Fault::Swapped, Fault::FromZero] {
        let wrong = turn_emulated(&qkv, &ids, &turn, f).iter().zip(&right).filter(|(a, b)| a != b).count();
        assert!(wrong > right.len() / 4, "{f:?}: only {wrong} values differ");
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn the_rotary_step_has_the_emulations_bits() {
    let g = Gpu::new();
    let (qkv, ids, turn) = turn_case();
    let (dq, di, dt) = (g.up(&qkv), g.up(&ids), g.up(&turn));
    let (q, i, t) = (dq.device_ptr(), di.device_ptr(), dt.device_ptr());
    g.launch(TURN, (elem_grid(ids.len() * HIDDEN), 1), THREADS, &mut args![q, i, t, ids.len() as i32]);
    let values = same("turn", &dq.to_vec().unwrap(), &turn_emulated(&qkv, &ids, &turn, Fault::None));
    println!("P2 rotary step: {values} values, 0 differ");
    assert_eq!(values, 34 * 36 * QKV);
}

// ----------------------------------------------------------------------------------------------------------------------------------------------- attention

/// Groups of 4, 64, 68 and 200 rows, one behind the other, as the windows of a picture stand.
const GROUPS: [(usize, usize); 4] = [(0, 4), (4, 64), (68, 68), (136, 200)];
const ATTEND_ROWS: usize = 336;

fn attend_case() -> Vec<u16> {
    Rng(5).bf16s(ATTEND_ROWS * QKV, 2.0)
}

/// One right answer in bits: every key is zero, so every weight is exactly 1, and the values are integers. Each output is sum v * (1 / n), rounded once.
fn attend_exact_case() -> Vec<u16> {
    let mut qkv = Rng(15).ints(ATTEND_ROWS * QKV, 63);
    qkv.chunks_exact_mut(QKV).for_each(|row| row[HIDDEN..2 * HIDDEN].fill(0));
    qkv
}

/// Head `head` of q (`which` 0), k (1) or v (2) of row `r`.
fn head_of(qkv: &[u16], r: usize, which: usize, head: usize) -> &[u16] {
    &qkv[r * QKV + which * HIDDEN + head * HEAD_DIM..][..HEAD_DIM]
}

/// For one query, with p the true weights and A = sum p |v|: a score is an FP32 sum of 96 products times a constant, less the maximum, so its error is at most
/// 98 U sum |q k| / sqrt(96) + 4 U |score|, and expf adds 2 units. Call a weight's relative error rho. Each later block of keys multiplies both sums by expf of
/// the maximum's step: 8 U a block. Both sums add n terms (n U each), and the weights in P v are rounded to BF16 (B). So o / l is within
/// t = (B + 2 rho + (2 n + 8 blocks + 8) U) A of the true value; then the rounding to BF16.
fn attend_check(qkv: &[u16], got: &[u16]) -> Result<usize, String> {
    for (first, n) in GROUPS {
        for (row, head) in (first..first + n).flat_map(|r| (0..HEADS).map(move |h| (r, h))) {
            let q = head_of(qkv, row, 0, head);
            let (mut scores, mut mag) = (vec![0f64; n], 0f64);
            for (j, s) in scores.iter_mut().enumerate() {
                let k = head_of(qkv, first + j, 1, head);
                let (dot, abs) = q.iter().zip(k).fold((0f64, 0f64), |(d, a), (&x, &y)| (d + val(x) * val(y), a + (val(x) * val(y)).abs()));
                *s = dot / 96f64.sqrt();
                mag = mag.max(abs / 96f64.sqrt());
            }
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let largest = scores.iter().fold(0f64, |m, s| m.max(s.abs()));
            let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
            let sum: f64 = weights.iter().sum();
            let rho = 98.0 * U * mag + 4.0 * U * largest + 4.0 * U;
            let rel = B + 2.0 * rho + (2 * n + 8 * n.div_ceil(64) + 8) as f64 * U;
            for c in 0..HEAD_DIM {
                let (want, a) = weights.iter().enumerate().fold((0f64, 0f64), |(w, a), (j, p)| {
                    let v = p / sum * val(head_of(qkv, first + j, 2, head)[c]);
                    (w + v, a + v.abs())
                });
                let t = rel * a + 1e-30;
                let i = row * HIDDEN + head * HEAD_DIM + c;
                within(&format!("attention, group of {n}"), i, val(got[i]), want, t + B * (want.abs() + t))?;
            }
        }
    }
    Ok(ATTEND_ROWS)
}

fn attend_emulated(qkv: &[u16], fault: Fault) -> Vec<u16> {
    let mut out = vec![0u16; ATTEND_ROWS * HIDDEN];
    let scale = if fault == Fault::Scale { 0.117_851_13_f32 } else { 0.102_062_07 };
    for (g, (first, n)) in GROUPS.into_iter().enumerate() {
        let (kfirst, n) = if fault == Fault::Group { GROUPS[(g + 1) % 4] } else { (first, n) };
        for (row, head) in (first..first + GROUPS[g].1).flat_map(|r| (0..HEADS).map(move |h| (r, h))) {
            let from = if fault == Fault::Shifted { first + (row - first + 1) % GROUPS[g].1 } else { row };
            let q: Vec<f32> = head_of(qkv, from, 0, head).iter().map(|&v| bf16_to_f32(v)).collect();
            let (mut m, mut l, mut o) = (f32::NEG_INFINITY, 0f32, [0f32; HEAD_DIM]);
            for b in (0..n).step_by(64) {
                let keys = kfirst + b..kfirst + (b + 64).min(n);
                let scores: Vec<f32> =
                    keys.clone().map(|j| q.iter().zip(head_of(qkv, j, 1, head)).fold(0f32, |a, (&x, &y)| a + x * bf16_to_f32(y)) * scale).collect();
                let top = scores.iter().copied().fold(m, f32::max);
                let alpha = (m - top).exp();
                m = top;
                let p: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
                l = l * alpha + p.iter().sum::<f32>();
                o.iter_mut().for_each(|v| *v *= alpha);
                for (j, &p) in keys.zip(&p) {
                    o.iter_mut().zip(head_of(qkv, j, 2, head)).for_each(|(o, &v)| *o += round(p) * bf16_to_f32(v));
                }
            }
            let inv = 1.0 / l;
            for c in 0..HEAD_DIM {
                out[row * HIDDEN + head * HEAD_DIM + c] = f32_to_bf16((if fault == Fault::Rounded { round(o[c]) } else { o[c] }) * inv);
            }
        }
    }
    out
}

#[test]
fn the_attention_checks_pass_the_emulation_and_fail_each_fault() {
    let (c, exact) = (attend_case(), attend_exact_case());
    assert_eq!(pass(attend_check(&c, &attend_emulated(&c, Fault::None))), ATTEND_ROWS);
    for f in [Fault::Shifted, Fault::Scale, Fault::Group] {
        let r = attend_check(&c, &attend_emulated(&c, f));
        println!("attention {f:?}: {r:?}");
        assert!(r.is_err(), "attention {f:?} passes");
    }
    // One more rounding hides in the tolerance; the exact case shows it.
    let right = attend_emulated(&exact, Fault::None);
    assert_eq!(pass(attend_check(&exact, &right)), ATTEND_ROWS);
    for f in [Fault::Rounded, Fault::Group] {
        assert_ne!(right, attend_emulated(&exact, f), "{f:?}");
    }
}

fn attend(g: &Gpu, qkv: &DeviceBuffer<u16>, tiles: &[[i32; 4]], y: &DeviceBuffer<u16>) {
    let t = g.up(tiles);
    let (q, t, y) = (qkv.device_ptr(), t.device_ptr(), y.device_ptr());
    g.launch(ATTEND, (tiles.len() as u32, HEADS as u32), ATTEND_THREADS, &mut args![q, t, y]);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn the_attention_matches_the_formula() {
    let g = Gpu::new();
    let all = tiles(&GROUPS);
    let (c, exact) = (attend_case(), attend_exact_case());
    let (dc, de) = (g.up(&c), g.up(&exact));
    let got = g.output(ATTEND_ROWS * HIDDEN, |y| attend(&g, &dc, &all, y));
    let rows = pass(attend_check(&c, &got));
    let bits = same("attention, exact case", &g.output(ATTEND_ROWS * HIDDEN, |y| attend(&g, &de, &all, y)), &attend_emulated(&exact, Fault::None));
    // Two launches with a part of the tiles each give the same bits as one: a large picture's layer is cut this way.
    let parts = same("attention in parts", &g.output(ATTEND_ROWS * HIDDEN, |y| all.chunks(3).for_each(|t| attend(&g, &dc, t, y))), &got);
    println!("P2 attention: {rows} rows within the limit, {bits} exact values and {parts} in parts, 0 differ");
    assert_eq!((rows, bits, parts), (ATTEND_ROWS, ATTEND_ROWS * HIDDEN, ATTEND_ROWS * HIDDEN));
}

// ------------------------------------------------------------------------------------------------------------------------------------------------- product

struct GemmCase {
    size: (usize, usize, usize),
    x: Vec<u16>,
    w: Vec<u16>,
    bias: Option<Vec<u16>>,
    res: Vec<u16>,
    factor: f32,
    mode: Epilogue,
}

/// The encoder's own widths, with few rows and outputs that are no multiple of a tile.
fn gemm_cases() -> Vec<GemmCase> {
    let mut rng = Rng(1);
    [
        ((131, 1176, 90), false, 1.0, Epilogue::Add),
        ((5, 1536, 130), true, 1.0, Epilogue::Plain),
        ((130, 1536, 66), true, 0.0137, Epilogue::Gelu),
        ((3, 8960, 70), true, 1.0, Epilogue::Add),
        ((6, 6144, 65), false, 1.0, Epilogue::Gelu),
        ((2, 4096, 66), false, 1.0, Epilogue::Plain),
    ]
    .into_iter()
    .map(|(size, bias, factor, mode)| {
        let (m, k, n) = size;
        let x = rng.bf16s(m * k, 1.0);
        let w = rng.bf16s(n * k, 1.5 / (k as f32).sqrt() / factor);
        GemmCase { size, x, w, bias: bias.then(|| rng.bf16s(n, 0.5)), res: rng.bf16s(m * n, 2.0), factor, mode }
    })
    .collect()
}

/// One input of 1 and one weight each: h is the weight itself, for 1,152 BF16 values from -4 to 4. So nothing hides the function: gelu with tanh is up to a
/// tenth too small there.
fn gelu_case() -> GemmCase {
    let mut x = vec![0u16; 8];
    x[0] = f32_to_bf16(1.0);
    let w = (0..1152).flat_map(|i| std::iter::once(f32_to_bf16((i as f32 - 575.5) / 144.0)).chain([0; 7])).collect();
    GemmCase { size: (1, 8, 1152), x, w, bias: None, res: vec![0; 1152], factor: 1.0, mode: Epilogue::Gelu }
}

/// Integers and a factor of 1/4: sums, factor and bias are exact in FP32 in any order.
fn exact_cases() -> Vec<GemmCase> {
    let mut rng = Rng(11);
    [((131, 168, 90), 63, Epilogue::Add), ((5, 8960, 66), 31, Epilogue::Plain)]
        .into_iter()
        .map(|((m, k, n), max, mode)| GemmCase {
            size: (m, k, n),
            x: rng.ints(m * k, max),
            w: rng.ints(n * k, max),
            bias: Some(rng.ints(n, 100)),
            res: rng.ints(m * n, 100),
            factor: 0.25,
            mode,
        })
        .collect()
}

fn gemm_emulated(c: &GemmCase, fault: Fault) -> Vec<u16> {
    let (m, k, n) = c.size;
    let factor = if fault == Fault::Factor { 1.0 } else { c.factor };
    (0..m * n)
        .map(|i| {
            let (r, col) = (if fault == Fault::Shifted { (i / n + 1) % m } else { i / n }, i % n);
            let s = c.x[r * k..][..k].iter().zip(&c.w[col * k..][..k]).fold(0f32, |s, (&x, &w)| s + bf16_to_f32(x) * bf16_to_f32(w));
            let s = if fault == Fault::Rounded { round(s) } else { s };
            let h = round(s * factor + c.bias.as_ref().map_or(0.0, |b| bf16_to_f32(b[col])));
            f32_to_bf16(match c.mode {
                Epilogue::Add => bf16_to_f32(c.res[i]) + h,
                Epilogue::Gelu if fault == Fault::Tanh => gelu_tanh(h as f64) as f32,
                Epilogue::Gelu => 0.5 * h * (1.0 + erf((h * std::f32::consts::FRAC_1_SQRT_2) as f64) as f32),
                _ => h,
            })
        })
        .collect()
}

/// The FP32 sum of K exact products in any order is within K U sum |x w| of the true sum; factor and bias add 2 U of the parts. Call that a. h = bf16 of it
/// is within e = a + B (|s| + a) of s. Plain: e. Add: e and one more rounding. GELU: |f'| <= 1.13, the FP32 evaluation is within 32 U (|h| + 1)^2, then one
/// more rounding.
fn gemm_check(c: &GemmCase, got: &[u16]) -> Result<usize, String> {
    let (m, k, n) = c.size;
    for i in 0..m * n {
        let (r, col) = (i / n, i % n);
        let bias = c.bias.as_ref().map_or(0.0, |b| val(b[col]));
        let (s, mag) = c.x[r * k..][..k].iter().zip(&c.w[col * k..][..k]).fold((0f64, 0f64), |(s, a), (&x, &w)| (s + val(x) * val(w), a + (val(x) * val(w)).abs()));
        let (s, mag) = (s * c.factor as f64 + bias, mag * c.factor as f64 + bias.abs());
        let a = (k + 2) as f64 * U * mag;
        let e = a + B * (s.abs() + a);
        let (want, tol) = match c.mode {
            Epilogue::Add => (val(c.res[i]) + s, e + (B + U) * ((val(c.res[i]) + s).abs() + e)),
            Epilogue::Gelu => {
                let d = 1.13 * e + 32.0 * U * (s.abs() + e + 1.0).powi(2);
                (gelu(s), d + B * (gelu(s).abs() + d))
            }
            _ => (s, e),
        };
        within(&format!("{:?} {:?}", c.mode, c.size), i, val(got[i]), want, tol)?;
    }
    Ok(m * n)
}

/// For [`gelu_case`], where h is exact: f in FP32 is within 8 U (|h| + 1), then one rounding.
fn gelu_check(c: &GemmCase, got: &[u16]) -> Result<usize, String> {
    for (i, &g) in got.iter().enumerate() {
        let h = val(c.w[8 * i]);
        let d = 8.0 * U * (h.abs() + 1.0);
        within("gelu", i, val(g), gelu(h), d + B * (gelu(h).abs() + d))?;
    }
    Ok(got.len())
}

const GEMM_VALUES: usize = 131 * 90 + 5 * 130 + 130 * 66 + 3 * 70 + 6 * 65 + 2 * 66;
const EXACT_VALUES: usize = 131 * 90 + 5 * 66;

#[test]
fn the_product_checks_pass_the_emulation_and_fail_each_fault() {
    let mut values = 0;
    for c in &gemm_cases() {
        values += pass(gemm_check(c, &gemm_emulated(c, Fault::None)));
        assert!(gemm_check(c, &gemm_emulated(c, Fault::Shifted)).is_err(), "{:?}: the next row passes", c.size);
        if c.factor != 1.0 {
            assert!(gemm_check(c, &gemm_emulated(c, Fault::Factor)).is_err(), "{:?}: no factor passes", c.size);
        }
    }
    assert_eq!(values, GEMM_VALUES);
    let c = gelu_case();
    assert_eq!(pass(gelu_check(&c, &gemm_emulated(&c, Fault::None))), 1152);
    let r = gelu_check(&c, &gemm_emulated(&c, Fault::Tanh));
    println!("gelu with tanh: {r:?}");
    assert!(r.is_err(), "gelu with tanh passes");
    for c in &exact_cases() {
        assert!(c.size.1 * 63 * 63 < 1 << 24 || c.size.1 * 31 * 31 < 1 << 24);
        let right = gemm_emulated(c, Fault::None);
        pass(gemm_check(c, &right));
        for f in [Fault::Rounded, Fault::Shifted, Fault::Factor] {
            assert_ne!(right, gemm_emulated(c, f), "{:?} {f:?}", c.size);
        }
    }
}

fn gemm(g: &Gpu, c: &GemmCase) -> Vec<u16> {
    let (m, k, n) = c.size;
    let (x, w, res, bias) = (g.up(&c.x), g.up(&c.w), g.up(&c.res), c.bias.as_ref().map(|b| g.up(b)));
    g.output(m * n, |y| {
        let (x, w, b, r, y) = (x.device_ptr(), w.device_ptr(), bias.as_ref().map_or(0, |b| b.device_ptr()), res.device_ptr(), y.device_ptr());
        g.launch(GEMM, gemm_grid(m, n), THREADS, &mut args![x, w, b, r, y, m as i32, k as i32, n as i32, c.mode as i32, c.factor]);
    })
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn the_product_matches_the_formula() {
    let g = Gpu::new();
    let close: usize = gemm_cases().iter().map(|c| pass(gemm_check(c, &gemm(&g, c)))).sum();
    let c = gelu_case();
    let function = pass(gelu_check(&c, &gemm(&g, &c)));
    let bits: usize = exact_cases().iter().map(|c| same(&format!("product {:?}", c.size), &gemm(&g, c), &gemm_emulated(c, Fault::None))).sum();
    println!("P2 product: {close} values within the limit, {function} of gelu alone, {bits} exact values, 0 differ");
    assert_eq!((close, function, bits), (GEMM_VALUES, 1152, EXACT_VALUES));
}

// --------------------------------------------------------------------------------------------------------------------------------------------------- times

/// A reading: each kernel at the sizes of a picture of 8,192 patches (64 x 128), and the attention of one window layer and of one whole-picture layer. The
/// first launch of each kernel loads its code and does not count.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn times_of_a_layer() {
    let g = Gpu::new();
    let (h, w) = (64usize, 128usize);
    let (m, o) = (h * w, Order::new(h, w));
    let qkv = g.up(&Rng(9).bf16s(m * QKV, 1.0));
    let (x, y) = (g.up(&Rng(8).bf16s(m * 8960, 0.01)), g.up(&vec![0u16; m * 8960]));
    let weights = g.up(&Rng(7).bf16s(8960 * HIDDEN, 0.01));
    let (ids, turn) = (g.up(&o.ids), g.up(&turn_table(w)));
    let line = |what: &str, tflop: f64, run: &dyn Fn()| {
        run();
        let mut ms: Vec<f64> = (0..7).map(|_| { let t = Instant::now(); run(); t.elapsed().as_secs_f64() * 1e3 }).collect();
        ms.sort_by(f64::total_cmp);
        println!("P2 time, {m} patches: {what}: median {:.3} ms, {:.3} to {:.3}, {:.1} TFLOP/s", ms[3], ms[0], ms[6], tflop / ms[3] * 1e3);
        ms[3]
    };
    let (px, py, pw, pq, pi, pt) = (x.device_ptr(), y.device_ptr(), weights.device_ptr(), qkv.device_ptr(), ids.device_ptr(), turn.device_ptr());
    let rows = m as i32;
    let norm = line("norm", 0.0, &|| g.launch(NORM, (norm_grid(m), 1), THREADS, &mut args![px, pw, pw, 0u64, rows, py]));
    let turned = line("rotary step", 0.0, &|| g.launch(TURN, (elem_grid(m * HIDDEN), 1), THREADS, &mut args![pq, pi, pt, rows]));
    let product = |what: &str, k: usize, n: usize, mode: Epilogue| {
        line(what, (2 * m * k * n) as f64 / 1e12, &|| {
            g.launch(GEMM, gemm_grid(m, n), THREADS, &mut args![px, pw, pw, py, py, rows, k as i32, n as i32, mode as i32, 1f32])
        })
    };
    let qkv3 = product("product to q, k, v", HIDDEN, QKV, Epilogue::Plain);
    let proj = product("product behind the attention", HIDDEN, HIDDEN, Epilogue::Add);
    let fc1 = product("first product of the MLP", HIDDEN, 8960, Epilogue::Gelu);
    let fc2 = product("second product of the MLP", 8960, HIDDEN, Epilogue::Add);
    let attention = |what: &str, groups: &[(usize, usize)]| {
        let t = tiles(groups);
        let pairs: usize = groups.iter().map(|g| g.1 * g.1).sum();
        line(what, (4 * pairs * HIDDEN) as f64 / 1e12, &|| attend(&g, &qkv, &t, &y))
    };
    let windows = attention("attention in windows", &o.windows);
    let whole = attention("attention over the picture", &[(0, m)]);
    let rest = 2.0 * norm + turned + qkv3 + proj + fc1 + fc2;
    println!("P2 time, {m} patches: window layer {:.2} ms, whole-picture layer {:.2} ms, 50 layers {:.0} ms", rest + windows, rest + whole, 50.0 * rest + 37.0 * windows + 13.0 * whole);
}
