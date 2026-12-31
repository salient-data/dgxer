//! Gate G5 for the matrix products of long prompts (kernels/muse/prompt.cu): `muse_gemm16`, `muse_quant`, `muse_gemm4` and its SwiGLU form. The rules
//! stand in this file.
//!
//! `the_kernels` judges the GPU. `the_judgement_without_a_gpu` puts emulated kernels through the same functions, on the same numbers. The other tests
//! show that each named fault is seen, and that our quantizer is vLLM's.
#![cfg(dgx_muse)]

mod common;
#[path = "common/muse_matrix.rs"]
mod muse_matrix;
#[path = "common/muse_pack.rs"]
mod muse_pack;
#[path = "common/muse_run.rs"]
mod muse_run;

use std::ffi::CStr;
use std::time::Instant;

use common::*;
use dgx_gpu::{DeviceBuffer, Event, args};
use dgx_kernels::muse::*;
use muse_matrix::*;
use muse_pack::Pack;
use muse_run::*;

const SEED: u64 = 0x6d75_7365_3563_0001;
/// Rows of a recorded case.
const M: usize = 64;
/// The limit's two numbers for a step of 64 products of two NVFP4 values.
const BC4: f64 = 132.0;
const BP4: f64 = 6.1;
/// A largest error above this share of L means: stop and ask.
const ASK: f64 = 0.02;
const MLP_IN: (&str, usize, usize) = ("mlp.in", 2 * dgx_shapes::MLP, dgx_shapes::HIDDEN);
const MLP_OUT: (&str, usize, usize) = ("mlp.out", dgx_shapes::HIDDEN, dgx_shapes::MLP);
const ATTN_IN: (&str, usize, usize) = ("attn.in", 2 * (dgx_shapes::NQ + dgx_shapes::NKV) * dgx_shapes::HEAD_DIM, dgx_shapes::HIDDEN);
const ATTN_OUT: (&str, usize, usize) = ("attn.out", dgx_shapes::HIDDEN, dgx_shapes::NQ * dgx_shapes::HEAD_DIM);
const CASES: [&str; 7] = ["L0", "L3", "L31", "L51", "s1", "s2", "s3"];
const PROMPT_COUNTS: [usize; 14] = [1, 2, 7, 8, 16, 33, 63, 64, 65, 127, 128, 129, 4095, 4096];

// ------------------------------------------------------------------------------------------------------------ the quantizer

/// Rows of activations in NVFP4, each with its own scale.
#[derive(Clone)]
struct Quant {
    n: usize,
    /// [rows]
    scale: Vec<f32>,
    /// [rows][n / 16], E4M3 bytes
    blocks: Vec<u8>,
    /// [rows][n], E2M1 codes with the sign at bit 3
    codes: Vec<u8>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum QuantFault {
    None,
    OneDivision,
    DivideBySix,
    ScaleCutOff,
    CodeTiesUp,
    NeighboursBlock,
    StaticScale,
}
const QUANT_FAULTS: [QuantFault; 6] =
    [QuantFault::OneDivision, QuantFault::DivideBySix, QuantFault::ScaleCutOff, QuantFault::CodeTiesUp, QuantFault::NeighboursBlock, QuantFault::StaticScale];

/// The nearest E4M3 code of 0 <= v <= 448, ties to the even code. `down`: the next lower one instead.
fn e4m3(v: f32, down: bool) -> u8 {
    let (mut lo, mut hi) = (0u8, 0x7e);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fp8_to_f32(mid) <= v { lo = mid } else { hi = mid - 1 }
    }
    if lo == 0x7e || down {
        return lo;
    }
    let (a, b) = (v as f64 - fp8_to_f32(lo) as f64, fp8_to_f32(lo + 1) as f64 - v as f64);
    if a < b || (a == b && lo & 1 == 0) { lo } else { lo + 1 }
}

/// The nearest E2M1 code, ties to the even one. A negative value that becomes 0 gets the plain 0; the kernel may give -0, which is the same number.
fn e2m1(v: f32, ties_up: bool) -> u8 {
    let a = v.abs();
    // (the border below code i + 1, whether the border itself belongs to code i + 1)
    const EDGE: [(f32, bool); 7] = [(0.25, false), (0.75, true), (1.25, false), (1.75, true), (2.5, false), (3.5, true), (5.0, false)];
    let code = EDGE.iter().filter(|(e, up)| a > *e || (a == *e && (*up || ties_up))).count() as u8;
    if v < 0.0 && code > 0 { code | 8 } else { code }
}

fn e2m1_value(code: u8) -> f32 {
    let v = E2M1[(code & 7) as usize];
    if code & 8 != 0 && v != 0.0 { -v } else { v }
}

/// The largest row multiplier. vLLM's reference form caps at the largest FP32 value; then a row whose largest value lies below about 1e-35 gives 0 times
/// infinity. The two forms agree for every row whose largest value is above [`SMALL`].
const TOP_GS: f32 = f32::from_bits(0x7180_0000); // 2^100
const SMALL: f32 = 2688.0 / TOP_GS;

/// What `muse_quant` must give, every step rounded once: vLLM's reference form with a scale for each token. The row multiplier is the reciprocal of the
/// largest magnitude, then times 2,688: one division instead gives another last place in a quarter of the rows.
fn quantized(x: &[f32], n: usize, fault: QuantFault) -> Quant {
    let mut q = Quant { n, scale: Vec::new(), blocks: Vec::new(), codes: Vec::new() };
    for row in x.chunks_exact(n) {
        let most = |v: &[f32]| v.iter().fold(0f32, |m, a| if a.is_nan() || m.is_nan() { f32::NAN } else { m.max(a.abs()) });
        let top = most(row);
        if !top.is_finite() {
            // Only the row's scale is fixed: it makes every output NaN.
            q.scale.push(f32::NAN);
            q.blocks.extend(std::iter::repeat_n(0, n / 16));
            q.codes.extend(std::iter::repeat_n(0, n));
            continue;
        }
        let gs = match fault {
            QuantFault::OneDivision => (2688.0 / top).min(TOP_GS),
            QuantFault::StaticScale => 1.0 / most(&x[..n]) * 2688.0,
            _ => (1.0 / top * 2688.0).min(TOP_GS),
        };
        let inv = 1.0 / gs;
        q.scale.push(inv);
        for (b, v) in row.chunks_exact(16).enumerate() {
            let top = most(if fault == QuantFault::NeighboursBlock { &row[(b ^ 1) * 16..][..16] } else { v });
            let want = if fault == QuantFault::DivideBySix { gs * (top / 6.0) } else { gs * (top * (1.0f32 / 6.0)) };
            let block = e4m3(want.min(448.0), fault == QuantFault::ScaleCutOff);
            let real = fp8_to_f32(block) * inv;
            let mul = 1.0 / if real == 0.0 { 1e8 } else { real };
            q.blocks.push(block);
            q.codes.extend(v.iter().map(|v| e2m1(v * mul, fault == QuantFault::CodeTiesUp)));
        }
    }
    q
}

/// Nibble of each of eight codes in a word: the packed tile's order.
const NIBBLE: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

impl Quant {
    fn rows(&self) -> usize {
        self.scale.len()
    }
    /// The codes as the kernels hold them, [rows][n / 8] words.
    fn words(&self) -> Vec<u32> {
        self.codes.chunks_exact(8).map(|c| (0..8).fold(0, |w, e| w | (c[e] as u32) << (4 * NIBBLE[e]))).collect()
    }
    fn block_words(&self) -> Vec<u32> {
        self.blocks.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
    }
    /// Code x block scale of row m, exact.
    fn values(&self, m: usize) -> Vec<f64> {
        let block = &self.blocks[m * self.n / 16..];
        self.codes[m * self.n..][..self.n].iter().enumerate().map(|(i, c)| e2m1_value(*c) as f64 * fp8_to_f32(block[i / 16]) as f64).collect()
    }
    /// Row `from[i]` at place i; None: a row whose scale is NaN.
    fn places(&self, from: &[Option<usize>]) -> Quant {
        let mut q = Quant { n: self.n, scale: Vec::new(), blocks: Vec::new(), codes: Vec::new() };
        for r in from {
            q.scale.push(r.map_or(f32::NAN, |r| self.scale[r]));
            let r = r.unwrap_or(0);
            q.blocks.extend(&self.blocks[r * self.n / 16..][..self.n / 16]);
            q.codes.extend(&self.codes[r * self.n..][..self.n]);
        }
        q
    }
}

/// Places where two quantized forms differ: row scales by their bits, block scales by their bytes, codes by their value. A row with a NaN scale has
/// no codes to compare.
fn quant_differ(got: &Quant, want: &Quant) -> usize {
    assert!(got.n == want.n && got.rows() == want.rows() && got.codes.len() == want.codes.len() && !got.codes.is_empty());
    let n = want.n;
    (0..want.rows()).map(|m| {
        if want.scale[m].is_nan() {
            return usize::from(!got.scale[m].is_nan());
        }
        let blocks = (m * n / 16..(m + 1) * n / 16).filter(|i| got.blocks[*i] != want.blocks[*i]).count();
        let codes = (m * n..(m + 1) * n).filter(|i| e2m1_value(got.codes[*i]) != e2m1_value(want.codes[*i])).count();
        usize::from(got.scale[m].to_bits() != want.scale[m].to_bits()) + blocks + codes
    }).sum()
}

fn floats(x: &[u16]) -> Vec<f32> {
    x.iter().map(|v| bf16_to_f32(*v)).collect()
}

/// Rows 5 to 28 get what no other row has. Each stands beside a row that is not touched.
/// 5 to 15, every second: one NaN or infinity at the first two and the last two places, so in each half of a word at both ends of the row.
/// 17 to 27, every second: all zeros; the largest value subnormal, twice; largest values whose reciprocal is subnormal; the border of the cap.
const ODD_ROWS: usize = 28;
fn odd_rows(x: &mut [u16], n: usize) {
    assert!(x.len() >= ODD_ROWS * n);
    let bad = [(0, NAN16), (1, 0x7f80), (n - 2, 0xff80), (n - 1, NAN16), (n - 1, 0x7f80), (0, 0xff80)];
    for (i, (at, v)) in bad.into_iter().enumerate() {
        x[(5 + 2 * i) * n + at] = v;
    }
    // The bits of the row's largest value; the others are smaller by a rising number of steps of BF16.
    for (i, top) in [0u16, 0x0001, 0x007f, 0x7f7f, 0x7e81, f32_to_bf16(SMALL)].into_iter().enumerate() {
        for (c, v) in x[(17 + 2 * i) * n..][..n].iter_mut().enumerate() {
            *v = top.saturating_sub((c * 7 % 512) as u16) | if top > 0 && c % 3 == 1 { 0x8000 } else { 0 };
        }
    }
}

#[test]
fn the_odd_rows_are_what_they_say() {
    let n = 256;
    let plain = built_rows(&mut Rng(SEED + 5), 65, n);
    let mut x = plain.clone();
    odd_rows(&mut x, n);
    let (was, q) = (quantized(&floats(&plain), n, QuantFault::None), quantized(&floats(&x), n, QuantFault::None));
    let top = |m: usize| x[m * n..][..n].iter().map(|v| bf16_to_f32(*v).abs()).fold(0f32, f32::max);
    for m in 0..65 {
        let odd = m % 2 == 1 && (5..ODD_ROWS).contains(&m);
        assert_eq!(q.scale[m].is_nan(), odd && m < 17, "row {m}");
        if !odd {
            assert_eq!(q.scale[m].to_bits(), was.scale[m].to_bits(), "row {m}");
            assert_eq!(q.codes[m * n..][..n], was.codes[m * n..][..n], "row {m}");
        }
    }
    assert!(top(17) == 0.0 && q.codes[17 * n..][..n].iter().all(|c| *c == 0));
    assert!(top(19).is_subnormal() && top(21).is_subnormal());
    assert!((1.0 / top(23)).is_subnormal() && (1.0 / top(25)).is_subnormal());
    assert!(top(27) == SMALL && q.scale[27] == 1.0 / TOP_GS);
    for m in [23, 25, 27] {
        assert!(q.scale[m].is_normal() && q.codes[m * n..][..n].iter().any(|c| c & 7 == 7), "row {m}");
    }
}

/// Rows that recorded activations do not reach, as BF16: values on the ties of both formats, zeros, very small and very large rows, one value alone.
fn built_rows(rng: &mut Rng, rows: usize, n: usize) -> Vec<u16> {
    const GRID: [f32; 16] = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0];
    const SIZE: [f32; 8] = [0.0, 9.2e-41, 1e-39, 1e-36, 1e-30, 1e6, 1e30, 6e37];
    let mut x = Vec::with_capacity(rows * n);
    for r in 0..rows {
        let kind = r % 12;
        let mut unit = 1.0;
        for i in 0..n {
            if i % 16 == 0 {
                unit = 2f32.powi(rng.below(12) as i32 - 8) * (1.0 + (rng.below(16) as f32) / 16.0);
            }
            x.push(f32_to_bf16(match kind {
                0..=2 => rng.sign() * GRID[rng.below(16)] * unit,
                3 => if i == r % n { -3.0 } else { 0.0 },
                4..=11 => rng.bell() * SIZE[kind - 4],
                _ => unreachable!(),
            }));
        }
    }
    x
}

// ------------------------------------------------------------------------------------------------------- the product's judgement

/// The exact sum of x v and L, without any scale, in steps of 64 inputs.
fn chain4(x: &[f64], v: &[f64]) -> (f64, f64) {
    let (mut c, mut l) = (0f64, 0f64);
    for (x, v) in x.chunks_exact(64).zip(v.chunks_exact(64)) {
        let (mut sum, mut size) = (0f64, 0f64);
        for (a, b) in x.iter().zip(v) {
            sum += a * b;
            size += (a * b).abs();
        }
        l += BC4 * c.abs() + BP4 * size;
        c += sum;
    }
    (c, l * 1.003 / (1u64 << 24) as f64)
}

/// The scale behind a finished sum of row m: one rounded product, a part of the kernel's definition.
fn alpha(q: &Quant, m: usize, scale2: f32) -> f64 {
    (q.scale[m] * scale2) as f64
}

/// The exact outputs and L, [rows][outputs].
fn right4(w: &Matrix, q: &Quant) -> Right {
    let rows = q.rows();
    let x: Vec<Vec<f64>> = (0..rows).map(|m| q.values(m)).collect();
    let by_output = spread(w.outputs, |r| {
        let v: Vec<f64> = (0..w.inputs).map(|c| w.value(r, c) as f64).collect();
        x.iter().map(|x| chain4(x, &v)).collect::<Vec<_>>()
    });
    let mut out = Right { y: Vec::with_capacity(rows * w.outputs), limit: Vec::with_capacity(rows * w.outputs) };
    for m in 0..rows {
        let a = alpha(q, m, w.scale2);
        for o in &by_output {
            out.y.push(o[m].0 * a);
            out.limit.push((o[m].1 * a.abs()) as f32);
        }
    }
    out
}

/// The faults of the product that rule 1 must see; the tile's own faults are those of muse_gemv.rs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    StepLost,
    RowMissing,
    GateAndUp,
    SumToBf16,
    OtherRow,
    OtherRowsScale,
    BlockScalesOfA,
    HalvesOfAsScales,
    NibbleOrderOfA,
    Tiles,
    InputLost,
}
const FAULTS: [Fault; 11] = [
    Fault::StepLost,
    Fault::RowMissing,
    Fault::GateAndUp,
    Fault::SumToBf16,
    Fault::OtherRow,
    Fault::OtherRowsScale,
    Fault::BlockScalesOfA,
    Fault::HalvesOfAsScales,
    Fault::NibbleOrderOfA,
    Fault::Tiles,
    Fault::InputLost,
];

/// Cut off to 24 bits, towards zero: how the GPU rounds in one `mma` (the probe of 28 December).
fn cut(v: f64) -> f64 {
    if v == 0.0 {
        return 0.0;
    }
    let unit = 2f64.powi(v.abs().log2().floor() as i32 - 23);
    (v / unit).trunc() * unit
}

/// `muse_gemm4` on the CPU: every step cuts off the products' sum and the running sum. [rows][outputs]
fn emulated(w: &Matrix, q: &Quant, fault: Fault) -> Vec<f32> {
    let (mut w, mut q) = (w.clone(), q.clone());
    let (n, rows) = (q.n, q.rows());
    match fault {
        Fault::Tiles => w.exchange_tiles(0, 1),
        Fault::InputLost => w.lose_input(32, 255),
        Fault::BlockScalesOfA => q.blocks.chunks_exact_mut(2).for_each(|b| b.swap(0, 1)),
        Fault::HalvesOfAsScales => q.blocks.chunks_exact_mut(8).for_each(|b| b.rotate_left(4)),
        Fault::NibbleOrderOfA => q.codes.chunks_exact_mut(8).for_each(|c| c.rotate_left(1)),
        Fault::OtherRow => {
            let (a, b) = q.codes.split_at_mut(n);
            a.swap_with_slice(&mut b[..n]);
        }
        _ => {}
    }
    let x: Vec<Vec<f64>> = (0..rows).map(|m| q.values(m)).collect();
    let by_output = spread(w.outputs, |r| {
        let v: Vec<f64> = (0..n).map(|c| w.value(r, c) as f64).collect();
        x.iter().enumerate().map(|(m, x)| {
            let mut c = 0f64;
            for (s, (x, v)) in x.chunks_exact(64).zip(v.chunks_exact(64)).enumerate() {
                if fault == Fault::StepLost && s == 1 {
                    continue;
                }
                c = cut(c + cut(x.iter().zip(v).map(|(a, b)| a * b).sum()));
                if fault == Fault::SumToBf16 && s == n / 128 {
                    c = to_bf(c as f32) as f64;
                }
            }
            let of = if fault == Fault::OtherRowsScale { m ^ 1 } else { m };
            if fault == Fault::RowMissing && r == 5 { 0.0 } else { c as f32 * (q.scale[of] * w.scale2) }
        }).collect::<Vec<_>>()
    });
    let half = if fault == Fault::GateAndUp { w.outputs / 2 } else { 0 };
    (0..rows).flat_map(|m| (0..w.outputs).map(|r| by_output[(r + half) % w.outputs][m]).collect::<Vec<_>>()).collect()
}

/// silu(gate) x up behind the emulated sums, as the exit gives it: [3][rows][inner].
fn as_exit(sums: &[f32], inner: usize) -> Vec<f32> {
    let part = |at: usize| sums.chunks_exact(2 * inner).flat_map(|r| &r[at * inner..][..inner]).copied().collect::<Vec<f32>>();
    let (g, u) = (part(0), part(1));
    let p: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-*g as f64).exp() as f32) * u).collect();
    [g, u, p].concat()
}

/// The exit's gate and up sums in the matrix's own order, [rows][outputs], and the product behind them, [rows][outputs / 2].
fn sums_of_exit(got: &[f32], rows: usize, inner: usize) -> (Vec<f32>, &[f32]) {
    let (sums, product) = got.split_at(2 * rows * inner);
    let (gate, up) = sums.split_at(rows * inner);
    (gate.chunks_exact(inner).zip(up.chunks_exact(inner)).flat_map(|(g, u)| g.iter().chain(u).copied()).collect(), product)
}

/// Gate X, and S behind SwiGLU, for one case. `got`: `muse_gemm4`'s outputs, or those of the SwiGLU form's exit.
fn judge4(case: &str, use_: &str, w: &Matrix, q: &Quant, got: &[f32], ask: &mut Vec<String>) {
    let (rows, swiglu) = (q.rows(), use_ == MLP_IN.0);
    let want = right4(w, q);
    let (sums, product) = if swiglu { sums_of_exit(got, rows, w.outputs / 2) } else { (got.to_vec(), &[][..]) };
    let j = rule1(&sums, &want.y, &want.limit);
    println!("G5 PROMPT X {case} {use_}: {} of {} outside L; error in units of L: largest {:.5}, root mean square {:.5}", j.outside, sums.len(), j.largest, j.mean);
    assert_eq!(j.outside, 0, "G5 PROMPT X {case} {use_}");
    if j.largest > ASK {
        ask.push(format!("{case} {use_}: {:.3} L", j.largest));
    }
    if swiglu {
        let n = rows * w.outputs / 2;
        let (above, near, largest) = swiglu_rule(&got[..n], &got[n..2 * n], product);
        println!("G5 PROMPT S {case}: SwiGLU's product: {above} of {n} above the limit, {near} of them by less than one rounding; largest {largest:.3} of the limit");
        assert_eq!(above, near, "G5 PROMPT S {case}");
        if above > 0 {
            ask.push(format!("{case}: SwiGLU's product {largest:.3} of its limit"));
        }
    }
}

/// Recorded activations of a case: the file CASE.USE.x of the folder MUSE_EXACT. s1 to s3 are layer 31's numbers in another order.
fn recorded(dir: &str, case: &str, (use_, _, inputs): (&str, usize, usize)) -> (String, Vec<u16>) {
    let x = exact_x(dir, &format!("{case}.{use_}"));
    assert_eq!(x.len(), M * inputs);
    let layer = case.strip_prefix('L').map_or(31, |l| l.parse::<usize>().unwrap());
    (format!("L{layer}.{use_}"), x)
}

// ---------------------------------------------------------------------------------------------------------------- the GPU

/// A NaN that no kernel writes, as bits: a NaN is not equal to itself.
const UNTOUCHED: u32 = 0x7fc1_2345;
/// Gate W: values between two rows of the activations, and between two rows of the outputs.
const GAPS: (usize, usize) = (24, 26);
const GRID: u32 = 48;
/// Gate W: more than one unit of 128 rows.
const WIDE_ROWS: usize = 200;

struct Prompt {
    gpu: Gpu,
}

/// A matrix on the GPU.
struct Loaded {
    w: DeviceBuffer<u32>,
    outputs: usize,
    inputs: usize,
    scale2: f32,
}

/// Quantized rows on the GPU.
struct LoadedRows {
    codes: DeviceBuffer<u32>,
    blocks: DeviceBuffer<u32>,
    scale: DeviceBuffer<f32>,
    rows: usize,
}

impl Prompt {
    fn load(&self, w: &Matrix) -> Loaded {
        Loaded { w: upload(&self.gpu.ctx, &w.words), outputs: w.outputs, inputs: w.inputs, scale2: w.scale2 }
    }
    fn load_rows(&self, q: &Quant) -> LoadedRows {
        LoadedRows { codes: upload(&self.gpu.ctx, &q.words()), blocks: upload(&self.gpu.ctx, &q.block_words()), scale: upload(&self.gpu.ctx, &q.scale), rows: q.rows() }
    }

    /// `muse_gemm16`, or `muse_gemv` for up to 64 rows. `late`: x arrives while the kernel waits.
    fn bf16(&self, name: &CStr, w: &Loaded, x: &[u16], rows: usize, grid: u32, late: bool) -> Vec<f32> {
        self.bf16_wide(name, w, x, rows, grid, late, (0, 0))
    }
    /// With `gap` values between the rows of x, all NaN, and of y, which must stay untouched.
    #[allow(clippy::too_many_arguments)]
    fn bf16_wide(&self, name: &CStr, w: &Loaded, x: &[u16], rows: usize, grid: u32, late: bool, gap: (usize, usize)) -> Vec<f32> {
        let (ldx, ldy) = (w.inputs + gap.0, w.outputs + gap.1);
        let words = words16(&wide(x, w.inputs, ldx, NAN16));
        let right = upload(&self.gpu.ctx, &words);
        let from = if late { upload(&self.gpu.ctx, &vec![0x3f00_3f00u32; words.len()]) } else { upload(&self.gpu.ctx, &words) };
        let y = Out::new(&self.gpu, rows * ldy, UNTOUCHED);
        let (threads, smem) = if name == GEMV {
            check_gemv(name, from.device_ptr(), ldx, rows, w.outputs, w.inputs, ldy);
            (GEMV_THREADS, GEMV_SMEM_BYTES)
        } else {
            check_gemm16(from.device_ptr(), ldx, rows, w.outputs, w.inputs, y.ptr(), ldy);
            (GEMM_THREADS, GEMM16_SMEM_BYTES)
        };
        if late {
            self.gpu.arrives_late(&from, &right);
        }
        let (tile_rows, tiles, lx, m, ly) = ((w.outputs / 32) as i32, (w.inputs / 128) as i32, ldx as i32, rows as i32, ldy as i32);
        self.gpu.launch(name, (grid, 1), threads, smem, true, &mut args![w.w.device_ptr(), tile_rows, tiles, w.scale2, from.device_ptr(), lx, m, y.ptr(), ly]);
        self.gpu.done();
        written(&y.read(), w.outputs, ldy)
    }

    fn quant(&self, x: &[u16], n: usize, late: bool) -> Quant {
        self.quant_wide(x, n, late, 0)
    }
    /// With `gap` NaN between the rows of x. The codes and scales have no gaps: the kernel has no strides for them.
    fn quant_wide(&self, x: &[u16], n: usize, late: bool, gap: usize) -> Quant {
        let (rows, words) = (x.len() / n, words16(&wide(x, n, n + gap, NAN16)));
        let right = upload(&self.gpu.ctx, &words);
        let from = if late { upload(&self.gpu.ctx, &vec![0x3f00_3f00u32; words.len()]) } else { upload(&self.gpu.ctx, &words) };
        // Two fills: a byte that is never written differs between them.
        let mut both = [0u32, u32::MAX].map(|fill| {
            let (codes, blocks) = (Out::new(&self.gpu, rows * n / 8, fill), Out::new(&self.gpu, (rows * n / 16).div_ceil(4), fill));
            let scale = Out::new(&self.gpu, rows, 0x7fc1_2345u32);
            check_quant(from.device_ptr(), n + gap, rows, n, codes.ptr());
            if late && fill == 0 {
                self.gpu.arrives_late(&from, &right);
            }
            let (ldx, m, len) = ((n + gap) as i32, rows as i32, n as i32);
            self.gpu.launch(QUANT, (rows as u32, 1), QUANT_THREADS, 0, true, &mut args![from.device_ptr(), ldx, m, len, codes.ptr(), blocks.ptr(), scale.ptr()]);
            self.gpu.done();
            let scale: Vec<u32> = scale.read();
            assert!(!scale.contains(&0x7fc1_2345), "a row's scale was not written");
            let codes = codes.read().iter().flat_map(|w| NIBBLE.map(|at| (w >> (4 * at) & 15) as u8)).collect::<Vec<u8>>();
            let mut blocks: Vec<u8> = blocks.read().iter().flat_map(|w| w.to_le_bytes()).collect();
            blocks.truncate(rows * n / 16);
            Quant { n, scale: scale.into_iter().map(f32::from_bits).collect(), blocks, codes }
        });
        let same = both[0].codes == both[1].codes && both[0].blocks == both[1].blocks;
        assert!(same && differ(&both[0].scale, &both[1].scale) == 0, "muse_quant left a byte unwritten, or two runs differ");
        let [one, _] = &mut both;
        one.clone()
    }

    /// `muse_gemm4`: [rows][outputs]; its SwiGLU exit: [3][rows][outputs / 2].
    fn nvfp4(&self, name: &CStr, w: &Loaded, q: &LoadedRows, grid: u32, late: Option<&DeviceBuffer<u32>>) -> Vec<f32> {
        self.nvfp4_wide(name, w, q, grid, late, 0)
    }
    fn nvfp4_wide(&self, name: &CStr, w: &Loaded, q: &LoadedRows, grid: u32, late: Option<&DeviceBuffer<u32>>, gap: usize) -> Vec<f32> {
        let (n, parts) = if name == GEMM4 { (w.outputs, 1) } else { (w.outputs / 2, 3) };
        let y = Out::new(&self.gpu, parts * q.rows * (n + gap), UNTOUCHED);
        self.launch4(name, w, q, grid, late, y.ptr(), n + gap);
        self.gpu.done();
        written(&y.read(), n, n + gap)
    }
    /// The form that the engine runs: BF16.
    fn swiglu(&self, w: &Loaded, q: &LoadedRows, grid: u32, late: Option<&DeviceBuffer<u32>>) -> Vec<u16> {
        self.swiglu_wide(w, q, grid, late, 0)
    }
    fn swiglu_wide(&self, w: &Loaded, q: &LoadedRows, grid: u32, late: Option<&DeviceBuffer<u32>>, gap: usize) -> Vec<u16> {
        let n = w.outputs / 2;
        let y = Out::new(&self.gpu, q.rows * (n + gap), 0x7fc1u16);
        self.launch4(GEMM4_SWIGLU, w, q, grid, late, y.ptr(), n + gap);
        self.gpu.done();
        let v = narrow(&y.read(), n, n + gap, 0x7fc1);
        assert!(!v.contains(&0x7fc1), "an output was not written");
        v
    }
    fn launch4(&self, name: &CStr, w: &Loaded, q: &LoadedRows, grid: u32, late: Option<&DeviceBuffer<u32>>, y: u64, ldy: usize) {
        check_gemm4(name, q.codes.device_ptr(), q.blocks.device_ptr(), q.rows, w.outputs, w.inputs, y, ldy);
        if let Some(right) = late {
            self.gpu.arrives_late(&q.codes, right);
        }
        let (tile_rows, tiles, m, ldy) = ((w.outputs / 32) as i32, (w.inputs / 128) as i32, q.rows as i32, ldy as i32);
        let (xq, xs, scale) = (q.codes.device_ptr(), q.blocks.device_ptr(), q.scale.device_ptr());
        self.gpu.launch(name, (grid, 1), GEMM_THREADS, GEMM4_SMEM_BYTES, true, &mut args![w.w.device_ptr(), tile_rows, tiles, w.scale2, xq, xs, scale, m, y, ldy]);
    }
}

/// The rows of `n` outputs that stand `ld` apart, every one written and nothing between them.
fn written(v: &[u32], n: usize, ld: usize) -> Vec<f32> {
    let v = narrow(v, n, ld, UNTOUCHED);
    assert!(v.iter().all(|v| *v != UNTOUCHED), "an output was not written");
    v.into_iter().map(f32::from_bits).collect()
}

#[test]
fn an_unwritten_output_and_a_write_between_rows_show() {
    let right = wide(&[1f32.to_bits(), 2f32.to_bits(), f32::NAN.to_bits(), 4f32.to_bits()], 2, 5, UNTOUCHED);
    let v = written(&right, 2, 5);
    assert!(v[..2] == [1.0, 2.0] && v[2].is_nan() && v[3] == 4.0);
    for (at, value) in [(1, UNTOUCHED), (4, 0), (7, 1f32.to_bits())] {
        let mut bad = right.clone();
        bad[at] = value;
        assert!(std::panic::catch_unwind(|| written(&bad, 2, 5)).is_err(), "place {at}");
    }
}

/// Which recorded row stands at each of `rows` places: all 64 in another order each time, every ninth place a row that is NaN.
fn mixed(rng: &mut Rng, rows: usize) -> Vec<Option<usize>> {
    (0..rows).map(|i| if rows > 1 && i % 9 == 4 { None } else { Some(rng.below(M)) }).collect()
}

/// Compares row i of `got` with row `from[i]` of `want`, bits; a None row must be NaN throughout. Rows of `n` values, in `parts` equal parts.
fn rows_differ(got: &[f32], want: &[f32], from: &[Option<usize>], n: usize, parts: usize) -> usize {
    assert!(got.len() == parts * from.len() * n && want.len() == parts * M * n && !got.is_empty());
    let wrong = spread(parts * from.len(), |i| {
        let (p, m) = (i / from.len(), i % from.len());
        let g = &got[i * n..][..n];
        match from[m] {
            Some(r) => g.iter().zip(&want[(p * M + r) * n..][..n]).filter(|(a, b)| a.to_bits() != b.to_bits()).count(),
            None => g.iter().filter(|v| !v.is_nan()).count(),
        }
    });
    wrong.iter().sum()
}

/// Places where the engine's BF16 is not the exit's product, rounded once. A None row must be NaN throughout. In every other row a NaN counts as
/// wrong, also if both forms give it.
fn rounded_differ(engine: &[u16], product: &[f32], from: &[Option<usize>], n: usize) -> usize {
    assert!(engine.len() == from.len() * n && product.len() == engine.len() && !engine.is_empty());
    let nan = |b: u16| bf16_to_f32(b).is_nan();
    engine.iter().zip(product).enumerate().filter(|(i, (b, v))| if from[i / n].is_none() { !nan(**b) } else { nan(**b) || **b != f32_to_bf16(**v) }).count()
}

/// MUSE_PACK: the packed file. MUSE_EXACT: the folder of exact sums. The first failure ends the run.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn the_kernels() {
    let (pack, exact, start) = (Pack::open(&var("MUSE_PACK")), var("MUSE_EXACT"), Instant::now());
    let p = Prompt { gpu: Gpu::new() };
    println!();
    p.gpu.late_control();
    let mut ask = Vec::new();
    let clock = |what: &str| println!("G5 PROMPT CLOCK {what}: {:.0} s", start.elapsed().as_secs_f32());

    // N: muse_gemm16 has the bits of muse_gemv, which take 5a judged.
    let mut rng = Rng(SEED);
    for u in [ATTN_IN, ATTN_OUT] {
        for case in CASES {
            let (entry, x) = recorded(&exact, case, u);
            let w = p.load(&matrix(&pack, &entry, u.2));
            assert_eq!(w.outputs, u.1);
            let want = p.bf16(GEMV, &w, &x, M, GEMV_GRID, false);
            let got = p.bf16(GEMM16, &w, &x, M, GRID, false);
            let wrong = differ(&got, &want);
            println!("G5 PROMPT N {case} {}: {wrong} of {} outputs have other bits than muse_gemv", u.0, want.len());
            assert_eq!(wrong, 0);
            if case != "L31" {
                continue;
            }
            // D: at every count, in every place, beside NaN rows, on other grids, and with a late input.
            let (mut wrong, mut runs) = (0, 0);
            for rows in PROMPT_COUNTS {
                for (turn, grid) in [GRID, 7].into_iter().enumerate() {
                    let from = mixed(&mut rng, rows);
                    let x: Vec<u16> = from.iter().flat_map(|r| r.map_or(vec![NAN16; u.2], |r| x[r * u.2..][..u.2].to_vec())).collect();
                    wrong += rows_differ(&p.bf16(GEMM16, &w, &x, rows, grid, turn == 0), &want, &from, u.1, 1);
                    runs += 1;
                }
            }
            println!("G5 PROMPT D muse_gemm16 {}: {wrong} outputs differ in {runs} runs at {} counts, every second one with a late input", u.0, PROMPT_COUNTS.len());
            assert_eq!(wrong, 0);
            // W: rows further apart.
            let from = mixed(&mut rng, WIDE_ROWS);
            let far: Vec<u16> = from.iter().flat_map(|r| r.map_or(vec![NAN16; u.2], |r| x[r * u.2..][..u.2].to_vec())).collect();
            let wrong = rows_differ(&p.bf16_wide(GEMM16, &w, &far, WIDE_ROWS, GRID, false, GAPS), &want, &from, u.1, 1);
            println!("G5 PROMPT W muse_gemm16 {}: {wrong} outputs differ with rows further apart; nothing written between them", u.0);
            assert_eq!(wrong, 0);
            // E: an exchange of two tiles shows.
            let mut bad = matrix(&pack, &entry, u.2);
            bad.exchange_tiles(0, 1);
            let shows = differ(&p.bf16(GEMM16, &p.load(&bad), &x, M, GRID, false), &want);
            println!("G5 PROMPT E muse_gemm16 {}: two tiles exchanged show in {shows} outputs", u.0);
            assert!(shows > 0);
        }
    }
    clock("N");

    // Q: muse_quant gives every scale and every code.
    let mut total = 0;
    for u in [MLP_IN, MLP_OUT] {
        for case in &CASES[..4] {
            let x = recorded(&exact, case, u).1;
            let wrong = quant_differ(&p.quant(&x, u.2, false), &quantized(&floats(&x), u.2, QuantFault::None));
            assert_eq!(wrong, 0, "G5 PROMPT Q {case} {}", u.0);
            total += x.len();
        }
        for (rows, late) in [(1, false), (3, true), (65, true), (4095, false), (4096, true)] {
            let mut x = built_rows(&mut rng, rows, u.2);
            if rows >= ODD_ROWS {
                odd_rows(&mut x, u.2);
            }
            let wrong = quant_differ(&p.quant(&x, u.2, late), &quantized(&floats(&x), u.2, QuantFault::None));
            assert_eq!(wrong, 0, "G5 PROMPT Q built rows, {rows} of {}", u.2);
            total += x.len();
        }
    }
    println!("G5 PROMPT Q: 0 places differ, {total} values in 18 runs, 6 of them with a late input");
    for u in [MLP_IN, MLP_OUT] {
        let x = built_rows(&mut rng, WIDE_ROWS, u.2);
        let wrong = quant_differ(&p.quant_wide(&x, u.2, false, GAPS.0), &quantized(&floats(&x), u.2, QuantFault::None));
        println!("G5 PROMPT W muse_quant {}: {wrong} places differ with rows further apart", u.0);
        assert_eq!(wrong, 0);
    }
    clock("Q");

    // B: whole numbers, exact.
    for u in [MLP_IN, MLP_OUT] {
        let (w, base) = whole_matrix(&mut rng, u.1, u.2);
        let q = whole_quant(&mut rng, M, u.2);
        let x: Vec<f32> = q.codes.iter().map(|c| e2m1_value(*c)).collect();
        let (want, on_gpu, rows) = (whole_right(&x, &base, u.1, u.2), p.load(&w), p.load_rows(&q));
        let got = if u == MLP_IN { sums_of_exit(&p.nvfp4(GEMM4_SWIGLU_EXIT, &on_gpu, &rows, GRID, None), M, u.1 / 2).0 } else { p.nvfp4(GEMM4, &on_gpu, &rows, GRID, None) };
        let wrong = rule2(&got, &want);
        println!("G5 PROMPT B {}: {wrong} of {} whole numbers wrong", u.0, want.len());
        assert_eq!(wrong, 0);
    }
    clock("B");

    // X and S: real and random numbers, rule 1.
    for u in [MLP_IN, MLP_OUT] {
        for case in CASES {
            let (entry, x) = recorded(&exact, case, u);
            let (w, q) = (matrix(&pack, &entry, u.2), quantized(&floats(&x), u.2, QuantFault::None));
            let (on_gpu, rows, name) = (p.load(&w), p.load_rows(&q), if u == MLP_IN { GEMM4_SWIGLU_EXIT } else { GEMM4 });
            let got = p.nvfp4(name, &on_gpu, &rows, GRID, None);
            judge4(case, u.0, &w, &q, &got, &mut ask);
            let engine = |rows: &LoadedRows, late| p.swiglu(&on_gpu, rows, GRID, late);
            let all: Vec<Option<usize>> = (0..M).map(Some).collect();
            if u == MLP_IN {
                let wrong = rounded_differ(&engine(&rows, None), &got[2 * M * u.1 / 2..], &all, u.1 / 2);
                println!("G5 PROMPT S {case}: {wrong} of {} BF16 outputs are not the exit's product, rounded once", M * u.1 / 2);
                assert_eq!(wrong, 0);
            }
            if case != "L31" {
                continue;
            }
            let (parts, n) = if u == MLP_IN { (3, u.1 / 2) } else { (1, u.1) };
            let (mut wrong, mut runs) = (0, 0);
            for count in PROMPT_COUNTS {
                for (turn, grid) in [GRID, 7].into_iter().enumerate() {
                    let from = mixed(&mut rng, count);
                    let right = p.load_rows(&q.places(&from));
                    let late = LoadedRows { codes: upload(&p.gpu.ctx, &vec![0x2222_2222u32; right.codes.len()]), blocks: upload(&p.gpu.ctx, &q.places(&from).block_words()),
                        scale: upload(&p.gpu.ctx, &q.places(&from).scale), rows: count };
                    let v = if turn == 0 { p.nvfp4(name, &on_gpu, &late, grid, Some(&right.codes)) } else { p.nvfp4(name, &on_gpu, &right, grid, None) };
                    wrong += rows_differ(&v, &got, &from, n, parts);
                    if u == MLP_IN {
                        wrong += rounded_differ(&engine(&right, None), &v[2 * count * n..], &from, n);
                    }
                    runs += 1;
                }
            }
            println!("G5 PROMPT D muse_gemm4 {}: {wrong} outputs differ in {runs} runs at {} counts, every second one with a late input", u.0, PROMPT_COUNTS.len());
            assert_eq!(wrong, 0);
            if u == MLP_IN {
                // The engine's own form with late codes: its bits, not the exit's alone.
                let mut wrong = 0;
                for _ in 0..8 {
                    let late = LoadedRows { codes: upload(&p.gpu.ctx, &vec![0x2222_2222u32; rows.codes.len()]), blocks: upload(&p.gpu.ctx, &q.block_words()), scale: upload(&p.gpu.ctx, &q.scale), rows: M };
                    wrong += rounded_differ(&engine(&late, Some(&rows.codes)), &got[2 * M * n..], &all, n);
                }
                println!("G5 PROMPT P muse_gemm4_swiglu: {wrong} outputs differ in 8 runs with late codes");
                assert_eq!(wrong, 0);
            }
            // W: rows further apart.
            let from = mixed(&mut rng, WIDE_ROWS);
            let far = p.load_rows(&q.places(&from));
            let v = p.nvfp4_wide(name, &on_gpu, &far, GRID, None, GAPS.1);
            let mut wrong = rows_differ(&v, &got, &from, n, parts);
            if u == MLP_IN {
                wrong += rounded_differ(&p.swiglu_wide(&on_gpu, &far, GRID, None, GAPS.1), &v[2 * WIDE_ROWS * n..], &from, n);
            }
            println!("G5 PROMPT W muse_gemm4 {}: {wrong} outputs differ with rows further apart; nothing written between them", u.0);
            assert_eq!(wrong, 0);
            // E: changed weights and changed block scales must be outside L.
            let want = right4(&w, &q);
            let fails = |what: &str, w: &Matrix, q: &Quant| {
                let v = p.nvfp4(name, &p.load(w), &p.load_rows(q), GRID, None);
                let j = rule1(&if u == MLP_IN { sums_of_exit(&v, M, n).0 } else { v }, &want.y, &want.limit);
                println!("G5 PROMPT E {}, {what}: rule 1 finds {} outputs, largest {:.1} L", u.0, j.outside, j.largest);
                assert!(j.outside > 0);
            };
            let mut bad = w.clone();
            bad.exchange_tiles(0, 1);
            fails("two tiles exchanged", &bad, &q);
            let mut other = q.clone();
            other.blocks.chunks_exact_mut(2).for_each(|b| b.swap(0, 1));
            fails("neighbouring block scales exchanged", &w, &other);
        }
    }
    clock("X");

    // G: time, no gate. Eight layers in the order of a prompt's step.
    let round: Vec<(&CStr, Loaded)> = (0..8).flat_map(|l| [(ATTN_IN, GEMM16), (ATTN_OUT, GEMM16), (MLP_IN, GEMM4_SWIGLU), (MLP_OUT, GEMM4)].map(|(u, k)| (k, u, l)))
        .map(|(k, u, l)| (k, p.load(&matrix(&pack, &format!("L{l}.{}", u.0), u.2)))).collect();
    let x = upload(&p.gpu.ctx, &vec![0x3f00u16; GEMM_ROWS * MLP_OUT.2]);
    let y = zeros::<f32>(&p.gpu.ctx, GEMM_ROWS * ATTN_IN.1.max(MLP_OUT.2));
    let mut q = LoadedRows { codes: zeros(&p.gpu.ctx, GEMM_ROWS * MLP_OUT.2 / 8), blocks: zeros(&p.gpu.ctx, GEMM_ROWS * MLP_OUT.2 / 64), scale: zeros(&p.gpu.ctx, GEMM_ROWS), rows: GEMM_ROWS };
    for rows in [128, 512, 1024, 2048, 4096] {
        q.rows = rows;
        let mut times: Vec<Vec<f32>> = vec![Vec::new(); 6];
        for turn in 0..6 {
            for (i, (kernel, first)) in [(GEMM16, true), (GEMM16, false), (QUANT, true), (GEMM4_SWIGLU, true), (QUANT, false), (GEMM4, false)].into_iter().enumerate() {
                let (a, b) = (Event::new(&p.gpu.ctx).unwrap(), Event::new(&p.gpu.ctx).unwrap());
                a.record(&p.gpu.stream).unwrap();
                if kernel == QUANT {
                    let n = if first { MLP_IN.2 } else { MLP_OUT.2 } as i32;
                    for _ in 0..8 {
                        let m = rows as i32;
                        p.gpu.launch(QUANT, (rows as u32, 1), QUANT_THREADS, 0, true, &mut args![x.device_ptr(), n, m, n, q.codes.device_ptr(), q.blocks.device_ptr(), q.scale.device_ptr()]);
                    }
                } else {
                    for (k, w) in round.iter().filter(|r| r.0 == kernel && (kernel != GEMM16 || first == (r.1.outputs == ATTN_IN.1))) {
                        if kernel == GEMM16 {
                            let (tile_rows, tiles, ldx, m, ldy) = ((w.outputs / 32) as i32, (w.inputs / 128) as i32, w.inputs as i32, rows as i32, w.outputs as i32);
                            p.gpu.launch(k, (GRID, 1), GEMM_THREADS, GEMM16_SMEM_BYTES, true, &mut args![w.w.device_ptr(), tile_rows, tiles, w.scale2, x.device_ptr(), ldx, m, y.device_ptr(), ldy]);
                        } else {
                            p.launch4(k, w, &q, GRID, None, y.device_ptr(), if kernel == GEMM4 { w.outputs } else { w.outputs / 2 });
                        }
                    }
                }
                b.record(&p.gpu.stream).unwrap();
                b.synchronize().unwrap();
                if turn > 0 {
                    times[i].push(b.elapsed_ms_since(&a).unwrap());
                }
            }
        }
        let median: Vec<f32> = times.iter_mut().map(|t| { t.sort_by(f32::total_cmp); t[2] / 8.0 }).collect();
        println!("G5 PROMPT G {rows} rows, ms for one layer, median of 5: attn.in {:.3}, attn.out {:.3}, quant {:.3}, mlp.in {:.3}, quant {:.3}, mlp.out {:.3}; together {:.3}",
            median[0], median[1], median[2], median[3], median[4], median[5], median.iter().sum::<f32>());
    }
    clock("G");
    p.gpu.late_report();
    if ask.is_empty() {
        println!("G5 PROMPT RESULT: PASS");
    } else {
        println!("G5 PROMPT RESULT: ASK: above {ASK} L: {}", ask.join("; "));
    }
}

/// Rule 2's rows: the codes 1, 2, 3, 4 and 6 with both signs, every scale 1.
fn whole_quant(rng: &mut Rng, rows: usize, n: usize) -> Quant {
    let codes = (0..rows * n).map(|_| [2, 4, 5, 6, 7][rng.below(5)] | (rng.below(2) * 8) as u8).collect();
    Quant { n, scale: vec![1.0; rows], blocks: vec![0x38; rows * n / 16], codes }
}

// ------------------------------------------------------------------------------------------------------- without a GPU

/// The judgement of X and S on emulated kernels that cut off, at full size, on every case; and the time it takes.
#[test]
#[ignore = "needs MUSE_PACK and MUSE_EXACT; no GPU"]
fn the_judgement_without_a_gpu() {
    let (pack, exact, start, mut ask) = (Pack::open(&var("MUSE_PACK")), var("MUSE_EXACT"), Instant::now(), Vec::new());
    println!();
    for u in [MLP_IN, MLP_OUT] {
        for case in CASES {
            let (entry, x) = recorded(&exact, case, u);
            let (w, q) = (matrix(&pack, &entry, u.2), quantized(&floats(&x), u.2, QuantFault::None));
            assert_eq!(w.outputs, u.1);
            let sums = emulated(&w, &q, Fault::None);
            let got = if u == MLP_IN { as_exit(&sums, u.1 / 2) } else { sums };
            judge4(case, u.0, &w, &q, &got, &mut ask);
            println!("REHEARSAL {case} {}: {:.0} s", u.0, start.elapsed().as_secs_f32());
        }
    }
    println!("REHEARSAL RESULT: {}", if ask.is_empty() { "PASS".to_string() } else { format!("ASK: {}", ask.join("; ")) });
}

/// Our quantizer against vLLM's own reference form, run in the baseline image: every row scale, block scale and code.
/// MUSE_QUANT: the folder with what that run wrote.
#[test]
#[ignore = "needs MUSE_QUANT; no GPU"]
fn the_quantizer_is_vllms() {
    let dir = var("MUSE_QUANT");
    let read = |name: &str, end: &str| std::fs::read(format!("{dir}/{name}.{end}")).unwrap_or_else(|e| panic!("{dir}/{name}.{end}: {e}"));
    let f32s = |b: Vec<u8>| b.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<f32>>();
    let names: Vec<String> = CASES[..4].iter().flat_map(|c| [MLP_IN, MLP_OUT].map(|u| format!("{c}.{}", u.0))).chain(["built".to_string()]).collect();
    let mut shown = [0usize; QUANT_FAULTS.len()];
    println!();
    for name in &names {
        let x: Vec<f32> = exact_x(&dir, name).into_iter().map(bf16_to_f32).collect();
        let (gs, scale, twice) = (f32s(read(name, "gs")), f32s(read(name, "scale")), read(name, "code"));
        let n = x.len() / gs.len();
        // Smaller rows, zeros included, are ours alone: another cap.
        let shared: Vec<bool> = x.chunks_exact(n).map(|r| r.iter().any(|v| v.abs() > SMALL)).collect();
        let small = shared.iter().filter(|s| !**s).count();
        assert!(small <= if name == "built" { 6 } else { 0 }, "{name}: {small} rows not above {SMALL:e}");
        let compare = |q: &Quant| {
            let row = q.scale.iter().zip(&gs).enumerate().filter(|(m, (a, g))| shared[*m] && a.to_bits() != (1.0 / **g).to_bits()).count();
            let block = q.blocks.iter().zip(&scale).enumerate().filter(|(i, (a, s))| shared[i / (n / 16)] && fp8_to_f32(**a) != **s).count();
            let code = q.codes.iter().zip(&twice).enumerate().filter(|(i, (a, t))| shared[i / n] && 2.0 * e2m1_value(**a) != **t as i8 as f32).count();
            (row, block, code)
        };
        let q = quantized(&x, n, QuantFault::None);
        assert!(q.blocks.len() == scale.len() && q.codes.len() == twice.len() && x.len() == twice.len());
        let (row, block, code) = compare(&q);
        println!("QUANT {name}: of {} rows, {} block scales and {} codes {row}, {block} and {code} differ; {} block scales are 0; {small} rows not above {SMALL:.2e} left out", gs.len(), scale.len(), twice.len(),
            scale.iter().filter(|s| **s == 0.0).count());
        assert_eq!((row, block, code), (0, 0, 0), "{name}");
        for (i, f) in QUANT_FAULTS.into_iter().enumerate() {
            let (a, b, c) = compare(&quantized(&x, n, f));
            shown[i] += a + b + c;
        }
    }
    println!("QUANT faults: {:?}", QUANT_FAULTS.iter().zip(shown).collect::<Vec<_>>());
    assert!(shown.iter().all(|n| *n > 0), "a wrong quantizer is not seen");
    println!("QUANT RESULT: PASS: {} sets", names.len());
}

#[test]
fn the_formats_round_to_the_nearest() {
    // Every E4M3 value is its own code; between two neighbours the middle goes to the even one, and one step beside it to the nearer one.
    for c in 0..0x7eu8 {
        let (a, b) = (fp8_to_f32(c), fp8_to_f32(c + 1));
        let mid = (a + b) / 2.0;
        assert_eq!(e4m3(a, false), c);
        assert_eq!(e4m3(mid, false), c + (c & 1), "{mid}");
        assert_eq!((e4m3(mid.next_down(), false), e4m3(mid.next_up(), false), e4m3(b.next_down(), true)), (c, c + 1, c));
    }
    assert_eq!(e4m3(448.0, false), 0x7e);
    for c in 0..7u8 {
        let mid = (E2M1[c as usize] + E2M1[c as usize + 1]) / 2.0;
        assert_eq!((e2m1(E2M1[c as usize], false), e2m1(mid, false)), (c, c + (c & 1)));
        assert_eq!((e2m1(mid.next_down(), false), e2m1(mid.next_up(), false), e2m1(-mid.next_up(), false)), (c, c + 1, (c + 1) | 8));
    }
    assert_eq!((e2m1(100.0, false), e2m1(-0.1, false)), (7, 0));
    // The smallest rows keep finite scales and exact zeros; with vLLM's cap the same arithmetic would multiply 0 by infinity.
    assert_eq!(TOP_GS, 2f32.powi(100));
    for top in [f32::from_bits(1), 1e-39, 1e-36, 1e-30] {
        let mut x = [0f32; 32];
        (x[0], x[17]) = (top, top / 3000.0);
        let q = quantized(&x, 32, QuantFault::None);
        assert!(q.scale[0].is_normal() && q.codes[1..16].iter().all(|c| *c == 0), "{top:e}");
        let inv = 1.0 / (1.0 / top * 2688.0).min(f32::MAX);
        assert_eq!((1.0 / (fp8_to_f32(1) * inv)).is_infinite(), top < 1e-34, "{top:e}");
    }
}

/// The rows' packing is the tile's: a product of words through both must meet the same inputs.
#[test]
fn a_rows_codes_stand_as_in_a_tile() {
    let mut rng = Rng(SEED + 1);
    let codes: Vec<u8> = (0..128).map(|_| rng.below(16) as u8).collect();
    let tile = Matrix::made(32, 128, 1.0, |r, c| if r == 9 { codes[c] } else { 0 }, |_, _| 0x38);
    let q = Quant { n: 128, scale: vec![1.0], blocks: vec![0x38; 8], codes: codes.clone() };
    for (i, w) in q.words().iter().enumerate() {
        let (at, _) = code_at(128, 9, 8 * i);
        assert_eq!(*w, tile.words[at], "inputs {} ..", 8 * i);
    }
}

#[test]
fn each_fault_of_the_quantizer_shows() {
    let x = floats(&built_rows(&mut Rng(SEED + 2), 96, 256));
    let good = quantized(&x, 256, QuantFault::None);
    assert_eq!(quant_differ(&good, &good), 0);
    // No block needs a scale above 448, and each row's largest value keeps a code of 6.
    for m in (0..96).filter(|m| x[m * 256..][..256].iter().any(|v| v.abs() > 1e-30)) {
        assert!(good.codes[m * 256..][..256].iter().any(|c| c & 7 == 7), "row {m}");
    }
    for f in QUANT_FAULTS {
        let n = quant_differ(&quantized(&x, 256, f), &good);
        println!("{f:?}: {n} places differ");
        assert!(n > 0, "{f:?}");
    }
    let mut x = x;
    (x[300], x[600]) = (f32::NAN, f32::NEG_INFINITY);
    let odd = quantized(&x, 256, QuantFault::None);
    assert!(odd.scale[1].is_nan() && odd.scale[2].is_nan() && odd.scale[3].to_bits() == good.scale[3].to_bits());
}

#[test]
fn rule_1_passes_a_cutting_chain_and_sees_each_fault() {
    let mut rng = Rng(SEED + 3);
    let (outputs, n, rows) = (256, 1024, 16);
    let w = Matrix::made(outputs, n, 0.0123, |_, _| rng.below(16) as u8, |r, b| 0x40 + ((r * 7 + b * 3) % 24) as u8);
    let x: Vec<f32> = (0..rows * n).map(|i| to_bf(rng.bell() * (1.0 + (i / 16 % 5) as f32))).collect();
    let q = quantized(&x, n, QuantFault::None);
    let want = right4(&w, &q);
    let good = rule1(&emulated(&w, &q, Fault::None), &want.y, &want.limit);
    println!("cutting chain: {good:?}");
    assert!(good.outside == 0 && good.largest > 0.0 && good.largest < ASK, "{good:?}");
    for f in FAULTS {
        let j = rule1(&emulated(&w, &q, f), &want.y, &want.limit);
        println!("{f:?}: {j:?}");
        assert!(j.outside > 0, "rule 1 does not see {f:?}");
    }
}

#[test]
fn whole_numbers_are_exact_and_see_each_fault() {
    let mut rng = Rng(SEED + 4);
    let (w, base) = whole_matrix(&mut rng, 256, 1024);
    let q = whole_quant(&mut rng, 16, 1024);
    let x: Vec<f32> = q.codes.iter().map(|c| e2m1_value(*c)).collect();
    let want = whole_right(&x, &base, 256, 1024);
    assert_eq!(rule2(&emulated(&w, &q, Fault::None), &want), 0);
    // Every scale is 1 here, so an exchange of scales changes nothing.
    for f in FAULTS.into_iter().filter(|f| ![Fault::BlockScalesOfA, Fault::HalvesOfAsScales, Fault::OtherRowsScale].contains(f)) {
        let wrong = rule2(&emulated(&w, &q, f), &want);
        println!("{f:?}: {wrong} of {} wrong", want.len());
        assert!(wrong > 0, "rule 2 does not see {f:?}");
    }
}

/// The comparison of the engine's form with the exit: NaN is right in a None row only, and there it is demanded. 0x7fffffff is the GPU's NaN.
#[test]
fn a_nan_shows_outside_its_rows_and_a_number_inside() {
    let nan = f32::from_bits(0x7fff_ffff);
    for x in [nan, -nan, f32::NAN, f32::from_bits(0x7f80_0001)] {
        assert!(bf16_to_f32(f32_to_bf16(x)).is_nan(), "{:x}", x.to_bits());
    }
    let from = [Some(3), None, Some(60)];
    let product = [1.5, -2.0, 3.0, nan, nan, nan, 4.0, 5.0, 6.0];
    let engine = product.map(f32_to_bf16);
    assert_eq!(rounded_differ(&engine, &product, &from, 3), 0);
    // The NaN row comes back as -0.
    let mut bad = engine;
    bad[3..6].fill(0x8000);
    assert_eq!(rounded_differ(&bad, &product, &from, 3), 3);
    // An ordinary row holds one NaN: in the engine's form, in the exit, in both.
    let (mut b, mut v) = (engine, product);
    b[7] = 0x7fff;
    assert_eq!(rounded_differ(&b, &product, &from, 3), 1);
    v[7] = nan;
    assert_eq!(rounded_differ(&engine, &v, &from, 3), 1);
    assert_eq!(rounded_differ(&b, &v, &from, 3), 1);
    // An ordinary row holds one wrong bit.
    let mut bad = engine;
    bad[8] ^= 1;
    assert_eq!(rounded_differ(&bad, &product, &from, 3), 1);
}

/// The comparison of placed rows sees a wrong row, a wrong bit and a NaN row that holds a number.
#[test]
fn a_wrong_row_shows() {
    let want: Vec<f32> = (0..2 * M * 3).map(|i| i as f32).collect();
    let from = [Some(3), None, Some(60)];
    let mut got: Vec<f32> = (0..2).flat_map(|p| from.iter().flat_map(move |r| (0..3).map(move |i| r.map_or(f32::NAN, |r| ((p * M + r) * 3 + i) as f32)))).collect();
    assert_eq!(rows_differ(&got, &want, &from, 3, 2), 0);
    got[4] = 1.0;
    got[9] = got[9].next_up();
    assert_eq!(rows_differ(&got, &want, &from, 3, 2), 2);
}
