//! Packed NVFP4 matrices for the tests of Muse Glimmer's products, the exact sums, the limit L, and the rules that judge outputs.
#![allow(dead_code)]

use dgx_kernels::muse::TILE_BYTES;

use super::common::{f32_to_bf16, fp8_to_f32};
use super::muse_pack::Pack;
use super::muse_run::Rng;

pub const TILE_WORDS: usize = TILE_BYTES / 4;
/// The limit's two numbers for a step of 16 BF16 products.
pub const BC: f64 = 36.0;
pub const BP: f64 = 14.0;

pub const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

// ------------------------------------------------------------------------------------------------------------- the matrix

/// A matrix in packed tiles: `outputs` rows of `inputs`, multiples of 32 and 128.
#[derive(Clone)]
pub struct Matrix {
    pub outputs: usize,
    pub inputs: usize,
    pub words: Vec<u32>,
    pub scale2: f32,
}

/// The place of a code (word of the matrix, lowest bit) and of its scale.
pub fn code_at(inputs: usize, r: usize, c: usize) -> (usize, usize) {
    let tile = r / 32 * (inputs / 128) + c / 128;
    let (r, c) = (r % 32, c % 128);
    let (q, t, g, j) = (c / 32, c % 32 / 8, r % 8, r / 8);
    (tile * TILE_WORDS + (32 * q + 4 * g + t) * 4 + j, 4 * [0, 4, 1, 5, 2, 6, 3, 7][c % 8])
}
pub fn scale_at(inputs: usize, r: usize, c: usize) -> (usize, usize) {
    let tile = r / 32 * (inputs / 128) + c / 128;
    let (r, c) = (r % 32, c % 128);
    (tile * TILE_WORDS + (128 + 2 * (r % 8) + c % 32 / 16) * 4 + c / 32, 8 * (r / 8))
}

impl Matrix {
    /// `of(row, input)` gives a code, `scale(row, block of 16 inputs)` an E4M3 byte.
    pub fn made(outputs: usize, inputs: usize, scale2: f32, mut of: impl FnMut(usize, usize) -> u8, mut scale: impl FnMut(usize, usize) -> u8) -> Self {
        assert!(outputs % 32 == 0 && inputs % 128 == 0);
        let mut words = vec![0u32; outputs / 32 * (inputs / 128) * TILE_WORDS];
        for r in 0..outputs {
            for c in 0..inputs {
                let (w, bit) = code_at(inputs, r, c);
                words[w] |= (of(r, c) as u32) << bit;
                if c % 16 == 0 {
                    let (w, bit) = scale_at(inputs, r, c);
                    words[w] |= (scale(r, c / 16) as u32) << bit;
                }
            }
        }
        Matrix { outputs, inputs, words, scale2 }
    }

    /// Code x block scale, exact.
    pub fn value(&self, r: usize, c: usize) -> f32 {
        let ((w, bit), (s, sbit)) = (code_at(self.inputs, r, c), scale_at(self.inputs, r, c));
        let code = self.words[w] >> bit & 15;
        let v = E2M1[(code & 7) as usize] * fp8_to_f32((self.words[s] >> sbit) as u8);
        if code & 8 != 0 { -v } else { v }
    }

    pub fn exchange_tiles(&mut self, a: usize, b: usize) {
        for i in 0..TILE_WORDS {
            self.words.swap(a * TILE_WORDS + i, b * TILE_WORDS + i);
        }
    }

    /// Input c of the 32 rows of a tile gets the code 0.
    pub fn lose_input(&mut self, first_row: usize, c: usize) {
        for r in first_row..first_row + 32 {
            let (w, bit) = code_at(self.inputs, r, c);
            self.words[w] &= !(15 << bit);
        }
    }
}

/// Input i of step s: the first of every two steps takes 0-3, 8-11, 16-19 and 24-27 of 32 inputs, the second the others.
pub fn input_of(s: usize, i: usize) -> usize {
    s / 2 * 32 + i / 4 * 8 + s % 2 * 4 + i % 4
}

// ---------------------------------------------------------------------------------------------------------- the judgement

/// What the outputs must be, [rows][outputs] each: the exact value with the global scale, and L in the same units.
pub struct Right {
    pub y: Vec<f64>,
    pub limit: Vec<f32>,
}

/// Exact sums of small matrices; those of the real ones come from files made beforehand with exact arithmetic.
pub fn right(w: &Matrix, x: &[f32], rows: usize) -> Right {
    let mut out = Right { y: Vec::with_capacity(rows * w.outputs), limit: Vec::with_capacity(rows * w.outputs) };
    let values: Vec<f32> = (0..w.outputs).flat_map(|r| (0..w.inputs).map(move |c| (r, c))).map(|(r, c)| w.value(r, c)).collect();
    for x in x.chunks_exact(w.inputs).take(rows) {
        for v in values.chunks_exact(w.inputs) {
            let (y, l) = chain(x, v, w.scale2);
            out.y.push(y);
            out.limit.push(l as f32);
        }
    }
    out
}

/// One output: the exact sum of x·v and L, both with the global scale.
pub fn chain(x: &[f32], v: &[f32], scale2: f32) -> (f64, f64) {
    let (mut c, mut l) = (0f64, 0f64);
    for s in 0..x.len() / 16 {
        let terms = (0..16).map(|i| x[input_of(s, i)] as f64 * v[input_of(s, i)] as f64);
        let (sum, size) = terms.fold((0f64, 0f64), |(s, z), t| (s + t, z + t.abs()));
        l += BC * c.abs() + BP * size;
        c += sum;
    }
    (c * scale2 as f64, l * 1.003 / (1u64 << 24) as f64 * scale2.abs() as f64)
}

/// Rule 1: how many outputs lie outside L and the rounding of the global scale; the largest and the root mean square error in units of L.
#[derive(Clone, Copy, Debug)]
pub struct Judged {
    pub outside: usize,
    pub largest: f64,
    pub mean: f64,
}

pub fn rule1(got: &[f32], want: &[f64], limit: &[f32]) -> Judged {
    assert!(got.len() == want.len() && got.len() == limit.len() && !got.is_empty());
    let (mut j, mut squares) = (Judged { outside: 0, largest: 0.0, mean: 0.0 }, 0f64);
    for ((&g, &y), &l) in got.iter().zip(want).zip(limit) {
        let (e, l) = ((g as f64 - y).abs(), l as f64);
        // NaN is outside: the comparison is written so that it fails.
        if !(e <= l + y.abs() / (1u64 << 24) as f64) {
            j.outside += 1;
        }
        let share = if e == 0.0 { 0.0 } else { e / l };
        j.largest = if share.is_nan() { f64::INFINITY } else { j.largest.max(share) };
        squares += share * share;
    }
    j.mean = (squares / got.len() as f64).sqrt();
    j
}

/// SwiGLU's product p against v g / (1 + exp(-g)) from the same FP32 sums g and v: how many lie above the limit, how many of these by less than one
/// rounding (NVIDIA documents `expf`'s error, but does not guarantee it: ASK), and the largest error in units of the limit.
pub fn swiglu_rule(gate: &[f32], up: &[f32], got: &[f32]) -> (usize, usize, f64) {
    assert!(got.len() == gate.len() && got.len() == up.len() && !got.is_empty());
    let (u, mut above, mut near, mut largest) = (1.0 / (1u64 << 24) as f64, 0, 0, 0f64);
    for ((&g, &v), &p) in gate.iter().zip(up).zip(got) {
        let exact = v as f64 * (g as f64 / (1.0 + (-(g as f64)).exp()));
        let limit = 8.01 * u * exact.abs() + 2f64.powi(-119) * v.abs() as f64 + 2f64.powi(-149);
        let e = (p as f64 - exact).abs();
        if !(e <= limit) {
            above += 1;
            near += usize::from(e < limit + u * exact.abs());
        }
        largest = if (e / limit).is_nan() { f64::INFINITY } else { largest.max(e / limit) };
    }
    (above, near, largest)
}

/// Rule 2: how many outputs are not the exact whole number.
pub fn rule2(got: &[f32], want: &[f64]) -> usize {
    assert!(got.len() == want.len() && !got.is_empty());
    got.iter().zip(want).filter(|(g, y)| **g as f64 != **y).count()
}

pub fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

// ------------------------------------------------------------------------------------------------------------- the inputs

/// Rule 2's rows: whole numbers from 1 to 64 with both signs, no zero.
pub fn whole_rows(rng: &mut Rng, rows: usize, inputs: usize) -> Vec<f32> {
    (0..rows * inputs).map(|_| rng.sign() * (1 + rng.below(64)) as f32).collect()
}

/// Rule 2's matrix: codes 1, 2, 3, 4 and 6 with both signs, all scales 1. Its rows repeat every [`BASE`] rows, so that few exact sums serve all
/// outputs. BASE is odd and no tile count divides it: an exchange of tiles, sides or units still shows.
pub const BASE: usize = 61;
pub fn whole_matrix(rng: &mut Rng, outputs: usize, inputs: usize) -> (Matrix, Vec<f32>) {
    let codes: Vec<u8> = (0..BASE * inputs).map(|_| [2, 4, 5, 6, 7][rng.below(5)] | (rng.below(2) * 8) as u8).collect();
    let values = codes.iter().map(|c| if c & 8 != 0 { -E2M1[(c & 7) as usize] } else { E2M1[(c & 7) as usize] }).collect();
    (Matrix::made(outputs, inputs, 1.0, |r, c| codes[r % BASE * inputs + c], |_, _| 0x38), values)
}

/// The exact sums of [`whole_matrix`], [rows][outputs]; no sum of magnitudes may reach 2^24.
pub fn whole_right(x: &[f32], base: &[f32], outputs: usize, inputs: usize) -> Vec<f64> {
    let mut y = Vec::with_capacity(x.len() / inputs * outputs);
    for x in x.chunks_exact(inputs) {
        let sums: Vec<f64> = base.chunks_exact(inputs).map(|w| {
            let (s, z) = x.iter().zip(w).fold((0i64, 0i64), |(s, z), (a, b)| (s + (a * b) as i64, z + (a * b).abs() as i64));
            assert!(z < 1 << 24, "a sum of magnitudes of {z}");
            s as f64
        }).collect();
        y.extend((0..outputs).map(|r| sums[r % BASE]));
    }
    y
}

pub fn as_bf16(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_bf16(x)).collect()
}

/// The tiles of one use, and its global scale. `inputs` is a multiple of 128.
pub fn matrix(pack: &Pack, entry: &str, inputs: usize) -> Matrix {
    let words: Vec<u32> = pack.bytes(entry).chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let f32s = |name: &str| -> Vec<f32> { pack.bytes(name).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect() };
    let scale2 = match entry.split_once('.') {
        Some((layer, of)) => f32s(&format!("{layer}.scale2"))[["attn.in", "attn.out", "mlp.in", "mlp.out"].iter().position(|u| *u == of).unwrap()],
        None => f32s("lm_head.scale2")[0],
    };
    let row_of_tiles = inputs / 128 * TILE_WORDS;
    assert!(words.len() % row_of_tiles == 0, "{entry}: {} words", words.len());
    Matrix { outputs: words.len() / row_of_tiles * 32, inputs, words, scale2 }
}
