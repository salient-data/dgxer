//! Launch shapes, variants and buffer sizes for the FP8 weight-streaming
//! kernels in `kernels/gemv.cu` and `kernels/hc.cu` (symbols in
//! [`crate::names`]). The packed weight layout is documented in
//! `kernels/stream.cuh`; in short, a weight with N rows and K inputs is
//! `strips(N) * 8 * K` bytes of FP8 codes plus `strips(N) * ceil(K / 128)`
//! FP32 scales.
//!
//! Every kernel here runs on [`GRID`] blocks, one per SM, and may be launched
//! with programmatic dependent launch. A kernel accepts up to 32 rows;
//! [`variant`] picks the symbol for M rows.

/// Blocks per launch: one per GB10 SM.
pub const GRID: u32 = 48;
pub const STRIP_ROWS: usize = 8;
pub const CHUNK_K: usize = 64;
pub const SCALE_K: usize = 128;
pub const MAX_ROWS: usize = 32;

/// Strips holding `rows` output rows.
pub fn strips(rows: usize) -> usize {
    rows.div_ceil(STRIP_ROWS)
}

/// FP8 bytes of a packed weight with `strips` strips and `k` inputs.
pub fn packed_bytes(strips: usize, k: usize) -> usize {
    assert_eq!(k % CHUNK_K, 0, "K must be a multiple of {CHUNK_K}");
    strips * STRIP_ROWS * k
}

/// FP32 scales of a packed weight.
pub fn scale_count(strips: usize, k: usize) -> usize {
    strips * k.div_ceil(SCALE_K)
}

/// Index into the `[_m8, _m16, _m32]` symbol arrays for `m` rows.
pub fn variant(m: usize) -> usize {
    match m {
        1..=8 => 0,
        9..=16 => 1,
        17..=32 => 2,
        _ => panic!("{m} rows: the decode GEMVs take 1..=32"),
    }
}

/// First strip of each segment of a fused weight whose segments have the
/// given row counts (each segment starts on a strip boundary).
pub fn segment_strips(rows: &[usize]) -> Vec<usize> {
    let mut s = 0;
    rows.iter()
        .map(|&r| {
            let first = s;
            s += strips(r);
            first
        })
        .collect()
}

/// `gemv_pack_fp8`: grid for one segment of `rows` rows and `k` inputs.
pub fn pack_grid(rows: usize, k: usize) -> (u32, u32, u32) {
    (rows.div_ceil(128) as u32, k.div_ceil(SCALE_K) as u32, 1)
}
pub const PACK_THREADS: u32 = 256;

/// `gemv_in_*`: K = 2560 inputs, BF16 out.
pub const IN_K: usize = 2560;
pub const IN_THREADS: u32 = 256;

/// `gemv_proj_out_*`: 6144 -> 2560.
pub const PROJ_OUT_K: usize = 6144;
pub const PROJ_OUT_N: usize = 2560;
pub const PROJ_OUT_THREADS: u32 = 512;
/// FP32 scratch `partial`.
pub const PROJ_OUT_PARTIAL_FLOATS: usize = 3 * MAX_ROWS * PROJ_OUT_N;
/// u32 scratch `counters`, zeroed once.
pub const PROJ_OUT_COUNTERS: usize = 16;

/// `gemv_lm_head_*`.
pub const LM_HEAD_K: usize = 2560;
pub const LM_HEAD_THREADS: u32 = 256;
pub const LM_TOPK: usize = 64;
/// u32 scratch `cand_key` and `cand_idx`, each.
pub const LM_CAND: usize = MAX_ROWS * GRID as usize * LM_TOPK;
/// float2 scratch `stats`.
pub const LM_STATS: usize = MAX_ROWS * GRID as usize;

/// `hc_pre_*`: 4 streams x 2560, rank 320.
pub const HC_STREAMS: usize = 4;
pub const HC_HIDDEN: usize = 2560;
pub const HC_RANK: usize = 320;
pub const HC_PRE_THREADS: u32 = 512;
/// Dynamic shared memory per block (`sizeof(hc::Smem)`).
pub const HC_PRE_SMEM_BYTES: u32 = 98304;
/// `hc_pre_x2_*`: `sizeof(hc::Smem) + sizeof(hc::SmemLo)` (the lo terms' scales).
pub const HC_PRE_X2_SMEM_BYTES: u32 = 99200;
/// Down strips with and without the injection rows (4 rows padded to a strip).
pub const HC_DOWN_STRIPS: usize = 41;
pub const HC_DOWN_STRIPS_FINAL: usize = 40;
/// FP32 scratch `P`, FP32 scratch `rrms`, BF16 scratch `act`.
pub const HC_P_FLOATS: usize = 16 * MAX_ROWS * 328;
pub const HC_RRMS_FLOATS: usize = MAX_ROWS * HC_STREAMS;
pub const HC_ACT_ELEMS: usize = MAX_ROWS * HC_RANK;

/// FP8x2: a BF16 weight stored as two FP8 terms, the layout of the BF16-dense
/// option (device side `gemv_pack_fp8x2` and the `_x2` kernels, layout
/// notes in `kernels/stream.cuh`).
///
/// Per 128 x 128 block (as the FP8 strip layout), with power-of-two scales:
///
/// ```text
/// s_hi = pow2(amax(W) / 448)   q_hi = e4m3_rn(W / s_hi)
/// R    = W - s_hi * q_hi        (exact in FP32)
/// s_lo = pow2(amax(R) / 448)   q_lo = e4m3_rn(R / s_lo)
/// ```
///
/// A BF16 element has 8 significant bits and q_hi keeps 4, so R has at most 4
/// significant bits and q_lo holds it exactly, for every element with
/// `|W| >= s_hi * 2^-6` (about 2^-14 of the block maximum). Smaller elements,
/// whose hi code is subnormal, keep an error of at most `s_hi * 2^-14` (about
/// 2^-22 of the block maximum). An x2 weight of `strips` strips holds the hi
/// term's codes and scales, then the lo term's: [`packed_bytes`](super::packed_bytes)
/// and [`scale_count`](super::scale_count) twice. Its first half is an
/// ordinary FP8 weight, which the prefill GEMMs read.
///
/// This module is the host reference for the GPU tests of `gemv_pack_fp8x2`,
/// and its unit tests check the exactness claim above.
pub mod x2 {
    /// Terms of an FP8x2 weight.
    pub const TERMS: usize = 2;

    /// Bytes of an FP8x2 weight's codes (both terms).
    pub fn packed_bytes(strips: usize, k: usize) -> usize {
        TERMS * super::packed_bytes(strips, k)
    }

    /// FP32 scales of an FP8x2 weight (both terms).
    pub fn scale_count(strips: usize, k: usize) -> usize {
        TERMS * super::scale_count(strips, k)
    }

    /// The value of E4M3 (e4m3fn) code `c`; 0x7F and 0xFF are NaN.
    pub fn e4m3_value(c: u8) -> f32 {
        let sign = if c & 0x80 != 0 { -1.0 } else { 1.0 };
        let (e, m) = ((c >> 3) & 0xF, c & 7);
        if e == 0xF && m == 7 {
            return f32::NAN;
        }
        let mag = if e == 0 { m as f32 / 8.0 * 2f32.powi(-6) } else { (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7) };
        sign * mag
    }

    /// E4M3 round to nearest even with saturation to +-448, as
    /// `__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3)`.
    pub fn e4m3_rn_sat(x: f32) -> u8 {
        let sign: u8 = if x.is_sign_negative() { 0x80 } else { 0 };
        let a = x.abs();
        if a >= 448.0 {
            return sign | 0x7E;
        }
        // Positive codes 0..=0x7E increase with their value: find the two
        // neighbours of a, then take the nearer one, ties to the even code.
        let (mut lo, mut hi) = (0u8, 0x7Eu8);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if e4m3_value(mid) <= a { lo = mid } else { hi = mid }
        }
        let (dl, dh) = (a - e4m3_value(lo), e4m3_value(hi) - a);
        let c = if dl < dh || (dl == dh && lo & 1 == 0) { lo } else { hi };
        if c == 0 { 0 } else { sign | c }
    }

    /// The smallest power of two p with `amax / p <= 448` (1 for amax 0), with
    /// amax floored at 1e-30 as the device packer does.
    pub fn pow2_scale(amax: f32) -> f32 {
        if amax <= 0.0 {
            return 1.0;
        }
        let r = amax.max(1e-30) / 448.0;
        let mut p = 2f32.powi(r.log2().floor() as i32);
        while p < r {
            p *= 2.0;
        }
        while p / 2.0 >= r {
            p /= 2.0;
        }
        p
    }

    /// One block's two terms: codes and scale of the hi term, then of the lo term.
    pub struct Split {
        pub q_hi: Vec<u8>,
        pub s_hi: f32,
        pub q_lo: Vec<u8>,
        pub s_lo: f32,
    }

    impl Split {
        /// Element `i` rebuilt from the two terms.
        pub fn value(&self, i: usize) -> f32 {
            self.s_hi * e4m3_value(self.q_hi[i]) + self.s_lo * e4m3_value(self.q_lo[i])
        }
    }

    /// Splits one block of BF16 values (given as f32) into its two terms.
    pub fn split(w: &[f32]) -> Split {
        let amax = w.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let s_hi = pow2_scale(amax);
        let q_hi: Vec<u8> = w.iter().map(|&v| e4m3_rn_sat(v / s_hi)).collect();
        let r: Vec<f32> = w.iter().zip(&q_hi).map(|(&v, &q)| v - s_hi * e4m3_value(q)).collect();
        let s_lo = pow2_scale(r.iter().fold(0f32, |a, &v| a.max(v.abs())));
        let q_lo = r.iter().map(|&v| e4m3_rn_sat(v / s_lo)).collect();
        Split { q_hi, s_hi, q_lo, s_lo }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn bf16_round(x: f32) -> f32 {
            let u = x.to_bits();
            f32::from_bits((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF_0000)
        }

        /// A small deterministic generator (xorshift64*), standard normal by Box-Muller.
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
        }

        #[test]
        fn e4m3_round_trips_every_finite_code() {
            for c in 0u8..=0xFE {
                if c & 0x7F == 0x7F {
                    continue;
                }
                let v = e4m3_value(c);
                let back = e4m3_rn_sat(v);
                // +0 and -0 both encode as code 0.
                assert!(back == c || (v == 0.0 && back == 0), "code {c:#04x} value {v} -> {back:#04x}");
            }
            assert_eq!(e4m3_value(0x7E), 448.0);
            assert_eq!(e4m3_rn_sat(1e6), 0x7E);
            assert_eq!(e4m3_rn_sat(-1e6), 0xFE);
            // Ties go to the even code: 1.0625 lies halfway between 1.0 (0x38) and 1.125 (0x39),
            // 1.1875 between 1.125 (0x39) and 1.25 (0x3A).
            assert_eq!(e4m3_rn_sat(1.0625), 0x38);
            assert_eq!(e4m3_rn_sat(1.1875), 0x3A);
        }

        #[test]
        fn pow2_scale_is_the_smallest_power_of_two() {
            for amax in [448.0f32, 448.1, 1.0, 0.75, 3.5e-3, 1e-20, 7.0e4] {
                let p = pow2_scale(amax);
                assert_eq!(p.to_bits() & 0x007F_FFFF, 0, "{amax}: {p} is not a power of two");
                assert!(amax / p <= 448.0 && amax / (p / 2.0) > 448.0, "{amax}: {p}");
            }
            assert_eq!(pow2_scale(0.0), 1.0);
        }

        /// The exactness claim of the module documentation, on BF16 blocks shaped
        /// like dense weights (Gaussian with a few 30x outliers) at 16 magnitudes.
        #[test]
        fn two_terms_reproduce_bf16_blocks() {
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
            let (mut inexact, mut total) = (0usize, 0usize);
            for blk in 0..200 {
                let scale = 2f32.powi(-12 + (blk % 16) as i32);
                let w: Vec<f32> = (0..128 * 128)
                    .map(|i| bf16_round(rng.normal() * scale * if i % 997 == 0 { 30.0 } else { 1.0 }))
                    .collect();
                let s = split(&w);
                assert!(s.s_lo <= s.s_hi / 16.0, "block {blk}: s_lo {} s_hi {}", s.s_lo, s.s_hi);
                for (i, &v) in w.iter().enumerate() {
                    let err = (s.value(i) - v).abs();
                    if v.abs() >= s.s_hi * 2f32.powi(-6) {
                        assert_eq!(s.value(i), v, "block {blk} elem {i}: element above s_hi 2^-6 not exact");
                    } else {
                        assert!(err <= s.s_hi * 2f32.powi(-14), "block {blk} elem {i}: {v} vs {} (s_hi {})", s.value(i), s.s_hi);
                    }
                    inexact += (err > 0.0) as usize;
                    total += 1;
                }
            }
            assert!((inexact as f64) < 1e-2 * total as f64, "{inexact} of {total} inexact");
        }

        /// One FP8 term (the FP8 pack's precision) is far from BF16; two are not.
        #[test]
        fn one_term_is_not_enough() {
            let mut rng = Rng(7);
            let w: Vec<f32> = (0..128 * 128).map(|_| bf16_round(rng.normal() * 0.02)).collect();
            let s = split(&w);
            let rel = |f: &dyn Fn(usize) -> f32| {
                let (mut num, mut den) = (0f64, 0f64);
                for (i, &v) in w.iter().enumerate() {
                    num += ((f(i) - v) as f64).powi(2);
                    den += (v as f64).powi(2);
                }
                (num / den).sqrt()
            };
            let one = rel(&|i| s.s_hi * e4m3_value(s.q_hi[i]));
            let two = rel(&|i| s.value(i));
            assert!(one > 1e-2, "one term rel L2 {one}");
            assert!(two < 1e-6, "two terms rel L2 {two}");
        }

        #[test]
        fn sizes_are_twice_the_fp8_layout() {
            assert_eq!(packed_bytes(2060, 2560), 2 * super::super::packed_bytes(2060, 2560));
            assert_eq!(scale_count(1280, 320), 2 * 1280 * 3);
        }
    }
}
