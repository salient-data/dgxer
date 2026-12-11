//! Rotary-position table in BF16, uploaded to the GPU once at engine start-up.
//!
//! # Layout
//!
//! [`cos_sin_table`] returns `positions * 64` BF16 bit patterns, row-major `[positions][64]`.
//! Row `p` holds `cos(phi(p, k))` for `k = 0..32` in words `0..32`, then `sin(phi(p, k))` for
//! `k = 0..32` in words `32..64`. The GPU reads row `p` at word offset `p * 64`.
//!
//! # Arithmetic
//!
//! Every step is a single-precision (f32) operation, rounded on its own to nearest-even.
//! Nothing is evaluated in f64 and rounded afterwards, because that changes bits.
//!
//! 1. The base is `b = theta as f32`.
//! 2. The rotation rate for column `k` is `w(k) = 1 / b^(k/32)`, a reciprocal of a power and
//!    never a power with a negative exponent:
//!    - `k = 0`: `w = 1.0` exactly;
//!    - `k = 16`: `w = 1 / |sqrt(b)|`, using the correctly rounded square root with its sign
//!      cleared, and `+inf` for the root when `b` is `-inf`;
//!    - other `k`: `w = 1 / powf(b, k/32)`, the target C library's single-precision `powf`.
//! 3. The angle is `phi(p, k) = (p as f32) * w(k)`.
//! 4. The table entries are the C library's single-precision `cosf(phi)` and `sinf(phi)`, one
//!    call each, rounded to BF16 (nearest, ties to an even BF16 pattern).
//!
//! The C library's `powf`, `cosf` and `sinf` are not correctly rounded in every case, so the
//! table's bits depend on the C library version. The rates are computed once per table: 30
//! `powf` calls and one square root, then 64 trigonometric calls per position.

use std::hint::black_box;

/// Number of rotation rates, and of cosines (and of sines) in a row.
const PAIRS: usize = 32;

/// Number of BF16 words in one row: the cosines followed by the sines.
const ROW_WORDS: usize = 2 * PAIRS;

/// Builds the BF16 cosine/sine table for positions `0..positions` with rotary base `theta`.
///
/// The result has exactly `positions * 64` words; `positions == 0` gives an empty vector.
/// The function is pure: equal inputs give equal bits.
pub fn cos_sin_table(positions: usize, theta: f64) -> Vec<u16> {
    let rates = rotation_rates(theta);
    let mut table = Vec::with_capacity(positions * ROW_WORDS);
    let mut angles = [0.0f32; PAIRS];
    for position in 0..positions {
        let t = position as f32;
        for (angle, &rate) in angles.iter_mut().zip(rates.iter()) {
            *angle = t * rate;
        }
        table.extend(angles.iter().map(|&angle| bf16_bits(angle.cos())));
        table.extend(angles.iter().map(|&angle| bf16_bits(angle.sin())));
    }
    table
}

/// Computes the 32 rotation rates `1 / b^(k/32)` for `b = theta as f32`.
///
/// The base and each `powf` exponent pass through `black_box`, so the optimiser can neither
/// evaluate the C library calls at compile time for a constant `theta` nor rewrite a `powf`
/// into another function. Columns 0 and 16 are written out explicitly instead.
fn rotation_rates(theta: f64) -> [f32; PAIRS] {
    let base: f32 = black_box(theta as f32);
    let mut rates = [0.0f32; PAIRS];
    for (k, rate) in rates.iter_mut().enumerate() {
        *rate = match k {
            0 => 1.0,
            16 => 1.0 / root_magnitude(base),
            _ => {
                let exponent: f32 = black_box(k as f32 / PAIRS as f32);
                1.0 / base.powf(exponent)
            }
        };
    }
    rates
}

/// The square root of `x` with its sign cleared, and `+inf` for `x = -inf`.
fn root_magnitude(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        f32::INFINITY
    } else {
        x.sqrt().abs()
    }
}

/// Rounds an f32 to the nearest BF16 bit pattern, breaking ties towards an even pattern.
///
/// Exact for finite inputs; a value above the largest BF16 rounds to infinity. NaN inputs do
/// not occur in the table; for them the result is unspecified, but the function never panics.
fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let keep_odd = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + keep_odd) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATES_1E7: [u32; 32] = [
        0x3F800000, 0x3F1AB32B, 0x3EBAF81B, 0x3E61F835,
        0x3E088D77, 0x3DA50956, 0x3D47763F, 0x3CF11177,
        0x3C91AD39, 0x3C301052, 0x3BD4CA15, 0x3B80967D,
        0x3B1B690D, 0x3ABBD3ED, 0x3A6301E2, 0x3A092E02,
        0x39A5CB60, 0x394860C1, 0x38F22CE2, 0x3892587E,
        0x3830DF52, 0x37D5C441, 0x37812DAB, 0x371C1FC4,
        0x36BCB0C1, 0x36640CC6, 0x3609CF4A, 0x35A68E4C,
        0x35494C57, 0x34F3499D, 0x3493048E, 0x3431AF44,
    ];
    const ROW_1: [u16; 64] = [
        0x3F0A, 0x3F53, 0x3F6F, 0x3F7A, 0x3F7E, 0x3F7F, 0x3F80, 0x3F80,
        0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80,
        0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80,
        0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80,
        0x3F57, 0x3F11, 0x3EB7, 0x3E60, 0x3E08, 0x3DA5, 0x3D47, 0x3CF1,
        0x3C92, 0x3C30, 0x3BD5, 0x3B81, 0x3B1B, 0x3ABC, 0x3A63, 0x3A09,
        0x39A6, 0x3948, 0x38F2, 0x3892, 0x3831, 0x37D6, 0x3781, 0x371C,
        0x36BD, 0x3664, 0x360A, 0x35A7, 0x3549, 0x34F3, 0x3493, 0x3432,
    ];
    const ROW_100: [u16; 64] = [
        0x3F5D, 0xBF3D, 0x3EC2, 0xBF7F, 0x3F38, 0xBE50, 0x3E20, 0xBF7B,
        0xBE53, 0x3EF4, 0x3F4C, 0x3F6D, 0x3F79, 0x3F7D, 0x3F7F, 0x3F80,
        0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80,
        0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80,
        0xBF02, 0xBF2C, 0xBF6D, 0xBD9C, 0x3F32, 0x3F7B, 0xBF7D, 0x3E4A,
        0x3F7B, 0x3F61, 0x3F1B, 0x3EC4, 0x3E71, 0x3E12, 0x3DB1, 0x3D56,
        0x3D02, 0x3C9D, 0x3C3D, 0x3BE5, 0x3B8A, 0x3B27, 0x3ACA, 0x3A74,
        0x3A13, 0x39B2, 0x3957, 0x3902, 0x389D, 0x383E, 0x37E6, 0x378B,
    ];
    const ROW_4095: [u16; 64] = [
        0xBD87, 0x3F0E, 0x3F80, 0x3EDF, 0x3F59, 0xBF7E, 0xBD9F, 0x3EDD,
        0xBF58, 0x3F80, 0x3DE4, 0xBF6F, 0xBF76, 0x3F6A, 0xBF6B, 0xBF0B,
        0x3E8B, 0x3F36, 0x3F64, 0x3F76, 0x3F7C, 0x3F7F, 0x3F7F, 0x3F80,
        0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80,
        0xBF7F, 0xBF55, 0xBC25, 0xBF67, 0xBF08, 0xBE00, 0xBF7F, 0x3F67,
        0xBF09, 0x3CBC, 0x3F7E, 0xBEB5, 0xBE90, 0xBECE, 0xBECA, 0x3F57,
        0x3F76, 0x3F35, 0x3EE9, 0x3E90, 0x3E30, 0x3DD5, 0x3D81, 0x3D1C,
        0x3CBD, 0x3C64, 0x3C0A, 0x3BA7, 0x3B49, 0x3AF3, 0x3A93, 0x3A32,
    ];
    const ROW_262143: [u16; 64] = [
        0xBF1C, 0x3F6C, 0xBF6E, 0x3E8A, 0xBF2D, 0x3F5E, 0xBEAF, 0xBCDD,
        0x3F62, 0xBF0A, 0x3F68, 0xBE30, 0x3F6C, 0x3E6D, 0x3F30, 0x3EFE,
        0x3EB2, 0x3F7C, 0x3ED4, 0x3F59, 0x3D71, 0x3F6C, 0xBF20, 0xBF43,
        0x3DC6, 0x3F21, 0x3F5C, 0x3F73, 0x3F7B, 0x3F7E, 0x3F7F, 0x3F80,
        0x3F4B, 0x3EC5, 0xBEBB, 0xBF77, 0xBF3D, 0x3EFE, 0xBF71, 0xBF80,
        0xBEF0, 0x3F57, 0xBED8, 0xBF7C, 0xBEC6, 0xBF79, 0x3F3A, 0xBF5E,
        0x3F70, 0xBE2E, 0xBF69, 0xBF07, 0xBF80, 0x3EC6, 0xBF48, 0x3F25,
        0x3F7F, 0x3F47, 0x3F03, 0x3EA4, 0x3E48, 0x3DF3, 0x3D93, 0x3D32,
    ];

    const SHA256_N16: &str = "0c3542fedb2de48773042d909ed36907f84a41dc9b67c182b14087cc14bf0ab1";
    const SHA256_N4112: &str = "2a0b78887aa18affddd9ca9383731f6634b84c4dc01266a3fd4bdf9fb6e7c088";
    const SHA256_N262160: &str = "32699128d28912739c0f07436747134601c05346cf29a2c1972062030cf64ae4";

    const THETA: f64 = 1e7;

    fn row(table: &[u16], position: usize) -> &[u16] {
        &table[position * ROW_WORDS..(position + 1) * ROW_WORDS]
    }

    fn table_sha256(table: &[u16]) -> String {
        let bytes: Vec<u8> = table.iter().flat_map(|word| word.to_le_bytes()).collect();
        sha256_hex(&bytes)
    }

    /// Plain SHA-256 (FIPS 180-4), used only to compare whole tables with known digests.
    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4,
            0xAB1C5ED5, 0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE,
            0x9BDC06A7, 0xC19BF174, 0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F,
            0x4A7484AA, 0x5CB0A9DC, 0x76F988DA, 0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7,
            0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967, 0x27B70A85, 0x2E1B2138, 0x4D2C6DFC,
            0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85, 0xA2BFE8A1, 0xA81A664B,
            0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070, 0x19A4C116,
            0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
            0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7,
            0xC67178F2,
        ];
        let mut state: [u32; 8] = [
            0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB,
            0x5BE0CD19,
        ];

        let bit_length = (data.len() as u64).wrapping_mul(8);
        let mut message = data.to_vec();
        message.push(0x80);
        while message.len() % 64 != 56 {
            message.push(0);
        }
        message.extend_from_slice(&bit_length.to_be_bytes());

        for block in message.chunks_exact(64) {
            let mut w = [0u32; 64];
            for (slot, chunk) in w.iter_mut().zip(block.chunks_exact(4)) {
                *slot = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }

            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
            for i in 0..64 {
                let sigma1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let choose = (e & f) ^ (!e & g);
                let t1 = h
                    .wrapping_add(sigma1)
                    .wrapping_add(choose)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let sigma0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let majority = (a & b) ^ (a & c) ^ (b & c);
                let t2 = sigma0.wrapping_add(majority);
                h = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            for (slot, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
                *slot = slot.wrapping_add(value);
            }
        }

        state.iter().map(|word| format!("{word:08x}")).collect()
    }

    #[test]
    fn sha256_known_answers() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn zero_positions_give_an_empty_table() {
        assert!(cos_sin_table(0, THETA).is_empty());
    }

    #[test]
    fn length_is_positions_times_64() {
        for positions in [1, 3, 16, 17] {
            assert_eq!(cos_sin_table(positions, THETA).len(), positions * 64);
        }
    }

    #[test]
    fn repeated_calls_give_identical_bits() {
        assert_eq!(cos_sin_table(257, THETA), cos_sin_table(257, THETA));
    }

    #[test]
    fn rates_match_spec_at_1e7() {
        let rates = rotation_rates(THETA);
        for (k, (&rate, &expected)) in rates.iter().zip(RATES_1E7.iter()).enumerate() {
            assert_eq!(rate.to_bits(), expected, "rate k={k}");
        }
    }

    #[test]
    fn column_16_uses_the_square_root_not_powf() {
        // At this base, powf(b, 0.5) is 0x465F8A90 but the square root is 0x465F8A8F.
        let theta: f64 = 204_679_952.0;
        assert_eq!((theta as f32).to_bits(), 0x4D43_32B1);
        assert_eq!(rotation_rates(theta)[16].to_bits(), 0x3892_95FF);
    }

    #[test]
    fn root_magnitude_special_cases() {
        assert_eq!(root_magnitude(f32::NEG_INFINITY), f32::INFINITY);
        assert_eq!(root_magnitude(-0.0).to_bits(), 0);
        assert_eq!(root_magnitude(4.0), 2.0);
    }

    #[test]
    fn bf16_rounding() {
        let cases: [(u32, u16); 10] = [
            (0x3F80_0000, 0x3F80),
            (0x3F3C_7FFF, 0x3F3C),
            (0x3F3C_8000, 0x3F3C), // tie, kept pattern even
            (0x3F3C_8001, 0x3F3D),
            (0x3F3D_8000, 0x3F3E), // tie, kept pattern odd
            (0xBF3C_8000, 0xBF3C),
            (0xBF3D_8000, 0xBF3E),
            (0x7F7F_FFFF, 0x7F80), // above the BF16 maximum
            (0x8000_0000, 0x8000),
            (0x0000_0000, 0x0000),
        ];
        for (input, expected) in cases {
            assert_eq!(bf16_bits(f32::from_bits(input)), expected, "input {input:#010x}");
        }
    }

    #[test]
    fn row_zero_is_all_cosine_one_and_sine_zero() {
        let table = cos_sin_table(1, THETA);
        assert!(table[..PAIRS].iter().all(|&w| w == 0x3F80));
        assert!(table[PAIRS..].iter().all(|&w| w == 0x0000));
    }

    #[test]
    fn small_table_hash() {
        assert_eq!(table_sha256(&cos_sin_table(16, THETA)), SHA256_N16);
    }

    #[test]
    fn tool_sized_table_rows_and_hash() {
        let table = cos_sin_table(4112, THETA);
        assert_eq!(row(&table, 1), &ROW_1[..]);
        assert_eq!(row(&table, 100), &ROW_100[..]);
        assert_eq!(row(&table, 4095), &ROW_4095[..]);
        assert_eq!(table_sha256(&table), SHA256_N4112);
    }

    #[test]
    fn rounding_sensitive_sine_at_row_2370() {
        let rate = rotation_rates(THETA)[6];
        let angle = 2370.0f32 * rate;
        assert_eq!(angle.to_bits(), 0x42E6_D296);
        // One ULP above the BF16 midpoint, so the word rounds up.
        assert_eq!(angle.sin().to_bits(), 0x3F3C_8001);
        let table = cos_sin_table(2371, THETA);
        assert_eq!(row(&table, 2370)[PAIRS + 6], 0x3F3D);
    }

    #[test]
    fn release_sized_table_rows_and_hash() {
        let positions = 262_160;
        let table = cos_sin_table(positions, THETA);
        assert_eq!(table.len(), positions * ROW_WORDS);
        assert_eq!(row(&table, 262_143), &ROW_262143[..]);
        assert_eq!(table_sha256(&table), SHA256_N262160);
    }
}
