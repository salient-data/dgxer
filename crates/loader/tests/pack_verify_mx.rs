//! CPU tests of `examples/pack_verify.rs` checks 3 and 4 (MXFP8 dense weights, the draft head): a correct synthetic pack
//! passes, and each single wrong byte, scale or misplaced row fails.

#[allow(dead_code)]
#[path = "../examples/pack_verify.rs"]
mod pack_verify;

use dgx_kernels::dense::{self, x2::e4m3_rn_sat};
use pack_verify::{Mx, check_draft_rows, check_strips, e4m3, requant, strip_index};

/// `rows` x `k` codes over the whole finite E4M3 range with exponents that vary by `spread` per 32 inputs.
fn matrix(rows: usize, k: usize, spread: u64) -> Mx {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        s >> 33
    };
    let codes = (0..rows * k).map(|_| next() as u8).map(|c| if c & 0x7f == 0x7f { c ^ 1 } else { c }).collect();
    let scales = (0..rows * k / 32).map(|_| 110 + (next() % spread) as u8).collect();
    Mx { rows, k, codes, scales }
}

/// The strip layout of `m` starting at `strip0` of an entry with `strips` strips.
fn pack(m: &Mx, strip0: usize, strips: usize) -> (Vec<u8>, Vec<f32>) {
    let want = requant(m);
    let ksb = m.k.div_ceil(128);
    let mut codes = vec![0u8; dense::packed_bytes(strips, m.k)];
    let mut scales = vec![0f32; dense::scale_count(strips, m.k)];
    for r in 0..m.rows {
        for c in 0..m.k {
            codes[strip_index(m.k / 64, strip0 * 8 + r, c)] = want.codes[r * m.k + c];
        }
    }
    for st in 0..m.rows.div_ceil(8) {
        for b in 0..ksb {
            scales[(strip0 + st) * ksb + b] = want.scales[st / 16 * ksb + b];
        }
    }
    (codes, scales)
}

/// The FP8 strip index is a bijection, and it has the fragment order of kernels/stream.cuh: lane 4g + q's word t holds
/// inputs 16t + 2q, + 1, + 8, + 9.
#[test]
fn strip_index_matches_the_layout() {
    let (rows, k) = (24, 320);
    let mut seen = vec![false; rows * k];
    for r in 0..rows {
        for c in 0..k {
            let i = strip_index(k / 64, r, c);
            assert!(!seen[i], "W[{r}][{c}] collides at {i}");
            seen[i] = true;
        }
    }
    assert!(seen.iter().all(|&s| s));
    for g in 0..8 {
        for q in 0..4 {
            for t in 0..4 {
                let word = ((k / 64 + 1) * 32 + 4 * g + q) * 16 + 4 * t; // strip 1, chunk 1
                for (j, c) in [2 * q, 2 * q + 1, 2 * q + 8, 2 * q + 9].into_iter().enumerate() {
                    assert_eq!(strip_index(k / 64, 8 + g, 64 + 16 * t + c), word + j);
                }
            }
        }
    }
}

/// With one exponent for the whole matrix the power-of-two repack loses nothing; with exponents far apart it loses only
/// values that fall below the new block's normal range, by at most half its smallest step.
#[test]
fn requant_keeps_every_normal_value() {
    let m = matrix(256, 256, 1);
    assert_eq!(requant(&m).inexact, 0);
    let m = matrix(200, 320, 12);
    let r = requant(&m);
    assert!(r.inexact > 0, "exponents 12 binades apart must reach the subnormal range");
    let kb = m.k.div_ceil(128);
    let mut off = 0;
    for row in 0..m.rows {
        for c in 0..m.k {
            let s = r.scales[row / 128 * kb + c / 128];
            let (got, want) = (e4m3(r.codes[row * m.k + c]) * s, m.value(row, c));
            if got != want {
                off += 1;
                assert!(want.abs() < s * 2f32.powi(-6), "row {row} column {c}: {want} in a block of scale {s} is a normal value");
                assert!((got - want).abs() <= s * 2f32.powi(-10));
            }
        }
    }
    assert_eq!(off, r.inexact);
}

#[test]
fn strips_pass_and_each_fault_fails() {
    // Rows that end inside a strip and inside a block, after another segment, and a last block of 64 inputs.
    let m = matrix(140, 320, 12);
    let (strip0, strips) = (16, 16 + 18);
    let want = requant(&m);
    let (codes, scales) = pack(&m, strip0, strips);
    assert_eq!(check_strips(&codes, &scales, strip0, &m, &want), None);
    let at = |r: usize, c: usize| strip_index(5, strip0 * 8 + r, c);

    let mut bad = codes.clone();
    bad[at(139, 319)] ^= 1;
    assert!(check_strips(&bad, &scales, strip0, &m, &want).is_some(), "a wrong last code");
    let mut bad = codes.clone();
    bad[at(141, 5)] = 0x38;
    assert!(check_strips(&bad, &scales, strip0, &m, &want).is_some(), "a padding row that is not zero");
    let mut bad = scales.clone();
    bad[(strip0 + 17) * 3 + 2] *= 2.0;
    assert!(check_strips(&codes, &bad, strip0, &m, &want).is_some(), "a wrong last scale");
    assert!(check_strips(&codes, &scales, strip0 - 1, &m, &want).is_some(), "a segment one strip away");
    // The scales of the wrong inputs: read [N][K/32] with a shifted row.
    let mut other = Mx { rows: m.rows, k: m.k, codes: m.codes.clone(), scales: m.scales.clone() };
    other.scales.rotate_left(m.k / 32);
    assert!(check_strips(&codes, &scales, strip0, &other, &requant(&other)).is_some(), "scales one row off");
}

/// The draft head's rule on the CPU, then a check of it, and faults.
#[test]
fn draft_rows_pass_and_each_fault_fails() {
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let (rows, k) = (30usize, 128usize); // 30 rows of 32: two padding rows
    let m = matrix(32, k, 4);
    let src: Vec<f32> = (0..rows * k).map(|i| m.value(i / k, i % k)).collect();
    let g = src.iter().fold(0f32, |a, x| a.max(x.abs())) / (6.0 * 448.0);
    let mut codes = vec![0u8; 32 * k / 2];
    let mut scales = vec![0u8; 32 * k / 16];
    for i in 0..rows * k / 16 {
        let v = &src[i * 16..i * 16 + 16];
        scales[i] = e4m3_rn_sat(v.iter().fold(0f32, |a, x| a.max(x.abs())) / 6.0 / g);
        let sf = e4m3(scales[i]) * g;
        for (j, x) in v.iter().enumerate() {
            let y = if sf > 0.0 { x / sf } else { 0.0 };
            let best = (0..8).min_by(|&a, &b| (y.abs() - E2M1[a]).abs().total_cmp(&(y.abs() - E2M1[b]).abs())).unwrap() as u8;
            let c = if y < 0.0 { best | 8 } else { best };
            codes[(i * 16 + j) / 2] |= c << (4 * (j & 1));
        }
    }
    let ok = |c: &[u8], s: &[u8], src: &[f32], g: f32| check_draft_rows(c, s, src, k, g, 0);
    assert_eq!(ok(&codes, &scales, &src, g), None);

    // Every one-step change of a nonzero code is caught, unless the source lies exactly between the two.
    let i = (0..rows * k).find(|&i| codes[i / 2] >> (4 * (i & 1)) & 7 == 7).unwrap();
    let mut bad = codes.clone();
    bad[i / 2] ^= 1 << (4 * (i & 1)); // 6 -> 4 of the block's largest value
    assert!(ok(&bad, &scales, &src, g).is_some(), "a code one step off");
    let mut bad = scales.clone();
    bad[7] ^= 1;
    assert!(ok(&codes, &bad, &src, g).is_some(), "a wrong block scale");
    let mut bad = codes.clone();
    bad[30 * k / 2] = 1;
    assert!(ok(&bad, &scales, &src, g).is_some(), "a padding row that is not zero");
    assert!(ok(&codes, &scales, &src[k..], g).is_some(), "rows one off");
    assert!(ok(&codes, &scales, &src, g * 1.2).is_some(), "a wrong global scale");
}
