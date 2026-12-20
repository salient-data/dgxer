//! The bf16 pack check (`examples/pack_verify_bf16.rs`) is not vacuous: its comparisons pass on the host packing
//! and fail on a flipped byte, a nonzero pad row, gate and up swapped, and a piece read one strip off. CPU only.

#[allow(dead_code)]
#[path = "../examples/pack_verify_bf16.rs"]
mod pvb;

use dgx_moe::{HIDDEN, INTER, host_t16};

/// Deterministic BF16 bit patterns, none zero (so a value moved onto a pad slot is seen).
fn data(n: usize, seed: u64) -> Vec<u16> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            0x3C00 | (s as u16 & 0x03FF) | 1
        })
        .collect()
}

fn bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn strip_check_passes_the_host_pack_and_fails_corruptions() {
    let (rows, k) = (20, 128); // 3 strips, the last one 4 rows of data and 4 pad rows
    let src = data(rows * k, 1);
    let good = bytes(&dgx_kernels::dense::bf16w::pack(&src, rows, k));
    assert_eq!(pvb::strip_mismatches(&good, &src, rows, k), 0);
    let mut flip = good.clone();
    flip[777] ^= 0x10;
    assert!(pvb::strip_mismatches(&flip, &src, rows, k) > 0, "a flipped byte passes");
    // A nonzero pad value (row 23 of the last strip): pad rows are compared.
    let mut pad = good.clone();
    let i = dgx_kernels::dense::bf16w::index(k / 64, 23, 5);
    pad[2 * i] = 1;
    assert!(pvb::strip_mismatches(&pad, &src, rows, k) > 0, "a nonzero pad row passes");
    assert!(pvb::strip_mismatches(&good[..good.len() - 2], &src, rows, k) > 0, "a short piece passes");
}

#[test]
fn piece_read_one_strip_off_fails() {
    // One entry of two pieces: 16 rows at strip 0 and 12 rows at strip 2 (4 strips).
    let k = 128;
    let (a, b) = (data(16 * k, 2), data(12 * k, 3));
    let mut entry = bytes(&dgx_kernels::dense::bf16w::pack(&a, 16, k));
    entry.extend(bytes(&dgx_kernels::dense::bf16w::pack(&b, 12, k)));
    let at = |strip0: usize, rows: usize| {
        let (off, len) = pvb::piece_range(strip0, rows, k);
        entry[off as usize..(off + len) as usize].to_vec()
    };
    assert_eq!(pvb::strip_mismatches(&at(0, 16), &a, 16, k), 0);
    assert_eq!(pvb::strip_mismatches(&at(2, 12), &b, 12, k), 0);
    assert!(pvb::strip_mismatches(&at(1, 12), &b, 12, k) > 0, "the second piece read from strip 1 passes");
    assert!(pvb::strip_mismatches(&at(1, 16), &a, 16, k) > 0, "the first piece read from strip 1 passes");
}

#[test]
fn t16_check_passes_the_host_layout_and_fails_corruptions() {
    let (g, u, d) = (data(INTER * HIDDEN, 4), data(INTER * HIDDEN, 5), data(HIDDEN * INTER, 6));
    let good = host_t16(&g, &u, &d);
    assert_eq!(pvb::t16_mismatches(&good, &g, &u, &d), 0);
    assert!(pvb::t16_mismatches(&host_t16(&u, &g, &d), &g, &u, &d) > 0, "gate and up swapped passes");
    let mut flip = good.clone();
    flip[good.len() - 3] ^= 0x01;
    assert!(pvb::t16_mismatches(&flip, &g, &u, &d) > 0, "a flipped byte in down passes");
    assert!(pvb::t16_mismatches(&good[1..], &g, &u, &d) > 0, "a short slot passes");
}
