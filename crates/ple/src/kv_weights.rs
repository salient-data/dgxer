//! The device layout of the PLE layer's key and value projections for the
//! `ple_kv` kernel (kernels/ple.cu).

/// PLE embedding width = hidden size (ple.cu static_asserts PLE_DIM == HIDDEN).
pub const H: usize = dgx_shapes::HIDDEN;
const _: () = assert!(dgx_shapes::PLE_DIM == dgx_shapes::HIDDEN);
/// Key outputs: one per channel of the HC-stream state (4 x H).
pub const KEY_OUT: usize = dgx_shapes::HC * H;

/// Tiles `[key_proj (KEY_OUT x H); value_proj (H x H)]`, BF16 bits,
/// into `ple_kv`'s layout: `[tile][kb][j][lane][8]` elements. Tile `T` covers
/// output rows `16T .. 16T + 16` and `kb` the 64-wide k-block. Lane
/// `(g, t) = (lane / 4, lane % 4)` reads 16-byte vectors j = 0..3: row
/// `16T + g` at k = `64kb + 16t` and `+ 8`, then row `16T + g + 8` likewise.
/// Each of a warp's load instructions then reads one contiguous 512 bytes.
pub fn tile(key: &[u16], value: &[u16]) -> Vec<u16> {
    assert_eq!(key.len(), KEY_OUT * H);
    assert_eq!(value.len(), H * H);
    let row = |r: usize| if r < KEY_OUT { &key[r * H..][..H] } else { &value[(r - KEY_OUT) * H..][..H] };
    let mut out = Vec::with_capacity(key.len() + value.len());
    for tile in 0..(KEY_OUT + H) / 16 {
        for kb in 0..H / 64 {
            for j in 0..4 {
                for lane in 0..32 {
                    let (g, t) = (lane / 4, lane % 4);
                    let r = 16 * tile + g + 8 * (j / 2);
                    out.extend_from_slice(&row(r)[64 * kb + 16 * t + 8 * (j % 2)..][..8]);
                }
            }
        }
    }
    out
}
