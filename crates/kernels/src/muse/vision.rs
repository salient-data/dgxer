//! Sizes, launch grids, orders and tables of the picture encoder's kernels (kernels/muse/vision.cu).

use std::ffi::CStr;

pub const HIDDEN: usize = 1536;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 96;
/// A row of qkv: q, k and v, each `HEADS x HEAD_DIM`.
pub const QKV: usize = 3 * HIDDEN;
/// The position table has SIDE x SIDE places, and a window as many patches.
pub const SIDE: usize = 32;
/// Rotary frequencies of an axis.
pub const FREQS: usize = HEAD_DIM / 4;
/// Most patches on a side of a picture: 4,096 cells of 2 x 2.
pub const MAX_SIDE: usize = 8192;

/// `muse_vit_pos(const bf16* table, const u32* ids, int rows, int h, int w, bf16* out)`, grid [`elem_grid`]`(rows x 1536)` x 256.
pub const POS: &CStr = c"muse_vit_pos";
/// `muse_vit_norm(const bf16* x, const bf16* w, const bf16* b, const int* to, int rows, bf16* y)`, grid [`norm_grid`] x 256. `to` may be null.
pub const NORM: &CStr = c"muse_vit_norm";
/// `muse_vit_turn(bf16* qkv, const u32* ids, const float2* turn, int rows)`, grid [`elem_grid`]`(rows x 1536)` x 256.
pub const TURN: &CStr = c"muse_vit_turn";
/// `muse_vit_attend(const bf16* qkv, const int4* tiles, bf16* out)`, grid (tiles, 16) x 128.
pub const ATTEND: &CStr = c"muse_vit_attend";
/// `muse_vit_gemm(const bf16* x, const bf16* w, const bf16* bias, const bf16* res, bf16* y, int M, int K, int N, int mode, f32 factor)`: `vit_gemm` of
/// kernels/vit_gemm.cuh with a factor, and `bias` may be null. `mode` is [`crate::vision::Epilogue`], the grid [`crate::vision::gemm_grid`] x 256.
pub const GEMM: &CStr = c"muse_vit_gemm";

pub const THREADS: u32 = 256;
pub const ATTEND_THREADS: u32 = 128;
/// Queries of one tile of the attention, at most.
pub const TILE_ROWS: usize = 64;

pub fn elem_grid(n: usize) -> u32 {
    n.div_ceil(THREADS as usize).clamp(1, 2048) as u32
}

pub fn norm_grid(rows: usize) -> u32 {
    rows.div_ceil(8) as u32
}

/// A picture of h x w patches, both even, in the encoder's order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Order {
    /// `row | column << 16` of each patch: window by window, in a window cell by cell, in a cell (0, 0), (0, 1), (1, 0), (1, 1).
    pub ids: Vec<u32>,
    /// Where each patch goes for the adapter: four times its cell's place, counted row by row over the picture, and its place in the cell.
    pub cells: Vec<i32>,
    /// (first patch, patches) of each window.
    pub windows: Vec<(usize, usize)>,
}

impl Order {
    pub fn new(h: usize, w: usize) -> Self {
        assert!(h.is_multiple_of(2) && w.is_multiple_of(2) && h > 0 && w > 0 && h <= MAX_SIDE && w <= MAX_SIDE, "{h} x {w} patches");
        let mut o = Self { ids: Vec::with_capacity(h * w), cells: Vec::with_capacity(h * w), windows: Vec::new() };
        for (top, left) in (0..h).step_by(SIDE).flat_map(|t| (0..w).step_by(SIDE).map(move |l| (t, l))) {
            let first = o.ids.len();
            for (i, j) in (top..(top + SIDE).min(h)).step_by(2).flat_map(|i| (left..(left + SIDE).min(w)).step_by(2).map(move |j| (i, j))) {
                for p in 0..4 {
                    o.ids.push(((i + p / 2) | ((j + p % 2) << 16)) as u32);
                    o.cells.push((4 * (i / 2 * (w / 2) + j / 2) + p) as i32);
                }
            }
            o.windows.push((first, o.ids.len() - first));
        }
        o
    }
}

/// The tiles of the attention inside each of `groups`, (first row, rows): (first key, keys, first query, queries).
pub fn tiles(groups: &[(usize, usize)]) -> Vec<[i32; 4]> {
    let part = |&(first, n): &(usize, usize)| (0..n).step_by(TILE_ROWS).map(move |q| [first, n, first + q, TILE_ROWS.min(n - q)].map(|v| v as i32));
    groups.iter().flat_map(part).collect()
}

/// The `turn` argument of `muse_vit_turn`: (cos, sin) of (p + 1) 10000^(-2 f / 48) for p < `places`, f < 24. Angles in f64, so each value is the nearest FP32.
pub fn turn_table(places: usize) -> Vec<[f32; 2]> {
    let angle = |p: usize, f: usize| (p + 1) as f64 * 10000f64.powf(-(2.0 * f as f64) / (2 * FREQS) as f64);
    (0..places).flat_map(|p| (0..FREQS).map(move |f| [angle(p, f).cos() as f32, angle(p, f).sin() as f32])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_goes_window_by_window_and_cell_by_cell() {
        let o = Order::new(34, 40);
        assert_eq!(o.windows, [(0, 1024), (1024, 256), (1280, 64), (1344, 16)]);
        let at = |m: usize| (o.ids[m] & 0xffff, o.ids[m] >> 16);
        assert_eq!([0, 1, 2, 3, 4].map(at), [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2)]);
        assert_eq!((at(1024), at(1280), at(1344)), ((0, 32), (32, 0), (32, 32)));
        // Every patch once, and its cell's place is the one of the picture.
        let mut seen = vec![false; 34 * 40];
        for (m, &c) in o.cells.iter().enumerate() {
            let (i, j) = at(m);
            assert_eq!(c as u32, 4 * (i / 2 * 20 + j / 2) + 2 * (i % 2) + j % 2);
            assert!(!std::mem::replace(&mut seen[(i * 40 + j) as usize], true));
            let g = o.windows.iter().position(|&(a, n)| (a..a + n).contains(&m)).unwrap() as u32;
            assert_eq!(g, i / 32 * 2 + j / 32);
        }
        assert!(seen.iter().all(|&s| s));
        assert_eq!(Order::new(2, 8192).windows.len(), 256);
    }

    #[test]
    fn tiles_cover_every_query_once_and_stay_in_their_group() {
        assert_eq!(tiles(&[(0, 68), (68, 4)]), [[0, 68, 0, 64], [0, 68, 64, 4], [68, 4, 68, 4]]);
        let t = tiles(&Order::new(60, 46).windows);
        assert_eq!(t.iter().map(|t| t[3]).sum::<i32>(), 60 * 46);
        assert!(t.iter().all(|t| t[2] >= t[0] && t[2] + t[3] <= t[0] + t[1]));
    }

    #[test]
    fn places_count_from_one() {
        let t = turn_table(5);
        assert_eq!(t.len(), 5 * FREQS);
        assert_eq!(t[0], [1f64.cos() as f32, 1f64.sin() as f32]);
        assert_eq!(t[4 * FREQS], [5f64.cos() as f32, 5f64.sin() as f32]);
        // Frequency 12 is 10000^-0.5: place 100 has the angle 1.
        assert_eq!(turn_table(100)[99 * FREQS + 12], [1f64.cos() as f32, 1f64.sin() as f32]);
    }
}
