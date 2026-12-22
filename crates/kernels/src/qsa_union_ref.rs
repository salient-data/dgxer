//! CPU reference for the union step of the decode attend kernel (`qsa_attend` in `kernels/qsa.cu`).
//!
//! The kernel serves up to `ATT_ROWS` = 9 verify rows of one sequence per CTA. Each row selected up to
//! `TOPK` = 512 compressed blocks (4 tokens per block). The CTA attends over the union of those blocks, reading
//! each block once, and every block carries a mask of the rows that selected it.
//!
//! Two implementations are modelled here and must agree exactly:
//!
//! * [`union_bitmap`]: the current kernel. A bit per block id in shared memory, filled with `atomicOr`, then scanned
//!   word by word.
//! * [`union_sort_in_place`]: the planned replacement. One `u32` key `(block << 4) | row` per selection, sorted in
//!   place inside the selection buffer, then read off as runs of equal block ids.
//!
//! What the kernel does (line numbers are those of `kernels/qsa.cu` in this tree):
//!
//! * Row `r` of the CTA keeps its selections in `s_sel[r * TOPK ..]` (lines 689-708) and its valid count in
//!   `nsel_r[r]` (line 684). Only entries `j < nsel_r[r]` are used (line 734); the rest of the row is stale and is
//!   never read. A row beyond the sequence's row count `R` has no entries (line 684). The count may be below `TOPK`
//!   for short contexts.
//! * The bitmap is built with one `atomicOr` per live selection (lines 732-738). Setting a bit twice is harmless, so
//!   duplicate ids inside one row, or the same id in several rows, collapse into one union block.
//! * The kernel also ORs in each row's open-group tail block (line 739). [`union_bitmap`] and
//!   [`union_sort_in_place`] model the selections only; the `_kernel` variants add the tail blocks.
//! * The bitmap words are scanned in ascending word order and each word from its lowest set bit up (lines 765-774),
//!   so union blocks are visited in strictly ascending block id. Rank `r` of the scan is the block's position in the
//!   union.
//! * Row masks are not kept from the bitmap pass. Each batch recomputes them: for block `b` and row `r`, the kernel
//!   binary-searches row `r`'s selection and sets bit `r` of a `u32` mask when it finds `b` (lines 788-799). The
//!   search relies on every row's selection being sorted ascending, which `qsa_select_topk` guarantees (line 7). A
//!   duplicate inside a row is still found. The search is guarded by `b < tail_b[r]` (line 790), so a selected block
//!   at or beyond the row's open-group block gets no selection bit; it is still in the union. The selection-only
//!   functions report the plain selection mask; the `_kernel` variants ([`union_bitmap_kernel`],
//!   [`fill_keys_kernel`] with [`union_sort_in_place_kernel`]) apply the guard and the tail blocks, so they
//!   reproduce the kernel's union and block masks exactly. The sort design keys a guarded selection and a tail
//!   block with the row value [`UNION_ONLY_ROW`]: the block joins the union with no row bit.
//! * Invalid ids: the kernel has no sentinel and no range check. An id at or above the bitmap size would write past
//!   `s_map` (only `last_block / 32 + 1` words are cleared, line 710); ids are stored as `u32` in `s_sel` (line 702).
//!   Valid input has every id below `last_block + 1`. The reference defines the behaviour for out-of-range ids as
//!   "ignored" in both functions, so that they stay comparable; it does not model the kernel's undefined behaviour.
//!
//! Key packing for the sort design: at one million tokens there are 262,144 blocks, so a block id needs 18 bits and
//! `block << 4` needs 22. The row index takes the low 4 bits (rows 0..16). Sorting the packed keys orders them by
//! block, then by row, so each block's rows are adjacent and a run of equal `key >> 4` is one union block.

/// Compressed blocks per row selection (`TOPK` in qsa.cu).
pub const TOPK: usize = 512;
/// Verify rows per CTA (`ATT_ROWS` in qsa.cu).
pub const ATT_ROWS: usize = 9;
/// Bits of the row index in a packed key.
pub const ROW_BITS: u32 = 4;
/// Most rows a packed key can name.
pub const MAX_KEY_ROWS: usize = 1 << ROW_BITS;

/// Packs a block id and a row into one sort key. The block must be below `1 << 28` and the row below 16.
#[inline]
pub fn pack_key(block: u32, row: u32) -> u32 {
    debug_assert!(block < (1 << (32 - ROW_BITS)));
    debug_assert!((row as usize) < MAX_KEY_ROWS);
    (block << ROW_BITS) | row
}

/// The block id of a packed key.
#[inline]
pub fn key_block(key: u32) -> u32 {
    key >> ROW_BITS
}

/// The row of a packed key.
#[inline]
pub fn key_row(key: u32) -> u32 {
    key & ((1 << ROW_BITS) - 1)
}

/// The current algorithm: a bitmap over all block ids, then a scan.
///
/// `sel[r]` is row `r`'s live selection (its first `nsel_r[r]` entries; the slice length is that count). Returns
/// `(block, row_mask)` for every union block in the order the kernel visits them (ascending block id); bit `r` of
/// the mask is set when row `r` selected the block. Ids at or above `max_blocks` are ignored. At most 16 rows.
pub fn union_bitmap(sel: &[&[u32]], max_blocks: u32) -> Vec<(u32, u16)> {
    assert!(sel.len() <= MAX_KEY_ROWS, "row masks are u16");
    let words = (max_blocks as usize).div_ceil(32);
    // Union bitmap (s_map), qsa.cu lines 732-738.
    let mut map = vec![0u32; words];
    for row in sel {
        for &b in row.iter() {
            if b < max_blocks {
                map[(b >> 5) as usize] |= 1u32 << (b & 31);
            }
        }
    }
    // Scan in word order, lowest bit first (lines 765-774), then recover each block's row mask the way the
    // kernel does: row r's selection contains the block (lines 788-799). The kernel binary-searches a sorted row;
    // a linear membership test gives the same answer for any row content.
    let mut out = Vec::new();
    for (w, &word) in map.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit = bits.trailing_zeros();
            bits &= bits - 1;
            let b = (w as u32) * 32 + bit;
            let mut mask = 0u16;
            for (r, row) in sel.iter().enumerate() {
                if row.contains(&b) {
                    mask |= 1 << r;
                }
            }
            out.push((b, mask));
        }
    }
    out
}

/// Writes the packed keys of every live selection into `keys` (row-major, rows in order, entries in order) and
/// returns how many were written. Ids at or above `max_blocks` are skipped. `keys` must hold at least
/// `sum of sel[r].len()` entries (at most `ATT_ROWS * TOPK` = 4,608 for a kernel CTA).
pub fn fill_keys(sel: &[&[u32]], max_blocks: u32, keys: &mut [u32]) -> usize {
    assert!(sel.len() <= MAX_KEY_ROWS);
    let mut n = 0;
    for (r, row) in sel.iter().enumerate() {
        for &b in row.iter() {
            if b < max_blocks {
                keys[n] = pack_key(b, r as u32);
                n += 1;
            }
        }
    }
    n
}

/// The in-place design: sorts the packed keys in `keys` (as written by [`fill_keys`]), removes duplicates, and
/// emits `(block, row_mask)` runs in ascending block order.
///
/// The sort works inside `keys` and allocates no scratch; only the returned `Vec` is allocated. The reference uses
/// `sort_unstable`, which sorts in place; a GPU version may use any in-place sort (radix or bitonic) because the
/// result of sorting distinct-or-equal `u32` keys is unique. `rows` is the number of rows that wrote keys and must
/// be at most 16. After the call `keys` is sorted and holds the original keys (duplicates are not removed from the
/// buffer; the runs are read off it).
pub fn union_sort_in_place(keys: &mut [u32], rows: usize) -> Vec<(u32, u16)> {
    assert!(rows <= MAX_KEY_ROWS);
    debug_assert!(keys.iter().all(|&k| (key_row(k) as usize) < rows));
    keys.sort_unstable();
    let mut out: Vec<(u32, u16)> = Vec::new();
    for &k in keys.iter() {
        let (b, bit) = (key_block(k), 1u16 << key_row(k));
        match out.last_mut() {
            // Equal block: the same run, so add the row (a repeated (block, row) pair sets the same bit).
            Some(last) if last.0 == b => last.1 |= bit,
            _ => out.push((b, bit)),
        }
    }
    out
}

/// Tokens per compressed block (`CR` in qsa.cu).
pub const CR: u32 = 4;
/// The row value of a key that adds its block to the union without a selection bit: a row's open-group tail
/// block, or a selected block at or beyond that row's tail (the kernel's `b < tail_b[r]` guard). Real rows
/// stay below it, so at most 15 rows.
pub const UNION_ONLY_ROW: u32 = (MAX_KEY_ROWS - 1) as u32;

/// The open-group block of a row at position `pos` and whether it holds any token yet: `tail_b = (pos + 1) / CR`
/// and the block counts when `tail_n = (pos + 1) % CR` is not zero (qsa.cu lines 685-686).
#[inline]
pub fn tail_of(pos: u32) -> (u32, bool) {
    ((pos + 1) / CR, (pos + 1) % CR != 0)
}

/// The kernel's whole union step for rows at positions `pos[r]` (the CTA's rows are `pos0 + r`): the union of
/// the live selections and of every row's open-group tail block that holds a token (line 739), and per union
/// block the mask of rows that selected it *below their own tail block* (the guard on line 790). Blocks in
/// ascending order. Ids at or above `max_blocks` are ignored, as in [`union_bitmap`]. At most 15 rows.
pub fn union_bitmap_kernel(sel: &[&[u32]], pos: &[u32], max_blocks: u32) -> Vec<(u32, u16)> {
    assert_eq!(sel.len(), pos.len());
    assert!(sel.len() < MAX_KEY_ROWS);
    let words = (max_blocks as usize).div_ceil(32);
    let mut map = vec![0u32; words];
    for row in sel {
        for &b in row.iter() {
            if b < max_blocks {
                map[(b >> 5) as usize] |= 1u32 << (b & 31);
            }
        }
    }
    for &p in pos {
        let (tb, open) = tail_of(p);
        if open && tb < max_blocks {
            map[(tb >> 5) as usize] |= 1u32 << (tb & 31);
        }
    }
    let mut out = Vec::new();
    for (w, &word) in map.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit = bits.trailing_zeros();
            bits &= bits - 1;
            let b = (w as u32) * 32 + bit;
            let mut mask = 0u16;
            for (r, row) in sel.iter().enumerate() {
                if b < tail_of(pos[r]).0 && row.contains(&b) {
                    mask |= 1 << r;
                }
            }
            out.push((b, mask));
        }
    }
    out
}

/// [`fill_keys`] for the kernel's whole union step: a selection below its row's tail block is keyed with its row,
/// one at or beyond it with [`UNION_ONLY_ROW`], and each row's open tail block adds one [`UNION_ONLY_ROW`] key.
/// `keys` must hold the live selections plus one entry per row. Returns how many keys were written.
pub fn fill_keys_kernel(sel: &[&[u32]], pos: &[u32], max_blocks: u32, keys: &mut [u32]) -> usize {
    assert_eq!(sel.len(), pos.len());
    assert!(sel.len() < MAX_KEY_ROWS);
    let mut n = 0;
    for (r, row) in sel.iter().enumerate() {
        let (tb, open) = tail_of(pos[r]);
        for &b in row.iter() {
            if b < max_blocks {
                keys[n] = pack_key(b, if b < tb { r as u32 } else { UNION_ONLY_ROW });
                n += 1;
            }
        }
        if open && tb < max_blocks {
            keys[n] = pack_key(tb, UNION_ONLY_ROW);
            n += 1;
        }
    }
    n
}

/// [`union_sort_in_place`] for keys from [`fill_keys_kernel`]: a [`UNION_ONLY_ROW`] key opens or joins its block's
/// run but sets no row bit.
pub fn union_sort_in_place_kernel(keys: &mut [u32]) -> Vec<(u32, u16)> {
    keys.sort_unstable();
    let mut out: Vec<(u32, u16)> = Vec::new();
    for &k in keys.iter() {
        let b = key_block(k);
        let bit = if key_row(k) == UNION_ONLY_ROW { 0 } else { 1u16 << key_row(k) };
        match out.last_mut() {
            Some(last) if last.0 == b => last.1 |= bit,
            _ => out.push((b, bit)),
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------
// The attend's union step as the kernel runs it (kernels/qsa.cu union_split): a block bitmap in the idle ring, word
// ranks by a CTA scan, and per split only that split's entries with their row masks. The tests check that the 24
// splits put together equal union_bitmap_kernel, and that no split exceeds SPLIT_CAP.
// ---------------------------------------------------------------------------------------------------------------

/// Low bits of a union entry that hold its row mask: an entry is `(block << MASK_BITS) | mask`.
pub const MASK_BITS: u32 = 10;
/// Splits of the attend's union (grid x; NSPLIT in qsa.cu).
pub const NSPLIT: usize = 24;
/// Threads of the attend CTA.
pub const CTA_THREADS: usize = 256;
/// Words of the union's bitmap: the blocks of one million tokens.
pub const UNION_MAP_WORDS: usize = (1 << 20) / CR as usize / 32;
/// The largest union: every selection of every row and one open tail per row.
pub const UNION_MAX: usize = ATT_ROWS * TOPK + ATT_ROWS;
/// Entries of one split at most: `floor((s + 1) U / NSPLIT) - floor(s U / NSPLIT) <= ceil(UNION_MAX / NSPLIT)`.
pub const SPLIT_CAP: usize = UNION_MAX.div_ceil(NSPLIT);
/// Ring bytes the union uses: the bitmap, then the split's blocks and row masks.
pub const UNION_RING_BYTES: usize = (UNION_MAP_WORDS + 2 * SPLIT_CAP) * 4;

/// One CTA's union step for rows at positions `pos0 .. pos0 + R - 1` (`R = sel.len()`, each row's live selections
/// ascending), for split `split`. Returns `(U, entries)`, the entries being union ranks `u0 .. u1` as
/// `(block << MASK_BITS) | mask`. Follows the kernel: the bitmap covers words up to the highest block the rows touch
/// (`(pos0 + R - 1) / CR`) and drops a selection above it; thread `t` owns `ceil(words / 256)` consecutive words; a
/// row's bit is set by binary search of its selection, for blocks below that row's tail block only.
pub fn union_split_kernel(sel: &[&[u32]], pos0: u32, split: usize) -> (usize, Vec<u32>) {
    let r = sel.len();
    assert!((1..=ATT_ROWS).contains(&r) && split < NSPLIT);
    let last_block = (pos0 + r as u32 - 1) / CR;
    let words = (last_block / 32 + 1) as usize;
    assert!(words <= UNION_MAP_WORDS, "past the bitmap's million tokens");
    let mut map = vec![0u32; words];
    for row in sel {
        assert!(row.len() <= TOPK);
        for &b in row.iter().filter(|&&b| b <= last_block) {
            map[(b >> 5) as usize] |= 1 << (b & 31);
        }
    }
    for i in 0..r as u32 {
        let (tb, open) = tail_of(pos0 + i);
        if open {
            assert!(tb <= last_block);
            map[(tb >> 5) as usize] |= 1 << (tb & 31);
        }
    }
    let wpt = words.div_ceil(CTA_THREADS);
    let range = |t: usize| (t * wpt).min(words)..((t + 1) * wpt).min(words);
    let counts: Vec<usize> = (0..CTA_THREADS).map(|t| range(t).map(|w| map[w].count_ones() as usize).sum()).collect();
    let u: usize = counts.iter().sum();
    let (u0, u1) = (split * u / NSPLIT, (split + 1) * u / NSPLIT);
    assert!(u1 - u0 <= SPLIT_CAP);
    let mut blk = vec![u32::MAX; u1 - u0];
    let mut rank0 = 0;
    for (t, &c) in counts.iter().enumerate() {
        let mut rk = rank0;
        for w in range(t) {
            if rk >= u1 {
                break;
            }
            let mut bits = map[w];
            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                if (u0..u1).contains(&rk) {
                    blk[rk - u0] = w as u32 * 32 + bit;
                }
                rk += 1;
            }
        }
        rank0 += c;
    }
    assert!(blk.iter().all(|&b| b != u32::MAX), "every rank of the split is filled");
    let entries = blk
        .iter()
        .map(|&b| {
            let mut mask = 0u32;
            for (rr, row) in sel.iter().enumerate() {
                if b < tail_of(pos0 + rr as u32).0 {
                    let (mut lo, mut hi) = (0usize, row.len());
                    while lo < hi {
                        let mid = (lo + hi) >> 1;
                        if row[mid] < b { lo = mid + 1 } else { hi = mid }
                    }
                    if lo < row.len() && row[lo] == b {
                        mask |= 1 << rr;
                    }
                }
            }
            (b << MASK_BITS) | mask
        })
        .collect();
    (u, entries)
}

/// The entries of every split of [`union_split_kernel`], in split order, and U (which every split must agree on).
pub fn union_all_splits(sel: &[&[u32]], pos0: u32) -> (usize, Vec<u32>) {
    let mut all = Vec::new();
    let mut u = None;
    for s in 0..NSPLIT {
        let (us, e) = union_split_kernel(sel, pos0, s);
        assert!(u.is_none_or(|x| x == us));
        u = Some(us);
        all.extend(e);
    }
    (u.unwrap_or(0), all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Minimal xorshift64 generator; deterministic per seed.
    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: u32) -> u32 {
            ((self.next() >> 11) % n as u64) as u32
        }
    }

    /// Runs both functions on `sel`, checks they agree exactly, and returns the common result.
    fn check(sel: &[Vec<u32>], max_blocks: u32) -> Vec<(u32, u16)> {
        let rows: Vec<&[u32]> = sel.iter().map(|v| v.as_slice()).collect();
        let a = union_bitmap(&rows, max_blocks);
        let total: usize = rows.iter().map(|r| r.len()).sum();
        let mut keys = vec![0u32; total];
        let n = fill_keys(&rows, max_blocks, &mut keys);
        let b = union_sort_in_place(&mut keys[..n], rows.len());
        assert_eq!(a, b);
        assert!(a.windows(2).all(|w| w[0].0 < w[1].0), "ascending, distinct blocks");
        a
    }

    /// `k` distinct ascending ids below `max_blocks`, like a top-k selection.
    fn distinct_sorted(rng: &mut Rng, k: usize, max_blocks: u32) -> Vec<u32> {
        let mut s = BTreeSet::new();
        while s.len() < k {
            s.insert(rng.below(max_blocks));
        }
        s.into_iter().collect()
    }

    #[test]
    fn random_selections() {
        for &max_blocks in &[65536u32, 131072, 262144] {
            for seed in 0..40u64 {
                let mut rng = Rng::new(seed * 7 + max_blocks as u64);
                let rows = 1 + rng.below(ATT_ROWS as u32) as usize;
                let sel: Vec<Vec<u32>> = (0..rows)
                    .map(|_| {
                        let k = rng.below(TOPK as u32 + 1) as usize;
                        distinct_sorted(&mut rng, k, max_blocks)
                    })
                    .collect();
                check(&sel, max_blocks);
            }
        }
    }

    #[test]
    fn random_selections_with_overlap() {
        // Rows drawn from a small pool so most blocks are shared between rows.
        for seed in 0..40u64 {
            let mut rng = Rng::new(1000 + seed);
            let max_blocks = 262144;
            let pool = distinct_sorted(&mut rng, 700, max_blocks);
            let sel: Vec<Vec<u32>> = (0..ATT_ROWS)
                .map(|_| {
                    let s: BTreeSet<u32> = (0..TOPK).map(|_| pool[rng.below(pool.len() as u32) as usize]).collect();
                    s.into_iter().collect()
                })
                .collect();
            let u = check(&sel, max_blocks);
            assert!(u.len() <= pool.len());
            assert!(u.iter().any(|&(_, m)| m.count_ones() > 1));
        }
    }

    #[test]
    fn all_rows_identical() {
        let mut rng = Rng::new(5);
        let row = distinct_sorted(&mut rng, TOPK, 262144);
        let sel = vec![row.clone(); ATT_ROWS];
        let u = check(&sel, 262144);
        assert_eq!(u.len(), TOPK);
        assert!(u.iter().all(|&(_, m)| m == 0x1ff));
    }

    #[test]
    fn all_rows_disjoint() {
        // Row r takes ids congruent to r modulo 9.
        let max_blocks = 262144;
        let sel: Vec<Vec<u32>> =
            (0..ATT_ROWS as u32).map(|r| (0..TOPK as u32).map(|j| j * 9 + r).collect()).collect();
        let u = check(&sel, max_blocks);
        assert_eq!(u.len(), ATT_ROWS * TOPK);
        for &(b, m) in &u {
            assert_eq!(m, 1 << (b % 9));
        }
    }

    #[test]
    fn every_id_the_same() {
        let sel = vec![vec![12345u32; TOPK]; ATT_ROWS];
        let u = check(&sel, 262144);
        assert_eq!(u, vec![(12345, 0x1ff)]);
    }

    #[test]
    fn ids_at_both_ends() {
        for &max_blocks in &[65536u32, 131072, 262144] {
            let mut sel: Vec<Vec<u32>> = vec![vec![0, max_blocks - 1]; ATT_ROWS];
            sel[3] = vec![max_blocks - 1];
            sel[4] = vec![0];
            let u = check(&sel, max_blocks);
            assert_eq!(u.len(), 2);
            assert_eq!(u[0], (0, 0x1ff & !(1 << 3)));
            assert_eq!(u[1], (max_blocks - 1, 0x1ff & !(1 << 4)));
        }
    }

    #[test]
    fn short_rows_and_empty_rows() {
        let mut rng = Rng::new(77);
        let max_blocks = 65536;
        let sel: Vec<Vec<u32>> = vec![
            distinct_sorted(&mut rng, 1, max_blocks),
            Vec::new(),
            distinct_sorted(&mut rng, 3, max_blocks),
            distinct_sorted(&mut rng, 511, max_blocks),
            Vec::new(),
            distinct_sorted(&mut rng, 512, max_blocks),
        ];
        let u = check(&sel, max_blocks);
        assert!(u.iter().all(|&(_, m)| m & ((1 << 1) | (1 << 4)) == 0));
        // No rows at all.
        assert!(check(&[], max_blocks).is_empty());
        assert!(check(&[Vec::new(), Vec::new()], max_blocks).is_empty());
    }

    #[test]
    fn duplicates_inside_one_row() {
        let sel = vec![
            vec![5, 5, 5, 9, 9, 100, 100, 100, 100],
            vec![9, 9, 9],
            vec![5, 100, 100],
        ];
        let u = check(&sel, 65536);
        assert_eq!(u, vec![(5, 0b101), (9, 0b011), (100, 0b101)]);
        // Unsorted rows with duplicates give the same union.
        let sel2 = vec![vec![100, 5, 9, 5, 100], vec![9], vec![100, 5]];
        let u2 = check(&sel2, 65536);
        assert_eq!(u2, vec![(5, 0b101), (9, 0b011), (100, 0b101)]);
    }

    #[test]
    fn maximal_distinct_union() {
        // 4,608 distinct ids: the most a CTA can hold.
        let mut rng = Rng::new(31337);
        let max_blocks = 262144;
        let all = distinct_sorted(&mut rng, ATT_ROWS * TOPK, max_blocks);
        let mut rows: Vec<Vec<u32>> = vec![Vec::new(); ATT_ROWS];
        for (i, &b) in all.iter().enumerate() {
            // Spread ids over rows in a scrambled way; each row ends with exactly 512 ids.
            rows[(i * 5 + i / 7) % ATT_ROWS].push(b);
        }
        let lens: Vec<usize> = rows.iter().map(|r| r.len()).collect();
        assert_eq!(lens.iter().sum::<usize>(), ATT_ROWS * TOPK);
        let u = check(&rows, max_blocks);
        assert_eq!(u.len(), ATT_ROWS * TOPK);
        assert!(u.iter().all(|&(_, m)| m.count_ones() == 1));
    }

    #[test]
    fn out_of_range_ids_are_ignored_by_both() {
        let sel = vec![vec![1, 65536, 70000, u32::MAX >> 4], vec![65535, 65536]];
        let u = check(&sel, 65536);
        assert_eq!(u, vec![(1, 0b01), (65535, 0b10)]);
    }

    #[test]
    fn block_id_fits_18_bits_at_one_million_tokens() {
        let max_ctx: u32 = 1 << 20; // about one million tokens
        let max_blocks = max_ctx / 4;
        assert_eq!(max_blocks, 262144);
        let top = max_blocks - 1;
        assert!(32 - top.leading_zeros() <= 18);
        // block << 4 fits u32 with room to spare (22 bits).
        let key = pack_key(top, 15);
        assert!(key < (1 << 22));
        assert_eq!(key_block(key), top);
        assert_eq!((top as u64) << ROW_BITS, key as u64 & !15u64);
    }

    #[test]
    fn packed_key_is_unambiguous_for_rows_below_16() {
        let blocks = [0u32, 1, 2, 15, 16, 17, 65535, 65536, 131071, 262143];
        let mut seen = BTreeSet::new();
        for &b in &blocks {
            for r in 0..MAX_KEY_ROWS as u32 {
                let k = pack_key(b, r);
                assert_eq!((key_block(k), key_row(k)), (b, r));
                assert!(seen.insert(k), "key collision");
            }
        }
        // Key order is block order first, then row.
        assert!(pack_key(7, 15) < pack_key(8, 0));
        assert!(pack_key(7, 2) < pack_key(7, 3));
    }

    /// The kernel's union step written straight from its definition, as an oracle for both kernel functions.
    fn oracle_kernel(sel: &[Vec<u32>], pos: &[u32], max_blocks: u32) -> Vec<(u32, u16)> {
        let mut m: std::collections::BTreeMap<u32, u16> = std::collections::BTreeMap::new();
        for (r, row) in sel.iter().enumerate() {
            let (tb, open) = tail_of(pos[r]);
            for &b in row.iter().filter(|&&b| b < max_blocks) {
                *m.entry(b).or_default() |= if b < tb { 1 << r } else { 0 };
            }
            if open && tb < max_blocks {
                m.entry(tb).or_default();
            }
        }
        m.into_iter().collect()
    }

    /// Runs the two kernel functions and the oracle on `sel` at positions `pos`; all three must agree.
    fn check_kernel(sel: &[Vec<u32>], pos: &[u32], max_blocks: u32) -> Vec<(u32, u16)> {
        let rows: Vec<&[u32]> = sel.iter().map(|v| v.as_slice()).collect();
        let a = union_bitmap_kernel(&rows, pos, max_blocks);
        let mut keys = vec![0u32; rows.iter().map(|r| r.len()).sum::<usize>() + rows.len()];
        let n = fill_keys_kernel(&rows, pos, max_blocks, &mut keys);
        let b = union_sort_in_place_kernel(&mut keys[..n]);
        assert_eq!(a, b);
        assert_eq!(a, oracle_kernel(sel, pos, max_blocks));
        a
    }

    #[test]
    fn tail_block_is_in_the_union_without_a_row_bit() {
        // Rows at positions 41..=43: (pos + 1) = 42, 43, 44, so tail blocks 10 (2 tokens), 10 (3 tokens) and
        // 11 with no token (44 % 4 == 0), which is not added.
        let pos = [41u32, 42, 43];
        let sel = vec![vec![0u32, 3], vec![3u32], vec![5u32]];
        let u = check_kernel(&sel, &pos, 64);
        assert_eq!(u, vec![(0, 0b001), (3, 0b011), (5, 0b100), (10, 0)]);
    }

    #[test]
    fn a_selection_at_or_beyond_its_tail_gets_no_bit() {
        // Row 0 at position 41 (tail block 10) selects 9, 10 and 11; row 1 at position 49 (tail block 12) selects
        // 10 and 11 below its tail. Blocks 10 and 11 keep row 1's bit only; all stay in the union.
        let pos = [41u32, 49];
        let sel = vec![vec![9u32, 10, 11], vec![10u32, 11]];
        let u = check_kernel(&sel, &pos, 64);
        assert_eq!(u, vec![(9, 0b01), (10, 0b10), (11, 0b10), (12, 0)]);
    }

    #[test]
    fn kernel_step_equals_the_plain_union_when_tails_add_nothing() {
        // Every selection below its row's tail, and no row with an open tail block: the kernel step and the
        // selection-only union agree.
        let pos = [399u32, 403]; // (pos + 1) = 400 and 404: both multiples of CR, so no open tail block
        let sel = vec![vec![1u32, 50, 99], vec![2u32, 50, 100]];
        let rows: Vec<&[u32]> = sel.iter().map(|v| v.as_slice()).collect();
        assert_eq!(check_kernel(&sel, &pos, 4096), union_bitmap(&rows, 4096));
    }

    #[test]
    fn random_kernel_steps_at_long_positions() {
        let mut rng = Rng::new(0x1b);
        for &ctx in &[65536u32, 262144, 524288, 1048575] {
            let max_blocks = ctx / CR + 1;
            for trial in 0..20 {
                let nrows = 1 + (trial % ATT_ROWS);
                let pos0 = ctx - 1 - nrows as u32 - rng.below(64);
                let pos: Vec<u32> = (0..nrows as u32).map(|r| pos0 + r).collect();
                let sel: Vec<Vec<u32>> = pos
                    .iter()
                    .map(|&p| {
                        let tb = tail_of(p).0;
                        // Mostly below the tail, with a few at or past it to exercise the guard.
                        let mut s = distinct_sorted(&mut rng, TOPK - 8, tb.max(1));
                        s.extend((0..8).map(|k| (tb + k / 2).min(max_blocks - 1)));
                        s.sort_unstable();
                        s
                    })
                    .collect();
                let u = check_kernel(&sel, &pos, max_blocks);
                for (r, &p) in pos.iter().enumerate() {
                    let (tb, open) = tail_of(p);
                    if open {
                        assert!(u.iter().any(|&(b, _)| b == tb), "row {r}: tail block {tb} missing");
                    }
                    assert!(u.iter().all(|&(b, m)| m & (1 << r) == 0 || b < tb), "row {r}: a bit at or past its tail");
                }
            }
        }
    }

    /// The 24 splits of the kernel's union step, put together, against the definition (`union_bitmap_kernel`, which
    /// `check_kernel` also checks against the oracle). Selections must not pass the last row's block.
    fn check_splits(sel: &[Vec<u32>], pos0: u32) -> usize {
        let rows: Vec<&[u32]> = sel.iter().map(|v| v.as_slice()).collect();
        let pos: Vec<u32> = (0..sel.len() as u32).map(|r| pos0 + r).collect();
        let last_block = (pos0 + sel.len() as u32 - 1) / CR;
        assert!(sel.iter().flatten().all(|&b| b <= last_block), "a case selects past the rows' last block");
        let want: Vec<u32> = check_kernel(sel, &pos, last_block + 2).iter().map(|&(b, m)| (b << MASK_BITS) | m as u32).collect();
        let (u, got) = union_all_splits(&rows, pos0);
        assert_eq!(u, want.len());
        assert_eq!(got, want);
        for s in 0..NSPLIT {
            assert!(union_split_kernel(&rows, pos0, s).1.len() <= SPLIT_CAP);
        }
        u
    }

    #[test]
    fn split_bound_holds_for_every_union_size() {
        for u in 0..=UNION_MAX {
            for s in 0..NSPLIT {
                assert!((s + 1) * u / NSPLIT - s * u / NSPLIT <= SPLIT_CAP, "U {u} split {s}");
            }
        }
        assert_eq!((SPLIT_CAP, UNION_RING_BYTES, UNION_MAP_WORDS), (193, 34312, 8192));
    }

    #[test]
    fn splits_equal_the_definition_on_random_rows_up_to_1m() {
        let mut rng = Rng::new(0x5_1b2);
        for &ctx in &[64u32, 600, 4096, 65536, 262144, 262153, 524288, 1048576] {
            for nrows in [1usize, 2, 5, 9] {
                for &(k, guard) in &[(512usize, 0usize), (512, 8), (37, 3), (0, 0)] {
                    let pos0 = ctx.saturating_sub(nrows as u32 + rng.below(7));
                    let last_block = (pos0 + nrows as u32 - 1) / CR;
                    let sel: Vec<Vec<u32>> = (0..nrows as u32)
                        .map(|i| {
                            let tb = tail_of(pos0 + i).0;
                            let mut s = distinct_sorted(&mut rng, k.saturating_sub(guard).min(tb as usize), tb.max(1));
                            s.extend((0..guard as u32).map(|g| (tb + g / 2).min(last_block)));
                            s.sort_unstable();
                            s.dedup();
                            s.truncate(TOPK);
                            s
                        })
                        .collect();
                    check_splits(&sel, pos0);
                }
            }
        }
    }

    #[test]
    fn splits_maximal_union_and_adversarial_rows() {
        // 9 disjoint rows of 512 and the open tails, at 1M and 256K: the largest union, every split near SPLIT_CAP.
        for pos0 in [(1u32 << 20) - 12, 262144 - 12] {
            let sel: Vec<Vec<u32>> = (0..9u32).map(|r| (0..512u32).map(|j| j * 9 + r).collect()).collect();
            let u = check_splits(&sel, pos0);
            assert!(u > 9 * 512 && u <= UNION_MAX);
        }
        let same: Vec<u32> = (0..512u32).map(|j| j * 7 + 3).collect();
        check_splits(&vec![same.clone(); 9], 200_001);
        check_splits(&vec![vec![77u32; 512]; 9], 200_001);
        let hi = (1u32 << 20) / CR;
        check_splits(&vec![vec![0, 1, 65535, 65536, 131071, 131072, hi - 4, hi - 3]; 9], (1 << 20) - 10);
        check_splits(&(0..9u32).map(|r| vec![r, 500 + r, 999, 1000]).collect::<Vec<_>>(), 3999);
        let mut mixed = vec![Vec::new(); 9];
        mixed[0] = (0..512u32).map(|j| j * 3).collect();
        mixed[4] = (0..512u32).map(|j| 1 + j * 5).collect();
        check_splits(&mixed, 100_000);
        check_splits(&[vec![]], 5);
        check_splits(&[vec![0]], 0);
    }
}
