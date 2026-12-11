//! Row ids of the layer-1 PLE n-gram embedding table.
//!
//! Every token position reads `NUM_HEADS` rows of one large table. Heads 0..8 key on the
//! 2-gram (token, previous token); heads 8..16 key on the 3-gram (token and the two tokens
//! before it). This module turns tokens into those row numbers with integer arithmetic only.
//!
//! Two predecessor orders exist, and mixing them up changes the ids:
//!
//! - [`NgramHasher::row_ids`] takes its two predecessors nearest first: `[tok[p-1], tok[p-2]]`.
//! - [`NgramHasher::chunk_row_ids`] and [`NgramHasher::batch_row_ids`] take a chunk context
//!   oldest first: `[tok[s-2], tok[s-1]]` for a chunk that starts at position `s`.
//!
//! Positions before the start of a sequence count as the end-of-sequence token, so a new
//! sequence starts from `[eos, eos]` in either order.

use std::path::Path;

use dgx_model::index::IndexError;
use dgx_model::CheckpointIndex;

/// Number of predecessor tokens one position looks at.
pub const CONTEXT_LEN: usize = 2;

/// Number of table heads, and so of row ids per position.
pub const NUM_HEADS: usize = 16;

/// Heads below this index hash the 2-gram code; the rest hash the 3-gram code.
const BIGRAM_HEADS: usize = 8;

const MULTIPLIERS_TENSOR: &str = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers";
const OFFSETS_TENSOR: &str = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets";
const SIZES_TENSOR: &str = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes";

/// Parameters that map a token and its two predecessors to `NUM_HEADS` table rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramHasher {
    /// Factors for the token, its nearest predecessor and its second-nearest predecessor.
    pub multipliers: [i64; CONTEXT_LEN + 1],
    /// First table row of each head.
    pub offsets: [i64; NUM_HEADS],
    /// Number of table rows of each head. Must be non-zero.
    pub sizes: [i64; NUM_HEADS],
    /// End-of-sequence token id.
    pub eos: i64,
}

impl NgramHasher {
    /// Loads the three parameter tensors from a checkpoint.
    ///
    /// Read errors pass through unchanged. A tensor with the wrong element count gives
    /// `IndexError::Header` naming that tensor; the counts are checked only after all three
    /// reads succeed, in the order multipliers, offsets, sizes.
    pub fn from_checkpoint(idx: &CheckpointIndex, eos_token_id: u32) -> Result<Self, IndexError> {
        let multipliers = idx.read_i64(MULTIPLIERS_TENSOR)?;
        let offsets = idx.read_i64(OFFSETS_TENSOR)?;
        let sizes = idx.read_i64(SIZES_TENSOR)?;
        assemble(&idx.dir, multipliers, offsets, sizes, eos_token_id)
    }

    /// Number of table rows the heads address: the sum of the head sizes.
    pub fn num_rows(&self) -> i64 {
        self.sizes.iter().sum()
    }

    /// Context of a position at the start of a sequence: two end-of-sequence tokens.
    pub fn start_context(&self) -> [i64; CONTEXT_LEN] {
        [self.eos; CONTEXT_LEN]
    }

    /// Row ids of one position.
    ///
    /// `predecessors` is nearest first: `[tok[p-1], tok[p-2]]`. When the nearest predecessor is
    /// the end-of-sequence token, the second one is treated as end-of-sequence too, so an EOS
    /// hides everything before it.
    #[inline]
    pub fn row_ids(&self, token: i64, predecessors: [i64; CONTEXT_LEN]) -> [i64; NUM_HEADS] {
        let [nearest, mut second] = predecessors;
        if nearest == self.eos {
            second = self.eos;
        }

        let pair = token.wrapping_mul(self.multipliers[0]) ^ nearest.wrapping_mul(self.multipliers[1]);
        let triple = pair ^ second.wrapping_mul(self.multipliers[2]);

        let mut ids = [0i64; NUM_HEADS];
        for (head, id) in ids.iter_mut().enumerate() {
            let code = if head < BIGRAM_HEADS { pair } else { triple };
            // Euclidean remainder: always in 0..|size|, also for negative codes. The wrapping
            // form only differs from `rem_euclid` for (i64::MIN, -1), where it gives the
            // mathematically correct 0 instead of panicking. A zero size still panics.
            *id = self.offsets[head] + code.wrapping_rem_euclid(self.sizes[head]);
        }
        ids
    }

    /// Appends the row ids of every token of one chunk to `out`.
    ///
    /// `context` is oldest first: `[tok[s-2], tok[s-1]]` for a chunk that starts at position
    /// `s`. Entries already in `out` are left as they are.
    #[allow(clippy::needless_range_loop)]
    pub fn chunk_row_ids(&self, tokens: &[i64], context: [i64; CONTEXT_LEN], out: &mut Vec<[i64; NUM_HEADS]>) {
        let n = tokens.len();
        out.reserve(n);
        let [oldest, newest] = context;
        for i in 0..n {
            // Predecessors of chunk position `i`, nearest first as `row_ids` wants them. The
            // first two positions take them from the oldest-first context.
            let nearest = if i >= 1 { tokens[i - 1] } else { newest };
            let second = if i >= 2 {
                tokens[i - 2]
            } else if i == 1 {
                newest
            } else {
                oldest
            };
            out.push(self.row_ids(tokens[i], [nearest, second]));
        }
    }

    /// Row ids of a batch of requests stored back to back in `packed`.
    ///
    /// Request `r` owns `packed[bounds[r]..bounds[r + 1]]` and uses the oldest-first context
    /// `contexts[r]`; `bounds` has one more entry than there are requests. The result holds one
    /// entry per token of every request, in request order. Boundaries must be non-decreasing,
    /// non-negative and within `packed`, and `contexts` needs an entry for every request,
    /// including empty ones; a violation panics on the slice or index access.
    pub fn batch_row_ids(
        &self,
        packed: &[i64],
        bounds: &[i64],
        contexts: &[[i64; CONTEXT_LEN]],
    ) -> Vec<[i64; NUM_HEADS]> {
        let requests = bounds.len().saturating_sub(1);
        let mut out = Vec::new();
        for r in 0..requests {
            // Indexed even for an empty request, so a short `contexts` always panics.
            let context = contexts[r];
            let start = bounds[r] as usize;
            let end = bounds[r + 1] as usize;
            self.chunk_row_ids(&packed[start..end], context, &mut out);
        }
        out
    }
}

/// Checks the element counts of the three loaded tensors and builds the hasher.
fn assemble(
    dir: &Path,
    multipliers: Vec<i64>,
    offsets: Vec<i64>,
    sizes: Vec<i64>,
    eos_token_id: u32,
) -> Result<NgramHasher, IndexError> {
    let multipliers = exact_len::<{ CONTEXT_LEN + 1 }>(dir, MULTIPLIERS_TENSOR, multipliers)?;
    let offsets = exact_len::<NUM_HEADS>(dir, OFFSETS_TENSOR, offsets)?;
    let sizes = exact_len::<NUM_HEADS>(dir, SIZES_TENSOR, sizes)?;
    Ok(NgramHasher { multipliers, offsets, sizes, eos: i64::from(eos_token_id) })
}

/// Converts a loaded tensor to a fixed-size array, or reports its wrong length as a header error.
fn exact_len<const N: usize>(dir: &Path, name: &str, values: Vec<i64>) -> Result<[i64; N], IndexError> {
    let len = values.len();
    <[i64; N]>::try_from(values).map_err(|_| {
        IndexError::Header(dir.to_path_buf(), format!("tensor {name} has length {len}, expected {expected}", expected = N))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform(m: [i64; 3], offset_step: i64, size_base: i64, size_step: i64, eos: i64) -> NgramHasher {
        NgramHasher {
            multipliers: m,
            offsets: std::array::from_fn(|h| offset_step * h as i64),
            sizes: std::array::from_fn(|h| size_base + size_step * h as i64),
            eos,
        }
    }

    // Parameter sets of SPEC section 7.1.
    fn p1() -> NgramHasher {
        uniform([3, 5, 7], 0, 1 << 20, 0, 7)
    }

    fn p2() -> NgramHasher {
        uniform([6364136223846793005, -2685821657736338717, 1442695040888963407], 1000, 997, 2, 7)
    }

    fn p3() -> NgramHasher {
        uniform([-3, 5, 11], 100, 10, 1, 2)
    }

    fn halves(lo: i64, hi: i64) -> [i64; NUM_HEADS] {
        std::array::from_fn(|h| if h < BIGRAM_HEADS { lo } else { hi })
    }

    #[test]
    fn p2_multipliers_match_hex() {
        assert_eq!(p2().multipliers, [0x5851F42D4C957F2D, -0x2545F4914F6CDD1D, 0x14057B7EF767814F]);
    }

    #[test]
    fn single_positions_p1() {
        let h = p1();
        assert_eq!(h.row_ids(100, [200, 300]), halves(708, 2800));
        // EOS as the nearest predecessor replaces the second one.
        assert_eq!(h.row_ids(100, [7, 300]), halves(271, 318));
        // EOS as the second predecessor only: the rule does not fire.
        assert_eq!(h.row_ids(100, [200, 7]), halves(708, 757));
        // Sequence start equals the EOS-nearest case.
        assert_eq!(h.row_ids(100, [7, 7]), halves(271, 318));
        assert_eq!(h.row_ids(100, h.start_context()), halves(271, 318));
        // EOS as the token itself has no effect on the rule.
        assert_eq!(h.row_ids(7, [200, 300]), halves(1021, 3017));
    }

    #[test]
    fn single_positions_p2_wrapping() {
        let h = p2();
        assert_eq!(
            h.row_ids(151643, [872, 198]),
            [545, 1733, 2752, 3603, 4310, 5198, 6697, 7067, 8017, 9984, 11001, 11593, 12715, 13812, 14629, 15644]
        );
        assert_eq!(
            h.row_ids(248076, [248044, 1]),
            [891, 1251, 2252, 3541, 4704, 5228, 6536, 7806, 8298, 9019, 10137, 11735, 12481, 13605, 14284, 15447]
        );
        assert_eq!(
            h.row_ids(248076, [7, 1]),
            [797, 1053, 2296, 3763, 4878, 5342, 6586, 7764, 8800, 9693, 10407, 11447, 12942, 13284, 14243, 15361]
        );
    }

    #[test]
    fn single_positions_p3_negative_codes() {
        let h = p3();
        assert_eq!(
            h.row_ids(4, [0, 0]),
            [8, 110, 200, 301, 402, 503, 604, 705, 806, 907, 1008, 1109, 1210, 1311, 1412, 1513]
        );
        assert_eq!(
            h.row_ids(1000, [1, 2]),
            [5, 108, 205, 308, 401, 505, 613, 714, 807, 902, 1019, 1101, 1211, 1309, 1419, 1519]
        );
        assert_eq!(
            h.row_ids(-1, [-2, -3]),
            [9, 100, 201, 302, 403, 504, 605, 706, 806, 904, 1002, 1100, 1220, 1319, 1418, 1517]
        );
    }

    #[test]
    fn negative_size_uses_absolute_value() {
        let mut h = p1();
        h.sizes = [-10; NUM_HEADS];
        // code2 = 100*3 ^ 200*5 = 708; 708 mod 10 = 8.
        assert_eq!(h.row_ids(100, [200, 300])[0], 8);
    }

    #[test]
    fn min_code_with_minus_one_size_is_zero() {
        let h = NgramHasher { multipliers: [1, 0, 0], offsets: [0; NUM_HEADS], sizes: [-1; NUM_HEADS], eos: 7 };
        assert_eq!(h.row_ids(i64::MIN, [0, 0]), [0; NUM_HEADS]);
    }

    #[test]
    #[should_panic]
    fn zero_size_panics() {
        let mut h = p1();
        h.sizes[3] = 0;
        let _ = h.row_ids(1, [2, 3]);
    }

    const BATCH_WANT: [[i64; NUM_HEADS]; 8] = [
        [8, 109, 210, 311, 412, 513, 614, 715, 812, 914, 1016, 1118, 1220, 1322, 1400, 1501],
        [5, 107, 209, 311, 413, 500, 601, 702, 811, 913, 1015, 1117, 1219, 1321, 1423, 1500],
        [9, 103, 207, 311, 401, 504, 607, 710, 813, 914, 1015, 1116, 1217, 1318, 1419, 1520],
        [9, 102, 203, 302, 413, 509, 603, 712, 807, 916, 1005, 1113, 1221, 1306, 1413, 1520],
        [9, 103, 207, 311, 401, 504, 607, 710, 805, 906, 1005, 1102, 1219, 1313, 1405, 1520],
        [2, 105, 208, 311, 400, 502, 604, 706, 804, 905, 1006, 1107, 1208, 1309, 1410, 1511],
        [9, 100, 201, 302, 403, 504, 605, 706, 807, 909, 1011, 1113, 1215, 1317, 1419, 1521],
        [7, 102, 207, 312, 403, 507, 611, 715, 807, 914, 1001, 1107, 1213, 1319, 1401, 1506],
    ];

    #[test]
    fn batch_vector_p3() {
        let h = p3();
        let got = h.batch_row_ids(&[4, 9, 2, 9, 2, 6, 7, 8], &[0, 3, 3, 8], &[[2, 2], [11, 12], [2, 30]]);
        assert_eq!(got, BATCH_WANT.to_vec());
    }

    #[test]
    fn batch_ignores_tokens_outside_requests() {
        let h = p3();
        let got = h.batch_row_ids(&[99, 4, 9, 2, 99], &[1, 4], &[[2, 2]]);
        assert_eq!(got, BATCH_WANT[..3].to_vec());
    }

    #[test]
    fn batch_with_no_requests_is_empty() {
        let h = p3();
        assert!(h.batch_row_ids(&[1, 2, 3], &[], &[]).is_empty());
        assert!(h.batch_row_ids(&[1, 2, 3], &[0], &[]).is_empty());
    }

    #[test]
    #[should_panic]
    fn batch_missing_context_for_empty_request_panics() {
        let h = p3();
        let _ = h.batch_row_ids(&[4, 9], &[0, 2, 2], &[[2, 2]]);
    }

    #[test]
    fn chunk_appends_after_existing_entries() {
        let h = p3();
        let sentinel = [-1i64; NUM_HEADS];
        let mut out = vec![sentinel, sentinel];
        h.chunk_row_ids(&[9, 2, 6, 7, 8], [2, 30], &mut out);
        assert_eq!(out.len(), 7);
        assert_eq!(out[..2], [sentinel, sentinel]);
        assert_eq!(out[2..], BATCH_WANT[3..]);
        h.chunk_row_ids(&[], [0, 0], &mut out);
        assert_eq!(out.len(), 7);
    }

    #[test]
    fn chunking_does_not_change_ids() {
        let h = p2();
        // Small deterministic sequence generator with EOS tokens mixed in.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let tokens: Vec<i64> = (0..1000)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = (state >> 33) as i64 % 300_000 - 50;
                if v % 5 == 0 { h.eos } else { v }
            })
            .collect();

        let mut whole = Vec::new();
        h.chunk_row_ids(&tokens, h.start_context(), &mut whole);
        assert_eq!(whole.len(), tokens.len());

        let before = |p: usize, back: usize| if p >= back { tokens[p - back] } else { h.eos };
        for size in [1, 2, 3, 97] {
            let mut pieces = Vec::new();
            for start in (0..tokens.len()).step_by(size) {
                let end = (start + size).min(tokens.len());
                h.chunk_row_ids(&tokens[start..end], [before(start, 2), before(start, 1)], &mut pieces);
            }
            assert_eq!(pieces, whole, "chunk size {size}");
        }

        // The single-position call with nearest-first predecessors agrees with the chunk call.
        for (p, ids) in whole.iter().enumerate() {
            assert_eq!(*ids, h.row_ids(tokens[p], [before(p, 1), before(p, 2)]));
        }
    }

    #[test]
    fn start_context_is_two_eos() {
        assert_eq!(p1().start_context(), [7, 7]);
        assert_eq!(p3().start_context(), [2, 2]);
    }

    #[test]
    fn num_rows_sums_sizes() {
        assert_eq!(p1().num_rows(), 16777216);
        assert_eq!(p2().num_rows(), 16192);
        assert_eq!(p3().num_rows(), 280);
    }

    #[test]
    fn assemble_builds_hasher() {
        let dir = Path::new("/ckpt");
        let h = assemble(dir, vec![-3, 5, 11], p3().offsets.to_vec(), p3().sizes.to_vec(), 2).unwrap();
        assert_eq!(h, p3());
        let big = assemble(dir, vec![1, 2, 3], vec![0; 16], vec![1; 16], u32::MAX).unwrap();
        assert_eq!(big.eos, 4_294_967_295);
    }

    fn header_message(r: Result<NgramHasher, IndexError>) -> String {
        match r {
            Err(IndexError::Header(dir, msg)) => {
                assert_eq!(dir, Path::new("/ckpt"));
                msg
            }
            other => panic!("expected a header error, got {other:?}"),
        }
    }

    #[test]
    fn assemble_reports_wrong_lengths_in_order() {
        let dir = Path::new("/ckpt");
        let msg = header_message(assemble(dir, vec![1, 2], vec![0; 15], vec![1; 16], 2));
        assert!(msg.contains(MULTIPLIERS_TENSOR), "{msg}");
        let msg = header_message(assemble(dir, vec![1, 2, 3], vec![0; 17], vec![1; 0], 2));
        assert!(msg.contains(OFFSETS_TENSOR), "{msg}");
        let msg = header_message(assemble(dir, vec![1, 2, 3], vec![0; 16], vec![1; 15], 2));
        assert!(msg.contains(SIZES_TENSOR), "{msg}");
    }
}
