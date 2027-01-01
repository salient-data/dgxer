//! `#[repr(C)]` mirrors of the structs in kernels/sample.cu. Field order,
//! sizes and alignment must match the CUDA definitions exactly; the size
//! asserts below catch drift in either direction.

/// Most candidates per row that `sample_prep` reads.
pub const MAX_CAND: usize = 64;
/// Most tokens one sequence emits per round (drafts + 1).
pub const MAX_OUT: usize = 32;

/// `SampleRow::mode`.
pub const MODE_GREEDY: i32 = 0;
pub const MODE_LIST: i32 = 1;
pub const MODE_FULL: i32 = 2;

/// `SampleRow::status` and `SampleOut::status`.
pub const STATUS_OK: i32 = 0;
/// The row needs the full logits (sampled with top_k off or above the
/// candidate count, or a grammar mask that rejects every candidate) and none
/// were given. The sequence emits nothing; rerun the round's sampling with
/// full logits.
pub const STATUS_NEED_FULL: i32 = 1;
/// The grammar mask allows no token at all.
pub const STATUS_NO_TOKEN: i32 = 2;
/// The sequence is off this round (sample_accept emits nothing).
pub const STATUS_LANE_OFF: i32 = 3;
/// The row's logits hold a NaN or +Inf (non-finite containment): its hidden state is not finite. The sequence
/// emits nothing; the host fails that request alone ([`crate::driver::RoundDriver`] collects it per lane).
pub const STATUS_NONFINITE: i32 = 4;

/// Per-sequence sampling parameters for one round.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SampleSeq {
    /// First target row of the sequence.
    pub row_start: u32,
    /// Drafts verified this round; the sequence uses `n_draft + 1` rows. At most `MAX_OUT - 1`.
    pub n_draft: u32,
    /// Sequence position of the token produced by `row_start`; keys the noise.
    pub pos0: u32,
    /// `<= 0` selects greedy decoding.
    pub temperature: f32,
    /// `<= 0` disables top-k.
    pub top_k: i32,
    /// `>= 1` disables top-p.
    pub top_p: f32,
    /// `<= 0` disables min-p.
    pub min_p: f32,
    pub _pad: u32,
    pub seed: u64,
}

/// `sample_prep`'s per-row distribution.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SampleRow {
    pub mode: i32,
    pub status: i32,
    pub argmax: i32,
    /// `MODE_LIST`: valid entries in `ids` and `p`.
    pub n: i32,
    /// The temperature applied (1 for greedy).
    pub temp: f32,
    /// `MODE_FULL`: max of logit / T over allowed tokens.
    pub m: f32,
    /// `MODE_FULL`: a token is kept iff the order key of logit / T is `>= thr_key`.
    pub thr_key: u32,
    /// `MODE_FULL`: 1 / sum over kept tokens of exp(logit / T - m).
    pub inv_z: f32,
    pub ids: [i32; MAX_CAND],
    pub p: [f32; MAX_CAND],
}

/// The draft distribution q of the token verified at each row.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SampleDraft {
    /// `[R]` device pointer: the draft token verified at row r, in target ids.
    pub tokens: u64,
    /// 0: q is one-hot at the draft token (greedy draft); 1: sparse; 2: dense.
    pub q_mode: i32,
    /// Sparse: entries per row.
    pub q_k: i32,
    /// Sparse: `[R][q_k]` i32 target ids, -1 unused.
    pub q_ids: u64,
    /// Sparse: `[R][q_k]` f32.
    pub q_p: u64,
    /// Dense: `[R][q_vocab]` f32 over the draft vocabulary.
    pub q_dense: u64,
    /// Dense: `[V]` i32 target id -> draft vocabulary row, -1 absent.
    pub t2d: u64,
    pub q_vocab: i32,
    pub _pad: i32,
}

/// One sequence's result in the device-mapped host ring.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SampleOut {
    /// The round tag, written last behind a system-scope fence.
    pub tag: u32,
    /// Tokens emitted: accepted drafts + 1, or 0 on error.
    pub n_tokens: u32,
    pub status: i32,
    pub n_accepted: u32,
    pub tokens: [i32; MAX_OUT],
}

impl SampleOut {
    /// The tokens emitted.
    pub fn tokens(&self) -> &[i32] {
        &self.tokens[..self.n_tokens as usize]
    }
}

const _: () = assert!(size_of::<SampleSeq>() == 40);
const _: () = assert!(size_of::<SampleRow>() == 32 + 8 * MAX_CAND);
const _: () = assert!(size_of::<SampleDraft>() == 56);
const _: () = assert!(size_of::<SampleOut>() == 16 + 4 * MAX_OUT);
