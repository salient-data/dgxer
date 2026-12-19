//! Host side of the MTP draft head (kernels/mtp.cu): the draft vocabulary and
//! the per-round parameters of the draft sampler.
//!
//! A draft step's sampler is `sample_prep` over the head's top-64 candidates
//! with [`draft_seqs`] as its parameters, then `mtp_draft_pick`, which writes
//! the draft token and its distribution q where `sample_accept` reads them:
//! [`SampleDraft`](crate::sample::SampleDraft) in sparse form with
//! `q_k = MAX_CAND`. The draft distribution is the target's sampling
//! parameters applied to the draft logits, with top-k capped at 64 so that q
//! is exactly the list it was drawn from; rejection sampling stays exact for
//! any q, so the cap only changes acceptance.

use crate::sample::{MAX_CAND, SampleSeq};

/// Draft rows 0..65535 are token ids 0..65535 (the reduced draft vocabulary).
pub const DRAFT_BASE: usize = 65_536;
/// The added tokens 248044..248076 follow as draft rows 65536..65568: both
/// EOS ids (248044 `<|endoftext|>`, 248046 `<|im_end|>`), `<think>` 248068,
/// `</think>` 248069, `<tool_call>` 248058, `</tool_call>` 248059 and every
/// other added token.
pub const SPECIAL0: usize = 248_044;
pub const N_SPECIAL: usize = 33;
/// Draft rows with a token.
pub const DRAFT_VALID: usize = DRAFT_BASE + N_SPECIAL;
/// Draft rows as stored: padded to whole 32-row NVFP4 slices.
pub const DRAFT_ROWS: usize = 65_600;
pub const SLICES: usize = DRAFT_ROWS / 32;
/// Bytes of the packed draft head: 2050 slices x HIDDEN / 128 T4 tiles (20 for Qwen3.8) of 2304 bytes.
pub const HEAD_BYTES: usize = SLICES * (dgx_shapes::HIDDEN / 128) * 2304;
/// Philox stream of the draft draw (sample_accept uses 0 and 1).
pub const DRAFT_STREAM: u32 = 2;

/// The target token id of draft row `d`.
pub fn draft_to_token(d: usize) -> u32 {
    assert!(d < DRAFT_VALID);
    if d < DRAFT_BASE { d as u32 } else { (SPECIAL0 + d - DRAFT_BASE) as u32 }
}

/// The draft row of token `t`, if the draft vocabulary has it.
pub fn token_to_draft(t: u32) -> Option<usize> {
    let t = t as usize;
    if t < DRAFT_BASE {
        Some(t)
    } else if (SPECIAL0..SPECIAL0 + N_SPECIAL).contains(&t) {
        Some(DRAFT_BASE + t - SPECIAL0)
    } else {
        None
    }
}

/// `sample_prep` parameters for the draft rows of a round: one row per
/// sequence (row_start = sequence index), the target's temperature, top_p,
/// min_p and seed, and top_k capped to 1..=64 (64 when off).
pub fn draft_seqs(target: &[SampleSeq]) -> Vec<SampleSeq> {
    target
        .iter()
        .enumerate()
        .map(|(s, t)| SampleSeq {
            row_start: s as u32,
            n_draft: 0,
            top_k: if (1..=MAX_CAND as i32).contains(&t.top_k) { t.top_k } else { MAX_CAND as i32 },
            ..*t
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_vocabulary_has_the_special_tokens() {
        // Both EOS ids, <think>, </think>, <tool_call>, </tool_call>, <tool_response>, </tool_response>.
        for t in [248_044u32, 248_046, 248_068, 248_069, 248_058, 248_059, 248_066, 248_067, 248_076] {
            let d = token_to_draft(t).unwrap_or_else(|| panic!("token {t} missing"));
            assert_eq!(draft_to_token(d), t);
        }
        assert_eq!(token_to_draft(65_535), Some(65_535));
        assert_eq!(token_to_draft(65_536), None);
        assert_eq!(token_to_draft(248_077), None);
        assert!(DRAFT_VALID <= DRAFT_ROWS && DRAFT_ROWS % 32 == 0);
    }
}
