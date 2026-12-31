//! The finished rows of pictures, and their way into a prompt: a store of `[max_ctx][6656]` BF16 values, and for each lane the parts of it that its prompt's
//! slots take. A row stands in the place of its token's row, behind the embedding's own RMS norm. Muse counts positions on by one through a picture, so
//! nothing but the rows is needed.

use dgx_engine::media::{LaneMedia, MediaRows};
use dgx_gpu::{Context, DeviceBuffer, Stream, sys};
use dgx_shapes::HIDDEN;

use crate::rows::Seq;
use crate::{Error, Result};

/// `n` rows of the store from `from` on, which take the pass's rows from `to` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copy {
    pub from: usize,
    pub to: usize,
    pub n: usize,
}

/// What the rows of `seq` take from the store.
pub fn copies(parts: &[MediaRows], seq: Seq) -> impl Iterator<Item = Copy> + '_ {
    parts.iter().filter_map(move |r| {
        let (a, b) = (r.start.max(seq.pos), (r.start + r.n).min(seq.pos + seq.rows));
        (a < b).then(|| Copy { from: r.row0 + a - r.start, to: seq.row + a - seq.pos, n: b - a })
    })
}

/// The bytes of the store for a context of `max_ctx` tokens.
pub fn store_bytes(max_ctx: usize) -> u64 {
    2 * (max_ctx * HIDDEN) as u64
}

pub struct Store {
    pub rows: DeviceBuffer<u16>,
    max_ctx: usize,
    lanes: Vec<Vec<MediaRows>>,
}

impl Store {
    pub fn new(ctx: &std::sync::Arc<Context>, max_ctx: usize, lanes: usize) -> Result<Self> {
        Ok(Self { rows: DeviceBuffer::alloc(ctx, max_ctx * HIDDEN)?, max_ctx, lanes: vec![Vec::new(); lanes] })
    }

    /// The parts for the next prompt of `lane`, None for one without a picture.
    pub fn set(&mut self, lane: usize, media: Option<LaneMedia>) -> Result<()> {
        let lanes = self.lanes.len();
        let held = self.lanes.get_mut(lane).ok_or_else(|| Error::Other(format!("lane {lane} outside the engine's {lanes}")))?;
        let parts = media.map_or_else(Vec::new, |m| m.rows);
        if let Some(why) = misfit(&parts, self.max_ctx) {
            return Err(Error::Other(why));
        }
        *held = parts;
        Ok(())
    }

    /// Queues the copies for the rows of `seqs` over the embeddings at `h`, `[rows][6656]`. Called behind every embedding of a prompt's tokens.
    pub fn write(&self, s: &Stream, seqs: impl IntoIterator<Item = (usize, Seq)>, h: &DeviceBuffer<u16>) -> Result<()> {
        for (lane, seq) in seqs {
            for c in copies(&self.lanes[lane], seq) {
                assert!((c.from + c.n) * HIDDEN <= self.rows.len() && (c.to + c.n) * HIDDEN <= h.len(), "{c:?}");
                let at = |b: &DeviceBuffer<u16>, row: usize| b.device_ptr() + 2 * (row * HIDDEN) as u64;
                // SAFETY: both spans lie in their buffers, which live as long as the engine's stream.
                let rc = unsafe { sys::cuMemcpyDtoDAsync_v2(at(h, c.to), at(&self.rows, c.from), 2 * c.n * HIDDEN, s.raw()) };
                if rc != sys::CUresult::CUDA_SUCCESS {
                    return Err(Error::Other(format!("pictures: copy of {} rows into a prompt: {rc:?}", c.n)));
                }
            }
        }
        Ok(())
    }
}

/// Why these parts do not fit a context of `max_ctx` tokens and a store of as many rows, or take one slot twice.
fn misfit(parts: &[MediaRows], max_ctx: usize) -> Option<String> {
    let past = |at: usize, n: usize| at.checked_add(n).is_none_or(|end| end > max_ctx);
    if let Some(r) = parts.iter().find(|r| past(r.start, r.n) || past(r.row0, r.n)) {
        return Some(format!("pictures: {} rows from row {} of the store for the tokens from {} on; the context and the store have {max_ctx}", r.n, r.row0, r.start));
    }
    let mut sorted: Vec<(usize, usize)> = parts.iter().map(|r| (r.start, r.start + r.n)).collect();
    sorted.sort_unstable();
    sorted.windows(2).find(|w| w[0].1 > w[1].0).map(|w| format!("pictures: token {} has two rows", w[1].0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(start: usize, n: usize, row0: usize) -> MediaRows {
        MediaRows { start, n, row0 }
    }

    /// Every way to cut a prompt with three pictures into passes gives each slot its own row, and a text slot none.
    #[test]
    fn every_cut_of_a_prompt_takes_the_same_rows() {
        // The second picture's rows lie in two parts of the store, the later one in front.
        let parts = [part(3, 4, 20), part(9, 2, 38), part(11, 3, 5), part(20, 1, 0)];
        let mut want = [None; 24];
        for r in parts {
            for i in 0..r.n {
                want[r.start + i] = Some(r.row0 + i);
            }
        }
        for size in 1..=24 {
            for first in 0..size {
                let (mut got, mut pos) = ([None; 24], 0);
                while pos < 24 {
                    let rows = if pos == 0 && first > 0 { first } else { size }.min(24 - pos);
                    // The pass's rows begin at 7: another session stands in front.
                    for c in copies(&parts, Seq { row: 7, rows, pos }) {
                        assert!(c.to >= 7 && c.to + c.n <= 7 + rows);
                        for i in 0..c.n {
                            assert!(got[pos + c.to - 7 + i].replace(c.from + i).is_none(), "a slot twice");
                        }
                    }
                    pos += rows;
                }
                assert_eq!(got, want, "passes of {size}, the first of {first}");
            }
        }
    }

    #[test]
    fn parts_outside_or_twice_are_refused() {
        assert_eq!(misfit(&[part(0, 64, 0), part(64, 36, 64)], 100), None);
        for bad in [[part(0, 1, 0), part(64, 37, 0)], [part(0, 1, 0), part(5, 10, 91)], [part(5, 10, 0), part(14, 2, 50)], [part(0, 1, 0), part(usize::MAX, 2, 0)]] {
            assert!(misfit(&bad, 100).is_some(), "{bad:?}");
        }
    }
}
