//! The host's part of a forward pass: which rows of a session stand in a launch, and in which pages their keys lie. Nothing here touches the GPU.

use std::ops::Range;

use crate::PAGE;

/// The page that no session ever gets. Table entries without a page name it, so a kernel that reads one of them finds this page and not another
/// session's keys. A test fills it with NaN.
pub const NO_PAGE: u32 = 0;

/// A run of rows of one session in a launch: its first row there, the number of rows, and the position of the first one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seq {
    pub row: usize,
    pub rows: usize,
    pub pos: usize,
}

impl Seq {
    /// As `muse_prep` and `muse_attend*` read it. They do not look at the fourth value.
    pub fn raw(&self) -> [i32; 4] {
        [self.row, self.rows, self.pos, 0].map(|v| i32::try_from(v).expect("a row or a position"))
    }
}

/// The rows of a session cut behind every multiple of [`crate::SNAP_EVERY`] tokens, with the snapshot that is due there. `slots`: those of the boundaries
/// behind position `from`, in order, -1 for none; or empty. No two rows of a piece share a slot of a drafter's ring, which is as long.
pub fn cuts(seq: Seq, from: usize, slots: &[i32]) -> Vec<(Seq, Option<usize>)> {
    const EVERY: usize = crate::SNAP_EVERY;
    let (mut out, end, mut pos) = (Vec::new(), seq.pos + seq.rows, seq.pos);
    while pos < end {
        let next = end.min((pos / EVERY + 1) * EVERY);
        let due = next.is_multiple_of(EVERY).then(|| slots.get(next / EVERY - from / EVERY - 1)).flatten();
        out.push((Seq { row: seq.row + pos - seq.pos, rows: next - pos, pos }, due.and_then(|s| usize::try_from(*s).ok())));
        pos = next;
    }
    out
}

/// `n` rows in pieces of `size`, the last one shorter if need be.
///
/// # Panics
/// If `size` is 0.
pub fn pieces(n: usize, size: usize) -> impl Iterator<Item = Range<usize>> {
    assert!(size > 0, "pieces of no rows");
    (0..n).step_by(size).map(move |a| a..n.min(a + size))
}

/// The pages of one session, in the order of its positions.
#[derive(Clone, Debug)]
pub struct Lane {
    pages: Vec<u32>,
    len: usize,
    width: usize,
}

impl Lane {
    /// A session without rows, for at most `width` pages.
    pub fn new(width: usize) -> Self {
        Lane { pages: Vec::new(), len: 0, width }
    }

    /// Positions that are taken.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Takes the next `rows` positions, and from the end of `free` the pages they need. None, and nothing has changed, if `free` or the table is too
    /// short for them.
    ///
    /// # Panics
    /// If `rows` is 0, or `free` holds [`NO_PAGE`].
    pub fn add(&mut self, rows: usize, free: &mut Vec<u32>) -> Option<Seq> {
        assert!(rows > 0, "a launch without rows");
        let need = (self.len + rows).div_ceil(PAGE);
        let more = need - self.pages.len();
        if need > self.width || more > free.len() {
            return None;
        }
        let new = free.split_off(free.len() - more);
        assert!(!new.contains(&NO_PAGE), "page {NO_PAGE} belongs to nobody");
        self.pages.extend(new.into_iter().rev());
        let seq = Seq { row: 0, rows, pos: self.len };
        self.len += rows;
        Some(seq)
    }

    /// The session's row of the page table, always `width` entries.
    pub fn table(&self) -> Vec<i32> {
        let mut t: Vec<i32> = self.pages.iter().map(|p| i32::try_from(*p).expect("a page")).collect();
        t.resize(self.width, NO_PAGE as i32);
        t
    }

    /// Gives all pages back.
    pub fn clear(&mut self, free: &mut Vec<u32>) {
        free.extend(self.pages.drain(..).rev());
        self.len = 0;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::*;

    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 16) % n as u64) as usize
        }
    }

    #[test]
    fn pieces_cover_every_row_once_and_in_order() {
        for n in [0, 1, 6, 7, 8, 63, 64, 65, 299, 2390] {
            for size in [1, 7, 64, 2048] {
                let all: Vec<_> = pieces(n, size).collect();
                assert_eq!(all.iter().cloned().flatten().collect::<Vec<_>>(), (0..n).collect::<Vec<_>>(), "{n} in {size}");
                assert!(all.iter().all(|p| (1..=size).contains(&p.len())) && all.iter().rev().skip(1).all(|p| p.len() == size), "{n} in {size}");
            }
        }
    }

    /// Three sessions grow in turn and end at random. The model is a map from a slot of the cache to its owner and position; the slot is computed from
    /// the table and the sequence alone, as the kernels do it.
    #[test]
    fn every_position_keeps_a_slot_of_its_own() {
        const PAGES: u32 = 40;
        const WIDTH: usize = 24;
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut free: Vec<u32> = (1..PAGES).collect();
        for i in (1..free.len()).rev() {
            free.swap(i, rng.below(i + 1));
        }
        let mut lanes = [(); 3].map(|()| Lane::new(WIDTH));
        let mut owner: HashMap<(i32, usize), (usize, usize)> = HashMap::new();
        let (mut full, mut ends, mut crossed) = (0, 0, 0);
        for _ in 0..4000 {
            let l = rng.below(3);
            if rng.below(40) == 0 {
                lanes[l].clear(&mut free);
                owner.retain(|_, o| o.0 != l);
                ends += 1;
            }
            let rows = 1 + rng.below(64);
            let before = (lanes[l].clone(), free.clone());
            let Some(seq) = lanes[l].add(rows, &mut free) else {
                let need = (before.0.len() + rows).div_ceil(PAGE);
                assert!(need > WIDTH || need - before.0.pages.len() > before.1.len(), "refused without a reason");
                assert!(lanes[l].pages == before.0.pages && lanes[l].len == before.0.len && free == before.1, "a refused launch changed something");
                full += 1;
                continue;
            };
            assert_eq!(seq, Seq { row: 0, rows, pos: before.0.len() });
            assert_eq!(seq.raw()[..3], [0, rows as i32, before.0.len() as i32]);
            crossed += usize::from(seq.pos / PAGE != (seq.pos + rows - 1) / PAGE);
            let table = lanes[l].table();
            assert_eq!(table.len(), WIDTH);
            for pos in seq.pos..seq.pos + rows {
                let slot = (table[pos / PAGE], pos % PAGE);
                assert_ne!(slot.0, NO_PAGE as i32);
                assert_eq!(owner.insert(slot, (l, pos)), None, "slot {slot:?} had an owner");
            }
            // Every earlier position of every session still lies where it was written.
            for (i, lane) in lanes.iter().enumerate() {
                let table = lane.table();
                assert!((0..lane.len()).all(|pos| owner.get(&(table[pos / PAGE], pos % PAGE)) == Some(&(i, pos))), "session {i} lost a position");
                assert!(table[lane.len().div_ceil(PAGE)..].iter().all(|p| *p == NO_PAGE as i32));
            }
            // No page is lost and none stands in two places.
            let all: Vec<u32> = free.iter().chain(lanes.iter().flat_map(|l| &l.pages)).copied().collect();
            assert!(all.len() == PAGES as usize - 1 && all.iter().collect::<HashSet<_>>().len() == all.len());
        }
        assert!(full > 0 && ends > 0 && crossed > 0, "the test never reached: refused {full}, ended {ends}, two pages in a launch {crossed}");
    }

    /// Against a walk over the single positions: a ring of 2,048 slots that takes a row at a time, and a copy of it at every boundary that has a slot.
    #[test]
    fn a_run_ends_at_every_snapshot() {
        const EVERY: usize = crate::SNAP_EVERY;
        let mut rng = Rng(0x5851_f42d_4c95_7f2d);
        let (mut two, mut none, mut exact) = (0, 0, 0);
        for _ in 0..2000 {
            let from = PAGE * rng.below(200);
            let (rows, row) = (1 + rng.below(4096), rng.below(50));
            let due = crate::snap_boundaries(from, rows);
            let slots: Vec<i32> = (0..due as i32).map(|i| if rng.below(4) == 0 { -1 } else { 10 + i }).collect();
            // A pass whole, or in pieces of up to 64 as the decode kernels take it.
            let size = if rng.below(2) == 0 { rows } else { 1 + rng.below(64) };
            let mut got: Vec<(usize, Option<usize>)> = Vec::new();
            for p in pieces(rows, size) {
                for (run, snap) in cuts(Seq { row: row + p.start, rows: p.len(), pos: from + p.start }, from, &slots) {
                    assert!(run.rows > 0 && run.rows <= EVERY && run.pos / EVERY == (run.pos + run.rows - 1) / EVERY, "a run {run:?} writes a slot twice");
                    got.extend((0..run.rows).map(|i| (run.row + i - row + from, if i + 1 == run.rows { snap } else { None })));
                }
            }
            let mut want = Vec::new();
            let mut left = slots.iter();
            for pos in from..from + rows {
                let slot = (pos + 1).is_multiple_of(EVERY).then(|| *left.next().unwrap()).filter(|s| *s >= 0);
                want.push((pos, slot.map(|s| s as usize)));
            }
            assert_eq!(got, want, "{rows} rows from {from}, slots {slots:?}");
            assert!(cuts(Seq { row, rows, pos: from }, from, &[]).iter().all(|c| c.1.is_none()));
            (two, none, exact) = (two + usize::from(due == 2), none + usize::from(due == 0), exact + usize::from((from + rows).is_multiple_of(EVERY)));
        }
        assert!(two > 0 && none > 0, "never reached: two boundaries {two}, none {none}; at a boundary's end {exact}");
        // A pass that ends exactly at a boundary, as the server cuts them.
        assert_eq!(cuts(Seq { row: 3, rows: 2048, pos: 2048 }, 2048, &[5]), [(Seq { row: 3, rows: 2048, pos: 2048 }, Some(5))]);
    }

    #[test]
    #[should_panic(expected = "belongs to nobody")]
    fn the_empty_page_is_never_given_away() {
        Lane::new(4).add(1, &mut vec![5, NO_PAGE]);
    }
}
