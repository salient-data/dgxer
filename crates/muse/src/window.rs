//! The page pool of the 39 window layers. It decides only: who holds which page. The engine carries out what it says, on one stream and in the order of
//! the calls.
//!
//! A row sees the keys of the 2,047 rows before it and its own, so a session needs the pages of its last 2,047 rows and those of the rows it computes next.
//! The scheduler does not know this pool. It is as large as the worst case, so no request ever waits for a page of it.
//!
//! Pages have holders: a session, a snapshot, or both. A page is free when its last holder lets go. It may go to a new owner at once, because work that is
//! launched later runs later.

use crate::{Error, PAGE as PAGE_TOKENS, Result};

/// Rows before its own that a row of a window layer sees.
pub const BEFORE: usize = 2047;
/// The page of nobody: an entry without a page.
pub const NOBODY: u32 = 0;

/// The first row that a row at `len` sees.
pub fn low(len: usize) -> usize {
    len.saturating_sub(BEFORE)
}

/// Most pages that `n` rows behind each other touch.
pub const fn span(n: usize) -> usize {
    if n == 0 { 0 } else { (n + PAGE_TOKENS - 2) / PAGE_TOKENS + 1 }
}

/// Pages of a pool that cannot run dry, without the page of nobody. `ahead`: most rows of all rounds that may be queued for a session.
pub const fn pages(lanes: usize, snapshots: usize, pass_rows: usize, ahead: usize) -> usize {
    (lanes * span(BEFORE + ahead) + pass_rows.div_ceil(PAGE_TOKENS)).saturating_add(snapshots.saturating_mul(span(BEFORE)))
}

/// Pages behind each other: the one of block `first`, and those that follow.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Held {
    /// Rows with valid keys.
    pub(crate) len: usize,
    first: usize,
    pub(crate) pages: Vec<u32>,
}

impl Held {
    pub(crate) fn end(&self) -> usize {
        self.first + self.pages.len()
    }
}

/// What a call changed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Change {
    /// Entries of the session's table, {block, page}.
    pub entries: Vec<(usize, u32)>,
    /// A page whose keys go into another one before the session's next launch, {from, to}.
    pub copy: Option<(u32, u32)>,
    /// Pages that nobody holds any more. The strict mode of the tests fills them with NaN.
    pub freed: Vec<u32>,
}

/// The pool, the sessions by lane and the snapshots by slot.
#[derive(Clone, Debug)]
pub struct Pool {
    /// The page that is given out next is the last one.
    // `pub(crate)`: the model of gate G9a plants its faults here.
    pub(crate) free: Vec<u32>,
    pub(crate) holders: Vec<u32>,
    pub(crate) lanes: Vec<Held>,
    pub(crate) slots: Vec<Held>,
    /// For tests: a page that comes back is the next one to go out. Else it is the last, so that a page released too early stays readable for long.
    strict: bool,
}

impl Pool {
    /// `pages`: without the page of nobody.
    pub fn new(lanes: usize, slots: usize, pages: usize, strict: bool) -> Self {
        let free = (1..=pages as u32).rev().collect();
        Pool { free, holders: vec![0; pages + 1], lanes: vec![Held::default(); lanes], slots: vec![Held::default(); slots], strict }
    }

    pub fn free(&self) -> usize {
        self.free.len()
    }

    /// Rows with valid keys of a lane's session.
    pub fn len(&self, lane: usize) -> usize {
        self.lanes[lane].len
    }

    /// The page of a lane's row, or the page of nobody.
    pub fn page(&self, lane: usize, row: usize) -> u32 {
        let (h, block) = (&self.lanes[lane], row / PAGE_TOKENS);
        block.checked_sub(h.first).and_then(|i| h.pages.get(i)).copied().unwrap_or(NOBODY)
    }

    /// The first row of a snapshot that has a page, its length and its pages.
    pub fn snapshot(&self, slot: usize) -> (usize, usize, &[u32]) {
        let h = &self.slots[slot];
        (h.first * PAGE_TOKENS, h.len, &h.pages)
    }

    fn take(&mut self) -> Result<u32> {
        let p = self.free.pop().ok_or_else(|| Error::Other("the pool of window pages is empty: it was sized for less than what runs".into()))?;
        assert_eq!(self.holders[p as usize], 0, "window page {p} was free and had a holder");
        self.holders[p as usize] = 1;
        Ok(p)
    }

    /// One holder less for each page; those without a holder are free.
    pub(crate) fn drop_all(&mut self, pages: &[u32]) -> Vec<u32> {
        let mut freed = Vec::new();
        for &p in pages {
            let n = &mut self.holders[p as usize];
            assert!(p != NOBODY && *n > 0, "window page {p} is given back without a holder");
            *n -= 1;
            if *n == 0 {
                freed.push(p);
            }
        }
        if self.strict {
            self.free.extend(&freed);
        } else {
            self.free.splice(0..0, freed.iter().copied());
        }
        freed
    }

    /// W1 and W2: the session gets pages for its rows up to `to`, which is behind the last one.
    pub fn give(&mut self, lane: usize, to: usize) -> Result<Change> {
        let mut c = Change::default();
        while self.lanes[lane].end() * PAGE_TOKENS < to {
            let p = self.take()?;
            let h = &mut self.lanes[lane];
            c.entries.push((h.end(), p));
            h.pages.push(p);
        }
        Ok(c)
    }

    /// W3: the session has `len` rows with valid keys. Pages that no later row sees go.
    pub fn advance(&mut self, lane: usize, len: usize) -> Change {
        let h = &mut self.lanes[lane];
        assert!(len >= h.len && len <= h.end() * PAGE_TOKENS, "lane {lane}: {len} rows after {}, pages up to row {}", h.len, h.end() * PAGE_TOKENS);
        h.len = len;
        let n = (low(len) / PAGE_TOKENS).saturating_sub(h.first).min(h.pages.len());
        let (from, gone) = (h.first, h.pages.drain(..n).collect::<Vec<_>>());
        h.first += n;
        Change { entries: (from..from + n).map(|b| (b, NOBODY)).collect(), copy: None, freed: self.drop_all(&gone) }
    }

    /// W4: the snapshot holds what a row at `len` sees of the session. A boundary inside a pass comes before [`Pool::advance`] at the pass's end.
    pub fn save(&mut self, slot: usize, lane: usize, len: usize) -> Change {
        let h = &self.lanes[lane];
        let (from, to) = (low(len) / PAGE_TOKENS, len.div_ceil(PAGE_TOKENS));
        assert!(len > 0 && from >= h.first && to <= h.end(), "lane {lane}: a snapshot at {len} needs blocks {from} to {to}, there are {} to {}", h.first, h.end());
        let new = Held { len, first: from, pages: h.pages[from - h.first..to - h.first].to_vec() };
        // The new holder first: the slot's old pages may be the same ones.
        new.pages.iter().for_each(|&p| self.holders[p as usize] += 1);
        let old = std::mem::replace(&mut self.slots[slot], new);
        Change { freed: self.drop_all(&old.pages), ..Change::default() }
    }

    /// W5: a new session goes on where the snapshot was taken. It writes into the last page if that is partly filled, so it gets a copy of its own.
    pub fn restore(&mut self, lane: usize, slot: usize) -> Result<Change> {
        assert_eq!(self.lanes[lane], Held::default(), "lane {lane}: a snapshot comes into a session that has begun");
        let mut h = self.slots[slot].clone();
        assert!(h.len > 0, "snapshot {slot} holds nothing");
        let mut c = Change::default();
        let shared = h.len / PAGE_TOKENS - h.first;
        if shared < h.pages.len() {
            let own = self.take()?;
            c.copy = Some((h.pages[shared], own));
            h.pages[shared] = own;
        }
        h.pages[..shared].iter().for_each(|&p| self.holders[p as usize] += 1);
        c.entries = h.pages.iter().enumerate().map(|(i, &p)| (h.first + i, p)).collect();
        self.lanes[lane] = h;
        Ok(c)
    }

    /// W6: a pass that will not end. The pages behind the session's valid rows go.
    pub fn abort(&mut self, lane: usize) -> Change {
        let h = &mut self.lanes[lane];
        let keep = h.len.div_ceil(PAGE_TOKENS).saturating_sub(h.first).min(h.pages.len());
        let gone = h.pages.split_off(keep);
        let from = h.end();
        Change { entries: (from..from + gone.len()).map(|b| (b, NOBODY)).collect(), copy: None, freed: self.drop_all(&gone) }
    }

    /// W7: the lane's next session begins with nothing.
    pub fn reset(&mut self, lane: usize) -> Change {
        let h = std::mem::take(&mut self.lanes[lane]);
        Change { entries: (h.first..h.end()).map(|b| (b, NOBODY)).collect(), copy: None, freed: self.drop_all(&h.pages) }
    }

    /// A snapshot that is no longer needed. The engine is not told of an eviction, so only tests and the end call this.
    pub fn forget(&mut self, slot: usize) -> Change {
        let h = std::mem::take(&mut self.slots[slot]);
        Change { freed: self.drop_all(&h.pages), ..Change::default() }
    }

    /// Every page is free or has as many holders as hold it.
    pub fn check(&self) {
        let mut n = vec![0u32; self.holders.len()];
        self.lanes.iter().chain(&self.slots).flat_map(|h| &h.pages).for_each(|&p| n[p as usize] += 1);
        assert_eq!(n, self.holders, "holders of the window pages");
        let mut free = self.free.clone();
        free.sort_unstable();
        let want: Vec<u32> = (1..n.len() as u32).filter(|&p| n[p as usize] == 0).collect();
        assert_eq!(free, want, "free window pages");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: usize = PAGE_TOKENS;

    /// Every row that a session may read has a page: those that the next `ahead` rows see, and their own.
    fn sees(p: &Pool, lane: usize, ahead: usize) {
        let len = p.len(lane);
        (low(len)..len + ahead).for_each(|row| assert_ne!(p.page(lane, row), NOBODY, "lane {lane} at {len}: row {row} has no page"));
    }

    #[test]
    fn the_size_is_the_plans() {
        assert_eq!((span(0), span(1), span(2), span(64), span(65), span(66)), (0, 1, 2, 2, 2, 3));
        // By trying every place in a page.
        for n in 1..400 {
            assert_eq!(span(n), (0..P).map(|at| (at + n - 1) / P + 1).max().unwrap(), "{n} rows");
        }
        assert_eq!((span(BEFORE + 32), span(BEFORE)), (34, 33));
        assert_eq!(pages(8, 16, 4096, 32), 864);
        assert_eq!(pages(8, 64, 4096, 32), 2448);
    }

    /// A long prompt and a long answer: at every length the pages that the next rows see are there, and never more than the plan counts.
    #[test]
    fn a_session_keeps_its_window_and_no_more() {
        for strict in [false, true] {
            let mut p = Pool::new(1, 1, pages(1, 1, 2048, 32), strict);
            for _ in 0..4 {
                let to = p.len(0) + 2048;
                p.give(0, to).unwrap();
                sees(&p, 0, 2048);
                p.advance(0, to);
                p.check();
            }
            let all = p.free() + p.lanes[0].pages.len();
            for step in [1, 16, 3, 7].into_iter().cycle().take(900) {
                p.give(0, p.len(0) + 32).unwrap();
                sees(&p, 0, 32);
                assert!(p.lanes[0].pages.len() <= span(BEFORE + 32));
                p.advance(0, p.len(0) + step);
                let edge = low(p.len(0)) / P * P;
                assert!(edge == 0 || p.page(0, edge - 1) == NOBODY, "a page below the window is still held");
                assert_eq!(p.free() + p.lanes[0].pages.len(), all);
            }
            p.reset(0);
            p.check();
            assert_eq!(p.free(), all);
        }
    }

    /// A snapshot keeps its pages while its session writes on and ends, and two sessions go on from it without sharing the page that they write.
    #[test]
    fn a_snapshot_holds_its_pages() {
        for len in [1, 63, 64, 65, 2047, 2048, 2049, 4096, 4100] {
            let mut p = Pool::new(3, 2, 400, true);
            p.give(0, len + 32).unwrap();
            p.save(1, 0, len);
            let (first, at, held) = p.snapshot(1);
            assert_eq!((first, at, held.len()), (low(len) / P * P, len, len.div_ceil(P) - low(len) / P));
            let held = held.to_vec();
            p.advance(0, len);
            p.give(0, len + 5000).unwrap();
            let c = p.advance(0, len + 5000);
            assert!(c.freed.iter().all(|q| !held.contains(q)), "{len}: a page of the snapshot went");
            assert!(p.reset(0).freed.iter().all(|q| !held.contains(q)));
            for lane in [1, 2] {
                let c = p.restore(lane, 1).unwrap();
                assert_eq!(c.copy.is_some(), len % P != 0, "{len}");
                if let Some((from, to)) = c.copy {
                    assert!(from == *held.last().unwrap() && !held.contains(&to));
                }
                assert_eq!(p.len(lane), len);
                p.give(lane, len + 32).unwrap();
                sees(&p, lane, 32);
                p.check();
            }
            assert!((len..len + 32).all(|row| p.page(1, row) != p.page(2, row)), "{len}: two sessions write one page");
            // The same slot again, from a session that shares its pages.
            p.save(1, 2, len);
            p.check();
            for lane in [1, 2] {
                p.reset(lane);
            }
            assert!(!p.forget(1).freed.is_empty());
            p.check();
            assert_eq!(p.free(), 400);
        }
    }

    /// A pass that ends early gives back what it got, and nothing that others hold.
    #[test]
    fn an_aborted_pass_gives_its_pages_back() {
        let mut p = Pool::new(2, 1, 200, true);
        p.give(0, 100).unwrap();
        p.save(0, 0, 100);
        p.reset(0);
        for lane in [0, 1] {
            p.restore(lane, 0).unwrap();
        }
        let before = p.free();
        let c = p.give(0, 100 + 2048).unwrap();
        assert_eq!(c.entries.len(), 2148usize.div_ceil(P) - 2);
        assert_eq!(p.abort(0).freed.len(), c.entries.len());
        assert_eq!((p.free(), p.len(0)), (before, 100));
        sees(&p, 0, 0);
        // Nothing of the session has run yet: everything goes, the snapshot's pages stay.
        p.reset(0);
        p.give(0, 640).unwrap();
        assert_eq!(p.abort(0).freed.len(), 10);
        sees(&p, 1, 0);
        p.check();
    }

    #[test]
    fn an_empty_pool_is_an_error_and_takes_nothing_away() {
        let mut p = Pool::new(2, 0, 3, false);
        p.give(0, 128).unwrap();
        assert!(p.give(1, 128).unwrap_err().to_string().contains("window pages is empty"));
        p.check();
        assert_eq!((p.page(0, 0) != NOBODY, p.page(0, 127) != NOBODY, p.page(0, 128)), (true, true, NOBODY));
    }
}
