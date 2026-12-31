//! The host's part of the engine's cache: each lane's rows of the two page tables, and the open prompt pass. Nothing here touches the GPU.
//!
//! The global layers have the scheduler's pages. The scheduler counts them from 0; on the device page 0 belongs to nobody ([`NO_PAGE`]), so the
//! scheduler's page `p` is `p + 1` there. The window layers have the pages of [`crate::window::Pool`], which counts as the device does.

use crate::rows::{NO_PAGE, Seq};
use crate::{Error, PAGE, Result, VOCAB};

/// A page of one layer: `[HEADS][PAGE][ROW_BYTES]`, a row being the key and the value of one token in one head, BF16.
pub(crate) const HEADS: usize = 2;
pub(crate) const ROW_BYTES: usize = 2 * 128 * 2;
const _: () = assert!(HEADS * PAGE * ROW_BYTES == crate::forward::PAGE_BYTES);

/// Layers of each kind, and a layer's place among those of its kind. Every fourth layer is a global one.
pub(crate) const GLOBAL: usize = dgx_shapes::LAYERS / 4;
pub(crate) const WINDOWED: usize = dgx_shapes::LAYERS - GLOBAL;

pub(crate) fn is_window(l: usize) -> bool {
    l % 4 != 3
}

pub(crate) fn place(l: usize) -> usize {
    if is_window(l) { l - l / 4 } else { l / 4 }
}

fn bad<T>(text: String) -> Result<T> {
    Err(Error::Other(text))
}

/// Where the first `rows` rows behind the start of `pages` lie in a cache `[layers][stride][HEADS][PAGE][ROW_BYTES]`: the whole pages, counted in pages from
/// the start of the cache, and the rows of a partly filled last page, counted in rows of one head. `pages`: as the device counts them.
pub(crate) fn places(pages: &[u32], rows: usize, layers: usize, stride: usize) -> [Vec<u32>; 2] {
    let at = |l: usize, p: u32| l * stride + p as usize;
    let whole = (0..layers).flat_map(|l| pages[..rows / PAGE].iter().map(move |p| at(l, *p))).collect::<Vec<_>>();
    let last = pages.get(rows / PAGE).copied().filter(|_| !rows.is_multiple_of(PAGE));
    let part = last.into_iter().flat_map(|p| (0..layers * HEADS).flat_map(move |i| (0..rows % PAGE).map(move |r| (at(i / HEADS, p) * HEADS + i % HEADS) * PAGE + r))).collect::<Vec<_>>();
    let small = |v: Vec<usize>| v.into_iter().map(|i| u32::try_from(i).expect("a place in the cache")).collect();
    [small(whole), small(part)]
}

/// The most entries of [`places`] in both lists together, for a session or a snapshot of up to `pages` pages.
pub(crate) const fn most_places(pages: usize, layers: usize) -> usize {
    layers * (pages + HEADS * PAGE)
}

/// A page table: a row of `width` entries for each lane, as the kernels read it. The engine has two of them.
pub(crate) struct Tables {
    entries: Vec<i32>,
    width: usize,
    pages: usize,
}

impl Tables {
    pub fn new(lanes: usize, width: usize, pages: usize) -> Self {
        Tables { entries: vec![NO_PAGE as i32; lanes * width], width, pages }
    }

    /// Pages of the scheduler, and the most of one lane.
    pub fn pages(&self) -> usize {
        self.pages
    }

    pub fn width(&self) -> usize {
        self.width
    }

    /// A lane's row as the device reads it.
    pub fn row(&self, lane: usize) -> &[i32] {
        &self.entries[lane * self.width..][..self.width]
    }

    pub fn clear(&mut self, lane: usize) {
        self.entries[lane * self.width..][..self.width].fill(NO_PAGE as i32);
    }

    /// Entries `start..` of a lane's row become the scheduler's `pages`. On an error nothing has changed.
    pub fn set(&mut self, lane: usize, start: usize, pages: &[u32]) -> Result<()> {
        if (lane + 1) * self.width > self.entries.len() || start + pages.len() > self.width {
            return bad(format!("{} pages from entry {start} of lane {lane}: a lane has {} entries", pages.len(), self.width));
        }
        if let Some(p) = pages.iter().find(|p| **p as usize >= self.pages) {
            return bad(format!("page {p} of {}", self.pages));
        }
        let at = lane * self.width + start;
        for (entry, p) in self.entries[at..].iter_mut().zip(pages) {
            *entry = i32::try_from(p + 1).expect("a page");
        }
        Ok(())
    }

    /// The rows of these lanes, one after the other, as a launch over their sessions takes them.
    pub fn rows(&self, lanes: &[usize]) -> Vec<i32> {
        lanes.iter().flat_map(|l| self.row(*l)).copied().collect()
    }

    /// For the window layers: entries {block, page} of a lane, blocks behind each other, pages as the device counts them. Gives the first block and how many
    /// there are.
    pub fn put(&mut self, lane: usize, entries: &[(usize, u32)]) -> Result<(usize, usize)> {
        let start = entries.first().map_or(0, |e| e.0);
        if (lane + 1) * self.width > self.entries.len() || start + entries.len() > self.width {
            return bad(format!("{} window pages from entry {start} of lane {lane}: a lane has {} entries", entries.len(), self.width));
        }
        if let Some(e) = entries.iter().enumerate().find(|(i, e)| e.0 != start + i || e.1 as usize > self.pages) {
            return bad(format!("entry {} of lane {lane}: {:?}, expected block {} and a page up to {}", e.0, e.1, start + e.0, self.pages));
        }
        for (to, e) in self.entries[lane * self.width + start..].iter_mut().zip(entries) {
            *to = i32::try_from(e.1).expect("a page");
        }
        Ok((start, entries.len()))
    }

    /// Where the first `rows` rows of a session on these pages of the scheduler lie in the cache of `layers` layers ([`places`]). Pages behind them do not
    /// count.
    pub fn regions(&self, pages: &[u32], rows: usize, layers: usize) -> Result<[Vec<u32>; 2]> {
        if pages.len() > self.width || pages.iter().any(|p| *p as usize >= self.pages) {
            return bad(format!("pages {pages:?}: a lane has at most {} of the {}", self.width, self.pages));
        }
        if pages.len() < rows.div_ceil(PAGE) {
            return bad(format!("{rows} rows on {} pages", pages.len()));
        }
        Ok(places(&pages.iter().map(|p| p + 1).collect::<Vec<_>>(), rows, layers, self.pages + 1))
    }

    /// Refuses a launch of `seq` that the lane has no pages for. The kernels would read and write the page that belongs to nobody.
    pub fn check(&self, lane: usize, seq: Seq, max_ctx: usize) -> Result<()> {
        self.check_from(lane, 0, seq, max_ctx)
    }

    /// The same for a launch that reads no row before `from`.
    pub fn check_from(&self, lane: usize, from: usize, seq: Seq, max_ctx: usize) -> Result<()> {
        let end = seq.pos + seq.rows;
        if (lane + 1) * self.width > self.entries.len() {
            return bad(format!("lane {lane} of {}", self.entries.len() / self.width));
        }
        if seq.rows == 0 || end > max_ctx {
            return bad(format!("{} rows from position {} in a context of {max_ctx}", seq.rows, seq.pos));
        }
        match self.row(lane)[from / PAGE..end.div_ceil(PAGE)].iter().position(|p| *p == NO_PAGE as i32) {
            Some(i) => bad(format!("lane {lane} has no page for position {}, and its rows go up to {end}", (from / PAGE + i) * PAGE)),
            None => Ok(()),
        }
    }
}

/// An open prompt pass: its sessions with their rows, all tokens, and the next layer.
#[derive(Debug)]
pub(crate) struct Pass {
    pub seqs: Vec<(usize, Seq)>,
    pub tokens: Vec<u32>,
    /// For each session: the snapshot of each boundary that its rows cross (-1: none), or nothing.
    pub slots: Vec<Vec<i32>>,
    pub packed: bool,
    pub next: usize,
}

impl Pass {
    /// `seqs`: lane, first position, tokens, and the snapshot of each boundary that the rows cross (-1: none), or no snapshots at all.
    pub fn new(seqs: &[(usize, usize, &[u32], &[i32])], packed: bool, max_ctx: usize, snapshots: usize, tables: &Tables) -> Result<Self> {
        let mut pass = Pass { seqs: Vec::with_capacity(seqs.len()), tokens: Vec::new(), slots: Vec::with_capacity(seqs.len()), packed, next: 0 };
        if seqs.is_empty() {
            return bad("a prompt pass without sessions".into());
        }
        for &(lane, pos, tokens, slots) in seqs {
            let seq = Seq { row: pass.tokens.len(), rows: tokens.len(), pos };
            tables.check(lane, seq, max_ctx)?;
            if pass.seqs.iter().any(|s| s.0 == lane) {
                return bad(format!("lane {lane} stands twice in a prompt pass"));
            }
            if let Some(t) = tokens.iter().find(|t| **t as usize >= VOCAB) {
                return bad(format!("token {t} of {VOCAB}"));
            }
            let crossed = crate::snap_boundaries(pos, tokens.len());
            if !slots.is_empty() && (slots.len() != crossed || !pos.is_multiple_of(PAGE)) {
                return bad(format!("{} snapshots for {crossed} boundaries from position {pos}", slots.len()));
            }
            if let Some(s) = slots.iter().find(|s| **s < -1 || **s >= snapshots as i32) {
                return bad(format!("snapshot {s} of {snapshots}"));
            }
            pass.seqs.push((lane, seq));
            pass.slots.push(slots.to_vec());
            pass.tokens.extend_from_slice(tokens);
        }
        Ok(pass)
    }

    pub fn list(&self) -> Vec<Seq> {
        self.seqs.iter().map(|s| s.1).collect()
    }

    pub fn lanes(&self) -> Vec<usize> {
        self.seqs.iter().map(|s| s.0).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(r: Result<impl std::fmt::Debug>) -> String {
        r.unwrap_err().to_string()
    }

    #[test]
    fn a_lanes_row_holds_its_own_pages_and_nothing_else() {
        let mut t = Tables::new(2, 4, 10);
        t.set(1, 0, &[0, 9]).unwrap();
        t.set(1, 2, &[4]).unwrap();
        assert_eq!(t.rows(&[0]), [0, 0, 0, 0]);
        assert_eq!(t.rows(&[1, 0]), [1, 10, 5, 0, 0, 0, 0, 0]);
        // Refused, and nothing has changed.
        assert!(text(t.set(1, 3, &[1, 2])).contains("a lane has 4 entries"));
        assert!(text(t.set(2, 0, &[1])).contains("lane 2"));
        assert!(text(t.set(1, 0, &[3, 10])).contains("page 10 of 10"));
        assert_eq!(t.rows(&[1]), [1, 10, 5, 0]);
        t.clear(1);
        assert_eq!(t.rows(&[1]), [0; 4]);
    }

    #[test]
    fn a_check_reads_the_pages_of_every_layer() {
        let t = Tables::new(1, 3, 10);
        assert_eq!(t.regions(&[0, 9], 128, 3).unwrap(), [vec![1, 10, 12, 21, 23, 32], vec![]]);
        // A page kept ready behind the last row does not count.
        assert_eq!(t.regions(&[0, 9, 4], 128, 3).unwrap(), [vec![1, 10, 12, 21, 23, 32], vec![]]);
        assert!(t.regions(&[], 0, 3).unwrap().iter().all(Vec::is_empty));
        assert!(t.regions(&[5], 0, 3).unwrap().iter().all(Vec::is_empty));
        assert!(t.regions(&[10], 64, 3).is_err() && t.regions(&[1, 2, 3, 4], 256, 3).is_err() && t.regions(&[1, 2], 129, 3).is_err());
    }

    /// Against the plain formula: byte by byte, a check reads every row below `rows` of both heads and every layer once, and nothing else.
    #[test]
    fn a_check_ends_at_the_last_row() {
        const PAGE_BYTES: usize = HEADS * PAGE * ROW_BYTES;
        let (t, layers, pages) = (Tables::new(1, 3, 5), 2, [4u32, 0, 2]);
        for rows in [0, 1, 63, 64, 65, 127, 128, 150, 191, 192] {
            let mut read = vec![0; layers * 6 * PAGE_BYTES / ROW_BYTES];
            let [whole, part] = t.regions(&pages, rows, layers).unwrap();
            whole.iter().for_each(|p| read[*p as usize * PAGE_BYTES / ROW_BYTES..][..PAGE_BYTES / ROW_BYTES].iter_mut().for_each(|r| *r += 1));
            part.iter().for_each(|r| read[*r as usize] += 1);
            let mut want = vec![0; read.len()];
            for (l, h, r) in (0..layers).flat_map(|l| (0..HEADS).flat_map(move |h| (0..rows).map(move |r| (l, h, r)))) {
                want[((l * 6 + pages[r / PAGE] as usize + 1) * HEADS + h) * PAGE + r % PAGE] += 1;
            }
            assert!(read == want, "{rows} rows");
            assert!(whole.len() + part.len() <= most_places(3, layers), "the list of a check has no room for {rows} rows");
        }
    }

    #[test]
    fn each_layer_has_a_place_of_its_own() {
        for (window, n) in [(false, GLOBAL), (true, WINDOWED)] {
            assert_eq!((0..dgx_shapes::LAYERS).filter(|l| is_window(*l) == window).map(place).collect::<Vec<_>>(), (0..n).collect::<Vec<_>>());
        }
        assert_eq!((GLOBAL, WINDOWED), (13, 39));
    }

    /// The window layers' table takes the pool's own numbers, and a launch looks at the pages from its first visible row on.
    #[test]
    fn the_window_table_takes_pages_as_the_device_counts_them() {
        let mut t = Tables::new(2, 6, 9);
        assert_eq!(t.put(1, &[(2, 9), (3, 1), (4, 5)]).unwrap(), (2, 3));
        assert_eq!(t.row(1), [0, 0, 9, 1, 5, 0]);
        assert_eq!(t.put(1, &[]).unwrap(), (0, 0));
        let seq = Seq { row: 0, rows: 64, pos: 256 };
        t.check_from(1, 130, seq, 400).unwrap();
        assert!(text(t.check_from(1, 127, seq, 400)).contains("no page for position 64"));
        assert!(text(t.check_from(1, 130, Seq { rows: 65, ..seq }, 400)).contains("no page for position 320"));
        // Pages of nobody go in too: that is how a page leaves the table.
        t.put(1, &[(2, 0)]).unwrap();
        assert_eq!(t.row(1), [0, 0, 0, 1, 5, 0]);
        // Refused, and nothing has changed.
        assert!(text(t.put(1, &[(3, 2), (5, 3)])).contains("expected block 4"));
        assert!(text(t.put(1, &[(3, 10)])).contains("up to 9"));
        assert!(text(t.put(1, &[(5, 2), (6, 3)])).contains("a lane has 6 entries"));
        assert!(text(t.put(2, &[(0, 2)])).contains("lane 2"));
        assert_eq!((t.row(1), t.row(0)), (&[0, 0, 0, 1, 5, 0][..], &[0; 6][..]));
    }

    #[test]
    fn rows_without_a_page_are_refused() {
        let mut t = Tables::new(1, 4, 10);
        t.set(0, 0, &[7, 8]).unwrap();
        let at = |pos, rows| Seq { row: 0, rows, pos };
        t.check(0, at(0, 128), 200).unwrap();
        t.check(0, at(127, 1), 200).unwrap();
        assert!(text(t.check(0, at(127, 2), 200)).contains("no page for position 128"));
        assert!(text(t.check(0, at(0, 0), 200)).contains("0 rows"));
        assert!(text(t.check(0, at(100, 28), 127)).contains("context of 127"));
        assert!(text(t.check(1, at(0, 1), 200)).contains("lane 1 of 1"));
        // A hole in front of the rows counts too: their attention reads it.
        t.set(0, 0, &[7, 8, 9]).unwrap();
        t.entries[1] = 0;
        assert!(text(t.check(0, at(130, 1), 200)).contains("no page for position 64"));
    }

    #[test]
    fn a_pass_takes_each_lane_once_and_keeps_the_rows_apart() {
        let mut t = Tables::new(3, 64, 200);
        t.set(0, 0, &(0..40).collect::<Vec<_>>()).unwrap();
        t.set(2, 0, &(40..80).collect::<Vec<_>>()).unwrap();
        let (a, b) = (vec![5u32; 70], vec![6u32; 2100]);
        let new = |seqs: &[(usize, usize, &[u32], &[i32])]| Pass::new(seqs, seqs.len() > 1, 4000, 2, &t);
        let p = new(&[(2, 64, &a, &[]), (0, 0, &b, &[1])]).unwrap();
        assert_eq!(p.list(), [Seq { row: 0, rows: 70, pos: 64 }, Seq { row: 70, rows: 2100, pos: 0 }]);
        assert_eq!((p.lanes(), p.tokens.len(), p.packed, p.next), (vec![2, 0], 2170, true, 0));
        assert!(p.tokens[..70].iter().all(|t| *t == 5) && p.tokens[70..].iter().all(|t| *t == 6));
        assert!(text(new(&[(0, 0, &a, &[]), (0, 128, &a, &[])])).contains("stands twice"));
        assert!(text(new(&[(1, 0, &a, &[])])).contains("no page"));
        assert!(text(new(&[])).contains("without sessions"));
        assert!(text(new(&[(0, 0, &[VOCAB as u32], &[])])).contains("token"));
        assert!(text(new(&[(0, 0, &b, &[0, 1])])).contains("2 snapshots for 1"));
        assert!(text(new(&[(0, 1, &b, &[0])])).contains("from position 1"));
        assert!(text(new(&[(0, 0, &b, &[2])])).contains("snapshot 2 of 2"));
        assert!(new(&[(0, 0, &b, &[-1])]).is_ok());
    }
}
