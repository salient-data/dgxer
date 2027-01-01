//! What the prefix cache's insert check reads ([`Engine::cached_state_check_start`](crate::Engine::cached_state_check_start)):
//! the region lists of `nonfinite_scan`, for the rows that the cache is about to take and no others.

use crate::PAGE;
use dgx_shapes::NKV;

/// Compressed keys a KV page holds: one per complete group of 4 rows.
pub(crate) const PAGE_GROUPS: usize = 16;

/// The regions of a paged attention state: `layers` layers of `pool` pages each, one after the other.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Paged {
    /// Full pages, in units of a page: the KV and the compressed keys share these.
    pub whole: Vec<u32>,
    /// The written rows of a partial last page, in units of one KV head's row (keys and values).
    pub rows: Vec<u32>,
    /// The compressed keys of its complete groups, in units of one key.
    pub groups: Vec<u32>,
}

impl Paged {
    /// The regions of the first `rows` rows of a sequence whose pages are `pages`. What lies behind them, in the last
    /// page or in the pages of the round margin, can hold values of an earlier request: nothing reads those.
    pub fn new(layers: usize, pool: usize, pages: &[u32], rows: usize) -> Self {
        let (full, rest) = (rows / PAGE, rows % PAGE);
        assert!(pages.len() >= rows.div_ceil(PAGE), "{rows} rows in {} pages", pages.len());
        assert!(pages.iter().all(|&p| (p as usize) < pool));
        let at = |unit: usize| u32::try_from(unit).expect("a region index fits u32");
        let mut s = Self::default();
        for l in 0..layers {
            s.whole.extend(pages[..full].iter().map(|&p| at(l * pool + p as usize)));
            if rest > 0 {
                let page = l * pool + pages[full] as usize;
                s.rows.extend((0..NKV).flat_map(|h| (0..rest).map(move |r| (page * NKV + h) * PAGE + r)).map(at));
                s.groups.extend((0..rest / 4).map(|g| at(page * PAGE_GROUPS + g)));
            }
        }
        s
    }

    /// The most entries that [`new`](Self::new) lists for `pages` pages, both uses of the full pages counted.
    pub const fn most(layers: usize, pages: usize) -> usize {
        pages.saturating_mul(2).saturating_add(NKV * PAGE + PAGE_GROUPS).saturating_mul(layers)
    }
}

/// The most entries that the lists of one check have, end to end: the pages of the target's `nq` attention layers and of the
/// draft layer, and `snaps` snapshots of `ng` GDN layers.
pub(crate) const fn list_len(nq: usize, ng: usize, pages: usize, snaps: usize) -> usize {
    Paged::most(nq + 1, pages).saturating_add(snaps.saturating_mul(2 * ng + nq + 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_rows_that_the_cache_takes_are_read() {
        // Two layers of 10 pages; 64 + 9 rows in pages 7 and 3; page 5 is the margin of a round.
        let s = Paged::new(2, 10, &[7, 3, 5], 73);
        assert_eq!(s.whole, [7, 17]);
        let page = |p: usize| (0..NKV).flat_map(move |h| (0..9).map(move |r| (p * NKV * PAGE + h * PAGE + r) as u32));
        assert_eq!(s.rows, page(3).chain(page(13)).collect::<Vec<_>>());
        assert_eq!(s.groups, [3 * 16, 3 * 16 + 1, 13 * 16, 13 * 16 + 1], "row 8 is in a group that is not complete");
    }

    #[test]
    fn full_pages_need_no_rows() {
        assert_eq!(Paged::new(1, 10, &[7, 3, 5], 128), Paged { whole: vec![7, 3], ..Paged::default() });
        assert_eq!(Paged::new(3, 10, &[7], 0), Paged::default());
    }

    #[test]
    fn the_lists_fit_what_most_allows() {
        for rows in [1, 63, 64, 65, 127, 639, 640] {
            let s = Paged::new(5, 10, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], rows);
            assert!(2 * s.whole.len() + s.rows.len() + s.groups.len() <= Paged::most(5, 10), "{rows}");
        }
    }

    #[test]
    #[should_panic(expected = "65 rows in 1 pages")]
    fn rows_without_a_page_are_a_fault() {
        Paged::new(1, 10, &[7], 65);
    }
}
