//! A short wait before a prompt pass opens, for lanes that are about to go free.
//!
//! A client has the last event of an answer before its lane is free: the lane's STOP has to be applied by a round, and then
//! the state for the prefix cache is folded, copied and checked. Clients that start together send their next requests in this
//! time. Admission ends at the first request without a lane, so a pass that opens now leaves the rest behind, and they wait for
//! its whole length. [`LaneWait`] holds the pass back for a moment instead. Nothing about the STOP, the check or the cache
//! changes: a lane goes free when it would have without the wait.
//!
//! The clock is passed in, so the rule is tested on the CPU.

use std::time::{Duration, Instant};

/// The longest that a pass is held back. It covers the longest wait expected at the end of a group of answers, and half of
/// that on top: 10.5 ms and 5.3 ms.
///
/// The 10.5 ms are an estimate from a log of Qwen3.8 at eight sessions, without this wait: 26 passes that left a request
/// behind for want of a lane. The time from that request to its free lane is no measure, because the pass opened at the same
/// moment and no lane is freed before it has ended. So the lanes' own work was added up: each ended answer's fold, copy and
/// check take about 2.1 ms, one answer after the other, behind the round in flight. In the middle 2.4 ms were left to wait.
pub(crate) const LANES_SOON: Duration = Duration::from_millis(16);

/// The lanes as admission finds them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct LaneCount {
    pub free: usize,
    /// Its STOP is posted and not applied yet.
    pub stopping: usize,
    /// Its request has ended, and the check before the prefix cache has not answered.
    pub checking: usize,
    /// A lane writes an answer.
    pub writing: bool,
}

/// Since when a pass is held back, and whether a STOP was open then. None while no pass is held back.
#[derive(Debug, Default)]
pub(crate) struct LaneWait {
    since: Option<(Instant, bool)>,
}

impl LaneWait {
    /// Whether the next pass waits. `wanted`: how many of the waiting requests it would take with enough lanes ([`wanted`]).
    /// `window`: how long the first request of a burst waits for the others.
    ///
    /// Only while nobody writes an answer, so that the wait delays no stream. It ends when enough lanes are free, when no lane
    /// is about to go free any more, and at [`LANES_SOON`]. A pass that has its lanes starts no wait, so a request that admission
    /// then leaves in the queue for another reason uses up nothing of the time of those that come later.
    ///
    /// Beside an open STOP the first request of a burst waits for the window although it has its lane: as long as it waits
    /// for the others when nobody is served, and no longer.
    pub fn holds(&mut self, lanes: LaneCount, wanted: usize, window: Duration, now: Instant) -> bool {
        let soon = lanes.stopping + lanes.checking > 0;
        if lanes.writing || wanted == 0 || (!soon && self.since.is_none()) {
            self.over();
            return false;
        }
        if self.since.is_none() && wanted <= lanes.free && (lanes.stopping == 0 || window.is_zero()) {
            return false;
        }
        let (since, stop) = *self.since.get_or_insert((now, lanes.stopping > 0));
        let waited = now.saturating_duration_since(since);
        // The loop gathers a burst beside open checks (`take_queued`), but not beside an open STOP, whose lane still counts as
        // served there. So the burst's window is kept here, to its end, also when the STOP is applied before.
        let gathers = stop && waited < window;
        if !gathers && (!soon || wanted <= lanes.free) {
            // Beside an open STOP the time stays used up, or the burst's window would begin again.
            if lanes.stopping == 0 {
                self.over();
            }
            return false;
        }
        // Past the limit the time stays used up until a pass opens: with no lane free at all none does, and the wait would start over.
        waited < LANES_SOON
    }

    /// A pass opens, nobody waits, or the worker starts afresh: the next wait has the full time again.
    pub fn over(&mut self) {
        self.since = None;
    }
}

/// How many requests from the front of the queue one pass takes if there are lanes for all. `prompts`: their lengths in tokens;
/// the last token of each is not part of the pass. `packing`: several prompts share a pass.
pub(crate) fn wanted(prompts: impl Iterator<Item = usize>, budget: usize, packing: bool) -> usize {
    let (mut n, mut rows) = (0, 0);
    for p in prompts {
        rows += p.saturating_sub(1);
        if n > 0 && rows > budget {
            break;
        }
        n += 1;
        if !packing {
            break;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW: Duration = Duration::from_millis(2);

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// Every combination of the rule's points, each at four times after the first look.
    #[test]
    fn a_pass_waits_only_when_every_point_holds() {
        let t0 = Instant::now();
        let mut held = 0;
        for writing in [false, true] {
            for (stopping, checking) in [(0, 0), (1, 0), (0, 1), (2, 3)] {
                for (free, wanted) in [(0, 0), (0, 1), (1, 1), (1, 2), (6, 8), (8, 8)] {
                    for after in [ms(0), ms(1), WINDOW, LANES_SOON - ms(1), LANES_SOON, ms(500)] {
                        let (lanes, mut w) = (LaneCount { free, stopping, checking, writing }, LaneWait::default());
                        w.holds(lanes, wanted, WINDOW, t0);
                        let soon = stopping + checking > 0;
                        let right = !writing && soon && wanted > 0 && after < LANES_SOON && (wanted > free || stopping > 0 && after < WINDOW);
                        assert_eq!(w.holds(lanes, wanted, WINDOW, t0 + after), right, "{lanes:?}, {wanted} wanted, after {after:?}");
                        held += right as usize;
                    }
                }
            }
        }
        assert!(held > 0, "the loop has to meet cases that wait");
    }

    #[test]
    fn the_limit_counts_from_the_first_look_and_starts_again_only_after_a_pass() {
        let (t0, mut w) = (Instant::now(), LaneWait::default());
        let (short, enough) = (LaneCount { free: 6, checking: 2, ..Default::default() }, LaneCount { free: 8, ..Default::default() });
        // Requests that keep coming and lanes that change do not move the end.
        for (i, n) in [7, 8, 9, 10, 11].into_iter().enumerate() {
            assert!(w.holds(LaneCount { checking: 2 - i % 2, ..short }, n, WINDOW, t0 + ms(2 * i as u64)));
        }
        assert!(!w.holds(short, 12, WINDOW, t0 + LANES_SOON));
        assert!(!w.holds(short, 12, WINDOW, t0 + LANES_SOON + ms(1)), "past the limit it does not begin again by itself");
        w.over();
        assert!(w.holds(short, 12, WINDOW, t0 + ms(40)), "the next pass has the full time again");
        // No lane is about to go free: the wait is over, and the next one counts from its own first look.
        assert!(!w.holds(enough, 8, WINDOW, t0 + ms(41)));
        assert!(w.holds(short, 8, WINDOW, t0 + ms(60)) && w.holds(short, 8, WINDOW, t0 + ms(59) + LANES_SOON) && !w.holds(short, 8, WINDOW, t0 + ms(60) + LANES_SOON));
    }

    /// A request has its lane, and admission leaves it in the queue for another reason, its last turn's check say. The others
    /// that come later find the full time, also when this took longer than the limit.
    #[test]
    fn a_request_that_waits_for_something_else_uses_up_no_time() {
        let (t0, lanes) = (Instant::now(), LaneCount { free: 6, checking: 2, ..Default::default() });
        let mut w = LaneWait::default();
        assert!(!w.holds(lanes, 1, WINDOW, t0) && !w.holds(lanes, 1, WINDOW, t0 + ms(30)));
        assert!(w.holds(lanes, 9, WINDOW, t0 + ms(30)) && w.holds(lanes, 9, WINDOW, t0 + ms(29) + LANES_SOON) && !w.holds(lanes, 9, WINDOW, t0 + ms(30) + LANES_SOON));
        // The same when it came beside an open STOP and waited for the burst's window first.
        let mut w = LaneWait::default();
        let stop = LaneCount { free: 6, stopping: 1, checking: 1, ..Default::default() };
        assert!(w.holds(stop, 1, WINDOW, t0) && !w.holds(stop, 1, WINDOW, t0 + WINDOW));
        assert!(!w.holds(stop, 1, WINDOW, t0 + WINDOW + ms(1)), "the window comes once");
        assert!(!w.holds(lanes, 1, WINDOW, t0 + ms(20)));
        assert!(w.holds(lanes, 9, WINDOW, t0 + ms(20)) && w.holds(lanes, 9, WINDOW, t0 + ms(19) + LANES_SOON) && !w.holds(lanes, 9, WINDOW, t0 + ms(20) + LANES_SOON));
    }

    /// The window and the wait for lanes count from one moment, so together they end at the limit.
    #[test]
    fn the_window_and_the_wait_for_lanes_share_one_limit() {
        let (t0, mut w, lanes) = (Instant::now(), LaneWait::default(), LaneCount { free: 6, stopping: 1, checking: 1, ..Default::default() });
        assert!(w.holds(lanes, 1, WINDOW, t0) && w.holds(lanes, 8, WINDOW, t0 + ms(1)) && w.holds(lanes, 8, WINDOW, t0 + LANES_SOON - ms(1)));
        assert!(!w.holds(lanes, 8, WINDOW, t0 + LANES_SOON));
    }

    /// The STOP is applied while the burst still comes in: its window goes on to its end, and no further.
    #[test]
    fn the_bursts_window_goes_on_when_the_stop_is_applied() {
        let (t0, mut w) = (Instant::now(), LaneWait::default());
        let (stop, check, none) = (LaneCount { free: 7, stopping: 1, ..Default::default() }, LaneCount { free: 7, checking: 1, ..Default::default() }, LaneCount { free: 8, ..Default::default() });
        assert!(w.holds(stop, 1, WINDOW, t0) && w.holds(check, 1, WINDOW, t0 + ms(1)) && !w.holds(check, 1, WINDOW, t0 + WINDOW));
        w.over();
        assert!(w.holds(stop, 1, WINDOW, t0) && w.holds(none, 1, WINDOW, t0 + ms(1)) && !w.holds(none, 1, WINDOW, t0 + WINDOW));
        // Beside checks alone the loop has gathered the burst already.
        assert!(!w.holds(check, 1, WINDOW, t0 + ms(5)));
    }

    /// A long window of the burst does not make the wait longer than its limit.
    #[test]
    fn the_bursts_window_ends_at_the_limit_too() {
        let (t0, mut w, lanes) = (Instant::now(), LaneWait::default(), LaneCount { free: 7, stopping: 1, ..Default::default() });
        assert!(w.holds(lanes, 1, ms(5000), t0) && w.holds(lanes, 1, ms(5000), t0 + LANES_SOON - ms(1)));
        assert!(!w.holds(lanes, 1, ms(5000), t0 + LANES_SOON));
    }

    #[test]
    fn a_pass_wants_the_prompts_that_fit_into_it() {
        let n = |p: &[usize], budget, packing| wanted(p.iter().copied(), budget, packing);
        assert_eq!((n(&[], 2048, true), n(&[], 2048, false)), (0, 0));
        assert_eq!(n(&[300; 8], 16384, true), 8);
        assert_eq!(n(&[500; 8], 2048, true), 4, "499 rows each: the fifth does not fit");
        assert_eq!((n(&[1025, 1025], 2048, true), n(&[1025, 1026], 2048, true)), (2, 1), "the last row of the pass");
        assert_eq!(n(&[9000, 10], 2048, true), 1, "a prompt longer than a pass runs alone");
        assert_eq!(n(&[10, 9000, 10], 2048, true), 1, "nobody passes one that does not fit");
        assert_eq!(n(&[10, 10], 2048, false), 1, "one prompt a pass");
        assert_eq!(n(&[1, 1, 1], 2048, true), 3, "a prompt of one token has no row");
    }
}
