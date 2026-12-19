//! The stall supervisor: a thread that is independent of the reader thread, the worker and CUDA. It samples the
//! round table's words, which are plain host memory, and flags a round that stops making progress while work is
//! outstanding.
//!
//! Why it exists: a round graph that waits on the table's `ready` counter blocks the stream, and the worker thread
//! can block in a CUDA call behind it. If the reader then dies, deadlocks or is starved (a failed disk, a livelock),
//! nothing in the worker runs to notice. The supervisor reads only atomics, so it still can.
//!
//! "Progress" is any change of the sampled words: a row landing (`ready`), a round published (`version`), a round
//! consumed (`consumed`). Elapsed time per round is not the test, so a long prefill that keeps landing rows, or a
//! long GPU pass between two rounds, trips nothing until `limit` passes with no change at all.
//! The engine passes `round_watchdog_long_s` as the limit, the allowance a long prefill pass already has.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use crate::reader::ReaderFailure;
use crate::round::RoundTable;

/// The words the supervisor samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Snapshot {
    /// Newest round version handed to the reader.
    pub submitted: u32,
    /// Version of the round being served (the last one published).
    pub version: u32,
    pub n_rows: u32,
    pub ready: u32,
    pub complete: u32,
    /// Version of the last round the GPU released.
    pub consumed: u32,
}

impl Snapshot {
    pub fn read(table: &RoundTable, submitted: &AtomicU32) -> Self {
        // `submitted` first: a round submitted between the loads then reads as outstanding, never as consumed twice.
        let submitted = submitted.load(Ordering::Acquire);
        Self { submitted, version: table.version(), n_rows: table.n_rows(), ready: table.ready(), complete: table.is_complete(), consumed: table.consumed() }
    }

    /// Rounds were submitted that the GPU has not released.
    pub fn outstanding(&self) -> bool {
        self.submitted > self.consumed
    }

    /// What is not moving, for the failure message.
    fn describe(&self) -> String {
        if self.consumed == self.version {
            format!("the reader did not publish round {} (submitted up to {}, {} consumed)", self.consumed + 1, self.submitted, self.consumed)
        } else if self.complete == 0 {
            format!("the reader stopped publishing round {}: {} of {} rows ready", self.version, self.ready, self.n_rows)
        } else {
            format!("the GPU did not consume round {} ({} rows published, {} consumed, submitted up to {})", self.version, self.n_rows, self.consumed, self.submitted)
        }
    }
}

/// Decides, from successive snapshots, whether a round has stalled. Pure: the caller supplies the clock.
pub struct StallMonitor {
    limit: Duration,
    last: Option<(Snapshot, Instant)>,
}

impl StallMonitor {
    pub fn new(limit: Duration) -> Self {
        Self { limit, last: None }
    }

    /// Some(reason) once `snap` has been the same for `limit` while work is outstanding.
    pub fn observe(&mut self, now: Instant, snap: Snapshot) -> Option<String> {
        match &self.last {
            Some((prev, since)) if *prev == snap => {
                if snap.outstanding() && now.saturating_duration_since(*since) >= self.limit {
                    return Some(format!("no PLE round progress for {:.1} s: {}", self.limit.as_secs_f64(), snap.describe()));
                }
                None
            }
            _ => {
                self.last = Some((snap, now));
                None
            }
        }
    }
}

/// The supervisor thread's body: samples until `stop`, a failure is recorded, or a stall is found (then records it).
pub(crate) fn watch(table: &RoundTable, submitted: &AtomicU32, failure: &ReaderFailure, limit: Duration, stop: &AtomicBool) {
    let mut mon = StallMonitor::new(limit);
    let poll = (limit / 20).clamp(Duration::from_millis(2), Duration::from_millis(250));
    while !stop.load(Ordering::Acquire) && failure.get().is_none() {
        if let Some(why) = mon.observe(Instant::now(), Snapshot::read(table, submitted)) {
            failure.set(why);
            return;
        }
        // `PleReader::shutdown` unparks this thread after setting `stop`.
        std::thread::park_timeout(poll);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: Duration = Duration::from_secs(20);

    fn snap(submitted: u32, version: u32, n_rows: u32, ready: u32, complete: u32, consumed: u32) -> Snapshot {
        Snapshot { submitted, version, n_rows, ready, complete, consumed }
    }

    /// Feeds `snaps` one per second from a fixed start and returns the first reason, with the second it came at.
    fn run(m: &mut StallMonitor, snaps: impl IntoIterator<Item = Snapshot>) -> Option<(u64, String)> {
        let t0 = Instant::now();
        for (i, s) in snaps.into_iter().enumerate() {
            if let Some(why) = m.observe(t0 + Duration::from_secs(i as u64), s) {
                return Some((i as u64, why));
            }
        }
        None
    }

    #[test]
    fn nothing_outstanding_never_trips() {
        let mut m = StallMonitor::new(LIMIT);
        assert!(run(&mut m, (0..100).map(|_| snap(5, 5, 8, 0, 0, 5))).is_none());
    }

    #[test]
    fn a_long_round_that_keeps_landing_rows_does_not_trip() {
        let mut m = StallMonitor::new(LIMIT);
        // 200 s, one more row every 10 s: far past the limit in total, never 20 s without a change.
        let snaps = (0..200u32).map(|s| snap(1, 1, 100, s / 10, 0, 0));
        assert!(run(&mut m, snaps).is_none());
    }

    #[test]
    fn a_round_whose_rows_stop_landing_trips_as_a_reader_stall() {
        let mut m = StallMonitor::new(LIMIT);
        let snaps = (0..60u32).map(|s| snap(1, 1, 100, s.min(10), 0, 0));
        let (at, why) = run(&mut m, snaps).expect("a stall");
        assert_eq!(at, 10 + 20, "20 s after the last row landed");
        assert!(why.contains("stopped publishing round 1: 10 of 100 rows ready"), "{why}");
    }

    #[test]
    fn a_published_round_the_gpu_never_consumes_trips_as_a_gpu_stall() {
        let mut m = StallMonitor::new(LIMIT);
        let (at, why) = run(&mut m, (0..60).map(|_| snap(2, 2, 16, 16, 1, 1))).expect("a stall");
        assert_eq!(at, 20);
        assert!(why.contains("the GPU did not consume round 2"), "{why}");
    }

    #[test]
    fn a_submitted_round_the_reader_never_publishes_trips() {
        let mut m = StallMonitor::new(LIMIT);
        let (_, why) = run(&mut m, (0..60).map(|_| snap(3, 2, 16, 0, 0, 2))).expect("a stall");
        assert!(why.contains("the reader did not publish round 3"), "{why}");
    }

    #[test]
    fn a_gpu_that_consumes_slowly_but_steadily_does_not_trip() {
        let mut m = StallMonitor::new(LIMIT);
        // A round consumed every 15 s, a new one submitted behind it, for 10 minutes.
        let snaps = (0..600u32).map(|s| {
            let k = s / 15;
            snap(k + 2, k + 1, 16, 16, 1, k)
        });
        assert!(run(&mut m, snaps).is_none());
    }
}
