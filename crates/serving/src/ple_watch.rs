//! What the server does when the PLE reader fails or stalls (a failed read, a reader panic, a round that stops
//! making progress: `dgx_ple::ReaderFailure`).
//!
//! A reset cannot revive the reader, and round graphs already queued on the stream wait for rows it will never
//! publish, so the only honest recovery is a process restart by a supervisor (systemd, `docker --restart`), as for
//! [`EXIT_WORKER_RESET_FAILED`](crate::EXIT_WORKER_RESET_FAILED). Two actors, whichever acts first:
//!
//! - the worker thread, which sees the failure at the top of its loop (or in a refused submission), fails every
//!   request with an error event, gives the server [`FLUSH`] to send them, and exits ([`Worker::reader_failed`]);
//! - the exit watch below, a thread that is independent of the worker. The worker may be blocked in a CUDA call
//!   behind a stalled graph (a launch into a full queue, a synchronise), and nothing in-process can unblock it:
//!   [`EXIT_GRACE`] after the failure is recorded, the watch exits the process itself.
//!
//! `/health` goes unhealthy the moment the failure is recorded (`CudaEngine::healthy`), before either exits.
//!
//! The watch also RELEASES the device waits. A long prefill queues the rest of its pass behind the
//! pass's PLE wait (`wait_value32(ready >= n)`) until the launch queue is full, and the worker then blocks inside
//! `cuLaunchKernelEx`, where it cannot see the failure. A host-side bound on queued work would deadlock in normal
//! operation (queued rounds wait for rows the worker itself submits when it polls), so instead, after a failure, the
//! watch keeps the round table's waits passed (`RoundTable::release_waits`) until the exit: the queue drains on stale
//! rows and the worker's launch returns.
//!
//! RELEASE_INVARIANT:
//! 1. Readiness is forced only after the failure cell is set (SeqCst), and only by this watch, and never on a normal
//!    stop (tests: `the_release_runs_only_between_the_failure_and_the_exit`,
//!    `a_healthy_engine_is_never_exited_and_the_watch_ends_with_it`).
//! 2. Every host path that consumes device results checks the failure cell AFTER it observes completion: the engine's
//!    waits (`dgx_ple::wait::wait_unless_failed`; test `completed_work_after_a_failure_returns_the_failure`) and the
//!    worker's consumers (`deliver`, `insert_lane`, `poll_inserts`, and the loop; `release_guard_tests`).
//! 3. So no result computed on forced rows reaches a client, the prefix cache or a snapshot: on a failure the worker
//!    exits the process (`Worker::reader_failed`), which holds those only in memory. The engine writes nothing to disk
//!    (its only file writer is the off-by-default prefill score dump, DGX_PF_SCORE_DUMP; the PLE table opens its
//!    files read-only); the server writes logs only.

use std::sync::Arc;
use std::time::{Duration, Instant};

use dgx_ple::ReaderFailure;

/// The process exit code after a PLE reader failure, defined beside the reset failure's code.
pub use crate::robust::EXIT_PLE_FAILED;
/// How long the worker waits after failing the requests, for the HTTP layer to send their errors, before it exits.
pub(crate) const FLUSH: Duration = Duration::from_secs(1);
/// How long after a failure the exit watch exits the process if the worker has not.
pub const EXIT_GRACE: Duration = Duration::from_secs(10);
/// How often the exit watch looks at the failure cell.
const POLL: Duration = Duration::from_millis(50);
/// After a failure: how often the watch re-releases the device waits (`ple_round_done` resets them per round).
const RELEASE_EVERY: Duration = Duration::from_micros(100);

/// Whether the exit watch must exit now: a failure was recorded at `flagged_at` and `grace` has passed.
pub(crate) fn exit_due(flagged_at: Option<Instant>, now: Instant, grace: Duration) -> bool {
    flagged_at.is_some_and(|t| now.saturating_duration_since(t) >= grace)
}

/// Starts the exit watch: when `failure` is set it logs the reason, calls `release` (the round table's
/// `release_waits` in the server) every [`RELEASE_EVERY`] from then on (RELEASE_INVARIANT), and `grace` later calls
/// `exit(EXIT_PLE_FAILED)` (`std::process::exit` in the server; a recorder in the tests). It ends by itself once
/// nothing else holds `failure` (the engine was dropped), never having released anything.
pub(crate) fn spawn_exit_watch(
    failure: Arc<ReaderFailure>,
    grace: Duration,
    release: impl Fn() + Send + 'static,
    exit: impl Fn(i32) + Send + 'static,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new().name("ple-exit".into()).spawn(move || {
        let mut flagged: Option<Instant> = None;
        loop {
            if flagged.is_none() {
                if let Some(why) = failure.get() {
                    eprintln!("dgx-engine: PLE reader failed: {why}; exiting in {} s unless the worker exits first", grace.as_secs_f64());
                    flagged = Some(Instant::now());
                } else if Arc::strong_count(&failure) == 1 {
                    return;
                }
            }
            if exit_due(flagged, Instant::now(), grace) {
                eprintln!("dgx-engine: the worker did not exit {} s after the PLE reader failed; exiting with code {EXIT_PLE_FAILED}", grace.as_secs_f64());
                exit(EXIT_PLE_FAILED);
                return;
            }
            if flagged.is_some() {
                // RELEASE_INVARIANT 1: only here, after the failure cell was read set.
                release();
                std::thread::sleep(RELEASE_EVERY);
            } else {
                std::thread::sleep(POLL);
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicI32, Ordering};

    use super::*;

    #[test]
    fn exit_is_due_only_after_the_grace_from_the_failure() {
        let t0 = Instant::now();
        let g = Duration::from_secs(10);
        assert!(!exit_due(None, t0 + Duration::from_secs(1000), g), "no failure: never");
        assert!(!exit_due(Some(t0), t0 + Duration::from_secs(9), g));
        assert!(exit_due(Some(t0), t0 + Duration::from_secs(10), g));
        assert!(exit_due(Some(t0), t0 + Duration::from_secs(11), g));
    }

    /// A watch whose exit is a recorder and whose release counts its calls.
    fn watch(grace: Duration) -> (Arc<ReaderFailure>, Arc<AtomicI32>, Arc<std::sync::atomic::AtomicU64>, std::thread::JoinHandle<()>) {
        let failure = Arc::new(ReaderFailure::default());
        let code = Arc::new(AtomicI32::new(0));
        let releases = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let (c, r) = (code.clone(), releases.clone());
        let h = spawn_exit_watch(failure.clone(), grace, move || { r.fetch_add(1, Ordering::SeqCst); }, move |k| c.store(k, Ordering::SeqCst)).unwrap();
        (failure, code, releases, h)
    }

    /// Invariant (RELEASE_INVARIANT): the release never runs without a failure, and stops at the exit.
    #[test]
    fn the_release_runs_only_between_the_failure_and_the_exit() {
        let (failure, code, releases, h) = watch(Duration::from_millis(300));
        std::thread::sleep(Duration::from_millis(150));
        assert_eq!(releases.load(Ordering::SeqCst), 0, "no failure: the release must never run");
        failure.set("test failure");
        let t0 = Instant::now();
        while code.load(Ordering::SeqCst) == 0 {
            assert!(t0.elapsed() < Duration::from_secs(3), "the watch never exited");
            std::thread::sleep(Duration::from_millis(5));
        }
        h.join().unwrap();
        let n = releases.load(Ordering::SeqCst);
        assert!(n > 10, "the release ran {n} times between the failure and the exit (want it repeated)");
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(releases.load(Ordering::SeqCst), n, "the release ran after the exit");
    }

    #[test]
    fn a_failure_is_followed_by_the_dedicated_exit_after_the_grace() {
        let (failure, code, _releases, h) = watch(Duration::from_millis(200));
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(code.load(Ordering::SeqCst), 0, "no failure yet");
        failure.set("test failure");
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(code.load(Ordering::SeqCst), 0, "inside the grace the worker may still exit by itself");
        let t0 = Instant::now();
        while code.load(Ordering::SeqCst) == 0 {
            assert!(t0.elapsed() < Duration::from_secs(3), "the watch never exited");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(code.load(Ordering::SeqCst), EXIT_PLE_FAILED);
        h.join().unwrap();
    }

    /// A long prefill queues work behind the pass's PLE wait (`wait_value32(ready >= n)`) until the launch
    /// queue is full, and the worker blocks inside `cuLaunchKernelEx`, never reaching its failure check. After a failure
    /// the watch must keep the table's waits released (ready high, complete 1) until the exit, also after the device's
    /// `ple_round_done` resets them, so the queue drains and the worker's launch returns.
    #[test]
    fn a_failure_keeps_the_device_waits_released_until_the_exit() {
        use std::sync::atomic::AtomicU32;
        let failure = Arc::new(ReaderFailure::default());
        let (ready, complete) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
        let (r, c) = (ready.clone(), complete.clone());
        let code = Arc::new(AtomicI32::new(0));
        let k = code.clone();
        let release = move || {
            r.store(1 << 30, Ordering::SeqCst);
            c.store(1, Ordering::SeqCst);
        };
        let h = spawn_exit_watch(failure.clone(), Duration::from_millis(600), release, move |x| k.store(x, Ordering::SeqCst)).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!((ready.load(Ordering::SeqCst), complete.load(Ordering::SeqCst)), (0, 0), "no failure: nothing released");
        failure.set("read of row 7 returned 0 (wanted 4096 bytes)");
        let wait_for = |what: &str| {
            let t0 = Instant::now();
            while ready.load(Ordering::SeqCst) < (1 << 30) || complete.load(Ordering::SeqCst) != 1 {
                assert!(t0.elapsed() < Duration::from_millis(150), "the waits were not released within 150 ms {what}");
                std::thread::sleep(Duration::from_micros(200));
            }
        };
        wait_for("of the failure");
        // the device's ple_round_done resets them
        ready.store(0, Ordering::SeqCst);
        complete.store(0, Ordering::SeqCst);
        wait_for("of a reset");
        let t0 = Instant::now();
        while code.load(Ordering::SeqCst) == 0 {
            assert!(t0.elapsed() < Duration::from_secs(3), "the watch never exited");
            std::thread::sleep(Duration::from_millis(10));
        }
        h.join().unwrap();
    }

    #[test]
    fn a_healthy_engine_is_never_exited_and_the_watch_ends_with_it() {
        let (failure, code, releases, h) = watch(Duration::from_millis(50));
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(code.load(Ordering::SeqCst), 0);
        drop(failure); // the engine is gone (a normal stop)
        h.join().unwrap();
        assert_eq!(code.load(Ordering::SeqCst), 0);
        assert_eq!(releases.load(Ordering::SeqCst), 0, "a normal stop must never release the device waits");
    }
}
