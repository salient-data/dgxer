//! Host waits that a failed PLE reader can end.
//!
//! A queued prefill pass or round graph waits on the device for rows the reader publishes. When the reader has failed,
//! those rows never come, so a plain `cuStreamSynchronize` on the worker thread never returns. The worker then never
//! reaches its failure check (serving worker.rs), so it never sends the in-flight requests their error events: only
//! the exit watch (ple_watch.rs, 10 s) ends the process, and every open stream is closed with no error. Test runs
//! showed it. [`wait_unless_failed`] polls the device instead and returns the failure.

/// Polls `ready` (a stream or event query: true once the work queued before it has completed) until it says true.
/// While it says false, checks `failed` (the reader's failure cell) and returns `Ok(Err(why))` as soon as it holds a
/// failure. A query error is `Err(e)`. The poll spins briefly first, then sleeps [`POLL_SLEEP`] between polls.
/// RELEASE_INVARIANT (dgx-serving ple_watch.rs): once the work is complete, the failure cell is checked again, AFTER
/// the completion was observed, and a failure wins: after a failure the exit watch releases the device waits, so work
/// can complete on rows that never landed, and its output must not be read. Work that completed before the failure
/// cell was set (SeqCst) ran on real rows, since the release only follows the failure.
pub fn wait_unless_failed<E>(
    mut ready: impl FnMut() -> Result<bool, E>,
    failed: impl Fn() -> Option<String>,
) -> Result<Result<(), String>, E> {
    let mut polls: u32 = 0;
    loop {
        if ready()? {
            return Ok(match failed() {
                Some(why) => Err(why),
                None => Ok(()),
            });
        }
        if let Some(why) = failed() {
            return Ok(Err(why));
        }
        if polls < SPIN_POLLS {
            polls += 1;
            std::thread::yield_now();
        } else {
            std::thread::sleep(POLL_SLEEP);
        }
    }
}

/// The sleep between polls once the first [`SPIN_POLLS`] (yields) have found the work still running.
pub const POLL_SLEEP: std::time::Duration = std::time::Duration::from_micros(50);

/// Polls that only yield the thread before [`wait_unless_failed`] starts to sleep between polls.
pub const SPIN_POLLS: u32 = 2000;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::time::{Duration, Instant};

    /// The B2/B3 case: the queued work never completes, and the reader fails 50 ms into the wait.
    #[test]
    fn a_reader_failure_ends_a_wait_that_never_completes() {
        let fail = Arc::new(AtomicBool::new(false));
        let f = fail.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let t0 = Instant::now();
        std::thread::spawn(move || {
            let r = wait_unless_failed(|| Ok::<bool, ()>(false), move || f.load(Ordering::SeqCst).then(|| "read of row 7 returned 0 (wanted 4096 bytes)".to_string()));
            let _ = tx.send(r);
        });
        std::thread::sleep(Duration::from_millis(50));
        fail.store(true, Ordering::SeqCst);
        let r = rx.recv_timeout(Duration::from_millis(1000)).expect("the wait did not end within 1 s of the reader failure");
        assert_eq!(r, Ok(Err("read of row 7 returned 0 (wanted 4096 bytes)".to_string())));
        assert!(t0.elapsed() < Duration::from_millis(150), "the wait ended {:?} after it began (the failure came at 50 ms)", t0.elapsed());
    }

    /// Work that completes with no failure returns Ok.
    #[test]
    fn completed_work_returns_ok() {
        let n = AtomicU32::new(0);
        let r = wait_unless_failed(|| Ok::<bool, ()>(n.fetch_add(1, Ordering::SeqCst) >= 3), || None);
        assert_eq!(r, Ok(Ok(())));
        assert_eq!(n.load(Ordering::SeqCst), 4);
    }

    /// After a failure the exit watch releases the device waits, so queued work completes on rows that
    /// never landed. Work found complete while the failure cell holds a reason must return the failure, never Ok: the
    /// caller would read that work's output and send it to a client.
    #[test]
    fn completed_work_after_a_failure_returns_the_failure() {
        assert_eq!(wait_unless_failed(|| Ok::<bool, ()>(true), || Some("failed".into())), Ok(Err("failed".to_string())));
    }

    /// A query error passes through.
    #[test]
    fn a_query_error_passes_through() {
        assert_eq!(wait_unless_failed(|| Err::<bool, &str>("launch failed"), || None), Err("launch failed"));
    }
}
