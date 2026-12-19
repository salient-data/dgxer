//! What the worker reports about errors it contained: counters for /metrics, and the
//! degraded state of /health after a worker reset.
//!
//! Pure bookkeeping with no GPU, so the tests build it directly. The worker thread writes; the
//! server's threads read through [`CudaEngine`](crate::CudaEngine)'s [`Engine`] methods.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use dgx_server::engine::RobustCounters;
use dgx_spec::round::{LERR_CATCHUP, LERR_NONFINITE};

/// The process exit code when the worker reset itself fails (a CUDA API error while it recovers
/// from a device error). A supervisor (systemd, `docker --restart`) starts the server again; the
/// code, 70 (EX_SOFTWARE), tells the log reader that it was this path and not a crash.
pub const EXIT_WORKER_RESET_FAILED: i32 = 70;

/// The process exit code after a PLE reader failure (a failed read, a reader panic, or a round that stopped making
/// progress; see `ple_watch`). A reset cannot revive the reader, so a supervisor restarts the server. 71 (EX_OSERR)
/// sits next to the reset failure's 70, so the log reader can tell the paths apart.
pub const EXIT_PLE_FAILED: i32 = 71;

/// Rounds that must finish clean after a reset before /health stops reporting `degraded`
/// (the `health_clean_rounds` setting's default).
pub const DEFAULT_CLEAN_ROUNDS: u32 = 100;

/// Why a prompt-end snapshot was not cached (`dgx_prompt_snap_skipped_total{reason=...}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptSkip {
    /// The insert check found a non-finite value.
    Rejected,
    /// The lane's check slot was still busy: unreachable by design (a lane is re-admitted only after its check
    /// answered); counted so that it cannot happen silently.
    CheckBusy,
}

struct Degraded {
    /// Seconds since the Unix epoch at the reset.
    at: u64,
    reason: String,
    /// Clean rounds still to see before the state clears.
    left: u32,
}

pub struct Robust {
    resets: AtomicU64,
    nonfinite: AtomicU64,
    catchup: AtomicU64,
    cache_rejects: AtomicU64,
    prompt_rejected: AtomicU64,
    prompt_check_busy: AtomicU64,
    /// `health_clean_rounds`.
    clean_rounds: AtomicU32,
    degraded: Mutex<Option<Degraded>>,
}

impl Default for Robust {
    fn default() -> Self {
        Self { resets: AtomicU64::new(0), nonfinite: AtomicU64::new(0), catchup: AtomicU64::new(0), cache_rejects: AtomicU64::new(0), prompt_rejected: AtomicU64::new(0), prompt_check_busy: AtomicU64::new(0), clean_rounds: AtomicU32::new(DEFAULT_CLEAN_ROUNDS), degraded: Mutex::new(None) }
    }
}

impl Robust {
    /// Sets the clean-rounds threshold (`health_clean_rounds`).
    pub fn set_clean_rounds(&self, n: u32) {
        self.clean_rounds.store(n, Ordering::Relaxed);
    }

    /// A lane's request was failed for `bits` (`LERR_*`): one count per kind set.
    pub fn lane_error(&self, bits: u32) {
        if bits & LERR_NONFINITE != 0 {
            self.nonfinite.fetch_add(1, Ordering::Relaxed);
        }
        if bits & LERR_CATCHUP != 0 {
            self.catchup.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The worker reset at `now` (seconds since the Unix epoch) for `reason`: /health is
    /// degraded until [`clean_rounds`](Self::set_clean_rounds) rounds finish clean.
    pub fn reset(&self, now: u64, reason: &str) {
        self.resets.fetch_add(1, Ordering::Relaxed);
        let left = self.clean_rounds.load(Ordering::Relaxed);
        *self.degraded.lock().unwrap() = Some(Degraded { at: now, reason: reason.to_string(), left });
    }

    /// `n` rounds finished in a poll with no error at all.
    pub fn clean_rounds(&self, n: u32) {
        if n == 0 {
            return;
        }
        let mut d = self.degraded.lock().unwrap();
        if let Some(s) = d.as_mut() {
            s.left = s.left.saturating_sub(n);
            if s.left == 0 {
                *d = None;
            }
        }
    }

    /// A poll that finished rounds but carried an error: the clean count starts over.
    pub fn unclean_round(&self) {
        let n = self.clean_rounds.load(Ordering::Relaxed);
        if let Some(s) = self.degraded.lock().unwrap().as_mut() {
            s.left = n;
        }
    }

    /// `degraded: worker reset at <time>, <reason>` while the state holds.
    pub fn degraded_text(&self) -> Option<String> {
        self.degraded.lock().unwrap().as_ref().map(|s| format!("degraded: worker reset at {}, {}", utc(s.at), s.reason))
    }

    pub fn counters(&self) -> RobustCounters {
        RobustCounters {
            worker_resets: self.resets.load(Ordering::Relaxed),
            lane_errors_nonfinite: self.nonfinite.load(Ordering::Relaxed),
            lane_errors_catchup: self.catchup.load(Ordering::Relaxed),
            nonfinite_cache_rejects: self.cache_rejects.load(Ordering::Relaxed),
            prompt_snap_rejected: self.prompt_rejected.load(Ordering::Relaxed),
            prompt_snap_check_busy: self.prompt_check_busy.load(Ordering::Relaxed),
        }
    }

    /// The insert check kept a finished turn out of the prefix cache.
    pub fn cache_reject(&self) {
        self.cache_rejects.fetch_add(1, Ordering::Relaxed);
    }

    /// A prompt-end snapshot (DGX_PROMPT_SNAP) was not cached for `why`.
    pub fn prompt_snap_skipped(&self, why: PromptSkip) {
        match why {
            PromptSkip::Rejected => &self.prompt_rejected,
            PromptSkip::CheckBusy => &self.prompt_check_busy,
        }
        .fetch_add(1, Ordering::Relaxed);
    }
}

/// `secs` since the Unix epoch as `YYYY-MM-DDTHH:MM:SSZ` (UTC).
pub fn utc(secs: u64) -> String {
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    // Days to civil date (H. Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_formats_known_instants() {
        assert_eq!(utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(utc(1_797_380_645), "2026-12-16T00:24:05Z");
    }

    #[test]
    fn counters_move_per_kind() {
        let r = Robust::default();
        assert_eq!(r.counters(), RobustCounters::default());
        r.lane_error(LERR_NONFINITE);
        r.lane_error(LERR_CATCHUP);
        r.lane_error(LERR_CATCHUP);
        r.reset(0, "x");
        let c = r.counters();
        assert_eq!((c.worker_resets, c.lane_errors_nonfinite, c.lane_errors_catchup), (1, 1, 2));
    }

    #[test]
    fn health_is_degraded_after_a_reset_and_clears_after_n_clean_rounds() {
        let r = Robust::default();
        r.set_clean_rounds(5);
        assert_eq!(r.degraded_text(), None, "ok before any reset");
        r.reset(1_797_380_645, "device error 0x1 (ERR_ROWS)");
        assert_eq!(r.degraded_text().as_deref(), Some("degraded: worker reset at 2026-12-16T00:24:05Z, device error 0x1 (ERR_ROWS)"));
        r.clean_rounds(3);
        assert!(r.degraded_text().is_some(), "3 of 5 clean rounds");
        r.unclean_round();
        r.clean_rounds(3);
        assert!(r.degraded_text().is_some(), "an unclean poll starts the count over");
        r.clean_rounds(2);
        assert_eq!(r.degraded_text(), None, "5 clean rounds since: ok again");
        r.clean_rounds(10);
        assert_eq!(r.degraded_text(), None);
        assert_eq!(r.counters().worker_resets, 1, "the counter never goes back");
    }
}
