//! Opt-in trace lines for measurement only. One process-wide monotonic clock is shared by the PLE
//! reader's `[ple]` lines and the serving worker's `[loop-t]` and `[admit-t]` lines, so a parser can place a request's
//! admission wait against the reader rounds and the worker-loop iterations that overlapped it.
//!
//! `DGX_PLE_TRACE` (any value) turns on `[ple]` and `[loop-t]`. With it unset no line is printed and the reader and
//! worker read no extra clock.

use std::sync::OnceLock;
use std::time::Instant;

static EPOCH: OnceLock<Instant> = OnceLock::new();

/// Fixes the trace epoch now, unless an earlier call already did.
pub fn init() {
    EPOCH.get_or_init(Instant::now);
}

/// Milliseconds from the trace epoch to `t` (0 for a time before the epoch).
pub fn ms_at(t: Instant) -> f64 {
    t.saturating_duration_since(*EPOCH.get_or_init(Instant::now)).as_secs_f64() * 1e3
}

/// Milliseconds from the trace epoch to now.
pub fn ms() -> f64 {
    ms_at(Instant::now())
}

/// Whether `DGX_PLE_TRACE` is set (read once).
pub fn ple_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DGX_PLE_TRACE").is_some())
}

/// Counts since the previous `[ple]` line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PleDelta {
    pub hits: u64,
    pub misses: u64,
    pub reads: u64,
    pub evictions: u64,
    pub overflow: u64,
}

/// The reader's line for one completed round: `t` is its completion time on the trace clock; `queued_us` runs from
/// the round's submission to the start of its publication (the reader waits for the GPU to consume the round
/// before it), `read_us` from that start to completion, `total_us` from submission to completion.
pub fn ple_line(version: u32, rows: usize, t_ms: f64, queued_us: f64, read_us: f64, total_us: f64, d: PleDelta) -> String {
    format!(
        "[ple] round {version} rows {rows} t {t_ms:.3} queued_us {queued_us:.0} read_us {read_us:.0} total_us {total_us:.0} hits {} misses {} reads {} evictions {} overflow {}",
        d.hits, d.misses, d.reads, d.evictions, d.overflow
    )
}

/// The worker's line for a loop iteration whose admit, prefill and round calls took at least [`LOOP_MIN_MS`] together.
pub fn loop_line(t_ms: f64, iter_ms: f64, admit_ms: f64, prefill_ms: f64, round_ms: f64) -> String {
    format!("[loop-t] t {t_ms:.3} iter_ms {iter_ms:.3} admit_ms {admit_ms:.3} prefill_ms {prefill_ms:.3} round_ms {round_ms:.3}")
}

/// The threshold for a `[loop-t]` line.
pub const LOOP_MIN_MS: f64 = 50.0;

/// The trace-clock line printed after each `[admit] admit` line (`why` None) or `[admit] skip` line (`why` its reason).
pub fn admit_t_line(t_ms: f64, id: u64, why: Option<&str>) -> String {
    match why {
        None => format!("[admit-t] t {t_ms:.3} admit req {id}"),
        Some(w) => format!("[admit-t] t {t_ms:.3} skip req {id} {w}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_formats() {
        let d = PleDelta { hits: 7, misses: 2, reads: 2, evictions: 1, overflow: 0 };
        assert_eq!(
            ple_line(12, 40, 1234.5678, 310.4, 95.6, 406.0, d),
            "[ple] round 12 rows 40 t 1234.568 queued_us 310 read_us 96 total_us 406 hits 7 misses 2 reads 2 evictions 1 overflow 0"
        );
        assert_eq!(
            loop_line(2000.0, 61.25, 0.0125, 60.5, 0.7375),
            "[loop-t] t 2000.000 iter_ms 61.250 admit_ms 0.013 prefill_ms 60.500 round_ms 0.738"
        );
        assert_eq!(admit_t_line(5.0, 3, None), "[admit-t] t 5.000 admit req 3");
        assert_eq!(admit_t_line(5.25, 4, Some("rounds in flight")), "[admit-t] t 5.250 skip req 4 rounds in flight");
    }

    #[test]
    fn clock_is_monotonic_from_one_epoch() {
        init();
        let a = ms();
        let b = ms_at(Instant::now());
        assert!(a >= 0.0 && b >= a);
    }
}
