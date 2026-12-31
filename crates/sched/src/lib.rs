//! Scheduling state on the host: pools of KV pages, recurrent-state slots
//! and prefix snapshots, and the prefix cache (the engine's batching and
//! scheduling layer).

pub mod lane;
pub mod media_key;
pub mod pool;
pub mod prefix;
pub mod quantum;
pub mod sched;

#[cfg(test)]
mod protected_tests;

pub use lane::{DEFAULT_LANES, LaneOp, LaneParams, LaneResources, LaneState, LaneTable, MAX_LANES, Mailbox};
pub use pool::{RefPool, SlotPool};
pub use prefix::{BLOCK, Hit, PrefixCache, SNAP_EVERY};
pub use sched::{AdmitError, Admission, Config, PoolUse, Scheduler};

/// A `usize` setting from environment variable `name`, else `default` when unset or empty (the same rule as
/// `dgx_model::env_setting`; this crate has no dependencies). dgx-serve-cuda writes its config file and
/// command-line values into these variables at startup and checks every value first.
///
/// # Panics
/// On a value that is not a non-negative integer.
pub(crate) fn env_usize(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => v.trim().parse().unwrap_or_else(|_| panic!("{name}={v:?}: expected a non-negative integer")),
        _ => default,
    }
}
