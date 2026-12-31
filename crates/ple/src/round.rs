//! The per-round PLE index table in device-mapped host memory, shared by the
//! reader thread (writer) and the round graph (reader). Word layout and the
//! protocol are described in kernels/ple_join.cu:
//!
//! - The reader publishes round v only after `consumed == v - 1`: it writes
//!   `version` and `n`, then each row's cache slot followed by a release
//!   increment of `ready`.
//! - `complete = 1` is its last write for the round.
//! - The GPU waits for `complete == 1` (cuStreamWaitValue32), gathers, then
//!   `ple_round_done` resets `ready` and `complete` and sets `consumed = v`.
//!
//! So a graph replay can only pass its wait once every row of a newly
//! published round is in the cache, and never on a previous round's slots.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use dgx_gpu::{Context, HostBuffer};

pub const READY: usize = 0;
pub const VERSION: usize = 16;
pub const N: usize = 17;
pub const CONSUMED: usize = 32;
pub const ERROR: usize = 33;
pub const COMPLETE: usize = 34;
pub const SLOTS: usize = 48;
/// The `ready` value [`RoundTable::release_waits`] forces: above any round's row count (a round holds at most the
/// table's capacity, far below 2^30 rows).
pub const RELEASED_READY: u32 = 1 << 30;

/// The words of a [`RoundTable`]: pinned device-mapped host memory in production ([`HostBuffer`]), a plain
/// array in the CPU tests (`rig.rs`).
pub trait WordStore: Send {
    /// Address of word 0. The table reads and writes the words only through atomics at this address.
    fn base(&self) -> *mut u32;
    /// Number of words.
    fn len(&self) -> usize;
    /// Device address of word 0 (0 for a store with no device mapping).
    fn device_ptr(&self) -> u64;
}

impl WordStore for HostBuffer<u32> {
    fn base(&self) -> *mut u32 {
        HostBuffer::<u32>::as_slice(self).as_ptr().cast_mut()
    }

    fn len(&self) -> usize {
        HostBuffer::<u32>::as_slice(self).len()
    }

    fn device_ptr(&self) -> u64 {
        HostBuffer::<u32>::device_ptr(self)
    }
}

pub struct RoundTable {
    buf: Box<dyn WordStore>,
    capacity: usize,
    /// Tests: the reader stops before it writes `complete` while this is set.
    #[cfg(test)]
    pub(crate) hold_complete: std::sync::atomic::AtomicBool,
}

// SAFETY: every shared word is accessed through atomics; slot words are
// written by one thread (the reader) and read by the GPU only after the
// release increment of `ready` that follows them.
unsafe impl Sync for RoundTable {}

impl RoundTable {
    /// A table for rounds of up to `capacity` rows (16 per token).
    pub fn new(ctx: &Arc<Context>, capacity: usize) -> dgx_gpu::Result<Self> {
        Ok(Self::with_store(Box::new(HostBuffer::<u32>::alloc_zeroed(ctx, SLOTS + capacity)?), capacity))
    }

    /// A table over `buf`, which must hold `SLOTS + capacity` zeroed words.
    ///
    /// # Panics
    /// If `buf` is too small.
    pub fn with_store(buf: Box<dyn WordStore>, capacity: usize) -> Self {
        assert!(buf.len() >= SLOTS + capacity, "round table: the store holds {} words, {} needed", buf.len(), SLOTS + capacity);
        Self {
            buf,
            capacity,
            #[cfg(test)]
            hold_complete: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    fn word(&self, i: usize) -> &AtomicU32 {
        assert!(i < SLOTS + self.capacity);
        // SAFETY: in-bounds, 4-byte aligned, and the allocation outlives `self`.
        unsafe { AtomicU32::from_ptr(self.buf.base().add(i)) }
    }

    /// Device address of the table (the `ple_round_done` argument).
    pub fn device_ptr(&self) -> u64 {
        self.buf.device_ptr()
    }

    /// Device address of the complete flag, the word every device wait for a round uses: 1 once every row of the
    /// current round is published. The flag is the reader's last write for a round, so `ple_round_done` resets it
    /// after that write. No wait uses `ready`: its last increment comes before the flag.
    pub fn complete_device_ptr(&self) -> u64 {
        self.buf.device_ptr() + (COMPLETE * 4) as u64
    }

    /// Device address of the slot array (the `ple_gather` argument).
    pub fn slots_device_ptr(&self) -> u64 {
        self.buf.device_ptr() + (SLOTS * 4) as u64
    }

    pub fn ready(&self) -> u32 {
        self.word(READY).load(Ordering::Acquire)
    }

    pub fn version(&self) -> u32 {
        self.word(VERSION).load(Ordering::Acquire)
    }

    /// The complete flag (1 while the current round is fully published and unconsumed).
    pub fn is_complete(&self) -> u32 {
        self.word(COMPLETE).load(Ordering::Acquire)
    }

    /// Rows of the round being served.
    pub fn n_rows(&self) -> u32 {
        self.word(N).load(Ordering::Acquire)
    }

    pub fn consumed(&self) -> u32 {
        self.word(CONSUMED).load(Ordering::Acquire)
    }

    /// Version of a round the GPU found with the wrong row count, or 0.
    pub fn error(&self) -> u32 {
        self.word(ERROR).load(Ordering::Acquire)
    }

    pub fn slot(&self, i: usize) -> u32 {
        self.word(SLOTS + i).load(Ordering::Relaxed)
    }

    /// Starts serving round `version` of `n` rows. The caller must have seen
    /// `consumed() == version - 1`.
    pub(crate) fn begin(&self, version: u32, n: usize) {
        assert!(n <= self.capacity, "round of {n} rows exceeds the table's {}", self.capacity);
        debug_assert_eq!(self.word(READY).load(Ordering::Relaxed), 0);
        self.word(VERSION).store(version, Ordering::Relaxed);
        self.word(N).store(n as u32, Ordering::Release);
    }

    /// Publishes row `i`'s slot.
    pub(crate) fn publish(&self, i: usize, slot: u32) {
        self.word(SLOTS + i).store(slot, Ordering::Relaxed);
        self.word(READY).fetch_add(1, Ordering::Release);
    }

    /// Marks the current round complete (after its last row).
    pub(crate) fn complete(&self) {
        #[cfg(test)]
        while self.hold_complete.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        self.word(COMPLETE).store(1, Ordering::Release);
    }

    /// RELEASE_INVARIANT (dgx-serving ple_watch.rs): only after the reader's failure cell is set. Forces `ready` high and
    /// `complete` to 1, so every device wait on this table passes (`wait_value32` ready >= n, complete == 1) and the
    /// work queued behind it drains on rows that never landed: a worker blocked in a launch into the full queue
    /// returns and reaches its failure check. Gathers read slot words already in the table (published values or the
    /// initial zero), all in range. `ple_round_done` resets both words, so the caller repeats this until the exit.
    pub fn release_waits(&self) {
        self.word(READY).store(RELEASED_READY, Ordering::SeqCst);
        self.word(COMPLETE).store(1, Ordering::SeqCst);
    }

    /// What `ple_round_done` does on the device, for the CPU tests' fake GPU: resets `ready` and `complete`, then
    /// sets `consumed` to the round being served.
    #[cfg(test)]
    pub(crate) fn finish_round(&self) {
        let v = self.word(VERSION).load(Ordering::Acquire);
        self.word(READY).store(0, Ordering::Relaxed);
        self.word(COMPLETE).store(0, Ordering::Relaxed);
        self.word(CONSUMED).store(v, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rig::VecWords;

    type Wait = fn(&RoundTable) -> bool;
    const ROWS: usize = 2;

    /// Runs a prompt pass and two rounds against the reader's writes in the order that `choice` gives: a set bit lets
    /// the device look once, a clear bit lets the reader do one write. The host hands round 3 over after it has seen
    /// round 2's end. Returns whether each of the three gathered its own rows.
    fn each_gathers_its_own(choice: u32, waits: [Wait; 3]) -> bool {
        let t = RoundTable::with_store(Box::new(VecWords::new(SLOTS + ROWS)), ROWS);
        let (mut write, mut served, mut good) = (0, 0, true);
        let writes = ROWS + 2;
        for i in 0..200 {
            let device = if i < 18 { choice >> i & 1 == 1 } else { i % 2 == 1 };
            if device {
                if served < 3 && waits[served](&t) {
                    good &= t.version() as usize == served + 1 && t.ready() as usize == ROWS;
                    t.finish_round();
                    served += 1;
                }
                continue;
            }
            let (v, k) = (write / writes, write % writes);
            if v == 3 || k == 0 && (t.consumed() as usize != v || v == 2 && served < 2) {
                continue;
            }
            match k {
                0 => t.begin(v as u32 + 1, ROWS),
                k if k <= ROWS => t.publish(k - 1, k as u32),
                _ => t.complete(),
            }
            write += 1;
        }
        good && served == 3 && t.is_complete() == 0
    }

    #[test]
    fn every_order_of_the_steps_serves_each_round_its_own_rows() {
        let complete: Wait = |t| t.is_complete() == 1;
        assert!((0..1 << 18).all(|c| each_gathers_its_own(c, [complete; 3])));
        // The control: the check sees a wait on another word.
        let rows: Wait = |t| t.ready() as usize >= ROWS;
        assert!((0..1 << 18).any(|c| !each_gathers_its_own(c, [rows, complete, complete])));
    }
}
