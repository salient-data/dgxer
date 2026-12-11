//! The per-round PLE index table in device-mapped host memory, shared by the
//! reader thread (writer) and the round graph (reader). Word layout and the
//! protocol are described in kernels/ple_join.cu:
//!
//! - The reader publishes round v only after `consumed == v - 1`: it writes
//!   `version` and `n`, then each row's cache slot followed by a release
//!   increment of `ready`.
//! - The graph waits for `ready >= n` (cuStreamWaitValue32), or for
//!   `complete == 1` when its row count is chosen on the device, gathers,
//!   then `ple_round_done` resets `ready` and `complete` and sets `consumed = v`.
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

pub struct RoundTable {
    buf: HostBuffer<u32>,
    capacity: usize,
}

// SAFETY: every shared word is accessed through atomics; slot words are
// written by one thread (the reader) and read by the GPU only after the
// release increment of `ready` that follows them.
unsafe impl Sync for RoundTable {}

impl RoundTable {
    /// A table for rounds of up to `capacity` rows (16 per token).
    pub fn new(ctx: &Arc<Context>, capacity: usize) -> dgx_gpu::Result<Self> {
        Ok(Self { buf: HostBuffer::alloc_zeroed(ctx, SLOTS + capacity)?, capacity })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    fn word(&self, i: usize) -> &AtomicU32 {
        assert!(i < SLOTS + self.capacity);
        // SAFETY: in-bounds, 4-byte aligned, and the allocation outlives `self`.
        unsafe { AtomicU32::from_ptr(self.buf.as_slice().as_ptr().add(i).cast_mut()) }
    }

    /// Device address of the table (the `ple_round_done` argument).
    pub fn device_ptr(&self) -> u64 {
        self.buf.device_ptr()
    }

    /// Device address of the ready counter (the wait node's address).
    pub fn ready_device_ptr(&self) -> u64 {
        self.buf.device_ptr() + (READY * 4) as u64
    }

    /// Device address of the complete flag: 1 once every row of the current
    /// round is published (the wait word of graphs whose row count varies).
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
        self.word(COMPLETE).store(1, Ordering::Release);
    }
}
