//! The pinned PLE row cache: 160-byte rows in `cuMemHostAlloc` memory that
//! kernels read through its device address, organised as a set-associative
//! cache (16 ways by default) with CLOCK eviction per set.
//!
//! Only the reader thread touches the bookkeeping. A slot is never evicted
//! while its read is in flight or while a round that references it may still
//! be gathered by the GPU (its pin is newer than the last consumed round).

use std::sync::Arc;

use dgx_gpu::{Context, HostBuffer};

use crate::table::ROW_BYTES;

/// The default ways per set (`DGX_PLE_CACHE_WAYS`, [`crate::ReaderConfig::cache_ways`]).
pub const WAYS: usize = 16;
/// The default cache size: 12.5M rows (`DGX_PLE_CACHE_BYTES`, [`crate::ReaderConfig::cache_bytes`]).
pub const DEFAULT_BYTES: usize = 2_000_000_000;


pub struct RowCache {
    rows: HostBuffer<u8>,
    n_sets: usize,
    /// Slots per set (1 ..= 256: the CLOCK hand is a u8).
    ways: usize,
    /// Row id + 1 per slot; 0 = empty.
    tags: Vec<u64>,
    refbit: Vec<bool>,
    pending: Vec<bool>,
    /// Newest round version that references the slot.
    pin: Vec<u32>,
    hand: Vec<u8>,
    pub evictions: u64,
}

impl RowCache {
    /// A cache of `bytes` (rounded down to whole 16-row sets, at least one).
    pub fn new(ctx: &Arc<Context>, bytes: usize) -> dgx_gpu::Result<Self> {
        Self::with_ways(ctx, bytes, WAYS)
    }

    /// A cache of `bytes` in sets of `ways` rows (rounded down to whole sets, at least one).
    ///
    /// # Panics
    /// If `ways` is outside 1 ..= 256.
    pub fn with_ways(ctx: &Arc<Context>, bytes: usize, ways: usize) -> dgx_gpu::Result<Self> {
        assert!((1..=256).contains(&ways), "PLE cache: {ways} ways (1 to 256)");
        let n_sets = (bytes / (ROW_BYTES * ways)).max(1);
        let n = n_sets * ways;
        Ok(Self {
            rows: HostBuffer::alloc_zeroed(ctx, n * ROW_BYTES)?,
            n_sets,
            ways,
            tags: vec![0; n],
            refbit: vec![false; n],
            pending: vec![false; n],
            pin: vec![0; n],
            hand: vec![0; n_sets],
            evictions: 0,
        })
    }

    pub fn slots(&self) -> usize {
        self.n_sets * self.ways
    }

    /// Device address of slot 0; slot s is at `+ 160 s`.
    pub fn device_ptr(&self) -> u64 {
        self.rows.device_ptr()
    }

    fn set_of(&self, row: i64) -> usize {
        // SplitMix64 finaliser: row ids are hashes already, but heads occupy
        // contiguous id ranges, so mix before taking the modulus.
        let mut z = (row as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % self.n_sets as u64) as usize
    }

    /// The slot holding (or reading) `row`, marked recently used and pinned
    /// by `version`.
    pub fn lookup(&mut self, row: i64, version: u32) -> Option<u32> {
        let base = self.set_of(row) * self.ways;
        let tag = row as u64 + 1;
        let w = (base..base + self.ways).find(|&s| self.tags[s] == tag)?;
        self.refbit[w] = true;
        self.pin[w] = self.pin[w].max(version);
        Some(w as u32)
    }

    /// Claims a slot for `row` (which must be absent), evicting by CLOCK among
    /// slots that are neither reading nor pinned by a round newer than
    /// `consumed`. The slot is left pending until [`fill`](Self::fill).
    /// Returns None if every way of the set is busy.
    pub fn allocate(&mut self, row: i64, version: u32, consumed: u32) -> Option<u32> {
        let set = self.set_of(row);
        let (ways, base) = (self.ways, set * self.ways);
        let mut hand = self.hand[set] as usize;
        for _ in 0..2 * ways {
            let s = base + hand;
            hand = (hand + 1) % ways;
            if self.pending[s] || (self.tags[s] != 0 && self.pin[s] > consumed) {
                continue;
            }
            if self.tags[s] != 0 && self.refbit[s] {
                self.refbit[s] = false;
                continue;
            }
            self.hand[set] = hand as u8;
            if self.tags[s] != 0 {
                self.evictions += 1;
            }
            self.tags[s] = row as u64 + 1;
            self.refbit[s] = true;
            self.pending[s] = true;
            self.pin[s] = version;
            return Some(s as u32);
        }
        None
    }

    pub fn is_pending(&self, slot: u32) -> bool {
        self.pending[slot as usize]
    }

    /// Stores a row's bytes and marks the slot readable.
    pub fn fill(&mut self, slot: u32, bytes: &[u8]) {
        let s = slot as usize;
        self.rows.as_mut_slice()[s * ROW_BYTES..][..ROW_BYTES].copy_from_slice(bytes);
        self.pending[s] = false;
    }

    /// The bytes of a slot (for tests).
    pub fn row_bytes(&self, slot: u32) -> &[u8] {
        &self.rows.as_slice()[slot as usize * ROW_BYTES..][..ROW_BYTES]
    }

    /// Overwrites every slot with `byte` (for tests that must see stale data).
    pub fn poison(&mut self, byte: u8) {
        self.rows.as_mut_slice().fill(byte);
    }
}
