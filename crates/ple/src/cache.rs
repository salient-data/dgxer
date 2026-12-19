//! The pinned PLE row cache: [`ROW_BYTES`] rows (160 bytes at Qwen3.8, 256 at Qwen4) in `cuMemHostAlloc` memory that
//! kernels read through its device address, organised as a set-associative
//! cache (16 ways by default) with CLOCK eviction per set.
//!
//! Only the reader thread touches the bookkeeping. A slot is never evicted
//! while its read is in flight or while a round that references it may still
//! be gathered by the GPU (its pin is newer than the last consumed round).
//!
//! The row bytes live behind [`RowStore`]: the pinned [`HostBuffer`] in
//! production, a plain `Vec` in the CPU tests (`rig.rs`), so the placement
//! logic runs without a GPU.

use std::collections::HashMap;
use std::sync::Arc;

use dgx_gpu::{Context, HostBuffer};

use crate::table::ROW_BYTES;

/// The default ways per set (`DGX_PLE_CACHE_WAYS`, [`crate::ReaderConfig::cache_ways`]).
pub const WAYS: usize = 16;
/// The default cache size: 2 GB, 12.5M rows at Qwen3.8 (160 B) and 7.8M at Qwen4 (256 B)
/// (`DGX_PLE_CACHE_BYTES`, [`crate::ReaderConfig::cache_bytes`]).
pub const DEFAULT_BYTES: usize = 2_000_000_000;

/// Where the row bytes live: the cache's arena. Slot `s` is the `slot_bytes` bytes at `s * slot_bytes`.
///
/// Production: a pinned [`HostBuffer`], whose device address the gather kernel reads. Tests: a `Vec`.
pub trait RowStore: Send {
    fn as_slice(&self) -> &[u8];
    fn as_mut_slice(&mut self) -> &mut [u8];
    /// Device address of byte 0 (0 for a store with no device mapping).
    fn device_ptr(&self) -> u64;
}

impl RowStore for HostBuffer<u8> {
    fn as_slice(&self) -> &[u8] {
        HostBuffer::<u8>::as_slice(self)
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        HostBuffer::<u8>::as_mut_slice(self)
    }

    fn device_ptr(&self) -> u64 {
        HostBuffer::<u8>::device_ptr(self)
    }
}

pub struct RowCache {
    rows: Box<dyn RowStore>,
    /// Bytes per slot (the table format's row size).
    slot_bytes: usize,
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
    /// Slots of the set-associative region (`n_sets * ways`). Slots from here up are the overflow region.
    set_slots: usize,
    /// Overflow slots not holding a row.
    overflow_free: Vec<u32>,
    /// Row to overflow slot, for the rows the overflow region holds.
    overflow_rows: HashMap<i64, u32>,
    /// The `consumed` value of the last reclaim scan: nothing new is reclaimable until it moves.
    reclaimed_at: u32,
    /// Rows placed in the overflow region since the start.
    pub overflow_placed: u64,
}

// The overflow region:
//
// A set holds `ways` slots, and a slot is not evictable while a round that references it is unconsumed. So when a
// round has more than `ways` distinct rows in one set, the set-associative placement cannot finish the round:
// every way is pinned by the round itself, the round never completes, the GPU never consumes it, and no pin is
// ever released. The overflow region is extra slots after the sets, in the same arena (a slot is an index into
// it, so the gather kernel and the round table need no change). A row of the round being published that finds
// no way in its set takes an overflow slot, pinned by the round's version; the slot is reclaimed once the round
// is consumed (`pin <= consumed`).
//
// Bound: only rows placed for the round being published (the reader's `try_publish`) may take an overflow slot.
// `try_publish` waits for `consumed == last_published`, so at that point every earlier round is consumed and its
// overflow slots are reclaimable; at most one round holds overflow slots, and a round has at most
// `max_round_rows` distinct rows. A reserve of `max_round_rows` slots therefore always suffices.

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
        Self::with_slot_bytes(ctx, bytes, ways, ROW_BYTES)
    }

    /// As [`with_ways`](Self::with_ways) with slots of `slot_bytes` (a format's [`crate::RowFormat::slot_bytes`]):
    /// FP8 rows at Qwen4 are 128 bytes, so the same `bytes` hold twice the rows of the 256-byte BF16 slots.
    ///
    /// # Panics
    /// If `ways` is outside 1 ..= 256, or `slot_bytes` is 0 or above [`ROW_BYTES`].
    pub fn with_slot_bytes(ctx: &Arc<Context>, bytes: usize, ways: usize, slot_bytes: usize) -> dgx_gpu::Result<Self> {
        Self::with_overflow(ctx, bytes, ways, slot_bytes, 0)
    }

    /// As [`with_slot_bytes`](Self::with_slot_bytes) plus `overflow` slots after the sets (the reserve for a round
    /// with more distinct rows in one set than the set has ways; size it at the table's `max_round_rows`).
    ///
    /// # Panics
    /// As [`with_slot_bytes`](Self::with_slot_bytes).
    pub fn with_overflow(ctx: &Arc<Context>, bytes: usize, ways: usize, slot_bytes: usize, overflow: usize) -> dgx_gpu::Result<Self> {
        check_shape(ways, slot_bytes);
        let (n_sets, n) = geometry(bytes, ways, slot_bytes);
        let rows = HostBuffer::<u8>::alloc_zeroed(ctx, (n + overflow) * slot_bytes)?;
        Ok(Self::with_store(Box::new(rows), n_sets, ways, slot_bytes, overflow))
    }

    /// A cache of `n_sets` sets of `ways` slots of `slot_bytes`, then `overflow` more slots, over `rows` (which must
    /// hold them all).
    ///
    /// # Panics
    /// If `ways` is outside 1 ..= 256, `slot_bytes` is 0 or above [`ROW_BYTES`], `n_sets` is 0, or `rows` is too small.
    pub fn with_store(rows: Box<dyn RowStore>, n_sets: usize, ways: usize, slot_bytes: usize, overflow: usize) -> Self {
        check_shape(ways, slot_bytes);
        assert!(n_sets >= 1, "PLE cache: no sets");
        let set_slots = n_sets * ways;
        let n = set_slots + overflow;
        assert!(n <= u32::MAX as usize, "PLE cache: {n} slots do not fit a u32 slot index");
        assert!(rows.as_slice().len() >= n * slot_bytes, "PLE cache: the store holds {} bytes, {} needed", rows.as_slice().len(), n * slot_bytes);
        Self {
            rows,
            slot_bytes,
            n_sets,
            ways,
            tags: vec![0; n],
            refbit: vec![false; n],
            pending: vec![false; n],
            pin: vec![0; n],
            hand: vec![0; n_sets],
            evictions: 0,
            set_slots,
            // Popped from the end: the lowest overflow slot first.
            overflow_free: ((set_slots as u32)..(n as u32)).rev().collect(),
            overflow_rows: HashMap::new(),
            reclaimed_at: 0,
            overflow_placed: 0,
        }
    }

    /// Every slot the arena holds: the sets' and the overflow region's. A slot index in a round's table is below this.
    pub fn slots(&self) -> usize {
        self.tags.len()
    }

    /// Slots of the set-associative region.
    pub fn set_slots(&self) -> usize {
        self.set_slots
    }

    /// Slots of the overflow region.
    pub fn overflow_slots(&self) -> usize {
        self.tags.len() - self.set_slots
    }

    /// Overflow slots holding a row now.
    pub fn overflow_in_use(&self) -> usize {
        self.overflow_rows.len()
    }

    /// Bytes per slot.
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Device address of slot 0; slot s is at `+ slot_bytes * s`.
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
        let Some(w) = (base..base + self.ways).find(|&s| self.tags[s] == tag) else {
            // Not in its set: the overflow region may hold it (empty unless a round overflowed a set).
            let s = *self.overflow_rows.get(&row)? as usize;
            self.pin[s] = self.pin[s].max(version);
            return Some(s as u32);
        };
        self.refbit[w] = true;
        self.pin[w] = self.pin[w].max(version);
        Some(w as u32)
    }

    /// Claims an overflow slot for `row` (which must be absent) of the round being published, pinned by
    /// `version`; left pending until [`fill`](Self::fill). Call it only when [`allocate`](Self::allocate) found no
    /// way, and only for rows of the round being published (see the bound above). Returns None when the region is
    /// exhausted (more distinct rows than it was sized for).
    pub fn allocate_overflow(&mut self, row: i64, version: u32, consumed: u32) -> Option<u32> {
        if self.overflow_free.is_empty() {
            self.reclaim_overflow(consumed);
        }
        let s = self.overflow_free.pop()? as usize;
        self.tags[s] = row as u64 + 1;
        self.refbit[s] = true;
        self.pending[s] = true;
        self.pin[s] = version;
        self.overflow_rows.insert(row, s as u32);
        self.overflow_placed += 1;
        Some(s as u32)
    }

    /// Frees the overflow slots whose round was consumed and whose read is done. Scans only when `consumed` moved
    /// since the last scan.
    fn reclaim_overflow(&mut self, consumed: u32) {
        if consumed <= self.reclaimed_at {
            return;
        }
        self.reclaimed_at = consumed;
        let (tags, pending, pin) = (&mut self.tags, &self.pending, &self.pin);
        let free = &mut self.overflow_free;
        self.overflow_rows.retain(|_, &mut s| {
            let s = s as usize;
            if pending[s] || pin[s] > consumed {
                return true;
            }
            tags[s] = 0;
            free.push(s as u32);
            false
        });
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

    /// Stores a row's bytes (`slot_bytes` of them) and marks the slot readable.
    pub fn fill(&mut self, slot: u32, bytes: &[u8]) {
        let s = slot as usize;
        let sb = self.slot_bytes;
        self.rows.as_mut_slice()[s * sb..][..sb].copy_from_slice(bytes);
        self.pending[s] = false;
    }

    /// The bytes of a slot (for tests).
    pub fn row_bytes(&self, slot: u32) -> &[u8] {
        &self.rows.as_slice()[slot as usize * self.slot_bytes..][..self.slot_bytes]
    }

    /// Overwrites every slot with `byte` (for tests that must see stale data).
    pub fn poison(&mut self, byte: u8) {
        self.rows.as_mut_slice().fill(byte);
    }
}

fn check_shape(ways: usize, slot_bytes: usize) {
    assert!((1..=256).contains(&ways), "PLE cache: {ways} ways (1 to 256)");
    assert!((1..=ROW_BYTES).contains(&slot_bytes), "PLE cache: {slot_bytes}-byte slots (1 to {ROW_BYTES})");
}

/// Fewest ways per set a started reader accepts: one (direct-mapped). The overflow region makes any `ways >= 1`
/// complete its rounds.
pub const MIN_WAYS: usize = 1;
/// Fewest sets a started reader accepts: one. A cache of fewer bytes than one set (`ways * slot_bytes`, 0 included)
/// is what the old `.max(1)` rounding silently turned into a single set. With the overflow region any geometry
/// from one set of one way up completes its rounds; small caches are slow, not wrong, so nothing more is refused.
pub const MIN_SETS: usize = 1;
/// The smallest slot of any table format ([`crate::RowFormat::slot_bytes`]): the config check, which does not know
/// the format yet, uses it so it never rejects a geometry the reader would accept.
pub const MIN_SLOT_BYTES: usize = dgx_shapes::PLE_HEAD;

/// Why a cache of `bytes` in `ways`-way sets of `slot_bytes` slots is not a usable geometry, or None.
pub fn geometry_error(bytes: usize, ways: usize, slot_bytes: usize) -> Option<String> {
    if !(MIN_WAYS..=256).contains(&ways) {
        return Some(format!("{ways} ways per set: need {MIN_WAYS} to 256"));
    }
    let sets = bytes / (slot_bytes * ways);
    if sets < MIN_SETS {
        let need = MIN_SETS * ways * slot_bytes;
        return Some(format!(
            "{bytes} bytes hold {sets} sets of {ways} ways of {slot_bytes}-byte slots: need at least {MIN_SETS} sets, so at least {need} bytes"
        ));
    }
    None
}

/// (sets, slots) of a cache of `bytes`: whole sets of `ways` slots, at least one set.
pub fn geometry(bytes: usize, ways: usize, slot_bytes: usize) -> (usize, usize) {
    let n_sets = (bytes / (slot_bytes * ways)).max(1);
    (n_sets, n_sets * ways)
}
