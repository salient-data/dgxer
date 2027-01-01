//! Lanes: the running sequences that share every round (at most
//! [`MAX_LANES`]), and the host -> device mailbox that starts and stops them.
//!
//! The round graph is captured once for all lanes. The host never stops the
//! stream to change them: it writes [`LaneOp`]s into the host-mapped
//! [`Mailbox`], and the round's `round_lanes` kernel (kernels/round.cu,
//! which mirrors these structs) applies every op with sequence number in
//! (applied, posted] at the start of the next round, in order, and reports
//! the last applied number in the round's published results. Only then are
//! a stopped lane's pages and slot free: an in-flight round may still read
//! them until it sees the stop.

use crate::pool::{RefPool, SlotPool};

/// The most lanes a scheduler can drive: 64, the device round's sequences (kernels/round.cu RND_MAX_SEQ). A build
/// constant (it sizes the host-mapped mailbox and RoundState); the server's lane count is `--lanes` (default 8).
/// Above 24 lanes a 64-row round leaves under 2 rows per lane, and throughput falls (H32b, 2026-11-25).
pub const MAX_LANES: usize = 64;
/// Lanes of a [`LaneTable::new`] / `Scheduler::new` when `DGX_DEFAULT_LANES` is unset ([`default_lanes`]). A
/// library default only: the server passes its own lane count.
pub const DEFAULT_LANES: usize = 6;

/// Lanes of a [`LaneTable::new`] / `Scheduler::new`: `DGX_DEFAULT_LANES` (1 ..= [`MAX_LANES`]), else
/// [`DEFAULT_LANES`].
pub fn default_lanes() -> usize {
    crate::env_usize("DGX_DEFAULT_LANES", DEFAULT_LANES)
}
/// Ops the mailbox ring holds; the host waits for the device to apply op
/// `n - MAILBOX_OPS` before writing op `n`.
pub const MAILBOX_OPS: usize = 128;
// A START and a STOP per lane fit unapplied (RC47 item 1: 16 slots stalled lanes_bench above 16 lanes).
const _: () = assert!(MAILBOX_OPS >= 2 * MAX_LANES);

pub const OP_START: u32 = 1;
pub const OP_STOP: u32 = 2;

/// One lane change. Mirrored by `LaneOp` in kernels/round.cu.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LaneOp {
    /// This op's sequence number (1, 2, ...); the device applies ops in order.
    pub seq: u32,
    /// [`OP_START`] or [`OP_STOP`].
    pub op: u32,
    pub lane: u32,
    /// Recurrent state slot (GDN state, conv state, GDN pending rows).
    pub state_slot: u32,
    /// PLE history slot.
    pub ple_slot: u32,
    /// Row of the lane page table (`[lanes][pages_per_lane]` physical page ids).
    pub page_row: u32,
    /// Position of `last_token`: the tokens before it are in KV and state.
    pub len: u32,
    /// The next round's row 0.
    pub last_token: i32,
    /// Draft depth cap.
    pub cap: u32,
    pub top_k: i32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    /// Nonzero: the device holds this op (and every later one) until its
    /// device word gate[lane] reaches the op's seq; the round driver writes that
    /// word on the engine stream after the lane's prefill (START only).
    pub gate: u32,
    pub seed: u64,
}

/// The host-mapped mailbox. `posted` is written last, after the op it covers.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Mailbox {
    pub posted: u32,
    pub _pad: [u32; 3],
    pub ops: [LaneOp; MAILBOX_OPS],
}

impl Default for Mailbox {
    fn default() -> Self {
        Self { posted: 0, _pad: [0; 3], ops: [LaneOp::default(); MAILBOX_OPS] }
    }
}

/// Sampling settings a lane starts with.
#[derive(Debug, Clone, Copy, Default)]
pub struct LaneParams {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub cap: u32,
}

/// What a lane holds while it runs; returned to the pools when it is free.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LaneResources {
    pub state_slot: u32,
    pub ple_slot: u32,
    /// Physical KV pages in order; may start with pages shared with the prefix cache.
    pub pages: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LaneState {
    Free,
    /// Holding resources (prefilling) but not yet in the rounds.
    Reserved { id: u64, res: LaneResources },
    /// In the rounds since op `seq`.
    Running { id: u64, res: LaneResources },
    /// Stop posted as op `seq`; freed once the device has applied it.
    Stopping { id: u64, res: LaneResources, seq: u32 },
}

/// Host bookkeeping of the lanes and the ops it posts.
#[derive(Debug, Clone)]
pub struct LaneTable {
    pub lanes: Vec<LaneState>,
    /// Ops written so far (the next op is `posted + 1`).
    pub posted: u32,
    /// The last op the device reported applied.
    pub applied: u32,
}

impl Default for LaneTable {
    fn default() -> Self {
        Self::new()
    }
}

impl LaneTable {
    pub fn new() -> Self {
        Self::with_lanes(default_lanes())
    }

    /// A table of `n` lanes (1 ..= [`MAX_LANES`]): the engine's lane count.
    pub fn with_lanes(n: usize) -> Self {
        assert!((1..=MAX_LANES).contains(&n), "{n} lanes: the scheduler takes 1 to {MAX_LANES}");
        Self { lanes: vec![LaneState::Free; n], posted: 0, applied: 0 }
    }

    /// The lanes in the table.
    pub fn len(&self) -> usize {
        self.lanes.len()
    }

    pub fn free_lane(&self) -> Option<usize> {
        self.lanes.iter().position(|l| matches!(l, LaneState::Free))
    }

    /// How many lanes are free.
    pub fn free_lanes(&self) -> usize {
        self.lanes.iter().filter(|l| matches!(l, LaneState::Free)).count()
    }

    pub fn running(&self) -> usize {
        self.lanes.iter().filter(|l| matches!(l, LaneState::Running { .. })).count()
    }

    /// The lane running or reserved for request `id`.
    pub fn lane_of(&self, id: u64) -> Option<usize> {
        self.lanes.iter().position(|l| match l {
            LaneState::Reserved { id: i, .. } | LaneState::Running { id: i, .. } | LaneState::Stopping { id: i, .. } => *i == id,
            LaneState::Free => false,
        })
    }

    /// Whether the mailbox ring has room for one more op.
    pub fn can_post(&self) -> bool {
        (self.posted - self.applied) < MAILBOX_OPS as u32
    }

    fn post(&mut self, mb: &mut Mailbox, mut op: LaneOp) -> u32 {
        assert!(self.can_post(), "mailbox full: {} posted, {} applied", self.posted, self.applied);
        self.posted += 1;
        op.seq = self.posted;
        let slot = &mut mb.ops[(op.seq as usize - 1) % MAILBOX_OPS];
        // SAFETY: plain stores into host memory the device reads only for
        // seq <= posted; `posted` is published after a release fence.
        unsafe { std::ptr::write_volatile(slot, op) };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        unsafe { std::ptr::write_volatile(&mut mb.posted, self.posted) };
        self.posted
    }

    /// Takes lane `lane` for request `id` while its prompt is prefilled.
    pub fn reserve(&mut self, lane: usize, id: u64, res: LaneResources) {
        assert!(matches!(self.lanes[lane], LaneState::Free), "lane {lane} is not free");
        self.lanes[lane] = LaneState::Reserved { id, res };
    }

    /// Puts a reserved lane into the rounds: `last_token` at position `len`.
    pub fn start(&mut self, mb: &mut Mailbox, lane: usize, page_row: u32, len: u32, last_token: i32, p: LaneParams) -> u32 {
        let LaneState::Reserved { id, res } = std::mem::replace(&mut self.lanes[lane], LaneState::Free) else {
            panic!("lane {lane} is not reserved");
        };
        let op = LaneOp {
            op: OP_START,
            lane: lane as u32,
            state_slot: res.state_slot,
            ple_slot: res.ple_slot,
            page_row,
            len,
            last_token,
            cap: p.cap,
            top_k: p.top_k,
            temperature: p.temperature,
            top_p: p.top_p,
            min_p: p.min_p,
            seed: p.seed,
            ..Default::default()
        };
        let seq = self.post(mb, op);
        self.lanes[lane] = LaneState::Running { id, res };
        seq
    }

    /// Takes a running lane out of the rounds; a reserved lane (still
    /// prefilling) is released at once, returning its resources.
    pub fn stop(&mut self, mb: &mut Mailbox, lane: usize) -> Option<LaneResources> {
        match std::mem::replace(&mut self.lanes[lane], LaneState::Free) {
            LaneState::Running { id, res } => {
                let seq = self.post(mb, LaneOp { op: OP_STOP, lane: lane as u32, ..Default::default() });
                self.lanes[lane] = LaneState::Stopping { id, res, seq };
                None
            }
            LaneState::Reserved { res, .. } => Some(res),
            other => {
                self.lanes[lane] = other;
                None
            }
        }
    }

    /// Records that the device applied every op up to `applied`; returns the
    /// lanes whose stop took effect, with their resources to free.
    pub fn on_applied(&mut self, applied: u32) -> Vec<(usize, LaneResources)> {
        self.applied = self.applied.max(applied);
        let mut freed = Vec::new();
        for (i, l) in self.lanes.iter_mut().enumerate() {
            if let LaneState::Stopping { seq, .. } = l
                && *seq <= self.applied
            {
                let LaneState::Stopping { res, .. } = std::mem::replace(l, LaneState::Free) else { unreachable!() };
                freed.push((i, res));
            }
        }
        freed
    }
}

/// Returns a lane's resources to the pools (its pages drop one reference;
/// pages the prefix cache shares stay cached).
pub fn release(res: LaneResources, pages: &mut RefPool, state_slots: &mut SlotPool, ple_slots: &mut SlotPool) {
    pages.release_all(&res.pages);
    state_slots.free(res.state_slot);
    ple_slots.free(res.ple_slot);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn res(pages: &mut RefPool, s: &mut SlotPool, p: &mut SlotPool, n: usize) -> LaneResources {
        LaneResources { state_slot: s.alloc().unwrap(), ple_slot: p.alloc().unwrap(), pages: pages.alloc_n(n).unwrap() }
    }

    #[test]
    fn layout_is_stable() {
        // round.cu mirrors these; changing them needs a matching change there.
        assert_eq!(std::mem::size_of::<LaneOp>(), 64);
        assert_eq!(std::mem::offset_of!(LaneOp, seed), 56);
        assert_eq!(std::mem::size_of::<Mailbox>(), 16 + 64 * MAILBOX_OPS);
    }

    #[test]
    fn start_stop_frees_only_after_the_device_applies() {
        let (mut pages, mut s, mut p) = (RefPool::new(64), SlotPool::new(6), SlotPool::new(6));
        let mut mb = Box::<Mailbox>::default();
        let mut t = LaneTable::new();
        let lane = t.free_lane().unwrap();
        t.reserve(lane, 7, res(&mut pages, &mut s, &mut p, 3));
        let seq = t.start(&mut mb, lane, 0, 150, 42, LaneParams { cap: 4, ..Default::default() });
        assert_eq!((seq, mb.posted, mb.ops[0].op, mb.ops[0].len), (1, 1, OP_START, 150));
        assert_eq!(t.running(), 1);
        assert!(t.stop(&mut mb, lane).is_none(), "a running lane frees later");
        assert_eq!(mb.ops[1].op, OP_STOP);
        assert!(t.on_applied(1).is_empty(), "the stop is not applied yet");
        let freed = t.on_applied(2);
        assert_eq!(freed.len(), 1);
        for (_, r) in freed {
            release(r, &mut pages, &mut s, &mut p);
        }
        assert_eq!((pages.free_count(), s.free_count(), p.free_count()), (64, 6, 6));
        assert_eq!(t.lane_of(7), None);
    }

    #[test]
    fn reserved_lane_cancels_at_once_and_ring_wraps() {
        let (mut pages, mut s, mut p) = (RefPool::new(64), SlotPool::new(6), SlotPool::new(6));
        let mut mb = Box::<Mailbox>::default();
        let mut t = LaneTable::new();
        t.reserve(0, 1, res(&mut pages, &mut s, &mut p, 2));
        let r = t.stop(&mut mb, 0).expect("reserved lanes free at once");
        release(r, &mut pages, &mut s, &mut p);
        assert_eq!(mb.posted, 0, "nothing posted");
        // Fill the ring, then it refuses more until ops are applied.
        for i in 0..MAILBOX_OPS as u64 / 2 {
            t.reserve(0, i, res(&mut pages, &mut s, &mut p, 1));
            t.start(&mut mb, 0, 0, 1, 0, LaneParams::default());
            t.stop(&mut mb, 0);
            for (_, r) in t.on_applied(t.posted) {
                release(r, &mut pages, &mut s, &mut p);
            }
        }
        assert_eq!(mb.posted, MAILBOX_OPS as u32);
        assert!(t.can_post());
        assert_eq!((pages.free_count(), s.free_count(), p.free_count()), (64, 6, 6));
    }
}
