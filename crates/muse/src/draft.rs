//! The drafter's part that computes nothing: the big model's five states that it reads, and each session's ring of keys and values.
//!
//! The ring holds the last 2,048 tokens of a session, the token of position p in slot p % 2,048. A session's start clears its lane's ring, and a
//! snapshot carries a whole one, so no slot ever holds a token of another text.

pub mod pass;

use std::ffi::CStr;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Function, LaunchConfig, Module, Stream, args};
use dgx_kernels::muse::draft as k;
use dgx_shapes::HIDDEN;

use crate::forward::zeros;
use crate::rows::Seq;
use crate::{Error, Result};
use dgx_engine::staging::Staging;
use dgx_loader::Weights;
use pass::{Pass, Weighed};

/// Values of a row in the input of the drafter's projection.
pub const TAPPED: usize = k::TAPS.len() * HIDDEN;

/// The states behind the five layers for the rows of a pass, `[rows][5][6656]` BF16, and the keys and values that the drafter makes of them.
pub struct Taps {
    take: Function,
    pub at: DeviceBuffer<u16>,
    /// `[rows][5][8][K 128 | V 128]` BF16, until [`Rings::keep`] takes them.
    pub waiting: DeviceBuffer<u16>,
}

impl Taps {
    pub fn new(ctx: &Arc<Context>, module: &Arc<Module>, rows: usize) -> Result<Self> {
        Ok(Taps { take: module.function(k::TAKE)?, at: zeros(ctx, rows * TAPPED)?, waiting: zeros(ctx, rows * k::TOKEN)? })
    }

    /// Behind layer `l`: its state goes to its place, if it is one of the five. It waits for the launch before it, and the next one waits for it.
    pub fn behind(&self, s: &Stream, l: usize, h: &DeviceBuffer<u16>, rows: usize) -> Result<()> {
        let Some(place) = k::TAPS.iter().position(|t| *t == l) else { return Ok(()) };
        assert!(rows * HIDDEN <= h.len() && rows * TAPPED <= self.at.len(), "{rows} rows");
        let (h, to) = (h.device_ptr(), self.at.device_ptr() + (2 * place * HIDDEN) as u64);
        let cfg = LaunchConfig::linear(rows as u32, k::TAKE_THREADS).with_pdl(true);
        // SAFETY: the arguments of `muse_draft_taps`; the assert keeps both ranges inside their buffers, which live as long as `self` and the pass.
        Ok(unsafe { s.launch(&self.take, &cfg, &mut args![h, to]) }?)
    }
}

/// The rings of all lanes, and those that snapshots hold.
pub struct Rings {
    keep: Function,
    lanes: DeviceBuffer<u16>,
    snapshots: DeviceBuffer<u16>,
}

/// Bytes of a ring.
pub const RING_BYTES: usize = 2 * k::LANE;

impl Rings {
    pub fn new(ctx: &Arc<Context>, module: &Arc<Module>, lanes: usize, snapshots: usize) -> Result<Self> {
        if !(1..=k::LANES).contains(&lanes) {
            return Err(Error::Other(format!("{lanes} lanes with a drafter, possible are 1 to {}", k::LANES)));
        }
        Ok(Rings { keep: module.function(k::KEEP)?, lanes: zeros(ctx, lanes * k::LANE)?, snapshots: zeros(ctx, snapshots.max(1) * k::LANE)? })
    }

    /// The first lane's ring; the others follow it.
    pub fn at(&self) -> u64 {
        self.lanes.device_ptr()
    }

    pub fn count(&self) -> usize {
        self.lanes.len() / k::LANE
    }

    fn lane(&self, lane: usize) -> u64 {
        assert!(lane < self.count(), "lane {lane} of {}", self.count());
        self.lanes.device_ptr() + (lane * RING_BYTES) as u64
    }

    fn snapshot(&self, snap: usize) -> u64 {
        assert!(snap < self.snapshots.len() / k::LANE, "snapshot {snap}");
        self.snapshots.device_ptr() + (snap * RING_BYTES) as u64
    }

    /// A new session starts on the lane.
    pub fn clear(&self, s: &Stream, lane: usize) -> Result<()> {
        use dgx_gpu::sys::{CUresult::CUDA_SUCCESS, cuMemsetD32Async};
        // SAFETY: the lane's own ring, which lives as long as `self`.
        let r = unsafe { cuMemsetD32Async(self.lane(lane), 0, RING_BYTES / 4, s.raw()) };
        if r != CUDA_SUCCESS {
            return Err(Error::Other(format!("clearing the ring of lane {lane}: {r:?}")));
        }
        Ok(())
    }

    fn copy(&self, s: &Stream, to: u64, from: u64) -> Result<()> {
        use dgx_gpu::sys::{CUresult::CUDA_SUCCESS, cuMemcpyDtoDAsync_v2};
        // SAFETY: `lane` and `snapshot` give the start of a whole ring in two different buffers, which live as long as `self`.
        let r = unsafe { cuMemcpyDtoDAsync_v2(to, from, RING_BYTES, s.raw()) };
        if r != CUDA_SUCCESS {
            return Err(Error::Other(format!("copy of a ring: {r:?}")));
        }
        Ok(())
    }

    pub fn save(&self, s: &Stream, lane: usize, snap: usize) -> Result<()> {
        self.copy(s, self.snapshot(snap), self.lane(lane))
    }

    pub fn restore(&self, s: &Stream, snap: usize, lane: usize) -> Result<()> {
        self.copy(s, self.lane(lane), self.snapshot(snap))
    }

    /// Rows at `waiting` go to the rings. `list`: `n` sessions on the device, {first row, rows, position, lane}; `take`: how many rows of each, 0: all.
    pub fn keep(&self, s: &Stream, waiting: u64, rows: usize, list: u64, n: usize, take: u64) -> Result<()> {
        assert!(waiting.is_multiple_of(16) && list.is_multiple_of(16) && take.is_multiple_of(4) && rows > 0, "rows at {waiting:#x}, list at {list:#x}");
        let (n, ring) = (crate::forward::c(n), self.lanes.device_ptr());
        let cfg = LaunchConfig::linear(rows as u32, k::KEEP_THREADS).with_pdl(true);
        // SAFETY: the arguments of `muse_draft_keep`. A list of the host has gone through `check_keep`; that of a round is `round_prep`'s, whose lanes
        // are those of the round.
        Ok(unsafe { s.launch(&self.keep, &cfg, &mut args![waiting, list, n, take, ring]) }?)
    }

    /// For the test programs: the ring of a lane, or of a snapshot. Waits for the stream.
    pub fn read(&self, s: &Stream, of_a_snapshot: bool, at: usize) -> Result<Vec<u16>> {
        let from = if of_a_snapshot { &self.snapshots } else { &self.lanes };
        assert!(at < from.len() / k::LANE);
        s.synchronize()?;
        let mut v = vec![0; k::LANE];
        from.copy_range_to_host(at * k::LANE, &mut v)?;
        Ok(v)
    }

    /// For the test programs: one value everywhere in a lane's ring, in stream order.
    pub fn fill(&self, s: &Stream, lane: usize, value: u16) -> Result<()> {
        use dgx_gpu::sys::{CUresult::CUDA_SUCCESS, cuMemsetD16Async};
        // SAFETY: the lane's own ring, which lives as long as `self`.
        let r = unsafe { cuMemsetD16Async(self.lane(lane), value, k::LANE, s.raw()) };
        if r != CUDA_SUCCESS {
            return Err(Error::Other(format!("filling the ring of lane {lane}: {r:?}")));
        }
        Ok(())
    }
}

/// All that an engine with a drafter has more.
pub struct Drafting {
    /// Holds the memory that `weighed` names.
    _weights: Weights,
    pub weighed: Weighed,
    pub pass: Pass,
    pub rings: Rings,
    /// Runs of rows for `muse_draft_keep`, as the host writes them.
    runs: DeviceBuffer<i32>,
}

/// Most runs of a launch's rows: a chunk of 4,096 rows, cut at 2,048, has three at most for a session.
const RUNS: usize = 4 * k::LANES;

impl Drafting {
    pub fn new(ctx: &Arc<Context>, module: &Arc<Module>, weights: Weights, lanes: usize, snapshots: usize) -> Result<Self> {
        let weighed = Weighed::of(&weights)?;
        Ok(Drafting { _weights: weights, weighed, pass: Pass::new(ctx, module)?, rings: Rings::new(ctx, module, lanes, snapshots)?, runs: zeros(ctx, 4 * RUNS)? })
    }

    /// Waiting rows go to the rings, each run behind the one before, and a run's snapshot is taken before the next run. `runs`: {lane, rows, snapshot}, cut
    /// by [`crate::rows::cuts`]. `host`: memory for the list.
    pub fn keep(&self, s: &Stream, host: &mut Staging, waiting: u64, rows: usize, runs: &[(usize, Seq, Option<usize>)]) -> Result<()> {
        if runs.len() > RUNS {
            return Err(Error::Other(format!("{} runs of rows for the drafter's rings, at most {RUNS}", runs.len())));
        }
        let mut list = Vec::with_capacity(4 * runs.len());
        for (lane, seq, _) in runs {
            k::check_keep(&[[seq.row, seq.rows, seq.pos, *lane]], rows, self.rings.count());
            list.extend([0, seq.rows, seq.pos, *lane].map(crate::forward::c));
        }
        crate::make_room(host, s, size_of_val(&list[..]))?;
        host.upload(s, self.runs.device_ptr(), &list)?;
        for (i, (lane, seq, snap)) in runs.iter().enumerate() {
            self.rings.keep(s, waiting + (2 * seq.row * k::TOKEN) as u64, seq.rows, self.runs.device_ptr() + 16 * i as u64, 1, 0)?;
            if let Some(snap) = snap {
                self.rings.save(s, *lane, *snap)?;
            }
        }
        Ok(())
    }
}

/// The kernels' names, for a program that launches them alone.
pub const KERNELS: [&CStr; 5] = [k::TAKE, k::WIDE, k::KEEP, k::BLOCKS, k::STORE];
