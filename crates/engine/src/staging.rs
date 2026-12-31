//! Stream-ordered uploads that never block the host.
//!
//! The speculative round driver keeps rounds queued on the engine stream, and
//! a queued round waits on the GPU for PLE rows the host submits only while it
//! polls. Any host wait on that stream can therefore deadlock: a synchronize, a
//! synchronous or pageable copy, and also `cuMemHostAlloc` / `cuMemFreeHost`,
//! which wait for the device. So the pinned memory is one ring allocated up
//! front: an upload copies its bytes into a free region, enqueues
//! `cuMemcpyHtoDAsync`, and records an event; the region is reused once the
//! event reports the copy done (queried, never waited for). Events are reused
//! too.
use std::collections::VecDeque;
use std::sync::Arc;

use dgx_gpu::sys::{self, CUdeviceptr};
use dgx_gpu::{Context, Event, HostBuffer, Stream};

use crate::{Error, Result};

/// Bytes of the engine's pinned ring: a pass's tokens and PLE descriptors at 16K rows
/// are 64 KB each, page-row updates are a few bytes.
const RING_BYTES: usize = 8 << 20;
const ALIGN: usize = 256;

pub struct Staging {
    ctx: Arc<Context>,
    ring: HostBuffer<u8>,
    /// Regions with a copy possibly still queued: (event after it, start, end).
    pending: VecDeque<(Event, usize, usize)>,
    spare: Vec<Event>,
    head: usize,
}

impl Staging {
    pub fn new(ctx: &Arc<Context>) -> Result<Self> {
        Self::with_bytes(ctx, RING_BYTES)
    }

    /// A ring of its own size, for uploads that would not leave room in the engine's.
    pub fn with_bytes(ctx: &Arc<Context>, bytes: usize) -> Result<Self> {
        Ok(Self { ctx: ctx.clone(), ring: HostBuffer::alloc_zeroed(ctx, bytes)?, pending: VecDeque::new(), spare: Vec::new(), head: 0 })
    }

    /// Whether an upload of `bytes` finds a free region now.
    pub fn has_room(&mut self, bytes: usize) -> bool {
        self.find(bytes).is_some()
    }

    /// A free region of `bytes`, at the head or wrapped to the start.
    fn find(&mut self, bytes: usize) -> Option<usize> {
        while self.pending.front().is_some_and(|(e, _, _)| e.query().unwrap_or(true)) {
            let (e, _, _) = self.pending.pop_front().unwrap();
            self.spare.push(e);
        }
        if self.pending.is_empty() {
            self.head = 0;
        }
        let free = |a: usize| a + bytes <= self.ring.len() && self.pending.iter().all(|&(_, s, e)| a + bytes <= s || a >= e);
        [self.head, 0].into_iter().find(|&a| free(a))
    }

    fn place(&mut self, bytes: usize) -> Result<usize> {
        let at = self.find(bytes).ok_or_else(|| Error::Other(format!("staging ring full ({} uploads queued)", self.pending.len())))?;
        self.head = (at + bytes).next_multiple_of(ALIGN);
        Ok(at)
    }

    /// Copies `src` to `dst` in stream order.
    pub fn upload<T: Copy>(&mut self, stream: &Stream, dst: CUdeviceptr, src: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        let at = self.place(bytes)?;
        let region = &mut self.ring.as_mut_slice()[at..at + bytes];
        // SAFETY: `src` is `bytes` bytes of plain data.
        region.copy_from_slice(unsafe { std::slice::from_raw_parts(src.as_ptr().cast(), bytes) });
        // SAFETY: the region is pinned and not rewritten until the event after the copy completes.
        let rc = unsafe { sys::cuMemcpyHtoDAsync_v2(dst, region.as_ptr().cast(), bytes, stream.raw()) };
        if rc != sys::CUresult::CUDA_SUCCESS {
            return Err(Error::Other(format!("staged upload: {rc:?}")));
        }
        let e = match self.spare.pop() {
            Some(e) => e,
            None => Event::new(&self.ctx)?,
        };
        e.record(stream)?;
        self.pending.push_back((e, at, at + bytes));
        Ok(())
    }
}
