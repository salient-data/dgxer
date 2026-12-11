//! `O_DIRECT` file I/O through io_uring: aligned reads and writes into pinned
//! memory, many in flight, completions tagged by the caller.

use std::fs::{File, OpenOptions};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use io_uring::{IoUring, opcode, types};

use crate::{Error, Result};

/// `O_DIRECT` alignment of file offsets, lengths and buffers.
pub const ALIGN: u64 = 4096;
/// Largest single request.
pub const MAX_REQUEST: u64 = 64 << 20;

pub fn open_direct_read(path: &Path) -> Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .map_err(|e| Error::Io(path.display().to_string(), e))
}

pub fn open_direct_write(path: &Path) -> Result<File> {
    OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .map_err(|e| Error::Io(path.display().to_string(), e))
}

/// Drops `file`'s pages from the page cache (no root needed for our own files).
pub fn drop_cached_pages(file: &File) {
    unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
}

pub fn align_down(x: u64) -> u64 {
    x & !(ALIGN - 1)
}

pub fn align_up(x: u64) -> u64 {
    x.next_multiple_of(ALIGN)
}

/// A completed request: its tag and the byte count (or -errno).
#[derive(Clone, Copy, Debug)]
pub struct Done {
    pub tag: u64,
    pub result: i32,
}

pub struct Ring {
    ring: IoUring,
    queued: u32,
    inflight: u32,
}

impl Ring {
    pub fn new(depth: u32) -> Result<Self> {
        let ring = IoUring::new(depth).map_err(|e| Error::Io("io_uring_setup".into(), e))?;
        Ok(Self { ring, queued: 0, inflight: 0 })
    }

    pub fn inflight(&self) -> u32 {
        self.inflight + self.queued
    }

    fn push(&mut self, e: io_uring::squeue::Entry) -> Result<()> {
        // SAFETY (caller of read/write): the buffer outlives the request.
        while unsafe { self.ring.submission().push(&e) }.is_err() {
            self.submit()?;
        }
        self.queued += 1;
        Ok(())
    }

    /// Queues a read of `len` bytes at file offset `off` into `buf`.
    ///
    /// # Safety
    /// `buf` must stay valid and untouched until the completion with `tag` is
    /// returned by [`wait`](Self::wait); offset, length and buffer must be
    /// [`ALIGN`]-aligned for `O_DIRECT`.
    pub unsafe fn read(&mut self, fd: RawFd, buf: *mut u8, len: u32, off: u64, tag: u64) -> Result<()> {
        self.push(opcode::Read::new(types::Fd(fd), buf, len).offset(off).build().user_data(tag))
    }

    /// Queues a write of `len` bytes from `buf` at file offset `off`.
    ///
    /// # Safety
    /// As for [`read`](Self::read).
    pub unsafe fn write(&mut self, fd: RawFd, buf: *const u8, len: u32, off: u64, tag: u64) -> Result<()> {
        self.push(opcode::Write::new(types::Fd(fd), buf, len).offset(off).build().user_data(tag))
    }

    pub fn submit(&mut self) -> Result<()> {
        if self.queued > 0 {
            let n = self.ring.submit().map_err(|e| Error::Io("io_uring_enter".into(), e))?;
            self.queued -= n as u32;
            self.inflight += n as u32;
        }
        Ok(())
    }

    /// Submits what is queued and waits for at least one completion.
    pub fn wait(&mut self) -> Result<Vec<Done>> {
        let want = if self.inflight() > 0 { 1 } else { 0 };
        let n = self.ring.submit_and_wait(want).map_err(|e| Error::Io("io_uring_enter".into(), e))?;
        self.queued -= (n as u32).min(self.queued);
        self.inflight += n as u32;
        let done: Vec<Done> = self.ring.completion().map(|c| Done { tag: c.user_data(), result: c.result() }).collect();
        self.inflight -= done.len() as u32;
        Ok(done)
    }
}
