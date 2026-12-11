//! The PLE reader: one pinned thread that owns the row cache, two io_uring
//! rings and the round table.
//!
//! - [`PleReader::prefetch`] starts reads for rows that will be needed soon
//!   (draft tokens, prompt rows), without publishing anything.
//! - [`PleReader::submit_round`] queues a round's rows (16 per token, token
//!   major). The reader starts their reads at once, and publishes the round
//!   in the [`RoundTable`] as soon as the GPU has consumed the previous one:
//!   each row's slot is written when the row is in the cache, followed by a
//!   release increment of the ready counter the round graph waits on.
//!
//! Misses are 4 KiB (8 KiB when a row straddles a page) `O_DIRECT` reads into
//! registered buffers on fixed files, spread over the rings, each with up to
//! `queue_depth` reads in flight.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use dgx_gpu::Context;
use io_uring::{IoUring, opcode, types};

use crate::cache::{DEFAULT_BYTES, RowCache, WAYS};
use crate::round::RoundTable;
use crate::table::{DirectBuf, PleTable, ROW_BYTES, TableError};

/// [`ReaderConfig::default`]'s values when their `DGX_PLE_*` variables are unset.
pub const DEFAULT_RINGS: usize = 2;
pub const DEFAULT_QUEUE_DEPTH: u32 = 256;
pub const DEFAULT_SQPOLL: bool = true;
pub const DEFAULT_SQPOLL_IDLE_MS: u32 = 1000;
/// X925 cores 17-18 (the spec's cluster 1): one SQPOLL thread per ring. Host-specific.
pub const DEFAULT_SQPOLL_CPUS: &str = "17,18";
/// X925 core 16 (the spec's cluster 1): the reader thread. Host-specific.
pub const DEFAULT_READER_CPU: &str = "16";
pub const DEFAULT_POLL_MS: u64 = 1;

/// A CPU-list setting (`DGX_PLE_SQPOLL_CPUS`): `none` (unpinned), or CPU numbers separated by commas. None if
/// the value is neither.
pub fn parse_cpu_list(v: &str) -> Option<Option<Vec<u32>>> {
    let v = v.trim();
    if v == "none" {
        return Some(None);
    }
    v.split(',').map(|c| c.trim().parse::<u32>().ok()).collect::<Option<Vec<u32>>>().map(Some)
}

/// A one-CPU setting (`DGX_PLE_READER_CPU`): `none` (unpinned) or a CPU number. None if the value is neither.
pub fn parse_cpu(v: &str) -> Option<Option<usize>> {
    let v = v.trim();
    if v == "none" {
        return Some(None);
    }
    v.parse::<usize>().ok().map(Some)
}

#[derive(Debug, Clone)]
pub struct ReaderConfig {
    /// Row cache size in bytes.
    pub cache_bytes: usize,
    /// Row cache ways per set (1 to 256).
    pub cache_ways: usize,
    pub rings: usize,
    /// Reads in flight per ring.
    pub queue_depth: u32,
    /// Kernel-side submission polling; the measured gain is small, but it
    /// keeps submissions free of system calls.
    pub sqpoll: bool,
    pub sqpoll_idle_ms: u32,
    /// CPUs for the rings' SQPOLL threads, one per ring. Unpinned SQPOLL
    /// threads raised the p99 decode read latency from 0.4 to 1.9 ms under
    /// a busy host.
    pub sqpoll_cpus: Option<Vec<u32>>,
    /// CPU the reader thread is pinned to.
    pub reader_cpu: Option<usize>,
    /// Most rows in one round (16 per token).
    pub max_round_rows: usize,
    /// Test hook: hold every completed read this long before it counts.
    pub read_delay: Duration,
    /// Test hook: fill the cache with this byte at start.
    pub poison: Option<u8>,
    /// Milliseconds an idle reader waits for a command before it checks its rings again (at least 1).
    pub poll_ms: u64,
}

impl Default for ReaderConfig {
    /// The `DEFAULT_*` values (cache: [`DEFAULT_BYTES`], [`WAYS`] ways), each overridden by its environment variable:
    /// `DGX_PLE_CACHE_BYTES`, `DGX_PLE_CACHE_WAYS`, `DGX_PLE_RINGS`, `DGX_PLE_QUEUE_DEPTH`, `DGX_PLE_SQPOLL`,
    /// `DGX_PLE_SQPOLL_IDLE_MS`, `DGX_PLE_SQPOLL_CPUS`, `DGX_PLE_READER_CPU`, `DGX_PLE_POLL_MS`.
    ///
    /// # Panics
    /// On a value that does not parse.
    fn default() -> Self {
        use dgx_model::{env_flag, env_setting};
        let text = |name: &str, d: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty()).unwrap_or_else(|| d.to_string());
        let cpus = text("DGX_PLE_SQPOLL_CPUS", DEFAULT_SQPOLL_CPUS);
        let cpu = text("DGX_PLE_READER_CPU", DEFAULT_READER_CPU);
        Self {
            cache_bytes: env_setting("DGX_PLE_CACHE_BYTES", DEFAULT_BYTES),
            cache_ways: env_setting("DGX_PLE_CACHE_WAYS", WAYS),
            rings: env_setting("DGX_PLE_RINGS", DEFAULT_RINGS),
            queue_depth: env_setting("DGX_PLE_QUEUE_DEPTH", DEFAULT_QUEUE_DEPTH),
            sqpoll: env_flag("DGX_PLE_SQPOLL", DEFAULT_SQPOLL),
            sqpoll_idle_ms: env_setting("DGX_PLE_SQPOLL_IDLE_MS", DEFAULT_SQPOLL_IDLE_MS),
            // X925 cores 16-18 (the spec's cluster 1): the reader, then one
            // SQPOLL thread per ring.
            sqpoll_cpus: parse_cpu_list(&cpus).unwrap_or_else(|| panic!("DGX_PLE_SQPOLL_CPUS={cpus:?}: expected none or CPU numbers separated by commas")),
            reader_cpu: parse_cpu(&cpu).unwrap_or_else(|| panic!("DGX_PLE_READER_CPU={cpu:?}: expected none or a CPU number")),
            max_round_rows: 8192 * 16,
            read_delay: Duration::ZERO,
            poison: None,
            poll_ms: env_setting("DGX_PLE_POLL_MS", DEFAULT_POLL_MS).max(1),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ReaderError {
    #[error(transparent)]
    Gpu(#[from] dgx_gpu::Error),
    #[error(transparent)]
    Table(#[from] TableError),
    #[error("io_uring: {0}")]
    Io(#[from] std::io::Error),
    #[error("read of row {row} returned {res} (wanted {len} bytes)")]
    Read { row: i64, res: i32, len: u32 },
    #[error("reader thread stopped")]
    Stopped,
}

#[derive(Debug, Default, Clone)]
pub struct ReaderStats {
    /// Row lookups at submission (prefetch or round), by outcome.
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub reads: u64,
    pub rounds: u64,
    /// Per round: microseconds from `submit_round` to the last row published.
    pub round_latency_us: Vec<f64>,
}

enum Cmd {
    Prefetch(Vec<i64>),
    Round { version: u32, rows: Vec<i64>, submitted: Instant },
    Stop,
}

pub struct PleReader {
    tx: Sender<Cmd>,
    thread: Option<JoinHandle<Result<(), ReaderError>>>,
    table: Arc<RoundTable>,
    cache_ptr: u64,
    cache_slots: usize,
    next_version: u32,
    stats: Arc<Mutex<ReaderStats>>,
}

impl PleReader {
    pub fn start(ctx: &Arc<Context>, ple: Arc<PleTable>, cfg: ReaderConfig) -> Result<Self, ReaderError> {
        let mut cache = RowCache::with_ways(ctx, cfg.cache_bytes, cfg.cache_ways)?;
        if let Some(b) = cfg.poison {
            cache.poison(b);
        }
        let table = Arc::new(RoundTable::new(ctx, cfg.max_round_rows)?);
        let (cache_ptr, cache_slots) = (cache.device_ptr(), cache.slots());
        let stats = Arc::new(Mutex::new(ReaderStats::default()));
        let rings = (0..cfg.rings).map(|i| Ring::new(&ple, &cfg, i)).collect::<Result<Vec<_>, _>>()?;
        let (tx, rx) = mpsc::channel();
        let mut w = Worker {
            ple,
            table: table.clone(),
            cache,
            rings,
            next_ring: 0,
            read_queue: VecDeque::new(),
            unplaced: Vec::new(),
            landed: VecDeque::new(),
            waiters: HashMap::new(),
            rounds: VecDeque::new(),
            active: None,
            last_published: 0,
            delay: cfg.read_delay,
            poll: Duration::from_millis(cfg.poll_ms),
            stats: stats.clone(),
            local: ReaderStats::default(),
        };
        let cpu = cfg.reader_cpu;
        let thread = std::thread::Builder::new().name("ple-reader".into()).spawn(move || {
            if let Some(cpu) = cpu {
                pin_to_cpu(cpu);
            }
            w.run(rx)
        })?;
        Ok(Self { tx, thread: Some(thread), table, cache_ptr, cache_slots, next_version: 1, stats })
    }

    /// Starts reading rows that a coming round will need.
    pub fn prefetch(&self, rows: Vec<i64>) -> Result<(), ReaderError> {
        self.tx.send(Cmd::Prefetch(rows)).map_err(|_| ReaderError::Stopped)
    }

    /// Queues a round's rows (16 per token, token-major) and returns its
    /// version. Rounds are published in submission order.
    pub fn submit_round(&mut self, rows: Vec<i64>) -> Result<u32, ReaderError> {
        assert!(rows.len() <= self.table.capacity());
        let version = self.next_version;
        self.next_version += 1;
        self.tx.send(Cmd::Round { version, rows, submitted: Instant::now() }).map_err(|_| ReaderError::Stopped)?;
        Ok(version)
    }

    pub fn table(&self) -> &RoundTable {
        &self.table
    }

    /// Device address of cache slot 0 (the `ple_gather` argument).
    pub fn cache_device_ptr(&self) -> u64 {
        self.cache_ptr
    }

    pub fn cache_slots(&self) -> usize {
        self.cache_slots
    }

    pub fn stats(&self) -> ReaderStats {
        self.stats.lock().unwrap().clone()
    }

    /// Stops the thread and returns its result.
    pub fn stop(mut self) -> Result<(), ReaderError> {
        self.shutdown()
    }

    fn shutdown(&mut self) -> Result<(), ReaderError> {
        let _ = self.tx.send(Cmd::Stop);
        match self.thread.take() {
            Some(t) => t.join().unwrap_or(Err(ReaderError::Stopped)),
            None => Ok(()),
        }
    }
}

impl Drop for PleReader {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

fn pin_to_cpu(cpu: usize) {
    // SAFETY: cpu_set_t is plain data; sched_setaffinity reads it.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set);
    }
}

/// One ring with its registered buffers.
struct Ring {
    ring: IoUring,
    bufs: *mut u8,
    layout: Layout,
    free: Vec<u16>,
    inflight: Vec<Option<Inflight>>,
}

#[derive(Clone, Copy)]
struct Inflight {
    row: i64,
    slot: u32,
    len: u32,
    in_page: u32,
}

// SAFETY: the buffers are owned by the ring and used only by the reader thread.
unsafe impl Send for Ring {}

impl Ring {
    fn new(ple: &PleTable, cfg: &ReaderConfig, i: usize) -> Result<Self, ReaderError> {
        let depth = cfg.queue_depth;
        let mut b = IoUring::builder();
        if cfg.sqpoll {
            b.setup_sqpoll(cfg.sqpoll_idle_ms);
            if let Some(cpus) = &cfg.sqpoll_cpus {
                b.setup_sqpoll_cpu(cpus[i % cpus.len()]);
            }
        } else {
            // Completions then need task work run by an enter; the flag tells
            // `submit` when one is due.
            b.setup_coop_taskrun().setup_taskrun_flag();
        }
        let ring = b.setup_cqsize(2 * depth).build(depth)?;
        let layout = Layout::from_size_align(depth as usize * DirectBuf::LEN, 4096).unwrap();
        // SAFETY: non-zero size.
        let bufs = unsafe { alloc_zeroed(layout) };
        assert!(!bufs.is_null());
        let iov: Vec<libc::iovec> = (0..depth as usize)
            .map(|k| libc::iovec {
                // SAFETY: inside the allocation.
                iov_base: unsafe { bufs.add(k * DirectBuf::LEN) }.cast(),
                iov_len: DirectBuf::LEN,
            })
            .collect();
        // SAFETY: the buffers stay allocated until the ring is dropped (Drop below).
        unsafe { ring.submitter().register_buffers(&iov)? };
        ring.submitter().register_files(&ple.direct_fds())?;
        Ok(Self {
            ring,
            bufs,
            layout,
            free: (0..depth as u16).rev().collect(),
            inflight: vec![None; depth as usize],
        })
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        let _ = self.ring.submitter().unregister_buffers();
        // SAFETY: allocated in `new` with this layout; the ring no longer uses it.
        unsafe { dealloc(self.bufs, self.layout) };
    }
}

struct Landed {
    at: Instant,
    slot: u32,
    bytes: [u8; ROW_BYTES],
}

struct Active {
    version: u32,
    n: usize,
    done: usize,
    submitted: Instant,
}

struct Round {
    version: u32,
    rows: Vec<i64>,
    submitted: Instant,
}

struct Worker {
    ple: Arc<PleTable>,
    table: Arc<RoundTable>,
    cache: RowCache,
    rings: Vec<Ring>,
    next_ring: usize,
    /// Reads waiting for a ring buffer: (row, slot).
    read_queue: VecDeque<(i64, u32)>,
    /// Rows with no evictable way yet: (row, pin version, entry of the
    /// published round or u32::MAX).
    unplaced: Vec<(i64, u32, u32)>,
    landed: VecDeque<Landed>,
    /// Entries of the published round waiting on a pending slot.
    waiters: HashMap<u32, Vec<u32>>,
    rounds: VecDeque<Round>,
    active: Option<Active>,
    last_published: u32,
    delay: Duration,
    /// How long an idle reader waits for a command before it checks its rings again ([`ReaderConfig::poll_ms`]).
    poll: Duration,
    stats: Arc<Mutex<ReaderStats>>,
    local: ReaderStats,
}

const NO_ENTRY: u32 = u32::MAX;

impl Worker {
    fn run(&mut self, rx: Receiver<Cmd>) -> Result<(), ReaderError> {
        loop {
            let idle = self.idle();
            let cmd = if idle {
                match rx.recv_timeout(self.poll) {
                    Ok(c) => Some(c),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => return Ok(()),
                }
            } else {
                match rx.try_recv() {
                    Ok(c) => Some(c),
                    Err(TryRecvError::Empty) => None,
                    Err(TryRecvError::Disconnected) => return Ok(()),
                }
            };
            match cmd {
                Some(Cmd::Stop) => return Ok(()),
                Some(Cmd::Prefetch(rows)) => {
                    for r in rows {
                        self.touch(r, 0, NO_ENTRY, true);
                    }
                }
                Some(Cmd::Round { version, rows, submitted }) => {
                    // Start the reads now. Only the next round to publish pins
                    // its rows: pins from rounds further out could fill a set
                    // and starve the rounds before them.
                    let pin = if version == self.last_published + 1 { version } else { 0 };
                    for &r in &rows {
                        self.touch(r, pin, NO_ENTRY, true);
                    }
                    self.rounds.push_back(Round { version, rows, submitted });
                }
                None => {}
            }
            self.try_publish();
            self.retry_unplaced();
            self.submit()?;
            self.reap()?;
            self.land();
            if !idle {
                std::hint::spin_loop();
            }
        }
    }

    fn idle(&self) -> bool {
        self.rounds.is_empty()
            && self.active.is_none()
            && self.read_queue.is_empty()
            && self.unplaced.is_empty()
            && self.landed.is_empty()
            && self.rings.iter().all(|r| r.free.len() == r.inflight.len())
    }

    /// Makes sure `row` is cached or being read, pinned by `version`. With an
    /// entry, publishes it now if the row is readable or when it lands.
    fn touch(&mut self, row: i64, version: u32, entry: u32, count: bool) {
        if let Some(slot) = self.cache.lookup(row, version) {
            if count {
                self.local.hits += 1;
            }
            if entry != NO_ENTRY {
                if self.cache.is_pending(slot) {
                    self.waiters.entry(slot).or_default().push(entry);
                } else {
                    self.publish(entry, slot);
                }
            }
            return;
        }
        if count {
            self.local.misses += 1;
        }
        match self.cache.allocate(row, version, self.table.consumed()) {
            Some(slot) => {
                self.read_queue.push_back((row, slot));
                if entry != NO_ENTRY {
                    self.waiters.entry(slot).or_default().push(entry);
                }
            }
            None => self.unplaced.push((row, version, entry)),
        }
    }

    fn retry_unplaced(&mut self) {
        if self.unplaced.is_empty() {
            return;
        }
        for (row, version, entry) in std::mem::take(&mut self.unplaced) {
            self.touch(row, version, entry, false);
        }
    }

    /// Publishes the next round once the GPU has consumed the previous one.
    fn try_publish(&mut self) {
        if self.active.is_some() || self.rounds.is_empty() || self.table.consumed() != self.last_published {
            return;
        }
        let r = self.rounds.pop_front().unwrap();
        self.table.begin(r.version, r.rows.len());
        self.last_published = r.version;
        self.active = Some(Active { version: r.version, n: r.rows.len(), done: 0, submitted: r.submitted });
        for (i, &row) in r.rows.iter().enumerate() {
            self.touch(row, r.version, i as u32, false);
        }
        self.finish_if_done();
    }

    fn publish(&mut self, entry: u32, slot: u32) {
        self.table.publish(entry as usize, slot);
        if let Some(a) = &mut self.active {
            a.done += 1;
        }
        self.finish_if_done();
    }

    fn finish_if_done(&mut self) {
        let Some(a) = &self.active else { return };
        if a.done < a.n {
            return;
        }
        let a = self.active.take().unwrap();
        debug_assert_eq!(a.version, self.last_published);
        self.table.complete();
        self.local.rounds += 1;
        self.local.round_latency_us.push(a.submitted.elapsed().as_secs_f64() * 1e6);
        self.local.evictions = self.cache.evictions;
        *self.stats.lock().unwrap() = self.local.clone();
    }

    fn submit(&mut self) -> Result<(), ReaderError> {
        if self.read_queue.is_empty() {
            return Ok(());
        }
        let n_rings = self.rings.len();
        let mut touched = vec![false; n_rings];
        while let Some(&(row, slot)) = self.read_queue.front() {
            // Round-robin over rings that have a free buffer.
            let Some(ri) = (0..n_rings).map(|k| (self.next_ring + k) % n_rings).find(|&k| !self.rings[k].free.is_empty())
            else {
                break;
            };
            self.next_ring = (ri + 1) % n_rings;
            let span = self.ple.direct_span(row as u64)?;
            let ring = &mut self.rings[ri];
            let b = ring.free.pop().unwrap();
            // SAFETY: buffer b is inside the registered allocation.
            let ptr = unsafe { ring.bufs.add(b as usize * DirectBuf::LEN) };
            let e = opcode::ReadFixed::new(types::Fixed(span.file as u32), ptr, span.len, b)
                .offset(span.start)
                .build()
                .user_data(b as u64);
            // SAFETY: the buffer stays valid and untouched until its completion.
            if unsafe { ring.ring.submission().push(&e) }.is_err() {
                ring.free.push(b);
                break;
            }
            ring.inflight[b as usize] = Some(Inflight { row, slot, len: span.len, in_page: span.in_page });
            touched[ri] = true;
            self.read_queue.pop_front();
            self.local.reads += 1;
        }
        for (ri, t) in touched.into_iter().enumerate() {
            if t {
                self.rings[ri].ring.submit()?;
            }
        }
        Ok(())
    }

    fn reap(&mut self) -> Result<(), ReaderError> {
        let now = Instant::now();
        for ring in &mut self.rings {
            if ring.free.len() == ring.inflight.len() {
                continue;
            }
            if !ring.ring.params().is_setup_sqpoll() {
                ring.ring.submit()?; // runs pending task work so completions post
            }
            for cqe in ring.ring.completion() {
                let b = cqe.user_data() as usize;
                let f = ring.inflight[b].take().expect("completion for an idle buffer");
                let res = cqe.result();
                if res < (f.in_page as i32 + ROW_BYTES as i32) {
                    return Err(ReaderError::Read { row: f.row, res, len: f.len });
                }
                let mut bytes = [0u8; ROW_BYTES];
                // SAFETY: the kernel wrote `res` bytes into buffer b.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ring.bufs.add(b * DirectBuf::LEN + f.in_page as usize),
                        bytes.as_mut_ptr(),
                        ROW_BYTES,
                    )
                };
                ring.free.push(b as u16);
                self.landed.push_back(Landed { at: now + self.delay, slot: f.slot, bytes });
            }
        }
        Ok(())
    }

    /// Moves landed rows into the cache and publishes the entries waiting on them.
    fn land(&mut self) {
        let now = Instant::now();
        while self.landed.front().is_some_and(|l| l.at <= now) {
            let l = self.landed.pop_front().unwrap();
            self.cache.fill(l.slot, &l.bytes);
            if let Some(entries) = self.waiters.remove(&l.slot) {
                for e in entries {
                    self.publish(e, l.slot);
                }
            }
        }
    }
}
