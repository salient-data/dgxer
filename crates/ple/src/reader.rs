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
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use dgx_gpu::Context;
use io_uring::{IoUring, opcode, types};

use crate::cache::{DEFAULT_BYTES, RowCache, WAYS};
use crate::latency::{LatHist, RawLat};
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
/// The default overflow reserve (at most): 262,144 slots = `pass_rows` (default 16,384) x 16 rows per token, the
/// most rows a prefill pass's PLE round holds at the default `pass_rows` (inferred from `pass_rows` and
/// `prefill_reserve`, not read in `prefill.rs`); decode rounds are at most 64 rows x 16. 32 MiB at 128-byte rows,
/// 40 MiB at 160, 64 MiB at 256. A round within it always fits (every row could overflow). A larger `pass_rows`
/// is covered statistically (a round needs only its rows beyond `ways` per set, about ten for 4M hashed rows at the
/// default geometry); exhaustion is an explicit reader failure, never a wait.
pub const DEFAULT_OVERFLOW_SLOTS: usize = 262_144;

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
    /// Overflow slots after the cache's sets (pinned host memory, one slot each): the reserve that lets a round
    /// with more distinct rows in one set than the set has ways still complete. None: `max_round_rows` capped at
    /// [`DEFAULT_OVERFLOW_SLOTS`]. A round that exhausts it fails the reader with `OverflowExhausted`.
    pub overflow_slots: Option<usize>,
    /// Test hook: hold every completed read this long before it counts.
    pub read_delay: Duration,
    /// Test hook: fill the cache with this byte at start.
    pub poison: Option<u8>,
    /// Milliseconds an idle reader waits for a command before it checks its rings again (at least 1).
    pub poll_ms: u64,
    /// Starts the stall supervisor ([`crate::stall`]) with this limit: a submitted round that makes no progress for
    /// this long sets the failure cell. None (the library default): no supervisor. The engine sets the
    /// `round_watchdog_long_s` allowance, so a legitimately long prefill pass is not a stall.
    pub stall: Option<Duration>,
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
            overflow_slots: None,
            read_delay: Duration::ZERO,
            poison: None,
            poll_ms: env_setting("DGX_PLE_POLL_MS", DEFAULT_POLL_MS).max(1),
            stall: None,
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
    /// The reader failed earlier (a read came back short, an I/O error, a stall the supervisor flagged, a panic):
    /// the reason, as the failure cell holds it. Every later submission returns it.
    #[error("PLE reader failed: {0}")]
    Failed(String),
    /// A published round needed more overflow slots than the reserve holds (more rows beyond the ways of their
    /// sets than `overflow_slots`): it could never complete, so the reader fails instead of waiting.
    #[error("PLE cache overflow reserve of {reserve} slots exhausted by round {version} (row {row}): raise ReaderConfig::overflow_slots")]
    OverflowExhausted { reserve: usize, version: u32, row: i64 },
    #[error("PLE cache geometry: {0}")]
    Geometry(String),
    #[error("a round of {rows} rows exceeds the round table's {capacity}")]
    RoundTooLarge { rows: usize, capacity: usize },
}

/// Why the reader stopped serving, set once: by the reader thread when it fails or panics, and by the stall
/// supervisor ([`crate::stall`]) when a round stops making progress. Shared (`Arc`) with whoever reports health,
/// so a failure shows without joining the reader thread or sending it a command.
#[derive(Debug, Default)]
pub struct ReaderFailure(std::sync::OnceLock<String>);

impl ReaderFailure {
    /// Records `why` unless a failure is already recorded (the first reason is the cause). True if this call set it.
    pub fn set(&self, why: impl Into<String>) -> bool {
        self.0.set(why.into()).is_ok()
    }

    pub fn get(&self) -> Option<&str> {
        self.0.get().map(String::as_str)
    }
}

#[derive(Debug, Default, Clone)]
pub struct ReaderStats {
    /// Row lookups at submission (prefetch or round), by outcome.
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Rows of a published round that found no way in their set and took an overflow slot.
    pub overflow_placed: u64,
    pub reads: u64,
    pub rounds: u64,
    /// Per round: microseconds from `submit_round` to the last row published, as a fixed-size histogram
    /// ([`LatHist`]: exact count, min, max and sum; quantiles within [`crate::latency::REL_ERR`]).
    pub latency: LatHist,
    /// Raw per-round latencies: empty unless [`PleReader::keep_latencies`] asked for them, then at most its cap.
    /// Filled by [`PleReader::stats`]; the published snapshot never holds them.
    pub round_latency_us: Vec<f64>,
}

impl ReaderStats {
    /// Heap and inline bytes this value holds; fixed unless raw samples were requested.
    pub fn retained_bytes(&self) -> usize {
        size_of::<Self>() + self.round_latency_us.capacity() * size_of::<f64>()
    }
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
    raw: Arc<Mutex<RawLat>>,
    /// Set by the reader thread when it fails or panics, and by the stall supervisor.
    failure: Arc<ReaderFailure>,
    /// The newest round version handed to [`submit_round`](Self::submit_round): the supervisor's "work is outstanding"
    /// is `submitted > consumed`.
    submitted: Arc<AtomicU32>,
    /// Stops the supervisor thread.
    stop_watch: Arc<AtomicBool>,
    watch: Option<JoinHandle<()>>,
}

/// What the reader thread needs besides its cache, table and row source.
pub(crate) struct WorkerParams {
    /// [`ReaderConfig::read_delay`].
    pub delay: Duration,
    /// [`ReaderConfig::poll_ms`] as a duration.
    pub poll: Duration,
    /// [`ReaderConfig::reader_cpu`].
    pub cpu: Option<usize>,
    /// [`ReaderConfig::stall`].
    pub stall: Option<Duration>,
}

impl PleReader {
    pub fn start(ctx: &Arc<Context>, ple: Arc<PleTable>, cfg: ReaderConfig) -> Result<Self, ReaderError> {
        if let Some(why) = crate::cache::geometry_error(cfg.cache_bytes, cfg.cache_ways, ple.format.slot_bytes()) {
            return Err(ReaderError::Geometry(why));
        }
        // Slots hold the table format's row (FP8 rows at Qwen4 are 128 bytes, BF16 256).
        let overflow = cfg.overflow_slots.unwrap_or(cfg.max_round_rows.min(DEFAULT_OVERFLOW_SLOTS));
        let mut cache = RowCache::with_overflow(ctx, cfg.cache_bytes, cfg.cache_ways, ple.format.slot_bytes(), overflow)?;
        if let Some(b) = cfg.poison {
            cache.poison(b);
        }
        let table = Arc::new(RoundTable::new(ctx, cfg.max_round_rows)?);
        let rings = (0..cfg.rings).map(|i| Ring::new(&ple, &cfg, i)).collect::<Result<Vec<_>, _>>()?;
        let source = UringSource { ple, rings, next_ring: 0 };
        let params = WorkerParams { delay: cfg.read_delay, poll: Duration::from_millis(cfg.poll_ms), cpu: cfg.reader_cpu, stall: cfg.stall };
        Self::start_with(cache, table, Box::new(source), params)
    }

    /// Starts the reader thread over `cache`, `table` and `source`: [`start`](Self::start) with the pinned buffers
    /// and the io_uring rings; the CPU tests pass `Vec`-backed storage and a fake source.
    pub(crate) fn start_with(cache: RowCache, table: Arc<RoundTable>, source: Box<dyn RowSource>, params: WorkerParams) -> Result<Self, ReaderError> {
        let (cache_ptr, cache_slots) = (cache.device_ptr(), cache.slots());
        let stats = Arc::new(Mutex::new(ReaderStats::default()));
        let raw = Arc::new(Mutex::new(RawLat::default()));
        let (tx, rx) = mpsc::channel();
        let mut w = Worker {
            table: table.clone(),
            cache,
            source,
            read_queue: VecDeque::new(),
            unplaced: Vec::new(),
            landed: VecDeque::new(),
            waiters: HashMap::new(),
            rounds: VecDeque::new(),
            active: None,
            last_published: 0,
            delay: params.delay,
            poll: params.poll,
            stats: stats.clone(),
            raw: raw.clone(),
            local: ReaderStats::default(),
            fatal: None,
            trace: crate::trace::ple_trace(),
            trace_last: crate::trace::PleDelta::default(),
        };
        let cpu = params.cpu;
        let failure = Arc::new(ReaderFailure::default());
        let fail = failure.clone();
        let thread = std::thread::Builder::new().name("ple-reader".into()).spawn(move || {
            if let Some(cpu) = cpu {
                pin_to_cpu(cpu);
            }
            // Whatever ends the thread other than a stop command is recorded before the thread returns, so a
            // submission that finds the channel closed also finds the reason.
            // A failed reader leaks its state (`mem::forget`): the row store is pinned host memory, and the GPU may
            // still wait on rows that will never land. Freeing it (cuMemFreeHost) takes the CUDA context lock and
            // waits for that device, which blocks every kernel launch, so the engine thread never reaches its own
            // failure check. The process exits after a failure anyway. A clean stop frees normally.
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| w.run(rx))) {
                Ok(r) => {
                    if let Err(e) = &r {
                        fail.set(e.to_string());
                        std::mem::forget(w);
                    }
                    r
                }
                Err(p) => {
                    let why = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned());
                    fail.set(format!("reader thread panicked: {}", why.unwrap_or_else(|| "unknown panic".into())));
                    std::mem::forget(w);
                    std::panic::resume_unwind(p)
                }
            }
        })?;
        let submitted = Arc::new(AtomicU32::new(0));
        let stop_watch = Arc::new(AtomicBool::new(false));
        let watch = match params.stall {
            Some(limit) => {
                let (t, s, f, st) = (table.clone(), submitted.clone(), failure.clone(), stop_watch.clone());
                Some(std::thread::Builder::new().name("ple-watch".into()).spawn(move || crate::stall::watch(&t, &s, &f, limit, &st))?)
            }
            None => None,
        };
        Ok(Self { tx, thread: Some(thread), table, cache_ptr, cache_slots, next_version: 1, stats, raw, failure, submitted, stop_watch, watch })
    }

    /// Why the reader is no longer serving, or None while it is.
    pub fn failed(&self) -> Option<String> {
        self.failure.get().map(str::to_string)
    }

    /// The failure cell, to share with whatever reports health.
    pub fn failure(&self) -> Arc<ReaderFailure> {
        self.failure.clone()
    }

    /// The error for a reader that is gone: its recorded failure, else a plain stop.
    fn gone(&self) -> ReaderError {
        match self.failure.get() {
            Some(why) => ReaderError::Failed(why.to_string()),
            None => ReaderError::Stopped,
        }
    }

    /// Starts reading rows that a coming round will need.
    pub fn prefetch(&self, rows: Vec<i64>) -> Result<(), ReaderError> {
        if self.failure.get().is_some() {
            return Err(self.gone());
        }
        self.tx.send(Cmd::Prefetch(rows)).map_err(|_| self.gone())
    }

    /// Queues a round's rows (16 per token, token-major) and returns its
    /// version. Rounds are published in submission order.
    ///
    /// # Errors
    /// [`ReaderError::Failed`] with the reason once the reader failed (also when the supervisor flagged a stall
    /// while the thread still runs), [`ReaderError::Stopped`] after a stop, [`ReaderError::RoundTooLarge`] for more
    /// rows than the round table holds.
    pub fn submit_round(&mut self, rows: Vec<i64>) -> Result<u32, ReaderError> {
        if self.failure.get().is_some() {
            return Err(self.gone());
        }
        if rows.len() > self.table.capacity() {
            return Err(ReaderError::RoundTooLarge { rows: rows.len(), capacity: self.table.capacity() });
        }
        let version = self.next_version;
        self.next_version += 1;
        self.tx.send(Cmd::Round { version, rows, submitted: Instant::now() }).map_err(|_| self.gone())?;
        self.submitted.store(version, Ordering::Release);
        Ok(version)
    }

    pub fn table(&self) -> &RoundTable {
        &self.table
    }

    /// The round table, shared: for the server's exit watch, which releases its device waits after a failure.
    pub fn table_arc(&self) -> Arc<RoundTable> {
        self.table.clone()
    }

    /// Device address of cache slot 0 (the `ple_gather` argument).
    pub fn cache_device_ptr(&self) -> u64 {
        self.cache_ptr
    }

    pub fn cache_slots(&self) -> usize {
        self.cache_slots
    }

    /// A snapshot: counters and the latency histogram, plus the raw samples if [`Self::keep_latencies`] is on.
    pub fn stats(&self) -> ReaderStats {
        let mut s = self.stats.lock().unwrap().clone();
        s.round_latency_us = self.raw.lock().unwrap().samples.clone();
        s
    }

    /// Diagnostics only: keeps the first `cap` rounds' raw latencies from now on (0: none, the default), for
    /// [`ReaderStats::round_latency_us`]. Call it before the rounds to be kept.
    pub fn keep_latencies(&self, cap: usize) {
        self.raw.lock().unwrap().cap = cap;
    }

    /// Stops the thread and returns its result.
    pub fn stop(mut self) -> Result<(), ReaderError> {
        self.shutdown()
    }

    fn shutdown(&mut self) -> Result<(), ReaderError> {
        self.stop_watch.store(true, Ordering::Release);
        if let Some(w) = self.watch.take() {
            w.thread().unpark();
            let _ = w.join();
        }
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

/// A completed read waiting for its hold-back ([`ReaderConfig::read_delay`]) to pass.
pub(crate) struct Landed {
    pub at: Instant,
    pub slot: u32,
    pub bytes: [u8; ROW_BYTES],
}

/// Where rows are read from: the reader thread's I/O seam. Production is [`UringSource`] (O_DIRECT reads over
/// io_uring); the CPU tests use a fake that returns generated bytes after a delay, or a short read.
pub(crate) trait RowSource: Send {
    /// Starts reads for the front of `queue` (row, slot) while the source has room; returns how many started.
    fn submit(&mut self, queue: &mut VecDeque<(i64, u32)>) -> Result<u64, ReaderError>;
    /// Moves finished reads to `landed`, each held back until `now + delay`.
    fn reap(&mut self, landed: &mut VecDeque<Landed>, now: Instant, delay: Duration) -> Result<(), ReaderError>;
    /// No read is in flight.
    fn idle(&self) -> bool;
}

/// The production source: `PleTable::direct_span` reads on fixed files, spread over the rings.
struct UringSource {
    ple: Arc<PleTable>,
    rings: Vec<Ring>,
    next_ring: usize,
}

impl RowSource for UringSource {
    fn submit(&mut self, queue: &mut VecDeque<(i64, u32)>) -> Result<u64, ReaderError> {
        let mut started = 0;
        if queue.is_empty() {
            return Ok(started);
        }
        let n_rings = self.rings.len();
        let mut touched = vec![false; n_rings];
        while let Some(&(row, slot)) = queue.front() {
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
            queue.pop_front();
            started += 1;
        }
        for (ri, t) in touched.into_iter().enumerate() {
            if t {
                self.rings[ri].ring.submit()?;
            }
        }
        Ok(started)
    }

    fn reap(&mut self, landed: &mut VecDeque<Landed>, now: Instant, delay: Duration) -> Result<(), ReaderError> {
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
                let slot_bytes = self.ple.format.slot_bytes();
                if res < (f.in_page as i32 + slot_bytes as i32) {
                    return Err(ReaderError::Read { row: f.row, res, len: f.len });
                }
                let mut bytes = [0u8; ROW_BYTES];
                // SAFETY: the kernel wrote `res` >= in_page + slot_bytes bytes into buffer b; slot_bytes <= ROW_BYTES.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ring.bufs.add(b * DirectBuf::LEN + f.in_page as usize),
                        bytes.as_mut_ptr(),
                        slot_bytes,
                    )
                };
                ring.free.push(b as u16);
                landed.push_back(Landed { at: now + delay, slot: f.slot, bytes });
            }
        }
        Ok(())
    }

    fn idle(&self) -> bool {
        self.rings.iter().all(|r| r.free.len() == r.inflight.len())
    }
}

struct Active {
    version: u32,
    n: usize,
    done: usize,
    submitted: Instant,
    /// When publication began (DGX_PLE_TRACE only).
    begun: Option<Instant>,
}

struct Round {
    version: u32,
    rows: Vec<i64>,
    submitted: Instant,
}

struct Worker {
    table: Arc<RoundTable>,
    cache: RowCache,
    source: Box<dyn RowSource>,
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
    raw: Arc<Mutex<RawLat>>,
    local: ReaderStats,
    /// An error found inside placement, returned by `run` at the end of the iteration.
    fatal: Option<ReaderError>,
    /// DGX_PLE_TRACE: a `[ple]` line per completed round ([`crate::trace::ple_line`]).
    trace: bool,
    /// The cumulative counts at the previous `[ple]` line.
    trace_last: crate::trace::PleDelta,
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
            if let Some(e) = self.fatal.take() {
                return Err(e);
            }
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
            && self.source.idle()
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
        let consumed = self.table.consumed();
        let mut slot = self.cache.allocate(row, version, consumed);
        if slot.is_none() && entry != NO_ENTRY {
            // Every way of the row's set is busy, and the row belongs to the round being published (a hint, with
            // no entry, never takes one: only the published round may use the overflow region, which bounds it).
            // Waiting for a way would never end when the busy ways are pinned by this same round.
            slot = self.cache.allocate_overflow(row, version, consumed);
        }
        match slot {
            Some(slot) => {
                self.read_queue.push_back((row, slot));
                if entry != NO_ENTRY {
                    self.waiters.entry(slot).or_default().push(entry);
                }
            }
            None if entry != NO_ENTRY && self.fatal.is_none() && self.cache.overflow_slots() > 0 => {
                // A round row with neither a way nor an overflow slot: the round cannot complete.
                self.fatal = Some(ReaderError::OverflowExhausted { reserve: self.cache.overflow_slots(), version, row });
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
        let begun = self.trace.then(Instant::now);
        self.active = Some(Active { version: r.version, n: r.rows.len(), done: 0, submitted: r.submitted, begun });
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
        let us = a.submitted.elapsed().as_secs_f64() * 1e6;
        self.local.latency.record(us);
        self.raw.lock().unwrap().push(us);
        self.local.evictions = self.cache.evictions;
        self.local.overflow_placed = self.cache.overflow_placed;
        *self.stats.lock().unwrap() = self.local.clone();
        if let Some(begun) = a.begun {
            let now = Instant::now();
            let l = &self.local;
            let cur = crate::trace::PleDelta { hits: l.hits, misses: l.misses, reads: l.reads, evictions: l.evictions, overflow: l.overflow_placed };
            let p = self.trace_last;
            let d = crate::trace::PleDelta {
                hits: cur.hits - p.hits,
                misses: cur.misses - p.misses,
                reads: cur.reads - p.reads,
                evictions: cur.evictions - p.evictions,
                overflow: cur.overflow - p.overflow,
            };
            self.trace_last = cur;
            let queued = begun.saturating_duration_since(a.submitted).as_secs_f64() * 1e6;
            let read = now.saturating_duration_since(begun).as_secs_f64() * 1e6;
            eprintln!("{}", crate::trace::ple_line(a.version, a.n, crate::trace::ms_at(now), queued, read, us, d));
        }
    }

    fn submit(&mut self) -> Result<(), ReaderError> {
        if self.read_queue.is_empty() {
            return Ok(());
        }
        self.local.reads += self.source.submit(&mut self.read_queue)?;
        Ok(())
    }

    fn reap(&mut self) -> Result<(), ReaderError> {
        self.source.reap(&mut self.landed, Instant::now(), self.delay)
    }

    /// Moves landed rows into the cache and publishes the entries waiting on them.
    fn land(&mut self) {
        let now = Instant::now();
        while self.landed.front().is_some_and(|l| l.at <= now) {
            let l = self.landed.pop_front().unwrap();
            let slot_bytes = self.cache.slot_bytes();
            self.cache.fill(l.slot, &l.bytes[..slot_bytes]);
            if let Some(entries) = self.waiters.remove(&l.slot) {
                for e in entries {
                    self.publish(e, l.slot);
                }
            }
        }
    }
}
