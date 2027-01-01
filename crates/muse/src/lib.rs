//! The engine of Muse Glimmer 1.5: a dense model of 52 layers, three window-attention layers and one global layer in
//! turn, with NVFP4 weights.
//!
//! It has the names and signatures of `dgx_engine` that the server uses, so the server's worker compiles against either;
//! `DGX_MODEL` decides (`dgx-serving`'s `build.rs`). What knows no layer of a model comes from `dgx_engine` itself. The
//! rest is this crate's own.
//!
//! The engine reads prompts and decodes with a drafter or without one: all sessions together in shared rounds ([`round_forward`]), or one session alone
//! ([`Engine::step`]). The global layers have the scheduler's pages. The window layers have a small pool of their own ([`window`]), which the scheduler does
//! not know. Pictures are not built yet; their calls answer with an error.
//!
//! The crate is empty in a build for another model (`build.rs`).

#![cfg(dgx_muse)]

mod cache;
pub mod draft;
pub mod forward;
pub mod load;
pub mod pack;
#[cfg(test)]
mod pages_model;
pub mod prompt;
pub mod round_forward;
pub mod rows;
pub mod size;
pub mod sight;
mod table;
pub mod vision;
pub mod vision_weights;
pub mod window;

use std::sync::Arc;
use std::time::Duration;

use dgx_engine::staging::Staging;
use dgx_gpu::{Context, DeviceBuffer, Event, Function, HostBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::{KernelModule, muse as k};
use dgx_loader::Weights;

use crate::cache::{GLOBAL, Pass, Tables, WINDOWED, is_window, place};
use crate::draft::Drafting;
use crate::forward::{Forward, PAGE_BYTES, Plan, zeros};
use crate::prompt::Prompt;
use crate::rows::{Seq, pieces};
use crate::window::{Change, Pool, low};

pub use dgx_engine::{
    Error, LM_TOPK, Options, PAGE, PREFILL_SELECT_ROWS, PROCESS_BYTES, PrefillCursor, Result, SNAP_EVERY, StepOut, Working, copy_index, media, pf_topk_from, pool_bytes, rope, snap_boundaries,
    working,
};
pub use table::NoTable;

/// Width of a logits row.
pub const VOCAB: usize = dgx_shapes::PADDED_VOCAB;

pub(crate) fn unbuilt<T>(what: &str) -> Result<T> {
    Err(Error::Other(format!("Muse Glimmer: {what} is not built yet")))
}

/// Room for uploads of `bytes` in the ring. Where it is full, the host waits for the stream. That always ends: nothing on a Muse stream waits for the
/// host, unlike the Qwen models' rounds, which wait for their table's rows.
pub(crate) fn make_room(ring: &mut Staging, s: &Stream, bytes: usize) -> Result<()> {
    if !ring.has_room(bytes) {
        s.synchronize()?;
    }
    Ok(())
}

/// The options that this engine refuses. [`Engine::new`] asks here, for the server too; a test program can ask before it needs a GPU.
pub fn check_options(opts: &Options) -> Result<()> {
    if opts.kv_fp8 {
        return Err(Error::Other("Muse Glimmer keeps its keys and values in BF16: start with kv_bf16 = true".into()));
    }
    Ok(())
}

/// The place of the Qwen models' drafter state. Muse Glimmer's stands in the engine itself ([`draft::Rings`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct DraftContext;

/// What [`Engine::debug_blocks`] gives: 15 drafts of each block, their 16 candidates with the values in BF16, and the selector's vectors, `[..][256]` BF16.
#[derive(Clone, Debug, PartialEq)]
pub struct Drafted {
    pub drafts: Vec<i32>,
    pub top: Vec<i32>,
    pub value: Vec<u16>,
    pub place: Vec<u16>,
}

/// Read by [`Engine::new`]. `1`: prompts go through the decode kernels, 64 rows at a time. For tests: slow, and no other session runs meanwhile.
pub const DECODE_PROMPTS: &str = "DGX_MUSE_DECODE_PROMPTS";
/// Read by [`Engine::new`]. `1`: a window page that comes back is filled with NaN and is the next one to go out. For tests: a page that is given back too
/// early then shows at once.
pub const STRICT_PAGES: &str = "DGX_MUSE_STRICT_PAGES";

/// For the test programs: a page of the cache by who has it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// The page that belongs to nobody.
    Nobody,
    /// A page of the scheduler, by its number. Global layers only.
    Page(u32),
    /// The page of a row of the session on this lane.
    Lane(usize, usize),
    /// The page of a row of this snapshot. Window layers only: the scheduler keeps the pages of the others.
    Snapshot(usize, usize),
}

const _: () = assert!(LM_TOPK == k::TOP);

pub struct Engine {
    pub ctx: Arc<Context>,
    pub module: Arc<Module>,
    pub kernels: &'static KernelModule,
    pub stream: Stream,
    pub weights: Weights,
    /// The place of the Qwen models' table of n-gram rows.
    pub ple: NoTable,
    /// Tokens so far in the session of [`Engine::lane`].
    pub pos: usize,
    pub lane: usize,
    opts: Options,
    plan: Plan,
    /// The 13 global layers, `[13][pages + 1][2][64][K 128 | V 128]` BF16. The page in front belongs to nobody ([`rows::NO_PAGE`]).
    kv: DeviceBuffer<u16>,
    /// The 39 window layers, in the same form with the pages of `window`.
    window_kv: DeviceBuffer<u16>,
    /// The host's page table of the global layers. A prompt pass and a single step take a copy of their sessions' rows with them.
    tables: Tables,
    /// The same for the window layers.
    window_tables: Tables,
    /// Who holds which page of `window_kv`. Whatever it says is carried out at once, in stream order ([`Engine::carry_out`]).
    pub(crate) window: Pool,
    strict_pages: bool,
    /// For each lane: how often it was reset.
    sessions: Vec<u64>,
    /// Both tables on the device, `[2][lanes][width]`, for the captured rounds. They change in stream order, behind the rounds that are queued.
    table: DeviceBuffer<i32>,
    ring: Staging,
    /// None: the engine was loaded without pictures.
    sight: Option<sight::Store>,
    decode: Forward,
    /// Made by [`Engine::prefill_reserve`].
    prompt: Option<Prompt>,
    pass: Option<Pass>,
    decode_prompts: bool,
    /// None: the server runs without drafts.
    pub(crate) drafter: Option<Drafting>,
    sync_ev: Event,
    nonfinite_scan: Function,
    /// Two for each lane, as the worker counts them: a finished turn's, then a prompt end's.
    checks: Vec<Check>,
}

/// One check of cached rows under way: its lists of places and its answer, in host memory that the kernel reads and writes.
struct Check {
    /// For the global layers and then for the window layers: the whole pages of every layer, and behind them the rows of the partly filled last page.
    regions: HostBuffer<u32>,
    flag: HostBuffer<u32>,
    done: Event,
}

impl Engine {
    pub fn new(ctx: Arc<Context>, module: Arc<Module>, weights: Weights, opts: Options) -> Result<Self> {
        check_options(&opts)?;
        let kernels = dgx_kernels::loaded(module.image(), false, opts.max_ctx).map_err(Error::Other)?;
        let lanes = opts.lanes.max(1);
        let width = opts.max_ctx.div_ceil(PAGE) + 1;
        let pages = opts.kv_pages.unwrap_or(lanes * width);
        let stream = Stream::new(&ctx)?;
        // Zeros: a page is read only up to its session's last row, and what an old session left there is finite too.
        let kv = zeros(&ctx, GLOBAL * (pages + 1) * PAGE_BYTES / 2)?;
        let window_pages = size::window_pages(&opts);
        let window_kv = zeros(&ctx, WINDOWED * (window_pages + 1) * PAGE_BYTES / 2)?;
        let (global, windowed) = (kv.device_ptr(), window_kv.device_ptr());
        let plan = Plan::of(&weights, |l| {
            let (base, stride) = if is_window(l) { (windowed, window_pages + 1) } else { (global, pages + 1) };
            base + (place(l) * stride * PAGE_BYTES) as u64
        })?;
        let mut decode = Forward::new(&ctx, &module, lanes, width)?;
        decode.real_vocab = opts.real_vocab;
        let decode_prompts = std::env::var(DECODE_PROMPTS).is_ok_and(|v| v == "1");
        if decode_prompts {
            eprintln!("dgx-muse: prompts go through the decode kernels ({DECODE_PROMPTS}=1): for tests, slow");
        }
        let strict_pages = std::env::var(STRICT_PAGES).is_ok_and(|v| v == "1");
        if strict_pages {
            eprintln!("dgx-muse: window pages that come back are filled with NaN ({STRICT_PAGES}=1): for tests, slow");
        }
        let sync_ev = Event::new(&ctx)?;
        let (tables, window_tables) = (Tables::new(lanes, width, pages), Tables::new(lanes, width, window_pages));
        let window = Pool::new(lanes, opts.snapshots, window_pages, strict_pages);
        // Zeros: every entry names the page of nobody, as in the host's tables.
        const { assert!(rows::NO_PAGE == 0 && window::NOBODY == 0) };
        let table = zeros(&ctx, 2 * lanes * width)?;
        let ring = Staging::new(&ctx)?;
        let sight = opts.vision.then(|| sight::Store::new(&ctx, opts.max_ctx, lanes)).transpose()?;
        let nonfinite_scan = module.function(dgx_kernels::names::NONFINITE_SCAN)?;
        // A session's pages in the global layers, and every snapshot's in the window layers.
        let places = cache::most_places(width, GLOBAL) + opts.snapshots * cache::most_places(window::span(window::BEFORE), WINDOWED);
        let checks = (0..2 * lanes)
            .map(|_| Ok(Check { regions: HostBuffer::alloc_zeroed(&ctx, places)?, flag: HostBuffer::alloc_zeroed(&ctx, 1)?, done: Event::new(&ctx)? }))
            .collect::<Result<_>>()?;
        Ok(Engine {
            ctx,
            module,
            kernels,
            stream,
            weights,
            ple: NoTable::default(),
            pos: 0,
            lane: 0,
            opts,
            plan,
            kv,
            window_kv,
            tables,
            window_tables,
            window,
            strict_pages,
            sessions: vec![0; lanes],
            table,
            ring,
            sight,
            decode,
            prompt: None,
            pass: None,
            decode_prompts,
            drafter: None,
            sync_ev,
            nonfinite_scan,
            checks,
        })
    }

    /// A lane's row of a page table on the device: of the window layers' or of the global layers'.
    pub(crate) fn table_row(&self, window: bool, lane: usize) -> u64 {
        self.table.device_ptr() + (4 * (usize::from(window) * self.lanes() + lane) * self.tables.width()) as u64
    }

    /// How often the lane was reset: another number is another session.
    pub(crate) fn session(&self, lane: usize) -> u64 {
        self.sessions[lane]
    }

    /// Does what the window pool has decided, in stream order: the copy of a page, then the entries on the host and on the device, then the strict mode's
    /// NaN. `lane`: whose entries they are; a snapshot's change has none.
    fn carry_out(&mut self, lane: usize, c: &Change) -> Result<()> {
        if let Some((from, to)) = c.copy {
            let at = |l: usize, page: u32| self.window_kv.device_ptr() + ((l * (self.window_tables.pages() + 1) + page as usize) * PAGE_BYTES) as u64;
            for l in 0..WINDOWED {
                self.copy_page(at(l, from), at(l, to))?;
            }
        }
        let (start, n) = self.window_tables.put(lane, &c.entries)?;
        if n > 0 {
            make_room(&mut self.ring, &self.stream, 4 * n)?;
            let at = self.table_row(true, lane) + 4 * start as u64;
            self.ring.upload(&self.stream, at, &self.window_tables.row(lane)[start..][..n])?;
        }
        if self.strict_pages {
            for (l, page) in (0..WINDOWED).flat_map(|l| c.freed.iter().map(move |p| (l, *p))) {
                let at = self.window_kv.device_ptr() + ((l * (self.window_tables.pages() + 1) + page as usize) * PAGE_BYTES) as u64;
                self.fill(at, 0xff, PAGE_BYTES)?;
            }
        }
        Ok(())
    }

    fn copy_page(&self, from: u64, to: u64) -> Result<()> {
        // SAFETY: the callers give two different pages of one cache, which lives as long as `self`.
        let r = unsafe { dgx_gpu::sys::cuMemcpyDtoDAsync_v2(to, from, PAGE_BYTES, self.stream.raw()) };
        if r != dgx_gpu::sys::CUresult::CUDA_SUCCESS {
            return Err(Error::Other(format!("copy of a page: {r:?}")));
        }
        Ok(())
    }

    fn fill(&self, at: u64, byte: u8, bytes: usize) -> Result<()> {
        // SAFETY: the callers give a range inside one page of a cache, which lives as long as `self`.
        let r = unsafe { dgx_gpu::sys::cuMemsetD8Async(at, byte, bytes, self.stream.raw()) };
        if r != dgx_gpu::sys::CUresult::CUDA_SUCCESS {
            return Err(Error::Other(format!("fill of a page: {r:?}")));
        }
        Ok(())
    }

    /// Pages of the window layers for the lane's next `rows` rows, as far as its table goes.
    pub(crate) fn window_ahead(&mut self, lane: usize, rows: usize) -> Result<()> {
        let to = (self.window.len(lane) + rows).min(self.tables.width() * PAGE);
        let c = self.window.give(lane, to)?;
        self.carry_out(lane, &c)
    }

    /// The lane's session has `len` rows with valid keys now. Window pages that no later row sees go back.
    pub(crate) fn window_advance(&mut self, lane: usize, len: usize) -> Result<()> {
        let c = self.window.advance(lane, len);
        self.carry_out(lane, &c)
    }

    /// The window pages for a launch of `seq` on this lane. The session's rows have to end where `seq` begins.
    fn window_open(&mut self, lane: usize, seq: Seq) -> Result<()> {
        if self.window.len(lane) != seq.pos {
            return Err(Error::Other(format!("rows from position {} on lane {lane}, whose window pages hold {} rows", seq.pos, self.window.len(lane))));
        }
        self.window_ahead(lane, seq.rows)?;
        self.window_tables.check_from(lane, low(seq.pos), seq, self.opts.max_ctx)
    }

    /// For the test programs: who holds which window page.
    pub fn debug_window(&self) -> &Pool {
        &self.window
    }

    /// From now on the engine keeps what the drafter needs, and its rounds can draft. `weights`: the drafter's packed file. Before any session starts.
    pub fn set_drafter(&mut self, weights: Weights) -> Result<()> {
        let d = Drafting::new(&self.ctx, &self.module, weights, self.lanes(), self.snapshots())?;
        self.decode.taps = Some(draft::Taps::new(&self.ctx, &self.module, k::GEMV_ROWS)?);
        if let Some(p) = &mut self.prompt {
            p.taps = Some(draft::Taps::new(&self.ctx, &self.module, p.most())?);
        }
        self.drafter = Some(d);
        Ok(())
    }

    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    pub fn options(&self) -> &Options {
        &self.opts
    }

    pub fn lanes(&self) -> usize {
        self.opts.lanes.max(1)
    }

    pub fn snapshots(&self) -> usize {
        self.opts.snapshots
    }

    /// Pages in the scheduler's pool, and the most of one lane. It does not know the window layers' pool.
    pub fn kv_pages(&self) -> (usize, usize) {
        (self.tables.pages(), self.tables.width())
    }

    pub fn layer_count(&self) -> usize {
        dgx_shapes::LAYERS
    }

    /// Whether the time of a prompt layer grows with the position, which is true of the global layers.
    pub fn layer_is_qsa(&self, l: usize) -> bool {
        l % 4 == 3
    }

    pub fn table_layer(&self) -> Option<usize> {
        None
    }

    pub fn stream_event(&self) -> Result<Event> {
        let e = Event::new(&self.ctx)?;
        e.record(&self.stream)?;
        Ok(e)
    }

    /// Starts a new session on the current lane. Its state is its pages, so it is enough that the lane has none.
    pub fn reset(&mut self) -> Result<()> {
        use dgx_gpu::sys::{CUresult::CUDA_SUCCESS, cuMemsetD32Async};
        // An open pass ends first: its sessions give back the window pages that they got for it.
        self.prefill_abort()?;
        self.tables.clear(self.lane);
        let width = self.tables.width();
        // SAFETY: the lane's own row of `table`, which lives as long as `self`; `clear` has refused a lane that does not exist.
        let r = unsafe { cuMemsetD32Async(self.table_row(false, self.lane), rows::NO_PAGE, width, self.stream.raw()) };
        if r != CUDA_SUCCESS {
            return Err(Error::Other(format!("clearing a lane's pages: {r:?}")));
        }
        if let Some(d) = &self.drafter {
            d.rings.clear(&self.stream, self.lane)?;
        }
        // From here on no round's word about the old session counts.
        self.sessions[self.lane] += 1;
        let c = self.window.reset(self.lane);
        self.carry_out(self.lane, &c)?;
        self.pos = 0;
        Ok(())
    }

    /// Nothing to do: a session has no state that lags behind its rows. Rows behind its length are written again.
    pub fn fold_lane(&mut self, lane: usize, _replay: u32) -> Result<()> {
        assert!(lane < self.lanes());
        Ok(())
    }

    /// Entries `start..` of the lane's row of the global layers' page table, on the host and on the device. A round that is queued already does not see them.
    pub fn set_page_row(&mut self, lane: usize, start: usize, pages: &[u32]) -> Result<()> {
        self.tables.set(lane, start, pages)?;
        make_room(&mut self.ring, &self.stream, 4 * pages.len())?;
        let at = self.table_row(false, lane) + 4 * start as u64;
        self.ring.upload(&self.stream, at, &self.tables.row(lane)[start..][..pages.len()])
    }

    /// For the test programs: a lane's row of one of the two tables on the device alone, in stream order. The host's list keeps what it has.
    pub fn debug_put_row(&mut self, window: bool, lane: usize, row: &[i32]) -> Result<()> {
        let width = self.tables.width();
        assert!(lane < self.lanes() && row.len() == width, "{} entries for lane {lane}", row.len());
        make_room(&mut self.ring, &self.stream, 4 * width)?;
        let at = self.table_row(window, lane);
        self.ring.upload(&self.stream, at, row)
    }

    /// For the test programs: both page tables as the device has them, then as the host has them, `[global, window][lanes][width]` each. Waits for the stream.
    pub fn debug_tables(&self) -> Result<(Vec<i32>, Vec<i32>)> {
        self.stream.synchronize()?;
        let lanes = (0..self.lanes()).collect::<Vec<_>>();
        Ok((self.table.to_vec()?, [self.tables.rows(&lanes), self.window_tables.rows(&lanes)].concat()))
    }

    /// Copies a page of the scheduler in every global layer, in stream order: for the last, partly filled page of a cached turn. The window layers' last page is
    /// copied by [`Engine::restore_snapshot`].
    pub fn copy_kv_page(&self, src: u32, dst: u32) -> Result<()> {
        assert!(src != dst && (src.max(dst) as usize) < self.tables.pages(), "page {src} to page {dst} of {}", self.tables.pages());
        for l in 0..GLOBAL {
            let at = |page: u32| self.kv.device_ptr() + ((l * (self.tables.pages() + 1) + page as usize + 1) * PAGE_BYTES) as u64;
            self.copy_page(at(src), at(dst))?;
        }
        Ok(())
    }

    /// What the lane's next row needs beside the scheduler's pages: the snapshot holds the session's window pages, and takes a copy of its ring of the drafter.
    pub fn save_snapshot(&mut self, lane: usize, snap: usize) -> Result<()> {
        assert!(lane < self.lanes() && snap < self.snapshots());
        let len = self.window.len(lane);
        let c = if len > 0 { self.window.save(snap, lane, len) } else { self.window.forget(snap) };
        self.carry_out(lane, &c)?;
        self.drafter.as_ref().map_or(Ok(()), |d| d.rings.save(&self.stream, lane, snap))
    }

    /// The lane was reset and has no rows yet.
    pub fn restore_snapshot(&mut self, snap: usize, lane: usize) -> Result<()> {
        assert!(lane < self.lanes() && snap < self.snapshots());
        if self.window.snapshot(snap).1 > 0 {
            let c = self.window.restore(lane, snap)?;
            self.carry_out(lane, &c)?;
        }
        self.drafter.as_ref().map_or(Ok(()), |d| d.rings.restore(&self.stream, snap, lane))
    }

    /// The Qwen models hash a prompt's last tokens for their table; Muse Glimmer has none.
    pub fn set_ple_prefix(&mut self, _lane: usize, _prefix: &[u32]) {}

    /// Whether every value of a session's first `rows` rows is finite in the global layers, and every value that these snapshots hold in the window layers.
    /// Waits for the stream. `pages` are the session's, in order; what stands behind the last row, an old session's rows or pages kept ready, is not read. The
    /// drafter's rings are not looked at.
    pub fn cached_state_finite(&mut self, pages: &[u32], rows: usize, snaps: &[usize]) -> Result<bool> {
        // The stream may still hold an older check of this slot; after it, the slot is free.
        self.stream.synchronize()?;
        if !self.cached_state_check_start(0, pages, rows, snaps)? {
            return Err(Error::Other("the check of the cache is busy on an idle stream".into()));
        }
        self.stream.synchronize()?;
        self.cached_state_check_poll(0)?.ok_or_else(|| Error::Other("the check of the cache has not ended on an idle stream".into()))
    }

    /// [`Engine::cached_state_finite`] without waiting, in one of the slots. False: the slot's last check still runs, and nothing was started.
    pub fn cached_state_check_start(&mut self, slot: usize, pages: &[u32], rows: usize, snaps: &[usize]) -> Result<bool> {
        assert!(snaps.iter().all(|s| *s < self.snapshots()), "snapshots {snaps:?} of {}", self.snapshots());
        let [whole, part] = self.tables.regions(pages, rows, GLOBAL)?;
        let [mut held, mut held_part] = [Vec::new(), Vec::new()];
        for &s in snaps {
            // From the first row of its first page on: what stands there before the window is an older row of the same session.
            let (first, len, pages) = self.window.snapshot(s);
            let [whole, part] = cache::places(pages, len - first, WINDOWED, self.window_tables.pages() + 1);
            held.extend(whole);
            held_part.extend(part);
        }
        let check = &mut self.checks[slot];
        if !check.done.query()? {
            return Ok(false);
        }
        let list = check.regions.as_mut_slice();
        let (global, windowed) = (self.kv.device_ptr(), self.window_kv.device_ptr());
        let (mut first, mut launches) = (0, Vec::new());
        for (base, places, bytes) in [(global, &whole, PAGE_BYTES), (global, &part, cache::ROW_BYTES), (windowed, &held, PAGE_BYTES), (windowed, &held_part, cache::ROW_BYTES)] {
            if places.is_empty() {
                continue;
            }
            list[first..][..places.len()].copy_from_slice(places);
            launches.push((base, first, places.len(), bytes));
            first += places.len();
        }
        check.flag.as_mut_slice()[0] = 0;
        // The host's writes arrive before the launch reads them.
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        for (base, first, n, bytes) in launches {
            const THREADS: usize = 256;
            let (list, n, bf16, flag) = (check.regions.device_ptr() + 4 * first as u64, n as u32, 1u32, check.flag.device_ptr());
            let cfg = LaunchConfig { grid: (n, (bytes / 16 / THREADS).clamp(1, 8) as u32, 1), block: (THREADS as u32, 1, 1), shared_mem_bytes: 0, pdl: false };
            let bytes = bytes as u64;
            // SAFETY: the arguments of `nonfinite_scan`; `list` names places of the cache at `base` only, each `bytes` long, and all buffers live as long as `self`.
            unsafe { self.stream.launch(&self.nonfinite_scan, &cfg, &mut args![base, bytes, list, n, bf16, flag])? };
        }
        check.done.record(&self.stream)?;
        Ok(true)
    }

    /// The answer of a slot's check: whether all values were finite. None while it runs.
    pub fn cached_state_check_poll(&self, slot: usize) -> Result<Option<bool>> {
        let check = &self.checks[slot];
        if !check.done.query()? {
            return Ok(None);
        }
        // SAFETY: the event has completed, so no kernel writes the flag any more.
        Ok(Some(unsafe { std::ptr::read_volatile(check.flag.as_slice().as_ptr()) } == 0))
    }

    /// Waits for the stream, at most `limit`: a kernel that hangs ends in an error and not in a wait without end.
    pub fn sync_bounded(&self, limit: Duration) -> Result<()> {
        self.sync_ev.record(&self.stream)?;
        let t0 = std::time::Instant::now();
        while !self.sync_ev.query()? {
            if t0.elapsed() > limit {
                return Err(Error::Other(format!("the stream did not finish within {} s", limit.as_secs())));
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        Ok(())
    }

    /// For tests of the check: the first 16 bytes of a page of the scheduler in the first global layer, in stream order. 0xff makes them NaN.
    pub fn debug_fill_page(&self, page: u32, byte: u8) -> Result<()> {
        let (kv, at) = self.value(3, Place::Page(page), 0);
        self.fill(kv.device_ptr() + 2 * at as u64, byte, 16)
    }

    /// The cache that has this page of one layer, and where a value of the page stands in it.
    fn value(&self, layer: usize, page: Place, at: usize) -> (&DeviceBuffer<u16>, usize) {
        let (values, window) = (PAGE_BYTES / 2, is_window(layer));
        assert!(layer < dgx_shapes::LAYERS && at < values, "layer {layer} value {at}");
        let (kv, pages) = if window { (&self.window_kv, self.window_tables.pages()) } else { (&self.kv, self.tables.pages()) };
        let p = match page {
            Place::Nobody => 0,
            Place::Page(p) => {
                assert!(!window && (p as usize) < pages, "layer {layer} has no page {p} of the scheduler");
                p as usize + 1
            }
            Place::Lane(lane, row) if window => self.window.page(lane, row) as usize,
            Place::Lane(lane, row) => self.tables.row(lane)[row / PAGE] as usize,
            Place::Snapshot(slot, row) => {
                let (first, len, held) = self.window.snapshot(slot);
                assert!(window && (first..len).contains(&row), "layer {layer}: row {row} of snapshot {slot}, which holds rows {first} to {len}");
                held[(row - first) / PAGE] as usize
            }
        };
        assert!(p > 0 || page == Place::Nobody, "layer {layer}: {page:?} has no page");
        (kv, (place(layer) * (pages + 1) + p) * values + at)
    }

    /// For the test programs: a page of one layer, `[2 heads][64 tokens][K 128 | V 128]`. Waits for the stream.
    pub fn debug_page(&self, layer: usize, page: Place) -> Result<Vec<u16>> {
        self.stream.synchronize()?;
        let mut v = vec![0; PAGE_BYTES / 2];
        let (kv, at) = self.value(layer, page, 0);
        kv.copy_range_to_host(at, &mut v)?;
        Ok(v)
    }

    /// For the test programs: other values into a page of one layer, from value `at` on. Waits for the stream.
    pub fn debug_put(&mut self, layer: usize, page: Place, at: usize, values: &[u16]) -> Result<()> {
        assert!(at + values.len() <= PAGE_BYTES / 2, "{} values from {at}", values.len());
        self.stream.synchronize()?;
        let (kv, at) = self.value(layer, page, at);
        let at = kv.device_ptr() + 2 * at as u64;
        // SAFETY: `value` and the assert keep the range inside one page of a cache, and the stream is idle.
        let r = unsafe { dgx_gpu::sys::cuMemcpyHtoD_v2(at, values.as_ptr().cast(), size_of_val(values)) };
        if r != dgx_gpu::sys::CUresult::CUDA_SUCCESS {
            return Err(Error::Other(format!("write to a page: {r:?}")));
        }
        // The copy may still run when the call returns, as in `DeviceBuffer::copy_from_host`.
        Ok(self.ctx.synchronize()?)
    }

    #[cfg(feature = "debug-poison")]
    pub fn debug_poison_lane(&self, _lane: usize, _negative: bool) -> Result<()> {
        unbuilt("the poison hook")
    }

    /// Buffers for prompt passes of up to `cap` rows. Later passes cannot be longer.
    pub fn prefill_reserve(&mut self, cap: usize) -> Result<()> {
        if cap > k::GEMM_ROWS {
            return Err(Error::Other(format!("pass_rows is {cap}: Muse Glimmer reads at most {} rows of a prompt in one pass", k::GEMM_ROWS)));
        }
        if self.prompt.as_ref().is_none_or(|p| p.most() < cap) {
            self.prompt = None;
            let mut prompt = Prompt::new(&self.ctx, &self.module, cap, self.lanes(), self.tables.width())?;
            if self.drafter.is_some() {
                prompt.taps = Some(draft::Taps::new(&self.ctx, &self.module, cap)?);
            }
            self.prompt = Some(prompt);
        }
        Ok(())
    }

    /// Opens a pass over the next tokens of the current lane. `slots`: the snapshot of each boundary that it crosses. They hold what
    /// [`Engine::save_snapshot`] copies.
    pub fn prefill_begin_snap(&mut self, tokens: &[u32], slots: &[i32]) -> Result<()> {
        self.open_pass(&[(self.lane, self.pos, tokens, slots)], false)
    }

    /// One pass over several sessions: (lane, first position, tokens, snapshots). [`Engine::pos`] stays as it is.
    pub fn prefill_begin_packed(&mut self, seqs: &[(usize, usize, &[u32], &[i32])]) -> Result<()> {
        self.open_pass(seqs, true)
    }

    fn open_pass(&mut self, seqs: &[(usize, usize, &[u32], &[i32])], packed: bool) -> Result<()> {
        if self.pass.is_some() {
            return Err(Error::Other("a prompt pass is already open".into()));
        }
        let pass = Pass::new(seqs, packed, self.opts.max_ctx, self.snapshots(), &self.tables)?;
        let opened = self.launch_pass(&pass);
        self.pass = Some(pass);
        if opened.is_err() {
            // The sessions that already had their window pages give them back. The first error is the one that counts.
            let _ = self.prefill_abort();
        }
        opened
    }

    /// The window pages of a pass, and what runs before its first layer.
    fn launch_pass(&mut self, pass: &Pass) -> Result<()> {
        for &(lane, seq) in &pass.seqs {
            self.window_open(lane, seq)?;
        }
        if !self.decode_prompts {
            let (lanes, prompt) = (pass.lanes(), self.prompt.as_mut().ok_or_else(|| Error::Other("no buffers for a prompt pass".into()))?);
            prompt.set_rows(&self.stream, &pass.tokens, &pass.list(), [&self.tables.rows(&lanes), &self.window_tables.rows(&lanes)])?;
            prompt.embed(&self.stream, &self.plan)?;
            if let Some(sight) = &self.sight {
                sight.write(&self.stream, pass.seqs.iter().copied(), &prompt.h)?;
            }
            prompt.enter(&self.stream, &self.plan)?;
        }
        Ok(())
    }

    /// A pass may yield to decode rounds between any two layers: it waits for no table.
    pub fn prefill_can_interleave(&self) -> bool {
        true
    }

    /// The position is the furthest one at which a session of the pass begins. The scheduler prices the pass by it, and a global layer costs most there.
    pub fn prefill_cursor(&self) -> Option<PrefillCursor> {
        self.pass.as_ref().map(|p| PrefillCursor { rows: p.tokens.len(), pos0: p.seqs.iter().map(|s| s.1.pos).max().unwrap_or(0), next_layer: p.next, next_row: 0, solo: p.seqs.len() == 1 })
    }

    /// Runs the next layer of the open pass. Gives whether layers remain.
    pub fn prefill_layer(&mut self) -> Result<bool> {
        let pass = self.pass.as_mut().ok_or_else(|| Error::Other("no prompt pass is open".into()))?;
        let l = pass.next;
        if l >= dgx_shapes::LAYERS {
            return Err(Error::Other(format!("layer {l} of {} in a prompt pass", dgx_shapes::LAYERS)));
        }
        match (&self.prompt, self.decode_prompts) {
            // The decode kernels hold 64 rows, so they take a prompt piece by piece through all layers, in the place of the first one.
            (_, true) if l == 0 => {
                for ((lane, seq), slots) in pass.seqs.iter().zip(&pass.slots) {
                    for r in pieces(seq.rows, k::GEMV_ROWS) {
                        let piece = Seq { row: 0, rows: r.len(), pos: seq.pos + r.start };
                        self.decode.set_rows(&self.stream, &pass.tokens[seq.row + r.start..][..r.len()], &[piece], [self.tables.row(*lane), self.window_tables.row(*lane)])?;
                        self.decode.embed(&self.stream, &self.plan)?;
                        if let Some(sight) = &self.sight {
                            sight.write(&self.stream, [(*lane, piece)], &self.decode.h)?;
                        }
                        self.decode.run_layers(&self.stream, &self.plan)?;
                        if let (Some(d), Some(taps)) = (&self.drafter, &self.decode.taps) {
                            self.decode.draft_keys(&self.stream, d)?;
                            let runs = rows::cuts(piece, seq.pos, slots).into_iter().map(|(run, snap)| (*lane, run, snap)).collect::<Vec<_>>();
                            d.keep(&self.stream, &mut self.ring, taps.waiting.device_ptr(), piece.rows, &runs)?;
                        }
                    }
                }
            }
            (_, true) => {}
            (Some(prompt), false) => prompt.layer(&self.stream, &self.plan, l)?,
            (None, false) => return Err(Error::Other("no buffers for a prompt pass".into())),
        }
        pass.next += 1;
        Ok(pass.next < dgx_shapes::LAYERS)
    }

    /// A layer is never cut here: the next one runs whole.
    pub fn prefill_layer_rows(&mut self, _row_end: usize) -> Result<bool> {
        self.prefill_layer()
    }

    /// Closes the pass after its last layer. It has no logits: a prompt's last token is the first one that is decoded.
    pub fn prefill_finish_async(&mut self) -> Result<()> {
        let next = self.pass.as_ref().ok_or_else(|| Error::Other("no prompt pass is open".into()))?.next;
        if next < dgx_shapes::LAYERS {
            self.prefill_abort()?;
            return Err(Error::Other(format!("a prompt pass ends at layer {next} of {}", dgx_shapes::LAYERS)));
        }
        let pass = self.pass.take().expect("the pass that was open above");
        if let (Some(d), Some(prompt), false) = (&self.drafter, &self.prompt, self.decode_prompts) {
            prompt.draft_keys(&self.stream, d)?;
            let runs = pass.seqs.iter().zip(&pass.slots).flat_map(|((lane, seq), slots)| rows::cuts(*seq, seq.pos, slots).into_iter().map(|(run, snap)| (*lane, run, snap))).collect::<Vec<_>>();
            d.keep(&self.stream, &mut self.ring, prompt.taps.as_ref().expect("the states of a drafter's pass").waiting.device_ptr(), pass.tokens.len(), &runs)?;
        }
        for ((lane, seq), slots) in pass.seqs.iter().zip(&pass.slots) {
            // The snapshots at boundaries inside the pass first, in order: behind the pass's end the window has moved on.
            for (run, snap) in rows::cuts(*seq, seq.pos, slots) {
                if let Some(snap) = snap {
                    let c = self.window.save(snap, *lane, run.pos + run.rows);
                    self.carry_out(*lane, &c)?;
                }
            }
            self.window_advance(*lane, seq.pos + seq.rows)?;
        }
        if !pass.packed {
            self.pos = pass.seqs[0].1.pos + pass.seqs[0].1.rows;
        }
        Ok(())
    }

    /// Drops the open pass. What it has launched still ends, in stream order, before anything else touches its pages.
    pub fn prefill_abort(&mut self) -> Result<()> {
        for (lane, _) in self.pass.take().into_iter().flat_map(|p| p.seqs) {
            let c = self.window.abort(lane);
            self.carry_out(lane, &c)?;
        }
        Ok(())
    }

    /// Nothing to do: [`Engine::prefill_finish_async`] has filled the drafter's rings.
    pub fn prefill_mtp_kv(&self, _to: &DraftContext, _last_token: u32) -> Result<()> {
        Ok(())
    }

    pub fn prefill_mtp_kv_packed(&self, _to: &DraftContext, _last_tokens: &[u32]) -> Result<()> {
        Ok(())
    }

    /// The next tokens of the current lane, at most 64, and what follows each of them.
    pub fn step(&mut self, tokens: &[u32], tap: Option<&mut dgx_engine::Tap>) -> Result<StepOut> {
        if tap.is_some() {
            return unbuilt("the view into a step");
        }
        let seq = Seq { row: 0, rows: tokens.len(), pos: self.pos };
        self.tables.check(self.lane, seq, self.opts.max_ctx)?;
        self.window_open(self.lane, seq)?;
        self.decode.set_rows(&self.stream, tokens, &[seq], [self.tables.row(self.lane), self.window_tables.row(self.lane)])?;
        self.decode.run(&self.stream, &self.plan)?;
        if let (Some(d), Some(taps)) = (&self.drafter, &self.decode.taps) {
            self.decode.draft_keys(&self.stream, d)?;
            let runs = rows::cuts(seq, seq.pos, &[]).into_iter().map(|(run, _)| (self.lane, run, None)).collect::<Vec<_>>();
            d.keep(&self.stream, &mut self.ring, taps.waiting.device_ptr(), tokens.len(), &runs)?;
        }
        self.stream.synchronize()?;
        self.pos += tokens.len();
        self.window_advance(self.lane, self.pos)?;
        self.read_out(tokens.len())
    }

    fn read_out(&self, rows: usize) -> Result<StepOut> {
        let (mut id, mut logit, mut lse) = (vec![0u32; rows * LM_TOPK], vec![0f32; rows * LM_TOPK], vec![0f32; rows]);
        self.decode.top_id.copy_range_to_host(0, &mut id)?;
        self.decode.top_logit.copy_range_to_host(0, &mut logit)?;
        self.decode.lse.copy_range_to_host(0, &mut lse)?;
        let row = |c: &[u32]| c.try_into().expect("64 tokens");
        Ok(StepOut { top_idx: id.chunks_exact(LM_TOPK).map(row).collect(), top_logit: logit.chunks_exact(LM_TOPK).map(|c| c.try_into().expect("64 logits")).collect(), lse })
    }

    /// For the test programs: the logits of the last row of the prompt pass that has just gone through all layers, by the decode path's head. The
    /// server never asks for them: a prompt's last token goes through the decode path.
    pub fn debug_prompt_logits(&mut self) -> Result<Vec<f32>> {
        let rows = match &self.pass {
            Some(p) if p.next == dgx_shapes::LAYERS && !self.decode_prompts => p.tokens.len(),
            _ => return Err(Error::Other("no prompt pass has gone through all layers".into())),
        };
        let x = self.prompt.as_ref().expect("buffers of the open pass").x.device_ptr() + ((rows - 1) * dgx_shapes::HIDDEN * 2) as u64;
        self.decode.head_of(&self.stream, &self.plan, x, 1)?;
        self.stream.synchronize()?;
        self.logits_all(1)
    }

    /// For the test programs: from now on every pass keeps the states that the drafter reads.
    pub fn debug_keep_taps(&mut self) -> Result<()> {
        self.decode.taps = Some(draft::Taps::new(&self.ctx, &self.module, k::GEMV_ROWS)?);
        let prompt = self.prompt.as_mut().ok_or_else(|| Error::Other("no buffers for a prompt pass".into()))?;
        prompt.taps = Some(draft::Taps::new(&self.ctx, &self.module, prompt.most())?);
        Ok(())
    }

    /// For the test programs: the drafter's ring of a lane, or of a snapshot.
    pub fn debug_ring(&self, of_a_snapshot: bool, at: usize) -> Result<Vec<u16>> {
        self.drafting()?.rings.read(&self.stream, of_a_snapshot, at)
    }

    /// For the test programs: one value everywhere in a lane's ring, in stream order.
    pub fn debug_fill_ring(&self, lane: usize, value: u16) -> Result<()> {
        self.drafting()?.rings.fill(&self.stream, lane, value)
    }

    /// For the test programs: the keys and values, `[rows][5][8][256]`, that the drafter makes of given states `[rows][5][6656]` of the current lane's tokens
    /// from position `pos` on, by the prompt pass's product or by the decode path's. No ring changes.
    pub fn debug_keys(&mut self, prompt: bool, states: &[u16], pos: usize) -> Result<Vec<u16>> {
        let rows = states.len() / draft::TAPPED;
        // The drafter's keys read no page, so the tables only have to be there.
        let (seq, tokens, tables) = (Seq { row: 0, rows, pos }, vec![0u32; rows], [self.tables.row(self.lane), self.window_tables.row(self.lane)]);
        let d = self.drafter.as_ref().ok_or_else(|| Error::Other("the engine has no drafter".into()))?;
        self.stream.synchronize()?;
        let taps = if prompt {
            let p = self.prompt.as_mut().ok_or_else(|| Error::Other("no buffers for a prompt pass".into()))?;
            p.set_rows(&self.stream, &tokens, &[seq], tables)?;
            p.taps.as_mut().expect("a drafter's states").at.copy_from_host(states)?;
            p.draft_keys(&self.stream, d)?;
            p.taps.as_ref()
        } else {
            self.decode.set_rows(&self.stream, &tokens, &[seq], tables)?;
            self.decode.taps.as_mut().expect("a drafter's states").at.copy_from_host(states)?;
            self.decode.draft_keys(&self.stream, d)?;
            self.decode.taps.as_ref()
        };
        self.stream.synchronize()?;
        let mut out = vec![0; rows * k::draft::TOKEN];
        taps.expect("a drafter's states").waiting.copy_range_to_host(0, &mut out)?;
        Ok(out)
    }

    fn drafting(&self) -> Result<&Drafting> {
        self.drafter.as_ref().ok_or_else(|| Error::Other("the engine has no drafter".into()))
    }

    /// For the test programs: the drafter's pass alone for blocks of {lane, position of the first place, last accepted token}.
    pub fn debug_blocks(&mut self, blocks: &[(usize, usize, u32)]) -> Result<Drafted> {
        self.debug_places(blocks, k::draft::DRAFTS)
    }

    /// The same for the first `places` drafts of each block, as a round with many sessions asks for them: 15 drafts a block with -1 behind them, all else
    /// `places` a block.
    pub fn debug_places(&mut self, blocks: &[(usize, usize, u32)], places: usize) -> Result<Drafted> {
        let turn = self.decode.turn.device_ptr();
        let d = self.drafter.as_mut().ok_or_else(|| Error::Other("the engine has no drafter".into()))?;
        d.pass.put(&self.stream, blocks, d.rings.count())?;
        d.pass.run(&self.stream, &self.plan, &d.weighed, turn, &d.rings, blocks.len(), places)?;
        self.stream.synchronize()?;
        let n = blocks.len() * places;
        let mut out = Drafted { drafts: vec![0; blocks.len() * k::draft::DRAFTS], top: vec![0; n * k::draft::TOP], value: vec![0; n * k::draft::TOP], place: vec![0; n * k::draft::RANK] };
        d.pass.drafts.copy_range_to_host(0, &mut out.drafts)?;
        d.pass.top.copy_range_to_host(0, &mut out.top)?;
        d.pass.value.copy_range_to_host(0, &mut out.value)?;
        d.pass.place.copy_range_to_host(0, &mut out.place)?;
        Ok(out)
    }

    /// For the test programs: the next tokens of the current lane through the decode kernels, and the state buffer read behind each layer of `layers`,
    /// `[layers][rows][6656]`. The session does not move on.
    pub fn debug_states(&mut self, tokens: &[u32], layers: &[usize]) -> Result<Vec<Vec<u16>>> {
        let seq = Seq { row: 0, rows: tokens.len(), pos: self.pos };
        self.tables.check(self.lane, seq, self.opts.max_ctx)?;
        self.window_open(self.lane, seq)?;
        self.decode.set_rows(&self.stream, tokens, &[seq], [self.tables.row(self.lane), self.window_tables.row(self.lane)])?;
        self.decode.embed(&self.stream, &self.plan)?;
        self.decode.enter(&self.stream, &self.plan, 0)?;
        let mut all = Vec::new();
        for l in 0..dgx_shapes::LAYERS {
            self.decode.layer(&self.stream, &self.plan, l)?;
            if layers.contains(&l) {
                self.stream.synchronize()?;
                let mut h = vec![0; tokens.len() * dgx_shapes::HIDDEN];
                self.decode.h.copy_range_to_host(0, &mut h)?;
                all.push(h);
            }
        }
        Ok(all)
    }

    /// For the test programs: the kept states of the last step's rows, or of the last prompt pass's, `[rows][5][6656]`, and beside them the state buffer
    /// itself, `[rows][6656]`, as it is now. Waits for the stream.
    pub fn debug_taps(&self, prompt: bool, rows: usize) -> Result<(Vec<u16>, Vec<u16>)> {
        self.stream.synchronize()?;
        let (taps, h) = match &self.prompt {
            Some(p) if prompt => (&p.taps, &p.h),
            _ => (&self.decode.taps, &self.decode.h),
        };
        let taps = taps.as_ref().ok_or_else(|| Error::Other("no states are kept".into()))?;
        let (mut t, mut last) = (vec![0; rows * draft::TAPPED], vec![0; rows * dgx_shapes::HIDDEN]);
        taps.at.copy_range_to_host(0, &mut t)?;
        h.copy_range_to_host(0, &mut last)?;
        Ok((t, last))
    }

    /// The logits of the last step's first `r` rows.
    pub fn logits_all(&self, r: usize) -> Result<Vec<f32>> {
        let mut z = vec![0f32; r * VOCAB];
        self.decode.z.copy_range_to_host(0, &mut z)?;
        Ok(z)
    }

    /// Whether [`Engine::set_lane_media`] can take pictures now. Nothing is uploaded there, so always.
    pub fn media_room(&mut self, _end: usize) -> bool {
        true
    }

    /// The store of finished picture rows, `[max_ctx][6656]` BF16, for writes in the order of the engine's stream. Who writes it also decides which rows are
    /// free. None: the engine was loaded without pictures.
    pub fn media_rows(&self) -> Option<&DeviceBuffer<u16>> {
        self.sight.as_ref().map(|s| &s.rows)
    }

    /// Writes `rows` from the host into the store, from row `row0` on. Waits for the stream: for checks, not for a server.
    pub fn write_media_rows(&mut self, row0: usize, rows: &[u16]) -> Result<()> {
        let to = self.media_rows().ok_or_else(|| Error::Other("the engine was loaded without pictures".into()))?;
        if !rows.len().is_multiple_of(dgx_shapes::HIDDEN) || row0 * dgx_shapes::HIDDEN + rows.len() > to.len() {
            return Err(Error::Other(format!("{} values from row {row0} of a store of {} rows", rows.len(), to.len() / dgx_shapes::HIDDEN)));
        }
        let at = to.device_ptr() + 2 * (row0 * dgx_shapes::HIDDEN) as u64;
        // A quarter of the ring at a time.
        for (i, part) in rows.chunks(1 << 20).enumerate() {
            self.ring.upload(&self.stream, at + ((2 * i) << 20) as u64, part)?;
            self.stream.synchronize()?;
        }
        Ok(())
    }

    /// Sets which rows of the store `lane`'s next prompt takes, None for a prompt without a picture. Call it for every prompt that a lane starts, before its
    /// first pass. Work queued before keeps what it had.
    pub fn set_lane_media(&mut self, lane: usize, media: Option<media::LaneMedia>) -> Result<()> {
        match &mut self.sight {
            Some(s) => s.set(lane, media),
            None if media.is_none() => Ok(()),
            None => Err(Error::Other("the engine was loaded without pictures".into())),
        }
    }
}
