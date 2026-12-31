//! Runs the picture encoder (kernels/muse/vision.cu) on a stream that it may share with text: [`VisionTower::begin_bf16`] takes the patches of one picture,
//! each [`VisionTower::step`] queues a bounded piece of the work, and [`VisionTower::copy_rows`] copies the finished rows out. The calls are those of the Qwen
//! models' encoder (`dgx_engine::vision`), so the server's schedule serves both.
//!
//! After [`VisionTower::new`] nothing here allocates device or pinned memory, synchronizes a stream or waits: `begin_bf16` uploads through pinned buffers in
//! stream order, `step` and `copy_rows` only queue work.
//!
//! The patches come row by row over the picture. The encoder keeps them window by window ([`Order`]), so each window is a range of rows. The norm behind the last
//! layer puts them into the order of the cells, and there the picture's own order begins again.
//!
//! Steps: the beginning, one for each layer, the end. In a layer that sees the whole picture the attention grows with the square of the patches: above
//! [`PAIRS`] pairs of patches it is cut into parts, one a step, and the rest of the layer is a step of its own.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use dgx_gpu::sys::{self, CUdeviceptr};
use dgx_gpu::{Context, DeviceBuffer, Event, Function, HostBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::muse::vision::{self as vk, Order};
use dgx_kernels::muse::{NORM, NORM_THREADS};
use dgx_kernels::vision::{Epilogue, gemm_grid};

use crate::vision_weights::{ADAPTER, CELL, LAYERS, Layout, MLP, PATCH_IN, WIDTH, Weights};
use crate::{Error, Result};

/// Values of a finished row.
pub const OUT: usize = dgx_shapes::HIDDEN;
/// Most pairs of patches in one step's attention: 8,192 x 8,192.
pub const PAIRS: usize = 1 << 26;
/// Patches of the largest picture: 4,096 cells.
pub const MOST_PATCHES: usize = 16_384;

/// Whether layer `l` sees the whole picture. The others see their window of 32 x 32 patches.
pub const fn sees_all(l: usize) -> bool {
    l % 4 == 3 || l == LAYERS - 1
}

/// A piece of the work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Piece {
    Begin,
    Layer(usize),
    /// Part `.1` of the attention of layer `.0`; part 0 has the layer's beginning too.
    Attend(usize, usize),
    /// The rest of layer `.0` behind its attention.
    Rest(usize),
    End,
}

/// Parts of the attention of a layer that sees all of `patches` patches.
fn parts(patches: usize, pairs: usize) -> usize {
    (patches * patches).div_ceil(pairs).max(1)
}

fn pieces(patches: usize, pairs: usize) -> impl Iterator<Item = Piece> {
    let n = parts(patches, pairs);
    let layer = move |l: usize| {
        let cut = sees_all(l) && n > 1;
        let attend = (0..if cut { n } else { 0 }).map(move |p| Piece::Attend(l, p));
        attend.chain([if cut { Piece::Rest(l) } else { Piece::Layer(l) }])
    };
    [Piece::Begin].into_iter().chain((0..LAYERS).flat_map(layer)).chain([Piece::End])
}

/// The number of [`VisionTower::step`] calls for a picture of `patches` patches: 52 up to 8,192, 104 for the largest.
///
/// The second argument is the Qwen encoder's: patches in a step. Here a step has always a whole layer or a part of one.
pub fn step_count(patches: usize, _step_rows: usize) -> usize {
    let n = parts(patches, PAIRS);
    LAYERS + 2 + if n > 1 { (0..LAYERS).filter(|&l| sees_all(l)).count() * n } else { 0 }
}

/// Values of the buffers of a run.
struct Sizes {
    /// The states, and as many for the output of a norm or of the attention.
    x: usize,
    /// In turn: the patches; q, k and v; the MLP's inner rows; the adapter's two outputs and the rows before their norm.
    scratch: usize,
    out: usize,
    /// Entries of the attention's lists.
    tiles: usize,
}

fn sizes(patches: usize) -> Sizes {
    Sizes { x: patches * WIDTH, scratch: patches * MLP, out: patches / 4 * OUT, tiles: patches / 16 + 64 }
}

/// Bytes of the buffers for pictures of up to `patches` patches, device and pinned memory, without the weights.
pub fn buffer_bytes(patches: usize) -> usize {
    let s = sizes(patches);
    2 * (2 * s.x + s.scratch + s.out) + 8 * patches + 16 * s.tiles + pinned_bytes(patches)
}

/// The part of [`buffer_bytes`] that is pinned host memory.
pub fn pinned_bytes(patches: usize) -> usize {
    2 * patches * PATCH_IN + 8 * patches + 16 * sizes(patches).tiles
}

/// Bytes of the weights on the device, with the rotary table and the last norm's gain.
pub fn weight_bytes() -> usize {
    2 * (Layout::new().len + OUT) + 8 * vk::MAX_SIDE * vk::FREQS
}

struct Kernels {
    pos: Function,
    norm: Function,
    turn: Function,
    attend: Function,
    gemm: Function,
    rms: Function,
}

struct Pinned {
    patches: HostBuffer<u16>,
    ids: HostBuffer<u32>,
    cells: HostBuffer<i32>,
    tiles: HostBuffer<[i32; 4]>,
}

/// The picture that is being read, or the last one.
#[derive(Clone, Debug)]
struct Run {
    h: usize,
    w: usize,
    rows: usize,
    /// Entries of the windows' list; those of the whole picture stand behind it.
    windowed: usize,
    whole: usize,
    pieces: Vec<Piece>,
    done: usize,
}

pub struct VisionTower {
    k: Kernels,
    at: Layout,
    factor: Vec<f32>,
    most: usize,
    pairs: usize,
    /// The layout's tensors, then the gain of 1 for the last norm.
    weights: DeviceBuffer<u16>,
    turn: DeviceBuffer<[f32; 2]>,
    x: DeviceBuffer<u16>,
    y: DeviceBuffer<u16>,
    scratch: DeviceBuffer<u16>,
    out: DeviceBuffer<u16>,
    ids: DeviceBuffer<u32>,
    cells: DeviceBuffer<i32>,
    tiles: DeviceBuffer<[i32; 4]>,
    host: Pinned,
    /// Behind the last run's uploads: until it completes, the pinned buffers must not change.
    uploaded: Event,
    run: Option<Run>,
}

fn cuda(rc: sys::CUresult, what: &str) -> Result<()> {
    if rc == sys::CUresult::CUDA_SUCCESS { Ok(()) } else { Err(Error::Other(format!("pictures: {what}: {rc:?}"))) }
}

/// The address of value `at` of a BF16 buffer.
fn bf16_at(b: &DeviceBuffer<u16>, at: usize) -> CUdeviceptr {
    b.device_ptr() + 2 * at as u64
}

/// The (h, w) of the one picture of a run, in patches.
fn check_grid(grid_thw: &[[u32; 3]], values: usize, most: usize) -> Result<(usize, usize)> {
    let &[[t, h, w]] = grid_thw else { return Err(Error::Other(format!("pictures: one at a time, not {}", grid_thw.len()))) };
    let (h, w) = (h as usize, w as usize);
    let side = |n: usize| n >= 2 && n.is_multiple_of(2) && n <= vk::MAX_SIDE;
    if t != 1 || !side(h) || !side(w) || h * w > most {
        return Err(Error::Other(format!("pictures: unusable grid (t, h, w) = ({t}, {h}, {w}), at most {most} patches")));
    }
    if values != h * w * PATCH_IN {
        return Err(Error::Other(format!("pictures: {values} values for {h} x {w} patches of {PATCH_IN}")));
    }
    Ok((h, w))
}

/// The copy of rows `src_row .. src_row + n` of a picture of `rows` rows into a buffer of `len` values from its row `dst_row` on: (first value in the source, first
/// value in the buffer, values).
fn copy_span(rows: usize, src_row: usize, n: usize, dst_row: usize, len: usize) -> Result<(usize, usize, usize)> {
    if src_row.checked_add(n).is_none_or(|end| end > rows) {
        return Err(Error::Other(format!("pictures: {n} rows from row {src_row} of a picture of {rows} rows")));
    }
    if dst_row.checked_add(n).and_then(|end| end.checked_mul(OUT)).is_none_or(|end| end > len) {
        return Err(Error::Other(format!("pictures: {n} rows from row {dst_row} do not fit {len} values")));
    }
    Ok((src_row * OUT, dst_row * OUT, n * OUT))
}

impl VisionTower {
    /// Reads the weights from the checkpoint in `dir`, expands them on eight threads and allocates every buffer for pictures of up to `most` patches.
    pub fn new(ctx: &Arc<Context>, module: &Arc<Module>, dir: &Path, most: usize) -> Result<Self> {
        Self::with_pairs(ctx, module, dir, most, PAIRS)
    }

    /// For the tests: with at most `pairs` pairs of patches in one step's attention.
    pub fn with_pairs(ctx: &Arc<Context>, module: &Arc<Module>, dir: &Path, most: usize, pairs: usize) -> Result<Self> {
        if most < 4 || !most.is_multiple_of(4) || most > MOST_PATCHES || pairs == 0 {
            return Err(Error::Other(format!("pictures: buffers for {most} patches, {pairs} pairs in a step")));
        }
        let k = Kernels {
            pos: module.function(vk::POS)?,
            norm: module.function(vk::NORM)?,
            turn: module.function(vk::TURN)?,
            attend: module.function(vk::ATTEND)?,
            gemm: module.function(vk::GEMM)?,
            rms: module.function(NORM)?,
        };
        let from = Weights::open(dir)?;
        let weights = DeviceBuffer::<u16>::alloc(ctx, from.layout.len + OUT)?;
        upload(&from, &weights)?;
        let put = |at: usize, v: &[u16]| {
            // SAFETY: the span lies in the buffer, and the call returns when the source is read.
            cuda(unsafe { sys::cuMemcpyHtoD_v2(bf16_at(&weights, at), v.as_ptr().cast(), 2 * v.len()) }, "weight upload")
        };
        put(from.layout.len, &[0x3f80; OUT])?;
        let table = vk::turn_table(vk::MAX_SIDE);
        let mut turn = DeviceBuffer::<[f32; 2]>::alloc(ctx, table.len())?;
        turn.copy_from_host(&table)?;
        // A copy from pageable memory may return before it has landed, and it is ordered with the legacy stream only.
        ctx.synchronize()?;
        let s = sizes(most);
        Ok(Self {
            k,
            factor: from.factor.clone(),
            at: from.layout,
            most,
            pairs,
            weights,
            turn,
            x: DeviceBuffer::alloc(ctx, s.x)?,
            y: DeviceBuffer::alloc(ctx, s.x)?,
            scratch: DeviceBuffer::alloc(ctx, s.scratch)?,
            out: DeviceBuffer::alloc(ctx, s.out)?,
            ids: DeviceBuffer::alloc(ctx, most)?,
            cells: DeviceBuffer::alloc(ctx, most)?,
            tiles: DeviceBuffer::alloc(ctx, s.tiles)?,
            host: Pinned {
                patches: HostBuffer::alloc_zeroed(ctx, most * PATCH_IN)?,
                ids: HostBuffer::alloc_zeroed(ctx, most)?,
                cells: HostBuffer::alloc_zeroed(ctx, most)?,
                tiles: HostBuffer::alloc_zeroed(ctx, s.tiles)?,
            },
            uploaded: Event::new(ctx)?,
            run: None,
        })
    }

    pub fn out_width(&self) -> usize {
        OUT
    }

    /// The number of [`step`](Self::step) calls for a picture of `patches` patches ([`step_count`]).
    pub fn steps_for(&self, patches: usize) -> usize {
        if self.pairs == PAIRS { step_count(patches, 0) } else { pieces(patches, self.pairs).count() }
    }

    /// Whether [`begin_bf16`](Self::begin_bf16) can start now: the last run's uploads are done. Its steps need not be.
    pub fn ready(&self) -> Result<bool> {
        Ok(self.uploaded.query()?)
    }

    /// Starts a picture: `patches` is `[h w][1176]` in BF16, row by row over the picture, `grid_thw` is `[[1, h, w]]`. An earlier run is dropped, as by
    /// [`abandon`](Self::abandon). Fails, without waiting, while the previous uploads are still queued. A call that fails a check changes nothing.
    pub fn begin_bf16(&mut self, stream: &Stream, patches: &[u16], grid_thw: &[[u32; 3]]) -> Result<()> {
        if !self.ready()? {
            return Err(Error::Other("pictures: the previous one's patches are not uploaded yet".into()));
        }
        let (h, w) = check_grid(grid_thw, patches.len(), self.most)?;
        let (rows, order) = (h * w, Order::new(h, w));
        let (mut tiles, whole) = (vk::tiles(&order.windows), vk::tiles(&[(0, rows)]));
        let run = Run { h, w, rows, windowed: tiles.len(), whole: whole.len(), pieces: pieces(rows, self.pairs).collect(), done: 0 };
        tiles.extend(whole);
        if tiles.len() > self.tiles.len() {
            return Err(Error::Other(format!("pictures: {} parts of the attention for {h} x {w} patches, there is room for {}", tiles.len(), self.tiles.len())));
        }
        // Every check is passed: from here on the encoder changes.
        self.abandon();
        for (to, &id) in self.host.patches.as_mut_slice().chunks_exact_mut(PATCH_IN).zip(&order.ids) {
            let from = (id & 0xffff) as usize * w + (id >> 16) as usize;
            to.copy_from_slice(&patches[from * PATCH_IN..][..PATCH_IN]);
        }
        self.host.ids.as_mut_slice()[..rows].copy_from_slice(&order.ids);
        self.host.cells.as_mut_slice()[..rows].copy_from_slice(&order.cells);
        self.host.tiles.as_mut_slice()[..tiles.len()].copy_from_slice(&tiles);
        let up = |to: CUdeviceptr, from: *const std::ffi::c_void, bytes: usize| {
            // SAFETY: the pinned source stays unchanged until `uploaded` is done, and each target holds what `most` patches need.
            cuda(unsafe { sys::cuMemcpyHtoDAsync_v2(to, from, bytes, stream.raw()) }, "patch upload")
        };
        let queued = up(self.scratch.device_ptr(), self.host.patches.as_slice().as_ptr().cast(), 2 * rows * PATCH_IN)
            .and_then(|()| up(self.ids.device_ptr(), self.host.ids.as_slice().as_ptr().cast(), 4 * rows))
            .and_then(|()| up(self.cells.device_ptr(), self.host.cells.as_slice().as_ptr().cast(), 4 * rows))
            .and_then(|()| up(self.tiles.device_ptr(), self.host.tiles.as_slice().as_ptr().cast(), 16 * tiles.len()));
        // Recorded also when a copy failed: the earlier ones still read their pinned buffers.
        self.uploaded.record(stream)?;
        queued?;
        self.run = Some(run);
        Ok(())
    }

    /// Queues the next piece on `stream` (the stream of `begin_bf16`, or one ordered after it). True while more steps remain.
    pub fn step(&mut self, stream: &Stream) -> Result<bool> {
        let Some(run) = &self.run else { return Ok(false) };
        let Some(&piece) = run.pieces.get(run.done) else { return Ok(false) };
        match piece {
            Piece::Begin => self.first(stream, run)?,
            Piece::Layer(l) => {
                self.before(stream, run, l)?;
                let (from, n) = if sees_all(l) { (run.windowed, run.whole) } else { (0, run.windowed) };
                self.attend(stream, from, n)?;
                self.rest(stream, run, l)?;
            }
            Piece::Attend(l, p) => {
                if p == 0 {
                    self.before(stream, run, l)?;
                }
                let n = parts(run.rows, self.pairs);
                let (a, b) = (run.whole * p / n, run.whole * (p + 1) / n);
                self.attend(stream, run.windowed + a, b - a)?;
            }
            Piece::Rest(l) => self.rest(stream, run, l)?,
            Piece::End => self.last(stream, run)?,
        }
        let run = self.run.as_mut().expect("the run of this step");
        run.done += 1;
        Ok(run.done < run.pieces.len())
    }

    /// Queues on `stream` a copy of rows `src_row .. src_row + n` of the finished picture into `dst`, `[..][6656]`, from its row `dst_row` on. The encoder's own
    /// buffer holds them only until the next run, which may begin at once if it runs behind this copy. `dst` must live until the stream has passed the copy.
    pub fn copy_rows(&self, stream: &Stream, src_row: usize, n: usize, dst: &DeviceBuffer<u16>, dst_row: usize) -> Result<()> {
        let rows = match &self.run {
            Some(run) if run.done == run.pieces.len() => run.rows / 4,
            _ => return Err(Error::Other("pictures: the picture has steps left, or there is none".into())),
        };
        let (from, to, values) = copy_span(rows, src_row, n, dst_row, dst.len())?;
        if values == 0 {
            return Ok(());
        }
        // SAFETY: `copy_span` placed the source inside the picture's rows and the target inside `dst`.
        cuda(unsafe { sys::cuMemcpyDtoDAsync_v2(bf16_at(dst, to), bf16_at(&self.out, from), 2 * values, stream.raw()) }, "copy of rows")
    }

    /// Drops the run, if there is one: for a cancelled request or a reset. Queued steps of it run as they were launched and touch only the encoder's device
    /// buffers, which the next run writes behind them on the stream. After a reset that makes a new stream, synchronize the old one first.
    pub fn abandon(&mut self) {
        self.run = None;
    }

    /// For comparisons with the reference: how many layers the queued steps have finished, None before the beginning is queued.
    pub fn layers_done(&self) -> Option<usize> {
        let run = self.run.as_ref().filter(|r| r.done > 0)?;
        Some(run.pieces[..run.done].iter().filter(|p| matches!(p, Piece::Layer(_) | Piece::Rest(_))).count())
    }

    /// The states `[h w][1536]` behind the last finished layer, row by row over the picture. Only after synchronizing the stream.
    pub fn read_states(&self) -> Result<Vec<u16>> {
        let run = self.run.as_ref().ok_or_else(|| Error::Other("pictures: there is no picture".into()))?;
        let (mut from, mut to) = (vec![0; run.rows * WIDTH], vec![0; run.rows * WIDTH]);
        self.x.copy_range_to_host(0, &mut from)?;
        for (row, &id) in from.chunks_exact(WIDTH).zip(&Order::new(run.h, run.w).ids) {
            to[((id & 0xffff) as usize * run.w + (id >> 16) as usize) * WIDTH..][..WIDTH].copy_from_slice(row);
        }
        Ok(to)
    }

    /// Replaces the states, in the form of [`read_states`](Self::read_states). Only after synchronizing the stream.
    pub fn write_states(&mut self, states: &[u16]) -> Result<()> {
        let run = self.run.as_ref().ok_or_else(|| Error::Other("pictures: there is no picture".into()))?;
        if states.len() != run.rows * WIDTH {
            return Err(Error::Other(format!("pictures: {} values for the states of {} patches", states.len(), run.rows)));
        }
        let at = |id: u32| ((id & 0xffff) as usize * run.w + (id >> 16) as usize) * WIDTH;
        let to: Vec<u16> = Order::new(run.h, run.w).ids.iter().flat_map(|&id| &states[at(id)..][..WIDTH]).copied().collect();
        Ok(self.x.copy_from_host(&to)?)
    }

    /// For the check of the end piece by piece: what the finished picture's last step has left, cell by cell. The norm's output `[h w][1536]`, those of the two
    /// products with a gelu `[cells][4096]` and that of the projection `[cells][6656]`. Each is the memory that the next kernel read. Only after synchronizing the
    /// stream, and before the next run begins.
    #[cfg(feature = "check-end")]
    pub fn read_end(&self) -> Result<[Vec<u16>; 4]> {
        let rows = match &self.run {
            Some(run) if run.done == run.pieces.len() => run.rows,
            _ => return Err(Error::Other("pictures: the picture has steps left, or there is none".into())),
        };
        let cells = rows / 4;
        let read = |from: &DeviceBuffer<u16>, at: usize, n: usize| -> Result<Vec<u16>> {
            let mut v = vec![0; n];
            from.copy_range_to_host(at, &mut v)?;
            Ok(v)
        };
        let [a, b, z] = [0, 1, 2].map(|i| i * cells * ADAPTER);
        Ok([read(&self.y, 0, rows * WIDTH)?, read(&self.scratch, a, b)?, read(&self.scratch, b, cells * ADAPTER)?, read(&self.scratch, z, cells * OUT)?])
    }

    /// The weights of the end as they lie in the device's memory: gain and bias of the norm, then the three products' matrices, the first one [`Tensor::woven`].
    ///
    /// [`Tensor::woven`]: crate::vision_weights::Tensor::woven
    #[cfg(feature = "check-end")]
    pub fn read_end_weights(&self) -> Result<[Vec<u16>; 5]> {
        let read = |i: usize| -> Result<Vec<u16>> {
            let t = &self.at.tensors[i];
            let mut v = vec![0; t.rows * t.cols];
            self.weights.copy_range_to_host(t.at, &mut v)?;
            Ok(v)
        };
        let [gain, bias] = self.at.post;
        Ok([read(gain)?, read(bias)?, read(self.at.g1)?, read(self.at.g2)?, read(self.at.last)?])
    }

    fn weight(&self, tensor: usize) -> CUdeviceptr {
        bf16_at(&self.weights, self.at.tensors[tensor].at)
    }

    /// `y[m][n] = mode(factor x w^T + bias, res)`; the matrix's own shape gives k and n.
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, stream: &Stream, x: CUdeviceptr, w: usize, bias: Option<usize>, res: CUdeviceptr, y: CUdeviceptr, rows: usize, mode: Epilogue, factor: f32) -> Result<()> {
        let t = &self.at.tensors[w];
        let (gx, gy) = gemm_grid(rows, t.rows);
        let cfg = LaunchConfig { grid: (gx, gy, 1), block: (vk::THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
        let (w, b) = (self.weight(w), bias.map_or(0, |b| self.weight(b)));
        let (m, k, n, mode) = (rows as i32, t.cols as i32, t.rows as i32, mode as i32);
        // SAFETY: the parameters are muse_vit_gemm's; every buffer holds its matrix.
        unsafe { stream.launch(&self.k.gemm, &cfg, &mut args![x, w, b, res, y, m, k, n, mode, factor])? };
        Ok(())
    }

    fn norm(&self, stream: &Stream, gain: [usize; 2], to: CUdeviceptr, rows: usize) -> Result<()> {
        let cfg = LaunchConfig::linear(vk::norm_grid(rows), vk::THREADS);
        let (x, w, b, y) = (self.x.device_ptr(), self.weight(gain[0]), self.weight(gain[1]), self.y.device_ptr());
        // SAFETY: the parameters are muse_vit_norm's.
        unsafe { stream.launch(&self.k.norm, &cfg, &mut args![x, w, b, to, rows as i32, y])? };
        Ok(())
    }

    /// x = LN_pre(places + P patch). The product goes in place over the places, and the norm's output is the first layer's input.
    fn first(&self, stream: &Stream, run: &Run) -> Result<()> {
        let cfg = LaunchConfig::linear(vk::elem_grid(run.rows * WIDTH), vk::THREADS);
        let (table, ids, x) = (self.weight(self.at.places), self.ids.device_ptr(), self.x.device_ptr());
        // SAFETY: the parameters are muse_vit_pos's.
        unsafe { stream.launch(&self.k.pos, &cfg, &mut args![table, ids, run.rows as i32, run.h as i32, run.w as i32, x])? };
        self.gemm(stream, self.scratch.device_ptr(), self.at.patch, None, x, x, run.rows, Epilogue::Add, 1.0)?;
        self.norm(stream, self.at.pre, 0, run.rows)?;
        // SAFETY: both buffers hold the rows.
        cuda(unsafe { sys::cuMemcpyDtoDAsync_v2(x, self.y.device_ptr(), 2 * run.rows * WIDTH, stream.raw()) }, "copy of the first states")
    }

    /// Norm, q, k and v, and the rotary step.
    fn before(&self, stream: &Stream, run: &Run, l: usize) -> Result<()> {
        let at = self.at.layers[l];
        self.norm(stream, at.norm1, 0, run.rows)?;
        let qkv = self.scratch.device_ptr();
        self.gemm(stream, self.y.device_ptr(), at.qkv[0], Some(at.qkv[1]), 0, qkv, run.rows, Epilogue::Plain, 1.0)?;
        let cfg = LaunchConfig::linear(vk::elem_grid(run.rows * WIDTH), vk::THREADS);
        let (ids, turn) = (self.ids.device_ptr(), self.turn.device_ptr());
        // SAFETY: the parameters are muse_vit_turn's.
        unsafe { stream.launch(&self.k.turn, &cfg, &mut args![qkv, ids, turn, run.rows as i32])? };
        Ok(())
    }

    /// The attention of entries `from .. from + n` of the list.
    fn attend(&self, stream: &Stream, from: usize, n: usize) -> Result<()> {
        let cfg = LaunchConfig { grid: (n as u32, vk::HEADS as u32, 1), block: (vk::ATTEND_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
        let (qkv, tiles, y) = (self.scratch.device_ptr(), self.tiles.device_ptr() + 16 * from as u64, self.y.device_ptr());
        // SAFETY: the parameters are muse_vit_attend's.
        unsafe { stream.launch(&self.k.attend, &cfg, &mut args![qkv, tiles, y])? };
        Ok(())
    }

    /// The product behind the attention, and the MLP.
    fn rest(&self, stream: &Stream, run: &Run, l: usize) -> Result<()> {
        let (at, rows) = (self.at.layers[l], run.rows);
        let (x, y, inner) = (self.x.device_ptr(), self.y.device_ptr(), self.scratch.device_ptr());
        self.gemm(stream, y, at.proj[0], Some(at.proj[1]), x, x, rows, Epilogue::Add, 1.0)?;
        self.norm(stream, at.norm2, 0, rows)?;
        self.gemm(stream, y, at.fc1[0], Some(at.fc1[1]), 0, inner, rows, Epilogue::Gelu, self.factor[l])?;
        self.gemm(stream, inner, at.fc2[0], Some(at.fc2[1]), x, x, rows, Epilogue::Add, 1.0)
    }

    /// The last norm, which puts the patches into the order of the cells; the adapter, the projection and the RMS norm.
    fn last(&self, stream: &Stream, run: &Run) -> Result<()> {
        let cells = run.rows / 4;
        self.norm(stream, self.at.post, self.cells.device_ptr(), run.rows)?;
        // Four rows of patches are one row of a cell.
        let [a, b, z] = [0, cells * ADAPTER, 2 * cells * ADAPTER].map(|at| bf16_at(&self.scratch, at));
        self.gemm(stream, self.y.device_ptr(), self.at.g1, None, 0, a, cells, Epilogue::Gelu, 1.0)?;
        self.gemm(stream, a, self.at.g2, None, 0, b, cells, Epilogue::Gelu, 1.0)?;
        self.gemm(stream, b, self.at.last, None, 0, z, cells, Epilogue::Plain, 1.0)?;
        let (gain, out, ld, whole) = (bf16_at(&self.weights, self.at.len), self.out.device_ptr(), OUT as i32, 1i32);
        // SAFETY: the parameters are muse_norm's.
        unsafe { stream.launch(&self.k.rms, &LaunchConfig::linear(cells as u32, NORM_THREADS), &mut args![z, ld, gain, whole, out, ld])? };
        Ok(())
    }
}

const _: () = assert!(CELL == 4 * WIDTH && 2 * ADAPTER + OUT <= 4 * MLP && PATCH_IN <= MLP && 3 * WIDTH <= MLP);

/// Expands every tensor on eight threads and copies each into its place. At most as many as threads wait at a time, so the host holds under 1 GiB.
fn upload(from: &Weights, to: &DeviceBuffer<u16>) -> Result<()> {
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let (tx, rx) = std::sync::mpsc::sync_channel(0);
        for _ in 0..8 {
            let (tx, next) = (tx.clone(), &next);
            s.spawn(move || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= from.layout.tensors.len() || tx.send((i, from.read(i))).is_err() {
                    return;
                }
            });
        }
        drop(tx);
        let mut copied = 0;
        for (i, values) in rx {
            let values = values?;
            // SAFETY: `read` gives as many values as the layout keeps for the tensor, and the call returns when they are read. `with_pairs` waits for the copies.
            let rc = unsafe { sys::cuMemcpyHtoD_v2(bf16_at(to, from.layout.tensors[i].at), values.as_ptr().cast(), 2 * values.len()) };
            cuda(rc, "weight upload")?;
            copied += 1;
        }
        if copied == from.layout.tensors.len() { Ok(()) } else { Err(Error::Other(format!("pictures: only {copied} tensors were read"))) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_takes_every_piece_once_and_in_order() {
        for (patches, steps) in [(4, 52), (800, 52), (8192, 52), (8196, 78), (10_764, 78), (16_384, 104)] {
            let p: Vec<Piece> = pieces(patches, PAIRS).collect();
            assert_eq!((p.len(), step_count(patches, 0)), (steps, steps), "{patches} patches");
            assert_eq!((p[0], p[steps - 1]), (Piece::Begin, Piece::End));
            let mut layer = 0;
            for piece in &p[1..steps - 1] {
                match *piece {
                    Piece::Layer(l) | Piece::Rest(l) => {
                        assert_eq!(l, layer);
                        layer += 1;
                    }
                    Piece::Attend(l, _) => assert!(l == layer && sees_all(l)),
                    _ => panic!("{piece:?} between the layers"),
                }
            }
            assert_eq!(layer, LAYERS);
        }
        assert_eq!((0..LAYERS).filter(|&l| sees_all(l)).collect::<Vec<_>>(), [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49]);
    }

    #[test]
    fn the_lists_of_every_picture_fit() {
        let (mut most, mut pictures) = (0, 0);
        for h in (2..=vk::MAX_SIDE).step_by(2) {
            for w in (2..=(MOST_PATCHES / h).min(vk::MAX_SIDE)).step_by(2) {
                let sides = |n: usize| (0..n).step_by(32).map(move |a| 32.min(n - a));
                let windows: usize = sides(h).flat_map(|a| sides(w).map(move |b| (a * b).div_ceil(vk::TILE_ROWS))).sum();
                most = most.max(windows + (h * w).div_ceil(vk::TILE_ROWS));
                pictures += 1;
            }
        }
        println!("{pictures} sizes, at most {most} entries of {}", sizes(MOST_PATCHES).tiles);
        assert!(pictures > 10_000 && most <= sizes(MOST_PATCHES).tiles);
    }

    #[test]
    fn grids_and_copies_are_checked() {
        assert_eq!(check_grid(&[[1, 4, 6]], 24 * PATCH_IN, 64).unwrap(), (4, 6));
        for (grid, values) in [([1, 3, 4], 12), ([1, 0, 4], 0), ([2, 4, 4], 32), ([1, 10, 8], 80), ([1, 4, 6], 23), ([1, 2, 8194], 16_388)] {
            assert!(check_grid(&[grid], values * PATCH_IN, 64).is_err(), "{grid:?}");
        }
        assert!(check_grid(&[], 0, 64).is_err() && check_grid(&[[1, 2, 2], [1, 2, 2]], 8 * PATCH_IN, 64).is_err());
        assert_eq!(copy_span(6, 2, 4, 1, 5 * OUT).unwrap(), (2 * OUT, OUT, 4 * OUT));
        assert!(copy_span(6, 3, 4, 0, 9 * OUT).is_err() && copy_span(6, 2, 4, 2, 5 * OUT).is_err() && copy_span(6, usize::MAX, 2, 0, OUT).is_err());
    }

    #[test]
    fn the_memory_for_the_largest_picture() {
        println!("buffers {} bytes, {} of them pinned; weights {}", buffer_bytes(MOST_PATCHES), pinned_bytes(MOST_PATCHES), weight_bytes());
        assert_eq!((pinned_bytes(MOST_PATCHES), weight_bytes()), (38_683_648, 3_845_277_696));
    }
}
