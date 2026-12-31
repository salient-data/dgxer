//! The prompt kernels in the order of a pass: a chunk of up to 4,096 rows of one or more sessions through all layers. The attention and its products
//! give decode's bits; the MLP runs in NVFP4 on both sides, with a scale for each row.
//!
//! Every launch waits for the one before it, as in [`crate::forward`]. The keys and values go to the same pages.

use std::ffi::{CStr, c_void};
use std::sync::Arc;

use dgx_engine::staging::Staging;
use dgx_gpu::{Context, DeviceBuffer, Function, LaunchConfig, Module, Stream, args};
use dgx_kernels::muse as k;
use dgx_shapes::HIDDEN;

use crate::draft::pass::{Free, Of};
use crate::draft::{Drafting, Taps};
use crate::forward::{ATTN, GATE, INNER, Matrix, Plan, QUERIES, c, function, zeros};
use crate::rows::Seq;
use crate::{Error, Result, VOCAB, make_room};

struct Kernels {
    embed: Function,
    norm: Function,
    norm_add: Function,
    gemm16: Function,
    quant: Function,
    gemm4: Function,
    swiglu: Function,
    prep: Function,
    attend: Function,
}

pub struct Prompt {
    fns: Kernels,
    most: usize,
    width: usize,
    rows: usize,
    list: Vec<Seq>,
    /// Pinned memory for what the host writes for a chunk.
    ring: Staging,
    tokens: DeviceBuffer<u32>,
    seqs: DeviceBuffer<i32>,
    /// The sessions' rows of both page tables: of the global layers, and from `sessions * width` on of the window layers.
    table: DeviceBuffer<i32>,
    turn: DeviceBuffer<f32>,
    /// The state between two layers, `[rows][6656]` BF16.
    pub h: DeviceBuffer<u16>,
    /// After [`Prompt::run`]: the rows that the head reads, `[rows][6656]` BF16.
    pub x: DeviceBuffer<u16>,
    y: DeviceBuffer<f32>,
    q: DeviceBuffer<u16>,
    scratch: DeviceBuffer<f32>,
    a: DeviceBuffer<u16>,
    /// A row in NVFP4: codes, block scales, and the row's scale. For the MLP's inputs and then for its inner values.
    codes: DeviceBuffer<u8>,
    blocks: DeviceBuffer<u8>,
    /// One more than a chunk has rows, for a list that is read one place too far.
    scale: DeviceBuffer<f32>,
    /// The MLP's inner values, `[rows][19968]` BF16.
    pub inner: DeviceBuffer<u16>,
    out: DeviceBuffer<f32>,
    /// As [`crate::forward::Forward::taps`].
    pub taps: Option<Taps>,
}

/// Bytes of a chunk's four lists in the ring: tokens, sessions and their pages in both caches, each with room to its next place.
fn staged(rows: usize, sessions: usize, width: usize) -> usize {
    4 * rows + 16 * sessions + 2 * 4 * sessions * width + 4 * 256
}

impl Prompt {
    /// Device bytes of the buffers for chunks of `rows` rows.
    pub fn bytes(rows: usize) -> usize {
        rows * (2 * HIDDEN * 2 + ATTN * 4 + 2 * QUERIES * 2 + INNER / 2 + INNER / 16 + 4 + INNER * 2 + HIDDEN * 4 + 4) + 4 * k::attend_pf_scratch(k::GEMV_GRID)
    }

    /// Buffers for chunks of `most` rows, of `sessions` sessions with at most `width` pages each.
    pub fn new(ctx: &Arc<Context>, module: &Arc<Module>, most: usize, sessions: usize, width: usize) -> Result<Self> {
        if !(1..=k::GEMM_ROWS).contains(&most) {
            return Err(Error::Other(format!("chunks of {most} rows, allowed are 1 to {}", k::GEMM_ROWS)));
        }
        let f = |name: &CStr| function(module, name);
        let fns = Kernels {
            embed: f(k::EMBED)?,
            norm: f(k::NORM)?,
            norm_add: f(k::NORM_ADD)?,
            gemm16: f(k::GEMM16)?,
            quant: f(k::QUANT)?,
            gemm4: f(k::GEMM4)?,
            swiglu: f(k::GEMM4_SWIGLU)?,
            prep: f(k::PREP)?,
            attend: f(k::ATTEND_PF)?,
        };
        let angles = k::turn_table();
        let mut turn = DeviceBuffer::alloc(ctx, angles.len())?;
        turn.copy_from_host(&angles)?;
        Ok(Prompt {
            fns,
            most,
            width,
            rows: 0,
            list: Vec::new(),
            // The launch queue holds about two chunks; four fit here.
            ring: Staging::with_bytes(ctx, 4 * staged(most, sessions, width))?,
            tokens: zeros(ctx, most)?,
            seqs: zeros(ctx, 4 * sessions)?,
            table: zeros(ctx, 2 * sessions * width)?,
            turn,
            h: zeros(ctx, most * HIDDEN)?,
            x: zeros(ctx, most * HIDDEN)?,
            y: zeros(ctx, most * ATTN)?,
            q: zeros(ctx, most * QUERIES)?,
            scratch: zeros(ctx, k::attend_pf_scratch(k::GEMV_GRID))?,
            a: zeros(ctx, most * QUERIES)?,
            codes: zeros(ctx, most * INNER / 2)?,
            blocks: zeros(ctx, most * INNER / 16)?,
            scale: zeros(ctx, most + 1)?,
            inner: zeros(ctx, most * INNER)?,
            out: zeros(ctx, most * HIDDEN)?,
            taps: None,
        })
    }

    /// The most rows of a chunk.
    pub fn most(&self) -> usize {
        self.most
    }

    /// The rows of the next launches, as [`crate::forward::Forward::set_rows`]. The device takes them in stream order: launches of the chunk before, and
    /// rounds of other sessions, may still be queued.
    pub fn set_rows(&mut self, s: &Stream, tokens: &[u32], list: &[Seq], tables: [&[i32]; 2]) -> Result<()> {
        if tokens.is_empty() || tokens.len() > self.most {
            return Err(Error::Other(format!("{} rows in a chunk, allowed are 1 to {}", tokens.len(), self.most)));
        }
        if let Some(t) = tokens.iter().find(|t| **t as usize >= VOCAB) {
            return Err(Error::Other(format!("token {t} of {VOCAB}")));
        }
        if list.is_empty() || 4 * list.len() > self.seqs.len() || tables.iter().any(|t| t.len() != list.len() * self.width) {
            return Err(Error::Other(format!("{} sessions with {:?} table entries, room for {} of {} pages", list.len(), tables.map(<[i32]>::len), self.seqs.len() / 4, self.width)));
        }
        let raw: Vec<[usize; 3]> = list.iter().map(|s| [s.row, s.rows, s.pos]).collect();
        for window in [false, true] {
            k::check_seqs(self.seqs.device_ptr(), self.table_of(window), &raw, self.width, tokens.len());
        }
        make_room(&mut self.ring, s, staged(tokens.len(), list.len(), self.width))?;
        self.ring.upload(s, self.tokens.device_ptr(), tokens)?;
        self.ring.upload(s, self.seqs.device_ptr(), &list.iter().flat_map(Seq::raw).collect::<Vec<_>>())?;
        for (window, table) in [false, true].into_iter().zip(tables) {
            self.ring.upload(s, self.table_of(window), table)?;
        }
        (self.rows, self.list) = (tokens.len(), list.to_vec());
        Ok(())
    }

    /// The page table that this kind of layer reads.
    fn table_of(&self, window: bool) -> u64 {
        self.table.device_ptr() + if window { 2 * self.table.len() as u64 } else { 0 }
    }

    fn launch(&self, s: &Stream, f: &Function, grid: u32, threads: u32, smem: u32, args: &mut [*mut c_void]) -> Result<()> {
        let cfg = LaunchConfig { grid: (grid, 1, 1), block: (threads, 1, 1), shared_mem_bytes: smem, pdl: true };
        // SAFETY: each caller below passes the kernel's own argument list, checked by its `check_*`; the buffers live as long as `self` and the plan.
        Ok(unsafe { s.launch(f, &cfg, args) }?)
    }

    fn gemm16(&self, s: &Stream, w: Matrix, (outputs, inputs): (usize, usize), x: u64, y: u64) -> Result<()> {
        k::check_gemm16(x, inputs, self.rows, outputs, inputs, y, outputs);
        let (tile_rows, tiles, ldx, rows, ldy) = (c(outputs / k::TILE_ROWS), c(inputs / k::TILE_K), c(inputs), c(self.rows), c(outputs));
        self.launch(s, &self.fns.gemm16, k::GEMV_GRID, k::GEMM_THREADS, k::GEMM16_SMEM_BYTES, &mut args![w.at, tile_rows, tiles, w.scale2, x, ldx, rows, y, ldy])
    }

    /// `x` to NVFP4, then the product with `w`; `name`: [`k::GEMM4`] or its SwiGLU form. `off`: [`crate::forward::Layer::scale_rows`].
    #[allow(clippy::too_many_arguments)]
    fn gemm4(&self, s: &Stream, name: &CStr, w: Matrix, (outputs, inputs): (usize, usize), x: u64, y: u64, ldy: usize, off: usize) -> Result<()> {
        let (codes, blocks, scale) = (self.codes.device_ptr(), self.blocks.device_ptr(), self.scale.device_ptr());
        let (n, rows, tile_rows, tiles) = (c(inputs), c(self.rows), c(outputs / k::TILE_ROWS), c(inputs / k::TILE_K));
        k::check_quant(x, inputs, self.rows, inputs, codes);
        self.launch(s, &self.fns.quant, self.rows as u32, k::QUANT_THREADS, 0, &mut args![x, n, rows, n, codes, blocks, scale])?;
        k::check_gemm4(name, codes, blocks, self.rows, outputs, inputs, y, ldy);
        assert!(off <= 1, "the list of row scales has one spare entry");
        let scale = scale + 4 * off as u64;
        let (f, ldy) = (if name == k::GEMM4_SWIGLU { &self.fns.swiglu } else { &self.fns.gemm4 }, c(ldy));
        self.launch(s, f, k::GEMV_GRID, k::GEMM_THREADS, k::GEMM4_SMEM_BYTES, &mut args![w.at, tile_rows, tiles, w.scale2, codes, blocks, scale, rows, y, ldy])
    }

    fn add(&self, s: &Stream, w: u64, w2: u64, whole: bool) -> Result<()> {
        let (h, out, x, ld, whole) = (self.h.device_ptr(), self.out.device_ptr(), self.x.device_ptr(), c(HIDDEN), i32::from(whole));
        k::check_norm_add(h, HIDDEN, out, HIDDEN, w, w2, x, HIDDEN);
        self.launch(s, &self.fns.norm_add, self.rows as u32, k::NORM_THREADS, 0, &mut args![h, ld, out, ld, w, w2, whole, x, ld])
    }

    /// The rows that the next product reads: the state's norm with the gain at `w`.
    pub fn norm(&self, s: &Stream, w: u64) -> Result<()> {
        let (h, x, ld, whole) = (self.h.device_ptr(), self.x.device_ptr(), c(HIDDEN), 0i32);
        k::check_norm(h, HIDDEN, w, x, HIDDEN);
        self.launch(s, &self.fns.norm, self.rows as u32, k::NORM_THREADS, 0, &mut args![h, ld, w, whole, x, ld])
    }

    /// The tokens' rows become the state. A picture's rows then take the places of theirs ([`crate::sight::Store::write`]).
    pub fn embed(&self, s: &Stream, p: &Plan) -> Result<()> {
        let (t, codes, h, ld) = (self.tokens.device_ptr(), p.embed.at, self.h.device_ptr(), c(HIDDEN));
        let scales = codes + (VOCAB * HIDDEN / 2) as u64;
        k::check_embed(t, codes, h, HIDDEN);
        self.launch(s, &self.fns.embed, self.rows as u32, k::NORM_THREADS, 0, &mut args![t, codes, scales, p.embed.scale2, h, ld])
    }

    /// The first norm, from the state in front of layer 0.
    pub fn enter(&self, s: &Stream, p: &Plan) -> Result<()> {
        self.norm(s, p.layers[0].norms[0])
    }

    /// Layer `l`, from the normed rows that [`Prompt::enter`] or the layer before left.
    pub fn layer(&self, s: &Stream, p: &Plan, l: usize) -> Result<()> {
        self.attention(s, p, l)?;
        self.mlp(s, p, l)?;
        self.taps.as_ref().map_or(Ok(()), |t| t.behind(s, l, &self.h, self.rows))
    }

    /// Layer `l` up to the state behind the attention, and the norm that the MLP reads.
    pub fn attention(&self, s: &Stream, p: &Plan, l: usize) -> Result<()> {
        let d = &p.layers[l];
        let (x, y, q, a, out) = (self.x.device_ptr(), self.y.device_ptr(), self.q.device_ptr(), self.a.device_ptr(), self.out.device_ptr());
        let (seqs, own) = (self.seqs.device_ptr(), self.table_of(d.window));
        let (table, turn) = (if d.table == 0 { own } else { d.table }, if d.turn { self.turn.device_ptr() } else { 0 });
        let (n, width, ld, window) = (c(self.list.len()), c(self.width), c(ATTN), i32::from(d.window));

        self.gemm16(s, d.attn_in, (ATTN, HIDDEN), x, y)?;
        k::check_prep(y, ATTN, turn, q, d.kv);
        self.launch(s, &self.fns.prep, self.rows as u32, k::PREP_THREADS, 0, &mut args![y, ld, seqs, n, table, width, turn, q, d.kv])?;
        let (gate, scratch, ldy) = (y + 4 * (GATE + d.gate_rows * ATTN) as u64, self.scratch.device_ptr(), c(QUERIES));
        k::check_attend_pf(self.rows, q, gate, ATTN, d.kv, scratch, a, QUERIES);
        self.launch(
            s,
            &self.fns.attend,
            k::GEMV_GRID,
            k::ATTEND_THREADS,
            k::ATTEND_SMEM_BYTES,
            &mut args![q, gate, ld, seqs, n, table, width, d.kv, window, scratch, a, ldy],
        )?;
        self.gemm16(s, d.attn_out, (HIDDEN, QUERIES), a, out)?;
        self.add(s, d.norms[1], d.norms[2], false)
    }

    /// The MLP of layer `l`, from its normed rows to the state behind the layer, and the norm that the next step reads.
    pub fn mlp(&self, s: &Stream, p: &Plan, l: usize) -> Result<()> {
        let d = &p.layers[l];
        let (x, inner, out) = (self.x.device_ptr(), self.inner.device_ptr(), self.out.device_ptr());
        self.gemm4(s, k::GEMM4_SWIGLU, d.mlp_in, (2 * INNER, HIDDEN), x, inner, INNER, d.scale_rows)?;
        self.gemm4(s, k::GEMM4, d.mlp_out, (HIDDEN, INNER), inner, out, HIDDEN, d.scale_rows)?;
        match p.layers.get(l + 1) {
            Some(next) => self.add(s, d.norms[3], next.norms[0], false),
            None => self.add(s, d.norms[3], p.final_norm, true),
        }
    }

    /// As [`crate::forward::Forward::draft_keys`], for the chunk's rows.
    pub fn draft_keys(&self, s: &Stream, d: &Drafting) -> Result<()> {
        let taps = self.taps.as_ref().ok_or_else(|| Error::Other("a drafter without the states it reads".into()))?;
        let (of, free) = (Of { list: self.seqs.device_ptr(), n: self.list.len() }, Free { sums: self.out.device_ptr(), x: self.x.device_ptr(), y: self.y.device_ptr() });
        d.pass.keys(s, &d.weighed, self.turn.device_ptr(), taps, self.rows, of, free, &|w, size, x, y| self.gemm16(s, w, size, x, y))
    }

    /// The whole pass without a head: afterwards `x` holds the normed last state of every row.
    pub fn run(&self, s: &Stream, p: &Plan) -> Result<()> {
        // The buffers have no spare row for a gate that is moved.
        assert!(p.layers.iter().all(|d| d.gate_rows == 0), "a moved gate is a fault of the decode path's test");
        self.embed(s, p)?;
        self.enter(s, p)?;
        (0..p.layers.len()).try_for_each(|l| self.layer(s, p, l))
    }
}
