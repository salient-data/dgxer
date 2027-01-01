//! What the drafter computes: the keys and values of accepted tokens, and the 15 drafts of a block of 16 places. Each kernel's part of the
//! equations stands in `kernels/muse/draft_math.cu`.
//!
//! Every launch waits for the one before it, as in [`crate::forward`]. The products with NVFP4 weights are the big model's kernel.

use std::ffi::{CStr, c_void};
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Function, LaunchConfig, Module, Stream, args};
use dgx_kernels::muse::{self as m, draft as k};
use dgx_loader::Weights;
use dgx_shapes::HIDDEN;

use super::{Rings, TAPPED, Taps};
use crate::forward::{INNER, Matrix, Plan, QUERIES, c, function, zeros};
use crate::rows::pieces;
use crate::{Error, Result, VOCAB};

/// Places of all blocks of a round, and those of them that draft.
const PLACES: usize = k::LANES * k::BLOCK;
const DRAFTED: usize = k::LANES * k::DRAFTS;
/// BF16 values of a place's own keys and values.
const OWN: usize = k::KV_HEADS * 256;

/// What the launches of one of the drafter's layers read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    /// Its outputs: keys and values, then the queries. The first [`k::KV_IN`] of them are a matrix of their own.
    pub attn_in: Matrix,
    pub attn_out: Matrix,
    pub mlp_in: Matrix,
    pub mlp_out: Matrix,
    /// Before the attention, before the MLP: whole gains.
    pub norms: [u64; 2],
    /// Gains of the queries, then of the keys.
    pub head_norms: u64,
    /// Of the attention, of the MLP: the projection that gives a place's coefficients, and what they are added to, `[2 sides][2 taps][6656]`.
    pub conv: [u64; 2],
    pub base: [u64; 2],
}

/// The addresses of the drafter's weights.
#[derive(Clone, Debug, PartialEq)]
pub struct Weighed {
    /// The projection of the five states.
    pub fc: Matrix,
    pub layers: Vec<Layer>,
    /// Behind the projection, before the head.
    pub norms: [u64; 2],
    /// The selector: the projection of a place, and the tokens' rows as predecessor and as successor.
    pub hidden: u64,
    pub pred: u64,
    pub succ: u64,
}

impl Weighed {
    /// `at`: a packed entry's address. `scales`: the floats of an entry.
    pub fn new(at: impl Fn(&str) -> Option<u64>, scales: impl Fn(&str) -> Result<Vec<f32>>) -> Result<Self> {
        let find = |name: &str| at(name).ok_or_else(|| Error::Other(format!("the drafter's packed file has no {name}")));
        let row = (2 * HIDDEN) as u64;
        let fc = scales("D.fc.scale2")?;
        let [scale2] = fc[..] else { return Err(Error::Other(format!("D.fc.scale2 holds {} values, expected 1", fc.len()))) };
        let layers = (0..k::LAYERS)
            .map(|l| {
                let s = scales(&format!("D{l}.scale2"))?;
                let [ai, ao, mi, mo] = s[..] else { return Err(Error::Other(format!("D{l}.scale2 holds {} values, expected 4", s.len()))) };
                let e = |name: &str| find(&format!("D{l}.{name}"));
                let matrix = |name: &str, scale2: f32| Ok::<_, Error>(Matrix { at: e(name)?, scale2 });
                let (norms, base) = (e("norms")?, e("conv_base")?);
                Ok(Layer {
                    attn_in: matrix("attn.in", ai)?,
                    attn_out: matrix("attn.out", ao)?,
                    mlp_in: matrix("mlp.in", mi)?,
                    mlp_out: matrix("mlp.out", mo)?,
                    norms: [norms, norms + row],
                    head_norms: e("head_norms")?,
                    conv: [e("attn.conv")?, e("mlp.conv")?],
                    base: [base, base + 4 * row],
                })
            })
            .collect::<Result<_>>()?;
        let norms = find("D.norms")?;
        Ok(Weighed { fc: Matrix { at: find("D.fc")?, scale2 }, layers, norms: [norms, norms + row], hidden: find("D.select.hidden")?, pred: find("D.select.pred")?, succ: find("D.select.succ")? })
    }

    pub fn of(w: &Weights) -> Result<Self> {
        Weighed::new(|name| w.ptr(name), |name| Ok(w.read(name)?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes"))).collect()))
    }
}

struct Kernels {
    gemv: Function,
    embed: Function,
    wide: Function,
    norm: Function,
    heads: Function,
    gemm: Function,
    conv: Function,
    conv_add: Function,
    attend: Function,
    silu: Function,
    top: Function,
    walk: Function,
}

/// Work buffers of a big model's pass that are free once its last layer and its head have run.
#[derive(Clone, Copy, Debug)]
pub struct Free {
    /// `[rows][6656]` FP32.
    pub sums: u64,
    /// `[rows][6656]` BF16.
    pub x: u64,
    /// `[rows][2048]` FP32.
    pub y: u64,
}

/// Whose rows a pass holds: `n` sessions at `list` on the device, {first row, rows, position of the first row, ..}.
#[derive(Clone, Copy, Debug)]
pub struct Of {
    pub list: u64,
    pub n: usize,
}

/// The drafter's kernels and the buffers of its blocks.
pub struct Pass {
    fns: Kernels,
    /// The blocks, `[8]` {lane, position of the first place, last accepted token, 0}, how many they are, and the tokens at their places, `[8][16]`.
    pub list: DeviceBuffer<i32>,
    pub count: DeviceBuffer<u32>,
    pub tokens: DeviceBuffer<i32>,
    /// The state, `[128][6656]` FP32, and the same rounded.
    state: DeviceBuffer<f32>,
    h: DeviceBuffer<u16>,
    x: DeviceBuffer<u16>,
    /// The convolutions' coefficients, `[128][2 sides][2 taps][416]` BF16, and what they leave.
    d: DeviceBuffer<u16>,
    a: DeviceBuffer<u16>,
    /// Sums of the products into heads and into the MLP, `[128][39936]` FP32 at most.
    y: DeviceBuffer<f32>,
    q: DeviceBuffer<u16>,
    own: DeviceBuffer<u16>,
    inner: DeviceBuffer<u16>,
    out: DeviceBuffer<f32>,
    /// The head's sums of 64 places at a time.
    z: DeviceBuffer<f32>,
    /// The selector's vector of each place that drafts, `[120][256]` at most, and its 16 candidates. The places of a round stand without gaps.
    pub place: DeviceBuffer<u16>,
    pub top: DeviceBuffer<i32>,
    pub value: DeviceBuffer<u16>,
    /// `[8][15]`.
    pub drafts: DeviceBuffer<i32>,
}

impl Pass {
    /// Bytes of its buffers on the device.
    pub const BYTES: usize = 4 * (4 * k::LANES + 1 + PLACES + DRAFTED)
        + PLACES * (4 * HIDDEN + 3 * 2 * HIDDEN + 2 * k::CONV + 4 * 2 * INNER + 2 * QUERIES + 2 * OWN + 2 * INNER + 4 * HIDDEN)
        + 4 * m::GEMV_ROWS * VOCAB
        + DRAFTED * (2 * k::RANK + 6 * k::TOP);

    pub fn new(ctx: &Arc<Context>, module: &Arc<Module>) -> Result<Self> {
        let f = |name: &CStr| function(module, name);
        let fns = Kernels {
            gemv: f(m::GEMV)?,
            embed: f(k::EMBED)?,
            wide: f(k::WIDE)?,
            norm: f(k::NORM)?,
            heads: f(k::HEADS)?,
            gemm: f(k::GEMM)?,
            conv: f(k::CONVOLVE)?,
            conv_add: f(k::CONVOLVE_ADD)?,
            attend: f(k::ATTEND)?,
            silu: f(k::SILU)?,
            top: f(k::TOP16)?,
            walk: f(k::WALK)?,
        };
        Ok(Pass {
            fns,
            list: zeros(ctx, 4 * k::LANES)?,
            count: zeros(ctx, 1)?,
            tokens: zeros(ctx, PLACES)?,
            state: zeros(ctx, PLACES * HIDDEN)?,
            h: zeros(ctx, PLACES * HIDDEN)?,
            x: zeros(ctx, PLACES * HIDDEN)?,
            d: zeros(ctx, PLACES * k::CONV)?,
            a: zeros(ctx, PLACES * HIDDEN)?,
            y: zeros(ctx, PLACES * 2 * INNER)?,
            q: zeros(ctx, PLACES * QUERIES)?,
            own: zeros(ctx, PLACES * OWN)?,
            inner: zeros(ctx, PLACES * INNER)?,
            out: zeros(ctx, PLACES * HIDDEN)?,
            z: zeros(ctx, m::GEMV_ROWS * VOCAB)?,
            place: zeros(ctx, DRAFTED * k::RANK)?,
            top: zeros(ctx, DRAFTED * k::TOP)?,
            value: zeros(ctx, DRAFTED * k::TOP)?,
            drafts: zeros(ctx, DRAFTED)?,
        })
    }

    fn launch(&self, s: &Stream, f: &Function, grid: (u32, u32), threads: u32, smem: u32, args: &mut [*mut c_void]) -> Result<()> {
        let cfg = LaunchConfig { grid: (grid.0, grid.1, 1), block: (threads, 1, 1), shared_mem_bytes: smem, pdl: true };
        // SAFETY: each caller below passes the kernel's own argument list for rows inside its buffers, which live as long as `self`, the weights and the
        // caller's.
        Ok(unsafe { s.launch(f, &cfg, args) }?)
    }

    fn rowwise(&self, s: &Stream, f: &Function, rows: usize, args: &mut [*mut c_void]) -> Result<()> {
        self.launch(s, f, (rows as u32, 1), k::ROW_THREADS, 0, args)
    }

    /// A product with NVFP4 weights for any number of rows, 64 in a launch.
    pub fn product(&self, s: &Stream, w: Matrix, (outputs, inputs): (usize, usize), x: u64, y: u64, rows: usize) -> Result<()> {
        let (tile_rows, tiles, ldx, ldy) = (c(outputs / m::TILE_ROWS), c(inputs / m::TILE_K), c(inputs), c(outputs));
        for r in pieces(rows, m::GEMV_ROWS) {
            let (x, y, n) = (x + (2 * r.start * inputs) as u64, y + (4 * r.start * outputs) as u64, c(r.len()));
            m::check_gemv(m::GEMV, x, inputs, r.len(), outputs, inputs, outputs);
            self.launch(s, &self.fns.gemv, (m::gemv_grid(outputs, r.len()), 1), m::GEMV_THREADS, m::GEMV_SMEM_BYTES, &mut args![w.at, tile_rows, tiles, w.scale2, x, ldx, n, y, ldy])?;
        }
        Ok(())
    }

    /// A product with BF16 weights, rounded.
    fn gemm(&self, s: &Stream, w: u64, outputs: usize, x: u64, y: u64, rows: usize) -> Result<()> {
        k::check_rows("activations", x, HIDDEN, HIDDEN, 2);
        let (ld, n, ldy) = (c(HIDDEN), c(rows), c(outputs));
        self.launch(s, &self.fns.gemm, k::gemm_grid(outputs, HIDDEN, rows), k::GEMM_THREADS, 0, &mut args![x, ld, n, w, ld, y, ldy])
    }

    /// `rounded`: the norm reads bf(v). `h`: where bf(v) goes, 0: nowhere.
    #[allow(clippy::too_many_arguments)]
    fn norm(&self, s: &Stream, v: u64, rounded: bool, w: u64, x: u64, h: u64, rows: usize) -> Result<()> {
        k::check_rows("a state", v, HIDDEN, HIDDEN, 4);
        k::check_rows("normed rows", x, HIDDEN, HIDDEN, 2);
        let (ld, rounded) = (c(HIDDEN), i32::from(rounded));
        self.rowwise(s, &self.fns.norm, rows, &mut args![v, ld, rounded, w, x, ld, h, ld])
    }

    /// The five states of a pass's rows become keys and values of the drafter's layers, which wait in `taps` for [`Rings::keep`]. `product`: the big model's
    /// product for these rows, by its decode kernel or its prompt kernel; both give the same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn keys(&self, s: &Stream, w: &Weighed, turn: u64, taps: &Taps, rows: usize, of: Of, on: Free, product: &dyn Fn(Matrix, (usize, usize), u64, u64) -> Result<()>) -> Result<()> {
        assert!(rows > 0 && rows * TAPPED <= taps.at.len() && of.n > 0 && of.list.is_multiple_of(16), "keys of {rows} rows, {} sessions", of.n);
        product(w.fc, (HIDDEN, TAPPED), taps.at.device_ptr(), on.sums)?;
        self.norm(s, on.sums, true, w.norms[0], on.x, 0, rows)?;
        for (l, d) in w.layers.iter().enumerate() {
            product(d.attn_in, (k::KV_IN, HIDDEN), on.x, on.y)?;
            let kv = taps.waiting.device_ptr() + (2 * l * OWN) as u64;
            self.heads(s, on.y, k::KV_IN, of, false, turn, d.head_norms, 0, (kv, k::TOKEN), rows)?;
        }
        Ok(())
    }

    /// `blocks`: the list names blocks of 16 places, else runs of rows. `q`: 0 for rows without queries.
    #[allow(clippy::too_many_arguments)]
    fn heads(&self, s: &Stream, y: u64, ldy: usize, of: Of, blocks: bool, turn: u64, w: u64, q: u64, (kv, ldkv): (u64, usize), rows: usize) -> Result<()> {
        k::check_rows("keys and values", kv, ldkv, OWN, 2);
        let (ldy, n, blocks, ldkv) = (c(ldy), c(of.n), i32::from(blocks), c(ldkv));
        self.launch(s, &self.fns.heads, (rows as u32, 1), k::HEADS_THREADS, 0, &mut args![y, ldy, of.list, n, blocks, turn, w, q, kv, ldkv])
    }

    /// One part of a layer, 0: the attention, 1: the MLP. The convolution's two sides stand around `inside`, which reads `a` and leaves its last sums in `out`.
    fn around(&self, s: &Stream, d: &Layer, part: usize, rows: usize, inside: impl FnOnce() -> Result<()>) -> Result<()> {
        let (state, h, x) = (self.state.device_ptr(), self.h.device_ptr(), self.x.device_ptr());
        let (own, a, out) = (self.d.device_ptr(), self.a.device_ptr(), self.out.device_ptr());
        let (base, ld, ldd) = (d.base[part], c(HIDDEN), c(k::CONV));
        self.norm(s, state, false, d.norms[part], x, h, rows)?;
        self.gemm(s, d.conv[part], k::CONV, x, own, rows)?;
        self.rowwise(s, &self.fns.conv, rows, &mut args![x, ld, base, own, ldd, a, ld])?;
        inside()?;
        let (base, own) = (base + (2 * 2 * HIDDEN) as u64, own + (2 * k::SIDE) as u64);
        self.rowwise(s, &self.fns.conv_add, rows, &mut args![out, ld, base, own, ldd, h, ld, state, ld])
    }

    /// The first `places` drafts of the first `blocks` blocks of `list`, from their tokens and the rings; -1 stands behind them. The layers always see
    /// all 16 places of a block, so a draft does not depend on `places`. `big`: its embedding and its head are the drafter's too.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, s: &Stream, big: &Plan, w: &Weighed, turn: u64, rings: &Rings, blocks: usize, places: usize) -> Result<()> {
        assert!((1..=k::LANES).contains(&blocks) && (1..=k::DRAFTS).contains(&places), "{blocks} blocks, {places} places");
        let rows = blocks * k::BLOCK;
        let (list, tokens, x, state, ld) = (self.list.device_ptr(), self.tokens.device_ptr(), self.x.device_ptr(), self.state.device_ptr(), c(HIDDEN));
        let (codes, scales) = (big.embed.at, big.embed.at + (VOCAB * HIDDEN / 2) as u64);
        self.rowwise(s, &self.fns.embed, rows, &mut args![tokens, codes, scales, big.embed.scale2, x, ld])?;
        self.rowwise(s, &self.fns.wide, rows, &mut args![x, ld, state, ld])?;
        for (l, d) in w.layers.iter().enumerate() {
            self.layer(s, d, l, turn, rings, rows)?;
        }
        // The first place of a block drafts nothing, so the next ones move together, `places` for each block.
        for b in 0..blocks {
            let (from, to) = (state + (4 * (b * k::BLOCK + 1) * HIDDEN) as u64, x + (2 * b * places * HIDDEN) as u64);
            self.norm(s, from, false, w.norms[1], to, 0, places)?;
        }
        let (z, ldz, sel) = (self.z.device_ptr(), c(VOCAB), self.place.device_ptr());
        let (top, value, drafts, none) = (self.top.device_ptr(), self.value.device_ptr(), self.drafts.device_ptr(), 0u64);
        for r in pieces(blocks * places, m::GEMV_ROWS) {
            self.product(s, big.head, (VOCAB, HIDDEN), x + (2 * r.start * HIDDEN) as u64, z, r.len())?;
            let (top, value) = (top + (4 * r.start * k::TOP) as u64, value + (2 * r.start * k::TOP) as u64);
            self.launch(s, &self.fns.top, (r.len() as u32, 1), k::TOP16_THREADS, 0, &mut args![z, ldz, top, value])?;
        }
        let count = c(places);
        self.gemm(s, w.hidden, k::RANK, x, sel, blocks * places)?;
        self.launch(s, &self.fns.walk, (blocks as u32, 1), k::WALK_THREADS, 0, &mut args![top, value, sel, w.pred, w.succ, list, count, drafts, none])
    }

    fn layer(&self, s: &Stream, d: &Layer, l: usize, turn: u64, rings: &Rings, rows: usize) -> Result<()> {
        let (a, y, out) = (self.a.device_ptr(), self.y.device_ptr(), self.out.device_ptr());
        self.around(s, d, 0, rows, || {
            let (q, own, ring, layer) = (self.q.device_ptr(), self.own.device_ptr(), rings.at(), c(l));
            let (of, seen, ldq) = (Of { list: self.list.device_ptr(), n: rows / k::BLOCK }, self.inner.device_ptr(), c(QUERIES));
            self.product(s, d.attn_in, (k::ATTN_IN, HIDDEN), a, y, rows)?;
            self.heads(s, y, k::ATTN_IN, of, true, turn, d.head_norms, q, (own, OWN), rows)?;
            self.launch(s, &self.fns.attend, (of.n as u32, k::KV_HEADS as u32), k::ATTEND_THREADS, m::ATTEND_SMEM_BYTES, &mut args![q, own, ring, layer, of.list, seen, ldq])?;
            self.product(s, d.attn_out, (HIDDEN, QUERIES), seen, out, rows)
        })?;
        self.around(s, d, 1, rows, || {
            let (inner, ldy, ldx) = (self.inner.device_ptr(), c(2 * INNER), c(INNER));
            self.product(s, d.mlp_in, (2 * INNER, HIDDEN), a, y, rows)?;
            self.rowwise(s, &self.fns.silu, rows, &mut args![y, ldy, inner, ldx])?;
            self.product(s, d.mlp_out, (HIDDEN, INNER), inner, out, rows)
        })
    }

    /// For the test programs: these blocks, {lane, position of the first place, last accepted token} each, as `muse_draft_blocks` would write them.
    /// Waits for the stream.
    pub fn put(&mut self, s: &Stream, blocks: &[(usize, usize, u32)], rings: usize) -> Result<()> {
        let (list, tokens) = listed(blocks, rings);
        s.synchronize()?;
        self.list.copy_from_host(&list)?;
        self.tokens.copy_from_host(&tokens)?;
        Ok(self.count.copy_from_host(&[blocks.len() as u32])?)
    }
}

/// The two lists of [`Pass::put`]: {lane, position, last token} of each block, and the tokens of all places. `rings`: how many lanes have a ring.
fn listed(blocks: &[(usize, usize, u32)], rings: usize) -> (Vec<i32>, Vec<i32>) {
    assert!((1..=k::LANES).contains(&blocks.len()));
    let mut list = vec![0i32; 4 * k::LANES];
    let mut tokens = vec![k::MASK; PLACES];
    list.chunks_exact_mut(4).for_each(|d| d[0] = -1);
    for (i, &(lane, pos, last)) in blocks.iter().enumerate() {
        assert!(lane < rings, "block {i}: lane {lane} of {rings}");
        assert!(pos + k::BLOCK <= dgx_shapes::MAX_CTX && (last as usize) < VOCAB, "block {i} at {pos}, token {last}");
        list[4 * i..][..3].copy_from_slice(&[c(lane), c(pos), last as i32]);
        tokens[i * k::BLOCK] = last as i32;
    }
    (list, tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_names_a_lane_that_has_a_ring() {
        let (list, tokens) = listed(&[(1, 40, 7), (0, 50, 8)], 2);
        assert_eq!((&list[..12], tokens[0], tokens[k::BLOCK]), (&[1, 40, 7, 0, 0, 50, 8, 0, -1, 0, 0, 0][..], 7, 8));
        assert!(std::panic::catch_unwind(|| listed(&[(2, 40, 7)], 2)).is_err(), "an engine of two lanes has two rings");
    }
    use crate::pack::draft::{plan_draft, tests::{Z, made_up}};
    use crate::pack::tests::save;

    /// Every entry of the packed file is used, each address once, and the scales follow the packed order.
    #[test]
    fn the_drafter_takes_every_entry_once() {
        let names: Vec<String> = (0..k::LAYERS)
            .flat_map(|l| ["attn.in", "attn.out", "mlp.in", "mlp.out", "norms", "head_norms", "attn.conv", "mlp.conv", "conv_base", "scale2"].map(|n| format!("D{l}.{n}")))
            .chain(["D.fc", "D.fc.scale2", "D.norms", "D.select.hidden", "D.select.pred", "D.select.succ"].map(String::from))
            .collect();
        // The writer's own names, of its made-up drafter with two layers.
        let c = save("draft-names", &made_up());
        let mut packed: Vec<String> = plan_draft(&c.index, &Z).unwrap().manifest.entries.iter().map(|e| e.name.clone()).collect();
        let mut own: Vec<String> = names.iter().filter(|n| !["D2", "D3", "D4"].contains(&&n[..2])).cloned().collect();
        packed.sort();
        own.sort();
        assert_eq!(own, packed);
        let place = |name: &str| names.iter().position(|n| n == name).map(|i| (i as u64 + 1) << 32);
        let scales = |name: &str| {
            Ok(match name.strip_prefix('D').and_then(|n| n.strip_suffix(".scale2")).and_then(|n| n.parse::<usize>().ok()) {
                Some(l) => (0..4).map(|i| (10 * l + i) as f32).collect(),
                None => vec![1000.0],
            })
        };
        let w = Weighed::new(place, scales).unwrap();
        let mut seen = vec![w.fc.at, w.hidden, w.pred, w.succ, w.norms[0], w.norms[1]];
        assert_eq!((w.fc.scale2, w.layers.len(), w.norms[1] - w.norms[0]), (1000.0, 5, 13_312));
        for (l, d) in w.layers.iter().enumerate() {
            let at = |n: &str| place(&format!("D{l}.{n}")).unwrap();
            for (i, (m, n)) in [(d.attn_in, "attn.in"), (d.attn_out, "attn.out"), (d.mlp_in, "mlp.in"), (d.mlp_out, "mlp.out")].into_iter().enumerate() {
                assert_eq!(m, Matrix { at: at(n), scale2: (10 * l + i) as f32 }, "layer {l}, {n}");
                seen.push(m.at);
            }
            assert_eq!((d.norms, d.base), ([at("norms"), at("norms") + 13_312], [at("conv_base"), at("conv_base") + 53_248]));
            assert_eq!((d.conv, d.head_norms), ([at("attn.conv"), at("mlp.conv")], at("head_norms")));
            seen.extend(d.norms.into_iter().chain(d.base).chain(d.conv).chain([d.head_norms]));
        }
        let n = seen.len();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!((seen.len(), n), (6 + 5 * 11, 6 + 5 * 11), "two uses of one address");
        let e = Weighed::new(|n| if n == "D3.mlp.conv" { None } else { place(n) }, scales).unwrap_err();
        assert!(e.to_string().contains("D3.mlp.conv"), "{e}");
        let e = Weighed::new(place, |n| Ok(if n == "D2.scale2" { vec![1.0; 3] } else { scales(n)? })).unwrap_err();
        assert!(e.to_string().contains("D2.scale2 holds 3"), "{e}");
    }
}
