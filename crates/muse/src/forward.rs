//! The decode kernels in the order of a round: embedding, 52 layers, final norm, head, for up to 64 rows of one or more sessions.
//!
//! Every launch takes its addresses from [`Plan`], so a test can exchange one of them and see that a gate notices. Each kernel waits for the one
//! before it, so all launches overlap (`pdl`). The host writes the rows of a single step only while the stream is idle; those of a captured round
//! ([`crate::round_forward`]) are written on the device.

use std::ffi::{CStr, c_void};
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Function, LaunchConfig, Module, Stream, args};
use dgx_kernels::muse as k;
use dgx_loader::Weights;
use dgx_shapes::{HIDDEN, LAYERS};

use crate::draft::pass::{Free, Of};
use crate::draft::{Drafting, Taps};
use crate::rows::Seq;
use crate::{Error, PAGE, Result, VOCAB};

/// Queries of a row, and the keys and values of one token: two heads of 128 each.
pub const QUERIES: usize = 4096;
const KEYS: usize = 256;
/// Sums of the attention's first product: queries, keys, values, and the gate from [`GATE`] on.
pub(crate) const ATTN: usize = 2 * QUERIES + 2 * KEYS;
pub(crate) const GATE: usize = QUERIES + 2 * KEYS;
/// Inner values of the MLP.
pub const INNER: usize = 19968;
/// Bytes of one layer's page: 64 tokens with 512 BF16 values.
pub const PAGE_BYTES: usize = PAGE * k::TOKEN_VALUES * 2;

/// A packed matrix: its address and its global scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix {
    pub at: u64,
    pub scale2: f32,
}

/// What the launches of one layer read. All addresses are on the device.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    /// Whether a row sees only the last 2,048 keys.
    pub window: bool,
    /// Whether queries and keys turn with their position.
    pub turn: bool,
    pub attn_in: Matrix,
    pub attn_out: Matrix,
    pub mlp_in: Matrix,
    pub mlp_out: Matrix,
    /// Before the attention, after it, before the MLP, after it. Each is stored as gain - 1.
    pub norms: [u64; 4],
    /// This layer's part of the cache: `[pages][2][64][K 128 | V 128]`.
    pub kv: u64,
    /// The pages' table, 0: the one of [`Forward::set_rows`] for this kind of layer.
    pub table: u64,
    /// Rows by which the gate's address is moved. Always 0 in an engine.
    pub gate_rows: usize,
    /// Rows by which the prompt path's list of row scales is moved. Always 0 in an engine.
    pub scale_rows: usize,
}

/// The addresses of a whole pass.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub layers: Vec<Layer>,
    /// Codes, then the scales, of the token table's rows.
    pub embed: Matrix,
    /// The gain itself, not gain - 1.
    pub final_norm: u64,
    pub head: Matrix,
}

/// The parts of a cache whose layers all have `pages` pages, for a test program with a cache of its own.
pub fn one_cache(kv: u64, pages: usize) -> impl Fn(usize) -> u64 {
    move |l| kv + (l * pages * PAGE_BYTES) as u64
}

impl Plan {
    /// `at`: a packed entry's address. `scales`: the floats of an entry. `kv`: a layer's part of the cache.
    pub fn new(at: impl Fn(&str) -> Option<u64>, scales: impl Fn(&str) -> Result<Vec<f32>>, kv: impl Fn(usize) -> u64) -> Result<Self> {
        let find = |name: &str| at(name).ok_or_else(|| Error::Other(format!("the packed file has no {name}")));
        let one = |name: &str, scale: &str| -> Result<Matrix> {
            let s = scales(scale)?;
            let [scale2] = s[..] else { return Err(Error::Other(format!("{scale} holds {} values, expected 1", s.len()))) };
            Ok(Matrix { at: find(name)?, scale2 })
        };
        let layers = (0..LAYERS)
            .map(|l| {
                let s = scales(&format!("L{l}.scale2"))?;
                let [ai, ao, mi, mo] = s[..] else { return Err(Error::Other(format!("L{l}.scale2 holds {} values, expected 4", s.len()))) };
                let matrix = |name: &str, scale2: f32| Ok::<_, Error>(Matrix { at: find(&format!("L{l}.{name}"))?, scale2 });
                let norms = find(&format!("L{l}.norms"))?;
                let global = l % 4 == 3;
                Ok(Layer {
                    window: !global,
                    turn: !global,
                    attn_in: matrix("attn.in", ai)?,
                    attn_out: matrix("attn.out", ao)?,
                    mlp_in: matrix("mlp.in", mi)?,
                    mlp_out: matrix("mlp.out", mo)?,
                    norms: [0, 1, 2, 3].map(|n| norms + (n * HIDDEN * 2) as u64),
                    kv: kv(l),
                    table: 0,
                    gate_rows: 0,
                    scale_rows: 0,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Plan { layers, embed: one("embed", "embed.scale2")?, final_norm: find("final.norm")?, head: one("lm_head", "lm_head.scale2")? })
    }

    /// The plan of loaded weights.
    pub fn of(w: &Weights, kv: impl Fn(usize) -> u64) -> Result<Self> {
        let floats = |name: &str| Ok(w.read(name)?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes"))).collect());
        Plan::new(|name| w.ptr(name), floats, kv)
    }
}

/// Whose rows a launch holds.
#[derive(Clone, Debug)]
enum Who {
    /// The host wrote this list.
    Named(Vec<Seq>),
    /// So many lanes of a captured round, each with any number of rows or none. The device writes the list before each launch.
    Lanes(usize),
}

/// The sessions of a launch as the kernels read them.
#[derive(Clone, Debug)]
pub struct Sessions {
    who: Who,
    width: usize,
    seqs: u64,
    /// The pages' tables: of the global layers, then of the window layers. Both have `width` entries for a session.
    tables: [u64; 2],
}

struct Kernels {
    embed: Function,
    norm: Function,
    norm_add: Function,
    gemv: Function,
    swiglu: Function,
    prep: Function,
    attend: Function,
    merge: Function,
    head: Function,
}

pub struct Forward {
    fns: Kernels,
    rows: usize,
    /// Where the next launches find a token for each row: `tokens`, or a round's own list.
    tokens_at: u64,
    sessions: Sessions,
    tokens: DeviceBuffer<u32>,
    seqs: DeviceBuffer<i32>,
    /// Both tables of [`Sessions`], one behind the other.
    table: DeviceBuffer<i32>,
    /// [`k::turn_table`]. A test puts another one here; an engine never does.
    pub turn: DeviceBuffer<f32>,
    /// The state between two layers, `[64][6656]` BF16.
    pub h: DeviceBuffer<u16>,
    /// The normed rows that the next product reads.
    x: DeviceBuffer<u16>,
    /// The attention's first sums, `[65][8704]`: one row more than a round has, for a gate that is moved by a row.
    y: DeviceBuffer<f32>,
    /// The queries, `[64][4096]` BF16.
    pub q: DeviceBuffer<u16>,
    part: DeviceBuffer<f32>,
    /// The attention's result times sigmoid(gate), `[64][4096]` BF16.
    pub a: DeviceBuffer<u16>,
    inner: DeviceBuffer<u16>,
    out: DeviceBuffer<f32>,
    /// After [`Forward::head`]: the capped logits, `[64][202048]`.
    pub z: DeviceBuffer<f32>,
    cand_key: DeviceBuffer<u32>,
    cand_id: DeviceBuffer<u32>,
    stats: DeviceBuffer<f32>,
    counter: DeviceBuffer<u32>,
    pub top_logit: DeviceBuffer<f32>,
    /// The 64 likeliest tokens of a row, the first one first.
    pub top_id: DeviceBuffer<u32>,
    pub lse: DeviceBuffer<f32>,
    /// The states that a drafter reads. None: no launch for them.
    pub taps: Option<Taps>,
    /// One past the last token that the head may name. The columns behind it get -inf. [`VOCAB`]: every column counts.
    pub real_vocab: usize,
}

/// A kernel of the module, with the shared memory it needs.
pub(crate) fn function(module: &Arc<Module>, name: &CStr) -> Result<Function> {
    let f = module.function(name)?;
    if let Some((_, bytes)) = k::raised_smem().into_iter().find(|(n, _)| *n == name) {
        f.set_max_dynamic_shared_mem(bytes)?;
    }
    Ok(f)
}

pub(crate) fn zeros<T: Copy>(ctx: &Arc<Context>, n: usize) -> Result<DeviceBuffer<T>> {
    let mut b = DeviceBuffer::alloc(ctx, n)?;
    b.memset_u8(0)?;
    Ok(b)
}

pub(crate) fn c(v: usize) -> i32 {
    i32::try_from(v).expect("a kernel's int argument")
}

impl Forward {
    /// Buffers for `sessions` sessions with at most `width` pages each.
    pub fn new(ctx: &Arc<Context>, module: &Arc<Module>, sessions: usize, width: usize) -> Result<Self> {
        let f = |name: &CStr| function(module, name);
        let fns = Kernels {
            embed: f(k::EMBED)?,
            norm: f(k::NORM)?,
            norm_add: f(k::NORM_ADD)?,
            gemv: f(k::GEMV)?,
            swiglu: f(k::GEMV_SWIGLU)?,
            prep: f(k::PREP)?,
            attend: f(k::ATTEND)?,
            merge: f(k::ATTEND_MERGE)?,
            head: f(k::HEAD)?,
        };
        let m = k::GEMV_ROWS;
        let blocks = k::GEMV_GRID as usize;
        let angles = k::turn_table();
        let mut turn = DeviceBuffer::alloc(ctx, angles.len())?;
        turn.copy_from_host(&angles)?;
        Ok(Forward {
            fns,
            rows: 0,
            tokens_at: 0,
            sessions: Sessions { who: Who::Named(Vec::new()), width, seqs: 0, tables: [0; 2] },
            tokens: zeros(ctx, m)?,
            seqs: zeros(ctx, 4 * sessions)?,
            table: zeros(ctx, 2 * sessions * width)?,
            turn,
            h: zeros(ctx, m * HIDDEN)?,
            x: zeros(ctx, m * HIDDEN)?,
            y: zeros(ctx, (m + 1) * ATTN)?,
            q: zeros(ctx, m * QUERIES)?,
            part: zeros(ctx, m * k::PART_ROW)?,
            a: zeros(ctx, m * QUERIES)?,
            inner: zeros(ctx, m * INNER)?,
            out: zeros(ctx, m * HIDDEN)?,
            z: zeros(ctx, m * VOCAB)?,
            cand_key: zeros(ctx, m * blocks * k::TOP)?,
            cand_id: zeros(ctx, m * blocks * k::TOP)?,
            stats: zeros(ctx, 2 * m * blocks)?,
            counter: zeros(ctx, 1)?,
            top_logit: zeros(ctx, m * k::TOP)?,
            top_id: zeros(ctx, m * k::TOP)?,
            lse: zeros(ctx, m)?,
            taps: None,
            real_vocab: VOCAB,
        })
    }

    /// The rows of the next launches: a token for each, the sessions they belong to, and a row of `width` pages for each session, once for the global layers
    /// and once for the window layers. It waits for the stream first, because these copies do not.
    pub fn set_rows(&mut self, s: &Stream, tokens: &[u32], list: &[Seq], tables: [&[i32]; 2]) -> Result<()> {
        let bad = |m: String| Err(Error::Other(m));
        rows_of_a_round(tokens.len())?;
        if let Some(t) = tokens.iter().find(|t| **t as usize >= VOCAB) {
            return bad(format!("token {t} of {VOCAB}"));
        }
        let entries = list.len() * self.sessions.width;
        if list.is_empty() || 4 * list.len() > self.seqs.len() || tables.iter().any(|t| t.len() != entries) {
            return bad(format!("{} sessions with {:?} table entries, room for {} of {} pages", list.len(), tables.map(<[i32]>::len), self.seqs.len() / 4, self.sessions.width));
        }
        s.synchronize()?;
        let raw: Vec<i32> = list.iter().flat_map(Seq::raw).collect();
        self.tokens.copy_from_host(tokens)?;
        self.seqs.copy_from_host(&raw)?;
        self.table.copy_from_host(&tables.concat())?;
        (self.rows, self.tokens_at) = (tokens.len(), self.tokens.device_ptr());
        let at = self.table.device_ptr();
        self.sessions = Sessions::at(list, self.sessions.width, self.seqs.device_ptr(), [at, at + 4 * entries as u64]);
        Ok(())
    }

    /// The rows of a round that is captured next: `rows` of them, of the lanes of `on`. A row that no lane has is computed and read by nobody. The graph writes the tokens at `tokens` and the list of
    /// `on` before its forward pass runs. The next [`Forward::set_rows`] takes the place of this.
    pub fn set_round(&mut self, rows: usize, tokens: u64, on: Sessions) -> Result<()> {
        (self.rows, self.tokens_at, self.sessions) = (rows_of_a_round(rows)?, tokens, on);
        Ok(())
    }

    /// The sessions of the last [`Forward::set_rows`].
    pub fn sessions(&self) -> &Sessions {
        &self.sessions
    }

    fn launch(&self, s: &Stream, f: &Function, grid: (u32, u32), threads: u32, smem: u32, args: &mut [*mut c_void]) -> Result<()> {
        let cfg = LaunchConfig { grid: (grid.0, grid.1, 1), block: (threads, 1, 1), shared_mem_bytes: smem, pdl: true };
        // SAFETY: each caller below passes the kernel's own argument list, checked by its `check_*`; the buffers live as long as `self` and the plan.
        Ok(unsafe { s.launch(f, &cfg, args) }?)
    }

    // One argument for each part of a product; a struct of them would have this one use.
    #[allow(clippy::too_many_arguments)]
    fn product(&self, s: &Stream, name: &CStr, w: Matrix, (outputs, inputs): (usize, usize), x: u64, y: u64, ldy: usize) -> Result<()> {
        k::check_gemv(name, x, inputs, self.rows, outputs, inputs, ldy);
        let f = if name == k::GEMV_SWIGLU { &self.fns.swiglu } else { &self.fns.gemv };
        let (tile_rows, tiles, ldx, rows, ldy) = (c(outputs / k::TILE_ROWS), c(inputs / k::TILE_K), c(inputs), c(self.rows), c(ldy));
        self.launch(s, f, (k::gemv_grid(outputs, self.rows), 1), k::GEMV_THREADS, k::GEMV_SMEM_BYTES, &mut args![w.at, tile_rows, tiles, w.scale2, x, ldx, rows, y, ldy])
    }

    /// The tokens' rows become the state.
    pub fn embed(&self, s: &Stream, p: &Plan) -> Result<()> {
        let (t, codes, h, ld) = (self.tokens_at, p.embed.at, self.h.device_ptr(), c(HIDDEN));
        let scales = codes + (VOCAB * HIDDEN / 2) as u64;
        k::check_embed(t, codes, h, HIDDEN);
        self.launch(s, &self.fns.embed, (self.rows as u32, 1), k::NORM_THREADS, 0, &mut args![t, codes, scales, p.embed.scale2, h, ld])
    }

    /// The first norm of layer `l`, from the state. Between two layers the last step of the one before does it.
    pub fn enter(&self, s: &Stream, p: &Plan, l: usize) -> Result<()> {
        let (h, w, x, ld, whole) = (self.h.device_ptr(), p.layers[l].norms[0], self.x.device_ptr(), c(HIDDEN), 0i32);
        k::check_norm(h, HIDDEN, w, x, HIDDEN);
        self.launch(s, &self.fns.norm, (self.rows as u32, 1), k::NORM_THREADS, 0, &mut args![h, ld, w, whole, x, ld])
    }

    /// Queries, keys, values and gate of layer `l`; the keys and values go to their pages.
    pub fn heads(&self, s: &Stream, p: &Plan, l: usize) -> Result<()> {
        let (d, on) = (&p.layers[l], &self.sessions);
        self.product(s, k::GEMV, d.attn_in, (ATTN, HIDDEN), self.x.device_ptr(), self.y.device_ptr(), ATTN)?;
        let table = if d.table == 0 { on.table(d.window) } else { d.table };
        let turn = if d.turn { self.turn.device_ptr() } else { 0 };
        let (y, q, ld, n, width) = (self.y.device_ptr(), self.q.device_ptr(), c(ATTN), c(on.count()), c(on.width));
        on.check(table, self.rows);
        k::check_prep(y, ATTN, turn, q, d.kv);
        self.launch(s, &self.fns.prep, (self.rows as u32, 1), k::PREP_THREADS, 0, &mut args![y, ld, on.seqs, n, table, width, turn, q, d.kv])
    }

    /// The attention of the rows that [`Forward::heads`] left, times their gate, over the keys of `on` at `kv`.
    pub fn attend(&self, s: &Stream, on: &Sessions, kv: u64, window: bool, gate_rows: usize) -> Result<()> {
        assert!(gate_rows <= 1, "the sums have one spare row");
        let table = on.table(window);
        let (q, part, a, n, width, window) = (self.q.device_ptr(), self.part.device_ptr(), self.a.device_ptr(), c(on.count()), c(on.width), i32::from(window));
        let (gate, ldg, ldy) = (self.y.device_ptr() + 4 * (GATE + gate_rows * ATTN) as u64, c(ATTN), c(QUERIES));
        on.check(table, self.rows);
        k::check_attend(q, kv, part);
        k::check_attend_merge(k::ATTEND_MERGE, part, gate, ATTN, a, QUERIES);
        self.launch(s, &self.fns.attend, (k::GEMV_GRID, 1), k::ATTEND_THREADS, k::ATTEND_SMEM_BYTES, &mut args![q, on.seqs, n, table, width, kv, window, part])?;
        self.launch(s, &self.fns.merge, (self.rows as u32, 2), k::MERGE_THREADS, 0, &mut args![part, gate, ldg, on.seqs, n, window, a, ldy])
    }

    /// Layer `l` up to the state behind the attention, and the norm that the MLP reads.
    pub fn attention(&self, s: &Stream, p: &Plan, l: usize) -> Result<()> {
        let d = &p.layers[l];
        self.heads(s, p, l)?;
        let mut on = self.sessions.clone();
        if d.table != 0 {
            on.tables = [d.table; 2];
        }
        self.attend(s, &on, d.kv, d.window, d.gate_rows)?;
        self.product(s, k::GEMV, d.attn_out, (HIDDEN, QUERIES), self.a.device_ptr(), self.out.device_ptr(), HIDDEN)?;
        self.add(s, d.norms[1], d.norms[2], false)
    }

    /// The MLP of layer `l`, from its normed rows to the state behind the layer, and the norm that the next step reads.
    fn mlp(&self, s: &Stream, p: &Plan, l: usize) -> Result<()> {
        let d = &p.layers[l];
        let (x, out) = (self.x.device_ptr(), self.out.device_ptr());
        self.product(s, k::GEMV_SWIGLU, d.mlp_in, (2 * INNER, HIDDEN), x, self.inner.device_ptr(), INNER)?;
        self.product(s, k::GEMV, d.mlp_out, (HIDDEN, INNER), self.inner.device_ptr(), out, HIDDEN)?;
        match p.layers.get(l + 1) {
            Some(next) => self.add(s, d.norms[3], next.norms[0], false),
            None => self.add(s, d.norms[3], p.final_norm, true),
        }
    }

    /// Adds the product's normed result to the state and norms the sum. `whole`: `w2` is the gain itself.
    fn add(&self, s: &Stream, w: u64, w2: u64, whole: bool) -> Result<()> {
        let (h, out, x, ld, whole) = (self.h.device_ptr(), self.out.device_ptr(), self.x.device_ptr(), c(HIDDEN), i32::from(whole));
        k::check_norm_add(h, HIDDEN, out, HIDDEN, w, w2, x, HIDDEN);
        self.launch(s, &self.fns.norm_add, (self.rows as u32, 1), k::NORM_THREADS, 0, &mut args![h, ld, out, ld, w, w2, whole, x, ld])
    }

    /// Layer `l`, from the normed rows that [`Forward::enter`] or the layer before left.
    pub fn layer(&self, s: &Stream, p: &Plan, l: usize) -> Result<()> {
        self.attention(s, p, l)?;
        self.mlp(s, p, l)?;
        self.taps.as_ref().map_or(Ok(()), |t| t.behind(s, l, &self.h, self.rows))
    }

    /// Behind the last layer, and behind the head if there is one: the rows' keys and values for the drafter, into the waiting place of [`Forward::taps`].
    /// It takes the buffers of the layers' products.
    pub fn draft_keys(&self, s: &Stream, d: &Drafting) -> Result<()> {
        let taps = self.taps.as_ref().ok_or_else(|| Error::Other("a drafter without the states it reads".into()))?;
        let (of, free) = (Of { list: self.sessions.seqs, n: self.sessions.count() }, Free { sums: self.out.device_ptr(), x: self.x.device_ptr(), y: self.y.device_ptr() });
        d.pass.keys(s, &d.weighed, self.turn.device_ptr(), taps, self.rows, of, free, &|w, size, x, y| self.product(s, k::GEMV, w, size, x, y, size.0))
    }

    /// Logits, the 64 likeliest tokens and the log-sum-exp of every row.
    pub fn head(&self, s: &Stream, p: &Plan) -> Result<()> {
        self.head_of(s, p, self.x.device_ptr(), self.rows)
    }

    /// The same for `rows` normed rows at `x`, such as the last ones of a prompt's chunk.
    pub fn head_of(&self, s: &Stream, p: &Plan, x: u64, rows: usize) -> Result<()> {
        let (z, v, n, real) = (self.z.device_ptr(), c(VOCAB), c(rows), c(self.real_vocab));
        k::check_gemv(k::GEMV, x, HIDDEN, rows, VOCAB, HIDDEN, VOCAB);
        let (tile_rows, tiles, ldx) = (c(VOCAB / k::TILE_ROWS), c(HIDDEN / k::TILE_K), c(HIDDEN));
        self.launch(s, &self.fns.gemv, (k::GEMV_GRID, 1), k::GEMV_THREADS, k::GEMV_SMEM_BYTES, &mut args![p.head.at, tile_rows, tiles, p.head.scale2, x, ldx, n, z, v])?;
        k::check_head(VOCAB, VOCAB, self.real_vocab, k::GEMV_GRID);
        let (key, id, stats, counter) = (self.cand_key.device_ptr(), self.cand_id.device_ptr(), self.stats.device_ptr(), self.counter.device_ptr());
        let (top, top_id, lse) = (self.top_logit.device_ptr(), self.top_id.device_ptr(), self.lse.device_ptr());
        self.launch(s, &self.fns.head, (k::GEMV_GRID, 1), k::HEAD_THREADS, 0, &mut args![z, v, n, v, real, key, id, stats, counter, top, top_id, lse])
    }

    /// The whole pass for the rows of [`Forward::set_rows`].
    pub fn run(&self, s: &Stream, p: &Plan) -> Result<()> {
        self.embed(s, p)?;
        self.run_layers(s, p)?;
        self.head(s, p)
    }

    /// The layers alone, from the state that [`Forward::embed`] left.
    pub fn run_layers(&self, s: &Stream, p: &Plan) -> Result<()> {
        self.enter(s, p, 0)?;
        (0..p.layers.len()).try_for_each(|l| self.layer(s, p, l))
    }
}

impl Sessions {
    /// Sessions whose list and tables the caller has put on the device. `tables`: of the global layers, then of the window layers.
    pub fn at(list: &[Seq], width: usize, seqs: u64, tables: [u64; 2]) -> Self {
        Sessions { who: Who::Named(list.to_vec()), width, seqs, tables }
    }

    /// The lanes of a captured round, each with any number of rows or none. Lane s has row s of both tables and of the list that the device writes.
    pub fn lanes(lanes: usize, width: usize, seqs: u64, tables: [u64; 2]) -> Self {
        Sessions { who: Who::Lanes(lanes), width, seqs, tables }
    }

    /// The table that this kind of layer reads.
    fn table(&self, window: bool) -> u64 {
        self.tables[usize::from(window)]
    }

    fn count(&self) -> usize {
        match &self.who {
            Who::Named(list) => list.len(),
            Who::Lanes(n) => *n,
        }
    }

    /// Checks a launch of `rows` rows whose pages stand in `table`.
    fn check(&self, table: u64, rows: usize) {
        match &self.who {
            Who::Named(list) => k::check_seqs(self.seqs, table, &list.iter().map(|s| [s.row, s.rows, s.pos]).collect::<Vec<_>>(), self.width, rows),
            Who::Lanes(n) => k::check_lanes(self.seqs, table, *n, self.width, rows),
        }
    }
}

/// `rows`, if the buffers and the kernels take so many in a round.
fn rows_of_a_round(rows: usize) -> Result<usize> {
    if !(1..=k::GEMV_ROWS).contains(&rows) {
        return Err(Error::Other(format!("{rows} rows in a round, allowed are 1 to {}", k::GEMV_ROWS)));
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_round_has_1_to_64_rows() {
        assert_eq!([1, 64].map(|n| rows_of_a_round(n).unwrap()), [1, 64]);
        for n in [0, 65] {
            assert!(rows_of_a_round(n).unwrap_err().to_string().starts_with(&format!("{n} rows in a round")));
        }
    }

    /// Every address of the plan is another entry's, or another part of the same one, and the scales follow the packed order.
    #[test]
    fn the_plan_takes_every_entry_once() {
        let names: Vec<String> = (0..LAYERS)
            .flat_map(|l| ["attn.in", "attn.out", "mlp.in", "mlp.out", "norms"].map(|n| format!("L{l}.{n}")))
            .chain(["lm_head", "final.norm", "embed"].map(String::from))
            .collect();
        let place = |name: &str| names.iter().position(|n| n == name).map(|i| (i as u64 + 1) << 32);
        let scales = |name: &str| {
            Ok(match name.strip_prefix('L').and_then(|n| n.strip_suffix(".scale2")).and_then(|n| n.parse::<usize>().ok()) {
                Some(l) => (0..4).map(|i| (10 * l + i) as f32).collect(),
                None => vec![if name == "embed.scale2" { 1000.0 } else { 2000.0 }],
            })
        };
        let kv = 1u64 << 48;
        let p = Plan::new(place, scales, one_cache(kv, 40)).unwrap();
        assert_eq!(p.layers.len(), 52);
        let mut seen = Vec::new();
        for (l, d) in p.layers.iter().enumerate() {
            let at = |n: &str| place(&format!("L{l}.{n}")).unwrap();
            for (i, (m, n)) in [(d.attn_in, "attn.in"), (d.attn_out, "attn.out"), (d.mlp_in, "mlp.in"), (d.mlp_out, "mlp.out")].into_iter().enumerate() {
                assert_eq!(m, Matrix { at: at(n), scale2: (10 * l + i) as f32 }, "layer {l}, {n}");
                seen.push(m.at);
            }
            assert_eq!(d.norms, [0, 13_312, 26_624, 39_936].map(|b| at("norms") + b));
            seen.extend(d.norms);
            assert_eq!(d.kv, kv + (l * 40 * 65_536) as u64);
            assert_eq!((d.window, d.turn, d.table, d.gate_rows, d.scale_rows), (l % 4 != 3, l % 4 != 3, 0, 0, 0));
        }
        assert_eq!(p.layers.iter().filter(|d| !d.window).count(), 13);
        assert_eq!((p.embed.scale2, p.head.scale2), (1000.0, 2000.0));
        seen.extend([p.embed.at, p.final_norm, p.head.at]);
        let n = seen.len();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), n, "two uses of one address");

        // The gate moved by a row, and the lists that a test launches with keys of its own, pass the kernels' checks.
        for rows in 0..2 {
            k::check_attend_merge(k::ATTEND_MERGE, 16, 4 * (GATE + rows * ATTN) as u64, ATTN, 8, QUERIES);
        }
        for pos in [2046, 2047, 2048, 2388] {
            k::check_seqs(16, 4, &[[0, 1, pos]], 40, 1);
        }

        let e = Plan::new(|n| if n == "L7.mlp.out" { None } else { place(n) }, scales, one_cache(kv, 40)).unwrap_err();
        assert!(e.to_string().contains("L7.mlp.out"), "{e}");
        let e = Plan::new(place, |n| Ok(if n == "L3.scale2" { vec![1.0; 3] } else { scales(n)? }), one_cache(kv, 40)).unwrap_err();
        assert!(e.to_string().contains("L3.scale2 holds 3"), "{e}");
    }

    /// A window layer reads the second table, a global one the first.
    #[test]
    fn each_kind_of_layer_has_its_table() {
        for on in [Sessions::at(&[], 40, 8, [100, 200]), Sessions::lanes(8, 40, 8, [100, 200])] {
            assert_eq!((on.table(false), on.table(true)), (100, 200));
        }
    }
}
