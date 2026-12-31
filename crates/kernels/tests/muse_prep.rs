//! `muse_prep` (kernels/muse/prep.cu): the norm of queries and keys, the turn of window layers, and the write into the pages. The gates
//! and their limits stand in this file.
//!
//! Gate 1: the GPU gives the same bits as the CPU here, for the queries and for the whole key and value buffer. Gate 2: the CPU's values before their
//! last rounding lie within a counted limit of f64.
#![cfg(dgx_muse)]

mod common;
#[path = "common/muse_run.rs"]
mod muse_run;

use common::*;
use dgx_gpu::{DeviceBuffer, args};
use dgx_kernels::muse::*;
use muse_run::*;

const HD: usize = 128;
const HEADS: usize = 34;
/// Values of a row that the kernel reads: 32 queries, 2 keys, 2 values. The gate's 4,096 follow.
const READ: usize = 36 * HD;
const ROW: usize = 8704;
const SEED: u64 = 0x6d75_7365_3562_0002;
/// What untouched BF16 places hold: an ordinary number that no output has to be. NaN would equal a NaN written by mistake.
const EMPTY: u16 = 0x1234;
const POSITIONS: [usize; 11] = [0, 1, 63, 64, 1023, 1024, 2047, 2048, 65_535, 262_143, 1_048_575];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    PairBeside,
    TurnSign,
    TurnInGlobal,
    NoTurn,
    PositionOff,
    TablesExchanged,
    FactorLeftOut,
    FactorOnKeys,
    NormOverHeads,
    KeyValueExchanged,
    SlotPageExchanged,
    EmptyRowWritten,
}

/// The faults that a window layer must show, then the one of a global layer.
const FAULTS: [Fault; 12] = [
    Fault::PairBeside,
    Fault::TurnSign,
    Fault::NoTurn,
    Fault::PositionOff,
    Fault::TablesExchanged,
    Fault::FactorLeftOut,
    Fault::FactorOnKeys,
    Fault::NormOverHeads,
    Fault::KeyValueExchanged,
    Fault::SlotPageExchanged,
    Fault::EmptyRowWritten,
    Fault::TurnInGlobal,
];

/// Rows of one sequence: the first row, their number, the position of the first.
#[derive(Clone, Copy, Debug)]
struct Seq {
    row: usize,
    rows: usize,
    pos: usize,
}

/// What a launch gets beside its numbers. Page 0 is the page of every table entry that no row may read.
struct Layout {
    rows: usize,
    seqs: Vec<Seq>,
    width: usize,
    table: Vec<u32>,
    pages: usize,
}

impl Layout {
    fn new(rng: &mut Rng, rows: usize, seqs: &[Seq]) -> Self {
        let width = seqs.iter().map(|s| (s.pos + s.rows - 1) / PAGE + 1).max().unwrap();
        let need: Vec<(usize, usize)> = seqs.iter().enumerate().flat_map(|(i, s)| (s.pos / PAGE..=(s.pos + s.rows - 1) / PAGE).map(move |p| (i, p))).collect();
        // The pages 1.. in a random order, three of them left free.
        let mut free: Vec<u32> = (1..need.len() as u32 + 4).collect();
        for i in (1..free.len()).rev() {
            free.swap(i, rng.below(i + 1));
        }
        let mut table = vec![0u32; seqs.len() * width];
        for ((i, p), page) in need.iter().zip(&free) {
            table[i * width + p] = *page;
        }
        Layout { rows, seqs: seqs.to_vec(), width, table, pages: need.len() + 4 }
    }
    fn position(&self, row: usize) -> Option<(usize, usize)> {
        self.seqs.iter().enumerate().find(|(_, s)| (s.row..s.row + s.rows).contains(&row)).map(|(i, s)| (i, s.pos + row - s.row))
    }
}

/// Cosine and sine of the 64 angles of a position, by the addition theorem from the two tables.
fn turns(table: &[f32], pos: usize, fault: Fault) -> Vec<(f32, f32)> {
    let at = |t: usize, i: usize, j: usize| (table[((t * 1024 + i) * 64 + j) * 2], table[((t * 1024 + i) * 64 + j) * 2 + 1]);
    let pos = if fault == Fault::PositionOff { pos + 1 } else { pos };
    let (hi, lo) = if fault == Fault::TablesExchanged { (1, 0) } else { (0, 1) };
    (0..64).map(|j| {
        let ((c1, s1), (c2, s2)) = (at(hi, (pos / 1024) % 1024, j), at(lo, pos % 1024, j));
        (c1.mul_add(c2, -(s1 * s2)), s1.mul_add(c2, c1 * s2))
    }).collect()
}

/// The 34 heads of a row before their rounding to BF16: 32 queries, 2 keys. `turn`: this position's cosines and sines, none in a global layer.
fn heads(y: &[f32], turn: Option<&[(f32, f32)]>, fault: Fault) -> Vec<f32> {
    let lanes = |_: usize, l: usize, k: usize| 2 * l + (k & 1) + 64 * (k >> 1);
    let mut out = Vec::with_capacity(HEADS * HD);
    for h in 0..HEADS {
        let v = &y[h * HD..][..HD];
        let mut r = inverse(v, 1, 4, 1e-5, lanes);
        if fault == Fault::NormOverHeads {
            let all = if h < 32 { &y[..32 * HD] } else { &y[32 * HD..34 * HD] };
            r = (1.0 / (all.iter().map(|x| *x as f64 * *x as f64).sum::<f64>() / all.len() as f64 + 1e-5).sqrt()) as f32;
        }
        if (h < 32 && fault != Fault::FactorLeftOut) || (h >= 32 && fault == Fault::FactorOnKeys) {
            r = 3.87 * r;
        }
        let mut n: Vec<f32> = v.iter().map(|x| x * r).collect();
        if let Some(turn) = turn.filter(|_| fault != Fault::NoTurn) {
            for (j, &(c, d)) in turn.iter().enumerate() {
                let d = if fault == Fault::TurnSign { -d } else { d };
                let (i, k) = if fault == Fault::PairBeside { (2 * j, 2 * j + 1) } else { (j, j + 64) };
                let (a, b) = (n[i], n[k]);
                n[i] = a.mul_add(c, -(b * d));
                n[k] = b.mul_add(c, a * d);
            }
        }
        out.extend(n);
    }
    out
}

/// The queries [rows][4096] and the whole buffer [pages][2][64][K | V] after the kernel. `y`: [rows][>= READ], `ldy` apart.
fn prep(y: &[f32], ldy: usize, l: &Layout, table: Option<&[f32]>, fault: Fault) -> (Vec<u16>, Vec<u16>) {
    let (mut q, mut kv) = (vec![EMPTY; l.rows * 32 * HD], vec![EMPTY; l.pages * PAGE * TOKEN_VALUES]);
    for row in 0..l.rows {
        let at = match l.position(row) {
            Some(x) => x,
            None if fault == Fault::EmptyRowWritten => (0, l.seqs[0].pos),
            None => continue,
        };
        let (seq, pos) = at;
        let y = &y[row * ldy..][..READ];
        let turn = table.map(|t| turns(t, pos, fault));
        let n = heads(y, turn.as_deref(), fault);
        for (to, v) in q[row * 32 * HD..].iter_mut().zip(&n[..32 * HD]) {
            *to = f32_to_bf16(*v);
        }
        let (page, slot) = (l.table[seq * l.width + pos / PAGE] as usize, pos % PAGE);
        for h in 0..2 {
            let at = if fault == Fault::SlotPageExchanged { ((slot % l.pages * 2 + h) * PAGE + page % PAGE) * 2 * HD } else { ((page * 2 + h) * PAGE + slot) * 2 * HD };
            let (k, v) = if fault == Fault::KeyValueExchanged { (HD, 0) } else { (0, HD) };
            for i in 0..HD {
                kv[at + k + i] = f32_to_bf16(n[(32 + h) * HD + i]);
                kv[at + v + i] = f32_to_bf16(y[(34 + h) * HD + i]);
            }
        }
    }
    (q, kv)
}

/// Gate 2 for one row, all 34 heads.
fn gate2(y: &[f32], pos: usize, table: Option<&[f32]>) -> Within {
    let mut j = Within::default();
    let turn = table.map(|t| turns(t, pos, Fault::None));
    let got = heads(y, turn.as_deref(), Fault::None);
    for h in 0..HEADS {
        let (v, got) = (&y[h * HD..][..HD], &got[h * HD..][..HD]);
        let (factor, e) = if h < 32 { (3.87, 11.0) } else { (1.0, 9.0) };
        let r = factor / (v.iter().map(|x| *x as f64 * *x as f64).sum::<f64>() / HD as f64 + 1e-5).sqrt();
        for i in 0..64 {
            let (a, b) = (v[i] as f64 * r, v[i + 64] as f64 * r);
            if table.is_none() {
                j.add(got[i] as f64, a, e * U * a.abs());
                j.add(got[i + 64] as f64, b, e * U * b.abs());
                continue;
            }
            let (d, c) = (pos as f64 * 500_000f64.powf(-(i as f64) / 64.0)).sin_cos();
            let limit = |x: f64, y: f64, exact: f64| U * (e * (x.abs() + y.abs()) + 2.5 * (a.abs() + b.abs()) + y.abs() + exact.abs());
            let (p, q) = (a * c - b * d, b * c + a * d);
            j.add(got[i] as f64, p, limit(a * c, b * d, p));
            j.add(got[i + 64] as f64, q, limit(b * c, a * d, q));
        }
    }
    j
}

fn random_rows(rng: &mut Rng, rows: usize) -> Vec<f32> {
    (0..rows).flat_map(|m| {
        let spread = if m == 5 { 0.003 } else { 0.02 * 1.1f32.powi(m as i32 % 64) };
        (0..ROW).map(|_| rng.bell() * spread).collect::<Vec<_>>()
    }).collect()
}

/// 64 rows: two sequences, rows of none before, between and behind them.
fn two(rng: &mut Rng, pos: usize) -> Layout {
    let n = 20.min(MAX - pos);
    Layout::new(rng, 64, &[Seq { row: 3, rows: n, pos }, Seq { row: 30, rows: 31, pos: 40 }])
}
const MAX: usize = 1 << 20;

fn wrong(a: &(Vec<u16>, Vec<u16>), b: &(Vec<u16>, Vec<u16>)) -> (usize, usize) {
    (differ(&a.0, &b.0), differ(&a.1, &b.1))
}

#[test]
fn gate_1_sees_each_fault() {
    let mut rng = Rng(SEED);
    let (y, table) = (random_rows(&mut rng, 64), turn_table());
    let l = two(&mut rng, 1500);
    let (window, global) = (prep(&y, ROW, &l, Some(&table), Fault::None), prep(&y, ROW, &l, None, Fault::None));
    assert_eq!(wrong(&window, &prep(&y, ROW, &l, Some(&table), Fault::None)), (0, 0));
    for fault in FAULTS {
        let (w, g) = match fault {
            // A global layer that turns gives what a window layer gives.
            Fault::TurnInGlobal => ((0, 0), wrong(&global, &window)),
            _ => (wrong(&window, &prep(&y, ROW, &l, Some(&table), fault)), wrong(&global, &prep(&y, ROW, &l, None, fault))),
        };
        println!("{fault:?}: window layer {w:?}, global layer {g:?} places of (queries, keys and values) differ");
        assert!(w.0 + w.1 > 0 || fault == Fault::TurnInGlobal, "a window layer does not show {fault:?}");
        let turning = [Fault::PairBeside, Fault::TurnSign, Fault::NoTurn, Fault::PositionOff, Fault::TablesExchanged].contains(&fault);
        assert!(g.0 + g.1 > 0 || turning, "a global layer does not show {fault:?}");
    }
}

/// The two tables hold what their description says, and the last position is the sum of two rows.
#[test]
fn the_tables() {
    let t = turn_table();
    assert_eq!(t.len(), 2 * 1024 * 64 * 2);
    assert_eq!(&t[..2], &[1.0, 0.0]);
    let at = |i: usize, j: usize| (t[(i * 64 + j) * 2] as f64, t[(i * 64 + j) * 2 + 1] as f64);
    for (i, pos) in [(1, 1024.0), (1023, 1_047_552.0), (1024, 0.0), (1025, 1.0), (2047, 1023.0)] {
        for j in 0..64 {
            let angle = pos * (-(j as f64) / 64.0 * 500_000f64.ln()).exp();
            let (c, s) = at(i, j);
            assert!((c - angle.cos()).abs() < 1e-7 && (s - angle.sin()).abs() < 1e-7, "row {i}, angle {j}");
        }
    }
}

fn gate2_at_all(y: &[f32], what: &str) {
    let table = turn_table();
    let (mut w, mut g) = (Within::default(), Within::default());
    for (m, y) in y.chunks_exact(ROW).enumerate() {
        w.join(gate2(y, POSITIONS[m % POSITIONS.len()], Some(&table)));
        g.join(gate2(y, 0, None));
    }
    for (kind, j) in [("window", w), ("global", g)] {
        println!("G5 GATE 2 prep, {what}, {kind} layer: {} of {} outside, largest {:.3} of the limit", j.outside, j.n, j.largest);
        assert!(j.outside == 0 && j.largest > 0.0, "{kind}: {j:?}");
    }
}

#[test]
fn gate_2_the_equation() {
    gate2_at_all(&random_rows(&mut Rng(SEED + 1), 64), "random numbers");
}

#[test]
#[ignore = "needs MUSE_EXACT; no GPU"]
fn gate_2_on_the_real_numbers() {
    let exact = var("MUSE_EXACT");
    for l in [0, 3, 31, 51] {
        gate2_at_all(&exact_y(&exact, &format!("L{l}.attn.in")), &format!("L{l}"));
    }
    println!("G5 GATE 2 RESULT: PASS: prep");
}

/// The kernel on the GPU, or, without one, the CPU's own values in its place: that rehearses the test, not the kernel.
struct Run {
    gpu: Option<(Gpu, DeviceBuffer<f32>)>,
    host: Vec<f32>,
}

impl Run {
    /// `y`: [rows][ROW]. On the GPU the rows stand 24 further apart, with NaN between them.
    fn prep(&self, y: &[f32], l: &Layout, window: bool, late: bool) -> (Vec<u16>, Vec<u16>) {
        let Some((g, turn)) = &self.gpu else {
            return prep(y, ROW, l, window.then_some(&self.host[..]), Fault::None);
        };
        let ldy = ROW + 24;
        let right = words32(&wide(y, ROW, ldy, f32::NAN));
        let from = if late { upload(&g.ctx, &vec![1.5f32.to_bits(); right.len()]) } else { upload(&g.ctx, &right) };
        let right = upload(&g.ctx, if late { &right[..] } else { &right[..1] });
        let seqs: Vec<i32> = l.seqs.iter().flat_map(|s| [s.row as i32, s.rows as i32, s.pos as i32, -1]).collect();
        let (seqs, table) = (upload(&g.ctx, &seqs), upload(&g.ctx, &l.table));
        let (q, kv) = (Out::new(g, l.rows * 32 * HD, EMPTY), Out::new(g, l.pages * PAGE * TOKEN_VALUES, EMPTY));
        if late {
            g.arrives_late(&from, &right);
        }
        let (yp, sp, tp, qp, kp) = (from.device_ptr(), seqs.device_ptr(), table.device_ptr(), q.ptr(), kv.ptr());
        let (ldy, n, width, turn) = (ldy as i32, l.seqs.len() as i32, l.width as i32, if window { turn.device_ptr() } else { 0u64 });
        check_seqs(sp, tp, &l.seqs.iter().map(|s| [s.row, s.rows, s.pos]).collect::<Vec<_>>(), l.width, l.rows);
        check_prep(yp, ldy as usize, turn, qp, kp);
        g.launch(PREP, (l.rows as u32, 1), PREP_THREADS, 0, late, &mut args![yp, ldy, sp, n, tp, width, turn, qp, kp]);
        g.done();
        (q.read(), kv.read())
    }
}

/// Gate 1 on the GPU. The first failure ends the run.
#[test]
#[ignore = "launches kernels: only inside a take. Needs MUSE_EXACT"]
fn the_kernel() {
    let (gpu, host) = (Gpu::new(), turn_table());
    println!();
    gpu.late_control();
    let turn = upload(&gpu.ctx, &host);
    judge(&Run { gpu: Some((gpu, turn)), host });
}

#[test]
#[ignore = "needs MUSE_EXACT; no GPU"]
fn the_judgement_without_a_gpu() {
    let t = std::time::Instant::now();
    println!("\nREHEARSAL: the CPU stands in for the kernel");
    judge(&Run { gpu: None, host: turn_table() });
    println!("REHEARSAL: {:.0} s", t.elapsed().as_secs_f32());
}

fn judge(run: &Run) {
    let (exact, host) = (var("MUSE_EXACT"), &run.host);
    let mut rng = Rng(SEED + 2);
    let table = |window: bool| window.then_some(&host[..]);
    // Real numbers at all positions, in both kinds of layer.
    for l in [0, 3, 31, 51] {
        let y = exact_y(&exact, &format!("L{l}.attn.in"));
        assert_eq!(y.len(), 64 * ROW);
        for window in [true, false] {
            let (mut q, mut kv, mut of) = (0, 0, 0);
            for pos in POSITIONS {
                let lay = two(&mut rng, pos);
                let want = prep(&y, ROW, &lay, table(window), Fault::None);
                let (a, b) = wrong(&run.prep(&y, &lay, window, false), &want);
                (q, kv, of) = (q + a, kv + b, of + want.0.len() + want.1.len());
            }
            println!("G5 PREP L{l}, {} layer, {} positions: {q} query places and {kv} key and value places of {of} differ", if window { "window" } else { "global" }, POSITIONS.len());
            assert_eq!(q + kv, 0);
        }
    }
    // Rule 3: counts, places, neighbours full of NaN, twice; a late input; both kinds of layer.
    let y = exact_y(&exact, "L31.attn.in");
    let mut runs = 0;
    for rows in COUNTS {
        let lay = Layout::new(&mut rng, rows, &[Seq { row: 0, rows, pos: 1000 }]);
        let mut sets: Vec<Vec<Option<usize>>> = vec![(0..rows).map(|i| Some(i % 64)).collect(); 2];
        sets.extend([0, rows / 2, rows - 1].map(|p| (0..rows).map(|i| (i == p).then_some(17)).collect()));
        for (i, from) in sets.iter().enumerate() {
            let y: Vec<f32> = from.iter().flat_map(|r| r.map_or(vec![f32::NAN; ROW], |r| y[r * ROW..][..ROW].to_vec())).collect();
            let (window, late) = (i != 1, i == 1 || i == 3);
            let want = prep(&y, ROW, &lay, table(window), Fault::None);
            assert_eq!(wrong(&run.prep(&y, &lay, window, late), &want), (0, 0), "{rows} rows, set {i}, window {window}, late {late}");
            runs += 1;
        }
    }
    println!("G5 PREP equal bits in {runs} runs at {} counts, 2 of every 5 with a late input", COUNTS.len());
    // Changes that must show.
    let lay = two(&mut rng, 1500);
    let good = prep(&y, ROW, &lay, table(true), Fault::None);
    let mut moved = two(&mut rng, 1500);
    (moved.table, moved.width, moved.pages) = (lay.table.clone(), lay.width, lay.pages);
    moved.seqs[0].pos += 1;
    let shown = [wrong(&run.prep(&y, &moved, true, false), &good), wrong(&run.prep(&y, &lay, false, false), &good)];
    println!("G5 PREP must differ: positions one further {:?}, no turn {:?}", shown[0], shown[1]);
    assert!(shown.iter().all(|s| s.0 > 0 && s.1 > 0));
    if let Some((gpu, _)) = &run.gpu {
        gpu.late_report();
    }
    println!("G5 PREP RESULT: PASS");
}
