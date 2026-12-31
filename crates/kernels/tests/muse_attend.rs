//! `muse_attend`, `muse_attend_merge` and its test exit (kernels/muse/attend.cu). The gates and their limits
//! stand in this file.
//!
//! Gate A: which keys a row sees, equal bits. Gate A2: one key far above all others, equal bits. Gate B: the numbers against f64, within a counted
//! limit. `emulated` computes a row on the CPU in the kernel's own order; it passes the three gates, and with each planted fault it must not.
//!
//! At the end: `muse_attend_pf`, the same attention for long prompts (kernels/muse/attend_pf.cu). Its gates: equal bits with the kernels
//! above, no limit of its own.
#![cfg(dgx_muse)]

mod common;
#[path = "common/muse_run.rs"]
mod muse_run;

use common::*;
use dgx_gpu::{DeviceBuffer, args};
use dgx_kernels::muse::*;
use muse_run::*;

const HD: usize = 128;
const WINDOW: usize = 2048;
const ROW: usize = 8704;
const SEED: u64 = 0x6d75_7365_3562_0003;
/// What untouched outputs hold: ordinary numbers that no output has to be.
const EMPTY16: u16 = 0x1234;
const EMPTY32: f32 = 1.234e-20;
/// Gate B asks instead of passing if the kernel's largest error of a case, in units of the limit, is above ASK and more than BESIDE above that of the
/// CPU's emulation on the same inputs: where equal keys repeat, their weights all round alike, and a correct kernel comes above ASK too.
const ASK: f64 = 0.5;
const BESIDE: f64 = 0.05;
const POSITIONS: [usize; 20] =
    [0, 1, 31, 32, 63, 64, 127, 128, 2046, 2047, 2048, 2049, 4095, 8191, 8192, 16_382, 16_383, 16_384, 262_142, 262_143];

/// Rows of one sequence: the first row, their number, the position of the first.
#[derive(Clone, Copy, Debug)]
struct Seq {
    row: usize,
    rows: usize,
    pos: usize,
}

fn first_of(pos: usize, window: bool) -> usize {
    if window { (pos + 1).saturating_sub(WINDOW) } else { 0 }
}
fn shift_of(pos: usize, window: bool) -> usize {
    // The smallest power of two from 128 on that cuts pos + 1 keys into at most 64 pieces.
    if window { 7 } else { (7..).find(|s| (pos + 1).div_ceil(1 << s) <= 64).unwrap() }
}

/// Everything that a launch reads.
#[derive(Clone)]
struct Case {
    window: bool,
    rows: usize,
    seqs: Vec<Seq>,
    width: usize,
    table: Vec<u32>,
    kv: Vec<u16>,
    q: Vec<u16>,
    gate: Vec<f32>,
}

impl Case {
    fn position(&self, row: usize) -> Option<(usize, usize)> {
        self.seqs.iter().enumerate().find(|(_, s)| (s.row..s.row + s.rows).contains(&row)).map(|(i, s)| (i, s.pos + row - s.row))
    }
    /// The first of the 128 key values of a token; its values follow.
    fn slot(&self, seq: usize, t: usize, kvh: usize) -> usize {
        slot(self.table[seq * self.width + t / PAGE] as usize, t, kvh)
    }
    /// Keys and values `from..=to` of one key-value head, [tokens][128] each.
    fn keys(&self, seq: usize, from: usize, to: usize, kvh: usize) -> (Vec<f32>, Vec<f32>) {
        let (mut k, mut v) = (Vec::with_capacity((to - from + 1) * HD), Vec::with_capacity((to - from + 1) * HD));
        for t in from..=to {
            let s = self.slot(seq, t, kvh);
            k.extend(self.kv[s..s + HD].iter().map(|b| bf16_to_f32(*b)));
            v.extend(self.kv[s + HD..s + 2 * HD].iter().map(|b| bf16_to_f32(*b)));
        }
        (k, v)
    }
}

fn slot(page: usize, t: usize, kvh: usize) -> usize {
    ((page * 2 + kvh) * PAGE + t % PAGE) * 2 * HD
}

/// Pages 1..=n in a random order. Page 0 belongs to every table entry that no row may read, and holds NaN.
fn shuffled(rng: &mut Rng, n: usize) -> Vec<u32> {
    let mut v: Vec<u32> = (1..=n as u32).collect();
    for i in (1..n).rev() {
        v.swap(i, rng.below(i + 1));
    }
    v
}

// ------------------------------------------------------------------------------------------------------ the kernel's order on the CPU

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    NoRoot,
    NaturalExponent,
    SumNotRescaled,
    WeightsNotRescaled,
    MergeNotRescaled,
    KvHeads,
    QueryHeads,
    KeyValue,
    NoGate,
    GateOfTheNextRow,
    GateWithoutSigmoid,
    ValuesOfTheNextKey,
    /// Not in [`FAULTS`]: gate B's limit does not see another order of the sum. Part 2 of 5c compares bits.
    SegmentsFalling,
    SegmentLost,
    /// The largest score is taken without the last segment: what a kernel that reads the scores first could get wrong.
    LargestWithoutLast,
    /// Only the last segment counts for the largest score, as if each segment replaced the one before it.
    LargestOfTheLast,
}

const FAULTS: [Fault; 12] = [
    Fault::NoRoot,
    Fault::NaturalExponent,
    Fault::SumNotRescaled,
    Fault::WeightsNotRescaled,
    Fault::MergeNotRescaled,
    Fault::KvHeads,
    Fault::QueryHeads,
    Fault::KeyValue,
    Fault::NoGate,
    Fault::GateOfTheNextRow,
    Fault::GateWithoutSigmoid,
    Fault::ValuesOfTheNextKey,
];

fn exp2(x: f32) -> f32 {
    (x as f64).exp2() as f32
}

/// A segment's sums: O [128], the largest score m, the sum of the weights l.
type Part = (Vec<f32>, f32, f32);

/// The segments of a row, rising, for the 16 heads of one key-value head: blocks of 32 keys, steps of 16 products.
fn segments(c: &Case, row: usize, kvh: usize, fault: Fault) -> Vec<Vec<Part>> {
    let (seq, pos) = c.position(row).unwrap();
    let (first, shift) = (first_of(pos, c.window), shift_of(pos, c.window));
    let from = first & !31;
    let (mut k, mut v) = c.keys(seq, from, pos, if fault == Fault::KvHeads { 1 - kvh } else { kvh });
    // A hidden key's value counts as 0.
    v[..(first - from) * HD].fill(0.0);
    if fault == Fault::KeyValue {
        std::mem::swap(&mut k, &mut v);
    }
    if fault == Fault::ValuesOfTheNextKey {
        v.drain(..HD);
        v.extend_from_within(v.len() - HD..);
    }
    let factor = match fault {
        Fault::NoRoot => std::f64::consts::LOG2_E as f32,
        Fault::NaturalExponent => (1.0 / 128f64.sqrt()) as f32,
        _ => (std::f64::consts::LOG2_E / 128f64.sqrt()) as f32,
    };
    let mut heads = Vec::with_capacity(16);
    for h in 0..16 {
        let qh = kvh * 16 + if fault == Fault::QueryHeads { h ^ 1 } else { h };
        let q: Vec<f32> = c.q[(row * 32 + qh) * HD..][..HD].iter().map(|b| bf16_to_f32(*b)).collect();
        let mut parts: Vec<Part> = Vec::new();
        for seg in first >> shift..=pos >> shift {
            let (mut o, mut m, mut l) = (vec![0f32; HD], f32::NEG_INFINITY, 0f32);
            for k0 in ((seg << shift).max(from)..((seg + 1) << shift).min(pos + 1)).step_by(32) {
                let at = |i: usize| (k0 + i - from) * HD;
                let seen = |i: usize| (first..=pos).contains(&(k0 + i));
                let mut s = [f32::NEG_INFINITY; 32];
                for (i, s) in s.iter_mut().enumerate().filter(|(i, _)| seen(*i)) {
                    let key = &k[at(i)..][..HD];
                    let mut sum = 0f32;
                    for (a, b) in q.chunks_exact(16).zip(key.chunks_exact(16)) {
                        sum = (sum as f64 + a.iter().zip(b).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>()) as f32;
                    }
                    *s = sum * factor;
                }
                let mx = s.iter().fold(m, |a, b| a.max(*b));
                let f = exp2(m - mx);
                let p: Vec<f32> = (0..32).map(|i| if seen(i) { to_bf(exp2(s[i] - mx)) } else { 0.0 }).collect();
                let lane = |t: usize| (0..4).fold(0f32, |a, n| a + (p[8 * n + 2 * t] + p[8 * n + 2 * t + 1]));
                let sum = (lane(0) + lane(1)) + (lane(2) + lane(3));
                l = l.mul_add(if fault == Fault::WeightsNotRescaled && l > 0.0 { 1.0 } else { f }, sum);
                let f = if fault == Fault::SumNotRescaled && m > f32::NEG_INFINITY { 1.0 } else { f };
                m = mx;
                o.iter_mut().for_each(|x| *x *= f);
                for step in 0..2 {
                    let mut add = [0f64; HD];
                    for i in (16 * step..16 * step + 16).filter(|i| p[*i] != 0.0) {
                        let value = &v[at(i)..][..HD];
                        add.iter_mut().zip(value).for_each(|(a, v)| *a += p[i] as f64 * *v as f64);
                    }
                    o.iter_mut().zip(&add).for_each(|(o, a)| *o = (*o as f64 + a) as f32);
                }
            }
            parts.push((o, m, l));
        }
        heads.push(parts);
    }
    heads
}

/// The 16 heads of one key-value head for a row, [16][128], before the last rounding.
fn emulated(c: &Case, row: usize, kvh: usize, fault: Fault) -> Vec<f32> {
    let mut out = Vec::with_capacity(16 * HD);
    for (h, mut parts) in segments(c, row, kvh, fault).into_iter().enumerate() {
        if fault == Fault::SegmentsFalling {
            parts.reverse();
        }
        if fault == Fault::SegmentLost && parts.len() > 1 {
            parts.remove(parts.len() / 2);
        }
        let known = parts.len() - usize::from(fault == Fault::LargestWithoutLast && parts.len() > 1);
        let most = parts[if fault == Fault::LargestOfTheLast { parts.len() - 1 } else { 0 }..known].iter().fold(f32::NEG_INFINITY, |a, p| a.max(p.1));
        let (mut o, mut l) = (vec![0f32; HD], 0f32);
        for (po, m, pl) in &parts {
            let w = if fault == Fault::MergeNotRescaled { 1.0 } else { exp2(m - most) };
            l = w.mul_add(*pl, l);
            o.iter_mut().zip(po).for_each(|(o, x)| *o = w.mul_add(*x, *o));
        }
        let r = 1.0 / l;
        let g = &c.gate[(if fault == Fault::GateOfTheNextRow { (row + 1) % c.rows } else { row } * 32 + kvh * 16 + h) * HD..][..HD];
        out.extend(o.iter().zip(g).map(|(o, g)| {
            let sig = match fault {
                Fault::NoGate => 1.0,
                Fault::GateWithoutSigmoid => *g,
                _ => 1.0 / (1.0 + (-*g as f64).exp() as f32),
            };
            (o * r) * sig
        }));
    }
    out
}

// ------------------------------------------------------------------------------------------------------- gate A: which keys are seen

/// The three patterns of values: the dimension that is not 0 in key t of a sequence, and its sign.
fn mark(pattern: usize, seq: usize, t: usize, kvh: usize) -> (usize, i64) {
    let (d, sign) = match pattern {
        1 => (t % 128, if t / 128 % 2 == 0 { 1 } else { -1 }),
        2 => (t / PAGE % 128, 1),
        _ => (t / PAGE / 128, 1),
    };
    // The key-value heads and the sequences differ by a shift.
    ((d + 37 * kvh + 11 * seq) % 128, sign)
}

/// A case for gate A or A2. `content` gives the 128 keys and values of a token; every slot that no row of `judged` sees holds NaN or infinity.
fn exact_case(rng: &mut Rng, rows: usize, seqs: &[Seq], window: bool, judged: &[usize], q: f32, content: impl Fn(usize, usize, usize) -> (f32, Vec<f32>)) -> Case {
    let mut c = Case { window, rows, seqs: seqs.to_vec(), width: 0, table: vec![], kv: vec![], q: vec![f32_to_bf16(q); rows * 32 * HD], gate: vec![100.0; rows * 32 * HD] };
    c.width = seqs.iter().map(|s| (s.pos + s.rows - 1) / PAGE + 1).max().unwrap();
    let need: Vec<(usize, usize)> =
        seqs.iter().enumerate().flat_map(|(i, s)| (first_of(s.pos, window) / PAGE..=(s.pos + s.rows - 1) / PAGE).map(move |p| (i, p))).collect();
    // Three pages belong to nobody.
    let order = shuffled(rng, need.len() + 3);
    c.table = vec![0; seqs.len() * c.width];
    for ((i, p), page) in need.iter().zip(&order) {
        c.table[i * c.width + p] = *page;
    }
    c.kv = vec![NAN16; (need.len() + 4) * PAGE * TOKEN_VALUES];
    c.kv.iter_mut().step_by(3).for_each(|x| *x = 0x7f80);
    for (i, _) in seqs.iter().enumerate() {
        let seen: Vec<(usize, usize)> =
            judged.iter().filter_map(|r| c.position(*r)).filter(|(s, _)| *s == i).map(|(_, pos)| (first_of(pos, window), pos)).collect();
        let Some(from) = seen.iter().map(|x| x.0).min() else { continue };
        for t in from..=seen.iter().map(|x| x.1).max().unwrap() {
            if !seen.iter().any(|(a, b)| (*a..=*b).contains(&t)) {
                continue;
            }
            for kvh in 0..2 {
                let (k, v) = content(i, t, kvh);
                let s = c.slot(i, t, kvh);
                c.kv[s..s + HD].fill(f32_to_bf16(k));
                c.kv[s + HD..s + 2 * HD].iter_mut().zip(v).for_each(|(to, v)| *to = f32_to_bf16(v));
            }
        }
    }
    c
}

fn case_a(rng: &mut Rng, rows: usize, seqs: &[Seq], window: bool, judged: &[usize], pattern: usize) -> Case {
    exact_case(rng, rows, seqs, window, judged, 0.0, |seq, t, kvh| {
        let (d, sign) = mark(pattern, seq, t, kvh);
        let mut v = vec![0f32; HD];
        v[d] = sign as f32;
        (1.0, v)
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Lost {
    Nothing,
    Window2047,
    Window2049,
    OwnKey,
    OneTooFar,
    FirstOfAPage,
    PagesExchanged,
    NeighbourTable,
    Segment,
    SegmentTwice,
    HiddenNotZero,
    Page4,
    Page128,
}

/// The keys (sequence, token) that a kernel with this fault adds up for a row, one by one.
fn read_by(seqs: &[Seq], window: bool, seq: usize, pos: usize, fault: Lost) -> Vec<(usize, usize)> {
    let (mut first, mut last, shift) = (first_of(pos, window), pos, shift_of(pos, window));
    match fault {
        Lost::Window2047 if window && pos >= WINDOW - 1 => first += 1,
        Lost::Window2049 if window && first > 0 => first -= 1,
        Lost::OwnKey => last = pos.wrapping_sub(1),
        Lost::OneTooFar => last += 1,
        Lost::HiddenNotZero => last |= 31,
        _ => {}
    }
    if last == usize::MAX {
        return vec![];
    }
    let (p0, p1) = (first / PAGE, last / PAGE);
    let mut keys = Vec::with_capacity(last - first + 1);
    for t in first..=last {
        let (page, at) = (t / PAGE, t % PAGE);
        match fault {
            Lost::FirstOfAPage if t == p1 * PAGE => {}
            Lost::PagesExchanged if page == p0 => keys.push((seq, p1 * PAGE + at)),
            Lost::PagesExchanged if page == p1 => keys.push((seq, p0 * PAGE + at)),
            Lost::NeighbourTable => keys.push(((seq + 1) % seqs.len().max(2), t)),
            Lost::Segment if t >> shift == last >> shift >> 1 => {}
            Lost::SegmentTwice if t >> shift == last >> shift >> 1 => keys.extend([(seq, t); 2]),
            Lost::Page4 if page == p0 + 1 && p0 + 5 <= p1 => keys.push((seq, t + 4 * PAGE)),
            Lost::Page128 if page == p0 && p0 + 128 <= p1 => keys.push((seq, t + 128 * PAGE)),
            _ => keys.push((seq, t)),
        }
    }
    keys
}

/// The row's 128 outputs of a key-value head, the same for its 16 heads, in BF16.
fn right_a(seqs: &[Seq], window: bool, seq: usize, pos: usize, kvh: usize, pattern: usize, fault: Lost) -> Vec<u16> {
    let (mut sum, mut n, mut hidden) = (vec![0i64; HD], 0u32, false);
    for (s, t) in read_by(seqs, window, seq, pos, fault) {
        n += 1;
        // Another sequence's slots, and those that the row does not see, hold NaN.
        if s >= seqs.len() || !(first_of(seqs[s].pos, window)..seqs[s].pos + seqs[s].rows).contains(&t) || (s == seq && t > pos) {
            hidden = true;
            continue;
        }
        let (d, sign) = mark(pattern, s, t, kvh);
        sum[d] += sign;
    }
    let r = 1.0 / n as f32;
    sum.iter().map(|s| if hidden { NAN16 } else { f32_to_bf16(*s as f32 * r) }).collect()
}

fn single(pos: usize) -> [Seq; 1] {
    [Seq { row: 0, rows: 1, pos }]
}

#[test]
fn gate_a_sees_each_fault() {
    use Lost::*;
    let at = |pos, window, pattern, fault| (0..2).map(|k| differ(&right_a(&single(pos), window, 0, pos, k, pattern, fault), &right_a(&single(pos), window, 0, pos, k, pattern, Nothing))).sum::<usize>();
    // At each position with segments longer than 128, by at least one of the three patterns.
    for pos in POSITIONS.into_iter().filter(|p| shift_of(*p, false) > 7) {
        for fault in [Page4, Page128, Segment] {
            let n = [1, 2, 3].map(|p| at(pos, false, p, fault));
            println!("global, position {pos}, {fault:?}: patterns 1 to 3 differ in {n:?} places");
            assert!(n.iter().any(|n| *n > 0), "{pos}: {fault:?}");
        }
    }
    // The others at the positions where the fault changes what is read.
    for fault in [Window2047, Window2049, OwnKey, OneTooFar, FirstOfAPage, PagesExchanged, NeighbourTable, Segment, SegmentTwice, HiddenNotZero] {
        for window in [true, false] {
            if !window && [Window2047, Window2049].contains(&fault) {
                continue;
            }
            let shown: Vec<usize> = POSITIONS.into_iter().filter(|p| [1, 2, 3].iter().any(|k| at(*p, window, *k, fault) > 0)).collect();
            println!("{}, {fault:?}: shows at {} of {} positions", if window { "window" } else { "global" }, shown.len(), POSITIONS.len());
            assert!(shown.len() >= 3, "{fault:?} shows only at {shown:?}");
        }
    }
}

// ----------------------------------------------------------------------------------------------- gate A2: one key far above all others

/// The values of a key: three digits of its token number, base 128, one after the other along the 128 values, each plus 1; the second key-value head
/// has 128 more. All are whole numbers from 1 to 256, which BF16 holds, and together they are different for every key.
fn digits(t: usize, kvh: usize) -> Vec<f32> {
    (0..HD).map(|d| (1 + (t >> (7 * (d % 3)) & 127) + 128 * kvh) as f32).collect()
}

fn needle_case(rng: &mut Rng, pos: usize, window: bool, needle: usize) -> Case {
    exact_case(rng, 1, &single(pos), window, &[0], 3.0, |_, t, kvh| (if t == needle { 3.0 } else { 0.0 }, digits(t, kvh)))
}

/// First and last key, both sides of the first and the last edge of a page and of a segment.
fn needles(pos: usize, window: bool) -> Vec<usize> {
    let (first, seg) = (first_of(pos, window), 1 << shift_of(pos, window));
    let edges = [first / PAGE * PAGE + PAGE, pos / PAGE * PAGE, first / seg * seg + seg, pos / seg * seg];
    let mut v: Vec<usize> = edges.iter().flat_map(|e| [e.wrapping_sub(1), *e]).chain([first, pos]).filter(|t| (first..=pos).contains(t)).collect();
    v.sort();
    v.dedup();
    v
}

const NEEDLE_POSITIONS: [usize; 4] = [2049, 8192, 16_383, 262_143];

#[test]
fn gate_a2_sees_each_fault() {
    let mut rng = Rng(SEED);
    for (pos, window) in [(2049, true), (2049, false), (8192, false)] {
        for needle in needles(pos, window) {
            let c = needle_case(&mut rng, pos, window, needle);
            for kvh in 0..2 {
                let y = emulated(&c, 0, kvh, Fault::None);
                assert!(y.chunks_exact(HD).all(|h| differ(h, &digits(needle, kvh)) == 0), "position {pos}, needle {needle}: {:?}", &y[..4]);
            }
            // Keys of the page before, values of the next page, the slot one further: another key's values come out.
            for (fault, dk, dv) in [("keys of the page before", 64i64, 0i64), ("keys and values from different pages", 0, 64), ("the slot one further", -1, 0)] {
                let winner = needle as i64 + dk;
                let seen = (first_of(pos, window) as i64..=pos as i64).contains(&winner);
                let got = if seen { digits((winner + dv) as usize, 0) } else { vec![f32::NAN; HD] };
                assert!(differ(&got, &digits(needle, 0)) > 0, "position {pos}, needle {needle}: {fault}");
            }
        }
    }
    let mut all: Vec<Vec<u32>> = (0..262_144).step_by(97).chain(0..4096).map(|t| digits(t, 0)[..3].iter().map(|v| v.to_bits()).collect()).collect();
    let n = all.len();
    all.sort();
    all.dedup();
    assert!(n - all.len() <= 4096 / 97 + 1, "two keys have the same values");
}

// ------------------------------------------------------------------------------------------------------- gate B: against f64

/// One row of a recorded result of attn.in as `muse_prep` hands it on: heads 0 to 31 are queries, 32 and 33 keys, 34 and 35 values.
fn prepared(y: &[f32], head: usize, pos: Option<usize>) -> Vec<u16> {
    let v = &y[head * HD..][..HD];
    if head >= 34 {
        return v.iter().map(|x| f32_to_bf16(*x)).collect();
    }
    let r = if head < 32 { 3.87 } else { 1.0 } / (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / HD as f64 + 1e-5).sqrt();
    let mut n: Vec<f64> = v.iter().map(|x| *x as f64 * r).collect();
    if let Some(pos) = pos {
        for j in 0..64 {
            let (s, c) = (pos as f64 * 500_000f64.powf(-(j as f64) / 64.0)).sin_cos();
            (n[j], n[j + 64]) = (n[j] * c - n[j + 64] * s, n[j + 64] * c + n[j] * s);
        }
    }
    n.iter().map(|x| f32_to_bf16(*x as f32)).collect()
}

/// Eight sessions of eight rows on one common text, or one long row.
const SESSIONS: [usize; 8] = [1900, 2040, 2500, 3000, 4090, 5000, 5500, 5990];

/// Where q, k, v and the gate come from.
enum Source<'a> {
    /// The 64 recorded rows of attn.in's exact sums; as keys they repeat.
    Recorded(&'a [f32]),
    Random,
    /// The scores rise with the position, so that the largest one changes inside every segment.
    Rising,
    /// One key takes nearly all weight, about 97 %, so that a wrong scale still shows; a later one is stronger.
    OneKey,
}

fn case_b(rng: &mut Rng, from: &Source, window: bool, long: bool) -> Case {
    let seqs: Vec<Seq> =
        if long { single(65_535).to_vec() } else { SESSIONS.iter().enumerate().map(|(i, p)| Seq { row: 8 * i, rows: 8, pos: *p }).collect() };
    let (rows, tokens) = (seqs.iter().map(|s| s.rows).sum::<usize>(), seqs.iter().map(|s| s.pos + s.rows).max().unwrap());
    let pages = tokens.div_ceil(PAGE);
    let order = shuffled(rng, pages + 3);
    let mut c = Case {
        window,
        rows,
        width: pages,
        table: seqs.iter().flat_map(|_| order[..pages].to_vec()).collect(),
        seqs,
        kv: vec![NAN16; (pages + 4) * PAGE * TOKEN_VALUES],
        q: vec![],
        gate: vec![],
    };
    let mut bell = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.bell()).collect() };
    let u = bell(HD);
    let turn = |pos: usize| window.then_some(pos);
    for row in 0..rows {
        let pos = c.position(row).unwrap().1;
        match from {
            Source::Recorded(y) => {
                let y = &y[row * ROW..][..ROW];
                c.q.extend((0..32).flat_map(|h| prepared(y, h, turn(pos))));
                c.gate.extend(&y[36 * HD..]);
            }
            _ => {
                let own = if matches!(from, Source::Random) { 0.0 } else { 0.8 };
                c.q.extend(bell(32 * HD).iter().enumerate().map(|(i, x)| f32_to_bf16(3.87 * (own * u[i % HD] + (1.0 - own * own).sqrt() * x))));
                c.gate.extend(bell(32 * HD).iter().map(|x| 2.0 * x));
            }
        }
    }
    for t in 0..tokens {
        for kvh in 0..2 {
            let s = c.slot(0, t, kvh);
            let (k, v) = match from {
                Source::Recorded(y) => {
                    let y = &y[t % 64 * ROW..][..ROW];
                    (prepared(y, 32 + kvh, turn(t)), prepared(y, 34 + kvh, None))
                }
                _ => {
                    let (own, noise) = match from {
                        Source::Rising => (1.5 * t as f32 / tokens as f32, 0.9),
                        Source::OneKey if t % 1000 == 777 => (1.0 + 0.1 * (t / 1000) as f32, 0.1),
                        _ => (0.0, 1.0),
                    };
                    (bell(HD).iter().zip(&u).map(|(x, u)| f32_to_bf16(own * u + noise * x)).collect(), bell(HD).iter().map(|x| f32_to_bf16(1.7 * x)).collect())
                }
            };
            c.kv[s..s + HD].copy_from_slice(&k);
            c.kv[s + HD..s + 2 * HD].copy_from_slice(&v);
        }
    }
    c
}

/// Gate B's judgement of the kernel and of the CPU's emulation, against the same exact values and limits.
#[derive(Clone, Copy, Debug, Default)]
struct Judged {
    kernel: Within,
    emulated: Within,
    /// The largest difference between the two, in units of the limit, and how many outputs have equal bits.
    apart: f64,
    equal: usize,
    /// How many keys hold 90 % of the weight in the head with the kernel's largest error.
    keys: usize,
}

impl Judged {
    fn join(&mut self, o: Judged) {
        if o.kernel.largest > self.kernel.largest {
            self.keys = o.keys;
        }
        self.kernel.join(o.kernel);
        self.emulated.join(o.emulated);
        (self.apart, self.equal) = (self.apart.max(o.apart), self.equal + o.equal);
    }
    fn asks(&self) -> bool {
        self.kernel.largest > ASK && self.kernel.largest > self.emulated.largest + BESIDE
    }
}

fn judge_b(c: &Case, row: usize, kvh: usize, got: &[f32]) -> Within {
    judge_both(c, row, kvh, got, got).kernel
}

/// Judges the 16 heads of a key-value head for a row, [16][128] values before their last rounding, against f64.
fn judge_both(c: &Case, row: usize, kvh: usize, got: &[f32], emulated: &[f32]) -> Judged {
    let (seq, pos) = c.position(row).unwrap();
    let first = first_of(pos, c.window);
    let (k, v) = c.keys(seq, first, pos, kvh);
    let v: Vec<f64> = v.iter().map(|x| *x as f64).collect();
    let blocks = (1usize << shift_of(pos, c.window)) as f64 / 32.0;
    let most = v.iter().fold(0f64, |a, x| a.max(x.abs()));
    let mut all = Judged::default();
    for h in 0..16 {
        let mut j = Judged::default();
        let q: Vec<f64> = c.q[(row * 32 + kvh * 16 + h) * HD..][..HD].iter().map(|b| bf16_to_f32(*b) as f64).collect();
        // Each key's score in powers of two, and L of its eight steps.
        let scores: Vec<(f64, f64)> = k.chunks_exact(HD).map(|k| {
            let (mut sum, mut l) = (0f64, 0f64);
            for (a, b) in q.chunks_exact(16).zip(k.chunks_exact(16)) {
                let (mut s, mut z) = (0f64, 0f64);
                for (a, b) in a.iter().zip(b) {
                    let t = a * *b as f64;
                    (s, z) = (s + t, z + t.abs());
                }
                l += 36.0 * sum.abs() + 14.0 * z;
                sum += s;
            }
            (sum * std::f64::consts::LOG2_E / 128f64.sqrt(), 1.003 * U * l)
        }).collect();
        let xm = scores.iter().fold(f64::NEG_INFINITY, |a, s| a.max(s.0));
        let mut w: Vec<f64> = scores.iter().map(|s| (s.0 - xm).exp2()).collect();
        let total: f64 = w.iter().sum();
        w.iter_mut().for_each(|w| *w /= total);
        let (mut a, mut big, mut spread) = ([0f64; HD], [0f64; HD], [0f64; HD]);
        for (w, v) in w.iter().zip(v.chunks_exact(HD)) {
            for d in 0..HD {
                a[d] += w * v[d];
                big[d] += w * v[d].abs();
            }
        }
        for ((w, v), (x, l)) in w.iter().zip(v.chunks_exact(HD)).zip(&scores) {
            let rho = 1.0 / 256.0 + 0.0885 * l + U * (2.1 * x.abs() + 0.7 * (x - xm).abs() + 6.0 * blocks + 190.0);
            for d in 0..HD {
                spread[d] += w * rho * (v[d] - a[d]).abs();
            }
        }
        for d in 0..HD {
            let sig = 1.0 / (1.0 + (-(c.gate[(row * 32 + kvh * 16 + h) * HD + d] as f64)).exp());
            let limit = sig * (1.01 * spread[d] + U * big[d] * (72.0 * blocks + 164.0 + 3.0 * blocks)) + 2f64.powi(-100) * most;
            let (y, e) = (got[h * HD + d], emulated[h * HD + d]);
            j.kernel.add(y as f64, sig * a[d], limit);
            j.emulated.add(e as f64, sig * a[d], limit);
            j.equal += usize::from(y.same(e));
            if !y.same(e) {
                let apart = (y as f64 - e as f64).abs() / limit;
                j.apart = if apart.is_nan() { f64::INFINITY } else { j.apart.max(apart) };
            }
        }
        if j.kernel.largest > all.kernel.largest {
            w.sort_by(|a, b| b.total_cmp(a));
            j.keys = 1 + w.iter().scan(0f64, |s, w| { *s += w; Some(*s) }).take_while(|s| *s < 0.9).count();
        }
        all.join(j);
    }
    all
}

/// All rows of a case; `y` and `e`: [rows][4096] before the last rounding, of the kernel and of the emulation.
fn judge_all(c: &Case, y: &[f32], e: &[f32]) -> Judged {
    let mut all = Judged::default();
    spread(2 * c.rows, |i| {
        let at = (i / 2 * 32 + i % 2 * 16) * HD;
        judge_both(c, i / 2, i % 2, &y[at..][..16 * HD], &e[at..][..16 * HD])
    }).into_iter().for_each(|j| all.join(j));
    all
}

fn emulated_rows(c: &Case) -> Vec<f32> {
    spread(2 * c.rows, |i| match c.position(i / 2) {
        Some(_) => emulated(c, i / 2, i % 2, Fault::None),
        None => vec![EMPTY32; 16 * HD],
    }).concat()
}

/// The cases of gate B by name. The recorded ones need MUSE_EXACT.
fn sources<'a>(recorded: &'a [(String, Vec<f32>)]) -> Vec<(String, Source<'a>)> {
    let mut v: Vec<(String, Source)> = recorded.iter().map(|(n, y)| (n.clone(), Source::Recorded(y))).collect();
    v.extend([("seed 1".to_string(), Source::Random), ("seed 2".into(), Source::Random), ("seed 3".into(), Source::Random), ("rising".into(), Source::Rising), ("one key".into(), Source::OneKey)]);
    v
}

fn recorded() -> Vec<(String, Vec<f32>)> {
    let exact = var("MUSE_EXACT");
    [0, 3, 31, 51].map(|l| (format!("L{l}"), exact_y(&exact, &format!("L{l}.attn.in")))).to_vec()
}

/// Each fault on two rows of a case, window and global: the largest error in units of the limit.
fn faults_in(seed: u64, name: &str, source: &Source, shown: &mut Vec<(Fault, usize, usize)>) {
    for window in [true, false] {
        let c = case_b(&mut Rng(SEED + 100 + seed), source, window, false);
        let pick = [(17, 0), (44, 1)];
        let run = |fault: Fault| {
            let mut j = Within::default();
            spread(pick.len(), |i| judge_b(&c, pick[i].0, pick[i].1, &emulated(&c, pick[i].0, pick[i].1, fault))).into_iter().for_each(|x| j.join(x));
            j
        };
        let good = run(Fault::None);
        assert!(good.outside == 0 && good.largest > 0.0, "{name}: {good:?}");
        let mut line = String::new();
        for (i, fault) in FAULTS.into_iter().enumerate() {
            let j = run(fault);
            line += &format!(" {fault:?} {:.1}", j.largest);
            shown[i].1 += usize::from(j.largest > 2.0);
            shown[i].2 += 1;
        }
        println!("{name}, {}: correct {:.3} of the limit;{line}", if window { "window" } else { "global" }, good.largest);
    }
}

fn all_shown(shown: &[(Fault, usize, usize)]) {
    for (fault, yes, n) in shown {
        println!("{fault:?}: above two limits in {yes} of {n} cases");
        // The two rescaling faults show only where the largest score changes inside a segment.
        let rescale = [Fault::SumNotRescaled, Fault::WeightsNotRescaled].contains(fault);
        assert!(if rescale { *yes > 0 } else { yes == n }, "{fault:?}");
    }
}

#[test]
fn the_ask_rule() {
    let j = |k: f64, e: f64| Judged { kernel: Within { largest: k, ..Default::default() }, emulated: Within { largest: e, ..Default::default() }, ..Default::default() }.asks();
    assert!(!j(0.49, 0.1) && j(0.51, 0.1) && !j(0.65, 0.62) && j(0.68, 0.62) && j(0.51, 0.45) && !j(0.40, 0.0));
}

#[test]
fn gate_b_sees_each_fault() {
    let mut shown: Vec<(Fault, usize, usize)> = FAULTS.map(|f| (f, 0, 0)).to_vec();
    for (i, (name, s)) in sources(&[]).iter().enumerate() {
        faults_in(i as u64, name, s, &mut shown);
    }
    all_shown(&shown);
}

#[test]
#[ignore = "needs MUSE_EXACT; no GPU"]
fn gate_b_sees_each_fault_on_the_real_numbers() {
    let recorded = recorded();
    let mut shown: Vec<(Fault, usize, usize)> = FAULTS.map(|f| (f, 0, 0)).to_vec();
    for (i, (name, s)) in sources(&recorded).iter().take(4).enumerate() {
        faults_in(i as u64, name, s, &mut shown);
    }
    all_shown(&shown);
}

// ------------------------------------------------------------------------------------------------------------------- the judged run

/// The kernels on the GPU, or, without one, the emulation in their place: that rehearses the test, not the kernels.
struct Run {
    gpu: Option<(Gpu, std::cell::RefCell<DeviceBuffer<f32>>)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Late {
    No,
    Queries,
    Gate,
}

/// Values between two rows of the gate and of the output.
const GAP: usize = 24;

fn list(c: &Case) -> Vec<[usize; 3]> {
    c.seqs.iter().map(|s| [s.row, s.rows, s.pos]).collect()
}

/// The launch checks of muse_attend and of both forms of its merge.
#[allow(clippy::too_many_arguments)]
fn check_decode(c: &Case, seqs: u64, table: u64, q: u64, kv: u64, part: u64, gate: u64, ld: usize, y: u64, exit: u64) {
    check_seqs(seqs, table, &list(c), c.width, c.rows);
    check_attend(q, kv, part);
    check_attend_merge(ATTEND_MERGE, part, gate, ld, y, ld);
    check_attend_merge(ATTEND_MERGE_EXIT, part, gate, ld, exit, ld);
}

impl Run {
    /// The row's outputs, [rows][4096]: FP32 before the last rounding, and the engine's BF16.
    fn both(&self, c: &Case, late: Late) -> (Vec<f32>, Vec<u16>) {
        let Some((g, part)) = &self.gpu else {
            let y = emulated_rows(c);
            let b = y.iter().map(|v| if *v == EMPTY32 { EMPTY16 } else { f32_to_bf16(*v) }).collect();
            return (y, b);
        };
        let seqs: Vec<i32> = c.seqs.iter().flat_map(|s| [s.row as i32, s.rows as i32, s.pos as i32, -1]).collect();
        let (seqs, table, kv) = (upload(&g.ctx, &seqs), upload(&g.ctx, &c.table), upload(&g.ctx, &c.kv));
        let (qw, gw) = (words16(&c.q), words32(&wide(&c.gate, 32 * HD, 32 * HD + GAP, f32::NAN)));
        let old = |w: &[u32], late: bool, v: u32| if late { upload(&g.ctx, &vec![v; w.len()]) } else { upload(&g.ctx, w) };
        let (q, gate) = (old(&qw, late == Late::Queries, 0x3f80_3f00), old(&gw, late == Late::Gate, 1.5f32.to_bits()));
        let mut part = part.borrow_mut();
        assert!(c.rows * PART_ROW <= part.len());
        let (exit, engine) = (Out::new(g, c.rows * (32 * HD + GAP), EMPTY32), Out::new(g, c.rows * (32 * HD + GAP), EMPTY16));
        // Every byte 0xff: a partial result that nobody wrote is NaN.
        part.memset_u8(0xff).unwrap();
        g.done();
        // Alive until the last launch has ended.
        let right = upload(&g.ctx, if late == Late::Gate { &gw } else { &qw });
        if late == Late::Queries {
            g.arrives_late(&q, &right);
        }
        let (qp, sp, tp, kp, pp, gp, ep, yp) =
            (q.device_ptr(), seqs.device_ptr(), table.device_ptr(), kv.device_ptr(), part.device_ptr(), gate.device_ptr(), exit.ptr(), engine.ptr());
        let (n, width, window, ld) = (c.seqs.len() as i32, c.width as i32, c.window as i32, (32 * HD + GAP) as i32);
        check_decode(c, sp, tp, qp, kp, pp, gp, ld as usize, yp, ep);
        g.launch(ATTEND, (48, 1), ATTEND_THREADS, ATTEND_SMEM_BYTES, true, &mut args![qp, sp, n, tp, width, kp, window, pp]);
        if late == Late::Gate {
            g.done();
            g.arrives_late(&gate, &right);
            g.launch(ATTEND_MERGE, (c.rows as u32, 2), MERGE_THREADS, 0, true, &mut args![pp, gp, ld, sp, n, window, yp, ld]);
            g.done();
        } else {
            g.launch(ATTEND_MERGE, (c.rows as u32, 2), MERGE_THREADS, 0, true, &mut args![pp, gp, ld, sp, n, window, yp, ld]);
        }
        g.launch(ATTEND_MERGE_EXIT, (c.rows as u32, 2), MERGE_THREADS, 0, true, &mut args![pp, gp, ld, sp, n, window, ep, ld]);
        g.done();
        (narrow(&exit.read(), 32 * HD, 32 * HD + GAP, EMPTY32), narrow(&engine.read(), 32 * HD, 32 * HD + GAP, EMPTY16))
    }

    /// Places where the engine's form is not the exit's value, rounded once; rows of no sequence must stay as they were.
    fn engine(&self, c: &Case, late: Late) -> (Vec<f32>, Vec<u16>) {
        let (y, b) = self.both(c, late);
        let want: Vec<u16> = (0..c.rows).flat_map(|r| {
            let row = &y[r * 32 * HD..][..32 * HD];
            match c.position(r) {
                Some(_) => row.iter().map(|v| f32_to_bf16(*v)).collect::<Vec<_>>(),
                None => {
                    assert!(row.iter().all(|v| *v == EMPTY32), "a row of no sequence was written");
                    vec![EMPTY16; 32 * HD]
                }
            }
        }).collect();
        assert_eq!(differ(&b, &want), 0, "the engine's form is not the exit's value, rounded once");
        (y, b)
    }
}

/// Outputs of the judged rows that are not the exact ones of gate A.
fn wrong_a(c: &Case, got: &[u16], judged: &[usize], pattern: usize) -> usize {
    judged.iter().filter_map(|r| c.position(*r).map(|p| (*r, p))).map(|(row, (seq, pos))| {
        (0..2).map(|kvh| {
            let want = right_a(&c.seqs, c.window, seq, pos, kvh, pattern, Lost::Nothing);
            (0..16).map(|h| differ(&got[(row * 32 + kvh * 16 + h) * HD..][..HD], &want)).sum::<usize>()
        }).sum::<usize>()
    }).sum()
}

fn judge(run: &Run) {
    let mut rng = Rng(SEED + 7);
    let recorded = recorded();
    // Gate A: single rows, then sessions of several rows, then each row by itself with everything poisoned that it must not see.
    let sessions: [(usize, Vec<Seq>); 3] = [
        (16, vec![Seq { row: 0, rows: 16, pos: 8184 }]),
        (40, vec![Seq { row: 3, rows: 16, pos: 2040 }, Seq { row: 22, rows: 16, pos: 16_376 }]),
        (64, [(1, 0), (2, 31), (3, 63), (5, 127), (8, 2046), (9, 4095), (13, 8190), (16, 16_383)].iter().scan(0, |row, (rows, pos)| {
            let s = Seq { row: *row, rows: *rows, pos: *pos };
            *row += rows + 1;
            Some(s)
        }).collect()),
    ];
    for window in [true, false] {
        let kind = if window { "window" } else { "global" };
        let (mut wrong, mut of, mut runs) = (0, 0, 0);
        for pos in POSITIONS {
            for pattern in 1..4 {
                let c = case_a(&mut rng, 1, &single(pos), window, &[0], pattern);
                // Without a GPU the longest rows would take minutes: there they are only built.
                if run.gpu.is_none() && pos > 20_000 {
                    continue;
                }
                let n = wrong_a(&c, &run.engine(&c, Late::No).1, &[0], pattern);
                (wrong, of, runs) = (wrong + n, of + 32 * HD, runs + 1);
            }
        }
        println!("G5 ATTEND A {kind}, single rows: {wrong} of {of} places differ in {runs} runs");
        assert_eq!(wrong, 0);
        let (mut wrong, mut of, mut runs) = (0, 0, 0);
        for (rows, seqs) in &sessions {
            let all: Vec<usize> = (0..*rows).collect();
            for pattern in 1..4 {
                let c = case_a(&mut rng, *rows, seqs, window, &all, pattern);
                let n = wrong_a(&c, &run.engine(&c, Late::No).1, &all, pattern);
                (wrong, of, runs) = (wrong + n, of + seqs.iter().map(|s| s.rows).sum::<usize>() * 32 * HD, runs + 1);
            }
        }
        println!("G5 ATTEND A {kind}, 1, 2 and 8 sessions: {wrong} of {of} places differ in {runs} runs");
        assert_eq!(wrong, 0);
        let (mut wrong, mut of, mut runs) = (0, 0, 0);
        for (rows, seqs) in &sessions[..2] {
            for r in (0..*rows).filter(|r| seqs.iter().any(|s| (s.row..s.row + s.rows).contains(r))) {
                let c = case_a(&mut rng, *rows, seqs, window, &[r], 1);
                let n = wrong_a(&c, &run.both(&c, Late::No).1, &[r], 1);
                (wrong, of, runs) = (wrong + n, of + 32 * HD, runs + 1);
            }
        }
        println!("G5 ATTEND A {kind}, each row with its neighbours' own keys poisoned: {wrong} of {of} places differ in {runs} runs");
        assert_eq!(wrong, 0);
        let (mut wrong, mut of, mut runs) = (0, 0, 0);
        for pos in NEEDLE_POSITIONS {
            for needle in needles(pos, window) {
                let c = needle_case(&mut rng, pos, window, needle);
                if run.gpu.is_none() && pos > 20_000 {
                    continue;
                }
                let y = run.engine(&c, Late::No).0;
                wrong += (0..32).map(|h| differ(&y[h * HD..][..HD], &digits(needle, h / 16))).sum::<usize>();
                (of, runs) = (of + 32 * HD, runs + 1);
            }
        }
        let all: usize = NEEDLE_POSITIONS.iter().map(|p| needles(*p, window).len()).sum();
        assert!(runs == all || run.gpu.is_none());
        println!("G5 ATTEND A2 {kind}: {wrong} of {of} places are not the needle's value in {runs} runs");
        assert_eq!(wrong, 0);
    }
    // What gate A must see on the GPU as well: a page read in place of another one, four pages further.
    let mut c = case_a(&mut rng, 1, &single(16_383), false, &[0], 2);
    c.table[0] = c.table[4];
    let n = wrong_a(&c, &run.both(&c, Late::No).1, &[0], 2);
    println!("G5 ATTEND must differ: the page 4 further shows in {n} places");
    assert!(n > 0);

    // Gate B.
    let mut ask = Vec::new();
    for (name, source) in &sources(&recorded) {
        for (window, long) in [(true, false), (false, false), (false, true)] {
            if long && !["L31", "seed 1"].contains(&name.as_str()) {
                continue;
            }
            let c = case_b(&mut rng, source, window, long);
            let y = run.engine(&c, Late::No).0;
            // Without a GPU the kernel's values are the emulation's.
            let j = judge_all(&c, &y, &if run.gpu.is_some() { emulated_rows(&c) } else { y.clone() });
            let kind = if long { "global, position 65535" } else if window { "window" } else { "global" };
            let (k, e) = (j.kernel, j.emulated);
            println!(
                "G5 ATTEND B {name}, {kind}: {} of {} outside, largest {:.3} of the limit; emulation {} outside, largest {:.3}; largest difference between the two {:.3}, equal bits {:.4}; {} keys hold 90 % of the weight at the largest",
                k.outside, k.n, k.largest, e.outside, e.largest, j.apart, j.equal as f64 / k.n as f64, j.keys
            );
            assert!(k.outside == 0 && k.largest > 0.0 && k.n == c.rows * 32 * HD, "the kernel");
            assert!(e.outside == 0 && e.largest > 0.0, "the emulation");
            if j.asks() {
                ask.push(format!("{name}, {kind}: {:.3} beside {:.3}", k.largest, e.largest));
            }
        }
    }

    // Rule 3: a row's bits do not depend on the other rows, their number, their grouping or the launch before.
    for window in [true, false] {
        let mut base = case_b(&mut rng, &sources(&recorded)[2].1, window, false);
        // 64 rows of one session, across position 2,048.
        base.seqs = vec![Seq { row: 0, rows: 64, pos: 2010 }];
        let y = run.engine(&base, Late::No).1;
        let mut runs = 0;
        for rows in [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 33, 63, 64] {
            // One session from row 0; every row a session of its own, in the opposite order; one real row among rows full of NaN, in three places.
            let own: Vec<usize> = (0..rows).rev().collect();
            let mut sets: Vec<(Vec<usize>, Option<usize>)> = vec![((0..rows).collect(), None), ((0..rows).collect(), None), (own, None)];
            sets.extend([0, rows / 2, rows - 1].map(|p| ((0..rows).collect(), Some(p))));
            for (i, (from, only)) in sets.iter().enumerate() {
                let late = [Late::No, Late::Queries, Late::Gate][(i + rows) % 3];
                let mut c = base.clone();
                c.rows = rows;
                c.seqs = if i == 2 { from.iter().enumerate().map(|(row, r)| Seq { row, rows: 1, pos: 2010 + r }).collect() } else { vec![Seq { row: 0, rows, pos: 2010 }] };
                c.table = c.seqs.iter().flat_map(|_| base.table[..base.width].to_vec()).collect();
                c.q = from.iter().enumerate().flat_map(|(at, r)| if only.is_none_or(|o| o == at) { base.q[r * 32 * HD..][..32 * HD].to_vec() } else { vec![NAN16; 32 * HD] }).collect();
                c.gate = from.iter().enumerate().flat_map(|(at, r)| if only.is_none_or(|o| o == at) { base.gate[r * 32 * HD..][..32 * HD].to_vec() } else { vec![f32::NAN; 32 * HD] }).collect();
                let got = run.both(&c, late).1;
                for (at, r) in from.iter().enumerate().filter(|(at, _)| only.is_none_or(|o| o == *at)) {
                    let n = differ(&got[at * 32 * HD..][..32 * HD], &y[r * 32 * HD..][..32 * HD]);
                    assert_eq!(n, 0, "row {r} at place {at} of {rows}, set {i}, window {window}, {late:?}");
                }
                runs += 1;
            }
        }
        println!("G5 ATTEND {}: equal bits in {runs} runs at 13 counts, 2 of every 3 with a late input", if window { "window" } else { "global" });
    }
    if let Some((g, _)) = &run.gpu {
        g.late_report();
    }
    println!("G5 ATTEND RESULT: {}", if ask.is_empty() { "PASS".to_string() } else { format!("ASK: above {ASK} of the limit and {BESIDE} above the emulation: {}", ask.join("; ")) });
}

/// The judged run. The first failure ends it.
#[test]
#[ignore = "launches kernels: only inside a take. Needs MUSE_EXACT"]
fn the_kernels() {
    let gpu = Gpu::new();
    println!();
    gpu.late_control();
    let part = upload(&gpu.ctx, &vec![0f32; 64 * PART_ROW]);
    judge(&Run { gpu: Some((gpu, part.into())) });
}

/// Why a correct row comes near the limit on the recorded numbers: the 64 rows repeat as keys. Without rotary (global layers) the copies are equal bit
/// for bit, so all copies of a key round their weight the same way. The same rows with 2 % noise on each key of its own, for comparison.
#[test]
#[ignore = "needs MUSE_EXACT; no GPU"]
fn repeated_keys_round_alike() {
    for (name, y) in recorded() {
        for window in [true, false] {
            let c = case_b(&mut Rng(SEED + 100), &Source::Recorded(&y), window, false);
            let mut varied = c.clone();
            let mut rng = Rng(SEED + 200);
            varied.kv.iter_mut().filter(|x| **x != NAN16).for_each(|x| *x = f32_to_bf16(bf16_to_f32(*x) * (1.0 + 0.02 * rng.bell())));
            let of = |c: &Case| {
                let mut j = Within::default();
                spread(16, |i| judge_b(c, 4 * i + 1, i % 2, &emulated(c, 4 * i + 1, i % 2, Fault::None))).into_iter().for_each(|x| j.join(x));
                j
            };
            let (a, b) = (of(&c), of(&varied));
            println!("{name}, {}: {:.3} of the limit as recorded, {:.3} with keys that differ; outside {} and {} of {}", if window { "window" } else { "global" }, a.largest, b.largest, a.outside, b.outside, a.n);
        }
    }
}

#[test]
#[ignore = "needs MUSE_EXACT; no GPU"]
fn the_judgement_without_a_gpu() {
    let t = std::time::Instant::now();
    println!("\nREHEARSAL: the CPU stands in for the kernels");
    judge(&Run { gpu: None });
    for window in [true, false] {
        println!("REHEARSAL: on the GPU A has {} runs of single rows, A2 {}", 3 * POSITIONS.len(), NEEDLE_POSITIONS.iter().map(|p| needles(*p, window).len()).sum::<usize>());
    }
    println!("REHEARSAL: {:.0} s", t.elapsed().as_secs_f32());
}

// ------------------------------------------------------------------------------------------ the attention of long prompts: equal bits with decode

const LONG_ROWS: usize = 4096;
const LONG_COUNTS: [usize; 13] = [1, 2, 7, 8, 9, 63, 64, 65, 127, 128, 129, 1000, 4095];

/// A case for any number of rows. Every slot that no row sees holds NaN or infinity, and page 0 stands in every table entry that no row may read.
/// `recorded`: the 64 rows of attn.in's exact sums, repeated; without it, random numbers.
fn long_case(rng: &mut Rng, recorded: Option<&[f32]>, window: bool, rows: usize, seqs: &[Seq]) -> Case {
    let mut c = Case { window, rows, seqs: seqs.to_vec(), width: 0, table: vec![], kv: vec![], q: vec![NAN16; rows * 32 * HD], gate: vec![f32::NAN; rows * 32 * HD] };
    c.width = seqs.iter().map(|s| (s.pos + s.rows - 1) / PAGE + 1).max().unwrap();
    let need: Vec<(usize, usize)> =
        seqs.iter().enumerate().flat_map(|(i, s)| (first_of(s.pos, window) / PAGE..=(s.pos + s.rows - 1) / PAGE).map(move |p| (i, p))).collect();
    let order = shuffled(rng, need.len() + 3);
    c.table = vec![0; seqs.len() * c.width];
    for ((i, p), page) in need.iter().zip(&order) {
        c.table[i * c.width + p] = *page;
    }
    c.kv = vec![NAN16; (need.len() + 4) * PAGE * TOKEN_VALUES];
    c.kv.iter_mut().step_by(3).for_each(|x| *x = 0x7f80);
    // Random numbers come from a pool, each token from a place of its own: 262,144 tokens drawn one by one would take long.
    let pool: Vec<f32> = (0..1 << 20).map(|_| rng.bell()).collect();
    let turn = |pos: usize| window.then_some(pos);
    for (i, s) in seqs.iter().enumerate() {
        for row in s.row..s.row + s.rows {
            let pos = s.pos + row - s.row;
            let at = row * 32 * HD;
            let from = rng.below(pool.len() - 64 * HD);
            match recorded {
                Some(y) => {
                    let y = &y[pos % 64 * ROW..][..ROW];
                    (0..32).for_each(|h| c.q[at + h * HD..][..HD].copy_from_slice(&prepared(y, h, turn(pos))));
                    c.gate[at..][..32 * HD].copy_from_slice(&y[36 * HD..]);
                }
                None => {
                    c.q[at..][..32 * HD].iter_mut().zip(&pool[from..]).for_each(|(q, x)| *q = f32_to_bf16(3.87 * x));
                    c.gate[at..][..32 * HD].iter_mut().zip(&pool[from + 32 * HD..]).for_each(|(g, x)| *g = 2.0 * x);
                }
            }
        }
        for t in first_of(s.pos, window)..s.pos + s.rows {
            for kvh in 0..2 {
                let at = c.slot(i, t, kvh);
                match recorded {
                    Some(y) => {
                        let y = &y[t % 64 * ROW..][..ROW];
                        c.kv[at..][..HD].copy_from_slice(&prepared(y, 32 + kvh, turn(t)));
                        c.kv[at + HD..][..HD].copy_from_slice(&prepared(y, 34 + kvh, None));
                    }
                    None => {
                        let from = rng.below(pool.len() - 2 * HD);
                        c.kv[at..][..2 * HD].iter_mut().zip(&pool[from..]).enumerate().for_each(|(n, (to, x))| *to = f32_to_bf16(if n < HD { *x } else { 1.7 * x }));
                    }
                }
            }
        }
    }
    c
}

/// Rows `off..off + n` of sequence `i` as a launch of their own. The keys stay with the caller.
fn piece(c: &Case, i: usize, off: usize, n: usize) -> Case {
    let (s, w) = (c.seqs[i], 32 * HD);
    Case {
        window: c.window,
        rows: n,
        seqs: vec![Seq { row: 0, rows: n, pos: s.pos + off }],
        width: c.width,
        table: c.table[i * c.width..][..c.width].to_vec(),
        kv: vec![],
        q: c.q[(s.row + off) * w..][..n * w].to_vec(),
        gate: c.gate[(s.row + off) * w..][..n * w].to_vec(),
    }
}

/// The kernels of long prompts and of decode on the same keys.
struct Long {
    g: Gpu,
    part: DeviceBuffer<f32>,
    /// For 48 blocks, and a guard behind.
    scratch: DeviceBuffer<u32>,
}

type Both = (Vec<f32>, Vec<u16>);

const SCRATCH_GUARD: usize = 256;

impl Long {
    fn new() -> Self {
        let g = Gpu::new();
        let part = upload(&g.ctx, &vec![0f32; 64 * PART_ROW]);
        let scratch = upload(&g.ctx, &vec![0u32; attend_pf_scratch(48) + SCRATCH_GUARD]);
        Long { g, part, scratch }
    }

    fn seqs(&self, c: &Case) -> DeviceBuffer<i32> {
        upload(&self.g.ctx, &c.seqs.iter().flat_map(|s| [s.row as i32, s.rows as i32, s.pos as i32, -1]).collect::<Vec<i32>>())
    }

    /// The expected values: muse_attend and muse_attend_merge, at most 64 rows of one sequence in a launch.
    fn decode(&mut self, c: &Case, kv: &DeviceBuffer<u16>) -> Both {
        let (mut y, mut b) = (vec![EMPTY32; c.rows * 32 * HD], vec![EMPTY16; c.rows * 32 * HD]);
        for (i, s) in c.seqs.iter().enumerate() {
            for off in (0..s.rows).step_by(64) {
                let p = piece(c, i, off, 64.min(s.rows - off));
                self.part.memset_u8(0xff).unwrap();
                let g = &self.g;
                let (seqs, table, q, gate) = (self.seqs(&p), upload(&g.ctx, &p.table), upload(&g.ctx, &p.q), upload(&g.ctx, &p.gate));
                let (exit, engine) = (Out::new(g, p.rows * 32 * HD, EMPTY32), Out::new(g, p.rows * 32 * HD, EMPTY16));
                let (qp, sp, tp, kp, pp, gp, ep, yp) =
                    (q.device_ptr(), seqs.device_ptr(), table.device_ptr(), kv.device_ptr(), self.part.device_ptr(), gate.device_ptr(), exit.ptr(), engine.ptr());
                let (n, width, window, ld) = (1i32, p.width as i32, p.window as i32, (32 * HD) as i32);
                check_decode(&p, sp, tp, qp, kp, pp, gp, ld as usize, yp, ep);
                g.done();
                g.launch(ATTEND, (48, 1), ATTEND_THREADS, ATTEND_SMEM_BYTES, true, &mut args![qp, sp, n, tp, width, kp, window, pp]);
                g.launch(ATTEND_MERGE, (p.rows as u32, 2), MERGE_THREADS, 0, true, &mut args![pp, gp, ld, sp, n, window, yp, ld]);
                g.launch(ATTEND_MERGE_EXIT, (p.rows as u32, 2), MERGE_THREADS, 0, true, &mut args![pp, gp, ld, sp, n, window, ep, ld]);
                g.done();
                let at = (s.row + off) * 32 * HD;
                y[at..][..p.rows * 32 * HD].copy_from_slice(&exit.read());
                b[at..][..p.rows * 32 * HD].copy_from_slice(&engine.read());
            }
        }
        (y, b)
    }

    /// The guard behind the scratch area of `grid` blocks still has every bit set.
    fn guard(&self, grid: u32) {
        let out = upload(&self.g.ctx, &vec![0u32; SCRATCH_GUARD]);
        let (from, to, n) = (self.scratch.device_ptr() + 4 * attend_pf_scratch(grid) as u64, out.device_ptr(), SCRATCH_GUARD as u32);
        self.g.launch(dgx_kernels::names::EARLY_COPY_U32, (48, 1), 256, 0, false, &mut args![from, to, n]);
        self.g.done();
        assert!(out.to_vec().unwrap().iter().all(|x| *x == u32::MAX), "wrote behind the scratch area of {grid} blocks");
    }

    /// One launch of muse_attend_pf and one of its exit. The engine's form gets the late input.
    fn long(&mut self, c: &Case, kv: &DeviceBuffer<u16>, grid: u32, late: Late) -> Both {
        // Every byte 0xff, the guard too: a partial result that nobody wrote is NaN.
        self.scratch.memset_u8(0xff).unwrap();
        let g = &self.g;
        let (seqs, table) = (self.seqs(c), upload(&g.ctx, &c.table));
        let ld = 32 * HD + GAP;
        let (qw, gw) = (words16(&c.q), words32(&wide(&c.gate, 32 * HD, ld, f32::NAN)));
        let old = |w: &[u32], late: bool, v: u32| if late { upload(&g.ctx, &vec![v; w.len()]) } else { upload(&g.ctx, w) };
        let (q, gate) = (old(&qw, late == Late::Queries, 0x3f80_3f00), old(&gw, late == Late::Gate, 1.5f32.to_bits()));
        let (exit, engine) = (Out::new(g, c.rows * ld, EMPTY32), Out::new(g, c.rows * ld, EMPTY16));
        // Alive until the last launch has ended.
        let right = upload(&g.ctx, if late == Late::Gate { &gw } else { &qw });
        let (qp, gp, sp, tp, kp, pp, ep, yp) =
            (q.device_ptr(), gate.device_ptr(), seqs.device_ptr(), table.device_ptr(), kv.device_ptr(), self.scratch.device_ptr(), exit.ptr(), engine.ptr());
        check_seqs(sp, tp, &list(c), c.width, c.rows);
        check_attend_pf(c.rows, qp, gp, ld, kp, pp, yp, ld);
        check_attend_pf(c.rows, qp, gp, ld, kp, pp, ep, ld);
        let (n, width, window, ldi) = (c.seqs.len() as i32, c.width as i32, c.window as i32, ld as i32);
        g.done();
        match late {
            Late::No => {}
            Late::Queries => g.arrives_late(&q, &right),
            Late::Gate => g.arrives_late(&gate, &right),
        }
        g.launch(ATTEND_PF, (grid, 1), ATTEND_THREADS, ATTEND_SMEM_BYTES, true, &mut args![qp, gp, ldi, sp, n, tp, width, kp, window, pp, yp, ldi]);
        g.done();
        self.guard(grid);
        g.launch(ATTEND_PF_EXIT, (grid, 1), ATTEND_THREADS, ATTEND_SMEM_BYTES, true, &mut args![qp, gp, ldi, sp, n, tp, width, kp, window, pp, ep, ldi]);
        g.done();
        self.guard(grid);
        (narrow(&exit.read(), 32 * HD, ld, EMPTY32), narrow(&engine.read(), 32 * HD, ld, EMPTY16))
    }

    /// Milliseconds of `n` launches in a row, each waited for.
    fn times(&mut self, c: &Case, kv: &DeviceBuffer<u16>, n: usize) -> Vec<f64> {
        let g = &self.g;
        let (seqs, table, q, gate) = (self.seqs(c), upload(&g.ctx, &c.table), upload(&g.ctx, &c.q), upload(&g.ctx, &c.gate));
        let y = Out::new(g, c.rows * 32 * HD, EMPTY16);
        let (qp, gp, sp, tp, kp, pp, yp) =
            (q.device_ptr(), gate.device_ptr(), seqs.device_ptr(), table.device_ptr(), kv.device_ptr(), self.scratch.device_ptr(), y.ptr());
        let (ns, width, window, ld) = (c.seqs.len() as i32, c.width as i32, c.window as i32, (32 * HD) as i32);
        (0..n).map(|_| {
            g.done();
            let t = std::time::Instant::now();
            g.launch(ATTEND_PF, (48, 1), ATTEND_THREADS, ATTEND_SMEM_BYTES, true, &mut args![qp, gp, ld, sp, ns, tp, width, kp, window, pp, yp, ld]);
            g.done();
            t.elapsed().as_secs_f64() * 1e3
        }).collect()
    }
}

/// Outputs with other bits, in FP32 and in BF16.
fn apart(a: &Both, b: &Both) -> usize {
    differ(&a.0, &b.0) + differ(&a.1, &b.1)
}

/// The first `n` rows of a result.
fn head_of(y: &Both, n: usize) -> Both {
    (y.0[..n * 32 * HD].to_vec(), y.1[..n * 32 * HD].to_vec())
}

/// Expected values that are no finite numbers, in FP32 and in BF16, in the rows of a sequence. Two kernels that both give NaN there would count as equal.
fn no_numbers(c: &Case, want: &Both) -> usize {
    let of = |r: usize| r * 32 * HD..(r + 1) * 32 * HD;
    (0..c.rows).filter(|r| c.position(*r).is_some()).map(|r| {
        want.0[of(r)].iter().filter(|x| !x.is_finite()).count() + want.1[of(r)].iter().filter(|x| !bf16_to_f32(**x).is_finite()).count()
    }).sum()
}

#[test]
fn an_expected_nan_shows_in_a_row_of_a_sequence() {
    let c = long_case(&mut Rng(SEED + 902), None, true, 3, &[Seq { row: 1, rows: 1, pos: 5 }]);
    let good: Both = (vec![0.5; 3 * 32 * HD], vec![f32_to_bf16(0.5); 3 * 32 * HD]);
    assert_eq!(no_numbers(&c, &good), 0);
    for (row, places) in [(0, 0), (1, 1), (2, 0)] {
        let at = row * 32 * HD + 77;
        let (mut a, mut b) = (good.clone(), good.clone());
        a.0[at] = f32::from_bits(0x7fff_ffff);
        b.1[at] = 0x7fff;
        assert_eq!((no_numbers(&c, &a), no_numbers(&c, &b)), (places, places), "row {row}");
    }
}

fn kind(window: bool) -> &'static str {
    if window { "window" } else { "global" }
}

/// Gate J: the judgement with the emulation of decode in both roles. The second one computes the rows in pieces of five. The rows cross position 8,192:
/// there the segments of a global layer change their length, and a window layer no longer sees the first keys.
#[test]
fn long_judgement_sees_each_fault() {
    for window in [true, false] {
        let c = long_case(&mut Rng(SEED + 900), None, window, 12, &[Seq { row: 0, rows: 12, pos: 8187 }]);
        let y: Vec<Vec<f32>> = (0..24).map(|i| emulated(&c, i / 2, i % 2, Fault::None)).collect();
        for off in [0, 5, 10] {
            let mut p = piece(&c, 0, off, 5.min(12 - off));
            p.kv = c.kv.clone();
            for i in 0..2 * p.rows {
                assert_eq!(differ(&emulated(&p, i / 2, i % 2, Fault::None), &y[2 * off + i]), 0, "row {}", off + i / 2);
            }
        }
        for fault in [Fault::KvHeads, Fault::GateOfTheNextRow, Fault::SegmentLost, Fault::SegmentsFalling] {
            // One row on each side of the edge.
            for row in [1, 10] {
                let n: usize = (0..2).map(|k| differ(&emulated(&c, row, k, fault), &y[2 * row + k])).sum();
                println!("{}, {fault:?}: {n} of {} places differ in row {row}", kind(window), 2 * 16 * HD);
                assert!(n > 0, "{fault:?}");
            }
        }
        // It can show only in a row where some head has its largest score in the last segment. Rows without a visible difference are allowed, but not all.
        let shown = (0..12).filter(|row| (0..2).any(|k| differ(&emulated(&c, *row, k, Fault::LargestWithoutLast), &y[2 * row + k]) > 0)).count();
        println!("{}, LargestWithoutLast: shows in {shown} of 12 rows", kind(window));
        assert!(shown > 0);
        let shown = (0..12).filter(|row| (0..2).any(|k| differ(&emulated(&c, *row, k, Fault::LargestOfTheLast), &y[2 * row + k]) > 0)).count();
        println!("{}, LargestOfTheLast: shows in {shown} of 12 rows", kind(window));
        assert!(shown > 0);
        let n = differ(&y[2], &y[0]);
        println!("{}, a row of the group exchanged: {n} of {} places differ", kind(window), 16 * HD);
        assert!(n > 0);
    }
}

/// The judged run of part 2. The first failure ends it.
#[test]
#[ignore = "launches kernels: only inside a take. Needs MUSE_EXACT"]
fn the_long_kernel() {
    let mut l = Long::new();
    println!();
    l.g.late_control();
    let mut rng = Rng(SEED + 901);
    let l31 = exact_y(&var("MUSE_EXACT"), "L31.attn.in");
    let one = |rows: usize, pos: usize| [Seq { row: 0, rows, pos }];

    // T1, and what T2 and T5 compare with.
    let mut kept = Vec::new();
    for window in [true, false] {
        for pos in [0, 2010, 6150, 14_336, 30_720, 258_048] {
            for (name, from) in [("L31", Some(&l31[..])), ("random", None)] {
                let c = long_case(&mut rng, from, window, LONG_ROWS, &one(LONG_ROWS, pos));
                let kv = upload(&l.g.ctx, &c.kv);
                let want = l.decode(&c, &kv);
                let got = l.long(&c, &kv, 48, Late::No);
                let n = apart(&got, &want);
                assert!(want.0.iter().all(|x| x.is_finite()), "the expected values hold NaN or infinity");
                println!("G5 LONG T1 {}, {name}, {LONG_ROWS} rows from {pos}: {n} of {} places differ", kind(window), 2 * want.0.len());
                assert_eq!(n, 0);
                if pos == 6150 && from.is_none() {
                    kept.push((c, kv, want));
                }
            }
        }
    }

    // T2.
    for (c, kv, want) in &kept {
        let mut runs = 0;
        for grid in [48, 7] {
            for rows in LONG_COUNTS {
                let mut p = piece(c, 0, 0, rows);
                p.seqs[0].rows = rows;
                let late = [Late::No, Late::Queries, Late::No, Late::Gate][runs % 4];
                let n = apart(&l.long(&p, kv, grid, late), &head_of(want, rows));
                assert_eq!(n, 0, "{}, {rows} rows on {grid} blocks, {late:?}", kind(c.window));
                runs += 1;
            }
        }
        println!("G5 LONG T2 {}: equal bits in {runs} runs at {} counts on 48 and 7 blocks, every second one with a late input", kind(c.window), LONG_COUNTS.len());
    }

    // T3: rows 0 to 2, 103 to 109, 310 to 320 and 411 to 413 belong to nobody. The last session crosses 32,768, where the kernel's way changes.
    let four = [Seq { row: 3, rows: 100, pos: 1990 }, Seq { row: 110, rows: 200, pos: 8100 }, Seq { row: 321, rows: 90, pos: 16_340 }, Seq { row: 414, rows: 90, pos: 32_700 }];
    for window in [true, false] {
        let c = long_case(&mut rng, None, window, 504, &four);
        let kv = upload(&l.g.ctx, &c.kv);
        let want = l.decode(&c, &kv);
        assert_eq!(no_numbers(&c, &want), 0, "the expected values hold NaN or infinity");
        for grid in [48, 7] {
            // Rows of nobody: decode never wrote them, so the comparison demands the untouched marker.
            let n = apart(&l.long(&c, &kv, grid, Late::No), &want);
            println!("G5 LONG T3 {}, four sessions on {grid} blocks: {n} of {} places differ", kind(window), 2 * want.0.len());
            assert_eq!(n, 0);
        }
    }
    println!("G5 LONG T4: in every run above, unseen keys, values and pages were NaN or infinity, the scratch area began as NaN, and gaps and guards stayed untouched");

    // T5: each must show.
    for (c, kv, want) in &kept {
        let mut page = piece(c, 0, 0, 64);
        page.table[6150 / PAGE - 1] = page.table[6150 / PAGE - 5];
        let mut gate = piece(c, 0, 0, 64);
        gate.gate.rotate_left(32 * HD);
        for (name, p) in [("a page of the table replaced", page), ("the gate of the next row", gate)] {
            let n = apart(&l.long(&p, kv, 48, Late::No), &head_of(want, 64));
            println!("G5 LONG T5 {}, must differ: {name} shows in {n} places", kind(c.window));
            assert!(n > 0, "{name}");
        }
    }
    l.g.late_report();

    long_times(&mut l, &mut rng);
    println!("G5 LONG RESULT: PASS");
}

/// T6: no gate.
fn long_times(l: &mut Long, rng: &mut Rng) {
    for (window, pos) in [(true, 4096), (false, 0), (false, 32_768)] {
        let c = long_case(rng, None, window, LONG_ROWS, &[Seq { row: 0, rows: LONG_ROWS, pos }]);
        let kv = upload(&l.g.ctx, &c.kv);
        for rows in [128, 512, 1024, 2048, 4096] {
            let p = piece(&c, 0, 0, rows);
            l.times(&p, &kv, 1);
            let mut t = l.times(&p, &kv, 7);
            t.sort_by(f64::total_cmp);
            println!("G5 LONG T6 {}, {rows} rows from {pos}: median {:.3} ms, {:.3} to {:.3} in 7 launches", kind(window), t[3], t[0], t[6]);
        }
    }
}

/// The times alone, for a comparison by turns with a program that holds another form of the kernel.
#[test]
#[ignore = "launches kernels: only inside a take"]
fn the_long_times() {
    println!();
    long_times(&mut Long::new(), &mut Rng(SEED + 903));
    println!("G5 LONG TIMES RESULT: OK");
}

/// Control C: the places with other bits, of 4,194,304, when only the last segment counts for the largest score. By the emulation, which
/// the_largest_scores_of_the_long_control repeats. In the order window L31, window random, global L31, global random.
const DUE_C: [usize; 4] = [536_938, 1_567_538, 149_871, 1_586_451];

/// The rows of control C, `recorded` or random.
fn control_case(recorded: Option<&[f32]>, window: bool) -> Case {
    long_case(&mut Rng(SEED + 904), recorded, window, 512, &[Seq { row: 0, rows: 512, pos: 2010 }])
}

/// Which segments hold the largest score in control C's rows, and what a wrong largest score does to them. The recorded numbers repeat 64 rows as keys,
/// and a global layer has no rotary step: there all full segments share the largest score, and leaving out one of them changes nothing.
#[test]
#[ignore = "needs MUSE_EXACT; no GPU"]
fn the_largest_scores_of_the_long_control() {
    let l31 = exact_y(&var("MUSE_EXACT"), "L31.attn.in");
    println!();
    let mut due = Vec::new();
    for window in [true, false] {
        for (name, from) in [("L31", Some(&l31[..])), ("random", None)] {
            let c = control_case(from, window);
            let name = format!("{}, {name}", kind(window));
            // For each row, both key-value heads and 16 heads: the largest score of each segment.
            let most: Vec<Vec<f32>> = spread(2 * c.rows, |i| segments(&c, i / 2, i % 2, Fault::None).into_iter().map(|p| p.iter().map(|x| x.1).collect::<Vec<_>>()).collect::<Vec<_>>()).into_iter().flatten().collect();
            let top = |m: &[f32]| m.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
            let holds = |m: &[f32], i: usize| m[i] == top(m);
            let count = |f: &dyn Fn(&[f32]) -> bool| most.iter().filter(|m| f(m)).count();
            let full = |m: &[f32]| (1..m.len() - 1).filter(|i| holds(m, *i)).count();
            println!("G5 LONG C {name}, {} heads of rows: the first segment holds the largest score in {}, the last one in {}; alone the first in {}, the last in {}; several segments share it in {}; of the segments between them {:.1} hold it on average", most.len(),
                count(&|m| holds(m, 0)), count(&|m| holds(m, m.len() - 1)), count(&|m| top(&m[1..]) < top(m)), count(&|m| top(&m[..m.len() - 1]) < top(m)), count(&|m| (0..m.len()).filter(|i| holds(m, *i)).count() > 1),
                most.iter().map(|m| full(m) as f64).sum::<f64>() / most.len() as f64);
            println!("G5 LONG C {name}: the last segment's own largest score is another one than the row's in {}", count(&|m| m[m.len() - 1] != top(m)));
            for fault in [Fault::LargestWithoutLast, Fault::LargestOfTheLast] {
                let n: usize = spread(2 * c.rows, |i| {
                    let (a, b) = (emulated(&c, i / 2, i % 2, Fault::None), emulated(&c, i / 2, i % 2, fault));
                    a.iter().zip(&b).map(|(a, b)| usize::from(a.to_bits() != b.to_bits()) + usize::from(to_bf(*a).to_bits() != to_bf(*b).to_bits())).sum::<usize>()
                })
                .into_iter()
                .sum();
                println!("G5 LONG C {name}, {fault:?}: {n} of {} places differ in the emulation", 2 * 2 * c.rows * 16 * HD);
                if fault == Fault::LargestOfTheLast {
                    due.push(n);
                }
            }
        }
    }
    assert_eq!(due, DUE_C);
}

/// Control C, only for a program whose kernel takes the largest score from the last segment alone: the comparison of T1 must see it, in as many
/// places as the emulation says, give or take a tenth.
#[test]
#[ignore = "launches kernels: only inside a take, and only the program with the planted fault. Needs MUSE_EXACT"]
fn the_long_control() {
    let mut l = Long::new();
    println!();
    let l31 = exact_y(&var("MUSE_EXACT"), "L31.attn.in");
    let mut off = 0;
    for window in [true, false] {
        for (name, from) in [("L31", Some(&l31[..])), ("random", None)] {
            let c = control_case(from, window);
            let kv = upload(&l.g.ctx, &c.kv);
            let want = l.decode(&c, &kv);
            let n = apart(&l.long(&c, &kv, 48, Late::No), &want);
            let due = DUE_C[2 * usize::from(!window) + usize::from(from.is_none())];
            println!("G5 LONG C {}, {name}, must differ: {n} of {} places, due {due}", kind(window), 2 * want.0.len());
            off += usize::from(n.abs_diff(due) > due / 10);
        }
    }
    println!("G5 LONG C RESULT: {}", if off == 0 { "SHOWS".to_string() } else { format!("NOT AS DUE in {off} of 4 cases") });
    assert_eq!(off, 0);
}
