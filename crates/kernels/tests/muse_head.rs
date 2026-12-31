//! `muse_head` (kernels/muse/head.cu): the cap in place of each sum, the top 64 and the log-sum-exp of a row. The gates and their
//! limits stand in this file.
//!
//! The logits and the log-sum-exp are judged against f64 within counted limits; the top 64 must equal a sort of the kernel's own capped logits.
//! `emulated` stands in for the kernel on the CPU; it passes, and with each planted fault it must not.
#![cfg(dgx_muse)]

mod common;
#[path = "common/muse_run.rs"]
mod muse_run;

use common::*;
use dgx_gpu::args;
use dgx_kernels::muse::*;
use muse_run::*;

const VOCAB: usize = 202_048;
const BLOCKS: usize = 48;
const MULTIPLIER: f64 = 0.19611613513818404;
const CAP: f64 = 20.0;
const FACTOR: f32 = (MULTIPLIER / CAP) as f32;
const SEED: u64 = 0x6d75_7365_3562_0004;
const EMPTY: f32 = 1.234e-20;
/// Values between two rows of sums.
const GAP: usize = 24;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    CapBeforeMultiplier,
    NoMultiplier,
    NoCap,
    NotTimes20,
    TiesByTheHigherId,
    TopOfTheRawSums,
    TopWithoutASlice,
    PaddingNotHidden,
    LseOfTheRawSums,
    LseWithoutASlice,
    LargestNotAddedBack,
    InfinityCapped,
}
use Fault::*;

/// What the kernel gives for one row.
#[derive(Clone, Debug, PartialEq)]
struct Row {
    logits: Vec<f32>,
    top: Vec<f32>,
    ids: Vec<u32>,
    lse: f32,
}

/// First column of a block's slice.
fn slice(b: usize) -> usize {
    VOCAB / 8 * b / BLOCKS * 8
}
fn slice_of(column: usize) -> std::ops::Range<usize> {
    let b = (0..BLOCKS).find(|b| column < slice(b + 1)).unwrap();
    slice(b)..slice(b + 1)
}

/// The key that the kernel sorts by: NaN of either sign above all, and -0 below +0.
fn key(v: f32) -> u32 {
    let u = v.to_bits();
    if v.is_nan() {
        u32::MAX
    } else if u >> 31 == 1 {
        !u
    } else {
        u | 1 << 31
    }
}

/// The 64 largest, equal values by the lower id.
fn largest(v: &[f32], higher_first: bool) -> (Vec<f32>, Vec<u32>) {
    let mut order: Vec<(u32, u32)> = v.iter().enumerate().map(|(i, x)| (!key(*x), if higher_first { !(i as u32) } else { i as u32 })).collect();
    order.select_nth_unstable(63);
    order.truncate(64);
    order.sort_unstable();
    let ids: Vec<u32> = order.iter().map(|x| if higher_first { !x.1 } else { x.1 }).collect();
    (ids.iter().map(|i| v[*i as usize]).collect(), ids)
}

/// A row in the kernel's own order: per slice 256 threads, then the lanes over the distances 16 to 1, then the warps; then the slices.
fn emulated(z: &[f32], real: usize, fault: Fault) -> Row {
    let cap = |z: f32| -> f32 {
        if !z.is_finite() && fault != InfinityCapped {
            return f32::NAN;
        }
        let th = |x: f32| (x as f64).tanh() as f32;
        match fault {
            CapBeforeMultiplier => 20.0 * th(z / 20.0) * MULTIPLIER as f32,
            NoMultiplier => 20.0 * th(z / 20.0),
            NoCap => z * MULTIPLIER as f32,
            NotTimes20 => th(z * FACTOR),
            _ => 20.0 * th(z * FACTOR),
        }
    };
    let hide = |v: f32, i: usize| if i >= real && fault != PaddingNotHidden { f32::NEG_INFINITY } else { v };
    let logits: Vec<f32> = z.iter().enumerate().map(|(i, z)| hide(cap(*z), i)).collect();
    let raw: Vec<f32> = z.iter().enumerate().map(|(i, z)| hide(*z, i)).collect();
    // The slice that holds the row's largest value.
    let lost = slice_of(largest(&logits, false).1[0] as usize);
    let without = |v: &[f32]| v.iter().enumerate().map(|(i, x)| if lost.contains(&i) { f32::NEG_INFINITY } else { *x }).collect::<Vec<_>>();
    let (top, ids) = match fault {
        TiesByTheHigherId => largest(&logits, true),
        TopOfTheRawSums => {
            let ids = largest(&raw, false).1;
            (ids.iter().map(|i| logits[*i as usize]).collect(), ids)
        }
        TopWithoutASlice => largest(&without(&logits), false),
        _ => largest(&logits, false),
    };
    let from = match fault {
        LseOfTheRawSums => raw.iter().map(|v| v * MULTIPLIER as f32).collect(),
        LseWithoutASlice => without(&logits),
        _ => logits.clone(),
    };
    let exp = |x: f32| (x as f64).exp() as f32;
    let stats: Vec<(f32, f32)> = (0..BLOCKS).map(|b| {
        let v = &from[slice(b)..slice(b + 1)];
        let mx = v.iter().fold(f32::NEG_INFINITY, |a, x| a.max(*x));
        let mut t = [0f32; 256];
        for (i, v) in v.iter().enumerate() {
            t[i % 256] += if *v == f32::NEG_INFINITY { 0.0 } else { exp(v - mx) };
        }
        let mut sum = 0f32;
        for (w, lanes) in t.chunks_exact_mut(32).enumerate() {
            for o in [16, 8, 4, 2, 1] {
                let old: Vec<f32> = lanes.to_vec();
                (0..32).for_each(|l| lanes[l] = old[l] + old[l ^ o]);
            }
            sum = if w == 0 { lanes[0] } else { sum + lanes[0] };
        }
        (mx, sum)
    }).collect();
    let most = stats.iter().fold(f32::NEG_INFINITY, |a, s| a.max(s.0));
    let sum = stats.iter().fold(0f32, |a, s| a + if s.0 > f32::NEG_INFINITY { s.1 * exp(s.0 - most) } else { s.1 });
    let log = (sum as f64).ln() as f32;
    Row { logits, top, ids, lse: if fault == LargestNotAddedBack { log } else { most + log } }
}

/// The verdict on one row.
#[derive(Clone, Copy, Debug, Default)]
struct Verdict {
    logits: Within,
    /// Places of the top 64, ids or bits, that a sort of the row's own logits does not have.
    top: usize,
    lse: Within,
    /// Places where NaN, infinity or minus infinity stand wrongly.
    special: usize,
}

impl Verdict {
    fn join(&mut self, o: Verdict) {
        self.logits.join(o.logits);
        self.lse.join(o.lse);
        (self.top, self.special) = (self.top + o.top, self.special + o.special);
    }
    fn good(&self) -> bool {
        self.logits.outside == 0 && self.lse.outside == 0 && self.top == 0 && self.special == 0
    }
}

fn judge_row(z: &[f32], real: usize, got: &Row) -> Verdict {
    let mut j = Verdict::default();
    for (i, (z, v)) in z.iter().zip(&got.logits).enumerate() {
        if i >= real {
            j.special += usize::from(*v != f32::NEG_INFINITY);
        } else if !z.is_finite() {
            j.special += usize::from(!v.is_nan());
        } else {
            let exact = CAP * (*z as f64 * MULTIPLIER / CAP).tanh();
            j.logits.add(*v as f64, exact, 8.01 * U * exact.abs());
        }
    }
    let (top, ids) = largest(&got.logits, false);
    j.top = differ(&got.top, &top) + differ(&got.ids, &ids);
    if got.logits.iter().any(|v| v.is_nan()) {
        j.special += usize::from(!got.lse.is_nan()) + usize::from(!got.top[0].is_nan());
    } else {
        let most = got.logits.iter().fold(f32::NEG_INFINITY, |a, v| a.max(*v)) as f64;
        let exact = most + got.logits.iter().map(|v| (*v as f64 - most).exp()).sum::<f64>().ln();
        j.lse.add(got.lse as f64, exact, U * (210.0 + 3.0 * exact.abs()));
    }
    j
}

fn judge_rows(z: &[f32], real: usize, got: &[Row]) -> Verdict {
    let mut all = Verdict::default();
    spread(got.len(), |i| judge_row(&z[i * VOCAB..][..VOCAB], real, &got[i])).into_iter().for_each(|j| all.join(j));
    all
}

/// Rows built so that each rule matters somewhere.
fn special_rows(rng: &mut Rng) -> Vec<(&'static str, Vec<f32>)> {
    let mut row = |f: &mut dyn FnMut(usize, &mut Rng) -> f32| (0..VOCAB).map(|i| f(i, rng)).collect::<Vec<f32>>();
    vec![
        ("near the cap", row(&mut |_, r| 100.0 * r.bell())),
        ("whole numbers, many equal", row(&mut |_, r| (12.0 * r.bell()).round())),
        // The cap makes 20 out of many different sums.
        ("at the cap", row(&mut |_, r| 1500.0 + 300.0 * r.bell())),
        ("all zero", vec![0.0; VOCAB]),
        // log(202048) = 12.216: the largest value and the logarithm cancel, and the result lies near 0.
        ("a result near 0", vec![((-12.216f64 / CAP).atanh() * CAP / MULTIPLIER) as f32; VOCAB]),
        ("one far above", row(&mut |i, r| if i == 123_457 { 900.0 } else { -300.0 + 9.0 * r.bell() })),
        ("largest finite sums", row(&mut |i, _| if i % 2 == 0 { f32::MAX } else { -f32::MAX })),
        ("tiny sums of both signs", row(&mut |_, r| 1e-30 * r.bell())),
    ]
}

/// The first `rows` rows of the head's recorded sums. Needs MUSE_EXACT.
fn recorded() -> Vec<f32> {
    let z = exact_y(&var("MUSE_EXACT"), "L51.head");
    assert_eq!(z.len(), 64 * VOCAB);
    z
}

const LOGIT_FAULTS: [Fault; 4] = [CapBeforeMultiplier, NoMultiplier, NoCap, NotTimes20];

#[test]
fn the_gates_see_each_fault() {
    let mut rng = Rng(SEED);
    let rows = special_rows(&mut rng);
    let mut shown: Vec<(Fault, Vec<&str>)> =
        LOGIT_FAULTS.into_iter().chain([TiesByTheHigherId, TopOfTheRawSums, TopWithoutASlice, PaddingNotHidden, LseOfTheRawSums, LseWithoutASlice, LargestNotAddedBack, InfinityCapped])
            .map(|f| (f, vec![])).collect();
    for (name, z) in &rows {
        for real in [VOCAB, 200_003, 50] {
            let j = judge_row(z, real, &emulated(z, real, None));
            println!("{name}, {real} columns: logits {:.3} of the limit, log-sum-exp {:.3}", j.logits.largest, j.lse.largest);
            assert!(j.good(), "{name}, {real}: {j:?}");
        }
        for (fault, at) in &mut shown {
            let mut z = z.clone();
            if *fault == InfinityCapped {
                z[77_777] = f32::INFINITY;
            }
            let j = judge_row(&z, 200_003, &emulated(&z, 200_003, *fault));
            let seen = match fault {
                TiesByTheHigherId | TopOfTheRawSums | TopWithoutASlice => j.top > 0,
                PaddingNotHidden | InfinityCapped => j.special > 0,
                LseOfTheRawSums | LseWithoutASlice | LargestNotAddedBack => j.lse.outside > 0,
                _ => j.logits.outside > 0,
            };
            if seen {
                at.push(name);
            }
        }
    }
    for (fault, at) in &shown {
        println!("{fault:?} shows in {} of {} rows: {}", at.len(), rows.len(), at.join("; "));
        assert!(!at.is_empty(), "{fault:?}");
    }
}

#[test]
fn a_bad_sum_leaves_its_mark() {
    let z: Vec<f32> = (0..VOCAB).map(|i| (i % 91) as f32).collect();
    for (at, bad) in [(5, f32::NAN), (VOCAB - 1, f32::INFINITY), (100_000, f32::NEG_INFINITY), (0, f32::from_bits(0xffc0_0001))] {
        let mut z = z.clone();
        z[at] = bad;
        let r = emulated(&z, VOCAB, None);
        assert!(judge_row(&z, VOCAB, &r).good() && r.top[0].is_nan() && r.ids[0] == at as u32 && r.lse.is_nan());
    }
}

/// The functions that head.cu takes over from gemv.cu are the same, but for the names of the constants and of the shared memory.
#[test]
fn the_copied_functions_are_the_same() {
    let kernels = concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels");
    let text = |f: &str| std::fs::read_to_string(format!("{kernels}/{f}")).unwrap();
    let (old, new) = (text("gemv.cu"), text("muse/head.cu"));
    let body = |t: &str, name: &str| -> String {
        let at = t.lines().scan(0, |n, l| { *n += l.len() + 1; Some((*n - l.len() - 1, l)) }).find(|(_, l)| l.starts_with("__device__") && l.contains(&format!(" {name}("))).unwrap_or_else(|| panic!("{name}")).0;
        let end = at + t[at..].find("\n}\n").unwrap();
        let code: Vec<&str> = t[at..end].lines().map(|l| l.split("//").next().unwrap()).collect();
        code.join(" ").split_whitespace().collect::<Vec<_>>().join(" ")
    };
    for name in ["fkey", "kfloat", "block_max", "block_sum", "block_scan2", "block_select_topk"] {
        let from = body(&old, name).replace("LmSmem", "Smem").replace("LM_THREADS", "THREADS").replace("LM_KS", "WARPS");
        assert!(from.len() > 60, "{name}: {from}");
        assert_eq!(from, body(&new, name), "{name}");
    }
}

/// The kernel on the GPU, or, without one, the emulation in its place: that rehearses the test, not the kernel.
struct Run {
    gpu: Option<Gpu>,
}

impl Run {
    fn rows(&self, z: &[f32], real: usize, late: bool) -> Vec<Row> {
        let rows = z.len() / VOCAB;
        let Some(g) = &self.gpu else {
            return spread(rows, |i| emulated(&z[i * VOCAB..][..VOCAB], real, None));
        };
        let ld = VOCAB + GAP;
        let words = words32(&wide(z, VOCAB, ld, EMPTY));
        let right = upload(&g.ctx, &words);
        // The late sums: until they come, 1.5 stands everywhere.
        let sums = if late { upload(&g.ctx, &vec![1.5f32.to_bits(); words.len()]) } else { upload(&g.ctx, &words) };
        let (keys, ids) = (upload(&g.ctx, &vec![u32::MAX; rows * BLOCKS * 64]), upload(&g.ctx, &vec![u32::MAX; rows * BLOCKS * 64]));
        let (stats, counter) = (upload(&g.ctx, &vec![f32::NAN; rows * BLOCKS * 2]), upload(&g.ctx, &[0u32]));
        let (top, top_id, lse) = (Out::new(g, rows * 64, EMPTY), Out::new(g, rows * 64, 0xdead_beefu32), Out::new(g, rows, EMPTY));
        g.done();
        if late {
            g.arrives_late(&sums, &right);
        }
        let (zp, kp, ip, sp, cp) = (sums.device_ptr(), keys.device_ptr(), ids.device_ptr(), stats.device_ptr(), counter.device_ptr());
        let (tp, dp, lp) = (top.ptr(), top_id.ptr(), lse.ptr());
        let (ld_, n, vocab, real) = (ld as i32, rows as i32, VOCAB as i32, real as i32);
        check_head(ld, VOCAB, real as usize, BLOCKS as u32);
        g.launch(HEAD, (BLOCKS as u32, 1), HEAD_THREADS, 0, true, &mut args![zp, ld_, n, vocab, real, kp, ip, sp, cp, tp, dp, lp]);
        g.done();
        assert_eq!(counter.to_vec().unwrap(), [0], "the counter is not back at zero");
        let logits: Vec<f32> = sums.to_vec().unwrap().into_iter().map(f32::from_bits).collect();
        let (logits, top, ids, lse) = (narrow(&logits, VOCAB, ld, EMPTY), top.read(), top_id.read(), lse.read());
        (0..rows).map(|i| Row { logits: logits[i * VOCAB..][..VOCAB].to_vec(), top: top[i * 64..][..64].to_vec(), ids: ids[i * 64..][..64].to_vec(), lse: lse[i] }).collect()
    }
}

fn same(a: &Row, b: &Row) -> usize {
    differ(&a.logits, &b.logits) + differ(&a.top, &b.top) + differ(&a.ids, &b.ids) + differ(&[a.lse], &[b.lse])
}

fn judge(run: &Run) {
    let mut rng = Rng(SEED + 1);
    let real_sums = recorded();
    let show = |what: &str, j: Verdict| {
        println!(
            "G5 HEAD {what}: logits {} of {} outside, largest {:.3} of the limit; top 64: {} places differ; log-sum-exp {} of {} outside, largest {:.3}; special values {} wrong",
            j.logits.outside, j.logits.n, j.logits.largest, j.top, j.lse.outside, j.lse.n, j.lse.largest, j.special
        );
        assert!(j.good(), "{what}");
    };
    let base = run.rows(&real_sums, VOCAB, false);
    show("recorded sums", judge_rows(&real_sums, VOCAB, &base));
    let built = special_rows(&mut rng);
    let z: Vec<f32> = built.iter().flat_map(|x| x.1.clone()).collect();
    // All columns, a border inside a slice, and fewer columns than the top 64 has places.
    for real in [VOCAB, 200_003, 50] {
        show(&format!("{} built rows, {real} columns", built.len()), judge_rows(&z, real, &run.rows(&z, real, false)));
    }
    // A bad sum marks its own row and no other.
    let mut bad = real_sums[..8 * VOCAB].to_vec();
    for (row, at, v) in [(1, 5, f32::NAN), (3, VOCAB - 1, f32::INFINITY), (4, 100_000, f32::NEG_INFINITY), (6, 0, f32::from_bits(0xffc0_0001))] {
        bad[row * VOCAB + at] = v;
    }
    let got = run.rows(&bad, VOCAB, false);
    show("NaN and infinity in rows 1, 3, 4 and 6", judge_rows(&bad, VOCAB, &got));
    assert!([1, 3, 4, 6].iter().all(|r| got[*r].top[0].is_nan() && got[*r].lse.is_nan()));
    assert_eq!([0, 2, 5, 7].iter().map(|r| same(&got[*r], &base[*r])).sum::<usize>(), 0, "a neighbour changed");

    // Rule 3: equal bits at all counts and places, beside rows full of NaN, twice, and with sums that arrive late.
    let mut runs = 0;
    for rows in COUNTS.into_iter().filter(|n| *n <= 64) {
        let mut sets: Vec<Vec<Option<usize>>> = vec![(0..rows).map(Some).collect(), (0..rows).rev().map(Some).collect()];
        sets.extend([0, rows / 2, rows - 1].map(|p| (0..rows).map(|i| (i == p).then_some(17)).collect()));
        for (i, from) in sets.iter().enumerate() {
            let late = (i + rows) % 2 == 0;
            let z: Vec<f32> = from.iter().flat_map(|r| r.map_or_else(|| vec![f32::NAN; VOCAB], |r| real_sums[r * VOCAB..][..VOCAB].to_vec())).collect();
            let got = run.rows(&z, VOCAB, late);
            for (at, r) in from.iter().enumerate().filter_map(|(at, r)| r.map(|r| (at, r))) {
                assert_eq!(same(&got[at], &base[r]), 0, "row {r} at place {at} of {rows}, set {i}, late {late}");
            }
            runs += 1;
        }
    }
    println!("G5 HEAD: equal bits in {runs} runs at 13 counts, every second one with late sums");
    // Two exchanged sums must show.
    let mut moved = real_sums[..VOCAB].to_vec();
    moved.swap(8, 9);
    let n = same(&run.rows(&moved, VOCAB, false)[0], &base[0]);
    println!("G5 HEAD must differ: two exchanged sums show in {n} places");
    assert!(n > 0);
    if let Some(g) = &run.gpu {
        g.late_report();
    }
    println!("G5 HEAD RESULT: PASS");
}

/// The judged run. The first failure ends it.
#[test]
#[ignore = "launches kernels: only inside a take. Needs MUSE_EXACT"]
fn the_kernel() {
    let gpu = Gpu::new();
    println!();
    gpu.late_control();
    judge(&Run { gpu: Some(gpu) });
}

#[test]
#[ignore = "needs MUSE_EXACT; no GPU"]
fn the_judgement_without_a_gpu() {
    let t = std::time::Instant::now();
    println!("\nREHEARSAL: the CPU stands in for the kernel");
    judge(&Run { gpu: Option::None });
    println!("REHEARSAL: {:.0} s", t.elapsed().as_secs_f32());
}
