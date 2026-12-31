//! The drafter's kernels that compute (kernels/muse/draft_math.cu). The gates and their limits stand in this file,
//! for the stages E, N, K, P, V, S, H and W.
//!
//! Gate 1: the GPU gives the bits of the CPU here (`the_kernels`); P's products come from the tensor cores and have the limit L instead, and S has the
//! rule of section 4. Gate 2: the CPU's values before a rounding lie within a counted limit of f64. The faults show that the comparison would see them.
//!
//! MUSE_DRAFT_PACK: the drafter's packed file; MUSE_PACK: the big model's, for the embedding.
#![cfg(dgx_muse)]

mod common;
#[path = "common/muse_pack.rs"]
mod muse_pack;
#[path = "common/muse_run.rs"]
mod muse_run;

use common::*;
use dgx_gpu::args;
use dgx_kernels::muse::draft as k;
use dgx_kernels::muse::turn_table;
use muse_pack::Pack;
use muse_run::*;

const H: usize = dgx_shapes::HIDDEN;
const HD: usize = 128;
const GROUP: usize = 16;
const GROUPS: usize = H / GROUP;
const INNER: usize = 19_968;
const EPS: f32 = 1e-5;
const SEED: u64 = 0x6d75_7365_3130_0001;
/// Values from one row to the next on the GPU: more than a row has, so that a write beside a row shows.
const LD: usize = H + 24;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    Sound,
    OneRounding,
    FromTheRounded,
    GainOfTheNext,
    GainsExchanged,
    KeyValueExchanged,
    PositionOff,
    TapsExchanged,
    SidesExchanged,
    PlaceBehind,
    BlockBefore,
    WideGroups,
    ResultNotRounded,
}
use Fault::*;

fn bits(v: &[f32]) -> Vec<u16> {
    v.iter().map(|x| f32_to_bf16(*x)).collect()
}

/// Rows of `n` random numbers with spreads from 0.01 to 40, one of them so small that the norm's constant shows.
fn random(rng: &mut Rng, rows: usize, n: usize) -> Vec<f32> {
    (0..rows).flat_map(|m| {
        let spread = if m % 16 == 5 { 0.003 } else { 0.01 * 1.14f32.powi(m as i32 % 64) };
        (0..n).map(|_| rng.bell() * spread).collect::<Vec<_>>()
    }).collect()
}

// ---- the kernels' steps on the CPU

/// (x, h) of one row in bits.
fn norm(v: &[f32], rounded: bool, w: &[u16], fault: Fault) -> (Vec<u16>, Vec<u16>) {
    let h = bits(v);
    let u = if rounded ^ (fault == FromTheRounded) { bf16s(&h) } else { v.to_vec() };
    let r = inverse(&u, 13, GROUP, EPS, |w, l, i| (w * 32 + l) * GROUP + i);
    let x = u.iter().zip(w).map(|(u, w)| f32_to_bf16(if fault == OneRounding { u * r } else { to_bf(u * r) } * bf16_to_f32(*w))).collect();
    (x, h)
}

/// Cosine and sine of the 64 pairs at a position, by the kernel's two tables.
fn turns(table: &[f32], pos: usize) -> Vec<(f32, f32)> {
    (0..64).map(|j| {
        let at = |half: usize, i: usize| (table[((half * 1024 + i) * 64 + j) * 2], table[((half * 1024 + i) * 64 + j) * 2 + 1]);
        let ((c1, s1), (c2, s2)) = (at(0, pos / 1024), at(1, pos % 1024));
        (c1.mul_add(c2, -(s1 * s2)), s1.mul_add(c2, c1 * s2))
    }).collect()
}

/// A head's value behind its norm, in BF16, before the turn.
fn head_norm(sums: &[f32], w: &[u16], fault: Fault) -> Vec<f32> {
    let v: Vec<f32> = sums.iter().map(|x| to_bf(*x)).collect();
    let r = inverse(&v, 1, 4, EPS, |_, l, i| 2 * l + (i & 1) + 64 * (i >> 1));
    v.iter().zip(w).map(|(v, w)| to_bf(if fault == OneRounding { v * r } else { to_bf(v * r) } * bf16_to_f32(*w))).collect()
}

/// (q [32][128], pieces [8][K 128 | V 128]) of one row of sums, k first, then v, then q.
fn heads(y: &[f32], pos: usize, table: &[f32], w: &[u16], fault: Fault) -> (Vec<u16>, Vec<u16>) {
    let turn = turns(table, if fault == PositionOff { pos + 1 } else { pos });
    let (mut q, mut kv) = (Vec::new(), vec![0; 8 * 2 * HD]);
    for head in 0..y.len().div_ceil(HD) - 8 {
        // Heads 0 to 7 are keys, the others queries, which stand behind the values.
        let key = head < 8;
        let from = if key { head } else { head + 8 };
        let n = head_norm(&y[from * HD..][..HD], &w[if key ^ (fault == GainsExchanged) { HD } else { 0 }..][..HD], fault);
        let mut out = vec![0; HD];
        for (j, (c, s)) in turn.iter().enumerate() {
            out[j] = f32_to_bf16(n[j].mul_add(*c, -(n[j + 64] * s)));
            out[j + 64] = f32_to_bf16(n[j + 64].mul_add(*c, n[j] * s));
        }
        if key {
            let (a, b) = if fault == KeyValueExchanged { (HD, 0) } else { (0, HD) };
            kv[head * 2 * HD + a..][..HD].copy_from_slice(&out);
            kv[head * 2 * HD + b..][..HD].copy_from_slice(&bits(&y[(8 + head) * HD..][..HD]));
        } else {
            q.extend(out);
        }
    }
    (q, kv)
}

/// The convolution of row m, rounded. x: all rows; base [2 sides][2 taps][H], d [rows][2 sides][2 taps][416].
fn conv(x: &[f32], m: usize, side: usize, base: &[u16], d: &[u16], fault: Fault) -> Vec<f32> {
    let side = if fault == SidesExchanged { 1 - side } else { side };
    let before = match fault {
        PlaceBehind => (m % k::BLOCK != k::BLOCK - 1).then_some(m + 1),
        BlockBefore => m.checked_sub(1),
        _ => (m % k::BLOCK != 0).then(|| m - 1),
    };
    let c = |tap: usize, i: usize| {
        let tap = if fault == TapsExchanged { 1 - tap } else { tap };
        let g = if fault == WideGroups { i / 32 } else { i / GROUP };
        bf16_to_f32(base[(side * 2 + tap) * H + i]) + bf16_to_f32(d[m * k::CONV + side * k::SIDE + tap * GROUPS + g])
    };
    (0..H).map(|i| {
        let y = c(0, i) * x[m * H + i];
        let y = before.map_or(y, |b| y + c(1, i) * x[b * H + i]);
        if fault == ResultNotRounded { y } else { to_bf(y) }
    }).collect()
}

fn convolved(x: &[u16], side: usize, base: &[u16], d: &[u16], fault: Fault) -> Vec<u16> {
    let x = bf16s(x);
    (0..x.len() / H).flat_map(|m| bits(&conv(&x, m, side, base, d, fault))).collect()
}

fn conv_added(x: &[f32], h: &[u16], base: &[u16], d: &[u16], fault: Fault) -> Vec<f32> {
    let v: Vec<f32> = if fault == FromTheRounded { x.to_vec() } else { x.iter().map(|x| to_bf(*x)).collect() };
    (0..x.len() / H).flat_map(|m| conv(&v, m, 1, base, d, fault).into_iter().zip(&h[m * H..][..H]).map(|(y, h)| bf16_to_f32(*h) + y).collect::<Vec<_>>()).collect()
}

/// A token's row of the embedding, rounded.
fn embedded(codes: &[u8], scales: &[u8], scale2: f32) -> Vec<u16> {
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    (0..H).map(|c| {
        let code = codes[c / 2] >> (4 * (c % 2)) & 15;
        let v = if code & 8 != 0 { -E2M1[(code & 7) as usize] } else { E2M1[code as usize] };
        f32_to_bf16(v * fp8_to_f32(scales[c / 16]) * scale2)
    }).collect()
}

/// The 16 largest of a row in BF16: NaN above all, equal values by the lower token.
fn sixteen(z: &[f32]) -> (Vec<i32>, Vec<u16>) {
    let v: Vec<f32> = z.iter().map(|x| to_bf(*x)).collect();
    let mut all: Vec<usize> = (0..z.len()).collect();
    let order = |a: &usize, b: &usize| (v[*b].is_nan().cmp(&v[*a].is_nan())).then(v[*b].partial_cmp(&v[*a]).unwrap_or(std::cmp::Ordering::Equal)).then(a.cmp(b));
    all.select_nth_unstable_by(k::TOP - 1, order);
    all.truncate(k::TOP);
    all.sort_by(order);
    // Minus zero counts as zero, and the kernel gives it back as zero.
    (all.iter().map(|t| *t as i32).collect(), all.iter().map(|t| f32_to_bf16(v[*t] + 0.0)).collect())
}

/// The walk of one block: the drafts and all scores. `pred` and `succ` give a token's row.
fn walk(top: &[i32], value: &[u16], s: &[u16], pred: &dyn Fn(usize) -> Vec<f32>, succ: &dyn Fn(usize) -> Vec<f32>, anchor: i32, keep_anchor: bool) -> (Vec<i32>, Vec<f32>) {
    let (mut out, mut scores, mut last) = (Vec::new(), Vec::new(), (anchor as u32).min(k::VOCAB as u32 - 1) as usize);
    for p in 0..top.len() / k::TOP {
        let mixed: Vec<f32> = pred(last).iter().zip(&s[p * k::RANK..]).map(|(a, s)| to_bf(a * bf16_to_f32(*s))).collect();
        let at = &top[p * k::TOP..][..k::TOP];
        let row: Vec<f32> = at.iter().enumerate().map(|(c, t)| {
            let e = succ(*t as usize);
            let mut lanes = [0f32; 32];
            for (l, sum) in lanes.iter_mut().enumerate() {
                for i in 8 * l..8 * l + 8 {
                    *sum = e[i].mul_add(mixed[i], *sum);
                }
            }
            for o in [16, 8, 4, 2, 1] {
                let old = lanes;
                for l in 0..32 {
                    lanes[l] = old[l] + old[l ^ o];
                }
            }
            bf16_to_f32(value[p * k::TOP + c]) + lanes[0]
        }).collect();
        let best = row.iter().position(|x| x.is_nan()).unwrap_or_else(|| (0..k::TOP).fold(0, |b, i| if row[i] > row[b] { i } else { b }));
        out.push(at[best]);
        scores.extend(row);
        if !keep_anchor {
            last = at[best] as usize;
        }
    }
    (out, scores)
}

// ---- gate 2 and the faults, without a GPU

#[test]
fn gate_2_the_equations() {
    let mut rng = Rng(SEED);
    let (rows, table) = (32, turn_table());
    let v = random(&mut rng, rows, H);
    let (mut n, mut turned, mut c) = (Within::default(), Within::default(), Within::default());
    for u in v.chunks_exact(H) {
        let r = inverse(u, 13, GROUP, EPS, |w, l, i| (w * 32 + l) * GROUP + i);
        let exact = 1.0 / (u.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / H as f64 + 1e-5).sqrt();
        for x in u {
            n.add((x * r) as f64, *x as f64 * exact, 22.0 * U * (*x as f64 * exact).abs());
        }
    }
    let (qw, y) = (bits(&(0..2 * HD).map(|_| 1.0 + 0.3 * rng.bell()).collect::<Vec<_>>()), random(&mut rng, 11, k::ATTN_IN));
    let mut small = Within::default();
    for (y, pos) in y.chunks_exact(k::ATTN_IN).zip([0, 1, 63, 64, 1023, 1024, 2047, 2048, 65_535, 262_143, 1_048_575]) {
        let turn = turns(&table, pos);
        for (i, y) in y.chunks_exact(HD).enumerate() {
            let v: Vec<f32> = y.iter().map(|x| to_bf(*x)).collect();
            let r = inverse(&v, 1, 4, EPS, |_, l, i| 2 * l + (i & 1) + 64 * (i >> 1));
            let exact = 1.0 / (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / HD as f64 + 1e-5).sqrt();
            v.iter().for_each(|x| small.add((x * r) as f64, *x as f64 * exact, 9.0 * U * (*x as f64 * exact).abs()));
            let v = head_norm(y, &qw[i % 2 * HD..][..HD], Sound);
            for (j, (cos, sin)) in turn.iter().enumerate() {
                let (a, b, (d, c)) = (v[j] as f64, v[j + 64] as f64, (pos as f64 * 500_000f64.powf(-(j as f64) / 64.0)).sin_cos());
                for (got, exact, second) in [(v[j].mul_add(*cos, -(v[j + 64] * sin)), a * c - b * d, b * d), (v[j + 64].mul_add(*cos, v[j] * sin), b * c + a * d, a * d)] {
                    turned.add(got as f64, exact, U * (2.5 * (a.abs() + b.abs()) + second.abs() + exact.abs()));
                }
            }
        }
    }
    let (x, base, d) = (bf16s(&bits(&v)), bits(&random(&mut rng, 4, H)), bits(&random(&mut rng, rows, k::CONV)));
    for m in 0..rows {
        for (side, got) in [0, 1].map(|s| (s, conv(&x, m, s, &base, &d, ResultNotRounded))) {
            for (i, got) in got.into_iter().enumerate() {
                let c_ = |tap: usize| bf16_to_f32(base[(side * 2 + tap) * H + i]) as f64 + bf16_to_f32(d[m * k::CONV + side * k::SIDE + tap * GROUPS + i / GROUP]) as f64;
                let (a, b) = (c_(0) * x[m * H + i] as f64, if m % 16 == 0 { 0.0 } else { c_(1) * x[(m - 1) * H + i] as f64 });
                c.add(got as f64, a + b, U * (2.0 * a.abs() + 2.0 * b.abs() + (a + b).abs()));
            }
        }
    }
    for (name, j) in [("N, before the first rounding", n), ("K, before the first rounding", small), ("K, the turn", turned), ("V", c)] {
        println!("G10a GATE 2 {name}: {} of {} outside, largest {:.3} of the limit", j.outside, j.n, j.largest);
        assert!(j.outside == 0 && j.largest > 0.05, "{name}: {j:?}");
    }
}

/// Each fault changes what gate 1 compares, wherever it can.
#[test]
fn gate_1_sees_each_fault() {
    let mut rng = Rng(SEED + 1);
    let (rows, table) = (32, turn_table());
    let v = random(&mut rng, rows, H);
    let gain = |rng: &mut Rng, n: usize| bits(&(0..n).map(|_| 1.0 + 0.3 * rng.bell()).collect::<Vec<_>>());
    let (w, next, hw) = (gain(&mut rng, H), gain(&mut rng, H), gain(&mut rng, 2 * HD));
    let shows = |what: &str, fault: Fault, n: usize| {
        println!("{what}, {fault:?}: {n} values differ");
        assert!(n > 0, "{what} does not show {fault:?}");
    };
    for rounded in [false, true] {
        let all = |w: &[u16], f: Fault| v.chunks_exact(H).flat_map(|v| norm(v, rounded, w, f).0).collect::<Vec<_>>();
        let good = all(&w, Sound);
        for f in [OneRounding, FromTheRounded] {
            shows("N", f, differ(&good, &all(&w, f)));
        }
        shows("N", GainOfTheNext, differ(&good, &all(&next, Sound)));
    }
    let y = random(&mut rng, 8, k::ATTN_IN);
    let all = |f: Fault| y.chunks_exact(k::ATTN_IN).enumerate().map(|(m, y)| heads(y, 2045 + m, &table, &hw, f)).fold((vec![], vec![]), |mut a: (Vec<u16>, Vec<u16>), (q, kv)| {
        a.0.extend(q);
        a.1.extend(kv);
        a
    });
    let good = all(Sound);
    for f in [OneRounding, GainsExchanged, KeyValueExchanged, PositionOff] {
        let bad = all(f);
        shows("K, keys", f, differ(&good.1, &bad.1));
        if f != KeyValueExchanged {
            shows("K, queries", f, differ(&good.0, &bad.0));
        }
    }
    let (x, base, d) = (bits(&v), bits(&random(&mut rng, 4, H)), bits(&random(&mut rng, rows, k::CONV)));
    let (h, sums) = (bits(&random(&mut rng, rows, H)), random(&mut rng, rows, H));
    let (good, added) = (convolved(&x, 0, &base, &d, Sound), conv_added(&sums, &h, &base, &d, Sound));
    for f in [TapsExchanged, SidesExchanged, PlaceBehind, BlockBefore, WideGroups] {
        shows("V", f, differ(&good, &convolved(&x, 0, &base, &d, f)));
        shows("V, added", f, differ(&added, &conv_added(&sums, &h, &base, &d, f)));
    }
    for f in [FromTheRounded, ResultNotRounded] {
        shows("V, added", f, differ(&added, &conv_added(&sums, &h, &base, &d, f)));
    }
}

/// The two sums of `rule_p`: the exact product of a row and an output, and the limit L of a chain of steps of 16 inputs.
fn exact_product(x: &[f32], w: &[f32]) -> (f64, f64) {
    let (mut sum, mut l) = (0f64, 0f64);
    for (x, w) in x.chunks_exact(16).zip(w.chunks_exact(16)) {
        let (mut s, mut a) = (0f64, 0f64);
        for (x, w) in x.iter().zip(w) {
            let p = *x as f64 * *w as f64;
            s += p;
            a += p.abs();
        }
        l += 36.0 * sum.abs() + 14.0 * a;
        sum += s;
    }
    (sum, 1.003 * U * l)
}

/// Rule P: the kernel's BF16 value is what some number within L of the exact sum rounds to. Gives how many are not, and how many are not the exact sum's own rounding.
fn rule_p(x: &[u16], w: &[f32], inputs: usize, got: &[u16]) -> (usize, usize) {
    let (x, outputs) = (bf16s(x), w.len() / inputs);
    let each = spread(got.len() / outputs, |m| {
        let (mut out, mut moved) = (0, 0);
        for n in 0..outputs {
            let (e, l) = exact_product(&x[m * inputs..][..inputs], &w[n * inputs..][..inputs]);
            let g = bf16_to_f32(got[m * outputs + n]);
            let (lo, hi) = (to_bf((e - l) as f32), to_bf((e + l) as f32));
            out += usize::from(!(lo <= g && g <= hi));
            moved += usize::from(g != to_bf(e as f32));
        }
        (out, moved)
    });
    each.into_iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}

/// The CPU's product in the kernel's order: 16 inputs at a time, exact, then FP32 sums.
fn product(x: &[u16], w: &[f32], inputs: usize) -> Vec<u16> {
    let (x, outputs) = (bf16s(x), w.len() / inputs);
    spread(x.len() / inputs, |m| (0..outputs).map(|n| {
        let mut s = 0f32;
        for (x, w) in x[m * inputs..][..inputs].chunks_exact(16).zip(w[n * inputs..][..inputs].chunks_exact(16)) {
            s += x.iter().zip(w).map(|(x, w)| *x as f64 * *w as f64).sum::<f64>() as f32;
        }
        f32_to_bf16(s)
    }).collect::<Vec<_>>()).concat()
}

/// What the kernel may give for a gate `g` with up = 1. (allowed, uses the one-step allowance)
fn silu_allowed(g: u16, got: u16) -> (bool, bool) {
    let (v, y) = (bf16_to_f32(g), bf16_to_f32(got));
    if v.is_nan() || v == f32::NEG_INFINITY {
        return (y.is_nan(), false);
    }
    if v == f32::INFINITY {
        return (y == f32::INFINITY, false);
    }
    if v == 0.0 || (v.is_normal() && v <= -89.0) {
        return (y == 0.0 && y.is_sign_negative() == v.is_sign_negative(), false);
    }
    if v.is_subnormal() {
        return (got == f32_to_bf16(v / 2.0), false);
    }
    let exact = v as f64 / (1.0 + (-(v as f64)).exp());
    let want = f32_to_bf16_from(exact);
    if got == want {
        return (true, false);
    }
    // One step, only beside the border between the two.
    let border = (bf16_to_f32(got) as f64 + bf16_to_f32(want) as f64) / 2.0;
    (got.abs_diff(want) == 1 && (exact - border).abs() <= 8.01 * U * exact.abs(), true)
}

/// f64 to BF16 with one rounding: FP32 between them could round twice, so the nearest is chosen by distance.
fn f32_to_bf16_from(v: f64) -> u16 {
    let near = f32_to_bf16(v as f32);
    let far = |b: u16| (bf16_to_f32(b) as f64 - v).abs();
    [near.wrapping_sub(1), near, near.wrapping_add(1)].into_iter().filter(|b| b & 0x8000 == near & 0x8000 && bf16_to_f32(*b).is_finite())
        .min_by(|a, b| far(*a).total_cmp(&far(*b)).then((a & 1).cmp(&(b & 1)))).unwrap()
}

/// The CPU's own silu, as R computes it, passes the rule; one that rounds the gate's exponential to BF16 does not, and neither does a gate of 0 for NaN.
#[test]
fn the_rule_of_silu() {
    let r = |g: u16| { let v = bf16_to_f32(g); f32_to_bf16(v / (1.0 + (-v).exp())) };
    let bad = |f: &dyn Fn(u16) -> u16| (0..=u16::MAX).filter(|g| !silu_allowed(*g, f(*g)).0).count();
    let coarse = |g: u16| { let v = bf16_to_f32(g); f32_to_bf16(v / (1.0 + to_bf((-v).exp()))) };
    let (own, rough, quiet) = (bad(&r), bad(&coarse), bad(&|g| if bf16_to_f32(g).is_nan() { 0 } else { r(g) }));
    println!("silu: outside the rule {own} of 65,536; with a rounded exponential {rough}; with 0 for NaN {quiet}");
    assert!(own == 0 && rough > 0 && quiet > 0);
}

#[test]
fn rule_p_sees_faults() {
    let mut rng = Rng(SEED + 2);
    let (x, w) = (bits(&random(&mut rng, 6, 1664)), bf16s(&bits(&random(&mut rng, 64, 1664))));
    let good = product(&x, &w, 1664);
    let (out, moved) = rule_p(&x, &w, 1664, &good);
    let mut shifted = w.clone();
    shifted.rotate_left(1664);
    let mut lost = w.clone();
    lost.chunks_exact_mut(1664).for_each(|r| r[1648..].fill(0.0));
    let (next, step) = (rule_p(&x, &w, 1664, &product(&x, &shifted, 1664)).0, rule_p(&x, &w, 1664, &product(&x, &lost, 1664)).0);
    println!("P: {out} outside, {moved} of {} not the exact sum's rounding; the next output's weights {next}, the last step lost {step}", good.len());
    assert!(out == 0 && next > good.len() / 2 && step > good.len() / 4);
}

/// The drafter's projections in BF16, by their names in the packed file.
fn projections() -> Vec<String> {
    (0..k::LAYERS).flat_map(|l| [format!("D{l}.attn.conv"), format!("D{l}.mlp.conv")]).chain(["D.select.hidden".to_string()]).collect()
}

/// Rule P on the real weights: the CPU's product passes, the next output's weights do not.
#[test]
#[ignore = "needs MUSE_DRAFT_PACK; no GPU"]
fn rule_p_on_the_real_weights() {
    let real = Real { pack: Pack::open(&var("MUSE_DRAFT_PACK")) };
    for name in projections() {
        let (w, x) = (bf16s(&real.u16s(&name)), bits(&random(&mut Rng(SEED + 9), 4, H)));
        let (out, moved) = rule_p(&x, &w, H, &product(&x, &w, H));
        let mut next = w.clone();
        next.rotate_left(H);
        let (n, shown) = (4 * w.len() / H, rule_p(&x, &w, H, &product(&x, &next, H)).0);
        println!("G10a P on the processor, {name}: {out} of {n} outside, {moved} not the exact sum's own rounding; the next output's weights {shown} outside");
        assert!(out == 0 && shown > n / 4, "{name}");
    }
    println!("G10a P REAL NUMBERS RESULT: OK");
}

/// Rows with values far apart, all equal, equal at the border, NaN, and falling, whose 16 largest stand side by side.
fn head_rows(rng: &mut Rng) -> Vec<Vec<f32>> {
    let n = k::VOCAB;
    let mut rows: Vec<Vec<f32>> = (0..4).map(|i| (0..n).map(|_| rng.bell() * [4.0, 0.01, 30.0, 1.0][i]).collect()).collect();
    rows.push(vec![1.5; n]);
    rows.push((0..n).map(|i| -(i as f32)).collect());
    rows.push((0..n).map(|i| i as f32).collect());
    rows.push((0..n).map(|i| if i % 1024 == 7 { 3.0 + (i / 1024) as f32 } else { -1.0 }).collect());      // all large ones in one thread's part
    rows.push((0..n).map(|i| if i % 3 == 0 { -0.0 } else { 0.0 }).collect());
    rows.push((0..n).map(|i| if i == 77 || i == n - 1 { f32::NAN } else if i == 5 { f32::INFINITY } else { -(i as f32) }).collect());
    rows
}

#[test]
fn a_sort_agrees_with_the_sixteen() {
    let mut rng = Rng(SEED + 3);
    for (i, z) in head_rows(&mut rng).iter().enumerate() {
        let (t, v) = sixteen(z);
        assert!((1..16).all(|c| bf16_to_f32(v[c - 1]).is_nan() || bf16_to_f32(v[c]) < bf16_to_f32(v[c - 1]) || (bf16_to_f32(v[c]) == bf16_to_f32(v[c - 1]) && t[c] > t[c - 1])), "row {i}: {t:?} {v:x?}");
    }
    let rows = head_rows(&mut rng);
    assert_eq!(sixteen(&rows[4]).0, (0..16).collect::<Vec<_>>());
    assert_eq!(sixteen(&rows[9]).0[..3], [77, k::VOCAB as i32 - 1, 5]);
}

// ---- the kernels

struct Real {
    pack: Pack,
}

impl Real {
    fn u16s(&self, name: &str) -> Vec<u16> {
        self.pack.bytes(name).chunks_exact(2).map(|b| u16::from_le_bytes(b.try_into().unwrap())).collect()
    }
}

fn zero(what: &str, n: usize, of: usize) {
    println!("G10a {what}: {n} of {of} differ");
    assert_eq!(n, 0, "{what}");
}

const UNTOUCHED: u16 = 0x7fc1;

/// The places where a kernel wrote NaN, whatever its bits, and the patterns it wrote. [`UNTOUCHED`] is a NaN too, but no kernel's.
fn written_nan(v: &[u16]) -> (usize, std::collections::BTreeSet<u16>) {
    let nan = || v.iter().copied().filter(|b| *b != UNTOUCHED && bf16_to_f32(*b).is_nan());
    (nan().count(), nan().collect())
}

/// The CPU's values with NaN in other bits than [`NAN16`], as the GPU's own conversion may write it: a stand-in that gave NAN16 hid a check for these
/// very bits until take 10K.
fn other_nan(mut v: Vec<u16>) -> Vec<u16> {
    v.iter_mut().filter(|b| **b != UNTOUCHED && bf16_to_f32(**b).is_nan()).for_each(|b| *b = 0x7fff);
    v
}

#[test]
fn a_nan_counts_whatever_its_bits() {
    let (n, seen) = written_nan(&[NAN16, 0x7fff, 0xffff, 0x7f81, UNTOUCHED, 0x7f80, 0xff80, 0, 0x3f80]);
    assert_eq!((n, seen.into_iter().collect::<Vec<_>>()), (4, vec![0x7f81, NAN16, 0x7fff, 0xffff]));
    let other = other_nan(vec![NAN16, UNTOUCHED, 0x3f80, 0x7f80]);
    assert_eq!(other, [0x7fff, UNTOUCHED, 0x3f80, 0x7f80]);
    // What take 10K's test counted in such a row.
    assert_eq!(other.iter().filter(|b| **b == NAN16).count(), 0);
}

/// The kernels on the GPU, or, without one, the CPU's own values in their place: that rehearses the test, not the kernels. Every buffer on the GPU
/// has rows with NaN between them, and what a kernel leaves out stays visible.
struct Runs {
    gpu: Option<Gpu>,
    table: Vec<f32>,
}

fn up16(g: &Gpu, v: &[u16], n: usize, ld: usize) -> dgx_gpu::DeviceBuffer<u16> {
    upload(&g.ctx, &wide(v, n, ld, NAN16))
}
fn up32(g: &Gpu, v: &[f32], n: usize, ld: usize) -> dgx_gpu::DeviceBuffer<f32> {
    upload(&g.ctx, &wide(v, n, ld, f32::NAN))
}

impl Runs {
    fn norm(&self, v: &[f32], rounded: bool, w: &[u16]) -> (Vec<u16>, Vec<u16>) {
        let Some(g) = &self.gpu else { let (x, h) = norms(v, rounded, w); return (other_nan(x), other_nan(h)) };
        let rows = v.len() / H;
        let (dv, dw, x, h) = (up32(g, v, H, LD), upload(&g.ctx, w), Out::new(g, rows * LD, UNTOUCHED), Out::new(g, rows * LD, UNTOUCHED));
        let (vp, wp, xp, hp, r, ld) = (dv.device_ptr(), dw.device_ptr(), x.ptr(), h.ptr(), rounded as i32, LD as i32);
        k::check_rows("sums", vp, LD, H, 4);
        k::check_rows("states", xp, LD, H, 2);
        g.launch(k::NORM, (rows as u32, 1), k::ROW_THREADS, 0, false, &mut args![vp, ld, r, wp, xp, ld, hp, ld]);
        g.done();
        (narrow(&x.read(), H, LD, UNTOUCHED), narrow(&h.read(), H, LD, UNTOUCHED))
    }

    /// `n`: values of a row of sums. Queries [rows][4096] and pieces [rows][2048].
    fn heads(&self, y: &[f32], n: usize, blocks: bool, list: &[[i32; 4]], w: &[u16]) -> (Vec<u16>, Vec<u16>) {
        let Some(g) = &self.gpu else { return self.heads_right(y, n, blocks, list, w) };
        let (rows, ldy, ldkv) = (y.len() / n, n + 8, k::KV_IN + 16);
        let (dy, dl, dt, dw) = (up32(g, y, n, ldy), upload(&g.ctx, &list.concat()), upload(&g.ctx, &self.table), upload(&g.ctx, w));
        let (q, kv) = (Out::new(g, rows * 4096, UNTOUCHED), Out::new(g, rows * ldkv, UNTOUCHED));
        let (yp, ly, lp, c, b, tp, wp, kp, lk) = (dy.device_ptr(), ldy as i32, dl.device_ptr(), list.len() as i32, blocks as i32, dt.device_ptr(), dw.device_ptr(), kv.ptr(), ldkv as i32);
        let qp = if blocks { q.ptr() } else { 0 };
        g.launch(k::HEADS, (rows as u32, 1), k::HEADS_THREADS, 0, false, &mut args![yp, ly, lp, c, b, tp, wp, qp, kp, lk]);
        g.done();
        (q.read(), narrow(&kv.read(), k::KV_IN, ldkv, UNTOUCHED))
    }

    fn heads_right(&self, y: &[f32], n: usize, blocks: bool, list: &[[i32; 4]], w: &[u16]) -> (Vec<u16>, Vec<u16>) {
        let position = |m: usize| if blocks { (list[m / 16][0] >= 0).then(|| list[m / 16][1] as usize + m % 16) } else {
            list.iter().find(|d| (d[0]..d[0] + d[1]).contains(&(m as i32))).map(|d| (d[2] + m as i32 - d[0]) as usize)
        };
        let table = &self.table;
        let rows = spread(y.len() / n, |m| position(m).map(|p| heads(&y[m * n..][..n], p, table, w, Sound)));
        let (q, kv): (Vec<_>, Vec<_>) = rows.into_iter().map(|r| r.unwrap_or_default()).map(|(q, kv)| (if q.is_empty() { vec![UNTOUCHED; 4096] } else { q }, if kv.is_empty() { vec![UNTOUCHED; k::KV_IN] } else { kv })).unzip();
        (q.concat(), kv.concat())
    }

    fn convolve(&self, x: &[u16], base: &[u16], d: &[u16]) -> Vec<u16> {
        let Some(g) = &self.gpu else { return convolved(x, 0, base, d, Sound) };
        let (rows, ldd) = (x.len() / H, k::CONV + 8);
        let (dx, db, dd, y) = (up16(g, x, H, LD), upload(&g.ctx, base), up16(g, d, k::CONV, ldd), Out::new(g, rows * LD, UNTOUCHED));
        let (xp, bp, dp, yp, ld, ldd) = (dx.device_ptr(), db.device_ptr(), dd.device_ptr(), y.ptr(), LD as i32, ldd as i32);
        g.launch(k::CONVOLVE, (rows as u32, 1), k::ROW_THREADS, 0, false, &mut args![xp, ld, bp, dp, ldd, yp, ld]);
        g.done();
        narrow(&y.read(), H, LD, UNTOUCHED)
    }

    /// Side 1 of the same weights and coefficients, added to h.
    fn convolve_add(&self, sums: &[f32], h: &[u16], base: &[u16], d: &[u16]) -> Vec<f32> {
        let Some(g) = &self.gpu else { return conv_added(sums, h, base, d, Sound) };
        let (rows, ldd) = (sums.len() / H, k::CONV + 8);
        let (ds, dh, db, dd, out) = (up32(g, sums, H, LD), up16(g, h, H, LD), upload(&g.ctx, base), up16(g, d, k::CONV, ldd), Out::new(g, rows * LD, 7e7f32));
        let (sp, hp, bp, dp, op) = (ds.device_ptr(), dh.device_ptr(), db.device_ptr() + 4 * H as u64, dd.device_ptr() + 2 * k::SIDE as u64, out.ptr());
        let (ld, ldd) = (LD as i32, ldd as i32);
        g.launch(k::CONVOLVE_ADD, (rows as u32, 1), k::ROW_THREADS, 0, false, &mut args![sp, ld, bp, dp, ldd, hp, ld, op, ld]);
        g.done();
        narrow(&out.read(), H, LD, 7e7)
    }

    fn gemm(&self, x: &[u16], w: &[u16]) -> Vec<u16> {
        let Some(g) = &self.gpu else { return product(x, &bf16s(w), H) };
        let (rows, outputs) = (x.len() / H, w.len() / H);
        let (dx, dw, y) = (up16(g, x, H, LD), upload(&g.ctx, w), Out::new(g, rows * (outputs + 8), UNTOUCHED));
        let (xp, ld, r, wp, inputs, yp, ldy) = (dx.device_ptr(), LD as i32, rows as i32, dw.device_ptr(), H as i32, y.ptr(), (outputs + 8) as i32);
        g.launch(k::GEMM, k::gemm_grid(outputs, H, rows), k::GEMM_THREADS, 0, false, &mut args![xp, ld, r, wp, inputs, yp, ldy]);
        g.done();
        narrow(&y.read(), outputs, outputs + 8, UNTOUCHED)
    }

    fn silu(&self, y: &[f32]) -> Vec<u16> {
        let Some(g) = &self.gpu else {
            return other_nan(y.chunks_exact(2 * INNER).flat_map(|r| (0..INNER).map(|i| {
                let v = to_bf(r[i]);
                f32_to_bf16(to_bf(v / (1.0 + (-v).exp())) * to_bf(r[INNER + i]))
            }).collect::<Vec<_>>()).collect());
        };
        let rows = y.len() / (2 * INNER);
        let (dy, x) = (up32(g, y, 2 * INNER, 2 * INNER + 8), Out::new(g, rows * (INNER + 8), UNTOUCHED));
        let (yp, ldy, xp, ldx) = (dy.device_ptr(), (2 * INNER + 8) as i32, x.ptr(), (INNER + 8) as i32);
        g.launch(k::SILU, (rows as u32, 1), k::ROW_THREADS, 0, false, &mut args![yp, ldy, xp, ldx]);
        g.done();
        narrow(&x.read(), INNER, INNER + 8, UNTOUCHED)
    }

    fn top(&self, rows: &[Vec<f32>]) -> (Vec<i32>, Vec<u16>) {
        let Some(g) = &self.gpu else { return sixteens(rows) };
        let (n, ldz) = (rows.len(), k::VOCAB + 64);
        let (dz, top, value) = (up32(g, &rows.concat(), k::VOCAB, ldz), Out::new(g, n * k::TOP, -7i32), Out::new(g, n * k::TOP, UNTOUCHED));
        let (zp, lz, tp, vp) = (dz.device_ptr(), ldz as i32, top.ptr(), value.ptr());
        g.launch(k::TOP16, (n as u32, 1), k::TOP16_THREADS, 0, false, &mut args![zp, lz, tp, vp]);
        g.done();
        (top.read(), value.read())
    }

    /// Drafts [blocks][15] and scores [blocks][places][16].
    fn walk(&self, c: &Choices, places: usize) -> (Vec<i32>, Vec<f32>) {
        let Some(g) = &self.gpu else { return c.first(places) };
        let list: Vec<i32> = c.anchors.iter().enumerate().flat_map(|(i, a)| [i as i32, 100, *a, 0]).collect();
        let (dt, dv, ds, dp, du, dl) = (upload(&g.ctx, &c.top), upload(&g.ctx, &c.value), upload(&g.ctx, &c.s), upload(&g.ctx, &c.pred), upload(&g.ctx, &c.succ), upload(&g.ctx, &list));
        let (blocks, out, scores) = (c.anchors.len(), Out::new(g, c.anchors.len() * k::DRAFTS, -7i32), Out::new(g, c.top.len(), 7e7f32));
        let n = places as i32;
        let (tp, vp, sp, pp, up, lp, op, cp) = (dt.device_ptr(), dv.device_ptr(), ds.device_ptr(), dp.device_ptr(), du.device_ptr(), dl.device_ptr(), out.ptr(), scores.ptr());
        g.launch(k::WALK, (blocks as u32, 1), k::WALK_THREADS, 0, false, &mut args![tp, vp, sp, pp, up, lp, n, op, cp]);
        g.done();
        (out.read(), scores.read())
    }
}

fn norms(v: &[f32], rounded: bool, w: &[u16]) -> (Vec<u16>, Vec<u16>) {
    let (x, h): (Vec<_>, Vec<_>) = spread(v.len() / H, |m| norm(&v[m * H..][..H], rounded, w, Sound)).into_iter().unzip();
    (x.concat(), h.concat())
}

fn sixteens(rows: &[Vec<f32>]) -> (Vec<i32>, Vec<u16>) {
    let (t, v): (Vec<_>, Vec<_>) = spread(rows.len(), |i| sixteen(&rows[i])).into_iter().unzip();
    (t.concat(), v.concat())
}

/// What the selector chooses from.
struct Choices {
    top: Vec<i32>,
    value: Vec<u16>,
    s: Vec<u16>,
    pred: Vec<u16>,
    succ: Vec<u16>,
    anchors: Vec<i32>,
}

impl Choices {
    /// The first `blocks` blocks with their first `places` places, without gaps.
    fn cut(&self, blocks: usize, places: usize) -> Choices {
        fn part<T: Copy>(v: &[T], size: usize, blocks: usize, places: usize) -> Vec<T> {
            (0..blocks).flat_map(|b| v[b * k::DRAFTS * size..][..places * size].iter().copied()).collect()
        }
        let (top, value, s) = (part(&self.top, k::TOP, blocks, places), part(&self.value, k::TOP, blocks, places), part(&self.s, k::RANK, blocks, places));
        Choices { top, value, s, pred: self.pred.clone(), succ: self.succ.clone(), anchors: self.anchors[..blocks].to_vec() }
    }

    /// What the walk of [`Choices::cut`] choices gives: a block's right drafts, then -1.
    fn first(&self, places: usize) -> (Vec<i32>, Vec<f32>) {
        let row = |t: &[u16], i: usize| bf16s(&t[i * k::RANK..][..k::RANK]);
        let (mut out, mut scores) = (Vec::new(), Vec::new());
        for (b, anchor) in self.anchors.iter().enumerate() {
            let at = |size: usize| b * places * size..(b + 1) * places * size;
            let (o, s) = walk(&self.top[at(k::TOP)], &self.value[at(k::TOP)], &self.s[at(k::RANK)], &|t| row(&self.pred, t), &|t| row(&self.succ, t), *anchor, false);
            out.extend(o);
            out.resize((b + 1) * k::DRAFTS, -1);
            scores.extend(s);
        }
        (out, scores)
    }

    fn right(&self, keep_anchor: bool) -> (Vec<i32>, Vec<f32>) {
        let row = |t: &[u16], i: usize| bf16s(&t[i * k::RANK..][..k::RANK]);
        let (n, m) = (k::DRAFTS * k::TOP, k::DRAFTS * k::RANK);
        let (o, s): (Vec<_>, Vec<_>) = spread(self.anchors.len(), |b| {
            walk(&self.top[b * n..][..n], &self.value[b * n..][..n], &self.s[b * m..][..m], &|t| row(&self.pred, t), &|t| row(&self.succ, t), self.anchors[b], keep_anchor)
        }).into_iter().unzip();
        (o.concat(), s.concat())
    }
}

/// A kernel's input arrives while the kernel is already queued with the early start: it must wait, and give the bits of the input in time.
/// `launch(input, output, early start)`. The old input must give other bits, or the run would say nothing.
fn late(g: &Gpu, what: &str, right: &[u32], old: u32, outputs: usize, launch: &dyn Fn(u64, u64, bool)) {
    let good = upload(&g.ctx, right);
    let run = |from: &dgx_gpu::DeviceBuffer<u32>, late: bool| {
        let out = Out::new(g, outputs, 0x7fc1_7fc1u32);
        if late {
            g.arrives_late(from, &good);
        }
        launch(from.device_ptr(), out.ptr(), late);
        g.done();
        out.read()
    };
    let old = || upload(&g.ctx, &vec![old; right.len()]);
    let want = run(&good, false);
    let shown = differ(&want, &run(&old(), false));
    let wrong: usize = (0..8).map(|_| differ(&want, &run(&old(), true))).sum();
    println!("G10a LATE {what}: {wrong} words differ in 8 runs with a late input; the old input shows in {shown} of {outputs}");
    assert!(shown > 0 && wrong == 0, "{what}: late input");
}

#[test]
#[ignore = "launches kernels: only inside a take. Needs MUSE_PACK and MUSE_DRAFT_PACK"]
fn the_kernels() {
    let gpu = Gpu::new();
    println!();
    gpu.late_control();
    judge(&Runs { gpu: Some(gpu), table: turn_table() });
}

#[test]
#[ignore = "needs MUSE_PACK and MUSE_DRAFT_PACK; no GPU"]
fn the_judgement_without_a_gpu() {
    let t = std::time::Instant::now();
    println!("\nREHEARSAL: the CPU stands in for the kernels");
    judge(&Runs { gpu: None, table: turn_table() });
    println!("REHEARSAL: {:.0} s", t.elapsed().as_secs_f32());
}

fn judge(run: &Runs) {
    let (real, mut rng) = (Real { pack: Pack::open(&var("MUSE_DRAFT_PACK")) }, Rng(SEED + 4));

    // N: the five layers' norms, the hidden norm and the last one; both forms; counts of rows as in blocks and passes.
    let last = real.u16s("D.norms");
    for l in 0..k::LAYERS + 1 {
        let w = if l < k::LAYERS { real.u16s(&format!("D{l}.norms")) } else { last.clone() };
        for (part, w) in w.chunks_exact(H).enumerate() {
            for (rows, rounded) in [(16usize, false), (128, false), (64, true), (2048, true)] {
                if rows == 2048 && l < k::LAYERS {
                    continue;      // a pass has only the hidden norm
                }
                let v = random(&mut rng, rows, H);
                let ((x, h), (wx, wh)) = (run.norm(&v, rounded, w), norms(&v, rounded, w));
                zero(&format!("N, layer {l} part {part}, {rows} rows, rounded first {rounded}"), differ(&x, &wx), rows * H);
                zero(&format!("N, layer {l} part {part}, {rows} rows, the rounded state"), differ(&h, &wh), rows * H);
            }
        }
    }
    // A sum that is not finite gives a row of NaN, and only that row.
    let mut v = random(&mut rng, 16, H);
    (v[3 * H + 9], v[7 * H + 1]) = (f32::INFINITY, 3e19);
    let (got, want) = (run.norm(&v, false, &last[..H]).0, norms(&v, false, &last[..H]).0);
    let nan = |m: usize| want[m * H..][..H].iter().all(|b| bf16_to_f32(*b).is_nan());
    assert!((0..16).all(|m| nan(m) == (m == 3 || m == 7)));
    zero("N, two rows whose sum is not finite", differ(&got, &want), 16 * H);
    // The fill of the output is a NaN too, so a row that nobody wrote would pass the line above.
    let (n, _) = written_nan(&[&got[3 * H..4 * H], &got[7 * H..8 * H]].concat());
    println!("G10a N, the kernel wrote NaN in {n} of {} places of these rows", 2 * H);
    assert_eq!(n, 2 * H);

    // K: blocks at chosen places, one list entry without a session; then a pass of two sessions with rows of nobody between them.
    let (mut nobodys, mut touched) = (0, 0);
    for l in 0..k::LAYERS {
        let w = real.u16s(&format!("D{l}.head_norms"));
        let list: Vec<[i32; 4]> = [0, 1, 1010, 2040, 2048, 65_530, 262_128, 0].iter().enumerate().map(|(i, p)| [if i == 7 { -1 } else { i as i32 }, *p, 5, 0]).collect();
        let pass: Vec<[i32; 4]> = vec![[3, 500, 1800, 1], [600, 37, 0, 0]];
        for (blocks, list, rows, n) in [(true, &list, 128usize, k::ATTN_IN), (false, &pass, 640, k::KV_IN)] {
            let y = random(&mut rng, rows, n);
            let ((q, kv), (wq, wk)) = (run.heads(&y, n, blocks, list, &w), run.heads_right(&y, n, blocks, list, &w));
            zero(&format!("K, layer {l}, {rows} rows, queries"), differ(&q, &wq), rows * 4096);
            zero(&format!("K, layer {l}, {rows} rows, keys and values"), differ(&kv, &wk), rows * k::KV_IN);
            for (got, want) in q.iter().zip(&wq).chain(kv.iter().zip(&wk)).filter(|(_, want)| **want == UNTOUCHED) {
                nobodys += 1;
                touched += usize::from(got != want);
            }
        }
    }
    println!("G10a K, places that nobody asked for: {touched} of {nobodys} written");
    assert!(touched == 0 && nobodys > 0, "K wrote where nobody asked");

    // V: both sides of both convolutions, 1 and 8 blocks.
    for l in 0..k::LAYERS {
        for (part, base) in real.u16s(&format!("D{l}.conv_base")).chunks_exact(4 * H).enumerate() {
            for rows in [16usize, 128] {
                let (x, d) = (bits(&random(&mut rng, rows, H)), bits(&random(&mut rng, rows, k::CONV)));
                zero(&format!("V, layer {l} part {part}, {rows} rows"), differ(&run.convolve(&x, base, &d), &convolved(&x, 0, base, &d, Sound)), rows * H);
                let (sums, h) = (random(&mut rng, rows, H), bits(&random(&mut rng, rows, H)));
                zero(&format!("V, layer {l} part {part}, {rows} rows, added"), differ(&run.convolve_add(&sums, &h, base, &d), &conv_added(&sums, &h, base, &d, Sound)), rows * H);
            }
        }
    }

    // P: all ten projections and the selector's.
    for name in &projections() {
        let w = real.u16s(name);
        let (wf, outputs, x) = (bf16s(&w), w.len() / H, bits(&random(&mut rng, 128, H)));
        let got = run.gemm(&x, &w);
        let (out, moved) = rule_p(&x, &wf, H, &got);
        println!("G10a P {name}: {out} of {} outside the limit; {moved} are not the exact sum's own rounding", got.len());
        assert_eq!(out, 0, "P {name}");
        let mut next = w.clone();
        next.rotate_left(H);
        let shown = rule_p(&x[..4 * H], &wf, H, &run.gemm(&x[..4 * H], &next)).0;
        println!("G10a P {name}: the next output's weights show in {shown} of {} values", 4 * outputs);
        assert!(shown > outputs, "P {name}");
        for rows in [120usize, 15, 1] {
            assert_eq!(differ(&run.gemm(&x[..rows * H], &w), &got[..rows * outputs]), 0, "P {name}: {rows} rows give other bits than 128");
        }
    }
    println!("G10a P: 120, 15 and 1 rows give the bits of 128 in all 11 products");

    // S: every gate with up = 1, then random pairs.
    let mut y = vec![1.0f32; 4 * 2 * INNER];
    for (i, v) in (0..=u16::MAX).enumerate() {
        y[i / INNER * 2 * INNER + i % INNER] = bf16_to_f32(v);
    }
    let all = run.silu(&y);
    let judged: Vec<_> = (0..=u16::MAX).map(|v| silu_allowed(v, all[v as usize])).collect();
    println!("G10a S: {} of 65536 gates outside the rule; {} use the step at a border", judged.iter().filter(|j| !j.0).count(), judged.iter().filter(|j| j.0 && j.1).count());
    assert!(judged.iter().all(|j| j.0));
    let y = random(&mut rng, 128, 2 * INNER);
    let want: Vec<u16> = y.chunks_exact(2 * INNER).flat_map(|r| (0..INNER).map(|i| f32_to_bf16(bf16_to_f32(all[f32_to_bf16(r[i]) as usize]) * to_bf(r[INNER + i]))).collect::<Vec<_>>()).collect();
    zero("S, products with up, 128 rows", differ(&run.silu(&y), &want), want.len());

    // E: every token once, and two that do not exist.
    let big = Pack::open(&var("MUSE_PACK"));
    let (mut codes, s2) = (big.bytes("embed"), f32::from_le_bytes(big.bytes("embed.scale2")[..4].try_into().unwrap()));
    let scales = codes.split_off(k::VOCAB * H / 2);
    assert_eq!(scales.len(), k::VOCAB * H / 16);
    let on_gpu = run.gpu.as_ref().map(|g| (g, upload(&g.ctx, &codes), upload(&g.ctx, &scales)));
    let (mut wrong, mut nobody, mut patterns, ld) = (0, 0, std::collections::BTreeSet::new(), LD as i32);
    for lo in (0..k::VOCAB).step_by(4096) {
        let tokens: Vec<i32> = (lo..(lo + 4096).min(k::VOCAB)).map(|t| t as i32).chain([k::VOCAB as i32, -1]).collect();
        let rows = tokens.len();
        let want = spread(rows, |i| match tokens[i] as u32 as usize { t if t < k::VOCAB => embedded(&codes[t * H / 2..][..H / 2], &scales[t * H / 16..][..H / 16], s2), _ => vec![NAN16; H] }).concat();
        let got = on_gpu.as_ref().map_or_else(|| other_nan(want.clone()), |(g, dc, ds)| {
            let (dt, x) = (upload(&g.ctx, &tokens), Out::new(g, rows * LD, UNTOUCHED));
            let (tp, cp, sp, xp) = (dt.device_ptr(), dc.device_ptr(), ds.device_ptr(), x.ptr());
            g.launch(k::EMBED, (rows as u32, 1), k::ROW_THREADS, 0, false, &mut args![tp, cp, sp, s2, xp, ld]);
            g.done();
            narrow(&x.read(), H, LD, UNTOUCHED)
        });
        wrong += differ(&got, &want);
        let (n, seen) = written_nan(&got[(rows - 2) * H..]);
        nobody += n;
        patterns.extend(seen);
    }
    zero("E, all 202048 tokens", wrong, k::VOCAB * H);
    println!("G10a E: a token that does not exist gives NaN in {nobody} of {} places; written as {patterns:x?}", 50 * 2 * H);
    assert_eq!(nobody, 50 * 2 * H);

    // H and W: rows of every kind, then 8 blocks through the selector's real tables.
    let mut rows = head_rows(&mut rng);
    while rows.len() < 120 {
        rows.push((0..k::VOCAB).map(|_| rng.bell() * 3.0).collect());
    }
    let ((top, value), (wt, wv)) = (run.top(&rows), sixteens(&rows));
    zero("H, tokens", top.iter().zip(&wt).filter(|(a, b)| a != b).count(), wt.len());
    zero("H, values", differ(&value, &wv), wv.len());
    // The last two anchors do not exist.
    let anchors = vec![0, 1, k::VOCAB as i32 - 1, k::MASK, 77, 4242, k::VOCAB as i32, -1];
    let c = Choices { top: wt, value: wv, s: bits(&random(&mut rng, 120, k::RANK)), pred: real.u16s("D.select.pred"), succ: real.u16s("D.select.succ"), anchors };
    let ((got, scores), (want, ws)) = (run.walk(&c, k::DRAFTS), c.right(false));
    zero("W, scores", differ(&scores, &ws), 120 * k::TOP);
    zero("W, drafts", got.iter().zip(&want).filter(|(a, b)| a != b).count(), 120);
    assert!(got.iter().all(|t| (0..k::VOCAB as i32).contains(t)), "a draft that is no token");
    let shown = c.right(true).0.iter().zip(&got).filter(|(a, b)| a != b).count();
    println!("G10a W: with the last accepted token at every place {shown} of 120 drafts differ");
    assert!(shown > 0);
    // The first places alone, as a round of 5 to 8 sessions asks for them: the same choices, and -1 behind them.
    for blocks in 5..=k::LANES {
        let places = k::places(blocks);
        let (some, some_scores) = run.walk(&c.cut(blocks, places), places);
        let (mut wrong, mut other) = (0, 0);
        for b in 0..blocks {
            let (row, whole) = (&some[b * k::DRAFTS..][..k::DRAFTS], &want[b * k::DRAFTS..][..k::DRAFTS]);
            wrong += (0..k::DRAFTS).filter(|p| row[*p] != if *p < places { whole[*p] } else { -1 }).count();
            other += differ(&some_scores[b * places * k::TOP..][..places * k::TOP], &ws[b * k::DRAFTS * k::TOP..][..places * k::TOP]);
        }
        zero(&format!("W, {places} places of {blocks} blocks, drafts"), wrong, blocks * k::DRAFTS);
        zero(&format!("W, {places} places of {blocks} blocks, scores"), other, blocks * places * k::TOP);
    }
    if let Some((g, dc, ds)) = &on_gpu {
        late_inputs(g, run, &real, &mut rng, &c, words32(&rows[..2].concat()), (dc.device_ptr(), ds.device_ptr(), s2));
    }
    println!("G10a MATH RESULT: PASS");
}

/// Each kernel once more with an input that arrives late.
fn late_inputs(g: &Gpu, run: &Runs, real: &Real, rng: &mut Rng, c: &Choices, two_rows: Vec<u32>, (codes_p, scales_p, s2): (u64, u64, f32)) {
    let (last, turn, ld, untouched) = (real.u16s("D.norms"), upload(&g.ctx, &run.table), LD as i32, UNTOUCHED);
    let (value, s, pred, succ, list) = (upload(&g.ctx, &c.value), upload(&g.ctx, &c.s), upload(&g.ctx, &c.pred), upload(&g.ctx, &c.succ), upload(&g.ctx, &[0i32, 100, c.anchors[0], 0]));
    let (vp, sp, pp, up, lp) = (value.device_ptr(), s.device_ptr(), pred.device_ptr(), succ.device_ptr(), list.device_ptr());
    let (v, h) = (random(rng, 16, H), bits(&random(rng, 16, H)));
    let (fv, hv) = (words32(&wide(&v, H, LD, f32::NAN)), words16(&wide(&h, H, LD, NAN16)));
    let (gain, base, turned) = (upload(&g.ctx, &last[..H]), upload(&g.ctx, &real.u16s("D0.conv_base")[..4 * H]), upload(&g.ctx, &real.u16s("D0.head_norms")));
    let (narrowing, coefficients) = (upload(&g.ctx, &real.u16s("D0.attn.conv")), upload(&g.ctx, &bits(&random(rng, 16, k::CONV))));
    let (state, place, spare) = (upload(&g.ctx, &h), upload(&g.ctx, &[0i32, 40, 5, 0]), Out::new(g, 16 * 4096, untouched));
    let (gp, bp, np, dp, hp, lp1, xp) = (gain.device_ptr(), base.device_ptr(), turned.device_ptr(), coefficients.device_ptr(), state.device_ptr(), place.device_ptr(), spare.ptr());
    let (wp, turn_p, width, conv_n, ldh, one, rows, none) = (narrowing.device_ptr(), turn.device_ptr(), H as i32, k::CONV as i32, H as i32, 1i32, 16i32, 0u64);
    late(g, "embed", &(0..16).map(|t| 1000 + 7 * t).collect::<Vec<_>>(), 5, 16 * LD / 2, &|from, to, early| {
        g.launch(k::EMBED, (16, 1), k::ROW_THREADS, 0, early, &mut args![from, codes_p, scales_p, s2, to, ld]);
    });
    late(g, "norm", &fv, 0x3fc0_0000, 16 * LD / 2, &|from, to, early| {
        g.launch(k::NORM, (16, 1), k::ROW_THREADS, 0, early, &mut args![from, ld, one, gp, to, ld, none, ld]);
    });
    let (ln, lk) = (k::ATTN_IN as i32, k::KV_IN as i32);
    late(g, "heads", &words32(&random(rng, 16, k::ATTN_IN)), 0x3fc0_0000, 16 * k::KV_IN / 2, &|from, to, early| {
        g.launch(k::HEADS, (16, 1), k::HEADS_THREADS, 0, early, &mut args![from, ln, lp1, one, one, turn_p, np, xp, to, lk]);
    });
    late(g, "gemm", &hv, 0x3f80_3f00, 16 * k::CONV / 2, &|from, to, early| {
        g.launch(k::GEMM, k::gemm_grid(k::CONV, H, 16), k::GEMM_THREADS, 0, early, &mut args![from, ld, rows, wp, width, to, conv_n]);
    });
    late(g, "convolution", &hv, 0x3f80_3f00, 16 * LD / 2, &|from, to, early| {
        g.launch(k::CONVOLVE, (16, 1), k::ROW_THREADS, 0, early, &mut args![from, ld, bp, dp, conv_n, to, ld]);
    });
    late(g, "convolution, added", &fv, 0x3fc0_0000, 16 * LD, &|from, to, early| {
        g.launch(k::CONVOLVE_ADD, (16, 1), k::ROW_THREADS, 0, early, &mut args![from, ld, bp, dp, conv_n, hp, ldh, to, ld]);
    });
    let (ly, lx) = (2 * INNER as i32, INNER as i32);
    late(g, "silu", &words32(&random(rng, 16, 2 * INNER)), 0x3fc0_0000, 16 * INNER / 2, &|from, to, early| {
        g.launch(k::SILU, (16, 1), k::ROW_THREADS, 0, early, &mut args![from, ly, to, lx]);
    });
    let lv = k::VOCAB as i32;
    late(g, "top", &two_rows, 0x3fc0_0000, 2 * k::TOP, &|from, to, early| {
        g.launch(k::TOP16, (2, 1), k::TOP16_THREADS, 0, early, &mut args![from, lv, to, xp]);
    });
    let fifteen = k::DRAFTS as i32;
    late(g, "walk", &c.top[..k::DRAFTS * k::TOP].iter().map(|t| *t as u32).collect::<Vec<_>>(), 7, k::DRAFTS, &|from, to, early| {
        g.launch(k::WALK, (1, 1), k::WALK_THREADS, 0, early, &mut args![from, vp, sp, pp, up, lp, fifteen, to, none]);
    });
    g.late_report();
}
