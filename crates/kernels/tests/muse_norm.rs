//! `muse_norm`, `muse_norm_add` and `muse_embed` (kernels/muse/norm.cu). The gates stand in this file.
//!
//! Gate 1: the GPU gives the same bits as the CPU here (`the_kernels`). Gate 2: the CPU's values before their last rounding lie within a counted
//! limit of f64. The faults show that gate 1 would see them.
#![cfg(dgx_muse)]

mod common;
#[path = "common/muse_pack.rs"]
mod muse_pack;
#[path = "common/muse_run.rs"]
mod muse_run;

use common::*;
use dgx_gpu::args;
use dgx_kernels::muse::*;
use muse_pack::Pack;
use muse_run::*;

const H: usize = dgx_shapes::HIDDEN;
const M: usize = 64;
const SEED: u64 = 0x6d75_7365_3562_0001;
const EPS: f32 = 1e-5;
const EPS_POST: f32 = 1e-8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    ValueLeftOut,
    WarpLeftOut,
    MeanSubtracted,
    EpsExchanged,
    GainWithoutOne,
    GainOfTheNext,
    UnroundedResidual,
    SumOfTheNeighbour,
    ValuesExchanged,
    ProductRounded,
}

const FAULTS: [Fault; 10] = [
    Fault::ValueLeftOut,
    Fault::WarpLeftOut,
    Fault::MeanSubtracted,
    Fault::EpsExchanged,
    Fault::GainWithoutOne,
    Fault::GainOfTheNext,
    Fault::UnroundedResidual,
    Fault::SumOfTheNeighbour,
    Fault::ValuesExchanged,
    Fault::ProductRounded,
];

/// 1 / sqrt(mean of squares + eps) of row m of v.
fn scale(v: &[f32], m: usize, eps: f32, fault: Fault) -> f32 {
    let rows = v.len() / H;
    let m = if fault == Fault::SumOfTheNeighbour { (m + 1) % rows } else { m };
    let mut row = v[m * H..][..H].to_vec();
    match fault {
        Fault::ValueLeftOut => row[H - 1] = 0.0,
        Fault::WarpLeftOut => row[H - 512..].fill(0.0),
        Fault::MeanSubtracted => {
            let mean = row.iter().sum::<f32>() / H as f32;
            row.iter_mut().for_each(|x| *x -= mean);
        }
        _ => {}
    }
    let eps = if fault == Fault::EpsExchanged { EPS + EPS_POST - eps } else { eps };
    inverse(&row, 13, 16, eps, |w, l, k| (w * 32 + l) * 16 + k)
}

/// x before its rounding: (v r) g.
fn norm(v: &[f32], gain: &[f32], fault: Fault) -> Vec<f32> {
    (0..v.len() / H).flat_map(|m| {
        let r = scale(v, m, EPS, fault);
        let mut x: Vec<f32> = (0..H).map(|i| {
            let p = v[m * H + i] * r;
            (if fault == Fault::ProductRounded { to_bf(p) } else { p }) * gain[i]
        }).collect();
        if fault == Fault::ValuesExchanged {
            x.swap(8, 9);
        }
        x
    }).collect()
}

/// h before its rounding: fma(a r, g, h).
fn add(h: &[f32], a: &[f32], gain: &[f32], fault: Fault) -> Vec<f32> {
    (0..a.len() / H).flat_map(|m| {
        let r = scale(a, m, EPS_POST, fault);
        (0..H).map(move |i| {
            let p = a[m * H + i] * r;
            (if fault == Fault::ProductRounded { to_bf(p) } else { p }).mul_add(gain[i], h[m * H + i])
        })
    }).collect()
}

/// The gains of w: 1 + w in FP32, or w itself.
fn gains(w: &[u16], whole: bool) -> Vec<f32> {
    w.iter().map(|b| if whole { bf16_to_f32(*b) } else { 1.0 + bf16_to_f32(*b) }).collect()
}

/// The kernel's outputs in bits. `w`: the four norms of a layer or two of them.
fn start(h: &[u16], w: &[u16], next: &[u16], whole: bool, fault: Fault) -> Vec<u16> {
    let g = gains(if fault == Fault::GainOfTheNext { next } else { w }, whole ^ (fault == Fault::GainWithoutOne));
    norm(&bf16s(h), &g, fault).into_iter().map(f32_to_bf16).collect()
}

fn add_norm(h: &[u16], a: &[f32], w: &[u16], w2: &[u16], whole2: bool, fault: Fault) -> (Vec<u16>, Vec<u16>) {
    let g = gains(if fault == Fault::GainOfTheNext { w2 } else { w }, fault == Fault::GainWithoutOne);
    let sum = add(&bf16s(h), a, &g, fault);
    let new: Vec<u16> = sum.iter().map(|v| f32_to_bf16(*v)).collect();
    let from = if fault == Fault::UnroundedResidual { sum } else { bf16s(&new) };
    let x = norm(&from, &gains(w2, whole2), fault).into_iter().map(f32_to_bf16).collect();
    (new, x)
}

/// A token's row in FP32, and the row in f64. `codes` and `scales` belong to this row alone.
fn embedding(codes: &[u8], scales: &[u8], scale2: f32) -> (Vec<f32>, Vec<f64>) {
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    (0..H).map(|c| {
        let code = codes[c / 2] >> (4 * (c % 2)) & 15;
        let v = if code & 8 != 0 { -E2M1[(code & 7) as usize] } else { E2M1[code as usize] } * fp8_to_f32(scales[c / 16]);
        (v * scale2, v as f64 * scale2 as f64)
    }).unzip()
}

/// Gate 2: error of the values before their last rounding.
fn gate2_start(h: &[u16], w: &[u16], whole: bool) -> Within {
    let mut j = Within::default();
    let v = bf16s(h);
    let got = norm(&v, &gains(w, whole), Fault::None);
    for (v, got) in v.chunks_exact(H).zip(got.chunks_exact(H)) {
        let r = 1.0 / (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / H as f64 + 1e-5).sqrt();
        for i in 0..H {
            let g = bf16_to_f32(w[i]) as f64 + if whole { 0.0 } else { 1.0 };
            let exact = v[i] as f64 * r * g;
            j.add(got[i] as f64, exact, 24.0 * U * exact.abs());
        }
    }
    j
}

/// The residual, and the norm's part of it alone: its error before h is rounded, against 23 u of the part.
fn gate2_add(h: &[u16], a: &[f32], w: &[u16]) -> (Within, Within) {
    let (mut j, mut alone, gain) = (Within::default(), Within::default(), gains(w, false));
    let got = add(&bf16s(h), a, &gains(w, false), Fault::None);
    for ((h, a), got) in h.chunks_exact(H).zip(a.chunks_exact(H)).zip(got.chunks_exact(H)) {
        let r = 1.0 / (a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / H as f64 + 1e-8).sqrt();
        let r32 = scale(a, 0, EPS_POST, Fault::None);
        for i in 0..H {
            let part = a[i] as f64 * r * (1.0 + bf16_to_f32(w[i]) as f64);
            let exact = bf16_to_f32(h[i]) as f64 + part;
            j.add(got[i] as f64, exact, U * (23.0 * part.abs() + exact.abs()));
            alone.add((a[i] * r32) as f64 * gain[i] as f64, part, 23.0 * U * part.abs());
        }
    }
    (j, alone)
}

/// Rows of random numbers with spreads from 0.01 to 40. The rows 5 and 6 have a mean of squares near 1e-5 and 1e-8, where the constants show.
fn random_rows(rng: &mut Rng, rows: usize) -> Vec<f32> {
    (0..rows).flat_map(|m| {
        let spread = match m { 5 => 0.003, 6 => 0.0001, _ => 0.01 * 1.14f32.powi(m as i32) };
        (0..H).map(|_| rng.bell() * spread).collect::<Vec<_>>()
    }).collect()
}
fn bits(v: &[f32]) -> Vec<u16> {
    v.iter().map(|x| f32_to_bf16(*x)).collect()
}
fn random_gain(rng: &mut Rng) -> Vec<u16> {
    (0..H).map(|_| f32_to_bf16(0.3 * rng.bell())).collect()
}

/// The helper that the emulations and every test of Muse's kernels use, against the definition: the nearest of the two neighbours, the even one at a tie.
#[test]
fn the_rounding_to_bf16_is_the_definition() {
    let mut rng = Rng(SEED);
    let check = |v: f32| {
        let got = f32_to_bf16(v);
        let down = (v.to_bits() >> 16) as u16;
        // The step from the largest value goes to 2^128, which BF16 writes as infinity.
        let value = |b: u16| if b & 0x7fff == 0x7f80 { 2f64.powi(128).copysign(bf16_to_f32(b) as f64) } else { bf16_to_f32(b) as f64 };
        let (lo, hi) = (value(down), value(down + 1));
        let (a, b) = ((v as f64 - lo).abs(), (hi - v as f64).abs());
        let want = if a < b || (a == b && down % 2 == 0) { down } else { down + 1 };
        assert_eq!(got, want, "{v:e} ({:#010x})", v.to_bits());
    };
    for sign in [0u32, 1 << 31] {
        // Ties beside an even and an odd neighbour, and one step to each side: at 1, among the subnormals, at the largest value.
        for top in [0x3f80u32, 0x3f81, 0x3fff, 0x0000, 0x0001, 0x007f, 0x0080, 0x7f7e, 0x7f7f] {
            for low in [0u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
                check(f32::from_bits(sign | top << 16 | low));
            }
        }
        assert_eq!(f32_to_bf16(f32::from_bits(sign | 0x7f80_0000)), (sign >> 16) as u16 | 0x7f80, "infinity");
        assert_eq!(f32_to_bf16(f32::from_bits(sign)), (sign >> 16) as u16, "zero");
    }
    assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    for _ in 0..1_000_000 {
        let v = f32::from_bits((rng.below(1 << 16) << 16 | rng.below(1 << 16)) as u32);
        if v.is_finite() {
            check(v);
        }
    }
}

#[test]
fn gate_2_the_equation() {
    let mut rng = Rng(SEED + 1);
    let (h, a) = (bits(&random_rows(&mut rng, M)), random_rows(&mut rng, M));
    let (w, last) = (random_gain(&mut rng), random_gain(&mut rng));
    let mut e = Within::default();
    for _ in 0..64 {
        let codes: Vec<u8> = (0..H / 2).map(|_| rng.below(256) as u8).collect();
        let scales: Vec<u8> = (0..H / 16).map(|_| 0x30 + rng.below(32) as u8).collect();
        e.join(gate2_embed(&codes, &scales, 0.0037));
    }
    let (add, alone) = gate2_add(&h, &a, &w);
    for (name, j) in [("start", gate2_start(&h, &w, false)), ("final norm", gate2_start(&h, &last, true)), ("add", add), ("add, the norm's part alone", alone), ("embed", e)] {
        println!("gate 2, {name}, random numbers: {} of {} outside, largest {:.3} of the limit", j.outside, j.n, j.largest);
        assert!(j.outside == 0 && j.largest > 0.0, "{name}: {j:?}");
    }
}

fn embed_row(codes: &[u8], scales: &[u8], scale2: f32) -> Vec<f32> {
    norm(&embedding(codes, scales, scale2).0, &[1.0; H], Fault::None)
}

fn gate2_embed(codes: &[u8], scales: &[u8], scale2: f32) -> Within {
    let (mut j, exact) = (Within::default(), embedding(codes, scales, scale2).1);
    let r = 1.0 / (exact.iter().map(|x| x * x).sum::<f64>() / H as f64 + 1e-5).sqrt();
    for (got, v) in embed_row(codes, scales, scale2).into_iter().zip(&exact) {
        j.add(got as f64, v * r, 24.0 * U * (v * r).abs());
    }
    j
}

/// Every fault changes at least one bit of what gate 1 compares.
#[test]
fn gate_1_sees_each_fault() {
    let mut rng = Rng(SEED + 2);
    let (h, a) = (bits(&random_rows(&mut rng, 8)), random_rows(&mut rng, 8));
    let (w, w2) = (random_gain(&mut rng), random_gain(&mut rng));
    let good = (start(&h, &w, &w2, false, Fault::None), add_norm(&h, &a, &w, &w2, false, Fault::None));
    assert_eq!(differ(&good.0, &start(&h, &w, &w2, false, Fault::None)), 0);
    for fault in FAULTS {
        let s = differ(&good.0, &start(&h, &w, &w2, false, fault));
        let bad = add_norm(&h, &a, &w, &w2, false, fault);
        let (n, x) = (differ(&good.1.0, &bad.0), differ(&good.1.1, &bad.1));
        println!("{fault:?}: start {s}, new residual {n}, its norm {x} of {} differ", h.len());
        // The start form has no residual, and the add form rounds the residual before anything else could show there.
        assert!(s > 0 || fault == Fault::UnroundedResidual, "start does not show {fault:?}");
        assert!(n > 0 || [Fault::UnroundedResidual, Fault::ValuesExchanged].contains(&fault), "the residual does not show {fault:?}");
        assert!(x > 0, "the second norm does not show {fault:?}");
    }
    // The embedding's own faults.
    let codes: Vec<u8> = (0..H).map(|_| rng.below(256) as u8).collect();
    let scales: Vec<u8> = (0..H / 8).map(|_| 0x30 + rng.below(32) as u8).collect();
    let row = |c: &[u8], s: &[u8], g: f32| bits(&embed_row(&c[..H / 2], &s[..H / 16], g));
    let good = row(&codes, &scales, 0.0037);
    let turned: Vec<u8> = codes.iter().map(|b| b.rotate_left(4)).collect();
    let raw = bits(&embedding(&codes[..H / 2], &scales[..H / 16], 0.0037).0);
    for (name, bad) in [("nibbles exchanged", row(&turned, &scales, 0.0037)), ("the next block's scale", row(&codes, &scales[1..], 0.0037)),
                        ("no matrix scale", row(&codes, &scales, 1.0)), ("the next token", row(&codes[H / 2..], &scales[H / 16..], 0.0037)), ("no norm", raw)] {
        let n = differ(&good, &bad);
        println!("embed, {name}: {n} of {H} differ");
        assert!(n > 0, "embed does not show: {name}");
    }
}

/// A sum that is not finite gives NaN, never zeros; zeros give zeros.
#[test]
fn special_rows() {
    let g = vec![1.0f32; H];
    for (v, want) in [(f32::INFINITY, true), (f32::NAN, true), (bf16_to_f32(0x7f7f), true), (2e19, true), (0.0, false)] {
        let mut row = vec![0.5f32; H];
        if v == 0.0 { row.fill(0.0) } else { row[77] = v }
        let x = norm(&row, &g, Fault::None);
        assert!(if want { x.iter().all(|x| x.is_nan()) } else { x.iter().all(|x| *x == 0.0) }, "{v}: {:?}", &x[..3]);
    }
}

struct Real {
    pack: Pack,
    exact: String,
}

impl Real {
    fn open() -> Self {
        Real { pack: Pack::open(&var("MUSE_PACK")), exact: var("MUSE_EXACT") }
    }
    fn norms(&self, l: usize) -> Vec<u16> {
        self.pack.bytes(&format!("L{l}.norms")).chunks_exact(2).map(|b| u16::from_le_bytes(b.try_into().unwrap())).collect()
    }
    fn last(&self) -> Vec<u16> {
        self.pack.bytes("final.norm").chunks_exact(2).map(|b| u16::from_le_bytes(b.try_into().unwrap())).collect()
    }
    fn embed(&self) -> (Vec<u8>, Vec<u8>, f32) {
        let mut codes = self.pack.bytes("embed");
        let vocab = codes.len() / (H / 2 + H / 16);
        assert_eq!(vocab, 202_048);
        let scales = codes.split_off(vocab * H / 2);
        (codes, scales, f32::from_le_bytes(self.pack.bytes("embed.scale2")[..4].try_into().unwrap()))
    }
    /// Rows of the true kind for layer l: a residual, the attention's result, the MLP's result. Rows 5 and 6 are made small.
    fn rows(&self, l: usize) -> (Vec<u16>, Vec<f32>, Vec<f32>) {
        let mut h = bf16s(&exact_x(&self.exact, &format!("L{l}.attn.in")));
        let (mut a, mut m) = (exact_y(&self.exact, &format!("L{l}.attn.out")), exact_y(&self.exact, &format!("L{l}.mlp.out")));
        for v in [&mut h, &mut a, &mut m] {
            assert_eq!(v.len(), M * H);
            for (row, want) in [(5, 0.003f32), (6, 0.0001)] {
                let r = &mut v[row * H..][..H];
                let size = (r.iter().map(|x| x * x).sum::<f32>() / H as f32).sqrt();
                r.iter_mut().for_each(|x| *x *= want / size);
            }
        }
        (bits(&h), a, m)
    }
}

const LAYERS_JUDGED: [usize; 4] = [0, 3, 31, 51];

/// All tokens' rows, over a few threads.
fn all_tokens(codes: &[u8], scales: &[u8], scale2: f32) -> (Vec<u16>, Within) {
    let vocab = codes.len() / (H / 2);
    let parts: Vec<(Vec<u16>, Within)> = std::thread::scope(|s| {
        let part = |i: usize| (vocab * i / 6, vocab * (i + 1) / 6);
        let run: Vec<_> = (0..6).map(|i| s.spawn(move || {
            let (mut out, mut j) = (Vec::new(), Within::default());
            for t in part(i).0..part(i).1 {
                let (c, sc) = (&codes[t * H / 2..][..H / 2], &scales[t * H / 16..][..H / 16]);
                out.extend(embed_row(c, sc, scale2).into_iter().map(f32_to_bf16));
                if t % 16 == 0 {
                    j.join(gate2_embed(c, sc, scale2));
                }
            }
            (out, j)
        })).collect();
        run.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut j = Within::default();
    let all = parts.into_iter().flat_map(|(v, w)| { j.join(w); v }).collect();
    (all, j)
}

/// Gate 2 on the real numbers. MUSE_PACK and MUSE_EXACT as for `the_kernels`.
#[test]
#[ignore = "needs MUSE_PACK and MUSE_EXACT; no GPU"]
fn gate_2_on_the_real_numbers() {
    let real = Real::open();
    let (mut s, mut p, mut n, mut t) = (Within::default(), Within::default(), Within::default(), std::time::Instant::now());
    for l in LAYERS_JUDGED {
        let ((h, a, m), w) = (real.rows(l), real.norms(l));
        s.join(gate2_start(&h, &w[..H], false));
        for (part, w) in [(&a, &w[H..2 * H]), (&m, &w[3 * H..])] {
            let (add, alone) = gate2_add(&h, part, w);
            p.join(add);
            n.join(alone);
        }
    }
    let (h, _, _) = real.rows(51);
    s.join(gate2_start(&h, &real.last(), true));
    println!("norms: {:.1} s", t.elapsed().as_secs_f32());
    t = std::time::Instant::now();
    let (codes, scales, g) = real.embed();
    let (_, e) = all_tokens(&codes, &scales, g);
    println!("all tokens: {:.1} s", t.elapsed().as_secs_f32());
    for (name, j) in [("start", s), ("add", p), ("add, the norm's part alone", n), ("embed, every 16th token", e)] {
        println!("G5 GATE 2 {name}: {} of {} outside, largest {:.3} of the limit", j.outside, j.n, j.largest);
        assert!(j.outside == 0 && j.largest > 0.0, "{name}: {j:?}");
    }
    println!("G5 GATE 2 RESULT: PASS: norms and embedding");
}

/// The kernels on the GPU, or, without one, the CPU's own values in their place: that rehearses the test, not the kernels.
struct Runs {
    gpu: Option<Gpu>,
}

const LD: usize = H + 24;
/// What an output holds before a launch. A number, and not NaN: `differ` takes every NaN for equal, so a row of NaN that a kernel never wrote would pass.
const UNTOUCHED: u16 = 0x1234;

impl Runs {
    fn start(&self, h: &[u16], w: &[u16], whole: bool, late: bool) -> Vec<u16> {
        let Some(g) = &self.gpu else { return start(h, w, w, whole, Fault::None) };
        let rows = h.len() / H;
        let right = upload(&g.ctx, &words16(&wide(h, H, LD, NAN16)));
        // Late: until the right row arrives, the buffer holds other numbers.
        let from = if late { upload(&g.ctx, &vec![0x3f80_3f00u32; right.to_vec().unwrap().len()]) } else { upload(&g.ctx, &right.to_vec().unwrap()) };
        let (w, x) = (upload(&g.ctx, w), Out::new(g, rows * LD, UNTOUCHED));
        if late {
            g.arrives_late(&from, &right);
        }
        let (hp, wp, xp, ld, whole) = (from.device_ptr(), w.device_ptr(), x.ptr(), LD as i32, whole as i32);
        check_norm(hp, LD, wp, xp, LD);
        g.launch(NORM, (rows as u32, 1), NORM_THREADS, 0, late, &mut args![hp, ld, wp, whole, xp, ld]);
        g.done();
        narrow(&x.read(), H, LD, UNTOUCHED)
    }

    fn add(&self, h: &[u16], a: &[f32], w: &[u16], w2: &[u16], whole2: bool, late: bool) -> (Vec<u16>, Vec<u16>) {
        let Some(g) = &self.gpu else { return add_norm(h, a, w, w2, whole2, Fault::None) };
        let rows = h.len() / H;
        let mut new = Out::new(g, rows * LD, UNTOUCHED);
        let mut host = wide(h, H, LD, UNTOUCHED);
        host.extend([UNTOUCHED; 256]);
        new.buf.copy_from_host(&host).unwrap();
        let right = upload(&g.ctx, &words32(&wide(a, H, LD, f32::NAN)));
        let from = if late { upload(&g.ctx, &vec![1.5f32.to_bits(); rows * LD]) } else { upload(&g.ctx, &right.to_vec().unwrap()) };
        let (w, w2, x) = (upload(&g.ctx, w), upload(&g.ctx, w2), Out::new(g, rows * LD, UNTOUCHED));
        if late {
            g.arrives_late(&from, &right);
        }
        let (hp, ap, wp, w2p, xp, ld, whole2) = (new.ptr(), from.device_ptr(), w.device_ptr(), w2.device_ptr(), x.ptr(), LD as i32, whole2 as i32);
        check_norm_add(hp, LD, ap, LD, wp, w2p, xp, LD);
        g.launch(NORM_ADD, (rows as u32, 1), NORM_THREADS, 0, late, &mut args![hp, ld, ap, ld, wp, w2p, whole2, xp, ld]);
        g.done();
        (narrow(&new.read(), H, LD, UNTOUCHED), narrow(&x.read(), H, LD, UNTOUCHED))
    }
}

fn pick<T: Copy>(v: &[T], from: &[Option<usize>], nan: T) -> Vec<T> {
    from.iter().flat_map(|r| match r {
        Some(r) => v[r * H..][..H].to_vec(),
        None => vec![nan; H],
    }).collect()
}

/// Gate 1 on the GPU. The first failure ends the run.
#[test]
#[ignore = "launches kernels: only inside a take. Needs MUSE_PACK and MUSE_EXACT"]
fn the_kernels() {
    let gpu = Gpu::new();
    println!();
    gpu.late_control();
    judge(&Runs { gpu: Some(gpu) });
}

#[test]
#[ignore = "needs MUSE_PACK and MUSE_EXACT; no GPU"]
fn the_judgement_without_a_gpu() {
    let t = std::time::Instant::now();
    println!("\nREHEARSAL: the CPU stands in for the kernels");
    assert_eq!(differ(&[UNTOUCHED; 3], &[NAN16, 0x7f80, 0]), 3, "a place that no kernel wrote has to count");
    judge(&Runs { gpu: None });
    println!("REHEARSAL: {:.0} s", t.elapsed().as_secs_f32());
}

fn judge(run: &Runs) {
    let (real, mut rng) = (Real::open(), Rng(SEED + 3));
    let zero = |what: &str, n: usize, of: usize| {
        println!("G5 NORM {what}: {n} of {of} differ");
        assert_eq!(n, 0, "{what}");
    };
    for l in LAYERS_JUDGED {
        let ((h, a, m), w) = (real.rows(l), real.norms(l));
        let (w1, w2, w3, w4) = (&w[..H], &w[H..2 * H], &w[2 * H..3 * H], &w[3 * H..]);
        zero(&format!("L{l} start"), differ(&run.start(&h, w1, false, false), &start(&h, w1, w3, false, Fault::None)), M * H);
        let (after, whole) = if l == 51 { (real.last(), true) } else { (real.norms(l + 1)[..H].to_vec(), false) };
        for (part, a, g, g2, whole) in [("attention", &a, w2, w3, false), ("MLP", &m, w4, &after[..], whole)] {
            let (got, want) = (run.add(&h, a, g, g2, whole, false), add_norm(&h, a, g, g2, whole, Fault::None));
            zero(&format!("L{l} add behind {part}, new residual"), differ(&got.0, &want.0), M * H);
            zero(&format!("L{l} add behind {part}, next norm"), differ(&got.1, &want.1), M * H);
        }
    }
    // Rule 3: counts, places, neighbours full of NaN, twice; and an input that arrives late.
    let ((h, a, _), w) = (real.rows(31), real.norms(31));
    let (w1, w2) = (&w[..H], &w[H..2 * H]);
    let (s, (n, x)) = (start(&h, w1, w2, false, Fault::None), add_norm(&h, &a, w1, w2, false, Fault::None));
    let mut runs = 0;
    for rows in COUNTS {
        let mut sets: Vec<Vec<Option<usize>>> = vec![(0..rows).map(|i| Some(i % M)).collect(); 2];
        sets.extend([0, rows / 2, rows - 1].map(|p| (0..rows).map(|i| (i == p).then_some(17)).collect()));
        for from in &sets {
            let late = runs % 5 == 1;
            let got = run.start(&pick(&h, from, NAN16), w1, false, late);
            assert_eq!(differ(&got, &pick(&s, from, NAN16)), 0, "start, {rows} rows, late {late}");
            let (gn, gx) = run.add(&pick(&h, from, NAN16), &pick(&a, from, f32::NAN), w1, w2, false, late);
            assert_eq!(differ(&gn, &pick(&n, from, NAN16)) + differ(&gx, &pick(&x, from, NAN16)), 0, "add, {rows} rows, late {late}");
            runs += 1;
        }
    }
    println!("G5 NORM equal bits in {runs} runs at {} counts, {} of them with a late input", COUNTS.len(), COUNTS.len());
    // Changed inputs must show, and special rows give what the CPU says.
    let shown = [differ(&run.start(&h, w2, false, false), &s), differ(&run.add(&h, &a, w2, w2, false, false).0, &n)];
    let mut moved = h.clone();
    moved.swap(8, 9);
    let moved = differ(&run.start(&moved, w1, false, false), &s);
    println!("G5 NORM the gain of the next norm shows in {shown:?} places, two exchanged values in {moved}");
    assert!(shown.iter().all(|n| *n > 0) && moved > 0);
    let mut sp = h.clone();
    sp[..H].fill(0);
    (sp[H + 5], sp[2 * H + 5], sp[3 * H + 5]) = (0x7f80, 0x7f7f, NAN16);
    let (got, want) = (run.start(&sp, w1, false, false), start(&sp, w1, w2, false, Fault::None));
    assert!(want[..H].iter().all(|b| b & 0x7fff == 0) && want[H..4 * H].iter().all(|b| bf16_to_f32(*b).is_nan()) && want[4 * H..] == s[4 * H..]);
    zero("special rows: zeros, infinity, the largest value, NaN", differ(&got, &want), M * H);

    // The embedding: every token once, in passes of up to 4,096 rows, then a mixed order.
    let (codes, scales, g) = real.embed();
    let (want, _) = all_tokens(&codes, &scales, g);
    let vocab = want.len() / H;
    let on_gpu = run.gpu.as_ref().map(|gpu| (gpu, upload(&gpu.ctx, &codes), upload(&gpu.ctx, &scales)));
    let embed = |tokens: &[u32], late: bool| {
        let Some((gpu, dc, ds)) = &on_gpu else {
            return tokens.iter().flat_map(|t| want[*t as usize * H..][..H].to_vec()).collect();
        };
        let right = upload(&gpu.ctx, tokens);
        let from = if late { upload(&gpu.ctx, &vec![7u32; tokens.len()]) } else { upload(&gpu.ctx, tokens) };
        let x = Out::new(gpu, tokens.len() * LD, UNTOUCHED);
        if late {
            gpu.arrives_late(&from, &right);
        }
        let (t, c, s, xp, ld) = (from.device_ptr(), dc.device_ptr(), ds.device_ptr(), x.ptr(), LD as i32);
        check_embed(t, c, xp, LD);
        gpu.launch(EMBED, (tokens.len() as u32, 1), NORM_THREADS, 0, late, &mut args![t, c, s, g, xp, ld]);
        gpu.done();
        narrow(&x.read(), H, LD, UNTOUCHED)
    };
    let mut wrong = 0;
    for lo in (0..vocab).step_by(4096) {
        let hi = (lo + 4096).min(vocab);
        wrong += differ(&embed(&(lo as u32..hi as u32).collect::<Vec<_>>(), false), &want[lo * H..hi * H]);
    }
    zero(&format!("embedding, all {vocab} tokens"), wrong, want.len());
    for rows in COUNTS {
        let tokens: Vec<u32> = (0..rows).map(|_| rng.below(vocab) as u32).collect();
        let right: Vec<u16> = tokens.iter().flat_map(|t| want[*t as usize * H..][..H].to_vec()).collect();
        assert_eq!(differ(&embed(&tokens, rows % 2 == 0), &right), 0, "embedding, {rows} rows");
    }
    let next = differ(&embed(&[6], false), &want[5 * H..6 * H]);
    println!("G5 NORM embedding: equal bits at {} counts; the next token's row differs in {next} places", COUNTS.len());
    assert!(next > 0);
    if let Some(gpu) = &run.gpu {
        gpu.late_report();
    }
    println!("G5 NORM RESULT: PASS");
}
