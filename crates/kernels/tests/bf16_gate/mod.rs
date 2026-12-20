//! The float64 reference and the precision gates of the BF16 prefill kernel tests (tests/prefill_bf16.rs and
//! tests/hc_prefill_bf16.rs), plus the host emulation of a correct single-accumulator kernel that checks the gate
//! itself on CPU.
#![allow(dead_code)]

pub fn bf(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

pub fn bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

/// y[r][n] = sum_c W[n][c] x[r][c] and s[r][n] = sum_c |W[n][c] x[r][c]|, both [m][rows].
pub fn product_f64(w: &[u16], x: &[u16], rows: usize, k: usize, m: usize) -> (Vec<f64>, Vec<f64>) {
    let wf: Vec<f64> = w.iter().map(|&u| bf(u) as f64).collect();
    let xf: Vec<f64> = x[..m * k].iter().map(|&u| bf(u) as f64).collect();
    let (mut y, mut s) = (vec![0f64; m * rows], vec![0f64; m * rows]);
    for r in 0..m {
        let xr = &xf[r * k..][..k];
        for n in 0..rows {
            let wr = &wf[n * k..][..k];
            let (mut a, mut b) = (0f64, 0f64);
            for c in 0..k {
                let p = wr[c] * xr[c];
                a += p;
                b += p.abs();
            }
            (y[r * rows + n], s[r * rows + n]) = (a, b);
        }
    }
    (y, s)
}

/// The BF16 bits of `y` rounded to nearest, ties to even, directly from float64 (no double rounding).
pub fn bf16_rn_f64(y: f64) -> u16 {
    let sign = if y.is_sign_negative() { 0x8000u16 } else { 0 };
    let a = y.abs();
    let t = ((a as f32).to_bits() >> 16) as u16;
    let (mut best, mut bd) = (t, f64::INFINITY);
    for c in [t.saturating_sub(1), t, t + 1] {
        let d = (bf(c) as f64 - a).abs();
        if d < bd || (d == bd && c % 2 == 0) {
            (best, bd) = (c, d);
        }
    }
    best | sign
}

/// The FP32 accumulation error bound for a K-term sum with scale s: 2 (K + 64) 2^-24 s.
pub fn acc_bound(k: usize, s: f64) -> f64 {
    2.0 * (k as f64 + 64.0) * 2f64.powi(-24) * s
}

/// True when BF16 values a and b are equal or one BF16 step apart (signed zeros equal).
pub fn within_one_step(a: u16, b: u16) -> bool {
    (ord(a) - ord(b)).abs() <= 1
}

/// The position of a BF16 value on the real line, in BF16 steps (±0 at 0).
pub fn ord(u: u16) -> i32 {
    let mag = (u & 0x7fff) as i32;
    if u & 0x8000 != 0 { -mag } else { mag }
}

/// The value of the BF16 at position `o` (as `ord`).
pub fn ord_value(o: i32) -> f64 {
    let u = if o < 0 { 0x8000 | (-o) as u16 } else { o as u16 };
    bf(u) as f64
}

/// The prefill gate (an earlier 1-ulp gate failed on heavily cancelling outputs, |y| <= 3e-5 sum|w x|, where a
/// single FP32 accumulator over K errs by up to a few FP32 ulps of sum|w x|, several BF16 steps of a tiny output):
///   G1  |g - y| <= |y| / 256 + 1e-4 rms(y) on every output (the base tolerance);
///   G2  the interval of values that round to g lies within the FP32 accumulation bound 2 (K + 64) 2^-24 s of y;
///   G3  every output with |y| >= 1e-3 s is bf16_rn(y) or one BF16 step from it (where the bound is far below half a
///       BF16 step, so a larger miss is a defect, not accumulation). G3 covers only those outputs: below 90% of all
///       outputs it cannot discriminate, and the line reports it UNTESTED, not tested.
/// The whole distribution is computed before any assertion. `n` is the output row length, for the report by M tile
/// (128 rows) and N tile (256 columns). Prints the gate line; returns the count more than one step off.
pub fn prefill_gate(what: &str, got: &[u16], y: &[f64], s: &[f64], k: usize, n: usize) -> usize {
    gate_core(what, "prefill gate", "sum|wx|", (0.0, ""), got, y, s, &|i| acc_bound(k, s[i]), n)
}

/// The block_in gate of pf_hc_up (an earlier "within one BF16 step of the host" check failed on a cancelling output,
/// |block_in| = 1.85e-7 sum|terms|, which a correct FP32 kernel misses by 42 BF16 steps): the prefill gate's G1-G3
/// with y = mix, the host's float64 1/HC sum_s sigmoid(g_s) xn_s from the device's g and rrms; s = 1/HC sum_s |sigmoid(g_s)
/// xn_s|; and G2's bound D = 16 2^-24 sxn, sxn = 1/HC sum_s |xn_s|. D covers a correct FP32 kernel's worst case of about
/// 9 2^-24 sxn: sigmoid in FP32 (__expf to 2 + 1.16|g| ulps, then an add and a divide, scaled by sigmoid (1 - sigmoid)
/// <= 1/4) errs by at most about 5 2^-24 |xn_s| per stream, and the HC fmaf roundings by at most 4 2^-24 sum|xn|; 1/HC is
/// exact. The line reads "mix gate" and "sum|terms|" in place of "prefill gate" and "sum|wx|".
pub fn mix_gate(what: &str, got: &[u16], mix: &[f64], s: &[f64], sxn: &[f64], n: usize) -> usize {
    gate_core(what, "mix gate", "sum|terms|", (0.0, ""), got, mix, s, &|i| 16.0 * 2f64.powi(-24) * sxn[i], n)
}

/// The swiglu gate of the decode experts' h = bf16(silu(g) u): the prefill gate's G1-G3
/// with y = silu(g) u from the host's float64 g and u (K = HIDDEN sums of the expert's gate and up rows with x),
/// s = |silu'(g) u| sum|w_g x| + |silu(g)| sum|w_u x|, and G2's bound D = |silu'(g) u| B_g + |silu(g)| B_u + B_g B_u +
/// 1/2 |u| B_g^2 + 8 2^-24 |y| with B = acc_bound(K, sum|wx|): first order, second order (|silu''| <= 1/2), and the
/// FP32 expf and product roundings. `swiglu_ref` computes y, s and D. The line reads "swiglu gate" and "s_h".
/// G3 also needs |y| >= 2^-96 (found by the CPU emulation test): with the data's x30 outliers g reaches about -90, where
/// FP32 expf(-g) overflows and a correct kernel's silu(g) is -0 while y is a subnormal some BF16 steps from 0; below
/// 2^-96 FP32 carries no relative precision (expf overflow zeroes at most about 3e-37 |u|). G1 and G2 still apply.
pub fn swiglu_gate(what: &str, got: &[u16], y: &[f64], s: &[f64], d: &[f64], n: usize) -> usize {
    gate_core(what, "swiglu gate", "s_h", (2f64.powi(-96), " and |y| >= 2^-96"), got, y, s, &|i| d[i], n)
}

/// Prints how many outputs of a swiglu gate's data take FP32 expf's overflow path (g < -88.72: expf(-g) is +Inf, so a
/// correct kernel's silu(g) is -0), and asserts that h holds no NaN or Inf there. Returns the count.
pub fn overflow_path(what: &str, got: &[u16], g: &[f64]) -> usize {
    let idx: Vec<usize> = (0..g.len()).filter(|&i| g[i] < -88.72).collect();
    let bad = idx.iter().filter(|&&i| got[i] & 0x7f80 == 0x7f80).count();
    let zero = idx.iter().filter(|&&i| got[i] & 0x7fff == 0).count();
    println!("{what}: overflow path: {} outputs with g < -88.72, {zero} of them +-0, {bad} NaN or Inf", idx.len());
    assert!(bad == 0, "{what}: {bad} NaN or Inf outputs on the expf overflow path");
    idx.len()
}

/// (y, s, D) of `swiglu_gate` for one output from the float64 gate and up sums g, u and their sum|wx| sg, su over K.
pub fn swiglu_ref(g: f64, u: f64, sg: f64, su: f64, k: usize) -> (f64, f64, f64) {
    let sig = 1.0 / (1.0 + (-g).exp());
    let (silu, dsilu) = (g * sig, sig * (1.0 + g * (1.0 - sig)));
    let (bg, bu) = (acc_bound(k, sg), acc_bound(k, su));
    let y = silu * u;
    let s = (dsilu * u).abs() * sg + silu.abs() * su;
    let d = (dsilu * u).abs() * bg + silu.abs() * bu + bg * bu + 0.5 * u.abs() * bg * bg + 8.0 * 2f64.powi(-24) * y.abs();
    (y, s, d)
}

/// The fp32 gate of an FP32 K-term sum (the decode experts' down projection): G1
/// |got - y| <= |y| / 256 + 1e-4 rms(y) on every output; G2 |got - y| <= acc_bound(k, s); G3 not applicable (the
/// output is FP32: no BF16 rounding). Prints the line before any assertion; returns the count equal to y rounded to FP32.
pub fn fp32_gate(what: &str, got: &[f32], y: &[f64], s: &[f64], k: usize) -> usize {
    assert_eq!(got.len(), y.len(), "{what}: output count");
    let rms = (y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64).sqrt();
    let (mut w1, mut w2, mut wulp, mut exact) = (0f64, 0f64, 0f64, 0usize);
    let (mut bad1, mut bad2) = (None, None);
    for i in 0..got.len() {
        let g = got[i] as f64;
        let err = (g - y[i]).abs();
        let t1 = y[i].abs() / 256.0 + 1e-4 * rms;
        w1 = w1.max(err / t1);
        if (err > t1 || err.is_nan()) && bad1.is_none() {
            bad1 = Some(format!("output {i}: {g:e}, y {}, tolerance {t1:.3e}", y[i]));
        }
        let b = acc_bound(k, s[i]);
        w2 = w2.max(err / b);
        if (err > b || err.is_nan()) && bad2.is_none() {
            bad2 = Some(format!("output {i}: {g:e}, y {}, |got - y| {err:.3e}, accumulation bound {b:.3e}", y[i]));
        }
        if s[i] > 0.0 {
            wulp = wulp.max(err / 2f64.powi(s[i].log2().floor() as i32 - 23));
        }
        if got[i] == y[i] as f32 {
            exact += 1;
        }
    }
    println!(
        "{what}: fp32 gate: {} outputs; G1 worst error / tolerance {w1:.3}; G2 worst distance / accumulation bound {w2:.3}; \
         G3 not applicable (FP32 output); {exact} equal to fl32(y); worst distance {wulp:.2} FP32 ulps of sum|wx|",
        got.len()
    );
    assert!(bad1.is_none(), "{what} G1: {}", bad1.unwrap_or_default());
    assert!(bad2.is_none(), "{what} G2: {}", bad2.unwrap_or_default());
    exact
}

/// The combined-output check: with routed and shared weights both nonzero, every
/// out_both equals a + b within the FP32 addition rounding, |out_both - (a + b)| <= 4 2^-24 (|a| + |b|), where a is the
/// routed-only run's output (shared weight 0) and b the shared-only run's (routed weights 0, the same shared weight),
/// on the same inputs. Prints the line before asserting; returns the count with out_both == fl32(a + b).
pub fn combined_check(what: &str, both: &[f32], a: &[f32], b: &[f32]) -> usize {
    assert!(both.len() == a.len() && a.len() == b.len(), "{what}: output count");
    let (mut worst, mut exact, mut bad) = (0f64, 0usize, None);
    for i in 0..both.len() {
        let (o, av, bv) = (both[i] as f64, a[i] as f64, b[i] as f64);
        let err = (o - (av + bv)).abs();
        let bound = 4.0 * 2f64.powi(-24) * (av.abs() + bv.abs());
        if bound > 0.0 {
            worst = worst.max(err / bound);
        }
        if (err > bound || err.is_nan()) && bad.is_none() {
            bad = Some(format!("output {i}: {o:e}, a {av:e}, b {bv:e}, |out - (a + b)| {err:.3e}, bound {bound:.3e}"));
        }
        if both[i] == a[i] + b[i] {
            exact += 1;
        }
    }
    println!("{what}: combined: {} outputs; worst |out - (a + b)| / bound {worst:.3}; {exact} equal to fl32(a + b)", both.len());
    assert!(bad.is_none(), "{what} combined: {}", bad.unwrap_or_default());
    exact
}

/// `floor` = (f, text): with f > 0 (the swiglu gate), G3 also needs |y| >= f, the line names the clause (text) and
/// counts the outputs under the floor and the NaN or Inf outputs, and any NaN or Inf output fails (
/// the expf overflow path must give +-0, never NaN). With f = 0 (prefill, mix) the line and checks are unchanged.
fn gate_core(
    what: &str,
    kind: &str,
    sl: &str,
    floor: (f64, &str),
    got: &[u16],
    y: &[f64],
    s: &[f64],
    bound: &dyn Fn(usize) -> f64,
    n: usize,
) -> usize {
    assert_eq!(got.len(), y.len(), "{what}: output count");
    let (fl, ftext) = floor;
    let under = if fl > 0.0 { y.iter().filter(|v| v.abs() < fl).count() } else { 0 };
    let nonfinite = got.iter().filter(|&&u| u & 0x7f80 == 0x7f80).count();
    let fclause = if fl > 0.0 { format!("{ftext} ({under} under the floor, {nonfinite} NaN or Inf)") } else { String::new() };
    let rms = (y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64).sqrt();
    let (mut w1, mut w2, mut wulp) = (0f64, 0f64, 0f64);
    let (mut exact, mut one, mut more, mut most, mut g3n) = (0usize, 0usize, 0usize, 0i32, 0usize);
    let (mut bad1, mut bad2, mut bad3) = (None, None, None);
    let mut by_m = vec![0usize; (got.len() / n).div_ceil(128)];
    let mut by_n = vec![0usize; n.div_ceil(256)];
    for i in 0..got.len() {
        let (g, r) = (got[i], bf16_rn_f64(y[i]));
        let gv = bf(g) as f64;
        let err = (gv - y[i]).abs();
        // G1
        let t1 = y[i].abs() / 256.0 + 1e-4 * rms;
        w1 = w1.max(err / t1);
        if err > t1 && bad1.is_none() {
            bad1 = Some(format!("output {i}: {gv:e} (0x{g:04x}), y {}, tolerance {t1:.3e}", y[i]));
        }
        // G2: the interval [lo, hi] of values that round to g
        let o = ord(g);
        let (lo, hi) = ((ord_value(o - 1) + gv) / 2.0, (ord_value(o + 1) + gv) / 2.0);
        let dist = if y[i] < lo { lo - y[i] } else if y[i] > hi { y[i] - hi } else { 0.0 };
        let b = bound(i);
        w2 = w2.max(dist / b);
        if dist > b && bad2.is_none() {
            bad2 = Some(format!("output {i}: {gv:e} (0x{g:04x}), y {}, distance {dist:.3e}, accumulation bound {b:.3e}", y[i]));
        }
        // steps and G3
        let steps = (ord(g) - ord(r)).abs();
        // the error beyond BF16 rounding (G2's distance), in FP32 ulps of sum|wx|
        if s[i] > 0.0 {
            wulp = wulp.max(dist / 2f64.powi(s[i].log2().floor() as i32 - 23));
        }
        if y[i].abs() >= 1e-3 * s[i] && y[i].abs() >= fl {
            g3n += 1;
            if steps > 1 && bad3.is_none() {
                bad3 = Some(format!(
                    "output {i}: {gv:e} (0x{g:04x}), bf16_rn(y) 0x{r:04x}, y {}, |y| / s {:.2e}, {steps} steps",
                    y[i],
                    y[i].abs() / s[i]
                ));
            }
        }
        match steps {
            0 => exact += 1,
            1 => one += 1,
            _ => {
                more += 1;
                most = most.max(steps);
                by_m[i / n / 128] += 1;
                by_n[i % n / 256] += 1;
            }
        }
    }
    let cov = 100.0 * g3n as f64 / got.len() as f64;
    println!(
        "{what}: {kind}: {} outputs; G1 worst error / tolerance {w1:.3}; G2 worst distance / accumulation bound {w2:.3}; \
         G3 coverage {cov:.1}% ({}), {g3n} outputs with |y| >= 1e-3 {sl}{fclause}, {} more than one BF16 step; {exact} exact, {one} one step, \
         {more} more than one step (most {most}); worst distance beyond rounding {wulp:.2} FP32 ulps of {sl}; more than one step by M tile {by_m:?} by N tile {by_n:?}",
        got.len(),
        if cov >= 90.0 { "tested" } else { "UNTESTED: below 90%" },
        if bad3.is_some() { "some" } else { "none" }
    );
    if fl > 0.0 {
        assert!(nonfinite == 0, "{what}: {nonfinite} NaN or Inf outputs (first at {})", got.iter().position(|&u| u & 0x7f80 == 0x7f80).unwrap_or(0));
    }
    assert!(bad1.is_none(), "{what} G1: {}", bad1.unwrap_or_default());
    assert!(bad2.is_none(), "{what} G2: {}", bad2.unwrap_or_default());
    assert!(bad3.is_none(), "{what} G3: {}", bad3.unwrap_or_default());
    more
}

/// A correct single-accumulator kernel on the host: each output is one FP32 accumulator over the full K in input
/// order (each BF16 x BF16 product is exact in FP32; each addition rounds), times the row scale if any, rounded to
/// BF16. [m][rows].
pub fn emulate_f32_sequential(w: &[u16], x: &[u16], rows: usize, k: usize, m: usize, rs: Option<&[f32]>) -> Vec<u16> {
    let wf: Vec<f32> = w.iter().map(|&u| bf(u)).collect();
    let xf: Vec<f32> = x[..m * k].iter().map(|&u| bf(u)).collect();
    let mut out = vec![0u16; m * rows];
    for r in 0..m {
        let xr = &xf[r * k..][..k];
        for n in 0..rows {
            let wr = &wf[n * k..][..k];
            let mut acc = 0f32;
            for c in 0..k {
                acc += wr[c] * xr[c];
            }
            out[r * rows + n] = bf16_bits(rs.map_or(acc, |rs| acc * rs[n]));
        }
    }
    out
}
