//! Desk read (CPU only): which element gives the swiglu gate's report-only "worst distance
//! beyond rounding ... FP32 ulps of s_h", and its value over outputs with |y| >= 2^-96 (above the G3 floor) and over the
//! G3-eligible outputs. Runs the CPU emulation of a correct kernel on moe_bf16.rs's own data (same Rng, seed and draw
//! order; the planted overflow rows included); the device lines gave the same figures as the emulation
//! (68490.05 / 126503.19 / 101168.16). Not a gate; prints only.
#[path = "../../kernels/tests/bf16_gate/mod.rs"]
mod bf16_gate;
use bf16_gate::*;

use dgx_moe::{HIDDEN, INTER, TOP_K};

const R: usize = 64;
const NE: usize = 16;
const PLANT: [(usize, usize); 4] = [(3, 0), (77, 13), (200, 40), (401, 63)];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn u(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f32 {
        ((-2.0 * self.u().ln()).sqrt() * (2.0 * std::f64::consts::PI * self.u()).cos()) as f32
    }
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|i| bf16_bits(self.normal() * scale * if i % 997 == 0 { 30.0 } else { 1.0 })).collect()
    }
}

struct Exp {
    g: Vec<u16>,
    u: Vec<u16>,
    _d: Vec<u16>,
}

fn expert(rng: &mut Rng) -> Exp {
    Exp { g: rng.bf16s(INTER * HIDDEN, 0.03), u: rng.bf16s(INTER * HIDDEN, 0.03), _d: rng.bf16s(HIDDEN * INTER, 0.03) }
}

/// moe_bf16.rs's data() up to the routed experts (the later draws do not touch x, shared or routed).
fn data() -> (Vec<u16>, Exp, Vec<Exp>, Vec<i32>) {
    let mut rng = Rng(51);
    let x = rng.bf16s(R * HIDDEN, 1.0);
    let mut shared = expert(&mut rng);
    for (i, r) in PLANT {
        for c in 0..HIDDEN {
            shared.g[i * HIDDEN + c] = bf16_bits(if bf(x[r * HIDDEN + c]) > 0.0 { -0.08 } else { 0.08 });
        }
    }
    let routed: Vec<Exp> = (0..NE).map(|_| expert(&mut rng)).collect();
    let ids = (0..R).flat_map(|r| (0..TOP_K).map(move |k| ((r * 3 + k) % NE) as i32)).collect();
    (x, shared, routed, ids)
}

#[test]
#[ignore = "CPU desk read: run on its own"]
fn worst_distance_beyond_rounding_by_element() {
    let (x, shared, routed, ids) = data();
    let xf: Vec<f64> = x.iter().map(|&u| bf(u) as f64).collect();
    let xb: Vec<f32> = x.iter().map(|&u| bf(u)).collect();
    let sm: Vec<(usize, &Exp)> = (0..R).map(|r| (r, &shared)).collect();
    let rm: Vec<(usize, &Exp)> = (0..R * TOP_K).map(|i| (i / TOP_K, &routed[ids[i] as usize])).collect();
    for (what, members, q) in [("shared h", &sm, 4usize), ("t16 routed h", &rm, 1)] {
        // (wulp, member, i, y, s, g, u, got, rn, dist)
        let mut all = Vec::new();
        for (mi, &(r, e)) in members.iter().enumerate() {
            let (xr, xbr) = (&xf[r * HIDDEN..][..HIDDEN], &xb[r * HIDDEN..][..HIDDEN]);
            for i in 0..INTER {
                let (gw, uw) = (&e.g[i * HIDDEN..][..HIDDEN], &e.u[i * HIDDEN..][..HIDDEN]);
                let (mut g, mut sg, mut u, mut su) = (0f64, 0f64, 0f64, 0f64);
                for c in 0..HIDDEN {
                    let (a, b) = (bf(gw[c]) as f64 * xr[c], bf(uw[c]) as f64 * xr[c]);
                    (g, sg, u, su) = (g + a, sg + a.abs(), u + b, su + b.abs());
                }
                let (y, s, _) = swiglu_ref(g, u, sg, su, HIDDEN);
                // the emulated kernel (moe_bf16.rs h_emulated)
                let sum = |w: &[u16]| {
                    let mut v = 0f32;
                    for qq in 0..q {
                        let mut acc = 0f32;
                        for c in qq * HIDDEN / q..(qq + 1) * HIDDEN / q {
                            acc += bf(w[c]) * xbr[c];
                        }
                        v = if qq == 0 { acc } else { v + acc };
                    }
                    v
                };
                let (gv, uv) = (sum(gw), sum(uw));
                let got = bf16_bits(gv / (1.0 + (-gv).exp()) * uv);
                let gvv = bf(got) as f64;
                let o = ord(got);
                let (lo, hi) = ((ord_value(o - 1) + gvv) / 2.0, (ord_value(o + 1) + gvv) / 2.0);
                let dist = if y < lo { lo - y } else if y > hi { y - hi } else { 0.0 };
                let wulp = if s > 0.0 { dist / 2f64.powi(s.log2().floor() as i32 - 23) } else { 0.0 };
                all.push((wulp, mi, i, y, s, g, u, got, bf16_rn_f64(y), dist));
            }
        }
        let floor = 2f64.powi(-96);
        let pr = |tag: &str, v: Option<&(f64, usize, usize, f64, f64, f64, f64, u16, u16, f64)>| match v {
            Some(&(w, mi, i, y, s, g, u, got, rn, dist)) => println!(
                "{what} {tag}: {w:.2} FP32 ulps of s_h at member {mi} (row {}) output {i}: y {y:.3e}, s_h {s:.3e}, |y|/s_h {:.2e}, g {g:.2}, u {u:.3e}, got 0x{got:04x}, bf16_rn(y) 0x{rn:04x}, distance {dist:.3e}",
                members[mi].0,
                y.abs() / s
            ),
            None => println!("{what} {tag}: none"),
        };
        let mx = |f: &dyn Fn(&(f64, usize, usize, f64, f64, f64, f64, u16, u16, f64)) -> bool| {
            all.iter().filter(|t| f(t)).max_by(|a, b| a.0.total_cmp(&b.0))
        };
        pr("worst, all outputs", mx(&|_| true));
        pr("worst, |y| >= 2^-96", mx(&|t| t.3.abs() >= floor));
        pr("worst, G3-eligible (|y| >= 1e-3 s_h and >= 2^-96)", mx(&|t| t.3.abs() >= floor && t.3.abs() >= 1e-3 * t.4));
        let n_big = all.iter().filter(|t| t.0 > 2.0).count();
        let n_big_above = all.iter().filter(|t| t.0 > 2.0 && t.3.abs() >= floor).count();
        println!("{what}: {} outputs; {n_big} beyond 2 FP32 ulps of s_h, {n_big_above} of them with |y| >= 2^-96", all.len());
    }
}
