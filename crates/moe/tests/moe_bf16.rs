//! The bf16 dense mode's decode experts, `moe_experts_w16` (NVFP4 routed, T16 shared) and
//! `moe_experts_t16` (T16 routed and shared: the MTP head's on nvidia Qwen4), with their 64-row instances and
//! `moe_pack_bf16`. Synthetic data, no checkpoint or fixture: x [64][HIDDEN], one BF16 shared expert, 16 BF16 routed
//! experts and 16 random NVFP4 experts (finite block scales). Checks (gates in crates/kernels/tests/bf16_gate,
//! defined there):
//! - pack: `moe_pack_bf16` output equal byte for byte to the host's T16 layout;
//! - h = bf16(silu(g) u) of the shared expert (and of every T16 routed member) under the swiglu gate, from the device's
//!   h (MoeScratch::read_hbuf);
//! - the down projection under the fp32 gate: the shared expert isolated (routed weights 0, shared weight 1, so out is
//!   its part exactly), a T16 routed expert isolated (shared weight 0, routed weights one-hot on rank 0), against the
//!   float64 sum of the device's h and the down weight;
//! - combined output: with both weights nonzero, out = routed-only + shared-only within 4 2^-24 (|a| + |b|);
//! - `moe_experts_w16`'s routed outputs equal to `moe_experts`'s (same NVFP4 experts and plan, shared weight 0);
//! - rows bit-identical for M in 1, 5, 16, 17, 32, 33, 48 to the 64-row launch's, each M on the instance the engine
//!   picks (`experts_for`: 32-row for M <= 32), so the 64-row launch's gate results carry to the 32-row instances;
//! - the shared units' expf overflow path: 4 planted outputs with g < -88.72 (a gate row opposite in sign to one x row),
//!   at least 4 on the shared h overflow-path line, none NaN or Inf.
//! On CPU, `emulation_of_a_correct_kernel_passes_the_gates` runs a correct FP32 kernel's h, down and combine, in the
//! kernels' order, through the same swiglu, fp32 and combined checks.
#[path = "../../kernels/tests/bf16_gate/mod.rs"]
mod bf16_gate;
use bf16_gate::*;

use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Function, Module, Stream};
use dgx_moe::{EXPERT_BYTES, HIDDEN, INTER, MoeKernels, MoeKernels16, MoeScratch, Plan, SHARED_BYTES, SHARED_ITEM, SHARED16_BYTES, TOP_K};

const R: usize = 64;
const NE: usize = 16;
const MS: [usize; 7] = [1, 5, 16, 17, 32, 33, 48];
/// (shared gate row, x row) pairs planted on the expf overflow path.
const PLANT: [(usize, usize); 4] = [(3, 0), (77, 13), (200, 40), (401, 63)];

// --- data ---------------------------------------------------------------------------------------------------------

/// xorshift64*, standard normal by Box-Muller (as tests/dense_bf16.rs).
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

/// One expert's BF16 weights: gate [INTER][HIDDEN], up [INTER][HIDDEN], down [HIDDEN][INTER].
struct Exp {
    g: Vec<u16>,
    u: Vec<u16>,
    d: Vec<u16>,
}

struct Data {
    x: Vec<u16>,
    shared: Exp,
    routed: Vec<Exp>,
    /// NE NVFP4 experts in the T4 layout (random codes, block scales E4M3 in [0x20, 0x30)), and their scale-2 table.
    nvfp4: Vec<u8>,
    s2: Vec<f32>,
    ids: Vec<i32>,
    w: Vec<f32>,
    sw: Vec<f32>,
}

fn expert(rng: &mut Rng) -> Exp {
    Exp { g: rng.bf16s(INTER * HIDDEN, 0.03), u: rng.bf16s(INTER * HIDDEN, 0.03), d: rng.bf16s(HIDDEN * INTER, 0.03) }
}

fn data() -> Data {
    let mut rng = Rng(51);
    let x = rng.bf16s(R * HIDDEN, 1.0);
    let mut shared = expert(&mut rng);
    // The shared units' expf overflow path (h is +-0 there, never NaN): gate row i set to -0.08
    // sign(x row r) gives g = -0.08 sum|x_r| (about -131 on Qwen4, -164 on Qwen3.8) for row r; other rows stay O(4).
    for (i, r) in PLANT {
        for c in 0..HIDDEN {
            shared.g[i * HIDDEN + c] = bf16_bits(if bf(x[r * HIDDEN + c]) > 0.0 { -0.08 } else { 0.08 });
        }
    }
    let routed: Vec<Exp> = (0..NE).map(|_| expert(&mut rng)).collect();
    let mut nvfp4 = vec![0u8; NE * EXPERT_BYTES];
    for (i, b) in nvfp4.iter_mut().enumerate() {
        let v = rng.next() >> 32;
        *b = if i % 2304 < 2048 { v as u8 } else { 0x20 + (v % 16) as u8 };
    }
    let s2 = (0..NE * 3).map(|_| 0.02 + 0.01 * rng.u() as f32).collect();
    let ids = (0..R).flat_map(|r| (0..TOP_K).map(move |k| ((r * 3 + k) % NE) as i32)).collect();
    let w = (0..R * TOP_K).map(|_| 0.05 + 0.2 * rng.u() as f32).collect();
    let sw = (0..R).map(|_| 0.2 + 0.6 * rng.u() as f32).collect();
    Data { x, shared, routed, nvfp4, s2, ids, w, sw }
}

/// The host's T16 layout of one expert (kernels/moe.cu moe_pack_bf16): gate-up then down ([`dgx_moe::host_t16`],
/// which the bf16 pack check shares).
fn host_t16(e: &Exp) -> Vec<u8> {
    dgx_moe::host_t16(&e.g, &e.u, &e.d)
}

// --- host reference -----------------------------------------------------------------------------------------------

fn xf(d: &Data) -> Vec<f64> {
    d.x.iter().map(|&u| bf(u) as f64).collect()
}

/// (g, sum|w_g x|, u, sum|w_u x|) of expert row i for input row r.
fn gu(e: &Exp, x: &[f64], r: usize, i: usize) -> (f64, f64, f64, f64) {
    let xr = &x[r * HIDDEN..][..HIDDEN];
    let (gw, uw) = (&e.g[i * HIDDEN..][..HIDDEN], &e.u[i * HIDDEN..][..HIDDEN]);
    let (mut g, mut sg, mut u, mut su) = (0f64, 0f64, 0f64, 0f64);
    for c in 0..HIDDEN {
        let (a, b) = (bf(gw[c]) as f64 * xr[c], bf(uw[c]) as f64 * xr[c]);
        (g, sg, u, su) = (g + a, sg + a.abs(), u + b, su + b.abs());
    }
    (g, sg, u, su)
}

/// The swiglu gate's (y, s, D) and the float64 g for members (row, expert) in order, INTER outputs each.
fn h_ref(members: &[(usize, &Exp)], x: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = members.len() * INTER;
    let (mut y, mut s, mut dd, mut gs) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for &(r, e) in members {
        for i in 0..INTER {
            let (g, sg, u, su) = gu(e, x, r, i);
            let (a, b, c) = swiglu_ref(g, u, sg, su, HIDDEN);
            y.push(a);
            s.push(b);
            dd.push(c);
            gs.push(g);
        }
    }
    (y, s, dd, gs)
}

/// The swiglu gate and the overflow-path check of one h; returns the overflow-path count.
fn h_checks(what: &str, got: &[u16], members: &[(usize, &Exp)], x: &[f64]) -> usize {
    let (y, s, d, g) = h_ref(members, x);
    swiglu_gate(what, got, &y, &s, &d, INTER);
    overflow_path(what, got, &g)
}

/// The shared h checks: as h_checks, and the planted outputs on the overflow path.
fn shared_h_checks(what: &str, got: &[u16], members: &[(usize, &Exp)], x: &[f64]) {
    let n = h_checks(what, got, members, x);
    assert!(n >= PLANT.len(), "{what}: {n} outputs on the overflow path, fewer than the {} planted", PLANT.len());
}

/// The fp32 gate's (y, s): out[n] = sum_c h[c] down[n][c] for each h row and its expert, in order.
fn down_ref(hs: &[(&[u16], &Exp)]) -> (Vec<f64>, Vec<f64>) {
    let (mut y, mut s) = (Vec::new(), Vec::new());
    for &(h, e) in hs {
        let hf: Vec<f64> = h.iter().map(|&u| bf(u) as f64).collect();
        for n in 0..HIDDEN {
            let dr = &e.d[n * INTER..][..INTER];
            let (mut a, mut b) = (0f64, 0f64);
            for c in 0..INTER {
                let p = bf(dr[c]) as f64 * hf[c];
                a += p;
                b += p.abs();
            }
            y.push(a);
            s.push(b);
        }
    }
    (y, s)
}

// --- GPU ----------------------------------------------------------------------------------------------------------

struct Gpu {
    ctx: Arc<Context>,
    stream: Stream,
    k: MoeKernels,
    k16: MoeKernels16,
}

fn gpu() -> Gpu {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let (k, k16) = (MoeKernels::load(&module).unwrap(), MoeKernels16::load(&module).unwrap());
    let stream = Stream::new(&ctx).unwrap();
    Gpu { ctx, stream, k, k16 }
}

fn upload<T: Copy>(ctx: &Arc<Context>, v: &[T]) -> DeviceBuffer<T> {
    let mut b = DeviceBuffer::alloc(ctx, v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}

/// Packs `e` with moe_pack_bf16 into `dst` at byte `at`.
fn pack(g: &Gpu, e: &Exp, dst: &DeviceBuffer<u8>, at: usize) {
    let (gd, ud, dd) = (upload(&g.ctx, &e.g), upload(&g.ctx, &e.u), upload(&g.ctx, &e.d));
    unsafe { g.k16.pack_expert(&g.stream, dst.device_ptr() + at as u64, gd.device_ptr(), ud.device_ptr(), dd.device_ptr()).unwrap() };
    g.stream.synchronize().unwrap();
}

/// Weights of one launch: kernel (None: the FP8 `moe_experts`), routed experts, s2 (0: none), shared expert.
struct W<'a> {
    f: Option<&'a Function>,
    we: u64,
    s2: u64,
    ws: u64,
}

/// One launch on the first `rows` rows with routing `ids`, `w`, `sw`: (out [rows][HIDDEN], hbuf, plan).
fn run(g: &Gpu, s: &MoeScratch, x: &DeviceBuffer<u16>, wt: &W, ids: &[i32], w: &[f32], sw: &[f32], rows: usize) -> (Vec<f32>, Vec<u16>, Plan) {
    let (idd, wd, swd) = (upload(&g.ctx, &ids[..rows * TOP_K]), upload(&g.ctx, &w[..rows * TOP_K]), upload(&g.ctx, &sw[..rows]));
    unsafe {
        s.plan_from_topk(&g.stream, &g.k, idd.device_ptr(), wd.device_ptr(), swd.device_ptr(), rows, false).unwrap();
        match wt.f {
            Some(f) => s.experts_with(&g.stream, &g.k, f, wt.we, wt.s2, wt.ws, x.device_ptr(), rows, false).unwrap(),
            None => s.experts_raw(&g.stream, &g.k, wt.we, wt.s2, wt.ws, x.device_ptr(), rows, false).unwrap(),
        }
    }
    g.stream.synchronize().unwrap();
    let mut out = vec![0f32; rows * HIDDEN];
    s.out.copy_to_host(&mut out).unwrap();
    (out, s.read_hbuf().unwrap(), s.read_plan().unwrap())
}

fn rows_identical(got: &[f32], want: &[f32], what: &str) {
    let diff = got.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits());
    assert!(diff.is_none(), "{what}: output {} differs: {} vs {}", diff.unwrap(), got[diff.unwrap()], want[diff.unwrap()]);
}

/// The hbuf rows (and experts) of the members of `plan` with the given rank (None: every routed member), routed only.
fn routed_members<'a>(plan: &Plan, routed: &'a [Exp], rank: Option<i32>) -> Vec<(usize, usize, &'a Exp)> {
    let mut v = Vec::new();
    for &(e, start, count) in &plan.items[1..] {
        for m in start..start + count {
            let (row, rk) = plan.members[m];
            if rank.map_or(true, |k| k == rk) {
                v.push((m, row as usize, &routed[e as usize]));
            }
        }
    }
    v.sort_by_key(|&(_, row, _)| row);
    v
}

/// The shared expert's h gate and isolated down gate (routed weights 0, shared weight 1), for the kernel `wt`.
fn shared_checks(g: &Gpu, s: &MoeScratch, xd: &DeviceBuffer<u16>, d: &Data, x: &[f64], wt: &W, what: &str) {
    let (out, hb, plan) = run(g, s, xd, wt, &d.ids, &vec![0.0; R * TOP_K], &vec![1.0; R], R);
    assert_eq!(plan.items[0], (SHARED_ITEM, 0, R), "{what}: the shared item");
    let members: Vec<(usize, &Exp)> = (0..R).map(|r| (r, &d.shared)).collect();
    shared_h_checks(&format!("{what} shared h"), &hb[..R * INTER], &members, x);
    let hs: Vec<(&[u16], &Exp)> = (0..R).map(|r| (&hb[r * INTER..][..INTER], &d.shared)).collect();
    let (yd, sd) = down_ref(&hs);
    fp32_gate(&format!("{what} shared down"), &out, &yd, &sd, INTER);
}

/// The combined-output check on the 64-row instance, and row invariance: each M runs on the instance `pick(M)` selects
/// (32-row for M <= 32), so bit-identity carries every gate result of the 64-row launch to the 32-row instance.
fn combined_and_rows<'a>(g: &Gpu, s: &MoeScratch, xd: &DeviceBuffer<u16>, d: &Data, pick: &dyn Fn(usize) -> W<'a>, what: &str) -> Vec<f32> {
    let wt = &pick(R);
    let (a, _, _) = run(g, s, xd, wt, &d.ids, &d.w, &vec![0.0; R], R);
    let (b, _, _) = run(g, s, xd, wt, &d.ids, &vec![0.0; R * TOP_K], &d.sw, R);
    let (both, _, _) = run(g, s, xd, wt, &d.ids, &d.w, &d.sw, R);
    combined_check(what, &both, &a, &b);
    for m in MS {
        let (o, _, _) = run(g, s, xd, &pick(m), &d.ids, &d.w, &d.sw, m);
        rows_identical(&o, &both[..m * HIDDEN], &format!("{what} M={m} vs M={R}"));
    }
    println!("{what}: rows bit-identical for M in {MS:?}");
    a
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn moe_experts_w16_matches_the_host() {
    let what = "moe_experts_w16";
    let (d, g) = (data(), gpu());
    let x = xf(&d);
    let s = MoeScratch::new(&g.ctx, R).unwrap();
    let xd = upload(&g.ctx, &d.x);
    let ws = DeviceBuffer::<u8>::alloc(&g.ctx, SHARED16_BYTES).unwrap();
    pack(&g, &d.shared, &ws, 0);
    assert!(ws.to_vec().unwrap() == host_t16(&d.shared), "{what}: moe_pack_bf16 differs from the host's T16 layout");
    println!("{what}: pack {SHARED16_BYTES} bytes equal to the host's T16 layout");
    let (we, s2) = (upload(&g.ctx, &d.nvfp4), upload(&g.ctx, &d.s2));
    let mut ws8 = DeviceBuffer::<u8>::alloc(&g.ctx, SHARED_BYTES).unwrap();
    ws8.memset_u8(0).unwrap();
    let pick = |rows: usize| W { f: Some(g.k16.experts_for(false, rows)), we: we.device_ptr(), s2: s2.device_ptr(), ws: ws.device_ptr() };
    shared_checks(&g, &s, &xd, &d, &x, &pick(R), what);
    // Routed outputs: equal to moe_experts's with the same NVFP4 experts and plan (shared weight 0; its FP8 shared
    // expert is all zeros).
    let fp8 = W { f: None, we: we.device_ptr(), s2: s2.device_ptr(), ws: ws8.device_ptr() };
    let zero = vec![0.0; R];
    let mut checked = Vec::new();
    for m in MS.into_iter().chain([R]) {
        let (o16, _, _) = run(&g, &s, &xd, &pick(m), &d.ids, &d.w, &zero, m);
        let (o8, _, _) = run(&g, &s, &xd, &fp8, &d.ids, &d.w, &zero, m);
        let bad = o16.iter().zip(&o8).position(|(a, b)| a != b);
        assert!(bad.is_none(), "{what} M={m}: routed output {} is {}, moe_experts {}", bad.unwrap(), o16[bad.unwrap()], o8[bad.unwrap()]);
        checked.push(m);
    }
    println!("{what}: routed outputs equal to moe_experts's (shared weight 0) for M in {checked:?}");
    combined_and_rows(&g, &s, &xd, &d, &pick, what);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn moe_experts_t16_matches_the_host() {
    let what = "moe_experts_t16";
    let (d, g) = (data(), gpu());
    let x = xf(&d);
    let s = MoeScratch::new(&g.ctx, R).unwrap();
    let xd = upload(&g.ctx, &d.x);
    let ws = DeviceBuffer::<u8>::alloc(&g.ctx, SHARED16_BYTES).unwrap();
    pack(&g, &d.shared, &ws, 0);
    let we = DeviceBuffer::<u8>::alloc(&g.ctx, NE * SHARED16_BYTES).unwrap();
    for (i, e) in d.routed.iter().enumerate() {
        pack(&g, e, &we, i * SHARED16_BYTES);
    }
    let packed = we.to_vec().unwrap();
    for (i, e) in d.routed.iter().enumerate() {
        assert!(packed[i * SHARED16_BYTES..][..SHARED16_BYTES] == host_t16(e)[..], "{what}: expert {i}'s T16 pack differs from the host's");
    }
    println!("{what}: pack {} bytes ({NE} routed experts) equal to the host's T16 layout", NE * SHARED16_BYTES);
    let pick = |rows: usize| W { f: Some(g.k16.experts_for(true, rows)), we: we.device_ptr(), s2: 0, ws: ws.device_ptr() };
    shared_checks(&g, &s, &xd, &d, &x, &pick(R), what);
    // Routed: one-hot weights on rank 0, shared weight 0: out is the rank-0 expert's part exactly.
    let onehot: Vec<f32> = (0..R * TOP_K).map(|i| if i % TOP_K == 0 { 1.0 } else { 0.0 }).collect();
    let (out, hb, plan) = run(&g, &s, &xd, &pick(R), &d.ids, &onehot, &vec![0.0; R], R);
    let all = routed_members(&plan, &d.routed, None);
    assert_eq!(all.len(), R * TOP_K, "{what}: routed members");
    let members: Vec<(usize, &Exp)> = all.iter().map(|&(_, r, e)| (r, e)).collect();
    let got: Vec<u16> = all.iter().flat_map(|&(m, _, _)| hb[m * INTER..][..INTER].iter().copied()).collect();
    h_checks(&format!("{what} routed h"), &got, &members, &x);
    let r0 = routed_members(&plan, &d.routed, Some(0));
    assert_eq!(r0.iter().map(|&(_, r, _)| r).collect::<Vec<_>>(), (0..R).collect::<Vec<_>>(), "{what}: one rank-0 member per row");
    let hs: Vec<(&[u16], &Exp)> = r0.iter().map(|&(m, _, e)| (&hb[m * INTER..][..INTER], e)).collect();
    let (yd, sd) = down_ref(&hs);
    fp32_gate(&format!("{what} routed down"), &out, &yd, &sd, INTER);
    combined_and_rows(&g, &s, &xd, &d, &pick, what);
}

// --- the "a correct kernel passes" dry (CPU only) -----------------------------------------------------------------

/// A correct FP32 kernel's h for (row, expert) members: gate and up as FP32 sums over HIDDEN, in 4 K quarters summed
/// in order (`quarters`, the shared expert's units) or one accumulator (routed units); then gv / (1 + expf(-gv)) * uv
/// in FP32 (scale 2 = 1), rounded to BF16.
fn h_emulated(members: &[(usize, &Exp)], xb: &[f32], quarters: bool) -> Vec<u16> {
    let mut out = Vec::with_capacity(members.len() * INTER);
    let q = if quarters { 4 } else { 1 };
    for &(r, e) in members {
        let xr = &xb[r * HIDDEN..][..HIDDEN];
        for i in 0..INTER {
            let sum = |w: &[u16]| {
                let mut v = 0f32;
                for qq in 0..q {
                    let mut acc = 0f32;
                    for c in qq * HIDDEN / q..(qq + 1) * HIDDEN / q {
                        acc += bf(w[i * HIDDEN + c]) * xr[c];
                    }
                    v = if qq == 0 { acc } else { v + acc };
                }
                v
            };
            let (gv, uv) = (sum(&e.g), sum(&e.u));
            out.push(bf16_bits(gv / (1.0 + (-gv).exp()) * uv));
        }
    }
    out
}

/// A correct FP32 kernel's down part: one accumulator over INTER per output.
fn down_emulated(h: &[u16], e: &Exp) -> Vec<f32> {
    (0..HIDDEN)
        .map(|n| {
            let mut acc = 0f32;
            for c in 0..INTER {
                acc += bf(e.d[n * INTER + c]) * bf(h[c]);
            }
            acc
        })
        .collect()
}

/// finish_slice's combine: fmaf over the routed ranks in order, then the shared part.
fn combine(parts: &[Vec<f32>], shared: &[f32], w: &[f32], sw: f32) -> Vec<f32> {
    (0..HIDDEN)
        .map(|c| {
            let mut sum = 0f32;
            for (k, p) in parts.iter().enumerate() {
                sum = w[k].mul_add(p[c], sum);
            }
            sw.mul_add(shared[c], sum)
        })
        .collect()
}

/// Precondition for every numeric check: a correct FP32 kernel, emulated in the kernels' order on
/// the tests' own data, passes the swiglu gate (shared h; T16 routed h), the fp32 gate (shared down; routed down) and
/// the combined check. The combine is finish_slice's, the same code in both kernels; its routed parts here are the
/// emulated T16 experts'. CPU only: needs no GPU (`--ignored --exact emulation_of_a_correct_kernel_passes_the_gates`).
#[test]
#[ignore = "CPU emulation dry (no GPU): run on its own, outside takes"]
fn emulation_of_a_correct_kernel_passes_the_gates() {
    let d = data();
    let x = xf(&d);
    let xb: Vec<f32> = d.x.iter().map(|&u| bf(u)).collect();
    // shared
    let sm: Vec<(usize, &Exp)> = (0..R).map(|r| (r, &d.shared)).collect();
    let hs = h_emulated(&sm, &xb, true);
    shared_h_checks("shared h (emulation)", &hs, &sm, &x);
    let shared_parts: Vec<Vec<f32>> = (0..R).map(|r| down_emulated(&hs[r * INTER..][..INTER], &d.shared)).collect();
    let hrows: Vec<(&[u16], &Exp)> = (0..R).map(|r| (&hs[r * INTER..][..INTER], &d.shared)).collect();
    let (yd, sd) = down_ref(&hrows);
    fp32_gate("shared down (emulation)", &shared_parts.concat(), &yd, &sd, INTER);
    // T16 routed: every (row, rank) member
    let rm: Vec<(usize, &Exp)> = (0..R * TOP_K).map(|i| (i / TOP_K, &d.routed[d.ids[i] as usize])).collect();
    let hr = h_emulated(&rm, &xb, false);
    h_checks("t16 routed h (emulation)", &hr, &rm, &x);
    // the 32-row instances: no emulation (they run the 64-row code's arithmetic per row; the device test proves it by
    // bit-identity)
    let parts: Vec<Vec<f32>> = (0..R * TOP_K).map(|i| down_emulated(&hr[i * INTER..][..INTER], rm[i].1)).collect();
    let r0: Vec<(&[u16], &Exp)> = (0..R).map(|r| (&hr[r * TOP_K * INTER..][..INTER], rm[r * TOP_K].1)).collect();
    let (yd, sd) = down_ref(&r0);
    let out0: Vec<f32> = (0..R).flat_map(|r| parts[r * TOP_K].iter().copied()).collect();
    fp32_gate("t16 routed down (emulation)", &out0, &yd, &sd, INTER);
    // combined
    let (mut a, mut b, mut both) = (Vec::new(), Vec::new(), Vec::new());
    let zw = vec![0f32; TOP_K];
    for r in 0..R {
        let (p, w) = (&parts[r * TOP_K..][..TOP_K], &d.w[r * TOP_K..][..TOP_K]);
        a.extend(combine(p, &shared_parts[r], w, 0.0));
        b.extend(combine(p, &shared_parts[r], &zw, d.sw[r]));
        both.extend(combine(p, &shared_parts[r], w, d.sw[r]));
    }
    combined_check("combined (emulation)", &both, &a, &b);
}
