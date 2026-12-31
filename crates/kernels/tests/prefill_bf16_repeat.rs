//! Repeatability of the eight BF16-only prefill kernels at production shapes (the BF16 repeatability
//! investigation). REPORT ONLY: the server's BF16 dense mode gives a different prefill output from run to run
//! once a pass has more than 128 rows; this test asks whether any one kernel, launched alone on the same
//! inputs, gives different bits from launch to launch.
//!
//! For each kernel and each M in `MS` (128 = one 128-row tile; 129, 256, 257, 302, 412 = two to four tiles, partial
//! and full) the kernel runs `REPS` times on the same inputs; every run's outputs are compared bit for bit with run 0's.
//! Pure output buffers are filled before each run with a pattern that alternates between runs (0x00 bytes on even runs,
//! 0xff on odd), so an output element a kernel fails to write, or reads before writing, shows up as a difference too.
//! In-place buffers (the residual X) are uploaded fresh before each run. One stream, one launch per run, a host
//! synchronisation after each run.
//!
//! Shapes (the engine's, `crates/engine/src/prefill.rs` dense weight list): `pf_gemm_bf16_w16` on the GDN input
//! projection (K = HIDDEN, N = GDN_QKV + GDN_VDIM + 2 NV) and on the shared expert's down projection (K =
//! SHARED_INTER, N = HIDDEN); `pf_gemm_swiglu_w16` on the shared expert's gate/up (2 SHARED_INTER rows, K = HIDDEN);
//! `pf_proj_out_w16` (K = GDN_VDIM, N = HIDDEN, a zero residual and zero injection); `pf_hc_down_w16` (K = HC HIDDEN,
//! RANK + HC rows, the engine's band); `pf_hc_up_w16` (K = RANK, HC HIDDEN rows); `pf_hc_norm_w16`,
//! `pf_hc_combine_norm_w16` and `pf_moe_finalize_hc_w16` (one block per row). Weights and activations are synthetic
//! (seeded), packed by `gemv_pack_bf16` as in tests/prefill_bf16.rs and tests/hc_prefill_bf16.rs.
//!
//! The three 128-row-tile GEMMs singled out in review (`pf_gemm_bf16_w16`, `pf_gemm_swiglu_w16`,
//! `pf_hc_down_w16`) run 200 times at M = 129, 257 and 302; every other cell runs 20 times.
//!
//! Output: one line per (kernel, M): 'REPEAT <kernel> M=<m>: runs R, distinct D, differing runs N (only rows >= 128 a,
//! rows < 128 too b), differing elements in the worst run E (first at row r col c), row tiles [..]', then 'REPEAT SUMMARY: cells C, cells with more than one distinct output N'.
//! The test never fails on a difference (report only); it fails only on a launch error. Needs a GPU:
//! `--ignored --exact bf16_prefill_kernels_repeat --nocapture`. A clean result reads "not reproduced inside one
//! isolated launch", never "deterministic in the engine".

use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::{dense, dense::bf16w, names, prefill as pf};

mod bf16_gate;
use bf16_gate::*;

const HS: usize = dgx_shapes::HIDDEN;
const HC: usize = dgx_shapes::HC;
const HD: usize = dgx_shapes::XW;
const RANK: usize = dgx_shapes::RANK;
const TOPK: usize = dgx_shapes::TOPK;
const GDN_PROJ: usize = dgx_shapes::GDN_QKV + dgx_shapes::GDN_VDIM + 2 * dgx_shapes::NV;
const SHARED_INTER: usize = dgx_shapes::SHARED_INTER;
const CORE: usize = dgx_shapes::GDN_VDIM;
const MS: [usize; 6] = [128, 129, 256, 257, 302, 412];
const MMAX: usize = 412;
const REPS: usize = 20;
const EPS: f32 = 1e-6;

struct Env {
    ctx: Arc<Context>,
    module: Arc<Module>,
    stream: Stream,
}

fn upload<T: Copy>(ctx: &Arc<Context>, v: &[T]) -> DeviceBuffer<T> {
    let mut b = DeviceBuffer::alloc(ctx, v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}

/// A buffer of n elements filled with byte `fill` (0x00 or 0xff by run parity).
fn filled<T: Copy>(ctx: &Arc<Context>, n: usize, fill: u8) -> DeviceBuffer<T> {
    let mut b = DeviceBuffer::alloc(ctx, n.max(1)).unwrap();
    b.memset_u8(fill).unwrap();
    b
}

fn cfg(grid: u32, smem: u32) -> LaunchConfig {
    LaunchConfig { grid: (grid, 1, 1), block: (pf::GEMM_THREADS, 1, 1), shared_mem_bytes: smem, pdl: false }
}

fn norm_cfg(m: usize) -> LaunchConfig {
    LaunchConfig::linear(m as u32, pf::HC_NORM_THREADS)
}

fn function(e: &Env, name: &std::ffi::CStr, smem: u32) -> dgx_gpu::Function {
    let f = e.module.function(name).unwrap();
    if smem > 0 {
        f.set_max_dynamic_shared_mem(smem).unwrap();
    }
    f
}

/// xorshift64*, standard normal by Box-Muller (as tests/prefill_bf16.rs).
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
    fn residual(&mut self, m: usize) -> Vec<u16> {
        let sc = [1.0f32, 4.0, 12.0, 40.0];
        (0..m * HD).map(|i| bf16_bits(self.normal() * sc[(i % HD) / HS % 4])).collect()
    }
}

fn pack_bf16(e: &Env, w: &[u16], rows: usize, k: usize) -> (DeviceBuffer<u8>, usize) {
    let strips = dense::strips(rows);
    let wd = filled::<u8>(&e.ctx, bf16w::packed_bytes(strips, k), 0);
    let src = upload(&e.ctx, w);
    let f = e.module.function(names::GEMV_PACK_BF16).unwrap();
    let c = LaunchConfig { grid: dense::pack_grid(rows, k), block: (dense::PACK_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
    let (sp, n, kk, lds, dp, s0) = (src.device_ptr(), rows as i32, k as i32, k as i64, wd.device_ptr(), 0i32);
    unsafe { e.stream.launch(&f, &c, &mut args![sp, n, kk, lds, dp, s0]).unwrap() };
    e.stream.synchronize().unwrap();
    (wd, strips)
}

/// The 128-row-tile GEMMs singled out in review: `HEAVY_REPS` runs at `HEAVY_MS`.
const HEAVY_MS: [usize; 3] = [129, 257, 302];
const HEAVY_REPS: usize = 200;

fn reps_for(heavy: bool, m: usize) -> usize {
    if heavy && HEAVY_MS.contains(&m) { HEAVY_REPS } else { REPS }
}

/// Runs `run(m, rep)` (REPS, or HEAVY_REPS for a heavy kernel at HEAVY_MS) times for every M; prints one line per M;
/// returns (cells, nondeterministic cells). `run` returns the outputs as u32 words (BF16 pairs and f32 alike) and the
/// row width in words (the first rows x width words are the [m][width] output whose rows are classified; words past
/// m x width, such as an rrms tail, count as row tile 0). Per differing run, the line also counts runs whose differing
/// elements all lie in rows >= 128 ('only rows >= 128') against runs with a difference in rows 0-127 ('rows < 128 too').
fn repeat(what: &str, heavy: bool, mut run: impl FnMut(usize, usize) -> (Vec<u32>, usize)) -> (usize, usize) {
    let mut bad = 0;
    for m in MS {
        let reps = reps_for(heavy, m);
        let (r0, width) = run(m, 0);
        let mut outs = vec![r0.clone()];
        let (mut worst, mut at, mut tiles) = (0usize, None, Vec::new());
        let (mut runs_hi, mut runs_lo) = (0usize, 0usize);
        for rep in 1..reps {
            let (r, _) = run(m, rep);
            let d: Vec<usize> = (0..r.len().min(r0.len())).filter(|&i| r[i] != r0[i]).collect();
            let w = width.max(1);
            if !d.is_empty() {
                if d.iter().all(|&i| i < m * w && i / w >= 128) { runs_hi += 1 } else { runs_lo += 1 }
            }
            if d.len() > worst {
                worst = d.len();
                at = d.first().map(|&i| (i / width.max(1), i % width.max(1)));
                let nt = m.div_ceil(128);
                let mut t = vec![0usize; nt];
                for &i in &d {
                    t[(i / w / 128).min(nt - 1)] += 1;
                }
                tiles = t;
            }
            if !outs.contains(&r) {
                outs.push(r);
            }
        }
        bad += (outs.len() > 1) as usize;
        println!(
            "REPEAT {what} M={m}: runs {reps}, distinct {}, differing runs {} (only rows >= 128 {runs_hi}, rows < 128 too {runs_lo}), differing elements in the worst run {worst}{}{}",
            outs.len(),
            runs_hi + runs_lo,
            at.map(|(r, c)| format!(" (first at row {r} col {c})")).unwrap_or_default(),
            if worst > 0 { format!(", row tiles {tiles:?}") } else { String::new() }
        );
    }
    (MS.len(), bad)
}

fn words16(v: Vec<u16>) -> Vec<u32> {
    v.into_iter().map(|x| x as u32).collect()
}

fn words32(v: Vec<f32>) -> Vec<u32> {
    v.into_iter().map(|x| x.to_bits()).collect()
}

fn fill(rep: usize) -> u8 {
    if rep % 2 == 0 { 0x00 } else { 0xff }
}

/// pf_gemm_bf16_w16 of x [m][k] with a packed weight of `rows` rows: out [m][strips * 8].
fn gemm(e: &Env, what: &str, rows: usize, k: usize, seed: u64) -> (usize, usize) {
    let mut rng = Rng(seed);
    let w = rng.bf16s(rows * k, 0.02);
    let x = upload(&e.ctx, &rng.bf16s(MMAX * k, 1.0));
    let (wd, strips) = pack_bf16(e, &w, rows, k);
    let f = function(e, names::PF_GEMM_BF16_W16, pf::GEMM_SMEM_BYTES);
    let bmap = unsafe { pf::weight_map_bf16(wd.device_ptr(), strips, k, 32).unwrap() };
    let n = strips * 8;
    repeat(what, true, |m, rep| {
        let out = filled::<u16>(&e.ctx, m * n, fill(rep));
        let amap = unsafe { pf::act_map_bf16(x.device_ptr(), m, k, k, pf::TILE_M as u32).unwrap() };
        let (mm, kk, ss, op, ldo, band) = (m as i32, k as i32, strips as i32, out.device_ptr(), n as i32, pf::band_for(k));
        unsafe {
            dgx_gpu::launch_plus!(e.stream, &f, &cfg(pf::gemm_grid(m, pf::n_tiles(strips)), pf::GEMM_SMEM_BYTES), dgx_shapes::IS_QWEN4, 0u64;
                amap, bmap, mm, kk, ss, op, ldo, band)
            .unwrap()
        };
        e.stream.synchronize().unwrap();
        (words16(out.to_vec().unwrap()), n)
    })
}

#[test]
#[ignore = "launches CUDA: run inside a take"]
fn bf16_prefill_kernels_repeat() {
    let ctx = Context::new(0).expect("CUDA context");
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).expect("load fatbin");
    let stream = Stream::new(&ctx).unwrap();
    let e = Env { ctx, module, stream };
    let mut cells = (0usize, 0usize);
    let mut add = |c: (usize, usize)| {
        cells.0 += c.0;
        cells.1 += c.1;
    };
    println!("REPEAT shapes: HIDDEN {HS}, HC {HC}, RANK {RANK}, GDN in N {GDN_PROJ}, SHARED_INTER {SHARED_INTER}, CORE {CORE}; M {MS:?}; {REPS} runs each, {HEAVY_REPS} for the 128-row-tile GEMMs (gemm, swiglu, hc_down) at M {HEAVY_MS:?}");

    add(gemm(&e, "pf_gemm_bf16_w16 gdn.in", GDN_PROJ, HS, 61));
    add(gemm(&e, "pf_gemm_bf16_w16 shared_down", HS, SHARED_INTER, 62));

    // pf_gemm_swiglu_w16: shared gate/up, 2 SHARED_INTER rows (gate then up), K = HIDDEN, TMA box 16.
    {
        let mut rng = Rng(63);
        let w = rng.bf16s(2 * SHARED_INTER * HS, 0.02);
        let x = upload(&e.ctx, &rng.bf16s(MMAX * HS, 1.0));
        let (wd, strips) = pack_bf16(&e, &w, 2 * SHARED_INTER, HS);
        let f = function(&e, names::PF_GEMM_SWIGLU_W16, pf::GEMM_SMEM_BYTES);
        let bmap = unsafe { pf::weight_map_bf16(wd.device_ptr(), strips, HS, 16).unwrap() };
        add(repeat("pf_gemm_swiglu_w16 shared_gu", true, |m, rep| {
            let h = filled::<u16>(&e.ctx, m * SHARED_INTER, fill(rep));
            let amap = unsafe { pf::act_map_bf16(x.device_ptr(), m, HS, HS, pf::TILE_M as u32).unwrap() };
            let (mm, kk, ss, hp, ldh, band) = (m as i32, HS as i32, strips as i32, h.device_ptr(), SHARED_INTER as i32, pf::band_for(HS));
            unsafe {
                dgx_gpu::launch_plus!(e.stream, &f, &cfg(pf::swiglu_grid(m, strips), pf::GEMM_SMEM_BYTES), dgx_shapes::IS_QWEN4, 0u64;
                    amap, bmap, mm, kk, ss, hp, ldh, band)
                .unwrap()
            };
            e.stream.synchronize().unwrap();
            (words16(h.to_vec().unwrap()), SHARED_INTER)
        }));
    }

    // pf_proj_out_w16: K = GDN_VDIM, N = HIDDEN; a zero residual and zero injection (fresh each run: X is written).
    {
        let mut rng = Rng(64);
        let w = rng.bf16s(HS * CORE, 0.02);
        let x = upload(&e.ctx, &rng.bf16s(MMAX * CORE, 1.0));
        let (wd, strips) = pack_bf16(&e, &w, HS, CORE);
        let f = function(&e, names::PF_PROJ_OUT_W16, pf::GEMM_SMEM_BYTES);
        let bmap = unsafe { pf::weight_map_bf16(wd.device_ptr(), strips, CORE, 32).unwrap() };
        let inj = filled::<u16>(&e.ctx, MMAX * HC, 0);
        add(repeat("pf_proj_out_w16", false, |m, _rep| {
            let xo = filled::<u16>(&e.ctx, m * HC * HS, 0);
            let amap = unsafe { pf::act_map_bf16(x.device_ptr(), m, CORE, CORE, pf::TILE_M as u32).unwrap() };
            let (mm, kk, ss, xp, ldx, ip, ldi, band) =
                (m as i32, CORE as i32, strips as i32, xo.device_ptr(), (HC * HS) as i32, inj.device_ptr(), HC as i32, pf::band_for(CORE));
            unsafe {
                dgx_gpu::launch_plus!(e.stream, &f, &cfg(pf::gemm_grid(m, pf::n_tiles(strips)), pf::GEMM_SMEM_BYTES), dgx_shapes::IS_QWEN4, 0u64;
                    amap, bmap, mm, kk, ss, xp, ldx, ip, ldi, band)
                .unwrap()
            };
            e.stream.synchronize().unwrap();
            (words16(xo.to_vec().unwrap()), HC * HS)
        }));
    }

    // pf_hc_down_w16: K = HC HIDDEN, RANK + HC rows (the inject rows), the engine's band (band_for(HD)).
    {
        let mut rng = Rng(65);
        let rows = RANK + HC;
        let w = rng.bf16s(rows * HD, 0.01);
        let x = upload(&e.ctx, &rng.bf16s(MMAX * HD, 1.0));
        let (wd, strips) = pack_bf16(&e, &w, rows, HD);
        let f = function(&e, names::PF_HC_DOWN_W16, pf::GEMM_SMEM_BYTES);
        let bmap = unsafe { pf::weight_map_bf16(wd.device_ptr(), strips, HD, 32).unwrap() };
        add(repeat("pf_hc_down_w16", true, |m, rep| {
            let (act, inj) = (filled::<u16>(&e.ctx, m * RANK, fill(rep)), filled::<u16>(&e.ctx, m * HC, fill(rep)));
            let amap = unsafe { pf::act_map_bf16(x.device_ptr(), m, HD, HD, pf::TILE_M as u32).unwrap() };
            let (mm, ss, ap, lda, ip, band) = (m as i32, strips as i32, act.device_ptr(), RANK as i32, inj.device_ptr(), pf::band_for(HD));
            unsafe { e.stream.launch(&f, &cfg(pf::gemm_grid(m, pf::n_tiles(strips)), pf::GEMM_SMEM_BYTES), &mut args![amap, bmap, mm, ss, ap, lda, ip, band]).unwrap() };
            e.stream.synchronize().unwrap();
            // Row-interleaved [m][RANK + HC] (act row r, then inject row r), so a difference's row is exact.
            let (a, j) = (act.to_vec().unwrap(), inj.to_vec().unwrap());
            let v = (0..m).flat_map(|r| a[r * RANK..(r + 1) * RANK].iter().chain(&j[r * HC..(r + 1) * HC]).map(|&x| x as u32)).collect();
            (v, RANK + HC)
        }));
    }

    // The norm kernels' shared inputs: residual X [MMAX][HD], norm weight [HD].
    let mut rng = Rng(66);
    let x = rng.residual(MMAX);
    let norm = rng.bf16s(HD, 0.1);
    let nd = upload(&e.ctx, &norm);

    // pf_hc_up_w16: K = RANK, HC HIDDEN rows, TMA box 8, rrms from pf_hc_norm_w16 on X; band_for(RANK).
    {
        let up = rng.bf16s(HD * RANK, 0.05);
        let act = upload(&e.ctx, &rng.bf16s(MMAX * RANK, 0.5));
        let (wd, strips) = pack_bf16(&e, &up, HD, RANK);
        let xd = upload(&e.ctx, &x);
        let rr = filled::<f32>(&e.ctx, MMAX * HC, 0);
        let xn = filled::<u16>(&e.ctx, MMAX * HD, 0);
        let fnorm = function(&e, names::PF_HC_NORM_W16, 0);
        let (xp, ldx, mmx, np, eps, xnp, rp) = (xd.device_ptr(), HD as i32, MMAX as i32, nd.device_ptr(), EPS, xn.device_ptr(), rr.device_ptr());
        unsafe { e.stream.launch(&fnorm, &norm_cfg(MMAX), &mut args![xp, ldx, mmx, np, eps, xnp, rp]).unwrap() };
        e.stream.synchronize().unwrap();
        let f = function(&e, names::PF_HC_UP_W16, pf::UP_SMEM_BYTES);
        let bmap = unsafe { pf::weight_map_bf16(wd.device_ptr(), strips, RANK, 8).unwrap() };
        add(repeat("pf_hc_up_w16", false, |m, rep| {
            let bi = filled::<u16>(&e.ctx, m * HS, fill(rep));
            let amap = unsafe { pf::act_map_bf16(act.device_ptr(), m, RANK, RANK, pf::UP_TILE_M as u32).unwrap() };
            let (mm, bp, ldb, band) = (m as i32, bi.device_ptr(), HS as i32, pf::band_for(RANK));
            unsafe { e.stream.launch(&f, &cfg(pf::up_grid(m), pf::UP_SMEM_BYTES), &mut args![amap, bmap, mm, xp, ldx, rp, np, bp, ldb, band]).unwrap() };
            e.stream.synchronize().unwrap();
            (words16(bi.to_vec().unwrap()), HS)
        }));
    }

    // pf_hc_norm_w16: xn [m][HD] and rrms [m][HC]; X is read only.
    {
        let f = function(&e, names::PF_HC_NORM_W16, 0);
        let xd = upload(&e.ctx, &x);
        add(repeat("pf_hc_norm_w16", false, |m, rep| {
            let (xn, rr) = (filled::<u16>(&e.ctx, m * HD, fill(rep)), filled::<f32>(&e.ctx, m * HC, fill(rep)));
            let (xp, ldx, mm, np, eps, xnp, rp) = (xd.device_ptr(), HD as i32, m as i32, nd.device_ptr(), EPS, xn.device_ptr(), rr.device_ptr());
            unsafe { e.stream.launch(&f, &norm_cfg(m), &mut args![xp, ldx, mm, np, eps, xnp, rp]).unwrap() };
            e.stream.synchronize().unwrap();
            let mut v = words16(xn.to_vec().unwrap());
            v.extend(words32(rr.to_vec().unwrap()));
            (v, HD)
        }));
    }

    // pf_hc_combine_norm_w16: X += b 2 sigmoid(inj / 4), then xn, rrms (X uploaded fresh each run).
    {
        let f = function(&e, names::PF_HC_COMBINE_NORM_W16, 0);
        let b = upload(&e.ctx, &rng.bf16s(MMAX * HS, 2.0));
        let inj = upload(&e.ctx, &rng.bf16s(MMAX * HC, 3.0));
        add(repeat("pf_hc_combine_norm_w16", false, |m, rep| {
            let xd = upload(&e.ctx, &x[..m * HD]);
            let (xn, rr) = (filled::<u16>(&e.ctx, m * HD, fill(rep)), filled::<f32>(&e.ctx, m * HC, fill(rep)));
            let (xp, ldx, mm, bp, ldb, ip, np, eps, xnp, rp) =
                (xd.device_ptr(), HD as i32, m as i32, b.device_ptr(), HS as i32, inj.device_ptr(), nd.device_ptr(), EPS, xn.device_ptr(), rr.device_ptr());
            unsafe { e.stream.launch(&f, &norm_cfg(m), &mut args![xp, ldx, mm, bp, ldb, ip, np, eps, xnp, rp]).unwrap() };
            e.stream.synchronize().unwrap();
            let mut v = words16(xd.to_vec().unwrap());
            v.extend(words16(xn.to_vec().unwrap()));
            v.extend(words32(rr.to_vec().unwrap()));
            (v, HD)
        }));
    }

    // pf_moe_finalize_hc_w16: X += sum of TOPK expert rows (by position) + the shared expert, then xn, rrms.
    {
        let f = function(&e, names::PF_MOE_FINALIZE_HC_W16, 0);
        let members = MMAX * TOPK;
        let y = upload(&e.ctx, &rng.bf16s(members * HS, 2.0));
        let w = upload(&e.ctx, &(0..members).map(|_| (0.02 + 0.2 * rng.u()) as f32).collect::<Vec<f32>>());
        let sy = upload(&e.ctx, &rng.bf16s(MMAX * HS, 1.0));
        let sw = upload(&e.ctx, &(0..MMAX).map(|_| rng.u() as f32).collect::<Vec<f32>>());
        let inj = upload(&e.ctx, &rng.bf16s(MMAX * HC, 3.0));
        add(repeat("pf_moe_finalize_hc_w16", false, |m, rep| {
            // Member positions of this M's rows: a fixed permutation of 0..m TOPK (as hc_prefill_bf16.rs).
            let mem = m * TOPK;
            let pos = upload(&e.ctx, &(0..mem).map(|i| ((i as u64 * 7919 + 13) % mem as u64) as i32).collect::<Vec<i32>>());
            let xd = upload(&e.ctx, &x[..m * HD]);
            let (xn, rr) = (filled::<u16>(&e.ctx, m * HD, fill(rep)), filled::<f32>(&e.ctx, m * HC, fill(rep)));
            let (yp, po, wp, syp, ldsy, swp, xp, ldx, mm, ip, np, eps, xnp, rp) = (
                y.device_ptr(), pos.device_ptr(), w.device_ptr(), sy.device_ptr(), HS as i32, sw.device_ptr(), xd.device_ptr(), HD as i32, m as i32,
                inj.device_ptr(), nd.device_ptr(), EPS, xn.device_ptr(), rr.device_ptr(),
            );
            unsafe { e.stream.launch(&f, &norm_cfg(m), &mut args![yp, po, wp, syp, ldsy, swp, xp, ldx, mm, ip, np, eps, xnp, rp]).unwrap() };
            e.stream.synchronize().unwrap();
            let mut v = words16(xd.to_vec().unwrap());
            v.extend(words16(xn.to_vec().unwrap()));
            v.extend(words32(rr.to_vec().unwrap()));
            (v, HD)
        }));
    }

    println!("REPEAT SUMMARY: cells {}, cells with more than one distinct output {}", cells.0, cells.1);
}
