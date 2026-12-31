//! Repeatability of the hc_pre up GEMM alone (the BF16 repeatability investigation:
//! pf_hc_up_w16 at M=129 gave 2 distinct outputs in 20 isolated launches). REPORT ONLY.
//!
//! Arms (every launch as the engine's prefill launches it: pdl off, stream-ordered):
//! - `w16-sync`:   pf_hc_up_w16 alone at M in MS, REPS launches each, the stream synchronised after every launch;
//! - `fp8-sync`:   pf_hc_up (FP8 weights and activations) the same way, the FP8 control;
//! - `w16-nosync`: pf_hc_up_w16 at M=302, REPS launches back to back into REPS output buffers, one sync at the end
//!   (against `w16-sync` at 302: "inside one launch" or "between launches");
//! - `pair-sync`:  pf_hc_down_w16 then pf_hc_up_w16 (the engine's order and shapes) at M in PAIR_MS, synced after
//!   each kernel;
//! - `pair-nosync`: the same pairs back to back, one act buffer as the engine has, REPS block_in buffers, one sync.
//!
//! Inputs are fixed (seeded) for the whole test; output buffers are filled before each run with 0x00 bytes on even
//! runs and 0xff on odd runs, so an unwritten element would show as a difference. The reference of a cell is its most
//! common output (ties: the earliest); an EVENT is a run whose output differs from it. Every differing run prints a
//! DIFF line (elements, CTAs and warps), and up to ELEM_LINES of its elements print ELEM lines with both bit patterns.
//! CTA (mt, tn) = (row / 64, col / 64); warp (wm, wn) = ((row % 64) / 32, (col % 64) / 16): pf_hc_up_body's tile
//! (64 rows x 64 columns of each stream; warp row wm holds 32 rows, warp column wn the column strips 2 wn, 2 wn + 1).
//!
//! Output lines (a script parses them; keep their format):
//!   HCUP shapes: ...
//!   HCUP <arm> M=<m>: runs R, distinct D, events E, differing elements E2
//!   HCUP DIFF <arm> M=<m> run <r>: elements N, ctas [(mt,tn):n ...], warps [(wm,wn):n ...], rows a..b
//!   HCUP ELEM <arm> M=<m> run <r>: row R col C ref 0xXXXX got 0xYYYY cta (mt,tn) warp (wm,wn)
//!   HCUP SUMMARY: cells C, cells with events V, events w16-sync E1, fp8-sync E2, w16-nosync E3, pair-sync E4, pair-nosync E5
//!
//! `--ignored --exact hc_up_repeat --nocapture --test-threads 1`; HCU_REPS overrides REPS (quick checks use 3).

use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::{dense, names, prefill as pf};

mod bf16_gate;
use bf16_gate::*;

const HS: usize = dgx_shapes::HIDDEN;
const HC: usize = dgx_shapes::HC;
const HD: usize = dgx_shapes::XW;
const RANK: usize = dgx_shapes::RANK;
const MS: [usize; 6] = [65, 128, 129, 192, 257, 302];
const PAIR_MS: [usize; 2] = [129, 302];
const NOSYNC_M: usize = 302;
const MMAX: usize = 302;
const REPS: usize = 500;
const ELEM_LINES: usize = 16;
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

fn filled<T: Copy>(ctx: &Arc<Context>, n: usize, fill: u8) -> DeviceBuffer<T> {
    let mut b = DeviceBuffer::alloc(ctx, n.max(1)).unwrap();
    b.memset_u8(fill).unwrap();
    b
}

fn fill(rep: usize) -> u8 {
    if rep % 2 == 0 { 0x00 } else { 0xff }
}

fn function(e: &Env, name: &std::ffi::CStr, smem: u32) -> dgx_gpu::Function {
    let f = e.module.function(name).unwrap();
    if smem > 0 {
        f.set_max_dynamic_shared_mem(smem).unwrap();
    }
    f
}

/// The engine's prefill launch config (crates/engine/src/prefill.rs pf_cfg_of: pdl off).
fn cfg(grid: u32, smem: u32) -> LaunchConfig {
    LaunchConfig { grid: (grid, 1, 1), block: (pf::GEMM_THREADS, 1, 1), shared_mem_bytes: smem, pdl: false }
}

/// xorshift64*, standard normal by Box-Muller (as tests/prefill_bf16_repeat.rs).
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
    let wd = filled::<u8>(&e.ctx, dense::bf16w::packed_bytes(strips, k), 0);
    let src = upload(&e.ctx, w);
    let f = e.module.function(names::GEMV_PACK_BF16).unwrap();
    let c = LaunchConfig { grid: dense::pack_grid(rows, k), block: (dense::PACK_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
    let (sp, n, kk, lds, dp, s0) = (src.device_ptr(), rows as i32, k as i32, k as i64, wd.device_ptr(), 0i32);
    unsafe { e.stream.launch(&f, &c, &mut args![sp, n, kk, lds, dp, s0]).unwrap() };
    e.stream.synchronize().unwrap();
    (wd, strips)
}

/// An FP8 weight (gemv_pack_fp8) and its transposed scales (pf_scales_t), as tests/prefill.rs packs one.
fn pack_fp8(e: &Env, w: &[u16], rows: usize, k: usize) -> (DeviceBuffer<u8>, DeviceBuffer<f32>, usize) {
    let strips = dense::strips(rows);
    let wd = filled::<u8>(&e.ctx, dense::packed_bytes(strips, k), 0);
    let s = filled::<f32>(&e.ctx, dense::scale_count(strips, k), 0);
    let src = upload(&e.ctx, w);
    let f = e.module.function(names::GEMV_PACK_FP8).unwrap();
    let c = LaunchConfig { grid: dense::pack_grid(rows, k), block: (dense::PACK_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
    let (sp, n, kk, lds, dp, sc, s0) = (src.device_ptr(), rows as i32, k as i32, k as i64, wd.device_ptr(), s.device_ptr(), 0i32);
    unsafe { e.stream.launch(&f, &c, &mut args![sp, n, kk, lds, dp, sc, s0]).unwrap() };
    e.stream.synchronize().unwrap();
    let swt = filled::<f32>(&e.ctx, pf::swt_floats(strips, k), 0);
    let f = e.module.function(names::PF_SCALES_T).unwrap();
    let (sp, st, kb, tp, ld) = (s.device_ptr(), strips as i32, pf::ksb(k) as i32, swt.device_ptr(), pf::ldsw(strips) as i32);
    unsafe { e.stream.launch(&f, &LaunchConfig::linear(64, 256), &mut args![sp, st, kb, tp, ld]).unwrap() };
    e.stream.synchronize().unwrap();
    (wd, swt, strips)
}

fn h64(v: &[u16]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

/// Classifies one cell's outputs (one per run, in run order) and prints its lines; returns the event count.
fn report(arm: &str, m: usize, outs: &[Vec<u16>]) -> usize {
    let hashes: Vec<u64> = outs.iter().map(|o| h64(o)).collect();
    let mut count: HashMap<u64, (usize, usize)> = HashMap::new(); // hash -> (runs, first run)
    for (i, &h) in hashes.iter().enumerate() {
        count.entry(h).or_insert((0, i)).0 += 1;
    }
    let (&rh, &(_, rfirst)) = count.iter().max_by(|a, b| a.1.0.cmp(&b.1.0).then(b.1.1.cmp(&a.1.1))).unwrap();
    let reference = &outs[rfirst];
    let (mut events, mut elements) = (0usize, 0usize);
    for (run, o) in outs.iter().enumerate() {
        if hashes[run] == rh {
            continue;
        }
        events += 1;
        let d: Vec<usize> = (0..o.len()).filter(|&i| o[i] != reference[i]).collect();
        elements += d.len();
        let (mut ctas, mut warps) = (BTreeMap::<(usize, usize), usize>::new(), BTreeMap::<(usize, usize), usize>::new());
        for &i in &d {
            let (r, c) = (i / HS, i % HS);
            *ctas.entry((r / 64, c / 64)).or_default() += 1;
            *warps.entry(((r % 64) / 32, (c % 64) / 16)).or_default() += 1;
        }
        let fmt = |t: &BTreeMap<(usize, usize), usize>| t.iter().map(|((a, b), n)| format!("({a},{b}):{n}")).collect::<Vec<_>>().join(" ");
        let rows = match (d.first(), d.last()) {
            (Some(a), Some(b)) => format!("{}..{}", a / HS, b / HS),
            _ => "none".into(),
        };
        println!("HCUP DIFF {arm} M={m} run {run}: elements {}, ctas [{}], warps [{}], rows {rows}", d.len(), fmt(&ctas), fmt(&warps));
        for &i in d.iter().take(ELEM_LINES) {
            let (r, c) = (i / HS, i % HS);
            println!(
                "HCUP ELEM {arm} M={m} run {run}: row {r} col {c} ref 0x{:04x} got 0x{:04x} cta ({},{}) warp ({},{})",
                reference[i],
                o[i],
                r / 64,
                c / 64,
                (r % 64) / 32,
                (c % 64) / 16
            );
        }
    }
    println!("HCUP {arm} M={m}: runs {}, distinct {}, events {events}, differing elements {elements}", outs.len(), count.len());
    events
}

#[test]
#[ignore = "launches CUDA: run inside a take"]
fn hc_up_repeat() {
    let reps: usize = std::env::var("HCU_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(REPS);
    let ctx = Context::new(0).expect("CUDA context");
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).expect("load fatbin");
    let stream = Stream::new(&ctx).unwrap();
    let e = Env { ctx, module, stream };
    println!(
        "HCUP shapes: HIDDEN {HS}, HC {HC}, XW {HD}, RANK {RANK}; M {MS:?}; pairs at M {PAIR_MS:?}; nosync at M {NOSYNC_M}; {reps} runs each; pdl off"
    );

    // Shared inputs: residual X [MMAX][HD], the norm weight, rrms and xn from pf_hc_norm_w16 on X.
    let mut rng = Rng(71);
    let xd = upload(&e.ctx, &rng.residual(MMAX));
    let nd = upload(&e.ctx, &rng.bf16s(HD, 0.1));
    let rr = filled::<f32>(&e.ctx, MMAX * HC, 0);
    let xn = filled::<u16>(&e.ctx, MMAX * HD, 0);
    let fnorm = function(&e, names::PF_HC_NORM_W16, 0);
    let (xp, ldx, mmx, np, eps, xnp, rp) = (xd.device_ptr(), HD as i32, MMAX as i32, nd.device_ptr(), EPS, xn.device_ptr(), rr.device_ptr());
    unsafe { e.stream.launch(&fnorm, &LaunchConfig::linear(MMAX as u32, pf::HC_NORM_THREADS), &mut args![xp, ldx, mmx, np, eps, xnp, rp]).unwrap() };
    e.stream.synchronize().unwrap();

    // Weights: up [HD][RANK] (BF16 and FP8 packs of the same values), down [RANK + HC][HD] BF16.
    let up = rng.bf16s(HD * RANK, 0.05);
    let (uw16, ustrips) = pack_bf16(&e, &up, HD, RANK);
    let (uw8, uswt, ustrips8) = pack_fp8(&e, &up, HD, RANK);
    let down = rng.bf16s((RANK + HC) * HD, 0.01);
    let (dw16, dstrips) = pack_bf16(&e, &down, RANK + HC, HD);
    let act_host = rng.bf16s(MMAX * RANK, 0.5);
    let act = upload(&e.ctx, &act_host);

    let fup = function(&e, names::PF_HC_UP_W16, pf::UP_SMEM_BYTES);
    let fup8 = function(&e, names::PF_HC_UP, pf::UP_SMEM_BYTES);
    let fdown = function(&e, names::PF_HC_DOWN_W16, pf::GEMM_SMEM_BYTES);
    let ubmap = unsafe { pf::weight_map_bf16(uw16.device_ptr(), ustrips, RANK, 8).unwrap() };
    let ubmap8 = unsafe { pf::weight_map(uw8.device_ptr(), ustrips8, RANK, 8).unwrap() };
    let dbmap = unsafe { pf::weight_map_bf16(dw16.device_ptr(), dstrips, HD, 32).unwrap() };
    let band_up = pf::band_for(RANK);

    let launch_up = |m: usize, actp: u64, bi: &DeviceBuffer<u16>| {
        let amap = unsafe { pf::act_map_bf16(actp, m, RANK, RANK, pf::UP_TILE_M as u32).unwrap() };
        let (mm, bp, ldb) = (m as i32, bi.device_ptr(), HS as i32);
        unsafe { e.stream.launch(&fup, &cfg(pf::up_grid(m), pf::UP_SMEM_BYTES), &mut args![amap, ubmap, mm, xp, ldx, rp, np, bp, ldb, band_up]).unwrap() };
    };
    let launch_down = |m: usize, actd: &DeviceBuffer<u16>, inj: &DeviceBuffer<u16>| {
        let amap = unsafe { pf::act_map_bf16(xnp, m, HD, HD, pf::TILE_M as u32).unwrap() };
        let (mm, ss, ap, lda, ip, band) = (m as i32, dstrips as i32, actd.device_ptr(), RANK as i32, inj.device_ptr(), pf::band_for(HD));
        unsafe {
            e.stream
                .launch(&fdown, &cfg(pf::gemm_grid(m, pf::n_tiles(dstrips)), pf::GEMM_SMEM_BYTES), &mut args![amap, dbmap, mm, ss, ap, lda, ip, band])
                .unwrap()
        };
    };

    let mut ev: BTreeMap<&str, usize> = BTreeMap::new();
    let (mut cells, mut varying) = (0usize, 0usize);
    let mut tally = |arm: &'static str, n: usize, ev: &mut BTreeMap<&str, usize>| {
        *ev.entry(arm).or_default() += n;
        cells += 1;
        varying += (n > 0) as usize;
    };

    // w16-sync and fp8-sync.
    for m in MS {
        let outs: Vec<Vec<u16>> = (0..reps)
            .map(|rep| {
                let bi = filled::<u16>(&e.ctx, m * HS, fill(rep));
                launch_up(m, act.device_ptr(), &bi);
                e.stream.synchronize().unwrap();
                bi.to_vec().unwrap()
            })
            .collect();
        let n = report("w16-sync", m, &outs);
        tally("w16-sync", n, &mut ev);

        // FP8: activations quantised once per M (sx's layout depends on M), then fixed.
        let actm = upload(&e.ctx, &act_host[..m * RANK]);
        let qa = filled::<u8>(&e.ctx, m * RANK, 0);
        let sxa = filled::<f32>(&e.ctx, pf::sx_floats(m, RANK), 0);
        let fq = e.module.function(names::PF_QUANT).unwrap();
        let (ap, lda, mm, kk, qp, sp, lds) = (actm.device_ptr(), RANK as i32, m as i32, RANK as i32, qa.device_ptr(), sxa.device_ptr(), pf::ldsx(m) as i32);
        unsafe { e.stream.launch(&fq, &LaunchConfig::linear(pf::quant_grid(m, RANK), pf::QUANT_THREADS), &mut args![ap, lda, mm, kk, qp, sp, lds]).unwrap() };
        e.stream.synchronize().unwrap();
        let amap8 = unsafe { pf::act_map_rows(qa.device_ptr(), m, RANK, pf::UP_TILE_M as u32).unwrap() };
        let outs: Vec<Vec<u16>> = (0..reps)
            .map(|rep| {
                let bi = filled::<u16>(&e.ctx, m * HS, fill(rep));
                let (wt, ldw, bp, ldb) = (uswt.device_ptr(), pf::ldsw(ustrips8) as i32, bi.device_ptr(), HS as i32);
                unsafe {
                    e.stream
                        .launch(&fup8, &cfg(pf::up_grid(m), pf::UP_SMEM_BYTES), &mut args![amap8, ubmap8, sp, lds, mm, wt, ldw, xp, ldx, rp, np, bp, ldb, band_up])
                        .unwrap()
                };
                e.stream.synchronize().unwrap();
                bi.to_vec().unwrap()
            })
            .collect();
        let n = report("fp8-sync", m, &outs);
        tally("fp8-sync", n, &mut ev);
    }

    // w16-nosync: back-to-back launches into separate buffers, one sync.
    {
        let m = NOSYNC_M;
        let bis: Vec<DeviceBuffer<u16>> = (0..reps).map(|rep| filled::<u16>(&e.ctx, m * HS, fill(rep))).collect();
        for bi in &bis {
            launch_up(m, act.device_ptr(), bi);
        }
        e.stream.synchronize().unwrap();
        let outs: Vec<Vec<u16>> = bis.iter().map(|b| b.to_vec().unwrap()).collect();
        let n = report("w16-nosync", m, &outs);
        tally("w16-nosync", n, &mut ev);
    }

    // pair-sync and pair-nosync: hc_down_w16 -> act -> hc_up_w16 -> block_in.
    for m in PAIR_MS {
        let actd = filled::<u16>(&e.ctx, m * RANK, 0);
        let inj = filled::<u16>(&e.ctx, m * HC, 0);
        let outs: Vec<Vec<u16>> = (0..reps)
            .map(|rep| {
                let bi = filled::<u16>(&e.ctx, m * HS, fill(rep));
                launch_down(m, &actd, &inj);
                e.stream.synchronize().unwrap();
                launch_up(m, actd.device_ptr(), &bi);
                e.stream.synchronize().unwrap();
                bi.to_vec().unwrap()
            })
            .collect();
        let n = report("pair-sync", m, &outs);
        tally("pair-sync", n, &mut ev);

        let bis: Vec<DeviceBuffer<u16>> = (0..reps).map(|rep| filled::<u16>(&e.ctx, m * HS, fill(rep))).collect();
        for bi in &bis {
            launch_down(m, &actd, &inj);
            launch_up(m, actd.device_ptr(), bi);
        }
        e.stream.synchronize().unwrap();
        let outs: Vec<Vec<u16>> = bis.iter().map(|b| b.to_vec().unwrap()).collect();
        let n = report("pair-nosync", m, &outs);
        tally("pair-nosync", n, &mut ev);
    }

    let g = |a: &str| ev.get(a).copied().unwrap_or(0);
    println!(
        "HCUP SUMMARY: cells {cells}, cells with events {varying}, events w16-sync {}, fp8-sync {}, w16-nosync {}, pair-sync {}, pair-nosync {}",
        g("w16-sync"),
        g("fp8-sync"),
        g("w16-nosync"),
        g("pair-sync"),
        g("pair-nosync")
    );
}
