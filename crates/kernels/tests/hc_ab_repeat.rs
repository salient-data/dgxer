//! Fence A/B of the BF16 prefill GEMM pipeline (the BF16 repeatability investigation: pf_hc_up_w16 varies
//! inside one synced launch, each event confined to one CTA and one MMA warp). REPORT ONLY. The same test was
//! built three times: unpatched, PF_GEMM_PROXY_FENCE=1 (fence.proxy.async before each warp's empty-barrier arrive) and
//! =2 (also a __syncthreads before every refill), and run in interleaved rounds. After that confirmed the fence, gemm_tile
//! always fences (stage_release) and the build option is gone; the test stays as a repeatability check. One round:
//! - `w16-sync` pf_hc_up_w16 at M=129 (64-row tiles, 2 stages, the !DB path), HCA_UP_RUNS launches (default 1000);
//! - `gemm-sync` pf_gemm_bf16_w16 (gdn.in: GDN_PROJ rows, K = HIDDEN; 128-row tiles, 4 stages, the DB path) at M=302,
//!   HCA_GEMM_RUNS launches (default 333);
//! each launch as the engine's prefill launches it (pdl off) and synced, into a fresh output buffer filled 0x00 / 0xff
//! by run parity. Inputs are seeded exactly as tests/hc_up_repeat.rs (hc_up) and tests/prefill_bf16_repeat.rs (gdn.in).
//! A cell's reference is its most common output (ties: the earliest); an EVENT is a run that differs from it. Per event
//! a DIFF line: elements, CTAs, warps, the rows and columns spanned, and whether all of them lie in one MMA warp tile
//! (hc_up: 32 rows x 16 columns of each stream's 64; gemm: 64 rows x 64 columns); up to 16 ELEM lines.
//! Output lines (a script parses them; keep their format):
//!   HCAB round <label>: w16-sync M=129 x <n>, gemm-sync M=302 x <n>; pdl off
//!   HCAB DIFF <arm> M=<m> run <r>: elements N, ctas [(mt,tn):n ...], warps [(wm,wn):n ...], rows a..b, cols c..d, one warp tile yes|no, row16 {i,..}, col8 {j,..}
//!   HCAB ELEM <arm> M=<m> run <r>: row R col C ref 0xXXXX got 0xYYYY
//!   HCAB <arm> M=<m>: runs R, distinct D, events E, differing elements X, ref <16 hex>
//! `--ignored --exact hc_ab_repeat --nocapture --test-threads 1`; HCA_LABEL names the round.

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
const GDN_PROJ: usize = dgx_shapes::GDN_QKV + dgx_shapes::GDN_VDIM + 2 * dgx_shapes::NV;
const UP_M: usize = 129;
const GEMM_M: usize = 302;
const MMAX: usize = 302;
const GEMM_MMAX: usize = 412;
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

fn cfg(grid: u32, smem: u32) -> LaunchConfig {
    LaunchConfig { grid: (grid, 1, 1), block: (pf::GEMM_THREADS, 1, 1), shared_mem_bytes: smem, pdl: false }
}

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

fn h64(v: &[u16]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

/// Prints one cell's DIFF / ELEM lines and its summary line. `width` is the output row width; a warp tile is
/// `wr` rows x `wc` columns of each `tc`-column tile (hc_up: 32 x 16 of 64; gemm: 64 x 64 of 256).
fn report(arm: &str, m: usize, outs: &[Vec<u16>], width: usize, tile_rows: usize, wr: usize, tc: usize, wc: usize) -> usize {
    let hashes: Vec<u64> = outs.iter().map(|o| h64(o)).collect();
    let mut count: HashMap<u64, (usize, usize)> = HashMap::new();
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
        let (mut r0, mut r1, mut c0, mut c1) = (usize::MAX, 0, usize::MAX, 0);
        for &i in &d {
            let (r, c) = (i / width, i % width);
            *ctas.entry((r / tile_rows, c / tc)).or_default() += 1;
            *warps.entry(((r % tile_rows) / wr, (c % tc) / wc)).or_default() += 1;
            (r0, r1, c0, c1) = (r0.min(r), r1.max(r), c0.min(c), c1.max(c));
        }
        let one = ctas.len() == 1 && warps.len() == 1;
        let fmt = |t: &BTreeMap<(usize, usize), usize>| t.iter().map(|((a, b), n)| format!("({a},{b}):{n}")).collect::<Vec<_>>().join(" ");
        // The T-staging pieces touched: 16-row MMA bands (row / 16) and 8-column B strips (col / 8), as sets.
        let set = |v: std::collections::BTreeSet<usize>| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        let bands = set(d.iter().map(|&i| i / width / 16).collect());
        let strips = set(d.iter().map(|&i| i % width / 8).collect());
        println!(
            "HCAB DIFF {arm} M={m} run {run}: elements {}, ctas [{}], warps [{}], rows {r0}..{r1}, cols {c0}..{c1}, one warp tile {}, row16 {{{bands}}}, col8 {{{strips}}}",
            d.len(),
            fmt(&ctas),
            fmt(&warps),
            if one { "yes" } else { "no" }
        );
        for &i in d.iter().take(ELEM_LINES) {
            println!("HCAB ELEM {arm} M={m} run {run}: row {} col {} ref 0x{:04x} got 0x{:04x}", i / width, i % width, reference[i], o[i]);
        }
    }
    println!("HCAB {arm} M={m}: runs {}, distinct {}, events {events}, differing elements {elements}, ref {rh:016x}", outs.len(), count.len());
    events
}

#[test]
#[ignore = "launches CUDA: run inside a take"]
fn hc_ab_repeat() {
    let env_n = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (up_runs, gemm_runs) = (env_n("HCA_UP_RUNS", 1000), env_n("HCA_GEMM_RUNS", 333));
    let label = std::env::var("HCA_LABEL").unwrap_or_else(|_| "unlabelled".into());
    let ctx = Context::new(0).expect("CUDA context");
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).expect("load fatbin");
    let stream = Stream::new(&ctx).unwrap();
    let e = Env { ctx, module, stream };
    println!("HCAB round {label}: w16-sync M={UP_M} x {up_runs}, gemm-sync M={GEMM_M} x {gemm_runs}; pdl off");

    // hc_up inputs: as tests/hc_up_repeat.rs (seed 71, the same draw order).
    let mut rng = Rng(71);
    let xd = upload(&e.ctx, &rng.residual(MMAX));
    let nd = upload(&e.ctx, &rng.bf16s(HD, 0.1));
    let rr = filled::<f32>(&e.ctx, MMAX * HC, 0);
    let xn = filled::<u16>(&e.ctx, MMAX * HD, 0);
    let fnorm = function(&e, names::PF_HC_NORM_W16, 0);
    let (xp, ldx, mmx, np, eps, xnp, rp) = (xd.device_ptr(), HD as i32, MMAX as i32, nd.device_ptr(), EPS, xn.device_ptr(), rr.device_ptr());
    unsafe { e.stream.launch(&fnorm, &LaunchConfig::linear(MMAX as u32, pf::HC_NORM_THREADS), &mut args![xp, ldx, mmx, np, eps, xnp, rp]).unwrap() };
    e.stream.synchronize().unwrap();
    let up = rng.bf16s(HD * RANK, 0.05);
    let (uw16, ustrips) = pack_bf16(&e, &up, HD, RANK);
    let act = upload(&e.ctx, &{
        // hc_up_repeat.rs draws the FP8 pack (no RNG use), then down [(RANK + HC) x HD], then act; keep that order.
        let _down = rng.bf16s((RANK + HC) * HD, 0.01);
        rng.bf16s(MMAX * RANK, 0.5)
    });
    let fup = function(&e, names::PF_HC_UP_W16, pf::UP_SMEM_BYTES);
    let ubmap = unsafe { pf::weight_map_bf16(uw16.device_ptr(), ustrips, RANK, 8).unwrap() };
    let band_up = pf::band_for(RANK);
    let outs: Vec<Vec<u16>> = (0..up_runs)
        .map(|rep| {
            let bi = filled::<u16>(&e.ctx, UP_M * HS, fill(rep));
            let amap = unsafe { pf::act_map_bf16(act.device_ptr(), UP_M, RANK, RANK, pf::UP_TILE_M as u32).unwrap() };
            let (mm, bp, ldb) = (UP_M as i32, bi.device_ptr(), HS as i32);
            unsafe { e.stream.launch(&fup, &cfg(pf::up_grid(UP_M), pf::UP_SMEM_BYTES), &mut args![amap, ubmap, mm, xp, ldx, rp, np, bp, ldb, band_up]).unwrap() };
            e.stream.synchronize().unwrap();
            bi.to_vec().unwrap()
        })
        .collect();
    report("w16-sync", UP_M, &outs, HS, 64, 32, 64, 16);
    drop(outs);

    // gdn.in: as tests/prefill_bf16_repeat.rs's gemm(e, "pf_gemm_bf16_w16 gdn.in", GDN_PROJ, HS, 61).
    let mut rng = Rng(61);
    let w = rng.bf16s(GDN_PROJ * HS, 0.02);
    let x = upload(&e.ctx, &rng.bf16s(GEMM_MMAX * HS, 1.0));
    let (wd, strips) = pack_bf16(&e, &w, GDN_PROJ, HS);
    let f = function(&e, names::PF_GEMM_BF16_W16, pf::GEMM_SMEM_BYTES);
    let bmap = unsafe { pf::weight_map_bf16(wd.device_ptr(), strips, HS, 32).unwrap() };
    let n = strips * 8;
    let outs: Vec<Vec<u16>> = (0..gemm_runs)
        .map(|rep| {
            let out = filled::<u16>(&e.ctx, GEMM_M * n, fill(rep));
            let amap = unsafe { pf::act_map_bf16(x.device_ptr(), GEMM_M, HS, HS, pf::TILE_M as u32).unwrap() };
            let (mm, kk, ss, op, ldo, band) = (GEMM_M as i32, HS as i32, strips as i32, out.device_ptr(), n as i32, pf::band_for(HS));
            unsafe {
                dgx_gpu::launch_plus!(e.stream, &f, &cfg(pf::gemm_grid(GEMM_M, pf::n_tiles(strips)), pf::GEMM_SMEM_BYTES), dgx_shapes::IS_QWEN4, 0u64;
                    amap, bmap, mm, kk, ss, op, ldo, band)
                .unwrap()
            };
            e.stream.synchronize().unwrap();
            out.to_vec().unwrap()
        })
        .collect();
    report("gemm-sync", GEMM_M, &outs, n, 128, 64, 256, 64);
}
