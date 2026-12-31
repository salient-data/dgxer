//! moe_pf_* (W4A4 prefill experts) against a NumPy reference (see crates/TEST-FIXTURES.md).
//! `tests/data/moe_prefill_512.bin` is generated locally (it is not distributed); larger fixtures are
//! generated on demand into the directory named by `DGX_MOE_PREFILL_REF`
//! (`moe_prefill_<rows>.bin`), and the tests for them are skipped otherwise.

use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Module, Stream};
use dgx_model::{CheckpointIndex, default_checkpoint_dir};
use dgx_moe::prefill::{Prefill, PrefillKernels};
use dgx_moe::{HIDDEN, MoeKernels, MoeLayer, TOP_K};

struct Fixture {
    layer: usize,
    rows: usize,
    x: Vec<u16>,
    ids: Vec<i32>,
    w: Vec<f32>,
    out: Vec<f32>,
}

/// Reads `tests/data/{name}`. Fixtures are not distributed: generate them locally from your own licensed checkpoint
/// as crates/TEST-FIXTURES.md describes. A missing fixture skips the test, unless
/// `DGX_REQUIRE_FIXTURES=1`, which makes it fail.
fn local_fixture(name: &str) -> Option<Vec<u8>> {
    let path = format!("{}/tests/data/{}{name}", env!("CARGO_MANIFEST_DIR"), dgx_shapes::FIXTURE_SUBDIR);
    match std::fs::read(&path) {
        Ok(b) => Some(b),
        Err(e) if std::env::var_os("DGX_REQUIRE_FIXTURES").is_none() => {
            eprintln!("skipping: {path}: {e} (see crates/TEST-FIXTURES.md; DGX_REQUIRE_FIXTURES=1 makes this fail)");
            None
        }
        Err(e) => panic!("{path}: {e}"),
    }
}

fn parse(b: &[u8]) -> Fixture {
    let u32s = |s: &[u8]| s.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
    let h = u32s(&b[..16]);
    assert_eq!(h[0], 0x31505246);
    let (layer, rows) = (h[1] as usize, h[2] as usize);
    let mut at = 16;
    let mut take = |n: usize| {
        let s = &b[at..at + n];
        at += n;
        s
    };
    let x = take(rows * HIDDEN * 2).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    let ids = u32s(take(rows * TOP_K * 4)).into_iter().map(|v| v as i32).collect();
    let w = u32s(take(rows * TOP_K * 4)).into_iter().map(f32::from_bits).collect();
    let out = u32s(take(rows * HIDDEN * 4)).into_iter().map(f32::from_bits).collect();
    Fixture { layer, rows, x, ids, w, out }
}

fn upload<T: Copy>(ctx: &Arc<Context>, v: &[T]) -> DeviceBuffer<T> {
    let mut b = DeviceBuffer::alloc(ctx, v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}

/// Worst-row and overall relative L2 error.
fn errors(got: &[f32], want: &[f32]) -> (f64, f64) {
    let (mut worst, mut dt, mut nt) = (0f64, 0f64, 0f64);
    for (a, b) in got.chunks(HIDDEN).zip(want.chunks(HIDDEN)) {
        let (mut d, mut n) = (0f64, 0f64);
        for (&x, &y) in a.iter().zip(b) {
            d += (x as f64 - y as f64).powi(2);
            n += (y as f64).powi(2);
        }
        worst = worst.max((d / n).sqrt());
        dt += d;
        nt += n;
    }
    (worst, (dt / nt).sqrt())
}

fn check(f: Fixture) {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let mk = MoeKernels::load(&module).unwrap();
    let pk = PrefillKernels::load(&module).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    let index = CheckpointIndex::open(&default_checkpoint_dir().unwrap()).unwrap();
    let layer = MoeLayer::from_checkpoint(&ctx, &stream, &mk, &index, f.layer).unwrap();
    let pf = Prefill::new(&ctx, f.rows).unwrap();
    let (x, ids, w) = (upload(&ctx, &f.x), upload(&ctx, &f.ids), upload(&ctx, &f.w));
    let run = || {
        unsafe { pf.run(&stream, &pk, &layer.as_ref(), x.device_ptr(), ids.device_ptr(), w.device_ptr(), f.rows, false).unwrap() };
        stream.synchronize().unwrap();
        let mut out = vec![0u16; f.rows * HIDDEN];
        pf.out.copy_to_host(&mut out).unwrap();
        out.into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect::<Vec<f32>>()
    };
    // Routing on the GPU against the reference's (float64 logits): the same
    // experts in the same order except at near ties, weights within 1e-4.
    unsafe { pf.route(&stream, &pk, &layer.as_ref(), x.device_ptr(), f.rows, false).unwrap() };
    stream.synchronize().unwrap();
    let (gid, gw) = (pf.topk_id.to_vec().unwrap(), pf.topk_w.to_vec().unwrap());
    let rows_differ = (0..f.rows).filter(|&r| gid[r * TOP_K..(r + 1) * TOP_K] != f.ids[r * TOP_K..(r + 1) * TOP_K]).count();
    let werr = (0..f.rows * TOP_K)
        .filter(|&i| gid[i] == f.ids[i])
        .map(|i| (gw[i] - f.w[i]).abs() / f.w[i])
        .fold(0f32, f32::max);
    eprintln!("prefill {} rows: routing differs from the reference in {rows_differ} rows; worst weight error {werr:.1e}", f.rows);
    assert!(rows_differ * 1000 <= f.rows, "{rows_differ} of {} rows route differently", f.rows);
    assert!(werr < 1e-4);

    let out = run();
    let (worst, all) = errors(&out, &f.out);
    // The GPU-routed pass (rows quantised by moe_pf_router) gives the same
    // result when the routing agrees.
    if rows_differ == 0 {
        unsafe {
            pf.route(&stream, &pk, &layer.as_ref(), x.device_ptr(), f.rows, false).unwrap();
            pf.run_routed(&stream, &pk, &layer.as_ref(), f.rows).unwrap();
        }
        stream.synchronize().unwrap();
        let mut routed = vec![0u16; f.rows * HIDDEN];
        pf.out.copy_to_host(&mut routed).unwrap();
        let routed: Vec<f32> = routed.into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect();
        let (rw, ra) = errors(&routed, &f.out);
        eprintln!("prefill {} rows, GPU routing: relative L2 error worst row {rw:.2e}, overall {ra:.2e}", f.rows);
        assert!(ra < 5e-3 && rw < 3e-2);

        // Shared-expert term: y = bf16(routed + sw * shared_y), into a strided buffer.
        let ld = HIDDEN + 64;
        let sh: Vec<u16> = (0..f.rows * HIDDEN).map(|i| ((((i * 2654435761) >> 7) % 4096) as u16).wrapping_add(0x3c00) ^ ((i as u16 & 1) << 15)).collect();
        let shd = upload(&ctx, &sh);
        let mut yo = DeviceBuffer::<u16>::alloc(&ctx, f.rows * ld).unwrap();
        // The pass writes HIDDEN of every ld columns; zero the rest, which to_vec copies too.
        yo.memset_u8(0).unwrap();
        unsafe {
            pf.route(&stream, &pk, &layer.as_ref(), x.device_ptr(), f.rows, false).unwrap();
            pf.run_routed_into(&stream, &pk, &layer.as_ref(), f.rows, Some((shd.device_ptr(), HIDDEN)), yo.device_ptr(), ld).unwrap();
        }
        stream.synchronize().unwrap();
        let (y, sw) = (yo.to_vec().unwrap(), pf.shared_w.to_vec().unwrap());
        let bf = |b: u16| f32::from_bits((b as u32) << 16);
        let mut worst = 0f32;
        for r in 0..f.rows {
            for c in 0..HIDDEN {
                // `routed` is itself BF16-rounded: allow two BF16 roundings of the operands.
                let (a, b) = (routed[r * HIDDEN + c], sw[r] * bf(sh[r * HIDDEN + c]));
                let got = bf(y[r * ld + c]);
                worst = worst.max((got - (a + b)).abs() / (a.abs() + b.abs() + 1e-6));
            }
        }
        eprintln!("prefill {} rows, with shared_y: worst difference {worst:.1e} of |routed| + |sw shared|", f.rows);
        assert!(worst < 2.0 / 256.0, "{worst}");
    }
    eprintln!("prefill {} rows, layer {}: relative L2 error worst row {worst:.2e}, overall {all:.2e}", f.rows, f.layer);
    assert!(all < 5e-3 && worst < 3e-2, "worst row {worst}, overall {all}");
    assert!(run() == out, "not deterministic run to run");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn prefill_512() {
    let Some(b) = local_fixture("moe_prefill_512.bin") else { return };
    check(parse(&b));
}

fn on_demand(rows: usize) {
    let Some(dir) = std::env::var_os("DGX_MOE_PREFILL_REF") else {
        eprintln!("DGX_MOE_PREFILL_REF not set: skipping {rows} rows");
        return;
    };
    let path = std::path::Path::new(&dir).join(format!("moe_prefill_{rows}.bin"));
    check(parse(&std::fs::read(path).unwrap()));
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn prefill_25() {
    on_demand(25);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn prefill_100() {
    on_demand(100);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn prefill_2048() {
    on_demand(2048);
}

#[test]
#[ignore = "about 2 GB of GPU memory; run alone"]
fn prefill_8192() {
    on_demand(8192);
}

/// The tiled W4A16 GEMMs (moe_pf16t_*) against the warp kernels
/// (moe_pf16_*): bit-identical output on the fixture's rows tiled to `rows`
/// with the GPU's own routing, and the time of the routed experts on each path
/// and on the W4A4 path (median of 5; routing excluded).
fn w4a16_tiled(rows: usize) {
    let Some(b) = local_fixture("moe_prefill_512.bin") else { return };
    let f = parse(&b);
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let mk = MoeKernels::load(&module).unwrap();
    let pk = PrefillKernels::load(&module).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    let index = CheckpointIndex::open(&default_checkpoint_dir().unwrap()).unwrap();
    let layer = MoeLayer::from_checkpoint(&ctx, &stream, &mk, &index, f.layer).unwrap();
    let mut pf = Prefill::new(&ctx, rows).unwrap();
    let xs: Vec<u16> = f.x.iter().copied().cycle().take(rows * HIDDEN).collect();
    let x = upload(&ctx, &xs);
    let out = DeviceBuffer::<u16>::alloc(&ctx, rows * HIDDEN).unwrap();
    // mode: 0 W4A4, 1 W4A16 warp kernels, 2 W4A16 tiled.
    let run = |pf: &mut Prefill, mode: u32| {
        pf.w4a16 = mode > 0;
        pf.w4a16_warp = mode == 1;
        let mut ms = Vec::new();
        for _ in 0..5 {
            unsafe { pf.route(&stream, &pk, &layer.as_ref(), x.device_ptr(), rows, false).unwrap() };
            stream.synchronize().unwrap();
            let t0 = std::time::Instant::now();
            unsafe {
                if mode == 0 {
                    pf.run_routed_into(&stream, &pk, &layer.as_ref(), rows, None, out.device_ptr(), HIDDEN).unwrap()
                } else {
                    pf.run_routed16_into(&stream, &pk, &layer.as_ref(), x.device_ptr(), rows, None, out.device_ptr(), HIDDEN).unwrap()
                }
            };
            stream.synchronize().unwrap();
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(f64::total_cmp);
        (out.to_vec().unwrap(), ms[2])
    };
    let (_, t4) = run(&mut pf, 0);
    let (warp, tw) = run(&mut pf, 1);
    let (tiled, tt) = run(&mut pf, 2);
    let differ = warp.iter().zip(&tiled).filter(|(a, b)| a != b).count();
    eprintln!("w4a16 {rows} rows: W4A4 {t4:.2} ms, warp kernels {tw:.2} ms, tiled {tt:.2} ms; {differ} of {} outputs differ", warp.len());
    assert_eq!(differ, 0, "tiled W4A16 is not bit-identical to the warp kernels");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn w4a16_tiled_512() {
    w4a16_tiled(512);
}

#[test]
#[ignore = "about 4 GB of GPU memory; run alone"]
fn w4a16_tiled_sizes() {
    for rows in [1024, 2048, 4096, 8192, 16384] {
        w4a16_tiled(rows);
    }
}

/// H3: `moe_pf_topk` (the prefill router's top-k, `topk_warp`) sends a router row with a NaN or +Inf logit to
/// the experts 0..TOP_K-1 at weight 1/TOP_K each (10 and 0.1 on Qwen3.8, 8 and 0.125 on Qwen4), and leaves every other
/// row exactly as it was. The kernel is launched on its
/// own, on synthetic router logits (no checkpoint, no fixture): a clean launch first, then each poisoned launch into
/// the same output buffers (a row the kernel skipped would keep the clean launch's values), then a clean launch again.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_topk_nonfinite_row_routes_to_first_experts() {
    use dgx_gpu::{LaunchConfig, args};
    const ROWS: usize = 40;
    // A logits row: the experts, the shared-expert gate, then padding up to a multiple of 8 floats (MOE_LOGIT_STRIDE).
    let nexp = dgx_moe::NUM_EXPERTS;
    let stride = (nexp + 1).div_ceil(8) * 8;
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let topk = module.function(c"moe_pf_topk").unwrap();
    let stream = Stream::new(&ctx).unwrap();

    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut clean = vec![0f32; ROWS * stride];
    for r in 0..ROWS {
        for c in 0..=nexp {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            clean[r * stride + c] = ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 8.0;
        }
    }

    let ids_d = DeviceBuffer::<i32>::alloc(&ctx, ROWS * TOP_K).unwrap();
    let w_d = DeviceBuffer::<f32>::alloc(&ctx, ROWS * TOP_K).unwrap();
    let sw_d = DeviceBuffer::<f32>::alloc(&ctx, ROWS).unwrap();
    let run = |logits: &[f32]| {
        let lg = upload(&ctx, logits);
        let (p_lg, rows_i, p_id, p_w, p_sw) = (lg.device_ptr(), ROWS as i32, ids_d.device_ptr(), w_d.device_ptr(), sw_d.device_ptr());
        let cfg = LaunchConfig::linear((ROWS.div_ceil(8) as u32).min(48 * 32), 256);
        unsafe { stream.launch(&topk, &cfg, &mut args![p_lg, rows_i, p_id, p_w, p_sw]).unwrap() };
        stream.synchronize().unwrap();
        let w: Vec<u32> = w_d.to_vec().unwrap().into_iter().map(f32::to_bits).collect();
        let sw: Vec<u32> = sw_d.to_vec().unwrap().into_iter().map(f32::to_bits).collect();
        (ids_d.to_vec().unwrap(), w, sw)
    };

    let (cid, cw, csw) = run(&clean);
    let first: Vec<i32> = (0..TOP_K as i32).collect();
    for r in 0..ROWS {
        assert_ne!(cid[r * TOP_K..(r + 1) * TOP_K], first[..], "clean row {r} routes to experts 0..9 by chance");
        assert!(cw[r * TOP_K..(r + 1) * TOP_K].iter().all(|&b| f32::from_bits(b).is_finite()));
    }
    for (label, row, col, value) in [("NaN", 13, 200, f32::NAN), ("+Inf", 27, 3, f32::INFINITY), ("NaN, last row", ROWS - 1, nexp - 1, f32::NAN)] {
        let mut bad = clean.clone();
        bad[row * stride + col] = value;
        let (id, w, sw) = run(&bad);
        assert_eq!(id[row * TOP_K..(row + 1) * TOP_K], first[..], "{label}: poisoned row {row} ids");
        for k in 0..TOP_K {
            let wk = f32::from_bits(w[row * TOP_K + k]);
            assert!((wk - 1.0 / TOP_K as f32).abs() < 1e-7, "{label}: poisoned row {row} weight {k} is {wk}, want 1/{TOP_K}");
        }
        for r in (0..ROWS).filter(|&r| r != row) {
            assert_eq!(id[r * TOP_K..(r + 1) * TOP_K], cid[r * TOP_K..(r + 1) * TOP_K], "{label}: row {r} ids");
            assert_eq!(w[r * TOP_K..(r + 1) * TOP_K], cw[r * TOP_K..(r + 1) * TOP_K], "{label}: row {r} weights");
            assert_eq!(sw[r], csw[r], "{label}: row {r} shared_w");
        }
        eprintln!("moe_pf_topk nonfinite row {row} ({label}): ids 0..{} weights 1/{TOP_K}, other {} rows bit-identical ({ROWS} rows)", TOP_K - 1, ROWS - 1);
    }
    // No state outlives a poisoned launch.
    assert!(run(&clean) == (cid, cw, csw), "clean launch after the poisoned ones differs");
    eprintln!("moe_pf_topk clean relaunch after poisoned launches: bit-identical ({ROWS} rows)");
}
