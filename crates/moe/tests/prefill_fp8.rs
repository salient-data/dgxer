//! moe_pf8_* (W8A8 FP8 prefill experts, the MTP layer) against
//! a NumPy reference (see crates/TEST-FIXTURES.md).
//!
//! Only the experts a fixture routes to are packed (slots in ascending expert
//! id, the top-k lists remapped to slots); each is 4.95 MB. The committed
//! fixture `tests/data/moe_prefill_fp8_512e192.bin` routes 512 rows among
//! experts 0..191 (about 1 GB). Fixtures with the real routing are generated
//! on demand into `DGX_MOE_PREFILL_REF` (`moe_prefill_fp8_<rows>.bin`): 25 rows
//! packs 152 experts; 512, 2,048 and 8,192 rows pack 468-512 (2.3-3 GB), so
//! those tests are ignored by default: run them alone, under the GPU lock.

use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Module, Stream};
use dgx_model::{CheckpointIndex, default_checkpoint_dir};
use dgx_moe::prefill::{Fp8LayerRef, Prefill, PrefillKernels, mtp_experts_from_checkpoint};
use dgx_moe::{HIDDEN, NUM_EXPERTS, TOP_K};

/// Qwen4's draft experts are fused BF16 tensors, packed as the draft head's own tests pack them.
#[path = "../../spec/tests/common/mod.rs"]
mod draft_experts;

struct Fixture {
    rows: usize,
    /// Rows route among experts 0..n_exp only (0: all, the real routing).
    n_exp: usize,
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
    assert_eq!((h[0], h[1]), (0x31505246, 0xFFFF), "an FP8 (MTP layer) fixture");
    let (rows, n_exp) = (h[2] as usize, h[3] as usize);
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
    Fixture { rows, n_exp, x, ids, w, out }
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

fn bf16s(b: &DeviceBuffer<u16>, n: usize) -> Vec<f32> {
    let mut v = vec![0u16; n];
    b.copy_to_host(&mut v).unwrap();
    v.into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect()
}

fn check(f: Fixture) {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let pk = PrefillKernels::load(&module).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    let index = CheckpointIndex::open(&default_checkpoint_dir().unwrap()).unwrap();
    let mut used: Vec<usize> = f.ids.iter().map(|&e| e as usize).collect();
    used.sort_unstable();
    used.dedup();
    let mut slot = vec![-1i32; NUM_EXPERTS];
    for (i, &e) in used.iter().enumerate() {
        slot[e] = i as i32;
    }
    let separate: &[usize] = if dgx_shapes::IS_QWEN4 { &[] } else { &used };
    let (router, mut experts) = mtp_experts_from_checkpoint(&ctx, &stream, &module, &index, separate).unwrap();
    if dgx_shapes::IS_QWEN4 {
        experts = draft_experts::pack(&ctx, &module, &stream, &index, &used);
    }
    let layer = Fp8LayerRef { router: router.device_ptr(), experts: experts.device_ptr(), rowscales: 0 };
    let pf = Prefill::new_fp8(&ctx, f.rows).unwrap();
    let remapped: Vec<i32> = f.ids.iter().map(|&e| slot[e as usize]).collect();
    let (x, ids, w) = (upload(&ctx, &f.x), upload(&ctx, &remapped), upload(&ctx, &f.w));

    // Routing on the GPU against the reference's (float64 logits), for the real routing.
    let mut rows_differ = usize::MAX;
    if f.n_exp == 0 {
        unsafe { pf.route_fp8(&stream, &pk, &layer, x.device_ptr(), f.rows, false).unwrap() };
        stream.synchronize().unwrap();
        let (gid, gw) = (pf.topk_id.to_vec().unwrap(), pf.topk_w.to_vec().unwrap());
        rows_differ = (0..f.rows).filter(|&r| gid[r * TOP_K..(r + 1) * TOP_K] != f.ids[r * TOP_K..(r + 1) * TOP_K]).count();
        let werr = (0..f.rows * TOP_K).filter(|&i| gid[i] == f.ids[i]).map(|i| (gw[i] - f.w[i]).abs() / f.w[i]).fold(0f32, f32::max);
        eprintln!("fp8 prefill {} rows: routing differs from the reference in {rows_differ} rows; worst weight error {werr:.1e}", f.rows);
        assert!(rows_differ * 1000 <= f.rows, "{rows_differ} of {} rows route differently", f.rows);
        assert!(werr < 1e-4);
    }

    let run = || {
        unsafe { pf.run_fp8(&stream, &pk, &layer, x.device_ptr(), ids.device_ptr(), w.device_ptr(), f.rows).unwrap() };
        stream.synchronize().unwrap();
        bf16s(&pf.out, f.rows * HIDDEN)
    };
    let out = run();
    let (worst, all) = errors(&out, &f.out);
    eprintln!("fp8 prefill {} rows ({} experts): relative L2 error worst row {worst:.2e}, overall {all:.2e}", f.rows, used.len());
    assert!(all < 5e-3 && worst < 3e-2, "worst row {worst}, overall {all}");
    assert!(run() == out, "not deterministic run to run");

    // The GPU-routed pass with the shared term, when all experts are packed in place.
    if used.len() == NUM_EXPERTS && rows_differ == 0 {
        let ld = HIDDEN + 64;
        let sh: Vec<u16> = (0..f.rows * HIDDEN).map(|i| ((((i * 2654435761) >> 7) % 4096) as u16).wrapping_add(0x3c00) ^ ((i as u16 & 1) << 15)).collect();
        let shd = upload(&ctx, &sh);
        let mut yo = DeviceBuffer::<u16>::alloc(&ctx, f.rows * ld).unwrap();
        // The pass writes HIDDEN of every ld columns; zero the rest, which to_vec copies too.
        yo.memset_u8(0).unwrap();
        unsafe {
            pf.route_fp8(&stream, &pk, &layer, x.device_ptr(), f.rows, false).unwrap();
            pf.run_routed_fp8_into(&stream, &pk, &layer, f.rows, Some((shd.device_ptr(), HIDDEN)), yo.device_ptr(), ld).unwrap();
        }
        stream.synchronize().unwrap();
        let (y, sw) = (yo.to_vec().unwrap(), pf.shared_w.to_vec().unwrap());
        let bf = |b: u16| f32::from_bits((b as u32) << 16);
        let mut worst = 0f32;
        for r in 0..f.rows {
            for c in 0..HIDDEN {
                let (a, b) = (out[r * HIDDEN + c], sw[r] * bf(sh[r * HIDDEN + c]));
                worst = worst.max((bf(y[r * ld + c]) - (a + b)).abs() / (a.abs() + b.abs() + 1e-6));
            }
        }
        eprintln!("fp8 prefill {} rows, GPU routing with shared_y: worst difference {worst:.1e} of |routed| + |sw shared|", f.rows);
        assert!(worst < 2.0 / 256.0, "{worst}");
    }
}

fn on_demand(rows: usize) {
    let Some(dir) = std::env::var_os("DGX_MOE_PREFILL_REF") else {
        eprintln!("DGX_MOE_PREFILL_REF not set: skipping {rows} rows");
        return;
    };
    let path = std::path::Path::new(&dir).join(format!("moe_prefill_fp8_{rows}.bin"));
    check(parse(&std::fs::read(path).unwrap()));
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn fp8_prefill_512_experts_192() {
    let Some(b) = local_fixture("moe_prefill_fp8_512e192.bin") else { return };
    check(parse(&b));
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn fp8_prefill_25() {
    on_demand(25);
}

#[test]
#[ignore = "468 experts, about 2.4 GB of GPU memory; run alone under the GPU lock"]
fn fp8_prefill_all_experts_512() {
    on_demand(512);
}

#[test]
#[ignore = "509 experts, about 2.7 GB of GPU memory; run alone under the GPU lock"]
fn fp8_prefill_2048() {
    on_demand(2048);
}

#[test]
#[ignore = "all 512 experts, about 3 GB of GPU memory; run alone under the GPU lock"]
fn fp8_prefill_8192() {
    on_demand(8192);
}
