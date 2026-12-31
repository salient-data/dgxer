//! The prefill's routing (`Prefill::route`) behind a kernel that writes its rows late.
//!
//! A kernel launched with the early-launch flag may start before the kernel ahead of it has finished, and must wait
//! before it reads what that kernel writes. On the W4A16 path the router is the first kernel of `route`, on the W4A4
//! path the row scales are. This test launches `route` with and without the flag behind `dgx_late_copy_u32`, which lets
//! the next kernel start at once, spins for about a millisecond, and only then replaces the old rows by the good ones.
//! Expert ids, weights and shared weights must equal, bit for bit, those of a launch that waits for everything.
//!
//! Three things keep the test honest. The old rows must route differently than the good ones. A control,
//! `dgx_early_copy_u32`, which reads the late rows without a wait, must see old values. And a mark in the buffer of the
//! row scales shows which path ran: W4A16 leaves it, W4A4 overwrites every row of it. The data is synthetic.
//! The test launches CUDA: run it under the GPU lock.

use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::names;
use dgx_moe::prefill::{Prefill, PrefillKernels};
use dgx_moe::{HIDDEN, MoeLayerRef, ROUTER_OUT, TOP_K};

/// Clock cycles the late write waits: about a millisecond.
const CYCLES: u32 = 2_000_000;
const REPEATS: usize = 32;
/// One tile of the router, and several pieces of work for each of its blocks.
const ROWS: [usize; 2] = [128, 2048];
/// No row scale has these bits: a scale is a positive number.
const MARK: u32 = 0xa5a5_a5a5;

/// The words of `n` BF16 values in [-1, 1).
fn bf16_words(seed: &mut u64, n: usize) -> Vec<u32> {
    assert!(n.is_multiple_of(2));
    let mut one = || {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        let u = (2.0 * ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 1.0).to_bits();
        (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    };
    (0..n / 2).map(|_| one() | one() << 16).collect()
}

fn upload(ctx: &Arc<Context>, words: &[u32]) -> DeviceBuffer<u32> {
    let mut d = DeviceBuffer::alloc(ctx, words.len()).unwrap();
    d.copy_from_host(words).unwrap();
    d
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn route_reads_its_rows_after_they_are_written() {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    let k = PrefillKernels::load(&module).unwrap();
    let (late, early) = (module.function(names::LATE_COPY_U32).unwrap(), module.function(names::EARLY_COPY_U32).unwrap());
    let sync = || stream.synchronize().unwrap();
    // One block per SM. SAFETY of both: the buffers hold n words.
    let copy = |from: &DeviceBuffer<u32>, to: &DeviceBuffer<u32>, n: usize, cycles: u32| unsafe {
        stream.launch(&late, &LaunchConfig::linear(48, 256), &mut args![from.device_ptr(), to.device_ptr(), n as u32, cycles]).unwrap()
    };
    let copy_early = |from: &DeviceBuffer<u32>, to: &DeviceBuffer<u32>, n: usize| unsafe {
        stream.launch(&early, &LaunchConfig::linear(48, 256).with_pdl(true), &mut args![from.device_ptr(), to.device_ptr(), n as u32]).unwrap()
    };

    let mut seed = 0x51_7cc1_b727_2202;
    let router = upload(&ctx, &bf16_words(&mut seed, ROUTER_OUT * HIDDEN));
    // route reads only the router and the input scale of a layer.
    let layer = MoeLayerRef {
        router: router.device_ptr(),
        experts: 0,
        scale2: 0,
        shared: 0,
        input_scale_gu: 1.0 / 2688.0,
        input_scale_dn: 1.0 / 2688.0,
        input_scale_dn_e: None,
    };

    for w4a16 in [true, false] {
        // SAFETY: this program has one test, and no other thread of it reads the environment.
        unsafe { std::env::set_var("DGX_MOE_W4A16", if w4a16 { "1" } else { "0" }) };
        for rows in ROWS {
            let what = format!("{}, {rows} rows", if w4a16 { "W4A16" } else { "W4A4" });
            let n = rows * HIDDEN / 2;
            let (good, old) = (bf16_words(&mut seed, n * 2), bf16_words(&mut seed, n * 2));
            let (good_d, old_d, x) = (upload(&ctx, &good), upload(&ctx, &old), upload(&ctx, &old));
            let mut pf = Prefill::new(&ctx, rows).unwrap();
            pf.row_scales_mut().copy_from_host(&vec![f32::from_bits(MARK); rows]).unwrap();
            // SAFETY: x holds the rows, and every result is read after the stream has ended its work.
            let route = |pdl: bool| unsafe { pf.route(&stream, &k, &layer, x.device_ptr(), rows, pdl).unwrap() };
            let result = || {
                sync();
                let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<u32>>();
                (pf.topk_id.to_vec().unwrap(), bits(pf.topk_w.to_vec().unwrap()), bits(pf.shared_w.to_vec().unwrap()))
            };

            copy(&good_d, &x, n, 0);
            sync();
            route(false);
            let want = result();
            assert_eq!((want.0.len(), want.2.len()), (rows * TOP_K, rows));
            let marks = pf.row_scales().to_vec().unwrap().iter().filter(|v| v.to_bits() == MARK).count();
            assert_eq!(marks, if w4a16 { rows } else { 0 }, "{what}: rows whose mark is left in the buffer of the row scales");

            let (mut control_saw_old, seen) = (0, upload(&ctx, &vec![MARK; n]));
            for i in 0..REPEATS {
                for pdl in [false, true] {
                    copy(&old_d, &x, n, 0);
                    sync();
                    route(false);
                    assert!(result() != want, "{what}: the old rows route as the good ones, so this tests nothing");
                    copy(&good_d, &x, n, CYCLES);
                    route(pdl);
                    assert!(result() == want, "{what}, early launch {pdl}, repeat {i}: another routing than a launch that waits");
                }
                copy(&old_d, &x, n, 0);
                sync();
                copy(&good_d, &x, n, CYCLES);
                copy_early(&x, &seen, n);
                sync();
                control_saw_old += usize::from(seen.to_vec().unwrap() != good);
            }
            eprintln!("{what}: {REPEATS} repeats equal, with and without the early launch; the control read old rows in {control_saw_old}");
            assert!(control_saw_old > 0, "{what}: the control never read old rows, so the write was not late");
        }
    }
}
