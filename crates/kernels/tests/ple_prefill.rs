//! `ple_pf_kv` (the PLE key/value projection for prefill) against the decode
//! kernel `ple_kv` on the same random rows and weights: both are BF16 products
//! with FP32 accumulation, so they agree to within a BF16 rounding step.

mod common;

use common::*;
use dgx_gpu::{LaunchConfig, Stream, args};
use dgx_kernels::names;

const H: usize = 2560;
const C: usize = 4 * H;

/// dgx_ple::kv_weights::tile, copied: [tile][kb][j][lane][8].
fn tile(key: &[u16], value: &[u16]) -> Vec<u16> {
    let row = |r: usize| if r < C { &key[r * H..][..H] } else { &value[(r - C) * H..][..H] };
    let mut out = Vec::with_capacity(key.len() + value.len());
    for t in 0..(C + H) / 16 {
        for kb in 0..H / 64 {
            for j in 0..4 {
                for lane in 0..32 {
                    let (g, q) = (lane / 4, lane % 4);
                    let r = 16 * t + g + 8 * (j / 2);
                    out.extend_from_slice(&row(r)[64 * kb + 16 * q + 8 * (j % 2)..][..8]);
                }
            }
        }
    }
    out
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn ple_pf_kv_matches_decode_kernel() {
    let rows = 300;
    let mut x = 0x9e3779b9u32;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    // Weights ~ N(0, 0.02)-ish BF16, rows of FP8 codes with exponents 4..10 (no NaN codes).
    let mut wgen = |n: usize| -> Vec<u16> { (0..n).map(|_| f32_to_bf16(((rnd() % 2001) as f32 - 1000.0) * 4e-5)).collect() };
    let (key_w, value_w) = (wgen(C * H), wgen(H * H));
    let tiled = tile(&key_w, &value_w);
    let e8: Vec<u8> = (0..rows * H).map(|_| {
        let h = rnd();
        ((h & 0x80) | ((4 + (h >> 8) % 7) << 3) | ((h >> 12) & 7)) as u8
    }).collect();
    let scale = 0.0625f32;

    let (ctx, module) = setup();
    let stream = Stream::new(&ctx).unwrap();
    let (e8_d, w_d) = (upload(&ctx, &e8), upload(&ctx, &tiled));
    let (key_a, val_a) = (zeros::<u16>(&ctx, rows * C), zeros::<u16>(&ctx, rows * H));
    let (key_b, val_b) = (zeros::<u16>(&ctx, rows * C), zeros::<u16>(&ctx, rows * H));
    let pf = module.function(names::PLE_PF_KV).unwrap();
    pf.set_max_dynamic_shared_mem(dgx_kernels::PLE_PF_KV_SMEM).unwrap();
    let (ep, sc, rr, wp, kp, vp) = (e8_d.device_ptr(), scale, rows as i32, w_d.device_ptr(), key_a.device_ptr(), val_a.device_ptr());
    let cfg = LaunchConfig { grid: (rows.div_ceil(256) as u32, 100, 1), block: (256, 1, 1), shared_mem_bytes: dgx_kernels::PLE_PF_KV_SMEM, pdl: true };
    // Qwen4 builds take a row-scale pointer last (kernels/shapes.cuh DGX_RS_PARAM); 0 = none (here and below).
    unsafe { dgx_gpu::launch_plus!(stream, &pf, &cfg, dgx_shapes::IS_QWEN4, 0u64; ep, sc, rr, wp, kp, vp).unwrap() };
    // Decode kernel, 32 rows at a time.
    let kv = module.function(names::PLE_KV).unwrap();
    kv.set_max_dynamic_shared_mem(32 * 2624).unwrap();
    for r0 in (0..rows).step_by(32) {
        let n = 32.min(rows - r0);
        let (ep, kp, vp, nr) = (e8_d.device_ptr() + (r0 * H) as u64, key_b.device_ptr() + (r0 * C * 2) as u64, val_b.device_ptr() + (r0 * H * 2) as u64, n as u32);
        let cfg = LaunchConfig { grid: (48, 1, 1), block: (17 * 32, 1, 1), shared_mem_bytes: (n.div_ceil(8) * 8 * 2624) as u32, pdl: true };
        unsafe { dgx_gpu::launch_plus!(stream, &kv, &cfg, dgx_shapes::IS_QWEN4, 0u64; ep, scale, wp, kp, vp, nr).unwrap() };
    }
    stream.synchronize().unwrap();
    for (what, a, b) in [("key", &key_a, &key_b), ("value", &val_a, &val_b)] {
        let d = compare(&bf16s(&a.to_vec().unwrap()), &bf16s(&b.to_vec().unwrap()), 2.0 / 256.0, 1.0 / 1024.0);
        println!("{what}: {d:?}");
        assert_eq!(d.bad, 0, "{what}: {d:?}");
    }
}
