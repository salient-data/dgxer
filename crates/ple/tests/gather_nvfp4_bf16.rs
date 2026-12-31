//! `ple_gather_nvfp4_bf16` (kernels/ple.cu, Qwen4 build) against the CPU rule, for all 16 codes times all 256 scale bytes,
//! through a pinned row cache whose slots are gathered out of order. Needs a GPU: run with --ignored.

use dgx_gpu::{Context, DeviceBuffer, HostBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::names;
use dgx_ple::table::f32_to_bf16_rne;
use dgx_ple::{NUM_HEADS, e2m1_to_f32, fp8_e4m3fn_to_f32};

const HEAD: usize = dgx_shapes::PLE_HEAD;
const SLOT: usize = 80;
const TOKENS: usize = 32;

/// Slot `s` holds the scale bytes 8s .. 8s+7 (mod 256); value i of each 16-value block has code i, then rotated by the slot.
fn code(slot: usize, i: usize) -> u8 {
    ((i + slot / 32) % 16) as u8
}

fn scale(slot: usize, block: usize) -> u8 {
    (slot * 8 + block) as u8
}

#[test]
#[ignore]
fn all_codes_and_scales_match_the_cpu_rule() {
    if !dgx_shapes::IS_QWEN4 {
        return; // the kernel is not compiled for Qwen3.8
    }
    assert_eq!((HEAD, dgx_ple::NV_ROW_BYTES), (128, SLOT));
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    let f = module.function(names::PLE_GATHER_NVFP4_BF16).unwrap();
    let slots = TOKENS * NUM_HEADS;

    let mut rows = vec![0u8; slots * SLOT];
    for (s, row) in rows.chunks_exact_mut(SLOT).enumerate() {
        for i in 0..HEAD {
            row[i / 2] |= code(s, i) << (4 * (i % 2));
        }
        for b in 0..HEAD / 16 {
            row[HEAD / 2 + b] = scale(s, b);
        }
        row[HEAD / 2 + HEAD / 16..].fill(0xEE); // the padding is not read
    }
    // An odd multiplier permutes the 512 slots.
    let order: Vec<u32> = (0..slots).map(|i| ((i * 205 + 7) % slots) as u32).collect();
    let pinned = |bytes: &[u8]| {
        let b = HostBuffer::<u8>::alloc_zeroed(&ctx, bytes.len()).unwrap();
        // SAFETY: the buffer has that many bytes and nothing else uses it yet.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.as_slice().as_ptr() as *mut u8, bytes.len()) };
        b
    };
    let cache = pinned(&rows);
    let ids = pinned(&order.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>());

    for scale2 in [0.000_854_492_187_5f32, 0.001_234_567_9] {
        let mut out = DeviceBuffer::<u16>::alloc(&ctx, slots * HEAD).unwrap();
        out.memset_u8(0xA5).unwrap();
        let (c, i, o) = (cache.device_ptr(), ids.device_ptr(), out.device_ptr());
        let cfg = LaunchConfig::linear(TOKENS as u32, (NUM_HEADS * HEAD * 2 / 16) as u32);
        // SAFETY: the kernel reads `slots` slots of `cache` and ids, and writes slots * HEAD BF16 values.
        unsafe { stream.launch(&f, &cfg, &mut args![c, i, o, scale2]).unwrap() };
        stream.synchronize().unwrap();
        let mut got = vec![0u16; slots * HEAD];
        out.copy_to_host(&mut got).unwrap();
        let mut seen = vec![false; 16 * 256];
        for (at, &s) in order.iter().enumerate() {
            for v in 0..HEAD {
                let (cd, sc) = (code(s as usize, v), scale(s as usize, v / 16));
                seen[cd as usize * 256 + sc as usize] = true;
                let want = f32_to_bf16_rne(e2m1_to_f32(cd) * (fp8_e4m3fn_to_f32(sc) * scale2));
                let g = got[at * HEAD + v];
                let nan = |b: u16| b & 0x7FFF > 0x7F80;
                assert!(g == want || (nan(g) && nan(want)), "code {cd} scale byte {sc:#04x} scale2 {scale2}: {g:#06x}, not {want:#06x}");
            }
        }
        assert!(seen.iter().all(|&x| x), "every code with every scale byte");
    }
}
