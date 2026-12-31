//! Driver-wrapper smoke tests on the real GPU. Each test allocates under 1 GB
//! and finishes in well under a second.

use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Event, HostBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::names;

fn setup() -> (Arc<Context>, Arc<Module>) {
    let ctx = Context::new(0).expect("CUDA context");
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).expect("load fatbin");
    (ctx, module)
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn device_is_sm_121() {
    let (ctx, _) = setup();
    assert_eq!(ctx.compute_capability().unwrap(), (12, 1));
    assert_eq!(ctx.sm_count().unwrap(), 48);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn launch_pdl_chain_into_mapped_host_memory() {
    let (ctx, module) = setup();
    let fill = module.function(names::FILL_IOTA_U32).unwrap();
    let affine = module.function(names::AFFINE_U32).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    let n: u32 = 1 << 20;
    let tmp = DeviceBuffer::<u32>::alloc(&ctx, n as usize).unwrap();
    let out = HostBuffer::<u32>::alloc_zeroed(&ctx, n as usize).unwrap();
    let cfg = LaunchConfig::linear(n.div_ceil(256), 256);
    let (tmp_p, out_p) = (tmp.device_ptr(), out.device_ptr());
    let (base, mul, add) = (7u32, 3u32, 11u32);
    unsafe {
        stream.launch(&fill, &cfg, &mut args![tmp_p, base, n]).unwrap();
        // PDL launch: correct only if griddepcontrol.wait orders it after `fill`.
        stream.launch(&affine, &cfg.with_pdl(true), &mut args![tmp_p, out_p, mul, add, n]).unwrap();
    }
    stream.synchronize().unwrap();
    let bad = out.as_slice().iter().enumerate().filter(|&(i, &v)| v != (base + i as u32) * mul + add).count();
    assert_eq!(bad, 0);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn graph_capture_and_replay() {
    let (ctx, module) = setup();
    let fill = module.function(names::FILL_IOTA_U32).unwrap();
    let affine = module.function(names::AFFINE_U32).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    let n: u32 = 4096;
    let a = DeviceBuffer::<u32>::alloc(&ctx, n as usize).unwrap();
    let mut b = DeviceBuffer::<u32>::alloc(&ctx, n as usize).unwrap();
    b.memset_u8(0).unwrap();
    let cfg = LaunchConfig::linear(n.div_ceil(256), 256);
    let (ap, bp) = (a.device_ptr(), b.device_ptr());
    let (base, mul, add) = (1u32, 2u32, 5u32);

    stream.begin_capture().unwrap();
    unsafe {
        stream.launch(&fill, &cfg, &mut args![ap, base, n]).unwrap();
        stream.launch(&affine, &cfg.with_pdl(true), &mut args![ap, bp, mul, add, n]).unwrap();
    }
    let graph = stream.end_capture().unwrap();
    assert_eq!(graph.node_count().unwrap(), 2);
    let exec = graph.instantiate().unwrap();
    // Capture does not execute: b is still zero.
    assert!(b.to_vec().unwrap().iter().all(|&v| v == 0));
    for _ in 0..3 {
        exec.launch(&stream).unwrap();
    }
    stream.synchronize().unwrap();
    let got = b.to_vec().unwrap();
    assert!(got.iter().enumerate().all(|(i, &v)| v == (base + i as u32) * mul + add));
}

/// Streaming-read bandwidth over a 512 MiB cuMemAlloc buffer. Prints it;
/// fails only far below the hardware's rate (a broken kernel or a contended GPU), since the
/// GPU may be shared with other work.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn stream_read_bandwidth_512mib() {
    let (ctx, module) = setup();
    let probe = module.function(names::STREAM_READ).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    let bytes: usize = 512 << 20;
    let mut src = DeviceBuffer::<u8>::alloc(&ctx, bytes).unwrap();
    src.memset_u8(0x5a).unwrap();
    let sms = ctx.sm_count().unwrap();
    let n_vec = (bytes / 16) as u64;
    let src_p = src.device_ptr();

    let mut results = Vec::new();
    for blocks_per_sm in [1u32, 2, 4] {
        let grid = sms * blocks_per_sm;
        let mut sink = DeviceBuffer::<u32>::alloc(&ctx, grid as usize).unwrap();
        sink.memset_u8(0).unwrap();
        let sink_p = sink.device_ptr();
        let cfg = LaunchConfig::linear(grid, 512);
        let launch = || unsafe { stream.launch(&probe, &cfg, &mut args![src_p, n_vec, sink_p]).unwrap() };
        for _ in 0..3 {
            launch();
        }
        let (t0, t1) = (Event::new(&ctx).unwrap(), Event::new(&ctx).unwrap());
        let iters = 20;
        t0.record(&stream).unwrap();
        for _ in 0..iters {
            launch();
        }
        t1.record(&stream).unwrap();
        t1.synchronize().unwrap();
        let ms = t1.elapsed_ms_since(&t0).unwrap() as f64;
        let gbps = (bytes as f64 * iters as f64) / (ms * 1e-3) / 1e9;
        println!("stream_read grid={grid} ({blocks_per_sm}/SM) block=512 bytes={bytes}: {gbps:.1} GB/s ({:.3} ms/pass)", ms / iters as f64);
        // XOR of every 32-bit word of 0x5a5a5a5a over an even word count is 0.
        assert!(sink.to_vec().unwrap().iter().fold(0, |a, &x| a ^ x) == 0);
        results.push(gbps);
    }
    let best = results.iter().cloned().fold(0.0, f64::max);
    assert!(best > 200.0, "streaming read reached only {best:.1} GB/s");
}
