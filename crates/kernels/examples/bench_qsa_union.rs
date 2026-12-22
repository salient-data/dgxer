//! Standalone timing of qsa_attend's union step: `qsa_union_test` (the code the attend runs: a bitmap in the idle
//! ring, then only this CTA's split) against the union the attend ran before: `qsa_union_bitmap_test` (MAX_CTX map,
//! the same code and shared memory size as the earlier baseline) in the gated cells, `qsa_union_bitmap_1m_test` in
//! the 512K and 1M readings. Launches CUDA: run it inside a take.
//! `cargo run --release -p dgx-kernels --example bench_qsa_union`
//!
//! Each cell is one sequence of R rows ending at position P. Every row has 512 distinct ascending selections below
//! its tail block, or as many as the context holds. The grid is (24, 2, 1), as in a single-sequence decode attend
//! (24 splits, 2 kv heads). A cell reports two figures per kernel:
//! - the mean time per launch over N back-to-back launches, from events;
//! - the median in-kernel time of CTA (0, 0, 0), from %globaltimer, staging to its split's stored entries.
//!
//! A `phases` line follows each cell: the medians of the union kernel's stage, bitmap + scan and entries phases.
//! The cells at 4K..256K are the gated ones: the `largest delta` line covers them only. The 512K and 1M cells print
//! as `reading rows ...` and get their own `largest delta (readings)` line.

use std::collections::BTreeSet;

use dgx_gpu::{Context, DeviceBuffer, Event, LaunchConfig, Module, Stream, args};
use dgx_kernels::{FATBIN, QSA_UNION_BITMAP_1M_TEST_SMEM, QSA_UNION_BITMAP_TEST_SMEM, QSA_UNION_TEST_SMEM, names, qsa_union_ref as q};

const NSPLIT: u32 = 24;
const NKV: u32 = 2;
const WARMUP: usize = 50;
const N: usize = 1000;
const CLK_RUNS: usize = 101;

fn upload<T: Copy>(ctx: &std::sync::Arc<Context>, data: &[T]) -> DeviceBuffer<T> {
    let mut b = DeviceBuffer::alloc(ctx, data.len().max(1)).unwrap();
    b.copy_from_host(data).unwrap();
    b
}

/// xorshift64, deterministic per seed.
fn rng_below(state: &mut u64, n: u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 11) % n.max(1) as u64) as u32
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

struct Timing {
    us_per_launch: f64,
    kernel_us: f64,
    /// Medians of clk[1] - clk[0], clk[2] - clk[1], clk[3] - clk[2] (the union kernel's phases).
    phases: [f64; 3],
}

#[allow(clippy::too_many_arguments)]
fn time(ctx: &std::sync::Arc<Context>, module: &std::sync::Arc<Module>, stream: &Stream, kernel: &std::ffi::CStr, smem: u32, sel: &DeviceBuffer<i32>, nsel: &DeviceBuffer<i32>, r: i32, pos0: i32) -> (Timing, Vec<i32>) {
    let f = module.function(kernel).unwrap();
    f.set_max_dynamic_shared_mem(smem).unwrap();
    let out = upload(ctx, &vec![-1i32; 1 + q::UNION_MAX]);
    let clk = upload(ctx, &[0u64; 4]);
    let (sp, np, op, null, ck) = (sel.device_ptr(), nsel.device_ptr(), out.device_ptr(), 0u64, clk.device_ptr());
    let cfg = LaunchConfig { grid: (NSPLIT, NKV, 1), block: (256, 1, 1), shared_mem_bytes: smem, pdl: false };
    for _ in 0..WARMUP {
        unsafe { stream.launch(&f, &cfg, &mut args![sp, np, r, pos0, op, null]).unwrap() };
    }
    let (e0, e1) = (Event::new(ctx).unwrap(), Event::new(ctx).unwrap());
    e0.record(stream).unwrap();
    for _ in 0..N {
        unsafe { stream.launch(&f, &cfg, &mut args![sp, np, r, pos0, op, null]).unwrap() };
    }
    e1.record(stream).unwrap();
    e1.synchronize().unwrap();
    let us_per_launch = e1.elapsed_ms_since(&e0).unwrap() as f64 * 1000.0 / N as f64;
    let (mut ks, mut ph) = (Vec::with_capacity(CLK_RUNS), [Vec::new(), Vec::new(), Vec::new()]);
    for _ in 0..CLK_RUNS {
        unsafe { stream.launch(&f, &cfg, &mut args![sp, np, r, pos0, op, ck]).unwrap() };
        stream.synchronize().unwrap();
        let t = clk.to_vec().unwrap();
        let us = |a: usize, b: usize| t[b].wrapping_sub(t[a]) as f64 / 1000.0;
        ks.push(us(0, 3));
        for k in 0..3 {
            ph[k].push(us(k, k + 1));
        }
    }
    let o = out.to_vec().unwrap();
    let u = o[0].max(0) as usize;
    let [a, b, c] = ph;
    (Timing { us_per_launch, kernel_us: median(ks), phases: [median(a), median(b), median(c)] }, o[..1 + u].to_vec())
}

fn main() {
    assert!(dgx_kernels::CEILING.union_tests, "bench_qsa_union: this model's attend has 16-bit block ids and no union test kernels; build with DGX_MODEL=qwen4");
    let ctx = Context::new(0).expect("CUDA context");
    let module = Module::load(&ctx, FATBIN).expect("load fatbin");
    let stream = Stream::new(&ctx).unwrap();
    let qsa_layers = dgx_shapes::LAYERS / 4;
    println!("bench_qsa_union: grid ({NSPLIT}, {NKV}, 1) x 256, {N} launches per figure after {WARMUP} warm-up, median of {CLK_RUNS} in-kernel times; {qsa_layers} QSA layers");
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let (mut worst_launch, mut worst_kernel) = (f64::MIN, f64::MIN);
    let (mut read_launch, mut read_kernel) = (f64::MIN, f64::MIN);
    for &rows in &[1usize, 4, 9] {
        for &ctx_len in &[4096u32, 32768, 131072, 262144, 524288, 1048576] {
            let reading = ctx_len > 262144;
            let pos0 = ctx_len - rows as u32;
            let mut host = vec![0i32; rows * q::TOPK];
            let mut nsel = vec![0i32; rows];
            for r in 0..rows {
                let tb = q::tail_of(pos0 + r as u32).0;
                let k = q::TOPK.min(tb as usize);
                let mut s = BTreeSet::new();
                while s.len() < k {
                    s.insert(rng_below(&mut state, tb));
                }
                for (j, b) in s.into_iter().enumerate() {
                    host[r * q::TOPK + j] = b as i32;
                }
                nsel[r] = k as i32;
            }
            let (sel_d, nsel_d) = (upload(&ctx, &host), upload(&ctx, &nsel));
            let (s, so) = time(&ctx, &module, &stream, names::QSA_UNION_TEST, QSA_UNION_TEST_SMEM, &sel_d, &nsel_d, rows as i32, pos0 as i32);
            // The gated cells time the earlier union exactly as U1B did (its MAX_CTX map); the readings need the 1M map.
            let (bk, bs) = if reading { (names::QSA_UNION_BITMAP_1M_TEST, QSA_UNION_BITMAP_1M_TEST_SMEM) } else { (names::QSA_UNION_BITMAP_TEST, QSA_UNION_BITMAP_TEST_SMEM) };
            let (b, bo) = time(&ctx, &module, &stream, bk, bs, &sel_d, &nsel_d, rows as i32, pos0 as i32);
            let same = if so == bo { "equal" } else { "DIFFER" };
            let (dl, dk) = (s.us_per_launch - b.us_per_launch, s.kernel_us - b.kernel_us);
            if reading {
                read_launch = read_launch.max(dl);
                read_kernel = read_kernel.max(dk);
            } else {
                worst_launch = worst_launch.max(dl);
                worst_kernel = worst_kernel.max(dk);
            }
            println!(
                "{}rows {rows} ctx {ctx_len:>7} U {:>5}: union {:.2} us/launch (kernel {:.2} us), bitmap {:.2} us/launch (kernel {:.2} us), delta {dl:+.2} / {dk:+.2} us; entries {same}",
                if reading { "reading " } else { "" },
                so[0], s.us_per_launch, s.kernel_us, b.us_per_launch, b.kernel_us
            );
            println!("phases rows {rows} ctx {ctx_len}: stage {:.2} us, bitmap + scan {:.2} us, entries {:.2} us (CTA 0 medians, union kernel)", s.phases[0], s.phases[1], s.phases[2]);
        }
    }
    println!("largest delta per QSA layer: {worst_launch:+.2} us/launch, {worst_kernel:+.2} us in-kernel");
    println!(
        "per decode round ({qsa_layers} QSA layers): {:+.1} us/launch basis, {:+.1} us in-kernel basis",
        worst_launch * qsa_layers as f64,
        worst_kernel * qsa_layers as f64
    );
    println!("largest delta (readings, 512K and 1M): {read_launch:+.2} us/launch, {read_kernel:+.2} us in-kernel");
}
