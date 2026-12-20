//! The cost of DGX_MEM_TRACE's bookkeeping, on the CPU (no GPU, no CUDA call).
//!
//!   cargo run --release -p dgx-gpu --example memtrace_cost
//!
//! Prints ns per call for: the flag read every allocation and free pays when tracing is off; one recorded
//! alloc+free pair with tracing on (a fresh tracker, so the global one is untouched); and one MemAvailable sample
//! (`/proc/meminfo` read and parse), which a traced prefill pass takes at its begin, after each layer and at its end.

use std::hint::black_box;
use std::panic::Location;
use std::time::Instant;

use dgx_gpu::memtrace::{self, Kind, Tracker};

fn per_call(n: u64, f: impl FnMut(u64)) -> f64 {
    let mut f = f;
    let t = Instant::now();
    for i in 0..n {
        f(i);
    }
    t.elapsed().as_nanos() as f64 / n as f64
}

fn main() {
    let on = memtrace::enabled();
    let n = 2_000_000u64;
    let flag = per_call(n, |_| {
        black_box(memtrace::enabled());
    });
    let t = Tracker::new();
    // A live set like a booted engine's: a few hundred blocks.
    for p in 0..400u64 {
        t.alloc(Kind::Device, 0x10_0000 + p * 0x1000, 1 << 20, Location::caller());
    }
    let at = Location::caller();
    let pair = per_call(n, |i| {
        let p = 0x1_0000_0000 + (i & 0xff) * 0x1000;
        t.alloc(Kind::Device, p, 4096, at);
        t.free(Kind::Device, p);
    });
    let mark = per_call(n / 10, |_| {
        black_box(t.mark());
        black_box(t.since_mark());
    });
    let avail_n = 20_000u64;
    let avail = per_call(avail_n, |_| {
        black_box(memtrace::mem_available_kib());
    });
    println!("memtrace_cost: DGX_MEM_TRACE={} (enabled() = {on}); {n} iterations", std::env::var("DGX_MEM_TRACE").unwrap_or_default());
    println!("  flag read (every alloc and free, tracing off):     {flag:.2} ns");
    println!("  recorded alloc+free pair (tracing on, 400 live):   {pair:.1} ns");
    println!("  mark + since_mark (twice per traced pass):         {mark:.1} ns");
    println!("  MemAvailable sample (layers + 2 per traced pass):  {:.1} us", avail / 1e3);
}
