//! What the tests of Muse Glimmer's own kernels share: launches with guarded outputs, an input that arrives late, random numbers, comparisons of
//! bits, and the steps that IEEE 754 fixes as the kernels take them.
#![allow(dead_code)]

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, CString, c_void};
use std::sync::Arc;
use std::time::Instant;

use dgx_gpu::{Context, DeviceBuffer, Function, LaunchConfig, Module, Stream, args};

use super::common::{bf16_to_f32, f32_to_bf16, setup, upload};

pub const NAN16: u16 = 0x7fc0;
/// Half a unit in the last place of 1 in FP32.
pub const U: f64 = 1.0 / (1u64 << 24) as f64;

pub struct Rng(pub u64);

impl Rng {
    pub fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 16) % n as u64) as usize
    }
    pub fn sign(&mut self) -> f32 {
        if self.below(2) == 0 { 1.0 } else { -1.0 }
    }
    /// Near a bell curve with a spread of about 1.
    pub fn bell(&mut self) -> f32 {
        (0..12).map(|_| self.below(1 << 20) as f32 / (1 << 20) as f32).sum::<f32>() - 6.0
    }
}

pub fn to_bf(v: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(v))
}

/// Equal bits; every NaN equals every other.
pub trait Bits: Copy + std::fmt::Debug {
    fn same(self, o: Self) -> bool;
}
impl Bits for u16 {
    fn same(self, o: u16) -> bool {
        self == o || (bf16_to_f32(self).is_nan() && bf16_to_f32(o).is_nan())
    }
}
impl Bits for f32 {
    fn same(self, o: f32) -> bool {
        self.to_bits() == o.to_bits() || (self.is_nan() && o.is_nan())
    }
}
impl Bits for u32 {
    fn same(self, o: u32) -> bool {
        self == o
    }
}

/// How many places differ. Panics on different lengths and on nothing to compare.
pub fn differ<T: Bits>(a: &[T], b: &[T]) -> usize {
    assert!(a.len() == b.len() && !a.is_empty(), "{} against {}", a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| !x.same(**y)).count()
}

/// 1 / sqrt(mean of squares + eps), as the kernels compute it: lane l's k-th value is v[at(warp, l, k)], fused and rising; then the lanes over the
/// distances 16 to 1; then the warps in turn. NaN if the sum is not finite. Also gives the sum of squares.
pub fn inverse(v: &[f32], warps: usize, per: usize, eps: f32, at: impl Fn(usize, usize, usize) -> usize) -> f32 {
    let mut s = 0f32;
    for w in 0..warps {
        let mut lanes = [0f32; 32];
        for (l, sum) in lanes.iter_mut().enumerate() {
            for k in 0..per {
                let x = v[at(w, l, k)];
                *sum = x.mul_add(x, *sum);
            }
        }
        for o in [16, 8, 4, 2, 1] {
            let old = lanes;
            for l in 0..32 {
                lanes[l] = old[l] + old[l ^ o];
            }
        }
        s = if w == 0 { lanes[0] } else { s + lanes[0] };
    }
    if !(s <= f32::MAX) {
        return f32::NAN;
    }
    1.0 / (s / v.len() as f32 + eps).sqrt()
}

/// The largest error in units of its limit, and how many lie above it. NaN lies above.
#[derive(Clone, Copy, Debug, Default)]
pub struct Within {
    pub outside: usize,
    pub largest: f64,
    pub n: usize,
}

impl Within {
    pub fn add(&mut self, got: f64, exact: f64, limit: f64) {
        let e = (got - exact).abs();
        self.n += 1;
        if !(e <= limit) {
            self.outside += 1;
        }
        let share = if e == 0.0 { 0.0 } else { e / limit };
        self.largest = if share.is_nan() { f64::INFINITY } else { self.largest.max(share) };
    }
    pub fn join(&mut self, o: Within) {
        *self = Within { outside: self.outside + o.outside, largest: self.largest.max(o.largest), n: self.n + o.n };
    }
}

pub struct Gpu {
    pub ctx: Arc<Context>,
    pub module: Arc<Module>,
    pub stream: Arc<Stream>,
    functions: RefCell<BTreeMap<CString, Function>>,
    /// Kernels that have run, the start of a late copy that waits for its follower, and each kernel's late launches: in time, all.
    seen: RefCell<BTreeSet<CString>>,
    late: Cell<Option<Instant>>,
    in_time: RefCell<BTreeMap<CString, (usize, usize)>>,
}

/// Clock cycles that a late write waits, and the seconds that a launch may take to come in time. The clock stays below 3.3 GHz, so the wait is
/// longer than that.
const CYCLES: u32 = 3_000_000;
const IN_TIME: f64 = 0.9e-3;

/// An output buffer: every value has the bits of `untouched` before the launch, and a guard stands behind the end.
pub struct Out<T: Copy> {
    pub buf: DeviceBuffer<T>,
    n: usize,
    untouched: T,
}

const GUARD: usize = 256;

impl<T: Copy + PartialEq> Out<T> {
    pub fn new(gpu: &Gpu, n: usize, untouched: T) -> Self {
        Out { buf: upload(&gpu.ctx, &vec![untouched; n + GUARD]), n, untouched }
    }
    pub fn ptr(&self) -> u64 {
        self.buf.device_ptr()
    }
    pub fn read(&self) -> Vec<T> {
        let mut v = self.buf.to_vec().unwrap();
        assert!(v[self.n..].iter().all(|x| *x == self.untouched), "wrote past the output");
        v.truncate(self.n);
        v
    }
}

impl Gpu {
    pub fn new() -> Self {
        let (ctx, module) = setup();
        Gpu::on(ctx, module)
    }

    pub fn on(ctx: Arc<Context>, module: Arc<Module>) -> Self {
        let stream = Arc::new(Stream::new(&ctx).unwrap());
        Gpu { stream, ctx, module, functions: RefCell::default(), seen: RefCell::default(), late: Cell::default(), in_time: RefCell::default() }
    }

    pub fn launch(&self, name: &CStr, grid: (u32, u32), block: u32, smem: u32, pdl: bool, args: &mut [*mut c_void]) {
        let mut known = self.functions.borrow_mut();
        let f = known.entry(name.to_owned()).or_insert_with(|| self.module.function(name).unwrap());
        if smem > 0 {
            f.set_max_dynamic_shared_mem(smem).unwrap();
        }
        let cfg = LaunchConfig { grid: (grid.0, grid.1, 1), block: (block, 1, 1), shared_mem_bytes: smem, pdl };
        unsafe { self.stream.launch(f, &cfg, args).unwrap() };
        self.queued(name);
    }

    /// Puts a kernel ahead that lets the next one start at once and writes `right` over `buf` about a millisecond later. Until then `buf` holds
    /// what it held before. The launch behind it has to use the early start (`pdl`), and it must come in time: the first launch of a kernel loads its
    /// code, which can take longer than the wait. So [`Gpu::queued`] refuses a kernel that has not run before, and counts the launches in time.
    pub fn arrives_late(&self, buf: &DeviceBuffer<u32>, right: &DeviceBuffer<u32>) {
        assert_eq!(buf.len(), right.len());
        let t = Instant::now();
        self.copy_late(buf, right, CYCLES);
        self.late.set(Some(t));
    }

    fn copy_late(&self, buf: &DeviceBuffer<u32>, right: &DeviceBuffer<u32>, cycles: u32) {
        let (from, to, n) = (right.device_ptr(), buf.device_ptr(), right.len() as u32);
        self.launch(dgx_kernels::names::LATE_COPY_U32, (48, 1), 256, 0, false, &mut args![from, to, n, cycles]);
    }

    /// To call right after each launch of `name`. Behind [`Gpu::arrives_late`] it notes whether the launch came while the input was still old.
    pub fn queued(&self, name: &CStr) {
        let known = !self.seen.borrow_mut().insert(name.to_owned());
        if let Some(t) = self.late.take() {
            assert!(known, "{name:?}: the first launch of a kernel must not be the late one");
            let mut all = self.in_time.borrow_mut();
            let (yes, n) = all.entry(name.to_owned()).or_default();
            (*yes, *n) = (*yes + usize::from(t.elapsed().as_secs_f64() < IN_TIME), *n + 1);
        }
    }

    /// Prints for each kernel how many of its late launches came in time. Most must: the others say nothing about the wait.
    pub fn late_report(&self) {
        for (name, (yes, n)) in self.in_time.borrow().iter() {
            println!("G5 LATE {}: {yes} of {n} launches came while the input was still old", name.to_str().unwrap());
            assert!(4 * yes >= 3 * n, "{name:?}: too few launches in time");
        }
    }

    /// The control of [`Gpu::arrives_late`]: a copy that does not wait must read what stood there before. Otherwise the input was not late, and a
    /// kernel that forgets to wait would pass. Both kernels run once before, so that their code is loaded.
    pub fn late_control(&self) {
        let (n, tries) = (4096usize, 8);
        let (old, new) = (upload(&self.ctx, &vec![1u32; n]), upload(&self.ctx, &vec![2u32; n]));
        let early = |buf: &DeviceBuffer<u32>, pdl: bool| {
            let out = upload(&self.ctx, &vec![0u32; n]);
            let (from, to, count) = (buf.device_ptr(), out.device_ptr(), n as u32);
            self.launch(dgx_kernels::names::EARLY_COPY_U32, (48, 1), 256, 0, pdl, &mut args![from, to, count]);
            out
        };
        self.copy_late(&old, &new, 0);
        let out = early(&old, false);
        self.done();
        assert!(out.to_vec().unwrap() == vec![2; n]);
        let mut stale = 0;
        for _ in 0..tries {
            let live = upload(&self.ctx, &vec![1u32; n]);
            self.arrives_late(&live, &new);
            let out = early(&live, true);
            self.done();
            assert!(live.to_vec().unwrap() == vec![2; n], "the late values never came");
            stale += usize::from(out.to_vec().unwrap().contains(&1));
        }
        println!("G5 CONTROL a kernel that does not wait read old values in {stale} of {tries} tries");
        assert!(4 * stale >= 3 * tries, "the late input is not late");
        self.in_time.borrow_mut().clear();
    }

    pub fn done(&self) {
        self.stream.synchronize().unwrap();
    }
}

/// Pairs of BF16 values, or FP32 values, as the words that [`Gpu::arrives_late`] copies.
pub fn words16(v: &[u16]) -> Vec<u32> {
    v.chunks_exact(2).map(|p| p[0] as u32 | (p[1] as u32) << 16).collect()
}
pub fn words32(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `rows` of `n` values each, `ld` apart, with `fill` between them.
pub fn wide<T: Copy>(v: &[T], n: usize, ld: usize, fill: T) -> Vec<T> {
    v.chunks_exact(n).flat_map(|r| r.iter().copied().chain(std::iter::repeat_n(fill, ld - n))).collect()
}
/// The rows out of [`wide`]; what stands between them must be untouched.
pub fn narrow<T: Copy + PartialEq + std::fmt::Debug>(v: &[T], n: usize, ld: usize, fill: T) -> Vec<T> {
    v.chunks_exact(ld).flat_map(|r| {
        assert!(r[n..].iter().all(|x| *x == fill), "wrote between two rows");
        r[..n].iter().copied()
    }).collect()
}

/// A file of exact sums, 64 rows: `CASE.USE.x` holds BF16 bits, `CASE.USE.y` f64, here rounded to FP32.
pub fn exact_x(dir: &str, name: &str) -> Vec<u16> {
    read(dir, &format!("{name}.x")).chunks_exact(2).map(|b| u16::from_le_bytes(b.try_into().unwrap())).collect()
}
pub fn exact_y(dir: &str, name: &str) -> Vec<f32> {
    read(dir, &format!("{name}.y")).chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap()) as f32).collect()
}
fn read(dir: &str, name: &str) -> Vec<u8> {
    std::fs::read(format!("{dir}/{name}")).unwrap_or_else(|e| panic!("{dir}/{name}: {e}"))
}

pub fn var(n: &str) -> String {
    std::env::var(n).unwrap_or_else(|_| panic!("{n} is not set"))
}

/// Row counts of G5's rule 3; the long ones only for kernels that also serve prompts.
pub const COUNTS: [usize; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 33, 63, 64, 65, 4095, 4096];

/// f(0), f(1), .. in order, computed by eight threads.
pub fn spread<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut all: Vec<(usize, T)> = std::thread::scope(|s| {
        let run: Vec<_> = (0..8.min(n)).map(|_| s.spawn(|| {
            let mut out = Vec::new();
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    return out;
                }
                out.push((i, f(i)));
            }
        })).collect();
        run.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    all.sort_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}
