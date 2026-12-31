//! The prefill's hyper-connection up kernels behind a kernel that writes one of their inputs late.
//!
//! A kernel launched with the early-launch flag may start before the kernel ahead of it has finished, and must wait
//! before it reads what that kernel writes. The engine launches `pf_hc_up` and `pf_hc_up_w16` without the flag; this
//! test sets it, so that their waits are proven before anything relies on them. The kernel ahead is
//! `dgx_late_copy_u32`: it lets the next kernel start at once, spins for about a millisecond, and only then replaces the
//! old values (zeros) of one input. The same kernel has just read those old values, so that a cache may hold them. The
//! result must equal, bit for bit, that of a launch that waits for everything. The data is synthetic.
//!
//! Every input is proven twice. The old values must give another result than the good ones, and a control,
//! `dgx_early_copy_u32`, which reads the late data without a wait, must see old values. Both kernels exist for every
//! model. Left out: the up weight, its scales and the norm weight, which nothing writes during a pass; and the scalars.
//! Every test launches CUDA: run them under the GPU lock.

use std::sync::{Arc, Mutex, MutexGuard};

use dgx_gpu::{Context, DeviceBuffer, Function, LaunchConfig, Module, Stream, args};
use dgx_kernels::{dense, dense::bf16w, names, prefill as pf};

const HS: usize = dgx_shapes::HIDDEN;
const HC: usize = dgx_shapes::HC;
const HD: usize = dgx_shapes::XW;
const RANK: usize = dgx_shapes::RANK;
/// Rows: two 64-row tiles.
const M: usize = 128;

/// Clock cycles the late write waits: about a millisecond.
const CYCLES: u32 = 2_000_000;
const REPEATS: usize = 32;
/// Fills the output before each launch, so that a kernel that writes nothing cannot pass.
const UNSET: u32 = 0xa5a5_a5a5;

/// One test at a time.
static GPU: Mutex<()> = Mutex::new(());

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value in [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// The words of `n` BF16 values in [-1, 1).
    fn bf16_words(&mut self, n: usize) -> Vec<u32> {
        assert!(n.is_multiple_of(2));
        let mut one = || {
            let u = (2.0 * self.unit() - 1.0).to_bits();
            (u + 0x7FFF + ((u >> 16) & 1)) >> 16
        };
        (0..n / 2).map(|_| one() | one() << 16).collect()
    }

    /// The words of `n` FP8 bytes, none of them a NaN (bit 3 of each is clear).
    fn fp8_words(&mut self, n: usize) -> Vec<u32> {
        assert!(n.is_multiple_of(4));
        (0..n / 4).map(|_| (self.next() >> 32) as u32 & 0xf7f7_f7f7).collect()
    }
}

/// The words of a scale array `[2][..]`: every scale, then every inverse scale.
fn scale_words(floats: usize) -> Vec<u32> {
    (0..floats).map(|i| if i < floats / 2 { 1.0f32 / 448.0 } else { 448.0 }.to_bits()).collect()
}

struct Env {
    stream: Stream,
    late: Function,
    early: Function,
    module: Arc<Module>,
    ctx: Arc<Context>,
    _gpu: MutexGuard<'static, ()>,
}

/// One input of the kernel under test: the buffer it reads, and its good contents.
struct Input {
    name: &'static str,
    live: DeviceBuffer<u32>,
    good: DeviceBuffer<u32>,
    zeros: DeviceBuffer<u32>,
    words: Vec<u32>,
}

impl Env {
    fn new() -> Self {
        let gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let ctx = Context::new(0).unwrap();
        let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
        let (late, early) = (module.function(names::LATE_COPY_U32).unwrap(), module.function(names::EARLY_COPY_U32).unwrap());
        Self { stream: Stream::new(&ctx).unwrap(), late, early, module, ctx, _gpu: gpu }
    }

    fn sync(&self) {
        self.stream.synchronize().unwrap();
    }

    fn upload(&self, words: &[u32]) -> DeviceBuffer<u32> {
        let mut d = DeviceBuffer::alloc(&self.ctx, words.len()).unwrap();
        d.copy_from_host(words).unwrap();
        d
    }

    fn input(&self, name: &'static str, words: Vec<u32>) -> Input {
        assert!(words.iter().any(|&w| w != 0), "{name}: the good values must differ from the old ones");
        let zeros = vec![0; words.len()];
        Input { name, live: self.upload(&zeros), good: self.upload(&words), zeros: self.upload(&zeros), words }
    }

    /// Launches the copy that lets the next kernel start, waits `cycles`, and then writes. One block per SM.
    fn copy_late(&self, from: &DeviceBuffer<u32>, to: &DeviceBuffer<u32>, n: usize, cycles: u32) {
        let (from, to, n) = (from.device_ptr(), to.device_ptr(), n as u32);
        // SAFETY: both buffers hold n words.
        unsafe { self.stream.launch(&self.late, &LaunchConfig::linear(48, 256), &mut args![from, to, n, cycles]).unwrap() };
    }

    /// Copies a buffer's words and waits.
    fn set(&self, from: &DeviceBuffer<u32>, to: &DeviceBuffer<u32>, n: usize) {
        self.copy_late(from, to, n, 0);
        self.sync();
    }

    /// Fills an input with its good or its old values, and waits.
    fn put(&self, i: &Input, good: bool) {
        self.set(if good { &i.good } else { &i.zeros }, &i.live, i.words.len());
    }

    /// Writes each of `inputs` late in turn. `run(pdl)` launches the kernel once over the live buffers, with or without
    /// the early-launch flag, and writes `out`.
    fn check(&self, what: &str, inputs: &[Input], run: &dyn Fn(bool), out: &DeviceBuffer<u32>) {
        assert!(!inputs.is_empty(), "{what}: no inputs");
        let unset = self.upload(&vec![UNSET; out.len()]);
        let reset = || self.set(&unset, out, out.len());
        let result = || out.to_vec().unwrap();
        for i in inputs {
            self.put(i, true);
        }
        reset();
        run(false);
        self.sync();
        let want = result();
        assert!(want.iter().all(|&w| w != UNSET), "{what}: words of the result were not written");
        for (i, input) in inputs.iter().enumerate() {
            let n = input.words.len();
            let seen = self.upload(&vec![UNSET; n]);
            let mut control_saw_old = 0;
            for k in 0..REPEATS {
                // The kernel reads the old values of this input and the good ones of the others.
                for (j, other) in inputs.iter().enumerate() {
                    self.put(other, j != i);
                }
                reset();
                run(false);
                self.sync();
                assert!(result() != want, "{what}, {}: old values give the same result, so this input tests nothing", input.name);
                // This input stays as it is: a rewrite here could drop its old values from a cache.
                reset();
                self.copy_late(&input.good, &input.live, n, CYCLES);
                run(true);
                self.sync();
                assert!(result() == want, "{what}: {} written late, repeat {k}: another result than a launch that waits", input.name);

                self.put(input, false);
                self.set(&self.upload(&vec![UNSET; n]), &seen, n);
                self.copy_late(&input.good, &input.live, n, CYCLES);
                let (from, to, len) = (input.live.device_ptr(), seen.device_ptr(), n as u32);
                // SAFETY: both buffers hold n words.
                unsafe { self.stream.launch(&self.early, &LaunchConfig::linear(48, 256).with_pdl(true), &mut args![from, to, len]).unwrap() };
                self.sync();
                let seen = seen.to_vec().unwrap();
                control_saw_old += usize::from(seen.iter().zip(&input.words).any(|(&s, &good)| s == 0 && good != 0));
            }
            eprintln!("{what}, {}: {REPEATS} repeats equal; the control read old data in {control_saw_old}", input.name);
            assert!(control_saw_old > 0, "{what}, {}: the control never read old data, so the write was not late", input.name);
        }
    }

    /// An up kernel, its shared memory set.
    fn up(&self, name: &std::ffi::CStr) -> Function {
        let f = self.module.function(name).unwrap();
        f.set_max_dynamic_shared_mem(pf::UP_SMEM_BYTES).unwrap();
        f
    }
}

/// The engine's grid for the up kernels, here with the early-launch flag as given.
fn up_cfg(pdl: bool) -> LaunchConfig {
    LaunchConfig { grid: (pf::up_grid(M), 1, 1), block: (pf::GEMM_THREADS, 1, 1), shared_mem_bytes: pf::UP_SMEM_BYTES, pdl }
}

/// FP8 weights and activations. Inputs: the activations, their scales, the residual X and the RMS scales.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_hc_up_reads_every_input_after_it_is_written() {
    let env = Env::new();
    let f = env.up(names::PF_HC_UP);
    let mut rng = Rng(0x51_7cc1_b727_2202);
    let inputs = [
        env.input("act", rng.fp8_words(M * RANK)),
        env.input("sx", scale_words(pf::sx_floats(M, RANK))),
        env.input("X", rng.bf16_words(M * HD)),
        env.input("rrms", (0..M * HC).map(|_| (0.5 + rng.unit()).to_bits()).collect()),
    ];
    let strips = dense::strips(HD);
    let weight = env.upload(&rng.fp8_words(dense::packed_bytes(strips, RANK)));
    let swt = env.upload(&scale_words(pf::swt_floats(strips, RANK)));
    let norm = env.upload(&rng.bf16_words(HD));
    let out = env.upload(&vec![0; M * HS / 2]);
    // SAFETY: the maps cover the M rows of the activations and the whole packed weight.
    let amap = unsafe { pf::act_map_rows(inputs[0].live.device_ptr(), M, RANK, pf::UP_TILE_M as u32).unwrap() };
    let bmap = unsafe { pf::weight_map(weight.device_ptr(), strips, RANK, 8).unwrap() };
    let (sx, x, rrms) = (inputs[1].live.device_ptr(), inputs[2].live.device_ptr(), inputs[3].live.device_ptr());
    let (wt, np, bp) = (swt.device_ptr(), norm.device_ptr(), out.device_ptr());
    let (mm, lds, ldw, ldx, ldb, band) =
        (M as i32, pf::ldsx(M) as i32, pf::ldsw(strips) as i32, HD as i32, HS as i32, pf::band_for(RANK));
    let run = |pdl: bool| {
        // SAFETY: the buffers have the sizes of M rows.
        unsafe {
            env.stream.launch(&f, &up_cfg(pdl), &mut args![amap, bmap, sx, lds, mm, wt, ldw, x, ldx, rrms, np, bp, ldb, band]).unwrap()
        };
    };
    env.check("pf_hc_up", &inputs, &run, &out);
}

/// BF16 weights and activations: the same kernel body. Inputs: the activations, the residual X and the RMS scales.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pf_hc_up_w16_reads_every_input_after_it_is_written() {
    let env = Env::new();
    let f = env.up(names::PF_HC_UP_W16);
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let inputs = [
        env.input("act", rng.bf16_words(M * RANK)),
        env.input("X", rng.bf16_words(M * HD)),
        env.input("rrms", (0..M * HC).map(|_| (0.5 + rng.unit()).to_bits()).collect()),
    ];
    let strips = dense::strips(HD);
    let weight = env.upload(&rng.bf16_words(bf16w::packed_bytes(strips, RANK) / 2));
    let norm = env.upload(&rng.bf16_words(HD));
    let out = env.upload(&vec![0; M * HS / 2]);
    // SAFETY: as above.
    let amap = unsafe { pf::act_map_bf16(inputs[0].live.device_ptr(), M, RANK, RANK, pf::UP_TILE_M as u32).unwrap() };
    let bmap = unsafe { pf::weight_map_bf16(weight.device_ptr(), strips, RANK, 8).unwrap() };
    let (x, rrms) = (inputs[1].live.device_ptr(), inputs[2].live.device_ptr());
    let (np, bp) = (norm.device_ptr(), out.device_ptr());
    let (mm, ldx, ldb, band) = (M as i32, HD as i32, HS as i32, pf::band_for(RANK));
    let run = |pdl: bool| {
        // SAFETY: the buffers have the sizes of M rows.
        unsafe { env.stream.launch(&f, &up_cfg(pdl), &mut args![amap, bmap, mm, x, ldx, rrms, np, bp, ldb, band]).unwrap() };
    };
    env.check("pf_hc_up_w16", &inputs, &run, &out);
}
