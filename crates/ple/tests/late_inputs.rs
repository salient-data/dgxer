//! The PLE kernels behind a kernel that writes one of their inputs late.
//!
//! A kernel launched with the early-launch flag may start before the kernel ahead of it has finished, and must wait
//! before it reads what that kernel writes. Here the kernel ahead is `dgx_late_copy_u32`: it lets the next kernel start at
//! once, spins for about a millisecond, and only then replaces the old values of one input. The old values (zeros) were
//! read by the same kernel just before, so that a cache may hold them. The results must equal, bit for bit, those of a
//! launch that waits for everything, so the data can be synthetic: no checkpoint and no fixture.
//!
//! The control, `dgx_early_copy_u32`, reads the same late data without a wait. It must see old values, or the test shows
//! nothing. Every test launches CUDA: run them under the GPU lock.

use std::ffi::CStr;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Function, LaunchConfig, Module, Stream, args};
use dgx_kernels::{PLE_PF_KV_SMEM, names};
use dgx_ple::table::f32_to_bf16_rne;

const H: usize = dgx_shapes::HIDDEN;
const C: usize = dgx_shapes::HC * H;
const HEADS: usize = dgx_shapes::NGRAM_HEADS;
/// History positions of the convolution.
const HIST: usize = 9;
const EPS: f32 = 1e-6;

/// Clock cycles the late write waits: about a millisecond.
const CYCLES: u32 = 2_000_000;
const REPEATS: usize = 32;

/// Four sequences of 1, 3, 4 and 5 rows, out of order in the history slots.
const SEQ_ROWS: [u32; 4] = [1, 3, 4, 5];
const HIST_SLOT: [u32; 4] = [5, 2, 7, 1];
const COMMIT_ROWS: [u32; 4] = [1, 2, 4, 3];
const N_SLOTS: usize = 8;
const ROWS: usize = 13;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// `n` BF16 values in [-1, 1).
    fn bf16(&mut self, n: usize) -> Vec<u16> {
        (0..n).map(|_| f32_to_bf16_rne((self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0)).collect()
    }
    /// `n` bytes, none of them an E4M3 NaN (bit 3 is clear).
    fn codes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 32) as u8 & 0xf7).collect()
    }
}

/// The 32-bit words of BF16 values and of bytes.
fn words16(v: &[u16]) -> Vec<u32> {
    v.chunks_exact(2).map(|c| c[0] as u32 | (c[1] as u32) << 16).collect()
}

fn words8(v: &[u8]) -> Vec<u32> {
    v.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

struct Env {
    ctx: Arc<Context>,
    stream: Stream,
    module: Arc<Module>,
    late: Function,
    early: Function,
}

/// One input of the kernel under test: the buffer the kernel reads, and its good contents.
struct Input {
    name: &'static str,
    live: DeviceBuffer<u32>,
    good: DeviceBuffer<u32>,
    zeros: DeviceBuffer<u32>,
    words: Vec<u32>,
}

impl Env {
    fn new() -> Self {
        let ctx = Context::new(0).unwrap();
        let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
        let (late, early) = (module.function(names::LATE_COPY_U32).unwrap(), module.function(names::EARLY_COPY_U32).unwrap());
        Self { stream: Stream::new(&ctx).unwrap(), module, late, early, ctx }
    }

    fn function(&self, name: &CStr) -> Function {
        self.module.function(name).unwrap_or_else(|e| panic!("{name:?}: {e}"))
    }

    fn upload(&self, words: &[u32]) -> DeviceBuffer<u32> {
        let mut d = DeviceBuffer::alloc(&self.ctx, words.len()).unwrap();
        d.copy_from_host(words).unwrap();
        d
    }

    fn zeros(&self, n: usize) -> DeviceBuffer<u32> {
        self.upload(&vec![0; n])
    }

    fn input(&self, name: &'static str, words: Vec<u32>) -> Input {
        assert!(words.iter().any(|&w| w != 0), "{name}: the good values must differ from the old ones");
        Input { name, live: self.zeros(words.len()), good: self.upload(&words), zeros: self.zeros(words.len()), words }
    }

    /// Launches the copy that lets the next kernel start, waits `cycles`, and then writes. One block per SM.
    fn copy_late(&self, from: &DeviceBuffer<u32>, to: &DeviceBuffer<u32>, n: usize, cycles: u32) {
        let (from, to, n) = (from.device_ptr(), to.device_ptr(), n as u32);
        // SAFETY: both buffers hold n words.
        unsafe { self.stream.launch(&self.late, &LaunchConfig::linear(48, 256), &mut args![from, to, n, cycles]).unwrap() };
    }

    /// Fills an input with its good or its old values, and waits.
    fn put(&self, i: &Input, good: bool) {
        self.copy_late(if good { &i.good } else { &i.zeros }, &i.live, i.words.len(), 0);
        self.stream.synchronize().unwrap();
    }

    /// Writes each of `inputs` late in turn. `run(pdl)` launches the kernel once over the live buffers, with or without
    /// the early-launch flag; `out` reads its results; `in_out` is the input that the kernel also writes, if any.
    fn check(&self, what: &str, inputs: &[Input], in_out: Option<usize>, run: &dyn Fn(bool), out: &dyn Fn() -> Vec<u32>) {
        let sync = || self.stream.synchronize().unwrap();
        for i in inputs {
            self.put(i, true);
        }
        run(false);
        sync();
        let want = out();
        for (i, input) in inputs.iter().enumerate() {
            let n = input.words.len();
            let mut control_saw_old = 0;
            for k in 0..REPEATS {
                // The kernel reads the old values of this input and the good ones of the others.
                for (j, other) in inputs.iter().enumerate() {
                    self.put(other, j != i);
                }
                run(false);
                sync();
                assert!(out() != want, "{what}, {}: old values give the same results, so this input tests nothing", input.name);
                // This input stays as it is: a rewrite here could drop its old values from a cache.
                if let Some(j) = in_out.filter(|&j| j != i) {
                    self.put(&inputs[j], true);
                }
                self.copy_late(&input.good, &input.live, n, CYCLES);
                run(true);
                sync();
                assert!(out() == want, "{what}: {} written late, repeat {k}: other results than a launch that waits", input.name);

                self.put(input, false);
                let seen = self.zeros(n);
                self.copy_late(&input.good, &input.live, n, CYCLES);
                let (from, to, len) = (input.live.device_ptr(), seen.device_ptr(), n as u32);
                // SAFETY: both buffers hold n words.
                unsafe { self.stream.launch(&self.early, &LaunchConfig::linear(48, 256).with_pdl(true), &mut args![from, to, len]).unwrap() };
                sync();
                control_saw_old += usize::from(seen.to_vec().unwrap() != input.words);
            }
            eprintln!("{what}, {}: {REPEATS} repeats equal; the control read old data in {control_saw_old}", input.name);
            assert!(control_saw_old > 0, "{what}, {}: the control never read old data, so the write was not late", input.name);
        }
    }
}

fn seq_row_start() -> Vec<u32> {
    SEQ_ROWS.iter().scan(0, |at, n| Some(std::mem::replace(at, *at + n))).collect()
}

fn row_seq() -> Vec<u32> {
    SEQ_ROWS.iter().enumerate().flat_map(|(s, &n)| std::iter::repeat_n(s as u32, n as usize)).collect()
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn gate_reads_key_value_and_x_after_they_are_written() {
    let env = Env::new();
    let f = env.function(names::PLE_GATE);
    let mut rng = Rng(0x51_7cc1_b727_2202);
    let inputs = [
        env.input("key", words16(&rng.bf16(ROWS * C))),
        env.input("value", words16(&rng.bf16(ROWS * H))),
        env.input("x", words16(&rng.bf16(ROWS * C))),
    ];
    let norms: [DeviceBuffer<u32>; 3] = std::array::from_fn(|_| env.upload(&words16(&rng.bf16(C))));
    let (gated, normed) = (env.zeros(ROWS * C / 2), env.zeros(ROWS * C / 2));
    let (key, value, x) = (inputs[0].live.device_ptr(), inputs[1].live.device_ptr(), inputs[2].live.device_ptr());
    let (nk, nq, nc) = (norms[0].device_ptr(), norms[1].device_ptr(), norms[2].device_ptr());
    let (g, n) = (gated.device_ptr(), normed.device_ptr());
    let run = |pdl: bool| {
        let cfg = LaunchConfig { grid: (ROWS as u32, 4, 1), block: (256, 1, 1), shared_mem_bytes: 0, pdl };
        // SAFETY: the buffers have the sizes of ROWS rows.
        unsafe { env.stream.launch(&f, &cfg, &mut args![key, value, x, nk, nq, nc, g, n, EPS]).unwrap() };
    };
    env.check("ple_gate", &inputs, None, &run, &|| [gated.to_vec().unwrap(), normed.to_vec().unwrap()].concat());
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn conv_reads_every_input_after_it_is_written() {
    let env = Env::new();
    let f = env.function(names::PLE_CONV);
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let inputs = [
        env.input("normed", words16(&rng.bf16(ROWS * C))),
        env.input("gated", words16(&rng.bf16(ROWS * C))),
        env.input("hist", words16(&rng.bf16(N_SLOTS * HIST * C))),
        env.input("row_seq", row_seq()),
        env.input("seq_row_start", seq_row_start()),
        env.input("seq_hist_slot", HIST_SLOT.to_vec()),
        env.input("x", words16(&rng.bf16(ROWS * C))),
    ];
    let conv_w = env.upload(&words16(&rng.bf16(C * 4)));
    let p: Vec<u64> = inputs.iter().map(|i| i.live.device_ptr()).collect();
    let w = conv_w.device_ptr();
    let run = |pdl: bool| {
        let cfg = LaunchConfig { grid: (ROWS as u32, (C / 512) as u32, 1), block: (256, 1, 1), shared_mem_bytes: 0, pdl };
        // SAFETY: the buffers have the sizes of ROWS rows and N_SLOTS history slots; every index is in range, zeros too.
        unsafe { env.stream.launch(&f, &cfg, &mut args![p[0], p[1], p[2], w, p[3], p[4], p[5], p[6]]).unwrap() };
    };
    env.check("ple_conv", &inputs, Some(6), &run, &|| inputs[6].live.to_vec().unwrap());
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn commit_reads_every_input_after_it_is_written() {
    let env = Env::new();
    let f = env.function(names::PLE_COMMIT);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let inputs = [
        env.input("normed", words16(&rng.bf16(ROWS * C))),
        env.input("seq_row_start", seq_row_start()),
        env.input("seq_hist_slot", HIST_SLOT.to_vec()),
        env.input("commit_rows", COMMIT_ROWS.to_vec()),
        env.input("hist", words16(&rng.bf16(N_SLOTS * HIST * C))),
    ];
    let p: Vec<u64> = inputs.iter().map(|i| i.live.device_ptr()).collect();
    let run = |pdl: bool| {
        let cfg = LaunchConfig { grid: (SEQ_ROWS.len() as u32, (C / 512) as u32, 1), block: (256, 1, 1), shared_mem_bytes: 0, pdl };
        // SAFETY: as in the convolution; every sequence commits at most its own rows.
        unsafe { env.stream.launch(&f, &cfg, &mut args![p[0], p[1], p[2], p[3], p[4]]).unwrap() };
    };
    env.check("ple_commit", &inputs, Some(4), &run, &|| inputs[4].live.to_vec().unwrap());
}

/// The gathers: only the slot list is written late. The rows come from a cache that nothing writes meanwhile.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn gathers_read_the_slots_after_they_are_written() {
    let env = Env::new();
    // Kernel, bytes of a cache slot, threads (one uint4 of output each), whether it takes the table scale.
    let kernels: &[(&CStr, usize, u32, bool)] = if dgx_shapes::IS_QWEN4 {
        &[(names::PLE_GATHER, 256, 256, false), (names::PLE_GATHER_F8, 128, 128, false), (names::PLE_GATHER_NVFP4_BF16, 80, 256, true)]
    } else {
        &[(names::PLE_GATHER, 160, 160, false), (names::PLE_GATHER_NVFP4, 160, 96, false)]
    };
    let mut rng = Rng(0xd1b5_4a32_d192_ed03);
    for &(name, slot_bytes, threads, scaled) in kernels {
        let f = env.function(name);
        let n_slots = ROWS * HEADS * 2;
        let cache = env.upload(&words8(&rng.codes(n_slots * slot_bytes)));
        // 7 and the 416 slots have no common divisor.
        let inputs = [env.input("slots", (0..ROWS * HEADS).map(|i| ((i * 7 + 3) % n_slots) as u32).collect())];
        let e8 = env.zeros(ROWS * threads as usize * 4);
        let (from, slots, to, scale) = (cache.device_ptr(), inputs[0].live.device_ptr(), e8.device_ptr(), 0.001f32);
        let run = |pdl: bool| {
            let cfg = LaunchConfig::linear(ROWS as u32, threads).with_pdl(pdl);
            // SAFETY: the cache holds n_slots slots, and e8 one uint4 for each thread.
            unsafe {
                if scaled {
                    env.stream.launch(&f, &cfg, &mut args![from, slots, to, scale]).unwrap();
                } else {
                    env.stream.launch(&f, &cfg, &mut args![from, slots, to]).unwrap();
                }
            }
        };
        env.check(&name.to_string_lossy(), &inputs, None, &run, &|| e8.to_vec().unwrap());
    }
}

/// The key and value projections, decode and prefill: the gathered tokens are written late. The kernels read their
/// weights before the wait on purpose, and nothing writes those here.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn projections_read_the_tokens_after_they_are_written() {
    let env = Env::new();
    let threads = dgx_shapes::T_PLE_KV_WARPS as u32 * 32;
    // Decode kernel, prefill kernel, bytes of a token, shared-memory stride of a token in the decode kernel.
    let kernels: &[(&CStr, &CStr, usize, usize)] = if dgx_shapes::IS_QWEN4 {
        &[(names::PLE_KV, names::PLE_PF_KV, 2 * H, 0), (names::PLE_KV_F8, names::PLE_PF_KV_F8, H, 0)]
    } else {
        &[(names::PLE_KV, names::PLE_PF_KV, H, H + 64), (names::PLE_KV_NVFP4, names::PLE_PF_KV_NVFP4, HEADS * 96, HEADS * 96 + 16)]
    };
    let mut rng = Rng(0xa076_1d64_78bd_642f);
    let tiled = dgx_ple::kv_weights::tile(&rng.bf16(C * H), &rng.bf16(H * H));
    let weights = env.upload(&words16(&tiled));
    for &(decode, prefill, token_bytes, stride) in kernels {
        let tokens = if token_bytes == 2 * H { words16(&rng.bf16(ROWS * H)) } else { words8(&rng.codes(ROWS * token_bytes)) };
        let inputs = [env.input("tokens", tokens)];
        let (key, value) = (env.zeros(ROWS * C / 2), env.zeros(ROWS * H / 2));
        let out = || [key.to_vec().unwrap(), value.to_vec().unwrap()].concat();
        let (e8, w, k, v) = (inputs[0].live.device_ptr(), weights.device_ptr(), key.device_ptr(), value.device_ptr());
        let scale = 21.0f32 / 4096.0;

        let smem = (ROWS.div_ceil(8) * 8 * stride) as u32;
        let f = env.function(decode);
        if smem > 0 {
            f.set_max_dynamic_shared_mem(smem).unwrap();
        }
        let run = |pdl: bool| {
            let mut cfg = LaunchConfig::linear(48, threads).with_pdl(pdl);
            cfg.shared_mem_bytes = smem;
            let rows = ROWS as u32;
            // SAFETY: the buffers have the sizes of ROWS tokens. Qwen4 builds take a row-scale pointer last; 0 = none.
            unsafe { dgx_gpu::launch_plus!(env.stream, &f, &cfg, dgx_shapes::IS_QWEN4, 0u64; e8, scale, w, k, v, rows).unwrap() };
        };
        env.check(&decode.to_string_lossy(), &inputs, None, &run, &out);

        let f = env.function(prefill);
        f.set_max_dynamic_shared_mem(PLE_PF_KV_SMEM).unwrap();
        let run = |pdl: bool| {
            let cfg = LaunchConfig { grid: (1, ((C + H) / 128) as u32, 1), block: (256, 1, 1), shared_mem_bytes: PLE_PF_KV_SMEM, pdl };
            let rows = ROWS as i32;
            // SAFETY: as above.
            unsafe { dgx_gpu::launch_plus!(env.stream, &f, &cfg, dgx_shapes::IS_QWEN4, 0u64; e8, scale, rows, w, k, v).unwrap() };
        };
        env.check(&prefill.to_string_lossy(), &inputs, None, &run, &out);
    }
}
