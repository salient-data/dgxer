//! The Qwen4 PLE row kernels in both row formats, against an FP32 reference on synthetic rows and weights (no
//! checkpoint, no fixture):
//!
//!   FP8 E4M3 rows (NVIDIA checkpoint)  ple_gather_f8 -> ple_kv_f8   (decode),  ple_gather_f8 -> ple_pf_kv_f8 (prefill)
//!   BF16 rows     (RedHatAI checkpoint) ple_gather    -> ple_kv      (decode),  ple_gather    -> ple_pf_kv    (prefill)
//!
//! each with and without the per-channel row scales (`rowscale`, f32 per output feature of [key; value]). The FP8
//! dequant rule: value = bf16_rne(f32(e4m3) * scale), the scale a BF16-exact table scale; the BF16 rows are used as
//! stored. The reference rebuilds each token's `e` on the host, sums `e . w` in FP32 and multiplies by the row scale
//! before the BF16 rounding.
//!
//! The kernels exist only in a Qwen4 build: at Qwen3.8 every test returns at once. Every test launches CUDA, so all
//! are ignored by default and run under the GPU lock.

use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Function, HostBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::{PLE_PF_KV_SMEM, names};
use dgx_ple::table::{bf16_to_f32, f32_to_bf16_rne, fp8_e4m3fn_to_f32};

const H: usize = dgx_shapes::HIDDEN;
const C: usize = dgx_shapes::HC * H;
const N: usize = C + H;
const HEAD: usize = dgx_shapes::PLE_HEAD;
const HEADS: usize = dgx_shapes::NGRAM_HEADS;
const KV_THREADS: u32 = dgx_shapes::T_PLE_KV_WARPS as u32 * 32;

/// 21/4096, the NVIDIA table's scale, and 3/32: both exact in BF16.
const F8_SCALES: [f32; 2] = [21.0 / 4096.0, 0.09375];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Fmt {
    F8,
    Bf16,
}

impl Fmt {
    /// Bytes of one row (a cache slot): 128 FP8, 256 BF16.
    fn slot(self) -> usize {
        match self {
            Fmt::F8 => HEAD,
            Fmt::Bf16 => 2 * HEAD,
        }
    }
    fn token(self) -> usize {
        HEADS * self.slot()
    }
    fn gather_threads(self) -> u32 {
        (self.token() / 16) as u32
    }
    fn gather(self) -> &'static std::ffi::CStr {
        match self {
            Fmt::F8 => names::PLE_GATHER_F8,
            Fmt::Bf16 => names::PLE_GATHER,
        }
    }
    fn kv(self) -> &'static std::ffi::CStr {
        match self {
            Fmt::F8 => names::PLE_KV_F8,
            Fmt::Bf16 => names::PLE_KV,
        }
    }
    fn pf_kv(self) -> &'static std::ffi::CStr {
        match self {
            Fmt::F8 => names::PLE_PF_KV_F8,
            Fmt::Bf16 => names::PLE_PF_KV,
        }
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

fn upload<T: Copy>(ctx: &Arc<Context>, v: &[T]) -> DeviceBuffer<T> {
    let mut d = DeviceBuffer::alloc(ctx, v.len()).unwrap();
    d.copy_from_host(v).unwrap();
    d
}

struct Env {
    ctx: Arc<Context>,
    stream: Stream,
    module: Arc<Module>,
    /// [key_proj; value_proj] as BF16 bits, [N][H], and in the kernels' tiled layout.
    w: Vec<u16>,
    w_tiled: DeviceBuffer<u16>,
    /// Row scales, [N] f32, all positive in [0.5, 2).
    rs: Vec<f32>,
    rs_dev: DeviceBuffer<f32>,
}

fn setup() -> Env {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let w: Vec<u16> = (0..N * H).map(|_| f32_to_bf16_rne(0.5 * rng.unit())).collect();
    let tiled = dgx_ple::kv_weights::tile(&w[..C * H], &w[C * H..]);
    let rs: Vec<f32> = (0..N).map(|_| 1.25 + 0.75 * rng.unit()).collect();
    Env { stream: Stream::new(&ctx).unwrap(), w_tiled: upload(&ctx, &tiled), rs_dev: upload(&ctx, &rs), module, w, rs, ctx }
}

/// One case: a pinned row cache with `fmt` rows (slot = `fmt.slot()` bytes), the slots of `rows` tokens, and outputs.
struct Case {
    fmt: Fmt,
    rows: usize,
    cache: HostBuffer<u8>,
    slots: Vec<u32>,
    slots_dev: DeviceBuffer<u32>,
    e8: DeviceBuffer<u8>,
    key: DeviceBuffer<u16>,
    value: DeviceBuffer<u16>,
}

fn case(env: &Env, fmt: Fmt, rows: usize, seed: u64) -> Case {
    let mut rng = Rng(seed | 1);
    let n_slots = rows * HEADS * 2;
    let mut cache = HostBuffer::<u8>::alloc_zeroed(&env.ctx, n_slots * fmt.slot()).unwrap();
    match fmt {
        // Every E4M3 code except the NaNs (0x7f, 0xff).
        Fmt::F8 => {
            for b in cache.as_mut_slice() {
                *b = loop {
                    let c = (rng.next() >> 32) as u8;
                    if c & 0x7f != 0x7f {
                        break c;
                    }
                };
            }
        }
        // BF16 values in [-1, 1).
        Fmt::Bf16 => {
            for p in cache.as_mut_slice().chunks_exact_mut(2) {
                p.copy_from_slice(&f32_to_bf16_rne(rng.unit()).to_le_bytes());
            }
        }
    }
    // Slot of (token r, head h): a bijection scrambling the order (7919 is prime and does not divide n_slots).
    let slots: Vec<u32> = (0..rows * HEADS).map(|i| ((i * 7919 + 13) % n_slots) as u32).collect();
    Case {
        fmt,
        rows,
        slots_dev: upload(&env.ctx, &slots),
        e8: upload(&env.ctx, &vec![0u8; rows * fmt.token()]),
        key: upload(&env.ctx, &vec![0u16; rows * C]),
        value: upload(&env.ctx, &vec![0u16; rows * H]),
        cache,
        slots,
    }
}

/// The value of one stored element as the kernel must produce it (an exact BF16 value as f32).
fn element(fmt: Fmt, row: &[u8], i: usize, scale: f32) -> f32 {
    match fmt {
        Fmt::F8 => bf16_to_f32(f32_to_bf16_rne(fp8_e4m3fn_to_f32(row[i]) * scale)),
        Fmt::Bf16 => bf16_to_f32(u16::from_le_bytes([row[2 * i], row[2 * i + 1]])),
    }
}

impl Case {
    fn token_values(&self, r: usize, scale: f32) -> Vec<f32> {
        let s = self.fmt.slot();
        let mut e = Vec::with_capacity(H);
        for h in 0..HEADS {
            let slot = self.slots[r * HEADS + h] as usize;
            let row = &self.cache.as_slice()[slot * s..][..s];
            e.extend((0..HEAD).map(|i| element(self.fmt, row, i, scale)));
        }
        e
    }
}

fn gather(env: &Env, f: &Function, c: &Case) {
    let (cache, slots, e8) = (c.cache.device_ptr(), c.slots_dev.device_ptr(), c.e8.device_ptr());
    unsafe {
        env.stream.launch(f, &LaunchConfig::linear(c.rows as u32, c.fmt.gather_threads()), &mut args![cache, slots, e8]).unwrap();
    }
    env.stream.synchronize().unwrap();
    // The gathered bytes are the cache rows themselves, in head order, in the format's own size (no widening).
    let got = c.e8.to_vec().unwrap();
    let s = c.fmt.slot();
    for r in 0..c.rows {
        for h in 0..HEADS {
            let slot = c.slots[r * HEADS + h] as usize;
            assert_eq!(
                &got[r * c.fmt.token() + h * s..][..s],
                &c.cache.as_slice()[slot * s..][..s],
                "{:?} gather: token {r} head {h}",
                c.fmt
            );
        }
    }
}

/// The reference's output features: every 7th (all 16 positions in a tile occur), the first and last 16.
fn features() -> Vec<usize> {
    let mut f: Vec<usize> = (0..N).step_by(7).chain(0..16).chain(N - 16..N).collect();
    f.sort_unstable();
    f.dedup();
    f
}

/// Compares the kernels' key/value with the FP32 reference at `features()`. `use_rs`: the row scales apply.
fn check(env: &Env, c: &Case, scale: f32, use_rs: bool, what: &str) {
    let key = c.key.to_vec().unwrap();
    let value = c.value.to_vec().unwrap();
    let feats = features();
    let (mut worst, mut n_bad) = (0f64, 0usize);
    for r in 0..c.rows {
        let e = c.token_values(r, scale);
        for &f in &feats {
            let w = &env.w[f * H..][..H];
            let (mut acc, mut mag) = (0f32, 0f32);
            for k in 0..H {
                let t = e[k] * bf16_to_f32(w[k]);
                acc += t;
                mag += t.abs();
            }
            let rs = if use_rs { env.rs[f] } else { 1.0 };
            let want = acc * rs;
            let got = bf16_to_f32(if f < C { key[r * C + f] } else { value[r * H + f - C] });
            // One BF16 rounding (2^-8 relative, 2^-7 allowed for a different summation order moving a tie) plus the
            // FP32 accumulation error of 2048 terms, bounded by 3e-4 of the sum of magnitudes.
            let tol = want.abs() as f64 / 128.0 + 3e-4 * (mag * rs) as f64;
            let err = (got - want).abs() as f64;
            worst = worst.max(err / tol.max(1e-30));
            if err > tol {
                n_bad += 1;
                if n_bad <= 5 {
                    eprintln!("{what}: row {r} feature {f}: got {got}, want {want}, tol {tol:.3e}");
                }
            }
        }
    }
    eprintln!("{what}: {} rows x {} features, worst error {:.3} of the tolerance", c.rows, feats.len(), worst);
    assert_eq!(n_bad, 0, "{what}: {n_bad} outputs outside the tolerance");
}

fn kv_decode(env: &Env, c: &Case, scale: f32, use_rs: bool) {
    let kv = env.module.function(c.fmt.kv()).unwrap();
    let (e8, w) = (c.e8.device_ptr(), env.w_tiled.device_ptr());
    let (key, value, rows) = (c.key.device_ptr(), c.value.device_ptr(), c.rows as u32);
    let rs = if use_rs { env.rs_dev.device_ptr() } else { 0u64 };
    // Both Qwen4 kernels read their tokens from global memory: no dynamic shared memory.
    let cfg = LaunchConfig::linear(48, KV_THREADS).with_pdl(true);
    unsafe { dgx_gpu::launch_plus!(env.stream, &kv, &cfg, true, rs; e8, scale, w, key, value, rows).unwrap() };
    env.stream.synchronize().unwrap();
}

fn kv_prefill(env: &Env, c: &Case, scale: f32, use_rs: bool) {
    let kv = env.module.function(c.fmt.pf_kv()).unwrap();
    kv.set_max_dynamic_shared_mem(PLE_PF_KV_SMEM).unwrap();
    let (e8, w) = (c.e8.device_ptr(), env.w_tiled.device_ptr());
    let (key, value, rows) = (c.key.device_ptr(), c.value.device_ptr(), c.rows as i32);
    let rs = if use_rs { env.rs_dev.device_ptr() } else { 0u64 };
    let cfg = LaunchConfig {
        grid: (c.rows.div_ceil(256) as u32, (N / 128) as u32, 1),
        block: (256, 1, 1),
        shared_mem_bytes: PLE_PF_KV_SMEM,
        pdl: true,
    };
    unsafe { dgx_gpu::launch_plus!(env.stream, &kv, &cfg, true, rs; e8, scale, rows, w, key, value).unwrap() };
    env.stream.synchronize().unwrap();
}

fn run(prefill: bool, row_counts: &[usize]) {
    if !dgx_shapes::IS_QWEN4 {
        return; // the *_f8 kernels are in the Qwen4 build only
    }
    let env = setup();
    for (fi, fmt) in [Fmt::F8, Fmt::Bf16].into_iter().enumerate() {
        let gather_fn = env.module.function(fmt.gather()).unwrap();
        let scales: &[f32] = if fmt == Fmt::F8 { &F8_SCALES } else { &[1.0] };
        for &scale in scales {
            for &rows in row_counts {
                for use_rs in [false, true] {
                    let c = case(&env, fmt, rows, 0x1234_5678 + (fi * 1000 + rows) as u64);
                    gather(&env, &gather_fn, &c);
                    if prefill {
                        kv_prefill(&env, &c, scale, use_rs);
                    } else {
                        kv_decode(&env, &c, scale, use_rs);
                    }
                    let what = format!("{} {:?} scale {scale} rows {rows} rowscale {use_rs}", if prefill { "prefill" } else { "decode" }, fmt);
                    check(&env, &c, scale, use_rs, &what);
                }
            }
        }
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn decode_kv_f8_and_bf16_match_fp32_reference() {
    // 1 row (one n8 tile), 8 and 13 (one and two tiles, a partial one), 32 (the kernel's limit, four tiles).
    run(false, &[1, 8, 13, 32]);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn prefill_kv_f8_and_bf16_match_fp32_reference() {
    // 1 row, 100 (one partial CTA), 260 (two CTAs, the second with 4 rows).
    run(true, &[1, 100, 260]);
}
