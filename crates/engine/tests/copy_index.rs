//! Device copy index (kernels/copy.cu) against the CPU reference
//! (`dgx_engine::copy_index::CpuCopyIndex`): three lanes started on prompts,
//! then rounds of random appends; after every round each lane's proposal, and
//! every 8 rounds each lane's history and table, must equal the reference's
//! exactly. Small buffers (a few MB), but it launches CUDA: run it under the
//! GPU lock.
//!
//! ```text
//! cargo test --release -p dgx-engine --test copy_index -- --ignored --nocapture
//! ```
use dgx_engine::copy_index::{COPY_MAX_W, CopyConfig, CopyIndex, CopyOut, CpuCopyIndex};
use dgx_gpu::{Context, DeviceBuffer, Module, Stream};

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D) % n
    }
}

/// Lane texts: a periodic text with rare edits (long copies), random text over
/// 5 tokens (short matches, many collisions), and over 2 tokens (hot buckets).
fn texts(rng: &mut Rng, len: usize) -> Vec<Vec<u32>> {
    let period: Vec<u32> = (0..37).map(|i| 1000 + i).collect();
    let periodic = (0..len).map(|i| if rng.below(50) == 0 { 7 } else { period[i % period.len()] }).collect();
    let r5 = (0..len).map(|_| rng.below(5) as u32).collect();
    let r2 = (0..len).map(|_| rng.below(2) as u32).collect();
    vec![periodic, r5, r2]
}

fn run(cfg: CopyConfig, seed: u64) {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    let (lanes, ctx_max, prompt, rounds) = (3usize, 4096usize, 500usize, 120usize);
    let mut rng = Rng(seed);
    let text = texts(&mut rng, ctx_max);
    let mut dev = CopyIndex::new(&ctx, &module, lanes, ctx_max, cfg).unwrap();
    let mut cpu: Vec<CpuCopyIndex> = text.iter().map(|t| CpuCopyIndex::with_prompt(cfg.k, cfg.nb_log2, &t[..prompt])).collect();
    for (s, t) in text.iter().enumerate() {
        dev.start_lane(&stream, s, &t[..prompt]).unwrap();
    }
    let out = CopyOut::alloc(&ctx, lanes).unwrap();
    let mut toks = DeviceBuffer::<i32>::alloc(&ctx, lanes * COPY_MAX_W).unwrap();
    let mut n_new = DeviceBuffer::<u32>::alloc(&ctx, lanes).unwrap();
    let mut width = DeviceBuffer::<u32>::alloc(&ctx, lanes).unwrap();
    let mut at = vec![prompt; lanes];
    let (mut hits, mut checks) = (0usize, 0usize);
    for r in 0..rounds {
        let mut t = vec![0i32; lanes * COPY_MAX_W];
        let mut m = vec![0u32; lanes];
        for s in 0..lanes {
            let k = (rng.below(17) as usize).min(ctx_max - at[s]);
            for j in 0..k {
                t[s * COPY_MAX_W + j] = text[s][at[s] + j] as i32;
            }
            cpu[s].extend(&text[s][at[s]..at[s] + k]);
            at[s] += k;
            m[s] = k as u32;
        }
        // Lane widths: 15, 31, and a skipped lane every fifth round.
        let w: Vec<u32> = (0..lanes as u32).map(|s| if (r as u32 + s) % 5 == 0 { 0 } else if s == 1 { 31 } else { 15 }).collect();
        toks.copy_from_host(&t).unwrap();
        n_new.copy_from_host(&m).unwrap();
        width.copy_from_host(&w).unwrap();
        dev.append(&stream, toks.device_ptr(), n_new.device_ptr(), COPY_MAX_W as u32).unwrap();
        dev.propose(&stream, width.device_ptr(), &out).unwrap();
        stream.synchronize().unwrap();
        let got = out.read().unwrap();
        for s in 0..lanes {
            let want = cpu[s].propose(w[s], cfg.c_min);
            assert_eq!(got[s], want, "round {r} lane {s}");
            hits += want.is_some() as usize;
            checks += 1;
        }
        if r % 8 == 7 {
            for s in 0..lanes {
                let (h, table) = dev.read_lane(s).unwrap();
                assert_eq!(h, cpu[s].hist(), "round {r} lane {s}: history");
                let words: Vec<u32> = (0..1usize << cfg.nb_log2).flat_map(|b| cpu[s].bucket(b).to_vec()).collect();
                assert_eq!(table, words, "round {r} lane {s}: table");
            }
        }
    }
    println!("K {} 2^{} buckets: {checks} proposals checked, {hits} hits", cfg.k, cfg.nb_log2);
    assert!(hits > checks / 4, "the texts should give many hits");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn device_matches_reference() {
    // Production K and table size, then a short K in a tiny table (collisions,
    // hot buckets, the 7-way eviction).
    run(CopyConfig::default(), 1);
    run(CopyConfig { k: 4, width: 15, max_width: 31, nb_log2: 6, ..CopyConfig::default() }, 2);
}

/// A prompt build of 262,144 tokens (the context limit) on one lane: the time
/// the lane start adds before its first round.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn build_time_262k() {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    let n = 262_144;
    let mut rng = Rng(5);
    let prompt: Vec<u32> = (0..n).map(|_| rng.below(50_000) as u32).collect();
    let mut dev = CopyIndex::new(&ctx, &module, 1, n, CopyConfig::default()).unwrap();
    dev.start_lane(&stream, 0, &prompt).unwrap();
    stream.synchronize().unwrap();
    let t = std::time::Instant::now();
    for _ in 0..5 {
        dev.start_lane(&stream, 0, &prompt).unwrap();
    }
    stream.synchronize().unwrap();
    println!("262,144-token lane start (upload, clear, build): {:.2} ms", t.elapsed().as_secs_f64() * 1e3 / 5.0);
    let (h, _) = dev.read_lane(0).unwrap();
    assert_eq!(h.len(), n);
}
