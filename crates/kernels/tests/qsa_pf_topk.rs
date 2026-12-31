//! The prefill top-512 selectors on stored FP32 scores. `qsa_pf_topk` (the default kernel)
//! and `qsa_pf_topk_sb` (the one-pass opt-in variant) must write identical mask buffers, word for
//! word, and both must equal a CPU oracle: the 512 largest `order_key(score)`, ties to the lower
//! block. Rows with at most 512 visible blocks must be left untouched (both buffers start filled
//! with a sentinel), and every word past the row's visible blocks must be zero.
//!
//! Score padding past each row's visible blocks holds +3e38, so a kernel that reads past `vis`
//! selects it and fails. Cases: the 511/512/513 boundary at a nonzero `pos0 % 4`, all-equal
//! rows, few distinct values, zeros and negative zero, infinities, ascending and descending
//! ramps (the challenger's worst and best admission orders), periodic rows (repeated text),
//! clustered maxima, and rows through 65,536 visible blocks. With
//! `DGX_PF_SCORE_DUMP_FILE=<file>` (written by the engine's `DGX_PF_SCORE_DUMP`) the real rows
//! are checked too, against the mask the RC kernel wrote in the engine.
//!
//! Launches CUDA, so every test is ignored; run inside a granted take:
//! `cargo test --release -p dgx-kernels --test qsa_pf_topk -- --ignored --nocapture --test-threads 1`

mod common;

use std::sync::Arc;

use common::*;
use dgx_gpu::{Context, LaunchConfig, Module, Stream, args};
use dgx_kernels::names;

const TOPK: usize = 512;
const SENTINEL: u32 = 0xA5A5_A5A5;
const PAD: f32 = 3.0e38;

fn order_key(f: f32) -> u32 {
    let u = f.to_bits();
    if u & 0x8000_0000 != 0 { !u } else { u | 0x8000_0000 }
}

fn vis_of(pos: usize) -> usize {
    (pos + 1) / 4
}

/// The oracle's mask words for one row with `vis > 512`.
fn oracle(sc: &[f32], mask_words: usize) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..sc.len() as u32).collect();
    ids.sort_by(|&a, &b| order_key(sc[b as usize]).cmp(&order_key(sc[a as usize])).then(a.cmp(&b)));
    let mut m = vec![0u32; mask_words];
    for &b in &ids[..TOPK] {
        m[b as usize / 32] |= 1 << (b % 32);
    }
    m
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let (u, v) = (self.unit().max(1e-7), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
}

struct Env {
    ctx: Arc<Context>,
    module: Arc<Module>,
    stream: Stream,
}

fn env() -> Env {
    let (ctx, module) = setup();
    Env { stream: Stream::new(&ctx).unwrap(), ctx, module }
}

/// One chunk: `t` rows at `pos0`, scores `[t][stride]` (padding already filled).
struct Chunk {
    t: usize,
    pos0: usize,
    stride: usize,
    mask_words: usize,
    scores: Vec<f32>,
}

impl Chunk {
    /// Rows from `make(row, vis)`; `ctx_max` sizes the stride and mask words as the engine does.
    fn new(t: usize, pos0: usize, ctx_max: usize, mut make: impl FnMut(usize, usize) -> Vec<f32>) -> Chunk {
        let vis_max = ctx_max / 4 + 1;
        let stride = vis_max.div_ceil(64) * 64;
        let mask_words = vis_max.div_ceil(32);
        assert!(vis_of(pos0 + t - 1) <= vis_max);
        let mut scores = vec![PAD; t * stride];
        for r in 0..t {
            let vis = vis_of(pos0 + r);
            if vis > TOPK {
                let row = make(r, vis);
                assert_eq!(row.len(), vis);
                scores[r * stride..r * stride + vis].copy_from_slice(&row);
            }
        }
        Chunk { t, pos0, stride, mask_words, scores }
    }
}

/// Runs one selector over the chunk; returns the whole mask buffer and the best of `reps` timings (ms).
fn select(e: &Env, c: &Chunk, sb: bool, reps: usize) -> (Vec<u32>, f64) {
    let sc = upload(&e.ctx, &c.scores);
    let mask = upload(&e.ctx, &vec![SENTINEL; c.t * c.mask_words]);
    let (name, smem) = if sb { (names::QSA_PF_TOPK_SB, dgx_kernels::under_test().pf_topk_sb_smem) } else { (names::QSA_PF_TOPK, 0) };
    let f = e.module.function(name).unwrap();
    if smem > 48 * 1024 {
        f.set_max_dynamic_shared_mem(smem).unwrap();
    }
    let cfg = LaunchConfig { grid: (c.t as u32, 1, 1), block: (256, 1, 1), shared_mem_bytes: smem, pdl: true };
    let (scp, sst, tt, p0, mp, mw) = (sc.device_ptr(), c.stride as i32, c.t as i32, c.pos0 as i32, mask.device_ptr(), c.mask_words as i32);
    let mut best = f64::INFINITY;
    let mut first = None;
    for _ in 0..reps.max(1) {
        let t0 = std::time::Instant::now();
        unsafe { e.stream.launch(&f, &cfg, &mut args![scp, sst, tt, p0, mp, mw]).unwrap() };
        e.stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64() * 1e3);
        if first.is_none() {
            first = Some(mask.to_vec().unwrap());
        }
    }
    (first.unwrap(), best)
}

/// Both kernels against each other (whole buffer) and against the oracle (every row).
fn check(e: &Env, what: &str, c: &Chunk) {
    let (rc, _) = select(e, c, false, 1);
    let (sb, _) = select(e, c, true, 1);
    let mut sparse = 0;
    for r in 0..c.t {
        let vis = vis_of(c.pos0 + r);
        let (a, b) = (&rc[r * c.mask_words..(r + 1) * c.mask_words], &sb[r * c.mask_words..(r + 1) * c.mask_words]);
        if vis <= TOPK {
            assert!(a.iter().chain(b).all(|&w| w == SENTINEL), "{what}: row {r} (vis {vis}) is dense but was written");
            continue;
        }
        sparse += 1;
        let want = oracle(&c.scores[r * c.stride..r * c.stride + vis], c.mask_words);
        assert_eq!(a, &want[..], "{what}: row {r} (pos {}, vis {vis}): RC kernel vs oracle", c.pos0 + r);
        assert_eq!(b, &want[..], "{what}: row {r} (pos {}, vis {vis}): challenger vs oracle", c.pos0 + r);
    }
    assert_eq!(rc, sb, "{what}: whole mask buffers differ");
    println!("{what}: {} rows ({sparse} sparse) at pos0 {}: masks identical, both equal the oracle", c.t, c.pos0);
}

const CTX: usize = 262_144;

#[test]
#[ignore = "launches CUDA: run inside a granted take"]
fn qsa_pf_topk_exact_synthetic() {
    let e = env();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    // The 511/512/513 boundary at pos0 % 4 == 1, two context sizes for stride/mask_words.
    for ctx in [16_384, CTX] {
        let c = Chunk::new(48, 2041, ctx, |_, vis| (0..vis).map(|_| rng.unit()).collect());
        check(&e, &format!("boundary ctx {ctx}"), &c);
    }
    let c = Chunk::new(40, 2043, 16_384, |_, vis| vec![1.0; vis]);
    check(&e, "boundary all-equal", &c);
    // Ties and special values at moderate width.
    let gens: Vec<(&str, Box<dyn FnMut(usize, usize, &mut Rng) -> Vec<f32>>)> = vec![
        ("all-equal", Box::new(|_, vis, _| vec![2.5; vis])),
        ("all-zero", Box::new(|_, vis, _| vec![0.0; vis])),
        ("few distinct", Box::new(|_, vis, r| (0..vis).map(|_| (r.next() % 3) as f32).collect())),
        ("relu, 100 positive", Box::new(|_, vis, r| {
            let mut v = vec![0.0; vis];
            for _ in 0..100 {
                v[(r.next() % vis as u64) as usize] = r.unit() + 0.1;
            }
            v
        })),
        ("signed zeros and negatives", Box::new(|_, vis, r| (0..vis).map(|_| match r.next() % 4 { 0 => 0.0, 1 => -0.0, 2 => -r.unit(), _ => r.unit() * 1e-3 }).collect())),
        ("infinities", Box::new(|_, vis, r| (0..vis).map(|b| if b % 97 == 0 { f32::INFINITY } else if b % 89 == 0 { f32::NEG_INFINITY } else { r.normal() }).collect())),
        ("ascending ramp", Box::new(|_, vis, _| (0..vis).map(|b| b as f32).collect())),
        ("descending ramp", Box::new(|_, vis, _| (0..vis).map(|b| (vis - b) as f32).collect())),
        ("ascending, ties in pairs", Box::new(|_, vis, _| (0..vis).map(|b| (b / 2) as f32).collect())),
        ("periodic 1000", Box::new(|_, vis, _| (0..vis).map(|b| ((b % 1000) as f32 * 0.37).sin()).collect())),
        ("relu gaussian sums", Box::new(|_, vis, r| (0..vis).map(|_| (0..4).map(|_| r.normal().max(0.0)).sum()).collect())),
        ("clustered maxima", Box::new(|_, vis, r| (0..vis).map(|b| if b + 600 >= vis { 10.0 + r.unit() } else { r.unit() }).collect())),
    ];
    for (what, mut g) in gens {
        // Moderate width with ragged rows, then the widest rows of a 262,144 context.
        for (t, pos0) in [(37, 9_001), (64, CTX - 64)] {
            let c = Chunk::new(t, pos0, CTX, |r, vis| g(r, vis, &mut rng));
            check(&e, &format!("{what} t {t}"), &c);
        }
    }
    // A second chunk over the first one's stale scratch: same buffers' worth of padding values.
    let c = Chunk::new(300, 70_000, CTX, |_, vis| (0..vis).map(|_| rng.normal()).collect());
    check(&e, "gaussian, 300 rows", &c);
}

/// Regression rows: two real attention-score rows (layer 11 at position 54,272 and layer 7 at position 49,152 of a
/// 131,072-token prompt) that catch an admission-cut error in qsa_pf_topk_sb: a cut that keeps agreed low bits (the
/// ~block bits every early block shares) in the cut mask rejects later blocks that belong in the top 512, so the
/// mask differs from the oracle. tests/data/qsa_pf_topk_dxs_rows.bin: b"PFTKREG1", count,
/// then per row: position, vis (u32) and vis score bit patterns (u32).
#[test]
#[ignore = "launches CUDA: run inside a granted take"]
fn qsa_pf_topk_exact_dxs_regression() {
    let bytes = fixture("qsa_pf_topk_dxs_rows.bin");
    let mut r = Reader(&bytes);
    assert_eq!(r.take(8), b"PFTKREG1");
    let e = env();
    for _ in 0..r.u32() {
        let (pos, vis) = (r.u32() as usize, r.u32() as usize);
        let sc: Vec<f32> = (0..vis).map(|_| f32::from_bits(r.u32())).collect();
        let c = Chunk::new(1, pos, CTX, |_, v| {
            assert_eq!(v, vis);
            sc.clone()
        });
        check(&e, &format!("DXS row at {pos}"), &c);
    }
}

/// One dumped row: (layer, pos, vis, scores, engine mask words).
type DumpRow = (u32, usize, usize, Vec<f32>, Vec<u32>);

fn read_dump(path: &str) -> Vec<DumpRow> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut r = Reader(&bytes);
    let mut out = vec![];
    while !r.done() {
        assert_eq!(r.take(4), b"PFSD");
        let (layer, pos, vis, mw) = (r.u32(), r.u32() as usize, r.u32() as usize, r.u32() as usize);
        let sc = r.f32s(vis);
        let m: Vec<u32> = (0..mw).map(|_| r.u32()).collect();
        out.push((layer, pos, vis, sc, m));
    }
    out
}

#[test]
#[ignore = "launches CUDA: run inside a granted take; needs DGX_PF_SCORE_DUMP_FILE"]
fn qsa_pf_topk_exact_dumped() {
    let Ok(path) = std::env::var("DGX_PF_SCORE_DUMP_FILE") else {
        panic!("set DGX_PF_SCORE_DUMP_FILE to a DGX_PF_SCORE_DUMP file");
    };
    let e = env();
    let rows = read_dump(&path);
    let mut n = 0;
    for (layer, pos, vis, sc, engine) in &rows {
        // A context whose mask width is the engine's: vis_max = 32 * mask_words.
        let ctx = (engine.len() * 32 - 1) * 4;
        let c = Chunk::new(1, *pos, ctx, |_, v| {
            assert_eq!(v, *vis);
            sc.clone()
        });
        let (rc, _) = select(&e, &c, false, 1);
        let (sb, _) = select(&e, &c, true, 1);
        let want = oracle(sc, c.mask_words);
        assert_eq!(c.mask_words, engine.len());
        assert_eq!(&rc, engine, "layer {layer} pos {pos}: RC kernel here vs the engine's mask");
        assert_eq!(rc, want, "layer {layer} pos {pos}: RC vs oracle");
        assert_eq!(sb, want, "layer {layer} pos {pos}: challenger vs oracle");
        n += 1;
    }
    println!("{path}: {n} real rows, both kernels equal the oracle and the engine's masks");
}

/// Timing of both selectors on one full 4,096-row score block ending at 32K, 131K and 262K.
/// Synthetic rows (relu sums) and, with DGX_PF_SCORE_DUMP_FILE, rows built from the dump (each
/// row takes the next dumped row of that layer at or after it, cut to its own width, or the
/// last dumped row cycled to its width).
#[test]
#[ignore = "launches CUDA and measures time: run inside a granted take"]
fn qsa_pf_topk_bench() {
    let e = env();
    let reps: usize = std::env::var("PF_TOPK_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let dump = std::env::var("DGX_PF_SCORE_DUMP_FILE").ok().map(|p| read_dump(&p));
    for end in [32_768usize, 131_072, CTX] {
        let (t, pos0) = (4096, end - 4096);
        let mut rng = Rng(end as u64 * 7 + 1);
        let mut sets: Vec<(String, Chunk)> = vec![(
            "synthetic relu sums".into(),
            Chunk::new(t, pos0, CTX, |_, vis| (0..vis).map(|_| (0..4).map(|_| rng.normal().max(0.0)).sum()).collect()),
        )];
        if let Some(d) = &dump {
            let mut layers: Vec<u32> = d.iter().map(|x| x.0).collect();
            layers.sort();
            layers.dedup();
            for &l in layers.iter().take(3) {
                let rows: Vec<&DumpRow> = d.iter().filter(|x| x.0 == l && x.1 + 1024 >= pos0 && x.1 < end + 1024).collect();
                if rows.is_empty() {
                    continue;
                }
                // The next dumped row at or after r, else the last; cycled if it is narrower.
                let c = Chunk::new(t, pos0, CTX, |r, vis| {
                    let src = rows.iter().find(|x| x.1 >= pos0 + r).unwrap_or(rows.last().unwrap());
                    (0..vis).map(|b| src.3[b % src.2]).collect()
                });
                sets.push((format!("dump layer {l}"), c));
            }
        }
        for (what, c) in &sets {
            let (a, ta) = select(&e, c, false, reps);
            let (b, tb) = select(&e, c, true, reps);
            assert_eq!(a, b, "{what} end {end}: masks differ");
            println!("bench end {end:6} rows {t} {what:22}: rc {ta:8.3} ms  sb {tb:8.3} ms  ratio sb/rc {:.3}", tb / ta);
        }
    }
}
