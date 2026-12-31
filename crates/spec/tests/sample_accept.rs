//! The sampling kernels (kernels/sample.cu):
//! - token-for-token agreement with `reference/sample_ref.py`, a NumPy model of
//!   the sampler filters and rejection sampler with the same keyed noise;
//! - chi-square tests that speculative acceptance emits tokens with the target
//!   distribution, on the candidate path and on the full-logits path;
//! - determinism under a fixed seed and position, independent of batch layout.

use std::collections::HashMap;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Function, HostBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::names;
use dgx_spec::sample::*;

// ---- inputs and launch --------------------------------------------------------

/// One round's sampling inputs, on the host.
#[derive(Clone, Default)]
struct Batch {
    seqs: Vec<SampleSeq>,
    row_seq: Vec<u32>,
    nc: i32,
    cand_logit: Vec<f32>,
    cand_id: Vec<i32>,
    vocab: i32,
    full: Option<Vec<f32>>,
    mask: Option<Vec<u32>>,
    draft_tok: Vec<i32>,
    q_mode: i32,
    q_k: i32,
    q_ids: Vec<i32>,
    q_p: Vec<f32>,
    q_dense: Vec<f32>,
    t2d: Vec<i32>,
    q_vocab: i32,
}

struct Results {
    rows: Vec<SampleRow>,
    n_emitted: Vec<u32>,
    last_token: Vec<i32>,
    ring: Vec<SampleOut>,
}

impl Results {
    fn tokens(&self, s: usize) -> &[i32] {
        &self.ring[s].tokens[..self.ring[s].n_tokens as usize]
    }
}

struct Gpu {
    ctx: Arc<Context>,
    stream: Stream,
    prep: Function,
    accept: Function,
}

fn gpu() -> Gpu {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    Gpu {
        prep: module.function(names::SAMPLE_PREP).unwrap(),
        accept: module.function(names::SAMPLE_ACCEPT).unwrap(),
        stream: Stream::new(&ctx).unwrap(),
        ctx,
    }
}

/// Uploads a slice, or returns None (a null pointer) when it is empty.
fn up<T: Copy>(ctx: &Arc<Context>, v: &[T]) -> Option<DeviceBuffer<T>> {
    (!v.is_empty()).then(|| {
        let mut d = DeviceBuffer::alloc(ctx, v.len()).unwrap();
        d.copy_from_host(v).unwrap();
        d
    })
}

fn ptr<T: Copy>(b: &Option<DeviceBuffer<T>>) -> u64 {
    b.as_ref().map_or(0, |b| b.device_ptr())
}

impl Gpu {
    fn run(&self, b: &Batch, tag: u32) -> Results {
        self.run_with_last(b, tag, None)
    }

    /// [`run`](Self::run) with `last_token` preset to `last_init` (otherwise it is uninitialised device memory), to
    /// tell a sequence whose last_token the kernel left alone from one it overwrote.
    fn run_with_last(&self, b: &Batch, tag: u32, last_init: Option<&[i32]>) -> Results {
        let ctx = &self.ctx;
        let (r, s) = (b.row_seq.len(), b.seqs.len());
        let seqs = up(ctx, &b.seqs);
        let row_seq = up(ctx, &b.row_seq);
        let cand_logit = up(ctx, &b.cand_logit);
        let cand_id = up(ctx, &b.cand_id);
        let full = up(ctx, b.full.as_deref().unwrap_or(&[]));
        let mask = up(ctx, b.mask.as_deref().unwrap_or(&[]));
        let draft_tok = up(ctx, &b.draft_tok);
        let q_ids = up(ctx, &b.q_ids);
        let q_p = up(ctx, &b.q_p);
        let q_dense = up(ctx, &b.q_dense);
        let t2d = up(ctx, &b.t2d);
        let mut rows = DeviceBuffer::<SampleRow>::alloc(ctx, r).unwrap();
        // sample_prep writes only the fields its mode uses; to_vec copies them all.
        rows.memset_u8(0).unwrap();
        let n_emitted = DeviceBuffer::<u32>::alloc(ctx, s).unwrap();
        let mut last_token = DeviceBuffer::<i32>::alloc(ctx, s).unwrap();
        if let Some(init) = last_init {
            assert_eq!(init.len(), s);
            last_token.copy_from_host(init).unwrap();
        }
        let ring = HostBuffer::<SampleOut>::alloc_zeroed(ctx, s).unwrap();

        let q = SampleDraft {
            tokens: ptr(&draft_tok),
            q_mode: b.q_mode,
            q_k: b.q_k,
            q_ids: ptr(&q_ids),
            q_p: ptr(&q_p),
            q_dense: ptr(&q_dense),
            t2d: ptr(&t2d),
            q_vocab: b.q_vocab,
            _pad: 0,
        };
        let (p_seqs, p_row_seq, p_cl, p_ci) = (ptr(&seqs), ptr(&row_seq), ptr(&cand_logit), ptr(&cand_id));
        let (p_full, p_mask, p_rows) = (ptr(&full), ptr(&mask), rows.device_ptr());
        let (p_ne, p_lt, p_ring) = (n_emitted.device_ptr(), last_token.device_ptr(), ring.device_ptr());
        let (nc, vocab) = (b.nc, b.vocab);
        let tag_buf = up(ctx, &[tag]).unwrap();
        let (p_tag, depth) = (tag_buf.device_ptr(), 1u32);
        unsafe {
            self.stream
                .launch(
                    &self.prep,
                    &LaunchConfig::linear(r as u32, 512),
                    &mut args![p_seqs, p_row_seq, p_cl, p_ci, nc, p_full, vocab, p_mask, p_rows],
                )
                .unwrap();
            self.stream
                .launch(
                    &self.accept,
                    &LaunchConfig::linear(s as u32, 512).with_pdl(true),
                    &mut args![p_seqs, p_rows, q, p_full, vocab, p_mask, p_ne, p_lt, p_ring, p_tag, depth],
                )
                .unwrap();
        }
        self.stream.synchronize().unwrap();
        Results {
            rows: rows.to_vec().unwrap(),
            n_emitted: n_emitted.to_vec().unwrap(),
            last_token: last_token.to_vec().unwrap(),
            ring: ring.as_slice().to_vec(),
        }
    }
}

// ---- reference fixture --------------------------------------------------------

struct Arr(Vec<u8>);

impl Arr {
    fn get<T: Copy + Default>(&self) -> Vec<T> {
        let n = self.0.len() / size_of::<T>();
        let mut v = vec![T::default(); n];
        // SAFETY: plain-old-data types; the fixture is little-endian like the host.
        unsafe { std::ptr::copy_nonoverlapping(self.0.as_ptr(), v.as_mut_ptr().cast::<u8>(), n * size_of::<T>()) };
        v
    }
}

struct RefBatch {
    name: String,
    batch: Batch,
    a: HashMap<String, Arr>,
}

fn fixture() -> Vec<RefBatch> {
    let bytes = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/sample_ref.bin")).unwrap();
    let mut p = &bytes[..];
    let mut take = |n: usize| {
        let (a, b) = p.split_at(n);
        p = b;
        a.to_vec()
    };
    assert_eq!(take(8), b"SMPREF01");
    let u32_ = |b: Vec<u8>| u32::from_le_bytes(b.try_into().unwrap());
    let n_batches = u32_(take(4));
    let mut out = Vec::new();
    for _ in 0..n_batches {
        let len = u16::from_le_bytes(take(2).try_into().unwrap()) as usize;
        let name = String::from_utf8(take(len)).unwrap();
        let meta: Vec<i32> = (0..5).map(|_| u32_(take(4)) as i32).collect();
        let n_arrays = u32_(take(4));
        let mut a = HashMap::new();
        for _ in 0..n_arrays {
            let len = u16::from_le_bytes(take(2).try_into().unwrap()) as usize;
            let an = String::from_utf8(take(len)).unwrap();
            let hdr = take(2);
            let elem = [1, 0, 4, 0, 4, 4, 8][hdr[0] as usize];
            let n: usize = (0..hdr[1]).map(|_| u32_(take(4)) as usize).product();
            a.insert(an, Arr(take(n * elem)));
        }
        let f32s = |k: &str| a[k].get::<f32>();
        let i32s = |k: &str| a[k].get::<i32>();
        let u32s = |k: &str| a[k].get::<u32>();
        let (row_start, n_draft, pos0) = (u32s("row_start"), u32s("n_draft"), u32s("pos0"));
        let (temperature, top_k, top_p, min_p) = (f32s("temperature"), i32s("top_k"), f32s("top_p"), f32s("min_p"));
        let seed = a["seed"].get::<u64>();
        let seqs = (0..row_start.len())
            .map(|s| SampleSeq {
                row_start: row_start[s],
                n_draft: n_draft[s],
                pos0: pos0[s],
                temperature: temperature[s],
                top_k: top_k[s],
                top_p: top_p[s],
                min_p: min_p[s],
                _pad: 0,
                seed: seed[s],
            })
            .collect();
        let batch = Batch {
            seqs,
            row_seq: u32s("row_seq"),
            nc: 64,
            cand_logit: f32s("cand_logit"),
            cand_id: i32s("cand_id"),
            vocab: 4096,
            full: (meta[2] != 0).then(|| f32s("full")),
            mask: (meta[3] != 0).then(|| u32s("mask")),
            draft_tok: i32s("draft_tok"),
            q_mode: meta[0],
            q_k: meta[1],
            q_ids: i32s("q_ids"),
            q_p: f32s("q_p"),
            q_dense: f32s("q_dense"),
            t2d: i32s("t2d"),
            q_vocab: meta[4],
        };
        out.push(RefBatch { name, batch, a });
    }
    out
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn matches_numpy_reference() {
    let g = gpu();
    for rb in fixture() {
        let res = g.run(&rb.batch, 7);
        let a = &rb.a;
        let (want_n, want_tok) = (a["want_n_emitted"].get::<u32>(), a["want_tokens"].get::<i32>());
        let (want_status, want_acc) = (a["want_status"].get::<i32>(), a["want_n_accepted"].get::<u32>());
        let (row_mode, row_argmax) = (a["row_mode"].get::<i32>(), a["row_argmax"].get::<i32>());
        for (r, row) in res.rows.iter().enumerate() {
            assert_eq!((row.mode, row.argmax), (row_mode[r], row_argmax[r]), "{} row {r}", rb.name);
        }
        let mut mismatches = 0;
        for s in 0..rb.batch.seqs.len() {
            // The fixture stores tokens at its own stride (sample_ref.py MAX_OUT).
            let stride = want_tok.len() / rb.batch.seqs.len();
            let want = &want_tok[s * stride..][..want_n[s] as usize];
            let o = &res.ring[s];
            assert_eq!(o.tag, 7);
            assert_eq!(res.n_emitted[s], o.n_tokens);
            assert_eq!(res.last_token[s], res.tokens(s).last().copied().unwrap_or(-1));
            if res.tokens(s) != want || o.status != want_status[s] || o.n_accepted != want_acc[s] {
                mismatches += 1;
                eprintln!(
                    "{} seq {s}: got {:?} status {} accepted {}, want {:?} status {} accepted {}",
                    rb.name,
                    res.tokens(s),
                    o.status,
                    o.n_accepted,
                    want,
                    want_status[s],
                    want_acc[s]
                );
            }
        }
        let emitted: u32 = res.n_emitted.iter().sum();
        let need_full = res.ring.iter().filter(|o| o.status == STATUS_NEED_FULL).count();
        eprintln!(
            "{:16} {} seqs, {} rows, {emitted} tokens emitted, {need_full} need full logits, {mismatches} mismatches",
            rb.name,
            rb.batch.seqs.len(),
            rb.batch.row_seq.len()
        );
        assert_eq!(mismatches, 0, "{}", rb.name);
    }
}

// ---- distribution tests --------------------------------------------------------

/// SplitMix64: the host RNG for synthetic logits and draft draws.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.unit().max(1e-300), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
    /// Index drawn from unnormalised weights.
    fn pick(&mut self, w: &[f64]) -> usize {
        let mut t = self.unit() * w.iter().sum::<f64>();
        for (i, &x) in w.iter().enumerate() {
            t -= x;
            if t < 0.0 {
                return i;
            }
        }
        w.len() - 1
    }
}

/// p(x) for a row descriptor, as the kernels evaluate it; `logits` is the
/// row's full logits for MODE_FULL.
fn row_dist(d: &SampleRow, logits: &[f32], vocab: usize) -> Vec<f64> {
    let mut p = vec![0.0; vocab];
    match d.mode {
        MODE_LIST => {
            for j in 0..d.n as usize {
                p[d.ids[j] as usize] = d.p[j] as f64;
            }
        }
        MODE_FULL => {
            for (x, &l) in logits.iter().enumerate() {
                let l = l / d.temp;
                let b = l.to_bits();
                let key = if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 };
                if key >= d.thr_key {
                    p[x] = ((l - d.m).exp() * d.inv_z) as f64;
                }
            }
        }
        _ => p[d.argmax as usize] = 1.0,
    }
    p
}

/// Pearson chi-square of `counts` against `probs`, with categories of
/// expected count below 5 pooled into one. Returns (statistic, dof).
fn chi_square(counts: &[u64], probs: &[f64]) -> (f64, usize) {
    let n: u64 = counts.iter().sum();
    let total_p: f64 = probs.iter().sum();
    let (mut stat, mut cats) = (0.0, 0);
    let (mut pool_o, mut pool_e) = (0.0, 0.0);
    for (&o, &p) in counts.iter().zip(probs) {
        let e = n as f64 * p / total_p;
        if e >= 5.0 {
            stat += (o as f64 - e).powi(2) / e;
            cats += 1;
        } else {
            pool_o += o as f64;
            pool_e += e;
        }
    }
    if pool_e > 0.0 {
        if pool_e >= 5.0 {
            stat += (pool_o - pool_e).powi(2) / pool_e;
            cats += 1;
        }
    }
    (stat, cats - 1)
}

/// The chi-square quantile at upper tail 1e-4 (z = 3.719), Wilson-Hilferty.
fn chi2_critical(dof: usize) -> f64 {
    let k = dof as f64;
    let z = 3.719;
    k * (1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)).sqrt()).powi(3)
}

/// Runs `n_seqs` sequences that each verify `depth` drafts against the same
/// per-depth target rows, with drafts drawn on the host from q. Checks the
/// emitted token at every depth against that depth's target distribution.
fn check_distribution(label: &str, b: &mut Batch, depth: usize, row_logits: &[Vec<f32>], q: &[Vec<f64>]) {
    let g = gpu();
    let vocab = b.vocab as usize;
    let n_seqs = b.seqs.len();
    let mut rng = Rng(0xD15EA5E);
    b.draft_tok = vec![-1; n_seqs * (depth + 1)];
    for s in 0..n_seqs {
        for i in 0..depth {
            b.draft_tok[s * (depth + 1) + i] = rng.pick(&q[i]) as i32;
        }
    }
    let res = g.run(b, 1);
    for (s, o) in res.ring.iter().enumerate() {
        assert_eq!((o.tag, o.status), (1, STATUS_OK), "seq {s}");
    }
    let mut accepted = vec![0u64; depth + 1];
    for o in &res.ring {
        accepted[o.n_accepted as usize] += 1;
    }
    eprintln!("{label}: {n_seqs} seqs, drafts accepted histogram {accepted:?}");

    for i in 0..=depth {
        let p = row_dist(&res.rows[i], &row_logits[i], vocab);
        let mut counts = vec![0u64; vocab];
        for (s, o) in res.ring.iter().enumerate() {
            if o.n_tokens as usize > i {
                counts[o.tokens[i] as usize] += 1;
            }
            // Every sequence's rows share one distribution per depth.
            let (d, d0) = (&res.rows[s * (depth + 1) + i], &res.rows[i]);
            assert_eq!((d.mode, d.argmax, d.n), (d0.mode, d0.argmax, d0.n));
        }
        let impossible: u64 = counts.iter().zip(&p).filter(|&(_, &p)| p == 0.0).map(|(&c, _)| c).sum();
        assert_eq!(impossible, 0, "{label} position {i}: tokens with target probability 0 were emitted");
        let (stat, dof) = chi_square(&counts, &p);
        let crit = chi2_critical(dof);
        eprintln!(
            "{label} position {i}: {} draws, support {}, chi2 {stat:.1} on {dof} dof (critical {crit:.1})",
            counts.iter().sum::<u64>(),
            p.iter().filter(|&&x| x > 0.0).count()
        );
        assert!(stat < crit, "{label} position {i}: emitted tokens do not follow the target distribution");
        if i < depth {
            // The test can tell distributions apart: the draft's own
            // distribution is rejected by a wide margin.
            let mut qc = vec![0u64; vocab];
            for s in 0..n_seqs {
                qc[b.draft_tok[s * (depth + 1) + i] as usize] += 1;
            }
            let (qs, qd) = chi_square_lenient(&qc, &p);
            eprintln!("{label} position {i}: drafts vs target chi2 {qs:.0} on {qd} dof (control)");
            assert!(qs > 10.0 * chi2_critical(qd));
        }
    }
}

/// chi_square without the empty-category assertion, for the control.
fn chi_square_lenient(counts: &[u64], probs: &[f64]) -> (f64, usize) {
    let n: u64 = counts.iter().sum();
    let mut stat = 0.0;
    let mut cats = 0;
    for (&o, &p) in counts.iter().zip(probs) {
        let e = (n as f64 * p).max(0.5);
        stat += (o as f64 - e).powi(2) / e;
        cats += 1;
    }
    (stat, cats - 1)
}

fn peaked_logits(rng: &mut Rng, vocab: usize, spread: f64) -> Vec<f32> {
    let mut l: Vec<f32> = (0..vocab).map(|_| (rng.normal() * spread) as f32).collect();
    for _ in 0..3 {
        l[(rng.next() % vocab as u64) as usize] += 4.0;
    }
    l
}

fn top_candidates(l: &[f32], nc: usize) -> (Vec<f32>, Vec<i32>) {
    let mut ids: Vec<i32> = (0..l.len() as i32).collect();
    ids.sort_by(|&a, &b| l[b as usize].total_cmp(&l[a as usize]).then(a.cmp(&b)));
    ids.truncate(nc);
    ids.reverse(); // unsorted order, as the lm_head may emit them
    (ids.iter().map(|&i| l[i as usize]).collect(), ids)
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn acceptance_preserves_target_distribution_candidates() {
    // Qwen's recommended sampling (T 0.6, top_k 20, top_p 0.95) on the
    // candidate path; sparse draft distributions that overlap the target only
    // partly, so both acceptance and the residual draw matter.
    const DEPTH: usize = 2;
    const N: usize = 1 << 17;
    let vocab = 2048;
    let mut rng = Rng(42);
    let row_logits: Vec<Vec<f32>> = (0..=DEPTH).map(|_| peaked_logits(&mut rng, vocab, 1.0)).collect();
    let mut q_ids = vec![vec![-1i32; 32]; DEPTH + 1];
    let mut q = vec![vec![0.0f64; vocab]; DEPTH];
    for i in 0..DEPTH {
        // q: softmax of perturbed logits over the target's top 24 plus 8 random tokens.
        let (_, top) = top_candidates(&row_logits[i], 24);
        let mut ids = top.clone();
        while ids.len() < 32 {
            ids.push((rng.next() % vocab as u64) as i32);
        }
        ids.sort();
        ids.dedup();
        let w: Vec<f64> =
            ids.iter().map(|&x| ((row_logits[i][x as usize] as f64 / 0.6) * 0.7 + rng.normal() * 0.5).exp()).collect();
        let z: f64 = w.iter().sum();
        for (j, &x) in ids.iter().enumerate() {
            q[i][x as usize] = w[j] / z;
            q_ids[i][j] = x;
        }
    }
    let mut b = Batch { nc: 64, vocab: vocab as i32, q_mode: 1, q_k: 32, ..Default::default() };
    for s in 0..N {
        b.seqs.push(SampleSeq {
            row_start: (s * (DEPTH + 1)) as u32,
            n_draft: DEPTH as u32,
            pos0: 1000,
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            _pad: 0,
            seed: 0x5EED_0000 + s as u64,
        });
        for (i, l) in row_logits.iter().enumerate() {
            b.row_seq.push(s as u32);
            let (cl, ci) = top_candidates(l, 64);
            b.cand_logit.extend(cl);
            b.cand_id.extend(ci);
            b.q_ids.extend(&q_ids[i]);
            b.q_p.extend(q_ids[i].iter().map(|&x| if x < 0 || i == DEPTH { 0.0 } else { q[i][x as usize] as f32 }));
        }
    }
    check_distribution("candidates", &mut b, DEPTH, &row_logits, &q);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn acceptance_preserves_target_distribution_full_logits() {
    // top_p 0.9 without top_k: the full-logits path, with a dense draft
    // distribution over a reduced draft vocabulary that lacks some target tokens.
    const DEPTH: usize = 2;
    const N: usize = 1 << 15;
    let vocab = 1024;
    let mut rng = Rng(7);
    let row_logits: Vec<Vec<f32>> = (0..=DEPTH).map(|_| peaked_logits(&mut rng, vocab, 1.5)).collect();
    let d_vocab: Vec<usize> = (0..vocab).filter(|&x| x % 5 != 3).collect();
    let mut t2d = vec![-1i32; vocab];
    for (j, &x) in d_vocab.iter().enumerate() {
        t2d[x] = j as i32;
    }
    let mut q = vec![vec![0.0f64; vocab]; DEPTH];
    let mut q_rows = vec![vec![0.0f32; d_vocab.len()]; DEPTH + 1];
    for i in 0..DEPTH {
        let w: Vec<f64> =
            d_vocab.iter().map(|&x| ((row_logits[i][x] as f64) / 0.9 + rng.normal() * 0.4).exp()).collect();
        let z: f64 = w.iter().sum();
        for (j, &x) in d_vocab.iter().enumerate() {
            q[i][x] = w[j] / z;
            q_rows[i][j] = (w[j] / z) as f32;
        }
    }
    let mut b = Batch {
        nc: 64,
        vocab: vocab as i32,
        q_mode: 2,
        q_vocab: d_vocab.len() as i32,
        t2d,
        full: Some(Vec::new()),
        ..Default::default()
    };
    let full = b.full.as_mut().unwrap();
    for s in 0..N {
        b.seqs.push(SampleSeq {
            row_start: (s * (DEPTH + 1)) as u32,
            n_draft: DEPTH as u32,
            pos0: 77,
            temperature: 0.9,
            top_k: 0,
            top_p: 0.9,
            min_p: 0.0,
            _pad: 0,
            seed: 0xF011_0000 + s as u64,
        });
        for (i, l) in row_logits.iter().enumerate() {
            b.row_seq.push(s as u32);
            let (cl, ci) = top_candidates(l, 64);
            b.cand_logit.extend(cl);
            b.cand_id.extend(ci);
            full.extend(l);
            b.q_dense.extend(&q_rows[i]);
        }
    }
    check_distribution("full logits", &mut b, DEPTH, &row_logits, &q);
}

// ---- determinism --------------------------------------------------------------

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn deterministic_for_seed_and_position() {
    let g = gpu();
    let rb = fixture().into_iter().find(|r| r.name == "sparse_q").unwrap();
    let b = &rb.batch;
    let first = g.run(b, 3);
    let again = g.run(b, 4);
    for s in 0..b.seqs.len() {
        assert_eq!(first.tokens(s), again.tokens(s), "rerun, seq {s}");
    }

    // The same sequences in reverse order, with their rows relaid: every
    // sequence keeps its tokens.
    let mut rev = Batch { seqs: Vec::new(), row_seq: Vec::new(), ..b.clone() };
    let (nc, qk) = (b.nc as usize, b.q_k as usize);
    let v = b.vocab as usize;
    let full = b.full.as_ref().unwrap();
    let mut new_full = Vec::new();
    (rev.cand_logit, rev.cand_id, rev.draft_tok, rev.q_ids, rev.q_p) = Default::default();
    for (ns, sq) in b.seqs.iter().rev().enumerate() {
        let mut sq2 = *sq;
        sq2.row_start = rev.row_seq.len() as u32;
        for r in sq.row_start as usize..=(sq.row_start + sq.n_draft) as usize {
            rev.row_seq.push(ns as u32);
            rev.cand_logit.extend(&b.cand_logit[r * nc..][..nc]);
            rev.cand_id.extend(&b.cand_id[r * nc..][..nc]);
            rev.draft_tok.push(b.draft_tok[r]);
            rev.q_ids.extend(&b.q_ids[r * qk..][..qk]);
            rev.q_p.extend(&b.q_p[r * qk..][..qk]);
            new_full.extend(&full[r * v..][..v]);
        }
        rev.seqs.push(sq2);
    }
    rev.full = Some(new_full);
    let relaid = g.run(&rev, 5);
    let n = b.seqs.len();
    for s in 0..n {
        assert_eq!(first.tokens(s), relaid.tokens(n - 1 - s), "relaid, seq {s}");
    }

    // A different seed changes some sampled outputs; greedy ones stay.
    let mut reseeded = b.clone();
    for sq in &mut reseeded.seqs {
        sq.seed ^= 0xABCDEF;
    }
    let other = g.run(&reseeded, 6);
    let changed = (0..n).filter(|&s| first.tokens(s) != other.tokens(s)).count();
    let changed_greedy =
        (0..n).filter(|&s| b.seqs[s].temperature <= 0.0 && first.tokens(s) != other.tokens(s)).count();
    eprintln!("reseeded: {changed} of {n} sequences changed, {changed_greedy} greedy");
    assert!(changed > 0 && changed_greedy == 0);
}

// ---- non-finite containment -------------------------------------------

/// Every field of two rows, bit for bit.
fn rows_identical(a: &SampleRow, b: &SampleRow) -> bool {
    (a.mode, a.status, a.argmax, a.n, a.temp.to_bits(), a.m.to_bits(), a.thr_key, a.inv_z.to_bits())
        == (b.mode, b.status, b.argmax, b.n, b.temp.to_bits(), b.m.to_bits(), b.thr_key, b.inv_z.to_bits())
        && a.ids == b.ids
        && a.p.map(f32::to_bits) == b.p.map(f32::to_bits)
}

/// Runs `base` and then `base` after `poison`, with `last_token` preset to 1000 + s, and checks that sequence `seq`
/// (poisoned at its row `row`) reports STATUS_NONFINITE with nothing emitted and last_token untouched, that every
/// other sequence is bit-identical to the clean run, and that `neg_inf_seq` (which carries -Inf logits in `base`
/// itself) is STATUS_OK.
fn check_nonfinite(g: &Gpu, label: &str, base: &Batch, poison: impl Fn(&mut Batch), seq: usize, row: usize, neg_inf_seq: Option<usize>) {
    const TAG: u32 = 7;
    let n = base.seqs.len();
    let init: Vec<i32> = (0..n as i32).map(|s| 1000 + s).collect();
    // The clean launch first, so that stale device state would show in the poisoned one.
    let clean = g.run_with_last(base, TAG, Some(&init));
    for s in 0..n {
        assert_eq!(clean.ring[s].status, STATUS_OK, "{label}: clean run, seq {s}");
        assert!(clean.ring[s].n_tokens > 0, "{label}: clean run, seq {s} emitted nothing");
        assert_eq!(clean.last_token[s], clean.tokens(s).last().copied().unwrap(), "{label}: clean run, seq {s} last_token");
    }
    let mut bad = base.clone();
    poison(&mut bad);
    let hit = g.run_with_last(&bad, TAG, Some(&init));

    let o = &hit.ring[seq];
    assert_eq!(o.tag, TAG, "{label}: seq {seq} tag");
    assert_eq!(o.status, STATUS_NONFINITE, "{label}: seq {seq} status");
    assert_eq!(o.n_tokens, 0, "{label}: seq {seq} n_tokens");
    assert_eq!(o.n_accepted, 0, "{label}: seq {seq} n_accepted");
    assert_eq!(hit.n_emitted[seq], 0, "{label}: seq {seq} n_emitted");
    assert_eq!(hit.last_token[seq], init[seq], "{label}: seq {seq} last_token changed");
    let prow = &hit.rows[bad.seqs[seq].row_start as usize + row];
    assert_eq!((prow.mode, prow.status, prow.argmax), (MODE_GREEDY, STATUS_NONFINITE, 0), "{label}: seq {seq} row {row}");

    for s in (0..n).filter(|&s| s != seq) {
        let (a, b) = (&clean.ring[s], &hit.ring[s]);
        assert_eq!((a.tag, a.n_tokens, a.status, a.n_accepted), (b.tag, b.n_tokens, b.status, b.n_accepted), "{label}: seq {s} ring entry");
        assert_eq!(a.tokens, b.tokens, "{label}: seq {s} tokens");
        assert_eq!(clean.n_emitted[s], hit.n_emitted[s], "{label}: seq {s} n_emitted");
        assert_eq!(clean.last_token[s], hit.last_token[s], "{label}: seq {s} last_token");
        let r0 = base.seqs[s].row_start as usize;
        for r in r0..=r0 + base.seqs[s].n_draft as usize {
            assert!(rows_identical(&clean.rows[r], &hit.rows[r]), "{label}: seq {s} row {r} differs from the clean run");
        }
    }
    let neg = neg_inf_seq.map_or(String::new(), |k| {
        assert_eq!(hit.ring[k].status, STATUS_OK, "{label}: -Inf seq {k} must stay STATUS_OK");
        assert!(hit.ring[k].n_tokens > 0, "{label}: -Inf seq {k} emitted nothing");
        format!(", -Inf seq {k}: status {} n_tokens {}", hit.ring[k].status, hit.ring[k].n_tokens)
    });
    eprintln!("nonfinite seq {seq} ({label}): status {}, others identical ({n} seqs){neg}", o.status);
}

/// Six sequences of three rows (two drafts) on the candidate path, sampled and greedy mixed. Sequence 4's row 1 holds
/// a -Inf padding candidate (id -1) and a -Inf candidate with a valid id: not poison, so it stays in the clean batch.
fn nonfinite_candidate_batch() -> Batch {
    const NEG_INF_SEQ: usize = 4;
    let (vocab, depth) = (2048usize, 2usize);
    let mut rng = Rng(0xD6E8_0089);
    let mut b = Batch { nc: 64, vocab: vocab as i32, q_mode: 1, q_k: 32, ..Default::default() };
    for s in 0..6 {
        b.seqs.push(SampleSeq {
            row_start: (s * (depth + 1)) as u32,
            n_draft: depth as u32,
            pos0: 500 + s as u32,
            temperature: if s % 3 == 0 { 0.0 } else { 0.6 },
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            _pad: 0,
            seed: 0x4E46_0000 + s as u64,
        });
        for i in 0..=depth {
            b.row_seq.push(s as u32);
            let l = peaked_logits(&mut rng, vocab, 1.0);
            // Ascending by logit: index 63 is the top candidate, which the drafts propose (greedy sequences accept).
            let (mut cl, mut ci) = top_candidates(&l, 64);
            b.draft_tok.push(if i < depth { ci[63] } else { 0 });
            b.q_ids.extend(&ci[32..]);
            b.q_p.extend((0..32).map(|_| if i < depth { 1.0f32 / 32.0 } else { 0.0 }));
            if s == NEG_INF_SEQ && i == 1 {
                (cl[0], ci[0]) = (f32::NEG_INFINITY, -1);
                cl[1] = f32::NEG_INFINITY;
            }
            b.cand_logit.extend(cl);
            b.cand_id.extend(ci);
        }
    }
    b
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn nonfinite_candidates_contained() {
    let g = gpu();
    let base = nonfinite_candidate_batch();
    // Candidate j of sequence s's row `row` (three rows per sequence, 64 candidates per row).
    let (rows_per_seq, nc) = (base.seqs[0].n_draft as usize + 1, base.nc as usize);
    let cand = |s: usize, row: usize, j: usize| (s * rows_per_seq + row) * nc + j;
    // A NaN in the middle row of a sampled sequence (after an accepted draft).
    check_nonfinite(&g, "NaN, candidates, mid row", &base, |b| b.cand_logit[cand(1, 1, 7)] = f32::NAN, 1, 1, Some(4));
    // +Inf in the first row of a greedy sequence.
    check_nonfinite(&g, "+Inf, candidates, first row, greedy", &base, |b| b.cand_logit[cand(3, 0, 63)] = f32::INFINITY, 3, 0, Some(4));
    // A NaN in the bonus row of a sampled sequence whose drafts were accepted.
    check_nonfinite(&g, "NaN, candidates, bonus row", &base, |b| b.cand_logit[cand(5, 2, 0)] = f32::NAN, 5, 2, Some(4));
    // A NaN with the sign bit set (a poison byte 0xff gives these).
    check_nonfinite(&g, "-NaN, candidates, first row", &base, |b| b.cand_logit[cand(1, 0, 3)] = -f32::NAN, 1, 0, Some(4));
    // Every candidate of a row -Inf: no finite logit (a poisoned Qwen4 lane emitted token 0 this way).
    check_nonfinite(
        &g,
        "all -Inf, candidates, mid row, greedy",
        &base,
        |b| (0..nc).for_each(|j| b.cand_logit[cand(3, 1, j)] = f32::NEG_INFINITY),
        3,
        1,
        Some(4),
    );
}

/// Five sequences of one row on the full-logits path (no candidates, nc = 0), greedy and sampled mixed. Sequence 1
/// holds two -Inf logits: not poison, so it stays in the clean batch.
fn nonfinite_full_batch() -> Batch {
    const NEG_INF_SEQ: usize = 1;
    let vocab = 1024usize;
    let mut rng = Rng(0xF011_0089);
    let mut b = Batch { nc: 0, vocab: vocab as i32, ..Default::default() };
    let mut full = Vec::new();
    for s in 0..5 {
        b.seqs.push(SampleSeq {
            row_start: s as u32,
            n_draft: 0,
            pos0: 900 + s as u32,
            temperature: if s % 2 == 0 { 0.0 } else { 0.9 },
            top_k: 0,
            top_p: 0.9,
            min_p: 0.0,
            _pad: 0,
            seed: 0xF011_8900 + s as u64,
        });
        b.row_seq.push(s as u32);
        let mut l = peaked_logits(&mut rng, vocab, 1.5);
        if s == NEG_INF_SEQ {
            l[7] = f32::NEG_INFINITY;
            l[8] = f32::NEG_INFINITY;
        }
        full.extend(l);
    }
    b.full = Some(full);
    b
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn nonfinite_full_logits_contained() {
    let g = gpu();
    let base = nonfinite_full_batch();
    let v = base.vocab as usize;
    // A NaN in a greedy sequence's full logits.
    check_nonfinite(&g, "NaN, full logits, greedy", &base, |b| b.full.as_mut().unwrap()[2 * v + 100] = f32::NAN, 2, 0, Some(1));
    // +Inf in a sampled sequence's full logits.
    check_nonfinite(&g, "+Inf, full logits, sampled", &base, |b| b.full.as_mut().unwrap()[3 * v + 1023] = f32::INFINITY, 3, 0, Some(1));
    // Every logit of a row -Inf: no finite logit.
    check_nonfinite(&g, "all -Inf, full logits, sampled", &base, |b| b.full.as_mut().unwrap()[3 * v..4 * v].fill(f32::NEG_INFINITY), 3, 0, Some(1));
}

/// top_p at or near 0 keeps the best allowed token, also when the mask allows none of the 64 candidates: the token is
/// one that the mask allows, never an id that no code wrote.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn a_top_p_of_zero_keeps_the_best_allowed_token() {
    let g = gpu();
    let vocab = 2048usize;
    let mut rng = Rng(0x7090_0000);
    let mut b = Batch { nc: 64, vocab: vocab as i32, ..Default::default() };
    let (mut full, mut mask, mut want, mut what) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for top_k in [0, 20] {
        for top_p in [0.0f32, 1e-9, 1e-6, 0.9] {
            for allow in ["no candidate", "one candidate", "everything"] {
                let s = b.seqs.len() as u32;
                b.seqs.push(SampleSeq { row_start: s, n_draft: 0, pos0: 70 + s, temperature: 0.8, top_k, top_p, min_p: 0.0, _pad: 0, seed: 0x7090 + s as u64 });
                b.row_seq.push(s);
                b.draft_tok.push(0);
                let l = peaked_logits(&mut rng, vocab, 1.0);
                let (cl, ci) = top_candidates(&l, 64);
                let ok = |x: usize| match allow {
                    "no candidate" => !ci.contains(&(x as i32)),
                    "one candidate" => x as i32 == ci[20] || !ci.contains(&(x as i32)),
                    _ => true,
                };
                let mut m = vec![0u32; vocab / 32];
                (0..vocab).filter(|x| ok(*x)).for_each(|x| m[x / 32] |= 1 << (x % 32));
                want.push((0..vocab).filter(|x| ok(*x)).max_by(|a, b| l[*a].total_cmp(&l[*b]).then(b.cmp(a))).unwrap() as i32);
                what.push((format!("top_k {top_k}, top_p {top_p}, {allow}"), top_p < 0.5));
                b.cand_logit.extend(cl);
                b.cand_id.extend(ci);
                full.extend(l);
                mask.extend(m);
            }
        }
    }
    b.full = Some(full);
    b.mask = Some(mask.clone());
    let r = g.run_with_last(&b, 1, Some(&vec![5; b.seqs.len()]));
    let mut bad = 0;
    for (s, (name, best_only)) in what.iter().enumerate() {
        let (t, x) = (r.last_token[s], r.tokens(s).first().copied());
        let allowed = (0..vocab as i32).contains(&t) && mask[s * vocab / 32 + t as usize / 32] >> (t % 32) & 1 == 1;
        if r.rows[s].status != STATUS_OK || x != Some(t) || !allowed || r.rows[s].argmax != want[s] || (*best_only && t != want[s]) {
            println!("BAD  {name}: token {t}, argmax {}, status {}, list of {}; the best allowed token is {}", r.rows[s].argmax, r.rows[s].status, r.rows[s].n, want[s]);
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "of {} cases", what.len());
}

// ---- early launch --------------------------------------------------------------

/// The 32-bit words of a slice.
fn words<T: Copy>(v: &[T]) -> Vec<u32> {
    let n = std::mem::size_of_val(v);
    assert!(n.is_multiple_of(4));
    let mut w = vec![0u32; n / 4];
    // SAFETY: plain-old-data types without padding; every bit pattern is a u32.
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr().cast::<u8>(), w.as_mut_ptr().cast::<u8>(), n) };
    w
}

/// Each input of the sampling kernels, written late by the kernel before them: that kernel lets the next one start,
/// spins for about a millisecond, and only then replaces the old values (zeros, read once by the same kernels before,
/// so that a cache may hold them). The results must equal those of launches that wait for everything. The control reads
/// the same late data without a wait and must see old values, or the test shows nothing.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn inputs_written_late_by_the_kernel_before_are_read_in_full() {
    const CYCLES: u32 = 2_000_000;
    const REPEATS: usize = 32;
    const INPUTS: [&str; 5] = ["seqs", "row_seq", "cand_logit", "cand_id", "rows"];
    const ROWS: usize = 4;
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let f = |n| module.function(n).unwrap();
    let (prep, accept, late, early) = (f(names::SAMPLE_PREP), f(names::SAMPLE_ACCEPT), f(names::LATE_COPY_U32), f(names::EARLY_COPY_U32));
    let stream = Stream::new(&ctx).unwrap();
    let b = nonfinite_candidate_batch();
    let (r, s) = (b.row_seq.len() as u32, b.seqs.len() as u32);
    let (q_tok, q_ids, q_p, tag) = (up(&ctx, &b.draft_tok), up(&ctx, &b.q_ids), up(&ctx, &b.q_p), up(&ctx, &[9u32]));
    let q = SampleDraft { tokens: ptr(&q_tok), q_mode: b.q_mode, q_k: b.q_k, q_ids: ptr(&q_ids), q_p: ptr(&q_p), ..Default::default() };
    let row_words = r as usize * size_of::<SampleRow>() / 4;
    let mut good: Vec<Vec<u32>> = vec![words(&b.seqs), words(&b.row_seq), words(&b.cand_logit), words(&b.cand_id), vec![0; row_words]];
    let mut live: Vec<DeviceBuffer<u32>> = good.iter().map(|w| DeviceBuffer::alloc(&ctx, w.len()).unwrap()).collect();
    let p: Vec<u64> = live.iter().map(DeviceBuffer::device_ptr).collect();
    let (nc, vocab, null, p_tag, depth) = (b.nc, b.vocab, 0u64, ptr(&tag), 1u32);

    // One launch of each kernel over the live buffers; `pdl`: it may start before the one ahead has finished.
    let run_prep = |pdl: bool| unsafe {
        stream.launch(&prep, &LaunchConfig::linear(r, 512).with_pdl(pdl), &mut args![p[0], p[1], p[2], p[3], nc, null, vocab, null, p[ROWS]]).unwrap();
    };
    let run_accept = |pdl: bool, ne: &DeviceBuffer<u32>, lt: &DeviceBuffer<i32>, ring: &HostBuffer<SampleOut>| unsafe {
        let (p_ne, p_lt, p_ring) = (ne.device_ptr(), lt.device_ptr(), ring.device_ptr());
        stream.launch(&accept, &LaunchConfig::linear(s, 512).with_pdl(pdl), &mut args![p[0], p[ROWS], q, null, vocab, null, p_ne, p_lt, p_ring, p_tag, depth]).unwrap();
    };
    type Out = (Vec<u32>, Vec<u32>, Vec<i32>, Vec<(u32, u32, i32, u32, Vec<i32>)>);
    let outputs = || {
        let (ne, lt) = (DeviceBuffer::<u32>::alloc(&ctx, s as usize).unwrap(), DeviceBuffer::<i32>::alloc(&ctx, s as usize).unwrap());
        (ne, lt, HostBuffer::<SampleOut>::alloc_zeroed(&ctx, s as usize).unwrap())
    };
    let read = |rows: &DeviceBuffer<u32>, o: &(DeviceBuffer<u32>, DeviceBuffer<i32>, HostBuffer<SampleOut>)| -> Out {
        let ring = o.2.as_slice().iter().map(|x| (x.tag, x.n_tokens, x.status, x.n_accepted, x.tokens[..x.n_tokens as usize].to_vec())).collect();
        (rows.to_vec().unwrap(), o.0.to_vec().unwrap(), o.1.to_vec().unwrap(), ring)
    };

    // What the kernels give when each waits for the one before it.
    for (l, w) in live.iter_mut().zip(&good) {
        l.copy_from_host(w).unwrap();
    }
    let o = outputs();
    run_prep(false);
    run_accept(false, &o.0, &o.1, &o.2);
    stream.synchronize().unwrap();
    let want = read(&live[ROWS], &o);
    assert!(want.1.iter().all(|&n| n > 0), "every sequence emits something");
    good[ROWS] = want.0.clone();
    let src: Vec<DeviceBuffer<u32>> = good.iter().map(|w| up(&ctx, w).unwrap()).collect();

    for (i, name) in INPUTS.iter().enumerate() {
        let mut control_saw_old = 0;
        let (n, from) = (good[i].len() as u32, src[i].device_ptr());
        let copy_late = || unsafe {
            stream.launch(&late, &LaunchConfig::linear(48, 256), &mut args![from, p[i], n, CYCLES]).unwrap();
        };
        for k in 0..REPEATS {
            let o = outputs();
            // Input i holds old values, the others good ones. sample_prep writes only the fields its mode uses, so its rows
            // start from zero each time.
            let reset = |live: &mut [DeviceBuffer<u32>]| {
                for (j, l) in live.iter_mut().enumerate() {
                    if j == i || j == ROWS { l.memset_u8(0).unwrap() } else { l.copy_from_host(&good[j]).unwrap() }
                }
            };
            // The kernels read the old values first.
            reset(&mut live);
            if i != ROWS {
                run_prep(false);
            }
            run_accept(false, &o.0, &o.1, &o.2);
            stream.synchronize().unwrap();
            let old = read(&live[ROWS], &o);
            assert!((&old.1, &old.2, &old.3) != (&want.1, &want.2, &want.3) || (i != ROWS && old.0 != want.0), "{name}: old values give the same results, so this input tests nothing");
            // Input i keeps its old values from that read: a rewrite here could drop them from a cache.
            if i != ROWS {
                live[ROWS].memset_u8(0).unwrap();
            }
            copy_late();
            if i != ROWS {
                run_prep(true);
            }
            run_accept(true, &o.0, &o.1, &o.2);
            stream.synchronize().unwrap();
            assert_eq!(read(&live[ROWS], &o), want, "{name} written late, repeat {k}");

            reset(&mut live);
            let seen = DeviceBuffer::<u32>::alloc(&ctx, n as usize).unwrap();
            let to = seen.device_ptr();
            copy_late();
            unsafe { stream.launch(&early, &LaunchConfig::linear(48, 256).with_pdl(true), &mut args![p[i], to, n]).unwrap() };
            stream.synchronize().unwrap();
            control_saw_old += usize::from(seen.to_vec().unwrap() != good[i]);
        }
        eprintln!("{name}: {REPEATS} repeats as without the early launch; the control read old data in {control_saw_old}");
        assert!(control_saw_old > 0, "{name}: the control always read new data, so the late write came too early to test anything");
    }
}

/// Times one round's sample_prep + sample_accept at R = 32 (8 sequences x 3
/// drafts) over the real 248,320-token vocabulary, on the candidate path and
/// on the full-logits path. Run under the GPU lock: `flock .gpu-bench.lock
/// cargo test --release -p dgx-spec --test sample_accept -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_round() {
    let g = gpu();
    let vocab = 248_320;
    let mut rng = Rng(3);
    for (label, top_k, top_p) in [("candidates (top_k 20, top_p 0.95)", 20, 0.95f32), ("full (top_p 0.95)", 0, 0.95), ("full (temperature only)", 0, 1.0), ("full (top_k 100)", 100, 1.0)] {
        let mut b = Batch { nc: 64, vocab, q_mode: 0, full: Some(Vec::new()), ..Default::default() };
        for s in 0..8u32 {
            b.seqs.push(SampleSeq {
                row_start: s * 4,
                n_draft: 3,
                pos0: 5,
                temperature: 0.7,
                top_k,
                top_p,
                min_p: 0.0,
                _pad: 0,
                seed: s as u64,
            });
            for _ in 0..4 {
                let l = peaked_logits(&mut rng, vocab as usize, 2.0);
                let (cl, ci) = top_candidates(&l, 64);
                b.row_seq.push(s);
                b.cand_logit.extend(cl);
                b.draft_tok.push(ci[63]);
                b.cand_id.extend(ci);
                b.full.as_mut().unwrap().extend(l);
            }
        }
        g.run(&b, 1);
        eprintln!("{label}:");
        timed(&g, &b);
    }
}

fn timed(g: &Gpu, b: &Batch) {
    use dgx_gpu::Event;
    let ctx = &g.ctx;
    let (r, s) = (b.row_seq.len(), b.seqs.len());
    let seqs = up(ctx, &b.seqs);
    let row_seq = up(ctx, &b.row_seq);
    let cl = up(ctx, &b.cand_logit);
    let ci = up(ctx, &b.cand_id);
    let full = up(ctx, b.full.as_deref().unwrap());
    let dt = up(ctx, &b.draft_tok);
    let rows = DeviceBuffer::<SampleRow>::alloc(ctx, r).unwrap();
    let ne = DeviceBuffer::<u32>::alloc(ctx, s).unwrap();
    let lt = DeviceBuffer::<i32>::alloc(ctx, s).unwrap();
    let ring = HostBuffer::<SampleOut>::alloc_zeroed(ctx, s).unwrap();
    let q = SampleDraft { tokens: ptr(&dt), ..Default::default() };
    let (p_seqs, p_rs, p_cl, p_ci, p_full) = (ptr(&seqs), ptr(&row_seq), ptr(&cl), ptr(&ci), ptr(&full));
    let (p_rows, p_ne, p_lt, p_ring) = (rows.device_ptr(), ne.device_ptr(), lt.device_ptr(), ring.device_ptr());
    let (nc, vocab, null) = (b.nc, b.vocab, 0u64);
    let tag_buf = up(ctx, &[1u32]).unwrap();
    let (p_tag, depth) = (tag_buf.device_ptr(), 1u32);
    let (e0, e1, e2) = (Event::new(ctx).unwrap(), Event::new(ctx).unwrap(), Event::new(ctx).unwrap());
    let iters = 50;
    let (mut prep_ms, mut acc_ms) = (0.0, 0.0);
    for _ in 0..iters {
        e0.record(&g.stream).unwrap();
        unsafe {
            g.stream
                .launch(
                    &g.prep,
                    &LaunchConfig::linear(r as u32, 512),
                    &mut args![p_seqs, p_rs, p_cl, p_ci, nc, p_full, vocab, null, p_rows],
                )
                .unwrap();
            e1.record(&g.stream).unwrap();
            g.stream
                .launch(
                    &g.accept,
                    &LaunchConfig::linear(s as u32, 512),
                    &mut args![p_seqs, p_rows, q, p_full, vocab, null, p_ne, p_lt, p_ring, p_tag, depth],
                )
                .unwrap();
        }
        e2.record(&g.stream).unwrap();
        e2.synchronize().unwrap();
        prep_ms += e1.elapsed_ms_since(&e0).unwrap();
        acc_ms += e2.elapsed_ms_since(&e1).unwrap();
    }
    eprintln!(
        "  R={r}: sample_prep {:.1} us, sample_accept {:.1} us",
        prep_ms * 1e3 / iters as f32,
        acc_ms * 1e3 / iters as f32
    );
}
