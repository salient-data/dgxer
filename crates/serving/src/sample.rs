//! Host-side token choice for the step decoder (`--no-spec`): greedy or sampled, with an optional
//! grammar mask. The distribution is the device sampler's (kernels/sample.cu), in its order:
//!
//! 1. the mask first: a disallowed token is absent, over the whole vocabulary;
//! 2. logit / temperature;
//! 3. `top_k` over the allowed tokens (off: 0 or less);
//! 4. `min_p` against the best allowed token;
//! 5. `top_p` over the survivors, normalised over them.
//!
//! The lm_head's top 64 is a fast path only. When `top_k` is on and the pool holds at least `top_k`
//! allowed tokens, every token outside the pool is at or below the pool's 64th logit, so the pool
//! gives the same distribution and no full row is read. Otherwise (`top_k` off, fewer than `top_k`
//! allowed tokens in the pool, or none) the full logits row is read (`RowCache`, one device-to-host
//! copy of VOCAB f32 per step) and [`choose_full`] samples from all of it. A request is never turned
//! into greedy because of its mask.
//!
//! Greedy (temperature 0, or `top_k` 1) is bit-for-bit the old host rule, ties included (v1.1: greedy
//! stays identical): the first allowed token among the first `top_k` ranks of the pool (pool order:
//! logit desc, lower id first); if there is none, the full row's last maximum among the allowed tokens
//! (`max_by`: the larger id on a tie). KNOWN HOST/DEVICE DIFFERENCE: the device breaks every tie by the
//! smaller id (sample.cu:242, sample.cu:273-280, sample.cuh `better`), so the host fallback differs from
//! it on a tie between allowed tokens outside the old cut. They are to be unified later.
//!
//! The caller keeps padded ids out: the logits row is VOCAB (248,320) wide, wider than the tokenizer,
//! and `allowed` excludes every id at or above the real vocabulary (`WorkerConfig::real_vocab`).
//!
//! Other differences from the device on ties: `top_k` keeps exactly k tokens here ((logit desc, id
//! asc)); the device's full path keeps every token tied with the k-th. A logit that is NaN or
//! infinite is never sampled on the full path.

use dgx_engine::StepOut;
use dgx_server::engine::{SamplingParams, TokenLogprobs};

/// splitmix64: a request's sampling stream, from its seed.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Whether `p` picks the most likely token.
pub fn is_greedy(p: &SamplingParams) -> bool {
    p.temperature <= 1e-5 || p.top_k == 1
}

/// The step's full logits row, read from the device at most once: `choose` and `logprobs` of the same
/// step share one cache, so the row is copied once.
#[derive(Default)]
pub struct RowCache(Option<Vec<f32>>);

impl RowCache {
    /// The row; `fetch` runs only the first time.
    pub fn get(&mut self, fetch: impl FnOnce() -> anyhow::Result<Vec<f32>>) -> anyhow::Result<&[f32]> {
        if self.0.is_none() {
            self.0 = Some(fetch()?);
        }
        Ok(self.0.as_deref().unwrap())
    }

    /// Whether a row has been read.
    pub fn is_loaded(&self) -> bool {
        self.0.is_some()
    }
}

enum Pooled {
    Token(u32),
    NeedFull,
}

/// The fast path over the top-64 pool (`idx`, `logit`: best first, ties by lower id): the token, or
/// NeedFull when the pool cannot certify the answer.
fn from_pool(idx: &[u32], logit: &[f32], p: &SamplingParams, rng: &mut Rng, allowed: &impl Fn(u32) -> bool) -> Pooled {
    let ok: Vec<usize> = (0..idx.len()).filter(|&i| allowed(idx[i])).collect();
    if ok.is_empty() {
        return Pooled::NeedFull;
    }
    if is_greedy(p) {
        // Exactly the old host rule: the first allowed token among the first `top_k` ranks of the pool
        // (pool order: logit desc, ties by lower id). A first allowed token beyond rank top_k was a
        // miss for the old code, which then took the full row's last maximum (see `choose_full`).
        let k_old = if p.top_k > 0 { (p.top_k as usize).min(idx.len()) } else { idx.len() };
        return if ok[0] < k_old { Pooled::Token(idx[ok[0]]) } else { Pooled::NeedFull };
    }
    // top_k allowed tokens are all in the pool only when the pool holds at least that many.
    if p.top_k < 1 || p.top_k as usize > ok.len() {
        return Pooled::NeedFull;
    }
    let t = p.temperature as f64;
    let surv: Vec<(f64, u32)> = ok[..p.top_k as usize].iter().map(|&i| (logit[i] as f64 / t, idx[i])).collect();
    Pooled::Token(finish(surv, true, p, rng))
}

/// min_p, top_k, top_p and the draw over `s` ((logit / T, id), not empty). `sorted`: `s` is in
/// (logit desc, id asc) order already. The result is the survivors' proportional draw.
fn finish(mut s: Vec<(f64, u32)>, sorted: bool, p: &SamplingParams, rng: &mut Rng) -> u32 {
    let cmp = |a: &(f64, u32), b: &(f64, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    let w = |x: &(f64, u32), m: f64| (x.0 - m).exp();
    let m = if sorted { s[0].0 } else { s.iter().map(|x| x.0).fold(f64::NEG_INFINITY, f64::max) };
    // min_p: keeps the tokens whose weight relative to the best is at least min_p (off: 0). The best stays.
    if p.min_p > 0.0 {
        let floor = m + (p.min_p as f64).ln();
        s.retain(|x| x.0 >= floor);
    }
    let k = p.top_k;
    if k >= 1 && (k as usize) < s.len() {
        if !sorted {
            s.select_nth_unstable_by(k as usize - 1, cmp);
        }
        s.truncate(k as usize);
    }
    if p.top_p < 1.0 {
        let z: f64 = s.iter().map(|x| w(x, m)).sum();
        let limit = p.top_p as f64 * z;
        if !sorted {
            // The nucleus is a prefix of the sorted survivors. Sort only a head first: it holds the
            // nucleus unless the mass is spread thin.
            const HEAD: usize = 4096;
            if s.len() > HEAD {
                s.select_nth_unstable_by(HEAD - 1, cmp);
                s[..HEAD].sort_by(cmp);
                let head: f64 = s[..HEAD].iter().map(|x| w(x, m)).sum();
                if head < limit {
                    s.sort_by(cmp);
                }
            } else {
                s.sort_by(cmp);
            }
        }
        let mut cum = 0.0;
        let mut keep = s.len();
        for (i, x) in s.iter().enumerate() {
            cum += w(x, m);
            if cum >= limit {
                keep = i + 1;
                break;
            }
        }
        s.truncate(keep);
    }
    let total: f64 = s.iter().map(|x| w(x, m)).sum();
    let mut u = rng.uniform() as f64 * total;
    for x in &s {
        u -= w(x, m);
        if u < 0.0 {
            return x.1;
        }
    }
    s[s.len() - 1].1
}

/// The token of a full logits row `logits` (indexed by token id) under `allowed`, with the device
/// sampler's distribution: None when no allowed token has a finite logit. Pure: no device, no pool.
pub fn choose_full(logits: &[f32], p: &SamplingParams, rng: &mut Rng, allowed: impl Fn(u32) -> bool) -> Option<u32> {
    if is_greedy(p) {
        // The old worker fallback, unchanged: the allowed token with the largest logit (`total_cmp`),
        // and on a tie the LAST one, the larger id (`max_by`). The device takes the smaller id
        // (known difference, to be unified).
        return (0..logits.len() as u32).filter(|&t| allowed(t)).max_by(|&a, &b| logits[a as usize].total_cmp(&logits[b as usize]));
    }
    let s: Vec<(f32, u32)> = logits.iter().enumerate().filter(|&(i, &x)| x.is_finite() && allowed(i as u32)).map(|(i, &x)| (x, i as u32)).collect();
    if s.is_empty() {
        return None;
    }
    let t = p.temperature as f64;
    let s: Vec<(f64, u32)> = s.into_iter().map(|(x, id)| (x as f64 / t, id)).collect();
    Some(finish(s, false, p, rng))
}

/// The next token of row 0 under `allowed`; None if the mask allows nothing. The top-64 pool answers
/// when it provably gives the distribution; otherwise `fetch` reads the full row (once per `cache`).
pub fn choose(
    o: &StepOut,
    p: &SamplingParams,
    rng: &mut Rng,
    allowed: impl Fn(u32) -> bool,
    cache: &mut RowCache,
    fetch: impl FnOnce() -> anyhow::Result<Vec<f32>>,
) -> anyhow::Result<Option<u32>> {
    match from_pool(&o.top_idx[0], &o.top_logit[0], p, rng, &allowed) {
        Pooled::Token(t) => Ok(Some(t)),
        Pooled::NeedFull => Ok(choose_full(cache.get(fetch)?, p, rng, allowed)),
    }
}

/// The logprobs of `token` and the `n` best real tokens (ids below `vocab`) of row 0 (unscaled
/// distribution; `lse` is the device's, over the whole row). A token outside the top
/// 64 (a mask or a sample forced it there) gets its own logprob, its full-row logit minus the row's
/// log-sum-exp, from the full row (`fetch`, once per `cache`).
pub fn logprobs(o: &StepOut, token: u32, n: u32, vocab: usize, cache: &mut RowCache, fetch: impl FnOnce() -> anyhow::Result<Vec<f32>>) -> anyhow::Result<TokenLogprobs> {
    let (idx, logit, lse) = (&o.top_idx[0], &o.top_logit[0], o.lse[0]);
    // The n best real tokens: a padded id (at or above `vocab`) is never reported.
    let top = (0..idx.len()).filter(|&i| (idx[i] as usize) < vocab).take(n.max(1) as usize).map(|i| (idx[i], logit[i] - lse)).collect();
    let logprob = match idx.iter().position(|&t| t == token) {
        Some(at) => logit[at] - lse,
        None => {
            let row = cache.get(fetch)?;
            let x = row.get(token as usize).ok_or_else(|| anyhow::anyhow!("token {token} is outside the logits row ({} entries)", row.len()))?;
            *x - lse
        }
    };
    Ok(TokenLogprobs { logprob, top })
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use dgx_engine::LM_TOPK;

    use super::*;

    fn params(temperature: f32, top_k: i32, top_p: f32, min_p: f32) -> SamplingParams {
        SamplingParams { temperature, top_k, top_p, min_p, ..Default::default() }
    }

    /// The step output of a full row: its top 64 (logit desc, id asc) and its log-sum-exp.
    fn step_out(row: &[f32]) -> StepOut {
        let mut order: Vec<u32> = (0..row.len() as u32).collect();
        order.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
        let mut idx = [0u32; LM_TOPK];
        let mut logit = [0f32; LM_TOPK];
        for i in 0..LM_TOPK {
            idx[i] = order[i];
            logit[i] = row[order[i] as usize];
        }
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = (m + row.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()) as f32;
        StepOut { top_idx: vec![idx], top_logit: vec![logit], lse: vec![lse] }
    }

    fn never() -> anyhow::Result<Vec<f32>> {
        panic!("the full row was read, but the pool should have answered")
    }

    /// A row of `n` distinct logits in [-3, 3), reproducible from `seed`.
    fn random_row(n: usize, seed: u64) -> Vec<f32> {
        let mut r = Rng::new(seed);
        (0..n).map(|i| r.uniform() * 6.0 - 3.0 + i as f32 * 1e-6).collect()
    }

    /// The reference distribution, in f64 from the full row, with plain sorts: mask, temperature,
    /// top_k, min_p, top_p (kernels/sample.cu order). (token, probability), best first.
    fn oracle(row: &[f32], allowed: &dyn Fn(u32) -> bool, p: &SamplingParams) -> Vec<(u32, f64)> {
        let mut s: Vec<(f64, u32)> = (0..row.len() as u32).filter(|&t| allowed(t)).map(|t| (row[t as usize] as f64 / p.temperature as f64, t)).collect();
        s.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        if p.top_k >= 1 {
            s.truncate(p.top_k as usize);
        }
        let m = s[0].0;
        if p.min_p > 0.0 {
            let floor = m + (p.min_p as f64).ln();
            s.retain(|x| x.0 >= floor);
        }
        if p.top_p < 1.0 {
            let z: f64 = s.iter().map(|x| (x.0 - m).exp()).sum();
            let (mut cum, mut keep) = (0.0, s.len());
            for (i, x) in s.iter().enumerate() {
                cum += (x.0 - m).exp();
                if cum >= p.top_p as f64 * z {
                    keep = i + 1;
                    break;
                }
            }
            s.truncate(keep);
        }
        let z: f64 = s.iter().map(|x| (x.0 - m).exp()).sum();
        s.iter().map(|x| (x.1, (x.0 - m).exp() / z)).collect()
    }

    /// Draws `n` tokens with seeds 0..n through `choose` and returns the counts and the number of
    /// full-row reads.
    fn draw(row: &[f32], allowed: &dyn Fn(u32) -> bool, p: &SamplingParams, n: u64) -> (std::collections::HashMap<u32, u64>, u64) {
        let o = step_out(row);
        let reads = Cell::new(0u64);
        let mut counts = std::collections::HashMap::new();
        for seed in 0..n {
            let mut cache = RowCache::default();
            let t = choose(&o, p, &mut Rng::new(seed), allowed, &mut cache, || {
                reads.set(reads.get() + 1);
                Ok(row.to_vec())
            })
            .unwrap()
            .expect("a token");
            *counts.entry(t).or_insert(0) += 1;
        }
        (counts, reads.get())
    }

    /// Frequencies within 5.5 sigma of the oracle's, every sampled token in its support. Seeds are fixed,
    /// so the outcome is the same on every run.
    fn assert_matches_oracle(row: &[f32], allowed: &dyn Fn(u32) -> bool, p: &SamplingParams, n: u64, label: &str) -> u64 {
        let want = oracle(row, allowed, p);
        let (counts, reads) = draw(row, allowed, p, n);
        for t in counts.keys() {
            assert!(want.iter().any(|(w, pr)| w == t && *pr > 0.0), "{label}: token {t} is outside the oracle's support");
        }
        for &(t, pr) in &want {
            if pr < 0.005 {
                continue;
            }
            let f = counts.get(&t).copied().unwrap_or(0) as f64 / n as f64;
            let tol = 5.5 * (pr * (1.0 - pr) / n as f64).sqrt() + 1.0 / n as f64;
            assert!((f - pr).abs() <= tol, "{label}: token {t}: frequency {f:.4}, oracle {pr:.4}, tolerance {tol:.4}");
        }
        reads
    }

    /// A row where ids 10, 20, 30 hold logits 5, 4, 3 (ranks 1, 2, 3) and the rest are far below.
    fn three_peaks(n: usize) -> Vec<f32> {
        let mut row: Vec<f32> = (0..n).map(|i| -10.0 - i as f32 * 1e-3).collect();
        row[10] = 5.0;
        row[20] = 4.0;
        row[30] = 3.0;
        row
    }

    /// Mask after k: top_k 2 with only ranks 2 and 3 allowed. The old code cut to ranks 1 and 2 first,
    /// so it only ever returned rank 2; the device (and now the host) keeps both, at e^-1 : 1.
    #[test]
    fn the_mask_applies_before_top_k() {
        let row = three_peaks(1000);
        let allowed = |t: u32| t == 20 || t == 30;
        let p = params(1.0, 2, 1.0, 0.0);
        let n = 20_000;
        let (counts, reads) = draw(&row, &allowed, &p, n);
        assert_eq!(reads, 0, "both allowed tokens are in the pool: no full row needed");
        let c30 = counts.get(&30).copied().unwrap_or(0) as f64 / n as f64;
        let want = 1.0 / (1.0 + std::f64::consts::E); // 0.2689
        assert!((c30 - want).abs() < 0.0125, "rank 3 frequency {c30}, want {want}");
        assert_eq!(counts.len(), 2, "{counts:?}");
        assert_matches_oracle(&row, &allowed, &p, 20_000, "mask after k");
    }

    /// A mask that allows only tokens beyond the top 64, top_k off, temperature 1: the old pool had no
    /// allowed token, so the worker took the best one (greedy). Now the request samples the allowed set.
    #[test]
    fn a_mask_beyond_rank_64_still_samples() {
        let row = random_row(2000, 7);
        let o = step_out(&row);
        let pool: std::collections::HashSet<u32> = o.top_idx[0].iter().copied().collect();
        // Three allowed tokens outside the pool, with logits that differ, so greedy would be visible.
        let mut ids: Vec<u32> = (0..row.len() as u32).filter(|t| !pool.contains(t)).collect();
        ids.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]));
        let allowed_ids = [ids[0], ids[5], ids[40]];
        let allowed = move |t: u32| allowed_ids.contains(&t);
        let p = params(1.0, 0, 1.0, 0.0);
        let reads = assert_matches_oracle(&row, &allowed, &p, 20_000, "beyond rank 64");
        assert_eq!(reads, 20_000, "one full-row read per request");
        let (counts, _) = draw(&row, &allowed, &p, 2_000);
        assert!(counts.len() > 1, "temperature 1 must not collapse to the best allowed token: {counts:?}");
    }

    /// The device order and distribution over a grid of settings, rows and masks, against the f64 oracle.
    #[test]
    fn matches_the_full_logit_oracle() {
        let row = random_row(1000, 11);
        let all: &dyn Fn(u32) -> bool = &|_| true;
        let half: &dyn Fn(u32) -> bool = &|t| t % 2 == 0;
        let third: &dyn Fn(u32) -> bool = &|t| t % 3 == 0;
        let few: &dyn Fn(u32) -> bool = &|t| matches!(t, 3 | 77 | 400 | 801);
        let sparse: &dyn Fn(u32) -> bool = &|t| t % 97 == 5;
        #[rustfmt::skip]
        let grid: Vec<(&str, f32, i32, f32, f32, &dyn Fn(u32) -> bool)> = vec![
            ("T1, no cuts",         1.0, 0,   1.0,  0.0,  all),
            ("T0.8 top_p",         0.8, 0,   0.9,  0.0,  all),
            ("min_p, half",        1.0, 0,   1.0,  0.05, half),
            ("k50, T1.3",          1.3, 50,  1.0,  0.0,  all),
            ("k20 min_p top_p",    0.7, 20,  0.95, 0.02, third),
            ("k100 top_p, half",   1.0, 100, 0.8,  0.0,  half),
            ("k3, sparse",         0.9, 3,   1.0,  0.0,  sparse),
            ("k10 over 4 allowed", 1.0, 10,  1.0,  0.0,  few),
            ("top_p only, few",    1.0, 0,   0.7,  0.0,  few),
        ];
        for (label, t, k, tp, mp, mask) in grid {
            assert_matches_oracle(&row, mask, &params(t, k, tp, mp), 5_000, label);
        }
    }

    /// The fast path and the full path agree: same oracle, and the fast path reads no row.
    #[test]
    fn the_pool_path_reads_no_row_and_the_full_path_one() {
        let row = random_row(1000, 3);
        let all = |_: u32| true;
        let reads = assert_matches_oracle(&row, &all, &params(1.0, 20, 0.95, 0.0), 3_000, "k20 all allowed");
        assert_eq!(reads, 0);
        let reads = assert_matches_oracle(&row, &all, &params(1.0, 0, 0.95, 0.0), 3_000, "k off");
        assert_eq!(reads, 3_000);
    }

    /// A nucleus wider than the sorted head of the full path (4096) is still exact.
    #[test]
    fn a_wide_nucleus_is_exact() {
        let row: Vec<f32> = (0..9000).map(|i| (i % 97) as f32 * 0.001 + i as f32 * 1e-7).collect();
        assert_matches_oracle(&row, &|_| true, &params(1.0, 0, 0.95, 0.0), 1_500, "flat row, top_p 0.95");
    }

    /// The OLD host choice for a greedy request, written out as the old code did it: the first allowed
    /// token among the first `top_k` pool ranks, else (the old worker's fallback) the last maximum of
    /// the full row among the allowed tokens. Also says whether the fallback ran.
    fn old_greedy(row: &[f32], o: &StepOut, p: &SamplingParams, allowed: &dyn Fn(u32) -> bool) -> (Option<u32>, bool) {
        let idx = &o.top_idx[0];
        let k = if p.top_k > 0 { (p.top_k as usize).min(idx.len()) } else { idx.len() };
        match (0..k).find(|&i| allowed(idx[i])) {
            Some(i) => (Some(idx[i]), false),
            None => ((0..row.len() as u32).filter(|&t| allowed(t)).max_by(|&a, &b| row[a as usize].total_cmp(&row[b as usize])), true),
        }
    }

    /// The device's greedy rule, as a reference only: the best allowed token, equal logits ranked by the
    /// smaller id (sample.cu:242, sample.cuh `better`).
    fn device_greedy(row: &[f32], allowed: &dyn Fn(u32) -> bool) -> Option<u32> {
        (0..row.len() as u32).filter(|&t| allowed(t)).max_by(|&a, &b| row[a as usize].total_cmp(&row[b as usize]).then(b.cmp(&a)))
    }

    /// Greedy (temperature 0, or top_k 1) is bit-for-bit the old host choice on every path and mask,
    /// and reads the full row exactly when the old code did.
    #[test]
    fn greedy_is_the_old_host_choice() {
        let mut row = random_row(1000, 5);
        // A tie among non-pool tokens (-2.0 is far below the top 64 of a row in [-3, 3)): the old
        // fallback took the larger id.
        row[600] = -2.0;
        row[601] = -2.0;
        let o = step_out(&row);
        let best = |allowed: &dyn Fn(u32) -> bool| old_greedy(&row, &o, &params(0.0, 0, 1.0, 0.0), allowed).0.unwrap();
        let masks: Vec<(&str, Box<dyn Fn(u32) -> bool>, bool)> = vec![
            ("none", Box::new(|_| true), false),
            ("odd ids", Box::new(|t| t % 2 == 1), false),
            ("one pool token", Box::new({
                let id = o.top_idx[0][9];
                move |t| t == id
            }), false),
            ("beyond the pool", Box::new({
                let pool = o.top_idx[0];
                move |t| !pool.contains(&t) && t % 5 == 0
            }), true),
            ("the tie", Box::new(|t| t == 600 || t == 601), true),
        ];
        let _ = best;
        for (label, mask, _) in &masks {
            for p in [params(0.0, 0, 1.0, 0.0), params(1.0, 1, 1.0, 0.0), params(0.0, 5, 0.5, 0.1), params(0.0, 2, 1.0, 0.0)] {
                let reads = Cell::new(0);
                let t = choose(&o, &p, &mut Rng::new(1), mask, &mut RowCache::default(), || {
                    reads.set(reads.get() + 1);
                    Ok(row.clone())
                })
                .unwrap();
                let (want, fallback) = old_greedy(&row, &o, &p, mask);
                assert_eq!(t, want, "{label} {p:?}");
                assert_eq!(reads.get() == 1, fallback, "{label}: full-row reads {}", reads.get());
            }
        }
        // A mask that allows nothing.
        let t = choose(&o, &params(0.0, 0, 1.0, 0.0), &mut Rng::new(1), |_| false, &mut RowCache::default(), || Ok(row.clone())).unwrap();
        assert_eq!(t, None);
        let t = choose(&o, &params(1.0, 0, 1.0, 0.0), &mut Rng::new(1), |_| false, &mut RowCache::default(), || Ok(row.clone())).unwrap();
        assert_eq!(t, None);
    }

    /// Tied logits keep the old host's order, on each path the old code took. Ranks 5 and 6 are ids 100
    /// and 101 at the same logit:
    /// - the pool path takes the first allowed in pool order (the lower id, 100);
    /// - when top_k cuts the old pool before them (top_k 2 or 1), the old fallback took the full row's
    ///   LAST maximum, the larger id (101);
    /// - a tie between allowed tokens outside the pool (full-row path): the larger id, 601;
    /// - tied maxima among all tokens: the unmasked pick is pool rank 1, the lower id.
    #[test]
    fn tied_logits_keep_the_old_greedy_order() {
        let mut row: Vec<f32> = (0..1000).map(|i| -10.0 - i as f32 * 1e-3).collect();
        for (id, v) in [(1, 9.0), (2, 8.0), (3, 7.0), (4, 6.0)] {
            row[id] = v;
        }
        row[100] = 5.0;
        row[101] = 5.0;
        let o = step_out(&row);
        assert_eq!(&o.top_idx[0][..6], &[1, 2, 3, 4, 100, 101], "the pool lists the tie lower id first");
        let both = |t: u32| t == 100 || t == 101;
        let run = |p: SamplingParams, allowed: &dyn Fn(u32) -> bool| {
            let reads = Cell::new(0);
            let t = choose(&o, &p, &mut Rng::new(1), allowed, &mut RowCache::default(), || {
                reads.set(reads.get() + 1);
                Ok(row.clone())
            })
            .unwrap();
            (t, reads.get())
        };
        assert_eq!(run(params(0.0, 0, 1.0, 0.0), &both), (Some(100), 0), "pool path: lower id");
        assert_eq!(run(params(0.0, 5, 1.0, 0.0), &both), (Some(100), 0), "pool path, rank 5 is within top_k 5");
        assert_eq!(run(params(0.0, 2, 1.0, 0.0), &both), (Some(101), 1), "old fallback: last maximum, larger id");
        assert_eq!(run(params(1.0, 1, 1.0, 0.0), &both), (Some(101), 1), "top_k 1 is greedy: same fallback");
        assert_eq!(old_greedy(&row, &o, &params(0.0, 2, 1.0, 0.0), &both), (Some(101), true), "the reference agrees");
        // A tie outside the pool: needs the full row, and the larger id wins (the old fallback).
        // -10.9 is below every pool entry (the background row runs -10.000 to -10.999 and the pool's 64th
        // entry is about -10.06), so neither id is in the pool.
        let mut far = row.clone();
        far[600] = -10.9;
        far[601] = -10.9;
        let o3 = step_out(&far);
        let outside = |t: u32| t == 600 || t == 601;
        assert!(!o3.top_idx[0].contains(&600) && !o3.top_idx[0].contains(&601), "the tie is outside the pool");
        assert_eq!(old_greedy(&far, &o3, &params(0.0, 0, 1.0, 0.0), &outside), (Some(601), true), "the old rule: fallback, larger id");
        let reads = Cell::new(0);
        let t = choose(&o3, &params(0.0, 0, 1.0, 0.0), &mut Rng::new(1), outside, &mut RowCache::default(), || {
            reads.set(reads.get() + 1);
            Ok(far.clone())
        })
        .unwrap();
        assert_eq!((t, reads.get()), (Some(601), 1));
        // KNOWN HOST/DEVICE DIFFERENCE (to be unified later): the device breaks the same tie by the
        // smaller id (sample.cu:242, sample.cuh `better`). This documents it; it does not require the
        // host to follow.
        assert_eq!(device_greedy(&far, &outside), Some(600), "the device's rule on the same row");
        assert_ne!(t, device_greedy(&far, &outside), "known difference: host 601, device 600");
        // The same tie at the very top of the row, unmasked and masked.
        let mut top = row.clone();
        top[7] = 9.0;
        top[1] = 9.0;
        let o2 = step_out(&top);
        assert_eq!(o2.top_idx[0][..2], [1, 7]);
        let t = choose(&o2, &params(0.0, 0, 1.0, 0.0), &mut Rng::new(1), |_| true, &mut RowCache::default(), never).unwrap();
        assert_eq!(t, Some(1), "unmasked: pool rank 1");
        let t = choose(&o2, &params(0.0, 0, 1.0, 0.0), &mut Rng::new(1), |t| t == 1 || t == 7, &mut RowCache::default(), never).unwrap();
        assert_eq!(t, Some(1));
    }

    /// A token outside the pool gets its own logprob (full-row logit minus lse), not the 64th's; a
    /// pool token reads no row; one row read serves `choose` and `logprobs` of a step.
    #[test]
    fn the_logprob_of_a_token_outside_the_pool_is_its_own() {
        let row = random_row(1000, 9);
        let o = step_out(&row);
        let lse = o.lse[0];
        let outside = (0..row.len() as u32).find(|t| !o.top_idx[0].contains(t)).unwrap();
        let reads = Cell::new(0);
        let fetch = || {
            reads.set(reads.get() + 1);
            Ok(row.clone())
        };
        let mut cache = RowCache::default();
        let lp = logprobs(&o, outside, 5, row.len(), &mut cache, fetch).unwrap();
        assert_eq!(lp.logprob, row[outside as usize] - lse);
        let sixty_fourth = o.top_logit[0][LM_TOPK - 1] - lse;
        assert!(lp.logprob <= sixty_fourth, "an outside token is no likelier than the 64th");
        assert_ne!(lp.logprob, sixty_fourth);
        assert_eq!(lp.top.len(), 5);
        assert_eq!(lp.top[0], (o.top_idx[0][0], o.top_logit[0][0] - lse));
        // The cache serves a second call, even through `choose`.
        logprobs(&o, outside, 1, row.len(), &mut cache, never).unwrap();
        let t = choose(&o, &params(1.0, 0, 1.0, 0.0), &mut Rng::new(4), |_| true, &mut cache, never).unwrap();
        assert!(t.is_some());
        assert_eq!(reads.get(), 1);
        assert!(cache.is_loaded());
        // A pool token needs no row.
        let inside = o.top_idx[0][7];
        let lp = logprobs(&o, inside, 3, row.len(), &mut RowCache::default(), never).unwrap();
        assert_eq!(lp.logprob, o.top_logit[0][7] - lse);
        // A token id beyond the row is an error, not a panic.
        assert!(logprobs(&o, 5000, 1, row.len(), &mut RowCache::default(), || Ok(row.clone())).is_err());
    }

    /// The default `real_vocab` is the engine's full logits width, which excludes nothing. That is explicit and
    /// pinned here: only `dgx-serve-cuda` narrows it (from the tokenizer, failing startup if it cannot).
    #[test]
    fn the_default_real_vocab_is_the_full_logits_width() {
        assert_eq!(crate::WorkerConfig::default().real_vocab, dgx_engine::VOCAB);
    }

    /// Padded ids (at or above the real vocabulary, here 900 of a 1000-wide row) are never chosen or
    /// reported, though their logits are the highest in the row: `allowed` (as the worker builds it)
    /// excludes them, on the pool path, the full path, greedy and sampled; `logprobs` skips them in `top`.
    #[test]
    fn padded_ids_are_never_chosen_or_reported() {
        const REAL: usize = 900;
        let mut row = random_row(1000, 21);
        for id in [950, 951, 999] {
            row[id] = 20.0 + id as f32 * 1e-3; // above every real logit
        }
        let o = step_out(&row);
        assert!(o.top_idx[0][..3].iter().all(|&t| t as usize >= REAL), "the padded ids head the pool");
        let real = |t: u32| (t as usize) < REAL;
        let best_real = (0..REAL as u32).max_by(|&a, &b| row[a as usize].total_cmp(&row[b as usize])).unwrap();
        // Greedy: the best real token (top_k 1 cuts the pool before the first real id, so it reads the row).
        for p in [params(0.0, 0, 1.0, 0.0), params(1.0, 1, 1.0, 0.0)] {
            let t = choose(&o, &p, &mut Rng::new(1), real, &mut RowCache::default(), || Ok(row.clone())).unwrap();
            assert_eq!(t, Some(best_real), "{p:?}");
        }
        // Sampled, pool path (top_k 20) and full path (top_k off): never a padded id, over many seeds.
        for p in [params(1.5, 20, 1.0, 0.0), params(1.5, 0, 1.0, 0.0), params(1.5, 0, 0.9, 0.0)] {
            for seed in 0..3000 {
                let t = choose(&o, &p, &mut Rng::new(seed), real, &mut RowCache::default(), || Ok(row.clone())).unwrap().unwrap();
                assert!((t as usize) < REAL, "{p:?} seed {seed}: padded id {t}");
            }
        }
        // The same sampled draw WITHOUT the exclusion does reach them: the guard is what keeps them out.
        let hit = (0..200).any(|s| choose(&o, &params(1.5, 0, 1.0, 0.0), &mut Rng::new(s), |_| true, &mut RowCache::default(), || Ok(row.clone())).unwrap().is_some_and(|t| t as usize >= REAL));
        assert!(hit, "the test row must make padded ids likely, or the check above proves nothing");
        // A mask that allows only padded ids allows nothing.
        let t = choose(&o, &params(1.0, 0, 1.0, 0.0), &mut Rng::new(1), |t| real(t) && t >= 950, &mut RowCache::default(), || Ok(row.clone())).unwrap();
        assert_eq!(t, None);
        // Reported alternatives skip padded ids; a requested token below REAL keeps its own logprob.
        let lp = logprobs(&o, best_real, 5, REAL, &mut RowCache::default(), never).unwrap();
        assert_eq!(lp.top.len(), 5);
        assert!(lp.top.iter().all(|&(id, _)| (id as usize) < REAL), "{:?}", lp.top);
        assert_eq!(lp.top[0].0, best_real);
    }
}
