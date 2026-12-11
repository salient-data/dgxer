//! Host-side token choice for the step decoder: greedy or sampled from the
//! lm_head's top 64 (temperature, top-k, min-p, top-p), with an optional grammar
//! mask. Sampling outside the top 64 is cut off; the speculative round's
//! device sampler replaces this.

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

/// Chooses among row 0's top 64 the tokens `allowed` keeps; None if it keeps none.
pub fn choose(o: &StepOut, p: &SamplingParams, rng: &mut Rng, allowed: impl Fn(u32) -> bool) -> Option<u32> {
    let (idx, logit) = (&o.top_idx[0], &o.top_logit[0]);
    let k = if p.top_k > 0 { (p.top_k as usize).min(idx.len()) } else { idx.len() };
    let cand: Vec<usize> = (0..k).filter(|&i| allowed(idx[i])).collect();
    let first = *cand.first()?;
    if is_greedy(p) {
        return Some(idx[first]);
    }
    // Candidates are best first, so the nucleus is a prefix.
    let w: Vec<f32> = cand.iter().map(|&i| ((logit[i] - logit[first]) / p.temperature).exp()).collect();
    // min_p (as the device sampler: before top_p) keeps the prefix whose weight
    // relative to the best is at least min_p; off (0), all candidates stay.
    let mut keep = if p.min_p > 0.0 { w.iter().take_while(|&&x| x >= p.min_p).count().max(1) } else { w.len() };
    let total: f32 = w[..keep].iter().sum();
    if p.top_p < 1.0 {
        let mut acc = 0.0;
        for (j, &x) in w[..keep].iter().enumerate() {
            acc += x / total;
            if acc >= p.top_p {
                keep = j + 1;
                break;
            }
        }
    }
    let total: f32 = w[..keep].iter().sum();
    let mut u = rng.uniform() * total;
    for j in 0..keep {
        u -= w[j];
        if u < 0.0 {
            return Some(idx[cand[j]]);
        }
    }
    Some(idx[cand[keep - 1]])
}

/// The logprobs of `token` and the `n` best of row 0 (unscaled distribution);
/// a token outside the top 64 gets the 64th's logprob as an upper bound.
pub fn logprobs(o: &StepOut, token: u32, n: u32) -> TokenLogprobs {
    let (idx, logit, lse) = (&o.top_idx[0], &o.top_logit[0], o.lse[0]);
    let at = idx.iter().position(|&t| t == token).unwrap_or(idx.len() - 1);
    let top = (0..(n.max(1) as usize).min(idx.len())).map(|i| (idx[i], logit[i] - lse)).collect();
    TokenLogprobs { logprob: logit[at] - lse, top }
}
