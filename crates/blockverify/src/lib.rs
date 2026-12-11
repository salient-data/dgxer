//! CPU reference for speculative verification over small explicit
//! distributions. No GPU, no dependencies.
//!
//! Two verifiers of one drafted block:
//! - token-wise: what kernels/sample.cu does today. Accept draft i with
//!   probability min(1, p/q); at the first rejection draw from
//!   norm(max(0, p - q)); if every draft is accepted draw a bonus token from p.
//! - block: Sun et al., "Block Verification Accelerates Speculative Decoding"
//!   (arXiv 2403.10444). The proof and notation follow that
//!   paper.
//!
//! Next to the samplers are exact enumerations of one round's output
//! distribution, computed from the algorithms' own rules, and the closed
//! forms the proof derives for the acceptance tail P(tau >= i). The tests
//! check the enumerations against the target distribution and the closed
//! forms, and check the samplers against both.

use std::collections::HashMap;

pub type Token = usize;

/// A next-token model over a vocabulary of `vocab` tokens: `dist(seq)` is the
/// distribution of the token after `seq`. It must return `vocab`
/// non-negative entries that sum to 1.
pub struct Model {
    pub vocab: usize,
    f: Box<dyn Fn(&[Token]) -> Vec<f64>>,
}

impl Model {
    pub fn new(vocab: usize, f: impl Fn(&[Token]) -> Vec<f64> + 'static) -> Self {
        Self { vocab, f: Box::new(f) }
    }

    pub fn dist(&self, seq: &[Token]) -> Vec<f64> {
        let d = (self.f)(seq);
        assert_eq!(d.len(), self.vocab, "distribution has the wrong length");
        debug_assert!(d.iter().all(|&x| x >= 0.0));
        debug_assert!((d.iter().sum::<f64>() - 1.0).abs() < 1e-12, "distribution does not sum to 1");
        d
    }
}

/// SplitMix64. Deterministic and good enough for these tests.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform on [0, 1), 53 bits.
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Draws index x with probability w[x] / sum(w). The weights need not be normalized.
    pub fn categorical(&mut self, w: &[f64]) -> Token {
        let total: f64 = w.iter().sum();
        assert!(total > 0.0, "categorical draw from zero mass");
        let mut u = self.uniform() * total;
        for (x, &wx) in w.iter().enumerate() {
            if u < wx {
                return x;
            }
            u -= wx;
        }
        // Rounding left u just above the last bucket: return the last token with mass.
        w.iter().rposition(|&wx| wx > 0.0).unwrap()
    }
}

/// One round's result: the first `accepted` drafts, then one token drawn by
/// the verifier. `tokens.len() == accepted + 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct Round {
    pub accepted: usize,
    pub tokens: Vec<Token>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Verifier {
    Token,
    Block,
}

/// `seq` followed by `x`.
fn cat(seq: &[Token], x: &[Token]) -> Vec<Token> {
    let mut v = seq.to_vec();
    v.extend_from_slice(x);
    v
}

/// The unnormalized residual max(0, w p - q).
pub fn residual(p: &[f64], q: &[f64], w: f64) -> Vec<f64> {
    p.iter().zip(q).map(|(&p, &q)| (w * p - q).max(0.0)).collect()
}

/// Draws a block of `gamma` drafts from `q` after `ctx`.
pub fn draft(q: &Model, ctx: &[Token], gamma: usize, rng: &mut Rng) -> Vec<Token> {
    let mut seq = ctx.to_vec();
    for _ in 0..gamma {
        let x = rng.categorical(&q.dist(&seq));
        seq.push(x);
    }
    seq.split_off(ctx.len())
}

/// The per-position target and draft distributions along a draft block:
/// `(ps[i], qs[i])` are p and q after `ctx ++ draft[..i]`, for i in 0..=gamma
/// (`qs[gamma]` is never used by the verifiers).
fn along(p: &Model, q: &Model, ctx: &[Token], draft: &[Token]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    (0..=draft.len()).map(|i| {
        let seq = cat(ctx, &draft[..i]);
        (p.dist(&seq), q.dist(&seq))
    }).unzip()
}

/// min(1, ratio) of draft i: min(1, p(x_i) / q(x_i)). A draft has q(x_i) > 0
/// because it was drawn from q.
fn clip_ratio(p: f64, q: f64) -> f64 {
    assert!(q > 0.0, "draft token has zero draft probability");
    (p / q).min(1.0)
}

/// The block weights w_0..w_gamma: w_0 = 1, w_i = min(1, w_{i-1} p(x_i) / q(x_i)).
pub fn block_weights(ps: &[Vec<f64>], qs: &[Vec<f64>], draft: &[Token]) -> Vec<f64> {
    let mut w = vec![1.0];
    for (i, &x) in draft.iter().enumerate() {
        let prev = w[i];
        assert!(qs[i][x] > 0.0, "draft token has zero draft probability");
        w.push((prev * ps[i][x] / qs[i][x]).min(1.0));
    }
    w
}

/// The block stopping probabilities h_0..h_gamma along a draft block:
/// h_0 = 1, h_gamma = w_gamma, and for 0 < i < gamma
/// h_i = D_i / (D_i + 1 - w_i) with D_i = sum_x max(0, w_i p_i(x) - q_i(x)).
/// When the denominator is 0 (w_i = 1 and D_i = 0) no mass reaches the
/// test and h_i = 0 is returned.
pub fn block_stops(ps: &[Vec<f64>], qs: &[Vec<f64>], w: &[f64]) -> Vec<f64> {
    let gamma = w.len() - 1;
    (0..=gamma).map(|i| {
        if i == 0 {
            1.0
        } else if i == gamma {
            w[i]
        } else {
            let d: f64 = residual(&ps[i], &qs[i], w[i]).iter().sum();
            let den = d + 1.0 - w[i];
            if den > 0.0 { d / den } else { 0.0 }
        }
    }).collect()
}

/// Token-wise verification of `draft` after `ctx`.
pub fn verify_token(p: &Model, q: &Model, ctx: &[Token], draft: &[Token], rng: &mut Rng) -> Round {
    let (ps, qs) = along(p, q, ctx, draft);
    for (i, &x) in draft.iter().enumerate() {
        if rng.uniform() >= clip_ratio(ps[i][x], qs[i][x]) {
            let y = rng.categorical(&residual(&ps[i], &qs[i], 1.0));
            return Round { accepted: i, tokens: cat(&draft[..i], &[y]) };
        }
    }
    let gamma = draft.len();
    let y = rng.categorical(&ps[gamma]);
    Round { accepted: gamma, tokens: cat(draft, &[y]) }
}

/// Block verification of `draft` after `ctx`: draw eta_i ~ U[0, 1) for
/// i = 1..gamma, accept tau = the largest i with eta_i < h_i (0 if none), then
/// draw the last token from p if tau = gamma, else from
/// norm(max(0, w_tau p - q)) at position tau.
pub fn verify_block(p: &Model, q: &Model, ctx: &[Token], draft: &[Token], rng: &mut Rng) -> Round {
    let (ps, qs) = along(p, q, ctx, draft);
    let w = block_weights(&ps, &qs, draft);
    let h = block_stops(&ps, &qs, &w);
    let gamma = draft.len();
    let mut tau = 0;
    for i in 1..=gamma {
        if rng.uniform() < h[i] {
            tau = i;
        }
    }
    let y = if tau == gamma {
        rng.categorical(&ps[gamma])
    } else {
        rng.categorical(&residual(&ps[tau], &qs[tau], w[tau]))
    };
    Round { accepted: tau, tokens: cat(&draft[..tau], &[y]) }
}

/// Drafts `gamma` tokens and verifies them.
pub fn round(v: Verifier, p: &Model, q: &Model, ctx: &[Token], gamma: usize, rng: &mut Rng) -> Round {
    let d = draft(q, ctx, gamma, rng);
    match v {
        Verifier::Token => verify_token(p, q, ctx, &d, rng),
        Verifier::Block => verify_block(p, q, ctx, &d, rng),
    }
}

/// Every sequence of length `len` over `vocab` tokens, in lexicographic order.
pub fn all_seqs(vocab: usize, len: usize) -> Vec<Vec<Token>> {
    let mut out = vec![vec![]];
    for _ in 0..len {
        out = out.into_iter().flat_map(|s| (0..vocab).map(move |x| cat(&s, &[x]))).collect();
    }
    out
}

/// The exact distribution of one round, from the verifier's own rules.
pub struct ExactRound {
    /// P(tau = i) for i in 0..=gamma.
    pub accepted: Vec<f64>,
    /// P(round output = o) over the round's variable-length outputs.
    pub output: HashMap<Vec<Token>, f64>,
}

/// Enumerates every draft block with q-probability > 0 and every value of
/// the accepted length, weighting each by the probability the verifier's
/// rules give it. It does not use the proof's closed forms.
pub fn exact_round(v: Verifier, p: &Model, q: &Model, ctx: &[Token], gamma: usize) -> ExactRound {
    let mut accepted = vec![0.0; gamma + 1];
    let mut output = HashMap::new();
    for d in all_seqs(q.vocab, gamma) {
        let (ps, qs) = along(p, q, ctx, &d);
        let q_block: f64 = d.iter().enumerate().map(|(i, &x)| qs[i][x]).product();
        if q_block == 0.0 {
            continue;
        }
        // P(tau = i | draft) and the weight of the final draw's residual at i.
        let (stop, w): (Vec<f64>, Vec<f64>) = match v {
            Verifier::Token => {
                let a: Vec<f64> = d.iter().enumerate().map(|(i, &x)| clip_ratio(ps[i][x], qs[i][x])).collect();
                let stop = (0..=gamma).map(|i| {
                    let pass: f64 = a[..i].iter().product();
                    if i < gamma { pass * (1.0 - a[i]) } else { pass }
                }).collect();
                (stop, vec![1.0; gamma + 1])
            }
            Verifier::Block => {
                let w = block_weights(&ps, &qs, &d);
                let h = block_stops(&ps, &qs, &w);
                let stop = (0..=gamma).map(|i| h[i] * h[i + 1..].iter().map(|hj| 1.0 - hj).product::<f64>()).collect();
                (stop, w)
            }
        };
        for i in 0..=gamma {
            let pi = q_block * stop[i];
            if pi == 0.0 {
                continue;
            }
            accepted[i] += pi;
            let last = if i == gamma { ps[gamma].clone() } else { residual(&ps[i], &qs[i], w[i]) };
            let z: f64 = last.iter().sum();
            assert!(z > 0.0, "the final draw has zero mass at a reachable stop ({v:?}, draft {d:?}, tau {i})");
            for (y, &ly) in last.iter().enumerate() {
                if ly > 0.0 {
                    *output.entry(cat(&d[..i], &[y])).or_insert(0.0) += pi * ly / z;
                }
            }
        }
    }
    ExactRound { accepted, output }
}

/// Completes each output of a round with tokens drawn from p up to `len`
/// tokens, and returns the distribution of the completed sequences. The
/// proof's correctness statement is that this equals p's own distribution
/// over `len` tokens when len = gamma + 1.
pub fn complete_with_target(output: &HashMap<Vec<Token>, f64>, p: &Model, ctx: &[Token], len: usize) -> HashMap<Vec<Token>, f64> {
    let mut out = HashMap::new();
    for (o, &po) in output {
        assert!(o.len() <= len);
        for tail in all_seqs(p.vocab, len - o.len()) {
            let mut seq = cat(ctx, o);
            let mut pr = po;
            for &x in &tail {
                pr *= p.dist(&seq)[x];
                seq.push(x);
            }
            if pr > 0.0 {
                *out.entry(cat(o, &tail)).or_insert(0.0) += pr;
            }
        }
    }
    out
}

/// p's distribution over the next `len` tokens after `ctx`.
pub fn target_joint(p: &Model, ctx: &[Token], len: usize) -> HashMap<Vec<Token>, f64> {
    complete_with_target(&HashMap::from([(vec![], 1.0)]), p, ctx, len)
}

/// The exact distribution of the first `len` tokens produced by running
/// rounds back to back from `ctx`, each round starting from the previous
/// rounds' output. Truncates the last round.
pub fn exact_rounds(v: Verifier, p: &Model, q: &Model, ctx: &[Token], gamma: usize, len: usize) -> HashMap<Vec<Token>, f64> {
    let mut out = HashMap::new();
    if len == 0 {
        out.insert(vec![], 1.0);
        return out;
    }
    for (o, po) in exact_round(v, p, q, ctx, gamma).output {
        if o.len() >= len {
            *out.entry(o[..len].to_vec()).or_insert(0.0) += po;
        } else {
            let next = cat(ctx, &o);
            for (rest, pr) in exact_rounds(v, p, q, &next, gamma, len - o.len()) {
                *out.entry(cat(&o, &rest)).or_insert(0.0) += po * pr;
            }
        }
    }
    out
}

/// The proof's closed form for the acceptance tail under block verification:
/// A_i = P(tau >= i) = sum over drafts s of length i of q(s) w_i(s), for
/// i in 1..=gamma.
pub fn block_tail(p: &Model, q: &Model, ctx: &[Token], gamma: usize) -> Vec<f64> {
    (1..=gamma).map(|i| {
        all_seqs(q.vocab, i).iter().map(|s| {
            let (ps, qs) = along(p, q, ctx, s);
            let q_s: f64 = s.iter().enumerate().map(|(j, &x)| qs[j][x]).product();
            if q_s == 0.0 { 0.0 } else { q_s * block_weights(&ps, &qs, s)[i] }
        }).sum()
    }).collect()
}

/// The token-wise acceptance tail: B_i = P(tau >= i) = sum over drafts s of
/// length i of prod_j min(q_j(s_j), p_j(s_j)), for i in 1..=gamma.
pub fn token_tail(p: &Model, q: &Model, ctx: &[Token], gamma: usize) -> Vec<f64> {
    (1..=gamma).map(|i| {
        all_seqs(q.vocab, i).iter().map(|s| {
            let (ps, qs) = along(p, q, ctx, s);
            s.iter().enumerate().map(|(j, &x)| ps[j][x].min(qs[j][x])).product::<f64>()
        }).sum()
    }).collect()
}

/// E[tau] = sum_i P(tau >= i).
pub fn mean_from_tail(tail: &[f64]) -> f64 {
    tail.iter().sum()
}
