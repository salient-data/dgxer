//! Block verification against the proof of Sun et al. (arXiv
//! 2403.10444), on fixed prefix-dependent
//! target (p) and draft (q) tables over vocabularies of 3 to 6 tokens:
//! - exact enumeration of one round, from each verifier's own rules: the
//!   output completed with p equals p's joint distribution, and the
//!   acceptance tail P(tau >= i) equals the proof's closed form;
//! - exact enumeration of back-to-back rounds: the first L tokens follow p;
//! - seeded Monte Carlo: chi-square of completed outputs and of the accepted
//!   length against the exact distributions, and the mean accepted length
//!   against the closed form. Block's mean is at least token-wise's.
//!
//! Run with `cargo test -p dgx-blockverify -- --nocapture` to see the numbers.

use std::collections::{BTreeSet, HashMap};

use dgx_blockverify::*;

const EXACT_TOL: f64 = 1e-12;

// ---- fixtures -------------------------------------------------------------------

/// A hash of (seed, seq, x) mapped to [0, 1).
fn hash_unit(seed: u64, seq: &[Token], x: usize) -> f64 {
    let mut r = Rng::new(seed);
    let mut h = r.next_u64();
    let tail = [1000 + x];
    for &t in seq.iter().chain(&tail) {
        let mut r = Rng::new(h ^ (t as u64).wrapping_mul(0x2545_f491_4f6c_dd1d));
        h = r.next_u64();
    }
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// A pseudo-random table: p(x | seq) proportional to u(seed, seq, x)^sharp,
/// with each token zeroed with probability `zeros` (never all of them).
fn hashed(vocab: usize, seed: u64, sharp: f64, zeros: f64) -> Model {
    Model::new(vocab, move |seq| {
        let u: Vec<f64> = (0..vocab).map(|x| hash_unit(seed, seq, x)).collect();
        let keep = |x: usize| hash_unit(seed ^ 0x5a5a, seq, x) >= zeros;
        let mut w: Vec<f64> = (0..vocab).map(|x| if keep(x) { u[x].powf(sharp) + 1e-3 } else { 0.0 }).collect();
        if w.iter().all(|&v| v == 0.0) {
            w[seq.len() % vocab] = 1.0;
        }
        normalize(w)
    })
}

fn normalize(w: Vec<f64>) -> Vec<f64> {
    let s: f64 = w.iter().sum();
    w.into_iter().map(|v| v / s).collect()
}

/// One-hot at the argmax of `m`.
fn greedy(m: Model) -> Model {
    let vocab = m.vocab;
    Model::new(vocab, move |seq| {
        let d = m.dist(seq);
        let a = (0..vocab).max_by(|&a, &b| d[a].total_cmp(&d[b])).unwrap();
        (0..vocab).map(|x| if x == a { 1.0 } else { 0.0 }).collect()
    })
}

struct Fixture {
    name: &'static str,
    p: Model,
    q: Model,
}

fn fixtures() -> Vec<Fixture> {
    vec![
        Fixture { name: "dense V4", p: hashed(4, 1, 2.0, 0.0), q: hashed(4, 2, 2.0, 0.0) },
        Fixture { name: "zeros V5", p: hashed(5, 3, 1.5, 0.3), q: hashed(5, 4, 1.5, 0.3) },
        Fixture {
            // q puts most mass on token 0, which p never emits; p puts mass on
            // token 2, which q never drafts.
            name: "adversarial V3",
            p: Model::new(3, |seq| if seq.len() % 2 == 0 { vec![0.0, 0.3, 0.7] } else { vec![0.0, 0.9, 0.1] }),
            q: Model::new(3, |seq| if seq.last() == Some(&1) { vec![0.8, 0.2, 0.0] } else { vec![0.5, 0.5, 0.0] }),
        },
        Fixture {
            name: "near tie V4",
            p: hashed(4, 5, 1.0, 0.0),
            q: {
                let p = hashed(4, 5, 1.0, 0.0);
                Model::new(4, move |seq| normalize(p.dist(seq).iter().enumerate().map(|(x, v)| v + 1e-9 * hash_unit(6, seq, x)).collect()))
            },
        },
        Fixture { name: "q = p V4", p: hashed(4, 7, 2.0, 0.0), q: hashed(4, 7, 2.0, 0.0) },
        Fixture { name: "greedy draft V4", p: hashed(4, 8, 2.0, 0.2), q: greedy(hashed(4, 9, 1.0, 0.0)) },
        Fixture { name: "greedy target V4", p: greedy(hashed(4, 10, 1.0, 0.0)), q: hashed(4, 11, 1.0, 0.0) },
        Fixture { name: "flat draft V6", p: hashed(6, 12, 3.0, 0.2), q: hashed(6, 13, 0.5, 0.0) },
    ]
}

/// Context the rounds start from; the tables depend on it through the hash.
const CTX: &[Token] = &[1, 0];

fn max_diff(a: &HashMap<Vec<Token>, f64>, b: &HashMap<Vec<Token>, f64>) -> f64 {
    let keys: BTreeSet<&Vec<Token>> = a.keys().chain(b.keys()).collect();
    keys.into_iter().map(|k| (a.get(k).unwrap_or(&0.0) - b.get(k).unwrap_or(&0.0)).abs()).fold(0.0, f64::max)
}

/// P(tau >= i) for i in 1..=gamma from P(tau = i) for i in 0..=gamma.
fn tail_of(acc: &[f64]) -> Vec<f64> {
    (1..acc.len()).map(|i| acc[i..].iter().sum()).collect()
}

// ---- exact ----------------------------------------------------------------------

#[test]
fn exact_round_matches_target_and_closed_form() {
    println!("\n{:<18} {:>5} {:>12} {:>12} {:>10} {:>10}", "fixture", "gamma", "max|dP| blk", "max|dP| tok", "E[tau] blk", "E[tau] tok");
    for f in fixtures() {
        for gamma in 1..=4 {
            let target = target_joint(&f.p, CTX, gamma + 1);
            let mut means = vec![];
            let mut diffs = vec![];
            for (v, closed) in [(Verifier::Block, block_tail(&f.p, &f.q, CTX, gamma)), (Verifier::Token, token_tail(&f.p, &f.q, CTX, gamma))] {
                let ex = exact_round(v, &f.p, &f.q, CTX, gamma);
                let total: f64 = ex.output.values().sum();
                assert!((total - 1.0).abs() < EXACT_TOL, "{} {v:?} gamma {gamma}: output mass {total}", f.name);
                let d = max_diff(&complete_with_target(&ex.output, &f.p, CTX, gamma + 1), &target);
                assert!(d < EXACT_TOL, "{} {v:?} gamma {gamma}: completed output differs from p by {d:e}", f.name);
                let tail = tail_of(&ex.accepted);
                for (i, (a, b)) in tail.iter().zip(&closed).enumerate() {
                    assert!((a - b).abs() < EXACT_TOL, "{} {v:?} gamma {gamma}: P(tau >= {}) enumerated {a} vs closed form {b}", f.name, i + 1);
                }
                diffs.push(d);
                means.push(mean_from_tail(&closed));
            }
            let (blk, tok) = (block_tail(&f.p, &f.q, CTX, gamma), token_tail(&f.p, &f.q, CTX, gamma));
            for i in 0..gamma {
                assert!(blk[i] >= tok[i] - EXACT_TOL, "{} gamma {gamma}: block tail {} below token-wise {}", f.name, blk[i], tok[i]);
            }
            if gamma == 1 || matches!(f.name, "q = p V4" | "greedy draft V4" | "greedy target V4") {
                assert!((means[0] - means[1]).abs() < EXACT_TOL, "{} gamma {gamma}: expected equal means", f.name);
            }
            if gamma >= 2 && matches!(f.name, "dense V4" | "zeros V5" | "flat draft V6") {
                assert!(means[0] > means[1] + 1e-3, "{} gamma {gamma}: expected a strict gain", f.name);
            }
            println!("{:<18} {:>5} {:>12.1e} {:>12.1e} {:>10.6} {:>10.6}", f.name, gamma, diffs[0], diffs[1], means[0], means[1]);
        }
    }
}

#[test]
fn exact_back_to_back_rounds_follow_target() {
    let fx = [
        ("dense V3", hashed(3, 21, 2.0, 0.0), hashed(3, 22, 1.0, 0.0)),
        ("zeros V3", hashed(3, 23, 1.0, 0.3), hashed(3, 24, 1.0, 0.3)),
    ];
    for (name, p, q) in &fx {
        let len = 5;
        let target = target_joint(p, CTX, len);
        for gamma in 1..=3 {
            for v in [Verifier::Block, Verifier::Token] {
                let d = max_diff(&exact_rounds(v, p, q, CTX, gamma, len), &target);
                assert!(d < EXACT_TOL, "{name} {v:?} gamma {gamma}: first {len} tokens differ from p by {d:e}");
            }
        }
    }
}

// ---- Monte Carlo ----------------------------------------------------------------

const N: usize = 200_000;
const SEED: u64 = 0xd6e8_feb8_6659_fd93;

/// Chi-square threshold for `df` degrees of freedom, fixed before running:
/// df + 5 sqrt(2 df), about a 5-sigma one-sided bound.
fn chi2_limit(df: usize) -> f64 {
    df as f64 + 5.0 * (2.0 * df as f64).sqrt()
}

/// Chi-square of observed counts against probabilities. Panics if a cell with
/// probability 0 was observed. Returns (statistic, degrees of freedom, total variation).
fn chi2(counts: &HashMap<Vec<Token>, usize>, probs: &HashMap<Vec<Token>, f64>, n: usize) -> (f64, usize, f64) {
    for k in counts.keys() {
        assert!(probs.get(k).copied().unwrap_or(0.0) > 0.0, "observed {k:?}, which has probability 0");
    }
    let (mut stat, mut cells, mut tv) = (0.0, 0, 0.0);
    for (k, &pk) in probs {
        if pk <= 0.0 {
            continue;
        }
        let o = *counts.get(k).unwrap_or(&0) as f64;
        let e = pk * n as f64;
        stat += (o - e) * (o - e) / e;
        tv += (o / n as f64 - pk).abs();
        cells += 1;
    }
    (stat, cells - 1, tv / 2.0)
}

#[test]
fn monte_carlo_matches_proof() {
    let gamma = 3;
    println!(
        "\nN = {N} rounds per row, gamma = {gamma}\n{:<16} {:<5} {:>9} {:>6} {:>8} {:>8} {:>9} {:>9} {:>9}",
        "fixture", "ver", "chi2 out", "df", "limit", "TV", "chi2 tau", "mean tau", "proof"
    );
    for (fi, f) in fixtures().into_iter().enumerate() {
        let target = target_joint(&f.p, CTX, gamma + 1);
        let mut mc_mean = HashMap::new();
        for (vi, v) in [Verifier::Block, Verifier::Token].into_iter().enumerate() {
            // An independent stream per row, so a row's numbers do not depend on the rows before it.
            let mut rng = Rng::new(SEED ^ ((2 * fi + vi + 1) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let ex = exact_round(v, &f.p, &f.q, CTX, gamma);
            let mut out = HashMap::new();
            let mut acc = vec![0usize; gamma + 1];
            for _ in 0..N {
                let r = round(v, &f.p, &f.q, CTX, gamma, &mut rng);
                acc[r.accepted] += 1;
                // Complete the output with tokens from p to gamma + 1 tokens.
                let mut seq = [CTX, &r.tokens[..]].concat();
                while seq.len() < CTX.len() + gamma + 1 {
                    let x = rng.categorical(&f.p.dist(&seq));
                    seq.push(x);
                }
                *out.entry(seq[CTX.len()..].to_vec()).or_insert(0) += 1;
            }
            let (stat, df, tv) = chi2(&out, &target, N);
            assert!(df == 0 || stat < chi2_limit(df), "{} {v:?}: output chi2 {stat:.1} over {df} df", f.name);

            // Accepted length against the enumerated distribution (cells with mass only).
            let tau_counts: HashMap<Vec<Token>, usize> = acc.iter().enumerate().filter(|(_, c)| **c > 0).map(|(i, &c)| (vec![i], c)).collect();
            let tau_probs: HashMap<Vec<Token>, f64> = ex.accepted.iter().enumerate().map(|(i, &pr)| (vec![i], pr)).collect();
            let (tstat, tdf, _) = if tau_probs.values().filter(|&&pr| pr > 0.0).count() > 1 {
                chi2(&tau_counts, &tau_probs, N)
            } else {
                (0.0, 0, 0.0)
            };
            assert!(tdf == 0 || tstat < chi2_limit(tdf), "{} {v:?}: tau chi2 {tstat:.1} over {tdf} df", f.name);

            // Mean accepted length against the closed form, within 5 standard errors.
            let tail = match v {
                Verifier::Block => block_tail(&f.p, &f.q, CTX, gamma),
                Verifier::Token => token_tail(&f.p, &f.q, CTX, gamma),
            };
            let proof_mean = mean_from_tail(&tail);
            let var: f64 = ex.accepted.iter().enumerate().map(|(i, pr)| pr * (i as f64 - proof_mean).powi(2)).sum();
            let mean = acc.iter().enumerate().map(|(i, &c)| (i * c) as f64).sum::<f64>() / N as f64;
            let se = (var / N as f64).sqrt();
            assert!((mean - proof_mean).abs() <= 5.0 * se + 1e-12, "{} {v:?}: mean tau {mean} vs proof {proof_mean} (se {se})", f.name);
            mc_mean.insert(v, (mean, se));
            println!(
                "{:<16} {:<5} {:>9.1} {:>6} {:>8.1} {:>8.5} {:>9.2} {:>9.5} {:>9.5}",
                f.name,
                if v == Verifier::Block { "block" } else { "token" },
                stat,
                df,
                chi2_limit(df),
                tv,
                tstat,
                mean,
                proof_mean
            );
        }
        // Where the proof predicts a clear gain, the sampled means show it too.
        let ((mb, sb), (mt, st)) = (mc_mean[&Verifier::Block], mc_mean[&Verifier::Token]);
        let gap = mean_from_tail(&block_tail(&f.p, &f.q, CTX, gamma)) - mean_from_tail(&token_tail(&f.p, &f.q, CTX, gamma));
        if gap > 10.0 * (sb * sb + st * st).sqrt() {
            assert!(mb > mt, "{}: sampled block mean {mb} not above token-wise {mt}", f.name);
        }
    }
}

// ---- unit checks ----------------------------------------------------------------

/// gamma = 1 reduces block verification to token-wise: h_1 = w_1 = min(1, p/q)
/// and the residual at tau = 0 is max(0, p - q).
#[test]
fn gamma_one_is_token_wise() {
    let p = vec![vec![0.2, 0.5, 0.3], vec![0.1, 0.1, 0.8]];
    let q = vec![vec![0.6, 0.3, 0.1], vec![0.3, 0.3, 0.4]];
    for x in 0..3 {
        let w = block_weights(&p, &q, &[x]);
        let h = block_stops(&p, &q, &w);
        assert!((h[1] - (p[0][x] / q[0][x]).min(1.0)).abs() < 1e-15);
    }
}

/// A one-hot draft (greedy drafter) gives w_i = prod p(x_j), the token-wise
/// pass probability, so block verification cannot accept more.
#[test]
fn one_hot_draft_weights_are_products() {
    let p = vec![vec![0.2, 0.5, 0.3], vec![0.1, 0.6, 0.3], vec![0.4, 0.4, 0.2]];
    let q = vec![vec![0.0, 1.0, 0.0], vec![0.0, 1.0, 0.0], vec![1.0, 0.0, 0.0]];
    let w = block_weights(&p, &q, &[1, 1]);
    assert!((w[2] - 0.5 * 0.6).abs() < 1e-15);
}
