//! Adaptive draft depth: an online cost model fed by the round graph's device
//! timestamps and acceptance counts, which sets each sequence's depth cap.
//!
//! - Verify cost: the time from round start to acceptance (stamps 0 to 1) as
//!   a function of the round's verify rows R, per context bucket. Each
//!   observation updates an exponential average for its (R, bucket); the curve
//!   used for decisions is made non-decreasing in R (a running maximum), and
//!   rows never observed take the nearest observed value below them plus the
//!   mean per-row slope (each extra row pulls in new experts, so cost rises).
//! - Draft cost: the draft loop's time per step (stamps 1 to 2 over steps).
//! - Acceptance: per draft depth j, the probability that draft j is accepted
//!   given drafts 1..j-1 were, as an exponential average of the rounds that
//!   reached j.
//!
//! The cap maximises expected tokens per microsecond over the round:
//! E(k) = 1 + sum_{j<=k} prod_{i<=j} a_i tokens for k drafts, at a cost of
//! V(R0 + k) + k * D, where R0 counts the other sequences' rows. The draft
//! loop's confidence stop then cuts individual rounds short.

/// Verify rows a round may have (crate::round::MAX_ROWS: 64 with the padded row tiers).
pub const MAX_ROWS: usize = 64;
pub const MAX_DEPTH: usize = 15;
/// Context buckets: [0, 2K), [2K, 4K), [4K, 8K), [8K, 16K), [16K, 32K), 32K+.
pub const BUCKETS: usize = 6;

#[derive(Debug, Clone)]
pub struct CostModel {
    /// EMA weight of a new observation.
    pub alpha: f64,
    /// The most verify rows [`best_cap`](Self::best_cap) assumes a round can have: the
    /// round graph's row cap (32 by default; the graph's max_rows with DGX_ROUND_ROWS).
    pub rows_cap: usize,
    verify: [[Option<f64>; MAX_ROWS + 1]; BUCKETS],
    draft_step: Option<f64>,
    accept: [f64; MAX_DEPTH + 1],
    reached: [u64; MAX_DEPTH + 1],
}

/// The default EMA weight of [`CostModel::default`] (`DGX_COST_ALPHA` overrides it).
pub const COST_ALPHA: f64 = 0.2;
/// The default acceptance prior of [`CostModel::default`] (`DGX_COST_PRIOR` overrides it). A prior, not the
/// draft confidence stop (which is also 0.7 by default).
pub const COST_PRIOR: f64 = 0.7;

impl Default for CostModel {
    /// EMA weight `DGX_COST_ALPHA` (default [`COST_ALPHA`]) and acceptance prior `DGX_COST_PRIOR` (default
    /// [`COST_PRIOR`]).
    fn default() -> Self {
        Self::new(dgx_model::env_setting("DGX_COST_ALPHA", COST_ALPHA), dgx_model::env_setting("DGX_COST_PRIOR", COST_PRIOR))
    }
}

/// Context bucket of a sequence length.
pub fn bucket(ctx: usize) -> usize {
    let mut b = 0;
    let mut edge = 2048;
    while b + 1 < BUCKETS && ctx >= edge {
        b += 1;
        edge *= 2;
    }
    b
}

impl CostModel {
    /// `prior` is the acceptance probability assumed before any observation.
    pub fn new(alpha: f64, prior: f64) -> Self {
        Self {
            alpha,
            rows_cap: crate::round::DEFAULT_ROWS,
            verify: [[None; MAX_ROWS + 1]; BUCKETS],
            draft_step: None,
            accept: [prior; MAX_DEPTH + 1],
            reached: [0; MAX_DEPTH + 1],
        }
    }

    fn ema(old: Option<f64>, x: f64, a: f64) -> f64 {
        old.map_or(x, |o| o + a * (x - o))
    }

    /// A round's verify time (start to acceptance) with `rows` verify rows (at most
    /// [`MAX_ROWS`]; a padded round's rows as its forward ran them).
    pub fn observe_verify(&mut self, rows: usize, ctx: usize, us: f64) {
        let rows = rows.min(MAX_ROWS);
        let b = bucket(ctx);
        self.verify[b][rows] = Some(Self::ema(self.verify[b][rows], us, self.alpha));
    }

    /// A draft loop of `steps` steps that took `us`.
    pub fn observe_draft(&mut self, steps: usize, us: f64) {
        if steps > 0 {
            self.draft_step = Some(Self::ema(self.draft_step, us / steps as f64, self.alpha));
        }
    }

    /// One sequence-round: `drafts` proposed, `accepted` of them accepted.
    pub fn observe_accept(&mut self, drafts: usize, accepted: usize) {
        for j in 1..=drafts.min(MAX_DEPTH) {
            if j > accepted + 1 {
                break;
            }
            let hit = (j <= accepted) as u8 as f64;
            self.accept[j] += self.alpha * (hit - self.accept[j]);
            self.reached[j] += 1;
        }
    }

    pub fn acceptance(&self, j: usize) -> f64 {
        self.accept[j]
    }

    /// The verify cost curve V(R), R = 0..=MAX_ROWS (index 0 unused), for a context
    /// bucket: non-decreasing, gaps filled by the mean slope.
    pub fn verify_curve(&self, ctx: usize) -> [f64; MAX_ROWS + 1] {
        let row = &self.verify[bucket(ctx)];
        let pts: Vec<(usize, f64)> = (1..=MAX_ROWS).filter_map(|r| row[r].map(|v| (r, v))).collect();
        let mut out = [0.0; MAX_ROWS + 1];
        if pts.is_empty() {
            return out;
        }
        let slope = if pts.len() >= 2 {
            let (r0, v0) = pts[0];
            let (r1, v1) = pts[pts.len() - 1];
            ((v1 - v0) / (r1 - r0) as f64).max(0.0)
        } else {
            0.0
        };
        let mut best = 0.0f64;
        for (r, o) in out.iter_mut().enumerate().skip(1) {
            let v = match row[r] {
                Some(v) => v,
                None => match pts.iter().rev().find(|&&(pr, _)| pr < r) {
                    Some(&(pr, pv)) => pv + slope * (r - pr) as f64,
                    None => pts[0].1 - slope * (pts[0].0 - r) as f64,
                },
            };
            best = best.max(v);
            *o = best;
        }
        out
    }

    /// Expected tokens from one round with `k` drafts.
    pub fn expected_tokens(&self, k: usize) -> f64 {
        let mut e = 1.0;
        let mut p = 1.0;
        for j in 1..=k.min(MAX_DEPTH) {
            p *= self.accept[j];
            e += p;
        }
        e
    }

    /// The depth cap for one sequence whose round shares `other_rows` verify
    /// rows with other sequences, at context `ctx`, up to `max_depth`.
    /// Without cost observations yet, returns `max_depth` (explore).
    pub fn best_cap(&self, ctx: usize, other_rows: usize, max_depth: usize) -> usize {
        let v = self.verify_curve(ctx);
        let Some(d) = self.draft_step else { return max_depth };
        if v[1] == 0.0 {
            return max_depth;
        }
        let mut best = (0, 0.0f64);
        for k in 0..=max_depth.min(MAX_DEPTH) {
            let rows = (other_rows + 1 + k).min(self.rows_cap.min(MAX_ROWS));
            let cost = v[rows] + k as f64 * d;
            let rate = self.expected_tokens(k) / cost;
            if rate > best.1 * (1.0 + 1e-9) {
                best = (k, rate);
            }
        }
        best.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets() {
        assert_eq!(bucket(0), 0);
        assert_eq!(bucket(2047), 0);
        assert_eq!(bucket(2048), 1);
        assert_eq!(bucket(9000), 3);
        assert_eq!(bucket(1 << 20), BUCKETS - 1);
    }

    #[test]
    fn curve_is_monotone_and_filled() {
        let mut m = CostModel::new(1.0, 0.7);
        m.observe_verify(1, 100, 10_000.0);
        m.observe_verify(4, 100, 12_400.0);
        m.observe_verify(3, 100, 11_000.0); // noisy dip relative to the slope
        m.observe_verify(5, 100, 12_000.0); // below 4: clamped up
        let v = m.verify_curve(100);
        assert!((1..MAX_ROWS).all(|r| v[r + 1] >= v[r]));
        assert_eq!(v[1], 10_000.0);
        assert_eq!(v[5], 12_400.0);
        assert!(v[2] > 10_000.0 && v[2] <= 11_000.0);
        assert!(v[32] > v[5]);
    }

    #[test]
    fn acceptance_tracks_observations() {
        let mut m = CostModel::new(0.1, 0.5);
        for _ in 0..200 {
            m.observe_accept(4, 4);
        }
        assert!(m.acceptance(1) > 0.99 && m.acceptance(4) > 0.99);
        for _ in 0..200 {
            m.observe_accept(4, 0);
        }
        assert!(m.acceptance(1) < 0.01);
        // Depth 2 was not reached after a rejection at 1: unchanged since.
        assert!(m.acceptance(2) > 0.99);
    }

    #[test]
    fn cap_follows_acceptance_and_cost() {
        // Verify costs 10 ms + 0.4 ms per extra row; a draft step costs 1 ms.
        let mut m = CostModel::new(1.0, 0.0);
        for r in 1..=16 {
            m.observe_verify(r, 1000, 10_000.0 + 400.0 * (r - 1) as f64);
        }
        m.observe_draft(4, 4_000.0);
        // No acceptance: no drafts.
        assert_eq!(m.best_cap(1000, 0, 8), 0);
        // High acceptance: deep drafts pay.
        let mut hi = m.clone();
        for j in 1..=MAX_DEPTH {
            hi.accept[j] = 0.9;
        }
        assert!(hi.best_cap(1000, 0, 8) >= 6, "{}", hi.best_cap(1000, 0, 8));
        // Moderate acceptance: a shallow cap.
        let mut mid = m.clone();
        for j in 1..=MAX_DEPTH {
            mid.accept[j] = 0.5;
        }
        let c = mid.best_cap(1000, 0, 8);
        assert!((1..=4).contains(&c), "{c}");
        // Expensive rows (other sequences already fill the batch) lower the cap.
        let mut steep = hi.clone();
        for r in 1..=MAX_ROWS {
            steep.observe_verify(r, 1000, 10_000.0 + 3_000.0 * (r - 1) as f64);
        }
        assert!(steep.best_cap(1000, 4, 8) < hi.best_cap(1000, 4, 8));
    }
}
