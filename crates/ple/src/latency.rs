//! Bounded round-latency statistics for the PLE reader: a fixed log-linear histogram, and an opt-in,
//! capped store of raw samples for diagnostics.
//!
//! The histogram splits each power of two (an octave) from 1 us up to 2^24 us (16.8 s) into
//! [`SUB`] equal-width buckets, so a bucket's width is at most 1/16 of its lower bound. A quantile is
//! reported at the middle of its bucket, clamped to the exact minimum and maximum seen: its relative error
//! is at most [`REL_ERR`] (3.2%) for values in [1 us, 2^24 us). Values under 1 us share one bucket (absolute
//! error at most 0.5 us); values of 2^24 us or more share an overflow bucket, reported as the exact maximum.
//! `count`, `sum_us`, `min_us` and `max_us` are exact.

/// Sub-buckets per octave (a power of two: the bucket index reads the top mantissa bits).
pub const SUB: usize = 16;
const SUB_BITS: u32 = 4;
/// Octaves covered: 1 us up to 2^24 us.
const OCTAVES: usize = 24;
/// Bucket 0: under 1 us. Buckets 1..=OCTAVES * SUB: the octaves. The last: 2^24 us and above.
pub const BUCKETS: usize = OCTAVES * SUB + 2;
/// Largest relative error of [`LatHist::quantile`] inside [1 us, 2^24 us): half a bucket's relative width.
pub const REL_ERR: f64 = 0.032;

#[derive(Clone)]
pub struct LatHist {
    counts: [u64; BUCKETS],
    pub count: u64,
    pub sum_us: f64,
    pub min_us: f64,
    pub max_us: f64,
}

impl Default for LatHist {
    fn default() -> Self {
        Self { counts: [0; BUCKETS], count: 0, sum_us: 0.0, min_us: f64::INFINITY, max_us: 0.0 }
    }
}

impl std::fmt::Debug for LatHist {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LatHist {{ count: {}, min_us: {}, max_us: {}, mean_us: {} }}", self.count, self.min_us, self.max_us, self.mean_us())
    }
}

fn bucket(us: f64) -> usize {
    // NaN and negative values count as under 1 us.
    if !(us >= 1.0) {
        return 0;
    }
    let bits = us.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i64 - 1023;
    if exp >= OCTAVES as i64 {
        return BUCKETS - 1;
    }
    let sub = ((bits >> (52 - SUB_BITS)) & (SUB as u64 - 1)) as usize;
    1 + exp as usize * SUB + sub
}

/// The [lo, hi) range of a bucket in us (bucket 0: [0, 1); the overflow bucket: [2^24, inf)).
fn bounds(i: usize) -> (f64, f64) {
    if i == 0 {
        return (0.0, 1.0);
    }
    if i == BUCKETS - 1 {
        return ((1u64 << OCTAVES) as f64, f64::INFINITY);
    }
    let (e, s) = ((i - 1) / SUB, (i - 1) % SUB);
    let base = (1u64 << e) as f64;
    (base * (1.0 + s as f64 / SUB as f64), base * (1.0 + (s + 1) as f64 / SUB as f64))
}

impl LatHist {
    pub fn record(&mut self, us: f64) {
        self.counts[bucket(us)] += 1;
        self.count += 1;
        self.sum_us += us;
        self.min_us = self.min_us.min(us);
        self.max_us = self.max_us.max(us);
    }

    pub fn mean_us(&self) -> f64 {
        if self.count == 0 { 0.0 } else { self.sum_us / self.count as f64 }
    }

    /// The `p` quantile (0 to 1) in us, by the rank `round((count - 1) * p)` of the sorted samples. 0 when empty.
    /// Within [`REL_ERR`] of the exact value in [1 us, 2^24 us); p = 0 and p = 1 are exact (min, max).
    pub fn quantile(&self, p: f64) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        let rank = ((self.count - 1) as f64 * p.clamp(0.0, 1.0)).round() as u64;
        if rank == 0 {
            return self.min_us;
        }
        if rank == self.count - 1 {
            return self.max_us;
        }
        let mut seen = 0u64;
        for (i, &c) in self.counts.iter().enumerate() {
            seen += c;
            if seen > rank {
                let (lo, hi) = bounds(i);
                let mid = if hi.is_finite() { (lo + hi) / 2.0 } else { self.max_us };
                return mid.clamp(self.min_us, self.max_us);
            }
        }
        self.max_us
    }

    /// Bytes this value holds (it never grows).
    pub const fn bytes() -> usize {
        std::mem::size_of::<Self>()
    }
}

/// Raw latency samples kept for diagnostics: off (cap 0) unless asked for, and never above the cap.
#[derive(Debug, Default)]
pub struct RawLat {
    pub cap: usize,
    pub samples: Vec<f64>,
}

impl RawLat {
    pub fn push(&mut self, us: f64) {
        if self.samples.len() < self.cap {
            self.samples.push(us);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact(sorted: &[f64], p: f64) -> f64 {
        sorted[((sorted.len() - 1) as f64 * p).round() as usize]
    }

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 11) as f64 / (1u64 << 53) as f64
    }

    #[test]
    fn bucket_bounds_contain_their_values() {
        let mut seed = 5;
        for _ in 0..100_000 {
            let us = (lcg(&mut seed) * 16.0).exp2() * 1.0001; // 1 us .. ~65 ms
            let (lo, hi) = bounds(bucket(us));
            assert!(lo <= us && us < hi, "{us} not in [{lo}, {hi})");
        }
        assert_eq!(bucket(0.5), 0);
        assert_eq!(bucket(f64::NAN), 0);
        assert_eq!(bucket(1.0), 1);
        assert_eq!(bucket((1u64 << 24) as f64), BUCKETS - 1);
        assert_eq!(bucket(1e30), BUCKETS - 1);
    }

    #[test]
    fn quantiles_within_declared_precision() {
        let mut seed = 99;
        let mut h = LatHist::default();
        let mut all = Vec::new();
        for _ in 0..200_000 {
            // Log-normal-like spread, 20 us to 20 ms.
            let us = 20.0 * (lcg(&mut seed) * 10.0).exp2();
            h.record(us);
            all.push(us);
        }
        all.sort_by(f64::total_cmp);
        for p in [0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 1.0] {
            let (got, want) = (h.quantile(p), exact(&all, p));
            assert!(((got - want) / want).abs() <= REL_ERR, "p{p}: {got} vs {want}");
        }
        assert_eq!(h.quantile(1.0), *all.last().unwrap());
        assert_eq!(h.count, 200_000);
    }

    #[test]
    fn empty_and_single() {
        let mut h = LatHist::default();
        assert_eq!(h.quantile(0.5), 0.0);
        h.record(123.0);
        assert_eq!(h.quantile(0.5), 123.0);
        assert_eq!(h.quantile(0.99), 123.0);
    }

    #[test]
    fn raw_store_is_capped() {
        let mut r = RawLat::default();
        for i in 0..10 {
            r.push(i as f64);
        }
        assert!(r.samples.is_empty());
        r.cap = 4;
        for i in 0..10 {
            r.push(i as f64);
        }
        assert_eq!(r.samples, vec![0.0, 1.0, 2.0, 3.0]);
    }
}
