//! CPU-only checks that the PLE reader's statistics stay bounded (audit item 2). No GPU, no sleeps.

use std::hint::black_box;

use dgx_ple::latency::{LatHist, REL_ERR};
use dgx_ple::reader::ReaderStats;

/// A copy of the old arithmetic (the code before this fix): per completion, push one f64 and clone the whole
/// statistics into the shared slot.
#[derive(Default, Clone)]
struct OldStats {
    round_latency_us: Vec<f64>,
}

fn sample(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u = (*seed >> 11) as f64 / (1u64 << 53) as f64;
    // 20 us to 20 ms, log-spaced.
    20.0 * (u * 10.0).exp2()
}

#[test]
fn old_arithmetic_published_snapshot_grows_with_completions() {
    let (mut local, mut shared) = (OldStats::default(), OldStats::default());
    let mut seed = 1;
    let mut bytes_at = Vec::new();
    for i in 1..=10_000usize {
        local.round_latency_us.push(sample(&mut seed));
        shared = local.clone();
        if i == 1_000 || i == 10_000 {
            bytes_at.push(shared.round_latency_us.capacity() * 8);
        }
    }
    // Documents the defect: 8 bytes per completion, in the shared copy and in the local one.
    assert_eq!(bytes_at, vec![8_000, 80_000]);
    assert!(black_box(&shared).round_latency_us.len() == 10_000);
}

#[test]
fn published_snapshot_size_is_independent_of_completions() {
    let mut local = ReaderStats::default();
    let mut seed = 2;
    let base = local.retained_bytes();
    for _ in 0..1_000 {
        local.latency.record(sample(&mut seed));
    }
    let at_1k = local.clone().retained_bytes();
    for _ in 0..999_000 {
        local.latency.record(sample(&mut seed));
    }
    let at_1m = local.clone().retained_bytes();
    assert_eq!(base, at_1k);
    assert_eq!(at_1k, at_1m);
    assert!(at_1m < 8 * 1024, "{at_1m} bytes");
    assert!(local.round_latency_us.is_empty(), "raw samples are opt-in");
}

// One million completions, with and without a stats reader cloning the snapshot at every completion
// (the old code's publish step): retained bytes plateau, and the percentiles stay in the declared precision.
#[test]
fn one_million_completions_plateau_and_percentiles_hold() {
    for reader in [false, true] {
        let mut local = ReaderStats::default();
        let mut shared = ReaderStats::default();
        let mut seed = 3;
        let mut all = Vec::with_capacity(1_000_000);
        let mut retained = Vec::new();
        for i in 1..=1_000_000usize {
            let us = sample(&mut seed);
            all.push(us);
            local.latency.record(us);
            local.rounds += 1;
            if reader {
                shared = local.clone();
            }
            if i == 10_000 || i == 100_000 || i == 1_000_000 {
                retained.push(local.retained_bytes() + shared.retained_bytes());
            }
        }
        black_box(&shared);
        assert!(retained.windows(2).all(|w| w[0] == w[1]), "retained bytes grew (reader {reader}): {retained:?}");
        all.sort_by(f64::total_cmp);
        let h: &LatHist = &local.latency;
        assert_eq!(h.count, 1_000_000);
        for p in [0.5, 0.9, 0.99, 0.999] {
            let want = all[((all.len() - 1) as f64 * p).round() as usize];
            let got = h.quantile(p);
            assert!(((got - want) / want).abs() <= REL_ERR, "p{p}: {got} vs {want} (reader {reader})");
        }
        assert_eq!(h.max_us, *all.last().unwrap());
        assert_eq!(h.min_us, all[0]);
    }
}
