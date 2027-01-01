//! What the key-value pool takes, before there is an engine to ask.

use dgx_model::config::LayerType;

use crate::{GDN_CONV, GDN_STATE, HIST, KV_ROW, Options, PAGE, RING};

/// Bytes [`Engine::new`](crate::Engine::new) allocates for the key-value pool of these options, for its draft layer
/// (`mtp`: the weights have one) and for the snapshots. The per-lane state is not in it.
///
/// Engine::new does not call this. The tests below fail when the allocations there change.
///
/// Counted in 128 bits. A sum beyond 64 bits is given as the largest number: it must never come out small.
pub fn pool_bytes(layer_types: &[LayerType], mtp: bool, opts: &Options) -> u64 {
    let count = |kind: fn(&LayerType) -> bool| layer_types.iter().filter(|t| kind(t)).count() as u128;
    let nq = count(|t| matches!(t, LayerType::FullAttention));
    let ng = count(|t| matches!(t, LayerType::LinearAttention));
    let lanes = opts.lanes.max(1);
    let pages_per_lane = opts.max_ctx.div_ceil(PAGE) + 1;
    let pages = opts.kv_pages.unwrap_or(lanes * pages_per_lane) as u128;
    let n_snap = opts.snapshots as u128;
    let (kv_elem, ix_elem) = (if opts.kv_fp8 { 1u128 } else { 2 }, if opts.ix_fp8 { 1u128 } else { 2 });
    let (page, kv_row) = (PAGE as u128, KV_ROW as u128);
    let (state, conv, ring, hist) = (GDN_STATE as u128, GDN_CONV as u128, RING as u128, HIST as u128);
    // One byte an element: the target layers' pages and their index keys.
    let kv = nq * pages * 2 * page * kv_row * kv_elem;
    let ck = nq * pages * 16 * 128 * ix_elem;
    // Two bytes an element: the draft layer's pages and keys, and the snapshots.
    let draft = if mtp { pages * 2 * page * kv_row + pages * 16 * 128 } else { 0 };
    let snapshots = n_snap * (ng * (state + conv) + nq * ring + hist + if mtp { ring } else { 0 });
    // Four bytes an element: the region list of a check of the cached state.
    let lists = crate::insert_check::list_len(nq as usize, ng as usize, pages as usize, opts.snapshots) as u128;
    u64::try_from(kv + ck + 2 * (draft + snapshots) + 4 * lists).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lines of Engine::new that size a buffer by the pool's pages or by the snapshots. A runtime comparison needs
    /// a GPU; this one reads the source.
    const ALLOCATIONS: &[&str] = &[
        "kv: zeros(&ctx, nq * pages * 2 * PAGE * KV_ROW * kv_elem)?,",
        "ck: zeros(&ctx, nq * pages * 16 * 128 * ix_elem)?,",
        "snap_state: zeros(&ctx, (n_snap * ng * GDN_STATE).max(1))?,",
        "snap_conv: zeros(&ctx, (n_snap * ng * GDN_CONV).max(1))?,",
        "snap_ring: zeros(&ctx, (n_snap * nq * RING).max(1))?,",
        "snap_hist: zeros(&ctx, (n_snap * HIST).max(1))?,",
        "nf_regions: zeros(&ctx, insert_check::list_len(nq, ng, pages, n_snap))?,",
        "mtp_kv: zeros(&ctx, if mtp { pages * 2 * PAGE * KV_ROW } else { 1 })?,",
        "mtp_ck: zeros(&ctx, if mtp { pages * 16 * 128 } else { 1 })?,",
        "snap_mtp_ring: zeros(&ctx, if mtp { (n_snap * RING).max(1) } else { 1 })?,",
    ];
    /// The element types and the sizes the lines above are written in.
    const TERMS: &[&str] = &[
        "kv: DeviceBuffer<u8>,",
        "ck: DeviceBuffer<u8>,",
        "snap_state: DeviceBuffer<u16>,",
        "snap_conv: DeviceBuffer<u16>,",
        "snap_ring: DeviceBuffer<u16>,",
        "snap_hist: DeviceBuffer<u16>,",
        "nf_regions: DeviceBuffer<u32>,",
        "mtp_kv: DeviceBuffer<u16>,",
        "mtp_ck: DeviceBuffer<u16>,",
        "snap_mtp_ring: DeviceBuffer<u16>,",
        "let lanes = opts.lanes.max(1);",
        "let pages_per_lane = opts.max_ctx.div_ceil(PAGE) + 1;",
        "let pages = opts.kv_pages.unwrap_or(lanes * pages_per_lane);",
        "let n_snap = opts.snapshots;",
        "let kv_elem = if opts.kv_fp8 { 1 } else { 2 };",
        "let ix_elem = if opts.ix_fp8 { 1 } else { 2 };",
    ];

    #[test]
    fn engine_new_allocates_what_pool_bytes_counts() {
        let source = include_str!("lib.rs");
        for line in ALLOCATIONS.iter().chain(TERMS) {
            assert!(source.lines().any(|l| l.trim() == *line), "lib.rs no longer has `{line}`: see pool_bytes");
        }
        // No other buffer may be sized by them unnoticed.
        let sized_by_the_pool = |l: &&str| {
            (l.contains("zeros(&ctx") || l.contains("::alloc"))
                && l.split(|c: char| !c.is_alphanumeric() && c != '_').any(|w| w == "pages" || w == "n_snap")
        };
        let found: Vec<&str> = source.lines().map(str::trim).filter(sized_by_the_pool).collect();
        assert_eq!(found, ALLOCATIONS, "a buffer is sized by the pool or the snapshots: see pool_bytes");
    }

    /// Of any size: the sum never falls when the pool or the snapshots grow.
    #[test]
    fn a_sum_beyond_64_bits_is_the_largest_number() {
        let layers = [LayerType::LinearAttention, LayerType::FullAttention];
        let opts = Options { max_ctx: 4096, lanes: 2, kv_pages: Some(1000), snapshots: 4, ..Options::default() };
        let sizes: Vec<usize> = (0..usize::BITS).map(|b| 1 << b).chain([usize::MAX]).collect();
        let pools = sizes.iter().map(|p| pool_bytes(&layers, true, &Options { kv_pages: Some(*p), ..opts.clone() }));
        let snapshots = sizes.iter().map(|s| pool_bytes(&layers, true, &Options { snapshots: *s, ..opts.clone() }));
        for (what, bytes) in [("pages", pools.collect::<Vec<_>>()), ("snapshots", snapshots.collect())] {
            assert!(bytes.is_sorted(), "{what}: {bytes:?}");
            assert_eq!(bytes.last(), Some(&u64::MAX), "{what}");
        }
    }

    #[test]
    fn a_larger_pool_and_more_snapshots_take_more() {
        let layers = [LayerType::LinearAttention, LayerType::FullAttention];
        let opts = Options { max_ctx: 4096, lanes: 2, kv_pages: Some(1000), snapshots: 4, ..Options::default() };
        let bytes = pool_bytes(&layers, true, &opts);
        // A page is 64 tokens of 2 x KV_ROW elements and 16 x 128 index keys. The target's one attention layer keeps
        // FP8 pages, its keys in one byte an element or two; the draft layer keeps both in two.
        let (kv, keys) = ((64 * 2 * KV_ROW) as u64, 16 * 128u64);
        for (ix_fp8, ix_elem) in [(true, 1), (false, 2)] {
            let at = |kv_pages| pool_bytes(&layers, true, &Options { kv_pages: Some(kv_pages), ix_fp8, ..opts.clone() });
            // And the region list of a check, 4 bytes for each of its 4 entries a page.
            assert_eq!(at(1001) - at(1000), kv + ix_elem * keys + 2 * (kv + keys) + 4 * 4, "ix_fp8 {ix_fp8}");
        }
        assert!(pool_bytes(&layers, true, &Options { snapshots: 5, ..opts.clone() }) > bytes);
        assert!(pool_bytes(&layers, false, &opts) < bytes);
        // Image input changes neither the pool nor the snapshots.
        assert_eq!(pool_bytes(&layers, true, &Options { vision: true, ..opts.clone() }), bytes);
    }
}
