//! PLE n-gram row ids against `tests/data/{FIXTURE_SUBDIR}ple_hash_ref.bin`, written by a generator that is not
//! distributed with this release, from the behavioural specification of the row ids alone, with the hasher's
//! parameters read from the checkpoint. See crates/TEST-FIXTURES.md.
//!
//! Layout ("PLEHASH1", little-endian): magic, u32 n_batches, i64[3] multipliers, i64[16] offsets, i64[16] sizes,
//! i64 eos; then per batch u32 name length and name, u32 reqs, u32 toks, i64[reqs + 1] query_start_loc,
//! i64[reqs * 2] contexts (oldest first), i64[toks] input_ids, i64[toks * 16] ids (token-major).
//!
//! Without the fixture the tests skip unless `DGX_REQUIRE_FIXTURES=1`; the checkpoint test also skips without a
//! checkpoint.
// A table that Muse Glimmer does not have.
#![cfg(not(dgx_muse))]

use dgx_model::{CheckpointIndex, default_checkpoint_dir};
use dgx_ple::{CONTEXT_LEN, NUM_HEADS, NgramHasher};

struct Batch {
    name: String,
    query_start_loc: Vec<i64>,
    contexts: Vec<[i64; CONTEXT_LEN]>,
    input_ids: Vec<i64>,
    ids: Vec<[i64; NUM_HEADS]>,
}

fn local_fixture(name: &str) -> Option<Vec<u8>> {
    let path = format!("{}/tests/data/{}{name}", env!("CARGO_MANIFEST_DIR"), dgx_shapes::FIXTURE_SUBDIR);
    match std::fs::read(&path) {
        Ok(b) => Some(b),
        Err(e) if std::env::var_os("DGX_REQUIRE_FIXTURES").is_none() => {
            eprintln!("skipping: {path}: {e} (see crates/TEST-FIXTURES.md; DGX_REQUIRE_FIXTURES=1 makes this fail)");
            None
        }
        Err(e) => panic!("{path}: {e}"),
    }
}

fn hash_ref() -> Option<(NgramHasher, Vec<Batch>)> {
    let b = local_fixture("ple_hash_ref.bin")?;
    let mut p = 0usize;
    let mut take = |n: usize| {
        let s = &b[p..p + n];
        p += n;
        s
    };
    assert_eq!(take(8), b"PLEHASH1");
    let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap()) as usize;
    let i64s = |s: &[u8]| s.chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
    let n_batches = u32_(take(4));
    let multipliers = i64s(take(24)).try_into().unwrap();
    let offsets = i64s(take(8 * NUM_HEADS)).try_into().unwrap();
    let sizes = i64s(take(8 * NUM_HEADS)).try_into().unwrap();
    let eos = i64s(take(8))[0];
    let hasher = NgramHasher { multipliers, offsets, sizes, eos };
    let batches = (0..n_batches)
        .map(|_| {
            let n = u32_(take(4));
            let name = String::from_utf8(take(n).to_vec()).unwrap();
            let (reqs, toks) = (u32_(take(4)), u32_(take(4)));
            let query_start_loc = i64s(take(8 * (reqs + 1)));
            let contexts = i64s(take(8 * reqs * CONTEXT_LEN)).chunks(CONTEXT_LEN).map(|c| c.try_into().unwrap()).collect();
            let input_ids = i64s(take(8 * toks));
            let ids = i64s(take(8 * toks * NUM_HEADS)).chunks(NUM_HEADS).map(|c| c.try_into().unwrap()).collect();
            Batch { name, query_start_loc, contexts, input_ids, ids }
        })
        .collect();
    assert_eq!(p, b.len(), "trailing bytes after the last batch");
    Some((hasher, batches))
}

/// The hasher built from the checkpoint has the parameters the reference read from the same checkpoint.
#[test]
fn checkpoint_hasher_equals_reference_parameters() {
    let Some(dir) = default_checkpoint_dir() else { return };
    let Some((want, _)) = hash_ref() else { return };
    let idx = CheckpointIndex::open(&dir).unwrap();
    assert_eq!(NgramHasher::from_checkpoint(&idx, want.eos as u32).unwrap(), want);
}

/// Every position of every batch: the row ids equal the spec-derived reference.
#[test]
fn row_ids_equal_spec_reference() {
    let Some((h, batches)) = hash_ref() else { return };
    let mut positions = 0usize;
    for b in &batches {
        let got = h.batch_row_ids(&b.input_ids, &b.query_start_loc, &b.contexts);
        assert_eq!(got.len(), b.ids.len(), "{}", b.name);
        for (i, (g, w)) in got.iter().zip(&b.ids).enumerate() {
            assert_eq!(g, w, "batch {} position {i}", b.name);
        }
        positions += got.len();
        println!("{}: {} positions match", b.name, got.len());
    }
    println!("total {positions} positions equal");
    assert!(positions >= 10_000, "only {positions} positions");
}
