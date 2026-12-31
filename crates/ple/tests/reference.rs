//! PLE hashing and row reads against `tests/data/ple_ref.bin`, the expected
//! values of a NumPy reference (see crates/TEST-FIXTURES.md).
// A table that Muse Glimmer does not have.
#![cfg(not(dgx_muse))]

use dgx_model::{CheckpointIndex, default_checkpoint_dir};
use dgx_ple::table::DirectBuf;
use dgx_ple::{CONTEXT_LEN, NUM_HEADS, NgramHasher, PleTable, ROW_BYTES, RowFormat};

struct Batch {
    name: String,
    query_start_loc: Vec<i64>,
    contexts: Vec<[i64; CONTEXT_LEN]>,
    input_ids: Vec<i64>,
    ids: Vec<[i64; NUM_HEADS]>,
}

struct Row {
    row: u64,
    /// The stored bytes, as many as the fixture's checkpoint holds for a row, then zeros up to ROW_BYTES. At Qwen4 a
    /// checkpoint stores 128 FP8 bytes or 256 BF16 bytes.
    raw: [u8; ROW_BYTES],
    /// The dequantised row: PLE_HEAD values (160 at Qwen3.8, 128 at Qwen4).
    bf16: [u16; dgx_shapes::PLE_HEAD],
}

struct Fixture {
    hasher: NgramHasher,
    scale_bf16: u16,
    batches: Vec<Batch>,
    rows: Vec<Row>,
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take(&mut self, n: usize) -> &[u8] {
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        a
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take(2).try_into().unwrap())
    }
    fn i64(&mut self) -> i64 {
        i64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn i64s(&mut self, n: usize) -> Vec<i64> {
        (0..n).map(|_| self.i64()).collect()
    }
}

/// Reads `tests/data/{name}`. Fixtures are not distributed: generate them locally from your own licensed checkpoint
/// as crates/TEST-FIXTURES.md describes. A missing fixture skips the test, unless
/// `DGX_REQUIRE_FIXTURES=1`, which makes it fail.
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

fn fixture() -> Option<Fixture> {
    let bytes = local_fixture("ple_ref.bin")?;
    let mut r = Reader(&bytes);
    assert_eq!(r.take(8), b"PLEREF01");
    let (n_batches, n_rows) = (r.u32() as usize, r.u32() as usize);
    let multipliers = r.i64s(3).try_into().unwrap();
    let offsets = r.i64s(NUM_HEADS).try_into().unwrap();
    let sizes = r.i64s(NUM_HEADS).try_into().unwrap();
    let eos = r.i64();
    let scale_bf16 = r.u16();
    let hasher = NgramHasher { multipliers, offsets, sizes, eos };
    let batches = (0..n_batches)
        .map(|_| {
            let n = r.u32() as usize;
            let name = String::from_utf8(r.take(n).to_vec()).unwrap();
            let (reqs, toks) = (r.u32() as usize, r.u32() as usize);
            let query_start_loc = r.i64s(reqs + 1);
            let contexts = r.i64s(reqs * CONTEXT_LEN).chunks(CONTEXT_LEN).map(|c| c.try_into().unwrap()).collect();
            let input_ids = r.i64s(toks);
            let ids = r.i64s(toks * NUM_HEADS).chunks(NUM_HEADS).map(|c| c.try_into().unwrap()).collect();
            Batch { name, query_start_loc, contexts, input_ids, ids }
        })
        .collect();
    // The file ends with the rows: a number, the stored bytes and the dequantised values.
    let stored = r.0.len() / n_rows - 8 - 2 * dgx_shapes::PLE_HEAD;
    assert!(stored == dgx_shapes::PLE_HEAD || stored == ROW_BYTES, "{stored} bytes in a row");
    let rows = (0..n_rows)
        .map(|_| {
            let row = r.i64() as u64;
            let mut raw = [0u8; ROW_BYTES];
            raw[..stored].copy_from_slice(r.take(stored));
            let bf16 = std::array::from_fn(|_| r.u16());
            Row { row, raw, bf16 }
        })
        .collect();
    assert!(r.0.is_empty());
    Some(Fixture { hasher, scale_bf16, batches, rows })
}

#[test]
fn row_ids_equal_reference() {
    let Some(f) = fixture() else { return };
    let eos = f.hasher.eos;
    let (mut positions, mut starts, mut after_eos, mut eos_two_back) = (0, 0, 0, 0);
    for b in &f.batches {
        let got = f.hasher.batch_row_ids(&b.input_ids, &b.query_start_loc, &b.contexts);
        assert_eq!(got.len(), b.ids.len(), "{}", b.name);
        for (i, (g, w)) in got.iter().zip(&b.ids).enumerate() {
            assert_eq!(g, w, "batch {} position {i}", b.name);
        }
        // Classify positions to show the edge cases are covered.
        for (r, w) in b.query_start_loc.windows(2).enumerate() {
            let [c2, c1] = b.contexts[r];
            for t in w[0] as usize..w[1] as usize {
                let k = t - w[0] as usize;
                let p1 = if k >= 1 { b.input_ids[t - 1] } else { c1 };
                let p2 = if k >= 2 { b.input_ids[t - 2] } else if k == 1 { c1 } else { c2 };
                starts += (k == 0 && c1 == eos && c2 == eos) as usize;
                after_eos += (p1 == eos) as usize;
                eos_two_back += (p1 != eos && p2 == eos) as usize;
            }
        }
        positions += got.len();
        println!("{}: {} positions match", b.name, got.len());
    }
    println!(
        "total {positions} positions equal; {starts} at a sequence start, {after_eos} with an EOS predecessor, {eos_two_back} with EOS two back only"
    );
    assert!(positions >= 10_000);
    assert!(starts >= 10 && after_eos >= 100 && eos_two_back >= 100);
}

#[test]
fn chunked_prefill_equals_unchunked() {
    let Some(f) = fixture() else { return };
    let h = &f.hasher;
    let long = &f.batches.iter().find(|b| b.name == "long_prompt").unwrap().input_ids;
    let mut whole = Vec::new();
    h.chunk_row_ids(long, h.start_context(), &mut whole);
    let mut chunked = Vec::new();
    for c in long.chunks(97).enumerate().map(|(i, c)| (i * 97, c)) {
        let ctx = [-2i64, -1].map(|d| {
            let p = c.0 as i64 + d;
            if p >= 0 { long[p as usize] } else { h.eos }
        });
        h.chunk_row_ids(c.1, ctx, &mut chunked);
    }
    assert_eq!(whole, chunked);
}

fn table() -> Option<(CheckpointIndex, PleTable)> {
    let dir = default_checkpoint_dir()?;
    let idx = CheckpointIndex::open(&dir).unwrap();
    let t = PleTable::open(&idx).unwrap();
    Some((idx, t))
}

#[test]
fn checkpoint_hash_buffers_equal_fixture() {
    let Some((idx, t)) = table() else { return };
    let Some(f) = fixture() else { return };
    assert_eq!(NgramHasher::from_checkpoint(&idx, f.hasher.eos as u32).unwrap(), f.hasher);
    // The row format follows the checkpoint's dtype, not the build: nvidia/Qwen4-35B-NVFP4 stores FP8 rows and
    // RedHatAI's Qwen4 checkpoint BF16 rows, both under DGX_MODEL=qwen4. rows_ref.rs checks the format, scale and
    // rows of the shipped checkpoints against an independent reference; this fixture's scale applies to its own
    // FP8 checkpoint only.
    if let RowFormat::Fp8 { scale_bf16 } = t.format {
        assert_eq!(scale_bf16, f.scale_bf16);
    }
    assert!(f.hasher.num_rows() as u64 <= t.num_rows());
}

#[test]
fn direct_row_reads_equal_buffered_reads_and_reference_dequant() {
    let Some((_, t)) = table() else { return };
    let Some(f) = fixture() else { return };
    let mut buf = DirectBuf::new();
    for r in &f.rows {
        let direct = t.read_row_direct(r.row, &mut buf).unwrap();
        assert_eq!(direct, t.read_row_buffered(r.row).unwrap(), "row {}", r.row);
        assert_eq!(direct, r.raw, "row {} differs from the Python buffered read", r.row);
        assert_eq!(t.dequantize(&direct), r.bf16, "row {} dequantisation", r.row);
    }
    // Rows spread over every shard and the last row of the table.
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut rows: Vec<u64> = (0..2000)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % t.num_rows()
        })
        .collect();
    rows.push(t.num_rows() - 1);
    let start = std::time::Instant::now();
    for &row in &rows {
        let direct = t.read_row_direct(row, &mut buf).unwrap();
        assert_eq!(direct, t.read_row_buffered(row).unwrap(), "row {row}");
    }
    println!(
        "{} fixture rows and {} random rows: O_DIRECT == buffered ({:.1} us per row pair, serial)",
        f.rows.len(),
        rows.len(),
        start.elapsed().as_secs_f64() * 1e6 / rows.len() as f64
    );
    assert!(t.read_row_direct(t.num_rows(), &mut buf).is_err());
}
