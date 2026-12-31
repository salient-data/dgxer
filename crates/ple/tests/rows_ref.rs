//! PLE table rows against `tests/data/{FIXTURE_SUBDIR}ple_rows_ref.bin`, an independent reference written by a
//! generator that is not distributed with this release, from the checkpoint's safetensors bytes and the format
//! specifications (not from this crate's reader). Each fixture row holds the bytes the engine reads for that row and the BF16
//! values those bytes dequantise to. See crates/TEST-FIXTURES.md.
//!
//! Layout ("PLEROWS1", little-endian): magic, u32 format (1 FP8 rows with one table scale, 2 NVFP4 repacked
//! rows), u32 n_rows, u32 slot_bytes, u32 head, f32 scale, u64 table_rows, 40 ASCII bytes revision; then per row
//! u64 row, slot_bytes raw bytes, head x u16 BF16.
//!
//! Without the checkpoint the tests skip. Without the fixture they skip unless `DGX_REQUIRE_FIXTURES=1`.
// A table that Muse Glimmer does not have.
#![cfg(not(dgx_muse))]

use dgx_model::{CheckpointIndex, default_checkpoint_dir};
use dgx_ple::table::DirectBuf;
use dgx_ple::{PleTable, ROW_BYTES, RowFormat};

struct RowsRef {
    format: u32,
    slot_bytes: usize,
    head: usize,
    scale: f32,
    table_rows: u64,
    revision: String,
    rows: Vec<(u64, Vec<u8>, Vec<u16>)>,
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

fn rows_ref() -> Option<RowsRef> {
    let b = local_fixture("ple_rows_ref.bin")?;
    let mut p = 0usize;
    let mut take = |n: usize| {
        let s = &b[p..p + n];
        p += n;
        s
    };
    assert_eq!(take(8), b"PLEROWS1");
    let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
    let format = u32_(take(4));
    let n_rows = u32_(take(4)) as usize;
    let slot_bytes = u32_(take(4)) as usize;
    let head = u32_(take(4)) as usize;
    let scale = f32::from_le_bytes(take(4).try_into().unwrap());
    let table_rows = u64::from_le_bytes(take(8).try_into().unwrap());
    let revision = String::from_utf8(take(40).to_vec()).unwrap();
    let rows = (0..n_rows)
        .map(|_| {
            let row = u64::from_le_bytes(take(8).try_into().unwrap());
            let raw = take(slot_bytes).to_vec();
            let bf16 = take(2 * head).chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            (row, raw, bf16)
        })
        .collect();
    assert_eq!(p, b.len(), "trailing bytes after the last row");
    Some(RowsRef { format, slot_bytes, head, scale, table_rows, revision, rows })
}

fn table() -> Option<(std::path::PathBuf, PleTable)> {
    let dir = default_checkpoint_dir()?;
    let idx = CheckpointIndex::open(&dir).unwrap();
    let t = PleTable::open(&idx).unwrap();
    Some((dir, t))
}

/// The table the engine opens has the fixture's format, scale, row count and checkpoint revision. The format
/// comes from the checkpoint's dtype: Qwen4's NVIDIA checkpoint stores FP8 rows, not BF16.
#[test]
fn format_scale_and_size_equal_the_reference() {
    let Some((dir, t)) = table() else { return };
    let Some(f) = rows_ref() else { return };
    let dir_s = dir.to_string_lossy();
    assert!(dir_s.contains(&f.revision), "checkpoint {dir_s} is not the fixture's revision {}", f.revision);
    assert_eq!(t.num_rows(), f.table_rows);
    // The fixture's slot_bytes is a row's size in the table file. FP8 rows keep that size in the engine's slots;
    // NVFP4 rows (96 bytes in the file) sit in larger slots, so compare the file's row size.
    let stored = match t.format {
        RowFormat::Nvfp4 { .. } => dgx_ple::table::NV_ROW_BYTES,
        other => other.slot_bytes(),
    };
    assert_eq!(stored, f.slot_bytes, "row bytes in the table file");
    assert_eq!(dgx_shapes::PLE_HEAD, f.head);
    match (f.format, t.format) {
        // The fixture keeps the checkpoint's F32 scale. The reference dequant (the FP8 scale rule: multiply, in
        // BF16) rounds it to BF16 first, round-to-nearest-even; the engine must hold that same BF16 scale.
        (1, RowFormat::Fp8 { scale_bf16 }) => {
            let b = f.scale.to_bits();
            let rne = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16;
            assert_eq!(scale_bf16, rne, "table scale: engine {scale_bf16:#06x}, RNE of the checkpoint's {}", f.scale)
        }
        (2, RowFormat::Nvfp4 { scale2 }) => assert_eq!(scale2, f.scale),
        (want, got) => panic!("fixture format {want}, engine opened {got:?}"),
    }
}

/// O_DIRECT and buffered reads give the reference's raw bytes, and the engine's dequant gives its BF16 values.
#[test]
fn rows_equal_the_reference_bytes_and_dequant() {
    let Some((_, t)) = table() else { return };
    let Some(f) = rows_ref() else { return };
    let mut buf = DirectBuf::new();
    let (mut bad_raw, mut bad_dq) = (0usize, 0usize);
    for (row, raw, bf16) in &f.rows {
        let direct = t.read_row_direct(*row, &mut buf).unwrap();
        assert_eq!(direct, t.read_row_buffered(*row).unwrap(), "row {row}: O_DIRECT != buffered");
        if direct[..f.slot_bytes] != raw[..] {
            bad_raw += 1;
            if bad_raw <= 3 {
                eprintln!("row {row}: raw differs from the reference");
            }
        }
        let mut want = [0u8; ROW_BYTES];
        want[..f.slot_bytes].copy_from_slice(raw);
        let got = t.dequantize(&want);
        let diff = got.iter().zip(bf16).filter(|(a, b)| a != b).count();
        if diff > 0 {
            bad_dq += 1;
            if bad_dq <= 3 {
                let i = got.iter().zip(bf16).position(|(a, b)| a != b).unwrap();
                eprintln!("row {row}: {diff} dequant values differ, first at {i}: engine {:#06x} reference {:#06x}", got[i], bf16[i]);
            }
        }
    }
    println!("{} reference rows: raw differs in {bad_raw}, dequant differs in {bad_dq}", f.rows.len());
    assert_eq!((bad_raw, bad_dq), (0, 0));
}
