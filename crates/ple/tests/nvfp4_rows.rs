//! Reads of the NVFP4 row file (`tools/ple_repack_nvfp4.py`'s output) from a small synthetic checkpoint: no GPU and no
//! real checkpoint. Every row is read with O_DIRECT and through the page cache, so the test covers rows that straddle
//! two 4 KiB pages and the last row, whose page is shorter than 4 KiB.
//!
//! One test only: it sets DGX_PLE_ROWS, which is process-wide.
// A table that Muse Glimmer does not have.
#![cfg(not(dgx_muse))]

use std::io::Write as _;
use std::path::Path;

use dgx_model::CheckpointIndex;
use dgx_ple::{PleTable, RowFormat};

const PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
const SHARDS: usize = 4;
const ROWS: usize = 101; // a shard's rows; 404 rows in all, so the file does not end on a page boundary
const CODES: usize = dgx_shapes::PLE_HEAD / 2;
const SCALES: usize = dgx_shapes::PLE_HEAD / 16;
/// (row bytes in the file, zero bytes after the last row), from the table of formats in tools/ple_repack_nvfp4.py.
const LAYOUT: (usize, usize) = if dgx_shapes::IS_QWEN4 { (80, 0) } else { (96, 64) };
const SCALE2: f32 = 0.000_854_492_2;

fn code(row: usize, i: usize) -> u8 {
    (row.wrapping_mul(151) ^ i.wrapping_mul(29) ^ (row >> 5)) as u8
}

/// Every E4M3 byte but the two NaN codes.
fn scale(row: usize, i: usize) -> u8 {
    let b = (row * SCALES + i) as u8;
    if b & 0x7F == 0x7F { b ^ 1 } else { b }
}

fn write_checkpoint(dir: &Path) {
    let (mut json, mut data) = (String::from("{"), Vec::<u8>::new());
    let mut add = |name: String, dtype: &str, shape: String, bytes: Vec<u8>| {
        let at = data.len();
        data.extend_from_slice(&bytes);
        let sep = if at == 0 { "" } else { "," };
        json.push_str(&format!("{sep}\"{PREFIX}{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape},\"data_offsets\":[{at},{}]}}", data.len()));
    };
    for s in 0..SHARDS {
        let rows = s * ROWS..(s + 1) * ROWS;
        let codes = rows.clone().flat_map(|r| (0..CODES).map(move |i| code(r, i))).collect();
        let scales = rows.flat_map(|r| (0..SCALES).map(move |i| scale(r, i))).collect();
        add(format!("shard_{s}.weight"), "U8", format!("[{ROWS},{CODES}]"), codes);
        add(format!("shard_{s}.weight_scale"), "F8_E4M3", format!("[{ROWS},{SCALES}]"), scales);
    }
    add("weight_scale_2".into(), "F32", "[]".into(), SCALE2.to_le_bytes().to_vec());
    json.push('}');
    while json.len() % 8 != 0 {
        json.push(' ');
    }
    let mut f = std::fs::File::create(dir.join("model-00001-of-00001.safetensors")).unwrap();
    f.write_all(&(json.len() as u64).to_le_bytes()).unwrap();
    f.write_all(json.as_bytes()).unwrap();
    f.write_all(&data).unwrap();
}

#[test]
fn every_row_of_the_row_file_reads_back() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("nvfp4_rows-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    write_checkpoint(&dir);
    let (row_bytes, tail) = LAYOUT;
    let total = SHARDS * ROWS;
    let mut file = Vec::new();
    for r in 0..total {
        file.extend((0..CODES).map(|i| code(r, i)));
        file.extend((0..SCALES).map(|i| scale(r, i)));
        file.resize((r + 1) * row_bytes, 0);
    }
    file.resize(total * row_bytes + tail, 0);
    assert_ne!(file.len() % 4096, 0, "the file must end inside a page");
    let rows = dir.join("table.rows");
    std::fs::write(&rows, &file).unwrap();
    let meta = format!(
        "{{\"format\":\"nvfp4-ple-rows\",\"row_bytes\":{row_bytes},\"rows_per_shard\":{ROWS},\"rows\":{total},\"weight_scale_2\":{}}}",
        SCALE2 as f64
    );
    std::fs::write(dir.join("table.rows.json"), meta).unwrap();
    // SAFETY: this test binary has one test, and no other thread reads the environment here.
    unsafe { std::env::set_var("DGX_PLE_ROWS", &rows) };

    let index = CheckpointIndex::open(&dir).unwrap();
    let table = PleTable::open(&index).unwrap();
    assert_eq!((table.num_rows(), table.format), (total as u64, RowFormat::Nvfp4 { scale2: SCALE2 }));
    let slot = table.format.slot_bytes();
    assert_eq!(slot, row_bytes + tail, "the tail lets the last row's slot be copied");
    let mut buf = dgx_ple::table::DirectBuf::new();
    let mut straddling = 0;
    for r in 0..total {
        let span = table.direct_span(r as u64).unwrap();
        assert!(span.start % 4096 == 0 && span.len % 4096 == 0 && span.len <= 8192, "row {r}: {span:?}");
        assert_eq!(span.start + span.in_page as u64, (r * row_bytes) as u64, "row {r}");
        straddling += usize::from(span.len == 8192);
        let direct = table.read_row_direct(r as u64, &mut buf).unwrap();
        assert_eq!(direct[..slot], file[r * row_bytes..r * row_bytes + slot], "row {r}");
        assert_eq!(direct, table.read_row_buffered(r as u64).unwrap(), "row {r}");
        // The values: low nibble first, one scale for 16 values, both products in f32, one rounding to BF16.
        let got = table.dequantize(&direct);
        for (i, &g) in got.iter().enumerate() {
            let c = code(r, i / 2) >> (4 * (i % 2)) & 15;
            let mag = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize];
            let v = if c & 8 != 0 { -mag } else { mag };
            let want = dgx_ple::table::f32_to_bf16_rne(v * (dgx_ple::fp8_e4m3fn_to_f32(scale(r, i / 16)) * SCALE2));
            assert_eq!(g, want, "row {r} value {i}");
        }
    }
    assert!(straddling > 0, "no row straddled two pages");
    let last = table.direct_span(total as u64 - 1).unwrap();
    assert!(last.start + last.len as u64 > file.len() as u64, "the last row's page is short");
    assert!(table.direct_span(total as u64).is_err(), "a row past the end is refused");

    // A file of the wrong length is refused with the command that builds it.
    std::fs::write(&rows, &file[..file.len() - 1]).unwrap();
    let e = PleTable::open(&index).err().expect("a short file must be refused").to_string();
    assert!(e.contains("ple_repack_nvfp4.py"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}
