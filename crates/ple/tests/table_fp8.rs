//! `PleTable::open` on small synthetic checkpoints: the row format chosen by the shard dtype, the table scale read as
//! BF16 or F32 (F32 only when exactly BF16), and the PLE dequant rule
//!   value = bf16_rne(f32(e4m3) * scale)
//! on every E4M3 code. CPU only: no CUDA context, no real checkpoint.
//!
//! The synthetic checkpoint sits under CARGO_TARGET_TMPDIR (a disk file system: `PleTable::open` opens its files with
//! O_DIRECT, which tmpfs refuses).

use std::path::{Path, PathBuf};

use dgx_model::CheckpointIndex;
use dgx_ple::table::{DirectBuf, bf16_to_f32, f32_to_bf16_rne, fp8_e4m3fn_to_f32, parse_table_scale};
use dgx_ple::{PleTable, ROW_BYTES, RowFormat};

const PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
const HEAD: usize = dgx_shapes::PLE_HEAD;
/// Rows of shard 0 and of shard 1 (the last shard may be shorter).
const ROWS: [usize; 2] = [5, 3];
/// The NVIDIA Qwen4 table scale: 0x3ba80000 as F32 = 21/4096, exact in BF16 (0x3ba8).
const SCALE: f32 = 21.0 / 4096.0;

struct Tensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

/// Row `r` (global) byte `j`: every byte value occurs, so a dequantised table covers all 256 E4M3 codes.
fn byte(r: usize, j: usize) -> u8 {
    ((r * HEAD + j) % 256) as u8
}

fn shard_rows(first: usize, n: usize, bf16: bool) -> Vec<u8> {
    let mut v = Vec::new();
    for r in first..first + n {
        for j in 0..HEAD {
            if bf16 {
                // BF16 values: the byte pattern as the low byte, 0x3f as the high byte (finite, in [0.5, 2)).
                v.extend_from_slice(&[byte(r, j), 0x3f]);
            } else {
                v.push(byte(r, j));
            }
        }
    }
    v
}

fn write_checkpoint(dir: &Path, shard_dtype: &'static str, scale: Option<(&'static str, Vec<u8>)>) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let bf16 = shard_dtype == "BF16";
    let mut tensors = vec![
        Tensor { name: format!("{PREFIX}shard_0.weight"), dtype: shard_dtype, shape: vec![ROWS[0], HEAD], data: shard_rows(0, ROWS[0], bf16) },
        Tensor { name: format!("{PREFIX}shard_1.weight"), dtype: shard_dtype, shape: vec![ROWS[1], HEAD], data: shard_rows(ROWS[0], ROWS[1], bf16) },
    ];
    if let Some((dtype, data)) = scale {
        tensors.push(Tensor { name: format!("{PREFIX}weight_scale"), dtype, shape: vec![1], data });
    }
    let mut header = String::from("{");
    let mut cursor = 0;
    for (i, t) in tensors.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        let shape: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
        header.push_str(&format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            t.name,
            t.dtype,
            shape.join(","),
            cursor,
            cursor + t.data.len()
        ));
        cursor += t.data.len();
    }
    header.push('}');
    let mut file = Vec::new();
    file.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file.extend_from_slice(header.as_bytes());
    for t in &tensors {
        file.extend_from_slice(&t.data);
    }
    std::fs::write(dir.join("model-00001-of-00001.safetensors"), file).unwrap();
}

fn dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("ple-table-{name}-{}", dgx_shapes::MODEL))
}

fn open(dir: &Path) -> Result<PleTable, String> {
    let idx = CheckpointIndex::open(dir).map_err(|e| e.to_string())?;
    PleTable::open(&idx).map_err(|e| e.to_string())
}

fn f32_scale(bits: u32) -> Option<(&'static str, Vec<u8>)> {
    Some(("F32", bits.to_le_bytes().to_vec()))
}

#[test]
fn fp8_table_with_f32_scale_opens() {
    let d = dir("fp8-f32");
    write_checkpoint(&d, "F8_E4M3", f32_scale(SCALE.to_bits()));
    let t = open(&d).unwrap();
    assert_eq!(t.format, RowFormat::Fp8 { scale_bf16: 0x3ba8 });
    assert_eq!(bf16_to_f32(0x3ba8), SCALE);
    // FP8 rows are one byte a value: the slot is PLE_HEAD bytes (128 at Qwen4), not the BF16 row size.
    assert_eq!(t.format.slot_bytes(), HEAD);
    assert_eq!(t.num_rows(), (ROWS[0] + ROWS[1]) as u64);
    let mut buf = DirectBuf::new();
    for r in 0..t.num_rows() {
        let want: Vec<u8> = (0..HEAD).map(|j| byte(r as usize, j)).collect();
        let b = t.read_row_buffered(r).unwrap();
        assert_eq!(&b[..HEAD], &want[..], "row {r}");
        assert!(b[HEAD..].iter().all(|&x| x == 0), "row {r}: bytes past the row are zero");
        match t.read_row_direct(r, &mut buf) {
            Ok(d) => assert_eq!(d, b, "row {r}: direct = buffered"),
            // A file system without O_DIRECT reads (the open succeeded, the read may not): not what this test checks.
            Err(e) => eprintln!("row {r}: O_DIRECT read skipped: {e}"),
        }
    }
    // The span is the aligned pages holding the row's slot bytes.
    let s = t.direct_span(0).unwrap();
    assert!(s.in_page as usize + HEAD <= s.len as usize);
}

#[test]
fn fp8_table_with_bf16_scale_still_opens() {
    let d = dir("fp8-bf16");
    write_checkpoint(&d, "F8_E4M3", Some(("BF16", 0x3ba8u16.to_le_bytes().to_vec())));
    let t = open(&d).unwrap();
    assert_eq!(t.format, RowFormat::Fp8 { scale_bf16: 0x3ba8 });
}

#[test]
fn f32_scale_that_bf16_cannot_hold_is_refused_naming_the_value() {
    let bits = SCALE.to_bits() | 1; // one F32 ulp above 21/4096: needs 24 significant bits
    let v = f32::from_bits(bits);
    let d = dir("fp8-inexact");
    write_checkpoint(&d, "F8_E4M3", f32_scale(bits));
    let e = open(&d).err().expect("an F32 scale that is not BF16-exact must be refused");
    assert!(e.contains(&v.to_string()), "the error names the value {v}: {e}");
    assert!(e.contains("weight_scale") && e.contains("BF16"), "{e}");
    // parse_table_scale directly: NaN, infinity and a wrong width are refused too.
    assert!(parse_table_scale(&f32::NAN.to_bits().to_le_bytes()).is_err());
    assert!(parse_table_scale(&f32::INFINITY.to_bits().to_le_bytes()).is_err());
    assert!(parse_table_scale(&[0, 1, 2]).is_err());
    assert_eq!(parse_table_scale(&SCALE.to_bits().to_le_bytes()).unwrap(), 0x3ba8);
    assert_eq!(parse_table_scale(&0x3ba8u16.to_le_bytes()).unwrap(), 0x3ba8);
}

#[test]
fn bf16_table_follows_the_build() {
    let d = dir("bf16");
    write_checkpoint(&d, "BF16", None);
    let r = open(&d);
    if dgx_shapes::PLE_BF16 {
        // Qwen4: BF16 rows, no scale, 256-byte slots.
        let t = r.unwrap();
        assert_eq!(t.format, RowFormat::Bf16);
        assert_eq!(t.format.slot_bytes(), 2 * HEAD);
        assert_eq!(t.format.slot_bytes(), ROW_BYTES);
        let b = t.read_row_buffered(1).unwrap();
        assert_eq!(&b[..2], &[byte(1, 0), 0x3f]);
        assert_eq!(t.dequantize(&b)[0], u16::from_le_bytes([byte(1, 0), 0x3f]));
    } else {
        // Qwen3.8 reads FP8 rows only and says so.
        let e = r.err().expect("a BF16 table is refused at Qwen3.8");
        assert!(e.contains("F8_E4M3") && e.contains("BF16"), "{e}");
    }
}

#[test]
fn mixed_or_unknown_shard_dtype_is_refused() {
    let d = dir("u8");
    write_checkpoint(&d, "I8", None);
    let e = open(&d).err().expect("an I8 table is refused");
    assert!(e.contains("I8"), "{e}");
}

/// The PLE dequant rule on all 256 E4M3 codes (the synthetic table's bytes cover every value) with the table scale
/// 21/4096: dequantize == bf16_rne(f32(e4m3) * scale) == bf16(bf16(e4m3) * bf16(scale)), bit for bit (NaN codes: both NaN).
#[test]
fn dequantize_applies_the_rule_on_every_e4m3_code() {
    let d = dir("rule");
    write_checkpoint(&d, "F8_E4M3", f32_scale(SCALE.to_bits()));
    let t = open(&d).unwrap();
    let scale_bf16 = 0x3ba8u16;
    let mut seen = [false; 256];
    for r in 0..t.num_rows() {
        let raw = t.read_row_buffered(r).unwrap();
        let got = t.dequantize(&raw);
        for j in 0..HEAD {
            let code = raw[j];
            seen[code as usize] = true;
            let v = fp8_e4m3fn_to_f32(code);
            // The rule: one FP32 product, rounded once to BF16.
            let rule = f32_to_bf16_rne(v * SCALE);
            // The Qwen3.8 host rule: both factors rounded to BF16 first (exact for E4M3 and for this scale).
            let b = bf16_to_f32(f32_to_bf16_rne(v));
            if !v.is_nan() {
                assert_eq!(b, v, "an E4M3 value is exact in BF16 (code {code:#04x})");
            }
            let old = f32_to_bf16_rne(b * bf16_to_f32(scale_bf16));
            if v.is_nan() {
                assert!(bf16_to_f32(got[j]).is_nan() && bf16_to_f32(rule).is_nan() && bf16_to_f32(old).is_nan(), "code {code:#04x}");
            } else {
                assert_eq!(got[j], rule, "code {code:#04x}: dequantize vs the rule");
                assert_eq!(rule, old, "code {code:#04x}: the rule vs bf16(bf16(fp8) * bf16(scale))");
            }
        }
    }
    assert!(seen.iter().all(|&s| s), "the synthetic table covers all 256 codes");
    // Known values: 1.0 -> bf16(21/4096), 0 -> +0, -1.0 -> -bf16(21/4096), 448 (0x7e) -> 448 * 21/4096 = 2.296875 (exact).
    let mut raw = [0u8; ROW_BYTES];
    raw[..4].copy_from_slice(&[0x38, 0x00, 0xb8, 0x7e]);
    let got = t.dequantize(&raw);
    assert_eq!(got[0], 0x3ba8);
    assert_eq!(got[1], 0x0000);
    assert_eq!(got[2], 0xbba8);
    assert_eq!(bf16_to_f32(got[3]), 2.296875);
}
