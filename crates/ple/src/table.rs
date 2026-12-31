//! Single-row reads from the PLE table.
//!
//! In nvidia/Qwen3.8-Flash-Next-NVFP4 the table is 128 FP8 tensors `shard_i`
//! of [2,500,012 × 160] in the checkpoint's shard files; global row r lives in
//! shard r / rows_per_shard. A row read is one `O_DIRECT` pread of the 4 KiB-
//! aligned span holding the row's 160 bytes (8 KiB when the row straddles a
//! page boundary), bypassing the page cache.
//!
//! The Qwen4 build (`DGX_MODEL=qwen4`) reads RedHatAI's BF16 table the same way:
//! 128 tensors `shard_i` of [1,250,028 × 128] BF16, so a row is 128 values = 256
//! bytes ([`RowFormat::Bf16`], no scale, no repack). Each build reads one layout
//! and refuses the others ([`PleTable::open`]).
//!
//! nvidia/Qwen3.8-Flash-Next-FP4-Local stores the table as NVFP4, codes and
//! scales in separate tensors. The engine reads it from a row file built once
//! by `tools/ple_repack_nvfp4.py` (96-byte rows: 80 code bytes, 10 E4M3
//! scales, 6 zero bytes; [`RowFormat::Nvfp4`]), at `$DGX_PLE_ROWS` or
//! `~/.cache/dgxer/ple-<revision prefix>-nvfp4.rows`, so a row is still one
//! read. Reads still copy 160 bytes per row into the row cache; the file ends
//! with 64 zero bytes so the last row's copy stays inside it.
//! nvidia/Qwen4-35B-A3B-FP4-Local does the same with 128 values a row: 80-byte
//! rows (64 code bytes, 8 scales, 8 zero bytes), copied into 80-byte slots.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;

use dgx_model::{CheckpointIndex, Component};
use dgx_model::index::IndexError;

/// The largest row this build reads, in bytes: 160 for Qwen3.8 (FP8), 256 for Qwen4 (BF16; its FP8 rows are 128).
/// `dgx_shapes::PLE_ROW_BYTES`, so the kernels' PLE_ROW_BYTES. It sizes buffers and arrays; the bytes a row really
/// takes in a table, in the row cache and in the gather kernel's e8 are [`RowFormat::slot_bytes`].
pub const ROW_BYTES: usize = dgx_shapes::PLE_ROW_BYTES;
/// Code bytes of one NVFP4 row: two E2M1 codes a byte (80 at Qwen3.8, 64 at Qwen4).
pub const NV_CODES: usize = dgx_shapes::PLE_HEAD / 2;
/// Scale bytes of one NVFP4 row: one E4M3 scale per 16 values (10 at Qwen3.8, 8 at Qwen4).
pub const NV_SCALES: usize = dgx_shapes::PLE_HEAD / 16;
/// Bytes per row in the NVFP4 row file: codes, scales, then zero bytes up to a multiple of 16 (96 at Qwen3.8, 80 at
/// Qwen4), so that the gather kernels read whole 16-byte words. Qwen3.8 copies its rows into 160-byte cache slots.
pub const NV_ROW_BYTES: usize = (NV_CODES + NV_SCALES).next_multiple_of(16);
const _: () = assert!(dgx_shapes::IS_MUSE || NV_ROW_BYTES == if dgx_shapes::IS_QWEN4 { 80 } else { 96 }, "NVFP4 PLE row bytes per model");
/// O_DIRECT alignment for offset, length and buffer address.
pub const DIRECT_ALIGN: usize = 4096;
// A row must fit in the two pages `DirectBuf` holds, wherever it starts. (256 divides 4096, but a shard's
// first row sits at an arbitrary 8-byte offset in its file, so a row may still straddle a page.)
const _: () = assert!(ROW_BYTES <= DIRECT_ALIGN, "a PLE row must span at most two O_DIRECT pages");
const _: () = assert!(crate::hash::NUM_HEADS == dgx_shapes::NGRAM_HEADS, "the hasher's heads are the shapes' n-gram heads");
const _: () = assert!(dgx_shapes::IS_MUSE || ROW_BYTES == if dgx_shapes::IS_QWEN4 { 256 } else { 160 }, "PLE row bytes per model");

const SHARD_PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";

#[derive(Debug, thiserror::Error)]
pub enum TableError {
    #[error(transparent)]
    Index(#[from] IndexError),
    #[error("{0}: {1}")]
    Io(PathBuf, io::Error),
    #[error("PLE table layout: {0}")]
    Layout(String),
    #[error("row {0} is outside the table's {1} rows")]
    OutOfRange(u64, u64),
}

#[derive(Debug, Clone, Copy)]
struct ShardLoc {
    file: usize,
    /// Absolute file offset of the shard's row 0.
    offset: u64,
}

/// Where one row's O_DIRECT read goes: `len` (4 or 8 KiB) bytes from file
/// `file` at the aligned offset `start`; the row starts `in_page` bytes in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectSpan {
    pub file: usize,
    pub start: u64,
    pub len: u32,
    pub in_page: u32,
}

/// A 4096-byte-aligned buffer for O_DIRECT reads of up to two pages.
pub struct DirectBuf {
    ptr: *mut u8,
}

impl DirectBuf {
    pub const LEN: usize = 2 * DIRECT_ALIGN;
    const LAYOUT: Layout = match Layout::from_size_align(Self::LEN, DIRECT_ALIGN) {
        Ok(l) => l,
        Err(_) => panic!(),
    };

    pub fn new() -> Self {
        // SAFETY: LAYOUT has non-zero size.
        let ptr = unsafe { alloc_zeroed(Self::LAYOUT) };
        assert!(!ptr.is_null(), "out of memory");
        Self { ptr }
    }
}

impl Default for DirectBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for DirectBuf {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with the same layout.
        unsafe { dealloc(self.ptr, Self::LAYOUT) };
    }
}

/// How the table's rows are stored and dequantised.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RowFormat {
    /// `PLE_HEAD` FP8 E4M3 values (160 at Qwen3.8, 128 at Qwen4, one byte each). The PLE dequant rule:
    /// value = bf16_rne(f32(e4m3) * scale), the product in FP32 rounded once to BF16. The scale must be exactly
    /// representable in BF16 (the table refuses it otherwise), so the rule equals bf16(bf16(fp8) * bf16(scale)) bit
    /// for bit (E4M3 values are exact in BF16 and the FP32 product is exact).
    /// `scale_bf16` is the table's global scale as BF16 bits (a checkpoint's F32 scale, narrowed exactly).
    Fp8 { scale_bf16: u16 },
    /// `PLE_HEAD` NVFP4 values in [`NV_ROW_BYTES`] bytes (160 in 96 at Qwen3.8, 128 in 80 at Qwen4):
    /// E2M1 codes (low nibble first), one E4M3 scale per 16 values, then padding; a value is
    /// bf16(e2m1 * (e4m3 * scale2)) with both products in FP32.
    Nvfp4 { scale2: f32 },
    /// Qwen4: `PLE_HEAD` (128) BF16 values in 256 bytes, little-endian, stored as they are: no scale and
    /// no quantisation. A value is the stored bit pattern.
    Bf16,
}

impl RowFormat {
    /// Bytes of one row as stored in the table and as a row-cache slot and the gather kernel hold it. The Qwen4 build
    /// serves three formats at different sizes (NVFP4 80, FP8 128, BF16 256), so this is the format's real stride;
    /// [`ROW_BYTES`] is the largest of them, for array sizes. Qwen3.8's NVFP4 rows sit in 160-byte slots.
    pub const fn slot_bytes(self) -> usize {
        match self {
            RowFormat::Fp8 { .. } => dgx_shapes::PLE_HEAD,
            RowFormat::Bf16 => 2 * dgx_shapes::PLE_HEAD,
            RowFormat::Nvfp4 { .. } => {
                if dgx_shapes::IS_QWEN4 {
                    NV_ROW_BYTES
                } else {
                    ROW_BYTES
                }
            }
        }
    }
}

/// Reads a table scale tensor's bytes: one BF16 (2 bytes) or one F32 (4 bytes, as the NVIDIA Qwen4 checkpoint stores
/// it). Returns the BF16 bits. An F32 scale must be exactly representable in BF16 (the PLE dequant rule's premise);
/// anything else is refused, naming the value.
pub fn parse_table_scale(raw: &[u8]) -> Result<u16, TableError> {
    match raw {
        &[a, b] => Ok(u16::from_le_bytes([a, b])),
        &[a, b, c, d] => {
            let bits = u32::from_le_bytes([a, b, c, d]);
            let v = f32::from_bits(bits);
            if !v.is_finite() || bits & 0xFFFF != 0 {
                return Err(TableError::Layout(format!(
                    "weight_scale {v} (F32 0x{bits:08x}) is not exactly representable in BF16; the PLE dequant rule needs a BF16-exact scale"
                )));
            }
            Ok((bits >> 16) as u16)
        }
        _ => Err(TableError::Layout(format!("weight_scale is {} bytes, expected one BF16 or one F32", raw.len()))),
    }
}

/// The PLE table's location plus open file handles.
pub struct PleTable {
    paths: Vec<PathBuf>,
    direct: Vec<File>,
    buffered: Vec<File>,
    shards: Vec<ShardLoc>,
    rows_per_shard: u64,
    num_rows: u64,
    /// Bytes from one row to the next in its file.
    row_stride: u64,
    pub format: RowFormat,
}

impl PleTable {
    pub fn open(idx: &CheckpointIndex) -> Result<Self, TableError> {
        let mut shard_entries: Vec<_> = idx.tensors.iter().filter(|t| t.component() == Component::PleTable).collect();
        // Qwen3.8's shards are `shard_i.weight` only. In the Qwen4 build a bare `shard_i` also parses (the
        // checkpoint's tensor naming is unconfirmed). NVFP4 tables also list `shard_i.weight_scale`, which is
        // not a number and is dropped.
        let shard_no = |name: &str| -> Option<usize> {
            let rest = name.strip_prefix(SHARD_PREFIX)?.strip_prefix("shard_")?;
            match rest.strip_suffix(".weight") {
                Some(n) => n.parse().ok(),
                None if dgx_shapes::PLE_BF16 => rest.parse().ok(),
                None => None,
            }
        };
        shard_entries.retain(|t| shard_no(&t.name).is_some());
        shard_entries.sort_by_key(|t| shard_no(&t.name));
        if shard_entries.is_empty() {
            return Err(TableError::Layout("no PLE shards in the checkpoint".into()));
        }
        if shard_entries[0].dtype == safetensors::Dtype::U8 {
            return Self::open_nvfp4(idx, &shard_entries);
        }
        // The row layout is chosen by the shard dtype: FP8 [rows][PLE_HEAD] (both builds) or, in the Qwen4 build only,
        // BF16 [rows][PLE_HEAD]. A table of a dtype this build cannot read is refused by name.
        let want_dtype = match shard_entries[0].dtype {
            safetensors::Dtype::F8_E4M3 => safetensors::Dtype::F8_E4M3,
            safetensors::Dtype::BF16 if dgx_shapes::PLE_BF16 => safetensors::Dtype::BF16,
            _ if dgx_shapes::PLE_BF16 => {
                return Err(TableError::Layout(format!(
                    "{} is {:?}: the {} build reads only BF16, F8_E4M3 or NVFP4 (U8) PLE rows",
                    shard_entries[0].name,
                    shard_entries[0].dtype,
                    dgx_shapes::MODEL
                )));
            }
            _ => safetensors::Dtype::F8_E4M3, // the shard loop below refuses it by name
        };
        let rows_per_shard = shard_entries[0].shape[0] as u64;
        let mut paths: Vec<PathBuf> = Vec::new();
        let mut file_of: HashMap<PathBuf, usize> = HashMap::new();
        let mut shards = Vec::with_capacity(shard_entries.len());
        let mut num_rows = 0;
        for (i, t) in shard_entries.iter().enumerate() {
            // A shard is [rows][PLE_HEAD] values of `want_dtype` (160 FP8 bytes, or 128 BF16 values = 256 bytes).
            // The dtype is checked first so that a table of the other model's format is refused by name.
            if t.dtype != want_dtype {
                return Err(TableError::Layout(format!(
                    "{} is {:?}, not {:?}: the {} build reads only {:?} PLE rows",
                    t.name,
                    t.dtype,
                    want_dtype,
                    dgx_shapes::MODEL,
                    want_dtype
                )));
            }
            if shard_no(&t.name) != Some(i) || t.shape.len() != 2 || t.shape[1] != dgx_shapes::PLE_HEAD {
                return Err(TableError::Layout(format!(
                    "unexpected tensor {} {:?}: the {} build reads [rows][{}]",
                    t.name,
                    t.shape,
                    dgx_shapes::MODEL,
                    dgx_shapes::PLE_HEAD
                )));
            }
            let is_last = i + 1 == shard_entries.len();
            if t.shape[0] as u64 != rows_per_shard && !is_last {
                return Err(TableError::Layout(format!("{} has {} rows, not {rows_per_shard}", t.name, t.shape[0])));
            }
            num_rows += t.shape[0] as u64;
            let path = idx.shard_path(t).to_path_buf();
            let file = *file_of.entry(path.clone()).or_insert_with(|| {
                paths.push(path);
                paths.len() - 1
            });
            shards.push(ShardLoc { file, offset: t.offset });
        }
        let open = |p: &PathBuf, direct: bool| {
            let mut o = OpenOptions::new();
            o.read(true);
            if direct {
                o.custom_flags(libc::O_DIRECT);
            }
            o.open(p).map_err(|e| TableError::Io(p.clone(), e))
        };
        let direct = paths.iter().map(|p| open(p, true)).collect::<Result<_, _>>()?;
        let buffered = paths.iter().map(|p| open(p, false)).collect::<Result<_, _>>()?;

        let format = if want_dtype == safetensors::Dtype::BF16 {
            RowFormat::Bf16
        } else {
            let scale = idx.read_small(&format!("{SHARD_PREFIX}weight_scale"))?;
            RowFormat::Fp8 { scale_bf16: parse_table_scale(&scale)? }
        };
        let row_stride = format.slot_bytes() as u64;
        Ok(Self { paths, direct, buffered, shards, rows_per_shard, num_rows, row_stride, format })
    }

    /// The NVFP4 table (`shard_i.weight` [rows][[`NV_CODES`]] U8 in the checkpoint) from
    /// its repacked row file, checked against the checkpoint and the file's
    /// JSON sidecar.
    fn open_nvfp4(idx: &CheckpointIndex, shards: &[&dgx_model::TensorEntry]) -> Result<Self, TableError> {
        let layout = |m: String| TableError::Layout(m);
        let rows_per_shard = shards[0].shape[0] as u64;
        let mut num_rows = 0;
        for t in shards {
            if t.shape.len() != 2 || t.shape[1] != NV_CODES {
                return Err(layout(format!(
                    "unexpected NVFP4 shard {} {:?}: the {} build reads [rows][{NV_CODES}]",
                    t.name,
                    t.shape,
                    dgx_shapes::MODEL
                )));
            }
            num_rows += t.shape[0] as u64;
        }
        let rev = idx.dir.file_name().map(|n| n.to_string_lossy().chars().take(8).collect::<String>()).unwrap_or_default();
        let path = match std::env::var_os("DGX_PLE_ROWS") {
            Some(p) => PathBuf::from(p),
            None => {
                let home = std::env::var_os("HOME").ok_or_else(|| layout("HOME is not set".into()))?;
                PathBuf::from(home).join(format!(".cache/dgxer/ple-{rev}-nvfp4.rows"))
            }
        };
        let hint = format!("build it with: nice -n19 ionice -c3 uv run --with numpy python3 tools/ple_repack_nvfp4.py {} {}", idx.dir.display(), path.display());
        let meta_path = PathBuf::from(format!("{}.json", path.display()));
        let meta = std::fs::read_to_string(&meta_path).map_err(|e| layout(format!("{}: {e}; {hint}", meta_path.display())))?;
        let meta: serde_json::Value = serde_json::from_str(&meta).map_err(|e| layout(format!("{}: {e}", meta_path.display())))?;
        let num = |k: &str| meta.get(k).and_then(|v| v.as_u64());
        if meta.get("format").and_then(|v| v.as_str()) != Some("nvfp4-ple-rows")
            || num("row_bytes") != Some(NV_ROW_BYTES as u64)
            || num("rows") != Some(num_rows)
            || num("rows_per_shard") != Some(rows_per_shard)
        {
            return Err(layout(format!("{} does not describe this checkpoint's {num_rows}-row NVFP4 table; {hint}", meta_path.display())));
        }
        // A reader copies a whole cache slot for each row, so zero bytes after the last row keep that copy in the file
        // (64 at Qwen3.8; none at Qwen4, whose slot is the row).
        let slot = RowFormat::Nvfp4 { scale2: 0.0 }.slot_bytes();
        let want_len = num_rows * NV_ROW_BYTES as u64 + (slot - NV_ROW_BYTES) as u64;
        let len = std::fs::metadata(&path).map_err(|e| TableError::Io(path.clone(), e))?.len();
        if len != want_len {
            return Err(layout(format!("{} is {len} bytes, expected {want_len}; {hint}", path.display())));
        }
        let s2 = idx.read_small(&format!("{SHARD_PREFIX}weight_scale_2"))?;
        if s2.len() != 4 {
            return Err(layout(format!("weight_scale_2 is {} bytes, expected one F32", s2.len())));
        }
        let scale2 = f32::from_le_bytes([s2[0], s2[1], s2[2], s2[3]]);
        if meta.get("weight_scale_2").and_then(|v| v.as_f64()).map(|v| v as f32) != Some(scale2) {
            return Err(layout(format!("{}: weight_scale_2 differs from the checkpoint's {scale2}", meta_path.display())));
        }
        let open = |direct: bool| {
            let mut o = OpenOptions::new();
            o.read(true);
            if direct {
                o.custom_flags(libc::O_DIRECT);
            }
            o.open(&path).map_err(|e| TableError::Io(path.clone(), e))
        };
        Ok(Self {
            direct: vec![open(true)?],
            buffered: vec![open(false)?],
            paths: vec![path.clone()],
            shards: vec![ShardLoc { file: 0, offset: 0 }],
            rows_per_shard: num_rows,
            num_rows,
            row_stride: NV_ROW_BYTES as u64,
            format: RowFormat::Nvfp4 { scale2 },
        })
    }

    pub fn num_rows(&self) -> u64 {
        self.num_rows
    }

    /// (file index, absolute byte offset) of a global row.
    fn locate(&self, row: u64) -> Result<(usize, u64), TableError> {
        if row >= self.num_rows {
            return Err(TableError::OutOfRange(row, self.num_rows));
        }
        let s = self.shards[(row / self.rows_per_shard) as usize];
        Ok((s.file, s.offset + (row % self.rows_per_shard) * self.row_stride))
    }

    /// The O_DIRECT read that fetches `row`: the 4 KiB-aligned span holding
    /// its [`RowFormat::slot_bytes`] bytes.
    pub fn direct_span(&self, row: u64) -> Result<DirectSpan, TableError> {
        let (file, off) = self.locate(row)?;
        let align = DIRECT_ALIGN as u64;
        let start = off & !(align - 1);
        let end = (off + self.format.slot_bytes() as u64).next_multiple_of(align);
        Ok(DirectSpan { file, start, len: (end - start) as u32, in_page: (off - start) as u32 })
    }

    /// The O_DIRECT descriptors, indexed by [`DirectSpan::file`]. They stay
    /// open as long as the table lives.
    pub fn direct_fds(&self) -> Vec<std::os::unix::io::RawFd> {
        self.direct.iter().map(|f| f.as_raw_fd()).collect()
    }

    /// Reads one row with a single O_DIRECT pread into `buf`. The row's [`RowFormat::slot_bytes`] bytes come first;
    /// the rest of the [`ROW_BYTES`] array (FP8 rows at Qwen4) is zero.
    pub fn read_row_direct(&self, row: u64, buf: &mut DirectBuf) -> Result<[u8; ROW_BYTES], TableError> {
        let slot = self.format.slot_bytes();
        let DirectSpan { file: fi, start, len, in_page } = self.direct_span(row)?;
        let len = len as usize;
        debug_assert!(len <= DirectBuf::LEN);
        // SAFETY: buf.ptr is a live, DIRECT_ALIGN-aligned allocation of LEN >= len bytes.
        let n = unsafe { libc::pread(self.direct[fi].as_raw_fd(), buf.ptr.cast(), len, start as libc::off_t) };
        if n < 0 {
            return Err(TableError::Io(self.paths[fi].clone(), io::Error::last_os_error()));
        }
        // The last page of a file may be short; the row must still be inside what was read.
        let in_page = in_page as usize;
        if (n as usize) < in_page + slot {
            return Err(TableError::Io(
                self.paths[fi].clone(),
                io::Error::new(io::ErrorKind::UnexpectedEof, format!("short O_DIRECT read: {n} of {len} bytes")),
            ));
        }
        let mut row_bytes = [0u8; ROW_BYTES];
        // SAFETY: in_page + slot <= n <= LEN bytes were just written, and slot <= ROW_BYTES.
        unsafe { std::ptr::copy_nonoverlapping(buf.ptr.add(in_page), row_bytes.as_mut_ptr(), slot) };
        Ok(row_bytes)
    }

    /// Reads one row through the page cache. For tests and tools only. Same layout as [`read_row_direct`](Self::read_row_direct).
    pub fn read_row_buffered(&self, row: u64) -> Result<[u8; ROW_BYTES], TableError> {
        let (fi, off) = self.locate(row)?;
        let mut b = [0u8; ROW_BYTES];
        self.buffered[fi].read_exact_at(&mut b[..self.format.slot_bytes()], off).map_err(|e| TableError::Io(self.paths[fi].clone(), e))?;
        Ok(b)
    }

    /// Dequantises a row (as read: [`ROW_BYTES`] bytes) per [`RowFormat`].
    /// Returns the row's `PLE_HEAD` values (160 at Qwen3.8, 128 at Qwen4) as BF16 bit patterns.
    pub fn dequantize(&self, raw: &[u8; ROW_BYTES]) -> [u16; dgx_shapes::PLE_HEAD] {
        match self.format {
            RowFormat::Fp8 { scale_bf16 } => {
                let scale = bf16_to_f32(scale_bf16);
                // The PLE dequant rule: bf16_rne(f32(e4m3) * scale). FP8 E4M3 has 4 significant bits and the
                // BF16-exact scale 8, so the f32 product is exact and the only rounding is the final one to BF16;
                // the same bits as bf16(bf16(fp8) * bf16(scale)). The kernels apply this rule in registers.
                std::array::from_fn(|i| f32_to_bf16_rne(fp8_e4m3fn_to_f32(raw[i]) * scale))
            }
            RowFormat::Nvfp4 { scale2 } => std::array::from_fn(|i| {
                let code = (raw[i / 2] >> (4 * (i % 2))) & 15;
                let sc = fp8_e4m3fn_to_f32(raw[NV_CODES + i / 16]) * scale2;
                f32_to_bf16_rne(e2m1_to_f32(code) * sc)
            }),
            // BF16 rows are the values themselves (little-endian pairs); a plain conversion, no rounding.
            RowFormat::Bf16 => std::array::from_fn(|i| u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])),
        }
    }
}

/// FP8 E4M3FN (no infinities; S.1111.111 is NaN) to f32. Exact.
pub fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 0x7) as f32;
    if e == 0xF && b & 0x7 == 0x7 {
        return f32::NAN;
    }
    let mag = if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
    sign * mag
}

/// E2M1 (FP4) code, bits 0-3, to f32. Exact.
pub fn e2m1_to_f32(c: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let m = MAG[(c & 7) as usize];
    if c & 8 != 0 { -m } else { m }
}

pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// f32 to BF16 with round-to-nearest-even; NaN stays a quiet NaN.
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_decode_known_values() {
        assert_eq!(fp8_e4m3fn_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3fn_to_f32(0xB8), -1.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x7E), 448.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x01), 2f32.powi(-9));
        assert_eq!(fp8_e4m3fn_to_f32(0x08), 2f32.powi(-6));
        assert!(fp8_e4m3fn_to_f32(0x7F).is_nan() && fp8_e4m3fn_to_f32(0xFF).is_nan());
    }

    #[test]
    fn bf16_rounding_is_nearest_even() {
        assert_eq!(f32_to_bf16_rne(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F80_8000)), 0x3F80); // tie, even stays
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F81_8000)), 0x3F82); // tie, odd rounds up
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F80_8001)), 0x3F81);
    }
}
