//! `pack_verify`: a CPU check that a packed weight file written from the NVIDIA ModelOpt checkpoint is lossless where
//! it must be. No CUDA context is created and no kernel runs.
//!
//! ```text
//! DGX_CHECKPOINT=<nvidia snapshot> target-qwen4/release/examples/pack_verify PACK.dgxw[.partial] \
//!     [--layers 0,20,36] [--experts 0,1,127,255] [--mtp-experts 0,255] [--dense]
//! ```
//!
//! **Check 1, routed experts, bit for bit.** For each sampled layer and expert it inverts the T4 tile layout of
//! `L{l}.moe.experts` (`moe_pack_nvfp4`, kernels/moe.cu) and compares the FP4 code bytes and the E4M3 block-scale
//! bytes of `gate_proj`, `up_proj` and `down_proj` with the checkpoint's `weight` (U8) and `weight_scale`
//! (F8_E4M3), and the f32 bits in `L{l}.moe.scale2` with `weight_scale_2` (F32, stored as it is for ModelOpt).
//! One line per (layer, expert, projection).
//!
//! **Check 2, MTP fused experts, within the quantization bound.** `mtp.L0.moe.experts` holds each expert in the shared
//! expert's T8 layout: FP8 E4M3 codes with one f32 scale per 128 x 128 block, made from BF16 (`moe_fp8_block_scales`
//! then `moe_pack_fp8`). That is lossy by design, so this inverts the tiles, dequantizes (`code * scale`) and requires,
//! element by element,
//!
//! ```text
//! |dequant - source| <= scale * halfulp_e4m3(|source| / scale) * (1 + 1e-4)
//! ```
//!
//! where `halfulp_e4m3(x)` is half the spacing of E4M3 values at `x`: 2^-10 below 2^-6, 2^(floor(log2 x) - 4) above,
//! capped at 16 (the top binade, spacing 32). The `1e-4` covers the f32 rounding of `source / scale` and of
//! `code * scale`. The source of gate is rows 0..INTER of `gate_up_proj[e]`, of up rows INTER..2 INTER, of down
//! `down_proj[e]`. To prove the split order, the dequantized gate is also compared with the source up rows and the
//! dequantized up with the source gate rows: that error must exceed 3 times the matrix's largest bound.
//! A checkpoint whose MTP experts are NVFP4 (nvidia/Qwen4-35B-A3B-FP4-Local) packs them as routed experts, and check 1
//! runs on them instead.
//!
//! **Check 3, MXFP8 dense weights, code for code.** The packer expands an MXFP8 weight (E4M3 with one power-of-two scale
//! per 32 inputs) to BF16 and packs it as FP8 with one power-of-two scale per 128 x 128 block. This computes the same
//! codes and block scales on the CPU from the checkpoint and compares every element of the sampled layers' attention
//! and shared-expert entries (strip layout and T8 tiles) and of `lm_head`. It also counts the elements whose packed
//! value differs from the checkpoint's, which happens only where a value falls into the FP8 subnormal range.
//!
//! **Check 4, the draft head.** `mtp.draft_head` is NVFP4 made from the draft vocabulary's `lm_head` rows. The global
//! scale and every block scale must equal the CPU's, and every code must be a nearest E2M1 value of its source.
//! Checks 3 and 4 run with `--dense`.
//!
//! Exit status: 0 on PASS, 1 on any mismatch, 2 on a usage or read error.

use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::Path;

use dgx_loader::dgxw::{HEADER_BYTES, decode_header, region_offsets};
use dgx_loader::Manifest;
use dgx_model::{CheckpointIndex, default_checkpoint_dir};
use dgx_moe::{A_UNITS, B_UNITS, EXPERT_BYTES, EXPERT_GU_BYTES, HIDDEN, INTER, SHARED_BYTES, SHARED_GU_BYTES};

const LM: &str = "model.language_model.";
const MTP: &str = "mtp.layers.0.mlp.experts.";
pub const T4_U4: usize = 144; // 128 code uint4 + 16 scale uint4 per 32-row x 128-K tile (MOE_T4_U4)
pub const T8_U4: usize = 129; // 128 code uint4 + 1 scale uint4 per 32-row x 64-K tile (MOE_T8_U4)
const P: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7]; // the nibble permutation of moe_pack_nvfp4
const _: () = assert!(EXPERT_GU_BYTES == A_UNITS * (HIDDEN / 128) * T4_U4 * 16);
const _: () = assert!(EXPERT_BYTES == EXPERT_GU_BYTES + B_UNITS * (INTER / 128) * T4_U4 * 16);
const _: () = assert!(SHARED_GU_BYTES == A_UNITS * (HIDDEN / 64) * T8_U4 * 16);
const _: () = assert!(SHARED_BYTES == SHARED_GU_BYTES + B_UNITS * (INTER / 64) * T8_U4 * 16);

// ---- the inverse of moe_pack_nvfp4 (T4) -------------------------------------------------------------------------

/// Tile row `r` of slice `s`: (matrix 0 = lo or 1 = hi, source row). With `hi` (gate-up) rows 0..16 come from
/// `lo` = gate and 16..32 from `hi` = up, both rows 16s..16s+16; without it rows 32s..32s+32 of the one matrix.
fn src_row(hi: bool, s: usize, r: usize) -> (usize, usize) {
    if hi { (r / 16, 16 * s + (r & 15)) } else { (0, 32 * s + r) }
}

/// Inverts `moe_pack_nvfp4`: `tiles` of `n_slices` slices of input width `k`; returns each matrix's codes
/// `[rows][k/2]` and E4M3 scales `[rows][k/16]`. Every output byte is written by exactly one tile byte, so a
/// byte the tiles do not carry would stay 0 and show up as a mismatch.
#[allow(clippy::type_complexity)]
pub fn unpack_t4(tiles: &[u8], hi: bool, n_slices: usize, k: usize) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let (kt4, mats) = (k / 128, if hi { 2 } else { 1 });
    let rows = if hi { 16 * n_slices } else { 32 * n_slices };
    assert_eq!(tiles.len(), n_slices * kt4 * T4_U4 * 16);
    let mut w = vec![vec![0u8; rows * k / 2]; mats];
    let mut sc = vec![vec![0u8; rows * k / 16]; mats];
    let word = |i: usize, x: usize| u32::from_le_bytes(tiles[i * 16 + 4 * x..i * 16 + 4 * x + 4].try_into().unwrap());
    for i in 0..n_slices * kt4 * T4_U4 {
        let (idx, tile) = (i % T4_U4, i / T4_U4);
        let (kt, s) = (tile % kt4, tile / kt4);
        if idx < 128 {
            let (q, l) = (idx / 32, idx % 32);
            let (g, t) = (l >> 2, l & 3);
            for j in 0..4 {
                let (m, row) = src_row(hi, s, 8 * j + g);
                let o = word(i, j);
                let mut v = 0u32;
                for (e, &pe) in P.iter().enumerate() {
                    v |= ((o >> (4 * pe)) & 0xF) << (4 * e);
                }
                let at = row * (k / 2) + (kt * 128 + 32 * q + 8 * t) / 2;
                w[m][at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
        } else {
            let (m_, h) = (idx - 128, (idx - 128) & 1);
            let g = m_ >> 1;
            for q in 0..4 {
                let o = word(i, q);
                for j in 0..4 {
                    let (m, row) = src_row(hi, s, 8 * j + g);
                    sc[m][row * (k / 16) + kt * 8 + 2 * q + h] = (o >> (8 * j)) as u8;
                }
            }
        }
    }
    (w, sc)
}

/// The checkpoint side of one routed expert: per projection (gate, up, down) the codes, the scales and the
/// `weight_scale_2` bits.
pub struct ExpertSrc {
    pub codes: [Vec<u8>; 3],
    pub scales: [Vec<u8>; 3],
    pub scale2: [[u8; 4]; 3],
}

pub const PROJ: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

/// Outcome of one projection: first differing byte offset (within that projection's codes or scales) or `None`.
#[derive(Debug, PartialEq, Eq)]
pub struct ProjCheck {
    pub code_diff: Option<usize>,
    pub scale_diff: Option<usize>,
    pub scale2_ok: bool,
    pub code_bytes: usize,
    pub scale_bytes: usize,
}

impl ProjCheck {
    pub fn pass(&self) -> bool {
        self.code_diff.is_none() && self.scale_diff.is_none() && self.scale2_ok
    }
}

fn first_diff(a: &[u8], b: &[u8]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    a.iter().zip(b).position(|(x, y)| x != y)
}

/// Check 1 for one expert: `slot` is its EXPERT_BYTES of tiles, `s2` its three stored scale2 values (little-endian
/// f32 bits), `src` the checkpoint's bytes.
pub fn check_expert(slot: &[u8], s2: &[[u8; 4]; 3], src: &ExpertSrc) -> [ProjCheck; 3] {
    assert_eq!(slot.len(), EXPERT_BYTES);
    let (gw, gs) = unpack_t4(&slot[..EXPERT_GU_BYTES], true, A_UNITS, HIDDEN);
    let (dw, ds) = unpack_t4(&slot[EXPERT_GU_BYTES..], false, B_UNITS, INTER);
    let got_w = [&gw[0], &gw[1], &dw[0]];
    let got_s = [&gs[0], &gs[1], &ds[0]];
    std::array::from_fn(|q| ProjCheck {
        code_diff: first_diff(got_w[q], &src.codes[q]),
        scale_diff: first_diff(got_s[q], &src.scales[q]),
        scale2_ok: s2[q] == src.scale2[q],
        code_bytes: src.codes[q].len(),
        scale_bytes: src.scales[q].len(),
    })
}

// ---- the inverse of moe_pack_fp8 (T8) ---------------------------------------------------------------------------

/// FP8 E4M3 value of a code (NaN for the two NaN codes).
pub fn e4m3(c: u8) -> f32 {
    let (s, e, m) = (c >> 7, (c >> 3) & 15, (c & 7) as f32);
    let mag = if e == 15 && m == 7.0 {
        f32::NAN
    } else if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e as i32 - 7)
    };
    if s == 1 { -mag } else { mag }
}

/// Half the spacing of E4M3 values around magnitude `x` (see the module documentation).
pub fn e4m3_half_ulp(x: f32) -> f32 {
    if x < 2f32.powi(-6) {
        return 2f32.powi(-10);
    }
    let e = (((x.to_bits() >> 23) & 0xff) as i32 - 127).min(8);
    2f32.powi(e - 4)
}

/// The T8 tiles inverted: per matrix, FP8 codes `[rows][k]` and f32 block scales `[rows/128][k/128]`, plus the
/// number of block scales that two tiles stored with different bits and the number no tile stored.
pub struct T8 {
    pub codes: Vec<Vec<u8>>,
    pub scales: Vec<Vec<f32>>,
    pub scale_conflicts: usize,
    pub scale_missing: usize,
}

/// Inverts `moe_pack_fp8` (kernels/moe.cu): `n_slices` slices of input width `k`. A tile is 32 rows x 64 K; its 128
/// code uint4 hold, per thread (g = row group, t = K group), 4 rows x 8 K as 4-byte words whose bytes are the K
/// elements 0, 2, 1, 3 of a group of four; its last uint4 holds the f32 scale of tile rows 0, 8, 16, 24.
pub fn unpack_t8(tiles: &[u8], hi: bool, n_slices: usize, k: usize) -> T8 {
    let (kt8, mats) = (k / 64, if hi { 2 } else { 1 });
    let rows = if hi { 16 * n_slices } else { 32 * n_slices };
    assert_eq!(tiles.len(), n_slices * kt8 * T8_U4 * 16);
    let nsc = (rows / 128) * (k / 128);
    let mut out = T8 { codes: vec![vec![0u8; rows * k]; mats], scales: vec![vec![0f32; nsc]; mats], scale_conflicts: 0, scale_missing: 0 };
    let mut seen = vec![vec![false; nsc]; mats];
    let word = |i: usize, x: usize| u32::from_le_bytes(tiles[i * 16 + 4 * x..i * 16 + 4 * x + 4].try_into().unwrap());
    for i in 0..n_slices * kt8 * T8_U4 {
        let (idx, tile) = (i % T8_U4, i / T8_U4);
        let (kt, s) = (tile % kt8, tile / kt8);
        if idx < 128 {
            let (ii, l) = (idx / 32, idx % 32);
            let (g, t, q, p) = (l >> 2, l & 3, ii >> 1, ii & 1);
            for jj in 0..2 {
                let (m, row) = src_row(hi, s, 8 * (2 * p + jj) + g);
                for st in 0..2 {
                    let k0 = kt * 64 + 32 * q + 8 * t + 4 * st;
                    let o = word(i, 2 * jj + st).to_le_bytes();
                    // bytes hold elements f0, f2, f1, f3
                    for (b, e) in [(0, 0), (1, 2), (2, 1), (3, 3)] {
                        out.codes[m][row * k + k0 + e] = o[b];
                    }
                }
            }
        } else {
            for j in 0..4 {
                let (m, row) = src_row(hi, s, 8 * j);
                let at = (row / 128) * (k / 128) + (kt * 64) / 128;
                let v = f32::from_bits(word(i, j));
                if seen[m][at] && out.scales[m][at].to_bits() != v.to_bits() {
                    out.scale_conflicts += 1;
                }
                seen[m][at] = true;
                out.scales[m][at] = v;
            }
        }
    }
    out.scale_missing = seen.iter().flatten().filter(|&&b| !b).count();
    out
}

pub fn bf16(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Statistics of one dequantized matrix against a BF16 source.
#[derive(Debug, Clone, Copy)]
pub struct MatStats {
    /// Largest |dequant - source|.
    pub max_err: f64,
    /// The quantization bound of the element where `max_err` occurs.
    pub bound_at_max: f64,
    /// Largest |dequant - source| / bound over all elements; at most 1 passes.
    pub worst_ratio: f64,
    /// Largest bound over all elements.
    pub max_bound: f64,
    /// Number of non-finite dequantized values (E4M3 NaN codes, or a bad scale).
    pub bad: usize,
}

/// Dequantizes `codes` [rows][k] with `scales` [rows/128][k/128] and compares with `src` BF16 [rows][k].
pub fn mat_stats(codes: &[u8], scales: &[f32], src: &[u16], rows: usize, k: usize) -> MatStats {
    let mut st = MatStats { max_err: 0.0, bound_at_max: 0.0, worst_ratio: 0.0, max_bound: 0.0, bad: 0 };
    for r in 0..rows {
        for c in 0..k {
            let scale = scales[(r / 128) * (k / 128) + c / 128];
            let v = bf16(src[r * k + c]);
            let d = e4m3(codes[r * k + c]) * scale;
            if !d.is_finite() || !(scale > 0.0) || !v.is_finite() {
                st.bad += 1;
                continue;
            }
            let err = (d as f64 - v as f64).abs();
            let bound = e4m3_half_ulp(v.abs() / scale) as f64 * scale as f64 * (1.0 + 1e-4);
            if err > st.max_err {
                st.max_err = err;
                st.bound_at_max = bound;
            }
            st.worst_ratio = st.worst_ratio.max(err / bound);
            st.max_bound = st.max_bound.max(bound);
        }
    }
    st
}

/// Largest |dequant(codes) - other| where `other` is another matrix's BF16 source (the split-order probe).
pub fn swapped_err(codes: &[u8], scales: &[f32], other: &[u16], rows: usize, k: usize) -> f64 {
    let mut m = 0f64;
    for r in 0..rows {
        for c in 0..k {
            let d = e4m3(codes[r * k + c]) * scales[(r / 128) * (k / 128) + c / 128];
            m = m.max((d as f64 - bf16(other[r * k + c]) as f64).abs());
        }
    }
    m
}

/// Block scales `moe_fp8_block_scales` would compute (amax / 448, or 1 for a zero block), compared with the stored
/// ones; returns the number of blocks whose stored scale differs.
pub fn scale_mismatches(scales: &[f32], src: &[u16], rows: usize, k: usize) -> usize {
    let mut bad = 0;
    for br in 0..rows / 128 {
        for bc in 0..k / 128 {
            let mut m = 0f32;
            for r in 0..128 {
                for c in 0..128 {
                    m = m.max(bf16(src[(br * 128 + r) * k + bc * 128 + c]).abs());
                }
            }
            let want = if m > 0.0 { m / 448.0 } else { 1.0 };
            bad += (scales[br * (k / 128) + bc].to_bits() != want.to_bits()) as usize;
        }
    }
    bad
}

/// Outcome of check 2 for one expert; `names` = gate, up, down.
pub struct MtpCheck {
    pub stats: [MatStats; 3],
    /// For gate and up: the error against the other one's source.
    pub swapped: [f64; 2],
    pub scale_conflicts: usize,
    pub scale_missing: usize,
    /// Blocks whose stored scale is not exactly amax / 448 (information, not a failure).
    pub scale_inexact: usize,
}

impl MtpCheck {
    pub fn within_bound(&self) -> bool {
        self.stats.iter().all(|s| s.worst_ratio <= 1.0 && s.bad == 0) && self.scale_conflicts == 0 && self.scale_missing == 0
    }
    /// The swapped assignment is clearly worse (more than 3 times the matrix's largest bound).
    pub fn split_proven(&self) -> bool {
        (0..2).all(|i| self.swapped[i] > 3.0 * self.stats[1 - i].max_bound.max(self.stats[i].max_bound))
    }
    pub fn pass(&self) -> bool {
        self.within_bound() && self.split_proven()
    }
}

/// Check 2 for one expert: `slot` is its SHARED_BYTES, `gate` and `up` BF16 [INTER][HIDDEN], `down` BF16 [HIDDEN][INTER].
pub fn check_mtp_expert(slot: &[u8], gate: &[u16], up: &[u16], down: &[u16]) -> MtpCheck {
    assert_eq!(slot.len(), SHARED_BYTES);
    let gu = unpack_t8(&slot[..SHARED_GU_BYTES], true, A_UNITS, HIDDEN);
    let dn = unpack_t8(&slot[SHARED_GU_BYTES..], false, B_UNITS, INTER);
    let stats = [
        mat_stats(&gu.codes[0], &gu.scales[0], gate, INTER, HIDDEN),
        mat_stats(&gu.codes[1], &gu.scales[1], up, INTER, HIDDEN),
        mat_stats(&dn.codes[0], &dn.scales[0], down, HIDDEN, INTER),
    ];
    let swapped = [swapped_err(&gu.codes[0], &gu.scales[0], up, INTER, HIDDEN), swapped_err(&gu.codes[1], &gu.scales[1], gate, INTER, HIDDEN)];
    let scale_inexact = scale_mismatches(&gu.scales[0], gate, INTER, HIDDEN)
        + scale_mismatches(&gu.scales[1], up, INTER, HIDDEN)
        + scale_mismatches(&dn.scales[0], down, HIDDEN, INTER);
    MtpCheck {
        stats,
        swapped,
        scale_conflicts: gu.scale_conflicts + dn.scale_conflicts,
        scale_missing: gu.scale_missing + dn.scale_missing,
        scale_inexact,
    }
}

// ---- reading the pack and the checkpoint ------------------------------------------------------------------------

pub struct Pack {
    file: File,
    pub revision: String,
    pub manifest: Manifest,
    offsets: [u64; 4],
}

impl Pack {
    pub fn open(path: &Path) -> Result<Self, String> {
        let io = |e: std::io::Error| format!("{}: {e}", path.display());
        let file = File::open(path).map_err(io)?;
        let mut b = vec![0u8; HEADER_BYTES as usize];
        file.read_exact_at(&mut b, 0).map_err(io)?;
        // The header names its checkpoint revision; decode_header checks the rest (magic, version, hash, offsets).
        let revision = String::from_utf8_lossy(b.get(16..80).ok_or("short header")?).trim_end_matches('\0').to_string();
        let manifest = decode_header(&b, &revision, &path.display().to_string()).map_err(|e| e.to_string())?;
        let offsets = region_offsets(&manifest);
        Ok(Self { file, revision, manifest, offsets })
    }

    /// `len` bytes at `off` inside entry `name`.
    pub fn read(&self, name: &str, off: u64, len: u64) -> Result<Vec<u8>, String> {
        let e = self.manifest.get(name).ok_or_else(|| format!("pack has no entry {name}"))?;
        if off + len > e.bytes {
            return Err(format!("entry {name} has {} bytes, wanted {len} at {off}", e.bytes));
        }
        let mut b = vec![0u8; len as usize];
        let at = self.offsets[e.region as usize] + e.offset + off;
        self.file.read_exact_at(&mut b, at).map_err(|x| format!("read {name} at file offset {at}: {x}"))?;
        Ok(b)
    }
}

/// `len` bytes at `start` of checkpoint tensor `name`, after checking its dtype and shape. (`read_small` refuses
/// anything above 1 MiB, and the fused MTP tensors are far larger, so this reads the byte range itself.)
fn ckpt_range(ix: &CheckpointIndex, name: &str, dtype: &str, shape: Option<&[usize]>, start: u64, len: u64) -> Result<Vec<u8>, String> {
    let t = ix.get(name).ok_or_else(|| format!("checkpoint has no tensor {name}"))?;
    if format!("{:?}", t.dtype) != dtype {
        return Err(format!("{name}: expected {dtype}, found {:?}", t.dtype));
    }
    if let Some(s) = shape
        && t.shape != s
    {
        return Err(format!("{name}: expected shape {s:?}, found {:?}", t.shape));
    }
    if start + len > t.bytes {
        return Err(format!("{name}: {} bytes, wanted {len} at {start}", t.bytes));
    }
    let path = ix.shard_path(t);
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut b = vec![0u8; len as usize];
    f.read_exact_at(&mut b, t.offset + start).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(b)
}

fn u16s(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

/// The NVFP4 expert `e` under `prefix` (which ends in `experts.`).
fn ckpt_expert(ix: &CheckpointIndex, prefix: &str, e: usize) -> Result<ExpertSrc, String> {
    let p = format!("{prefix}{e}.");
    let shapes = [(INTER, HIDDEN), (INTER, HIDDEN), (HIDDEN, INTER)];
    let mut src = ExpertSrc { codes: Default::default(), scales: Default::default(), scale2: [[0; 4]; 3] };
    for (q, proj) in PROJ.iter().enumerate() {
        let (n, k) = shapes[q];
        let (cb, sb) = ((n * k / 2) as u64, (n * k / 16) as u64);
        src.codes[q] = ckpt_range(ix, &format!("{p}{proj}.weight"), "U8", Some(&[n, k / 2]), 0, cb)?;
        src.scales[q] = ckpt_range(ix, &format!("{p}{proj}.weight_scale"), "F8_E4M3", Some(&[n, k / 16]), 0, sb)?;
        src.scale2[q] = ckpt_range(ix, &format!("{p}{proj}.weight_scale_2"), "F32", None, 0, 4)?.try_into().unwrap();
    }
    Ok(src)
}

// ---- the run ----------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Opts {
    pub layers: Vec<usize>,
    pub experts: Vec<usize>,
    pub mtp_experts: Vec<usize>,
    /// Also run checks 3 and 4.
    pub dense: bool,
}

impl Default for Opts {
    fn default() -> Self {
        let n = dgx_shapes::NEXP;
        Self { layers: vec![0, 20, 36], experts: vec![0, 1, n / 2 - 1, n - 1], mtp_experts: vec![0, n - 1], dense: false }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub routed_checks: u64,
    pub bytes: u64,
    pub mtp: u64,
    pub fails: u64,
}

impl Tally {
    pub fn pass(&self) -> bool {
        self.fails == 0
    }
}

fn read_scale2(pack: &Pack, entry: &str, slot: usize) -> Result<[[u8; 4]; 3], String> {
    let b = pack.read(entry, (slot * 12) as u64, 12)?;
    Ok(std::array::from_fn(|q| b[4 * q..4 * q + 4].try_into().unwrap()))
}

/// Runs both checks; `Err` is a usage or read error (exit 2), a mismatch is counted in `Tally::fails`.
pub fn verify(pack: &Pack, ix: &CheckpointIndex, opts: &Opts, out: &mut dyn Write) -> Result<Tally, String> {
    let mut t = Tally::default();
    let w = |e: std::io::Error| e.to_string();
    // The MTP head's experts are fused BF16 tensors (check 2) or NVFP4 as the target layers' (check 1).
    let mtp_nvfp4 = ix.get(&format!("{MTP}0.gate_proj.weight")).is_some_and(|e| format!("{:?}", e.dtype) == "U8");
    let mut routed: Vec<(String, String, String, &[usize])> =
        opts.layers.iter().map(|l| (format!("L{l}.moe"), format!("{LM}layers.{l}.mlp.experts."), format!("layer {l}"), &opts.experts[..])).collect();
    if mtp_nvfp4 && !opts.mtp_experts.is_empty() {
        routed.push(("mtp.L0.moe".into(), MTP.into(), "mtp".into(), &opts.mtp_experts[..]));
    }
    for (entry, prefix, l, experts) in &routed {
        let (ename, sname) = (format!("{entry}.experts"), format!("{entry}.scale2"));
        let ent = pack.manifest.get(&ename).ok_or_else(|| format!("pack has no entry {ename}"))?;
        let n = ent.bytes as usize / EXPERT_BYTES;
        for &e in *experts {
            if e >= n {
                return Err(format!("{ename} holds {n} experts, asked for {e}"));
            }
            let slot = pack.read(&ename, (e * EXPERT_BYTES) as u64, EXPERT_BYTES as u64)?;
            let s2 = read_scale2(pack, &sname, e)?;
            let src = ckpt_expert(ix, prefix, e)?;
            for (q, c) in check_expert(&slot, &s2, &src).iter().enumerate() {
                t.routed_checks += 1;
                let bytes = (c.code_bytes + c.scale_bytes + 4) as u64;
                if c.pass() {
                    t.bytes += bytes;
                    writeln!(out, "{l} expert {e} {}: PASS ({} code bytes, {} scale bytes, scale2 {:#010x})", PROJ[q], c.code_bytes, c.scale_bytes, u32::from_le_bytes(s2[q])).map_err(w)?;
                } else {
                    t.fails += 1;
                    let mut why = Vec::new();
                    if let Some(o) = c.code_diff {
                        why.push(format!("codes differ at byte {o}"));
                    }
                    if let Some(o) = c.scale_diff {
                        why.push(format!("block scales differ at byte {o}"));
                    }
                    if !c.scale2_ok {
                        why.push(format!("scale2 {:#010x}, checkpoint {:#010x}", u32::from_le_bytes(s2[q]), u32::from_le_bytes(src.scale2[q])));
                    }
                    writeln!(out, "{l} expert {e} {}: FAIL ({})", PROJ[q], why.join("; ")).map_err(w)?;
                }
            }
        }
    }
    if !opts.mtp_experts.is_empty() && !mtp_nvfp4 {
        let ent = pack.manifest.get("mtp.L0.moe.experts").ok_or("pack has no entry mtp.L0.moe.experts")?;
        let n = ent.bytes as usize / SHARED_BYTES;
        let (part, dn_bytes) = ((INTER * HIDDEN * 2) as u64, (HIDDEN * INTER * 2) as u64);
        for &e in &opts.mtp_experts {
            if e >= n {
                return Err(format!("mtp.L0.moe.experts holds {n} experts, asked for {e}"));
            }
            let slot = pack.read("mtp.L0.moe.experts", (e * SHARED_BYTES) as u64, SHARED_BYTES as u64)?;
            let (gu, dn) = (format!("{MTP}gate_up_proj"), format!("{MTP}down_proj"));
            let g0 = e as u64 * 2 * part;
            let gate = u16s(&ckpt_range(ix, &gu, "BF16", None, g0, part)?);
            let up = u16s(&ckpt_range(ix, &gu, "BF16", None, g0 + part, part)?);
            let down = u16s(&ckpt_range(ix, &dn, "BF16", None, e as u64 * dn_bytes, dn_bytes)?);
            let c = check_mtp_expert(&slot, &gate, &up, &down);
            t.mtp += 1;
            for (i, name) in ["gate", "up", "down"].iter().enumerate() {
                let s = &c.stats[i];
                let sw = if i < 2 { format!(", swapped {:.4e} ({:.1}x the max bound)", c.swapped[i], c.swapped[i] / s.max_bound) } else { String::new() };
                writeln!(
                    out,
                    "mtp expert {e} {name}: max err {:.4e} (bound there {:.4e}), worst err/bound {:.3}, max bound {:.4e}, bad {}{sw}",
                    s.max_err, s.bound_at_max, s.worst_ratio, s.max_bound, s.bad
                )
                .map_err(w)?;
            }
            writeln!(out, "mtp expert {e}: scale conflicts {}, missing {}, scales not exactly amax/448 {}", c.scale_conflicts, c.scale_missing, c.scale_inexact).map_err(w)?;
            if c.pass() {
                writeln!(out, "mtp expert {e}: PASS (within the E4M3 bound, split order proven)").map_err(w)?;
            } else {
                t.fails += 1;
                writeln!(out, "mtp expert {e}: FAIL (within bound {}, split proven {})", c.within_bound(), c.split_proven()).map_err(w)?;
            }
        }
    }
    Ok(t)
}

// ---- check 3: MXFP8 dense weights -------------------------------------------------------------------------------

/// Byte index of W[r][k] in an FP8 strip-layout weight with `kch` = K / 64 chunks a strip (kernels/stream.cuh).
pub fn strip_index(kch: usize, r: usize, k: usize) -> usize {
    let (s, g, c, kk) = (r / 8, r % 8, k / 64, k % 64);
    let (t, p) = (kk / 16, kk % 16);
    let (q, j) = ((p % 8) / 2, (p / 8) * 2 + p % 2);
    ((s * kch + c) * 32 + 4 * g + q) * 16 + 4 * t + j
}

/// An MXFP8 matrix of the checkpoint: E4M3 `codes` [rows][k], one UE8M0 exponent byte per 32 inputs.
pub struct Mx {
    pub rows: usize,
    pub k: usize,
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
}

impl Mx {
    pub fn value(&self, r: usize, c: usize) -> f32 {
        e4m3(self.codes[r * self.k + c]) * 2f32.powi(self.scales[(r * self.k + c) / 32] as i32 - 127)
    }
}

/// What the packer must make of an [`Mx`]: codes [rows][k] and power-of-two scales [rows / 128][k / 128] (both rounded up).
pub struct Requant {
    pub codes: Vec<u8>,
    pub scales: Vec<f32>,
    /// Elements whose packed value is not the checkpoint's.
    pub inexact: u64,
}

pub fn requant(m: &Mx) -> Requant {
    use dgx_kernels::dense::x2::{e4m3_rn_sat, pow2_scale};
    let (rb, kb) = (m.rows.div_ceil(128), m.k.div_ceil(128));
    let mut out = Requant { codes: vec![0; m.rows * m.k], scales: vec![0.0; rb * kb], inexact: 0 };
    // The new code depends only on the old one and on the two exponents' difference.
    let mut tables: std::collections::HashMap<i32, Vec<(u8, bool)>> = Default::default();
    for b in 0..rb * kb {
        let (r0, c0) = (b / kb * 128, b % kb * 128);
        let (r1, c1) = ((r0 + 128).min(m.rows), (c0 + 128).min(m.k));
        let mut amax = 0f32;
        for r in r0..r1 {
            for c in c0..c1 {
                amax = amax.max(m.value(r, c).abs());
            }
        }
        let scale = pow2_scale(amax);
        let exp = ((scale.to_bits() >> 23) & 0xff) as i32 - 127;
        out.scales[b] = scale;
        for r in r0..r1 {
            for c in c0..c1 {
                let i = r * m.k + c;
                let shift = m.scales[i / 32] as i32 - 127 - exp;
                let t = tables.entry(shift).or_insert_with(|| {
                    (0..=255u8)
                        .map(|q| {
                            let x = e4m3(q) as f64 * 2f64.powi(shift);
                            let n = e4m3_rn_sat(x as f32);
                            (n, e4m3(n) as f64 != x)
                        })
                        .collect()
                });
                let (n, off) = t[m.codes[i] as usize];
                out.codes[i] = n;
                out.inexact += off as u64;
            }
        }
    }
    out
}

/// Equal codes; +0 and -0 are the same value.
fn same_code(a: u8, b: u8) -> bool {
    a == b || (a & 0x7f == 0 && b & 0x7f == 0)
}

/// One segment of a strip-layout entry (`codes`, `scales` of the whole entry) against `want`; `None` if all is equal.
pub fn check_strips(codes: &[u8], scales: &[f32], strip0: usize, m: &Mx, want: &Requant) -> Option<String> {
    let (kch, ksb) = (m.k / 64, m.k.div_ceil(128));
    for r in 0..m.rows.div_ceil(8) * 8 {
        for c in 0..m.k {
            let got = codes[strip_index(kch, strip0 * 8 + r, c)];
            let w = if r < m.rows { want.codes[r * m.k + c] } else { 0 };
            if !same_code(got, w) {
                return Some(format!("row {r} column {c}: code {got:#04x}, expected {w:#04x}"));
            }
        }
    }
    for st in 0..m.rows.div_ceil(8) {
        for kb in 0..ksb {
            let (got, w) = (scales[(strip0 + st) * ksb + kb], want.scales[st / 16 * ksb + kb]);
            if got.to_bits() != w.to_bits() {
                return Some(format!("strip {st} block {kb}: scale {got:e}, expected {w:e}"));
            }
        }
    }
    None
}

/// One matrix of a T8 expert against `want`.
pub fn check_t8(codes: &[u8], scales: &[f32], want: &Requant) -> Option<String> {
    if let Some(i) = codes.iter().zip(&want.codes).position(|(a, b)| !same_code(*a, *b)) {
        return Some(format!("element {i}: code {:#04x}, expected {:#04x}", codes[i], want.codes[i]));
    }
    if let Some(i) = scales.iter().zip(&want.scales).position(|(a, b)| a.to_bits() != b.to_bits()) {
        return Some(format!("block {i}: scale {:e}, expected {:e}", scales[i], want.scales[i]));
    }
    (codes.len() != want.codes.len() || scales.len() != want.scales.len()).then(|| "sizes differ".into())
}

/// Weight `name` if it is MXFP8, `None` if it is BF16; any other format is an error.
fn read_mx(ix: &CheckpointIndex, name: &str) -> Result<Option<Mx>, String> {
    let t = ix.get(name).ok_or_else(|| format!("checkpoint has no tensor {name}"))?;
    let d = format!("{:?}", t.dtype);
    if d == "BF16" {
        return Ok(None);
    }
    if d != "F8_E4M3" || t.shape.len() != 2 || t.shape[1] % 64 != 0 {
        return Err(format!("{name}: {d} {:?} is neither BF16 nor MXFP8", t.shape));
    }
    let (rows, k) = (t.shape[0], t.shape[1]);
    let sn = format!("{name}_scale");
    let sd = format!("{:?}", ix.get(&sn).ok_or_else(|| format!("checkpoint has no tensor {sn}"))?.dtype);
    let codes = ckpt_range(ix, name, "F8_E4M3", None, 0, (rows * k) as u64)?;
    let scales = ckpt_range(ix, &sn, &sd, Some(&[rows, k / 32]), 0, (rows * k / 32) as u64)?;
    Ok(Some(Mx { rows, k, codes, scales }))
}

fn whole(pack: &Pack, name: &str) -> Result<Vec<u8>, String> {
    let n = pack.manifest.get(name).ok_or_else(|| format!("pack has no entry {name}"))?.bytes;
    pack.read(name, 0, n)
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Checks 3 and 4. Returns the number of MXFP8 matrices checked and the number of failures.
pub fn verify_dense(pack: &Pack, ix: &CheckpointIndex, opts: &Opts, out: &mut dyn Write) -> Result<(u64, u64), String> {
    let w = |e: std::io::Error| e.to_string();
    let (mut checked, mut fails) = (0u64, 0u64);
    // Strip-layout entries and the tensors they are made of (the order of crates/loader/src/plan.rs).
    let mut entries: Vec<(String, Vec<String>)> = vec![("lm_head".into(), vec!["lm_head.weight".into()])];
    for &l in &opts.layers {
        let p = format!("{LM}layers.{l}.");
        let names = |base: &str, t: &[&str]| t.iter().map(|n| format!("{p}{base}{n}.weight")).collect::<Vec<_>>();
        if pack.manifest.get(&format!("L{l}.gdn.in")).is_some() {
            entries.push((format!("L{l}.gdn.in"), names("linear_attn.", &["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"])));
            entries.push((format!("L{l}.gdn.out"), names("linear_attn.", &["out_proj"])));
        } else {
            entries.push((format!("L{l}.qsa.in"), names("self_attn.", &["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"])));
            entries.push((format!("L{l}.qsa.out"), names("self_attn.", &["o_proj"])));
        }
        entries.push((format!("L{l}.moe.shared_gu"), names("mlp.shared_expert.", &["gate_proj", "up_proj"])));
        entries.push((format!("L{l}.moe.shared_down"), names("mlp.shared_expert.", &["down_proj"])));
    }
    let mut line = |out: &mut dyn Write, what: &str, n: u64, inexact: u64, bad: Option<String>| -> Result<(), String> {
        checked += 1;
        match bad {
            None => writeln!(out, "{what}: PASS ({n} codes as computed on the CPU, {inexact} values not the checkpoint's)").map_err(w),
            Some(why) => {
                fails += 1;
                writeln!(out, "{what}: FAIL ({why})").map_err(w)
            }
        }
    };
    for (entry, tensors) in &entries {
        let mut loaded: Option<(Vec<u8>, Vec<f32>)> = None;
        let mut strip0 = 0;
        for t in tensors {
            let Some(m) = read_mx(ix, t)? else {
                writeln!(out, "{entry} {t}: BF16 in the checkpoint, not covered by check 3").map_err(w)?;
                strip0 += ix.get(t).unwrap().shape[0].div_ceil(8);
                continue;
            };
            if loaded.is_none() {
                loaded = Some((whole(pack, entry)?, f32s(&whole(pack, &format!("{entry}_scales"))?)));
            }
            let (codes, scales) = loaded.as_ref().unwrap();
            if codes.len() < (strip0 + m.rows.div_ceil(8)) * 8 * m.k {
                return Err(format!("entry {entry} is too short for {t}"));
            }
            let want = requant(&m);
            line(&mut *out, &format!("{entry} {t}"), (m.rows * m.k) as u64, want.inexact, check_strips(codes, scales, strip0, &m, &want))?;
            strip0 += m.rows.div_ceil(8);
        }
    }
    for &l in &opts.layers {
        let p = format!("{LM}layers.{l}.mlp.shared_expert.");
        let (Some(g), Some(u), Some(d)) =
            (read_mx(ix, &format!("{p}gate_proj.weight"))?, read_mx(ix, &format!("{p}up_proj.weight"))?, read_mx(ix, &format!("{p}down_proj.weight"))?)
        else {
            continue;
        };
        let slot = whole(pack, &format!("L{l}.moe.shared"))?;
        if slot.len() != SHARED_BYTES {
            return Err(format!("entry L{l}.moe.shared has {} bytes, expected {SHARED_BYTES}", slot.len()));
        }
        let gu = unpack_t8(&slot[..SHARED_GU_BYTES], true, A_UNITS, HIDDEN);
        let dn = unpack_t8(&slot[SHARED_GU_BYTES..], false, B_UNITS, INTER);
        let clash = gu.scale_conflicts + gu.scale_missing + dn.scale_conflicts + dn.scale_missing;
        for (name, m, codes, scales) in [("gate", &g, &gu.codes[0], &gu.scales[0]), ("up", &u, &gu.codes[1], &gu.scales[1]), ("down", &d, &dn.codes[0], &dn.scales[0])] {
            let want = requant(m);
            let bad = if clash > 0 { Some(format!("{clash} block scales missing or stored twice with different bits")) } else { check_t8(codes, scales, &want) };
            line(&mut *out, &format!("L{l}.moe.shared {name}"), codes.len() as u64, want.inexact, bad)?;
        }
    }
    if pack.manifest.get("mtp.draft_head").is_some() {
        match draft_head(pack, ix)? {
            None => writeln!(out, "mtp.draft_head: PASS (global scale, block scales and nearest codes)").map_err(w)?,
            Some(why) => {
                fails += 1;
                writeln!(out, "mtp.draft_head: FAIL ({why})").map_err(w)?;
            }
        }
    }
    Ok((checked, fails))
}

// ---- check 4: the draft head ------------------------------------------------------------------------------------

/// The draft rows [rows][k] in f32 (padding rows absent) against decoded NVFP4: `codes` [n][k / 2], low nibble first, and
/// E4M3 `scales` [n][k / 16], n >= rows, with global scale `g` (the rule of `mtp_head_quant`). `row0` is for messages.
pub fn check_draft_rows(codes: &[u8], scales: &[u8], src: &[f32], k: usize, g: f32, row0: usize) -> Option<String> {
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for i in 0..scales.len() {
        let at = i * 16;
        let zero = [0f32; 16];
        let v: &[f32] = if at < src.len() { &src[at..at + 16] } else { &zero };
        let (row, col) = (row0 + at / k, at % k);
        let a = v.iter().fold(0f32, |m, x| m.max(x.abs()));
        let sq = dgx_kernels::dense::x2::e4m3_rn_sat(a / 6.0 / g);
        if scales[i] != sq {
            return Some(format!("row {row} column {col}: block scale {:#04x}, expected {sq:#04x}", scales[i]));
        }
        let sf = e4m3(sq) * g;
        for (j, x) in v.iter().enumerate() {
            let c = codes[(at + j) / 2] >> (4 * (j & 1)) & 15;
            let got = if c & 8 != 0 { -E2M1[(c & 7) as usize] } else { E2M1[(c & 7) as usize] };
            let y = if sf > 0.0 { x / sf } else { 0.0 };
            let best = E2M1.iter().fold(f32::MAX, |m, q| m.min((y.abs() - q).abs()));
            if (y - got).abs() > best * 1.00001 + 1e-6 {
                return Some(format!("row {row} column {}: {x:e} is code {c:#x} ({got} of {y}), not the nearest", col + j));
            }
        }
    }
    None
}

fn draft_head(pack: &Pack, ix: &CheckpointIndex) -> Result<Option<String>, String> {
    use dgx_loader::plan::{DRAFT_BASE, DRAFT_HEAD_BYTES, DRAFT_ROWS, N_SPECIAL, SPECIAL0};
    let k = HIDDEN;
    let (name, sn) = ("lm_head.weight", "lm_head.weight_scale");
    let dtype = format!("{:?}", ix.get(name).ok_or("checkpoint has no lm_head.weight")?.dtype);
    let mut src: Vec<f32> = Vec::with_capacity((DRAFT_BASE + N_SPECIAL) * k);
    for (first, n) in [(0, DRAFT_BASE), (SPECIAL0, N_SPECIAL)] {
        if dtype == "BF16" {
            let b = ckpt_range(ix, name, "BF16", None, (first * k * 2) as u64, (n * k * 2) as u64)?;
            src.extend(u16s(&b).into_iter().map(bf16));
        } else {
            let sd = format!("{:?}", ix.get(sn).ok_or("checkpoint has no lm_head.weight_scale")?.dtype);
            let codes = ckpt_range(ix, name, "F8_E4M3", None, (first * k) as u64, (n * k) as u64)?;
            let scales = ckpt_range(ix, sn, &sd, None, (first * k / 32) as u64, (n * k / 32) as u64)?;
            let m = Mx { rows: n, k, codes, scales };
            src.extend((0..n * k).map(|i| m.value(i / k, i % k)));
        }
    }
    let amax = src.iter().fold(0f32, |m, x| m.max(x.abs()));
    let want = amax / (6.0 * 448.0);
    let g = f32s(&pack.read("mtp.draft_head_gscale", 0, 4)?)[0];
    if g.to_bits() != want.to_bits() {
        return Ok(Some(format!("global scale {g:e}, expected {want:e}")));
    }
    let slices = DRAFT_ROWS / 32;
    let per = DRAFT_HEAD_BYTES as usize / slices;
    for s0 in (0..slices).step_by(50) {
        let n = 50.min(slices - s0);
        let (codes, scales) = unpack_t4(&pack.read("mtp.draft_head", (s0 * per) as u64, (n * per) as u64)?, false, n, k);
        let (a, b) = ((s0 * 32 * k).min(src.len()), ((s0 + n) * 32 * k).min(src.len()));
        if let Some(why) = check_draft_rows(&codes[0], &scales[0], &src[a..b], k, g, s0 * 32) {
            return Ok(Some(why));
        }
    }
    Ok(None)
}

fn list(s: &str) -> Result<Vec<usize>, String> {
    s.split(',').map(|x| x.trim().parse::<usize>().map_err(|e| format!("{x:?}: {e}"))).collect()
}

pub fn parse_args(args: &[String]) -> Result<(String, Opts), String> {
    let mut opts = Opts::default();
    let mut path = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--layers" | "--experts" | "--mtp-experts" => {
                let v = list(it.next().ok_or(format!("{a} needs a list"))?)?;
                match a.as_str() {
                    "--layers" => opts.layers = v,
                    "--experts" => opts.experts = v,
                    _ => opts.mtp_experts = v,
                }
            }
            "--dense" => opts.dense = true,
            x if x.starts_with("--") => return Err(format!("unknown option {x}")),
            x if path.is_none() => path = Some(x.to_string()),
            x => return Err(format!("unexpected argument {x}")),
        }
    }
    Ok((path.ok_or("usage: pack_verify PACK.dgxw [--layers L,..] [--experts E,..] [--mtp-experts E,..] [--dense]")?, opts))
}

fn run() -> Result<bool, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (path, opts) = parse_args(&args)?;
    let dir = default_checkpoint_dir().ok_or("checkpoint not found (set DGX_CHECKPOINT)")?;
    let ix = CheckpointIndex::open(&dir).map_err(|e| e.to_string())?;
    let pack = Pack::open(Path::new(&path))?;
    let name = dir.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    println!("pack {path}: revision {}, checkpoint {} ({name})", pack.revision, dir.display());
    let hexish = |s: &str| s.len() >= 8 && s.bytes().all(|b| b.is_ascii_hexdigit());
    let mut fails = 0;
    if hexish(&name) && hexish(&pack.revision) && !name.starts_with(&pack.revision) && !pack.revision.starts_with(&name) {
        println!("FAIL: pack revision {} is not checkpoint {name}", pack.revision);
        fails += 1;
    }
    let t = verify(&pack, &ix, &opts, &mut std::io::stdout().lock())?;
    fails += t.fails;
    if opts.dense {
        let (checked, bad) = verify_dense(&pack, &ix, &opts, &mut std::io::stdout().lock())?;
        println!("dense: {checked} MXFP8 matrices checked, {bad} failures");
        fails += bad;
    }
    let verdict = if fails == 0 { "PASS" } else { "FAIL" };
    // MTP experts in NVFP4 are among the routed checks; only fused ones have a check of their own.
    println!("pack_verify: {verdict} ({} routed checks, {} bytes bit-identical; {} fused MTP experts)", t.routed_checks, t.bytes, t.mtp);
    Ok(fails == 0)
}

fn main() {
    match run() {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => {
            eprintln!("pack_verify: {e}");
            std::process::exit(2);
        }
    }
}
