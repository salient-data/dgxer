//! CPU tests of `examples/pack_verify.rs`: a synthetic pack is built in memory with CPU ports of the forward pack
//! kernels (`moe_pack_nvfp4`, `moe_fp8_block_scales` + `moe_pack_fp8`, kernels/moe.cu), and the inverses must
//! recover the inputs exactly (T4) or within the E4M3 bound (T8), and must notice a flipped byte or a swapped
//! gate/up order. No GPU, no real checkpoint, no real pack.
//!
//! The ports are of the kernel source, not of the compiled kernel: that the GPU kernel matches its source is the
//! job of the kernel tests and of running `pack_verify` on the real pack.

#[path = "../examples/pack_verify.rs"]
#[allow(dead_code)]
mod pv;

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

use dgx_loader::dgxw::{HEADER_BYTES, region_offsets};
use dgx_loader::{LAYOUT_VERSION, Manifest, REGIONS, Region};
use dgx_model::CheckpointIndex;
use dgx_moe::{A_UNITS, B_UNITS, EXPERT_BYTES, EXPERT_GU_BYTES, HIDDEN, INTER, SHARED_BYTES, SHARED_GU_BYTES};
use pv::*;

const P: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

fn src_row(hi: bool, s: usize, r: usize) -> (usize, usize) {
    if hi { (r / 16, 16 * s + (r & 15)) } else { (0, 32 * s + r) }
}

/// `moe_pack_nvfp4` (the same port as tests/plan_nvidia.rs `pack_t4`).
fn pack_t4(w: &[&[u8]], sc: &[&[u8]], hi: bool, n_slices: usize, k: usize) -> Vec<u8> {
    let kt4 = k / 128;
    let mut out = vec![0u8; n_slices * kt4 * T4_U4 * 16];
    for i in 0..n_slices * kt4 * T4_U4 {
        let (idx, tile) = (i % T4_U4, i / T4_U4);
        let (kt, s) = (tile % kt4, tile / kt4);
        let mut o = [0u32; 4];
        if idx < 128 {
            let (q, l) = (idx / 32, idx % 32);
            let (g, t) = (l >> 2, l & 3);
            for (j, oj) in o.iter_mut().enumerate() {
                let (m, row) = src_row(hi, s, 8 * j + g);
                let at = row * (k / 2) + (kt * 128 + 32 * q + 8 * t) / 2;
                let v = u32::from_le_bytes(w[m][at..at + 4].try_into().unwrap());
                for (e, &pe) in P.iter().enumerate() {
                    *oj |= ((v >> (4 * e)) & 0xF) << (4 * pe);
                }
            }
        } else {
            let (m_, h) = (idx - 128, (idx - 128) & 1);
            let g = m_ >> 1;
            for (q, oq) in o.iter_mut().enumerate() {
                for j in 0..4 {
                    let (m, row) = src_row(hi, s, 8 * j + g);
                    *oq |= (sc[m][row * (k / 16) + kt * 8 + 2 * q + h] as u32) << (8 * j);
                }
            }
        }
        for (x, v) in o.iter().enumerate() {
            out[i * 16 + 4 * x..i * 16 + 4 * x + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Round to nearest E4M3 code, ties to the even code, saturating at 448 (`__nv_cvt_float_to_fp8` SATFINITE).
fn enc_e4m3(x: f32) -> u8 {
    let neg = x.is_sign_negative();
    let a = x.abs().min(448.0);
    let mut best = (0u8, f32::INFINITY);
    for c in 0u8..0x7f {
        let d = (e4m3(c) - a).abs();
        if d < best.1 || (d == best.1 && c % 2 == 0 && best.0 % 2 == 1) {
            best = (c, d);
        }
    }
    best.0 | if neg { 0x80 } else { 0 }
}

/// `moe_fp8_block_scales`: amax / 448 per 128 x 128 block, 1 for a zero block.
fn block_scales(w: &[u16], rows: usize, k: usize) -> Vec<f32> {
    let mut sc = vec![0f32; (rows / 128) * (k / 128)];
    for (b, s) in sc.iter_mut().enumerate() {
        let (br, bc) = (b / (k / 128), b % (k / 128));
        let mut m = 0f32;
        for r in 0..128 {
            for c in 0..128 {
                m = m.max(bf16(w[(br * 128 + r) * k + bc * 128 + c]).abs());
            }
        }
        *s = if m > 0.0 { m / 448.0 } else { 1.0 };
    }
    sc
}

/// `moe_pack_fp8`.
fn pack_t8(w: &[&[u16]], sc: &[&[f32]], hi: bool, n_slices: usize, k: usize) -> Vec<u8> {
    let kt8 = k / 64;
    let mut out = vec![0u8; n_slices * kt8 * T8_U4 * 16];
    let scale_of = |m: usize, row: usize, kt: usize| sc[m][(row / 128) * (k / 128) + (kt * 64) / 128];
    for i in 0..n_slices * kt8 * T8_U4 {
        let (idx, tile) = (i % T8_U4, i / T8_U4);
        let (kt, s) = (tile % kt8, tile / kt8);
        let mut o = [0u32; 4];
        if idx < 128 {
            let (ii, l) = (idx / 32, idx % 32);
            let (g, t, q, p) = (l >> 2, l & 3, ii >> 1, ii & 1);
            for jj in 0..2 {
                let (m, row) = src_row(hi, s, 8 * (2 * p + jj) + g);
                let scale = scale_of(m, row, kt);
                for st in 0..2 {
                    let k0 = kt * 64 + 32 * q + 8 * t + 4 * st;
                    let f: Vec<u32> = (0..4).map(|e| enc_e4m3((bf16(w[m][row * k + k0 + e]) / scale).clamp(-448.0, 448.0)) as u32).collect();
                    o[2 * jj + st] = f[0] | (f[2] << 8) | (f[1] << 16) | (f[3] << 24);
                }
            }
        } else {
            for (j, oj) in o.iter_mut().enumerate() {
                let (m, row) = src_row(hi, s, 8 * j);
                *oj = scale_of(m, row, kt).to_bits();
            }
        }
        for (x, v) in o.iter().enumerate() {
            out[i * 16 + 4 * x..i * 16 + 4 * x + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    out
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 >> 11
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 8) as u8).collect()
    }
    /// BF16 values over a wide dynamic range: a bell-ish mantissa times 2^-0..-11, some exact zeros.
    fn bf16s(&mut self, n: usize) -> Vec<u16> {
        (0..n)
            .map(|_| {
                let r = self.next();
                if r % 97 == 0 {
                    return 0;
                }
                let u = ((r >> 8) % 4096) as f32 / 4096.0 + ((r >> 20) % 4096) as f32 / 4096.0 - 1.0; // -1..1
                let v = u * 0.05 * 2f32.powi(-(((r >> 32) % 12) as i32));
                (v.to_bits() >> 16) as u16
            })
            .collect()
    }
}

fn bf16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct Synth {
    src: ExpertSrc,
    slot: Vec<u8>,
}

fn synth_expert(rng: &mut Rng) -> Synth {
    let shapes = [(INTER, HIDDEN), (INTER, HIDDEN), (HIDDEN, INTER)];
    let mut src = ExpertSrc { codes: Default::default(), scales: Default::default(), scale2: [[0; 4]; 3] };
    for (q, (n, k)) in shapes.into_iter().enumerate() {
        src.codes[q] = rng.bytes(n * k / 2);
        src.scales[q] = rng.bytes(n * k / 16);
        src.scale2[q] = rng.bytes(4).try_into().unwrap();
    }
    let mut slot = pack_t4(&[&src.codes[0], &src.codes[1]], &[&src.scales[0], &src.scales[1]], true, A_UNITS, HIDDEN);
    assert_eq!(slot.len(), EXPERT_GU_BYTES);
    slot.extend(pack_t4(&[&src.codes[2]], &[&src.scales[2]], false, B_UNITS, INTER));
    assert_eq!(slot.len(), EXPERT_BYTES);
    Synth { src, slot }
}

#[test]
fn t4_inverse_recovers_inputs_exactly() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for (hi, n_slices, k) in [(true, A_UNITS, HIDDEN), (false, B_UNITS, INTER)] {
        let (mats, rows) = if hi { (2, 16 * n_slices) } else { (1, 32 * n_slices) };
        let w: Vec<Vec<u8>> = (0..mats).map(|_| rng.bytes(rows * k / 2)).collect();
        let sc: Vec<Vec<u8>> = (0..mats).map(|_| rng.bytes(rows * k / 16)).collect();
        let wr: Vec<&[u8]> = w.iter().map(|v| v.as_slice()).collect();
        let sr: Vec<&[u8]> = sc.iter().map(|v| v.as_slice()).collect();
        let tiles = pack_t4(&wr, &sr, hi, n_slices, k);
        let (w2, sc2) = unpack_t4(&tiles, hi, n_slices, k);
        assert_eq!(w2, w, "codes, hi = {hi}");
        assert_eq!(sc2, sc, "scales, hi = {hi}");
    }
}

#[test]
fn check_expert_passes_and_names_a_flipped_byte() {
    let mut rng = Rng(0x0bad_cafe_f00d_0001);
    let s = synth_expert(&mut rng);
    let s2 = s.src.scale2;
    let ok = check_expert(&s.slot, &s2, &s.src);
    assert!(ok.iter().all(|c| c.pass()), "{ok:?}");
    assert_eq!(ok[0].code_bytes, INTER * HIDDEN / 2);
    assert_eq!(ok[2].scale_bytes, HIDDEN * INTER / 16);

    // A flipped bit in every region of the slot: gate-up code and scale tiles, down code and scale tiles.
    let (tile_code0, tile_scale0) = (0, 128 * 16);
    for (at, proj, code) in [
        (tile_code0, 0, true),
        (tile_scale0, 0, false),
        (EXPERT_GU_BYTES + tile_code0, 2, true),
        (EXPERT_GU_BYTES + tile_scale0 + 16 * 3, 2, false),
    ] {
        let mut bad = s.slot.clone();
        bad[at] ^= 0x10;
        let c = check_expert(&bad, &s2, &s.src);
        let fails: Vec<usize> = (0..3).filter(|&q| !c[q].pass()).collect();
        // The first tile of gate-up: rows 0..16 are gate, so a flip in word 0 is in gate; scale word 0 byte 0 is gate row 0.
        assert!(fails.contains(&proj), "flip at {at} not seen in proj {proj}: {c:?}");
        let diff = if code { c[proj].code_diff } else { c[proj].scale_diff };
        assert!(diff.is_some());
    }
    // The first byte flipped at tile (0, 0), word 0 byte 0 lands in gate row 0, k 0..2: file offset 0 of gate codes.
    let mut bad = s.slot.clone();
    bad[0] ^= 0x01;
    let c = check_expert(&bad, &s2, &s.src);
    assert_eq!(c[0].code_diff, Some(0));
    assert!(c[1].pass() && c[2].pass());

    // scale2 differing in one bit.
    let mut s2b = s2;
    s2b[1][3] ^= 1;
    let c = check_expert(&s.slot, &s2b, &s.src);
    assert!(c[0].pass() && !c[1].pass() && c[2].pass());
}

fn synth_mtp(rng: &mut Rng) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    (rng.bf16s(INTER * HIDDEN), rng.bf16s(INTER * HIDDEN), rng.bf16s(HIDDEN * INTER))
}

fn slot_t8(gate: &[u16], up: &[u16], down: &[u16]) -> Vec<u8> {
    let (sg, su, sd) = (block_scales(gate, INTER, HIDDEN), block_scales(up, INTER, HIDDEN), block_scales(down, HIDDEN, INTER));
    let mut slot = pack_t8(&[gate, up], &[&sg, &su], true, A_UNITS, HIDDEN);
    assert_eq!(slot.len(), SHARED_GU_BYTES);
    slot.extend(pack_t8(&[down], &[&sd], false, B_UNITS, INTER));
    assert_eq!(slot.len(), SHARED_BYTES);
    slot
}

#[test]
fn e4m3_tables() {
    assert_eq!(e4m3(0x7e), 448.0);
    assert_eq!(e4m3(0x01), 2f32.powi(-9));
    assert_eq!(e4m3(0x38), 1.0);
    assert!(e4m3(0x7f).is_nan() && e4m3(0xff).is_nan());
    for c in 0u8..0x7f {
        assert_eq!(enc_e4m3(e4m3(c)), c);
        assert_eq!(enc_e4m3(-e4m3(c)), c | 0x80);
    }
    // Half a spacing: 1.0 has spacing 1/8, 2^-7 (subnormal range) has 2^-9, 300 has 32.
    assert_eq!(e4m3_half_ulp(1.0), 2f32.powi(-4));
    assert_eq!(e4m3_half_ulp(1.99), 2f32.powi(-4));
    assert_eq!(e4m3_half_ulp(2.0), 2f32.powi(-3));
    assert_eq!(e4m3_half_ulp(2f32.powi(-7)), 2f32.powi(-10));
    assert_eq!(e4m3_half_ulp(300.0), 16.0);
    assert_eq!(e4m3_half_ulp(448.0), 16.0);
    // The bound is real: the encoder's error never exceeds it, over a sweep.
    for i in 0..20000 {
        let x = i as f32 * 0.0225 + 0.0003;
        let err = (e4m3(enc_e4m3(x)) - x.min(448.0)).abs();
        assert!(err <= e4m3_half_ulp(x) * (1.0 + 1e-4), "x {x} err {err}");
    }
}

#[test]
fn t8_inverse_recovers_codes_and_scales_exactly() {
    let mut rng = Rng(0x7788_99aa_bbcc_ddee);
    let (gate, up, down) = synth_mtp(&mut rng);
    let slot = slot_t8(&gate, &up, &down);
    let gu = unpack_t8(&slot[..SHARED_GU_BYTES], true, A_UNITS, HIDDEN);
    assert_eq!((gu.scale_conflicts, gu.scale_missing), (0, 0));
    assert_eq!(gu.scales[0], block_scales(&gate, INTER, HIDDEN));
    assert_eq!(gu.scales[1], block_scales(&up, INTER, HIDDEN));
    // Every code is the encoder's code for its element.
    for (m, src) in [(0, &gate), (1, &up)] {
        for i in (0..INTER * HIDDEN).step_by(7) {
            let (r, c) = (i / HIDDEN, i % HIDDEN);
            let scale = gu.scales[m][(r / 128) * (HIDDEN / 128) + c / 128];
            assert_eq!(gu.codes[m][i], enc_e4m3((bf16(src[i]) / scale).clamp(-448.0, 448.0)), "matrix {m} element {i}");
        }
    }
    let dn = unpack_t8(&slot[SHARED_GU_BYTES..], false, B_UNITS, INTER);
    assert_eq!((dn.scale_conflicts, dn.scale_missing), (0, 0));
    assert_eq!(dn.scales[0], block_scales(&down, HIDDEN, INTER));
}

#[test]
fn mtp_passes_within_bound_and_proves_split() {
    let mut rng = Rng(0x1357_9bdf_0246_8ace);
    let (gate, up, down) = synth_mtp(&mut rng);
    let c = check_mtp_expert(&slot_t8(&gate, &up, &down), &gate, &up, &down);
    for s in &c.stats {
        assert_eq!(s.bad, 0);
        assert!(s.max_err > 0.0, "lossy by design, so some error remains");
        assert!(s.worst_ratio <= 1.0, "{s:?}");
    }
    assert_eq!(c.scale_inexact, 0);
    assert!(c.within_bound() && c.split_proven() && c.pass(), "swapped {:?}, stats {:?}", c.swapped, c.stats);
    assert!(c.swapped[0] > 3.0 * c.stats[0].max_err, "the swapped error is clearly larger");
}

#[test]
fn mtp_detects_swapped_split_and_flipped_codes() {
    let mut rng = Rng(0x2468_ace0_1357_9bdf);
    let (gate, up, down) = synth_mtp(&mut rng);
    // Packed with gate and up exchanged, as a wrong split of the fused tensor would: checked against the right sources.
    let swapped_slot = slot_t8(&up, &gate, &down);
    let c = check_mtp_expert(&swapped_slot, &gate, &up, &down);
    assert!(!c.within_bound(), "the exchanged matrices are far outside the bound: {:?}", c.stats);
    assert!(!c.pass());

    // A source where gate equals up cannot prove the split: within bound, but not proven.
    let slot = slot_t8(&gate, &gate, &down);
    let c = check_mtp_expert(&slot, &gate, &gate, &down);
    assert!(c.within_bound() && !c.split_proven() && !c.pass());

    // A flipped exponent bit of one code byte, in the gate-up tiles and in the down tiles.
    let good = slot_t8(&gate, &up, &down);
    for at in [5usize, SHARED_GU_BYTES + 37 * 16 + 5] {
        let mut bad = good.clone();
        bad[at] ^= 0x40;
        let c = check_mtp_expert(&bad, &gate, &up, &down);
        assert!(!c.pass(), "flip at {at} went unseen: {:?}", c.stats);
    }
    // A flipped bit in a stored block scale: the dequantized block moves out of its bound (or conflicts with the
    // other tile that carries the same block scale).
    let mut bad = good.clone();
    bad[128 * 16 + 2] ^= 0x01; // tile 0 scale uint4, word 0 (gate row 0's block), high mantissa byte
    let c = check_mtp_expert(&bad, &gate, &up, &down);
    assert!(!c.pass() && c.scale_conflicts > 0, "scale conflicts {}", c.scale_conflicts);
}

// ---- the whole path on files: header, offsets, safetensors ranges ----------------------------------------------------

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A one-shard safetensors file: `(name, dtype, shape, data)` in order.
fn write_safetensors(path: &std::path::Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
    let mut at = 0;
    let mut h = String::from("{");
    for (i, (n, d, s, b)) in tensors.iter().enumerate() {
        let shape: Vec<String> = s.iter().map(|x| x.to_string()).collect();
        h += &format!("{}\"{n}\":{{\"dtype\":\"{d}\",\"shape\":[{}],\"data_offsets\":[{at},{}]}}", if i > 0 { "," } else { "" }, shape.join(","), at + b.len());
        at += b.len();
    }
    h += "}";
    while h.len() % 8 != 0 {
        h.push(' ');
    }
    let mut f = (h.len() as u64).to_le_bytes().to_vec();
    f.extend(h.as_bytes());
    for t in tensors {
        f.extend(&t.3);
    }
    std::fs::write(path, f).unwrap();
}

fn fnv1a(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))
}

/// A `.dgxw` file as the header documentation in src/dgxw.rs describes it.
fn write_pack(path: &std::path::Path, revision: &str, m: &Manifest, blobs: &[(&str, Vec<u8>)]) {
    let mut h = Vec::new();
    h.extend(b"DGXW0001");
    h.extend(LAYOUT_VERSION.to_le_bytes());
    h.extend(0u32.to_le_bytes());
    let mut rev = [0u8; 64];
    rev[..revision.len()].copy_from_slice(revision.as_bytes());
    h.extend(rev);
    h.extend(0u64.to_le_bytes());
    let offs = region_offsets(m);
    for r in REGIONS {
        h.extend(offs[r as usize].to_le_bytes());
        h.extend(m.region_bytes[r as usize].to_le_bytes());
    }
    h.extend((m.entries.len() as u32).to_le_bytes());
    for e in &m.entries {
        h.extend((e.name.len() as u16).to_le_bytes());
        h.extend(e.name.as_bytes());
        h.push(e.region as u8);
        h.extend(e.offset.to_le_bytes());
        h.extend(e.bytes.to_le_bytes());
    }
    let len = h.len() as u32;
    h[12..16].copy_from_slice(&len.to_le_bytes());
    let hash = fnv1a(&h[88..]);
    h[80..88].copy_from_slice(&hash.to_le_bytes());
    assert!(h.len() as u64 <= HEADER_BYTES);
    let f = File::create(path).unwrap();
    let end = offs[Region::MtpExperts as usize] + m.region_bytes[Region::MtpExperts as usize];
    f.set_len(end).unwrap();
    f.write_all_at(&h, 0).unwrap();
    for (name, data) in blobs {
        let e = m.get(name).unwrap();
        assert_eq!(e.bytes as usize, data.len());
        f.write_all_at(data, offs[e.region as usize] + e.offset).unwrap();
    }
}

#[test]
fn verify_on_files_passes_then_fails_on_a_flipped_pack_byte() {
    let mut rng = Rng(0x5555_aaaa_3333_cccc);
    const REV: &str = "8e5a3e90feedfacecafebeef0123456789abcdef";
    let work = dir("pack_verify_e2e");
    let ck = work.join(REV);
    std::fs::create_dir_all(&ck).unwrap();

    // Checkpoint: layer 0 experts 0 and 1, and a two-expert fused MTP tensor pair.
    let experts = [synth_expert(&mut rng), synth_expert(&mut rng)];
    let mut tensors = Vec::new();
    for (e, x) in experts.iter().enumerate() {
        let p = format!("model.language_model.layers.0.mlp.experts.{e}.");
        for (q, proj) in PROJ.iter().enumerate() {
            let (n, k) = if q < 2 { (INTER, HIDDEN) } else { (HIDDEN, INTER) };
            tensors.push((format!("{p}{proj}.weight"), "U8", vec![n, k / 2], x.src.codes[q].clone()));
            tensors.push((format!("{p}{proj}.weight_scale"), "F8_E4M3", vec![n, k / 16], x.src.scales[q].clone()));
            tensors.push((format!("{p}{proj}.weight_scale_2"), "F32", vec![], x.src.scale2[q].to_vec()));
        }
    }
    let mtp: Vec<_> = (0..2).map(|_| synth_mtp(&mut rng)).collect();
    let gu: Vec<u16> = mtp.iter().flat_map(|(g, u, _)| g.iter().chain(u.iter()).copied()).collect();
    let dn: Vec<u16> = mtp.iter().flat_map(|(_, _, d)| d.iter().copied()).collect();
    tensors.push(("mtp.layers.0.mlp.experts.gate_up_proj".into(), "BF16", vec![2, 2 * INTER, HIDDEN], bf16_bytes(&gu)));
    tensors.push(("mtp.layers.0.mlp.experts.down_proj".into(), "BF16", vec![2, HIDDEN, INTER], bf16_bytes(&dn)));
    write_safetensors(&ck.join("model-00001-of-00001.safetensors"), &tensors);

    // Pack: the same experts in slots 0 and 1, scale2 as [slot][3] f32, MTP experts in T8.
    let mut m = Manifest::default();
    m.add("L0.moe.experts", Region::Experts, (2 * EXPERT_BYTES) as u64);
    m.add("L0.moe.scale2", Region::Dense, 24);
    m.add("mtp.L0.moe.experts", Region::MtpExperts, (2 * SHARED_BYTES) as u64);
    let ex: Vec<u8> = experts.iter().flat_map(|x| x.slot.iter().copied()).collect();
    let s2: Vec<u8> = experts.iter().flat_map(|x| x.src.scale2.iter().flatten().copied()).collect();
    let mt: Vec<u8> = mtp.iter().flat_map(|(g, u, d)| slot_t8(g, u, d)).collect();
    let pack_path = work.join("x.dgxw.partial");
    write_pack(&pack_path, REV, &m, &[("L0.moe.experts", ex), ("L0.moe.scale2", s2), ("mtp.L0.moe.experts", mt)]);

    let ix = CheckpointIndex::open(&ck).unwrap();
    let opts = Opts { layers: vec![0], experts: vec![0, 1], mtp_experts: vec![0, 1], dense: false };
    let pack = Pack::open(&pack_path).unwrap();
    assert_eq!(pack.revision, REV);
    let mut log = Vec::new();
    let t = verify(&pack, &ix, &opts, &mut log).unwrap();
    let log = String::from_utf8(log).unwrap();
    assert_eq!(t, Tally { routed_checks: 6, bytes: 2 * (3 * 4 + 2 * (INTER * HIDDEN / 2 + INTER * HIDDEN / 16) + HIDDEN * INTER / 2 + HIDDEN * INTER / 16) as u64, mtp: 2, fails: 0 }, "{log}");
    assert_eq!(log.matches(": PASS").count(), 6 + 2, "{log}");
    assert!(log.contains("layer 0 expert 1 down_proj: PASS"), "{log}");

    // An expert or layer the pack does not hold is a read error, not a mismatch.
    assert!(verify(&pack, &ix, &Opts { layers: vec![0], experts: vec![2], mtp_experts: vec![], dense: false }, &mut Vec::new()).is_err());
    assert!(verify(&pack, &ix, &Opts { layers: vec![1], experts: vec![0], mtp_experts: vec![], dense: false }, &mut Vec::new()).is_err());

    // Flip one code byte of expert 1 in the pack file (gate-up tile 0, uint4 40: tile row 2, so gate_proj): exactly
    // that one check fails.
    let offs = region_offsets(&m);
    let e = m.get("L0.moe.experts").unwrap();
    let at = offs[Region::Experts as usize] + e.offset + (EXPERT_BYTES + 16 * 40) as u64; // gate-up tile of slice 0, word 40
    let f = std::fs::OpenOptions::new().read(true).write(true).open(&pack_path).unwrap();
    let mut b = [0u8; 1];
    f.read_exact_at(&mut b, at).unwrap();
    f.write_all_at(&[b[0] ^ 0x20], at).unwrap();
    drop(f);
    let pack = Pack::open(&pack_path).unwrap();
    let mut log = Vec::new();
    let t = verify(&pack, &ix, &opts, &mut log).unwrap();
    let log = String::from_utf8(log).unwrap();
    assert_eq!(t.fails, 1, "{log}");
    let fail_lines: Vec<&str> = log.lines().filter(|l| l.contains("FAIL")).collect();
    assert_eq!(fail_lines.len(), 1, "{log}");
    assert!(fail_lines[0].starts_with("layer 0 expert 1 "), "{log}");
    assert!(fail_lines[0].contains("codes differ at byte"), "{log}");

    // A pack from another checkpoint revision, or a file that is not a pack, is refused.
    assert!(Pack::open(&ck.join("model-00001-of-00001.safetensors")).is_err());
}

#[test]
fn arguments() {
    let a = |v: &[&str]| parse_args(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    let (p, o) = a(&["x.dgxw", "--layers", "0,20,36", "--experts", "0,1,127,255", "--mtp-experts", "0,255"]).unwrap();
    assert_eq!((p.as_str(), o.layers, o.experts, o.mtp_experts), ("x.dgxw", vec![0, 20, 36], vec![0, 1, 127, 255], vec![0, 255]));
    assert!(a(&[]).is_err() && a(&["a", "b"]).is_err() && a(&["a", "--nope"]).is_err() && a(&["a", "--layers"]).is_err() && a(&["a", "--layers", "x"]).is_err());
}
