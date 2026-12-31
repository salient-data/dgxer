//! QSA kernels against `tests/data/qsa_ref.bin`, the expected outputs of a NumPy
//! reference (see crates/TEST-FIXTURES.md). Prepare uses layer 3's norm weights; selection
//! and attention use synthetic caches generated here with the reference's hash.

mod common;

use std::sync::Arc;

use common::*;
use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::names;

const NQ: usize = dgx_shapes::NQ;
const NKV: usize = dgx_shapes::NKV;
const HD: usize = dgx_shapes::HEAD_DIM;
const IH: usize = 4;
const ID: usize = 128;
/// One row of the projections: q and its gate, k, v, the indexer's queries and its key. 13952 for Qwen3.8, 9856 for Qwen4.
const PROJ_W: usize = NQ * 2 * HD + 2 * NKV * HD + IH * ID + ID;
const PAGE: usize = 64;
const CK_PER_PAGE: usize = 16;
const RING: usize = dgx_kernels::QSA_RING_ROWS;
/// Slots of the reference's ring: position p in slot p % 16.
const REF_RING: usize = 16;
const TOPK: usize = 512;
const NSPLIT: usize = 24;

const S_KV: u32 = 1;
const S_CK: u32 = 2;
const S_IQ: u32 = 3;
const S_Q: u32 = 4;
const S_GATE: u32 = 5;

// --- synthetic data, as in the Python reference ----------------------------------

fn mix32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    x
}

fn synth_hash(stream: u32, seq: u32, idx: u32) -> u32 {
    mix32(idx ^ mix32(stream * 1000 + seq))
}

fn synth_coarse(stream: u32, seq: u32, idx: u32) -> u8 {
    let h = synth_hash(stream, seq, idx);
    ((h & 0x80) | ((5 + (h >> 8) % 3) << 3) | ((h >> 12) & 7)) as u8
}

fn synth_fp8(stream: u32, seq: u32, idx: u32) -> u8 {
    let h = synth_hash(stream, seq, idx);
    ((h & 0x80) | (((h >> 8) % 9) << 3) | ((h >> 12) & 7)) as u8
}

fn synth_bf16(stream: u32, seq: u32, idx: u32) -> u16 {
    let h = synth_hash(stream, seq, idx);
    (((h & 1) << 15) | ((124 + (h >> 1) % 5) << 7) | ((h >> 8) & 0x7f)) as u16
}

// --- storage formats ----------------------------------------------------------------

/// f32 -> FP8 E4M3 code, round to nearest even, saturating at 448.
fn f32_to_fp8(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80 } else { 0 };
    let a = x.abs();
    let mut best = 0u8;
    for c in 0..=0x7eu8 {
        let (v, bv) = (fp8_to_f32(c), fp8_to_f32(best));
        let (d, bd) = ((v - a).abs(), (bv - a).abs());
        if d < bd || (d == bd && c & 1 == 0 && best & 1 == 1) {
            best = c;
        }
    }
    sign | best
}

/// Storage element of a cache or activation: BF16 or FP8 codes.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Fmt {
    Bf16,
    Fp8,
}

impl Fmt {
    fn bytes(self) -> usize {
        if self == Fmt::Bf16 { 2 } else { 1 }
    }
    fn encode(self, x: f32) -> u16 {
        if self == Fmt::Bf16 { f32_to_bf16(x) } else { f32_to_fp8(x) as u16 }
    }
    fn read(self, buf: &[u8], i: usize) -> u16 {
        if self == Fmt::Bf16 { u16::from_le_bytes([buf[2 * i], buf[2 * i + 1]]) } else { buf[i] as u16 }
    }
    fn write(self, buf: &mut [u8], i: usize, code: u16) {
        if self == Fmt::Bf16 {
            buf[2 * i..2 * i + 2].copy_from_slice(&code.to_le_bytes());
        } else {
            buf[i] = code as u8;
        }
    }
}

/// Codes of the same sign that are at most one step apart (one ULP).
fn close(a: u16, b: u16, sign_bit: u16) -> bool {
    a == b || ((a & sign_bit) == (b & sign_bit) && (a as i32 - b as i32).abs() <= 1)
}

fn sign_bit(f: Fmt) -> u16 {
    if f == Fmt::Bf16 { 0x8000 } else { 0x80 }
}

fn i4(v: &[[i32; 4]]) -> Vec<i32> {
    v.iter().flatten().copied().collect()
}

fn launch(stream: &Stream, m: &Arc<Module>, name: &std::ffi::CStr, grid: (u32, u32, u32), block: u32, smem: u32, params: &mut [*mut std::ffi::c_void]) {
    let f = m.function(name).unwrap();
    if smem > 48 * 1024 {
        f.set_max_dynamic_shared_mem(smem).unwrap();
    }
    let cfg = LaunchConfig { grid, block: (block, 1, 1), shared_mem_bytes: smem, pdl: false };
    unsafe { stream.launch(&f, &cfg, params).unwrap() };
}

// --- prepare ---------------------------------------------------------------------------

struct PrepFixture {
    weights: Vec<Vec<u16>>,
    k_scale: f32,
    v_scale: f32,
    seqs: Vec<(usize, usize, usize)>,
    pos_lo: usize,
    table: Vec<u16>,
    rows: Vec<u16>,
    ring: Vec<Vec<u16>>,
    q_out: Vec<f32>,
    iq_out: Vec<f32>,
    kv: Vec<((usize, usize, usize), Vec<f32>)>,
    ck: Vec<((usize, usize), Vec<f32>)>,
    new_ring: Vec<Vec<u16>>,
}

struct CtxCase {
    name: String,
    ix16: bool,
    kv16: bool,
    shared_iq: bool,
    k_scale: f32,
    v_scale: f32,
    seqs: Vec<(usize, usize, usize, u32)>,
    sel: Vec<Vec<i32>>,
    out: Vec<Vec<u16>>,
}

fn load() -> (PrepFixture, Vec<CtxCase>) {
    let bytes = fixture("qsa_ref.bin");
    let mut r = Reader(&bytes);
    assert_eq!(r.take(8), b"QSAREF02");
    let weights = vec![r.u16s(HD), r.u16s(HD), r.u16s(ID), r.u16s(ID)];
    let k_scale = f32::from_bits(r.u32());
    let v_scale = f32::from_bits(r.u32());
    let (n_seq, n_rows) = (r.u32() as usize, r.u32() as usize);
    let seqs: Vec<_> = (0..n_seq).map(|_| (r.u32() as usize, r.u32() as usize, r.u32() as usize)).collect();
    let (pos_lo, pos_hi) = (r.u32() as usize, r.u32() as usize);
    let table = r.u16s((pos_hi - pos_lo) * 64);
    let rows = r.u16s(n_rows * PROJ_W);
    let ring = (0..n_seq).map(|_| r.u16s(REF_RING * ID)).collect();
    let q_out = r.f32s(n_rows * NQ * HD);
    let iq_out = r.f32s(n_rows * IH * ID);
    let n_kv = r.u32() as usize;
    let kv = (0..n_kv).map(|_| ((r.u32() as usize, r.u32() as usize, r.u32() as usize), r.f32s(2 * HD))).collect();
    let n_ck = r.u32() as usize;
    let ck = (0..n_ck).map(|_| ((r.u32() as usize, r.u32() as usize), r.f32s(ID))).collect();
    let new_ring = (0..n_seq).map(|_| r.u16s(REF_RING * ID)).collect();
    let prep = PrepFixture { weights, k_scale, v_scale, seqs, pos_lo, table, rows, ring, q_out, iq_out, kv, ck, new_ring };

    let n_cases = r.u32() as usize;
    let mut cases = vec![];
    for _ in 0..n_cases {
        let len = r.u32() as usize;
        let name = String::from_utf8(r.bytes(len)).unwrap();
        let (ix16, kv16, shared_iq) = (r.u32() != 0, r.u32() != 0, r.u32() != 0);
        let k_scale = f32::from_bits(r.u32());
        let v_scale = f32::from_bits(r.u32());
        let n = r.u32() as usize;
        let seqs: Vec<_> =
            (0..n).map(|_| (r.u32() as usize, r.u32() as usize, r.u32() as usize, r.u32())).collect();
        let rows: usize = seqs.iter().map(|s| s.1).sum();
        let (mut sel, mut out) = (vec![], vec![]);
        for _ in 0..rows {
            let n_sel = r.u32() as usize;
            sel.push(r.i32s(TOPK)[..n_sel].to_vec());
            out.push(r.u16s(NQ * HD));
        }
        cases.push(CtxCase { name, ix16, kv16, shared_iq, k_scale, v_scale, seqs, sel, out });
    }
    assert!(r.done());
    (prep, cases)
}

/// Physical page of logical page `lp` of sequence `s`: interleaved and reversed, so
/// a kernel that ignores the table reads the wrong data.
fn phys(lp: usize, s: usize, n_seq: usize, pages: usize) -> usize {
    pages - 1 - (lp * n_seq + s)
}

fn run_prep(fx: &PrepFixture, kv_fmt: Fmt, ix_fmt: Fmt) {
    let (ctx, module) = setup();
    let stream = Stream::new(&ctx).unwrap();
    let n_seq = fx.seqs.len();
    let n_rows = fx.rows.len() / PROJ_W;
    let tw = 80usize;
    let pages = n_seq * tw + 1;
    let table: Vec<i32> = (0..n_seq).flat_map(|s| (0..tw).map(move |lp| phys(lp, s, n_seq, pages) as i32)).collect();
    let seqs: Vec<[i32; 4]> = fx.seqs.iter().enumerate().map(|(s, &(a, n, p))| [a as i32, n as i32, p as i32, (s + 1) as i32]).collect();
    let mut cos_sin = vec![0u16; (fx.pos_lo + fx.table.len() / 64) * 64];
    cos_sin[fx.pos_lo * 64..].copy_from_slice(&fx.table);
    let mut ring = vec![0u16; RING * ID];
    for (r, &(_, _, p0)) in fx.ring.iter().zip(&fx.seqs) {
        let at = ring.len();
        ring.resize(at + RING * ID, 0);
        for p in p0.saturating_sub(REF_RING)..p0 {
            ring[at + p % RING * ID..][..ID].copy_from_slice(&r[p % REF_RING * ID..][..ID]);
        }
    }

    let proj_d = upload(&ctx, &fx.rows);
    let seqs_d = upload(&ctx, &i4(&seqs));
    let table_d = upload(&ctx, &table);
    let cs_d = upload(&ctx, &cos_sin);
    let w: Vec<DeviceBuffer<u16>> = fx.weights.iter().map(|w| upload(&ctx, w)).collect();
    let q_out = zeros::<u16>(&ctx, n_rows * NQ * HD);
    let iq_out = zeros::<u8>(&ctx, n_rows * IH * ID * ix_fmt.bytes());
    let kv = zeros::<u8>(&ctx, pages * NKV * PAGE * 2 * HD * kv_fmt.bytes());
    let ck = zeros::<u8>(&ctx, pages * CK_PER_PAGE * ID * ix_fmt.bytes());
    let ring_d = upload(&ctx, &ring);

    let name = match (kv_fmt, ix_fmt) {
        (Fmt::Fp8, Fmt::Fp8) => names::QSA_PREP_KV8_IX8,
        (Fmt::Fp8, Fmt::Bf16) => names::QSA_PREP_KV8_IX16,
        (Fmt::Bf16, Fmt::Fp8) => names::QSA_PREP_KV16_IX8,
        (Fmt::Bf16, Fmt::Bf16) => names::QSA_PREP_KV16_IX16,
    };
    let (pp, stride, sp, ns, tp, twi, csp) =
        (proj_d.device_ptr(), PROJ_W as i32, seqs_d.device_ptr(), n_seq as i32, table_d.device_ptr(), tw as i32, cs_d.device_ptr());
    let (w0, w1, w2, w3) = (w[0].device_ptr(), w[1].device_ptr(), w[2].device_ptr(), w[3].device_ptr());
    let (ks, vs) = (fx.k_scale, fx.v_scale);
    let (qo, iqo, kvp, ckp, rp) = (q_out.device_ptr(), iq_out.device_ptr(), kv.device_ptr(), ck.device_ptr(), ring_d.device_ptr());
    launch(&stream, &module, name, ((n_seq + n_rows) as u32, 1, 1), 256, 0,
        &mut args![pp, stride, sp, ns, tp, twi, csp, w0, w1, w2, w3, ks, vs, qo, iqo, kvp, ckp, rp]);
    stream.synchronize().unwrap();

    let tag = format!("{kv_fmt:?} KV, {ix_fmt:?} indexer");
    // Main q: BF16, within one ULP of the reference.
    let q = q_out.to_vec().unwrap();
    let bad = q.iter().zip(&fx.q_out).filter(|&(&g, &w)| !close(g, f32_to_bf16(w), 0x8000)).count();
    assert_eq!(bad, 0, "{tag}: q_out");
    let exact = q.iter().zip(&fx.q_out).filter(|&(&g, &w)| g == f32_to_bf16(w)).count();
    println!("{tag}: q_out {exact}/{} exact, rest within 1 ULP", q.len());

    let check = |what: &str, got: &[u8], want: &[f32], fmt: Fmt| {
        let mut exact = 0;
        for (i, &w) in want.iter().enumerate() {
            let (g, e) = (fmt.read(got, i), fmt.encode(w));
            assert!(close(g, e, sign_bit(fmt)), "{tag}: {what}[{i}] got {g:#x} want {e:#x} ({w})");
            exact += (g == e) as usize;
        }
        println!("{tag}: {what} {exact}/{} exact, rest within 1 ULP", want.len());
    };
    check("indexer q", &iq_out.to_vec().unwrap(), &fx.iq_out, ix_fmt);

    let kv_h = kv.to_vec().unwrap();
    let eb = kv_fmt.bytes();
    let mut got = vec![];
    let mut want = vec![];
    for &((s, pos, h), ref vals) in &fx.kv {
        let page = phys(pos / PAGE, s, n_seq, pages);
        let off = ((page * NKV + h) * PAGE + pos % PAGE) * 2 * HD * eb;
        got.extend_from_slice(&kv_h[off..off + 2 * HD * eb]);
        want.extend_from_slice(vals);
    }
    check("kv append", &got, &want, kv_fmt);

    let ck_h = ck.to_vec().unwrap();
    let eb = ix_fmt.bytes();
    let (mut got, mut want) = (vec![], vec![]);
    for &((s, b), ref vals) in &fx.ck {
        let page = phys(b / CK_PER_PAGE, s, n_seq, pages);
        let off = (page * CK_PER_PAGE + b % CK_PER_PAGE) * ID * eb;
        got.extend_from_slice(&ck_h[off..off + ID * eb]);
        want.extend_from_slice(vals);
    }
    check("compressed keys", &got, &want, ix_fmt);
    // No other compressed key was written.
    let nonzero = ck_h.iter().filter(|&&b| b != 0).count();
    assert!(nonzero <= fx.ck.len() * ID * eb, "{tag}: stray compressed-key writes");

    let ring_h = ring_d.to_vec().unwrap();
    for s in 0..n_seq {
        let end = fx.seqs[s].2 + fx.seqs[s].1;
        for p in end.saturating_sub(REF_RING)..end {
            assert_eq!(&ring_h[((s + 1) * RING + p % RING) * ID..][..ID], &fx.new_ring[s][p % REF_RING * ID..][..ID], "{tag}: seq {s}: the key of position {p}");
        }
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn qsa_prep_matches_reference() {
    let (fx, _) = load();
    for kv in [Fmt::Fp8, Fmt::Bf16] {
        for ix in [Fmt::Fp8, Fmt::Bf16] {
            run_prep(&fx, kv, ix);
        }
    }
}

/// All that one prepare launch writes: q, indexer q, KV, compressed keys, ring.
type Prepared = (Vec<u16>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u16>);

/// Runs a prepare kernel over the fixture's rows with the rotary table `cos_sin`; `entries` (one per sequence) picks the
/// `qsa_prep_mm_*` kernel.
fn prepare(fx: &PrepFixture, kv_fmt: Fmt, ix_fmt: Fmt, cos_sin: &[u16], entries: Option<&dyn Fn(&Arc<Context>) -> (Vec<[i32; 4]>, Vec<DeviceBuffer<u16>>)>) -> Prepared {
    let (ctx, module) = setup();
    let stream = Stream::new(&ctx).unwrap();
    let (n_seq, n_rows, tw) = (fx.seqs.len(), fx.rows.len() / PROJ_W, 80usize);
    let pages = n_seq * tw + 1;
    let table: Vec<i32> = (0..n_seq).flat_map(|s| (0..tw).map(move |lp| phys(lp, s, n_seq, pages) as i32)).collect();
    let seqs: Vec<[i32; 4]> = fx.seqs.iter().enumerate().map(|(s, &(a, n, p))| [a as i32, n as i32, p as i32, s as i32]).collect();
    // Raw keys of the positions before each sequence's first row: any fixed values do.
    let ring: Vec<u16> = (0..n_seq * RING * ID).map(|i| synth_bf16(S_IQ, 9, i as u32)).collect();
    let (proj_d, seqs_d, table_d, cs_d, ring_d) = (upload(&ctx, &fx.rows), upload(&ctx, &i4(&seqs)), upload(&ctx, &table), upload(&ctx, cos_sin), upload(&ctx, &ring));
    let w: Vec<DeviceBuffer<u16>> = fx.weights.iter().map(|w| upload(&ctx, w)).collect();
    let q_out = zeros::<u16>(&ctx, n_rows * NQ * HD);
    let iq_out = zeros::<u8>(&ctx, n_rows * IH * ID * ix_fmt.bytes());
    let kv = zeros::<u8>(&ctx, pages * NKV * PAGE * 2 * HD * kv_fmt.bytes());
    let ck = zeros::<u8>(&ctx, pages * CK_PER_PAGE * ID * ix_fmt.bytes());
    let (pp, stride, sp, ns, tp, twi, csp) =
        (proj_d.device_ptr(), PROJ_W as i32, seqs_d.device_ptr(), n_seq as i32, table_d.device_ptr(), tw as i32, cs_d.device_ptr());
    let (w0, w1, w2, w3) = (w[0].device_ptr(), w[1].device_ptr(), w[2].device_ptr(), w[3].device_ptr());
    let (ks, vs) = (fx.k_scale, fx.v_scale);
    let (qo, iqo, kvp, ckp, rp) = (q_out.device_ptr(), iq_out.device_ptr(), kv.device_ptr(), ck.device_ptr(), ring_d.device_ptr());
    let grid = ((n_seq + n_rows) as u32, 1, 1);
    let name = |mm: bool| match (kv_fmt, ix_fmt, mm) {
        (Fmt::Fp8, Fmt::Fp8, false) => names::QSA_PREP_KV8_IX8,
        (Fmt::Fp8, Fmt::Bf16, false) => names::QSA_PREP_KV8_IX16,
        (Fmt::Bf16, Fmt::Fp8, false) => names::QSA_PREP_KV16_IX8,
        (Fmt::Bf16, Fmt::Bf16, false) => names::QSA_PREP_KV16_IX16,
        (Fmt::Fp8, Fmt::Fp8, true) => names::QSA_PREP_MM_KV8_IX8,
        (Fmt::Fp8, Fmt::Bf16, true) => names::QSA_PREP_MM_KV8_IX16,
        (Fmt::Bf16, Fmt::Fp8, true) => names::QSA_PREP_MM_KV16_IX8,
        (Fmt::Bf16, Fmt::Bf16, true) => names::QSA_PREP_MM_KV16_IX16,
    };
    match entries {
        None => launch(&stream, &module, name(false), grid, 256, 0, &mut args![pp, stride, sp, ns, tp, twi, csp, w0, w1, w2, w3, ks, vs, qo, iqo, kvp, ckp, rp]),
        Some(make) => {
            let (e, _rows) = make(&ctx);
            let e_d = upload(&ctx, &i4(&e));
            let ep = e_d.device_ptr();
            launch(&stream, &module, name(true), grid, 256, 0, &mut args![pp, stride, sp, ns, tp, twi, csp, w0, w1, w2, w3, ks, vs, qo, iqo, kvp, ckp, rp, ep]);
            stream.synchronize().unwrap();
        }
    }
    stream.synchronize().unwrap();
    (q_out.to_vec().unwrap(), iq_out.to_vec().unwrap(), kv.to_vec().unwrap(), ck.to_vec().unwrap(), ring_d.to_vec().unwrap())
}

/// The `qsa_prep_mm_*` kernels against the text kernels, bit for bit. With entries of zeros they are the same. With ready
/// rows up to a slot and a delta after it, they equal the text kernel over a table that has those rows in those places.
/// The border falls inside a sequence's rows, once on the first slot of a group of four and once inside a group.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn qsa_prep_mm_matches_the_text_kernel_over_a_rearranged_table() {
    let (fx, _) = load();
    let n_pos = fx.pos_lo + fx.table.len() / 64;
    // A table with every row different, also below the fixture's first position.
    let table: Vec<u16> = (0..n_pos * 64).map(|i| synth_bf16(S_Q, 77, i as u32)).collect();
    for (kv, ix) in [(Fmt::Fp8, Fmt::Fp8), (Fmt::Fp8, Fmt::Bf16), (Fmt::Bf16, Fmt::Fp8), (Fmt::Bf16, Fmt::Bf16)] {
        let text = prepare(&fx, kv, ix, &table, None);
        let zero = |_: &Arc<Context>| (vec![[0i32; 4]; fx.seqs.len()], vec![]);
        assert!(prepare(&fx, kv, ix, &table, Some(&zero)) == text, "{kv:?} KV, {ix:?} indexer: entries of zeros");
        for (s, &(_, n, pos0)) in fx.seqs.iter().enumerate() {
            for end in [(pos0 + n / 2).next_multiple_of(4), (pos0 + n / 2) / 4 * 4 + 2] {
                let (end, delta) = (end.max(1), (end / 3).max(1));
                // Slot p < end: the row of position p on a table of other values. Slot p >= end: the row of p - delta.
                let ready: Vec<u16> = (0..end * 64).map(|i| synth_bf16(S_GATE, 78, i as u32)).collect();
                let mut moved = table.clone();
                moved[..end * 64].copy_from_slice(&ready);
                moved[end * 64..].copy_from_slice(&table[(end - delta) * 64..(n_pos - delta) * 64]);
                let make = |ctx: &Arc<Context>| {
                    let rows = upload(ctx, &ready);
                    let a = rows.device_ptr();
                    let mut e = vec![[0i32; 4]; fx.seqs.len()];
                    e[s] = [a as u32 as i32, (a >> 32) as u32 as i32, end as i32, delta as i32];
                    (e, vec![rows])
                };
                let got = prepare(&fx, kv, ix, &table, Some(&make));
                let want = prepare(&fx, kv, ix, &moved, None);
                // Sequence s has the moved rows, every other sequence the plain ones.
                let mut differs = false;
                for (t, &(a, m, _)) in fx.seqs.iter().enumerate() {
                    let (q, w) = (&got.0[a * NQ * HD..(a + m) * NQ * HD], if t == s { &want.0 } else { &text.0 });
                    assert!(q == &w[a * NQ * HD..(a + m) * NQ * HD], "{kv:?} KV, {ix:?} indexer: sequence {t}'s q, picture in {s} up to {end}");
                    let b = IH * ID * ix.bytes();
                    let w = if t == s { &want.1 } else { &text.1 };
                    assert!(got.1[a * b..(a + m) * b] == w[a * b..(a + m) * b], "{kv:?} KV, {ix:?} indexer: sequence {t}'s indexer q, picture in {s} up to {end}");
                    differs |= t == s && got.1[a * b..(a + m) * b] != text.1[a * b..(a + m) * b];
                }
                assert!(differs, "the picture changes nothing: the case checks nothing");
                // The caches are paged by sequence: page p belongs to sequence (pages - 1 - p) % n_seq.
                let (n_seq, pages) = (fx.seqs.len(), fx.seqs.len() * 80 + 1);
                let (kb, cb) = (NKV * PAGE * 2 * HD * kv.bytes(), CK_PER_PAGE * ID * ix.bytes());
                for p in 0..pages {
                    let from = if (pages - 1 - p) % n_seq == s { &want } else { &text };
                    assert!(got.2[p * kb..(p + 1) * kb] == from.2[p * kb..(p + 1) * kb], "{kv:?} KV, {ix:?} indexer: KV page {p}, picture in {s} up to {end}");
                    assert!(got.3[p * cb..(p + 1) * cb] == from.3[p * cb..(p + 1) * cb], "{kv:?} KV, {ix:?} indexer: keys of page {p}, picture in {s} up to {end}");
                }
                assert!(got.4 == text.4, "the ring holds raw keys, which have no position");
            }
        }
    }
}

/// `fwd_embed_media` writes its rows into all four streams and nothing else.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn embed_media_overwrites_only_its_rows() {
    let (ctx, module) = setup();
    let stream = Stream::new(&ctx).unwrap();
    let (hid, hc) = (dgx_shapes::HIDDEN, dgx_shapes::HC);
    let (rows, first, n) = (7usize, 2usize, 3usize);
    let src: Vec<u16> = (0..n * hid).map(|i| synth_bf16(S_KV, 1, i as u32)).collect();
    let before: Vec<u16> = (0..rows * hid * hc).map(|i| synth_bf16(S_KV, 2, i as u32)).collect();
    let (src_d, x_d) = (upload(&ctx, &src), upload(&ctx, &before));
    let (sp, xp, ldx) = (src_d.device_ptr(), x_d.device_ptr() + (first * hid * hc * 2) as u64, (hid * hc) as i32);
    launch(&stream, &module, names::FWD_EMBED_MEDIA, (n as u32, hc as u32, 1), (hid / 8) as u32, 0, &mut args![sp, xp, ldx]);
    stream.synchronize().unwrap();
    let mut want = before;
    for r in 0..n {
        for h in 0..hc {
            want[((first + r) * hc + h) * hid..][..hid].copy_from_slice(&src[r * hid..][..hid]);
        }
    }
    assert!(x_d.to_vec().unwrap() == want);
}

// --- selection and attention ------------------------------------------------------------

struct Ctx {
    ctx: Arc<Context>,
    module: Arc<Module>,
    stream: Stream,
}

/// How `run_context` runs attention.
#[derive(Clone, Copy, PartialEq)]
enum Attend {
    /// `qsa_attend_*`, one CTA group per sequence (at most 9 rows each).
    Fused,
    /// `fwd_qsa_pieces` then `qsa_attend_*_p2` / `_p4`: two or four pieces per sequence (up to
    /// 18 / 36 rows).
    Pieces(usize),
    /// One launch per row, as one-row steps run it (one sequence only).
    Rows,
    /// `qsa_attend_*_gs` then `qsa_attend_merge_gs`: grid z = G CTAs striding over the sequences (nz = the sequence
    /// count), as a round with idle lanes runs them (the engine's `qsa()`). G is clamped to 1..=n_seq.
    Gs(u32),
}

fn run_context(env: &Ctx, case: &CtxCase, mode: Attend) -> (Vec<Vec<i32>>, Vec<Vec<u16>>, f32) {
    run_context_poisoned(env, case, mode, false, false)
}

/// As `run_context`; with `poison`, every KV slot past a sequence's last row (the unwritten tail of its pages, as a
/// reused page holds stale values) is NaN, alternating with Inf in BF16 KV (FP8 E4M3 has no Inf). With `cow` too,
/// each sequence's last page reaches the cache as a completion-hit follow-up's does ([`cow_page`]): a whole-page copy
/// of the cached completion (stale past max(first row, page start)), then the sequence's rows written into the copy.
fn run_context_poisoned(env: &Ctx, case: &CtxCase, mode: Attend, poison: bool, cow: bool) -> (Vec<Vec<i32>>, Vec<Vec<u16>>, f32) {
    assert!(poison || !cow);
    let ctx = &env.ctx;
    let (ix_fmt, kv_fmt) = (if case.ix16 { Fmt::Bf16 } else { Fmt::Fp8 }, if case.kv16 { Fmt::Bf16 } else { Fmt::Fp8 });
    let n_seq = case.seqs.len();
    let n_rows: usize = case.seqs.iter().map(|s| s.1).sum();
    let max_pos = case.seqs.iter().map(|s| s.2 + s.1).max().unwrap();
    let tw = max_pos.div_ceil(PAGE);
    let pages = n_seq * tw;
    let table: Vec<i32> = (0..n_seq).flat_map(|s| (0..tw).map(move |lp| phys(lp, s, n_seq, pages) as i32)).collect();
    let seqs: Vec<[i32; 4]> = case.seqs.iter().map(|&(a, n, p, _)| [a as i32, n as i32, p as i32, 0]).collect();

    // Caches: every position up to the last row holds synthetic K/V; every complete block a compressed key.
    // With `cow`, one more physical page per sequence (past the table's) holds its cached completion.
    let mut kv = vec![0u8; (pages + if cow { n_seq } else { 0 }) * NKV * PAGE * 2 * HD * kv_fmt.bytes()];
    let mut ck = vec![0u8; pages * CK_PER_PAGE * ID * ix_fmt.bytes()];
    let coarse = |stream, sid, idx| -> u16 {
        let c = synth_coarse(stream, sid, idx);
        if ix_fmt == Fmt::Bf16 { f32_to_bf16(fp8_to_f32(c)) } else { c as u16 }
    };
    for (s, &(_, n, pos0, sid)) in case.seqs.iter().enumerate() {
        let end = pos0 + n;
        for p in 0..end {
            let page = phys(p / PAGE, s, n_seq, pages);
            for h in 0..NKV {
                let base = ((page * NKV + h) * PAGE + p % PAGE) * 2 * HD;
                for j in 0..2 * HD {
                    let idx = ((p * NKV + h) * 2 * HD + j) as u32;
                    let code = if kv_fmt == Fmt::Bf16 { synth_bf16(S_KV, sid, idx) } else { synth_fp8(S_KV, sid, idx) as u16 };
                    kv_fmt.write(&mut kv, base + j, code);
                }
            }
        }
        for p in end..if poison { tw * PAGE } else { end } {
            let page = phys(p / PAGE, s, n_seq, pages);
            for h in 0..NKV {
                let base = ((page * NKV + h) * PAGE + p % PAGE) * 2 * HD;
                for j in 0..2 * HD {
                    let code = if kv_fmt == Fmt::Bf16 { if j % 2 == 0 { 0x7fc0 } else { 0x7f80 } } else { 0x7f };
                    kv_fmt.write(&mut kv, base + j, code);
                }
            }
        }
        for b in 0..end / 4 {
            let page = phys(b / CK_PER_PAGE, s, n_seq, pages);
            let base = (page * CK_PER_PAGE + b % CK_PER_PAGE) * ID;
            for d in 0..ID {
                ix_fmt.write(&mut ck, base + d, coarse(S_CK, sid, (b * ID + d) as u32));
            }
        }
    }
    let mut iq = vec![0u8; n_rows * IH * ID * ix_fmt.bytes()];
    let mut q = vec![0u16; n_rows * NQ * HD];
    let mut proj = vec![0u16; n_rows * PROJ_W];
    for &(start, n, _, sid) in &case.seqs {
        for row in start..start + n {
            let qrow = if case.shared_iq { start } else { row };
            for i in 0..IH * ID {
                ix_fmt.write(&mut iq, row * IH * ID + i, coarse(S_IQ, sid, (qrow * IH * ID + i) as u32));
            }
            for i in 0..NQ * HD {
                let idx = (row * NQ * HD + i) as u32;
                q[row * NQ * HD + i] = synth_bf16(S_Q, sid, idx);
                let (h, d) = (i / HD, i % HD);
                proj[row * PROJ_W + 2 * h * HD + HD + d] = synth_bf16(S_GATE, sid, idx);
            }
        }
    }

    let score_stride = (max_pos / 4).div_ceil(64) * 64;
    let seqs_d = upload(ctx, &i4(&seqs));
    let table_d = upload(ctx, &table);
    let kv_d = upload(ctx, &kv);
    if cow {
        let page_bytes = NKV * PAGE * 2 * HD * kv_fmt.bytes();
        for (s, &(_, n, pos0, _)) in case.seqs.iter().enumerate() {
            let end = pos0 + n;
            let (lp, first) = ((end - 1) / PAGE, (end - 1) / PAGE * PAGE);
            let dst = phys(lp, s, n_seq, pages);
            let split = pos0.max(first) - first;
            cow_page(&kv_d, &kv[dst * page_bytes..][..page_bytes], &stale_row(2 * HD, case.kv16), pages + s, dst, NKV, PAGE, split, end - first);
        }
    }
    let ck_d = upload(ctx, &ck);
    let iq_d = upload(ctx, &iq);
    let q_d = upload(ctx, &q);
    let proj_d = upload(ctx, &proj);
    let scores = zeros::<f32>(ctx, n_rows * score_stride);
    let sel = zeros::<i32>(ctx, n_rows * TOPK);
    let n_sel = zeros::<i32>(ctx, n_rows);
    let tk_scratch = zeros::<i32>(ctx, n_rows * dgx_kernels::QSA_TOPK_SCRATCH_PER_ROW);
    let out = zeros::<u16>(ctx, n_rows * NQ * HD);
    let part = zeros::<f32>(ctx, 4 * n_seq * dgx_kernels::QSA_ATTEND_PART_PER_SEQ);
    let descs = zeros::<i32>(ctx, 4 * n_rows.max(4 * n_seq));

    let (iqp, sp, ns, tp, twi, ckp, scp, sst) = (
        iq_d.device_ptr(), seqs_d.device_ptr(), n_seq as i32, table_d.device_ptr(), tw as i32, ck_d.device_ptr(),
        scores.device_ptr(), score_stride as i32,
    );
    let (selp, nselp, tkp) = (sel.device_ptr(), n_sel.device_ptr(), tk_scratch.device_ptr());
    let (qp, pp, stride, kvp, ks, vs, partp, op) = (
        q_d.device_ptr(), proj_d.device_ptr(), PROJ_W as i32, kv_d.device_ptr(), case.k_scale, case.v_scale,
        part.device_ptr(), out.device_ptr(),
    );
    let (score, score_smem) = if case.ix16 {
        (names::QSA_SELECT_SCORE_IX16, dgx_kernels::QSA_SELECT_SCORE_IX16_SMEM)
    } else {
        (names::QSA_SELECT_SCORE_IX8, dgx_kernels::QSA_SELECT_SCORE_IX8_SMEM)
    };
    let np = if let Attend::Pieces(np) = mode { np } else { 1 };
    let (attend, attend_smem) = match (case.kv16, np) {
        (true, _) if matches!(mode, Attend::Gs(_)) => (names::QSA_ATTEND_KV16_GS, dgx_kernels::under_test().attend_kv16_smem),
        (false, _) if matches!(mode, Attend::Gs(_)) => (names::QSA_ATTEND_KV8_GS, dgx_kernels::under_test().attend_kv8_smem),
        (true, 1) => (names::QSA_ATTEND_KV16, dgx_kernels::under_test().attend_kv16_smem),
        (false, 1) => (names::QSA_ATTEND_KV8, dgx_kernels::under_test().attend_kv8_smem),
        (true, 2) => (names::QSA_ATTEND_KV16_P2, dgx_kernels::under_test().attend_kv16_smem),
        (false, 2) => (names::QSA_ATTEND_KV8_P2, dgx_kernels::under_test().attend_kv8_smem),
        (true, _) => (names::QSA_ATTEND_KV16_P4, dgx_kernels::under_test().attend_kv16_smem),
        (false, _) => (names::QSA_ATTEND_KV8_P4, dgx_kernels::under_test().attend_kv8_smem),
    };
    let dp = descs.device_ptr();
    let start = dgx_gpu::Event::new(ctx).unwrap();
    let stop = dgx_gpu::Event::new(ctx).unwrap();
    start.record(&env.stream).unwrap();
    launch(&env.stream, &env.module, score, (96, 1, 1), 256, score_smem, &mut args![iqp, sp, ns, tp, twi, ckp, scp, sst]);
    launch(&env.stream, &env.module, names::QSA_SELECT_TOPK, (8, n_rows as u32, 1), 256, 0, &mut args![scp, sst, sp, ns, selp, nselp, tkp]);
    match mode {
        Attend::Fused => {
            launch(&env.stream, &env.module, attend, (NSPLIT as u32, NKV as u32, n_seq as u32), 256, attend_smem,
                &mut args![qp, pp, stride, sp, tp, twi, kvp, selp, nselp, ks, vs, partp, op]);
            launch(&env.stream, &env.module, names::QSA_ATTEND_MERGE, (108, NKV as u32, n_seq as u32), 256, 0,
                &mut args![partp, pp, stride, sp, vs, op]);
        }
        Attend::Pieces(np) => {
            let npi = np as i32;
            launch(&env.stream, &env.module, names::FWD_QSA_PIECES, (1, 1, 1), 32, 0, &mut args![sp, ns, npi, dp]);
            launch(&env.stream, &env.module, attend, (NSPLIT as u32, NKV as u32, (np * n_seq) as u32), 256, attend_smem,
                &mut args![qp, pp, stride, dp, tp, twi, kvp, selp, nselp, ks, vs, partp, op]);
            launch(&env.stream, &env.module, names::QSA_ATTEND_MERGE, (108, NKV as u32, (np * n_seq) as u32), 256, 0,
                &mut args![partp, pp, stride, dp, vs, op]);
        }
        Attend::Gs(g) => {
            let (g, nz) = (g.clamp(1, n_seq as u32), n_seq as i32);
            launch(&env.stream, &env.module, attend, (NSPLIT as u32, NKV as u32, g), 256, attend_smem,
                &mut args![qp, pp, stride, sp, tp, twi, kvp, selp, nselp, ks, vs, partp, op, nz]);
            launch(&env.stream, &env.module, names::QSA_ATTEND_MERGE_GS, (108, NKV as u32, g), 256, 0,
                &mut args![partp, pp, stride, sp, vs, op, nz]);
        }
        Attend::Rows => {
            assert_eq!(n_seq, 1, "row launches index the page table as sequence 0");
            launch(&env.stream, &env.module, names::FWD_QSA_ROWS, (1, 1, 1), 32, 0, &mut args![sp, ns, dp]);
            for row in 0..n_rows {
                let rp = dp + (row * 16) as u64;
                launch(&env.stream, &env.module, attend, (NSPLIT as u32, NKV as u32, 1), 256, attend_smem,
                    &mut args![qp, pp, stride, rp, tp, twi, kvp, selp, nselp, ks, vs, partp, op]);
                launch(&env.stream, &env.module, names::QSA_ATTEND_MERGE, (108, NKV as u32, 1), 256, 0,
                    &mut args![partp, pp, stride, rp, vs, op]);
            }
        }
    }
    stop.record(&env.stream).unwrap();
    env.stream.synchronize().unwrap();
    let ms = stop.elapsed_ms_since(&start).unwrap();

    let sel_h = sel.to_vec().unwrap();
    let n_sel_h = n_sel.to_vec().unwrap();
    let out_h = out.to_vec().unwrap();
    assert!(tk_scratch.to_vec().unwrap().iter().take(n_rows * dgx_kernels::QSA_TOPK_SCRATCH_PER_ROW).enumerate()
        .all(|(i, &v)| v == 0 || !(i % dgx_kernels::QSA_TOPK_SCRATCH_PER_ROW < 4096 || i % dgx_kernels::QSA_TOPK_SCRATCH_PER_ROW == 4096 + 16)),
        "top-k histograms and candidate count must be left zeroed");
    let sels = (0..n_rows).map(|r| sel_h[r * TOPK..r * TOPK + n_sel_h[r] as usize].to_vec()).collect();
    let outs = (0..n_rows).map(|r| out_h[r * NQ * HD..(r + 1) * NQ * HD].to_vec()).collect();
    (sels, outs, ms)
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn qsa_select_and_attend_contexts() {
    let (_, cases) = load();
    let (ctx, module) = setup();
    let env = Ctx { stream: Stream::new(&ctx).unwrap(), ctx, module };
    for case in &cases {
        let (sel, out, ms) = run_context(&env, case, Attend::Fused);
        for r in 0..sel.len() {
            assert_eq!(sel[r], case.sel[r], "{}: row {r} block selection", case.name);
        }
        let got: Vec<f32> = out.iter().flat_map(|o| bf16s(o)).collect();
        let want: Vec<f32> = case.out.iter().flat_map(|o| bf16s(o)).collect();
        let d = compare(&got, &want, 2.0 / 128.0, 1.0 / 256.0);
        println!("{}: selection exact for {} rows; attention {d:?}; {ms:.3} ms (untimed run, includes first launch)", case.name, sel.len());
        assert_eq!(d.bad, 0, "{}: attention output {d:?}", case.name);
    }
}

/// #736: the unwritten tail of a reused KV page holds stale values. Attention must not read
/// them: with every slot past each sequence's last row set to NaN or Inf, the outputs must equal the clean run's bit
/// for bit, fused and in pieces, with the last pages written in place and built by a completion-hit COW.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn qsa_attend_ignores_stale_page_tails() {
    stale_page_tails(&[Attend::Fused, Attend::Pieces(2)]);
}

/// #736, the remaining attend entry points (v1.1 release plan: a dedicated poison case for them): `_p4` (four pieces
/// per sequence) and the grid-stride `_gs` pair at one CTA and at three CTAs over the four synthetic sequences, under
/// the same check as [`qsa_attend_ignores_stale_page_tails`]. They share `qsa::attend`'s guarded loads with the fused
/// kernel, but nothing poisoned them directly before.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn qsa_attend_p4_gs_ignore_stale_page_tails() {
    stale_page_tails(&[Attend::Pieces(4), Attend::Gs(1), Attend::Gs(3)]);
}

fn stale_page_tails(modes: &[Attend]) {
    // Synthetic cases (no reference output is needed: the check compares two runs), so the test also runs on builds
    // without qsa_ref.bin (Qwen4 has no kernel fixtures); the fixture's cases are added where the file exists.
    // Sequences (first row, rows, first row's position, seed): ends mid-block and mid-page, starts inside the last
    // page (so the COW split falls inside it), dense (vis <= TOPK) and sparse, 1 to 9 rows.
    let synth = |name: &str, ix16: bool, kv16: bool| CtxCase {
        name: name.into(), ix16, kv16, shared_iq: false, k_scale: 1.0, v_scale: 1.0,
        seqs: vec![(0, 3, 1290, 5), (3, 1, 5130, 6), (4, 9, 9001, 7), (13, 2, 200, 8)],
        sel: vec![], out: vec![],
    };
    let mut cases = vec![synth("synthetic kv8", true, false), synth("synthetic kv16", true, true)];
    let have_fixture = std::path::Path::new(&format!("{}/tests/data/{}qsa_ref.bin", env!("CARGO_MANIFEST_DIR"), dgx_shapes::FIXTURE_SUBDIR)).exists();
    if have_fixture {
        cases.extend(load().1);
    }
    println!("{} cases ({} from the fixture)", cases.len(), cases.len() - 2);
    let (ctx, module) = setup();
    let env = Ctx { stream: Stream::new(&ctx).unwrap(), ctx, module };
    for case in &cases {
        let tails = case.seqs.iter().filter(|s| (s.2 + s.1) % PAGE != 0).count();
        for &mode in modes {
            let (sel, clean, _) = run_context_poisoned(&env, case, mode, false, false);
            for cow in [false, true] {
                let (sel_p, dirty, _) = run_context_poisoned(&env, case, mode, true, cow);
                assert_eq!(sel, sel_p, "{}: the selection reads no KV", case.name);
                let bad = clean.iter().flatten().zip(dirty.iter().flatten()).filter(|(a, b)| a != b).count();
                let how = match mode { Attend::Pieces(n) => format!("pieces {n}"), Attend::Gs(g) => format!("gs {g}"), _ => "pieces 1".into() };
                println!("{} ({how}) cow {cow}: {tails} of {} sequences end mid-page; poisoned page tails change {bad} outputs",
                    case.name, case.seqs.len());
                assert_eq!(bad, 0, "{} cow {cow}: a stale KV slot reached the attention output", case.name);
            }
        }
    }
}

/// Attention in two pieces per sequence (draft depth 9-15). On the
/// reference cases (at most 9 rows per sequence: one piece and an empty one) it
/// (two or four pieces) must equal the fused kernel bit for bit; on one sequence of 16, 24 and 32 rows it must
/// match one launch per row (the split boundaries differ, so within rounding).
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn qsa_attend_pieces() {
    let (_, cases) = load();
    let (ctx, module) = setup();
    let env = Ctx { stream: Stream::new(&ctx).unwrap(), ctx, module };
    for case in &cases {
        assert!(case.seqs.iter().all(|s| s.1 <= dgx_kernels::QSA_ATTEND_ROWS));
        let (_, fused, _) = run_context(&env, case, Attend::Fused);
        for np in [2, 4] {
            let (_, pieces, _) = run_context(&env, case, Attend::Pieces(np));
            assert!(fused == pieces, "{}: {np} pieces differ from the fused kernel", case.name);
        }
    }
    for case in &cases {
        // The case's longest context as one sequence of 16 rows (two pieces; four
        // pieces split it the same way, so bit for bit), then of 24 and 32 rows
        // (four pieces).
        let &(_, _, pos0, sid) = case.seqs.iter().max_by_key(|s| s.2 + s.1).unwrap();
        for (rows, np) in [(16, 2), (16, 4), (24, 4), (32, 4)] {
            let long = CtxCase { name: format!("{} ({rows} rows, {np} pieces)", case.name), seqs: vec![(0, rows, pos0, sid)], sel: vec![], out: vec![], ..*case };
            let (sel_p, pieces, _) = run_context(&env, &long, Attend::Pieces(np));
            let (sel_r, rows_out, _) = run_context(&env, &long, Attend::Rows);
            assert_eq!(sel_p, sel_r, "{}: selection", long.name);
            let got: Vec<f32> = pieces.iter().flat_map(|o| bf16s(o)).collect();
            let want: Vec<f32> = rows_out.iter().flat_map(|o| bf16s(o)).collect();
            let d = compare(&got, &want, 2.0 / 128.0, 1.0 / 256.0);
            println!("{}: pieces vs row launches {d:?}", long.name);
            // Both sides round differently, so an output that cancels to near zero can
            // miss the relative tolerance by one BF16 step of its terms: 8K-bf16 at 24
            // rows has 1 such value of 147,456, while the mean KL of speculative decoding
            // is the same at 32 and 16 rows (0.011275 vs 0.011287). Allow 1 in
            // 100,000.
            assert!(d.bad <= d.n / 100_000, "{}: attention output {d:?}", long.name);
        }
    }
}

/// fwd_qsa_choose sets a captured 2-way SWITCH from the rows each sequence
/// has on the device: branch 1 (pieces) when some sequence has more than 9 rows,
/// else branch 0 (fused). The branches here only mark which ran (fwd_qsa_pieces into
/// their own output), across replays of one graph with new descriptors.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn qsa_choose_switches_on_device_rows() {
    let (ctx, module) = setup();
    let choose = module.function(names::FWD_QSA_CHOOSE).unwrap();
    let mark = module.function(names::FWD_QSA_PIECES).unwrap();
    let (s, b) = (Stream::new(&ctx).unwrap(), Stream::new(&ctx).unwrap());
    let n = 4usize;
    let mut seqs = DeviceBuffer::<i32>::alloc(&ctx, 4 * n).unwrap();
    let mut outs = [DeviceBuffer::<i32>::alloc(&ctx, 4 * 2 * n).unwrap(), DeviceBuffer::<i32>::alloc(&ctx, 4 * 2 * n).unwrap()];
    let (sp, ns, att, two) = (seqs.device_ptr(), n as i32, dgx_kernels::QSA_ATTEND_ROWS as i32, 2i32);
    let one = LaunchConfig::linear(1, 32).with_pdl(true);
    s.begin_capture().unwrap();
    let h = s.conditional_handle(0).unwrap();
    let hh = h.0;
    unsafe { s.launch(&choose, &one, &mut args![sp, ns, att, hh]).unwrap() };
    for (i, body) in s.add_conditional(h, dgx_gpu::CondKind::Switch(2)).unwrap().iter().enumerate() {
        let op = outs[i].device_ptr();
        b.begin_capture_into(body).unwrap();
        unsafe { b.launch(&mark, &one, &mut args![sp, ns, two, op]).unwrap() };
        b.end_capture_into().unwrap();
    }
    let exec = s.end_capture().unwrap().instantiate().unwrap();
    for (rows, want) in [([5, 5, 5, 5], 0usize), ([9, 9, 9, 9], 0), ([0, 0, 0, 0], 0), ([5, 10, 0, 3], 1), ([0, 0, 0, 32], 1), ([9, 0, 9, 1], 0)] {
        let mut d = vec![0i32; 4 * n];
        let mut at = 0;
        for (k, &r) in rows.iter().enumerate() {
            d[4 * k..4 * k + 4].copy_from_slice(&[at, r, 100, 0]);
            at += r;
        }
        seqs.copy_from_host(&d).unwrap();
        for o in outs.iter_mut() {
            o.memset_u8(0xff).unwrap();
        }
        exec.launch(&s).unwrap();
        s.synchronize().unwrap();
        let ran: Vec<bool> = outs.iter().map(|o| o.to_vec().unwrap().iter().any(|&v| v != -1)).collect();
        assert!(ran[want] && !ran[1 - want], "rows {rows:?}: branch {want} should run alone, ran {ran:?}");
    }
}
