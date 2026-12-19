//! The MTP head kernels (kernels/mtp.cu, with gemv_in and moe_experts_t8)
//! against `tests/data/mtp_ref.bin`, a fixture computed from the real MTP
//! weights (see crates/TEST-FIXTURES.md).

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, HostBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::{FATBIN, dense, names};
use dgx_model::{CheckpointIndex, default_checkpoint_dir};
use dgx_spec::mtp::*;
use dgx_spec::sample::{MAX_CAND, MODE_GREEDY, MODE_LIST, SampleRow, SampleSeq};

const H: usize = 2560;
const EPS: f32 = 1e-6;

// ---- fixture -------------------------------------------------------------------

struct Arr {
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl Arr {
    fn get<T: Copy + Default>(&self) -> Vec<T> {
        let n = self.data.len() / size_of::<T>();
        let mut v = vec![T::default(); n];
        // SAFETY: plain-old-data; the fixture is little-endian like the host.
        unsafe { std::ptr::copy_nonoverlapping(self.data.as_ptr(), v.as_mut_ptr().cast::<u8>(), self.data.len()) };
        v
    }
}

fn fixture() -> HashMap<String, Arr> {
    let path = format!("{}/tests/data/{}mtp_ref.bin", env!("CARGO_MANIFEST_DIR"), dgx_shapes::FIXTURE_SUBDIR);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}; see crates/TEST-FIXTURES.md"));
    let mut p = &bytes[..];
    let mut take = |n: usize| {
        let (a, b) = p.split_at(n);
        p = b;
        a.to_vec()
    };
    assert_eq!(take(8), b"MTPREF01");
    let n = u32::from_le_bytes(take(4).try_into().unwrap());
    let mut m = HashMap::new();
    for _ in 0..n {
        let len = u16::from_le_bytes(take(2).try_into().unwrap()) as usize;
        let name = String::from_utf8(take(len)).unwrap();
        let hdr = take(2);
        let elem = [1, 2, 4, 4, 4, 8][hdr[0] as usize];
        let shape: Vec<usize> = (0..hdr[1]).map(|_| u32::from_le_bytes(take(4).try_into().unwrap()) as usize).collect();
        let data = take(shape.iter().product::<usize>() * elem);
        m.insert(name, Arr { shape, data });
    }
    m
}

// ---- environment ------------------------------------------------------------------

struct Env {
    ctx: Arc<Context>,
    module: Arc<Module>,
    stream: Stream,
    idx: CheckpointIndex,
    fx: HashMap<String, Arr>,
}

fn env() -> Env {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, FATBIN).unwrap();
    let idx = CheckpointIndex::open(&default_checkpoint_dir().expect("checkpoint")).unwrap();
    Env { stream: Stream::new(&ctx).unwrap(), ctx, module, idx, fx: fixture() }
}

fn upload<T: Copy>(ctx: &Arc<Context>, v: &[T]) -> DeviceBuffer<T> {
    let mut d = DeviceBuffer::alloc(ctx, v.len().max(1)).unwrap();
    if !v.is_empty() {
        d.copy_from_host(v).unwrap();
    }
    d
}

fn zeros<T: Copy>(ctx: &Arc<Context>, n: usize) -> DeviceBuffer<T> {
    let mut d = DeviceBuffer::alloc(ctx, n).unwrap();
    d.memset_u8(0).unwrap();
    d
}

impl Env {
    fn bytes(&self, name: &str, off: u64, len: usize) -> Vec<u8> {
        let t = self.idx.get(name).unwrap_or_else(|| panic!("missing {name}"));
        assert!(off + len as u64 <= t.bytes);
        let mut b = vec![0u8; len];
        File::open(self.idx.shard_path(t)).unwrap().read_exact_at(&mut b, t.offset + off).unwrap();
        b
    }
    fn tensor(&self, name: &str) -> Vec<u8> {
        let n = self.idx.get(name).unwrap().bytes as usize;
        self.bytes(name, 0, n)
    }
    fn bf16(&self, name: &str) -> Vec<u16> {
        u16s(&self.tensor(name))
    }
    fn launch(&self, name: &std::ffi::CStr, cfg: LaunchConfig, params: &mut [*mut std::ffi::c_void]) {
        let f = self.module.function(name).unwrap();
        unsafe { self.stream.launch(&f, &cfg, params).unwrap() };
        self.stream.synchronize().unwrap();
    }
}

fn u16s(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn bf(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// (max |got - want| in BF16 ulps of want, count of differing values, relative L2 error).
fn compare(got: &[f32], want: &[f32]) -> (f64, usize, f64) {
    assert_eq!(got.len(), want.len());
    let (mut e2, mut w2, mut worst, mut n) = (0f64, 0f64, 0f64, 0);
    for (&g, &w) in got.iter().zip(want) {
        let d = (g as f64 - w as f64).abs();
        e2 += d * d;
        w2 += (w as f64) * (w as f64);
        if d > 0.0 {
            n += 1;
            let ulp = (w.abs().max(1e-30) as f64) / 128.0;
            worst = f64::max(worst, d / ulp);
        }
    }
    (worst, n, (e2 / w2.max(1e-300)).sqrt())
}

fn lin(blocks: u32, threads: u32) -> LaunchConfig {
    LaunchConfig::linear(blocks, threads)
}

// ---- pre-fc, fc, combine ------------------------------------------------------------

/// gemv_pack_fp8 of a BF16 [rows][2560] weight; returns (codes, scales, strips).
fn pack_fp8(e: &Env, w: &[u16], rows: usize) -> (DeviceBuffer<u8>, DeviceBuffer<f32>, usize) {
    let strips = dense::strips(rows);
    let wd = zeros::<u8>(&e.ctx, dense::packed_bytes(strips, H));
    let sd = zeros::<f32>(&e.ctx, dense::scale_count(strips, H));
    let src = upload(&e.ctx, w);
    let (s, n, k, lds, dst, sc, s0) = (src.device_ptr(), rows as i32, H as i32, H as i64, wd.device_ptr(), sd.device_ptr(), 0i32);
    let cfg = LaunchConfig { grid: dense::pack_grid(rows, H), block: (dense::PACK_THREADS, 1, 1), shared_mem_bytes: 0, pdl: false };
    e.launch(names::GEMV_PACK_FP8, cfg, &mut args![s, n, k, lds, dst, sc, s0]);
    (wd, sd, strips)
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pre_fc_fc_and_combine_match_reference() {
    let e = env();
    let fx = &e.fx;
    let tokens = fx["fc.tokens"].get::<i32>();
    let m = tokens.len();
    // A three-row embedding table holding the tokens' rows; the kernel gets row indices.
    let mut emb = Vec::new();
    for &t in &tokens {
        emb.extend(u16s(&e.bytes("model.language_model.embed_tokens.weight", t as u64 * H as u64 * 2, H * 2)));
    }
    let embd = upload(&e.ctx, &emb);
    let toks = upload(&e.ctx, &(0..m as i32).collect::<Vec<_>>());
    let w_e = upload(&e.ctx, &e.bf16("mtp.pre_fc_norm_embedding.weight"));
    let w_h = upload(&e.ctx, &e.bf16("mtp.pre_fc_norm_hidden.weight"));
    let hidden = upload(&e.ctx, &fx["fc.hidden"].get::<u16>());
    let out_e = zeros::<u16>(&e.ctx, m * H);
    let out_h = zeros::<u16>(&e.ctx, 4 * m * H);
    let p = (toks.device_ptr(), embd.device_ptr(), w_e.device_ptr(), hidden.device_ptr(), w_h.device_ptr());
    let (oe, oh) = (out_e.device_ptr(), out_h.device_ptr());
    e.launch(names::MTP_PRE_FC, lin(m as u32, 256).with_pdl(true), &mut args![p.0, p.1, p.2, p.3, p.4, EPS, oe, oh]);
    let as_f = |v: Vec<u16>| v.into_iter().map(bf).collect::<Vec<f32>>();
    for (what, got, want) in [("e_norm", &out_e, "fc.e_norm"), ("h_norm", &out_h, "fc.h_norm")] {
        let (ulp, n, rel) = compare(&as_f(got.to_vec().unwrap()), &as_f(fx[want].get::<u16>()));
        eprintln!("{what}: max {ulp:.1} ulp, {n} values differ, rel L2 {rel:.1e}");
        assert!(ulp <= 1.0 && n * 1000 < got.len(), "{what}");
    }

    // fc_embedding on the reference e_norm, fc_hidden on h_norm (gemv_in).
    for (name, x, rows_in, want) in [
        ("mtp.fc_embedding.weight", "fc.e_norm", m, "fc.fe"),
        ("mtp.fc_hidden.weight", "fc.h_norm", 4 * m, "fc.fh"),
    ] {
        let (w, s, strips) = pack_fp8(&e, &e.bf16(name), H);
        let xd = upload(&e.ctx, &fx[x].get::<u16>());
        let out = zeros::<u16>(&e.ctx, rows_in * H);
        let f = names::GEMV_IN[dense::variant(rows_in)];
        let a = (w.device_ptr(), s.device_ptr(), strips as i32, xd.device_ptr(), H as i32, rows_in as i32, out.device_ptr(), H as i32);
        let cfg = LaunchConfig { grid: (dense::GRID, 1, 1), block: (dense::IN_THREADS, 1, 1), shared_mem_bytes: 0, pdl: true };
        // Qwen4 builds take a row-scale pointer last (kernels/shapes.cuh DGX_RS_PARAM); 0 = none.
        dgx_gpu::launch_plus!(e, f, cfg, dgx_shapes::IS_QWEN4, 0u64; a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7);
        let (ulp, n, rel) = compare(&as_f(out.to_vec().unwrap()), &as_f(fx[want].get::<u16>()));
        eprintln!("{name}: max {ulp:.1} ulp, {n} of {} differ, rel L2 {rel:.1e}", rows_in * H);
        assert!(rel < 2e-3, "{name}");
    }

    // Combine on the reference fe and fh: bit-exact.
    let fe = upload(&e.ctx, &fx["fc.fe"].get::<u16>());
    let fh = upload(&e.ctx, &fx["fc.fh"].get::<u16>());
    let x = zeros::<u16>(&e.ctx, m * 4 * H);
    let (a, b, c) = (fe.device_ptr(), fh.device_ptr(), x.device_ptr());
    let cfg = LaunchConfig { grid: (m as u32, (H / 256) as u32, 1), block: (256, 1, 1), shared_mem_bytes: 0, pdl: true };
    e.launch(names::MTP_COMBINE, cfg, &mut args![a, b, c]);
    assert_eq!(x.to_vec().unwrap(), fx["fc.x"].get::<u16>(), "combine");
}

// ---- routed experts ------------------------------------------------------------------

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn fp8_experts_match_reference() {
    let e = env();
    let fx = &e.fx;
    let distinct = fx["ex.distinct"].get::<i32>();
    let ids = fx["ex.ids"].get::<i32>();
    let rows = fx["ex.ids"].shape[0];
    // Checkpoint bytes per expert (gate, up, down weights and scales), padded to 256.
    let stride = (3 * 640 * 2560 + 3 * 5 * 20 * 2usize).next_multiple_of(256);

    // The checkpoint bytes of the distinct experts, back to back.
    let mut region = vec![0u8; distinct.len() * stride];
    for (slot, &x) in distinct.iter().enumerate() {
        let p = format!("mtp.layers.0.mlp.experts.{x}.");
        let mut at = slot * stride;
        for t in ["gate_proj.weight", "up_proj.weight", "down_proj.weight", "gate_proj.weight_scale_inv", "up_proj.weight_scale_inv", "down_proj.weight_scale_inv"] {
            let b = e.tensor(&format!("{p}{t}"));
            region[at..at + b.len()].copy_from_slice(&b);
            at += b.len();
        }
    }
    let src = upload(&e.ctx, &region);
    let packed = zeros::<u8>(&e.ctx, distinct.len() * dgx_moe::SHARED_BYTES);
    let (d, s, n, st) = (packed.device_ptr(), src.device_ptr(), distinct.len() as i32, stride as i64);
    e.launch(names::MTP_PACK_EXPERTS, lin(48 * 8, 256), &mut args![d, s, n, st]);

    // Routing in slot ids; the shared expert gets weight 0 (zero weights).
    let slot_of: HashMap<i32, i32> = distinct.iter().enumerate().map(|(i, &x)| (x, i as i32)).collect();
    let slot_ids: Vec<i32> = ids.iter().map(|x| slot_of[x]).collect();
    let k = dgx_moe::MoeKernels::load(&e.module).unwrap();
    let scratch = dgx_moe::MoeScratch::new(&e.ctx, 32).unwrap();
    let shared = zeros::<u8>(&e.ctx, dgx_moe::SHARED_BYTES);
    let idd = upload(&e.ctx, &slot_ids);
    let wd = upload(&e.ctx, &fx["ex.w"].get::<f32>());
    let swd = zeros::<f32>(&e.ctx, rows);
    let xd = upload(&e.ctx, &fx["ex.x"].get::<u16>()); // BF16 bits
    unsafe {
        scratch.plan_from_topk(&e.stream, &k, idd.device_ptr(), wd.device_ptr(), swd.device_ptr(), rows, false).unwrap();
        scratch.experts_raw_t8(&e.stream, &k, packed.device_ptr(), 0, shared.device_ptr(), xd.device_ptr(), rows, true).unwrap();
    }
    e.stream.synchronize().unwrap();
    // Only the first `rows` rows of the 32-row scratch are written.
    let mut got = vec![0f32; rows * H];
    scratch.out.copy_to_host(&mut got).unwrap();
    let (_, _, rel) = compare(&got, &fx["ex.out"].get::<f32>());
    eprintln!("experts: {rows} rows x 10 of {} FP8 experts, rel L2 {rel:.2e}", distinct.len());
    assert!(rel < 5e-3);
}

// ---- draft head ----------------------------------------------------------------------

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn draft_head_matches_reference() {
    let e = env();
    let fx = &e.fx;
    // Draft-ordered BF16 rows, as the loader stages them.
    let lm = e.idx.get("lm_head.weight").unwrap();
    let file = File::open(e.idx.shard_path(lm)).unwrap();
    let mut rows_h = vec![0u8; DRAFT_VALID * H * 2];
    file.read_exact_at(&mut rows_h[..DRAFT_BASE * H * 2], lm.offset).unwrap();
    file.read_exact_at(&mut rows_h[DRAFT_BASE * H * 2..], lm.offset + (SPECIAL0 * H * 2) as u64).unwrap();
    let rows = upload(&e.ctx, &u16s(&rows_h));
    drop(rows_h);
    let amax = zeros::<u32>(&e.ctx, 1);
    let w4 = zeros::<u8>(&e.ctx, DRAFT_ROWS * H / 2);
    let s4 = zeros::<u8>(&e.ctx, DRAFT_ROWS * H / 16);
    let g = zeros::<f32>(&e.ctx, 1);
    let (r, a, w, s, gp) = (rows.device_ptr(), amax.device_ptr(), w4.device_ptr(), s4.device_ptr(), g.device_ptr());
    e.launch(names::MTP_HEAD_AMAX, lin(48 * 8, 256), &mut args![r, a]);
    e.launch(names::MTP_HEAD_QUANT, lin(48 * 16, 256), &mut args![r, a, w, s, gp]);
    drop(rows);
    let want_amax = fx["head.amax"].get::<f32>()[0];
    assert_eq!(f32::from_bits(amax.to_vec().unwrap()[0]), want_amax, "amax");

    // Quantised codes and scales of the sampled rows, bit for bit (-0 == +0).
    let (w4h, s4h) = (w4.to_vec().unwrap(), s4.to_vec().unwrap());
    let sample = fx["head.sample_rows"].get::<i32>();
    let (want_w, want_s) = (fx["head.w4"].get::<u8>(), fx["head.s4"].get::<u8>());
    let mut bad = 0;
    for (i, &d) in sample.iter().enumerate() {
        let d = d as usize;
        for b in 0..H / 2 {
            let (x, y) = (w4h[d * H / 2 + b], want_w[i * H / 2 + b]);
            let z = |v: u8| if v & 7 == 0 { 0 } else { v };
            bad += ((z(x & 15) != z(y & 15)) || (z(x >> 4) != z(y >> 4))) as usize;
        }
        bad += (0..H / 16).filter(|&b| s4h[d * H / 16 + b] != want_s[i * H / 16 + b]).count();
    }
    eprintln!("draft head quantisation: {} sampled rows, {bad} differing bytes", sample.len());
    assert_eq!(bad, 0);

    // Tile (moe_pack_nvfp4, plain slices) and run the head.
    let tiles = zeros::<u8>(&e.ctx, HEAD_BYTES);
    let (t, null, ns, kk) = (tiles.device_ptr(), 0u64, SLICES as i32, H as i32);
    e.launch(c"moe_pack_nvfp4", lin(48 * 16, 256), &mut args![t, w, s, null, null, ns, kk]);
    let x = fx["head.x"].get::<u16>(); // BF16 bits
    let m = x.len() / H;
    let xd = upload(&e.ctx, &x);
    let logits = zeros::<f32>(&e.ctx, m * DRAFT_ROWS);
    let ck = zeros::<u32>(&e.ctx, 32 * 48 * 64);
    let ci = zeros::<u32>(&e.ctx, 32 * 48 * 64);
    let ctr = zeros::<u32>(&e.ctx, 1);
    let tl = zeros::<f32>(&e.ctx, m * 64);
    let ti = zeros::<i32>(&e.ctx, m * 64);
    let p = (t, gp, xd.device_ptr(), m as i32, logits.device_ptr(), ck.device_ptr(), ci.device_ptr(), ctr.device_ptr(), tl.device_ptr(), ti.device_ptr());
    e.launch(names::MTP_HEAD[0], lin(48, 256).with_pdl(true), &mut args![p.0, p.1, p.2, p.3, p.4, p.5, p.6, p.7, p.8, p.9]);

    let lg = logits.to_vec().unwrap();
    let want_lg = fx["head.logits"].get::<f32>();
    let got_lg: Vec<f32> = (0..m).flat_map(|r| lg[r * DRAFT_ROWS..r * DRAFT_ROWS + DRAFT_VALID].to_vec()).collect();
    let (_, _, rel) = compare(&got_lg, &want_lg);
    let max_abs = got_lg.iter().zip(&want_lg).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("draft head logits: rel L2 {rel:.2e}, max |diff| {max_abs:.2e}");
    assert!(rel < 1e-5);
    assert!(lg.iter().enumerate().all(|(i, &v)| (i % DRAFT_ROWS) < DRAFT_VALID || v == f32::NEG_INFINITY));

    // Top 64: each rank's token has the reference logit of that rank, within
    // the FP32 accumulation error, and the </think> row finds </think>.
    let (gi, gl) = (ti.to_vec().unwrap(), tl.to_vec().unwrap());
    let want_ti = fx["head.top_id"].get::<i32>();
    let want_tl = fx["head.top_logit"].get::<f32>();
    for r in 0..m {
        for k in 0..64 {
            let tok = gi[r * 64 + k] as u32;
            let d = token_to_draft(tok).expect("candidate outside the draft vocabulary");
            let ref_of_tok = want_lg[r * DRAFT_VALID + d];
            assert!((ref_of_tok - want_tl[r * 64 + k]).abs() <= 1e-4 * want_tl[r * 64].abs().max(1.0), "row {r} rank {k}");
            assert!((gl[r * 64 + k] - ref_of_tok).abs() <= 1e-4 * ref_of_tok.abs().max(1.0));
        }
        let same = (0..64).filter(|&k| gi[r * 64 + k] == want_ti[r * 64 + k]).count();
        eprintln!("row {r}: top-1 {} (logit {:.3}); {same}/64 ranks identical to the reference", gi[r * 64], gl[r * 64]);
    }
    assert_eq!(gi[2 * 64], 248_069, "the </think> row must draft </think>");
}

// ---- draft pick ----------------------------------------------------------------------

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn draft_pick_matches_reference() {
    let e = env();
    let fx = &e.fx;
    let (pos0, seed, n) = (fx["pick.pos0"].get::<u32>(), fx["pick.seed"].get::<u64>(), fx["pick.n"].get::<i32>());
    let (ids, p, argmax) = (fx["pick.ids"].get::<i32>(), fx["pick.p"].get::<f32>(), fx["pick.argmax"].get::<i32>());
    let step = fx["pick.step"].get::<i32>()[0];
    let s_n = n.len();
    // Sequences' verify rows: 8 each, so draft j of sequence s lands in row 8s + j.
    let seqs: Vec<SampleSeq> = (0..s_n)
        .map(|s| SampleSeq { row_start: 8 * s as u32, n_draft: 7, pos0: pos0[s], temperature: 0.7, seed: seed[s], ..Default::default() })
        .collect();
    let rows: Vec<SampleRow> = (0..s_n)
        .map(|s| {
            let mut r = SampleRow { mode: if n[s] > 0 { MODE_LIST } else { MODE_GREEDY }, status: 0, argmax: argmax[s], n: n[s], temp: 0.7, m: 0.0, thr_key: 0, inv_z: 0.0, ids: [0; 64], p: [0.0; 64] };
            r.ids.copy_from_slice(&ids[s * 64..][..64]);
            r.p.copy_from_slice(&p[s * 64..][..64]);
            r
        })
        .collect();
    let rows_r = s_n * 8;
    let (sd, rd, stepd) = (upload(&e.ctx, &seqs), upload(&e.ctx, &rows), upload(&e.ctx, &[step]));
    let toks = upload(&e.ctx, &vec![-7i32; rows_r]);
    let q_ids = upload(&e.ctx, &vec![-7i32; rows_r * MAX_CAND]);
    let q_p = upload(&e.ctx, &vec![-7f32; rows_r * MAX_CAND]);
    let next = zeros::<i32>(&e.ctx, s_n);
    let cum = upload(&e.ctx, &vec![0.5f32; s_n]);
    let ring = HostBuffer::<i32>::alloc_zeroed(&e.ctx, s_n * 16).unwrap();
    let a = (sd.device_ptr(), rd.device_ptr(), stepd.device_ptr(), toks.device_ptr(), q_ids.device_ptr(), q_p.device_ptr(), next.device_ptr(), cum.device_ptr(), ring.device_ptr(), 16i32);
    e.launch(names::MTP_DRAFT_PICK, lin(s_n as u32, 64).with_pdl(true), &mut args![a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, 0u64]);

    let (want_tok, want_q) = (fx["pick.tok"].get::<i32>(), fx["pick.qtok"].get::<f32>());
    let (t, qi, qp, nx, cm) = (toks.to_vec().unwrap(), q_ids.to_vec().unwrap(), q_p.to_vec().unwrap(), next.to_vec().unwrap(), cum.to_vec().unwrap());
    for s in 0..s_n {
        let r = 8 * s + step as usize;
        assert_eq!(t[r], want_tok[s], "seq {s}: draft token");
        assert_eq!(nx[s], want_tok[s]);
        assert_eq!(ring.as_slice()[s * 16 + step as usize], want_tok[s]);
        assert_eq!(cm[s], 0.5 * want_q[s], "seq {s}: cumulative q");
        if n[s] > 0 {
            assert_eq!(&qi[r * 64..][..64], &ids[s * 64..][..64]);
            assert_eq!(&qp[r * 64..][..64], &p[s * 64..][..64]);
        } else {
            assert_eq!((qi[r * 64], qp[r * 64], qi[r * 64 + 1]), (argmax[s], 1.0, -1));
        }
        // Rows other than this step's are untouched.
        assert!((0..8).filter(|&j| j != step as usize).all(|j| t[8 * s + j] == -7));
    }
    eprintln!("draft pick: {s_n} sequences, tokens {:?}", &want_tok);
}

#[test]
fn draft_vocabulary_covers_the_special_tokens() {
    for t in [248_044u32, 248_046, 248_068, 248_069, 248_058, 248_059] {
        assert!(token_to_draft(t).is_some(), "token {t}");
    }
}
