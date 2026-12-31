//! FP8 weight-streaming kernels (gemv_*, hc_pre_*) against the NumPy
//! references in `tests/data/dense_ref.bin`, written by
//! a NumPy reference from real checkpoint weights (see crates/TEST-FIXTURES.md). The tests read the
//! same BF16 weights from the checkpoint, pack them with `gemv_pack_fp8`, and
//! check:
//!
//! - the packed bytes and scales equal the NumPy packer's (checksums);
//! - each kernel's outputs for M in {1, 2, 5, 8, 17, 32} (the first M of the
//!   fixture's 32 rows) are within the tolerances stated in each test;
//! - each row's output is bit-identical for every M (batch invariance).
//!
//! The checkpoint is required; GPU memory stays under 1 GB.

use std::collections::HashMap;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::{dense, names};
use dgx_model::CheckpointIndex;

const H: usize = dgx_shapes::HIDDEN;
const XW: usize = dgx_shapes::XW;
const HC: usize = dgx_shapes::HC;
const MS: [usize; 6] = [1, 2, 5, 8, 17, 32];
const L: &str = "model.language_model.";

// --- fixture -------------------------------------------------------------------

struct Array {
    dtype: u32,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl Array {
    fn f32s(&self) -> Vec<f32> {
        assert_eq!(self.dtype, 0);
        self.data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    fn u16s(&self) -> Vec<u16> {
        assert_eq!(self.dtype, 1);
        self.data.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
    }
    fn u32s(&self) -> Vec<u32> {
        assert!(self.dtype == 3 || self.dtype == 4);
        self.data.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    fn u64s(&self) -> Vec<u64> {
        assert_eq!(self.dtype, 5);
        self.data.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
    }
}

fn fixture() -> HashMap<String, Array> {
    let path = format!("{}/tests/data/{}dense_ref.bin", env!("CARGO_MANIFEST_DIR"), dgx_shapes::FIXTURE_SUBDIR);
    let b = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}; see crates/TEST-FIXTURES.md"));
    assert_eq!(&b[..4], b"DGXF");
    let mut p = 4;
    let u32_at = |p: &mut usize| {
        let v = u32::from_le_bytes(b[*p..*p + 4].try_into().unwrap());
        *p += 4;
        v
    };
    let n = u32_at(&mut p);
    let mut out = HashMap::new();
    for _ in 0..n {
        let nl = u32_at(&mut p) as usize;
        let name = String::from_utf8(b[p..p + nl].to_vec()).unwrap();
        p += nl;
        let dtype = u32_at(&mut p);
        let ndim = u32_at(&mut p) as usize;
        let shape: Vec<usize> =
            (0..ndim).map(|i| u64::from_le_bytes(b[p + 8 * i..p + 8 * i + 8].try_into().unwrap()) as usize).collect();
        p += 8 * ndim;
        let elem = [4, 2, 1, 4, 4, 8][dtype as usize];
        let nb = shape.iter().product::<usize>() * elem;
        out.insert(name, Array { dtype, shape, data: b[p..p + nb].to_vec() });
        p += nb;
    }
    out
}

// --- numerics ------------------------------------------------------------------

fn bf(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

/// One BF16 ulp at |v| (the spacing of BF16 values around v).
fn bf_ulp(v: f32) -> f32 {
    let e = (v.abs().max(f32::MIN_POSITIVE).to_bits() >> 23) as i32 - 127;
    2f32.powi(e - 7)
}

fn checksum(bytes: &[u8]) -> u64 {
    let mut s = 0u64;
    for (i, c) in bytes.chunks(8).enumerate() {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        s = s.wrapping_add(u64::from_le_bytes(w).wrapping_mul(i as u64 + 1));
    }
    s
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn rms(v: &[f32]) -> f32 {
    (v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt() as f32
}

// --- GPU and checkpoint ----------------------------------------------------------

/// Serialises the tests in this file. `pdl_chain_equals_serial_launches`
/// captures a graph, and a cuCtxSynchronize from another test thread during a
/// capture (DeviceBuffer::memset_u8 and copy_from_host call it) is illegal: it
/// failed with CUDA_ERROR_STREAM_CAPTURE_* or crashed inside libcuda in 12 of
/// 200 parallel runs.
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Env {
    ctx: Arc<Context>,
    module: Arc<Module>,
    stream: Stream,
    ckpt: CheckpointIndex,
    // Last, so the lock is released after the stream and module are gone.
    _serial: std::sync::MutexGuard<'static, ()>,
}

fn env() -> Env {
    let serial = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = Context::new(0).expect("CUDA context");
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).expect("load fatbin");
    let stream = Stream::new(&ctx).unwrap();
    let dir = dgx_model::default_checkpoint_dir().expect("checkpoint directory");
    let ckpt = CheckpointIndex::open(&dir).expect("checkpoint index");
    Env { ctx, module, stream, ckpt, _serial: serial }
}

fn upload<T: Copy>(ctx: &Arc<Context>, v: &[T]) -> DeviceBuffer<T> {
    let mut b = DeviceBuffer::alloc(ctx, v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}

fn zeros<T: Copy>(ctx: &Arc<Context>, n: usize) -> DeviceBuffer<T> {
    let mut b = DeviceBuffer::alloc(ctx, n).unwrap();
    b.memset_u8(0).unwrap();
    b
}

struct Packed {
    w: DeviceBuffer<u8>,
    s: DeviceBuffer<f32>,
    strips: usize,
}

impl Packed {
    fn checksums(&self) -> [u64; 2] {
        [checksum(&self.w.to_vec().unwrap()), checksum(&f32_bytes(&self.s.to_vec().unwrap()))]
    }
}

/// Reads rows [r0, r1) of a BF16 [rows][K] checkpoint tensor.
fn read_rows(e: &Env, name: &str, r0: usize, r1: usize) -> (Vec<u16>, usize) {
    let t = e.ckpt.get(name).unwrap_or_else(|| panic!("no tensor {name}"));
    assert_eq!(format!("{:?}", t.dtype), "BF16", "{name}");
    let k = t.shape[1];
    let f = std::fs::File::open(e.ckpt.shard_path(t)).unwrap();
    let mut buf = vec![0u8; (r1 - r0) * k * 2];
    f.read_exact_at(&mut buf, t.offset + (r0 * k * 2) as u64).unwrap();
    (buf.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(), k)
}

/// Reads a whole BF16 checkpoint tensor.
fn read_all(e: &Env, name: &str) -> Vec<u16> {
    let t = e.ckpt.get(name).unwrap_or_else(|| panic!("no tensor {name}"));
    assert_eq!(format!("{:?}", t.dtype), "BF16", "{name}");
    let f = std::fs::File::open(e.ckpt.shard_path(t)).unwrap();
    let mut b = vec![0u8; t.bytes as usize];
    f.read_exact_at(&mut b, t.offset).unwrap();
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

/// Packs the named checkpoint tensors, concatenated along N, with gemv_pack_fp8.
/// Tensors are staged at most 16384 rows at a time.
fn pack(e: &Env, tensors: &[&str]) -> Packed {
    let rows: Vec<usize> = tensors.iter().map(|n| e.ckpt.get(n).unwrap().shape[0]).collect();
    let k = e.ckpt.get(tensors[0]).unwrap().shape[1];
    let first = dense::segment_strips(&rows);
    let strips = first.last().unwrap() + dense::strips(*rows.last().unwrap());
    let w = zeros::<u8>(&e.ctx, dense::packed_bytes(strips, k));
    let s = zeros::<f32>(&e.ctx, dense::scale_count(strips, k));
    let f = e.module.function(names::GEMV_PACK_FP8).unwrap();
    const PIECE: usize = 16384;
    let mut stage = DeviceBuffer::<u16>::alloc(&e.ctx, PIECE.min(*rows.iter().max().unwrap()) * k).unwrap();
    for (i, name) in tensors.iter().enumerate() {
        assert_eq!(e.ckpt.get(name).unwrap().shape[1], k);
        for r0 in (0..rows[i]).step_by(PIECE) {
            let r1 = (r0 + PIECE).min(rows[i]);
            let (host, _) = read_rows(e, name, r0, r1);
            stage.copy_from_host(&host).unwrap();
            let (src, n, kk, lds, dst, sc, strip0) =
                (stage.device_ptr(), (r1 - r0) as i32, k as i32, k as i64, w.device_ptr(), s.device_ptr(),
                 (first[i] + r0 / 8) as i32);
            let cfg = LaunchConfig {
                grid: dense::pack_grid(r1 - r0, k),
                block: (dense::PACK_THREADS, 1, 1),
                shared_mem_bytes: 0,
                pdl: false,
            };
            unsafe { e.stream.launch(&f, &cfg, &mut args![src, n, kk, lds, dst, sc, strip0]).unwrap() };
            e.stream.synchronize().unwrap();
        }
    }
    Packed { w, s, strips }
}

fn cfg(threads: u32, smem: u32) -> LaunchConfig {
    LaunchConfig { grid: (dense::GRID, 1, 1), block: (threads, 1, 1), shared_mem_bytes: smem, pdl: true }
}

/// The `gemv_proj_out_m*` launch.
fn cfg_po(threads: u32, smem: u32) -> LaunchConfig {
    LaunchConfig { grid: (dense::proj_out_grid(names::GEMV_PROJ_OUT[0]), 1, 1), ..cfg(threads, smem) }
}

/// Asserts that every M gives bit-identical rows (the reduction order does not
/// depend on the batch).
fn assert_batch_invariant(outs: &[(usize, Vec<u16>)], width: usize, what: &str) {
    let (_, full) = outs.last().unwrap();
    for (m, o) in outs {
        assert_eq!(&o[..m * width], &full[..m * width], "{what}: M = {m} differs from M = 32 in its first rows");
    }
}

// --- gemv_in ---------------------------------------------------------------------------

fn gemv_in_case(tag: &str, tensors: &[&str]) {
    let e = env();
    let fx = fixture();
    let p = pack(&e, tensors);
    assert_eq!(p.checksums().to_vec(), fx[&format!("{tag}.checksum")].u64s(), "{tag}: packed weight differs from NumPy");
    let n = p.strips * 8;
    let x = fx[&format!("{tag}.x")].u16s();
    let y = fx[&format!("{tag}.y")].f32s();
    assert_eq!(fx[&format!("{tag}.y")].shape, vec![32, n]);
    let xd = upload(&e.ctx, &x);
    let mut outs = Vec::new();
    for m in MS {
        let out = zeros::<u16>(&e.ctx, m * n);
        let f = e.module.function(names::GEMV_IN[dense::variant(m)]).unwrap();
        let (wp, sp, st, xp, ldx, mm, op, ldo) =
            (p.w.device_ptr(), p.s.device_ptr(), p.strips as i32, xd.device_ptr(), H as i32, m as i32, out.device_ptr(),
             n as i32);
        unsafe {
            // Qwen4 builds take a row-scale pointer last (kernels/shapes.cuh DGX_RS_PARAM); 0 = none.
            dgx_gpu::launch_plus!(e.stream, &f, &cfg(dense::IN_THREADS, 0), dgx_shapes::IS_QWEN4, 0u64; wp, sp, st, xp, ldx, mm, op, ldo).unwrap()
        };
        e.stream.synchronize().unwrap();
        let got = out.to_vec().unwrap();
        // Tolerance: half a BF16 ulp for the output rounding (<= 2^-8 |ref|)
        // plus 1e-4 x the row's RMS for FP32 accumulation-order differences.
        let mut worst = 0f32;
        for r in 0..m {
            let row = &y[r * n..(r + 1) * n];
            let atol = 1e-4 * rms(row);
            for j in 0..n {
                let (g, rf) = (bf(got[r * n + j]), row[j]);
                let err = (g - rf).abs();
                let tol = rf.abs() / 256.0 + atol;
                assert!(err <= tol, "{tag} M={m} row {r} col {j}: got {g}, ref {rf}, tol {tol}");
                worst = worst.max(err / tol);
            }
        }
        println!("{tag} M={m}: worst error / tolerance {worst:.3}");
        outs.push((m, got));
    }
    assert_batch_invariant(&outs, n, tag);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn gdn_in_matches_reference() {
    let g = format!("{L}layers.0.linear_attn.");
    let t: Vec<String> = ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"].iter().map(|n| format!("{g}{n}.weight")).collect();
    gemv_in_case("gdn_in", &t.iter().map(String::as_str).collect::<Vec<_>>());
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn qsa_in_matches_reference() {
    let a = format!("{L}layers.3.self_attn.");
    let t: Vec<String> =
        ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"].iter().map(|n| format!("{a}{n}.weight")).collect();
    gemv_in_case("qsa_in", &t.iter().map(String::as_str).collect::<Vec<_>>());
}

// --- proj_out -----------------------------------------------------------------------------

fn proj_out_case(tag: &str, tensor: &str) {
    let e = env();
    let fx = fixture();
    let p = pack(&e, &[tensor]);
    assert_eq!(p.checksums().to_vec(), fx[&format!("{tag}.checksum")].u64s(), "{tag}: packed weight differs from NumPy");
    let x = fx[&format!("{tag}.x")].u16s();
    // The projection's input width: the GDN values, or the attention heads.
    let width = if tensor.contains("linear_attn") { dgx_shapes::NV * dgx_shapes::GDN_DIM } else { dgx_shapes::NQ * dgx_shapes::HEAD_DIM };
    assert_eq!(fx[&format!("{tag}.x")].shape, vec![32, width], "{tag}: the fixture's input");
    let ldx = width as i32;
    let x_res = fx[&format!("{tag}.X")].u16s();
    let inj = fx[&format!("{tag}.inj")].u16s();
    let y = fx[&format!("{tag}.y")].f32s();
    let want = fx[&format!("{tag}.Xout")].u16s();
    const W: usize = XW;
    let xd = upload(&e.ctx, &x);
    let injd = upload(&e.ctx, &inj);
    let partial = zeros::<f32>(&e.ctx, dense::PROJ_OUT_PARTIAL_FLOATS);
    let counters = zeros::<u32>(&e.ctx, dense::PROJ_OUT_COUNTERS);
    let mut outs = Vec::new();
    for m in MS {
        let res = upload(&e.ctx, &x_res[..m * W]);
        let f = e.module.function(names::GEMV_PROJ_OUT[dense::variant(m)]).unwrap();
        let (wp, sp, xp, ldx, mm, rp, ldr, ip, ldi, pp, cp) = (
            p.w.device_ptr(), p.s.device_ptr(), xd.device_ptr(), ldx, m as i32, res.device_ptr(), W as i32,
            injd.device_ptr(), HC as i32, partial.device_ptr(), counters.device_ptr(),
        );
        unsafe {
            dgx_gpu::launch_plus!(e.stream, &f, &cfg_po(dense::PROJ_OUT_THREADS, 0), dgx_shapes::IS_QWEN4, 0u64;
                wp, sp, xp, ldx, mm, rp, ldr, ip, ldi, pp, cp)
            .unwrap()
        };
        e.stream.synchronize().unwrap();
        let got = res.to_vec().unwrap();
        // Tolerance: one BF16 ulp of the result, plus 2^-6 |y| (y = bf16(x W^T)
        // may round one ulp apart, times the gate 2 sigmoid(.) <= 2) plus
        // 1e-4 x the row RMS of y for accumulation order.
        let mut worst = 0f32;
        for r in 0..m {
            let yr = &y[r * H..(r + 1) * H];
            let atol = 1e-4 * rms(yr);
            for j in 0..W {
                let (g, w) = (bf(got[r * W + j]), bf(want[r * W + j]));
                let tol = bf_ulp(w) + yr[j % H].abs() / 64.0 + atol;
                let err = (g - w).abs();
                assert!(err <= tol, "{tag} M={m} row {r} col {j}: got {g}, want {w}, tol {tol}");
                worst = worst.max(err / tol);
            }
        }
        let counters_after = counters.to_vec().unwrap();
        assert!(counters_after.iter().all(|&c| c == 0), "{tag}: counters not reset");
        println!("{tag} M={m}: worst error / tolerance {worst:.3}");
        outs.push((m, got));
    }
    assert_batch_invariant(&outs, W, tag);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn proj_out_gdn_matches_reference() {
    proj_out_case("proj_out_gdn", &format!("{L}layers.0.linear_attn.out_proj.weight"));
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn proj_out_qsa_matches_reference() {
    proj_out_case("proj_out_qsa", &format!("{L}layers.3.self_attn.o_proj.weight"));
}

// --- hc_pre ---------------------------------------------------------------------------------

fn hc_pre_case(tag: &str, prefix: &str, inject: bool) {
    let e = env();
    let fx = fixture();
    let mut down = vec![format!("{prefix}input_mix_weight_down.weight")];
    if inject {
        down.push(format!("{prefix}block_inject_weight.weight"));
    }
    let pd = pack(&e, &down.iter().map(String::as_str).collect::<Vec<_>>());
    let pu = pack(&e, &[&format!("{prefix}input_mix_weight_up.weight")]);
    let ck = fx[&format!("{tag}.checksum")].u64s();
    assert_eq!(pd.checksums().to_vec(), ck[..2], "{tag}: packed down differs from NumPy");
    assert_eq!(pu.checksums().to_vec(), ck[2..], "{tag}: packed up differs from NumPy");
    let norm = read_all(&e, &format!("{prefix}hc_norm.weight"));
    let x = fx[&format!("{tag}.X")].u16s();
    let want_bi = fx[&format!("{tag}.block_in")].u16s();
    let want_inj = if inject { fx[&format!("{tag}.inj")].u16s() } else { vec![] };

    let xd = upload(&e.ctx, &x);
    let nd = upload(&e.ctx, &norm);
    let pbuf = zeros::<f32>(&e.ctx, dense::HC_P_FLOATS);
    let rr = zeros::<f32>(&e.ctx, dense::HC_RRMS_FLOATS);
    let act = zeros::<u16>(&e.ctx, dense::HC_ACT_ELEMS);
    let bar = zeros::<u32>(&e.ctx, 1);
    let mut outs = Vec::new();
    let mut outs_inj = Vec::new();
    for m in MS {
        let f = e.module.function(names::HC_PRE[dense::variant(m)]).unwrap();
        f.set_max_dynamic_shared_mem(dense::HC_PRE_SMEM_BYTES).unwrap();
        let bi = zeros::<u16>(&e.ctx, m * H);
        let inj = zeros::<u16>(&e.ctx, m * HC);
        let ds = pd.strips as i32;
        let (xp, ldx, mm, np, wd, sd, wu, su, bp, ldb, ip, eps, pp, rp, ap, barp) = (
            xd.device_ptr(), XW as i32, m as i32, nd.device_ptr(), pd.w.device_ptr(), pd.s.device_ptr(),
            pu.w.device_ptr(), pu.s.device_ptr(), bi.device_ptr(), H as i32, inj.device_ptr(), 1e-6f32,
            pbuf.device_ptr(), rr.device_ptr(), act.device_ptr(), bar.device_ptr(),
        );
        unsafe {
            e.stream
                .launch(
                    &f,
                    &cfg(dense::HC_PRE_THREADS, dense::HC_PRE_SMEM_BYTES),
                    &mut args![xp, ldx, mm, np, wd, sd, ds, wu, su, bp, ldb, ip, eps, pp, rp, ap, barp],
                )
                .unwrap()
        };
        e.stream.synchronize().unwrap();
        assert_eq!(bar.to_vec().unwrap(), vec![0], "{tag}: barrier counter not reset");
        let got = bi.to_vec().unwrap();
        // Tolerance: 2^-6 |ref| + 0.01 x the row RMS. The kernel and the
        // reference round lora, the SiLU output and the gate to BF16 at the
        // same points, so a one-ulp disagreement upstream moves block_in by
        // a fraction of a percent of the row scale.
        let mut worst = 0f32;
        let mut cos = (0f64, 0f64, 0f64);
        for r in 0..m {
            let wr: Vec<f32> = want_bi[r * H..(r + 1) * H].iter().map(|&u| bf(u)).collect();
            let atol = 0.01 * rms(&wr);
            for j in 0..H {
                let (g, w) = (bf(got[r * H + j]), wr[j]);
                let tol = w.abs() / 64.0 + atol;
                let err = (g - w).abs();
                assert!(err <= tol, "{tag} M={m} row {r} col {j}: got {g}, want {w}, tol {tol}");
                worst = worst.max(err / tol);
                cos.0 += (g * w) as f64;
                cos.1 += (g * g) as f64;
                cos.2 += (w * w) as f64;
            }
        }
        let cosine = cos.0 / (cos.1.sqrt() * cos.2.sqrt());
        assert!(cosine > 0.99995, "{tag} M={m}: block_in cosine {cosine}");
        let gi = inj.to_vec().unwrap();
        if inject {
            // Injection logits: 2^-7 |ref| (one BF16 ulp) + 2e-3 x the RMS of the
            // row's four logits.
            for r in 0..m {
                let wr: Vec<f32> = want_inj[r * HC..r * HC + HC].iter().map(|&u| bf(u)).collect();
                for j in 0..HC {
                    let (g, w) = (bf(gi[r * HC + j]), wr[j]);
                    let tol = w.abs() / 128.0 + 2e-3 * rms(&wr);
                    assert!((g - w).abs() <= tol, "{tag} inj M={m} row {r} {j}: got {g}, want {w}");
                }
            }
        }
        println!("{tag} M={m}: block_in worst error / tolerance {worst:.3}, cosine {cosine:.7}");
        outs.push((m, got));
        outs_inj.push((m, gi));
    }
    assert_batch_invariant(&outs, H, tag);
    if inject {
        assert_batch_invariant(&outs_inj, HC, tag);
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn hc_pre_attn_matches_reference() {
    hc_pre_case("hc_attn", &format!("{L}layers.0.attn_hyper_connection."), true);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn hc_pre_mlp_matches_reference() {
    hc_pre_case("hc_mlp", &format!("{L}layers.3.mlp_hyper_connection."), true);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn hc_pre_final_mixer_matches_reference() {
    hc_pre_case("hc_final", &format!("{L}hyper_connection_mixer."), false);
}

// --- lm_head ----------------------------------------------------------------------------------

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn lm_head_matches_reference() {
    let e = env();
    let fx = fixture();
    let p = pack(&e, &["lm_head.weight"]);
    assert_eq!(p.checksums().to_vec(), fx["lm.checksum"].u64s(), "lm_head: packed weight differs from NumPy");
    let vocab = p.strips * 8;
    let x = fx["lm.x"].u16s();
    let lse_ref = fx["lm.lse"].f32s();
    let top_idx_ref = fx["lm.top_idx"].u32s();
    let top_val_ref = fx["lm.top_val"].f32s();
    let sidx = fx["lm.sample_idx"].u32s();
    let sval = fx["lm.sample_val"].f32s();
    let k = dense::LM_TOPK;
    let xd = upload(&e.ctx, &x);
    let ck = zeros::<u32>(&e.ctx, dense::LM_CAND);
    let ci = zeros::<u32>(&e.ctx, dense::LM_CAND);
    let st = zeros::<f32>(&e.ctx, 2 * dense::LM_STATS);
    let counter = zeros::<u32>(&e.ctx, 1);
    let mut prev: Option<(Vec<f32>, Vec<u32>)> = None;
    for m in MS {
        let logits = zeros::<f32>(&e.ctx, m * vocab);
        let tv = zeros::<f32>(&e.ctx, m * k);
        let ti = zeros::<u32>(&e.ctx, m * k);
        let lse = zeros::<f32>(&e.ctx, m);
        let f = e.module.function(names::GEMV_LM_HEAD[dense::variant(m)]).unwrap();
        let (wp, sp, v, xp, ldx, mm, lp, ldl, ckp, cip, stp, cp, tvp, tip, lsp, rv) = (
            p.w.device_ptr(), p.s.device_ptr(), vocab as i32, xd.device_ptr(), H as i32, m as i32, logits.device_ptr(),
            vocab as i32, ck.device_ptr(), ci.device_ptr(), st.device_ptr(), counter.device_ptr(), tv.device_ptr(),
            ti.device_ptr(), lse.device_ptr(), vocab as i32,
        );
        unsafe {
            e.stream
                .launch(
                    &f,
                    &cfg(dense::LM_HEAD_THREADS, 0),
                    &mut args![wp, sp, v, xp, ldx, mm, lp, ldl, ckp, cip, stp, cp, tvp, tip, lsp, rv],
                )
                .unwrap()
        };
        e.stream.synchronize().unwrap();
        assert_eq!(counter.to_vec().unwrap(), vec![0], "lm_head: counter not reset");
        let lg = logits.to_vec().unwrap();
        let (tv, ti, lse) = (tv.to_vec().unwrap(), ti.to_vec().unwrap(), lse.to_vec().unwrap());
        let mut worst = 0f32;
        for r in 0..m {
            let row = &lg[r * vocab..(r + 1) * vocab];
            // Logits against the float64 reference on 4096 sampled tokens:
            // 2e-5 x the RMS of the reference top-64 values plus 1e-5 |ref|
            // (FP32 accumulation of H products in a different order).
            let scale = rms(&top_val_ref[r * k..(r + 1) * k]);
            let tol_of = |v: f32| 2e-5 * scale + 1e-5 * v.abs();
            for (j, &i) in sidx.iter().enumerate() {
                let (g, w) = (row[i as usize], sval[r * sidx.len() + j]);
                assert!((g - w).abs() <= tol_of(w), "lm_head M={m} row {r} token {i}: got {g}, want {w}");
                worst = worst.max((g - w).abs() / tol_of(w));
            }
            // Top-64 exactly equals the top of the kernel's own logits
            // (descending, ties to the lower token id).
            let mut order: Vec<u32> = (0..vocab as u32).collect();
            order.select_nth_unstable_by(k, |&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
            let mut top: Vec<u32> = order[..k].to_vec();
            top.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
            assert_eq!(&ti[r * k..(r + 1) * k], &top[..], "lm_head M={m} row {r}: top-64 ids");
            for j in 0..k {
                assert_eq!(tv[r * k + j], row[top[j] as usize], "lm_head M={m} row {r}: top value {j}");
                // Against the reference: values within the logit tolerance,
                // ids equal unless the reference values are that close.
                let (g, w) = (tv[r * k + j], top_val_ref[r * k + j]);
                assert!((g - w).abs() <= tol_of(w), "lm_head M={m} row {r} rank {j}: got {g}, want {w}");
                if ti[r * k + j] != top_idx_ref[r * k + j] {
                    let pos = top_idx_ref[r * k..(r + 1) * k].iter().position(|&t| t == ti[r * k + j]);
                    let close = pos.is_some_and(|p| (top_val_ref[r * k + p] - w).abs() <= 2.0 * tol_of(w))
                        || (j == k - 1 && (g - w).abs() <= tol_of(w));
                    assert!(close, "lm_head M={m} row {r} rank {j}: id {} vs ref {}", ti[r * k + j], top_idx_ref[r * k + j]);
                }
            }
            // LSE: against float64 over the kernel's logits (1e-5 relative) and
            // against the reference (1e-4 absolute).
            let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let own = mx + row.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
            assert!((lse[r] as f64 - own).abs() <= 1e-5 * own.abs().max(1.0), "lm_head M={m} row {r}: lse {} vs {own}", lse[r]);
            assert!((lse[r] - lse_ref[r]).abs() <= 1e-4 * lse_ref[r].abs().max(1.0), "lm_head M={m} row {r}: lse {} vs ref {}", lse[r], lse_ref[r]);
        }
        println!("lm_head M={m}: worst logit error / tolerance {worst:.3}");
        // Batch invariance: the rows of this M equal those of the previous M.
        if let Some((pl, pi)) = &prev {
            let pm = pl.len() / vocab;
            let n = pm.min(m);
            assert!(lg[..n * vocab] == pl[..n * vocab], "lm_head: logits of M={m} differ from M={pm}");
            assert_eq!(ti[..n * k], pi[..n * k], "lm_head: top ids of M={m} differ from M={pm}");
        }
        prev = Some((lg, ti));
    }

    // Item 10: with real_vocab below the padded vocabulary the padded columns are -inf, no top-64 id reaches them,
    // the real columns are bit-identical, and the lse sums the real columns only.
    {
        let m = 8usize;
        let real = vocab - 77;
        let run = |rv: usize| {
            let logits = zeros::<f32>(&e.ctx, m * vocab);
            let tv = zeros::<f32>(&e.ctx, m * k);
            let ti = zeros::<u32>(&e.ctx, m * k);
            let lse = zeros::<f32>(&e.ctx, m);
            let f = e.module.function(names::GEMV_LM_HEAD[dense::variant(m)]).unwrap();
            let (wp, sp, v, xp, ldx, mm, lp, ldl, ckp, cip, stp, cp, tvp, tip, lsp, rvv) = (
                p.w.device_ptr(), p.s.device_ptr(), vocab as i32, xd.device_ptr(), H as i32, m as i32, logits.device_ptr(),
                vocab as i32, ck.device_ptr(), ci.device_ptr(), st.device_ptr(), counter.device_ptr(), tv.device_ptr(),
                ti.device_ptr(), lse.device_ptr(), rv as i32,
            );
            unsafe {
                e.stream
                    .launch(&f, &cfg(dense::LM_HEAD_THREADS, 0), &mut args![wp, sp, v, xp, ldx, mm, lp, ldl, ckp, cip, stp, cp, tvp, tip, lsp, rvv])
                    .unwrap()
            };
            e.stream.synchronize().unwrap();
            (logits.to_vec().unwrap(), ti.to_vec().unwrap(), lse.to_vec().unwrap())
        };
        let (full_lg, _, _) = run(vocab);
        let (lg, ti, lse) = run(real);
        for r in 0..m {
            let (a, b) = (&full_lg[r * vocab..(r + 1) * vocab], &lg[r * vocab..(r + 1) * vocab]);
            assert!(a[..real].iter().zip(&b[..real]).all(|(x, y)| x.to_bits() == y.to_bits()), "padded run changed a real logit, row {r}");
            assert!(b[real..].iter().all(|&v| v == f32::NEG_INFINITY), "row {r}: a padded column is not -inf");
            assert!(ti[r * k..(r + 1) * k].iter().all(|&i| (i as usize) < real), "row {r}: top-64 holds a padded id");
            let mx = b[..real].iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let own = mx + b[..real].iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
            assert!((lse[r] as f64 - own).abs() <= 1e-5 * own.abs().max(1.0), "row {r}: lse {} vs real-columns {own}", lse[r]);
        }
    }
}

// --- PDL chain ------------------------------------------------------------------------------

/// hc_pre -> gemv_in -> gemv_proj_out, each consuming the previous kernel's
/// output, captured in one graph with programmatic dependent launch, must
/// equal the same launches run one at a time with a synchronise between.
/// This checks that every kernel reads its inputs only after
/// griddepcontrol.wait.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn pdl_chain_equals_serial_launches() {
    let e = env();
    let fx = fixture();
    let hcp = format!("{L}layers.0.attn_hyper_connection.");
    let pd = pack(&e, &[&format!("{hcp}input_mix_weight_down.weight"), &format!("{hcp}block_inject_weight.weight")]);
    let pu = pack(&e, &[&format!("{hcp}input_mix_weight_up.weight")]);
    let g = format!("{L}layers.0.linear_attn.");
    let t: Vec<String> = ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"].iter().map(|n| format!("{g}{n}.weight")).collect();
    let pin = pack(&e, &t.iter().map(String::as_str).collect::<Vec<_>>());
    let pout = pack(&e, &[&format!("{g}out_proj.weight")]);
    let norm = upload(&e.ctx, &read_all(&e, &format!("{hcp}hc_norm.weight")));
    let x0 = fx["hc_attn.X"].u16s();
    let m = 5usize;
    let n_in = pin.strips * 8;

    let run = |graph: bool| -> (Vec<u16>, Vec<u16>) {
        let xres = upload(&e.ctx, &x0[..m * XW]);
        let bi = zeros::<u16>(&e.ctx, m * H);
        let inj = zeros::<u16>(&e.ctx, m * HC);
        let proj = zeros::<u16>(&e.ctx, m * n_in);
        let pbuf = zeros::<f32>(&e.ctx, dense::HC_P_FLOATS);
        let rr = zeros::<f32>(&e.ctx, dense::HC_RRMS_FLOATS);
        let act = zeros::<u16>(&e.ctx, dense::HC_ACT_ELEMS);
        let bar = zeros::<u32>(&e.ctx, 1);
        let partial = zeros::<f32>(&e.ctx, dense::PROJ_OUT_PARTIAL_FLOATS);
        let counters = zeros::<u32>(&e.ctx, dense::PROJ_OUT_COUNTERS);
        let fh = e.module.function(names::HC_PRE[0]).unwrap();
        fh.set_max_dynamic_shared_mem(dense::HC_PRE_SMEM_BYTES).unwrap();
        let fi = e.module.function(names::GEMV_IN[0]).unwrap();
        let fo = e.module.function(names::GEMV_PROJ_OUT[0]).unwrap();
        let mm = m as i32;
        let launch_all = || unsafe {
            let (xp, np, wd, sd, ds, wu, su, bp, ip, pp, rp, ap, barp) = (
                xres.device_ptr(), norm.device_ptr(), pd.w.device_ptr(), pd.s.device_ptr(), pd.strips as i32,
                pu.w.device_ptr(), pu.s.device_ptr(), bi.device_ptr(), inj.device_ptr(), pbuf.device_ptr(),
                rr.device_ptr(), act.device_ptr(), bar.device_ptr(),
            );
            e.stream
                .launch(&fh, &cfg(dense::HC_PRE_THREADS, dense::HC_PRE_SMEM_BYTES),
                        &mut args![xp, XW as i32, mm, np, wd, sd, ds, wu, su, bp, H as i32, ip, 1e-6f32, pp, rp, ap, barp])
                .unwrap();
            if !graph {
                e.stream.synchronize().unwrap();
            }
            let (wp, sp, st, op) = (pin.w.device_ptr(), pin.s.device_ptr(), pin.strips as i32, proj.device_ptr());
            dgx_gpu::launch_plus!(e.stream, &fi, &cfg(dense::IN_THREADS, 0), dgx_shapes::IS_QWEN4, 0u64;
                wp, sp, st, bp, H as i32, mm, op, n_in as i32)
            .unwrap();
            if !graph {
                e.stream.synchronize().unwrap();
            }
            // proj_out reads the first outputs of gdn_in, as many as it is wide, as its input.
            let (wp, sp, pa, cp) = (pout.w.device_ptr(), pout.s.device_ptr(), partial.device_ptr(), counters.device_ptr());
            dgx_gpu::launch_plus!(e.stream, &fo, &cfg_po(dense::PROJ_OUT_THREADS, 0), dgx_shapes::IS_QWEN4, 0u64;
                wp, sp, op, n_in as i32, mm, xp, XW as i32, ip, HC as i32, pa, cp)
            .unwrap();
        };
        if graph {
            e.stream.begin_capture().unwrap();
            launch_all();
            let exec = e.stream.end_capture().unwrap().instantiate().unwrap();
            exec.launch(&e.stream).unwrap();
            e.stream.synchronize().unwrap();
        } else {
            launch_all();
            e.stream.synchronize().unwrap();
        }
        (xres.to_vec().unwrap(), proj.to_vec().unwrap())
    };
    let (x_serial, p_serial) = run(false);
    let (x_graph, p_graph) = run(true);
    assert!(p_serial.iter().any(|&v| v != 0) && x_serial != x0[..m * XW]);
    assert_eq!(p_graph, p_serial, "gdn_in output differs under PDL");
    assert_eq!(x_graph, x_serial, "proj_out residual differs under PDL");
}
