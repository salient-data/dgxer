//! The PLE layer kernels (kernels/ple.cu) against `tests/data/ple_kernel_ref.bin`,
//! the expected outputs of a NumPy model of the PLE layer (see
//! crates/TEST-FIXTURES.md). Rows come from the checkpoint through `PleTable`'s O_DIRECT
//! reader into a pinned test row cache; weights are the checkpoint's.
//!
//! Each stage is checked on the reference's own inputs, so an error cannot hide
//! behind an upstream one, and then the whole chain is checked end to end.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Function, HostBuffer, LaunchConfig, Module, Stream, args};
use dgx_kernels::names;
use dgx_model::{CheckpointIndex, default_checkpoint_dir};
use dgx_ple::table::{DirectBuf, bf16_to_f32};
use dgx_ple::{CONTEXT_LEN, NgramHasher, PleTable, RowFormat};

const H: usize = dgx_shapes::HIDDEN;
const C: usize = dgx_shapes::HC * H;
const LAYER: &str = "model.language_model.layers.1.ple.";
const EPS: f32 = 1e-6;
/// Bytes of the largest e8 token of a build in the gather buffer (kernels/ple.cu TOKEN_BYTES): NGRAM_HEADS rows
/// of PLE_ROW_BYTES. 2560 at Qwen3.8 (FP8), 4096 at Qwen4 (BF16). A Qwen4 token of FP8 rows has 2048.
const TOKEN_BYTES: usize = dgx_shapes::NGRAM_HEADS * dgx_shapes::PLE_ROW_BYTES;
/// Threads of `ple_kv`: T_PLE_KV_WARPS warps, 17 x 32 at Qwen3.8, 14 x 32 at Qwen4.
const KV_THREADS: u32 = dgx_shapes::T_PLE_KV_WARPS as u32 * 32;
/// Shared-memory stride of one e8 token in `ple_kv` (ple.cu E8_STRIDE = H + 64: 2624 at Qwen3.8). The
/// Qwen4 kernels stage nothing in shared memory, so 0.
const E8_STRIDE: usize = if dgx_shapes::PLE_BF16 { 0 } else { H + 64 };

struct Arr {
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl Arr {
    fn u16s(&self) -> Vec<u16> {
        self.data.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
    }
    fn u32s(&self) -> Vec<u32> {
        self.data.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    fn i64s(&self) -> Vec<i64> {
        self.data.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
    }
}

struct Fixture {
    scale_bf16: u16,
    arrays: HashMap<String, Arr>,
}

impl Fixture {
    fn load() -> Self {
        let path = format!("{}/tests/data/{}ple_kernel_ref.bin", env!("CARGO_MANIFEST_DIR"), dgx_shapes::FIXTURE_SUBDIR);
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}; see crates/TEST-FIXTURES.md"));
        let mut p = &bytes[..];
        let mut take = |n: usize| {
            let (a, b) = p.split_at(n);
            p = b;
            a.to_vec()
        };
        assert_eq!(take(8), b"PLEKREF1");
        let n = u32::from_le_bytes(take(4).try_into().unwrap()) as usize;
        let scale_bf16 = u16::from_le_bytes(take(2).try_into().unwrap());
        let mut arrays = HashMap::new();
        for _ in 0..n {
            let len = u16::from_le_bytes(take(2).try_into().unwrap()) as usize;
            let name = String::from_utf8(take(len)).unwrap();
            let hdr = take(2);
            let elem = [1, 2, 4, 8, 4][hdr[0] as usize];
            let shape: Vec<usize> =
                (0..hdr[1]).map(|_| u32::from_le_bytes(take(4).try_into().unwrap()) as usize).collect();
            let data = take(shape.iter().product::<usize>() * elem);
            arrays.insert(name, Arr { shape, data });
        }
        Self { scale_bf16, arrays }
    }

    fn get(&self, case: &str, name: &str) -> &Arr {
        &self.arrays[&format!("{case}.{name}")]
    }
}

struct Weights {
    kv_tiled: DeviceBuffer<u16>,
    norm_key: DeviceBuffer<u16>,
    norm_query: DeviceBuffer<u16>,
    norm_conv: DeviceBuffer<u16>,
    conv: DeviceBuffer<u16>,
}

fn read_bf16(idx: &CheckpointIndex, name: &str) -> Vec<u16> {
    let t = idx.get(name).unwrap_or_else(|| panic!("missing {name}"));
    let mut buf = vec![0u8; t.bytes as usize];
    File::open(idx.shard_path(t)).unwrap().read_exact_at(&mut buf, t.offset).unwrap();
    buf.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

/// E4M3 (fn variant) to f32.
fn fp8_to_f32(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (((b >> 3) & 0xf) as i32, (b & 7) as f32);
    if e == 0 { s * m / 8.0 * 2f32.powi(-6) } else { s * (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

/// A PLE key or value projection as BF16 [N][K], the form `kv_weights::tile` takes. Qwen3.8 stores it as
/// BF16, and so does NVIDIA's Qwen4. Other Qwen4 files store FP8 with a BF16 scale per output channel; the BF16
/// weight is then bf16(fp8 x scale), the one rounding the host tile adds (the NumPy reference does the same,
/// reference_common/ckpt.py Dense.bf16_tile_f32).
fn read_kv_weight(idx: &CheckpointIndex, name: &str) -> Vec<u16> {
    if !dgx_shapes::IS_QWEN4 || idx.get(&format!("{name}_scale")).is_none() {
        return read_bf16(idx, name);
    }
    let t = idx.get(name).unwrap_or_else(|| panic!("missing {name}"));
    let mut codes = vec![0u8; t.bytes as usize];
    File::open(idx.shard_path(t)).unwrap().read_exact_at(&mut codes, t.offset).unwrap();
    let scales = read_bf16(idx, &format!("{name}_scale"));
    let k = codes.len() / scales.len();
    codes
        .chunks_exact(k)
        .zip(&scales)
        .flat_map(|(row, &s)| {
            let s = bf16_to_f32(s);
            row.iter().map(move |&c| {
                let u = (fp8_to_f32(c) * s).to_bits();
                ((u + (((u >> 16) & 1) + 0x7fff)) >> 16) as u16
            })
        })
        .collect()
}

fn upload<T: Copy>(ctx: &Arc<Context>, v: &[T]) -> DeviceBuffer<T> {
    let mut d = DeviceBuffer::alloc(ctx, v.len()).unwrap();
    d.copy_from_host(v).unwrap();
    d
}

struct Kernels {
    gather: Function,
    kv: Function,
    gate: Function,
    conv: Function,
    commit: Function,
}

struct Env {
    ctx: Arc<Context>,
    stream: Stream,
    k: Kernels,
    w: Weights,
    idx: CheckpointIndex,
    table: PleTable,
    fx: Fixture,
}

fn setup() -> Env {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let f = |n| module.function(n).unwrap();
    let idx = CheckpointIndex::open(&default_checkpoint_dir().expect("checkpoint")).unwrap();
    let table = PleTable::open(&idx).unwrap();
    let fx = Fixture::load();
    // The engine's choice: the Qwen4 build has a gather and a projection of its own for FP8 rows.
    let (gather, kv) = match table.format {
        RowFormat::Fp8 { scale_bf16 } => {
            assert_eq!(scale_bf16, fx.scale_bf16, "the reference was made from a table with another scale");
            if dgx_shapes::IS_QWEN4 { (names::PLE_GATHER_F8, names::PLE_KV_F8) } else { (names::PLE_GATHER, names::PLE_KV) }
        }
        RowFormat::Bf16 => (names::PLE_GATHER, names::PLE_KV),
        RowFormat::Nvfp4 { .. } => panic!("this test's reference has FP8 or BF16 rows"),
    };
    let k = Kernels {
        gather: f(gather),
        kv: f(kv),
        gate: f(names::PLE_GATE),
        conv: f(names::PLE_CONV),
        commit: f(names::PLE_COMMIT),
    };
    if E8_STRIDE > 0 {
        k.kv.set_max_dynamic_shared_mem((4 * 8 * E8_STRIDE) as u32).unwrap();
    }
    let w = Weights {
        kv_tiled: upload(
            &ctx,
            &dgx_ple::kv_weights::tile(
                &read_kv_weight(&idx, &format!("{LAYER}key_proj.weight")),
                &read_kv_weight(&idx, &format!("{LAYER}value_proj.weight")),
            ),
        ),
        norm_key: upload(&ctx, &read_bf16(&idx, &format!("{LAYER}norm_key.weight"))),
        norm_query: upload(&ctx, &read_bf16(&idx, &format!("{LAYER}norm_query.weight"))),
        norm_conv: upload(&ctx, &read_bf16(&idx, &format!("{LAYER}norm_conv.weight"))),
        conv: upload(&ctx, &read_bf16(&idx, &format!("{LAYER}conv1d.weight"))),
    };
    let stream = Stream::new(&ctx).unwrap();
    Env { ctx, stream, k, w, idx, table, fx }
}

/// Per-case device inputs and scratch.
struct Case {
    rows: u32,
    seqs: u32,
    row_seq: DeviceBuffer<u32>,
    seq_row_start: DeviceBuffer<u32>,
    hist_slot: DeviceBuffer<u32>,
    commit_rows: DeviceBuffer<u32>,
    slots: DeviceBuffer<u32>,
    _cache: HostBuffer<u8>,
    cache_ptr: u64,
    e8: DeviceBuffer<u8>,
    key: DeviceBuffer<u16>,
    value: DeviceBuffer<u16>,
    gated: DeviceBuffer<u16>,
    normed: DeviceBuffer<u16>,
    x: DeviceBuffer<u16>,
    hist: DeviceBuffer<u16>,
}

/// Builds a case: hashes its tokens (checking the fixture's ids), reads every
/// row with O_DIRECT into a pinned cache at scattered slots, and uploads it.
fn case(env: &Env, name: &str) -> Case {
    let fx = &env.fx;
    let ctx = &env.ctx;
    let seq_rows = fx.get(name, "seq_rows").u32s();
    let rows: u32 = seq_rows.iter().sum();
    let mut row_seq = Vec::new();
    let mut seq_row_start = Vec::new();
    for (s, &n) in seq_rows.iter().enumerate() {
        seq_row_start.push(row_seq.len() as u32);
        row_seq.extend(std::iter::repeat_n(s as u32, n as usize));
    }

    let config = dgx_model::ModelConfig::from_file(&env.idx.dir.join("config.json")).unwrap();
    let hasher = NgramHasher::from_checkpoint(&env.idx, config.text_config.eos_token_id).unwrap();
    let ctxs: Vec<[i64; CONTEXT_LEN]> =
        fx.get(name, "context").i64s().chunks_exact(2).map(|c| [c[0], c[1]]).collect();
    let ids = hasher.batch_row_ids(&fx.get(name, "tokens").i64s(), &fx.get(name, "qsl").i64s(), &ctxs);
    let want_ids = fx.get(name, "row_ids").i64s();
    assert_eq!(ids.concat(), want_ids, "{name}: row ids differ from the reference");

    // A pinned cache with room for 4x the distinct rows; slot = a fixed
    // scramble of the row's first-use order, so slots are neither dense nor sorted.
    let slot_bytes = env.table.format.slot_bytes();
    let mut slot_of: HashMap<i64, u32> = HashMap::new();
    let n_slots = (want_ids.len() * 4) as u32;
    let mut cache = HostBuffer::<u8>::alloc_zeroed(ctx, n_slots as usize * slot_bytes).unwrap();
    let mut buf = DirectBuf::new();
    let mut slots = Vec::with_capacity(want_ids.len());
    for &id in &want_ids {
        let next = slot_of.len() as u32;
        let slot = *slot_of.entry(id).or_insert_with(|| (next * 7919 + 13) % n_slots);
        slots.push(slot);
    }
    let mut seen = std::collections::HashSet::new();
    for (&id, &slot) in &slot_of {
        assert!(seen.insert(slot), "slot collision; pick another scramble");
        let row = env.table.read_row_direct(id as u64, &mut buf).unwrap();
        cache.as_mut_slice()[slot as usize * slot_bytes..][..slot_bytes].copy_from_slice(&row[..slot_bytes]);
    }
    let cache_ptr = cache.device_ptr();

    let r = rows as usize;
    assert_eq!(fx.get(name, "x").shape, [r, C]);
    let zeros = |n: usize| upload(ctx, &vec![0u16; n]);
    Case {
        rows,
        seqs: seq_rows.len() as u32,
        row_seq: upload(ctx, &row_seq),
        seq_row_start: upload(ctx, &seq_row_start),
        hist_slot: upload(ctx, &fx.get(name, "hist_slot").u32s()),
        commit_rows: upload(ctx, &fx.get(name, "commit_rows").u32s()),
        slots: upload(ctx, &slots),
        _cache: cache,
        cache_ptr,
        e8: upload(ctx, &vec![0u8; r * TOKEN_BYTES]),
        key: zeros(r * C),
        value: zeros(r * H),
        gated: zeros(r * C),
        normed: zeros(r * C),
        x: upload(ctx, &fx.get(name, "x").u16s()),
        hist: upload(ctx, &fx.get(name, "hist").u16s()),
    }
}

impl Env {
    fn gather_kv(&self, c: &Case) {
        let scale = bf16_to_f32(self.fx.scale_bf16);
        let (cache, slots, e8) = (c.cache_ptr, c.slots.device_ptr(), c.e8.device_ptr());
        let (w, key, value) = (self.w.kv_tiled.device_ptr(), c.key.device_ptr(), c.value.device_ptr());
        let rows = c.rows;
        // One uint4 a thread.
        let gather_threads = (dgx_shapes::NGRAM_HEADS * self.table.format.slot_bytes() / 16) as u32;
        let mut kv_cfg = LaunchConfig::linear(48, KV_THREADS).with_pdl(true);
        kv_cfg.shared_mem_bytes = rows.div_ceil(8) * 8 * E8_STRIDE as u32;
        unsafe {
            self.stream.launch(&self.k.gather, &LaunchConfig::linear(rows, gather_threads), &mut args![cache, slots, e8]).unwrap();
            // Qwen4 builds take a row-scale pointer last (kernels/shapes.cuh DGX_RS_PARAM); 0 = none.
            dgx_gpu::launch_plus!(self.stream, &self.k.kv, &kv_cfg, dgx_shapes::IS_QWEN4, 0u64; e8, scale, w, key, value, rows).unwrap();
        }
        self.stream.synchronize().unwrap();
    }

    fn gate(&self, c: &Case) {
        let w = &self.w;
        let a = (c.key.device_ptr(), c.value.device_ptr(), c.x.device_ptr());
        let n = (w.norm_key.device_ptr(), w.norm_query.device_ptr(), w.norm_conv.device_ptr());
        let o = (c.gated.device_ptr(), c.normed.device_ptr());
        let cfg = LaunchConfig { grid: (c.rows, 4, 1), block: (256, 1, 1), shared_mem_bytes: 0, pdl: true };
        unsafe {
            self.stream.launch(&self.k.gate, &cfg, &mut args![a.0, a.1, a.2, n.0, n.1, n.2, o.0, o.1, EPS]).unwrap();
        }
        self.stream.synchronize().unwrap();
    }

    fn conv(&self, c: &Case) {
        let p = (c.normed.device_ptr(), c.gated.device_ptr(), c.hist.device_ptr(), self.w.conv.device_ptr());
        let s = (c.row_seq.device_ptr(), c.seq_row_start.device_ptr(), c.hist_slot.device_ptr(), c.x.device_ptr());
        let cfg = LaunchConfig { grid: (c.rows, (C / 512) as u32, 1), block: (256, 1, 1), shared_mem_bytes: 0, pdl: true };
        unsafe {
            self.stream.launch(&self.k.conv, &cfg, &mut args![p.0, p.1, p.2, p.3, s.0, s.1, s.2, s.3]).unwrap();
        }
        self.stream.synchronize().unwrap();
    }

    fn commit(&self, c: &Case) {
        let p = (c.normed.device_ptr(), c.seq_row_start.device_ptr(), c.hist_slot.device_ptr());
        let (n, h) = (c.commit_rows.device_ptr(), c.hist.device_ptr());
        let cfg = LaunchConfig { grid: (c.seqs, (C / 512) as u32, 1), block: (256, 1, 1), shared_mem_bytes: 0, pdl: true };
        unsafe {
            self.stream.launch(&self.k.commit, &cfg, &mut args![p.0, p.1, p.2, n, h]).unwrap();
        }
        self.stream.synchronize().unwrap();
    }
}

/// Distance in BF16 units in the last place (sign-magnitude ordering).
fn ulps(a: u16, b: u16) -> u32 {
    let key = |x: u16| if x & 0x8000 != 0 { 0x8000 - (x & 0x7fff) as i32 } else { 0x8000 + x as i32 };
    (key(a) - key(b)).unsigned_abs()
}

struct Diff {
    max_ulp: u32,
    n_diff: usize,
    n: usize,
    /// ||got - want|| / ||want||, in f32.
    rel_l2: f64,
}

fn diff(got: &[u16], want: &[u16]) -> Diff {
    assert_eq!(got.len(), want.len());
    let (mut max_ulp, mut n_diff, mut e2, mut w2) = (0, 0, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let u = ulps(g, w);
        max_ulp = max_ulp.max(u);
        n_diff += (u != 0) as usize;
        let (gf, wf) = (bf16_to_f32(g) as f64, bf16_to_f32(w) as f64);
        e2 += (gf - wf) * (gf - wf);
        w2 += wf * wf;
    }
    Diff { max_ulp, n_diff, n: got.len(), rel_l2: (e2 / w2.max(1e-30)).sqrt() }
}

fn report(case: &str, what: &str, d: &Diff) {
    eprintln!(
        "{case:8} {what:10} max {:3} ulp, {:6} of {:7} differ ({:.3}%), rel L2 {:.2e}",
        d.max_ulp,
        d.n_diff,
        d.n,
        100.0 * d.n_diff as f64 / d.n as f64,
        d.rel_l2
    );
}

const CASES: [&str; 3] = ["odd", "spec", "prefill"];

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn gather_and_kv_projection_match_reference() {
    let env = setup();
    for name in CASES {
        let c = case(&env, name);
        env.gather_kv(&c);
        // The gathered bytes are the rows themselves: check the dequantised e
        // indirectly through key/value, which use every byte.
        for (what, got, want) in [("key", &c.key, "key"), ("value", &c.value, "value")] {
            let d = diff(&got.to_vec().unwrap(), &env.fx.get(name, want).u16s());
            report(name, what, &d);
            // FP32 accumulation in a different order than the FP64 reference
            // moves a few results across a BF16 rounding boundary. Outputs near
            // zero (cancellation) can then differ by many ulps but by little in
            // absolute terms, so the bound is on the relative L2 error.
            assert!(d.rel_l2 < 5e-4 && d.n_diff * 50 < d.n, "{name} {what}");
        }
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn gate_matches_reference() {
    let env = setup();
    for name in CASES {
        let mut c = case(&env, name);
        c.key.copy_from_host(&env.fx.get(name, "key").u16s()).unwrap();
        c.value.copy_from_host(&env.fx.get(name, "value").u16s()).unwrap();
        env.gate(&c);
        for (what, got) in [("gated", &c.gated), ("normed", &c.normed)] {
            let d = diff(&got.to_vec().unwrap(), &env.fx.get(name, what).u16s());
            report(name, what, &d);
            assert!(d.max_ulp <= 1 && d.n_diff * 100 < d.n, "{name} {what}");
        }
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn conv_and_commit_match_reference() {
    let env = setup();
    for name in CASES {
        let mut c = case(&env, name);
        c.gated.copy_from_host(&env.fx.get(name, "gated").u16s()).unwrap();
        c.normed.copy_from_host(&env.fx.get(name, "normed").u16s()).unwrap();
        let hist_before = c.hist.to_vec().unwrap();

        // X = 0 exposes the layer output itself, below X's rounding.
        c.x.memset_u8(0).unwrap();
        env.conv(&c);
        let d = diff(&c.x.to_vec().unwrap(), &env.fx.get(name, "ple_out").u16s());
        report(name, "ple_out", &d);
        assert!(d.max_ulp <= 1 && d.n_diff * 100 < d.n, "{name} ple_out");

        c.x.copy_from_host(&env.fx.get(name, "x").u16s()).unwrap();
        env.conv(&c);
        let d = diff(&c.x.to_vec().unwrap(), &env.fx.get(name, "x_out").u16s());
        report(name, "x_out", &d);
        assert!(d.max_ulp <= 1 && d.n_diff * 1000 < d.n, "{name} x_out");
        assert_eq!(c.hist.to_vec().unwrap(), hist_before, "{name}: ple_conv wrote the history");

        env.commit(&c);
        assert_eq!(c.hist.to_vec().unwrap(), env.fx.get(name, "hist_out").u16s(), "{name}: committed history");
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn whole_layer_matches_reference() {
    let env = setup();
    for name in CASES {
        let c = case(&env, name);
        env.gather_kv(&c);
        env.gate(&c);
        env.conv(&c);
        let x = env.fx.get(name, "x").u16s();
        let got = c.x.to_vec().unwrap();
        let want = env.fx.get(name, "x_out").u16s();
        let d = diff(&got, &want);
        report(name, "x_out", &d);
        assert!(d.n_diff * 200 < d.n, "{name} x_out");
        for what in ["gated", "normed"] {
            let buf = if what == "gated" { &c.gated } else { &c.normed };
            let d = diff(&buf.to_vec().unwrap(), &env.fx.get(name, what).u16s());
            report(name, what, &d);
            // The gate g is one BF16 scalar per (row, stream): when key's
            // rounding differences flip it by one ulp, a whole 2560-wide stream
            // moves by 2^-8 relative. Only the aggregate error is bounded.
            assert!(d.rel_l2 < 2e-3, "{name} {what}");
        }
        // The layer's contribution, X_out - X, against the reference's.
        let delta = |o: &[u16]| -> Vec<f64> {
            o.iter().zip(&x).map(|(&a, &b)| bf16_to_f32(a) as f64 - bf16_to_f32(b) as f64).collect()
        };
        let (dg, dw) = (delta(&got), delta(&want));
        let e2: f64 = dg.iter().zip(&dw).map(|(a, b)| (a - b) * (a - b)).sum();
        let w2: f64 = dw.iter().map(|b| b * b).sum();
        let rel = (e2 / w2).sqrt();
        eprintln!("{name:8} delta X    rel L2 {rel:.2e}");
        assert!(rel < 5e-3, "{name} X_out - X");
    }
}

/// Times ple_kv (the 65.5 MB BF16 weight stream) at R = 1, 8, 32. Run under the
/// GPU lock: `flock .gpu-bench.lock cargo test --release -p dgx-ple --test
/// ple_kernel -- --ignored --nocapture bench_kv`.
#[test]
#[ignore]
fn bench_kv() {
    let env = setup();
    let c = case(&env, "prefill");
    let ev = |_: ()| dgx_gpu::Event::new(&env.ctx).unwrap();
    let (e0, e1) = (ev(()), ev(()));
    let bytes = ((C + H) * H * 2) as f64;
    for rows in [1u32, 8, 32] {
        let scale = 1.0f32;
        let (e8, w, key, value) = (c.e8.device_ptr(), env.w.kv_tiled.device_ptr(), c.key.device_ptr(), c.value.device_ptr());
        let mut cfg = LaunchConfig::linear(48, KV_THREADS).with_pdl(true);
        cfg.shared_mem_bytes = rows.div_ceil(8) * 8 * E8_STRIDE as u32;
        let iters = 200;
        for pass in 0..2 {
            e0.record(&env.stream).unwrap();
            for _ in 0..iters {
                unsafe {
                    dgx_gpu::launch_plus!(env.stream, &env.k.kv, &cfg, dgx_shapes::IS_QWEN4, 0u64; e8, scale, w, key, value, rows).unwrap();
                }
            }
            e1.record(&env.stream).unwrap();
            e1.synchronize().unwrap();
            if pass == 1 {
                let us = e1.elapsed_ms_since(&e0).unwrap() as f64 * 1e3 / iters as f64;
                eprintln!("ple_kv R={rows:2}: {us:6.1} us, {:5.1} GB/s", bytes / us / 1e3);
            }
        }
    }
}
