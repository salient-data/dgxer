//! moe_route, moe_plan_from_topk and moe_experts against
//! `tests/data/moe_ref.bin`, written by `reference/moe_ref.py` from the real
//! checkpoint. Each layer test allocates about 1.45 GB of GPU memory.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use dgx_gpu::{Context, DeviceBuffer, Module, Stream};
use dgx_model::{CheckpointIndex, default_checkpoint_dir};
use dgx_moe::{HIDDEN, MoeKernels, MoeLayer, MoeScratch, NUM_EXPERTS, Plan, RANKS, ROUTER_OUT, SHARED_BYTES, SHARED_ITEM, TOP_K};

/// Reads `tests/data/{name}`. Fixtures are not distributed: generate them locally from your own licensed checkpoint
/// as crates/TEST-FIXTURES.md describes. A missing fixture skips the test, unless
/// `DGX_REQUIRE_FIXTURES=1`, which makes it fail.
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

/// One layer at a time: the tests share the GPU's 2 GB test budget.
static GPU: Mutex<()> = Mutex::new(());

struct Case {
    layer: u32,
    forced: bool,
    rows: usize,
    x: Vec<u16>,
    ids: Vec<i32>,
    w: Vec<f32>,
    sw: Vec<f32>,
    logits: Vec<f32>,
    out: Vec<f32>,
}

fn parse() -> Option<Vec<Case>> {
    let bytes = local_fixture("moe_ref.bin")?;
    let mut b = &bytes[..];
    let mut take = |n: usize| {
        let (a, r) = b.split_at(n);
        b = r;
        a
    };
    let u32s = |s: &[u8]| s.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
    let hdr = u32s(take(8));
    assert_eq!(hdr[0], 0x31454F4D);
    (0..hdr[1])
        .map(|_| {
            let h = u32s(take(12));
            let rows = h[2] as usize;
            let x = take(rows * HIDDEN * 2).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            let ids = u32s(take(rows * TOP_K * 4)).into_iter().map(|v| v as i32).collect();
            let f = |s: &[u8]| u32s(s).into_iter().map(f32::from_bits).collect::<Vec<_>>();
            let w = f(take(rows * TOP_K * 4));
            let sw = f(take(rows * 4));
            let logits = f(take(rows * ROUTER_OUT * 4));
            let out = f(take(rows * HIDDEN * 4));
            Case { layer: h[0], forced: h[1] == 1, rows, x, ids, w, sw, logits, out }
        })
        .map(Some).collect()
}

struct Gpu {
    ctx: Arc<Context>,
    stream: Stream,
    k: MoeKernels,
}

fn gpu() -> Gpu {
    let ctx = Context::new(0).unwrap();
    let module = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let k = MoeKernels::load(&module).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    Gpu { ctx, stream, k }
}

fn upload<T: Copy>(ctx: &Arc<Context>, v: &[T]) -> DeviceBuffer<T> {
    let mut b = DeviceBuffer::alloc(ctx, v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}

fn run_forced(g: &Gpu, s: &MoeScratch, layer: &MoeLayer, x: &[u16], ids: &[i32], w: &[f32], sw: &[f32]) -> Vec<f32> {
    let rows = sw.len();
    let (xd, idd, wd, swd) = (upload(&g.ctx, x), upload(&g.ctx, ids), upload(&g.ctx, w), upload(&g.ctx, sw));
    unsafe {
        s.plan_from_topk(&g.stream, &g.k, idd.device_ptr(), wd.device_ptr(), swd.device_ptr(), rows, false).unwrap();
        s.experts(&g.stream, &g.k, layer, xd.device_ptr(), rows, true).unwrap();
    }
    g.stream.synchronize().unwrap();
    let mut out = vec![0f32; rows * HIDDEN];
    s.out.copy_to_host(&mut out).unwrap();
    out
}

/// Per-row relative L2 error, worst row.
fn rel_err(got: &[f32], want: &[f32]) -> f64 {
    got.chunks(HIDDEN)
        .zip(want.chunks(HIDDEN))
        .map(|(a, b)| {
            let (mut d, mut n) = (0f64, 0f64);
            for (&x, &y) in a.iter().zip(b) {
                d += (x as f64 - y as f64).powi(2);
                n += (y as f64).powi(2);
            }
            (d / n).sqrt()
        })
        .fold(0.0, f64::max)
}

/// Checks the plan's structure against its own top-k lists.
fn check_plan(p: &Plan, rows: usize) {
    assert_eq!(p.rows, rows);
    assert_eq!(p.items[0], (SHARED_ITEM, 0, rows));
    for r in 0..rows {
        assert_eq!(p.members[r], (r as i32, TOP_K as i32));
    }
    let mut want: BTreeMap<i32, Vec<(i32, i32)>> = BTreeMap::new();
    for r in 0..rows {
        for k in 0..TOP_K {
            want.entry(p.topk_id[r * TOP_K + k]).or_default().push((r as i32, k as i32));
        }
    }
    assert_eq!(p.items.len(), 1 + want.len());
    let mut next = rows;
    for (&(e, start, count), (we, wm)) in p.items[1..].iter().zip(&want) {
        assert_eq!((e, start, count), (*we, next, wm.len()));
        assert_eq!(&p.members[start..start + count], &wm[..]);
        next += count;
    }
    assert_eq!(p.members.len(), next);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn layout_matches_device() {
    let g = gpu();
    assert!(g.k.layout_matches_device(&g.ctx, &g.stream).unwrap());
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn plan_from_topk_dedups_in_row_order() {
    let g = gpu();
    let s = MoeScratch::new(&g.ctx, 2048).unwrap();
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for rows in [1usize, 5, 31, 33, 100, 2048] {
        // Draw from a narrow pool so experts repeat across rows.
        let pool = 12 + (rows % 50);
        let mut ids = Vec::with_capacity(rows * TOP_K);
        for _ in 0..rows {
            let mut row: Vec<i32> = Vec::new();
            while row.len() < TOP_K {
                let e = ((rnd() % pool as u64) * 37 % NUM_EXPERTS as u64) as i32;
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            ids.extend(row);
        }
        let w = vec![0.1f32; rows * TOP_K];
        let sw = vec![0.5f32; rows];
        let (idd, wd, swd) = (upload(&g.ctx, &ids), upload(&g.ctx, &w), upload(&g.ctx, &sw));
        unsafe { s.plan_from_topk(&g.stream, &g.k, idd.device_ptr(), wd.device_ptr(), swd.device_ptr(), rows, false).unwrap() };
        g.stream.synchronize().unwrap();
        let p = s.read_plan().unwrap();
        assert_eq!(p.topk_id, ids);
        check_plan(&p, rows);
    }
}

fn layer_test(layer: u32) {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(all) = parse() else { return };
    let cases: Vec<Case> = all.into_iter().filter(|c| c.layer == layer).collect();
    assert!(!cases.is_empty());
    let g = gpu();
    let dir = default_checkpoint_dir().expect("checkpoint directory");
    let index = CheckpointIndex::open(&dir).unwrap();
    let ml = MoeLayer::from_checkpoint(&g.ctx, &g.stream, &g.k, &index, layer as usize).unwrap();
    let s = MoeScratch::new(&g.ctx, 32).unwrap();

    for c in &cases {
        let rows = c.rows;
        let out = if !c.forced {
            let xd = upload(&g.ctx, &c.x);
            unsafe {
                s.route(&g.stream, &g.k, &ml, xd.device_ptr(), rows, false).unwrap();
                s.experts(&g.stream, &g.k, &ml, xd.device_ptr(), rows, true).unwrap();
            }
            g.stream.synchronize().unwrap();
            let p = s.read_plan().unwrap();
            check_plan(&p, rows);
            // Routing: same experts in the same order, except where the
            // reference's own logits put two candidates within 1e-3.
            for r in 0..rows {
                let lg = &c.logits[r * ROUTER_OUT..(r + 1) * ROUTER_OUT];
                for k in 0..TOP_K {
                    let (a, b) = (p.topk_id[r * TOP_K + k], c.ids[r * TOP_K + k]);
                    assert!(
                        a == b || (lg[a as usize] - lg[b as usize]).abs() < 1e-3,
                        "layer {layer} rows {rows} row {r} rank {k}: expert {a}, reference {b}"
                    );
                    let (wa, wb) = (p.topk_w[r * TOP_K + k], c.w[r * TOP_K + k]);
                    assert!((wa - wb).abs() < 1e-4 * wb.max(1e-3) + 1e-6, "weight {wa} vs {wb}");
                }
                assert!((p.shared_w[r] - c.sw[r]).abs() < 1e-5, "shared gate {} vs {}", p.shared_w[r], c.sw[r]);
            }
            assert_eq!(p.topk_id, c.ids, "layer {layer} rows {rows}: near-tie routing; outputs not comparable");
            let mut out = vec![0f32; rows * HIDDEN];
            s.out.copy_to_host(&mut out).unwrap();
            out
        } else {
            let out = run_forced(&g, &s, &ml, &c.x, &c.ids, &c.w, &c.sw);
            let p = s.read_plan().unwrap();
            check_plan(&p, rows);
            out
        };
        let err = rel_err(&out, &c.out);
        let distinct = s.read_plan().unwrap().distinct();
        eprintln!(
            "layer {layer} {} rows {rows:2} distinct {distinct:3}: worst-row relative L2 error {err:.2e}",
            if c.forced { "forced" } else { "real  " }
        );
        assert!(err < 4e-3, "layer {layer} rows {rows}: relative error {err}");
    }

    // Batch invariance: a row's output does not depend on the other rows.
    let c = cases.iter().find(|c| c.forced && c.rows == 20).unwrap();
    let batch = run_forced(&g, &s, &ml, &c.x, &c.ids, &c.w, &c.sw);
    for r in [0usize, 7, 19] {
        let one = run_forced(
            &g,
            &s,
            &ml,
            &c.x[r * HIDDEN..(r + 1) * HIDDEN],
            &c.ids[r * TOP_K..(r + 1) * TOP_K],
            &c.w[r * TOP_K..(r + 1) * TOP_K],
            &c.sw[r..r + 1],
        );
        let b = &batch[r * HIDDEN..(r + 1) * HIDDEN];
        let diff: Vec<(usize, f32, f32)> = one.iter().zip(b).enumerate().filter(|(_, (a, b))| a != b).map(|(i, (a, b))| (i, *a, *b)).collect();
        assert!(diff.is_empty(), "row {r} differs alone vs in a 20-row batch at {} columns: {:?}", diff.len(), &diff[..diff.len().min(8)]);
    }
    // Run-to-run determinism.
    assert!(run_forced(&g, &s, &ml, &c.x, &c.ids, &c.w, &c.sw) == batch);

    // Graph capture of route + experts replays to the direct result.
    let c = cases.iter().find(|c| !c.forced && c.rows == 5).unwrap();
    let xd = upload(&g.ctx, &c.x);
    unsafe {
        s.route(&g.stream, &g.k, &ml, xd.device_ptr(), c.rows, false).unwrap();
        s.experts(&g.stream, &g.k, &ml, xd.device_ptr(), c.rows, true).unwrap();
    }
    g.stream.synchronize().unwrap();
    let mut direct = vec![0f32; c.rows * HIDDEN];
    s.out.copy_to_host(&mut direct).unwrap();
    g.stream.begin_capture().unwrap();
    unsafe {
        s.route(&g.stream, &g.k, &ml, xd.device_ptr(), c.rows, true).unwrap();
        s.experts(&g.stream, &g.k, &ml, xd.device_ptr(), c.rows, true).unwrap();
    }
    let exec = g.stream.end_capture().unwrap().instantiate().unwrap();
    for _ in 0..3 {
        exec.launch(&g.stream).unwrap();
    }
    g.stream.synchronize().unwrap();
    let mut replay = vec![0f32; c.rows * HIDDEN];
    s.out.copy_to_host(&mut replay).unwrap();
    assert!(replay == direct);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn layer_0() {
    layer_test(0);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn layer_23() {
    layer_test(23);
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn last_layer() {
    let Some(all) = parse() else { return };
    let last = all.iter().map(|c| c.layer).max().unwrap();
    assert!(last > 0, "the reference holds layer 0 only");
    println!("last layer of the reference: {last}");
    layer_test(last);
}

#[test]
#[ignore]
fn stress_determinism() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(all) = parse() else { return };
    let cases: Vec<Case> = all.into_iter().filter(|c| c.layer == 0).collect();
    let g = gpu();
    let index = CheckpointIndex::open(&default_checkpoint_dir().unwrap()).unwrap();
    let ml = MoeLayer::from_checkpoint(&g.ctx, &g.stream, &g.k, &index, 0).unwrap();
    let s = MoeScratch::new(&g.ctx, 32).unwrap();
    for rows in [1usize, 5, 20, 32] {
        let c = cases.iter().find(|c| c.forced && c.rows == rows).unwrap();
        let first = run_forced(&g, &s, &ml, &c.x, &c.ids, &c.w, &c.sw);
        let mut bad = 0;
        for it in 0..200 {
            let o = run_forced(&g, &s, &ml, &c.x, &c.ids, &c.w, &c.sw);
            if o != first {
                bad += 1;
                let d: Vec<(usize, f32, f32)> = o.iter().zip(&first).enumerate().filter(|(_, (a, b))| a != b).map(|(i, (a, b))| (i, *a, *b)).collect();
                if bad <= 3 {
                    eprintln!("rows {rows} iter {it}: {} differ, e.g. {:?}", d.len(), &d[..d.len().min(4)]);
                }
            }
        }
        eprintln!("rows {rows}: {bad}/200 runs differ");
    }
    let c = cases.iter().find(|c| c.forced && c.rows == 20).unwrap();
    let mut alone = None;
    let mut bad = 0;
    for it in 0..300 {
        let batch = run_forced(&g, &s, &ml, &c.x, &c.ids, &c.w, &c.sw);
        let one = run_forced(&g, &s, &ml, &c.x[..HIDDEN], &c.ids[..TOP_K], &c.w[..TOP_K], &c.sw[..1]);
        let a = alone.get_or_insert_with(|| one.clone());
        if *a != one || one[..] != batch[..HIDDEN] {
            bad += 1;
            if bad <= 5 {
                let d: Vec<(usize, f32, f32, f32)> = (0..HIDDEN).filter(|&i| one[i] != batch[i] || one[i] != a[i]).map(|i| (i, one[i], batch[i], a[i])).collect();
                eprintln!("iter {it}: {} cols differ (one, batch, first-one) {:?}", d.len(), &d[..d.len().min(6)]);
            }
        }
    }
    eprintln!("alone vs batch: {bad}/300 differ");
}

/// moe_experts_t8 with every routed expert a copy of the layer's FP8 shared
/// expert S: the output must be (sum of routed weights + shared weight) x S(x),
/// where S(x) comes from a run with routed weights 0 and shared weight 1.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn t8_routed_experts_match_shared_expert() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(all) = parse() else { return };
    let c = all.into_iter().find(|c| c.layer == 0 && c.forced && c.rows == 5).unwrap();
    let g = gpu();
    let index = CheckpointIndex::open(&default_checkpoint_dir().unwrap()).unwrap();
    let ml = MoeLayer::from_checkpoint(&g.ctx, &g.stream, &g.k, &index, 0).unwrap();
    let blob = ml.shared.to_vec().unwrap();
    const N: usize = 16;
    let mut wexp = DeviceBuffer::<u8>::alloc(&g.ctx, N * SHARED_BYTES).unwrap();
    let mut all = Vec::with_capacity(N * SHARED_BYTES);
    for _ in 0..N {
        all.extend_from_slice(&blob);
    }
    wexp.copy_from_host(&all).unwrap();
    let s = MoeScratch::new(&g.ctx, 32).unwrap();
    let rows = c.rows;
    // Distinct ids from 0..16 per row, several rows sharing experts.
    let ids: Vec<i32> = (0..rows).flat_map(|r| (0..TOP_K).map(move |k| ((r * 3 + k) % N) as i32)).collect();
    let run = |w: &[f32], sw: &[f32]| {
        let (xd, idd, wd, swd) = (upload(&g.ctx, &c.x), upload(&g.ctx, &ids), upload(&g.ctx, w), upload(&g.ctx, sw));
        unsafe {
            s.plan_from_topk(&g.stream, &g.k, idd.device_ptr(), wd.device_ptr(), swd.device_ptr(), rows, false).unwrap();
            s.experts_raw_t8(&g.stream, &g.k, wexp.device_ptr(), 0, ml.shared.device_ptr(), xd.device_ptr(), rows, true).unwrap();
        }
        g.stream.synchronize().unwrap();
        let mut out = vec![0f32; rows * HIDDEN];
        s.out.copy_to_host(&mut out).unwrap();
        out
    };
    let shared_only = run(&vec![0.0; rows * TOP_K], &vec![1.0; rows]);
    let both = run(&c.w, &c.sw);
    let scale: Vec<f64> = (0..rows).map(|r| c.w[r * TOP_K..(r + 1) * TOP_K].iter().map(|&v| v as f64).sum::<f64>() + c.sw[r] as f64).collect();
    let want: Vec<f32> = shared_only.iter().enumerate().map(|(i, &v)| (v as f64 * scale[i / HIDDEN]) as f32).collect();
    let err = rel_err(&both, &want);
    eprintln!("t8 routed experts: worst-row relative L2 error {err:.2e}");
    // The shared gate-up runs as K quarters (another FP32 summation order),
    // so SwiGLU outputs can round to different BF16 values.
    assert!(err < 1e-3, "relative error {err}");
}

/// Asserts that every row of `got` equals the same row of `want` bit for bit.
fn assert_rows_identical(got: &[f32], want: &[f32], rows: usize, what: &str) {
    assert_eq!(got.len(), rows * HIDDEN);
    assert_eq!(want.len(), rows * HIDDEN);
    for r in 0..rows {
        let (a, b) = (&got[r * HIDDEN..(r + 1) * HIDDEN], &want[r * HIDDEN..(r + 1) * HIDDEN]);
        let diff: Vec<(usize, f32, f32)> =
            a.iter().zip(b).enumerate().filter(|(_, (x, y))| x.to_bits() != y.to_bits()).map(|(i, (x, y))| (i, *x, *y)).collect();
        assert!(diff.is_empty(), "{what}: row {r} differs at {} columns: {:?}", diff.len(), &diff[..diff.len().min(8)]);
    }
}

/// Top-k ids for `rows` rows, distinct within each row: expert `all` in every
/// row, expert `most` in rows 0..40, the rest drawn from `pool`.
fn wide_ids(rows: usize, all: i32, most: i32, pool: &[i32]) -> Vec<i32> {
    let mut seed = 0x2545F4914F6CDD1Du64;
    let mut ids = Vec::with_capacity(rows * TOP_K);
    for r in 0..rows {
        let mut row = vec![all];
        if r < 40 {
            row.push(most);
        }
        while row.len() < TOP_K {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let e = pool[(seed % pool.len() as u64) as usize];
            if !row.contains(&e) {
                row.push(e);
            }
        }
        ids.extend(row);
    }
    ids
}

/// The 64-row expert instances (`moe_experts_w64`, `moe_experts_t8_w64`, used
/// for 33 to 64 rows) against the 32-row ones: every row of a 64-, 48- and
/// 33-row launch must be bit-identical to the same row run in two launches
/// of at most 32 rows (rows 0..32, then the rest). Forced routing puts one
/// expert in every row (an item with as many members as rows, beside the
/// shared expert) and another in rows 0..40, so items with more than 32
/// members run in chunks. The T8 case uses 16 copies of the layer's FP8
/// shared expert as routed experts.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn wide_rows_match_32_row_halves() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    const R: usize = 64;
    let Some(cases) = parse() else { return };
    let a = cases.iter().find(|c| c.layer == 0 && c.forced && c.rows == 32).unwrap();
    let b = cases.iter().find(|c| c.layer == 0 && !c.forced && c.rows == 32).unwrap();
    let x: Vec<u16> = a.x.iter().chain(&b.x).copied().collect();
    let w: Vec<f32> = a.w.iter().chain(&b.w).copied().collect();
    let sw: Vec<f32> = a.sw.iter().chain(&b.sw).copied().collect();
    assert_eq!(x.len(), R * HIDDEN);

    let g = gpu();
    let index = CheckpointIndex::open(&default_checkpoint_dir().unwrap()).unwrap();
    let ml = MoeLayer::from_checkpoint(&g.ctx, &g.stream, &g.k, &index, 0).unwrap();
    let s = MoeScratch::new(&g.ctx, R).unwrap();
    assert_eq!(s.max_expert_rows(), R);

    // NVFP4 routed experts: 7 in every row, one more in rows 0..40, the rest from
    // a pool of 96 (so other items also collect many members), spread over the model's experts.
    let step = if NUM_EXPERTS >= 512 { 5 } else { 2 };
    let (most, pool) = (step * 58 + 10, (0..96).map(|k| 11 + step * k).collect::<Vec<i32>>());
    assert!(most < NUM_EXPERTS as i32 && pool[95] < NUM_EXPERTS as i32 && !pool.contains(&most));
    let ids = wide_ids(R, 7, most, &pool);
    for rows in [64usize, 48, 33] {
        let (x, ids, w, sw) = (&x[..rows * HIDDEN], &ids[..rows * TOP_K], &w[..rows * TOP_K], &sw[..rows]);
        let full = run_forced(&g, &s, &ml, x, ids, w, sw);
        check_plan(&s.read_plan().unwrap(), rows);
        let lo = run_forced(&g, &s, &ml, &x[..32 * HIDDEN], &ids[..32 * TOP_K], &w[..32 * TOP_K], &sw[..32]);
        let hi = run_forced(&g, &s, &ml, &x[32 * HIDDEN..], &ids[32 * TOP_K..], &w[32 * TOP_K..], &sw[32..]);
        assert_rows_identical(&full, &[lo, hi].concat(), rows, &format!("moe_experts_w64, {rows} rows vs halves"));
        assert!(run_forced(&g, &s, &ml, x, ids, w, sw) == full, "{rows} rows: run-to-run");
        eprintln!("moe_experts_w64 {rows} rows: bit-identical to 32-row halves");
    }

    // T8 routed experts: 16 copies of the shared expert; 0 in every row, 1 in
    // rows 0..40.
    const N: usize = 16;
    let blob = ml.shared.to_vec().unwrap();
    let mut wexp = DeviceBuffer::<u8>::alloc(&g.ctx, N * SHARED_BYTES).unwrap();
    let all: Vec<u8> = (0..N).flat_map(|_| blob.iter().copied()).collect();
    wexp.copy_from_host(&all).unwrap();
    let pool: Vec<i32> = (2..N as i32).collect();
    let ids = wide_ids(R, 0, 1, &pool);
    let run_t8 = |x: &[u16], ids: &[i32], w: &[f32], sw: &[f32]| {
        let rows = sw.len();
        let (xd, idd, wd, swd) = (upload(&g.ctx, x), upload(&g.ctx, ids), upload(&g.ctx, w), upload(&g.ctx, sw));
        unsafe {
            s.plan_from_topk(&g.stream, &g.k, idd.device_ptr(), wd.device_ptr(), swd.device_ptr(), rows, false).unwrap();
            s.experts_raw_t8(&g.stream, &g.k, wexp.device_ptr(), 0, ml.shared.device_ptr(), xd.device_ptr(), rows, true).unwrap();
        }
        g.stream.synchronize().unwrap();
        let mut out = vec![0f32; rows * HIDDEN];
        s.out.copy_to_host(&mut out).unwrap();
        out
    };
    for rows in [64usize, 48, 33] {
        let (x, ids, w, sw) = (&x[..rows * HIDDEN], &ids[..rows * TOP_K], &w[..rows * TOP_K], &sw[..rows]);
        let full = run_t8(x, ids, w, sw);
        let lo = run_t8(&x[..32 * HIDDEN], &ids[..32 * TOP_K], &w[..32 * TOP_K], &sw[..32]);
        let hi = run_t8(&x[32 * HIDDEN..], &ids[32 * TOP_K..], &w[32 * TOP_K..], &sw[32..]);
        assert_rows_identical(&full, &[lo, hi].concat(), rows, &format!("moe_experts_t8_w64, {rows} rows vs halves"));
        eprintln!("moe_experts_t8_w64 {rows} rows: bit-identical to 32-row halves");
    }
}

/// H3: `moe_route` (the decode router: GEMV, grid barrier, `topk_warp`, plan) on a row whose input holds a NaN
/// or +Inf, so that every router logit of the row is non-finite. The row must go to the distinct experts 0..TOP_K-1 at
/// weight 1/TOP_K each (10 and 0.1 on Qwen3.8, 8 and 0.125 on Qwen4), the plan must stay complete (every (row, rank) member listed once), and every other row's top-k
/// ids, weights and shared weight must be bit-identical to the clean launch. Needs no checkpoint or fixture: the
/// router is synthetic (all weights positive, so one +Inf input makes every logit +Inf). The poisoned launch follows
/// a clean one on the same scratch, and a clean launch follows it.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn route_nonfinite_row_routes_to_first_experts() {
    let _guard = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let g = gpu();
    let s = MoeScratch::new(&g.ctx, 64).unwrap();
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    let bf16 = |f: f32| (f.to_bits() >> 16) as u16;
    let router: Vec<u16> = (0..ROUTER_OUT * HIDDEN).map(|_| bf16(0.001 + 0.03 * next())).collect();
    let router_d = upload(&g.ctx, &router);
    let first: Vec<i32> = (0..TOP_K as i32).collect();
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
    let route = |x: &[u16], rows: usize| {
        let xd = upload(&g.ctx, x);
        unsafe { s.route_raw(&g.stream, &g.k, router_d.device_ptr(), xd.device_ptr(), rows, false).unwrap() };
        g.stream.synchronize().unwrap();
        s.read_plan().unwrap()
    };
    for (rows, row, label, value) in [(24usize, 5usize, "NaN", f32::NAN), (24, 11, "+Inf", f32::INFINITY), (48, 40, "NaN, 48 rows", f32::NAN)] {
        let x: Vec<u16> = (0..rows * HIDDEN).map(|_| bf16((next() - 0.5) * 4.0)).collect();
        let clean = route(&x, rows);
        let mut bad = x.clone();
        bad[row * HIDDEN + 17] = bf16(value);
        let hit = route(&bad, rows);

        assert_eq!(hit.rows, rows);
        assert_eq!(hit.topk_id[row * TOP_K..(row + 1) * TOP_K], first[..], "{label}: poisoned row {row} ids");
        for k in 0..TOP_K {
            let w = hit.topk_w[row * TOP_K + k];
            assert!((w - 1.0 / TOP_K as f32).abs() < 1e-7, "{label}: poisoned row {row} weight {k} is {w}, want 1/{TOP_K}");
        }
        // The plan is complete: every row's TOP_K routed ranks and its shared rank are listed once.
        let members: std::collections::BTreeSet<(i32, i32)> = hit.members.iter().copied().collect();
        assert_eq!(hit.members.len(), rows * RANKS, "{label}: plan member count");
        assert_eq!(members.len(), rows * RANKS, "{label}: plan lists a (row, rank) twice");
        assert_eq!(hit.items.iter().map(|&(_, _, n)| n).sum::<usize>(), hit.members.len(), "{label}: plan item counts");
        for r in 0..rows {
            let mut ids = hit.topk_id[r * TOP_K..(r + 1) * TOP_K].to_vec();
            ids.sort();
            ids.dedup();
            assert_eq!(ids.len(), TOP_K, "{label}: row {r} has repeated experts");
        }
        for r in (0..rows).filter(|&r| r != row) {
            assert_eq!(hit.topk_id[r * TOP_K..(r + 1) * TOP_K], clean.topk_id[r * TOP_K..(r + 1) * TOP_K], "{label}: row {r} ids");
            assert_eq!(bits(&hit.topk_w[r * TOP_K..(r + 1) * TOP_K]), bits(&clean.topk_w[r * TOP_K..(r + 1) * TOP_K]), "{label}: row {r} weights");
            assert_eq!(hit.shared_w[r].to_bits(), clean.shared_w[r].to_bits(), "{label}: row {r} shared_w");
        }
        assert_ne!(clean.topk_id[row * TOP_K..(row + 1) * TOP_K], first[..], "clean row {row} routes to experts 0..9 by chance");
        // No state outlives the poisoned launch.
        let again = route(&x, rows);
        assert!(again.topk_id == clean.topk_id && bits(&again.topk_w) == bits(&clean.topk_w) && bits(&again.shared_w) == bits(&clean.shared_w));
        eprintln!(
            "moe_route nonfinite row {row} ({label}): ids 0..{} weights 1/{TOP_K}, plan complete, other {} rows bit-identical ({rows} rows), clean relaunch identical",
            TOP_K - 1,
            rows - 1
        );
    }
}
