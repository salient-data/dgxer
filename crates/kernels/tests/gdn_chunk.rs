//! The chunked GDN prefill (`gdn_chunk_fwd`)
//! against `tests/data/gdn_chunk_ref.bin` (see crates/TEST-FIXTURES.md), the output of
//! the sequential decode recurrence in float64 from a warmed-up BF16 state, with
//! layer 0's weights. Cases cover two full chunks plus a tail with a snapshot,
//! exactly one chunk, and a single partial chunk.

mod common;

use common::*;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Function, LaunchConfig, Stream, args};
use dgx_kernels::names;

const NV: usize = 48;
const D: usize = 128;
const QKV: usize = 10240;
const PROJ_W: usize = 16480;
const STATE: usize = NV * D * D;

struct Case {
    t: usize,
    snap_every: usize,
    proj: Vec<u16>,
    core: Vec<u16>,
    state: Vec<u16>,
    conv: Vec<u16>,
    snaps: Vec<Vec<u16>>,
}

struct Fixture {
    conv_w: Vec<u16>,
    a_log: Vec<u16>,
    dt_bias: Vec<u16>,
    norm: Vec<u16>,
    state0: Vec<u16>,
    conv0: Vec<u16>,
    cases: Vec<Case>,
}

fn load() -> Fixture {
    let bytes = fixture("gdn_chunk_ref.bin");
    let mut r = Reader(&bytes);
    assert_eq!(r.take(8), b"GDNCHK01");
    let n_cases = r.u32() as usize;
    let (conv_w, a_log, dt_bias, norm) = (r.u16s(QKV * 4), r.u16s(NV), r.u16s(NV), r.u16s(D));
    let (state0, conv0) = (r.u16s(STATE), r.u16s(3 * QKV));
    let cases = (0..n_cases)
        .map(|_| {
            let (t, snap_every) = (r.u32() as usize, r.u32() as usize);
            let proj = r.u16s(t * PROJ_W);
            let core = r.u16s(t * NV * D);
            let state = r.u16s(STATE);
            let conv = r.u16s(3 * QKV);
            let n = r.u32() as usize;
            let snaps = (0..n).map(|_| r.u16s(STATE)).collect();
            Case { t, snap_every, proj, core, state, conv, snaps }
        })
        .collect();
    assert!(r.done());
    Fixture { conv_w, a_log, dt_bias, norm, state0, conv0, cases }
}

/// One sequence's buffers and the launch of `gdn_chunk_fwd` over its rows.
struct Run {
    ctx: Arc<Context>,
    stream: Stream,
    f: Function,
    weights: [DeviceBuffer<u16>; 4],
}

struct Seq {
    snap_slot: DeviceBuffer<i32>,
    snap_conv: DeviceBuffer<u16>,
    proj: DeviceBuffer<u16>,
    state: DeviceBuffer<u16>,
    conv: DeviceBuffer<u16>,
    core: DeviceBuffer<u16>,
    snaps: DeviceBuffer<u16>,
    t: usize,
}

impl Run {
    fn new(fx: &Fixture) -> Self {
        let (ctx, module) = setup();
        let stream = Stream::new(&ctx).unwrap();
        let f = module.function(names::GDN_CHUNK_FWD).unwrap();
        f.set_max_dynamic_shared_mem(dgx_kernels::GDN_CHUNK_SMEM).unwrap();
        let weights = [upload(&ctx, &fx.conv_w), upload(&ctx, &fx.a_log), upload(&ctx, &fx.dt_bias), upload(&ctx, &fx.norm)];
        Run { ctx, stream, f, weights }
    }

    fn seq(&self, fx: &Fixture, proj: &[u16], n_snaps: usize) -> Seq {
        let t = proj.len() / PROJ_W;
        // Snapshot k goes to slot n_snaps - 1 - k (reversed, to exercise the indirection).
        let slots: Vec<i32> = (0..n_snaps.max(1)).map(|k| (n_snaps.max(1) - 1 - k) as i32).collect();
        Seq {
            snap_slot: upload(&self.ctx, &slots),
            snap_conv: zeros(&self.ctx, n_snaps.max(1) * 3 * QKV),
            proj: upload(&self.ctx, proj),
            state: upload(&self.ctx, &fx.state0),
            conv: upload(&self.ctx, &fx.conv0),
            core: zeros(&self.ctx, t * NV * D),
            snaps: zeros(&self.ctx, n_snaps.max(1) * STATE),
            t,
        }
    }

    fn launch(&self, s: &Seq, snap_every: usize) {
        let (pp, ps, tt, cp) = (s.proj.device_ptr(), PROJ_W as i32, s.t as i32, s.conv.device_ptr());
        let [cw, al, dt, nw] = &self.weights;
        let (cwp, alp, dtp, nwp) = (cw.device_ptr(), al.device_ptr(), dt.device_ptr(), nw.device_ptr());
        let (sp, corep, snp, pos0, se) = (s.state.device_ptr(), s.core.device_ptr(), s.snaps.device_ptr(), 0i32, snap_every as i32);
        let (slp, sst, scp, cst) = (s.snap_slot.device_ptr(), STATE as i64, s.snap_conv.device_ptr(), (3 * QKV) as i64);
        let cfg = LaunchConfig { grid: (NV as u32, 1, 1), block: (256, 1, 1), shared_mem_bytes: dgx_kernels::GDN_CHUNK_SMEM, pdl: true };
        unsafe {
            self.stream.launch(&self.f, &cfg, &mut args![pp, ps, tt, cp, cwp, alp, dtp, nwp, sp, corep, snp, pos0, se, slp, sst, scp, cst]).unwrap();
        }
    }
}

/// Tolerances: the output element-wise as gdn_step's tests. The state is
/// checked statistically (RMS error <= 0.5% of its RMS, worst element <= 25%
/// of it): the chunked form runs its products on FP16 tensor-core operands
/// (S, T and D rounded to FP16), about 0.12% RMS overall, and a few elements
/// land one BF16 step away.
fn check_state(what: &str, d: &Diff) {
    assert!(d.rel_rms <= 5e-3 && d.max_abs <= 0.25 * d.rms_ref, "{what}: {d:?}");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn gdn_chunk_matches_sequential_recurrence() {
    let fx = load();
    let run = Run::new(&fx);
    for c in &fx.cases {
        let s = run.seq(&fx, &c.proj, c.snaps.len());
        run.launch(&s, c.snap_every);
        run.stream.synchronize().unwrap();
        let what = format!("T={}", c.t);
        let d = compare(&bf16s(&s.core.to_vec().unwrap()), &bf16s(&c.core), 2.0 / 128.0, 1.0 / 64.0);
        println!("{what} core: {d:?}");
        let ds = compare(&bf16s(&s.state.to_vec().unwrap()), &bf16s(&c.state), 0.0, 0.0);
        println!("{what} state: {ds:?}");
        assert_eq!(d.bad, 0, "{what} core: {d:?}");
        check_state(&format!("{what} state"), &ds);
        assert_eq!(s.conv.to_vec().unwrap(), c.conv, "{what}: conv window is a copy of the last raw inputs");
        let got = s.snaps.to_vec().unwrap();
        let conv_snap = s.snap_conv.to_vec().unwrap();
        let n = c.snaps.len();
        for (k, want) in c.snaps.iter().enumerate() {
            let slot = n - 1 - k;
            // The conv window at the boundary: the raw inputs of the 3 rows before it.
            let b = (k + 1) * c.snap_every;
            for t in 0..3 {
                let row = &c.proj[(b - 3 + t) * PROJ_W..][..QKV];
                assert_eq!(&conv_snap[(slot * 3 + t) * QKV..][..QKV], row, "{what} snapshot {k}: conv window row {t}");
            }
            let d = compare(&bf16s(&got[slot * STATE..(slot + 1) * STATE]), &bf16s(want), 0.0, 0.0);
            println!("{what} snapshot {k}: {d:?}");
            check_state(&format!("{what} snapshot {k}"), &d);
        }
    }
}

/// Times one 8,192-token prompt (rows tiled from the fixture), snapshots every
/// 2,048 rows. Run under the GPU lock: `cargo test --release -p dgx-kernels
/// --test gdn_chunk -- --ignored --nocapture`.
#[test]
#[ignore]
fn gdn_chunk_bench_8k() {
    let fx = load();
    let run = Run::new(&fx);
    let rows = &fx.cases[0].proj;
    let t0 = fx.cases[0].t;
    let t = 8192;
    let proj: Vec<u16> = (0..t).flat_map(|i| rows[(i % t0) * PROJ_W..(i % t0 + 1) * PROJ_W].to_vec()).collect();
    let s = run.seq(&fx, &proj, 4);
    run.launch(&s, 2048);
    run.stream.synchronize().unwrap();
    let reps = 10;
    let t1 = std::time::Instant::now();
    for _ in 0..reps {
        run.launch(&s, 2048);
    }
    run.stream.synchronize().unwrap();
    let ms = t1.elapsed().as_secs_f64() * 1e3 / reps as f64;
    println!("T={t}: gdn_chunk_fwd {ms:.3} ms per layer ({:.1} us per chunk); x36 layers = {:.0} ms", ms * 1e3 / (t / 64) as f64, ms * 36.0);
}
