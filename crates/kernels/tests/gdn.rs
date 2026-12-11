//! `gdn_step` against `tests/data/gdn_ref.bin`, the expected outputs of a NumPy
//! reference with layer 0's weights (see crates/TEST-FIXTURES.md).

mod common;

use std::sync::Arc;

use common::*;
use dgx_gpu::{Context, DeviceBuffer, Function, LaunchConfig, Stream, args};
use dgx_kernels::names;

const NV: usize = 48;
const D: usize = 128;
const QKV: usize = 10240;
const PROJ_W: usize = 16480;
const OUT_W: usize = NV * D;
const STATE: usize = NV * D * D;
const PEND_ROWS: usize = 32;
const PEND_W: usize = QKV + 2 * NV;

struct Fixture {
    n_seq: usize,
    conv_w: Vec<u16>,
    a_log: Vec<u16>,
    dt_bias: Vec<u16>,
    norm: Vec<u16>,
    init_h: Vec<Vec<u16>>,
    init_conv: Vec<Vec<u16>>,
    commit_cases: Vec<CommitCase>,
    r1: usize,
    r2: usize,
    round1: Vec<Vec<u16>>,
    round2: Vec<Vec<u16>>,
    round1_out: Vec<Vec<u16>>,
    /// [j][seq] expected round-2 outputs after replaying j accepted rows.
    round2_out: Vec<Vec<Vec<u16>>>,
}

struct CommitCase {
    rows: Vec<usize>,
    proj: Vec<Vec<u16>>,
    out: Vec<Vec<u16>>,
    /// Per sequence (state, conv) after the launch, when recorded.
    state: Option<Vec<(Vec<u16>, Vec<u16>)>>,
}

fn load() -> Fixture {
    let bytes = fixture("gdn_ref.bin");
    let mut r = Reader(&bytes);
    assert_eq!(r.take(8), b"GDNREF01");
    let (n_seq, _r_max) = (r.u32() as usize, r.u32() as usize);
    let conv_w = r.u16s(QKV * 4);
    let a_log = r.u16s(NV);
    let dt_bias = r.u16s(NV);
    let norm = r.u16s(D);
    let (mut init_h, mut init_conv) = (vec![], vec![]);
    for _ in 0..n_seq {
        init_h.push(r.u16s(STATE));
        init_conv.push(r.u16s(3 * QKV));
    }
    let n_cases = r.u32() as usize;
    let mut commit_cases = vec![];
    for _ in 0..n_cases {
        let rows: Vec<usize> = (0..n_seq).map(|_| r.u32() as usize).collect();
        let proj = rows.iter().map(|&n| r.u16s(n * PROJ_W)).collect();
        let out = rows.iter().map(|&n| r.u16s(n * OUT_W)).collect();
        let state = (r.u32() != 0).then(|| (0..n_seq).map(|_| (r.u16s(STATE), r.u16s(3 * QKV))).collect());
        commit_cases.push(CommitCase { rows, proj, out, state });
    }
    let (r1, r2) = (r.u32() as usize, r.u32() as usize);
    let round1 = (0..n_seq).map(|_| r.u16s(r1 * PROJ_W)).collect();
    let round2 = (0..n_seq).map(|_| r.u16s(r2 * PROJ_W)).collect();
    let round1_out = (0..n_seq).map(|_| r.u16s(r1 * OUT_W)).collect();
    let round2_out = (0..=r1).map(|_| (0..n_seq).map(|_| r.u16s(r2 * OUT_W)).collect()).collect();
    assert!(r.done());
    Fixture {
        n_seq, conv_w, a_log, dt_bias, norm, init_h, init_conv, commit_cases, r1, r2, round1, round2, round1_out, round2_out,
    }
}

/// Device state for `n_seq` sequences in slots 1..=n_seq (slot 0 stays unused).
struct Gdn {
    ctx: Arc<Context>,
    f: Function,
    stream: Stream,
    conv_w: DeviceBuffer<u16>,
    a_log: DeviceBuffer<u16>,
    dt_bias: DeviceBuffer<u16>,
    norm: DeviceBuffer<u16>,
    state: DeviceBuffer<u16>,
    conv: DeviceBuffer<u16>,
    pend: DeviceBuffer<u16>,
}

impl Gdn {
    fn new(fx: &Fixture) -> Self {
        let (ctx, module) = setup();
        let f = module.function(names::GDN_STEP).unwrap();
        f.set_max_dynamic_shared_mem(dgx_kernels::GDN_STEP_SMEM).unwrap();
        let slots = fx.n_seq + 1;
        Self {
            stream: Stream::new(&ctx).unwrap(),
            conv_w: upload(&ctx, &fx.conv_w),
            a_log: upload(&ctx, &fx.a_log),
            dt_bias: upload(&ctx, &fx.dt_bias),
            norm: upload(&ctx, &fx.norm),
            state: zeros(&ctx, slots * STATE),
            conv: zeros(&ctx, slots * 3 * QKV),
            pend: zeros(&ctx, slots * PEND_ROWS * PEND_W),
            f,
            ctx,
        }
    }

    fn set_state(&mut self, h: &[Vec<u16>], conv: &[Vec<u16>]) {
        let mut hs = vec![0u16; STATE];
        let mut cs = vec![0u16; 3 * QKV];
        for (hh, cc) in h.iter().zip(conv) {
            hs.extend_from_slice(hh);
            cs.extend_from_slice(cc);
        }
        self.state.copy_from_host(&hs).unwrap();
        self.conv.copy_from_host(&cs).unwrap();
    }

    /// Per sequence (state, conv) of slots 1..=n.
    fn get_state(&self, n: usize) -> Vec<(Vec<u16>, Vec<u16>)> {
        let hs = self.state.to_vec().unwrap();
        let cs = self.conv.to_vec().unwrap();
        (1..=n)
            .map(|s| (hs[s * STATE..(s + 1) * STATE].to_vec(), cs[s * 3 * QKV..(s + 1) * 3 * QKV].to_vec()))
            .collect()
    }

    /// One launch. `rows[s]` are sequence s's new projection rows, `replay[s]` its accepted pending rows.
    fn step(&self, rows: &[&[u16]], replay: &[usize], commit: bool) -> Vec<Vec<u16>> {
        self.step_flags(rows, replay, commit as i32)
    }

    /// [`step`](Self::step) with the kernel's flags word (bit 0 commit, bit 1 round the state per row).
    fn step_flags(&self, rows: &[&[u16]], replay: &[usize], flags: i32) -> Vec<Vec<u16>> {
        let n_seq = rows.len();
        let counts: Vec<usize> = rows.iter().map(|r| r.len() / PROJ_W).collect();
        let total: usize = counts.iter().sum();
        let proj: Vec<u16> = rows.concat();
        let mut seqs = vec![];
        let mut start = 0;
        for s in 0..n_seq {
            seqs.extend_from_slice(&[start as i32, counts[s] as i32, (s + 1) as i32, replay[s] as i32]);
            start += counts[s];
        }
        let proj_d = upload(&self.ctx, &proj);
        let seqs_d = upload(&self.ctx, &seqs);
        let out = zeros::<u16>(&self.ctx, total * OUT_W);
        let cfg = LaunchConfig { grid: (NV as u32, n_seq as u32, 1), block: (256, 1, 1), shared_mem_bytes: dgx_kernels::GDN_STEP_SMEM, pdl: false };
        let (pp, sp, cm) = (proj_d.device_ptr(), seqs_d.device_ptr(), flags);
        let stride = PROJ_W as i32;
        let (st, cv, pe) = (self.state.device_ptr(), self.conv.device_ptr(), self.pend.device_ptr());
        let (cw, al, dt, nw, op) =
            (self.conv_w.device_ptr(), self.a_log.device_ptr(), self.dt_bias.device_ptr(), self.norm.device_ptr(), out.device_ptr());
        unsafe {
            self.stream.launch(&self.f, &cfg, &mut args![pp, stride, sp, cm, st, cv, pe, cw, al, dt, nw, op]).unwrap();
        }
        self.stream.synchronize().unwrap();
        let o = out.to_vec().unwrap();
        let mut res = vec![];
        let mut at = 0;
        for &c in &counts {
            res.push(o[at * OUT_W..(at + c) * OUT_W].to_vec());
            at += c;
        }
        res
    }
}

fn check_bf16(what: &str, got: &[u16], want: &[u16], rtol: f32, atol: f32) {
    let d = compare(&bf16s(got), &bf16s(want), rtol, atol);
    println!("{what}: {d:?}");
    assert_eq!(d.bad, 0, "{what}: {d:?}");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn gdn_step_commit_rows_1_to_9() {
    let fx = load();
    let mut g = Gdn::new(&fx);
    for case in &fx.commit_cases {
        g.set_state(&fx.init_h, &fx.init_conv);
        let rows: Vec<&[u16]> = case.proj.iter().map(|v| v.as_slice()).collect();
        let out = g.step(&rows, &vec![0; fx.n_seq], true);
        for s in 0..fx.n_seq {
            check_bf16(&format!("R={:?} seq {s} out", case.rows), &out[s], &case.out[s], 2.0 / 128.0, 1.0 / 64.0);
        }
        if let Some(st) = &case.state {
            let got = g.get_state(fx.n_seq);
            for s in 0..fx.n_seq {
                check_bf16(&format!("R={:?} seq {s} state", case.rows), &got[s].0, &st[s].0, 2.0 / 128.0, 1.0 / 256.0);
                assert_eq!(got[s].1, st[s].1, "conv state is a copy of raw inputs");
            }
        }
    }
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn gdn_step_deferred_commit_replay() {
    let fx = load();
    let mut g = Gdn::new(&fx);
    let n = fx.n_seq;
    let r1: Vec<&[u16]> = fx.round1.iter().map(|v| v.as_slice()).collect();
    let r2: Vec<&[u16]> = fx.round2.iter().map(|v| v.as_slice()).collect();

    // Round 1 uncommitted equals round 1 committed, bit for bit, and matches the reference.
    g.set_state(&fx.init_h, &fx.init_conv);
    let committed = g.step(&r1, &vec![0; n], true);
    g.set_state(&fx.init_h, &fx.init_conv);
    let deferred = g.step(&r1, &vec![0; n], false);
    assert_eq!(committed, deferred);
    assert_eq!(g.get_state(n).iter().map(|s| &s.0).collect::<Vec<_>>(), fx.init_h.iter().collect::<Vec<_>>());
    for s in 0..n {
        check_bf16(&format!("round 1 seq {s}"), &deferred[s], &fx.round1_out[s], 2.0 / 128.0, 1.0 / 64.0);
    }

    for j in 0..=fx.r1 {
        // Sequence 0 accepts j rows, sequence 1 accepts r1 - j: one launch mixes replay depths.
        let js = [j, fx.r1 - j];
        g.set_state(&fx.init_h, &fx.init_conv);
        g.step(&r1, &vec![0; n], false);
        let out = g.step(&r2, &js[..n], false);
        for s in 0..n {
            check_bf16(&format!("j={} seq {s}", js[s]), &out[s], &fx.round2_out[js[s]][s], 2.0 / 128.0, 1.0 / 64.0);
        }
        // Commit the round-2 rows: state = init + js rows + r2 rows.
        g.step(&vec![&[][..]; n], &vec![fx.r2; n], true);
        let replayed = g.get_state(n);

        // Sequential: one committed launch over the accepted rows then the new rows.
        g.set_state(&fx.init_h, &fx.init_conv);
        let seq_rows: Vec<Vec<u16>> = (0..n).map(|s| [&r1[s][..js[s] * PROJ_W], r2[s]].concat()).collect();
        let seq_refs: Vec<&[u16]> = seq_rows.iter().map(|v| v.as_slice()).collect();
        let seq_out = g.step(&seq_refs, &vec![0; n], true);
        for s in 0..n {
            // Same arithmetic in the same order: the new rows' outputs are identical.
            assert_eq!(&seq_out[s][js[s] * OUT_W..], &out[s][..], "j={} seq {s}: replay differs from sequential", js[s]);
        }
        let sequential = g.get_state(n);
        for s in 0..n {
            // The replay path rounds the state to BF16 once more, after the accepted rows.
            check_bf16(&format!("j={} seq {s} state", js[s]), &replayed[s].0, &sequential[s].0, 2.0 / 128.0, 0.25);
            assert_eq!(replayed[s].1, sequential[s].1);
        }
    }
}

/// Synthetic projection rows (more rows than the fixture has): x, z in
/// [-1, 1), a in [-2, 2), b in [-2, 2), from a fixed LCG.
fn synthetic_rows(n: usize, seed: u64) -> Vec<u16> {
    let mut x = seed;
    let mut next = move || {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (x >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    };
    let bf = |f: f32| (f.to_bits() >> 16) as u16;
    (0..n * PROJ_W).map(|i| if i % PROJ_W >= QKV + NV * D { bf(2.0 * next()) } else { bf(next()) }).collect()
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn gdn_step_passes_match_launch_chain() {
    // A launch of more than 32 rows (replay + new) runs in passes of 32.
    // With the state rounded to BF16 after every row (flags bit 1), one launch, a
    // chain of short committed launches and the deferred replay path must agree
    // bit for bit: outputs, state and conv state.
    let fx = load();
    let mut g = Gdn::new(&fx);
    let (h0, c0) = (&fx.init_h[..1], &fx.init_conv[..1]);
    for (r, n) in [(0, 17), (0, 32), (16, 16), (17, 15), (20, 32), (31, 2), (32, 1), (32, 32)] {
        let rows = synthetic_rows(r + n, 0x5eed + (r * 64 + n) as u64);
        let all = &rows[..];
        // One committed launch over all r + n rows.
        g.set_state(h0, c0);
        let one = g.step_flags(&[all], &[0], 3);
        let one_state = g.get_state(1);
        // A chain of committed launches of at most 16 rows.
        g.set_state(h0, c0);
        let mut chain = vec![];
        for c in (0..r + n).step_by(16) {
            let e = (c + 16).min(r + n);
            chain.extend(g.step_flags(&[&all[c * PROJ_W..e * PROJ_W]], &[0], 3).remove(0));
        }
        assert_eq!(one[0], chain, "r={r} n={n}: one launch vs chain outputs");
        assert_eq!(one_state, g.get_state(1), "r={r} n={n}: one launch vs chain state");
        // Deferred: r rows uncommitted, then r replayed + n new, then commit the n.
        g.set_state(h0, c0);
        if r > 0 {
            g.step_flags(&[&all[..r * PROJ_W]], &[0], 2);
        }
        let out = g.step_flags(&[&all[r * PROJ_W..]], &[r], 2);
        assert_eq!(&one[0][r * OUT_W..], &out[0][..], "r={r} n={n}: replay path outputs");
        g.step_flags(&[&[][..]], &[n], 3);
        assert_eq!(one_state, g.get_state(1), "r={r} n={n}: replay path state");
        println!("r={r} n={n}: identical");
    }
}
