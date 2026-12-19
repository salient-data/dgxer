//! The QSA prefill kernels (`qsa_pf_score_ix*`, `qsa_pf_topk`, `qsa_pf_attend_kv*`)
//! against `tests/data/qsa_prefill_ref.bin`, a NumPy reference (see crates/TEST-FIXTURES.md):
//! one sequence of 2,600 rows at positions 120.., with synthetic q, gate,
//! indexer queries, compressed keys and K/V (the reference's counter hashes,
//! reproduced here). Sampled rows cover the dense rows, the switch to
//! top-512 selection at 513 visible blocks, and group ends.

mod common;

use std::sync::Arc;

use common::*;
use dgx_gpu::{Context, LaunchConfig, Module, Stream, args};
use dgx_kernels::names;

const NQ: usize = 24;
const NKV: usize = 2;
const HD: usize = 256;
const IH: usize = 4;
const ID: usize = 128;
const PAGE: usize = 64;
const CK_PER_PAGE: usize = 16;
const TOPK: usize = 512;
const PROJ_W: usize = 13952;
const S_KV: u32 = 1;
const S_CK: u32 = 2;
const S_IQ: u32 = 3;
const S_Q: u32 = 4;
const S_GATE: u32 = 5;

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

struct Fixture {
    t: usize,
    pos0: usize,
    sid: u32,
    rows: Vec<usize>,
    k_scale: f32,
    v_scale: f32,
    out_kv16: Vec<Vec<u16>>,
    sel: Vec<Vec<i32>>,
    out_kv8: Vec<Vec<u16>>,
}

fn load() -> Fixture {
    let bytes = fixture("qsa_prefill_ref.bin");
    let mut r = Reader(&bytes);
    assert_eq!(r.take(8), b"QSAPF001");
    let (t, pos0, sid, n) = (r.u32() as usize, r.u32() as usize, r.u32(), r.u32() as usize);
    let k_scale = f32::from_bits(r.u32());
    let v_scale = f32::from_bits(r.u32());
    let rows: Vec<usize> = (0..n).map(|_| r.u32() as usize).collect();
    let out_kv16 = (0..n).map(|_| r.u16s(NQ * HD)).collect();
    let (mut sel, mut out_kv8) = (vec![], vec![]);
    for _ in 0..n {
        let k = r.u32() as usize;
        sel.push(r.i32s(k));
        out_kv8.push(r.u16s(NQ * HD));
    }
    assert!(r.done());
    Fixture { t, pos0, sid, rows, k_scale, v_scale, out_kv16, sel, out_kv8 }
}

fn launch(stream: &Stream, m: &Arc<Module>, name: &std::ffi::CStr, grid: (u32, u32, u32), smem: u32, params: &mut [*mut std::ffi::c_void]) {
    let f = m.function(name).unwrap();
    if smem > 48 * 1024 {
        f.set_max_dynamic_shared_mem(smem).unwrap();
    }
    let cfg = LaunchConfig { grid, block: (256, 1, 1), shared_mem_bytes: smem, pdl: true };
    unsafe { stream.launch(&f, &cfg, params).unwrap() };
}

struct Run {
    ctx: Arc<Context>,
    module: Arc<Module>,
    stream: Stream,
}

/// Runs score, top-k and attention over the fixture's prompt; returns per-row
/// masks [T][mask_words] and outputs [T][24 * 256], plus milliseconds.
fn run(env: &Run, fx: &Fixture, ix16: bool, kv16: bool) -> (Vec<u32>, usize, Vec<u16>, f64) {
    let (m, w, o, ms) = run_at(env, fx.t, fx.pos0, fx.sid, fx.k_scale, fx.v_scale, ix16, kv16);
    (m, w, o, ms[3])
}

/// As `run`, for any prompt; times are [score, top-k, attention, all] in ms.
#[allow(clippy::too_many_arguments)]
fn run_at(env: &Run, t: usize, pos0: usize, sid: u32, k_scale: f32, v_scale: f32, ix16: bool, kv16: bool) -> (Vec<u32>, usize, Vec<u16>, [f64; 4]) {
    run_at_shared(env, t, pos0, sid, k_scale, v_scale, ix16, kv16, 1)
}

/// As `run_at`; groups of `share` consecutive rows use one indexer query (identical selections).
#[allow(clippy::too_many_arguments)]
fn run_at_shared(env: &Run, t: usize, pos0: usize, sid: u32, k_scale: f32, v_scale: f32, ix16: bool, kv16: bool, share: usize) -> (Vec<u32>, usize, Vec<u16>, [f64; 4]) {
    run_at_poisoned(env, t, pos0, sid, k_scale, v_scale, ix16, kv16, share, false, false)
}

/// As `run_at_shared`; with `poison`, every KV slot past the last row (the unwritten tail of the last page, as a
/// reused page holds stale values) is NaN, alternating with Inf in BF16 KV (FP8 E4M3 has no Inf). With `cow` too,
/// the last page reaches the cache as a completion-hit follow-up's does ([`cow_page`]): a whole-page copy of the
/// cached completion (stale past max(pos0, page start)), then this prompt's rows written into the copy.
#[allow(clippy::too_many_arguments)]
fn run_at_poisoned(env: &Run, t: usize, pos0: usize, sid: u32, k_scale: f32, v_scale: f32, ix16: bool, kv16: bool, share: usize, poison: bool, cow: bool) -> (Vec<u32>, usize, Vec<u16>, [f64; 4]) {
    assert!(poison || !cow);
    let ctx = &env.ctx;
    let end = pos0 + t;
    let pages = end.div_ceil(PAGE);
    // The COW source is one more physical page, past the table's.
    let alloc_pages = pages + cow as usize;
    // Logical page lp lives in physical page pages - 1 - lp.
    let table: Vec<i32> = (0..pages).map(|lp| (pages - 1 - lp) as i32).collect();
    let kvb = if kv16 { 2 } else { 1 };
    let ixb = if ix16 { 2 } else { 1 };
    let mut kv = vec![0u8; alloc_pages * NKV * PAGE * 2 * HD * kvb];
    for p in 0..end {
        let page = pages - 1 - p / PAGE;
        for h in 0..NKV {
            let base = ((page * NKV + h) * PAGE + p % PAGE) * 2 * HD;
            for j in 0..2 * HD {
                let idx = ((p * NKV + h) * 2 * HD + j) as u32;
                if kv16 {
                    kv[2 * (base + j)..2 * (base + j) + 2].copy_from_slice(&synth_bf16(S_KV, sid, idx).to_le_bytes());
                } else {
                    kv[base + j] = synth_fp8(S_KV, sid, idx);
                }
            }
        }
    }
    for p in end..if poison { pages * PAGE } else { end } {
        let page = pages - 1 - p / PAGE;
        for h in 0..NKV {
            let base = ((page * NKV + h) * PAGE + p % PAGE) * 2 * HD;
            for j in 0..2 * HD {
                if kv16 {
                    let code: u16 = if j % 2 == 0 { 0x7fc0 } else { 0x7f80 };
                    kv[2 * (base + j)..2 * (base + j) + 2].copy_from_slice(&code.to_le_bytes());
                } else {
                    kv[base + j] = 0x7f;
                }
            }
        }
    }
    let coarse = |buf: &mut [u8], i: usize, stream: u32, idx: u32| {
        let c = synth_coarse(stream, sid, idx);
        if ix16 {
            buf[2 * i..2 * i + 2].copy_from_slice(&f32_to_bf16(fp8_to_f32(c)).to_le_bytes());
        } else {
            buf[i] = c;
        }
    };
    let mut ck = vec![0u8; pages * CK_PER_PAGE * ID * ixb];
    for b in 0..end / 4 {
        let page = pages - 1 - b / CK_PER_PAGE;
        let base = (page * CK_PER_PAGE + b % CK_PER_PAGE) * ID;
        for d in 0..ID {
            coarse(&mut ck, base + d, S_CK, (b * ID + d) as u32);
        }
    }
    let mut iq = vec![0u8; t * IH * ID * ixb];
    let mut q = vec![0u16; t * NQ * HD];
    let mut proj = vec![0u16; t * PROJ_W];
    for row in 0..t {
        for i in 0..IH * ID {
            coarse(&mut iq, row * IH * ID + i, S_IQ, (row / share * share * IH * ID + i) as u32);
        }
        for i in 0..NQ * HD {
            let idx = (row * NQ * HD + i) as u32;
            q[row * NQ * HD + i] = synth_bf16(S_Q, sid, idx);
            let (h, d) = (i / HD, i % HD);
            proj[row * PROJ_W + 2 * h * HD + HD + d] = synth_bf16(S_GATE, sid, idx);
        }
    }
    let vis_max = end / 4;
    let score_stride = vis_max.div_ceil(64) * 64;
    let mask_words = vis_max.div_ceil(32);
    let (table_d, kv_d, ck_d, iq_d, q_d, proj_d) = (upload(ctx, &table), upload(ctx, &kv), upload(ctx, &ck), upload(ctx, &iq), upload(ctx, &q), upload(ctx, &proj));
    if cow {
        // The last logical page lives in physical page 0; the cached completion's copy source is page `pages`.
        let (first, page_bytes) = ((end - 1) / PAGE * PAGE, NKV * PAGE * 2 * HD * kvb);
        let split = pos0.max(first) - first;
        cow_page(&kv_d, &kv[..page_bytes], &stale_row(2 * HD, kv16), pages, 0, NKV, PAGE, split, end - first);
    }
    let scores = zeros::<f32>(ctx, t * score_stride);
    let mask = zeros::<u32>(ctx, t * mask_words);
    let out = zeros::<u16>(ctx, t * NQ * HD);
    let (iqp, tt, p0, tp, ckp, scp, sst) = (iq_d.device_ptr(), t as i32, pos0 as i32, table_d.device_ptr(), ck_d.device_ptr(), scores.device_ptr(), score_stride as i32);
    let (mp, mw) = (mask.device_ptr(), mask_words as i32);
    let (qp, pp, stride, kvp, ks, vs, op) = (q_d.device_ptr(), proj_d.device_ptr(), PROJ_W as i32, kv_d.device_ptr(), k_scale, v_scale, out.device_ptr());
    let score = if ix16 { names::QSA_PF_SCORE_IX16 } else { names::QSA_PF_SCORE_IX8 };
    let (attend, att_rows, att_smem) = if kv16 {
        (names::QSA_PF_ATTEND_KV16, 4, dgx_kernels::QSA_PF_ATTEND_KV16_SMEM)
    } else {
        (names::QSA_PF_ATTEND_KV8, 8, dgx_kernels::QSA_PF_ATTEND_KV8_SMEM)
    };
    let launch_k = |k: u8| {
        if k & 1 != 0 {
            launch(&env.stream, &env.module, score, (t.div_ceil(16) as u32, vis_max.div_ceil(128) as u32, 1), dgx_kernels::QSA_PF_SCORE_SMEM, &mut args![iqp, tt, p0, tp, ckp, scp, sst]);
        }
        if k & 2 != 0 {
            launch(&env.stream, &env.module, names::QSA_PF_TOPK, (t as u32, 1, 1), 0, &mut args![scp, sst, tt, p0, mp, mw]);
        }
        if k & 4 != 0 {
            launch(&env.stream, &env.module, attend, (t.div_ceil(att_rows) as u32, NKV as u32, 1), att_smem, &mut args![qp, pp, stride, tt, p0, tp, kvp, mp, mw, ks, vs, op]);
        }
    };
    launch_k(7);
    env.stream.synchronize().unwrap();
    let mut ms = [0f64; 4];
    for (i, k) in [1u8, 2, 4, 7].into_iter().enumerate() {
        let t1 = std::time::Instant::now();
        launch_k(k);
        env.stream.synchronize().unwrap();
        ms[i] = t1.elapsed().as_secs_f64() * 1e3;
    }
    (mask.to_vec().unwrap(), mask_words, out.to_vec().unwrap(), ms)
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn qsa_prefill_matches_reference() {
    let fx = load();
    let (ctx, module) = setup();
    let env = Run { stream: Stream::new(&ctx).unwrap(), ctx, module };
    for (ix16, kv16) in [(true, false), (false, false), (true, true)] {
        let what = format!("ix{} kv{}", if ix16 { 16 } else { 8 }, if kv16 { 16 } else { 8 });
        let (mask, mw, out, ms) = run(&env, &fx, ix16, kv16);
        let mut sparse = 0;
        for (k, &r) in fx.rows.iter().enumerate() {
            let vis = (fx.pos0 + r + 1) / 4;
            let sel: Vec<i32> = if vis <= TOPK {
                (0..vis as i32).collect()
            } else {
                sparse += 1;
                (0..vis).filter(|&b| mask[r * mw + b / 32] >> (b % 32) & 1 == 1).map(|b| b as i32).collect()
            };
            assert_eq!(sel, fx.sel[k], "{what}: row {r} (vis {vis}) block selection");
        }
        let want = if kv16 { &fx.out_kv16 } else { &fx.out_kv8 };
        let got: Vec<f32> = fx.rows.iter().flat_map(|&r| bf16s(&out[r * NQ * HD..(r + 1) * NQ * HD])).collect();
        let want: Vec<f32> = want.iter().flat_map(|o| bf16s(o)).collect();
        let d = compare(&got, &want, 2.0 / 128.0, 1.0 / 256.0);
        println!("{what}: selection exact for {} sampled rows ({sparse} sparse); attention {d:?}; {ms:.2} ms for {} rows (unlocked)", fx.rows.len(), fx.t);
        assert_eq!(d.bad, 0, "{what}: attention output {d:?}");
    }
}

/// Regression test: the unwritten tail of a reused KV page holds stale values. Prefill attention must not
/// read them: with every slot past the last row set to NaN or Inf, the outputs must equal the clean run's bit for
/// bit. The prompts end inside a block (end % 4 != 0) and inside a page, dense (vis <= TOPK) and sparse. The last
/// three start inside their last page and also run with that page built by a completion-hit COW ([`cow_page`]).
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn qsa_prefill_ignores_stale_page_tails() {
    let (ctx, module) = setup();
    let env = Run { stream: Stream::new(&ctx).unwrap(), ctx, module };
    for (t, pos0) in [(203usize, 1000usize), (61, 5000), (130, 9000), (20, 1290), (40, 5130), (9, 9001)] {
        let end = pos0 + t;
        assert!(end % 4 != 0 && end % PAGE != 0);
        let cows: &[bool] = if pos0 / PAGE == (end - 1) / PAGE { &[false, true] } else { &[false] };
        for (ix16, kv16) in [(true, false), (true, true)] {
            let (m, _, clean, _) = run_at_poisoned(&env, t, pos0, 11, 1.0, 1.0, ix16, kv16, 1, false, false);
            for &cow in cows {
                let (m_p, _, dirty, _) = run_at_poisoned(&env, t, pos0, 11, 1.0, 1.0, ix16, kv16, 1, true, cow);
                assert_eq!(m, m_p, "the selection reads no KV");
                let bad = clean.iter().zip(&dirty).filter(|(a, b)| a != b).count();
                println!("t {t} pos0 {pos0} kv{} cow {cow}: poisoned page tail changes {bad} outputs", if kv16 { 16 } else { 8 });
                assert_eq!(bad, 0, "t {t} pos0 {pos0} kv16 {kv16} cow {cow}: a stale KV slot reached the attention output");
            }
        }
    }
}

/// One 8,192-token prompt from position 0, FP8 KV, BF16 indexer. Run under the
/// GPU lock: `cargo test --release -p dgx-kernels --test qsa_prefill -- --ignored --nocapture`.
#[test]
#[ignore]
fn qsa_prefill_bench_8k() {
    let (ctx, module) = setup();
    let env = Run { stream: Stream::new(&ctx).unwrap(), ctx, module };
    for (share, what) in [(1, "independent selections (worst case: 8-row union ~0.9 of visible blocks)"), (8, "8 rows share one selection (best case)")] {
        let (_, _, _, ms) = run_at_shared(&env, 8192, 0, 7, 1.0, 1.0, true, false, share);
        println!("T=8192 pos0=0, {what}: score {:.2} ms, top-k {:.2} ms, attention {:.2} ms, all {:.2} ms per layer; x12 layers = {:.0} ms", ms[0], ms[1], ms[2], ms[3], ms[3] * 12.0);
    }
}
