//! `muse_gemv` with the widest matrix of Muse Glimmer's drafter: the projection of the big model's five states, 33,280 inputs to 6,656 outputs. Rules 1
//! and 2 and the limit L are those of the test of `muse_gemv` (muse_gemv.rs).
//!
//! MUSE_DRAFT_PACK: the drafter's packed file. MUSE_DRAFT_KEYS: the folder of recorded inputs, whose fc.x holds 64 real rows.
#![cfg(dgx_muse)]

mod common;
#[path = "common/muse_matrix.rs"]
mod muse_matrix;
#[path = "common/muse_pack.rs"]
mod muse_pack;
#[path = "common/muse_run.rs"]
mod muse_run;

use common::*;
use dgx_gpu::{DeviceBuffer, args};
use dgx_kernels::muse::*;
use muse_matrix::*;
use muse_pack::Pack;
use muse_run::*;

const INPUTS: usize = 5 * dgx_shapes::HIDDEN;
const OUTPUTS: usize = dgx_shapes::HIDDEN;
const M: usize = GEMV_ROWS;
const SEED: u64 = 0x6d75_7365_3130_0201;
/// A largest error above this share of L means: stop and ask. As in take 5a.
const ASK: f64 = 0.1;

fn product(g: &Gpu, w: &DeviceBuffer<u32>, scale2: f32, x: &[u16], rows: usize, late: bool) -> Vec<f32> {
    let (right, y) = (upload(&g.ctx, &words16(&x[..rows * INPUTS])), Out::new(g, rows * OUTPUTS, f32::from_bits(0x7fc1_2345)));
    let from = if late { upload(&g.ctx, &vec![0x3f00_3f00u32; right.len()]) } else { upload(&g.ctx, &words16(&x[..rows * INPUTS])) };
    check_gemv(GEMV, from.device_ptr(), INPUTS, rows, OUTPUTS, INPUTS, OUTPUTS);
    if late {
        g.arrives_late(&from, &right);
    }
    let (wp, tile_rows, tiles, xp, ldx, n, yp, ldy) = (w.device_ptr(), (OUTPUTS / 32) as i32, (INPUTS / 128) as i32, from.device_ptr(), INPUTS as i32, rows as i32, y.ptr(), OUTPUTS as i32);
    g.launch(GEMV, (GEMV_GRID, 1), GEMV_THREADS, GEMV_SMEM_BYTES, late, &mut args![wp, tile_rows, tiles, scale2, xp, ldx, n, yp, ldy]);
    g.done();
    y.buf.to_vec().unwrap()[..rows * OUTPUTS].to_vec()
}

/// The exact sums of `rows` rows and their limits, over eight threads.
fn exact(w: &Matrix, x: &[u16], rows: usize) -> Right {
    let x = bf16s(x);
    let all = spread(w.outputs, |r| {
        let v: Vec<f32> = (0..w.inputs).map(|c| w.value(r, c)).collect();
        (0..rows).map(|m| chain(&x[m * w.inputs..][..w.inputs], &v, w.scale2)).collect::<Vec<_>>()
    });
    let mut out = Right { y: Vec::new(), limit: Vec::new() };
    for m in 0..rows {
        for r in &all {
            out.y.push(r[m].0);
            out.limit.push(r[m].1 as f32);
        }
    }
    out
}

/// A chain that cuts off every sum, as a chip within the limit might.
fn cutting(w: &Matrix, x: &[u16], rows: usize, wrong: impl Fn(usize) -> usize + Sync) -> Vec<f32> {
    let x = bf16s(x);
    let cut = |v: f64| { let f = v as f32; if (f as f64).abs() > v.abs() { f32::from_bits(f.to_bits() - 1) } else { f } };
    let all = spread(w.outputs, |r| {
        let v: Vec<f32> = (0..w.inputs).map(|c| w.value(wrong(r), c)).collect();
        (0..rows).map(|m| {
            let x = &x[m * w.inputs..][..w.inputs];
            (0..w.inputs / 16).fold(0f32, |c, s| cut(c as f64 + (0..16).map(|i| x[input_of(s, i)] as f64 * v[input_of(s, i)] as f64).sum::<f64>())) * w.scale2
        }).collect::<Vec<_>>()
    });
    (0..rows).flat_map(|m| all.iter().map(move |r| r[m])).collect()
}

fn real() -> (Matrix, Vec<u16>) {
    let pack = Pack::open(&var("MUSE_DRAFT_PACK"));
    let words: Vec<u32> = pack.bytes("D.fc").chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(words.len(), OUTPUTS / 32 * (INPUTS / 128) * TILE_WORDS);
    let path = format!("{}/fc.x", var("MUSE_DRAFT_KEYS"));
    let x: Vec<u16> = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}")).chunks_exact(2).map(|b| u16::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(x.len(), M * INPUTS, "{path}");
    (Matrix { outputs: OUTPUTS, inputs: INPUTS, words, scale2: f32::from_le_bytes(pack.bytes("D.fc.scale2")[..4].try_into().unwrap()) }, x)
}

/// On the real numbers: a cutting chain passes rule 1, the next output's weights do not.
#[test]
#[ignore = "needs MUSE_DRAFT_PACK and MUSE_DRAFT_KEYS; no GPU"]
fn rule_1_on_the_real_numbers() {
    let (w, x) = real();
    let want = exact(&w, &x, 4);
    let good = rule1(&cutting(&w, &x, 4, |r| r), &want.y, &want.limit);
    let next = rule1(&cutting(&w, &x, 4, |r| (r + 1) % OUTPUTS), &want.y, &want.limit);
    println!("G10a C1 on the processor: a cutting chain {} outside, largest {:.3} of the limit; the next output's weights {} of {} outside", good.outside, good.largest, next.outside, want.y.len());
    assert!(good.outside == 0 && next.outside > want.y.len() * 9 / 10);
    println!("G10a C1 REAL NUMBERS RESULT: OK");
}

#[test]
#[ignore = "launches kernels: only inside a take. Needs MUSE_DRAFT_PACK and MUSE_DRAFT_KEYS"]
fn the_projection() {
    let g = Gpu::new();
    println!();
    g.late_control();
    // Rule 2: whole numbers, and one input lost in the last tile of a row of tiles.
    let mut rng = Rng(SEED);
    let (mut w, base) = whole_matrix(&mut rng, OUTPUTS, INPUTS);
    let x = whole_rows(&mut rng, M, INPUTS);
    let (y, bits) = (whole_right(&x, &base, OUTPUTS, INPUTS), as_bf16(&x));
    let wrong = rule2(&product(&g, &upload(&g.ctx, &w.words), 1.0, &bits, M, false), &y);
    println!("G10a C1 whole numbers: {wrong} of {} wrong", y.len());
    assert_eq!(wrong, 0);
    w.lose_input(OUTPUTS / 64 * 32, INPUTS - 1);
    let lost = rule2(&product(&g, &upload(&g.ctx, &w.words), 1.0, &bits, M, false), &y);
    println!("G10a C1 with one input lost for one tile: {lost} wrong of {}", 32 * M);
    assert_eq!(lost, 32 * M);

    // Rule 1: the drafter's own weights, and 64 real rows of the five states.
    let (w, x) = real();
    let (dw, want) = (upload(&g.ctx, &w.words), exact(&w, &x, M));
    let got = product(&g, &dw, w.scale2, &x, M, false);
    let j = rule1(&got, &want.y, &want.limit);
    println!("G10a C1 real numbers: {} of {} outside, largest {:.3}, mean {:.4} of the limit", j.outside, got.len(), j.largest, j.mean);
    assert_eq!(j.outside, 0);
    let mut next = x[INPUTS..].to_vec();
    next.extend(&x[..INPUTS]);
    let shown = rule1(&product(&g, &dw, w.scale2, &next, M, false), &want.y, &want.limit).outside;
    println!("G10a C1 the next token's states: {shown} of {} outside", got.len());
    assert!(shown > got.len() / 2);
    // The bits of a row do not depend on their number, nor on when the input arrives.
    for rows in [1, 15, 16, 63, 64] {
        assert!(same_bits(&product(&g, &dw, w.scale2, &x, rows, false), &got[..rows * OUTPUTS]), "{rows} rows");
    }
    for _ in 0..8 {
        assert!(same_bits(&product(&g, &dw, w.scale2, &x, 8, true), &got[..8 * OUTPUTS]), "late input");
    }
    g.late_report();
    println!("G10a C1 equal bits at 5 counts of rows and in 8 runs with a late input");
    println!("G10a C1 RESULT: {}", if j.largest > ASK { "ASK" } else { "PASS" });
}
