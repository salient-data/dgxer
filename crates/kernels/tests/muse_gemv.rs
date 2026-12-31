//! Gate G5 for `muse_gemv`, the matrix product of decode (kernels/muse/gemv.cu). The rules, the limit L and the parts of the judged run
//! stand in this file.
//!
//! `the_kernel` judges the GPU. The other tests put an emulated kernel through the same judgement: a chain that cuts off every sum must pass, and
//! each named fault must fail.
#![cfg(dgx_muse)]

mod common;
#[path = "common/muse_matrix.rs"]
mod muse_matrix;
#[path = "common/muse_pack.rs"]
mod muse_pack;
#[path = "common/muse_run.rs"]
mod muse_run;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::*;
use dgx_gpu::{Context, DeviceBuffer, Event, Function, LaunchConfig, Stream, args};
use dgx_kernels::muse::*;
use muse_matrix::*;
use muse_pack::Pack;
use muse_run::Rng;

const M: usize = GEMV_ROWS;
const SEED: u64 = 0x6d75_7365_3561_0010;
/// A largest error above this share of L means: stop and ask.
const ASK: f64 = 0.1;

// ---------------------------------------------------------------------------------------------------------------- the GPU

struct Gpu {
    ctx: Arc<Context>,
    stream: Arc<Stream>,
    /// Late inputs and their control, on the same stream.
    run: muse_run::Gpu,
    plain: Function,
    swiglu: Function,
    exit: Function,
}

/// Which kernel runs: the plain product (FP32 out), or the test exit of the SwiGLU form (gate sums, up sums, product).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Out {
    Plain,
    SwigluExit,
}

const UNTOUCHED: u32 = 0x7fc1_2345;

impl Gpu {
    fn new() -> Self {
        let (ctx, module) = setup();
        let run = muse_run::Gpu::on(ctx.clone(), module.clone());
        let f = |n| {
            let f = module.function(n).unwrap();
            f.set_max_dynamic_shared_mem(GEMV_SMEM_BYTES).unwrap();
            f
        };
        Gpu { stream: run.stream.clone(), plain: f(GEMV), swiglu: f(GEMV_SWIGLU), exit: f(GEMV_SWIGLU_EXIT), run, ctx }
    }

    fn launch(&self, f: &Function, w: u64, (outputs, inputs, scale2): (usize, usize, f32), x: u64, rows: usize, y: u64, ldy: usize, pdl: bool) {
        let name = if std::ptr::eq(f, &self.plain) { GEMV } else if std::ptr::eq(f, &self.swiglu) { GEMV_SWIGLU } else { GEMV_SWIGLU_EXIT };
        check_gemv(name, x, inputs, rows, outputs, inputs, ldy);
        let cfg = LaunchConfig { grid: (GEMV_GRID, 1, 1), block: (GEMV_THREADS, 1, 1), shared_mem_bytes: GEMV_SMEM_BYTES, pdl };
        let (tile_rows, tiles, ldx, rows, ldy) = ((outputs / 32) as i32, (inputs / 128) as i32, inputs as i32, rows as i32, ldy as i32);
        unsafe { self.stream.launch(f, &cfg, &mut args![w, tile_rows, tiles, scale2, x, ldx, rows, y, ldy]).unwrap() };
        self.run.queued(name);
    }

    /// All outputs as FP32: [rows][outputs] for `Plain`, [3][rows][outputs / 2] for `SwigluExit`. The output buffer has a guard behind it.
    fn run(&self, out: Out, w: &DeviceBuffer<u32>, shape: (usize, usize, f32), x: &[u16], rows: usize) -> Vec<f32> {
        let (f, ldy, n) = match out {
            Out::Plain => (&self.plain, shape.0, rows * shape.0),
            Out::SwigluExit => (&self.exit, shape.0 / 2, 3 * rows * shape.0 / 2),
        };
        let (x, y) = (upload(&self.ctx, x), upload(&self.ctx, &vec![f32::from_bits(UNTOUCHED); n + 64]));
        self.launch(f, w.device_ptr(), shape, x.device_ptr(), rows, y.device_ptr(), ldy, false);
        self.stream.synchronize().unwrap();
        let mut got = y.to_vec().unwrap();
        assert!(got[n..].iter().all(|v| v.to_bits() == UNTOUCHED), "wrote past the output");
        got.truncate(n);
        assert!(got.iter().all(|v| v.to_bits() != UNTOUCHED), "an output was not written");
        got
    }

    /// The engine's form with its early start, as the bits of its outputs. `late`: x arrives while the kernel already waits; until then its place
    /// holds 0.5. Three launches one behind the other, each with its own output: a kernel's end must not disturb the next one.
    fn run_early(&self, name: &str, w: &DeviceBuffer<u32>, shape: (usize, usize, f32), x: &[u16], late: bool) -> Vec<u32> {
        let swiglu = name == "mlp.in";
        // Words of an output: two BF16 values, or one FP32 value.
        let (f, ldy, n) = if swiglu { (&self.swiglu, shape.0 / 2, M * shape.0 / 4) } else { (&self.plain, shape.0, M * shape.0) };
        let words: Vec<u32> = x.chunks_exact(2).map(|p| p[0] as u32 | (p[1] as u32) << 16).collect();
        let right = upload(&self.ctx, &words);
        let from = if late { upload(&self.ctx, &vec![0x3f00_3f00u32; words.len()]) } else { upload(&self.ctx, &words) };
        let y = [(); 3].map(|_| upload(&self.ctx, &vec![UNTOUCHED; n + 64]));
        if late {
            self.run.arrives_late(&from, &right);
        }
        for y in &y {
            self.launch(f, w.device_ptr(), shape, from.device_ptr(), M, y.device_ptr(), ldy, true);
        }
        self.stream.synchronize().unwrap();
        let mut got = y.map(|y| y.to_vec().unwrap());
        for g in &mut got {
            assert!(g[n..].iter().all(|v| *v == UNTOUCHED), "wrote past the output");
            g.truncate(n);
        }
        assert!(got[0] == got[1] && got[0] == got[2], "{name}: three launches in a row differ");
        got.into_iter().next().unwrap()
    }

    /// The SwiGLU form that the engine runs: BF16.
    fn run_swiglu(&self, w: &DeviceBuffer<u32>, shape: (usize, usize, f32), x: &[u16], rows: usize) -> Vec<u16> {
        let n = rows * shape.0 / 2;
        let (x, y) = (upload(&self.ctx, x), upload(&self.ctx, &vec![0x7fc1u16; n + 64]));
        self.launch(&self.swiglu, w.device_ptr(), shape, x.device_ptr(), rows, y.device_ptr(), shape.0 / 2, false);
        self.stream.synchronize().unwrap();
        let mut got = y.to_vec().unwrap();
        assert!(got[n..].iter().all(|v| *v == 0x7fc1), "wrote past the output");
        got.truncate(n);
        assert!(got.iter().all(|v| *v != 0x7fc1), "an output was not written");
        got
    }
}

/// The exit's gate and up sums in the matrix's own order, [rows][outputs], and the product behind them, [rows][outputs / 2].
fn sums_of_exit(got: &[f32], rows: usize, inner: usize) -> (Vec<f32>, &[f32]) {
    let (sums, product) = got.split_at(2 * rows * inner);
    let (gate, up) = sums.split_at(rows * inner);
    (gate.chunks_exact(inner).zip(up.chunks_exact(inner)).flat_map(|(g, u)| g.iter().chain(u).copied()).collect(), product)
}

// ------------------------------------------------------------------------------------------------- the packed file on disk

/// The five uses: entry's last part, outputs, inputs.
const USES: [(&str, usize, usize); 5] = {
    use dgx_shapes::*;
    [
        ("attn.in", 2 * (NQ + NKV) * HEAD_DIM, HIDDEN),
        ("attn.out", HIDDEN, NQ * HEAD_DIM),
        ("mlp.in", 2 * MLP, HIDDEN),
        ("mlp.out", HIDDEN, MLP),
        ("head", 202_048, HIDDEN),
    ]
};

fn form(name: &str) -> Out {
    if name == "mlp.in" { Out::SwigluExit } else { Out::Plain }
}

/// One case of part C: files CASE.USE.x, .y and .l of the folder MUSE_EXACT.
struct Case {
    layer: usize,
    x: Vec<u16>,
    right: Right,
}

impl Case {
    fn read(dir: &str, case: &str, name: &str) -> Self {
        let (_, outputs, inputs) = *USES.iter().find(|u| u.0 == name).unwrap();
        let read = |end: &str, size: usize| {
            let path = format!("{dir}/{case}.{name}.{end}");
            let v = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
            assert_eq!(v.len(), size, "{path}: the wrong size");
            v
        };
        let x = read("x", M * inputs * 2).chunks_exact(2).map(|b| u16::from_le_bytes(b.try_into().unwrap())).collect();
        let y = read("y", M * outputs * 8).chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
        let limit = read("l", M * outputs * 4).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        // s1 to s3 are layer 31's numbers in another order.
        let layer = case.strip_prefix('L').map_or(31, |l| l.parse().unwrap());
        Case { layer, x, right: Right { y, limit } }
    }
    fn entry(&self, name: &str) -> String {
        if name == "head" { "lm_head".into() } else { format!("L{}.{name}", self.layer) }
    }
}

fn cases(exact: &str) -> Vec<(String, String)> {
    let text = std::fs::read_to_string(format!("{exact}/cases.txt")).unwrap();
    let cases: Vec<_> = text.lines().map(|l| { let mut p = l.split(' ').map(String::from); (p.next().unwrap(), p.next().unwrap()) }).collect();
    assert_eq!(cases.len(), 32, "seven cases of four uses, and four of the head");
    cases
}

/// Rows of `x` in the first `rows` places, row `from[i]` at place i; None: a row full of NaN.
fn places(x: &[u16], inputs: usize, from: &[Option<usize>]) -> Vec<u16> {
    from.iter().flat_map(|r| match r {
        Some(r) => x[r * inputs..][..inputs].to_vec(),
        None => vec![0x7fc0; inputs],
    }).collect()
}

/// MUSE_PACK: the packed file. MUSE_EXACT: the folder of exact sums. The first failure ends the run.
#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn the_kernel() {
    let var = |n: &str| std::env::var(n).unwrap_or_else(|_| panic!("{n} is not set"));
    let (pack, exact) = (Pack::open(&var("MUSE_PACK")), var("MUSE_EXACT"));
    let gpu = Gpu::new();
    println!();
    gpu.run.late_control();

    // A: every byte of the pack goes to the GPU and comes back.
    let (mut bytes, mut n) = (0usize, 0);
    for name in pack.entries.keys() {
        let v = pack.bytes(name);
        assert!(upload(&gpu.ctx, &v).to_vec().unwrap() == v, "G5 A: {name} came back changed");
        (bytes, n) = (bytes + v.len(), n + 1);
    }
    println!("G5 A: {n} entries, {bytes} bytes equal after the way to the GPU and back");

    // B: whole numbers, rule 2, and the lost input of part E.
    let mut rng = Rng(SEED);
    for (name, outputs, inputs) in USES {
        let (mut w, base) = whole_matrix(&mut rng, outputs, inputs);
        let x = whole_rows(&mut rng, M, inputs);
        let (y, bits) = (whole_right(&x, &base, outputs, inputs), as_bf16(&x));
        let shape = (outputs, inputs, 1.0f32);
        let sums = |w: &Matrix| {
            let got = gpu.run(form(name), &upload(&gpu.ctx, &w.words), shape, &bits, M);
            if form(name) == Out::Plain { got } else { sums_of_exit(&got, M, outputs / 2).0 }
        };
        let wrong = rule2(&sums(&w), &y);
        println!("G5 B {name}: {wrong} of {} whole numbers wrong", y.len());
        assert_eq!(wrong, 0, "G5 B {name}");
        // The last tile of a row of tiles, at its last input.
        w.lose_input(outputs / 64 * 32, inputs - 1);
        let wrong = rule2(&sums(&w), &y);
        println!("G5 E {name}: with one input lost for one tile, rule 2 finds {wrong} wrong of {}", 32 * M);
        assert_eq!(wrong, 32 * M, "G5 E {name}: rule 2 must see the lost input in every row, and nowhere else");
    }

    // C: real and random numbers, rule 1.
    let cases = cases(&exact);
    let mut ask = Vec::new();
    for (case, name) in cases.iter().map(|(c, n)| (c.as_str(), n.as_str())) {
        let (c, (_, outputs, inputs)) = (Case::read(&exact, case, name), *USES.iter().find(|u| u.0 == name).unwrap());
        let mut w = matrix(&pack, &c.entry(name), inputs);
        assert_eq!(w.outputs, outputs, "{name}");
        let shape = (outputs, inputs, w.scale2);
        let on_gpu = upload(&gpu.ctx, &w.words);
        let got = gpu.run(form(name), &on_gpu, shape, &c.x, M);
        let (sums, product) = if form(name) == Out::Plain { (got.clone(), &[][..]) } else { sums_of_exit(&got, M, outputs / 2) };
        let j = rule1(&sums, &c.right.y, &c.right.limit);
        println!("G5 C {case} {name}: {} of {} outside L; error in units of L: largest {:.5}, root mean square {:.5}", j.outside, sums.len(), j.largest, j.mean);
        assert_eq!(j.outside, 0, "G5 C {case} {name}");
        if j.largest > ASK {
            ask.push(format!("{case} {name}: {:.3} L", j.largest));
        }
        if name == "mlp.in" {
            let engine = gpu.run_swiglu(&on_gpu, shape, &c.x, M);
            let wrong = engine.iter().zip(product).filter(|(e, p)| **e != f32_to_bf16(**p)).count();
            println!("G5 C {case} {name}: {wrong} of {} BF16 outputs are not the exit's product, rounded once", engine.len());
            assert_eq!(wrong, 0);
            let n = M * outputs / 2;
            let (above, near, largest) = swiglu_rule(&got[..n], &got[n..2 * n], product);
            println!("G5 S {case}: SwiGLU's product: {above} of {n} above the limit, {near} of them by less than one rounding; largest {largest:.3} of the limit");
            assert_eq!(above, near, "G5 S {case}: SwiGLU's product");
            if above > 0 {
                ask.push(format!("{case}: SwiGLU's product {largest:.3} of its limit"));
            }
            let exchanged = swiglu_rule(&got[n..2 * n], &got[..n], product).0;
            println!("G5 S {case}: with gate and up exchanged {exchanged} above the limit");
            assert!(exchanged > n / 2);
        }
        if case != "L31" && !(case == "L51" && name == "head") {
            continue;
        }

        // D: the same bits at every count and in every place.
        let per_row = got.len() / M;
        let row_of = |v: &[f32], rows: usize, r: usize| -> Vec<f32> {
            if form(name) == Out::Plain { v[r * outputs..][..outputs].to_vec() } else { (0..3).flat_map(|p| v[(p * rows + r) * outputs / 2..][..outputs / 2].to_vec()).collect() }
        };
        let mut runs = 0;
        for rows in [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 33, 63, 64] {
            let mut sets: Vec<Vec<Option<usize>>> = vec![(0..rows).map(Some).collect(); 2];
            sets.extend([0, rows / 2, rows - 1].map(|p| (0..rows).map(|i| (i == p).then_some(17)).collect()));
            for from in &sets {
                let v = gpu.run(form(name), &on_gpu, shape, &places(&c.x, inputs, from), rows);
                for (i, r) in from.iter().enumerate() {
                    let row = row_of(&v, rows, i);
                    match r {
                        Some(r) => assert!(same_bits(&row, &row_of(&got, M, *r)), "G5 D {name}: row {r} at place {i} of {rows} has other bits"),
                        None => assert!(row.iter().all(|v| v.is_nan()), "G5 D {name}: a row full of NaN gave a number"),
                    }
                }
                runs += 1;
            }
        }
        println!("G5 D {name}: equal bits in {runs} runs at 13 counts, {per_row} outputs for each row");

        // P: the engine's form with its early start, then with an x that arrives late.
        let want: Vec<u32> = if name == "mlp.in" {
            product.chunks_exact(2).map(|p| f32_to_bf16(p[0]) as u32 | (f32_to_bf16(p[1]) as u32) << 16).collect()
        } else {
            got.iter().map(|v| v.to_bits()).collect()
        };
        let early = |late: bool| {
            let v = gpu.run_early(name, &on_gpu, shape, &c.x, late);
            assert_eq!(v.len(), want.len());
            v.iter().zip(&want).filter(|(a, b)| a != b).count()
        };
        let (plain, late) = (early(false), (0..8).map(|_| early(true)).sum::<usize>());
        println!("G5 P {name}: early start: {plain} of {} words differ; in 8 runs with a late x {late}", want.len());
        assert_eq!((plain, late), (0, 0), "G5 P {name}");

        // E: changed weights must be seen by rule 1.
        let good = w.words.clone();
        let fails = |what: &str, w: &Matrix| {
            let v = gpu.run(form(name), &upload(&gpu.ctx, &w.words), shape, &c.x, M);
            let v = if form(name) == Out::Plain { v } else { sums_of_exit(&v, M, outputs / 2).0 };
            let j = rule1(&v, &c.right.y, &c.right.limit);
            println!("G5 E {name}, {what}: rule 1 finds {} outputs, largest {:.1} L", j.outside, j.largest);
            assert!(j.outside > 0, "G5 E {name}: rule 1 does not see {what}");
        };
        w.exchange_tiles(0, 1);
        fails("two tiles exchanged", &w);
        w.words.clone_from(&good);
        let at = (0..inputs / 128).max_by(|a, b| {
            let size = |t: &usize| (0..M).map(|m| bf16_to_f32(c.x[m * inputs + t * 128 + 127]).abs()).fold(0f32, f32::max);
            size(a).total_cmp(&size(b))
        }).unwrap();
        w.lose_input(0, at * 128 + 127); // the tile whose last input is the largest: an input near 0 cannot show
        fails("one input lost at a tile's edge", &w);
        w.words.clone_from(&good);

        // F: special rows beside ordinary ones.
        let (big, top) = (f32_to_bf16(2f32.powi(100)), 0x7f7fu16);
        let mut x = c.x.clone();
        x[..3 * inputs].fill(0);
        x[inputs + 5] = big;
        x[2 * inputs + 5] = top;
        let v = gpu.run(form(name), &on_gpu, shape, &x, M);
        let v = if form(name) == Out::Plain { v } else { sums_of_exit(&v, M, outputs / 2).0 };
        let mut infinite = 0;
        for r in 0..outputs {
            assert!(v[r] == 0.0, "G5 F {name}: zeros gave {}", v[r]);
            let of = |x: u16| bf16_to_f32(x) as f64 * w.value(r, 5) as f64;
            for (row, x) in [(1, big), (2, top)] {
                let (sum, got) = (of(x), v[row * outputs + r]);
                if sum.abs() > f32::MAX as f64 {
                    infinite += 1;
                    assert!(!got.is_finite(), "G5 F {name}: {sum:e} gave {got:e}");
                } else {
                    assert!(got == sum as f32 * w.scale2, "G5 F {name}: {sum:e} x {} gave {got:e}", w.scale2);
                }
            }
        }
        assert!(same_bits(&v[3 * outputs..], &sums[3 * outputs..]), "G5 F {name}: a special row changed another one");
        println!("G5 F {name}: zeros, 2^100 and the largest value give what they must; {infinite} outputs above the range are not finite");
    }

    // G: time, no gate.
    let entry = |l: usize, u: &str| format!("L{l}.{u}");
    let mut round = Vec::new();
    for l in 0..dgx_shapes::LAYERS {
        for &(u, _, inputs) in &USES[..4] {
            round.push((u, matrix(&pack, &entry(l, u), inputs)));
        }
    }
    round.push(("head", matrix(&pack, "lm_head", dgx_shapes::HIDDEN)));
    let round: Vec<_> = round.into_iter().map(|(u, w)| (u, (w.outputs, w.inputs, w.scale2), upload(&gpu.ctx, &w.words))).collect();
    let x = upload(&gpu.ctx, &vec![f32_to_bf16(0.5); M * dgx_shapes::MLP]);
    let y = zeros::<f32>(&gpu.ctx, M * USES[4].1);
    for rows in [1, 8, 16, 32, 64] {
        let mut times: BTreeMap<&str, Vec<f32>> = BTreeMap::new();
        for turn in 0..6 {
            for name in USES.map(|u| u.0) {
                let (a, b) = (Event::new(&gpu.ctx).unwrap(), Event::new(&gpu.ctx).unwrap());
                a.record(&gpu.stream).unwrap();
                for (_, shape, w) in round.iter().filter(|r| r.0 == name) {
                    let (f, ldy) = if name == "mlp.in" { (&gpu.swiglu, shape.0 / 2) } else { (&gpu.plain, shape.0) };
                    gpu.launch(f, w.device_ptr(), *shape, x.device_ptr(), rows, y.device_ptr(), ldy, true);
                }
                b.record(&gpu.stream).unwrap();
                b.synchronize().unwrap();
                if turn > 0 {
                    times.entry(name).or_default().push(b.elapsed_ms_since(&a).unwrap());
                }
            }
        }
        let mut sum = 0.0;
        let shown: Vec<String> = times.iter_mut().map(|(n, t)| {
            t.sort_by(f32::total_cmp);
            sum += t[2];
            format!("{n} {:.3}", t[2])
        }).collect();
        println!("G5 G {rows} rows, all layers, ms, median of 5: {}; together {sum:.3}", shown.join(", "));
    }
    gpu.run.late_report();
    if ask.is_empty() {
        println!("G5 RESULT: PASS: {} cases", cases.len());
    } else {
        println!("G5 RESULT: ASK: above {ASK} L: {}", ask.join("; "));
    }
}

// ------------------------------------------------------------------------------------------------------- without a GPU

/// Faults that the judgement must see. The first group changes the emulated kernel, the second its weights or activations.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    StepLost,
    RowMissing,
    SumToBf16,
    GateAndUp,
    OtherScale,
    ActivationRows,
    Tiles,
    BlockScales,
    InputLost,
    NibbleOrder,
    ScaleHalves,
}

/// Cut off to 24 bits, towards zero.
fn cut(v: f64) -> f64 {
    if v == 0.0 {
        return 0.0;
    }
    let unit = 2f64.powi(v.abs().log2().floor() as i32 - 23);
    (v / unit).trunc() * unit
}

/// A kernel whose every step cuts off the products' sum and the running sum. [rows][outputs]
fn emulated(w: &Matrix, x: &[f32], fault: Fault) -> Vec<f32> {
    let (n, k, rows) = (w.outputs, w.inputs, x.len() / w.inputs);
    let mut w = w.clone();
    match fault {
        Fault::Tiles => w.exchange_tiles(0, 1),
        Fault::InputLost => w.lose_input(32, 255),
        Fault::OtherScale => w.scale2 *= 1.25,
        Fault::NibbleOrder => {
            // The codes of each byte exchanged; the scales stay.
            for tile in w.words.chunks_exact_mut(TILE_WORDS) {
                tile[..512].iter_mut().for_each(|v| *v = (*v & 0x0f0f_0f0f) << 4 | (*v & 0xf0f0_f0f0) >> 4);
            }
        }
        Fault::ScaleHalves => {
            // The scale of outputs 8 to 15 where that of 0 to 7 belongs, and the other way round; the same for 16 to 31.
            for tile in w.words.chunks_exact_mut(TILE_WORDS) {
                tile[512..].iter_mut().for_each(|v| *v = (*v & 0x00ff_00ff) << 8 | (*v & 0xff00_ff00) >> 8);
            }
        }
        Fault::BlockScales => {
            // The scales of inputs 0 to 15 and 16 to 31 in the first tile.
            for g in 0..8 {
                for part in 0..4 {
                    w.words.swap((128 + 2 * g) * 4 + part, (129 + 2 * g) * 4 + part);
                }
            }
        }
        _ => {}
    }
    let values: Vec<f32> = (0..n).flat_map(|r| (0..k).map(move |c| (r, c))).map(|(r, c)| w.value(r, c)).collect();
    let mut y = vec![0f32; rows * n];
    for m in 0..rows {
        let from = if fault == Fault::ActivationRows && m < 2 { 1 - m } else { m };
        let x = &x[from * k..][..k];
        for r in 0..n {
            let v = &values[r * k..][..k];
            let mut c = 0f64;
            for s in 0..k / 16 {
                if fault == Fault::StepLost && s == 1 {
                    continue;
                }
                c = cut(c + cut((0..16).map(|i| x[input_of(s, i)] as f64 * v[input_of(s, i)] as f64).sum()));
                if fault == Fault::SumToBf16 && s == k / 32 {
                    c = bf16_to_f32(f32_to_bf16(c as f32)) as f64;
                }
            }
            let to = if fault == Fault::GateAndUp { (r + n / 2) % n } else { r };
            y[m * n + to] = if fault == Fault::RowMissing && r == 5 { 0.0 } else { c as f32 * w.scale2 };
        }
    }
    y
}

/// Before the GPU: the pack, read by this file's own places of codes and scales, and the files of exact sums, made from the checkpoint, must agree.
/// It also makes part B's inputs, and says how long the CPU needs for all of it. MUSE_PACK and MUSE_EXACT as for `the_kernel`.
#[test]
#[ignore = "needs MUSE_PACK and MUSE_EXACT; no GPU"]
fn the_exact_files_fit_the_pack() {
    let var = |n: &str| std::env::var(n).unwrap_or_else(|_| panic!("{n} is not set"));
    let (pack, exact, t0) = (Pack::open(&var("MUSE_PACK")), var("MUSE_EXACT"), std::time::Instant::now());
    println!();
    let mut rng = Rng(SEED);
    for (name, outputs, inputs) in USES {
        let (w, base) = whole_matrix(&mut rng, outputs, inputs);
        let y = whole_right(&whole_rows(&mut rng, M, inputs), &base, outputs, inputs);
        println!("FIT B {name}: {} words, {} sums, {:.0} s", w.words.len(), y.len(), t0.elapsed().as_secs_f32());
    }
    let mut pick = Rng(SEED + 9);
    for (case, name) in cases(&exact) {
        let (c, (_, outputs, inputs)) = (Case::read(&exact, &case, &name), *USES.iter().find(|u| u.0 == name).unwrap());
        let w = matrix(&pack, &c.entry(&name), inputs);
        assert_eq!(w.outputs, outputs);
        let (mut far, mut far_l, mut other) = (0f64, 0f64, f64::INFINITY);
        for i in 0..64 {
            // The first and the last output are always among them.
            let (m, r) = (pick.below(M), [0, outputs - 1].get(i).copied().unwrap_or_else(|| pick.below(outputs)));
            let x: Vec<f32> = c.x[m * inputs..][..inputs].iter().map(|v| bf16_to_f32(*v)).collect();
            let v: Vec<f32> = (0..inputs).map(|k| w.value(r, k)).collect();
            let ((y, l), at) = (chain(&x, &v, w.scale2), m * outputs + r);
            // Both sums are float64 in different orders. L is about 2^-20 of the magnitudes, their rounding far below.
            far = far.max((y - c.right.y[at]).abs() / l);
            far_l = far_l.max((l / c.right.limit[at] as f64 - 1.0).abs());
            // The control: the sum of the output beside it.
            other = other.min((y - c.right.y[at ^ 1]).abs() / l);
        }
        println!("FIT C {case} {name}: 64 outputs, sums differ by at most {far:.1e} L, limits by {far_l:.1e}; from the output beside it by at least {other:.1e} L, {:.0} s", t0.elapsed().as_secs_f32());
        assert!(far < 1e-6 && far_l < 1e-6 && other > 1e-6, "FIT C {case} {name}");
    }
    // What parts A and G cost on the CPU: every entry read, copied twice and compared; every matrix of a round read and copied.
    let mut bytes = 0usize;
    for name in pack.entries.keys() {
        let v = pack.bytes(name);
        assert!(v.clone().clone() == v);
        bytes += v.len();
    }
    println!("FIT A: {} entries, {bytes} bytes, {:.0} s", pack.entries.len(), t0.elapsed().as_secs_f32());
    let mut words = 0usize;
    for (entry, inputs) in (0..dgx_shapes::LAYERS).flat_map(|l| USES[..4].iter().map(move |u| (format!("L{l}.{}", u.0), u.2))).chain([("lm_head".to_string(), dgx_shapes::HIDDEN)]) {
        words += matrix(&pack, &entry, inputs).words.clone().len();
    }
    println!("FIT G: {words} words, {:.0} s", t0.elapsed().as_secs_f32());
    println!("FIT RESULT: PASS: 32 cases, {:.0} s", t0.elapsed().as_secs_f32());
}

/// SwiGLU's rule on the exact sums of the seven real and random cases, rounded to FP32, with the formula computed on the CPU.
#[test]
#[ignore = "needs MUSE_EXACT; no GPU"]
fn swiglu_rule_on_the_real_sums() {
    let exact = std::env::var("MUSE_EXACT").expect("MUSE_EXACT is not set");
    let mut n = 0;
    for (case, name) in cases(&exact).into_iter().filter(|c| c.1 == "mlp.in") {
        let c = Case::read(&exact, &case, &name);
        let sums: Vec<f32> = c.right.y.iter().map(|v| *v as f32).collect();
        let inner = USES[2].1 / 2;
        let half = |at: usize| -> Vec<f32> { sums.chunks_exact(2 * inner).flat_map(|r| r[at * inner..][..inner].to_vec()).collect() };
        let (g, v) = (half(0), half(1));
        let p: Vec<f32> = g.iter().zip(&v).map(|(g, v)| g / (1.0 + (-*g as f64).exp() as f32) * v).collect();
        let ((above, _, largest), exchanged) = (swiglu_rule(&g, &v, &p), swiglu_rule(&v, &g, &p).0);
        println!("{case}: {above} of {} above the limit, largest {largest:.3}; exchanged {exchanged}", p.len());
        assert!(above == 0 && exchanged > p.len() / 2);
        n += 1;
    }
    assert_eq!(n, 7);
}

const FAULTS: [Fault; 11] = [
    Fault::StepLost,
    Fault::RowMissing,
    Fault::SumToBf16,
    Fault::GateAndUp,
    Fault::OtherScale,
    Fault::ActivationRows,
    Fault::Tiles,
    Fault::BlockScales,
    Fault::InputLost,
    Fault::NibbleOrder,
    Fault::ScaleHalves,
];

#[test]
fn rule_1_passes_a_cutting_chain_and_sees_each_fault() {
    let mut rng = Rng(SEED);
    let (n, k) = (128, 1024);
    let w = Matrix::made(n, k, 0.0123, |_, _| rng.below(16) as u8, |r, b| 0x40 + ((r * 7 + b * 3) % 24) as u8);
    let mut rng = Rng(SEED + 1);
    let x: Vec<f32> = (0..16 * k).map(|_| bf16_to_f32(f32_to_bf16(rng.bell()))).collect();
    let want = right(&w, &x, 16);
    let good = rule1(&emulated(&w, &x, Fault::None), &want.y, &want.limit);
    println!("cutting chain: {good:?}");
    assert!(good.outside == 0 && good.largest > 0.0 && good.largest < ASK, "{good:?}");
    for fault in FAULTS {
        let j = rule1(&emulated(&w, &x, fault), &want.y, &want.limit);
        println!("{fault:?}: {j:?}");
        assert!(j.outside > 0, "rule 1 does not see {fault:?}");
    }
    let mut nan = emulated(&w, &x, Fault::None);
    nan[77] = f32::NAN;
    let j = rule1(&nan, &want.y, &want.limit);
    assert!(j.outside == 1 && j.largest.is_infinite(), "a NaN must be outside: {j:?}");
}

#[test]
fn rule_2_passes_a_cutting_chain_and_sees_each_fault() {
    let mut rng = Rng(SEED + 2);
    let (n, k) = (128, 1024);
    let (w, base) = whole_matrix(&mut rng, n, k);
    let x = whole_rows(&mut rng, 16, k);
    let want = whole_right(&x, &base, n, k);
    assert!(right(&w, &x, 16).y == want, "the two ways to the exact sum");
    assert_eq!(rule2(&emulated(&w, &x, Fault::None), &want), 0);
    // All block scales are 1 here, so an exchange of them changes nothing.
    for fault in FAULTS.into_iter().filter(|f| ![Fault::BlockScales, Fault::ScaleHalves].contains(f)) {
        let wrong = rule2(&emulated(&w, &x, fault), &want);
        println!("{fault:?}: {wrong} of {} wrong", want.len());
        assert!(wrong > 0, "rule 2 does not see {fault:?}");
        assert!(fault != Fault::InputLost || wrong == 32 * 16, "a lost input shows in every row of its tile: {wrong}");
    }
}

/// SwiGLU's rule passes the formula with an `exp` that is off by 2 units in the last place either way, and sees each wrong formula.
#[test]
fn swiglu_rule_passes_the_formula_and_sees_each_fault() {
    let mut rng = Rng(SEED + 3);
    let mut g: Vec<f32> = (0..200_000).map(|_| rng.bell() * 6.0).collect();
    let v: Vec<f32> = (0..g.len()).map(|_| rng.bell() * 3.0).collect();
    (g[0], g[1], g[2], g[3]) = (0.0, -89.0, -100.0, 88.0);
    let exp = |x: f32, off: i32| {
        let e = (x as f64).exp() as f32;
        if e.is_finite() && e > 1e-30 { f32::from_bits((e.to_bits() as i32 + off) as u32) } else { e }
    };
    let run = |f: &dyn Fn(f32, f32) -> f32| -> Vec<f32> { g.iter().zip(&v).map(|(g, v)| f(*g, *v)).collect() };
    for off in [-2, 0, 2] {
        let (above, _, largest) = swiglu_rule(&g, &v, &run(&|g, v| g / (1.0 + exp(-g, off)) * v));
        println!("exp off by {off}: {above} above, largest {largest:.3} of the limit");
        assert!(above == 0 && largest > 0.1);
    }
    let faults: [(&str, &dyn Fn(f32, f32) -> f32); 4] = [
        ("gate and up exchanged", &|g, v| v / (1.0 + exp(-v, 0)) * g),
        ("exp(g)", &|g, v| g / (1.0 + exp(g, 0)) * v),
        ("no sigmoid", &|g, v| g * v),
        ("no 1 in the sum", &|g, v| g / exp(-g, 0) * v),
    ];
    for (name, f) in faults {
        let (above, near, _) = swiglu_rule(&g, &v, &run(f));
        println!("{name}: {above} above the limit, {near} by less than one rounding");
        assert!(above > near, "the rule does not see: {name}");
    }
    let mut nan = run(&|g, v| g / (1.0 + exp(-g, 0)) * v);
    nan[5] = f32::NAN;
    assert_eq!(swiglu_rule(&g, &v, &nan).0, 1);
}

/// The step order of `right` takes each input once.
#[test]
fn the_steps_take_each_input_once() {
    let mut seen = vec![0; 256];
    (0..16).for_each(|s| (0..16).for_each(|i| seen[input_of(s, i)] += 1));
    assert_eq!(seen, [1; 256]);
    assert_eq!((0..16).map(|i| input_of(3, i)).collect::<Vec<_>>(), [36, 37, 38, 39, 44, 45, 46, 47, 52, 53, 54, 55, 60, 61, 62, 63]);
}
