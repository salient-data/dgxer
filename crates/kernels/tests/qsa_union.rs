//! The union step of `qsa_attend` on the device. `qsa_union_test` runs the same `union_stage` and `union_split` code
//! as every attend entry point (FP8 and BF16 KV, fused, `_p2`, `_p4`, `_gs`), with each of the 24 CTAs writing its
//! split. Its entries must equal the CPU definition (`dgx_kernels::qsa_union_ref::union_bitmap_kernel`) exactly, and so
//! must those of the union the attend ran before: `qsa_union_bitmap_1m_test` on every case up to 1M positions, and
//! `qsa_union_bitmap_test` (its MAX_CTX map, the timing baseline) on every case up to MAX_CTX.
//! Cases: random rows at short and long positions, block ids past 65,536 and 2^17, positions past MAX_CTX, the
//! maximal 4,608-block union, identical rows, duplicates inside a row, selection counts below 512, and selections at or
//! past a row's tail.

mod common;

use std::collections::BTreeSet;

use common::*;
use dgx_gpu::{LaunchConfig, Stream, args};
use dgx_kernels::{QSA_UNION_BITMAP_1M_TEST_SMEM, QSA_UNION_BITMAP_TEST_SMEM, QSA_UNION_TEST_SMEM, names, qsa_union_ref as q};

const NSPLIT: u32 = 24;
/// Blocks the CPU definition's bitmap covers: one million tokens and the open block past them. No case selects past
/// it, so the reference ignores nothing.
const REF_BLOCKS: u32 = (1 << 20) / q::CR + 1;

struct Case {
    name: String,
    pos0: u32,
    /// Each row's live selections, ascending (as `qsa_select_topk` leaves them).
    sel: Vec<Vec<u32>>,
}

/// xorshift64, deterministic per seed.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u32) -> u32 {
        ((self.next() >> 11) % n.max(1) as u64) as u32
    }
}

fn distinct_sorted(rng: &mut Rng, k: usize, below: u32) -> Vec<u32> {
    let k = k.min(below as usize);
    let mut s = BTreeSet::new();
    while s.len() < k {
        s.insert(rng.below(below));
    }
    s.into_iter().collect()
}

/// Rows at pos0 .. pos0 + R - 1 with `k` selections each, mostly below the row's tail block and `guard` of them at
/// or just past it (never past the last row's block: a selection names a block the sequence has).
fn random_case(rng: &mut Rng, name: String, pos0: u32, r: usize, k: usize, guard: usize) -> Case {
    let last_block = (pos0 + r as u32 - 1) / q::CR;
    let sel = (0..r as u32)
        .map(|i| {
            let tb = q::tail_of(pos0 + i).0;
            let mut s = distinct_sorted(rng, k.saturating_sub(guard), tb.max(1));
            let extra: Vec<u32> = (0..guard as u32).map(|g| (tb + g / 2).min(last_block)).collect();
            s.extend(extra);
            s.sort_unstable();
            s.dedup();
            s.truncate(q::TOPK);
            s
        })
        .collect();
    Case { name, pos0, sel }
}

fn cases() -> Vec<Case> {
    let mut rng = Rng::new(0x51_0_1b);
    let mut v = Vec::new();
    for &ctx in &[64u32, 600, 4096, 65536, 262144, 262153, 524288, 1048576] {
        for r in [1usize, 2, 5, 9] {
            for &(k, guard) in &[(512usize, 0usize), (512, 8), (37, 3), (0, 0)] {
                let pos0 = ctx.saturating_sub(r as u32 + rng.below(7)).max(0);
                v.push(random_case(&mut rng, format!("ctx {ctx} rows {r} k {k} guard {guard}"), pos0, r, k, guard));
            }
        }
    }
    // The maximal union: 9 disjoint rows of 512 below every tail, plus the open tails.
    let pos0 = (1 << 20) - 12;
    v.push(Case { name: "maximal 9 x 512 disjoint, 1M".into(), pos0, sel: (0..9u32).map(|r| (0..512u32).map(|j| j * 9 + r).collect()).collect() });
    let pos0 = 262144 - 12;
    v.push(Case { name: "maximal 9 x 512 disjoint, 256K".into(), pos0, sel: (0..9u32).map(|r| (0..512u32).map(|j| j * 9 + r).collect()).collect() });
    // Every row the same 512 blocks; every row one block repeated (duplicates inside a row).
    let same: Vec<u32> = (0..512u32).map(|j| j * 7 + 3).collect();
    v.push(Case { name: "identical rows".into(), pos0: 200_001, sel: vec![same; 9] });
    v.push(Case { name: "one block repeated".into(), pos0: 200_001, sel: vec![vec![77u32; 512]; 9] });
    // Ids at both ends of the 1M range, past u16 and past 2^17, and the same ids at 256K.
    let hi = (1u32 << 20) / q::CR;
    v.push(Case { name: "id ends, 1M".into(), pos0: (1 << 20) - 10, sel: vec![vec![0, 1, 65535, 65536, 131071, 131072, hi - 4, hi - 3]; 9] });
    v.push(Case { name: "id ends, 256K".into(), pos0: 262144 - 10, sel: vec![vec![0, 1, 32767, 32768, 65534, 65535]; 9] });
    // Closed tails between open ones ((pos + 1) % 4 == 0 every fourth row), selections at the tails.
    v.push(Case { name: "closed and open tails".into(), pos0: 3999, sel: (0..9u32).map(|r| vec![r, 500 + r, 999, 1000]).collect() });
    // Empty rows between full ones.
    let mut mixed = vec![Vec::new(); 9];
    mixed[0] = (0..512u32).map(|j| j * 3).collect();
    mixed[4] = (0..512u32).map(|j| 1 + j * 5).collect();
    v.push(Case { name: "empty rows between full ones".into(), pos0: 100_000, sel: mixed });
    v
}

fn expected(c: &Case) -> Vec<i32> {
    let rows: Vec<&[u32]> = c.sel.iter().map(|s| s.as_slice()).collect();
    let pos: Vec<u32> = (0..c.sel.len() as u32).map(|r| c.pos0 + r).collect();
    let u = q::union_bitmap_kernel(&rows, &pos, REF_BLOCKS);
    let mut out = vec![u.len() as i32];
    out.extend(u.iter().map(|&(b, m)| ((b << q::MASK_BITS) | m as u32) as i32));
    out
}

/// Runs `kernel` on the case; returns out[0 ..= U]. The selections past each row's count hold junk the kernel must
/// ignore.
fn run(ctx: &std::sync::Arc<dgx_gpu::Context>, module: &std::sync::Arc<dgx_gpu::Module>, stream: &Stream, kernel: &std::ffi::CStr, smem: u32, c: &Case) -> Vec<i32> {
    let r = c.sel.len();
    let mut host = vec![0i32; r.max(1) * q::TOPK];
    for (i, row) in c.sel.iter().enumerate() {
        for j in 0..q::TOPK {
            host[i * q::TOPK + j] = match row.get(j) {
                Some(&b) => b as i32,
                None => (0x7000_0000u32 ^ (j as u32).wrapping_mul(2654435761)) as i32 & 0x7fff_ffff,
            };
        }
    }
    let nsel: Vec<i32> = c.sel.iter().map(|s| s.len() as i32).collect();
    let sel_d = upload(ctx, &host);
    let nsel_d = upload(ctx, &nsel);
    let out_d = upload(ctx, &vec![-1i32; 1 + q::UNION_MAX]);
    let (sp, np, op) = (sel_d.device_ptr(), nsel_d.device_ptr(), out_d.device_ptr());
    let (rr, pos0, clk) = (r as i32, c.pos0 as i32, 0u64);
    let f = module.function(kernel).unwrap();
    f.set_max_dynamic_shared_mem(smem).unwrap();
    let cfg = LaunchConfig { grid: (NSPLIT, 1, 1), block: (256, 1, 1), shared_mem_bytes: smem, pdl: false };
    unsafe { stream.launch(&f, &cfg, &mut args![sp, np, rr, pos0, op, clk]).unwrap() };
    stream.synchronize().unwrap();
    let out = out_d.to_vec().unwrap();
    let u = out[0];
    assert!(u >= 0 && (u as usize) <= q::UNION_MAX, "{}: U = {u}", c.name);
    out[..1 + u as usize].to_vec()
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock"]
fn qsa_union_matches_reference_and_bitmap() {
    if !dgx_kernels::under_test().union_tests {
        println!("qsa_union: SKIPPED: this model's attend has 16-bit block ids (qsa_attend_u16.cuh); it has no union_split to test");
        return;
    }
    let (ctx, module) = setup();
    let stream = Stream::new(&ctx).unwrap();
    let (mut n, mut n_past, mut max_u) = (0, 0, 0);
    for c in cases() {
        let want = expected(&c);
        let got = run(&ctx, &module, &stream, names::QSA_UNION_TEST, QSA_UNION_TEST_SMEM, &c);
        assert_eq!(got, want, "{}: the attend's union differs from the reference", c.name);
        let bm = run(&ctx, &module, &stream, names::QSA_UNION_BITMAP_1M_TEST, QSA_UNION_BITMAP_1M_TEST_SMEM, &c);
        assert_eq!(bm, want, "{}: the earlier bitmap union (1M map) differs from the reference", c.name);
        let past = c.pos0 as usize + c.sel.len() > dgx_shapes::MAX_CTX;
        if !past {
            let bm = run(&ctx, &module, &stream, names::QSA_UNION_BITMAP_TEST, QSA_UNION_BITMAP_TEST_SMEM, &c);
            assert_eq!(bm, want, "{}: the earlier bitmap union (MAX_CTX map) differs from the reference", c.name);
        }
        n += 1;
        n_past += past as usize;
        max_u = max_u.max(want[0]);
    }
    // On its own line: libtest has already printed "test <name> ... " without a newline.
    println!("\nqsa_union: {n} cases equal to the reference on the attend's union and the 1M-map bitmap union, {} of them also on the MAX_CTX-map bitmap union ({n_past} past MAX_CTX); largest U {max_u}", n - n_past);
}
