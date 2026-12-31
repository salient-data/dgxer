//! The drafter's attention (kernels/muse/draft_attend.cu): 16 places over a session's ring and over themselves. Gates A, A2 and B,
//! with the same limit as the attention of the big model (muse_attend.rs).
//!
//! Gates A and A2 compare equal bits: which key counts for which place. Gate B compares numbers with f64. MUSE_DRAFT_KEYS: the folder with
//! a reference program's own queries, keys and values of three layers.
#![cfg(dgx_muse)]

mod common;
#[path = "common/muse_run.rs"]
mod muse_run;

use common::*;
use dgx_gpu::{DeviceBuffer, args, sys};
use dgx_kernels::muse::ATTEND_SMEM_BYTES;
use dgx_kernels::muse::draft as k;
use muse_run::*;

const HD: usize = 128;
const HEADS: usize = 32;
const PLACES: usize = k::BLOCK;
const PIECE: usize = 2 * HD;
/// Values of the 16 places' own keys and values, and of their queries.
const OWN: usize = PLACES * k::KV_HEADS * PIECE;
const QUERIES: usize = PLACES * HEADS * HD;
const Y: usize = HEADS * HD;
const SEED: u64 = 0x6d75_7365_3130_0101;
/// The places of the block in the text that gates A and A2 try.
const STARTS: [usize; 12] = [0, 1, 15, 16, 2031, 2032, 2047, 2048, 2049, 4096, 5000, 262_128];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    Sound,
    Window2047,
    Window2049,
    Causal,
    SlotFurther,
    NeighbourLane,
    KeyHeadsExchanged,
    QueryHeadsShifted,
    OldestLost,
    OwnLost,
}
use Fault::*;
const FAULTS: [Fault; 9] = [Window2047, Window2049, Causal, SlotFurther, NeighbourLane, KeyHeadsExchanged, QueryHeadsShifted, OldestLost, OwnLost];

/// A key's place in what the kernel reads: position t of a lane's text, or place j of the block itself.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Key {
    Past(usize),
    Own(usize),
}

/// The keys that place i of a block at n sees.
fn seen(n: usize, i: usize, fault: Fault) -> Vec<Key> {
    let window = match fault { Window2047 => 2047, Window2049 => 2049, _ => 2048 };
    let first = (n + i + 1).saturating_sub(window) + usize::from(fault == OldestLost);
    let own = match fault { Causal => i + 1, OwnLost => 15, _ => PLACES };
    (first..n).map(Key::Past).chain((0..own).map(Key::Own)).collect()
}

/// Which lane, key-value head and position a faulty kernel reads in place of the right ones.
fn read_as(lane: usize, head: usize, key: Key, fault: Fault) -> (usize, usize, Key) {
    let kvh = if fault == QueryHeadsShifted { (head + 1) / 4 % k::KV_HEADS } else { head / 4 };
    let kvh = if fault == KeyHeadsExchanged { kvh ^ 1 } else { kvh };
    match key {
        Key::Past(t) => (if fault == NeighbourLane { lane ^ 1 } else { lane }, kvh, Key::Past(if fault == SlotFurther { t + 1 } else { t })),
        own => (lane, kvh, own),
    }
}

/// Whole numbers as a key's values: which position, lane, layer and head it belongs to.
type Content = dyn Fn(usize, usize, usize, usize, usize) -> i32 + Sync;

/// Value d of position t: a mark of the position, turned by lane, layer and head. Patterns 1 to 3 of gate A.
fn mark(pattern: usize, lane: usize, layer: usize, kvh: usize, t: usize, d: usize) -> i32 {
    let turned = (d + 17 * lane + 31 * layer + 5 * kvh) % HD;
    match pattern {
        1 => if t % HD == turned { if t / HD % 2 == 0 { 1 } else { -1 } } else { 0 },
        2 => i32::from(t / 16 % HD == turned),
        _ => i32::from(t / 128 % HD == turned),
    }
}

/// Gate A2's values: 1 to 128, together different for each key.
fn digits(lane: usize, layer: usize, kvh: usize, t: usize, d: usize) -> i32 {
    1 + match d % 4 { 0 => t % 128, 1 => t / 128 % 128, 2 => t / 16_384, _ => 8 * lane + kvh + layer * 13 % 64 } as i32 % 128
}

/// What a kernel must give in BF16 when all scores are 0, or when one key, the needle, stands far above all others.
fn exact(lane: usize, layer: usize, n: usize, needle: Option<Key>, content: &Content, fault: Fault) -> Vec<u16> {
    let at = |x: Key| match x { Key::Past(t) => t, Key::Own(j) => n + j };
    let mut out = Vec::with_capacity(PLACES * Y);
    for i in 0..PLACES {
        let keys = seen(n, i, fault);
        for head in 0..HEADS {
            // A needle that a faulty kernel reads from another place is not where it looks for it.
            let found = needle.filter(|x| keys.iter().any(|y| {
                let (l, h, z) = read_as(lane, head, *y, fault);
                z == *x && (l, h) == (lane, head / 4)
            }));
            let used: Vec<(usize, usize, usize)> = match found {
                Some(x) => vec![(lane, head / 4, at(x))],
                None => keys.iter().map(|y| read_as(lane, head, *y, fault)).map(|(l, h, z)| (l, h, at(z))).collect(),
            };
            let r = 1.0 / used.len() as f32;
            out.extend((0..HD).map(|d| f32_to_bf16(used.iter().map(|(l, h, t)| content(*l, layer, *h, *t, d)).sum::<i32>() as f32 * r)));
        }
    }
    out
}

fn needles(n: usize) -> Vec<Key> {
    let first = (n + 1).saturating_sub(2048);
    let mut past: Vec<usize> = [first, first + 1, first + 15, first + 16, n.wrapping_sub(1), n / 2048 * 2048, (n / 2048 * 2048).wrapping_sub(1)].into_iter().filter(|t| (first..n).contains(t)).collect();
    past.sort_unstable();
    past.dedup();
    past.into_iter().map(Key::Past).chain((0..PLACES).map(Key::Own)).collect()
}

/// Every fault changes the result at a place where it can show, and where it cannot the text is too short for it.
#[test]
fn gates_a_and_a2_see_each_fault() {
    for fault in FAULTS {
        let (mut a, mut needle) = (Vec::new(), 0);
        for n in STARTS {
            let differs = (1..=3).any(|p| {
                let content = move |l: usize, y: usize, h: usize, t: usize, d: usize| mark(p, l, y, h, t, d);
                exact(2, 3, n, Option::None, &content, Sound) != exact(2, 3, n, Option::None, &content, fault)
            });
            if differs {
                a.push(n);
            }
            if [2047, 2049].contains(&n) {
                needle += needles(n).into_iter().filter(|x| exact(2, 3, n, Some(*x), &digits, Sound) != exact(2, 3, n, Some(*x), &digits, fault)).count();
            }
        }
        println!("{fault:?}: gate A shows it at {a:?}, gate A2 with {needle} needles");
        let least = match fault {
            Causal | KeyHeadsExchanged | QueryHeadsShifted | OwnLost => 0,
            SlotFurther | NeighbourLane | OldestLost => 1,
            Window2047 => 2032,
            _ => 2048,
        };
        let must: Vec<usize> = STARTS.into_iter().filter(|n| *n >= least).collect();
        assert!(must.iter().all(|n| a.contains(n)), "gate A does not show {fault:?} at each of {must:?}");
        assert!(needle > 0, "gate A2 does not show {fault:?}");
    }
}

// ---- gate B

/// One block's inputs: queries, the ring's keys and values in the order of positions, and the block's own.
struct Block {
    n: usize,
    q: Vec<f32>,
    /// Position of the first token in `past`: `[tokens][8][K 128 | V 128]`.
    from: usize,
    past: Vec<f32>,
    own: Vec<f32>,
}

impl Block {
    fn piece(&self, key: Key, kvh: usize) -> &[f32] {
        match key {
            Key::Past(t) => &self.past[((t - self.from) * k::KV_HEADS + kvh) * PIECE..][..PIECE],
            Key::Own(j) => &self.own[(j * k::KV_HEADS + kvh) * PIECE..][..PIECE],
        }
    }

    fn random(rng: &mut Rng, n: usize) -> Block {
        let from = n.saturating_sub(2048);
        let mut some = |m: usize, by: f32| (0..m).map(|_| to_bf(rng.bell() * by)).collect::<Vec<_>>();
        Block { n, q: some(QUERIES, 1.0), from, past: some((n - from) * k::KV_HEADS * PIECE, 1.0), own: some(OWN, 1.0) }
    }
}

/// The largest share of the limit over a block's outputs. `y`: FP32 `[16][32][128]`.
fn judge_b(b: &Block, y: &[f32]) -> Within {
    let all = spread(PLACES * HEADS, |at| {
        let (i, head) = (at / HEADS, at % HEADS);
        let q = &b.q[at * HD..][..HD];
        let keys = seen(b.n, i, Sound);
        // The score in powers of two, and the limit L of its eight steps.
        let scored: Vec<(f64, f64)> = keys.iter().map(|x| {
            let (mut sum, mut l) = (0f64, 0f64);
            for (q, k) in q.chunks_exact(16).zip(b.piece(*x, head / 4)[..HD].chunks_exact(16)) {
                let p: Vec<f64> = q.iter().zip(k).map(|(q, k)| *q as f64 * *k as f64).collect();
                l += 36.0 * sum.abs() + 14.0 * p.iter().map(|p| p.abs()).sum::<f64>();
                sum += p.iter().sum::<f64>();
            }
            (sum * std::f64::consts::LOG2_E / 128f64.sqrt(), 1.003 * U * l)
        }).collect();
        let most = scored.iter().map(|s| s.0).fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = scored.iter().map(|s| (s.0 - most).exp2()).sum();
        let groups = 66.0;      // groups of 32 keys at most: 65 of the ring, one of the block
        let mut j = Within::default();
        let w: Vec<f64> = scored.iter().map(|s| (s.0 - most).exp2() / total).collect();
        for d in 0..HD {
            let v = |x: &Key| b.piece(*x, head / 4)[HD + d] as f64;
            let a: f64 = keys.iter().zip(&w).map(|(x, w)| w * v(x)).sum();
            let (mut near, mut size, mut top) = (0f64, 0f64, 0f64);
            for ((x, w), (s, l)) in keys.iter().zip(&w).zip(&scored) {
                let rho = (-8f64).exp2() + 0.0885 * l + U * (2.1 * s.abs() + 0.7 * (s - most).abs() + 6.0 * groups + 190.0);
                near += w * rho * (v(x) - a).abs();
                size += w * v(x).abs();
                top = top.max(v(x).abs());
            }
            j.add(y[at * HD + d] as f64, a, 1.01 * near + U * size * (75.0 * groups + 164.0) + (-100f64).exp2() * top);
        }
        j
    });
    all.into_iter().fold(Within::default(), |mut a, b| { a.join(b); a })
}

/// The block with 1e30 in all keys, or in all values, of the ring's m-th oldest slot. The places 0 to m see that slot, the others do not.
fn swollen(b: &Block, m: usize, keys: bool) -> Block {
    let mut past = b.past.clone();
    let token = (b.n - 2047 + m - b.from) * k::KV_HEADS * PIECE;
    for piece in past[token..][..k::KV_HEADS * PIECE].chunks_exact_mut(PIECE) {
        piece[if keys { 0 } else { HD }..][..HD].fill(to_bf(1e30));
    }
    Block { n: b.n, q: b.q.clone(), from: b.from, past, own: b.own.clone() }
}

/// The places whose results differ in any bit.
fn moved(a: &[f32], b: &[f32]) -> Vec<usize> {
    assert!(a.len() == PLACES * Y && b.len() == a.len());
    (0..PLACES).filter(|i| (i * Y..(i + 1) * Y).any(|at| a[at].to_bits() != b[at].to_bits())).collect()
}

/// A slot that only some places see moves those places and no other. A mask that is off by one place does not pass.
#[test]
fn a_partly_seen_slot_moves_only_the_places_that_see_it() {
    let b = Block::random(&mut Rng(SEED + 2), 2100);
    let clean = [Sound, Window2049, Window2047].map(|f| emulated(&b, FACTOR, 0, f));
    for (m, keys) in [(0, false), (7, true), (14, false)] {
        let c = swollen(&b, m, keys);
        let [good, more, fewer] = [Sound, Window2049, Window2047].map(|f| emulated(&c, FACTOR, 0, f));
        let right: Vec<usize> = (0..=m).collect();
        let shown = [moved(&clean[0], &good), moved(&clean[1], &more), moved(&clean[2], &fewer)];
        println!("slot {m} from the oldest, 1e30 in its {}: places moved {shown:?}", if keys { "keys" } else { "values" });
        assert_eq!(shown[0], right);
        assert!(shown[1] == (0..=m + 1).collect::<Vec<_>>() && shown[2] == (0..m).collect::<Vec<_>>());
    }
}

/// The kernel's steps on the CPU, with plain sums in place of the tensor cores'. `factor` and `shift` are the faults of the numbers, `fault` that of the mask.
fn emulated(b: &Block, factor: f32, shift: usize, fault: Fault) -> Vec<f32> {
    spread(PLACES * HEADS, |at| {
        let (i, head) = (at / HEADS, at % HEADS);
        let q = &b.q[(i * HEADS + (head + shift) % HEADS) * HD..][..HD];
        let (mut m, mut l, mut o) = (f32::NEG_INFINITY, 0f32, vec![0f32; HD]);
        let (keys, from) = (seen(b.n, i, fault), |x: &Key| match x { Key::Past(t) => t / 32, Key::Own(_) => usize::MAX });
        for group in keys.chunk_by(|a, b| from(a) == from(b)) {
            let s: Vec<f32> = group.iter().map(|x| q.iter().zip(b.piece(*x, head / 4)).map(|(q, k)| q * k).sum::<f32>() * factor).collect();
            let mx = s.iter().copied().fold(m, f32::max);
            let f = if m == f32::NEG_INFINITY { 0.0 } else { (m - mx).exp2() };
            let p: Vec<f32> = s.iter().map(|s| to_bf((s - mx).exp2())).collect();
            l = l * f + p.iter().sum::<f32>();
            m = mx;
            for (d, o) in o.iter_mut().enumerate() {
                *o = *o * f + group.iter().zip(&p).map(|(x, p)| p * b.piece(*x, head / 4)[HD + d]).sum::<f32>();
            }
        }
        let r = 1.0 / l;
        o.iter().map(|o| o * r).collect::<Vec<_>>()
    }).concat()
}

const FACTOR: f32 = 0.127_517_43;

#[test]
fn gate_b_sees_faults() {
    let mut rng = Rng(SEED);
    for n in [0, 40, 2100] {
        let b = Block::random(&mut rng, n);
        let [good, scale, next] = [(FACTOR, 0), (FACTOR * 1.02, 0), (FACTOR, 1)].map(|(f, s)| judge_b(&b, &emulated(&b, f, s, Sound)));
        println!("gate B at {n}: {} of {} outside, largest {:.3}; scores 2 % too large {}, the next head's queries {}", good.outside, good.n, good.largest, scale.outside, next.outside);
        assert!(good.outside == 0 && good.largest > 0.0 && scale.outside > 0 && next.outside > good.n / 4);
    }
}

/// R's own numbers: the emulation passes on them too, so the limit suits them, and the next head's queries do not.
#[test]
#[ignore = "needs MUSE_DRAFT_KEYS; no GPU"]
fn gate_b_on_the_real_numbers() {
    for (name, b) in recorded() {
        let (good, next) = (judge_b(&b, &emulated(&b, FACTOR, 0, Sound)), judge_b(&b, &emulated(&b, FACTOR, 1, Sound)));
        println!("G10a A gate B on the processor, {name} at {}: {} of {} outside, largest {:.3}; the next head's queries {}", b.n, good.outside, good.n, good.largest, next.outside);
        assert!(good.outside == 0 && next.outside > good.n / 4);
    }
    println!("G10a A REAL NUMBERS RESULT: OK");
}

/// Files `NAME.n`, `NAME.q`, `NAME.past`, `NAME.own` of the folder MUSE_DRAFT_KEYS: n as text, the others BF16 bits.
fn recorded() -> Vec<(String, Block)> {
    let dir = var("MUSE_DRAFT_KEYS");
    let read = |name: String| std::fs::read(format!("{dir}/{name}")).unwrap_or_else(|e| panic!("{dir}/{name}: {e}"));
    let values = |name: String| read(name).chunks_exact(2).map(|b| bf16_to_f32(u16::from_le_bytes(b.try_into().unwrap()))).collect::<Vec<_>>();
    let list = String::from_utf8(read("names".into())).unwrap();
    let all: Vec<_> = list.split_whitespace().map(|name| {
        let n: usize = String::from_utf8(read(format!("{name}.n"))).unwrap().trim().parse().unwrap();
        let b = Block { n, q: values(format!("{name}.q")), from: n.saturating_sub(2047), past: values(format!("{name}.past")), own: values(format!("{name}.own")) };
        assert!(b.q.len() == QUERIES && b.own.len() == OWN && b.past.len() == (n - b.from) * k::KV_HEADS * PIECE, "{name}");
        (name.to_string(), b)
    }).collect();
    assert!(all.len() >= 3, "{} blocks", all.len());
    all
}

// ---- the kernel

/// The rings of 8 lanes on the GPU, or in host memory when the processor stands in for the kernel. Every slot that a test does not write holds NaN.
struct Rings {
    at: Result<DeviceBuffer<u16>, std::cell::RefCell<Vec<u16>>>,
}

const NAN_BLOCK: [u16; PIECE] = [NAN16; PIECE];

impl Rings {
    fn new(g: Option<&Gpu>) -> Self {
        let v = vec![NAN16; k::LANES * k::LANE];
        Rings { at: match g { Some(g) => Ok(upload(&g.ctx, &v)), Option::None => Err(v.into()) } }
    }
    /// Writes a lane's layer: `piece(kvh, slot)` gives a token's key and value.
    fn layer(&self, lane: usize, layer: usize, piece: impl Fn(usize, usize) -> [u16; PIECE] + Sync) {
        let v = spread(k::KV_HEADS, |h| (0..k::RING).flat_map(|s| piece(h, s)).collect::<Vec<_>>()).concat();
        let at = lane * k::LANE + layer * (k::LANE / k::LAYERS);
        assert!(v.len() == k::LANE / k::LAYERS && at + v.len() <= k::LANES * k::LANE);
        let ring = match &self.at {
            Ok(ring) => ring.device_ptr(),
            Err(ring) => return ring.borrow_mut()[at..][..v.len()].copy_from_slice(&v),
        };
        // SAFETY: the range lies inside the buffer, whose context is bound to this thread since it was made. The second call waits for the copy.
        let r = unsafe { [sys::cuMemcpyHtoD_v2(ring + 2 * at as u64, v.as_ptr().cast(), 2 * v.len()), sys::cuStreamSynchronize(std::ptr::null_mut())] };
        assert!(r.iter().all(|r| *r == sys::CUresult::CUDA_SUCCESS), "{r:?}");
    }
}

/// Both forms of the kernel for the blocks of `list`, {lane, n}: FP32 and BF16, `[blocks x 16][4096]`. Without a GPU the emulation reads the ring's
/// slots in the kernel's place: that rehearses the test, not the kernel.
fn attend(g: Option<&Gpu>, rings: &Rings, layer: usize, list: &[[usize; 2]], q: &[u16], own: &[u16], late: bool) -> (Vec<f32>, Vec<u16>) {
    let Some(g) = g else {
        let Err(ring) = &rings.at else { unreachable!() };
        let ring = ring.borrow();
        let y: Vec<f32> = list.iter().enumerate().flat_map(|(i, [lane, n])| {
            let from = n.saturating_sub(2047);
            let past = (from..*n).flat_map(|t| (0..k::KV_HEADS).flat_map(move |h| {
                let at = lane * k::LANE + layer * (k::LANE / k::LAYERS) + (h * k::RING + t % k::RING) * PIECE;
                at..at + PIECE
            })).map(|at| bf16_to_f32(ring[at])).collect();
            emulated(&Block { n: *n, q: bf16s(&q[i * QUERIES..][..QUERIES]), from, past, own: bf16s(&own[i * OWN..][..OWN]) }, FACTOR, 0, Sound)
        }).collect();
        let bits = y.iter().map(|x| f32_to_bf16(*x)).collect();
        return (y, bits);
    };
    let (rows, ld) = (list.len() * PLACES, Y + 16);
    let lanes = upload(&g.ctx, &list.iter().flat_map(|[lane, n]| [*lane as i32, *n as i32, 0, 0]).collect::<Vec<_>>());
    let (right, own) = (upload(&g.ctx, &words16(q)), upload(&g.ctx, own));
    let (y, x) = (Out::new(g, rows * ld, 0x7fc1u16), Out::new(g, rows * ld, 7e7f32));
    for (name, to) in [(k::ATTEND_EXIT, x.ptr()), (k::ATTEND, y.ptr())] {
        let from = if late { upload(&g.ctx, &vec![0x3f80_3f00u32; right.len()]) } else { upload(&g.ctx, &words16(q)) };
        if late {
            g.arrives_late(&from, &right);
        }
        let (qp, op, rp, l, dp, ldy) = (from.device_ptr(), own.device_ptr(), rings.at.as_ref().ok().unwrap().device_ptr(), layer as i32, lanes.device_ptr(), ld as i32);
        g.launch(name, (list.len() as u32, k::KV_HEADS as u32), k::ATTEND_THREADS, ATTEND_SMEM_BYTES, late, &mut args![qp, op, rp, l, dp, to, ldy]);
        g.done();
    }
    (narrow(&x.read(), Y, ld, 7e7), narrow(&y.read(), Y, ld, 0x7fc1))
}

/// Position in a slot of a session with n tokens; none where the slot was never written or no place of a block at n sees it.
fn in_slot(n: usize, slot: usize) -> Option<usize> {
    let t = if slot < n % k::RING { n / k::RING * k::RING + slot } else { (n / k::RING * k::RING + slot).checked_sub(k::RING)? };
    (t + k::RING > n).then_some(t)
}

#[test]
#[ignore = "launches kernels: only inside a take. Needs MUSE_DRAFT_KEYS"]
fn the_kernel() {
    let g = Gpu::new();
    println!();
    g.late_control();
    judge(Some(&g));
}

#[test]
#[ignore = "needs MUSE_DRAFT_KEYS; no GPU"]
fn the_judgement_without_a_gpu() {
    let t = std::time::Instant::now();
    println!("\nREHEARSAL: the CPU stands in for the kernel");
    judge(Option::None);
    println!("REHEARSAL: {:.0} s", t.elapsed().as_secs_f32());
}

fn judge(g: Option<&Gpu>) {
    let rings = Rings::new(g);
    let bits = |v: &[f32]| v.iter().map(|x| f32_to_bf16(*x)).collect::<Vec<_>>();
    let whole = |v: i32| f32_to_bf16(v as f32);

    // Gate A: q = 0. Two blocks of different lanes in one launch, each lane's neighbour with another text.
    let (mut runs, mut slot_hidden) = (0, 0);
    let zeros = vec![0u16; 2 * QUERIES];
    for (c, n) in STARTS.into_iter().enumerate() {
        let layer = c % k::LAYERS;
        let list = [[2usize, n], [5, STARTS[(c + 5) % STARTS.len()]]];
        for pattern in 1..=3 {
            let content = move |l: usize, y: usize, h: usize, t: usize, d: usize| mark(pattern, l, y, h, t, d);
            for [lane, n] in list {
                rings.layer(lane, layer, |h, s| in_slot(n, s).map_or(NAN_BLOCK, |t| std::array::from_fn(|i| if i < HD { 0x3f80 } else { whole(content(lane, layer, h, t, i - HD)) })));
                slot_hidden += (0..k::RING).filter(|s| in_slot(n, *s).is_none()).count();
            }
            let own: Vec<u16> = list.iter().flat_map(|[lane, n]| (0..PLACES).flat_map(move |j| (0..k::KV_HEADS).flat_map(move |h| (0..PIECE).map(move |i| if i < HD { 0x3f80 } else { whole(content(*lane, layer, h, n + j, i - HD)) })))).collect();
            let want = list.map(|[lane, n]| exact(lane, layer, n, Option::None, &content, Sound)).concat();
            let (x, y) = attend(g, &rings, layer, &list, &zeros, &own, false);
            let (wrong, form) = (differ(&y, &want), differ(&bits(&x), &y));
            assert_eq!((wrong, form), (0, 0), "gate A, pattern {pattern}, blocks at {list:?}");
            runs += 1;
        }
    }
    println!("G10a A gate A: 0 values differ in {runs} runs of two blocks; {slot_hidden} slots held NaN");

    // Gate A2: every query is 3, the needle's key is 3, all other keys are 0.
    let (threes, mut count) = (vec![0x4040u16; QUERIES], 0);
    for (c, n) in STARTS.into_iter().enumerate() {
        let (lane, layer) = (c % k::LANES, (c + 2) % k::LAYERS);
        for needle in needles(n) {
            let key = |x: Key| if x == needle { 0x4040 } else { 0 };
            rings.layer(lane, layer, |h, s| in_slot(n, s).map_or(NAN_BLOCK, |t| std::array::from_fn(|i| if i < HD { key(Key::Past(t)) } else { whole(digits(lane, layer, h, t, i - HD)) })));
            let own: Vec<u16> = (0..PLACES).flat_map(|j| (0..k::KV_HEADS).flat_map(move |h| (0..PIECE).map(move |i| if i < HD { key(Key::Own(j)) } else { whole(digits(lane, layer, h, n + j, i - HD)) }))).collect();
            let (_, y) = attend(g, &rings, layer, &[[lane, n]], &threes, &own, false);
            assert_eq!(differ(&y, &exact(lane, layer, n, Some(needle), &digits, Sound)), 0, "gate A2, block at {n}, needle {needle:?}");
            count += 1;
        }
    }
    println!("G10a A gate A2: 0 values differ with {count} needles");

    // Slots that only some places see: 1e30 in one of them moves the places that see it, and leaves every bit of the others.
    let mut slots = 0;
    for n in [2047, 2100, 5000] {
        let b = Block::random(&mut Rng(SEED + 3 + n as u64), n);
        let run = |b: &Block| {
            put(&rings, 3, 4, b);
            attend(g, &rings, 4, &[[3, n]], &bits(&b.q), &bits(&b.own), false)
        };
        let (x, y) = run(&b);
        for m in 0..PLACES - 1 {
            for keys in [false, true] {
                let (x2, y2) = run(&swollen(&b, m, keys));
                let right: Vec<usize> = (0..=m).collect();
                assert_eq!(moved(&x, &x2), right, "block at {n}, slot {m} from the oldest, keys {keys}");
                assert_eq!(moved(&bf16s(&y), &bf16s(&y2)), right, "BF16, block at {n}, slot {m} from the oldest, keys {keys}");
                slots += 1;
            }
        }
    }
    println!("G10a A partly seen slots: in {slots} runs only the places that see the slot moved");

    // Gate B: R's numbers, and random ones where the ring has gone round. Then 1 to 8 blocks together, in time and late: the bits of a block alone.
    let mut rng = Rng(SEED + 1);
    let mut blocks = recorded();
    for n in [0, 1, 2047, 2100, 5000, 262_128] {
        blocks.push((format!("random numbers {n}"), Block::random(&mut rng, n)));
    }
    let (mut alone, mut ask) = (Vec::new(), Vec::new());
    for (i, (name, b)) in blocks.iter().enumerate() {
        let (lane, layer) = (i % k::LANES, 1);
        put(&rings, lane, layer, b);
        let (x, y) = attend(g, &rings, layer, &[[lane, b.n]], &bits(&b.q), &bits(&b.own), false);
        let (j, e, form) = (judge_b(b, &x), judge_b(b, &emulated(b, FACTOR, 0, Sound)), differ(&bits(&x), &y));
        println!("G10a A gate B, {name} at {}: {} of {} outside, largest {:.3} of the limit; emulation {:.3}", b.n, j.outside, j.n, j.largest, e.largest);
        // Take 5b2's rule: within the limit, but far above what the same steps give on the processor.
        if j.largest > 0.5 && j.largest > e.largest + 0.05 {
            ask.push(format!("{name} {:.3} beside {:.3}", j.largest, e.largest));
        }
        assert!(j.outside == 0 && form == 0 && j.largest > 0.0);
        let turned: Vec<f32> = b.q.chunks_exact(HEADS * HD).flat_map(|p| [&p[HD..], &p[..HD]].concat()).collect();
        let shown = judge_b(b, &attend(g, &rings, layer, &[[lane, b.n]], &bits(&turned), &bits(&b.own), false).0).outside;
        assert!(shown > j.n / 8, "{name}: the next head's queries show in {shown} values only");
        alone.push(y);
    }
    let last = blocks.len() - k::LANES;
    for (i, (_, b)) in blocks[last..].iter().enumerate() {
        put(&rings, i, 1, b);
    }
    for count in 1..=k::LANES {
        for late in [false, true] {
            let of = |f: &dyn Fn(&Block) -> Vec<u16>| blocks[last..last + count].iter().flat_map(|(_, b)| f(b)).collect::<Vec<_>>();
            let list: Vec<[usize; 2]> = (0..count).map(|i| [i, blocks[last + i].1.n]).collect();
            let (_, y) = attend(g, &rings, 1, &list, &of(&|b| bits(&b.q)), &of(&|b| bits(&b.own)), late);
            assert_eq!(differ(&y, &alone[last..last + count].concat()), 0, "{count} blocks together, late {late}");
        }
    }
    println!("G10a A equal bits for 1 to 8 blocks together, in time and with a late input");
    if let Some(g) = g {
        g.late_report();
    }
    println!("G10a ATTENTION RESULT: {}", if ask.is_empty() { "PASS".into() } else { format!("ASK: {}", ask.join(", ")) });
}

/// A block's past into a lane's ring; NaN in every slot that no place of the block sees.
fn put(rings: &Rings, lane: usize, layer: usize, b: &Block) {
    rings.layer(lane, layer, |h, s| in_slot(b.n, s).map_or(NAN_BLOCK, |t| {
        let p = b.piece(Key::Past(t), h);
        std::array::from_fn(|i| f32_to_bf16(p[i]))
    }));
}
