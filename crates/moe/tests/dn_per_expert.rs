//! Option B: `moe_pf_gu_e` / `moe_pf_dn_e` (one down-projection activation scale per expert) against
//! `moe_pf_gu` / `moe_pf_dn` of the same fatbin, byte for byte.
//!
//! - (a) uniform: every expert's scale equals the scalar's, so the per-expert kernels must write exactly the
//!   scalar kernels' bytes (hq, hs and y).
//! - (b) 50x spread: expert e gets level e % 8 of eight scales spanning 50x. For the members of one level, the
//!   reference is the scalar kernel run with that level's scale: gate-up on the same quantised rows, and down
//!   on the per-expert kernel's own h. Every member's hq, hs and y rows must match it exactly. The test also
//!   asserts that the spread changes hs, which shows the kernels read the array.
//!
//! The inputs are synthetic: no checkpoint and no oracle fatbin. Sizes follow this build's model (the dgx_moe
//! constants), so the test runs under both DGX_MODEL builds. It launches CUDA, so it is ignored by default.

use std::ffi::CStr;
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Function, LaunchConfig, Module, Stream, args};
use dgx_moe::{EXPERT_BYTES, HIDDEN, INTER, NUM_EXPERTS, TOP_K};

// Launch constants of crates/moe/src/prefill.rs (private there).
const NEXP: usize = NUM_EXPERTS;
const ROWS_PER_BLOCK: usize = 256;
const PLAN_WORDS: usize = 4 + 4 * NEXP + NEXP + 1;
const GEMM_SMEM: u32 = 3 * (8 * 144 * 16 + 128 * 80 + 128 * 8);
const GEMM_BLOCKS: u32 = 48;
/// One NVFP4 T4 tile: 2048 bytes of E2M1 codes, then 256 bytes of E4M3 block scales.
const T4_BYTES: usize = 144 * 16;
const T4_CODE_BYTES: usize = 128 * 16;
/// Experts the synthetic routing draws from (the weight buffer holds this many).
const POOL: usize = 40;
/// Distinct per-expert scales in case (b); expert e has level e % LEVELS.
const LEVELS: usize = 8;
const SPREAD: f32 = 50.0;

const IN_GU: f32 = 1.5e-3;
const IN_DN: f32 = 4e-3;
const SENT_REF: u8 = 0xA5;
const SENT_NEW: u8 = 0x5A;

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// A finite BF16 pattern with random sign and mantissa and an exponent field in lo..=hi.
    fn bf16(&mut self, lo: u16, hi: u16) -> u16 {
        let r = self.next_u64();
        let e = lo + (r % (hi - lo + 1) as u64) as u16;
        (((r >> 32) as u16) & 0x8000) | (e << 7) | (((r >> 40) as u16) & 0x7F)
    }
}

/// Activation rows: typical values, with outliers (|x| up to 65504) in every fourth row.
fn x_rows(rows: usize, seed: u64) -> Vec<u16> {
    let mut rng = Rng(seed);
    (0..rows * HIDDEN)
        .map(|i| if (i / HIDDEN) % 4 == 1 && rng.below(64) == 0 { rng.bf16(135, 142) } else { rng.bf16(116, 128) })
        .collect()
}

/// `POOL` experts of random T4 tiles: random E2M1 codes, E4M3 block scales in 0x30..=0x3F (0.5 .. 1.875).
fn expert_weights(seed: u64) -> Vec<u8> {
    let mut rng = Rng(seed);
    let mut w = vec![0u8; POOL * EXPERT_BYTES];
    for tile in w.chunks_exact_mut(T4_BYTES) {
        for c in tile[..T4_CODE_BYTES].chunks_exact_mut(8) {
            c.copy_from_slice(&rng.next_u64().to_le_bytes());
        }
        for b in tile[T4_CODE_BYTES..].iter_mut() {
            *b = 0x30 + rng.below(16) as u8;
        }
    }
    w
}

/// weight_scale_2 per expert: gate, up, down.
fn expert_scale2(seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    (0..POOL * 3).map(|_| 0.005 + 0.025 * rng.unit()).collect()
}

/// Top-k lists: TOP_K distinct experts per row from 0..POOL (moe_pf_place requires distinct ids per row).
fn topk_ids(rows: usize, seed: u64) -> Vec<i32> {
    let mut rng = Rng(seed);
    let mut ids = Vec::with_capacity(rows * TOP_K);
    for _ in 0..rows {
        let mut p: Vec<i32> = (0..POOL as i32).collect();
        for k in 0..TOP_K {
            let j = k + rng.below((POOL - k) as u64) as usize;
            p.swap(k, j);
        }
        ids.extend_from_slice(&p[..TOP_K]);
    }
    ids
}

/// Case (b)'s scale of `level`: IN_DN x SPREAD^(level / (LEVELS - 1)), so level 0 is IN_DN and the last is 50x.
fn level_scale(level: usize) -> f32 {
    IN_DN * SPREAD.powf(level as f32 / (LEVELS - 1) as f32)
}

struct Env {
    ctx: Arc<Context>,
    stream: Stream,
    row_scale: Function,
    quant_x: Function,
    count: Function,
    scan: Function,
    place: Function,
    gu: Function,
    dn: Function,
    gu_e: Function,
    dn_e: Function,
    _module: Arc<Module>,
}

fn setup() -> Env {
    let ctx = Context::new(0).unwrap();
    let m = Module::load(&ctx, dgx_kernels::under_test().image()).unwrap();
    let f = |n: &CStr| m.function(n).unwrap_or_else(|e| panic!("{n:?}: {e}"));
    let env = Env {
        stream: Stream::new(&ctx).unwrap(),
        row_scale: f(c"moe_pf_row_scale"),
        quant_x: f(c"moe_pf_quant_x"),
        count: f(c"moe_pf_count"),
        scan: f(c"moe_pf_scan"),
        place: f(c"moe_pf_place"),
        gu: f(c"moe_pf_gu"),
        dn: f(c"moe_pf_dn"),
        gu_e: f(c"moe_pf_gu_e"),
        dn_e: f(c"moe_pf_dn_e"),
        ctx,
        _module: m.clone(),
    };
    for k in [&env.gu, &env.dn, &env.gu_e, &env.dn_e] {
        k.set_max_dynamic_shared_mem(GEMM_SMEM).unwrap();
    }
    env
}

fn upload<T: Copy>(ctx: &Arc<Context>, v: &[T]) -> DeviceBuffer<T> {
    let mut d = DeviceBuffer::alloc(ctx, v.len()).unwrap();
    d.copy_from_host(v).unwrap();
    d
}

fn gemm_cfg(pdl: bool) -> LaunchConfig {
    LaunchConfig { grid: (GEMM_BLOCKS, 1, 1), block: (512, 1, 1), shared_mem_bytes: GEMM_SMEM, pdl }
}

/// The down projection's activation scale: one per layer, or a device array of NEXP.
#[derive(Clone, Copy)]
enum Dn {
    Scalar(f32),
    PerExpert(u64),
}

/// The quantised rows, row scales and plan of one row count, built once with the crate's kernels.
struct Inputs {
    rows: usize,
    members: usize,
    /// The expert of each member, from the plan.
    expert: Vec<usize>,
    _x: DeviceBuffer<u16>,
    ri: DeviceBuffer<f32>,
    xq: DeviceBuffer<u8>,
    xs: DeviceBuffer<u8>,
    _ids: DeviceBuffer<i32>,
    _bc: DeviceBuffer<i32>,
    _bb: DeviceBuffer<i32>,
    plan: DeviceBuffer<i32>,
    member_row: DeviceBuffer<i32>,
    _member_rank: DeviceBuffer<i32>,
    _pos_of: DeviceBuffer<i32>,
    w: DeviceBuffer<u8>,
    s2: DeviceBuffer<f32>,
}

fn inputs(env: &Env, rows: usize, seed: u64) -> Inputs {
    let ctx = &env.ctx;
    let nblk = rows.div_ceil(ROWS_PER_BLOCK);
    let members = rows * TOP_K;
    let p = Inputs {
        rows,
        members,
        expert: Vec::new(),
        _x: upload(ctx, &x_rows(rows, seed)),
        ri: DeviceBuffer::alloc(ctx, rows).unwrap(),
        xq: DeviceBuffer::alloc(ctx, rows * HIDDEN / 2).unwrap(),
        xs: DeviceBuffer::alloc(ctx, rows * HIDDEN / 16).unwrap(),
        _ids: upload(ctx, &topk_ids(rows, seed ^ 0x1D5)),
        _bc: DeviceBuffer::alloc(ctx, nblk * NEXP).unwrap(),
        _bb: DeviceBuffer::alloc(ctx, nblk * NEXP).unwrap(),
        plan: DeviceBuffer::alloc(ctx, PLAN_WORDS).unwrap(),
        member_row: DeviceBuffer::alloc(ctx, members).unwrap(),
        _member_rank: DeviceBuffer::alloc(ctx, members).unwrap(),
        _pos_of: DeviceBuffer::alloc(ctx, members).unwrap(),
        w: upload(ctx, &expert_weights(0xE0E0_0001)),
        s2: upload(ctx, &expert_scale2(0xE0E0_0002)),
    };
    let (rows_i, nblk_i, in_gu) = (rows as i32, nblk as i32, IN_GU);
    let (x, ri, xq, xs) = (p._x.device_ptr(), p.ri.device_ptr(), p.xq.device_ptr(), p.xs.device_ptr());
    let (idp, bc, bb, pp) = (p._ids.device_ptr(), p._bc.device_ptr(), p._bb.device_ptr(), p.plan.device_ptr());
    let (mr, mk, po) = (p.member_row.device_ptr(), p._member_rank.device_ptr(), p._pos_of.device_ptr());
    let nb = nblk as u32;
    // SAFETY: argument lists as in Prefill::plan, launch_row_scale and experts (crates/moe/src/prefill.rs);
    // every buffer outlives the synchronise below.
    unsafe {
        let s = &env.stream;
        s.launch(&env.count, &LaunchConfig::linear(nb, 256), &mut args![idp, rows_i, bc]).unwrap();
        s.launch(&env.scan, &LaunchConfig::linear(1, NEXP as u32), &mut args![bc, nblk_i, pp, bb]).unwrap();
        s.launch(&env.place, &LaunchConfig::linear(nb, 256), &mut args![idp, rows_i, bb, mr, mk, po]).unwrap();
        s.launch(&env.row_scale, &LaunchConfig::linear(rows as u32, 256), &mut args![x, rows_i, in_gu, ri]).unwrap();
        let q = LaunchConfig::linear(((rows * HIDDEN / 16).div_ceil(256) as u32).min(48 * 16), 256);
        s.launch(&env.quant_x, &q, &mut args![x, rows_i, in_gu, ri, xq, xs]).unwrap();
    }
    env.stream.synchronize().unwrap();
    let plan = p.plan.to_vec().unwrap();
    Inputs { expert: member_experts(&plan, members), ..p }
}

/// The expert of each member: item i of the plan holds members item_start[i] .. + item_count[i].
fn member_experts(plan: &[i32], members: usize) -> Vec<usize> {
    let n = plan[0] as usize;
    let (ie, is, ic) = (&plan[4..4 + NEXP], &plan[4 + NEXP..4 + 2 * NEXP], &plan[4 + 2 * NEXP..4 + 3 * NEXP]);
    let mut out = vec![usize::MAX; members];
    for i in 0..n {
        for m in is[i] as usize..(is[i] + ic[i]) as usize {
            assert_eq!(out[m], usize::MAX, "member {m} is in two plan items");
            out[m] = ie[i] as usize;
        }
    }
    assert!(out.iter().all(|&e| e < POOL), "every member belongs to one pool expert");
    out
}

/// h (gate-up output, NVFP4 codes and E4M3 block scales) and y (down partials, BF16) of every member.
struct Out {
    hq: DeviceBuffer<u8>,
    hs: DeviceBuffer<u8>,
    y: DeviceBuffer<u16>,
}

impl Out {
    fn new(ctx: &Arc<Context>, members: usize) -> Self {
        Self {
            hq: DeviceBuffer::alloc(ctx, members * INTER / 2).unwrap(),
            hs: DeviceBuffer::alloc(ctx, members * INTER / 16).unwrap(),
            y: DeviceBuffer::alloc(ctx, members * HIDDEN).unwrap(),
        }
    }

    fn fill(&mut self, b: u8) {
        self.hq.memset_u8(b).unwrap();
        self.hs.memset_u8(b).unwrap();
        self.y.memset_u8(b).unwrap();
    }

    fn host(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let y: Vec<u8> = self.y.to_vec().unwrap().iter().flat_map(|v| v.to_le_bytes()).collect();
        (self.hq.to_vec().unwrap(), self.hs.to_vec().unwrap(), y)
    }
}

/// Gate-up of `inp` into `o` (scalar or per-expert down scale). Synchronises.
fn launch_gu(env: &Env, inp: &Inputs, dn: Dn, pdl: bool, o: &Out) {
    let (xq, xs, pp, mr) = (inp.xq.device_ptr(), inp.xs.device_ptr(), inp.plan.device_ptr(), inp.member_row.device_ptr());
    let (we, s2, ri, in_gu) = (inp.w.device_ptr(), inp.s2.device_ptr(), inp.ri.device_ptr(), IN_GU);
    let (hq, hs, xq2, xs2) = (o.hq.device_ptr(), o.hs.device_ptr(), 0u64, 0u64);
    // SAFETY: (xq, xs, plan, member_row, wexp, s2, in_gu, in_dn or in_dn_e, hq, hs, row_in, xq2, xs2) as in
    // Prefill::experts; every buffer outlives the synchronise below.
    let r = unsafe {
        match dn {
            Dn::Scalar(v) => env.stream.launch(&env.gu, &gemm_cfg(pdl), &mut args![xq, xs, pp, mr, we, s2, in_gu, v, hq, hs, ri, xq2, xs2]),
            Dn::PerExpert(p) => env.stream.launch(&env.gu_e, &gemm_cfg(pdl), &mut args![xq, xs, pp, mr, we, s2, in_gu, p, hq, hs, ri, xq2, xs2]),
        }
    };
    r.unwrap();
    env.stream.synchronize().unwrap();
}

/// Down of h in `h` into `o.y`. Synchronises.
fn launch_dn(env: &Env, inp: &Inputs, dn: Dn, pdl: bool, h: &Out, o: &Out) {
    let (pp, we, s2) = (inp.plan.device_ptr(), inp.w.device_ptr(), inp.s2.device_ptr());
    let (hq, hs, y) = (h.hq.device_ptr(), h.hs.device_ptr(), o.y.device_ptr());
    // SAFETY: (hq, hs, plan, wexp, s2, in_dn or in_dn_e, y) as in Prefill::experts; synchronised below.
    let r = unsafe {
        match dn {
            Dn::Scalar(v) => env.stream.launch(&env.dn, &gemm_cfg(pdl), &mut args![hq, hs, pp, we, s2, v, y]),
            Dn::PerExpert(p) => env.stream.launch(&env.dn_e, &gemm_cfg(pdl), &mut args![hq, hs, pp, we, s2, p, y]),
        }
    };
    r.unwrap();
    env.stream.synchronize().unwrap();
}

#[derive(Default)]
struct Tally {
    bytes: u64,
    differing: u64,
    notes: Vec<String>,
}

impl Tally {
    fn cmp(&mut self, label: &str, a: &[u8], b: &[u8]) {
        assert_eq!(a.len(), b.len(), "{label}: lengths");
        self.bytes += a.len() as u64;
        let d = a.iter().zip(b).filter(|(x, y)| x != y).count() as u64;
        if d > 0 {
            self.differing += d;
            if self.notes.len() < 20 {
                self.notes.push(format!("{label}: {d} of {} bytes differ", a.len()));
            }
        }
    }

    fn finish(&self, test: &str) {
        for n in &self.notes {
            eprintln!("{n}");
        }
        eprintln!("{test}: {} bytes compared, {} differ", self.bytes, self.differing);
        assert_eq!(self.differing, 0, "{test}: the per-expert kernels differ from the reference");
    }
}

/// Bytes of member m's row in a [members][w] byte buffer.
fn row(b: &[u8], m: usize, w: usize) -> &[u8] {
    &b[m * w..(m + 1) * w]
}

const ROW_COUNTS: [(usize, u64); 4] = [(1, 0xB0_0001), (3, 0xB0_0002), (130, 0xB0_0003), (1024, 0xB0_0004)];

#[test]
#[ignore = "launches CUDA: run under the GPU lock (a take)"]
fn uniform_array_matches_scalar() {
    let env = setup();
    let mut t = Tally::default();
    let dn_e = upload(&env.ctx, &[IN_DN; NEXP]);
    for (rows, seed) in ROW_COUNTS {
        let inp = inputs(&env, rows, seed);
        let (mut a, mut b) = (Out::new(&env.ctx, inp.members), Out::new(&env.ctx, inp.members));
        for pdl in [false, true] {
            let label = format!("(a) R={rows} pdl={pdl}");
            a.fill(SENT_REF);
            b.fill(SENT_NEW);
            launch_gu(&env, &inp, Dn::Scalar(IN_DN), pdl, &a);
            launch_gu(&env, &inp, Dn::PerExpert(dn_e.device_ptr()), pdl, &b);
            // Down from the same h (the scalar run's), so a y difference points at the down kernel.
            launch_dn(&env, &inp, Dn::Scalar(IN_DN), pdl, &a, &a);
            launch_dn(&env, &inp, Dn::PerExpert(dn_e.device_ptr()), pdl, &a, &b);
            let ((aq, as_, ay), (bq, bs, by)) = (a.host(), b.host());
            t.cmp(&format!("{label} hq"), &aq, &bq);
            t.cmp(&format!("{label} hs"), &as_, &bs);
            t.cmp(&format!("{label} y"), &ay, &by);
        }
        eprintln!("(a) R={} members {}: done", inp.rows, inp.members);
    }
    t.finish("option B (a) uniform array vs scalar");
}

#[test]
#[ignore = "launches CUDA: run under the GPU lock (a take)"]
fn spread_matches_scalar_per_level() {
    let env = setup();
    let mut t = Tally::default();
    let scales: Vec<f32> = (0..NEXP).map(|e| level_scale(e % LEVELS)).collect();
    let (lo, hi) = scales.iter().fold((f32::INFINITY, 0f32), |(a, b), &x| (a.min(x), b.max(x)));
    eprintln!("(b) {LEVELS} levels, {lo:e} .. {hi:e} ({:.1}x)", hi / lo);
    let dn_e = upload(&env.ctx, &scales);
    let (hqw, hsw, yw) = (INTER / 2, INTER / 16, 2 * HIDDEN);
    for (rows, seed) in ROW_COUNTS {
        let inp = inputs(&env, rows, seed);
        let (mut e, mut s, mut u) = (Out::new(&env.ctx, inp.members), Out::new(&env.ctx, inp.members), Out::new(&env.ctx, inp.members));
        for pdl in [false, true] {
            e.fill(SENT_NEW);
            launch_gu(&env, &inp, Dn::PerExpert(dn_e.device_ptr()), pdl, &e);
            launch_dn(&env, &inp, Dn::PerExpert(dn_e.device_ptr()), pdl, &e, &e);
            let (eq, es, ey) = e.host();
            // The uniform run at level 0's scale: members of levels above 0 must get different block scales.
            u.fill(SENT_REF);
            launch_gu(&env, &inp, Dn::Scalar(level_scale(0)), pdl, &u);
            let (_, us, _) = u.host();
            let mut covered = vec![false; inp.members];
            let mut per_level = [0usize; LEVELS];
            let mut moved = 0usize;
            for level in 0..LEVELS {
                let v = level_scale(level);
                s.fill(SENT_REF);
                launch_gu(&env, &inp, Dn::Scalar(v), pdl, &s);
                launch_dn(&env, &inp, Dn::Scalar(v), pdl, &e, &s);
                let (sq, ss, sy) = s.host();
                for m in (0..inp.members).filter(|&m| inp.expert[m] % LEVELS == level) {
                    let label = format!("(b) R={rows} pdl={pdl} level {level} member {m} expert {}", inp.expert[m]);
                    t.cmp(&format!("{label} hq"), row(&sq, m, hqw), row(&eq, m, hqw));
                    t.cmp(&format!("{label} hs"), row(&ss, m, hsw), row(&es, m, hsw));
                    t.cmp(&format!("{label} y"), row(&sy, m, yw), row(&ey, m, yw));
                    covered[m] = true;
                    per_level[level] += 1;
                    if level > 0 && row(&us, m, hsw) != row(&es, m, hsw) {
                        moved += 1;
                    }
                }
            }
            assert!(covered.iter().all(|&c| c), "(b) R={rows}: every member is checked");
            let above0 = inp.members - per_level[0];
            eprintln!("(b) R={rows} pdl={pdl}: members per level {per_level:?}; hs moved on {moved} of {above0} members above level 0");
            if above0 > 0 {
                assert!(moved > 0, "(b) R={rows}: the 50x spread left every hs row unchanged; the array is not read");
            }
        }
    }
    t.finish("option B (b) 50x spread vs scalar per level");
}
