//! Copy drafts: each lane's token history and n-gram copy index on the
//! device, and the lookup that proposes a copied continuation as drafts
//! (kernels/copy.cu; layout and rules in kernels/copy.cuh). [`CpuCopyIndex`] is
//! the CPU reference of the same rules: the device must match it exactly.
//!
//! An index of history length n holds every end position e in [K, n]; e keys
//! the K-gram `hist[e-K..e)` and names its continuation `hist[e..)`. A bucket
//! keeps the [`COPY_WAYS`] largest positions inserted into it, sorted
//! descending, so it depends on the token sequence only, not on insert order.
//! A proposal at length n takes, among the bucket's positions p < n whose
//! K-gram equals the last K tokens, the longest backward match (capped at
//! [`COPY_MAX_MATCH`]), then the latest p, and offers `min(width, n - p)`
//! tokens from p when that is at least `c_min`.
//!
//! Memory per lane: the history (4 B x ctx_max) and the table (32 B x
//! 2^nb_log2). At 262,144 tokens and 2^19 buckets: 1 MiB + 16 MiB = 17 MiB,
//! 102 MiB for 6 lanes; plus 1 MiB of pinned staging per lane for prompt
//! uploads. A 262K-token prompt fills about 7% of the 3.67M slots.
use std::sync::Arc;

use dgx_gpu::{Context, DeviceBuffer, Event, Function, HostBuffer, LaunchConfig, Module, Stream, args, sys, sys::CUdeviceptr};
use dgx_kernels::names;

use crate::{Error, Result};

/// Positions a bucket keeps (kernels/copy.cuh COPY_WAYS).
pub const COPY_WAYS: usize = 7;
/// u32 words per bucket: the positions, then an insert counter.
pub const COPY_BUCKET_WORDS: usize = 8;
/// Longest match key K.
pub const COPY_MAX_K: usize = 32;
/// Longest continuation a proposal offers; `out_tok` rows are this wide.
pub const COPY_MAX_W: usize = 32;
/// A candidate's match is extended backward to at most this many tokens.
pub const COPY_MAX_MATCH: u32 = 32;
/// Most lanes a [`CopyIndex`] takes: the round's sequences (dgx_spec::round::MAX_SEQ, kernels/round.cu RND_MAX_SEQ).
/// Device memory grows by [`CopyConfig::device_bytes`] per lane (17 MiB at 262,144 tokens and 2^19 buckets).
pub const COPY_MAX_LANES: usize = dgx_spec::round::MAX_SEQ;
/// The default shortest continuation a proposal offers (`DGX_COPY_C_MIN` overrides it).
pub const COPY_C_MIN: u32 = 2;
/// The default most lanes copy drafts run on: 32, the original limit. `DGX_COPY_MAX_LANES` raises it up to
/// [`COPY_MAX_LANES`]; above 32 the path is not validated.
pub const COPY_LANES_DEFAULT: usize = 32;

/// `DGX_COPY_MAX_LANES` (1 to [`COPY_MAX_LANES`]), else [`COPY_LANES_DEFAULT`].
///
/// # Panics
/// On a value outside 1 to [`COPY_MAX_LANES`].
pub fn copy_max_lanes() -> usize {
    let n = dgx_model::env_setting("DGX_COPY_MAX_LANES", COPY_LANES_DEFAULT);
    assert!((1..=COPY_MAX_LANES).contains(&n), "DGX_COPY_MAX_LANES={n}: expected 1 to {COPY_MAX_LANES}");
    n
}

/// The server-start refusal for copy drafts on more lanes than `max`. At `max` 32 its condition and its text are
/// the original refusal's, unchanged: "copy drafts take at most 32 lanes; {lanes} lanes need DGX_COPY=0".
pub fn copy_lanes_check(lanes: usize, max: usize) -> std::result::Result<(), String> {
    if lanes > max {
        return Err(format!("copy drafts take at most {max} lanes; {lanes} lanes need DGX_COPY=0"));
    }
    Ok(())
}

/// Threads of the copy_append / copy_propose launch for `lanes` lanes: one a lane, rounded up to a warp, so
/// 1 to 32 lanes launch 32 threads as before the 64-lane lift and 33 to 64 lanes launch 64.
pub fn lane_threads(lanes: usize) -> u32 {
    (lanes.div_ceil(32) * 32) as u32
}

/// Copy-draft settings. Environment ([`from_env`](Self::from_env)):
/// `DGX_COPY=0` turns copy drafts off; `DGX_COPY_MATCH` sets K;
/// `DGX_COPY_WIDTH` sets the first width, or `W0,WMAX` the first and the
/// widest; `DGX_COPY_BUCKETS_LOG2` the table size; `DGX_COPY_C_MIN` the
/// shortest continuation proposed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyConfig {
    pub enabled: bool,
    /// Match key length K: a proposal needs the last K tokens to recur.
    pub k: usize,
    /// First window width, and the width after a broken copy.
    pub width: u32,
    /// Widest window, after copies that land whole (15 or 31).
    pub max_width: u32,
    /// Shortest continuation worth proposing.
    pub c_min: u32,
    /// log2 of the buckets per lane.
    pub nb_log2: u32,
}

impl Default for CopyConfig {
    /// K = 12 (on copy-heavy text it accepts more than K = 8, and it halves how
    /// often the gate fires on ordinary replies), width 15 widening to 31 for a
    /// lone lane, C_MIN 2 (a copy with fewer drafts accepted silences the lane), 2^19 buckets.
    fn default() -> Self {
        Self { enabled: true, k: 12, width: 15, max_width: 31, c_min: COPY_C_MIN, nb_log2: 19 }
    }
}

impl CopyConfig {
    pub fn from_env() -> Result<Self> {
        let mut c = Self::default();
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
        let num = |name: &str, v: &str| v.trim().parse::<u32>().map_err(|_| Error::Other(format!("{name}={v}: not a number")));
        if let Some(v) = var("DGX_COPY") {
            c.enabled = v != "0";
        }
        if let Some(v) = var("DGX_COPY_MATCH") {
            c.k = num("DGX_COPY_MATCH", &v)? as usize;
        }
        if let Some(v) = var("DGX_COPY_WIDTH") {
            let mut it = v.split(',');
            c.width = num("DGX_COPY_WIDTH", it.next().unwrap())?;
            c.max_width = it.next().map(|w| num("DGX_COPY_WIDTH", w)).transpose()?.unwrap_or(c.width);
        }
        if let Some(v) = var("DGX_COPY_BUCKETS_LOG2") {
            c.nb_log2 = num("DGX_COPY_BUCKETS_LOG2", &v)?;
        }
        if let Some(v) = var("DGX_COPY_C_MIN") {
            c.c_min = num("DGX_COPY_C_MIN", &v)?;
        }
        c.check()?;
        Ok(c)
    }

    pub fn check(&self) -> Result<()> {
        let bad = |m: String| Err(Error::Other(format!("copy drafts: {m}")));
        if !(1..=COPY_MAX_K).contains(&self.k) {
            return bad(format!("K = {} outside 1..={COPY_MAX_K}", self.k));
        }
        if self.width == 0 || self.width > self.max_width || self.max_width as usize > COPY_MAX_W - 1 {
            return bad(format!("width {} / {} needs 1 <= width <= widest <= {}", self.width, self.max_width, COPY_MAX_W - 1));
        }
        if self.nb_log2 > 24 {
            return bad(format!("2^{} buckets per lane is too many", self.nb_log2));
        }
        if self.c_min == 0 || self.c_min as usize > COPY_MAX_W - 1 {
            return bad(format!("c_min {} needs 1 <= c_min <= {}", self.c_min, COPY_MAX_W - 1));
        }
        Ok(())
    }

    /// Device bytes for `lanes` lanes of `ctx_max` tokens: histories and tables.
    pub fn device_bytes(&self, lanes: usize, ctx_max: usize) -> usize {
        lanes * (4 * ctx_max + 4 * (COPY_BUCKET_WORDS << self.nb_log2))
    }
}

/// The bucket of a K-gram (kernels/copy.cuh `copyix::bucket_of`).
pub fn bucket_of(key: &[u32], nb_log2: u32) -> usize {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in key {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    (h & ((1u64 << nb_log2) - 1)) as usize
}

/// One lane's proposal: end position `pos`, match length `len`, and the
/// continuation `hist[pos .. pos + tokens.len())`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Proposal {
    pub pos: u32,
    pub len: u32,
    pub tokens: Vec<u32>,
}

/// CPU reference of one lane's history and index.
#[derive(Clone)]
pub struct CpuCopyIndex {
    k: usize,
    nb_log2: u32,
    hist: Vec<u32>,
    table: Vec<u32>,
}

impl CpuCopyIndex {
    pub fn new(k: usize, nb_log2: u32) -> Self {
        assert!((1..=COPY_MAX_K).contains(&k));
        Self { k, nb_log2, hist: Vec::new(), table: vec![0; COPY_BUCKET_WORDS << nb_log2] }
    }

    /// A lane started on `prompt` (`copy_index_clear` + `copy_index_build`).
    pub fn with_prompt(k: usize, nb_log2: u32, prompt: &[u32]) -> Self {
        let mut c = Self::new(k, nb_log2);
        c.extend(prompt);
        c
    }

    pub fn hist(&self) -> &[u32] {
        &self.hist
    }

    /// Bucket b's words: the positions, descending (0 = empty), then the insert count.
    pub fn bucket(&self, b: usize) -> &[u32] {
        &self.table[b * COPY_BUCKET_WORDS..][..COPY_BUCKET_WORDS]
    }

    /// Appends committed tokens and indexes the new end positions (`copy_append`).
    pub fn extend(&mut self, toks: &[u32]) {
        for &t in toks {
            self.hist.push(t);
            if self.hist.len() >= self.k {
                self.insert(self.hist.len() as u32);
            }
        }
    }

    fn insert(&mut self, e: u32) {
        let e0 = e as usize;
        let b = bucket_of(&self.hist[e0 - self.k..e0], self.nb_log2) * COPY_BUCKET_WORDS;
        let mut v = e;
        for slot in &mut self.table[b..b + COPY_WAYS] {
            if v == 0 {
                break;
            }
            let old = *slot;
            *slot = old.max(v);
            v = old.min(v);
        }
        self.table[b + COPY_WAYS] += 1;
    }

    /// The proposal at the current history length (`copy_propose`; None for
    /// `copy_propose`'s out_n = 0).
    pub fn propose(&self, width: u32, c_min: u32) -> Option<Proposal> {
        let (h, k) = (&self.hist, self.k);
        let n = h.len();
        if n < k || width == 0 {
            return None;
        }
        let key = &h[n - k..];
        let b = bucket_of(key, self.nb_log2) * COPY_BUCKET_WORDS;
        let (mut pos, mut len) = (0usize, 0u32);
        for &p in &self.table[b..b + COPY_WAYS] {
            let p = p as usize;
            if p == 0 {
                break;
            }
            if p >= n || h[p - k..p] != *key {
                continue;
            }
            let mut l = k as u32;
            while l < COPY_MAX_MATCH && (l as usize) < p && h[p - l as usize - 1] == h[n - l as usize - 1] {
                l += 1;
            }
            if l > len {
                (pos, len) = (p, l);
            }
        }
        if pos == 0 {
            return None;
        }
        let c = (n - pos).min(width as usize).min(COPY_MAX_W);
        (c >= c_min as usize).then(|| Proposal { pos: pos as u32, len, tokens: h[pos..pos + c].to_vec() })
    }
}

/// Per-lane proposal outputs of [`CopyIndex::propose`].
pub struct CopyOut {
    /// `[lanes][COPY_MAX_W]`: lane s's continuation in its first `n[s]` entries.
    pub tok: DeviceBuffer<i32>,
    pub n: DeviceBuffer<u32>,
    pub pos: DeviceBuffer<u32>,
    pub len: DeviceBuffer<u32>,
}

impl CopyOut {
    pub fn alloc(ctx: &Arc<Context>, lanes: usize) -> Result<Self> {
        Ok(Self {
            tok: DeviceBuffer::alloc(ctx, lanes * COPY_MAX_W)?,
            n: DeviceBuffer::alloc(ctx, lanes)?,
            pos: DeviceBuffer::alloc(ctx, lanes)?,
            len: DeviceBuffer::alloc(ctx, lanes)?,
        })
    }

    /// Lane by lane, after the stream has synchronised: None where nothing was proposed.
    pub fn read(&self) -> Result<Vec<Option<Proposal>>> {
        let (tok, n, pos, len) = (self.tok.to_vec()?, self.n.to_vec()?, self.pos.to_vec()?, self.len.to_vec()?);
        Ok((0..n.len())
            .map(|s| {
                (n[s] > 0).then(|| Proposal {
                    pos: pos[s],
                    len: len[s],
                    tokens: tok[s * COPY_MAX_W..][..n[s] as usize].iter().map(|&t| t as u32).collect(),
                })
            })
            .collect())
    }
}

/// The device histories and indexes of `lanes` lanes.
pub struct CopyIndex {
    pub cfg: CopyConfig,
    lanes: usize,
    ctx_max: usize,
    hist: DeviceBuffer<u32>,
    table: DeviceBuffer<u32>,
    hlen: DeviceBuffer<u32>,
    /// Per lane: pinned prompt staging and the event after its last upload.
    staging: Vec<HostBuffer<u32>>,
    staged: Vec<Event>,
    f_clear: Function,
    f_build: Function,
    f_append: Function,
    f_propose: Function,
}

impl CopyIndex {
    pub fn new(ctx: &Arc<Context>, module: &Arc<Module>, lanes: usize, ctx_max: usize, cfg: CopyConfig) -> Result<Self> {
        cfg.check()?;
        // One thread a lane in copy_append / copy_propose ([`lane_threads`]); round_copy runs RND_MAX_SEQ threads.
        assert!((1..=COPY_MAX_LANES).contains(&lanes), "copy index: {lanes} lanes (1-{COPY_MAX_LANES})");
        let mut hlen = DeviceBuffer::alloc(ctx, lanes)?;
        hlen.memset_u8(0)?;
        let mut table = DeviceBuffer::alloc(ctx, lanes * (COPY_BUCKET_WORDS << cfg.nb_log2))?;
        table.memset_u8(0)?;
        Ok(Self {
            cfg,
            lanes,
            ctx_max,
            hist: DeviceBuffer::alloc(ctx, lanes * ctx_max)?,
            table,
            hlen,
            staging: (0..lanes).map(|_| HostBuffer::alloc_zeroed(ctx, ctx_max)).collect::<dgx_gpu::Result<_>>()?,
            staged: (0..lanes).map(|_| Event::new(ctx)).collect::<dgx_gpu::Result<_>>()?,
            f_clear: module.function(names::COPY_INDEX_CLEAR)?,
            f_build: module.function(names::COPY_INDEX_BUILD)?,
            f_append: module.function(names::COPY_APPEND)?,
            f_propose: module.function(names::COPY_PROPOSE)?,
        })
    }

    pub fn lanes(&self) -> usize {
        self.lanes
    }

    pub fn ctx_max(&self) -> usize {
        self.ctx_max
    }

    /// Device addresses for the round kernels: histories, tables, lengths.
    pub fn ptrs(&self) -> (CUdeviceptr, CUdeviceptr, CUdeviceptr) {
        (self.hist.device_ptr(), self.table.device_ptr(), self.hlen.device_ptr())
    }

    /// Starts lane `lane` on `prompt`, in `stream` order: uploads it into the
    /// lane's history, clears the lane's table and indexes the prompt. Waits for
    /// the lane's previous upload to leave its staging buffer.
    pub fn start_lane(&mut self, stream: &Stream, lane: usize, prompt: &[u32]) -> Result<()> {
        assert!(lane < self.lanes);
        let n = prompt.len().min(self.ctx_max);
        self.staged[lane].synchronize()?;
        self.staging[lane].as_mut_slice()[..n].copy_from_slice(&prompt[..n]);
        let dst = self.hist.device_ptr() + (lane * self.ctx_max * 4) as u64;
        // SAFETY: the staging buffer is pinned and not rewritten until the event after this copy completes.
        let rc = unsafe { sys::cuMemcpyHtoDAsync_v2(dst, self.staging[lane].as_slice().as_ptr().cast(), n * 4, stream.raw()) };
        if rc != sys::CUresult::CUDA_SUCCESS {
            return Err(Error::Other(format!("copy index: prompt upload: {rc:?}")));
        }
        self.staged[lane].record(stream)?;
        let words = (COPY_BUCKET_WORDS << self.cfg.nb_log2) as i64;
        let t = self.table.device_ptr() + (lane as u64 * words as u64 * 4);
        let (k, nb, lane_i, n_i, ctx_i) = (self.cfg.k as i32, self.cfg.nb_log2 as i32, lane as i32, n as i32, self.ctx_max as i32);
        let (hist, table, hlen) = self.ptrs();
        unsafe {
            stream.launch(&self.f_clear, &LaunchConfig::linear(256, 256), &mut args![t, words])?;
            let blocks = n.div_ceil(256).clamp(1, 1024) as u32;
            stream.launch(&self.f_build, &LaunchConfig::linear(blocks, 256), &mut args![hist, table, hlen, lane_i, n_i, ctx_i, k, nb])?;
        }
        Ok(())
    }

    /// Appends each lane's committed tokens: lane s's `n_new[s]` tokens at
    /// `toks + s * tok_stride` (device i32 / u32 arrays).
    pub fn append(&self, stream: &Stream, toks: CUdeviceptr, n_new: CUdeviceptr, tok_stride: u32) -> Result<()> {
        let (hist, table, hlen) = self.ptrs();
        let (stride, lanes, ctx, k, nb) = (tok_stride as i32, self.lanes as i32, self.ctx_max as i32, self.cfg.k as i32, self.cfg.nb_log2 as i32);
        unsafe { stream.launch(&self.f_append, &LaunchConfig::linear(1, lane_threads(self.lanes)), &mut args![hist, table, hlen, toks, n_new, stride, lanes, ctx, k, nb])? };
        Ok(())
    }

    /// Each lane's proposal into `out`, with lane s's window `width[s]` (device
    /// u32 array; 0 skips the lane).
    pub fn propose(&self, stream: &Stream, width: CUdeviceptr, out: &CopyOut) -> Result<()> {
        let (hist, table, hlen) = self.ptrs();
        let (lanes, ctx, k, nb, c_min) = (self.lanes as i32, self.ctx_max as i32, self.cfg.k as i32, self.cfg.nb_log2 as i32, self.cfg.c_min);
        let (tok, n, pos, len) = (out.tok.device_ptr(), out.n.device_ptr(), out.pos.device_ptr(), out.len.device_ptr());
        unsafe {
            stream.launch(&self.f_propose, &LaunchConfig::linear(1, lane_threads(self.lanes)), &mut args![hist, table, hlen, width, lanes, ctx, k, nb, c_min, tok, n, pos, len])?
        };
        Ok(())
    }

    /// Lane `lane`'s history and table, copied back (tests; synchronise first).
    pub fn read_lane(&self, lane: usize) -> Result<(Vec<u32>, Vec<u32>)> {
        let n = self.hlen.to_vec()?[lane] as usize;
        let hist = self.hist.to_vec()?[lane * self.ctx_max..][..n].to_vec();
        let words = COPY_BUCKET_WORDS << self.cfg.nb_log2;
        let table = self.table.to_vec()?[lane * words..][..words].to_vec();
        Ok((hist, table))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift64*, for reproducible sequences without a crate.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545F4914F6CDD1D)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn random(rng: &mut Rng, n: usize, vocab: u64) -> Vec<u32> {
        (0..n).map(|_| rng.below(vocab) as u32).collect()
    }

    /// Brute force over `candidates` (end positions p < n): the same choice rule
    /// as `propose`, without the table.
    fn brute(h: &[u32], k: usize, width: u32, c_min: u32, candidates: impl Iterator<Item = usize>) -> Option<Proposal> {
        let n = h.len();
        if n < k || width == 0 {
            return None;
        }
        let (mut pos, mut len) = (0usize, 0u32);
        for p in candidates {
            if p < k || p >= n || h[p - k..p] != h[n - k..] {
                continue;
            }
            let mut l = k as u32;
            while l < COPY_MAX_MATCH && (l as usize) < p && h[p - l as usize - 1] == h[n - l as usize - 1] {
                l += 1;
            }
            if l > len || (l == len && p > pos) {
                (pos, len) = (p, l);
            }
        }
        if pos == 0 {
            return None;
        }
        let c = (n - pos).min(width as usize).min(COPY_MAX_W);
        (c >= c_min as usize).then(|| Proposal { pos: pos as u32, len, tokens: h[pos..pos + c].to_vec() })
    }

    /// The positions bucket b should hold: the COPY_WAYS largest e in [k, n]
    /// whose K-gram hashes to b, descending.
    fn expected_bucket(h: &[u32], k: usize, nb_log2: u32, b: usize) -> Vec<u32> {
        let mut v: Vec<u32> = (k..=h.len()).filter(|&e| bucket_of(&h[e - k..e], nb_log2) == b).map(|e| e as u32).collect();
        v.reverse();
        v.truncate(COPY_WAYS);
        v
    }

    fn check_table(c: &CpuCopyIndex) {
        for b in 0..(1usize << c.nb_log2) {
            let want = expected_bucket(c.hist(), c.k, c.nb_log2, b);
            let got: Vec<u32> = c.bucket(b)[..COPY_WAYS].iter().copied().filter(|&p| p != 0).collect();
            assert_eq!(got, want, "bucket {b}");
        }
    }

    /// With a table too large for collisions and keys that recur at most
    /// COPY_WAYS - 1 times before the current end (which holds a slot itself),
    /// every proposal equals brute force over all positions.
    #[test]
    fn matches_brute_force_on_random_text() {
        let mut rng = Rng(0x9e3779b97f4a7c15);
        for &(vocab, k) in &[(4u64, 3usize), (8, 4), (3, 6)] {
            let h = random(&mut rng, 600, vocab);
            let mut c = CpuCopyIndex::new(k, 16);
            for (i, &t) in h.iter().enumerate() {
                c.extend(&[t]);
                let n = i + 1;
                let recur = (k..n).filter(|&p| h[p - k..p] == h[n - k..n]).count();
                if n >= k && recur > COPY_WAYS - 1 {
                    continue;
                }
                assert_eq!(c.propose(15, 2), brute(&h[..n], k, 15, 2, k..n), "vocab {vocab} k {k} n {n}");
            }
        }
    }

    /// A periodic sequence: once a period has passed, the proposal is the next
    /// period's tokens, as long as the window allows.
    #[test]
    fn repetitive_text_proposes_the_next_period() {
        let period: Vec<u32> = (100..120).collect();
        let h: Vec<u32> = period.iter().cycle().take(200).copied().collect();
        let k = 12;
        let c = CpuCopyIndex::with_prompt(k, 10, &h[..70]);
        let p = c.propose(15, 2).unwrap();
        let want: Vec<u32> = (70..85).map(|i| h[i]).collect();
        assert_eq!(p.tokens, want);
        assert_eq!(p.pos, 50, "latest earlier occurrence");
        assert_eq!(p.len, COPY_MAX_MATCH, "match extends to the cap");
    }

    /// One bucket for every key: positions from other keys share it, only the 7
    /// latest stay, and a lookup confirms candidates by their tokens.
    #[test]
    fn hash_collisions_one_bucket() {
        let mut rng = Rng(7);
        let k = 4;
        let h = random(&mut rng, 400, 3);
        let mut c = CpuCopyIndex::new(k, 0);
        for (i, &t) in h.iter().enumerate() {
            c.extend(&[t]);
            let n = i + 1;
            let kept = expected_bucket(&h[..n], k, 0, 0);
            assert_eq!(c.propose(31, 2), brute(&h[..n], k, 31, 2, kept.iter().map(|&p| p as usize)), "n {n}");
        }
        check_table(&c);
        assert_eq!(c.bucket(0)[COPY_WAYS] as usize, 400 - k + 1, "insert count");
    }

    /// A key that recurs hundreds of times (YAML indentation): the bucket keeps
    /// its 7 latest positions and the proposal comes from them.
    #[test]
    fn hot_bucket_keeps_the_latest() {
        let k = 8;
        let mut h = Vec::new();
        for i in 0..300u32 {
            h.extend_from_slice(&[1; 8]);
            h.push(1000 + i);
        }
        h.extend_from_slice(&[1; 8]);
        let c = CpuCopyIndex::with_prompt(k, 16, &h);
        check_table(&c);
        let p = c.propose(15, 1).unwrap();
        let n = h.len();
        // The latest earlier run of eight 1s ends just before 1000 + 299.
        assert_eq!(p.pos as usize, n - 9);
        assert_eq!(p.tokens[0], 1299);
        // Matches older than the bucket's 7 latest positions are never proposed.
        let b = bucket_of(&[1; 8], 16);
        assert!(c.bucket(b)[..COPY_WAYS].iter().all(|&e| e as usize >= n - 7 * 9));
    }

    /// The continuation may overlap the lane's own tail but never passes the end.
    #[test]
    fn self_overlap_stops_at_the_end() {
        let h = vec![5u32, 6, 5, 6, 5, 6, 5];
        let c = CpuCopyIndex::with_prompt(2, 8, &h);
        let p = c.propose(15, 1).unwrap();
        assert_eq!((p.pos, p.len), (5, 5), "the match runs back to the start");
        assert_eq!(p.tokens, vec![6u32, 5], "n - p = 2 tokens, the lane's own tail");
        assert_eq!(c.propose(15, 3), None, "c_min 3 > 2 available");
        assert_eq!(c.propose(1, 1).unwrap().tokens, vec![6u32], "width caps the window");
    }

    /// K boundary: nothing before K tokens, nothing without an earlier match, a
    /// bare K match has length K.
    #[test]
    fn k_boundary() {
        let k = 12;
        let c = CpuCopyIndex::with_prompt(k, 8, &(0..11).collect::<Vec<u32>>());
        assert_eq!(c.propose(15, 1), None, "n < K");
        let c = CpuCopyIndex::with_prompt(k, 8, &(0..12).collect::<Vec<u32>>());
        assert_eq!(c.propose(15, 1), None, "n = K: only the current end is indexed");
        // 99, then the key, then 3 tokens, then 98, then the key again.
        let key: Vec<u32> = (0..12).collect();
        let mut h = vec![99u32];
        h.extend(&key);
        h.extend([50, 51, 52, 98]);
        h.extend(&key);
        let c = CpuCopyIndex::with_prompt(k, 8, &h);
        let p = c.propose(15, 1).unwrap();
        assert_eq!((p.pos, p.len), (13, 12), "preceding tokens differ: L = K");
        assert_eq!(&p.tokens[..4], &[50, 51, 52, 98]);
        assert_eq!(c.propose(0, 1), None, "width 0 skips the lane");
    }

    /// Longer backward matches win over later ones.
    #[test]
    fn longest_match_beats_latest() {
        let k = 4;
        let key = [10u32, 11, 12, 13];
        let mut h = vec![1u32, 2, 3];
        h.extend(key);
        h.push(70); // a long match ends at 7
        h.extend([9, 9, 9]);
        h.extend(key);
        h.push(80); // a bare K match ends at 15
        h.extend([1, 2, 3]);
        h.extend(key);
        let c = CpuCopyIndex::with_prompt(k, 8, &h);
        let p = c.propose(15, 1).unwrap();
        assert_eq!((p.pos, p.len), (7, 7));
        assert_eq!(p.tokens[0], 70);
    }

    /// Lanes are separate indexes: one lane's text is never proposed for another.
    #[test]
    fn lane_isolation() {
        let mut rng = Rng(11);
        let a: Vec<u32> = random(&mut rng, 300, 5);
        let b: Vec<u32> = random(&mut rng, 300, 5).into_iter().map(|t| t + 100).collect();
        let (mut ca, mut cb) = (CpuCopyIndex::new(4, 6), CpuCopyIndex::new(4, 6));
        for i in 0..300 {
            ca.extend(&a[i..i + 1]);
            cb.extend(&b[i..i + 1]);
            if let Some(p) = ca.propose(15, 1) {
                assert!(p.tokens.iter().all(|&t| t < 100));
            }
            if let Some(p) = cb.propose(15, 1) {
                assert!(p.tokens.iter().all(|&t| t >= 100));
            }
        }
    }

    /// A prompt build and appends in random chunks give the same table, which
    /// also equals the tokens' order-free definition.
    #[test]
    fn build_equals_appends() {
        let mut rng = Rng(3);
        let h = random(&mut rng, 2000, 6);
        let whole = CpuCopyIndex::with_prompt(5, 7, &h);
        let mut parts = CpuCopyIndex::with_prompt(5, 7, &h[..300]);
        let mut i = 300;
        while i < h.len() {
            let m = (1 + rng.below(32) as usize).min(h.len() - i);
            parts.extend(&h[i..i + m]);
            i += m;
        }
        assert_eq!(whole.table, parts.table);
        check_table(&whole);
    }

    #[test]
    fn memory_budget() {
        let c = CopyConfig::default();
        assert_eq!(c.device_bytes(6, 262_144), 6 * (1 << 20) + 6 * (16 << 20), "102 MiB for 6 lanes at 262K");
    }

    #[test]
    fn config_checks() {
        assert!(CopyConfig::default().check().is_ok());
        assert!(CopyConfig { k: 0, ..Default::default() }.check().is_err());
        assert!(CopyConfig { k: 33, ..Default::default() }.check().is_err());
        assert!(CopyConfig { width: 16, max_width: 15, ..Default::default() }.check().is_err());
        assert!(CopyConfig { width: 15, max_width: 31, ..Default::default() }.check().is_ok());
        assert!(CopyConfig { width: 15, max_width: 32, ..Default::default() }.check().is_err());
    }
}
