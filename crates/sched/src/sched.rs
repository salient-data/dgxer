//! The scheduling policy on the host: admission, page growth, finishing
//! into the prefix cache, cancellation. It owns the pools, the prefix cache
//! and the lane table, and tells the engine what to do; it does no GPU work
//! itself.
//!
//! A request's life:
//! 1. [`Scheduler::admit`] at a round boundary: takes a free lane, a state
//!    slot, a PLE slot and the prompt's KV pages (reusing a prefix-cache hit
//!    and evicting cached blocks if pages are short). The engine restores the
//!    hit's snapshot (if any) into the slot and prefills the rest of the
//!    prompt, writing snapshots into the slots [`Admission::snapshots`] names.
//! 2. [`Scheduler::start`]: posts the lane's START op; it runs from the next round.
//! 3. Each round boundary, [`Scheduler::grow`] keeps every running lane's
//!    page row one page ahead of its length plus a full round's tokens.
//! 4. [`Scheduler::finish`] (stop token, max_tokens) caches the prompt's
//!    prefix and stops the lane; [`Scheduler::cancel`] only stops it. A
//!    stopped lane's resources return to the pools when the device reports
//!    the stop applied ([`Scheduler::on_applied`]).

use std::cmp::Reverse;
use std::sync::OnceLock;

use crate::lane::{LaneParams, LaneResources, LaneTable, Mailbox, default_lanes, release};
use crate::pool::{RefPool, SlotPool};
use crate::prefix::{BLOCK, Hit, PrefixCache, SNAP_EVERY};

/// Page margin ahead of a lane's known length: up to 2 queued rounds of row 0
/// plus a draft up to 8 deep (2 x 9), rounded up. The default of [`round_tokens`].
pub const ROUND_TOKENS: usize = 32;

/// The page margin: `DGX_ROUND_TOKENS`, else [`ROUND_TOKENS`] (read once). dgx-serve-cuda refuses values under 32,
/// and the worker asserts 2 x (draft depth + 1) <= it.
pub fn round_tokens() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| crate::env_usize("DGX_ROUND_TOKENS", ROUND_TOKENS))
}

/// Most new tokens [`Scheduler::admit_reserving`] reserves pages for at a time: a request without max_tokens
/// defaults to the rest of the context, and reserving that worst case would let only 2-3 such requests run in a
/// 770K-token pool. When a lane has used its promise and still has tokens to go, [`grow`](Scheduler::grow) renews it
/// with the next chunk of up to this many tokens, if the pool can cover it on top of every other promise (before
/// v1.7, a lane past its promise grew from pages nobody counted, and a new admission could take them; a test lane
/// failed at 17190 tokens that way). Only when a renewal does not fit and the pool runs dry does the worker fail the
/// lane, with an error, never a short output. The default of [`reserve_max_new`].
pub const RESERVE_MAX_NEW: usize = 16384;

/// The reservation cap: `DGX_RESERVE_MAX_NEW`, else [`RESERVE_MAX_NEW`] (read once).
pub fn reserve_max_new() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| crate::env_usize("DGX_RESERVE_MAX_NEW", RESERVE_MAX_NEW))
}

/// Snapshot retention policy. The server sets it from the `snap_retention`
/// setting (DGX_SNAP_RETENTION, [`Retention::from_setting`]); the library default stays Lru.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Retention {
    /// Least recently used first, for every kind of snapshot (the library default; the server's on Qwen3.8).
    #[default]
    Lru,
    /// Each session keeps its [`RECENT_KEEP`] most recent snapshot holders: others' are evicted first
    /// ([`PrefixCache::evict_unprotected`]). Prompts that begin alike and then part are sessions of their own. When all
    /// are protected, only a finished turn and a prompt's deepest boundary still get a slot: the asking session's older
    /// one, or the cheapest of the other sessions ([`PrefixCache::evict_protected`]).
    Recent2,
}

impl Retention {
    /// The server's default for a model: Recent2 on every model. Qwen4 and Qwen3.8 both default to it after
    /// a speed A/B and a quality check
    /// (KL 0, 70/70 follow-ups bit-identical). The argument is kept so callers name the model they ask for.
    pub const fn model_default(_qwen4: bool) -> Self {
        Self::Recent2
    }

    /// The `snap_retention` setting's rule: `v` None or "" is `default`; "lru" and "recent2" name a policy; any other
    /// value is an Err naming DGX_SNAP_RETENTION and the value.
    pub fn from_setting(v: Option<&str>, default: Self) -> Result<Self, String> {
        match v {
            None | Some("") => Ok(default),
            Some("lru") => Ok(Self::Lru),
            Some("recent2") => Ok(Self::Recent2),
            Some(v) => Err(format!("DGX_SNAP_RETENTION={v:?}: expected unset, \"\", \"lru\" or \"recent2\"")),
        }
    }
}

/// Holders each conversation keeps under [`Retention::Recent2`]: its newest completion and the deepest
/// boundary of its newest prompt.
pub const RECENT_KEEP: usize = 2;

#[derive(Debug, Clone, Copy)]
pub struct Config {
    /// KV pages in the pool (each [`BLOCK`] tokens, shared by all QSA layers).
    pub pages: u32,
    /// Pages per lane row of the page table (the longest context / BLOCK + 1).
    pub pages_per_lane: u32,
    /// Prefix snapshots in the pool.
    pub snapshots: u32,
}

/// The KV page pool in pages ([`Scheduler::pool_use`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolUse {
    /// The whole pool.
    pub total: usize,
    /// Held by nothing.
    pub free: usize,
    /// Held only by the prefix cache; they come free when they are needed.
    pub evictable: usize,
    /// Reserved for the running lanes' answers and not used yet.
    pub promised: usize,
}

impl PoolUse {
    /// What a new request can still take: free and evictable pages above every promise.
    pub fn unreserved(&self) -> usize {
        (self.free + self.evictable).saturating_sub(self.promised)
    }
}

/// What the engine does for an admitted request.
#[derive(Debug, Clone, PartialEq)]
pub struct Admission {
    pub lane: usize,
    pub state_slot: u32,
    pub ple_slot: u32,
    /// The lane's pages so far (the prompt's), first `restored / BLOCK` from the cache.
    pub pages: Vec<u32>,
    /// Prompt tokens covered by the restored snapshot; prefill starts here.
    pub restored: usize,
    /// Snapshot to copy into the state and PLE slots before prefilling (then released).
    pub restore_from: Option<u32>,
    /// Snapshot slots for the prefill to fill, at prompt positions that are
    /// multiples of [`SNAP_EVERY`] past `restored` (the last strictly below
    /// the prompt length, since the last token is computed in the rounds).
    pub snapshots: Vec<(usize, u32)>,
    /// A cached completion's partial last page: copy page `.0` into
    /// the lane's page `.1` before prefilling, then [`Scheduler::cow_done`].
    pub cow: Option<(u32, u32)>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum AdmitError {
    NoLane,
    NoPages,
    PromptTooLong,
}

/// The scheduler's state as far as it decides an admission ([`Scheduler::state_mark`]). While the mark stays the same,
/// a request that was refused for pages is refused again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateMark {
    /// References to pages and snapshots taken and dropped. An entry joins or leaves the prefix cache only with one.
    pages: u64,
    snaps: u64,
    /// Pages promised to running lanes: a renewal raises them without taking a page.
    promised: usize,
    lane_free: bool,
}

#[derive(Clone)]
pub struct Scheduler {
    pub cfg: Config,
    pub pages: RefPool,
    pub snaps: RefPool,
    pub state_slots: SlotPool,
    pub ple_slots: SlotPool,
    pub cache: PrefixCache,
    pub lanes: LaneTable,
    /// Per lane: the prompt (to cache at finish) and the snapshots the prefill took.
    prompts: Vec<Vec<u32>>,
    taken: Vec<Vec<(usize, u32)>>,
    /// Per lane: the first block of the sequence that holds, or attended to, a decode-written row
    /// before the lane's own prefill: the first flagged block of its prefix hit, or the block a
    /// completion hit's partial page was copied into. `usize::MAX`: none.
    decode_floor: Vec<usize>,
    /// Per lane: the lane's page row as the device sees it.
    pub page_rows: Vec<Vec<u32>>,
    /// Per lane: pages promised to the lane's future growth by [`Scheduler::admit_reserving`], not yet
    /// allocated. Admission and growth count every other lane's promise as taken, so a lane admitted with
    /// its worst case always grows (seen with 32K prompts at 64 lanes: decode ran the pool dry and lanes ended
    /// short with finish_reason length).
    reserve: Vec<u32>,
    /// Per lane: the length the request may reach (prompt + max_tokens) when admitted with
    /// [`admit_reserving`](Scheduler::admit_reserving), else 0. Up to it, a used-up promise is renewed.
    limit: Vec<usize>,
    /// Turn-keeping eviction policy, on with DGX_PROMPT_SNAP=1 (the worker sets it): admissions
    /// evict block snapshots, and cached completions (turns and prompt ends) only while
    /// more of them remain than there are lanes; a completion slot evicts a block snapshot
    /// before any cached completion. Off (the default): least recently used first, for
    /// every kind of snapshot.
    pub keep_turns: bool,
    /// Snapshot retention ([`Retention`]); `keep_turns` takes precedence where both apply.
    pub retention: Retention,
}

/// What the prefix cache is about to take, for the insert check that reads it first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToCache {
    /// The pages that hold the rows, in order.
    pub pages: Vec<u32>,
    /// Rows that a later request can restore; the last page may hold fewer than a full page of them.
    pub rows: usize,
    pub snaps: Vec<usize>,
}

impl Scheduler {
    pub fn new(cfg: Config) -> Self {
        Self::with_lanes(cfg, default_lanes())
    }

    /// A scheduler for an engine with `lanes` lanes (1 ..= `MAX_LANES`): lanes, state
    /// slots and PLE slots are sized to it, so it never admits into a lane the engine lacks.
    pub fn with_lanes(cfg: Config, lanes: usize) -> Self {
        Self {
            cfg,
            pages: RefPool::new(cfg.pages),
            snaps: RefPool::new(cfg.snapshots),
            state_slots: SlotPool::new(lanes as u32),
            ple_slots: SlotPool::new(lanes as u32),
            cache: PrefixCache::new(),
            lanes: LaneTable::with_lanes(lanes),
            prompts: vec![Vec::new(); lanes],
            taken: vec![Vec::new(); lanes],
            decode_floor: vec![usize::MAX; lanes],
            page_rows: vec![Vec::new(); lanes],
            reserve: vec![0; lanes],
            limit: vec![0; lanes],
            keep_turns: false,
            retention: Retention::Lru,
        }
    }

    /// Pages promised to lanes other than `lane` (all lanes when `lane` is None).
    fn promised_except(&self, lane: Option<usize>) -> usize {
        self.reserve.iter().enumerate().filter(|&(l, _)| Some(l) != lane).map(|(_, &r)| r as usize).sum()
    }

    /// Makes `target` pages free, evicting cached blocks until there is room and no further. False, with nothing
    /// evicted, if evicting every block would not be enough: a refused request is tried again at every
    /// change of the pool, and other conversations keep their cached turns while it waits.
    fn room_for(&mut self, target: usize) -> bool {
        self.pages.free_count() as usize >= target
            || (self.reachable() >= target && self.cache.evict_for_pages(target as u32, &mut self.pages, &mut self.snaps))
    }

    /// Pages that are free or that evicting the whole cache would free. Pages that a lane or a prefix hit also holds
    /// do not count: evicting their blocks frees nothing.
    fn reachable(&self) -> usize {
        (self.pages.free_count() + self.pages.evictable_count()) as usize
    }

    /// Admits request `id` with `prompt` (at least 1 token) into a free lane, reserving
    /// pages for the prompt and one round only: a lane admitted this way may find the pool
    /// empty when it grows. Serving uses [`admit_reserving`](Self::admit_reserving).
    pub fn admit(&mut self, id: u64, prompt: &[u32]) -> Result<Admission, AdmitError> {
        self.admit_inner(id, prompt, None, false)
    }

    /// As [`admit`](Self::admit), and also promises the pages the request needs to
    /// generate `min(max_new, reserve_max_new())` tokens (prompt + those + a round, capped at
    /// the lane row): admission succeeds only if the pool can cover them on top of every
    /// other lane's promise, so [`grow`](Self::grow) never runs dry within the promise. A
    /// request that does not fit waits (NoPages) instead of starting and ending short.
    pub fn admit_reserving(&mut self, id: u64, prompt: &[u32], max_new: usize) -> Result<Admission, AdmitError> {
        self.admit_inner(id, prompt, Some(max_new), false)
    }

    /// As [`admit_reserving`](Self::admit_reserving), but without the prefix-cache lookup: the prompt is admitted cold
    /// (restored 0, no copied page), so it needs no page beyond a cold admission's. A completion hit pins the
    /// completion's partial page while a fresh page takes its copy, one page more than the same prompt cold; on an
    /// idle engine with the pool within one page, the worker retries cold with this. The cache is not looked up, but
    /// making room may still evict entries, as for any admission (on a pool that holds exactly the cold need, the
    /// completion that refused the hit is evicted).
    pub fn admit_reserving_cold(&mut self, id: u64, prompt: &[u32], max_new: usize) -> Result<Admission, AdmitError> {
        self.admit_inner(id, prompt, Some(max_new), true)
    }

    fn admit_inner(&mut self, id: u64, prompt: &[u32], max_new: Option<usize>, cold: bool) -> Result<Admission, AdmitError> {
        assert!(!prompt.is_empty());
        let lane = self.lanes.free_lane().ok_or(AdmitError::NoLane)?;
        // Room for the prompt and one round, in the lane's page row.
        let need_total = (prompt.len() + round_tokens()).div_ceil(BLOCK) + 1;
        if need_total > self.cfg.pages_per_lane as usize {
            return Err(AdmitError::PromptTooLong);
        }
        let hit = if cold { Hit::default() } else { self.cache.lookup(prompt, &mut self.pages, &mut self.snaps) };
        let now = need_total - hit.pages.len();
        // The worst case beyond the prompt's pages: zero for plain `admit`.
        let future = max_new.map_or(0, |m| {
            let m = m.min(reserve_max_new());
            ((prompt.len() + m + round_tokens()).div_ceil(BLOCK) + 1).min(self.cfg.pages_per_lane as usize).saturating_sub(need_total)
        });
        // Plain `admit` keeps its old test (`now` pages free); `admit_reserving` also needs
        // its own promise and every running lane's on top.
        let target = if max_new.is_some() { now + future + self.promised_except(None) } else { now };
        let fresh = if self.room_for(target) { self.pages.alloc_n(now) } else { None };
        let Some(fresh) = fresh else {
            self.pages.release_all(&hit.pages);
            if let Some(p) = hit.tail_page {
                self.pages.release(p);
            }
            if let Some(s) = hit.snapshot {
                self.snaps.release(s);
            }
            return Err(AdmitError::NoPages);
        };
        if let Some(s) = hit.snapshot {
            self.cache.renew_level(&prompt[..hit.tokens], s);
        }
        // A completion hit's partial page is copied into the lane's first fresh page.
        let cow = hit.tail_page.map(|p| (p, fresh[0]));
        let cow_block = if cow.is_some() { hit.tokens / BLOCK } else { usize::MAX };
        let decode_floor = hit.decode_block.unwrap_or(usize::MAX).min(cow_block);
        let mut pages = hit.pages;
        pages.extend(fresh);
        let spare = self.cache.ends_shared_with(&self.prompts);
        // Snapshot slots for the prefill, deepest boundary first (a follow-up turn
        // extends the prompt, so the last boundary is the one it hits); if the pool
        // is short, evict cached snapshots until one frees (with `keep_turns`, block
        // snapshots first, cached completions only above one per lane), and failing
        // that, take fewer.
        let mut snapshots = Vec::new();
        let first = (hit.tokens / SNAP_EVERY + 1) * SNAP_EVERY;
        // A completion restored off a block boundary prefills its first pass
        // from an unaligned position, which takes no snapshots (the engine snapshots
        // only passes that start on a page); its prefill then fills no slots, so it
        // gets none (a reserved slot would be cached at finish without its state).
        let aligned = hit.tokens.is_multiple_of(BLOCK);
        'slots: for (k, pos) in (first..prompt.len()).step_by(SNAP_EVERY).rev().filter(|_| aligned).enumerate() {
            // With `keep_turns`, cached turns (completion tails) are kept for their
            // conversations' next requests (PrefixCache::evict_block_snapshot).
            while self.snaps.free_count() == 0 {
                // A cached completion goes only while more remain than the scheduler has lanes, least
                // recently used first: with DGX_PROMPT_SNAP every prefill also caches its prompt end, so a
                // pool full of single-shot prompts' tails would otherwise leave a cold long prompt no
                // boundary slots at all.
                let freed = if self.keep_turns {
                    self.cache.evict_block_snapshot(&mut self.snaps)
                        || (self.cache.completions() > self.prompts.len() && self.cache.evict_snapshot(&mut self.pages, &mut self.snaps))
                } else if self.retention == Retention::Recent2 {
                    // Unprotected holders first; anything else only for this prompt's deepest boundary (k == 0), never
                    // for its interior ones: an interior boundary of a running lane that no other prompt shares, then a
                    // protected holder: the session's own oldest, or the cheapest of the others; then the end of a
                    // beginning that running prompts share, and, when only cached common beginnings are left, the least
                    // recently used.
                    self.cache.evict_unprotected(RECENT_KEEP, &spare, &mut self.pages, &mut self.snaps)
                        || (k == 0
                            && (Self::take_interior(&mut self.taken, &self.prompts, prompt, |l| Self::runs(&self.lanes, l), false).map(|s| self.snaps.release(s)).is_some()
                                || self.cache.evict_protected(RECENT_KEEP, prompt, 0, &spare, &mut self.pages, &mut self.snaps)
                                || Self::take_interior(&mut self.taken, &self.prompts, prompt, |l| Self::runs(&self.lanes, l), true).map(|s| self.snaps.release(s)).is_some()
                                || self.cache.evict_snapshot(&mut self.pages, &mut self.snaps)))
                } else {
                    self.cache.evict_snapshot(&mut self.pages, &mut self.snaps)
                };
                if !freed {
                    break 'slots;
                }
            }
            snapshots.push((pos, self.snaps.alloc().unwrap()));
        }
        snapshots.reverse();
        let state_slot = self.state_slots.alloc().expect("a slot per lane");
        let ple_slot = self.ple_slots.alloc().expect("a slot per lane");
        self.lanes.reserve(lane, id, LaneResources { state_slot, ple_slot, pages: pages.clone() });
        self.prompts[lane] = prompt.to_vec();
        self.taken[lane] = snapshots.clone();
        self.decode_floor[lane] = decode_floor;
        self.page_rows[lane] = pages.clone();
        self.reserve[lane] = future as u32;
        self.limit[lane] = max_new.map_or(0, |m| prompt.len().saturating_add(m));
        Ok(Admission { lane, state_slot, ple_slot, pages, restored: hit.tokens, restore_from: hit.snapshot, snapshots, cow })
    }

    /// Retention `recent2`: takes back a boundary that a running lane's prefill took, of the lane that has the most, but
    /// never a lane's deepest one. The one that leaves the smallest gap goes, the shallower among equals, so a long prompt
    /// is thinned evenly and does not lose its beginning first, where text that sessions share usually ends. A prompt with more boundaries than the pool has slots takes them all and
    /// caches them only when its request ends. Until then no holder in the cache could make room, so every long prompt
    /// admitted meanwhile got no boundary at all, and its session's next turn read the whole prompt again: seen with
    /// eight sessions of 261,000 tokens and 16 slots. A lane that is still prefilling keeps its slots, because its pass
    /// has yet to fill them. The last boundary of a beginning that another lane's prompt, or `new`, shares goes only
    /// with `any`, which callers ask for after the cache's protected holders: a new session with that beginning restores there. `lanes_of` says which lanes
    /// may give one. None if they have none to give.
    fn take_interior(taken: &mut [Vec<(usize, u32)>], prompts: &[Vec<u32>], new: &[u32], lanes_of: impl Fn(usize) -> bool, any: bool) -> Option<u32> {
        let mut best = None;
        for l in (0..taken.len()).filter(|&l| lanes_of(l)).filter(|&l| taken[l].len() > 1) {
            let last = taken[l].iter().map(|t| t.0).max().unwrap();
            let others = prompts.iter().enumerate().filter(|&(o, _)| o != l).map(|(_, p)| &p[..]).chain([new]);
            let shared: Vec<usize> = others
                .filter_map(|o| {
                    let common = prompts[l].iter().zip(o).take_while(|(a, b)| a == b).count();
                    taken[l].iter().map(|t| t.0).filter(|&at| at <= common).max()
                })
                .collect();
            for (i, &(at, _)) in taken[l].iter().enumerate().filter(|(_, t)| t.0 != last) {
                let below = taken[l].iter().map(|t| t.0).filter(|&t| t < at).max().unwrap_or(0);
                let above = taken[l].iter().map(|t| t.0).filter(|&t| t > at).min().unwrap();
                let key = (shared.contains(&at), Reverse(taken[l].len()), above - below, at);
                if (any || !key.0) && best.is_none_or(|(k, _, _)| key < k) {
                    best = Some((key, l, i));
                }
            }
        }
        best.map(|(_, l, i)| taken[l].remove(i).1)
    }

    /// Whether lane `lane`'s prompt is read and its request runs.
    fn runs(lanes: &LaneTable, lane: usize) -> bool {
        matches!(lanes.lanes.get(lane), Some(crate::lane::LaneState::Running { .. }))
    }

    /// The engine has copied a completion's partial page ([`Admission::cow`]):
    /// drop the cache page's reference.
    pub fn cow_done(&mut self, page: u32) {
        self.pages.release(page);
    }

    /// A snapshot slot for a completion, evicting the least recently
    /// used cached snapshot if the pool is empty. None if nothing can be freed.
    pub fn alloc_snapshot(&mut self) -> Option<u32> {
        // With `keep_turns`: a block snapshot first (it saves at most 2,047 rows of
        // prefill), a cached turn only when no block snapshot is left (it saves a whole
        // re-prefill).
        // With `Retention::Recent2` (and not `keep_turns`), only unprotected holders; a finished turn may go on to the
        // protected ones ([`alloc_turn_snapshot`](Self::alloc_turn_snapshot)).
        let recent2 = !self.keep_turns && self.retention == Retention::Recent2;
        while self.snaps.free_count() == 0 {
            let freed = if recent2 {
                let spare = self.cache.ends_shared_with(&self.prompts);
                self.cache.evict_unprotected(RECENT_KEEP, &spare, &mut self.pages, &mut self.snaps)
            } else {
                (self.keep_turns && self.cache.evict_block_snapshot(&mut self.snaps))
                    || self.cache.evict_snapshot(&mut self.pages, &mut self.snaps)
            };
            if !freed {
                return None;
            }
        }
        self.snaps.alloc()
    }

    /// A snapshot slot for the finished turn in `lane`, whose `committed` tokens it is to hold. None, with nothing
    /// dropped, when the cache would not take the turn ([`PrefixCache::takes_completion`]). Otherwise as
    /// [`alloc_snapshot`](Self::alloc_snapshot). When recent2 protects every cached snapshot, the turn's own session
    /// gives up its oldest if it has [`RECENT_KEEP`]: the boundaries that this lane's prefill took count too, as the
    /// newest, and an interior one of them goes when no cached one can, but not the end of a beginning that others
    /// share: then one that another running lane can spare goes, or the turn is not cached. Else an interior boundary of a running lane goes
    /// ([`take_interior`](Self::take_interior)), then the cheapest of the other sessions
    /// ([`PrefixCache::evict_protected`]), and last the end of a beginning that running prompts share.
    pub fn alloc_turn_snapshot(&mut self, lane: usize, committed: &[u32]) -> Option<u32> {
        if !self.cache.takes_completion(committed) {
            return None;
        }
        let slot = self.alloc_snapshot();
        if slot.is_some() || self.keep_turns || self.retention != Retention::Recent2 {
            return slot;
        }
        let (own, taken) = (&self.prompts[lane], &self.taken[lane]);
        let cached = self.cache.own_holders(own);
        let full = cached.len() + taken.len() >= RECENT_KEEP && !cached.iter().any(|h| self.cache.frees_slot(h, &self.snaps));
        let n = taken.len();
        let runs = |l: usize| Self::runs(&self.lanes, l);
        if full && n > 0 {
            let slot = Self::take_interior(&mut self.taken, &self.prompts, &[], |l| l == lane, false)
                .or_else(|| Self::take_interior(&mut self.taken, &self.prompts, &[], runs, false));
            return slot.or_else(|| {
                // Only the end of a shared beginning and its deepest boundary are left: then the turn is not cached.
                let taken = &mut self.taken[lane];
                if taken.len() > 1 { None } else { taken.pop().map(|t| t.1) }
            });
        }
        if let Some(slot) = Self::take_interior(&mut self.taken, &self.prompts, &[], runs, false) {
            return Some(slot);
        }
        let spare = self.cache.ends_shared_with(&self.prompts);
        if !self.cache.evict_protected(RECENT_KEEP, own, n, &spare, &mut self.pages, &mut self.snaps) {
            return Self::take_interior(&mut self.taken, &self.prompts, &[], |l| Self::runs(&self.lanes, l), true);
        }
        self.snaps.alloc()
    }

    /// A snapshot slot for lane `lane`'s completion or prompt end,
    /// in this order: a free slot; the lane's own shallowest prefill snapshot, which
    /// then is not cached with its prompt; a cached snapshot evicted as
    /// [`alloc_snapshot`](Self::alloc_snapshot) does. A prompt with at least as many
    /// 2,048-token boundaries as the pool has slots (16 slots: from about 32K tokens)
    /// holds every slot until it finishes, so without the lane's own slot its
    /// completion was never cached and a follow-up turn re-prefilled from the deepest
    /// boundary (a 131,111-token turn restored at 129,024 tokens).
    /// The lane's slot comes before eviction because the cache may hold only this
    /// lane's prompt end, the one entry its next identical request needs: evicting it
    /// to cache the turn makes every repeat of the prompt restore at the deepest boundary
    /// (a 32,744-token prompt at 30,720 tokens). For the same prompt the shallowest
    /// boundary is always dominated by a deeper one.
    pub fn alloc_snapshot_for(&mut self, lane: usize) -> Option<u32> {
        if self.snaps.free_count() > 0 {
            return self.snaps.alloc();
        }
        let taken = &mut self.taken[lane];
        if let Some(i) = (0..taken.len()).min_by_key(|&i| taken[i].0) {
            return Some(taken.remove(i).1);
        }
        self.alloc_snapshot()
    }

    /// Caches lane `lane`'s prompt but its last token as a completion with
    /// snapshot `snap` (the lane's state at the end of its prefill), whose reference the
    /// cache takes over. The same prompt admitted again restores there, one token short of
    /// its end, and prefills nothing. False if not adopted (shorter than a block, or
    /// already cached): the reference is released here.
    pub fn cache_prompt_end(&mut self, lane: usize, snap: u32) -> bool {
        let prompt = &self.prompts[lane];
        let tokens = &prompt[..prompt.len().saturating_sub(1)];
        // The prefill wrote every row up to here, past the lane's decode floor.
        let df = self.decode_floor[lane];
        match self.cache.insert_completion_from(tokens, &self.page_rows[lane], snap, &mut self.pages, df) {
            None => true,
            Some(s) => {
                self.snaps.release(s);
                false
            }
        }
    }

    /// The engine has copied the restore snapshot: drop the reference.
    pub fn restored(&mut self, snapshot: u32) {
        self.snaps.release(snapshot);
    }

    /// Starts an admitted lane after its prefill: the prompt's last token at
    /// position `prompt.len() - 1`.
    pub fn start(&mut self, mb: &mut Mailbox, lane: usize, p: LaneParams) -> u32 {
        let prompt = &self.prompts[lane];
        let (len, last) = ((prompt.len() - 1) as u32, *prompt.last().unwrap() as i32);
        self.lanes.start(mb, lane, lane as u32, len, last, p)
    }

    /// Before a round: lane `lane` is at `len` tokens; returns the pages to
    /// append to its row (the engine writes them into the page table), or
    /// None if the pool is exhausted (the lane must be stopped). A lane admitted with
    /// [`admit_reserving`](Self::admit_reserving) draws on its promise and never gets None within it; once it has
    /// used the promise up, [`renew`](Self::renew) promises the next chunk when the pool can cover it. A lane gets
    /// None only when it is past its promise, the renewal did not fit, and the pool is dry (several
    /// long lanes outgrowing the pool together).
    ///
    /// The margin (a round and a page ahead of `len`) stops at the lane's row end: near
    /// max_ctx the worker ends the lane with finish_reason length before any round writes
    /// past max_ctx (worker.rs: `len + ahead >= max_ctx`, with ahead <= ROUND_TOKENS), and
    /// the row (max_ctx.div_ceil(BLOCK) + 1 pages) already holds every position below
    /// max_ctx. Without the clamp a lane within ROUND_TOKENS of max_ctx got None and failed
    /// with 'KV pages exhausted' (seen on lane 0 at 40931 of max_ctx 40960) although
    /// the pool had room. None still means the pool is exhausted, or `len` itself (plus a
    /// page) does not fit the row.
    pub fn grow(&mut self, lane: usize, len: usize) -> Option<Vec<u32>> {
        let row = self.cfg.pages_per_lane as usize;
        if len.div_ceil(BLOCK) + 1 > row {
            return None;
        }
        let need = ((len + round_tokens()).div_ceil(BLOCK) + 1).min(row);
        let have = self.page_rows[lane].len();
        if need <= have {
            self.renew(lane, len);
            return Some(Vec::new());
        }
        let n = need - have;
        // Other lanes' promises are not this lane's to take.
        let target = n + self.promised_except(Some(lane));
        let new = if self.room_for(target) { self.pages.alloc_n(n)? } else { return None };
        self.reserve[lane] = self.reserve[lane].saturating_sub(n as u32);
        self.page_rows[lane].extend(&new);
        if let Some(crate::lane::LaneState::Running { res, .. }) = self.lanes.lanes.get_mut(lane) {
            res.pages.extend(&new);
        }
        self.renew(lane, len);
        Some(new)
    }

    /// A lane that has used its promise up and has tokens to go (below its limit, prompt + max_tokens) is
    /// promised its next chunk: the pages to reach `len` + min(tokens to go, [`reserve_max_new`]) tokens plus a round,
    /// within its row, if the free pages and the pages only the prefix cache holds ([`RefPool::evictable_count`]) cover
    /// them on top of every other promise. Growth can evict those, so the promise can always be kept; and on a server
    /// that has worked for a while nearly every page is cached, so free pages alone would almost never cover it. The
    /// renewal itself never evicts: it can be tried at every growth of a long lane, and evicting on the way to a
    /// failure would empty the prefix cache round after round. Admissions count the renewed promise as taken, so a new
    /// request cannot take the pages this lane will grow into; it waits for them instead. A renewal that does not fit leaves the lane growing
    /// from free and evictable pages as before the renewal, and is tried again at its next growth. A lane within its
    /// first promise never gets here with tokens to go, so its pages are as before.
    fn renew(&mut self, lane: usize, len: usize) {
        if self.reserve[lane] != 0 || self.limit[lane] <= len {
            return;
        }
        let row = self.cfg.pages_per_lane as usize;
        let to = len + (self.limit[lane] - len).min(reserve_max_new());
        let want = ((to + round_tokens()).div_ceil(BLOCK) + 1).min(row).saturating_sub(self.page_rows[lane].len());
        if want > 0 && self.reachable() >= want + self.promised_except(None) {
            self.reserve[lane] = want as u32;
        }
    }

    /// Whether a request of `prompt_len` tokens with `max_new` new tokens would be admitted now, above every promise:
    /// the backfill test for a request queued behind one that waits for pages. It evicts nothing itself, but it counts
    /// the pages that only the cache holds, as admission does: on a server that has worked for a while nearly every
    /// page is cached, so free pages alone would almost never do. The admission that follows evicts only what it needs.
    /// A prefix hit needs no more than this counts: the pages it shares leave the need and the reach alike. A completion
    /// hit also pins the partial page it copies, so one page more must be within reach when evicting is needed.
    pub fn fits_now(&self, prompt_len: usize, max_new: usize) -> bool {
        let row = self.cfg.pages_per_lane as usize;
        let need_total = (prompt_len + round_tokens()).div_ceil(BLOCK) + 1;
        if need_total > row {
            return false;
        }
        let future = ((prompt_len + max_new.min(reserve_max_new()) + round_tokens()).div_ceil(BLOCK) + 1).min(row).saturating_sub(need_total);
        let need = need_total + future + self.promised_except(None);
        self.pages.free_count() as usize >= need || self.reachable() > need
    }

    /// Pages free now and pages promised to running lanes (for the worker's deferral line and status).
    pub fn pages_free_promised(&self) -> (usize, usize) {
        (self.pages.free_count() as usize, self.promised_except(None))
    }

    /// How the page pool is used now (the server's `/metrics`).
    pub fn pool_use(&self) -> PoolUse {
        PoolUse { total: self.cfg.pages as usize, free: self.pages.free_count() as usize, evictable: self.pages.evictable_count() as usize, promised: self.promised_except(None) }
    }

    /// What decides whether a request can be admitted, in a form that is cheap to compare. Take it after a refusal: a
    /// refused admission pins its prefix hit and lets it go again, which counts as a change.
    pub fn state_mark(&self) -> StateMark {
        StateMark { pages: self.pages.changes(), snaps: self.snaps.changes(), promised: self.promised_except(None), lane_free: self.lanes.free_lane().is_some() }
    }

    /// The pages admitting `prompt_len` tokens with `max_new` new tokens needs (prompt and a round, plus its first
    /// promise), as admission counts them cold.
    pub fn admit_need(&self, prompt_len: usize, max_new: usize) -> usize {
        let row = self.cfg.pages_per_lane as usize;
        let need_total = (prompt_len + round_tokens()).div_ceil(BLOCK) + 1;
        need_total + ((prompt_len + max_new.min(reserve_max_new()) + round_tokens()).div_ceil(BLOCK) + 1).min(row).saturating_sub(need_total)
    }

    /// What the cache takes when lane `lane` finishes with `tokens` tokens: with the turn's own snapshot `turn` all of
    /// them ([`finish_completion`](Self::finish_completion)), without it the prompt's full blocks
    /// ([`finish`](Self::finish)). The snapshots of the lane's prefill enter with both.
    pub fn to_cache(&self, lane: usize, tokens: usize, turn: Option<u32>) -> ToCache {
        let rows = if turn.is_some() { tokens } else { tokens / BLOCK * BLOCK };
        self.rows_to_cache(lane, rows, self.taken[lane].iter().map(|&(_, s)| s).chain(turn))
    }

    /// What the cache takes with lane `lane`'s prompt end in snapshot `snap` ([`cache_prompt_end`](Self::cache_prompt_end)).
    pub fn prompt_end_to_cache(&self, lane: usize, snap: u32) -> ToCache {
        self.rows_to_cache(lane, self.prompts[lane].len().saturating_sub(1), [snap])
    }

    fn rows_to_cache(&self, lane: usize, rows: usize, snaps: impl IntoIterator<Item = u32>) -> ToCache {
        let pages = self.page_rows[lane][..rows.div_ceil(BLOCK)].to_vec();
        ToCache { pages, rows, snaps: snaps.into_iter().map(|s| s as usize).collect() }
    }

    /// The request in `lane` finished normally: caches its prompt (pages and
    /// the snapshots its prefill took) and stops the lane.
    pub fn finish(&mut self, mb: &mut Mailbox, lane: usize) {
        let prompt = std::mem::take(&mut self.prompts[lane]);
        let snaps = std::mem::take(&mut self.taken[lane]);
        let df = self.decode_from(lane, prompt.len());
        // Cache only the prompt: generated tokens are not reused across requests.
        let rejected = self.cache.insert_from(&prompt, &self.page_rows[lane], &snaps, &mut self.pages, df);
        self.snaps.release_all(&rejected);
        self.stop(mb, lane);
    }

    /// As [`finish`](Self::finish), and also caches the completion:
    /// `committed` (the prompt and the generated tokens the model was fed, not
    /// the last one) with snapshot `snap`, which holds the lane's folded state at
    /// exactly `committed.len()` and whose reference the cache takes over.
    pub fn finish_completion(&mut self, mb: &mut Mailbox, lane: usize, committed: &[u32], snap: u32) {
        let prompt = std::mem::take(&mut self.prompts[lane]);
        let snaps = std::mem::take(&mut self.taken[lane]);
        debug_assert!(committed.starts_with(&prompt[..prompt.len().min(committed.len())]));
        let df = self.decode_from(lane, prompt.len());
        let rejected = self.cache.insert_from(&prompt, &self.page_rows[lane], &snaps, &mut self.pages, df);
        self.snaps.release_all(&rejected);
        if let Some(s) = self.cache.insert_completion_from(committed, &self.page_rows[lane], snap, &mut self.pages, df) {
            self.snaps.release(s);
        }
        self.stop(mb, lane);
    }

    /// The first block of lane `lane`'s sequence holding, or computed from, a row the decode kernels
    /// wrote: the block of the prompt's last row, which the first round feeds (`n_prompt - 1`),
    /// or the lane's decode floor if lower. Blocks before it were prefill-written (or are the cache's
    /// own prefill-written pages, restored).
    fn decode_from(&self, lane: usize, n_prompt: usize) -> usize {
        (n_prompt.saturating_sub(1) / BLOCK).min(self.decode_floor[lane])
    }

    /// Cancels the request in `lane` (nothing is cached).
    pub fn cancel(&mut self, mb: &mut Mailbox, lane: usize) {
        self.prompts[lane].clear();
        let snaps = std::mem::take(&mut self.taken[lane]);
        self.snaps.release_all(&snaps.iter().map(|&(_, s)| s).collect::<Vec<_>>());
        self.stop(mb, lane);
    }

    fn stop(&mut self, mb: &mut Mailbox, lane: usize) {
        // A stopped lane grows no more: its promise returns now.
        self.reserve[lane] = 0;
        self.limit[lane] = 0;
        if let Some(res) = self.lanes.stop(mb, lane) {
            self.page_rows[lane].clear();
            release(res, &mut self.pages, &mut self.state_slots, &mut self.ple_slots);
        }
    }

    /// The device applied every op up to `applied`: frees stopped lanes.
    pub fn on_applied(&mut self, applied: u32) -> Vec<usize> {
        let freed = self.lanes.on_applied(applied);
        freed
            .into_iter()
            .map(|(lane, res)| {
                self.page_rows[lane].clear();
                release(res, &mut self.pages, &mut self.state_slots, &mut self.ple_slots);
                lane
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Config {
        Config { pages: 600, pages_per_lane: 260, snapshots: 24 }
    }

    /// The snap_retention setting: the model defaults, and the values the reader accepts and refuses.
    #[test]
    fn retention_setting_values_and_model_defaults() {
        assert_eq!(Retention::model_default(true), Retention::Recent2);
        assert_eq!(Retention::model_default(false), Retention::Recent2, "Qwen3.8 defaults to Recent2 since v1.1");
        assert_eq!(Retention::default(), Retention::Lru, "the library default stays Lru");
        for d in [Retention::Lru, Retention::Recent2] {
            assert_eq!(Retention::from_setting(None, d), Ok(d));
            assert_eq!(Retention::from_setting(Some(""), d), Ok(d));
            assert_eq!(Retention::from_setting(Some("lru"), d), Ok(Retention::Lru));
            assert_eq!(Retention::from_setting(Some("recent2"), d), Ok(Retention::Recent2));
            for v in ["LRU", "Recent2", "recent", " lru", "lru ", "0", "1"] {
                let e = Retention::from_setting(Some(v), d).unwrap_err();
                assert!(e.contains("DGX_SNAP_RETENTION") && e.contains(&format!("{v:?}")), "{v}: {e}");
            }
        }
    }

    fn prompt(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| (i.wrapping_mul(2654435761) ^ seed) % 50_000).collect()
    }

    #[test]
    fn admit_run_finish_hit_and_cancel() {
        let mut s = Scheduler::new(cfg());
        let mut mb = Box::<Mailbox>::default();
        let p = prompt(1, 5000);
        let a = s.admit(1, &p).unwrap();
        assert_eq!((a.restored, a.restore_from), (0, None));
        assert_eq!(a.snapshots.iter().map(|x| x.0).collect::<Vec<_>>(), vec![2048, 4096]);
        assert_eq!(a.pages.len(), (5000 + ROUND_TOKENS).div_ceil(BLOCK) + 1);
        s.start(&mut mb, a.lane, LaneParams::default());
        // Generation grows the row a page at a time.
        assert!(s.grow(a.lane, 5000).unwrap().is_empty());
        assert_eq!(s.grow(a.lane, 5000 + 64).unwrap().len(), 1);
        s.finish(&mut mb, a.lane);
        assert_eq!(s.on_applied(mb.posted), vec![a.lane]);
        assert_eq!(s.cache.snapshots(), 2);

        // The same prompt hits the 4096 snapshot.
        let b = s.admit(2, &p).unwrap();
        assert_eq!(b.restored, 4096);
        assert!(b.snapshots.is_empty());
        s.restored(b.restore_from.unwrap());
        // Cancel while prefilling: freed at once, nothing posted.
        let posted = mb.posted;
        s.cancel(&mut mb, b.lane);
        assert_eq!(mb.posted, posted);

        // Everything returns when the cache is cleared.
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (600, 24));
        assert_eq!((s.state_slots.free_count(), s.ple_slots.free_count()), (6, 6));
    }

    /// Completions restored just below, at and just above a 2,048-token
    /// boundary, with the follow-up's prefill crossing the next boundary. Only a
    /// restore on a block boundary takes snapshot slots: the engine snapshots no
    /// pass that starts mid-page (a slot it never fills must not be cached).
    #[test]
    fn restores_near_a_snapshot_boundary_take_slots_only_when_page_aligned() {
        // (committed length, follow-up length, snapshot slot positions expected)
        let cases = [
            (1984, 2300, vec![2048]), // block-aligned, crossing 2048: a slot there
            (2040, 2300, vec![]),     // mid-page just below 2048, crossing it: none
            (2048, 4200, vec![4096]), // on the boundary, crossing 4096
            (2056, 2300, vec![]),     // mid-page just above 2048
            (1494, 2125, vec![]),     // the soak's case (block I)
        ];
        for (l, follow, want) in cases {
            let mut s = Scheduler::new(cfg());
            let mut mb = Box::<Mailbox>::default();
            let p = prompt(40, l - 100);
            let a = s.admit(1, &p).unwrap();
            s.start(&mut mb, a.lane, LaneParams::default());
            let reply = prompt(41, 101);
            s.grow(a.lane, l + 1).unwrap();
            let committed: Vec<u32> = p.iter().chain(&reply[..100]).copied().collect();
            assert_eq!(committed.len(), l);
            let snap = s.alloc_snapshot().unwrap();
            s.finish_completion(&mut mb, a.lane, &committed, snap);
            s.on_applied(mb.posted);
            let mut q = committed.clone();
            q.extend(prompt(42, follow - l));
            let b = s.admit(2, &q).unwrap();
            assert_eq!(b.restored, l, "committed {l}");
            assert_eq!(b.cow.is_some(), l % BLOCK != 0, "committed {l}");
            assert_eq!(b.snapshots.iter().map(|x| x.0).collect::<Vec<_>>(), want, "committed {l}");
            if let Some((src, _)) = b.cow {
                s.cow_done(src);
            }
            s.restored(b.restore_from.unwrap());
            s.cancel(&mut mb, b.lane);
            s.on_applied(mb.posted);
            s.cache.clear(&mut s.pages, &mut s.snaps);
            assert_eq!((s.pages.free_count(), s.snaps.free_count()), (600, 24), "committed {l}");
        }
    }

    /// A prompt holding every snapshot slot still caches its completion,
    /// in its own shallowest boundary's slot; a follow-up restores at the committed
    /// length, and every reference returns when the cache is cleared.
    #[test]
    fn completion_of_a_prompt_holding_every_slot_takes_its_shallowest_snapshot() {
        let mut s = Scheduler::new(Config { pages: 600, pages_per_lane: 260, snapshots: 4 });
        let mut mb = Box::<Mailbox>::default();
        let p = prompt(50, 12_000); // boundaries 2048..10240: five, the pool has four
        let a = s.admit(1, &p).unwrap();
        assert_eq!(a.snapshots.iter().map(|x| x.0).collect::<Vec<_>>(), vec![4096, 6144, 8192, 10240]);
        assert_eq!(s.snaps.free_count(), 0);
        assert_eq!(s.alloc_snapshot(), None);
        s.start(&mut mb, a.lane, LaneParams::default());
        let reply = prompt(51, 41);
        s.grow(a.lane, 12_041).unwrap();
        let committed: Vec<u32> = p.iter().chain(&reply[..40]).copied().collect();
        let snap = s.alloc_snapshot_for(a.lane).unwrap();
        assert_eq!(snap, a.snapshots[0].1, "the shallowest boundary's slot");
        s.finish_completion(&mut mb, a.lane, &committed, snap);
        s.on_applied(mb.posted);
        assert_eq!((s.cache.completions(), s.cache.snapshots()), (1, 4));
        let mut q = committed.clone();
        q.extend(prompt(52, 30));
        let b = s.admit(2, &q).unwrap();
        assert_eq!(b.restored, committed.len());
        if let Some((src, _)) = b.cow {
            s.cow_done(src);
        }
        s.restored(b.restore_from.unwrap());
        s.cancel(&mut mb, b.lane);
        s.on_applied(mb.posted);
        // The prompt alone still restores at its deepest kept boundary.
        let c = s.admit(3, &p).unwrap();
        assert_eq!(c.restored, 10240);
        s.restored(c.restore_from.unwrap());
        s.cancel(&mut mb, c.lane);
        s.on_applied(mb.posted);
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (600, 4));
    }

    /// A prompt's end cached at its start restores the same prompt one token
    /// short, while the first lane still runs; references balance after both finish.
    #[test]
    fn prompt_end_cached_at_start_restores_an_identical_prompt() {
        let mut s = Scheduler::new(cfg());
        let mut mb = Box::<Mailbox>::default();
        let p = prompt(60, 5000);
        let a = s.admit(1, &p).unwrap();
        s.start(&mut mb, a.lane, LaneParams::default());
        let snap = s.alloc_snapshot_for(a.lane).unwrap();
        assert!(s.cache_prompt_end(a.lane, snap));
        // Running lane: the same prompt hits its end (4999 tokens, mid-page: a copied tail page).
        let b = s.admit(2, &p).unwrap();
        assert_eq!(b.restored, 4999);
        assert!(b.cow.is_some() && b.snapshots.is_empty());
        let (src, _) = b.cow.unwrap();
        s.cow_done(src);
        s.restored(b.restore_from.unwrap());
        // A second copy of the same end is not adopted.
        let snap2 = s.alloc_snapshot_for(b.lane).unwrap();
        assert!(!s.cache_prompt_end(b.lane, snap2));
        s.start(&mut mb, b.lane, LaneParams::default());
        s.grow(a.lane, 5100).unwrap();
        s.finish(&mut mb, a.lane);
        s.finish(&mut mb, b.lane);
        s.on_applied(mb.posted);
        assert_eq!(s.cache.completions(), 1);
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (600, 24));
    }

    /// Page assignment: lanes restored from the same completion and a
    /// fresh lane admitted together (one packed pass) share only the cached full
    /// pages, read-only below every restored length; every page a lane will write
    /// (from its restored length on, its copy-on-write page included) is its own,
    /// and none is a cached page.
    #[test]
    fn restored_and_fresh_lanes_never_share_a_page_they_write() {
        let mut s = Scheduler::new(cfg());
        let mut mb = Box::<Mailbox>::default();
        // A shared system prompt (8 blocks) and a 150-token reply, cached as a completion.
        let p = prompt(11, 520);
        let a = s.admit(1, &p).unwrap();
        s.start(&mut mb, a.lane, LaneParams::default());
        let reply = prompt(12, 150);
        s.grow(a.lane, 520 + 150).unwrap();
        let committed: Vec<u32> = p.iter().chain(&reply[..149]).copied().collect();
        let snap = s.alloc_snapshot().unwrap();
        s.finish_completion(&mut mb, a.lane, &committed, snap);
        s.on_applied(mb.posted);
        // Three follow-ups of that conversation and one unrelated prompt, admitted together.
        let mut adms = Vec::new();
        for k in 0..3u32 {
            let mut q = committed.clone();
            q.extend(prompt(20 + k, 40 + 10 * k as usize));
            adms.push((s.admit(10 + k as u64, &q).unwrap(), q.len()));
        }
        let fresh = prompt(30, 600);
        adms.push((s.admit(20, &fresh).unwrap(), fresh.len()));
        let cached: std::collections::HashSet<u32> = adms[..3].iter().flat_map(|(a, _)| a.pages[..a.restored / BLOCK].iter().copied()).collect();
        let mut written = std::collections::HashSet::new();
        for (a, len) in &adms {
            // Read-only: the full blocks below the restored length.
            let first_written = a.restored / BLOCK;
            assert_eq!(a.pages.len(), (len + ROUND_TOKENS).div_ceil(BLOCK) + 1);
            if a.restored > 0 {
                assert_eq!(a.restored, committed.len());
                let (src, dst) = a.cow.unwrap();
                assert_eq!(dst, a.pages[first_written]);
                assert!(!cached.contains(&dst) && dst != src);
            }
            for &pg in &a.pages[first_written..] {
                assert!(!cached.contains(&pg), "lane {} writes cached page {pg}", a.lane);
                assert!(written.insert(pg), "page {pg} written by two lanes");
            }
        }
        for (a, _) in &adms {
            if let Some((src, _)) = a.cow {
                s.cow_done(src);
            }
            if let Some(r) = a.restore_from {
                s.restored(r);
            }
            s.cancel(&mut mb, a.lane);
        }
        s.on_applied(mb.posted);
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (600, 24));
    }

    /// Prompt-end caching with the turn cache: a 32,744-token prompt fills a
    /// 16-slot pool (15 boundaries and its prompt end); caching its finished turn must
    /// not evict the prompt end, so the identical prompt restores one token short.
    #[test]
    fn prompt_end_survives_caching_the_turn_with_a_full_pool() {
        let mut s = Scheduler::new(Config { pages: 1200, pages_per_lane: 540, snapshots: 16 });
        let mut mb = Box::<Mailbox>::default();
        let p = prompt(61, 32_744);
        let a = s.admit(1, &p).unwrap();
        assert_eq!(a.snapshots.len(), 15);
        s.start(&mut mb, a.lane, LaneParams::default());
        let snap = s.alloc_snapshot_for(a.lane).unwrap();
        assert!(s.cache_prompt_end(a.lane, snap));
        assert_eq!(s.snaps.free_count(), 0);
        // 64 tokens generated: the model was fed the prompt and 63 of them.
        let reply = prompt(62, 64);
        s.grow(a.lane, p.len() + 64).unwrap();
        let committed: Vec<u32> = p.iter().chain(&reply[..63]).copied().collect();
        let t = s.alloc_snapshot_for(a.lane).unwrap();
        s.finish_completion(&mut mb, a.lane, &committed, t);
        s.on_applied(mb.posted);
        assert_eq!(s.cache.completions(), 2);
        let b = s.admit(2, &p).unwrap();
        assert_eq!(b.restored, p.len() - 1);
        assert_eq!(b.restore_from, Some(snap));
        s.restored(b.restore_from.unwrap());
        if let Some((src, _)) = b.cow {
            s.cow_done(src);
        }
        s.cancel(&mut mb, b.lane);
        s.on_applied(mb.posted);
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (1200, 16));
    }

    /// A finished turn cached at its committed length; the follow-up
    /// (the same tokens, then more) restores there, copying the partial page.
    #[test]
    fn completion_hit_restores_at_the_committed_length_with_a_copied_tail_page() {
        let mut s = Scheduler::new(cfg());
        let mut mb = Box::<Mailbox>::default();
        let p = prompt(7, 700);
        let a = s.admit(1, &p).unwrap();
        assert!(a.snapshots.is_empty() && a.cow.is_none());
        s.start(&mut mb, a.lane, LaneParams::default());
        // 150 tokens generated: the model was fed the prompt and 149 of them.
        let reply = prompt(8, 150);
        assert!(s.grow(a.lane, 700 + 150).unwrap().len() <= 2);
        let committed: Vec<u32> = p.iter().chain(&reply[..149]).copied().collect();
        let snap = s.alloc_snapshot().unwrap();
        s.finish_completion(&mut mb, a.lane, &committed, snap);
        s.on_applied(mb.posted);
        assert_eq!(s.cache.completions(), 1);

        // Turn 2: the committed sequence, the stop token, a new user message.
        let mut p2 = committed.clone();
        p2.extend(prompt(9, 80));
        let b = s.admit(2, &p2).unwrap();
        assert_eq!(b.restored, committed.len());
        assert_eq!(b.restore_from, Some(snap));
        let (src, dst) = b.cow.unwrap();
        assert_eq!(dst, b.pages[committed.len() / BLOCK]);
        assert_ne!(src, dst);
        s.restored(b.restore_from.unwrap());
        s.cow_done(src);
        // A prompt that diverges inside the completion does not hit it.
        let mut p3 = committed[..760].to_vec();
        p3.extend(prompt(10, 100));
        let c = s.admit(3, &p3).unwrap();
        assert_eq!((c.restored, c.cow), (0, None));
        s.cancel(&mut mb, c.lane);
        s.cancel(&mut mb, b.lane);
        s.on_applied(mb.posted);

        // Every page and snapshot returns.
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (600, 24));
    }

    /// The replay case: a 2,048-token prompt's last row closes block 31, so its finish
    /// flags block 31 alone. A longer prompt, prefilled cold through block 31, replaces its page.
    #[test]
    fn only_the_last_prompt_row_block_is_flagged_and_a_cold_prefill_replaces_it() {
        let mut s = Scheduler::new(cfg());
        let mut mb = Box::<Mailbox>::default();
        let p = prompt(11, 2048);
        let a = s.admit(1, &p).unwrap();
        assert!(a.snapshots.is_empty());
        s.start(&mut mb, a.lane, LaneParams::default());
        s.finish(&mut mb, a.lane);
        s.on_applied(mb.posted);
        let path = s.cache.path_pages(&p);
        assert_eq!(path.len(), 32);
        assert!(path[..31].iter().all(|&(_, d)| !d) && path[31] == (a.pages[31], true));

        let mut p2 = p.clone();
        p2.extend(prompt(12, 200));
        let b = s.admit(2, &p2).unwrap();
        assert_eq!(b.restored, 0);
        s.start(&mut mb, b.lane, LaneParams::default());
        s.finish(&mut mb, b.lane);
        s.on_applied(mb.posted);
        let path = s.cache.path_pages(&p2);
        assert_eq!(s.cache.page_swaps(), 1);
        assert_eq!(path[31], (b.pages[31], false));
        assert!(path[..31].iter().zip(&a.pages).all(|(&(pg, d), &w)| pg == w && !d));
        // Block 35 holds b's last prompt row (2247) but is partial, so not cached; 32 to 34 are prefill.
        assert_eq!(path.len(), 35);
        assert!(path[32..].iter().all(|&(_, d)| !d));

        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (600, 24));
    }

    /// DGX_DECODE_PAGE_SWAP=0: the same two prompts as above flag block 31, but no page is
    /// replaced; the cache keeps the first lane's decode-written page, as before the page swap.
    #[test]
    fn decode_page_swap_off_flags_but_never_replaces() {
        let mut s = Scheduler::new(cfg());
        s.cache.set_decode_page_swap(false);
        let mut mb = Box::<Mailbox>::default();
        let p = prompt(11, 2048);
        let a = s.admit(1, &p).unwrap();
        s.start(&mut mb, a.lane, LaneParams::default());
        s.finish(&mut mb, a.lane);
        s.on_applied(mb.posted);
        assert_eq!(s.cache.path_pages(&p)[31], (a.pages[31], true));

        let mut p2 = p.clone();
        p2.extend(prompt(12, 200));
        let b = s.admit(2, &p2).unwrap();
        s.start(&mut mb, b.lane, LaneParams::default());
        s.finish(&mut mb, b.lane);
        s.on_applied(mb.posted);
        let path = s.cache.path_pages(&p2);
        assert_eq!(s.cache.page_swaps(), 0);
        assert_eq!(path[31], (a.pages[31], true));
        assert!(path[..31].iter().zip(&a.pages).all(|(&(pg, d), &w)| pg == w && !d));

        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (600, 24));
    }

    /// The same through the scheduler. Turn 1 (700 tokens) ends with a 150-token reply. Its
    /// prompt's last row (699) is in block 10, a partial block, so the decode-written blocks
    /// arrive with the completion (10 to 12). Turn 2 restores through them, and the cache is
    /// evicted while it runs: its finish must still flag blocks 10 on (they hold turn 1's decode
    /// rows, or rows computed from them). A cold lane over the first 832 tokens then replaces
    /// blocks 10 and 11 with its prefill pages, but not block 12, which holds its own last row.
    #[test]
    fn decode_flags_survive_eviction_and_cold_prefill_replaces_them() {
        let mut s = Scheduler::new(cfg());
        let mut mb = Box::<Mailbox>::default();
        let p = prompt(7, 700);
        let a = s.admit(1, &p).unwrap();
        s.start(&mut mb, a.lane, LaneParams::default());
        let reply = prompt(8, 150);
        assert!(s.grow(a.lane, 700 + 150).unwrap().len() <= 2);
        let committed: Vec<u32> = p.iter().chain(&reply[..149]).copied().collect();
        let snap = s.alloc_snapshot().unwrap();
        s.finish_completion(&mut mb, a.lane, &committed, snap);
        s.on_applied(mb.posted);
        let path = s.cache.path_pages(&committed);
        assert_eq!(path.len(), 13);
        assert!(path[..10].iter().all(|&(_, d)| !d) && path[10..].iter().all(|&(_, d)| d));

        // Turn 2 restores at the completion, through blocks 10 to 12.
        let mut p2 = committed.clone();
        p2.extend(prompt(9, 80));
        let b = s.admit(2, &p2).unwrap();
        assert_eq!(b.restored, committed.len());
        let (src, _) = b.cow.unwrap();
        s.restored(b.restore_from.unwrap());
        s.cow_done(src);
        s.start(&mut mb, b.lane, LaneParams::default());
        // Page pressure evicts the whole cache while turn 2 runs.
        s.cache.clear(&mut s.pages, &mut s.snaps);
        s.finish(&mut mb, b.lane);
        s.on_applied(mb.posted);
        let path = s.cache.path_pages(&p2);
        assert_eq!(path.len(), 14);
        assert!(path.iter().zip(&b.pages).all(|(&(pg, _), &w)| pg == w));
        assert!(path[..10].iter().all(|&(_, d)| !d) && path[10..].iter().all(|&(_, d)| d));

        // A cold lane over the first 832 tokens (its last row, 831, in block 12).
        let q = committed[..832].to_vec();
        let e = s.admit(3, &q).unwrap();
        assert_eq!(e.restored, 0);
        s.start(&mut mb, e.lane, LaneParams::default());
        s.finish(&mut mb, e.lane);
        s.on_applied(mb.posted);
        let path = s.cache.path_pages(&q);
        assert_eq!(s.cache.page_swaps(), 2);
        assert!(path[..10].iter().zip(&b.pages).all(|(&(pg, d), &w)| pg == w && !d));
        assert_eq!((path[10], path[11]), ((e.pages[10], false), (e.pages[11], false)));
        assert_eq!(path[12], (b.pages[12], true));

        // Every page and snapshot returns.
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (600, 24));
    }

    #[test]
    fn short_snapshot_pool_keeps_the_deepest_and_never_steals_a_held_snapshot() {
        let mut s = Scheduler::new(Config { pages: 6000, pages_per_lane: 2100, snapshots: 4 });
        let mut mb = Box::<Mailbox>::default();
        let p = prompt(5, 20_000);
        let a = s.admit(1, &p).unwrap();
        // 9 boundaries, 4 slots: the 4 deepest.
        assert_eq!(a.snapshots.iter().map(|x| x.0).collect::<Vec<_>>(), vec![12288, 14336, 16384, 18432]);
        s.start(&mut mb, a.lane, LaneParams::default());
        s.finish(&mut mb, a.lane);
        s.on_applied(mb.posted);
        // A longer follow-up hits 18432 and holds it while it takes slots past the hit,
        // evicting the other cached snapshots (and only freeing real slots).
        let mut q = p.clone();
        q.extend(prompt(6, 6000));
        let b = s.admit(2, &q).unwrap();
        assert_eq!(b.restored, 18432);
        assert_eq!(b.snapshots.iter().map(|x| x.0).collect::<Vec<_>>(), vec![20480, 22528, 24576]);
        s.restored(b.restore_from.unwrap());
    }

    #[test]
    fn eight_lane_scheduler_admits_eight_then_no_lane() {
        // An 8-lane engine gets an 8-lane scheduler: all 8 streams are admitted, none queued.
        let mut s = Scheduler::with_lanes(Config { pages: 4000, pages_per_lane: 260, snapshots: 24 }, 8);
        let mut mb = Box::<Mailbox>::default();
        let mut seen = Vec::new();
        for i in 0..8 {
            let a = s.admit(i, &prompt(i as u32, 500)).unwrap();
            s.start(&mut mb, a.lane, LaneParams::default());
            seen.push(a.lane);
        }
        seen.sort();
        assert_eq!(seen, (0..8).collect::<Vec<_>>());
        assert_eq!(s.admit(9, &prompt(9, 100)), Err(AdmitError::NoLane));
        // The default stays the shipped engine's 6 lanes.
        assert_eq!(LaneTable::new().len(), crate::lane::DEFAULT_LANES);
    }

    #[test]
    fn six_lanes_then_no_lane_and_page_pressure_evicts_the_cache() {
        let mut s = Scheduler::new(Config { pages: 400, pages_per_lane: 260, snapshots: 24 });
        let mut mb = Box::<Mailbox>::default();
        let mut lanes = Vec::new();
        for i in 0..6 {
            let a = s.admit(i, &prompt(i as u32, 2000)).unwrap();
            s.start(&mut mb, a.lane, LaneParams::default());
            lanes.push(a.lane);
        }
        assert_eq!(s.admit(9, &prompt(9, 100)), Err(AdmitError::NoLane));
        for l in lanes {
            s.finish(&mut mb, l);
        }
        s.on_applied(mb.posted);
        // 6 x 33 pages are cached; a long prompt evicts them to make room.
        assert!(s.cache.len() > 0);
        let a = s.admit(10, &prompt(77, 16000)).unwrap();
        assert_eq!(a.pages.len(), (16000 + ROUND_TOKENS).div_ceil(BLOCK) + 1);
        assert_eq!(s.admit(11, &prompt(78, 16000)), Err(AdmitError::NoPages));
    }

    // Admission reserves each request's worst case. 600 pages; a 5,000-token
    // prompt takes (5000 + 32) / 64 + 1 = 80 pages now and 127 at 3,000 new tokens (47 promised).
    fn worst_case_four(s: &mut Scheduler) -> Vec<usize> {
        (0..4).map(|i| s.admit_reserving(i, &prompt(100 + i as u32, 5000), 3000).unwrap().lane).collect()
    }

    #[test]
    fn reserving_admits_only_what_can_finish_and_grow_never_runs_dry() {
        let mut s = Scheduler::with_lanes(cfg(), 8);
        let mut mb = Box::<Mailbox>::default();
        let lanes = worst_case_four(&mut s);
        assert_eq!(s.reserve.iter().map(|&r| r as usize).sum::<usize>(), 4 * 47);
        // A fifth needs 127 on top of 4 x 47 promised: 315 > 280 free. Plain admit would take it (80 <= 280).
        assert_eq!(s.admit_reserving(9, &prompt(9, 5000), 3000), Err(AdmitError::NoPages));
        for &l in &lanes {
            s.start(&mut mb, l, LaneParams::default());
        }
        // Every lane grows to its full length, round by round, interleaved.
        for len in (5000..=8000).step_by(32) {
            for &l in &lanes {
                assert!(s.grow(l, len).is_some(), "lane {l} ran dry at {len}");
            }
        }
        for &l in &lanes {
            assert_eq!(s.page_rows[l].len(), 127);
        }
        assert!(s.reserve.iter().all(|&r| r == 0));
        assert_eq!(s.pages.free_count(), 600 - 4 * 127);
    }

    #[test]
    fn a_cancelled_lane_returns_its_promise() {
        let mut s = Scheduler::with_lanes(cfg(), 8);
        let mut mb = Box::<Mailbox>::default();
        let lanes = worst_case_four(&mut s);
        assert_eq!(s.admit_reserving(9, &prompt(9, 5000), 3000), Err(AdmitError::NoPages));
        // Cancel while prefilling: pages and promise return at once.
        s.cancel(&mut mb, lanes[0]);
        assert!(s.admit_reserving(9, &prompt(9, 5000), 3000).is_ok());
    }

    #[test]
    fn a_finished_lane_returns_its_promise_and_its_cached_pages_evict() {
        let mut s = Scheduler::with_lanes(cfg(), 8);
        let mut mb = Box::<Mailbox>::default();
        let lanes = worst_case_four(&mut s);
        for &l in &lanes {
            s.start(&mut mb, l, LaneParams::default());
        }
        s.finish(&mut mb, lanes[0]);
        assert_eq!(s.reserve[lanes[0]], 0);
        s.on_applied(mb.posted);
        // Lane 0's prompt pages stay cached; admission evicts them for a fifth worst case.
        assert!(s.admit_reserving(9, &prompt(9, 5000), 3000).is_ok());
    }

    #[test]
    fn past_the_reservation_cap_growth_uses_free_pages_then_reports_exhaustion() {
        // A 400-page pool and a 600-page lane row: the pool runs out before the row does.
        let mut s = Scheduler::with_lanes(Config { pages: 400, pages_per_lane: 600, snapshots: 24 }, 8);
        let mut mb = Box::<Mailbox>::default();
        // No max_tokens: the server passes the rest of the context; the promise stops at RESERVE_MAX_NEW.
        let a = s.admit_reserving(1, &prompt(1, 1000), 262_000).unwrap();
        assert_eq!(s.reserve[a.lane] as usize, (1000 + RESERVE_MAX_NEW + ROUND_TOKENS).div_ceil(BLOCK) + 1 - a.pages.len());
        s.start(&mut mb, a.lane, LaneParams::default());
        // Within the promise every round grows.
        let mut len = 1000;
        while len <= 1000 + RESERVE_MAX_NEW {
            assert!(s.grow(a.lane, len).is_some(), "ran dry inside the promise at {len}");
            len += 32;
        }
        assert_eq!(s.reserve[a.lane], 0);
        // Past it the lane takes free pages until the pool is empty; then grow reports exhaustion
        // (None: the worker's page_error sends an Error event and stops the lane Cancelled, never Length).
        let mut empty_at = None;
        while len < 600 * BLOCK {
            if s.grow(a.lane, len).is_none() {
                empty_at = Some(len);
                break;
            }
            len += 32;
        }
        assert!(empty_at.expect("the 400-page pool runs out before the 600-page row") > 1000 + RESERVE_MAX_NEW);
        assert_eq!(s.pages.free_count(), 0);
    }

    #[test]
    fn a_lane_past_its_promise_is_promised_its_next_chunk_so_a_long_admission_waits() {
        // A lane with max_tokens 40,000 grows past its first promise (16,384 tokens) while a
        // long prompt arrives that needs nearly every free page. Before the renewal the long was admitted and the
        // lane failed with 'KV pages exhausted' a few pages later; now the lane's next chunk counts as taken.
        let mut s = Scheduler::with_lanes(Config { pages: 1000, pages_per_lane: 800, snapshots: 24 }, 8);
        let mut mb = Box::<Mailbox>::default();
        let a = s.admit_reserving(1, &prompt(1, 1000), 40_000).unwrap();
        s.start(&mut mb, a.lane, LaneParams::default());
        let mut len = 1000;
        while len <= 1000 + RESERVE_MAX_NEW + 64 {
            assert!(s.grow(a.lane, len).is_some(), "ran dry at {len}");
            len += 32;
        }
        let renewed = s.reserve[a.lane] as usize;
        assert!(renewed > 0, "the used-up promise was renewed");
        let (free, promised) = s.pages_free_promised();
        assert_eq!(promised, renewed);
        // A prompt needing all but 2 of the free pages (max_tokens 1): it fits the free pages, not the free pages
        // above the lane's promise. It waits (NoPages) instead of starting.
        let long = (free - 2 - 1) * BLOCK - ROUND_TOKENS - BLOCK;
        assert!(s.admit_need(long, 1) <= free);
        assert!(!s.fits_now(long, 1));
        assert_eq!(s.admit_reserving(2, &prompt(2, long), 1), Err(AdmitError::NoPages));
        // The lane grows through its renewed chunk without running dry.
        let end = len + RESERVE_MAX_NEW - 64;
        while len < end {
            assert!(s.grow(a.lane, len).is_some(), "ran dry inside the renewed promise at {len}");
            len += 32;
        }
        // Once the lane is done, the long is admitted (the lane's cached pages evict).
        s.finish(&mut mb, a.lane);
        s.on_applied(mb.posted);
        assert!(s.admit_reserving(2, &prompt(2, long), 1).is_ok());
    }

    #[test]
    fn a_lane_within_its_promise_never_renews() {
        // Every standard cell's max_tokens is within RESERVE_MAX_NEW: the renewal never adds a page, so admission
        // and growth are as before: the renewal costs normal loads nothing.
        for &max_new in &[1usize, 16, 1000, 3000, RESERVE_MAX_NEW - 1, RESERVE_MAX_NEW] {
            let mut s = Scheduler::with_lanes(Config { pages: 4000, pages_per_lane: 800, snapshots: 24 }, 8);
            let mut mb = Box::<Mailbox>::default();
            let lanes: Vec<usize> = (0..4).map(|i| s.admit_reserving(i, &prompt(100 + i as u32, 5000 + 7 * i as usize), max_new).unwrap().lane).collect();
            let first: Vec<u32> = lanes.iter().map(|&l| s.reserve[l]).collect();
            for &l in &lanes {
                s.start(&mut mb, l, LaneParams::default());
            }
            for len in (5000..=5000 + max_new + 7 * 3).step_by(8) {
                for (i, &l) in lanes.iter().enumerate() {
                    let before = s.reserve[l];
                    let lane_len = len.min(5000 + 7 * i + max_new);
                    assert!(s.grow(l, lane_len).is_some());
                    assert!(s.reserve[l] <= before, "max_new {max_new}: lane {l} promise grew at {lane_len}");
                }
            }
            for (i, &l) in lanes.iter().enumerate() {
                let p = 5000 + 7 * i;
                assert_eq!(s.page_rows[l].len(), (p + max_new + ROUND_TOKENS).div_ceil(BLOCK) + 1, "max_new {max_new}");
                assert!(s.reserve[l] <= first[i]);
            }
        }
    }

    #[test]
    fn a_renewal_that_does_not_fit_leaves_the_loud_error_for_a_dry_pool() {
        // A lane past its promise whose next chunk does not fit grows from free pages and, when the pool is dry,
        // gets None (the worker's 'KV pages exhausted' error), as before the renewal.
        let mut s = Scheduler::with_lanes(Config { pages: 400, pages_per_lane: 600, snapshots: 24 }, 8);
        let mut mb = Box::<Mailbox>::default();
        let a = s.admit_reserving(1, &prompt(1, 1000), 262_000).unwrap();
        s.start(&mut mb, a.lane, LaneParams::default());
        let mut len = 1000;
        let mut dry = None;
        while len < 600 * BLOCK {
            if s.grow(a.lane, len).is_none() {
                dry = Some(len);
                break;
            }
            len += 32;
        }
        assert!(dry.is_some());
        assert_eq!(s.pages.free_count(), 0);
        assert_eq!(s.reserve[a.lane], 0);
    }

    #[test]
    fn a_renewal_evicts_nothing() {
        // A lane past its promise tries the renewal at every growth, so the renewal must leave the prefix cache as it
        // is. The lane holds about 276 pages when its first promise is used up, and its next chunk is about 257. With
        // 800 pages, 312 of them cached, the chunk fits when the cached pages count: it is promised. With 520, 218 of
        // them cached, it does not fit even then: the lane has no promise and grows from free and evictable pages.
        for (pool, fits) in [(800u32, true), (520, false)] {
            let mut s = Scheduler::with_lanes(Config { pages: pool, pages_per_lane: 1200, snapshots: 24 }, 8);
            let mut mb = Box::<Mailbox>::default();
            let cached = warm_cache(&mut s, &mut mb, if fits { 20_000 } else { 14_000 });
            let a = s.admit_reserving(1, &prompt(1, 1000), 60_000).unwrap();
            s.start(&mut mb, a.lane, LaneParams::default());
            let mut len = 1000;
            while len <= 1000 + RESERVE_MAX_NEW + 64 {
                assert!(s.grow(a.lane, len).is_some(), "ran dry at {len}");
                assert_eq!(s.cache.len(), cached, "a growth at {len} evicted");
                len += 32;
            }
            let (free, promised) = s.pages_free_promised();
            assert!(free < 257, "free {free}: the chunk of about 257 pages does not fit in the free pages alone");
            assert_eq!(free + cached >= 257, fits, "free {free}, cached {cached}");
            assert_eq!(promised > 0, fits, "pool {pool}: promised {promised}, free {free}, cached {cached}");
        }
    }

    /// Runs and finishes one request of `n` prompt tokens, so its blocks are cached and nobody else holds them.
    fn warm_cache(s: &mut Scheduler, mb: &mut Mailbox, n: usize) -> usize {
        let c = s.admit_reserving(9, &prompt(9, n), 1).unwrap();
        s.start(mb, c.lane, LaneParams::default());
        s.finish(mb, c.lane);
        s.on_applied(mb.posted);
        assert_eq!(s.cache.len(), n / BLOCK);
        s.cache.len()
    }

    #[test]
    fn with_a_warm_cache_a_long_admission_waits_for_a_lane_past_its_promise() {
        // The state of a server that has worked for a while: the pool's pages are cached, few are free. A lane with
        // max_tokens 40,000 passes its first promise; then a prompt arrives that fits the pool only without the lane's
        // next chunk. It waits, and the lane grows to its limit. Before the renewal counted cached pages the prompt was
        // admitted and the lane failed with 'KV pages exhausted'.
        let mut s = Scheduler::with_lanes(Config { pages: 800, pages_per_lane: 1200, snapshots: 24 }, 8);
        let mut mb = Box::<Mailbox>::default();
        warm_cache(&mut s, &mut mb, 20_000);
        let limit = 41_000;
        let a = s.admit_reserving(1, &prompt(1, 1000), limit - 1000).unwrap();
        s.start(&mut mb, a.lane, LaneParams::default());
        let long = prompt(2, 24_000);
        for (i, len) in (1000..=limit).step_by(32).enumerate() {
            assert!(s.grow(a.lane, len).is_some(), "the lane ran dry at {len} of {limit}");
            if len > 1000 + RESERVE_MAX_NEW + 64 && i % 16 == 0 {
                assert_eq!(s.admit_reserving(2, &long, 1), Err(AdmitError::NoPages), "admitted at {len}");
            }
        }
        s.finish(&mut mb, a.lane);
        s.on_applied(mb.posted);
        assert!(s.admit_reserving(2, &long, 1).is_ok());
    }

    /// Checks the pool against a count from scratch: the pages only the cache holds, and that every promise can be kept.
    fn check_pages(s: &Scheduler, at: &str) {
        let held = s.cache.page_refs();
        let only_cache = held.iter().filter(|&(&p, &n)| s.pages.refs(p) == n).count();
        assert_eq!(s.pages.evictable_count() as usize, only_cache, "{at}: the evictable count");
        let (free, promised) = s.pages_free_promised();
        assert!(promised <= free + only_cache, "{at}: {promised} promised, {free} free, {only_cache} evictable");
    }

    /// Random admissions (cold, prefix hits, completion hits), growth, finishes and cancels on a pool that stays full
    /// of cached turns. After every step the promises fit in the free and evictable pages and the evictable count is
    /// what a count from scratch gives; now and then a copy is evicted empty, and exactly that many pages come free.
    /// No lane runs dry while it has a promise.
    #[test]
    fn random_run_with_a_warm_cache_keeps_every_promise() {
        struct Run {
            lane: usize,
            tokens: Vec<u32>,
            limit: usize,
            restore: Option<u32>,
            cow: Option<u32>,
            started: bool,
        }
        let (mut warm_renewals, mut refused, mut refused_warm, mut hits, mut copies, mut dry) = (0, 0, 0, 0, 0, 0);
        let (mut same, mut freed) = (0, 0);
        for seed in 1..=8u64 {
            let mut rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut next = |m: usize| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng % m as u64) as usize
            };
            let mut s = Scheduler::with_lanes(Config { pages: 1500, pages_per_lane: 900, snapshots: 12 }, 6);
            s.retention = if seed % 2 == 0 { Retention::Recent2 } else { Retention::Lru };
            let mut mb = Box::<Mailbox>::default();
            let mut runs: Vec<Run> = Vec::new();
            let mut turns: Vec<Vec<u32>> = Vec::new();
            // The last refused requests, each with the state's mark after it.
            let mut held: Vec<(StateMark, Vec<u32>, usize)> = Vec::new();
            for step in 0..500 {
                let at = format!("seed {seed} step {step}");
                // While the mark stays the same, a refused request is refused again; when it changed, it may be admitted.
                for (mark, p, max_new) in &held {
                    let again = s.clone().admit_reserving(u64::MAX, p, *max_new);
                    if s.state_mark() == *mark {
                        assert_eq!(again.err(), Some(AdmitError::NoPages), "{at}: admitted with the mark of its refusal");
                        same += 1;
                    } else {
                        freed += again.is_ok() as usize;
                    }
                }
                held.retain(|h| h.0 == s.state_mark());
                match next(10) {
                    0..=2 if runs.len() < 2 || next(6) == 0 => {
                        // A follow-up of a finished turn, or a new prompt.
                        let mut p = if !turns.is_empty() && next(3) > 0 { turns[next(turns.len())].clone() } else { prompt(next(6) as u32, 64 + next(20_000)) };
                        p.extend(prompt(next(1 << 20) as u32, 1 + next(300)));
                        let max_new = [1, 600, 20_000, 40_000, 40_000][next(5)];
                        let (n, id) = (p.len(), step as u64);
                        let fits = s.fits_now(n, max_new);
                        let was = (s.cache.len(), s.pages.free_count(), s.pages.evictable_count());
                        match s.admit_reserving(id, &p, max_new) {
                            Ok(a) => {
                                hits += (a.restored > 0) as usize;
                                runs.push(Run { lane: a.lane, tokens: p, limit: n + max_new, restore: a.restore_from, cow: a.cow.map(|c| c.0), started: false });
                            }
                            Err(AdmitError::NoPages) => {
                                assert!(!fits, "{at}: refused although it fits");
                                assert_eq!((s.cache.len(), s.pages.free_count(), s.pages.evictable_count()), was, "{at}: a refusal evicted");
                                refused += 1;
                                refused_warm += (was.0 > 0) as usize;
                                held.push((s.state_mark(), p, max_new));
                            }
                            Err(_) => {}
                        }
                    }
                    3 if !runs.is_empty() => {
                        let r = runs.swap_remove(next(runs.len()));
                        r.restore.into_iter().for_each(|x| s.restored(x));
                        r.cow.into_iter().for_each(|x| s.cow_done(x));
                        if !r.started || next(4) == 0 {
                            s.cancel(&mut mb, r.lane);
                        } else if let Some(snap) = s.alloc_snapshot_for(r.lane) {
                            s.finish_completion(&mut mb, r.lane, &r.tokens, snap);
                            turns.push(r.tokens);
                            if turns.len() > 8 {
                                turns.remove(0);
                            }
                        } else {
                            s.finish(&mut mb, r.lane);
                        }
                    }
                    4 => {
                        s.on_applied(mb.posted);
                    }
                    _ if !runs.is_empty() => {
                        let i = next(runs.len());
                        let r = &mut runs[i];
                        if !r.started {
                            r.restore.take().into_iter().for_each(|x| s.restored(x));
                            r.cow.take().into_iter().for_each(|x| s.cow_done(x));
                            if next(2) == 0 && let Some(snap) = s.alloc_snapshot_for(r.lane) {
                                s.cache_prompt_end(r.lane, snap);
                            }
                            s.start(&mut mb, r.lane, LaneParams::default());
                            r.started = true;
                        }
                        for k in 0..next(600) {
                            if r.tokens.len() >= r.limit {
                                break;
                            }
                            let had = s.reserve[r.lane];
                            let (cached, free) = (s.cache.len(), s.pages.free_count());
                            let new = s.grow(r.lane, r.tokens.len());
                            if k % 50 == 0 || s.reserve[r.lane] > had {
                                check_pages(&s, &at);
                            }
                            let Some(new) = new else {
                                assert_eq!(had, 0, "{at}: lane {} ran dry with {had} pages promised", r.lane);
                                dry += 1;
                                r.limit = r.tokens.len();
                                break;
                            };
                            if had <= new.len() as u32 && s.reserve[r.lane] > 0 && s.pages_free_promised().1 > s.pages.free_count() as usize {
                                warm_renewals += 1;
                                assert!(s.cache.len() == cached || (free as usize) < new.len() + s.promised_except(Some(r.lane)), "{at}: a renewal evicted");
                            }
                            let n = (1 + next(32)).min(r.limit - r.tokens.len());
                            let from = r.tokens.len() as u32;
                            r.tokens.extend((0..n as u32).map(|k| (from + k).wrapping_mul(7919) % 50_000));
                        }
                    }
                    _ => {}
                }
                check_pages(&s, &at);
                if step % 3 == 0 {
                    let reach = s.pages.free_count() + s.pages.evictable_count();
                    let (mut c, mut p, mut n) = (s.cache.clone(), s.pages.clone(), s.snaps.clone());
                    assert!(c.evict_for_pages(reach, &mut p, &mut n), "{at}: {reach} pages are within reach");
                    assert!(!c.evict_for_pages(reach + 1, &mut p, &mut n), "{at}: one page more is not");
                    assert_eq!((c.len(), p.free_count(), p.evictable_count()), (0, reach, 0), "{at}: the copy evicted empty");
                    copies += 1;
                }
            }
            for r in runs {
                r.restore.into_iter().for_each(|x| s.restored(x));
                r.cow.into_iter().for_each(|x| s.cow_done(x));
                s.cancel(&mut mb, r.lane);
            }
            s.on_applied(mb.posted);
            s.cache.clear(&mut s.pages, &mut s.snaps);
            assert_eq!((s.pages.free_count(), s.snaps.free_count(), s.pages.evictable_count()), (1500, 12, 0), "seed {seed}: all returned");
        }
        println!("{warm_renewals} renewals over cached pages, {refused} refusals ({refused_warm} with a warm cache), {hits} hits, {copies} copies evicted, {dry} lanes dry past their promise");
        println!("{same} tries again with the mark of the refusal, all refused; {freed} admitted once the mark had changed");
        assert!(warm_renewals > 20 && refused_warm > 20 && hits > 100 && copies > 1000, "the run no longer covers its cases");
        assert!(same > 20 && freed > 5, "the run no longer covers its cases: {same} same marks, {freed} admitted after a change");
    }

    #[test]
    fn what_fits_the_free_pages_is_admitted_also_as_a_completion_hit() {
        // Backfill admits a request that `fits_now` accepts. A completion hit copies a partial page and so needs one
        // page more in all than a cold admission, but no more free pages: at the exact edge it is still admitted.
        let mut s = Scheduler::with_lanes(Config { pages: 400, pages_per_lane: 400, snapshots: 8 }, 8);
        let mut mb = Box::<Mailbox>::default();
        let a = s.admit_reserving(1, &prompt(1, 5000), 100).unwrap();
        s.start(&mut mb, a.lane, LaneParams::default());
        assert!(s.grow(a.lane, 5030).is_some());
        let turn: Vec<u32> = prompt(1, 5000).into_iter().chain(prompt(2, 30)).collect();
        let snap = s.alloc_snapshot().unwrap();
        s.finish_completion(&mut mb, a.lane, &turn, snap);
        s.on_applied(mb.posted);
        let next: Vec<u32> = turn.iter().copied().chain(prompt(3, 40)).collect();
        // Another lane takes free pages until the follow-up's cold need is exactly what is left.
        let spare = s.pages.free_count() as usize - s.admit_need(next.len(), 1);
        let held = s.pages.alloc_n(spare).unwrap();
        assert!(s.fits_now(next.len(), 1));
        let cached = s.cache.len();
        let b = s.admit_reserving(2, &next, 1).expect("fits_now said yes");
        assert_eq!((b.restored, b.cow.is_some(), s.cache.len()), (turn.len(), true, cached), "a completion hit, nothing evicted");
        s.pages.release_all(&held);
    }

    /// A pool of 800 pages: 312 cached and held by nobody else, a running lane with 314 pages and 47 promised, 174 free.
    fn a_lane_beside_a_warm_cache(mb: &mut Mailbox) -> (Scheduler, usize) {
        let mut s = Scheduler::with_lanes(Config { pages: 800, pages_per_lane: 1200, snapshots: 24 }, 8);
        assert_eq!(warm_cache(&mut s, mb, 20_000), 312);
        let a = s.admit_reserving(1, &prompt(1, 20_000), 3000).unwrap();
        s.start(mb, a.lane, LaneParams::default());
        assert_eq!((s.pages_free_promised(), s.pages.evictable_count()), ((174, 47), 312));
        (s, a.lane)
    }

    #[test]
    fn a_refused_request_evicts_nothing_and_is_admitted_when_a_lane_ends() {
        let mut mb = Box::<Mailbox>::default();
        let (mut s, lane) = a_lane_beside_a_warm_cache(&mut mb);
        let state = |s: &Scheduler| (s.cache.len(), s.pages.free_count(), s.pages.evictable_count(), s.snaps.free_count());
        let before = state(&s);
        // 471 pages, with 486 free or evictable of which 47 are promised. It is tried again and again while it waits.
        let long = prompt(2, 30_000);
        assert_eq!(s.admit_need(long.len(), 1), 471);
        // A follow-up of the cached prompt: its own hit is pinned, so those 312 pages cannot be evicted for it.
        let follow: Vec<u32> = prompt(9, 20_000).into_iter().chain(prompt(3, 30_000)).collect();
        for i in 0..100 {
            assert_eq!(s.admit_reserving(2, &long, 1), Err(AdmitError::NoPages));
            assert_eq!(s.admit_reserving(3, &follow, 1), Err(AdmitError::NoPages));
            assert_eq!(state(&s), before, "attempt {i} changed the cache or the pool");
        }
        // The lane ends: the request that waited is admitted, and evicts for it.
        s.finish(&mut mb, lane);
        s.on_applied(mb.posted);
        assert!(s.admit_reserving(2, &long, 1).is_ok(), "starved after the lane's end");
    }

    #[test]
    fn an_admission_evicts_no_more_than_it_needs() {
        let mut mb = Box::<Mailbox>::default();
        let (mut s, _) = a_lane_beside_a_warm_cache(&mut mb);
        // 236 pages on top of 47 promised, 174 free: 109 evicted.
        assert_eq!(s.admit_need(15_000, 1), 236);
        assert!(s.admit_reserving(2, &prompt(2, 15_000), 1).is_ok());
        assert_eq!((s.cache.len(), s.pages_free_promised()), (312 - 109, (47, 47)));
    }

    #[test]
    fn a_growth_that_cannot_be_covered_evicts_nothing() {
        // The lane past its promise needs a page, all free and evictable pages are promised to others: it fails as
        // before, and the cache is as it was.
        let mut mb = Box::<Mailbox>::default();
        let (mut s, _) = a_lane_beside_a_warm_cache(&mut mb);
        let b = s.admit_reserving(2, &prompt(2, 100), 1).unwrap();
        s.start(&mut mb, b.lane, LaneParams::default());
        s.reserve[0] = 10_000;
        let cached = s.cache.len();
        assert!(s.grow(b.lane, 1000).is_none());
        assert_eq!(s.cache.len(), cached);
    }

    #[test]
    fn beside_a_waiting_request_a_smaller_one_fits_into_free_and_evictable_pages() {
        // The front request waits, and the cache holds most of the pool: a short request behind it still goes ahead,
        // and costs the cache only what it needs. At the edge the count keeps one page for a completion hit's copy.
        let mut mb = Box::<Mailbox>::default();
        let (mut s, _) = a_lane_beside_a_warm_cache(&mut mb);
        assert_eq!(s.admit_reserving(2, &prompt(2, 30_000), 1), Err(AdmitError::NoPages));
        assert!(!s.fits_now(30_000, 1));
        assert_eq!((s.admit_need(438 * BLOCK - 2 * BLOCK, 1), s.admit_need(438 * BLOCK - BLOCK, 1)), (438, 439));
        assert!(s.fits_now(436 * BLOCK, 1), "438 pages and one for a copy, 439 within reach above the promises");
        assert!(!s.fits_now(437 * BLOCK, 1));
        assert!(s.fits_now(15_000, 1));
        assert!(s.admit_reserving(3, &prompt(3, 15_000), 1).is_ok());
        assert_eq!(s.cache.len(), 312 - 109);
    }

    #[test]
    fn fits_now_counts_promises_and_never_evicts() {
        let mut s = Scheduler::with_lanes(Config { pages: 600, pages_per_lane: 600, snapshots: 24 }, 8);
        assert!(s.fits_now(5000, 3000));
        let _ = worst_case_four(&mut s);
        // 600 - 4 x 80 taken = 280 free, 4 x 47 promised: 92 above the promises.
        let (free, promised) = s.pages_free_promised();
        assert_eq!((free, promised), (280, 188));
        assert_eq!(s.admit_need(64 * 80, 1), 82);
        assert!(s.fits_now(64 * 80, 1));
        // The edge: 64 x 90 tokens need exactly the 92 pages above the promises; one block more does not fit.
        assert_eq!(s.admit_need(64 * 90, 1), 92);
        assert!(s.fits_now(64 * 90, 1));
        assert!(!s.fits_now(64 * 91, 1));
        assert!(!s.fits_now(600 * BLOCK, 1));
    }

    #[test]
    fn growth_reaches_the_row_end_at_max_ctx() {
        // Seen on a server: max_ctx 40960, row 641 pages, a lone lane failed 'KV pages exhausted at 40931' with the
        // pool's pages free: grow's margin (a round and a page ahead) ran past the row. Here max_ctx 1024: the row is
        // max_ctx.div_ceil(BLOCK) + 1 = 17 pages (engine lib.rs), the pool far larger.
        for &max_ctx in &[1024usize, 40_960] {
            let row = max_ctx.div_ceil(BLOCK) + 1;
            let mut s = Scheduler::with_lanes(Config { pages: 4 * row as u32, pages_per_lane: row as u32, snapshots: 24 }, 2);
            let mut mb = Box::<Mailbox>::default();
            let p = prompt(7, 100);
            let a = s.admit_reserving(1, &p, max_ctx - p.len()).unwrap();
            s.start(&mut mb, a.lane, LaneParams::default());
            // Every length up to max_ctx - 1 grows (the tail window max_ctx - ROUND_TOKENS .. max_ctx - 1 included),
            // and the row never passes its pages_per_lane: no position at or past row x BLOCK is ever mapped.
            for len in p.len()..max_ctx {
                assert!(s.grow(a.lane, len).is_some(), "max_ctx {max_ctx}: grow returned None at len {len}");
                assert!(s.page_rows[a.lane].len() <= row, "max_ctx {max_ctx}: row {} pages > {row} at len {len}", s.page_rows[a.lane].len());
            }
            // At the end the row maps every position below max_ctx, within its pages_per_lane.
            assert!(s.page_rows[a.lane].len() * BLOCK >= max_ctx);
            assert_eq!(s.page_rows[a.lane].len(), row);
            // A length whose own pages (plus one) exceed the row is still refused.
            assert!(s.grow(a.lane, row * BLOCK).is_none());
        }
    }

    /// An 8-session agent phase as measured: 8 agent sessions on 8 lanes,
    /// admitted at send time and finished at done time, in that order. Columns:
    ///   event (A admit, F finish), session g, turn, prompt ids, output tokens, the cached_tokens.
    /// Each session's prompts extend one token stream: the bench resends no output.
    #[rustfmt::skip]
    const F1A_S8: [(u8, u32, usize, usize, usize, usize); 96] = [
        (b'A', 6, 0, 2176, 512, 0),
        (b'A', 11, 0, 1152, 512, 0),
        (b'A', 13, 0, 2176, 256, 0),
        (b'A', 10, 0, 8320, 512, 0),
        (b'A', 8, 0, 2176, 128, 0),
        (b'A', 9, 0, 4224, 256, 0),
        (b'A', 12, 0, 8320, 256, 0),
        (b'A', 7, 0, 1152, 512, 0),
        (b'F', 13, 0, 2176, 256, 0),
        (b'F', 8, 0, 2176, 128, 0),
        (b'F', 9, 0, 4224, 256, 0),
        (b'A', 8, 1, 4224, 128, 2048),
        (b'A', 13, 1, 4224, 256, 2048),
        (b'A', 9, 1, 5248, 512, 4096),
        (b'F', 12, 0, 8320, 256, 0),
        (b'F', 10, 0, 8320, 512, 0),
        (b'F', 8, 1, 4224, 128, 2048),
        (b'A', 10, 1, 10368, 128, 8192),
        (b'A', 12, 1, 9344, 512, 8192),
        (b'F', 7, 0, 1152, 512, 0),
        (b'A', 8, 2, 5248, 512, 4096),
        (b'F', 11, 0, 1152, 512, 0),
        (b'F', 10, 1, 10368, 128, 8192),
        (b'F', 6, 0, 2176, 512, 0),
        (b'A', 7, 1, 3200, 256, 0),
        (b'A', 6, 1, 3200, 256, 2048),
        (b'F', 13, 1, 4224, 256, 2048),
        (b'A', 11, 1, 3200, 512, 0),
        (b'A', 10, 2, 11392, 128, 10240),
        (b'A', 13, 2, 12416, 128, 4096),
        (b'F', 9, 1, 5248, 512, 4096),
        (b'A', 9, 2, 9344, 512, 0),
        (b'F', 10, 2, 11392, 128, 10240),
        (b'F', 7, 1, 3200, 256, 0),
        (b'F', 13, 2, 12416, 128, 4096),
        (b'A', 10, 3, 19584, 128, 6144),
        (b'A', 7, 2, 4224, 512, 0),
        (b'A', 13, 3, 16512, 128, 0),
        (b'F', 6, 1, 3200, 256, 2048),
        (b'F', 10, 3, 19584, 128, 6144),
        (b'F', 12, 1, 9344, 512, 8192),
        (b'A', 10, 4, 27776, 256, 16384),
        (b'A', 6, 2, 11392, 256, 0),
        (b'A', 12, 2, 13440, 128, 0),
        (b'F', 13, 3, 16512, 128, 0),
        (b'A', 13, 4, 20608, 256, 16384),
        (b'F', 8, 2, 5248, 512, 4096),
        (b'F', 12, 2, 13440, 128, 0),
        (b'F', 10, 4, 27776, 256, 16384),
        (b'A', 8, 3, 7296, 128, 0),
        (b'A', 12, 3, 15488, 128, 0),
        (b'A', 10, 5, 31872, 256, 0),
        (b'F', 11, 1, 3200, 512, 0),
        (b'A', 11, 2, 4224, 512, 0),
        (b'F', 6, 2, 11392, 256, 0),
        (b'A', 6, 3, 12416, 256, 10240),
        (b'F', 8, 3, 7296, 128, 0),
        (b'A', 8, 4, 9344, 256, 6144),
        (b'F', 9, 2, 9344, 512, 0),
        (b'F', 12, 3, 15488, 128, 0),
        (b'F', 13, 4, 20608, 256, 16384),
        (b'F', 7, 2, 4224, 512, 0),
        (b'F', 6, 3, 12416, 256, 10240),
        (b'A', 12, 4, 23680, 128, 14336),
        (b'A', 9, 3, 11392, 256, 0),
        (b'A', 6, 4, 16512, 256, 0),
        (b'A', 13, 5, 24704, 512, 0),
        (b'A', 7, 3, 8320, 256, 0),
        (b'F', 10, 5, 31872, 256, 0),
        (b'F', 8, 4, 9344, 256, 6144),
        (b'F', 12, 4, 23680, 128, 14336),
        (b'A', 8, 5, 13440, 128, 8192),
        (b'F', 7, 3, 8320, 256, 0),
        (b'A', 12, 5, 24704, 256, 18432),
        (b'A', 7, 4, 12416, 256, 0),
        (b'F', 8, 5, 13440, 128, 8192),
        (b'F', 6, 4, 16512, 256, 0),
        (b'F', 11, 2, 4224, 512, 0),
        (b'F', 9, 3, 11392, 256, 0),
        (b'F', 7, 4, 12416, 256, 0),
        (b'A', 9, 4, 19584, 256, 10240),
        (b'A', 11, 3, 5248, 512, 0),
        (b'A', 6, 5, 17536, 256, 0),
        (b'A', 7, 5, 13440, 256, 0),
        (b'F', 12, 5, 24704, 256, 18432),
        (b'F', 13, 5, 24704, 512, 0),
        (b'F', 7, 5, 13440, 256, 0),
        (b'F', 11, 3, 5248, 512, 0),
        (b'F', 6, 5, 17536, 256, 0),
        (b'F', 9, 4, 19584, 256, 10240),
        (b'A', 11, 4, 13440, 128, 4096),
        (b'A', 9, 5, 20608, 512, 18432),
        (b'F', 11, 4, 13440, 128, 4096),
        (b'A', 11, 5, 15488, 128, 12288),
        (b'F', 9, 5, 20608, 512, 18432),
        (b'F', 11, 5, 15488, 128, 12288),
    ];

    /// Replays [`F1A_S8`] with `retention` and `slots` snapshot slots. Each finished turn caches its completion
    /// (the prompt and the output it was fed) in a slot from `alloc_turn_snapshot`, as the product's turn cache does
    /// without DGX_PROMPT_SNAP (worker.rs cache_turn); the next prompt never continues it.
    /// Returns, per follow-up turn: (restored, the deepest boundary of the session's previous prompt, F1A's
    /// measured cached_tokens). The page pool is large enough that only snapshot slots run short.
    fn replay_f1a_s8(retention: Retention, slots: u32) -> Vec<(usize, usize, usize)> {
        let mut s = Scheduler::with_lanes(Config { pages: 40_000, pages_per_lane: 600, snapshots: slots }, 8);
        s.retention = retention;
        let mut mb = Box::<Mailbox>::default();
        let mut running: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        let mut prev: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        let mut out = Vec::new();
        for &(k, g, turn, n, out_n, measured) in F1A_S8.iter() {
            let p = prompt(1000 + g, n);
            if k == b'A' {
                let a = s.admit((u64::from(g) << 8) | turn as u64, &p).unwrap();
                if let Some(r) = a.restore_from {
                    s.restored(r);
                }
                if let Some((src, _)) = a.cow {
                    s.cow_done(src);
                }
                s.start(&mut mb, a.lane, LaneParams::default());
                running.insert(g, a.lane);
                if turn > 0 {
                    let best: usize = prev[&g] / SNAP_EVERY * SNAP_EVERY;
                    out.push((a.restored, best, measured));
                }
            } else {
                let lane = running.remove(&g).unwrap();
                assert!(s.grow(lane, n + out_n).is_some(), "the page pool ran short (it is sized not to)");
                let reply = prompt(5000 + 16 * g + turn as u32, out_n);
                let committed: Vec<u32> = p.iter().chain(&reply[..out_n - 1]).copied().collect();
                match s.alloc_turn_snapshot(lane, &committed) {
                    Some(snap) => s.finish_completion(&mut mb, lane, &committed, snap),
                    None => s.finish(&mut mb, lane),
                }
                s.on_applied(mb.posted);
                prev.insert(g, n);
            }
        }
        // Every page and snapshot returns.
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (40_000, slots));
        out
    }

    /// (deepest, shallow, zero) restores, as F1A's report counts them.
    fn classes(v: &[(usize, usize, usize)], measured: bool) -> (usize, usize, usize) {
        let got = |x: &(usize, usize, usize)| if measured { x.2 } else { x.0 };
        let deepest = v.iter().filter(|x| got(x) == x.1).count();
        let zero = v.iter().filter(|x| got(x) == 0 && x.1 > 0).count();
        (deepest, v.len() - deepest - zero, zero)
    }

    /// Run with --nocapture: the per-arm (deepest, shallow, zero) lines are the report. Every arm prints before any
    /// assertion, so a failed assertion still leaves the data.
    #[test]
    fn f1a_s8_replay_recent2_restores_the_deepest_boundary() {
        let arms = [(Retention::Lru, 16), (Retention::Lru, 32), (Retention::Recent2, 16), (Retention::Recent2, 24), (Retention::Recent2, 32), (Retention::Recent2, 48)];
        let runs: Vec<_> = arms.iter().map(|&(r, n)| replay_f1a_s8(r, n)).collect();
        eprintln!("F1A S8 replay: measured {:?}", classes(&runs[0], true));
        for (&(r, n), v) in arms.iter().zip(&runs) {
            eprintln!("F1A S8 replay: {r:?}/{n} {:?}", classes(v, false));
        }
        let (lru, r32) = (&runs[0], &runs[4]);
        assert_eq!(lru.len(), 40);
        // F1A measured (deepest, shallow, zero) = (20, 3, 17) on every boot.
        assert_eq!(classes(lru, true), (20, 3, 17));
        // The replay reproduces the defect: under LRU some follow-up restores nothing.
        assert!(classes(lru, false).2 > 0, "lru/16 lost no deepest boundary: the replay does not reproduce F1A");
        // recent2 at 32 slots: every follow-up restores at the deepest boundary of its previous prompt. Peak ideal
        // demand at S8 is 32 (16 in flight + 16 protected, event 44): a prediction at the edge, reported if it fails.
        for (i, x) in r32.iter().enumerate() {
            assert_eq!(x.0, x.1, "recent2/32: follow-up {i} restored {} of its deepest boundary {}", x.0, x.1);
        }
    }

    /// Regression analogue. A completion hit pins its partial tail page while a fresh page takes
    /// its copy, so it needs one page more than a cold admission of the same prompt. On a pool that the cold
    /// admission exactly fits, the hit's admission gets NoPages; the worker fails such a request when no lane runs and
    /// no pass is open (worker.rs admit). Shown here: NoPages with the hit, and the same prompt admitted once the
    /// cache no longer holds it.
    #[test]
    fn completion_hit_needs_one_page_more_than_cold() {
        let (n, out_n, extra, max_new) = (100usize, 50usize, 10usize, 32usize);
        let len2 = n + out_n - 1 + extra;
        let need_total = (len2 + round_tokens()).div_ceil(BLOCK) + 1;
        let ppl = 600usize;
        let future = ((len2 + max_new.min(reserve_max_new()) + round_tokens()).div_ceil(BLOCK) + 1).min(ppl).saturating_sub(need_total);
        let total = (need_total + future) as u32;
        let mut s = Scheduler::with_lanes(Config { pages: total, pages_per_lane: ppl as u32, snapshots: 4 }, 2);
        let mut mb = Box::<Mailbox>::default();
        let p = prompt(31, n);
        let a = s.admit(1, &p).unwrap();
        s.start(&mut mb, a.lane, LaneParams::default());
        assert!(s.grow(a.lane, n + out_n).is_some(), "the first turn fits the pool");
        let reply = prompt(32, out_n);
        let committed: Vec<u32> = p.iter().chain(&reply[..out_n - 1]).copied().collect();
        let snap = s.alloc_snapshot().unwrap();
        s.finish_completion(&mut mb, a.lane, &committed, snap);
        s.on_applied(mb.posted);
        let q: Vec<u32> = committed.iter().copied().chain(prompt(33, extra)).collect();
        let hit = s.admit_reserving(2, &q, max_new);
        eprintln!(
            "#757 edge: pool {total} pages (cold need {need_total} + future {future}); completion hit: {:?}",
            hit.as_ref().map(|a| a.restored)
        );
        assert!(matches!(hit, Err(AdmitError::NoPages)), "the completion hit's admission should find no pages");
        // The cold retry, with the completion still cached.
        let cold = s.admit_reserving_cold(2, &q, max_new).expect("cold, the same prompt fits the pool");
        assert_eq!(cold.restored, 0);
        assert!(cold.cow.is_none() && cold.restore_from.is_none());
        // The pool holds exactly the cold need, so room_for evicts the cached completion to admit (as any cold
        // admission would); its page refs and snapshot go back to the pool rather than leak.
        assert_eq!(s.cache.completions(), 0, "the cold admission needed the whole pool, so it evicted the completion");
        s.start(&mut mb, cold.lane, LaneParams::default());
        s.finish(&mut mb, cold.lane);
        s.on_applied(mb.posted);
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!(s.pages.free_count(), total, "every page returns to the pool");
        assert_eq!(s.snaps.free_count(), 4, "every snapshot slot returns to the pool");
    }

    /// What one refused admission costs the worker's loop, by the length of the request's cached prefix. A reading, not a
    /// check: `cargo test --release -p dgx-sched refusal_cost -- --ignored --nocapture`.
    #[test]
    #[ignore = "a timing"]
    fn refusal_cost() {
        for blocks in [0usize, 16, 256, 1024, 3800] {
            let mut s = Scheduler::with_lanes(Config { pages: 18_750, pages_per_lane: 18_750, snapshots: 64 }, 8);
            let mut mb = Box::<Mailbox>::default();
            let p = prompt(1, blocks * BLOCK + 1);
            if blocks > 0 {
                let a = s.admit(1, &p).unwrap();
                s.start(&mut mb, a.lane, LaneParams::default());
                s.finish(&mut mb, a.lane);
                s.on_applied(mb.posted);
            }
            // Another conversation's lane takes the rest; the follow-up needs more than what is left.
            let rest = s.pages.free_count() as usize - 40;
            s.admit(2, &prompt(2, rest * BLOCK - 2 * BLOCK)).unwrap();
            let next: Vec<u32> = p.iter().copied().chain(prompt(3, 200 * BLOCK)).collect();
            let t = std::time::Instant::now();
            for _ in 0..200 {
                assert_eq!(s.admit_reserving(3, &next, 100).err(), Some(AdmitError::NoPages));
            }
            println!("cached prefix {:>7} tokens: {:>8.1} us per refused try", blocks * BLOCK, t.elapsed().as_secs_f64() * 1e6 / 200.0);
        }
    }

    /// Regression analogue: a chat-style replay. With Qwen4 reasoning on and preserve_thinking
    /// false, an earlier assistant turn renders without its reasoning once a user turn follows, so a cached
    /// completion tail (the prompt and the reasoning it generated) leaves the next prompt right after the prompt and
    /// is never restored. `convs` conversations of `turns` turns, `window` in flight; each next prompt is the previous
    /// prompt plus 1,200 new tokens (the reasoning-free assistant turn and a user message). `tails`: cache each
    /// finished turn's completion as the product does (worker.rs cache_turn), or cache nothing. Returns, per
    /// follow-up: (restored, the deepest boundary of the conversation's previous prompt, 0).
    fn replay_chat(retention: Retention, slots: u32, tails: bool, window: usize) -> Vec<(usize, usize, usize)> {
        let (convs, turns, out_n) = (8u32, 5u32, 600usize);
        let mut s = Scheduler::with_lanes(Config { pages: 40_000, pages_per_lane: 600, snapshots: slots }, 8);
        s.retention = retention;
        let mut mb = Box::<Mailbox>::default();
        let mut prompts: Vec<Vec<u32>> = (0..convs).map(|g| prompt(3000 + g, 4096 + 700 * g as usize)).collect();
        let mut prev_len = vec![0usize; convs as usize];
        let mut inflight: std::collections::VecDeque<(u32, u32, usize)> = std::collections::VecDeque::new();
        let mut out = Vec::new();
        let finish = |s: &mut Scheduler, mb: &mut Mailbox, prompts: &mut Vec<Vec<u32>>, (g, t, lane): (u32, u32, usize)| {
            let p = prompts[g as usize].clone();
            assert!(s.grow(lane, p.len() + out_n).is_some(), "the page pool ran short (it is sized not to)");
            let reply = prompt(5000 + 16 * g + t, out_n);
            let committed: Vec<u32> = p.iter().chain(&reply[..out_n - 1]).copied().collect();
            match if tails { s.alloc_turn_snapshot(lane, &committed) } else { None } {
                Some(snap) => s.finish_completion(mb, lane, &committed, snap),
                None => s.finish(mb, lane),
            }
            s.on_applied(mb.posted);
            prompts[g as usize] = p.iter().copied().chain(prompt(7000 + 16 * g + t, 1200)).collect();
        };
        for t in 0..turns {
            for g in 0..convs {
                // At most `window` in flight: the oldest finishes before the next admission (with window 8 and 8
                // conversations, that is this conversation's previous turn).
                if inflight.len() >= window {
                    let x = inflight.pop_front().unwrap();
                    finish(&mut s, &mut *mb, &mut prompts, x);
                }
                let p = prompts[g as usize].clone();
                let a = s.admit_reserving((u64::from(g) << 8) | u64::from(t), &p, out_n).unwrap();
                if let Some(r) = a.restore_from {
                    s.restored(r);
                }
                if let Some((src, _)) = a.cow {
                    s.cow_done(src);
                }
                s.start(&mut mb, a.lane, LaneParams::default());
                if t > 0 {
                    out.push((a.restored, prev_len[g as usize] / SNAP_EVERY * SNAP_EVERY, 0));
                }
                prev_len[g as usize] = p.len();
                inflight.push_back((g, t, a.lane));
            }
        }
        while let Some(x) = inflight.pop_front() {
            finish(&mut s, &mut *mb, &mut prompts, x);
        }
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (40_000, slots));
        out
    }

    /// Run with --nocapture: the per-arm lines are the report (no gate). `tails false` is the candidate fix's limit
    /// case: no slot or recent2 place goes to a tail that cannot be restored.
    #[test]
    fn chat_replay_reports_unrestorable_completion_tails() {
        for window in [4, 8] {
            for (r, n, tails) in [
                (Retention::Lru, 16, true),
                (Retention::Recent2, 16, true),
                (Retention::Recent2, 16, false),
                (Retention::Recent2, 24, true),
                (Retention::Recent2, 24, false),
            ] {
                let v = replay_chat(r, n, tails, window);
                let restored: usize = v.iter().map(|x| x.0).sum();
                let best: usize = v.iter().map(|x| x.1).sum();
                eprintln!(
                    "chat replay: window {window} {r:?}/{n} tails {tails}: (deepest, shallow, zero) {:?}, restored {restored} of {best} tokens",
                    classes(&v, false)
                );
                assert_eq!(v.len(), 32);
                assert!(v.iter().all(|x| x.0 <= x.1), "a follow-up restored past its previous prompt's deepest boundary");
            }
        }
    }

    /// Under recent2 a conversation keeps its newest completion and its newest prompt's deepest boundary,
    /// and an older interior boundary of the same conversation goes before another conversation's.
    #[test]
    fn recent2_evicts_an_interior_boundary_before_another_conversations_newest() {
        let mut s = Scheduler::with_lanes(Config { pages: 4000, pages_per_lane: 300, snapshots: 4 }, 2);
        s.retention = Retention::Recent2;
        let mut mb = Box::<Mailbox>::default();
        // Conversation A: a 6,200-token prompt takes boundaries 2048 and 4096 and 6144 (3 of 4 slots).
        let pa = prompt(21, 6200);
        let a = s.admit(1, &pa).unwrap();
        assert_eq!(a.snapshots.iter().map(|x| x.0).collect::<Vec<_>>(), vec![2048, 4096, 6144]);
        s.start(&mut mb, a.lane, LaneParams::default());
        s.finish(&mut mb, a.lane);
        s.on_applied(mb.posted);
        // Conversation B: 4,200 tokens wants 2048 and 4096: the free slot, then A's unprotected 2048
        // (A keeps 6144 and 4096, its two most recent holders, deepest first on one clock).
        let pb = prompt(22, 4200);
        let b = s.admit(2, &pb).unwrap();
        assert_eq!(b.snapshots.iter().map(|x| x.0).collect::<Vec<_>>(), vec![2048, 4096]);
        s.start(&mut mb, b.lane, LaneParams::default());
        s.finish(&mut mb, b.lane);
        s.on_applied(mb.posted);
        // A's follow-up still restores at 6144.
        let mut qa = pa.clone();
        qa.extend(prompt(23, 500));
        let c = s.admit(3, &qa).unwrap();
        assert_eq!(c.restored, 6144);
        s.restored(c.restore_from.unwrap());
        s.cancel(&mut mb, c.lane);
        s.on_applied(mb.posted);
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (4000, 4));
    }

    /// `n` tokens of session `seed`: 640 tokens that every session of the client sends, then its own.
    fn client_prompt(seed: u32, n: usize) -> Vec<u32> {
        prompt(60, 640).into_iter().chain(prompt(seed, n - 640)).collect()
    }

    /// Admits `p`, and caches the prompt alone when it finishes. Returns the restored tokens.
    fn prompt_turn(s: &mut Scheduler, mb: &mut Mailbox, id: u64, p: &[u32]) -> usize {
        let a = s.admit(id, p).unwrap();
        if let Some(r) = a.restore_from {
            s.restored(r);
        }
        if let Some((src, _)) = a.cow {
            s.cow_done(src);
        }
        s.start(mb, a.lane, LaneParams::default());
        s.finish(mb, a.lane);
        s.on_applied(mb.posted);
        a.restored
    }

    /// Sessions of one client share the first tokens of their prompts, so they lie under one root block. A long session
    /// must give up its own oldest snapshot before the only one of the session beside it.
    #[test]
    fn recent2_protects_each_session_below_a_common_beginning() {
        let mut s = Scheduler::with_lanes(Config { pages: 4000, pages_per_lane: 300, snapshots: 4 }, 2);
        s.retention = Retention::Recent2;
        let mut mb = Box::<Mailbox>::default();
        // X holds one slot (2048), Y three (2048, 4096, 6144): the pool is full.
        assert_eq!(prompt_turn(&mut s, &mut mb, 1, &client_prompt(61, 3000)), 0);
        for (n, want) in [(3000, 0), (5000, 2048), (7100, 4096)] {
            assert_eq!(prompt_turn(&mut s, &mut mb, 2, &client_prompt(62, n)), want, "Y at {n} tokens");
        }
        assert_eq!(s.snaps.free_count(), 0);
        // Y's boundary at 8192 needs a slot.
        assert_eq!(prompt_turn(&mut s, &mut mb, 2, &client_prompt(62, 9200)), 6144);
        assert_eq!(prompt_turn(&mut s, &mut mb, 1, &client_prompt(61, 3500)), 2048, "X lost its only snapshot to Y");
        assert_eq!(prompt_turn(&mut s, &mut mb, 2, &client_prompt(62, 9700)), 8192);
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (4000, 4));
    }

    /// As `prompt_turn`, and caches the turn with a 101-token reply. Returns the restored tokens, the committed tokens
    /// and whether the turn got a slot.
    fn full_turn(s: &mut Scheduler, mb: &mut Mailbox, id: u64, p: &[u32]) -> (usize, Vec<u32>, bool) {
        let a = s.admit(id, p).unwrap();
        if let Some(r) = a.restore_from {
            s.restored(r);
        }
        if let Some((src, _)) = a.cow {
            s.cow_done(src);
        }
        s.start(mb, a.lane, LaneParams::default());
        s.grow(a.lane, p.len() + 101).unwrap();
        let committed: Vec<u32> = p.iter().copied().chain(prompt(900 + id as u32, 100)).collect();
        let slot = s.alloc_turn_snapshot(a.lane, &committed);
        match slot {
            Some(snap) => s.finish_completion(mb, a.lane, &committed, snap),
            None => s.finish(mb, a.lane),
        }
        s.on_applied(mb.posted);
        (a.restored, committed, slot.is_some())
    }

    /// Every slot is protected by ended sessions of the client: a new session's boundary and first turn take the ends of
    /// the older ones, which cost the least to read again. Its next prompt and turn replace its own older snapshots, and no
    /// other session pays for them.
    #[test]
    fn a_finished_turn_replaces_its_own_sessions_older_snapshot() {
        let mut s = Scheduler::with_lanes(Config { pages: 4000, pages_per_lane: 300, snapshots: 4 }, 2);
        s.retention = Retention::Recent2;
        let mut mb = Box::<Mailbox>::default();
        for (id, seed) in [(1, 71), (2, 72)] {
            assert!(full_turn(&mut s, &mut mb, id, &client_prompt(seed, 3000)).2);
        }
        assert_eq!((s.cache.snapshots(), s.snaps.free_count()), (4, 0));
        // Its boundary at 2048 takes the oldest session's turn, and its turn the other one's.
        let (restored, _, cached) = full_turn(&mut s, &mut mb, 3, &client_prompt(73, 3000));
        assert_eq!((restored, cached), (0, true));
        assert_eq!((s.cache.snapshots(), s.cache.completions()), (4, 1));
        // Its boundary at 4096 takes its own first turn, and the new turn its own 2048.
        let (restored, committed, cached) = full_turn(&mut s, &mut mb, 3, &client_prompt(73, 5000));
        assert_eq!((restored, cached), (2048, true));
        assert_eq!((s.cache.snapshots(), s.cache.completions(), s.cache.paid_by_others()), (4, 1, 2));
        // The next prompt sends the reply back.
        let next: Vec<u32> = committed.iter().copied().chain(prompt(74, 50)).collect();
        assert_eq!(prompt_turn(&mut s, &mut mb, 3, &next), committed.len());
        for (id, seed) in [(1, 71), (2, 72)] {
            assert_eq!(prompt_turn(&mut s, &mut mb, id, &client_prompt(seed, 3500)), 2048, "an older session kept its boundary");
        }
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (4000, 4));
    }

    fn sixteen_slots() -> (Scheduler, Box<Mailbox>) {
        let mut s = Scheduler::with_lanes(Config { pages: 4000, pages_per_lane: 300, snapshots: 16 }, 2);
        s.retention = Retention::Recent2;
        (s, Box::default())
    }

    /// What the insert check reads is what the cache then holds, no page and no snapshot less or more: for a turn, for a
    /// prompt without its turn, and for a prompt end.
    #[test]
    fn the_cache_takes_exactly_what_to_cache_names() {
        for n in [70, 2100, 5000, 6400, 6401] {
            for way in ["turn", "prompt", "prompt end"] {
                let (mut s, mut mb) = sixteen_slots();
                let p = prompt(500, n);
                let a = s.admit(1, &p).unwrap();
                s.start(&mut mb, a.lane, LaneParams::default());
                s.grow(a.lane, n + 101).unwrap();
                let committed: Vec<u32> = p.iter().copied().chain(prompt(501, 100)).collect();
                let c = match way {
                    "turn" => {
                        let snap = s.alloc_turn_snapshot(a.lane, &committed).unwrap();
                        let c = s.to_cache(a.lane, committed.len(), Some(snap));
                        s.finish_completion(&mut mb, a.lane, &committed, snap);
                        c
                    }
                    "prompt" => {
                        let c = s.to_cache(a.lane, n, None);
                        s.finish(&mut mb, a.lane);
                        c
                    }
                    _ => {
                        let snap = s.alloc_snapshot_for(a.lane).unwrap();
                        let c = s.prompt_end_to_cache(a.lane, snap);
                        assert!(s.cache_prompt_end(a.lane, snap));
                        s.cancel(&mut mb, a.lane);
                        c
                    }
                };
                s.on_applied(mb.posted);
                let held = |pool: &RefPool, ids: &[u32], all: u32| ids.iter().all(|&i| pool.refs(i) == 1) && pool.free_count() == all - ids.len() as u32;
                let snaps: Vec<u32> = c.snaps.iter().map(|&k| k as u32).collect();
                assert!(held(&s.pages, &c.pages, 4000), "{way} {n}: pages");
                assert!(held(&s.snaps, &snaps, 16), "{way} {n}: snapshots");
                let (rows, boundaries) = match way {
                    "turn" => (n + 100, n.div_ceil(SNAP_EVERY) - 1 + 1),
                    "prompt" => (n / BLOCK * BLOCK, n.div_ceil(SNAP_EVERY) - 1),
                    _ => (n - 1, 1),
                };
                assert_eq!((c.rows, c.pages.len(), snaps.len()), (rows, rows.div_ceil(BLOCK), boundaries), "{way} {n}");
            }
        }
    }

    /// `n` tokens of session `seed` of a client whose sessions share 5,189 tokens, two boundaries among them.
    fn long_beginning(seed: u32, n: usize) -> Vec<u32> {
        prompt(60, 5189).into_iter().chain(prompt(seed, n - 5189)).collect()
    }

    /// The end that an edit cuts off protects nothing, and the session goes on with its two newest snapshots. When the
    /// old text comes back, both are sessions.
    #[test]
    fn an_edit_leaves_an_end_that_protects_nothing() {
        let (mut s, mut mb) = sixteen_slots();
        let old = prompt(81, 7000);
        let new: Vec<u32> = old[..4500].iter().copied().chain(prompt(82, 3000)).collect();
        full_turn(&mut s, &mut mb, 1, &old);
        assert_eq!(s.cache.protected_of(&old, RECENT_KEEP), 2);
        assert_eq!(full_turn(&mut s, &mut mb, 1, &new).0, 4096);
        assert_eq!((s.cache.protected_of(&old, RECENT_KEEP), s.cache.protected_of(&new, RECENT_KEEP)), (0, 2));
        let back: Vec<u32> = old.iter().copied().chain(prompt(83, 500)).collect();
        assert_eq!(full_turn(&mut s, &mut mb, 1, &back).0, 6144);
        assert_eq!((s.cache.protected_of(&back, RECENT_KEEP), s.cache.protected_of(&new, RECENT_KEEP)), (2, 2));
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (4000, 16));
    }

    /// Sessions X, Y and Z of one client start one after the other, each after the turn of the one before. Y looks like
    /// an edit of X. Z leaves at the same block, so all three are sessions from Z's admission on.
    #[test]
    fn sessions_that_start_one_after_the_other_are_all_protected() {
        let (mut s, mut mb) = sixteen_slots();
        let p = [91, 92, 93].map(|seed| long_beginning(seed, 7000));
        let kept = |s: &Scheduler| [0, 1, 2].map(|i| s.cache.protected_of(&p[i], RECENT_KEEP));
        assert_eq!(full_turn(&mut s, &mut mb, 1, &p[0]).0, 0);
        assert_eq!(full_turn(&mut s, &mut mb, 2, &p[1]).0, 4096);
        assert_eq!(kept(&s)[..2], [0, 2], "after Y's turn");
        let a = s.admit(3, &p[2]).unwrap();
        assert_eq!(kept(&s)[..2], [2, 2], "at Z's admission");
        s.restored(a.restore_from.unwrap());
        s.cancel(&mut mb, a.lane);
        s.on_applied(mb.posted);
        assert_eq!(full_turn(&mut s, &mut mb, 3, &p[2]).0, 4096);
        assert_eq!(kept(&s), [2, 2, 2], "after Z's turn");
        assert_eq!(full_turn(&mut s, &mut mb, 1, &long_beginning(91, 8000)).0, 6144);
        assert_eq!(kept(&s), [2, 2, 2], "after X comes back");
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (4000, 16));
    }

    /// Y starts while X's second turn runs: X's end counts again when that turn finishes.
    #[test]
    fn a_session_that_runs_beside_a_new_one_counts_when_it_finishes() {
        let (mut s, mut mb) = sixteen_slots();
        let (x, y) = (long_beginning(91, 8000), long_beginning(92, 7000));
        full_turn(&mut s, &mut mb, 1, &x[..7000]);
        let a = s.admit(1, &x).unwrap();
        s.restored(a.restore_from.unwrap());
        s.start(&mut mb, a.lane, LaneParams::default());
        full_turn(&mut s, &mut mb, 2, &y);
        assert_eq!((s.cache.protected_of(&x, RECENT_KEEP), s.cache.protected_of(&y, RECENT_KEEP)), (0, 2));
        s.finish(&mut mb, a.lane);
        s.on_applied(mb.posted);
        assert_eq!((s.cache.protected_of(&x, RECENT_KEEP), s.cache.protected_of(&y, RECENT_KEEP)), (2, 2));
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (4000, 16));
    }

    /// `n` tokens of session `seed` of a client whose sessions share 2,110 tokens, one boundary among them.
    fn short_beginning(seed: u32, n: usize) -> Vec<u32> {
        prompt(60, 2110).into_iter().chain(prompt(seed, n - 2110)).collect()
    }

    /// Eight sessions of two turns each, with two snapshots of their own each: as many as there are slots.
    fn eight_long_sessions(s: &mut Scheduler, mb: &mut Mailbox) {
        for n in [5000, 7000] {
            for k in 0..8 {
                full_turn(s, mb, k as u64, &short_beginning(100 + k, n));
            }
        }
        assert_eq!(s.snaps.free_count(), 0);
    }

    /// A session replaces its history by a summary behind the text that all sessions share.
    #[test]
    fn a_compacted_session_restores_the_common_beginning() {
        let (mut s, mut mb) = sixteen_slots();
        eight_long_sessions(&mut s, &mut mb);
        assert_eq!(full_turn(&mut s, &mut mb, 3, &short_beginning(203, 4500)).0, 2048);
        assert_eq!(full_turn(&mut s, &mut mb, 3, &short_beginning(203, 6500)).0, 4096, "it goes on with its own");
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (4000, 16));
    }

    /// Eight new sessions behind eight ended ones, with a short request of another client before each.
    #[test]
    fn new_sessions_restore_the_common_beginning_of_ended_ones() {
        let (mut s, mut mb) = sixteen_slots();
        eight_long_sessions(&mut s, &mut mb);
        for k in 0..8 {
            assert_eq!(full_turn(&mut s, &mut mb, 50 + k as u64, &prompt(300 + k, 900)).0, 0);
            assert_eq!(full_turn(&mut s, &mut mb, 20 + k as u64, &short_beginning(120 + k, 5000)).0, 2048, "new session {k}");
        }
        s.cache.clear(&mut s.pages, &mut s.snaps);
        assert_eq!((s.pages.free_count(), s.snaps.free_count()), (4000, 16));
    }
}
