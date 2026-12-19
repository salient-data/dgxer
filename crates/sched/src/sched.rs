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

/// Most new tokens [`Scheduler::admit_reserving`] reserves pages for: a request
/// without max_tokens defaults to the rest of the context, and reserving that worst case would let only
/// 2-3 such requests run in a 770K-token pool. Past this a lane grows from free and evictable pages; if
/// the pool is empty then, the worker fails it with an error, never a short output. The default of
/// [`reserve_max_new`].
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
    /// Each conversation (prefix-tree root) keeps its [`RECENT_KEEP`] most recent snapshot holders:
    /// others' are evicted first ([`PrefixCache::evict_unprotected`]), and an admission evicts a
    /// protected holder only for its deepest boundary.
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
    /// its worst case always grows (TQ64-K1B, 32K c64 at 64 lanes: decode ran the pool dry and lanes ended
    /// short with finish_reason length).
    reserve: Vec<u32>,
    /// Turn-keeping eviction policy, on with DGX_PROMPT_SNAP=1 (the worker sets it): admissions
    /// evict block snapshots, and cached completions (turns and prompt ends) only while
    /// more of them remain than there are lanes; a completion slot evicts a block snapshot
    /// before any cached completion. Off (the default): least recently used first, for
    /// every kind of snapshot.
    pub keep_turns: bool,
    /// Snapshot retention ([`Retention`]); `keep_turns` takes precedence where both apply.
    pub retention: Retention,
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
            keep_turns: false,
            retention: Retention::Lru,
        }
    }

    /// Pages promised to lanes other than `lane` (all lanes when `lane` is None).
    fn promised_except(&self, lane: Option<usize>) -> usize {
        self.reserve.iter().enumerate().filter(|&(l, _)| Some(l) != lane).map(|(_, &r)| r as usize).sum()
    }

    /// Makes `target` pages free (evicting cached blocks if needed); false if it cannot.
    fn room_for(&mut self, target: usize) -> bool {
        self.pages.free_count() as usize >= target || self.cache.evict_for_pages(target as u32, &mut self.pages, &mut self.snaps)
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
        // A completion hit's partial page is copied into the lane's first fresh page.
        let cow = hit.tail_page.map(|p| (p, fresh[0]));
        let cow_block = if cow.is_some() { hit.tokens / BLOCK } else { usize::MAX };
        let decode_floor = hit.decode_block.unwrap_or(usize::MAX).min(cow_block);
        let mut pages = hit.pages;
        pages.extend(fresh);
        // Snapshot slots for the prefill, deepest boundary first (a follow-up turn
        // extends the prompt, so the last boundary is the one it hits); if the pool
        // is short, evict cached snapshots until one frees (an evicted snapshot that
        // a running prefill still holds frees nothing; with `keep_turns`, block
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
                    // Unprotected holders first; another conversation's protected holder only for this
                    // prompt's deepest boundary (k == 0), never for its interior ones.
                    self.cache.evict_unprotected(RECENT_KEEP, &mut self.pages, &mut self.snaps)
                        || (k == 0 && self.cache.evict_snapshot(&mut self.pages, &mut self.snaps))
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
        Ok(Admission { lane, state_slot, ple_slot, pages, restored: hit.tokens, restore_from: hit.snapshot, snapshots, cow })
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
        // With `Retention::Recent2` (and not `keep_turns`), only unprotected holders: a finished turn's completion
        // (worker.rs cache_turn) never evicts another conversation's newest snapshots; with none, it is not cached.
        let recent2 = !self.keep_turns && self.retention == Retention::Recent2;
        while self.snaps.free_count() == 0 {
            let freed = if recent2 {
                self.cache.evict_unprotected(RECENT_KEEP, &mut self.pages, &mut self.snaps)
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
    /// [`admit_reserving`](Self::admit_reserving) draws on its promise and never gets None.
    ///
    /// The margin (a round and a page ahead of `len`) stops at the lane's row end: near
    /// max_ctx the worker ends the lane with finish_reason length before any round writes
    /// past max_ctx (worker.rs: `len + ahead >= max_ctx`, with ahead <= ROUND_TOKENS), and
    /// the row (max_ctx.div_ceil(BLOCK) + 1 pages) already holds every position below
    /// max_ctx. Without the clamp a lane within ROUND_TOKENS of max_ctx got None and failed
    /// with 'KV pages exhausted' (LX2, 2026-11-27: lane 0 at 40931 of max_ctx 40960) although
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
        Some(new)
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

    // Fix d (TQ64-K1B): admission reserves each request's worst case. 600 pages; a 5,000-token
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
    fn growth_reaches_the_row_end_at_max_ctx() {
        // LX2 (2026-11-27): max_ctx 40960, row 641 pages, a lone lane failed 'KV pages exhausted at 40931' with the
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
    /// (the prompt and the output it was fed) in a slot from `alloc_snapshot`, as the product's turn cache does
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
                match s.alloc_snapshot() {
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
            match if tails { s.alloc_snapshot() } else { None } {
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
}
