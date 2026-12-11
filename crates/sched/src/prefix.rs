//! The prefix cache: a radix tree over token ids at KV-page granularity.
//!
//! Each node is one full 64-token block of some cached prompt. It holds a
//! reference to the KV page with that block's keys and values (pages are
//! shared by all QSA layers) and, when the block ends at a multiple of
//! [`SNAP_EVERY`] tokens, may hold a reference to a snapshot of the
//! recurrent state there (GDN state, conv state and PLE history).
//!
//! A hit restores the deepest snapshot on the matched path that leaves at
//! least one prompt token to compute (the last token's logits are needed),
//! reuses the KV pages before it and prefills the rest. Without a snapshot
//! there is no hit: the GDN state cannot be rebuilt from KV pages.
//!
//! Completions: a
//! finished request's committed sequence (prompt and the generated tokens the
//! model was fed) can be cached with a snapshot at its exact length L. Its full
//! blocks enter the tree as above; the rest (L mod 64 tokens) is a [`Tail`] of
//! the node of its last full block, holding the snapshot and the partial KV
//! page. A hit on a tail returns that page for the caller to copy (the
//! follow-up writes into it) and restores at L.
//!
//! Every reference the cache holds is counted in the caller's
//! [`RefPool`]s. Nodes are evicted least recently used first; the oldest
//! node is always a leaf, because a lookup or insert touches the whole path
//! with the same timestamp. A node's tails go with it.

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap};

use crate::pool::RefPool;

/// Tokens per KV page and per tree node.
pub const BLOCK: usize = 64;
/// Tokens between recurrent-state snapshots.
pub const SNAP_EVERY: usize = 2048;

#[derive(Debug)]
struct Node {
    parent: Option<usize>,
    /// The block's tokens (key in the parent's child map).
    tokens: Box<[u32]>,
    /// Blocks from the root, including this one.
    depth: usize,
    page: u32,
    snap: Option<u32>,
    children: HashMap<Box<[u32]>, usize>,
    last_use: u64,
    /// Cached completions ending in this node's next block.
    tails: Vec<Tail>,
}

/// A cached completion's end past its last full block: its tokens (0 to 63), the
/// partial KV page holding them (None when there are none) and the snapshot at
/// its length.
#[derive(Debug)]
struct Tail {
    tokens: Box<[u32]>,
    page: Option<u32>,
    snap: u32,
    last_use: u64,
}

/// What a lookup found. The caller now owns one reference to each of
/// `pages` and to `snapshot`: the pages become the sequence's first pages,
/// and the snapshot reference is released once its state is copied.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Hit {
    /// Prompt tokens covered by the snapshot (a multiple of [`SNAP_EVERY`], or a
    /// cached completion's length); prefill starts here. Zero on a miss.
    pub tokens: usize,
    /// KV pages of those tokens' full blocks, in order (`tokens / BLOCK` of them).
    pub pages: Vec<u32>,
    pub snapshot: Option<u32>,
    /// A completion hit whose length is not a multiple of [`BLOCK`]: the cached
    /// page with its last `tokens % BLOCK` tokens. The caller copies it into the
    /// sequence's next page and then releases this reference.
    pub tail_page: Option<u32>,
}

#[derive(Debug, Default)]
pub struct PrefixCache {
    nodes: Vec<Option<Node>>,
    free_ids: Vec<usize>,
    root: HashMap<Box<[u32]>, usize>,
    /// Every node, oldest first; among equal times the deepest first.
    lru: BTreeSet<(u64, Reverse<usize>, usize)>,
    clock: u64,
}

impl PrefixCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Cached blocks (each holds one page reference).
    pub fn len(&self) -> usize {
        self.nodes.len() - self.free_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Cached snapshots.
    pub fn snapshots(&self) -> usize {
        self.nodes.iter().flatten().map(|n| n.snap.is_some() as usize + n.tails.len()).sum()
    }

    /// Cached completions.
    pub fn completions(&self) -> usize {
        self.nodes.iter().flatten().map(|n| n.tails.len()).sum()
    }

    fn node(&self, i: usize) -> &Node {
        self.nodes[i].as_ref().unwrap()
    }

    fn child(&self, parent: Option<usize>, block: &[u32]) -> Option<usize> {
        match parent {
            None => self.root.get(block).copied(),
            Some(p) => self.node(p).children.get(block).copied(),
        }
    }

    fn touch(&mut self, path: &[usize]) {
        self.clock += 1;
        for &i in path {
            let n = self.nodes[i].as_mut().unwrap();
            self.lru.remove(&(n.last_use, Reverse(n.depth), i));
            n.last_use = self.clock;
            self.lru.insert((n.last_use, Reverse(n.depth), i));
        }
    }

    /// The longest cached path of full blocks of `tokens`.
    fn walk(&self, tokens: &[u32]) -> Vec<usize> {
        let mut path = Vec::new();
        let mut parent = None;
        for block in tokens.chunks_exact(BLOCK) {
            match self.child(parent, block) {
                Some(c) => {
                    path.push(c);
                    parent = Some(c);
                }
                None => break,
            }
        }
        path
    }

    /// Looks up a prompt; see [`Hit`]. Takes one reference to every page and
    /// to the snapshot it returns.
    pub fn lookup(&mut self, prompt: &[u32], pages: &mut RefPool, snaps: &mut RefPool) -> Hit {
        let path = self.walk(prompt);
        // The deepest block snapshot leaving at least one token to compute.
        let block_hit = path
            .iter()
            .enumerate()
            .rev()
            .find(|&(d, &i)| self.node(i).snap.is_some() && (d + 1) * BLOCK < prompt.len())
            .map(|(d, _)| ((d + 1) * BLOCK, d + 1, None));
        // The longest completion whose tail the prompt continues, again leaving a token.
        let mut tail_hit: Option<(usize, usize, Option<usize>)> = None;
        for (d, &i) in path.iter().enumerate() {
            let end = (d + 1) * BLOCK;
            for (t, tail) in self.node(i).tails.iter().enumerate() {
                let len = end + tail.tokens.len();
                if len < prompt.len() && prompt[end..len] == *tail.tokens && tail_hit.is_none_or(|h| len > h.0) {
                    tail_hit = Some((len, d + 1, Some(t)));
                }
            }
        }
        let best = match (block_hit, tail_hit) {
            (Some(b), Some(t)) => Some(if t.0 > b.0 { t } else { b }),
            (b, t) => b.or(t),
        };
        let Some((tokens, blocks, tail)) = best else {
            if !path.is_empty() {
                self.touch(&path);
            }
            return Hit::default();
        };
        let used = &path[..blocks];
        let last = used[blocks - 1];
        let (snapshot, tail_page) = match tail {
            None => (self.node(last).snap, None),
            Some(t) => {
                self.clock += 1;
                let clock = self.clock;
                let tl = &mut self.nodes[last].as_mut().unwrap().tails[t];
                tl.last_use = clock;
                (Some(tl.snap), tl.page)
            }
        };
        let hit = Hit { tokens, pages: used.iter().map(|&i| self.node(i).page).collect(), snapshot, tail_page };
        for &p in hit.pages.iter().chain(&hit.tail_page) {
            pages.retain(p);
        }
        snaps.retain(hit.snapshot.unwrap());
        self.touch(&path);
        hit
    }

    /// Adds a finished request's committed sequence `tokens` (at least one full
    /// block) with its KV `seq_pages` (one per started block) and snapshot `snap`
    /// at exactly `tokens.len()`. Full blocks enter the tree as [`insert`](Self::insert)
    /// does; the rest becomes a tail holding a reference to the partial page and
    /// the caller's reference to `snap`. Returns `Some(snap)` if it was not
    /// adopted (too short, or the same completion is cached): the caller releases it.
    pub fn insert_completion(&mut self, tokens: &[u32], seq_pages: &[u32], snap: u32, pages: &mut RefPool) -> Option<u32> {
        let full = tokens.len() / BLOCK;
        let rest = &tokens[full * BLOCK..];
        if full == 0 || seq_pages.len() < full + !rest.is_empty() as usize {
            return Some(snap);
        }
        let rejected = self.insert(&tokens[..full * BLOCK], seq_pages, &[], pages);
        debug_assert!(rejected.is_empty());
        let path = self.walk(&tokens[..full * BLOCK]);
        debug_assert_eq!(path.len(), full);
        let last = path[full - 1];
        if self.node(last).tails.iter().any(|t| *t.tokens == *rest) {
            return Some(snap);
        }
        let page = (!rest.is_empty()).then(|| seq_pages[full]);
        if let Some(p) = page {
            pages.retain(p);
        }
        self.clock += 1;
        let tail = Tail { tokens: rest.into(), page, snap, last_use: self.clock };
        self.nodes[last].as_mut().unwrap().tails.push(tail);
        None
    }

    /// Adds a sequence's prefix: `tokens` with KV `seq_pages` (one per full
    /// block; a partial last block is not cached) and snapshots
    /// `(position, id)` at multiples of [`SNAP_EVERY`]. The cache takes its
    /// own reference to each new page. It takes over the caller's reference
    /// to each snapshot it adopts; the ids it returns were not adopted
    /// (already cached there, or not on a full block) and the caller
    /// releases them.
    pub fn insert(&mut self, tokens: &[u32], seq_pages: &[u32], snapshots: &[(usize, u32)], pages: &mut RefPool) -> Vec<u32> {
        let blocks = (tokens.len() / BLOCK).min(seq_pages.len());
        let mut path = Vec::with_capacity(blocks);
        let mut parent = None;
        for (b, block) in tokens.chunks_exact(BLOCK).take(blocks).enumerate() {
            let id = match self.child(parent, block) {
                Some(c) => c,
                None => {
                    let key: Box<[u32]> = block.into();
                    let node = Node {
                        parent,
                        tokens: key.clone(),
                        depth: b + 1,
                        page: seq_pages[b],
                        snap: None,
                        children: HashMap::new(),
                        last_use: 0,
                        tails: Vec::new(),
                    };
                    pages.retain(seq_pages[b]);
                    let id = match self.free_ids.pop() {
                        Some(id) => {
                            self.nodes[id] = Some(node);
                            id
                        }
                        None => {
                            self.nodes.push(Some(node));
                            self.nodes.len() - 1
                        }
                    };
                    match parent {
                        None => self.root.insert(key, id),
                        Some(p) => self.nodes[p].as_mut().unwrap().children.insert(key, id),
                    };
                    self.lru.insert((0, Reverse(b + 1), id));
                    id
                }
            };
            path.push(id);
            parent = Some(id);
        }
        let mut rejected = Vec::new();
        for &(pos, s) in snapshots {
            let ok = pos > 0 && pos % SNAP_EVERY == 0 && pos / BLOCK <= blocks;
            let node = ok.then(|| path[pos / BLOCK - 1]);
            match node {
                Some(i) if self.node(i).snap.is_none() => self.nodes[i].as_mut().unwrap().snap = Some(s),
                _ => rejected.push(s),
            }
        }
        if !path.is_empty() {
            self.touch(&path);
        }
        rejected
    }

    /// Evicts the least recently used block (a leaf), releasing its page and
    /// snapshot. False if the cache is empty.
    pub fn evict_one(&mut self, pages: &mut RefPool, snaps: &mut RefPool) -> bool {
        let Some(&(t, d, i)) = self.lru.iter().next() else { return false };
        self.lru.remove(&(t, d, i));
        let n = self.nodes[i].take().unwrap();
        debug_assert!(n.children.is_empty(), "the oldest node is a leaf");
        match n.parent {
            None => self.root.remove(&n.tokens),
            Some(p) => self.nodes[p].as_mut().unwrap().children.remove(&n.tokens),
        };
        pages.release(n.page);
        if let Some(s) = n.snap {
            snaps.release(s);
        }
        for t in n.tails {
            snaps.release(t.snap);
            if let Some(p) = t.page {
                pages.release(p);
            }
        }
        self.free_ids.push(i);
        true
    }

    /// Evicts least recently used blocks until `pages` has `need` free
    /// pages. A page shared with a running sequence frees nothing, so this
    /// may evict everything and still fall short; returns whether it got there.
    pub fn evict_for_pages(&mut self, need: u32, pages: &mut RefPool, snaps: &mut RefPool) -> bool {
        while pages.free_count() < need {
            if !self.evict_one(pages, snaps) {
                return false;
            }
        }
        true
    }

    /// Drops the least recently used snapshot (keeping the blocks), so the
    /// snapshot pool has a free slot: a node's oldest completion tail (with its
    /// page) before its block snapshot. False if no snapshot can be freed.
    pub fn evict_snapshot(&mut self, pages: &mut RefPool, snaps: &mut RefPool) -> bool {
        let victim = self.lru.iter().map(|&(_, _, i)| i).find(|&i| self.node(i).snap.is_some() || !self.node(i).tails.is_empty());
        let Some(i) = victim else { return false };
        let n = self.nodes[i].as_mut().unwrap();
        if let Some(t) = n.tails.iter().enumerate().min_by_key(|(_, t)| t.last_use).map(|(t, _)| t) {
            let t = n.tails.swap_remove(t);
            snaps.release(t.snap);
            if let Some(p) = t.page {
                pages.release(p);
            }
        } else {
            snaps.release(n.snap.take().unwrap());
        }
        true
    }

    /// Drops the least recently used block snapshot, never a completion tail (keeping the
    /// blocks), so the snapshot pool has a free slot for a prefill's boundary. Admissions use
    /// this: a cold prompt's boundary slots must not evict other conversations' cached turns,
    /// each of which is one slot that saves a whole re-prefill (with four concurrent 32K
    /// conversations on 16 slots, LRU eviction lost three of four follow-ups to a cold
    /// admission). False if no block snapshot can be freed.
    pub fn evict_block_snapshot(&mut self, snaps: &mut RefPool) -> bool {
        let victim = self.lru.iter().map(|&(_, _, i)| i).find(|&i| self.node(i).snap.is_some());
        let Some(i) = victim else { return false };
        snaps.release(self.nodes[i].as_mut().unwrap().snap.take().unwrap());
        true
    }

    /// Evicts everything (for tests and shutdown).
    pub fn clear(&mut self, pages: &mut RefPool, snaps: &mut RefPool) {
        while self.evict_one(pages, snaps) {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| (i.wrapping_mul(2654435761) ^ seed) % 50_000).collect()
    }

    /// Simulates a sequence that prefilled `tokens` into fresh pages and took
    /// snapshots at every SNAP_EVERY, inserts it, and returns its pages and
    /// snapshot refs as the sequence would release them at the end.
    fn run_and_cache(c: &mut PrefixCache, tokens: &[u32], pages: &mut RefPool, snaps: &mut RefPool) -> Vec<u32> {
        let p = pages.alloc_n(tokens.len().div_ceil(BLOCK)).unwrap();
        let s: Vec<(usize, u32)> = (1..=tokens.len() / SNAP_EVERY).map(|k| (k * SNAP_EVERY, snaps.alloc().unwrap())).collect();
        let rejected = c.insert(tokens, &p, &s, pages);
        snaps.release_all(&rejected);
        p
    }

    #[test]
    fn hits_restore_the_deepest_usable_snapshot() {
        let (mut pages, mut snaps) = (RefPool::new(1000), RefPool::new(8));
        let mut c = PrefixCache::new();
        let a = seq(1, 4096 + 100);
        let pa = run_and_cache(&mut c, &a, &mut pages, &mut snaps);
        pages.release_all(&pa); // the sequence finished
        assert_eq!(c.len(), 65);
        assert_eq!(c.snapshots(), 2);

        // Same prompt: the 4096 snapshot, 64 pages, prefill the last 100 tokens.
        let h = c.lookup(&a, &mut pages, &mut snaps);
        assert_eq!(h.tokens, 4096);
        assert_eq!(h.pages, pa[..64]);
        assert!(h.snapshot.is_some());
        pages.release_all(&h.pages);
        snaps.release(h.snapshot.unwrap());

        // Exactly 4096 tokens: the last token must be computed, so 2048.
        assert_eq!(c.lookup(&a[..4096], &mut pages, &mut snaps).tokens, 2048);
        // Shares 3000 tokens: 2048.
        let mut b = a[..3000].to_vec();
        b.extend(seq(7, 500));
        let h = c.lookup(&b, &mut pages, &mut snaps);
        assert_eq!(h.tokens, 2048);
        assert_eq!(h.pages, pa[..32]);
        // Diverges in the first block: miss.
        let mut d = a.clone();
        d[5] += 1;
        assert_eq!(c.lookup(&d, &mut pages, &mut snaps), Hit::default());
        // Shorter than one snapshot: miss.
        assert_eq!(c.lookup(&a[..2000], &mut pages, &mut snaps), Hit::default());
    }

    #[test]
    fn references_balance_and_lru_evicts_oldest_first() {
        let (mut pages, mut snaps) = (RefPool::new(400), RefPool::new(8));
        let mut c = PrefixCache::new();
        let a = seq(1, 2048 + 64);
        let b = seq(2, 2048 + 64);
        for t in [&a, &b] {
            let p = run_and_cache(&mut c, t, &mut pages, &mut snaps);
            pages.release_all(&p);
        }
        // Touch a: b is now the oldest, its deepest block goes first.
        let h = c.lookup(&a, &mut pages, &mut snaps);
        pages.release_all(&h.pages);
        snaps.release(h.snapshot.unwrap());
        assert!(c.evict_one(&mut pages, &mut snaps));
        let hb = c.lookup(&b, &mut pages, &mut snaps);
        assert_eq!(hb.tokens, 2048, "b's snapshot block survives its leaf");
        pages.release_all(&hb.pages);
        snaps.release(hb.snapshot.unwrap());
        let h = c.lookup(&a, &mut pages, &mut snaps);
        assert_eq!(h.tokens, 2048);
        pages.release_all(&h.pages);
        snaps.release(h.snapshot.unwrap());
        // Pages a running sequence still holds are not freed by eviction.
        let held = c.lookup(&b, &mut pages, &mut snaps);
        c.clear(&mut pages, &mut snaps);
        assert_eq!(pages.free_count(), 400 - held.pages.len() as u32);
        assert_eq!(snaps.free_count(), 8 - 1);
        pages.release_all(&held.pages);
        snaps.release(held.snapshot.unwrap());
        assert_eq!((pages.free_count(), snaps.free_count()), (400, 8), "every reference returned");
    }

    #[test]
    fn shared_prefixes_share_pages_and_snapshots() {
        let (mut pages, mut snaps) = (RefPool::new(400), RefPool::new(8));
        let mut c = PrefixCache::new();
        let a = seq(1, 2048 + 300);
        let pa = run_and_cache(&mut c, &a, &mut pages, &mut snaps);
        // b continues from a's cached 2048: it reuses those pages.
        let mut b = a[..2048].to_vec();
        b.extend(seq(9, 2048 + 10));
        let h = c.lookup(&b, &mut pages, &mut snaps);
        assert_eq!(h.tokens, 2048);
        snaps.release(h.snapshot.unwrap());
        let mut pb = h.pages.clone();
        pb.extend(pages.alloc_n(b.len().div_ceil(BLOCK) - pb.len()).unwrap());
        let s4096 = snaps.alloc().unwrap();
        let s2048 = snaps.alloc().unwrap();
        let rejected = c.insert(&b, &pb, &[(2048, s2048), (4096, s4096)], &mut pages);
        assert_eq!(rejected, vec![s2048], "2048 is already cached");
        snaps.release_all(&rejected);
        assert_eq!(c.snapshots(), 2);
        // The shared pages: a, b and the cache.
        assert_eq!(pages.refs(pa[0]), 3);
        pages.release_all(&pa);
        pages.release_all(&pb);
        c.clear(&mut pages, &mut snaps);
        assert_eq!((pages.free_count(), snaps.free_count()), (400, 8));
    }

    #[test]
    fn snapshot_eviction_keeps_blocks() {
        let (mut pages, mut snaps) = (RefPool::new(200), RefPool::new(2));
        let mut c = PrefixCache::new();
        let a = seq(1, 4096 + 1);
        let p = run_and_cache(&mut c, &a, &mut pages, &mut snaps);
        pages.release_all(&p);
        assert_eq!(snaps.free_count(), 0);
        assert!(c.evict_snapshot(&mut pages, &mut snaps));
        assert_eq!(snaps.free_count(), 1);
        assert_eq!(c.len(), 64);
        // The remaining snapshot still serves a hit.
        let h = c.lookup(&a, &mut pages, &mut snaps);
        assert!(h.tokens == 2048 || h.tokens == 4096);
        pages.release_all(&h.pages);
        snaps.release(h.snapshot.unwrap());
        c.clear(&mut pages, &mut snaps);
        assert_eq!((pages.free_count(), snaps.free_count()), (200, 2));
    }

    /// Random inserts, lookups, finishes and evictions; every reference is
    /// returned at the end, and hits only ever cover a true common prefix.
    #[test]
    fn random_workload_balances() {
        let (mut pages, mut snaps) = (RefPool::new(3000), RefPool::new(24));
        let mut c = PrefixCache::new();
        let bases: Vec<Vec<u32>> = (0..4).map(|i| seq(100 + i, 9000)).collect();
        let mut rng = 12345u64;
        let mut next = |m: usize| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng % m as u64) as usize
        };
        let mut live: Vec<(Vec<u32>, Option<u32>)> = Vec::new();
        for _ in 0..300 {
            match next(4) {
                0 | 1 => {
                    let base = &bases[next(4)];
                    let mut t = base[..next(8000) + 1].to_vec();
                    t.extend(seq(next(1000) as u32, next(300)));
                    let h = c.lookup(&t, &mut pages, &mut snaps);
                    assert!(h.tokens < t.len() && h.tokens % SNAP_EVERY == 0);
                    let need = t.len().div_ceil(BLOCK) - h.pages.len();
                    if !c.evict_for_pages(need as u32, &mut pages, &mut snaps) {
                        pages.release_all(&h.pages);
                        if let Some(s) = h.snapshot {
                            snaps.release(s);
                        }
                        continue;
                    }
                    let mut p = h.pages;
                    p.extend(pages.alloc_n(need).unwrap());
                    if let Some(s) = h.snapshot {
                        snaps.release(s);
                    }
                    let mut s = Vec::new();
                    for k in (h.tokens / SNAP_EVERY + 1)..=(t.len() / SNAP_EVERY) {
                        if snaps.free_count() == 0 && !c.evict_snapshot(&mut pages, &mut snaps) {
                            break;
                        }
                        s.push((k * SNAP_EVERY, snaps.alloc().unwrap()));
                    }
                    let rej = c.insert(&t, &p, &s, &mut pages);
                    snaps.release_all(&rej);
                    live.push((p, None));
                }
                2 if !live.is_empty() => {
                    let (p, _) = live.swap_remove(next(live.len()));
                    pages.release_all(&p);
                }
                _ => {
                    c.evict_one(&mut pages, &mut snaps);
                }
            }
        }
        for (p, _) in live {
            pages.release_all(&p);
        }
        c.clear(&mut pages, &mut snaps);
        assert_eq!((pages.free_count(), snaps.free_count()), (3000, 24));
    }

    /// Completion tails: keyed by the exact committed tokens, longest
    /// match wins over a block snapshot, duplicates are rejected, and eviction
    /// returns every page and snapshot.
    #[test]
    fn completion_tails_key_on_exact_tokens_and_evict_cleanly() {
        let (mut pages, mut snaps) = (RefPool::new(1000), RefPool::new(8));
        let mut c = PrefixCache::new();
        // A 2048-token prompt snapshot, then two completions sharing its prefix.
        let base = seq(1, 2100);
        let pb = run_and_cache(&mut c, &base, &mut pages, &mut snaps);
        let mut done = Vec::new();
        for (k, extra) in [(2u32, 37usize), (3, 76)] {
            let mut t = base.clone();
            t.extend(seq(k, extra));
            let p = pages.alloc_n(t.len().div_ceil(BLOCK) - pb.len()).unwrap();
            let all: Vec<u32> = pb.iter().chain(&p).copied().collect();
            let s = snaps.alloc().unwrap();
            assert_eq!(c.insert_completion(&t, &all, s, &mut pages), None);
            // The same completion again is not adopted.
            let s2 = snaps.alloc().unwrap();
            assert_eq!(c.insert_completion(&t, &all, s2, &mut pages), Some(s2));
            snaps.release(s2);
            pages.release_all(&p);
            done.push(t);
        }
        pages.release_all(&pb);
        assert_eq!(c.completions(), 2);

        // A follow-up extending the first completion restores at its length,
        // with the partial page; the 2048 prompt snapshot is shorter.
        let mut f = done[0].clone();
        f.extend(seq(4, 50));
        let h = c.lookup(&f, &mut pages, &mut snaps);
        assert_eq!(h.tokens, done[0].len());
        assert_eq!(h.pages.len(), done[0].len() / BLOCK);
        assert!(h.tail_page.is_some());
        pages.release_all(&h.pages);
        pages.release(h.tail_page.unwrap());
        snaps.release(h.snapshot.unwrap());
        // The second completion ends on a block boundary: no tail page.
        let mut f2 = done[1].clone();
        f2.push(7);
        let h = c.lookup(&f2, &mut pages, &mut snaps);
        assert_eq!((h.tokens, h.tail_page), (done[1].len(), None));
        pages.release_all(&h.pages);
        snaps.release(h.snapshot.unwrap());
        // Exactly the completion: one token must remain, so the prompt snapshot.
        let h = c.lookup(&done[0], &mut pages, &mut snaps);
        assert_eq!(h.tokens, 2048);
        pages.release_all(&h.pages);
        snaps.release(h.snapshot.unwrap());

        // Snapshot pressure drops tails (with their pages) before keeping blocks.
        while c.snapshots() > 1 {
            assert!(c.evict_snapshot(&mut pages, &mut snaps));
        }
        c.clear(&mut pages, &mut snaps);
        assert_eq!((pages.free_count(), snaps.free_count()), (1000, 8));
    }
}
