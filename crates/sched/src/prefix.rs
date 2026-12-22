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
//! [`RefPool`]s, its page references as the cache's own
//! ([`RefPool::retain_cached`]). Nodes are evicted least recently used first; the oldest
//! node is always a leaf, because a lookup or insert touches the whole path
//! with the same timestamp. A node's tails go with it.

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap};

use crate::pool::RefPool;

/// Tokens per KV page and per tree node.
pub const BLOCK: usize = 64;
/// Tokens between recurrent-state snapshots.
pub const SNAP_EVERY: usize = 2048;

#[derive(Debug, Clone)]
struct Node {
    parent: Option<usize>,
    /// The block's tokens (key in the parent's child map).
    tokens: Box<[u32]>,
    /// Blocks from the root, including this one.
    depth: usize,
    page: u32,
    /// The page holds a row the decode kernels wrote (a prompt's last row, fed by the first round, or a
    /// completion's rows): a later prefill-written copy of the same block replaces it on insert,
    /// so a restore reads the KV a cold recompute writes.
    decode: bool,
    snap: Option<u32>,
    children: HashMap<Box<[u32]>, usize>,
    last_use: u64,
    /// Cached completions ending in this node's next block.
    tails: Vec<Tail>,
}

/// A cached completion's end past its last full block: its tokens (0 to 63), the
/// partial KV page holding them (None when there are none) and the snapshot at
/// its length.
#[derive(Debug, Clone)]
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
    /// The first of `pages` whose block holds a decode-written row, if any. Every row the
    /// sequence computes past it attended to that row, so its blocks count as decode-written too.
    pub decode_block: Option<usize>,
}

#[derive(Debug, Default, Clone)]
pub struct PrefixCache {
    nodes: Vec<Option<Node>>,
    free_ids: Vec<usize>,
    root: HashMap<Box<[u32]>, usize>,
    /// Every node, oldest first; among equal times the deepest first.
    lru: BTreeSet<(u64, Reverse<usize>, usize)>,
    clock: u64,
    /// Decode-written pages replaced by prefill-written copies, since boot.
    page_swaps: u64,
    /// Page swap off (DGX_DECODE_PAGE_SWAP=0): blocks are still flagged, but no page is replaced (the cache
    /// behaves as before the page swap).
    swap_off: bool,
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

    /// Decode-written pages replaced by prefill-written copies since boot.
    pub fn page_swaps(&self) -> u64 {
        self.page_swaps
    }

    /// Turns the page replacement on (the default) or off. Off, blocks are still flagged.
    pub fn set_decode_page_swap(&mut self, on: bool) {
        self.swap_off = !on;
    }

    /// Cached snapshots.
    pub fn snapshots(&self) -> usize {
        self.nodes.iter().flatten().map(|n| n.snap.is_some() as usize + n.tails.len()).sum()
    }

    /// Every page the cache holds, with the number of its entries that hold it.
    #[cfg(test)]
    pub(crate) fn page_refs(&self) -> HashMap<u32, u32> {
        let mut refs = HashMap::new();
        for n in self.nodes.iter().flatten() {
            for p in std::iter::once(n.page).chain(n.tails.iter().filter_map(|t| t.page)) {
                *refs.entry(p).or_insert(0) += 1;
            }
        }
        refs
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
        let decode_block = used.iter().position(|&i| self.node(i).decode);
        let hit = Hit { tokens, pages: used.iter().map(|&i| self.node(i).page).collect(), snapshot, tail_page, decode_block };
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
        self.insert_completion_from(tokens, seq_pages, snap, pages, usize::MAX)
    }

    /// As [`insert_completion`](Self::insert_completion), with blocks `decode_from..` marked
    /// decode-written ([`insert_from`](Self::insert_from)).
    pub fn insert_completion_from(&mut self, tokens: &[u32], seq_pages: &[u32], snap: u32, pages: &mut RefPool, decode_from: usize) -> Option<u32> {
        let full = tokens.len() / BLOCK;
        let rest = &tokens[full * BLOCK..];
        if full == 0 || seq_pages.len() < full + !rest.is_empty() as usize {
            return Some(snap);
        }
        let rejected = self.insert_from(&tokens[..full * BLOCK], seq_pages, &[], pages, decode_from);
        debug_assert!(rejected.is_empty());
        let path = self.walk(&tokens[..full * BLOCK]);
        debug_assert_eq!(path.len(), full);
        let last = path[full - 1];
        if self.node(last).tails.iter().any(|t| *t.tokens == *rest) {
            return Some(snap);
        }
        let page = (!rest.is_empty()).then(|| seq_pages[full]);
        if let Some(p) = page {
            pages.retain_cached(p);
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
        self.insert_from(tokens, seq_pages, snapshots, pages, usize::MAX)
    }

    /// As [`insert`](Self::insert), where blocks `decode_from..` of `tokens` hold a row the decode
    /// kernels wrote and the blocks before it were written by prefill. A new node
    /// remembers which; an existing node whose page is decode-written takes this sequence's
    /// prefill-written page instead (the cache retains the new page and releases the old one, which
    /// stays live while a lane's page row still holds it). `usize::MAX`: every block prefill-written.
    pub fn insert_from(&mut self, tokens: &[u32], seq_pages: &[u32], snapshots: &[(usize, u32)], pages: &mut RefPool, decode_from: usize) -> Vec<u32> {
        let blocks = (tokens.len() / BLOCK).min(seq_pages.len());
        let mut path = Vec::with_capacity(blocks);
        let mut parent = None;
        for (b, block) in tokens.chunks_exact(BLOCK).take(blocks).enumerate() {
            let id = match self.child(parent, block) {
                Some(c) => {
                    let n = self.nodes[c].as_mut().unwrap();
                    if !self.swap_off && n.decode && b < decode_from && n.page != seq_pages[b] {
                        pages.retain_cached(seq_pages[b]);
                        pages.release_cached(n.page);
                        n.page = seq_pages[b];
                        n.decode = false;
                        self.page_swaps += 1;
                    }
                    c
                }
                None => {
                    let key: Box<[u32]> = block.into();
                    let node = Node {
                        parent,
                        tokens: key.clone(),
                        depth: b + 1,
                        page: seq_pages[b],
                        decode: b >= decode_from,
                        snap: None,
                        children: HashMap::new(),
                        last_use: 0,
                        tails: Vec::new(),
                    };
                    pages.retain_cached(seq_pages[b]);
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
        pages.release_cached(n.page);
        if let Some(s) = n.snap {
            snaps.release(s);
        }
        for t in n.tails {
            snaps.release(t.snap);
            if let Some(p) = t.page {
                pages.release_cached(p);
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
                pages.release_cached(p);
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

    /// The root block above node `i`: its conversation, for [`evict_unprotected`](Self::evict_unprotected).
    fn root_of(&self, mut i: usize) -> usize {
        while let Some(p) = self.node(i).parent {
            i = p;
        }
        i
    }

    /// Retention `recent2`: drops the least recently used snapshot holder
    /// that is not among the `keep` most recent holders of its conversation. A holder is a node's block
    /// snapshot (dropped with its blocks kept) or one of its completion tails (dropped with its page).
    /// A conversation is the subtree under one root block. Recency is the node's `last_use` for a block
    /// snapshot and the tail's own for a tail. Ties go deepest first, both when protecting and when
    /// evicting, as in the LRU order.
    ///
    /// Under LRU, with the least recently used conversation's deepest node going first, a follow-up turn
    /// lost the one snapshot it needed: F1A S8 had 17 of 40 follow-ups restore nothing. False if every
    /// holder is protected.
    pub fn evict_unprotected(&mut self, keep: usize, pages: &mut RefPool, snaps: &mut RefPool) -> bool {
        // (recency, depth, node, tail index; None: the block snapshot)
        let mut h: Vec<(u64, usize, usize, Option<usize>)> = Vec::new();
        for (i, n) in self.nodes.iter().enumerate() {
            let Some(n) = n else { continue };
            if n.snap.is_some() {
                h.push((n.last_use, n.depth, i, None));
            }
            for (t, tl) in n.tails.iter().enumerate() {
                h.push((tl.last_use, n.depth, i, Some(t)));
            }
        }
        // Most recent first, deepest first among equals: the first `keep` per conversation are protected.
        h.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
        let mut seen: HashMap<usize, usize> = HashMap::new();
        let mut victim: Option<(u64, usize, usize, Option<usize>)> = None;
        for &x in &h {
            let c = seen.entry(self.root_of(x.2)).or_insert(0);
            *c += 1;
            // Unprotected: keep the least recently used, the deepest among equals.
            if *c > keep && victim.is_none_or(|v| x.0 < v.0 || (x.0 == v.0 && x.1 > v.1)) {
                victim = Some(x);
            }
        }
        let Some((_, _, i, tail)) = victim else { return false };
        let n = self.nodes[i].as_mut().unwrap();
        match tail {
            Some(t) => {
                let tl = n.tails.swap_remove(t);
                snaps.release(tl.snap);
                if let Some(p) = tl.page {
                    pages.release_cached(p);
                }
            }
            None => snaps.release(n.snap.take().unwrap()),
        }
        true
    }

    /// Evicts everything (for tests and shutdown).
    pub fn clear(&mut self, pages: &mut RefPool, snaps: &mut RefPool) {
        while self.evict_one(pages, snaps) {}
    }

    /// The page and decode-written flag of each cached block along `tokens` (tests).
    #[cfg(test)]
    pub(crate) fn path_pages(&self, tokens: &[u32]) -> Vec<(u32, bool)> {
        self.walk(tokens).iter().map(|&i| (self.node(i).page, self.node(i).decode)).collect()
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

    /// A 2,048-token prompt: its first round writes row 2047, so block 31 is
    /// decode-written. A longer prompt's prefill of the same block replaces it (and its pass-end
    /// snapshot attaches there); the first lane, still running, keeps its page alive. A prefill copy
    /// never replaces a prefill-written page, and a decode-written copy never replaces anything.
    #[test]
    fn decode_written_block_is_replaced_by_a_prefill_copy() {
        let (mut pages, mut snaps) = (RefPool::new(1000), RefPool::new(8));
        let mut c = PrefixCache::new();
        let a = seq(1, 2048);
        let pa = pages.alloc_n(33).unwrap();
        assert!(c.insert_from(&a, &pa, &[], &mut pages, 2047 / BLOCK).is_empty());
        let path = c.path_pages(&a);
        assert_eq!(path.len(), 32);
        assert!(path[..31].iter().all(|&(_, d)| !d) && path[31] == (pa[31], true));
        assert_eq!(pages.refs(pa[31]), 2);

        // A decode-written copy (another lane whose own last row is in block 31) is not taken.
        let pd = pages.alloc_n(33).unwrap();
        assert!(c.insert_from(&a, &pd, &[], &mut pages, 31).is_empty());
        assert_eq!((c.path_pages(&a)[31], c.page_swaps()), ((pa[31], true), 0));
        assert_eq!(pages.refs(pd[31]), 1);
        pages.release_all(&pd);

        // A longer prompt prefilled block 31: its page replaces the decode-written one.
        let mut b = a.clone();
        b.extend(seq(2, 100));
        let pb = pages.alloc_n(35).unwrap();
        let sb = snaps.alloc().unwrap();
        assert!(c.insert_from(&b, &pb, &[(2048, sb)], &mut pages, (b.len() - 1) / BLOCK).is_empty());
        let path = c.path_pages(&b);
        assert_eq!(path.len(), 33);
        assert_eq!(c.page_swaps(), 1);
        assert_eq!(path[31], (pb[31], false));
        assert!(path[..31].iter().zip(&pa).all(|(&(p, d), &q)| p == q && !d));
        assert_eq!(path[32], (pb[32], false));
        // The first lane still holds the old page: one reference left, not free.
        assert_eq!((pages.refs(pa[31]), pages.refs(pb[31])), (1, 2));
        assert_eq!(c.snapshots(), 1);
        // The swapped block serves a hit at its snapshot, with the prefill-written page.
        let h = c.lookup(&b, &mut pages, &mut snaps);
        assert_eq!((h.tokens, h.decode_block, h.snapshot), (2048, None, Some(sb)));
        assert_eq!(h.pages[31], pb[31]);
        pages.release_all(&h.pages);
        snaps.release(sb);

        // A prefill copy does not replace a prefill-written page.
        let pc = pages.alloc_n(35).unwrap();
        assert!(c.insert_from(&b, &pc, &[], &mut pages, usize::MAX).is_empty());
        assert_eq!((c.path_pages(&b)[31], c.page_swaps()), ((pb[31], false), 1));
        assert_eq!(pages.refs(pc[31]), 1);

        // Every lane ends; everything returns.
        pages.release_all(&pa);
        pages.release_all(&pb);
        pages.release_all(&pc);
        c.clear(&mut pages, &mut snaps);
        assert_eq!((pages.free_count(), snaps.free_count()), (1000, 8));
    }

    /// A hit whose path holds a decode-written block names the first one: here blocks 10 on
    /// (a turn's generated rows, or rows computed after them), with a block snapshot at 2048.
    #[test]
    fn a_hit_through_decode_written_blocks_reports_the_first() {
        let (mut pages, mut snaps) = (RefPool::new(1000), RefPool::new(8));
        let mut c = PrefixCache::new();
        let a = seq(3, 3000);
        let pa = pages.alloc_n(47).unwrap();
        let s = snaps.alloc().unwrap();
        assert!(c.insert_from(&a, &pa, &[(2048, s)], &mut pages, 10).is_empty());
        pages.release_all(&pa);
        let h = c.lookup(&a, &mut pages, &mut snaps);
        assert_eq!((h.tokens, h.decode_block), (2048, Some(10)));
        pages.release_all(&h.pages);
        snaps.release(h.snapshot.unwrap());
        // A prompt that ends before any snapshot misses.
        assert_eq!(c.lookup(&a[..600], &mut pages, &mut snaps), Hit::default());
        c.clear(&mut pages, &mut snaps);
        assert_eq!((pages.free_count(), snaps.free_count()), (1000, 8));
    }
}
