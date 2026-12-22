//! Fixed pools of device resources, managed on the host by index: KV pages
//! (reference counted, so a prefix-cache entry and several sequences can
//! share a page), per-lane recurrent-state slots, and prefix snapshots
//! (reference counted like pages).
//!
//! Every pool is allocated once at boot; these types only hand out indices.

/// A pool of `n` reference-counted items (KV pages, snapshots). An item is
/// free when its count is zero.
///
/// The pool knows which references are the prefix cache's ([`retain_cached`](Self::retain_cached)), so it can count
/// the items that only the cache holds: evicting the cache frees exactly those. The count changes only where a
/// reference is taken or dropped, by at most one, so it is exact at any time and reading it costs nothing. An item in
/// two cache entries counts once, and an item that a sequence also holds does not count.
#[derive(Debug, Clone)]
pub struct RefPool {
    refs: Vec<u32>,
    free: Vec<u32>,
    /// Per item: how many of its references the prefix cache holds.
    cached: Vec<u32>,
    /// Items whose references are all the cache's (`refs == cached > 0`).
    evictable: u32,
    /// References taken and dropped so far: while it stays the same, so does everything else here.
    changes: u64,
}

impl RefPool {
    pub fn new(n: u32) -> Self {
        // Pop from the end: hand out low indices first.
        Self { refs: vec![0; n as usize], free: (0..n).rev().collect(), cached: vec![0; n as usize], evictable: 0, changes: 0 }
    }

    /// How many times a reference was taken or dropped.
    pub fn changes(&self) -> u64 {
        self.changes
    }

    pub fn capacity(&self) -> u32 {
        self.refs.len() as u32
    }

    pub fn free_count(&self) -> u32 {
        self.free.len() as u32
    }

    /// Items that only the prefix cache holds: what evicting all of it would free.
    pub fn evictable_count(&self) -> u32 {
        self.evictable
    }

    /// One item with a count of one, if any is free.
    pub fn alloc(&mut self) -> Option<u32> {
        let i = self.free.pop()?;
        debug_assert_eq!(self.refs[i as usize], 0);
        self.changes += 1;
        self.refs[i as usize] = 1;
        Some(i)
    }

    /// `n` items, each with a count of one, or none if fewer than `n` are free.
    pub fn alloc_n(&mut self, n: usize) -> Option<Vec<u32>> {
        if self.free.len() < n {
            return None;
        }
        Some((0..n).map(|_| self.alloc().unwrap()).collect())
    }

    /// Adds a reference to a live item.
    pub fn retain(&mut self, i: u32) {
        self.changes += 1;
        let r = &mut self.refs[i as usize];
        assert!(*r > 0, "retain of free item {i}");
        if *r == self.cached[i as usize] {
            self.evictable -= 1;
        }
        *r += 1;
    }

    /// Adds the prefix cache's reference to a live item. It never makes an item evictable, nor stops it being so.
    pub fn retain_cached(&mut self, i: u32) {
        self.changes += 1;
        let r = &mut self.refs[i as usize];
        assert!(*r > 0, "retain of free item {i}");
        *r += 1;
        self.cached[i as usize] += 1;
    }

    /// Drops a reference that is not the cache's; the item is free again when none remain.
    pub fn release(&mut self, i: u32) {
        self.changes += 1;
        let (r, c) = (&mut self.refs[i as usize], self.cached[i as usize]);
        assert!(*r > 0, "release of free item {i}");
        assert!(*r > c, "release of item {i}: its {r} references are all the prefix cache's");
        *r -= 1;
        if *r == 0 {
            self.free.push(i);
        } else if *r == c {
            self.evictable += 1;
        }
    }

    /// Drops one of the prefix cache's references; the item is free again when none of any kind remain.
    pub fn release_cached(&mut self, i: u32) {
        self.changes += 1;
        let (r, c) = (&mut self.refs[i as usize], &mut self.cached[i as usize]);
        assert!(*c > 0, "the prefix cache holds no reference to item {i}");
        *r -= 1;
        *c -= 1;
        if *r == 0 {
            self.evictable -= 1;
            self.free.push(i);
        }
    }

    pub fn release_all(&mut self, items: &[u32]) {
        for &i in items {
            self.release(i);
        }
    }

    pub fn refs(&self, i: u32) -> u32 {
        self.refs[i as usize]
    }
}

/// A pool of exclusively owned slots (per-lane GDN, conv and PLE state).
#[derive(Debug, Clone)]
pub struct SlotPool {
    used: Vec<bool>,
    free: Vec<u32>,
}

impl SlotPool {
    pub fn new(n: u32) -> Self {
        Self { used: vec![false; n as usize], free: (0..n).rev().collect() }
    }

    pub fn free_count(&self) -> u32 {
        self.free.len() as u32
    }

    pub fn alloc(&mut self) -> Option<u32> {
        let i = self.free.pop()?;
        self.used[i as usize] = true;
        Some(i)
    }

    pub fn free(&mut self, i: u32) {
        assert!(self.used[i as usize], "free of unused slot {i}");
        self.used[i as usize] = false;
        self.free.push(i);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ref_pool_counts() {
        let mut p = RefPool::new(4);
        let a = p.alloc_n(3).unwrap();
        assert_eq!(a, vec![0, 1, 2]);
        assert!(p.alloc_n(2).is_none(), "all or nothing");
        assert_eq!(p.free_count(), 1);
        p.retain(1);
        p.release(1);
        assert_eq!(p.free_count(), 1, "still referenced");
        p.release(1);
        assert_eq!(p.free_count(), 2);
        assert_eq!(p.refs(0), 1);
    }

    /// The evictable count over an item's life: a sequence's page, cached in one entry, in two, shared again by a hit.
    #[test]
    fn ref_pool_counts_the_items_only_the_cache_holds() {
        let mut p = RefPool::new(2);
        let i = p.alloc().unwrap();
        let counts = |p: &RefPool| (p.evictable_count(), p.free_count());
        p.retain_cached(i);
        assert_eq!(counts(&p), (0, 1), "the sequence still holds it");
        p.retain_cached(i);
        p.release(i);
        assert_eq!(counts(&p), (1, 1), "two entries of the cache count once");
        p.retain(i);
        assert_eq!(counts(&p), (0, 1), "a hit shares it");
        p.release_cached(i);
        assert_eq!(counts(&p), (0, 1));
        p.release(i);
        assert_eq!(counts(&p), (1, 1));
        p.release_cached(i);
        assert_eq!(counts(&p), (0, 2), "evicted");
        // Evicted while a sequence holds it: free when the sequence ends, never evictable.
        let i = p.alloc().unwrap();
        p.retain_cached(i);
        p.release_cached(i);
        assert_eq!(counts(&p), (0, 1));
        p.release(i);
        assert_eq!(counts(&p), (0, 2));
    }

    #[test]
    #[should_panic(expected = "are all the prefix cache's")]
    fn ref_pool_a_sequence_cannot_drop_the_caches_reference() {
        let mut p = RefPool::new(1);
        let i = p.alloc().unwrap();
        p.retain_cached(i);
        p.release(i);
        p.release(i);
    }

    #[test]
    #[should_panic(expected = "release of free item")]
    fn ref_pool_double_release() {
        let mut p = RefPool::new(1);
        let i = p.alloc().unwrap();
        p.release(i);
        p.release(i);
    }

    #[test]
    fn slot_pool() {
        let mut s = SlotPool::new(2);
        let (a, b) = (s.alloc().unwrap(), s.alloc().unwrap());
        assert!(s.alloc().is_none());
        s.free(a);
        assert_eq!(s.alloc(), Some(a));
        s.free(b);
    }
}
