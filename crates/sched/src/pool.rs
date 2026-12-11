//! Fixed pools of device resources, managed on the host by index: KV pages
//! (reference counted, so a prefix-cache entry and several sequences can
//! share a page), per-lane recurrent-state slots, and prefix snapshots
//! (reference counted like pages).
//!
//! Every pool is allocated once at boot; these types only hand out indices.

/// A pool of `n` reference-counted items (KV pages, snapshots). An item is
/// free when its count is zero.
#[derive(Debug, Clone)]
pub struct RefPool {
    refs: Vec<u32>,
    free: Vec<u32>,
}

impl RefPool {
    pub fn new(n: u32) -> Self {
        // Pop from the end: hand out low indices first.
        Self { refs: vec![0; n as usize], free: (0..n).rev().collect() }
    }

    pub fn capacity(&self) -> u32 {
        self.refs.len() as u32
    }

    pub fn free_count(&self) -> u32 {
        self.free.len() as u32
    }

    /// One item with a count of one, if any is free.
    pub fn alloc(&mut self) -> Option<u32> {
        let i = self.free.pop()?;
        debug_assert_eq!(self.refs[i as usize], 0);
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
        let r = &mut self.refs[i as usize];
        assert!(*r > 0, "retain of free item {i}");
        *r += 1;
    }

    /// Drops a reference; the item is free again when none remain.
    pub fn release(&mut self, i: u32) {
        let r = &mut self.refs[i as usize];
        assert!(*r > 0, "release of free item {i}");
        *r -= 1;
        if *r == 0 {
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
