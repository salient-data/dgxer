//! `DGX_MEM_TRACE=1` (measurement only): the live and peak bytes of every `cuMemAlloc` (device) and
//! `cuMemHostAlloc` (pinned host) allocation made through [`DeviceBuffer`](crate::DeviceBuffer) and
//! [`HostBuffer`](crate::HostBuffer), with the source line that asked for each one.
//!
//! On GB10 both kinds come out of the same unified memory, so a report gives both. With the variable unset or set to
//! anything other than `1`, the allocators read one cached flag and record nothing. The tracker observes only: it
//! makes no CUDA call and touches no stream, so outputs with tracing on equal outputs with it off.
//!
//! Driver-side memory (module images, launch state, any allocation the driver makes for itself) is invisible here.
//! The `[mem-pf]` line therefore also reports the lowest `/proc/meminfo` MemAvailable sampled during a pass, which
//! is the quantity an external memory monitor reads.

use std::collections::HashMap;
use std::panic::Location;
use std::sync::{Mutex, OnceLock};

/// Which allocator a block came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// `cuMemAlloc` ([`DeviceBuffer`](crate::DeviceBuffer)).
    Device,
    /// `cuMemHostAlloc` ([`HostBuffer`](crate::HostBuffer)).
    Host,
}

impl Kind {
    fn ix(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Device => "device",
            Kind::Host => "host",
        }
    }
}

/// Whether `DGX_MEM_TRACE` is exactly `1` (read once per process).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DGX_MEM_TRACE").is_some_and(|v| v == "1"))
}

/// One live block, as recorded at allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub kind: Kind,
    pub bytes: u64,
    pub file: &'static str,
    pub line: u32,
}

impl Block {
    /// `<bytes> <kind> <file>:<line>`, the form trace lines use.
    pub fn describe(&self) -> String {
        format!("{} {} {}:{}", self.bytes, self.kind.name(), self.file, self.line)
    }
}

/// Live bytes per kind, at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Live {
    pub device: u64,
    pub host: u64,
}

/// What happened since the last [`Tracker::mark`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SinceMark {
    /// Live bytes at the mark.
    pub at_mark: Live,
    /// Live bytes now.
    pub now: Live,
    /// The highest live bytes reached since the mark, minus the live bytes at the mark (0 if never above it).
    pub peak_above: Live,
    /// The largest single block allocated since the mark, freed or not.
    pub largest_new: Option<Block>,
    /// Blocks allocated and freed since the mark.
    pub allocs: u64,
    pub frees: u64,
}

#[derive(Default)]
struct State {
    live: [u64; 2],
    mark: [u64; 2],
    peak: [u64; 2],
    largest_new: Option<Block>,
    allocs: u64,
    frees: u64,
    blocks: HashMap<(Kind, u64), Block>,
}

/// The accounting, kept apart from the allocators so it runs without a GPU.
#[derive(Default)]
pub struct Tracker {
    s: Mutex<State>,
}

impl Tracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a new block at address `ptr`.
    pub fn alloc(&self, kind: Kind, ptr: u64, bytes: u64, at: &'static Location<'static>) {
        let b = Block { kind, bytes, file: at.file(), line: at.line() };
        let mut s = self.s.lock().unwrap_or_else(|e| e.into_inner());
        let i = kind.ix();
        if let Some(old) = s.blocks.insert((kind, ptr), b) {
            // The driver reused an address whose free went unrecorded: drop the stale block's bytes.
            s.live[i] = s.live[i].saturating_sub(old.bytes);
        }
        s.live[i] += bytes;
        s.peak[i] = s.peak[i].max(s.live[i]);
        if s.largest_new.is_none_or(|l| bytes > l.bytes) {
            s.largest_new = Some(b);
        }
        s.allocs += 1;
    }

    /// Records the free of the block at `ptr`; an address with no recorded block is ignored.
    pub fn free(&self, kind: Kind, ptr: u64) {
        let mut s = self.s.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(b) = s.blocks.remove(&(kind, ptr)) {
            let i = kind.ix();
            s.live[i] = s.live[i].saturating_sub(b.bytes);
            s.frees += 1;
        }
    }

    /// Starts a new interval: the peak restarts from the live bytes now, and the largest-new and count fields clear.
    /// Returns the live bytes at the mark.
    pub fn mark(&self) -> Live {
        let mut s = self.s.lock().unwrap_or_else(|e| e.into_inner());
        s.mark = s.live;
        s.peak = s.live;
        s.largest_new = None;
        s.allocs = 0;
        s.frees = 0;
        Live { device: s.live[0], host: s.live[1] }
    }

    pub fn since_mark(&self) -> SinceMark {
        let s = self.s.lock().unwrap_or_else(|e| e.into_inner());
        let l = |a: [u64; 2]| Live { device: a[0], host: a[1] };
        SinceMark {
            at_mark: l(s.mark),
            now: l(s.live),
            peak_above: l([s.peak[0].saturating_sub(s.mark[0]), s.peak[1].saturating_sub(s.mark[1])]),
            largest_new: s.largest_new,
            allocs: s.allocs,
            frees: s.frees,
        }
    }

    pub fn live(&self) -> Live {
        let s = self.s.lock().unwrap_or_else(|e| e.into_inner());
        Live { device: s.live[0], host: s.live[1] }
    }

    /// The largest live block of `kind`, if any (ties: the lower address, so the answer is stable).
    pub fn largest_live(&self, kind: Kind) -> Option<Block> {
        let s = self.s.lock().unwrap_or_else(|e| e.into_inner());
        s.blocks.iter().filter(|((k, _), _)| *k == kind).max_by_key(|((_, p), b)| (b.bytes, std::cmp::Reverse(*p))).map(|(_, b)| *b)
    }

    /// Live bytes summed per source line, largest first, at most `n` entries: `(bytes, blocks, kind, file, line)`.
    pub fn top_owners(&self, n: usize) -> Vec<(u64, u64, Kind, &'static str, u32)> {
        let s = self.s.lock().unwrap_or_else(|e| e.into_inner());
        let mut by: HashMap<(Kind, &'static str, u32), (u64, u64)> = HashMap::new();
        for b in s.blocks.values() {
            let e = by.entry((b.kind, b.file, b.line)).or_default();
            e.0 += b.bytes;
            e.1 += 1;
        }
        let mut v: Vec<_> = by.into_iter().map(|((k, f, l), (bytes, cnt))| (bytes, cnt, k, f, l)).collect();
        v.sort_by(|a, b| b.0.cmp(&a.0).then(a.3.cmp(b.3)).then(a.4.cmp(&b.4)));
        v.truncate(n);
        v
    }
}

/// The process-wide tracker the allocators feed when [`enabled`].
pub fn global() -> &'static Tracker {
    static T: OnceLock<Tracker> = OnceLock::new();
    T.get_or_init(Tracker::new)
}

/// MemAvailable from `/proc/meminfo` text, in KiB.
pub fn parse_mem_available_kib(meminfo: &str) -> Option<u64> {
    meminfo.lines().find_map(|l| l.strip_prefix("MemAvailable:")).and_then(|r| r.split_whitespace().next()).and_then(|n| n.parse().ok())
}

/// MemAvailable now, in KiB (None if `/proc/meminfo` cannot be read or parsed).
pub fn mem_available_kib() -> Option<u64> {
    parse_mem_available_kib(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

/// Bytes as MiB with one decimal, for trace lines.
pub fn mib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / (1u64 << 20) as f64)
}

/// The lowest MemAvailable seen across a pass's samples, with the first sample kept apart.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AvailMin {
    pub first_kib: Option<u64>,
    pub min_kib: Option<u64>,
    pub samples: u32,
}

impl AvailMin {
    pub fn add(&mut self, kib: Option<u64>) {
        let Some(k) = kib else { return };
        self.first_kib.get_or_insert(k);
        self.min_kib = Some(self.min_kib.map_or(k, |m| m.min(k)));
        self.samples += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[track_caller]
    fn here() -> &'static Location<'static> {
        Location::caller()
    }

    #[test]
    fn peak_above_mark_counts_growth_after_the_mark_only() {
        let t = Tracker::new();
        t.alloc(Kind::Device, 0x1000, 100, here());
        t.alloc(Kind::Host, 0x9000, 7, here());
        assert_eq!(t.mark(), Live { device: 100, host: 7 });
        let big = here();
        t.alloc(Kind::Device, 0x2000, 50, big);
        t.alloc(Kind::Device, 0x3000, 30, here());
        t.free(Kind::Device, 0x2000);
        t.free(Kind::Device, 0x3000);
        let m = t.since_mark();
        assert_eq!(m.peak_above, Live { device: 80, host: 0 });
        assert_eq!(m.now, Live { device: 100, host: 7 });
        assert_eq!(m.largest_new.map(|b| (b.bytes, b.line)), Some((50, big.line())));
        assert_eq!((m.allocs, m.frees), (2, 2));
        // A new mark restarts the interval.
        t.mark();
        assert_eq!(t.since_mark().peak_above, Live::default());
        assert_eq!(t.since_mark().largest_new, None);
    }

    #[test]
    fn frees_of_unknown_addresses_and_reused_addresses_keep_live_bytes_right() {
        let t = Tracker::new();
        t.free(Kind::Device, 0x1);
        assert_eq!(t.live(), Live::default());
        t.alloc(Kind::Device, 0x1, 10, here());
        // Same address, other kind: a separate block.
        t.alloc(Kind::Host, 0x1, 4, here());
        // Same address and kind again (an unrecorded free): the stale block's bytes go.
        t.alloc(Kind::Device, 0x1, 6, here());
        assert_eq!(t.live(), Live { device: 6, host: 4 });
        t.free(Kind::Device, 0x1);
        t.free(Kind::Host, 0x1);
        assert_eq!(t.live(), Live::default());
    }

    #[test]
    fn largest_live_and_owners_name_the_calling_line() {
        let t = Tracker::new();
        let a = here();
        let b = here();
        for p in 0..3u64 {
            t.alloc(Kind::Device, 0x100 + p, 40, a);
        }
        t.alloc(Kind::Device, 0x200, 90, b);
        t.alloc(Kind::Host, 0x300, 500, b);
        assert_eq!(t.largest_live(Kind::Device).map(|x| (x.bytes, x.line)), Some((90, b.line())));
        assert_eq!(t.largest_live(Kind::Host).map(|x| x.bytes), Some(500));
        let o = t.top_owners(2);
        assert_eq!(o.len(), 2);
        assert_eq!((o[0].0, o[0].1, o[0].2), (500, 1, Kind::Host));
        assert_eq!((o[1].0, o[1].1, o[1].4), (120, 3, a.line()));
        assert!(o[1].3.ends_with("memtrace.rs"));
    }

    #[test]
    fn meminfo_parse_and_min() {
        let txt = "MemTotal:       128000000 kB\nMemFree:          1000 kB\nMemAvailable:   117600000 kB\n";
        assert_eq!(parse_mem_available_kib(txt), Some(117_600_000));
        assert_eq!(parse_mem_available_kib("MemTotal: 1 kB\n"), None);
        let mut m = AvailMin::default();
        m.add(None);
        m.add(Some(30));
        m.add(Some(10));
        m.add(Some(20));
        assert_eq!(m, AvailMin { first_kib: Some(30), min_kib: Some(10), samples: 3 });
        assert_eq!(mib(3 << 20), "3.0");
    }
}
