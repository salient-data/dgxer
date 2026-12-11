//! The packed weight file: the device regions byte for byte, so a boot reads
//! them with `O_DIRECT` and copies them into place without packing.
//!
//! Layout (little-endian):
//!
//! ```text
//! 0         header, HEADER_BYTES:
//!             magic "DGXW0001"; u32 layout version; u32 header length;
//!             [u8; 64] checkpoint revision (NUL-padded); u64 FNV-1a hash of the
//!             header bytes after the hash field; 4 x {u64 file offset, u64 bytes}
//!             region table; u32 entry count; entries {u16 name length, name,
//!             u8 region, u64 offset, u64 bytes}
//! 2 MiB     region blobs, in [`REGIONS`](crate::REGIONS) order, each starting on
//!           a 2 MiB boundary
//! ```
//!
//! A file whose magic, layout version, revision or hash differs is refused.

use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use dgx_gpu::{Context, Event, HostBuffer, Stream, sys};

use crate::cold::{SLOT_BYTES, SLOTS, Stats};
use crate::uring::{self, Ring};
use crate::{Entry, Error, LAYOUT_VERSION, Manifest, REGIONS, Region, Result, Weights, cuda};

pub const MAGIC: &[u8; 8] = b"DGXW0001";
pub const HEADER_BYTES: u64 = 2 << 20;
pub const BLOB_ALIGN: u64 = 2 << 20;
const HASH_AT: usize = 80;
const QUEUE_DEPTH: u32 = 32;

fn fnv1a(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))
}

/// File offset of each region's blob.
pub fn region_offsets(m: &Manifest) -> [u64; 4] {
    let mut at = HEADER_BYTES;
    let mut out = [0; 4];
    for r in REGIONS {
        out[r as usize] = at;
        at = (at + m.region_bytes[r as usize]).next_multiple_of(BLOB_ALIGN);
    }
    out
}

fn encode_header(m: &Manifest, revision: &str) -> Result<Vec<u8>> {
    let mut h = Vec::with_capacity(1 << 16);
    h.extend_from_slice(MAGIC);
    h.extend_from_slice(&LAYOUT_VERSION.to_le_bytes());
    h.extend_from_slice(&0u32.to_le_bytes()); // length, set below
    let mut rev = [0u8; 64];
    let rb = revision.as_bytes();
    if rb.len() > 64 {
        return Err(Error::Format(revision.into(), "revision longer than 64 bytes".into()));
    }
    rev[..rb.len()].copy_from_slice(rb);
    h.extend_from_slice(&rev);
    h.extend_from_slice(&0u64.to_le_bytes()); // hash, set below
    let offs = region_offsets(m);
    for r in REGIONS {
        h.extend_from_slice(&offs[r as usize].to_le_bytes());
        h.extend_from_slice(&m.region_bytes[r as usize].to_le_bytes());
    }
    h.extend_from_slice(&(m.entries.len() as u32).to_le_bytes());
    for e in &m.entries {
        h.extend_from_slice(&(e.name.len() as u16).to_le_bytes());
        h.extend_from_slice(e.name.as_bytes());
        h.push(e.region as u8);
        h.extend_from_slice(&e.offset.to_le_bytes());
        h.extend_from_slice(&e.bytes.to_le_bytes());
    }
    if h.len() as u64 > HEADER_BYTES {
        return Err(Error::Format("header".into(), format!("{} bytes exceed {HEADER_BYTES}", h.len())));
    }
    let len = h.len() as u32;
    h[12..16].copy_from_slice(&len.to_le_bytes());
    let hash = fnv1a(&h[HASH_AT + 8..]);
    h[HASH_AT..HASH_AT + 8].copy_from_slice(&hash.to_le_bytes());
    Ok(h)
}

/// Parses and checks a header; returns the manifest.
pub fn decode_header(b: &[u8], revision: &str, what: &str) -> Result<Manifest> {
    let bad = |m: String| Error::Format(what.into(), m);
    if b.len() < 16 || &b[..8] != MAGIC {
        return Err(bad("bad magic".into()));
    }
    let u32_at = |p: usize| u32::from_le_bytes(b[p..p + 4].try_into().unwrap());
    let u64_at = |p: usize| u64::from_le_bytes(b[p..p + 8].try_into().unwrap());
    let version = u32_at(8);
    if version != LAYOUT_VERSION {
        return Err(bad(format!("layout version {version}, this engine packs version {LAYOUT_VERSION}")));
    }
    let len = u32_at(12) as usize;
    if len > b.len() || len < HASH_AT + 8 {
        return Err(bad(format!("header length {len}")));
    }
    if u64_at(HASH_AT) != fnv1a(&b[HASH_AT + 8..len]) {
        return Err(bad("header hash mismatch".into()));
    }
    let rev = String::from_utf8_lossy(&b[16..80]).trim_end_matches('\0').to_string();
    if rev != revision {
        return Err(bad(format!("packed from checkpoint revision {rev}, expected {revision}")));
    }
    let mut p = HASH_AT + 8;
    let mut region_bytes = [0u64; 4];
    for r in REGIONS {
        region_bytes[r as usize] = u64_at(p + 8);
        p += 16;
    }
    let n = u32_at(p) as usize;
    p += 4;
    let mut entries = Vec::with_capacity(n);
    for _ in 0..n {
        let nl = u16::from_le_bytes(b[p..p + 2].try_into().unwrap()) as usize;
        let name = String::from_utf8(b[p + 2..p + 2 + nl].to_vec()).map_err(|_| bad("entry name not UTF-8".into()))?;
        p += 2 + nl;
        let region = Region::from_index(b[p]).ok_or_else(|| bad(format!("entry {name}: region {}", b[p])))?;
        entries.push(Entry { name, region, offset: u64_at(p + 1), bytes: u64_at(p + 9) });
        p += 17;
    }
    let m = Manifest::from_parts(entries, region_bytes);
    // The blobs follow the header in region order, as region_offsets computes.
    let mut q = HASH_AT + 8;
    for (r, want) in REGIONS.iter().zip(region_offsets(&m)) {
        if u64_at(q) != want {
            return Err(bad(format!("region {} at {}, expected {want}", r.name(), u64_at(q))));
        }
        q += 16;
    }
    Ok(m)
}

/// One chunk of a region: `len` bytes at `region_off`.
struct Chunk {
    region: usize,
    region_off: u64,
    len: u64,
}

fn chunks(m: &Manifest) -> Vec<Chunk> {
    let mut v = Vec::new();
    for r in REGIONS {
        let n = m.region_bytes[r as usize];
        let mut o = 0;
        while o < n {
            let len = SLOT_BYTES.min(n - o);
            v.push(Chunk { region: r as usize, region_off: o, len });
            o += len;
        }
    }
    v
}

/// Writes `w` to `path` as a packed weight file for checkpoint `revision`.
pub fn write(ctx: &Arc<Context>, stream: &Stream, w: &Weights, revision: &str, path: &Path) -> Result<Stats> {
    let t0 = Instant::now();
    let file = uring::open_direct_write(path)?;
    let mut staging = HostBuffer::<u8>::alloc_zeroed(ctx, SLOTS * SLOT_BYTES as usize)?;
    let header = encode_header(&w.manifest, revision)?;
    let host = staging.as_mut_slice().as_mut_ptr();
    unsafe { std::ptr::copy_nonoverlapping(header.as_ptr(), host, header.len()) };
    let mut ring = Ring::new(QUEUE_DEPTH)?;
    let fd = file.as_raw_fd();
    let offs = region_offsets(&w.manifest);
    // The header goes through slot 0 first.
    unsafe { ring.write(fd, host, HEADER_BYTES as u32, 0, u64::MAX)? };
    while ring.inflight() > 0 {
        check_done(&ring.wait()?, path, |_| HEADER_BYTES)?;
    }
    let chunks = chunks(&w.manifest);
    let events: Vec<Event> = (0..SLOTS).map(|_| Event::new(ctx)).collect::<std::result::Result<_, _>>()?;
    let mut busy = [false; SLOTS];
    let mut bytes = HEADER_BYTES;
    for (ci, c) in chunks.iter().enumerate() {
        let si = ci % SLOTS;
        // The slot's previous write must have completed.
        while busy[si] {
            for d in ring.wait()? {
                check_done(&[d], path, |t| chunks[t as usize].len.next_multiple_of(uring::ALIGN))?;
                busy[d.tag as usize % SLOTS] = false;
            }
        }
        let buf = unsafe { host.add(si * SLOT_BYTES as usize) };
        let src = w.regions[c.region].device_ptr() + c.region_off;
        cuda(unsafe { sys::cuMemcpyDtoHAsync_v2(buf.cast(), src, c.len as usize, stream.raw()) }, "cuMemcpyDtoHAsync")?;
        events[si].record(stream)?;
        events[si].synchronize()?;
        let len = c.len.next_multiple_of(uring::ALIGN);
        unsafe { ring.write(fd, buf, len as u32, offs[c.region] + c.region_off, ci as u64)? };
        ring.submit()?;
        busy[si] = true;
        bytes += len;
    }
    while ring.inflight() > 0 {
        for d in ring.wait()? {
            check_done(&[d], path, |t| chunks[t as usize].len.next_multiple_of(uring::ALIGN))?;
        }
    }
    file.sync_all().map_err(|e| Error::Io(path.display().to_string(), e))?;
    Ok(Stats { bytes_read: bytes, seconds: t0.elapsed().as_secs_f64() })
}

fn check_done(done: &[uring::Done], path: &Path, want: impl Fn(u64) -> u64) -> Result<()> {
    for d in done {
        let need = if d.tag == u64::MAX { HEADER_BYTES } else { want(d.tag) };
        if d.result < 0 || (d.result as u64) < need {
            return Err(Error::Io(path.display().to_string(), std::io::Error::other(format!("request {}: result {}", d.tag, d.result))));
        }
    }
    Ok(())
}

/// Reads only the header of a packed weight file.
pub fn read_manifest(path: &Path, revision: &str) -> Result<Manifest> {
    use std::io::Read;
    let mut f = File::open(path).map_err(|e| Error::Io(path.display().to_string(), e))?;
    let mut b = vec![0u8; HEADER_BYTES as usize];
    f.read_exact(&mut b).map_err(|e| Error::Io(path.display().to_string(), e))?;
    decode_header(&b, revision, &path.display().to_string())
}

/// Loads a packed weight file into newly allocated regions. With
/// `drop_cache`, the file's pages are evicted from the page cache first so the
/// measurement starts cold.
pub fn read(ctx: &Arc<Context>, stream: &Stream, path: &Path, revision: &str, drop_cache: bool) -> Result<(Weights, Stats)> {
    let t0 = Instant::now();
    let file = uring::open_direct_read(path)?;
    if drop_cache {
        uring::drop_cached_pages(&file);
    }
    let manifest = read_manifest(path, revision)?;
    let weights = Weights::alloc(ctx, manifest, SLOTS as u64 * SLOT_BYTES)?;
    let staging = HostBuffer::<u8>::alloc_zeroed(ctx, SLOTS * SLOT_BYTES as usize)?;
    let host = staging.as_slice().as_ptr() as *mut u8;
    let offs = region_offsets(&weights.manifest);
    let chunks = chunks(&weights.manifest);
    let mut ring = Ring::new(QUEUE_DEPTH)?;
    let fd = file.as_raw_fd();
    let file_len = file.metadata().map_err(|e| Error::Io(path.display().to_string(), e))?.len();
    struct Slot {
        chunk: Option<usize>,
        pending: usize,
        copying: bool,
        seq: u64,
        event: Event,
    }
    let mut slots: Vec<Slot> = (0..SLOTS)
        .map(|_| Ok(Slot { chunk: None, pending: 0, copying: false, seq: 0, event: Event::new(ctx)? }))
        .collect::<Result<_>>()?;
    let (mut next, mut seq, mut bytes) = (0usize, 0u64, 0u64);
    loop {
        for (si, slot) in slots.iter_mut().enumerate() {
            if slot.chunk.is_some() || slot.copying || next >= chunks.len() {
                continue;
            }
            let c = &chunks[next];
            let len = c.len.next_multiple_of(uring::ALIGN);
            let buf = unsafe { host.add(si * SLOT_BYTES as usize) };
            let mut o = 0;
            while o < len {
                let n = uring::MAX_REQUEST.min(len - o);
                let tag = ((si as u64) << 48) | o / uring::ALIGN;
                unsafe { ring.read(fd, buf.add(o as usize), n as u32, offs[c.region] + c.region_off + o, tag)? };
                slot.pending += 1;
                o += n;
            }
            slot.chunk = Some(next);
            next += 1;
            bytes += len;
        }
        let reading = slots.iter().any(|s| s.chunk.is_some());
        if !reading {
            // Nothing on the disk: retire the oldest copy, or finish.
            match slots.iter_mut().filter(|s| s.copying).min_by_key(|s| s.seq) {
                Some(s) => {
                    s.event.synchronize()?;
                    s.copying = false;
                    continue;
                }
                None => break,
            }
        }
        for d in ring.wait()? {
            let si = (d.tag >> 48) as usize;
            let c = &chunks[slots[si].chunk.unwrap()];
            let o = (d.tag & 0xffff_ffff_ffff) * uring::ALIGN;
            let len = c.len.next_multiple_of(uring::ALIGN);
            let want = uring::MAX_REQUEST.min(len - o).min(file_len.saturating_sub(offs[c.region] + c.region_off + o));
            if d.result < 0 || (d.result as u64) < want {
                return Err(Error::Io(path.display().to_string(), std::io::Error::other(format!("read: result {}", d.result))));
            }
            let slot = &mut slots[si];
            slot.pending -= 1;
            if slot.pending == 0 {
                let buf = unsafe { host.add(si * SLOT_BYTES as usize) };
                let dst = weights.regions[c.region].device_ptr() + c.region_off;
                cuda(unsafe { sys::cuMemcpyHtoDAsync_v2(dst, buf.cast(), c.len as usize, stream.raw()) }, "cuMemcpyHtoDAsync")?;
                slot.event.record(stream)?;
                slot.chunk = None;
                slot.copying = true;
                seq += 1;
                slot.seq = seq;
            }
        }
        // Keep a slot free for the next read: retire the oldest copy if all are taken.
        if next < chunks.len() && slots.iter().all(|s| s.chunk.is_some() || s.copying) {
            if let Some(s) = slots.iter_mut().filter(|s| s.copying).min_by_key(|s| s.seq) {
                s.event.synchronize()?;
                s.copying = false;
            }
        }
    }
    stream.synchronize()?;
    Ok((weights, Stats { bytes_read: bytes, seconds: t0.elapsed().as_secs_f64() }))
}
