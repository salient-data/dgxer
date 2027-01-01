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

use std::fs::{File, TryLockError};
use std::io::ErrorKind;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, MetadataExt};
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

/// The length of a packed weight file with manifest `m`, as [`write`] leaves it.
pub fn file_bytes(m: &Manifest) -> u64 {
    let offs = region_offsets(m);
    chunks(m).iter().map(|c| offs[c.region] + c.region_off + c.len.next_multiple_of(uring::ALIGN)).max().unwrap_or(HEADER_BYTES)
}

/// Refuses a file that is shorter than its manifest says. A copy that stopped early keeps a good header, and the
/// weights that it lacks would be whatever the read buffers held before.
fn check_length(m: &Manifest, file_len: u64, what: &str) -> Result<()> {
    let need = file_bytes(m);
    if file_len < need {
        return Err(Error::Format(what.into(), format!("{file_len} bytes, but its header describes {need}: the file is incomplete; copy or prepare it again")));
    }
    Ok(())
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

/// Takes the bytes of a packed file: what they are, their position, and the bytes.
type Put<'a> = dyn FnMut(&str, u64, &[u8]) -> Result<()> + 'a;

/// Hands every byte of a packed file to `put(what, position, bytes)`, in rising order: the header, each entry as `fill`
/// gives it, and zeros between them. `fill` must set every byte: the buffer holds an earlier entry's.
fn host_pieces(
    m: &Manifest,
    revision: &str,
    mut fill: impl FnMut(&Entry, &mut [u8]) -> Result<()>,
    mut put: impl FnMut(&str, u64, &[u8]) -> Result<()>,
) -> Result<()> {
    let mut header = encode_header(m, revision)?;
    header.resize(HEADER_BYTES as usize, 0);
    put("the header", 0, &header)?;
    let zeros = |from: u64, to: u64, put: &mut Put| match to - from {
        0 => Ok(()),
        n => put("the space between entries", from, &vec![0; n as usize]),
    };
    let offs = region_offsets(m);
    let mut entries: Vec<&Entry> = m.entries.iter().collect();
    entries.sort_by_key(|e| (e.region as u8, e.offset));
    let (mut at, mut buf) = (HEADER_BYTES, Vec::new());
    for e in entries {
        let start = offs[e.region as usize] + e.offset;
        zeros(at, start, &mut put)?;
        buf.resize(e.bytes as usize, 0);
        fill(e, &mut buf)?;
        put(&e.name, start, &buf)?;
        at = start + e.bytes;
    }
    zeros(at, file_bytes(m), &mut put)
}

/// Opens `part` for one writer at a time, empty. The lock ends with the file, also when the process is killed, so a
/// file that a killed writer left behind is written again from the start. On a file system without locks nobody can tell
/// such a file from one that is being written, so it is refused there.
fn open_part(part: &Path) -> Result<File> {
    open_part_with(part, File::try_lock)
}

/// [`open_part`] with the lock `try_lock`.
fn open_part_with(part: &Path, try_lock: impl Fn(&File) -> std::result::Result<(), TryLockError>) -> Result<File> {
    let io = |e| Error::Io(part.display().to_string(), e);
    let refused = |why: &str| Err(Error::Format(part.display().to_string(), why.into()));
    let busy = || refused("another process writes this file; wait for its end");
    // Not emptied before the lock is held: it can be another writer's. `new`: this process made the file, and of several
    // that try, only one does.
    let (file, new) = match File::options().write(true).create_new(true).open(part) {
        Ok(file) => (file, true),
        Err(e) if e.kind() == ErrorKind::AlreadyExists => match File::options().write(true).open(part) {
            Ok(file) => (file, false),
            // Its writer ended between the two steps.
            Err(e) if e.kind() == ErrorKind::NotFound => return busy(),
            Err(e) => return Err(io(e)),
        },
        Err(e) => return Err(io(e)),
    };
    match try_lock(&file) {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => return busy(),
        Err(TryLockError::Error(e)) if e.kind() == ErrorKind::Unsupported => {
            if !new {
                return refused(
                    "this unfinished file is there already, and its file system has no locks that show whether another \
                     packer still writes it. If no other packer runs, delete the file and start again",
                );
            }
        }
        Err(TryLockError::Error(e)) => return Err(io(e)),
    }
    // A writer that ended between the two steps has renamed or removed the file that is open here.
    let own = file.metadata().map_err(io)?;
    if !std::fs::metadata(part).is_ok_and(|now| (now.dev(), now.ino()) == (own.dev(), own.ino())) {
        return busy();
    }
    file.set_len(0).map_err(io)?;
    Ok(file)
}

/// Writes a packed weight file from host memory, without a device: `fill` gives each entry's bytes. The file gets its
/// name when it is complete; until then, and after an error, there is none at `path` (or still the earlier one). A
/// second writer of the same file is refused and changes nothing.
pub fn write_host(m: &Manifest, revision: &str, path: &Path, fill: impl FnMut(&Entry, &mut [u8]) -> Result<()>) -> Result<()> {
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    let part = Path::new(&part);
    let io = |e| Error::Io(part.display().to_string(), e);
    // The lock is held until the file has its name, or is removed.
    let file = open_part(part)?;
    let write = || {
        host_pieces(m, revision, fill, |_, at, bytes| {
            file.write_all_at(bytes, at).map_err(io)?;
            // Entry by entry, so that few unwritten pages gather in memory.
            file.sync_data().map_err(io)
        })?;
        file.sync_all().map_err(io)?;
        uring::drop_cached_pages(&file);
        std::fs::rename(part, path).map_err(io)
    };
    write().inspect_err(|_| {
        std::fs::remove_file(part).ok();
    })
}

/// Compares the file at `path` with the one that [`write_host`] would write, every byte; the error names the first
/// place that differs.
pub fn check_host(m: &Manifest, revision: &str, path: &Path, fill: impl FnMut(&Entry, &mut [u8]) -> Result<()>) -> Result<()> {
    let name = path.display().to_string();
    let io = |e| Error::Io(name.clone(), e);
    let file = File::open(path).map_err(io)?;
    let (have, need) = (file.metadata().map_err(io)?.len(), file_bytes(m));
    if have != need {
        return Err(Error::Format(name.clone(), format!("{have} bytes, expected {need}")));
    }
    let mut buf = vec![0; 8 << 20];
    host_pieces(m, revision, fill, |what, at, bytes| {
        for (i, want) in bytes.chunks(buf.len()).enumerate() {
            let from = i * buf.len();
            let got = &mut buf[..want.len()];
            file.read_exact_at(got, at + from as u64).map_err(io)?;
            if let Some(b) = got.iter().zip(want).position(|(g, w)| g != w) {
                return Err(Error::Format(name.clone(), format!("{what} differs at its byte {}", from + b)));
            }
        }
        Ok(())
    })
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

#[cfg(test)]
mod length_tests {
    use super::*;

    #[test]
    fn a_file_shorter_than_its_manifest_is_refused() {
        for region_bytes in [[SLOT_BYTES + 5, 0, 0, 0], [7, SLOT_BYTES, 3 * BLOB_ALIGN + 1, 4096], [1, 1, 1, 0]] {
            let m = Manifest::from_parts(Vec::new(), region_bytes);
            let need = file_bytes(&m);
            // The last region that holds something ends the file, at the next aligned byte.
            let last = REGIONS.into_iter().filter(|&r| region_bytes[r as usize] > 0).last().unwrap() as usize;
            assert_eq!(need, region_offsets(&m)[last] + region_bytes[last].next_multiple_of(uring::ALIGN), "{region_bytes:?}");
            assert!(check_length(&m, need, "x").is_ok() && check_length(&m, need + 4096, "x").is_ok());
            for short in [need - 1, need - uring::ALIGN, HEADER_BYTES, 0] {
                assert!(check_length(&m, short, "x").is_err(), "{region_bytes:?}: {short} of {need}");
            }
        }
        assert_eq!(file_bytes(&Manifest::from_parts(Vec::new(), [0; 4])), HEADER_BYTES);
    }

    /// Without locks an unfinished file is refused and stays as it is; once it is deleted the next writer starts. With locks
    /// a file that nobody holds is emptied and written again.
    #[test]
    fn without_locks_an_unfinished_file_is_refused() {
        let part = std::env::temp_dir().join(format!("dgxw-no-locks-{}.part", std::process::id()));
        std::fs::remove_file(&part).ok();
        let open = || open_part_with(&part, |_| Err(TryLockError::Error(ErrorKind::Unsupported.into())));
        let first = open().unwrap();
        first.write_all_at(&[7; 5000], 0).unwrap();
        // While the first one writes, and after it was killed.
        for first in [Some(first), None] {
            let e = open().unwrap_err().to_string();
            assert!(e.contains(&part.display().to_string()) && e.contains("If no other packer runs, delete the file"), "{e}");
            assert_eq!(std::fs::read(&part).unwrap(), [7; 5000], "the first writer's bytes, held: {}", first.is_some());
        }
        std::fs::remove_file(&part).unwrap();
        drop(open().unwrap());
        std::fs::write(&part, [7; 5000]).unwrap();
        let again = open_part(&part).unwrap();
        assert_eq!(again.metadata().unwrap().len(), 0);
        std::fs::remove_file(&part).unwrap();
    }

    /// The check before a server with image input allocates anything needs the header and nothing else.
    #[test]
    fn the_check_for_vision_needs_the_header_only() {
        let path = std::env::temp_dir().join(format!("dgxw-vision-check-{}", std::process::id()));
        let mut header = encode_header(&Manifest::from_parts(Vec::new(), [4096, 0, 0, 0]), "rev").unwrap();
        header.resize(HEADER_BYTES as usize, 0);
        std::fs::write(&path, header).unwrap();
        let (read, other) = (read_manifest(&path, "rev"), read_manifest(&path, "another"));
        std::fs::remove_file(&path).unwrap();
        // More than any machine has.
        let need = load_bytes(&read.unwrap());
        let e = crate::check_memory_with_vision(need, crate::VisionMemory { pool: 1 << 60, tower: 0, engine: 0, pictures: 0 }, crate::mem_available().unwrap()).unwrap_err();
        assert!(matches!(e, Error::MemoryWithVision { .. }), "{e}");
        assert!(matches!(other, Err(Error::Format(..))), "{other:?}");
    }
}

/// Reads only the header of a packed weight file.
pub fn read_manifest(path: &Path, revision: &str) -> Result<Manifest> {
    use std::io::Read;
    let mut f = File::open(path).map_err(|e| Error::Io(path.display().to_string(), e))?;
    let mut b = vec![0u8; HEADER_BYTES as usize];
    f.read_exact(&mut b).map_err(|e| Error::Io(path.display().to_string(), e))?;
    decode_header(&b, revision, &path.display().to_string())
}

/// The pinned buffers [`read`] stages a file through.
const STAGING_BYTES: u64 = SLOTS as u64 * SLOT_BYTES;

/// What loading the weights of `manifest` takes: the regions and the staging buffers. The `need` of
/// [`check_memory_with_vision`](crate::check_memory_with_vision); [`read`] checks it again.
pub fn load_bytes(manifest: &Manifest) -> u64 {
    manifest.total_bytes() + STAGING_BYTES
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
    let file_len = file.metadata().map_err(|e| Error::Io(path.display().to_string(), e))?.len();
    check_length(&manifest, file_len, &path.display().to_string())?;
    if file_len > file_bytes(&manifest) {
        // The rest is never read, so the weights are whole. But no dgxer writes such a file.
        eprintln!("warning: {}: {file_len} bytes, but its header describes {}", path.display(), file_bytes(&manifest));
    }
    let weights = Weights::alloc(ctx, manifest, STAGING_BYTES)?;
    let staging = HostBuffer::<u8>::alloc_zeroed(ctx, SLOTS * SLOT_BYTES as usize)?;
    let host = staging.as_slice().as_ptr() as *mut u8;
    let offs = region_offsets(&weights.manifest);
    let chunks = chunks(&weights.manifest);
    let mut ring = Ring::new(QUEUE_DEPTH)?;
    let fd = file.as_raw_fd();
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
            let want = uring::MAX_REQUEST.min(len - o);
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
