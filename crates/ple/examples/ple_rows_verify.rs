//! `ple_rows_verify`: compares every row of an NVFP4 PLE row file (tools/ple_repack_nvfp4.py) with the checkpoint's shards.
//! CPU only. It shares no code with the writer.
//!
//! ```text
//! ple_rows_verify SNAPSHOT_DIR OUT.rows
//! ```
//!
//! Row r of the table is row r mod N of shard r / N, N the rows of shard 0. Its place in the file must hold the row's code
//! bytes, then its scale bytes, then zeros up to the row size (96 bytes for 80 code bytes, 80 for 64), and after the last
//! row the file holds the zero tail of the format (64 bytes, or none). Exit status: 0 when every byte agrees, 1 when one
//! differs, 2 on a usage or read error.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use dgx_model::CheckpointIndex;

const PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
const CHUNK: usize = 1 << 17; // rows per read
const THREADS: usize = 4;

/// Rows of `file` (each `row` bytes) that are not `codes` ++ `scales` ++ zeros; `n` rows, and the first such row.
fn compare(file: &[u8], codes: &[u8], scales: &[u8], n: usize, row: usize) -> (u64, Option<usize>) {
    let (c, s) = (codes.len() / n, scales.len() / n);
    let (mut bad, mut first) = (0, None);
    for r in 0..n {
        let f = &file[r * row..(r + 1) * row];
        if f[..c] != codes[r * c..(r + 1) * c] || f[c..c + s] != scales[r * s..(r + 1) * s] || f[c + s..].iter().any(|&b| b != 0) {
            bad += 1;
            first.get_or_insert(r);
        }
    }
    (bad, first)
}

struct Shard<'a> {
    codes: (&'a Path, u64),
    scales: (&'a Path, u64),
    rows: usize,
    first: u64,
}

fn run() -> Result<bool, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [snap, out] = &args[..] else { return Err("usage: ple_rows_verify SNAPSHOT_DIR OUT.rows".into()) };
    let ix = CheckpointIndex::open(Path::new(snap)).map_err(|e| e.to_string())?;
    let file = File::open(out).map_err(|e| format!("{out}: {e}"))?;
    let mut shards: Vec<Shard> = Vec::new();
    let (mut total, mut c, mut s) = (0u64, 0usize, 0usize);
    while let Some(w) = ix.get(&format!("{PREFIX}shard_{}.weight", shards.len())) {
        let sn = format!("{PREFIX}shard_{}.weight_scale", shards.len());
        let sc = ix.get(&sn).ok_or(format!("no tensor {sn}"))?;
        let (wd, sd) = (format!("{:?}", w.dtype), format!("{:?}", sc.dtype));
        if wd != "U8" || sd != "F8_E4M3" || w.shape.len() != 2 || sc.shape.len() != 2 || w.shape[0] != sc.shape[0] {
            return Err(format!("shard {}: codes {wd} {:?}, scales {sd} {:?}", shards.len(), w.shape, sc.shape));
        }
        if shards.is_empty() {
            (c, s) = (w.shape[1], sc.shape[1]);
        } else if w.shape[1] != c || sc.shape[1] != s {
            return Err(format!("shard {} has other row sizes than shard 0", shards.len()));
        }
        shards.push(Shard { codes: (ix.shard_path(w), w.offset), scales: (ix.shard_path(sc), sc.offset), rows: w.shape[0], first: total });
        total += w.shape[0] as u64;
    }
    let (row, tail) = match (c, s) {
        (80, 10) => (96usize, 64u64),
        (64, 8) => (80, 0),
        _ => return Err(format!("no row format for {c} code bytes and {s} scale bytes")),
    };
    if shards.len() != 128 {
        return Err(format!("{} shards, expected 128", shards.len()));
    }
    if let Some(i) = (0..127).find(|&i| shards[i].rows != shards[0].rows) {
        return Err(format!("shard {i} has {} rows, shard 0 has {}: the row number would not name its shard", shards[i].rows, shards[0].rows));
    }
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let want = total * row as u64 + tail;
    if len != want {
        println!("FAIL: {out} has {len} bytes, expected {want}");
        return Ok(false);
    }
    let mut t = vec![0u8; tail as usize];
    file.read_exact_at(&mut t, total * row as u64).map_err(|e| e.to_string())?;
    let tail_ok = t.iter().all(|&b| b == 0);

    let (next, bad, rows) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let work = || -> Result<(), String> {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed) as usize;
            let Some(sh) = shards.get(i) else { return Ok(()) };
            let open = |p: &Path| File::open(p).map_err(|e| format!("{}: {e}", p.display()));
            let (fc, fs) = (open(sh.codes.0)?, open(sh.scales.0)?);
            for r0 in (0..sh.rows).step_by(CHUNK) {
                let n = CHUNK.min(sh.rows - r0);
                let (mut bc, mut bs, mut bf) = (vec![0u8; n * c], vec![0u8; n * s], vec![0u8; n * row]);
                let io = |e: std::io::Error| format!("shard {i} row {r0}: {e}");
                fc.read_exact_at(&mut bc, sh.codes.1 + (r0 * c) as u64).map_err(io)?;
                fs.read_exact_at(&mut bs, sh.scales.1 + (r0 * s) as u64).map_err(io)?;
                file.read_exact_at(&mut bf, (sh.first + r0 as u64) * row as u64).map_err(io)?;
                let (b, first) = compare(&bf, &bc, &bs, n, row);
                if let Some(f) = first {
                    println!("shard {i}: {b} rows differ, the first is row {} of the table", sh.first + (r0 + f) as u64);
                }
                bad.fetch_add(b, Ordering::Relaxed);
                rows.fetch_add(n as u64, Ordering::Relaxed);
            }
        }
    };
    std::thread::scope(|sc| {
        let h: Vec<_> = (0..THREADS).map(|_| sc.spawn(work)).collect();
        h.into_iter().map(|h| h.join().unwrap()).collect::<Result<Vec<()>, String>>()
    })?;
    let (bad, rows) = (bad.into_inner(), rows.into_inner());
    let ok = bad == 0 && rows == total && tail_ok;
    println!(
        "ple_rows_verify: {} ({rows} of {total} rows compared, {bad} differ; row {row} bytes: {c} codes, {s} scales; tail of {tail} bytes {})",
        if ok { "PASS" } else { "FAIL" },
        if tail_ok { "zero" } else { "NOT zero" }
    );
    Ok(ok)
}

fn main() {
    match run() {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => {
            eprintln!("ple_rows_verify: {e}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::compare;

    #[test]
    fn each_part_of_a_row_is_compared() {
        let (n, c, s, row) = (3usize, 64usize, 8usize, 80usize);
        let codes: Vec<u8> = (0..n * c).map(|i| i as u8 | 1).collect();
        let scales: Vec<u8> = (0..n * s).map(|i| 0x30 + i as u8).collect();
        let mut f = vec![0u8; n * row];
        for r in 0..n {
            f[r * row..r * row + c].copy_from_slice(&codes[r * c..(r + 1) * c]);
            f[r * row + c..r * row + c + s].copy_from_slice(&scales[r * s..(r + 1) * s]);
        }
        assert_eq!(compare(&f, &codes, &scales, n, row), (0, None));
        for at in [0, c - 1, c, c + s - 1, c + s, row - 1] {
            let mut g = f.clone();
            g[2 * row + at] ^= 1;
            assert_eq!(compare(&g, &codes, &scales, n, row), (1, Some(2)), "byte {at} of row 2");
        }
    }
}
