//! `pack_verify_bf16`: a CPU check of a bf16 dense pack (`weights cold --dense-bf16-native`, the bf16 dense mode) against
//! the checkpoint it was written from. No CUDA context is created and no kernel runs.
//!
//! ```text
//! DGX_CHECKPOINT=<nvidia snapshot> target-qwen4/release/examples/pack_verify_bf16 PACK.dgxw \
//!     [--layers 0,3,39] [--experts 0,1,127,255] [--mtp-experts 0,1,255]
//! ```
//!
//! **Layout.** The pack carries the bf16 dense marker, and its manifest (every entry's name, region, offset and
//! size, and the region sizes) equals the loader's bf16 plan for this checkpoint.
//!
//! **Routed experts.** `pack_verify`'s check 1, unchanged: the sampled layers' and experts' T4 tiles, bit for bit.
//!
//! **BF16 strips, bit for bit.** Every `Work::Bf16` piece of every target strip entry of the sampled layers, and of
//! the target entries outside the layers (`lm_head`, `final.hc.*`): the piece's strips in the pack equal
//! `dgx_kernels::dense::bf16w::pack` of its checkpoint rows, pad rows (zero) included, and the entry's pieces cover
//! its strips exactly once.
//!
//! **T16 experts, bit for bit.** `L{l}.moe.shared` of the sampled layers, `mtp.L0.moe.shared`, and the sampled slots
//! of `mtp.L0.moe.experts`: each slot equals `dgx_moe::host_t16` of its gate, up and down rows (the host layout the
//! family 5 kernel test proved `moe_pack_bf16` writes).
//!
//! **Sources.** Each checked job reads the checkpoint ranges the bf16 plan names. Those must equal the ranges the
//! FP8 plan's job for the same piece (entry, first strip, rows, K) or slot reads: the bf16 mode changes how a weight
//! is packed, not which rows go where, and the FP8 mapping is the one the release serves. A mapping error the FP8
//! plan shares would pass here.
//!
//! The last lines are a coverage line (a passing run needs each count above 0) and the verdict.
//! Exit status: 0 on PASS, 1 on any mismatch, 2 on a usage or read error.
//!
//! `--plan-only` (PACK given as `-`) runs the selection, the source check and the strip coverage on the bf16 plan
//! alone, with each source's dtype and size checked but no bytes compared: a dry run before the pack exists.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::Path;

use dgx_kernels::dense::{self, bf16w};
use dgx_loader::plan::{self, DenseFormat, Plan, Src, Work};
use dgx_model::{CheckpointIndex, ModelConfig, default_checkpoint_dir};
use dgx_moe::{HIDDEN, INTER, SHARED16_BYTES};

#[allow(dead_code)]
#[path = "pack_verify.rs"]
mod pv;

/// Bytes of one BF16 strip of `k` inputs.
pub fn strip_bytes(k: usize) -> u64 {
    bf16w::packed_bytes(1, k) as u64
}

/// The byte range (offset, length) inside its entry of a piece of `rows` rows whose first strip is `strip0`.
pub fn piece_range(strip0: usize, rows: usize, k: usize) -> (u64, u64) {
    (strip0 as u64 * strip_bytes(k), dense::strips(rows) as u64 * strip_bytes(k))
}

/// BF16 values where `got` (a piece's packed bytes) differs from the host packing of `src` ([rows][k] row-major
/// bit patterns), pad rows included; every value if the lengths differ.
pub fn strip_mismatches(got: &[u8], src: &[u16], rows: usize, k: usize) -> usize {
    let want = bf16w::pack(src, rows, k);
    if got.len() != 2 * want.len() {
        return want.len().max(got.len() / 2).max(1);
    }
    got.chunks_exact(2).zip(&want).filter(|(g, w)| u16::from_le_bytes([g[0], g[1]]) != **w).count()
}

/// Bytes where `got` (one expert's T16 bytes) differs from `dgx_moe::host_t16(g, u, d)`; every byte if the
/// lengths differ.
pub fn t16_mismatches(got: &[u8], g: &[u16], u: &[u16], d: &[u16]) -> usize {
    let want = dgx_moe::host_t16(g, u, d);
    if got.len() != want.len() {
        return want.len().max(got.len()).max(1);
    }
    got.iter().zip(&want).filter(|(a, b)| a != b).count()
}

fn u16s(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

/// Checks that checkpoint range `s` lies in a BF16 tensor.
fn ckpt_meta<'a>(ix: &'a CheckpointIndex, s: &Src) -> Result<&'a dgx_model::TensorEntry, String> {
    let t = ix.get(&s.tensor).ok_or_else(|| format!("checkpoint has no tensor {}", s.tensor))?;
    if format!("{:?}", t.dtype) != "BF16" {
        return Err(format!("{}: expected BF16, found {:?}", s.tensor, t.dtype));
    }
    if s.start + s.len > t.bytes {
        return Err(format!("{}: {} bytes, wanted {} at {}", s.tensor, t.bytes, s.len, s.start));
    }
    Ok(t)
}

/// The BF16 bit patterns of checkpoint range `s`, after checking the tensor's dtype and size.
fn ckpt(ix: &CheckpointIndex, s: &Src) -> Result<Vec<u16>, String> {
    let t = ckpt_meta(ix, s)?;
    let path = ix.shard_path(t);
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut b = vec![0u8; s.len as usize];
    f.read_exact_at(&mut b, t.offset + s.start).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(u16s(&b))
}

#[derive(Default)]
struct Tally {
    fails: u64,
    pieces: u64,
    strip_entries: u64,
    strip_bytes: u64,
    t16_slots: u64,
    // Coverage (a passing run needs each above 0).
    strip0_gt0: u64,
    padded: u64,
    k_rank: u64,
    shared_gu: u64,
    lm_head: u64,
    layer_shared: u64,
    mtp_slot_gt0: u64,
}

/// A selected target strip entry: every bf16 plan piece of it, as (strip0, rows, k, srcs).
type Pieces = Vec<(usize, usize, usize, Vec<Src>)>;

fn run() -> Result<bool, String> {
    let all: Vec<String> = std::env::args().skip(1).collect();
    let plan_only = all.iter().any(|a| a == "--plan-only");
    let args: Vec<String> = all.into_iter().filter(|a| a != "--plan-only").collect();
    let (path, opts) = pv::parse_args(&args)?;
    let dir = default_checkpoint_dir().ok_or("checkpoint not found (set DGX_CHECKPOINT)")?;
    let ix = CheckpointIndex::open(&dir).map_err(|e| e.to_string())?;
    let cfg = ModelConfig::from_file(&dir.join("config.json")).map_err(|e| e.to_string())?;
    let pack = if plan_only { None } else { Some(pv::Pack::open(Path::new(&path))?) };
    let name = dir.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let out = &mut std::io::stdout().lock();
    let w = |e: std::io::Error| e.to_string();
    let mut t = Tally::default();
    let popts = plan::Options::full(&cfg.text_config);
    let bf: Plan = plan::build_with(&cfg.text_config, &ix, &popts, DenseFormat::Bf16).map_err(|e| e.to_string())?;
    let f8: Plan = plan::build_with(&cfg.text_config, &ix, &popts, DenseFormat::Fp8).map_err(|e| e.to_string())?;
    let r = match &pack {
        None => {
            writeln!(out, "plan only: checkpoint {} ({name}); no pack read, no bytes compared", dir.display()).map_err(w)?;
            pv::Tally::default()
        }
        Some(pack) => {
            writeln!(out, "pack {path}: revision {}, checkpoint {} ({name})", pack.revision, dir.display()).map_err(w)?;
            let hexish = |s: &str| s.len() >= 8 && s.bytes().all(|b| b.is_ascii_hexdigit());
            if hexish(&name) && hexish(&pack.revision) && !name.starts_with(&pack.revision) && !pack.revision.starts_with(&name) {
                writeln!(out, "FAIL: pack revision {} is not checkpoint {name}", pack.revision).map_err(w)?;
                t.fails += 1;
            }
            // Layout.
            if !pack.manifest.dense_bf16() {
                writeln!(out, "layout: FAIL: the pack has no bf16 dense marker").map_err(w)?;
                t.fails += 1;
            }
            if pack.manifest == bf.manifest {
                writeln!(out, "layout: ok, the pack's manifest equals the bf16 plan's ({} entries)", bf.manifest.entries.len()).map_err(w)?;
            } else {
                let first = pack.manifest.entries.iter().zip(&bf.manifest.entries).position(|(a, b)| a != b);
                writeln!(
                    out,
                    "layout: FAIL: the pack's manifest differs from the bf16 plan's ({} and {} entries; first differing entry {first:?})",
                    pack.manifest.entries.len(),
                    bf.manifest.entries.len()
                )
                .map_err(w)?;
                t.fails += 1;
            }
            // Routed experts: pack_verify's check 1 (its check 2 is the T8 MTP layout, so no MTP experts there).
            let routed = pv::Opts { layers: opts.layers.clone(), experts: opts.experts.clone(), mtp_experts: Vec::new(), dense: false };
            let r = pv::verify(pack, &ix, &routed, out)?;
            t.fails += r.fails;
            r
        }
    };
    // Entries are read from the pack, or in plan-only mode sized from the bf16 plan.
    let manifest = pack.as_ref().map_or(&bf.manifest, |p| &p.manifest);

    // The FP8 plan's sources per piece and per T16 slot.
    let ename = |p: &Plan, i: usize| p.manifest.entries[i].name.clone();
    let mut f8_piece: HashMap<(String, usize, usize, usize), Vec<Src>> = HashMap::new();
    let mut f8_slot: HashMap<(String, usize), Vec<Src>> = HashMap::new();
    for j in &f8.jobs {
        match j.work {
            Work::Fp8 { w, k, rows, strip0, .. } => {
                f8_piece.insert((ename(&f8, w), strip0, rows, k), j.srcs.clone());
            }
            Work::Shared { entry, slot } => {
                f8_slot.insert((ename(&f8, entry), slot), j.srcs.clone());
            }
            _ => {}
        }
    }

    // BF16 strips: every piece of the selected entries.
    let picked = |n: &str| {
        !n.starts_with("mtp.")
            && match n.strip_prefix('L').and_then(|s| s.split_once('.')).and_then(|(l, _)| l.parse::<usize>().ok()) {
                Some(l) => opts.layers.contains(&l),
                None => true,
            }
    };
    let mut entries: BTreeMap<String, Pieces> = BTreeMap::new();
    let mut slots: Vec<(String, usize, Vec<Src>)> = Vec::new();
    for j in &bf.jobs {
        match j.work {
            Work::Bf16 { w, k, rows, strip0 } if picked(&ename(&bf, w)) => {
                entries.entry(ename(&bf, w)).or_default().push((strip0, rows, k, j.srcs.clone()));
            }
            Work::Shared16 { entry, slot } => {
                let n = ename(&bf, entry);
                let want = if n == "mtp.L0.moe.experts" { opts.mtp_experts.contains(&slot) } else { n.starts_with("mtp.") || picked(&n) };
                if want {
                    slots.push((n, slot, j.srcs.clone()));
                }
            }
            _ => {}
        }
    }
    for (n, pieces) in &entries {
        let e = manifest.get(n).ok_or_else(|| format!("pack has no entry {n}"))?;
        let k = pieces[0].2;
        let (sb, mut bad, mut src_bad, mut bytes) = (strip_bytes(k), 0usize, 0usize, 0u64);
        let n_strips = (e.bytes / sb) as usize;
        let mut cover = vec![0u8; n_strips];
        for (strip0, rows, kk, srcs) in pieces {
            let (strip0, rows, kk) = (*strip0, *rows, *kk);
            if kk != k || srcs.len() != 1 || srcs[0].len != (rows * kk * 2) as u64 {
                return Err(format!("{n}: piece at strip {strip0} has K {kk} (entry K {k}) or sources {srcs:?}"));
            }
            if f8_piece.get(&(n.clone(), strip0, rows, kk)) != Some(srcs) {
                src_bad += 1;
            }
            for s in strip0..strip0 + dense::strips(rows) {
                if let Some(c) = cover.get_mut(s) {
                    *c = c.saturating_add(1);
                }
            }
            let (off, len) = piece_range(strip0, rows, kk);
            if off + len > e.bytes {
                return Err(format!("{n}: piece at strip {strip0} ({rows} rows) runs past the entry's {} bytes", e.bytes));
            }
            match &pack {
                Some(p) => {
                    let got = p.read(n, off, len)?;
                    bad += strip_mismatches(&got, &ckpt(&ix, &srcs[0])?, rows, kk);
                    bytes += len;
                }
                None => {
                    ckpt_meta(&ix, &srcs[0])?;
                }
            }
            t.pieces += 1;
            t.strip0_gt0 += u64::from(strip0 > 0);
            t.padded += u64::from(rows % dense::STRIP_ROWS != 0);
        }
        let covered = e.bytes % sb == 0 && cover.iter().all(|&c| c == 1);
        t.strip_entries += 1;
        t.strip_bytes += bytes;
        t.k_rank += u64::from(k == dense::HC_RANK);
        t.shared_gu += u64::from(n.ends_with(".moe.shared_gu"));
        t.lm_head += u64::from(n == "lm_head");
        let ok = bad == 0 && src_bad == 0 && covered;
        writeln!(
            out,
            "strip {n}: {} pieces, {n_strips} strips, K {k}: {} ({bad} values differ; {src_bad} pieces with sources other than the FP8 plan's; strips covered once: {covered})",
            pieces.len(),
            if ok { "ok" } else { "FAIL" }
        )
        .map_err(w)?;
        t.fails += u64::from(!ok);
    }

    // T16 experts.
    for (n, slot, srcs) in &slots {
        let same = f8_slot.get(&(n.clone(), *slot)) == Some(srcs);
        if srcs.len() != 3 {
            return Err(format!("{n} slot {slot}: {} sources", srcs.len()));
        }
        let want = [INTER * HIDDEN * 2, INTER * HIDDEN * 2, HIDDEN * INTER * 2];
        if srcs.iter().zip(want).any(|(s, b)| s.len != b as u64) {
            return Err(format!("{n} slot {slot}: source sizes {:?}", srcs.iter().map(|s| s.len).collect::<Vec<_>>()));
        }
        let bad = match &pack {
            Some(p) => {
                let (g, u, d) = (ckpt(&ix, &srcs[0])?, ckpt(&ix, &srcs[1])?, ckpt(&ix, &srcs[2])?);
                let got = p.read(n, (*slot * SHARED16_BYTES) as u64, SHARED16_BYTES as u64)?;
                t16_mismatches(&got, &g, &u, &d)
            }
            None => {
                for s in srcs {
                    ckpt_meta(&ix, s)?;
                }
                let e = manifest.get(n).ok_or_else(|| format!("plan has no entry {n}"))?;
                if (*slot as u64 + 1) * SHARED16_BYTES as u64 > e.bytes {
                    return Err(format!("{n} slot {slot} runs past the entry's {} bytes", e.bytes));
                }
                0
            }
        };
        t.t16_slots += 1;
        t.layer_shared += u64::from(n.starts_with('L') && n.ends_with(".moe.shared"));
        t.mtp_slot_gt0 += u64::from(n == "mtp.L0.moe.experts" && *slot > 0);
        let ok = bad == 0 && same;
        writeln!(out, "t16 {n} slot {slot}: {} ({bad} bytes differ; sources the FP8 plan's: {same})", if ok { "ok" } else { "FAIL" }).map_err(w)?;
        t.fails += u64::from(!ok);
    }

    writeln!(
        out,
        "coverage: strip0>0 pieces {}, padded pieces {}, K=rank entries {}, shared_gu entries {}, lm_head {}, layer shared experts {}, mtp expert slots > 0 {}",
        t.strip0_gt0, t.padded, t.k_rank, t.shared_gu, t.lm_head, t.layer_shared, t.mtp_slot_gt0
    )
    .map_err(w)?;
    let verdict = match (t.fails == 0, plan_only) {
        (true, false) => "PASS",
        (true, true) => "PLAN-ONLY PASS",
        (false, _) => "FAIL",
    };
    writeln!(
        out,
        "pack_verify_bf16: {verdict} (layout; {} routed checks, {} bytes; {} strip pieces in {} entries, {} bytes; {} T16 slots)",
        r.routed_checks, r.bytes, t.pieces, t.strip_entries, t.strip_bytes, t.t16_slots
    )
    .map_err(w)?;
    Ok(t.fails == 0)
}

fn main() {
    match run() {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => {
            eprintln!("pack_verify_bf16: {e}");
            std::process::exit(2);
        }
    }
}
