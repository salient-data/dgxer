//! Muse Glimmer's text weights as a packed file, made on the CPU. Codes and scales only change their place: nothing is
//! computed, rounded or quantised again. The functions below fix the format,
//! entry by entry and bit by bit.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Mutex;

use dgx_loader::{Entry, Error, Manifest, Region, Result, dgxw};
use dgx_model::{CheckpointIndex, muse::Sizes};

pub mod draft;

/// Rows and inputs of a tile, and its bytes: 2,048 of codes, then 256 of scales.
pub const TILE_ROWS: usize = 32;
pub const TILE_K: usize = 128;
pub const TILE_BYTES: usize = 2304;

/// Rows of tiles that a thread packs at a time.
const RUN: usize = 64;

/// Text tensors: `model.language_model.*`, and `lm_head.*`, which stands alone.
const LM: &str = "model.language_model.";
/// Left out: image input is not in this file.
const PICTURES: &str = "model.vision";

/// A tensor's bytes in the checkpoint.
#[derive(Clone, Copy, Debug)]
struct Src {
    shard: usize,
    offset: u64,
    bytes: u64,
    /// Block scales, FP8 E4M3. The kernels read them as positive numbers: 0x7f is no number there, and above it stands a sign.
    scales: bool,
}

/// One matrix's rows inside a tiled entry.
#[derive(Clone, Copy, Debug)]
struct Part {
    rows: usize,
    codes: Src,
    scales: Src,
}

#[derive(Debug)]
enum Content {
    /// The parts' rows, one part after the other, in tiles of `k` inputs.
    Tiles { k: usize, parts: Vec<Part> },
    /// The tensors' bytes, one after the other.
    Copy(Vec<Src>),
}

/// Where every byte of the packed file comes from.
#[derive(Debug)]
pub struct Plan {
    pub manifest: Manifest,
    pub revision: String,
    /// Tensors of the checkpoint that the file holds.
    pub tensors: usize,
    content: HashMap<String, Content>,
}

struct Builder<'a> {
    index: &'a CheckpointIndex,
    used: HashSet<String>,
    manifest: Manifest,
    content: HashMap<String, Content>,
}

impl Builder<'_> {
    /// Takes tensor `name`, refused unless it has this type and one of these shapes.
    fn tensor(&mut self, name: String, dtype: &str, shapes: &[&[usize]]) -> Result<Src> {
        let t = self.index.get(&name).ok_or_else(|| Error::Tensor(name.clone(), "missing".into()))?;
        let found = format!("{:?}", t.dtype);
        if found != dtype || !shapes.contains(&t.shape.as_slice()) {
            return Err(Error::Tensor(name, format!("{found} {:?}, expected {dtype} {:?}", t.shape, shapes[0])));
        }
        let scales = name.ends_with(".weight_scale");
        self.used.insert(name);
        Ok(Src { shard: t.shard, offset: t.offset, bytes: t.bytes, scales })
    }

    fn add(&mut self, name: String, region: Region, bytes: u64, content: Content) {
        self.manifest.add(name.clone(), region, bytes);
        self.content.insert(name, content);
    }

    fn copy(&mut self, name: String, region: Region, srcs: Vec<Src>) {
        self.add(name, region, srcs.iter().map(|s| s.bytes).sum(), Content::Copy(srcs));
    }

    /// The codes and block scales of the matrices `names`, each with its rows, and the global scale they share.
    fn matrices(&mut self, k: usize, names: &[(String, usize)]) -> Result<(Vec<Part>, Src)> {
        let mut parts = Vec::new();
        let mut shared: Option<(Src, Vec<u8>)> = None;
        for (name, rows) in names {
            let rows = *rows;
            if !rows.is_multiple_of(TILE_ROWS) || !k.is_multiple_of(TILE_K) {
                return Err(Error::Tensor(name.clone(), format!("[{rows}, {k}] does not divide into tiles of {TILE_ROWS} x {TILE_K}")));
            }
            let codes = self.tensor(format!("{name}.weight"), "U8", &[&[rows, k / 2]])?;
            let scales = self.tensor(format!("{name}.weight_scale"), "F8_E4M3", &[&[rows, k / 16]])?;
            parts.push(Part { rows, codes, scales });
            let global = format!("{name}.weight_scale_2");
            let src = self.tensor(global.clone(), "F32", &[&[1], &[]])?;
            let value = self.index.read_small(&global)?;
            match &shared {
                None => shared = Some((src, value)),
                Some((_, first)) if *first == value => {}
                Some((_, first)) => {
                    let f = |b: &[u8]| f32::from_le_bytes(b.try_into().unwrap());
                    let other = &names[0].0;
                    return Err(Error::Tensor(global, format!("{} differs from {other}'s {}, and one entry holds both", f(&value), f(first))));
                }
            }
        }
        Ok((parts, shared.expect("a matrix").0))
    }

    /// A tiled entry; returns its global scale.
    fn tiles(&mut self, entry: String, k: usize, names: &[(String, usize)]) -> Result<Src> {
        let (parts, global) = self.matrices(k, names)?;
        let rows: usize = parts.iter().map(|p| p.rows).sum();
        let bytes = (rows / TILE_ROWS) * (k / TILE_K) * TILE_BYTES;
        self.add(entry, Region::Dense, bytes as u64, Content::Tiles { k, parts });
        Ok(global)
    }
}

/// Plans the packed file of a checkpoint with these sizes. Every text tensor must be there with its type and shape, and
/// none that has no place in the file.
pub fn plan(index: &CheckpointIndex, z: &Sizes) -> Result<Plan> {
    let revision = index.dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut b = Builder { index, used: HashSet::new(), manifest: Manifest::default(), content: HashMap::new() };
    let (h, i) = (z.hidden_size, z.intermediate_size);
    let (q, v) = (z.num_attention_heads * z.head_dim, z.num_key_value_heads * z.head_dim);
    for l in 0..z.num_hidden_layers {
        let attn = |n: &str| format!("{LM}layers.{l}.self_attn.{n}_proj");
        let mlp = |n: &str| format!("{LM}layers.{l}.mlp.{n}_proj");
        let globals = vec![
            b.tiles(format!("L{l}.attn.in"), h, &[(attn("q"), q), (attn("k"), v), (attn("v"), v), (attn("gate"), q)])?,
            b.tiles(format!("L{l}.attn.out"), q, &[(attn("o"), h)])?,
            b.tiles(format!("L{l}.mlp.in"), h, &[(mlp("gate"), i), (mlp("up"), i)])?,
            b.tiles(format!("L{l}.mlp.out"), i, &[(mlp("down"), h)])?,
        ];
        let norms = ["input", "post_attention", "pre_feedforward", "post_feedforward"]
            .map(|n| b.tensor(format!("{LM}layers.{l}.{n}_layernorm.weight"), "BF16", &[&[h]]))
            .into_iter()
            .collect::<Result<_>>()?;
        b.copy(format!("L{l}.norms"), Region::Dense, norms);
        b.copy(format!("L{l}.scale2"), Region::Dense, globals);
        let inputs = ["gate", "up", "down"].map(|n| b.tensor(format!("{}.input_scale", mlp(n)), "F32", &[&[], &[1]])).into_iter().collect::<Result<_>>()?;
        b.copy(format!("L{l}.input_scale"), Region::Dense, inputs);
    }
    let global = b.tiles("lm_head".into(), h, &[("lm_head".into(), z.vocab_size)])?;
    b.copy("lm_head.scale2".into(), Region::Dense, vec![global]);
    let norm = b.tensor(format!("{LM}norm.weight"), "BF16", &[&[h]])?;
    b.copy("final.norm".into(), Region::Dense, vec![norm]);
    // In rows, as in the checkpoint: it is read one row at a time.
    let (parts, global) = b.matrices(h, &[(format!("{LM}embed_tokens"), z.vocab_size)])?;
    b.copy("embed".into(), Region::Embed, vec![parts[0].codes, parts[0].scales]);
    b.copy("embed.scale2".into(), Region::Dense, vec![global]);

    if let Some(t) = index.tensors.iter().find(|t| !t.name.starts_with(PICTURES) && !b.used.contains(&t.name)) {
        return Err(Error::Tensor(t.name.clone(), "has no place in the packed file".into()));
    }
    Ok(Plan { manifest: b.manifest, revision, tensors: b.used.len(), content: b.content })
}

/// Eight codes of a row as a tile holds them: the even ones in the low half of the word, the odd ones in the high half.
fn order_codes(v: u32) -> u32 {
    let half = |x: u32| {
        let x = x & 0x0F0F_0F0F;
        let x = (x | x >> 4) & 0x00FF_00FF;
        (x | x >> 8) & 0xFFFF
    };
    half(v) | half(v >> 4) << 16
}

/// Packs 32 rows of `k` inputs, codes `w` and block scales `s` as in the checkpoint, into `k / 128` tiles.
fn pack_tiles(w: &[u8], s: &[u8], k: usize, out: &mut [u8]) {
    for (n, tile) in out.chunks_exact_mut(TILE_BYTES).enumerate() {
        for r in 0..TILE_ROWS {
            let (j, g) = (r / 8, r % 8);
            let codes = &w[r * k / 2 + n * TILE_K / 2..][..TILE_K / 2];
            for (u, c) in codes.chunks_exact(4).enumerate() {
                let (q, t) = (u / 4, u % 4);
                let at = 16 * (32 * q + 4 * g + t) + 4 * j;
                tile[at..at + 4].copy_from_slice(&order_codes(u32::from_le_bytes(c.try_into().unwrap())).to_le_bytes());
            }
            let scales = &s[r * k / 16 + n * TILE_K / 16..][..TILE_K / 16];
            for (u, &scale) in scales.iter().enumerate() {
                let (q, half) = (u / 2, u % 2);
                tile[16 * (128 + 2 * g + half) + 4 * q + j] = scale;
            }
        }
    }
}

/// The checkpoint's open files.
struct Shards(Vec<(String, File)>);

impl Shards {
    fn open(index: &CheckpointIndex) -> Result<Self> {
        let open = |s: &dgx_model::index::Shard| {
            let name = s.path.display().to_string();
            File::open(&s.path).map(|f| (name.clone(), f)).map_err(|e| Error::Io(name, e))
        };
        index.shards.iter().map(open).collect::<Result<_>>().map(Self)
    }

    /// Reads `out.len()` bytes of `src` from its byte `from` on.
    fn read(&self, src: &Src, from: u64, out: &mut [u8]) -> Result<()> {
        assert!(from + out.len() as u64 <= src.bytes);
        let (name, file) = &self.0[src.shard];
        file.read_exact_at(out, src.offset + from).map_err(|e| Error::Io(name.clone(), e))?;
        match out.iter().position(|b| src.scales && *b >= 0x7F) {
            Some(i) => Err(Error::Format(name.clone(), format!("the block scale at byte {} is {:#04x}, which is no positive number: the file is damaged; copy it again", src.offset + from + i as u64, out[i]))),
            None => Ok(()),
        }
    }
}

impl Plan {
    /// The bytes of `entry`, packed by `threads` threads.
    fn fill(&self, shards: &Shards, threads: usize, entry: &Entry, mut out: &mut [u8]) -> Result<()> {
        let (k, parts) = match &self.content[&entry.name] {
            Content::Copy(srcs) => {
                for s in srcs {
                    let (now, rest) = out.split_at_mut(s.bytes as usize);
                    shards.read(s, 0, now)?;
                    out = rest;
                }
                assert!(out.is_empty(), "{}", entry.name);
                return Ok(());
            }
            Content::Tiles { k, parts } => (*k, parts),
        };
        let row_of_tiles = k / TILE_K * TILE_BYTES;
        let mut runs = Vec::new();
        for p in parts {
            let (now, rest) = out.split_at_mut(p.rows / TILE_ROWS * row_of_tiles);
            runs.extend(now.chunks_mut(RUN * row_of_tiles).enumerate().map(|(i, o)| (p, i * RUN * TILE_ROWS, o)));
            out = rest;
        }
        assert!(out.is_empty(), "{}", entry.name);
        let runs = Mutex::new(runs.into_iter());
        let work = || -> Result<()> {
            let (mut w, mut s) = (Vec::new(), Vec::new());
            loop {
                let Some((p, row, out)) = runs.lock().unwrap().next() else { return Ok(()) };
                let rows = out.len() / row_of_tiles * TILE_ROWS;
                w.resize(rows * k / 2, 0);
                s.resize(rows * k / 16, 0);
                shards.read(&p.codes, (row * k / 2) as u64, &mut w)?;
                shards.read(&p.scales, (row * k / 16) as u64, &mut s)?;
                for ((o, w), s) in out.chunks_exact_mut(row_of_tiles).zip(w.chunks_exact(16 * k)).zip(s.chunks_exact(2 * k)) {
                    pack_tiles(w, s, k, o);
                }
            }
        };
        std::thread::scope(|scope| {
            let all: Vec<_> = (0..threads.max(1)).map(|_| scope.spawn(work)).collect();
            all.into_iter().try_for_each(|t| t.join().expect("a packing thread"))
        })
    }

    /// Writes the packed file.
    pub fn write(&self, index: &CheckpointIndex, path: &Path, threads: usize) -> Result<()> {
        let shards = Shards::open(index)?;
        dgxw::write_host(&self.manifest, &self.revision, path, |e, out| self.fill(&shards, threads, e, out))
    }

    /// Packs again and compares with the file at `path`, every byte, without writing.
    pub fn check(&self, index: &CheckpointIndex, path: &Path, threads: usize) -> Result<()> {
        let shards = Shards::open(index)?;
        dgxw::check_host(&self.manifest, &self.revision, path, |e, out| self.fill(&shards, threads, e, out))
    }

    /// Refuses a file that is not this checkpoint's by its header and length. For a loader: it reads no weights.
    pub fn check_header(&self, path: &Path) -> Result<()> {
        let name = path.display().to_string();
        let bad = |m: String| Err(Error::Format(name.clone(), m));
        let have = dgxw::read_manifest(path, &self.revision)?;
        if let Some(e) = self.manifest.entries.iter().find(|e| have.get(&e.name) != Some(e)) {
            return bad(format!("entry {} is missing or has another size or place", e.name));
        }
        if have != self.manifest {
            return bad("it has entries that this model does not".into());
        }
        let (len, need) = (std::fs::metadata(path).map_err(|e| Error::Io(name.clone(), e))?.len(), dgxw::file_bytes(&have));
        if len < need {
            return bad(format!("{len} bytes, but its header describes {need}: the file is incomplete; copy or prepare it again"));
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests;
