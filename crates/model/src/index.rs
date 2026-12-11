//! Checkpoint index: every tensor's name, dtype, shape, shard file and
//! absolute file offset, read from the safetensors headers alone. No tensor
//! data is read except through [`CheckpointIndex::read_small`].

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use safetensors::Dtype;
use safetensors::tensor::Metadata;

/// Largest tensor [`CheckpointIndex::read_small`] will read.
pub const READ_SMALL_LIMIT: u64 = 1 << 20;

/// One `.safetensors` file.
#[derive(Debug, Clone)]
pub struct Shard {
    pub path: PathBuf,
    /// Length of the JSON header (the u64 that starts the file).
    pub header_len: u64,
    /// File offset where tensor data begins: 8 + header_len.
    pub data_start: u64,
    pub file_len: u64,
    /// The header's `__metadata__` map, if any.
    pub metadata: HashMap<String, String>,
}

/// Coarse grouping of tensors used for byte budgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Component {
    /// `model.language_model.layers.N.mlp.experts.*` (NVFP4 weights and their scales).
    RoutedExperts,
    /// The PLE n-gram table shards (FP8), never loaded into GPU memory.
    PleTable,
    EmbedTokens,
    LmHead,
    Vision,
    /// Everything under `mtp.`.
    Mtp,
    /// Every other language-model tensor: GDN, attention, hyper-connections,
    /// shared experts, routers, norms, PLE projections and hash buffers.
    Dense,
}

impl Component {
    pub fn of(name: &str) -> Self {
        if name.starts_with("mtp.") {
            Self::Mtp
        } else if name.starts_with("model.visual.") {
            Self::Vision
        } else if name == "lm_head.weight" {
            Self::LmHead
        } else if name == "model.language_model.embed_tokens.weight" {
            Self::EmbedTokens
        } else if name.contains(".ngram_embedding.shard_") {
            Self::PleTable
        } else if name.starts_with("model.language_model.layers.") && name.contains(".mlp.experts.") {
            Self::RoutedExperts
        } else {
            Self::Dense
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Index into [`CheckpointIndex::shards`].
    pub shard: usize,
    /// Absolute byte offset of the tensor's first byte in its shard file.
    pub offset: u64,
    pub bytes: u64,
}

impl TensorEntry {
    pub fn numel(&self) -> u64 {
        self.shape.iter().map(|&d| d as u64).product()
    }

    pub fn component(&self) -> Component {
        Component::of(&self.name)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum IndexError {
    #[error("{0}: {1}")]
    Io(PathBuf, std::io::Error),
    #[error("{0}: malformed safetensors header: {1}")]
    Header(PathBuf, String),
    #[error("tensor {0} appears in more than one shard")]
    Duplicate(String),
    #[error("no tensor named {0}")]
    Missing(String),
    #[error("tensor {0} is {1} bytes, above the read_small limit")]
    TooLarge(String, u64),
}

/// Every tensor in every shard of a checkpoint directory.
#[derive(Debug)]
pub struct CheckpointIndex {
    pub dir: PathBuf,
    pub shards: Vec<Shard>,
    /// Sorted by (shard, offset).
    pub tensors: Vec<TensorEntry>,
    by_name: HashMap<String, usize>,
}

impl CheckpointIndex {
    /// Indexes every `*.safetensors` file in `dir`, in file-name order.
    pub fn open(dir: &Path) -> Result<Self, IndexError> {
        let io = |e| IndexError::Io(dir.to_path_buf(), e);
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(io)?
            .map(|e| e.map(|e| e.path()))
            .collect::<Result<_, _>>()
            .map_err(io)?;
        paths.retain(|p| p.extension().is_some_and(|x| x == "safetensors"));
        paths.sort();

        let mut shards = Vec::with_capacity(paths.len());
        let mut tensors = Vec::new();
        for (si, path) in paths.into_iter().enumerate() {
            let (shard, entries) = read_shard(si, path)?;
            shards.push(shard);
            tensors.extend(entries);
        }
        let mut by_name = HashMap::with_capacity(tensors.len());
        for (i, t) in tensors.iter().enumerate() {
            if by_name.insert(t.name.clone(), i).is_some() {
                return Err(IndexError::Duplicate(t.name.clone()));
            }
        }
        Ok(Self { dir: dir.to_path_buf(), shards, tensors, by_name })
    }

    pub fn get(&self, name: &str) -> Option<&TensorEntry> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }

    /// Checks the config (`check_engine_shapes`) and then these tensors' headers
    /// against it (`check_tensor_shapes`). The packer and the serving load call
    /// it, so a mis-shaped checkpoint fails with a clear error.
    pub fn check_engine_shapes(&self, cfg: &crate::TextConfig) -> Result<(), crate::config::ConfigError> {
        cfg.check_engine_shapes()?;
        cfg.check_tensor_shapes(|n| self.get(n).map(|t| (format!("{:?}", t.dtype), t.shape.clone())))
    }

    pub fn shard_path(&self, t: &TensorEntry) -> &Path {
        &self.shards[t.shard].path
    }

    /// Bytes per component, over all tensors.
    pub fn component_bytes(&self) -> HashMap<Component, u64> {
        let mut m = HashMap::new();
        for t in &self.tensors {
            *m.entry(t.component()).or_default() += t.bytes;
        }
        m
    }

    /// Reads a small tensor's raw bytes (hash buffers, scales). Refuses
    /// anything above [`READ_SMALL_LIMIT`] so weights are never read this way.
    pub fn read_small(&self, name: &str) -> Result<Vec<u8>, IndexError> {
        let t = self.get(name).ok_or_else(|| IndexError::Missing(name.into()))?;
        if t.bytes > READ_SMALL_LIMIT {
            return Err(IndexError::TooLarge(name.into(), t.bytes));
        }
        let path = self.shard_path(t);
        let f = File::open(path).map_err(|e| IndexError::Io(path.into(), e))?;
        let mut buf = vec![0u8; t.bytes as usize];
        f.read_exact_at(&mut buf, t.offset).map_err(|e| IndexError::Io(path.into(), e))?;
        Ok(buf)
    }

    /// Reads a small little-endian I64 tensor.
    pub fn read_i64(&self, name: &str) -> Result<Vec<i64>, IndexError> {
        let t = self.get(name).ok_or_else(|| IndexError::Missing(name.into()))?;
        if t.dtype != Dtype::I64 {
            return Err(IndexError::Header(self.shard_path(t).into(), format!("{name} is {:?}, not I64", t.dtype)));
        }
        let b = self.read_small(name)?;
        Ok(b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

fn read_shard(si: usize, path: PathBuf) -> Result<(Shard, Vec<TensorEntry>), IndexError> {
    let io = |e| IndexError::Io(path.clone(), e);
    let bad = |m: String| IndexError::Header(path.clone(), m);
    let mut f = File::open(&path).map_err(io)?;
    let file_len = f.metadata().map_err(io)?.len();
    let mut n = [0u8; 8];
    f.read_exact(&mut n).map_err(io)?;
    let header_len = u64::from_le_bytes(n);
    if header_len > 100 << 20 || 8 + header_len > file_len {
        return Err(bad(format!("header length {header_len} for a {file_len}-byte file")));
    }
    let mut header = vec![0u8; header_len as usize];
    f.read_exact(&mut header).map_err(io)?;
    let meta: Metadata = serde_json::from_slice(&header).map_err(|e| bad(e.to_string()))?;
    let data_start = 8 + header_len;

    // Check what safetensors' own loader checks: tensors tile the data region
    // exactly, each has dtype-size × numel bytes, and the file ends there.
    let mut entries = Vec::with_capacity(meta.tensors().len());
    let mut cursor = 0usize;
    for name in meta.offset_keys() {
        let info = meta.info(&name).unwrap();
        let (s, e) = info.data_offsets;
        if s != cursor || e < s {
            return Err(bad(format!("{name}: data_offsets ({s}, {e}) do not start at {cursor}")));
        }
        let numel: usize = info.shape.iter().product();
        let bits = numel * info.dtype.bitsize();
        if !bits.is_multiple_of(8) || bits / 8 != e - s {
            return Err(bad(format!("{name}: {:?} {:?} needs {bits} bits, has {} bytes", info.dtype, info.shape, e - s)));
        }
        cursor = e;
        entries.push(TensorEntry {
            name,
            dtype: info.dtype,
            shape: info.shape.clone(),
            shard: si,
            offset: data_start + s as u64,
            bytes: (e - s) as u64,
        });
    }
    if data_start + cursor as u64 != file_len {
        return Err(bad(format!("tensor data ends at {}, file is {file_len} bytes", data_start + cursor as u64)));
    }
    let metadata = meta.metadata().clone().unwrap_or_default();
    Ok((Shard { path, header_len, data_start, file_len, metadata }, entries))
}
