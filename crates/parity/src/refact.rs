//! Reader for activations recorded from a reference implementation of the model
//! (format `dgxer-refact-v1`, laid out as below).
//!
//! One safetensors file per prompt. Row tensors share one row axis: the kept
//! rows of the prefill forward, then one row per decode forward. `logits` and
//! `logits_input` have one row per forward (the sampled position).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

#[derive(Debug, thiserror::Error)]
pub enum RefError {
    #[error("{0}: {1}")]
    Io(PathBuf, std::io::Error),
    #[error("{0}: {1}")]
    Format(PathBuf, String),
    #[error("{0}: no tensor {1}")]
    Missing(PathBuf, String),
}

/// One prompt's reference activations, memory-mapped.
pub struct RefActivations {
    path: PathBuf,
    mmap: Mmap,
    metadata: HashMap<String, String>,
}

/// A tensor converted to f32 (BF16, F16 and F32 sources) or i64 (I64 sources).
#[derive(Debug, Clone)]
pub struct Dense<T> {
    pub shape: Vec<usize>,
    pub data: Vec<T>,
}

impl<T: Copy> Dense<T> {
    /// Row `r` of a 2-D tensor.
    pub fn row(&self, r: usize) -> &[T] {
        let w = self.shape[1..].iter().product::<usize>();
        &self.data[r * w..(r + 1) * w]
    }
    pub fn rows(&self) -> usize {
        self.shape[0]
    }
}

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // subnormal: normalise
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
        (31, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

impl RefActivations {
    pub fn open(path: &Path) -> Result<Self, RefError> {
        let f = File::open(path).map_err(|e| RefError::Io(path.into(), e))?;
        // SAFETY: the file is read-only reference data; nobody truncates it while mapped.
        let mmap = unsafe { Mmap::map(&f) }.map_err(|e| RefError::Io(path.into(), e))?;
        let (_, meta) = SafeTensors::read_metadata(&mmap).map_err(|e| RefError::Format(path.into(), e.to_string()))?;
        let metadata = meta.metadata().clone().unwrap_or_default();
        if metadata.get("format").map(String::as_str) != Some("dgxer-refact-v1") {
            return Err(RefError::Format(path.into(), "metadata format is not dgxer-refact-v1".into()));
        }
        Ok(Self { path: path.into(), mmap, metadata })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The file's `__metadata__`: prompt_id, category, recipe, image, flags, ...
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    fn st(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.mmap).expect("validated in open")
    }

    pub fn names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.st().names().into_iter().map(String::from).collect();
        v.sort();
        v
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>, RefError> {
        let st = self.st();
        let t = st.tensor(name).map_err(|_| RefError::Missing(self.path.clone(), name.into()))?;
        Ok(t.shape().to_vec())
    }

    pub fn f32(&self, name: &str) -> Result<Dense<f32>, RefError> {
        let st = self.st();
        let t = st.tensor(name).map_err(|_| RefError::Missing(self.path.clone(), name.into()))?;
        let b = t.data();
        let data = match t.dtype() {
            Dtype::BF16 => b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            Dtype::F16 => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            Dtype::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            d => return Err(RefError::Format(self.path.clone(), format!("{name} is {d:?}, not a float"))),
        };
        Ok(Dense { shape: t.shape().to_vec(), data })
    }

    pub fn i64(&self, name: &str) -> Result<Dense<i64>, RefError> {
        let st = self.st();
        let t = st.tensor(name).map_err(|_| RefError::Missing(self.path.clone(), name.into()))?;
        if t.dtype() != Dtype::I64 {
            return Err(RefError::Format(self.path.clone(), format!("{name} is {:?}, not I64", t.dtype())));
        }
        let data = t.data().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(Dense { shape: t.shape().to_vec(), data })
    }
}

/// The reference set's `index.json`.
#[derive(Debug, serde::Deserialize)]
pub struct Index {
    pub format: String,
    pub meta: HashMap<String, serde_json::Value>,
    pub prompts: Vec<IndexEntry>,
}

#[derive(Debug, serde::Deserialize)]
pub struct IndexEntry {
    pub id: String,
    pub category: String,
    pub file: String,
    pub sha256: String,
    pub prompt_tokens: usize,
    pub forwards: usize,
    pub rows: usize,
    pub generated_token_ids: Vec<i64>,
}

impl Index {
    pub fn open(dir: &Path) -> Result<Self, RefError> {
        let p = dir.join("index.json");
        let b = std::fs::read(&p).map_err(|e| RefError::Io(p.clone(), e))?;
        serde_json::from_slice(&b).map_err(|e| RefError::Format(p, e.to_string()))
    }
}

/// The BF16 `lm_head.weight` [vocab, hidden] of the checkpoint, held as bits.
pub struct LmHead {
    pub vocab: usize,
    pub hidden: usize,
    w: Vec<u16>,
}

impl LmHead {
    pub fn load(ckpt: &dgx_model::CheckpointIndex) -> Result<Self, RefError> {
        use std::os::unix::fs::FileExt;
        let t = ckpt.get("lm_head.weight").ok_or_else(|| RefError::Missing(ckpt.dir.clone(), "lm_head.weight".into()))?;
        let path = ckpt.shard_path(t).to_path_buf();
        if t.dtype != Dtype::BF16 || t.shape.len() != 2 {
            return Err(RefError::Format(path, format!("lm_head.weight is {:?} {:?}", t.dtype, t.shape)));
        }
        let f = File::open(&path).map_err(|e| RefError::Io(path.clone(), e))?;
        let mut bytes = vec![0u8; t.bytes as usize];
        f.read_exact_at(&mut bytes, t.offset).map_err(|e| RefError::Io(path.clone(), e))?;
        let w = bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        Ok(Self { vocab: t.shape[0], hidden: t.shape[1], w })
    }

    /// Logits for one hidden row (f32 accumulation), split over `threads`.
    pub fn logits(&self, x: &[f32], threads: usize) -> Vec<f32> {
        assert_eq!(x.len(), self.hidden);
        let mut out = vec![0f32; self.vocab];
        let chunk = self.vocab.div_ceil(threads.max(1));
        std::thread::scope(|s| {
            for (ci, o) in out.chunks_mut(chunk).enumerate() {
                let w = &self.w;
                let h = self.hidden;
                s.spawn(move || {
                    for (j, v) in o.iter_mut().enumerate() {
                        let r = &w[(ci * chunk + j) * h..(ci * chunk + j + 1) * h];
                        let mut acc = [0f32; 8];
                        for (wc, xc) in r.chunks_exact(8).zip(x.chunks_exact(8)) {
                            for l in 0..8 {
                                acc[l] += bf16_to_f32(wc[l]) * xc[l];
                            }
                        }
                        *v = acc.iter().sum();
                    }
                });
            }
        });
        out
    }
}

pub fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// Result of [`self_check`] for one prompt.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SelfCheck {
    pub prompt_id: String,
    pub forwards: usize,
    /// Forwards whose recomputed top-1 equals the stored logits' top-1.
    pub top1_match_stored: usize,
    /// Forwards whose recomputed top-1 equals the generated token.
    pub top1_match_generated: usize,
    /// The stored final state's sampled row equals `logits_input` bit for bit.
    pub final_state_is_logits_input: bool,
    pub max_abs_logit_diff: f32,
    /// Smallest gap between the stored top-1 and top-2 logits over the forwards.
    pub min_stored_top2_gap: f32,
}

/// Recomputes each forward's logits from the stored final state
/// (`final_mixer.block_input` at the forward's last row, the lm_head input)
/// and compares their top-1 with the stored logits and the generated tokens.
pub fn self_check(r: &RefActivations, lm: &LmHead, threads: usize) -> Result<SelfCheck, RefError> {
    let fin = r.f32("final_mixer.block_input")?;
    let li = r.f32("logits_input")?;
    let logits = r.f32("logits")?;
    let fwd = r.i64("forward_index")?;
    let gen_ids = r.i64("generated_token_ids")?;
    let n = logits.rows();
    let mut c = SelfCheck {
        prompt_id: r.metadata().get("prompt_id").cloned().unwrap_or_default(),
        forwards: n,
        top1_match_stored: 0,
        top1_match_generated: 0,
        final_state_is_logits_input: true,
        max_abs_logit_diff: 0.0,
        min_stored_top2_gap: f32::INFINITY,
    };
    for f in 0..n {
        // The last kept row of forward f is its sampled position.
        let row = fwd.data.iter().rposition(|&x| x == f as i64).ok_or_else(|| {
            RefError::Format(r.path().into(), format!("no rows for forward {f}"))
        })?;
        let x = fin.row(row);
        if x != li.row(f) {
            c.final_state_is_logits_input = false;
        }
        let got = lm.logits(x, threads);
        let stored = logits.row(f);
        let a = argmax(&got);
        let s = argmax(stored);
        c.top1_match_stored += (a == s) as usize;
        c.top1_match_generated += (a as i64 == gen_ids.data[f]) as usize;
        for (g, t) in got.iter().zip(stored) {
            c.max_abs_logit_diff = c.max_abs_logit_diff.max((g - t).abs());
        }
        let mut second = f32::NEG_INFINITY;
        for (i, &v) in stored.iter().enumerate() {
            if i != s && v > second {
                second = v;
            }
        }
        c.min_stored_top2_gap = c.min_stored_top2_gap.min(stored[s] - second);
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_conversions() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc040), -3.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(argmax(&[0.0, 3.0, 3.0, -1.0]), 1);
    }

    /// Runs the logits self-check on the first recorded prompt when the
    /// reference set and the checkpoint are present (`cargo test -- --ignored`).
    #[test]
    #[ignore = "needs results/ref-activations and the checkpoint"]
    fn selfcheck_first_prompt() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results/ref-activations");
        let index = Index::open(&dir).unwrap();
        let r = RefActivations::open(&dir.join(&index.prompts[0].file)).unwrap();
        let ckpt = dgx_model::CheckpointIndex::open(&dgx_model::default_checkpoint_dir().unwrap()).unwrap();
        let lm = LmHead::load(&ckpt).unwrap();
        let c = self_check(&r, &lm, 16).unwrap();
        assert_eq!(c.top1_match_stored, c.forwards);
        assert!(c.final_state_is_logits_input);
        assert_eq!(r.shape("layers.0.attn_hc.state").unwrap()[1], 10240);
    }
}
