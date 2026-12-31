//! The weights of the picture encoder, read from the checkpoint at the start and expanded on the CPU to BF16. The packed file does not hold them.
//!
//! `q`, `k`, `v`, `proj` and `fc2` are MXFP8: E4M3 times a power of two, which is always a BF16 value. The scale's tensor is called `weight_scale_inv`, but
//! it multiplies. `fc1` is NVFP4: a code times its block's scale is a BF16 value too, and the matrix's own FP32 factor stays apart, because a product with it
//! is none. The rest is BF16. So nothing is rounded here.
//!
//! Two matrices do not have the checkpoint's form: `q`, `k` and `v` of a layer stand below each other as one, and the columns of the adapter's first matrix
//! are in another order (see [`Tensor::woven`]).

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use dgx_loader::vision::{expand_mxfp8, expand_nvfp4};
use dgx_model::CheckpointIndex;

use crate::{Error, Result};

pub const LAYERS: usize = 50;
pub const WIDTH: usize = 1536;
pub const MLP: usize = 8960;
/// Values of one patch: 3 colours x 2 frames x 14 x 14.
pub const PATCH_IN: usize = 1176;
/// The position table has SIDE x SIDE places, and a window as many patches.
pub const SIDE: usize = 32;
/// Inputs of the adapter: the four patches of a cell.
pub const CELL: usize = 4 * WIDTH;
pub const ADAPTER: usize = 4096;
/// Alignment of a tensor in the buffer, in values: 256 bytes.
const ALIGN: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    Bf16,
    Mxfp8,
    Nvfp4,
}

/// A tensor of the buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    /// The checkpoint's names without `.weight`. More than one: their rows follow each other.
    pub names: Vec<String>,
    pub rows: usize,
    pub cols: usize,
    /// Its first value in the buffer.
    pub at: usize,
    /// The checkpoint interleaves a cell's four patches: input 4 n + p is value n of patch p. Here input p WIDTH + n is, so the four rows of a cell can lie
    /// one after the other.
    pub woven: bool,
    form: Form,
}

/// The tensors of a layer, by their index in [`Layout::tensors`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub norm1: [usize; 2],
    pub qkv: [usize; 2],
    pub proj: [usize; 2],
    pub norm2: [usize; 2],
    pub fc1: [usize; 2],
    pub fc2: [usize; 2],
}

/// Takes the names, rows, columns, form and whether the inputs are woven; gives the tensor's index.
type AddTensor<'a> = dyn FnMut(&[String], usize, usize, Form, bool) -> usize + 'a;

/// Where each tensor lies. A pair is gain (or matrix) and bias.
pub struct Layout {
    pub tensors: Vec<Tensor>,
    pub patch: usize,
    pub places: usize,
    pub pre: [usize; 2],
    pub layers: Vec<Layer>,
    pub post: [usize; 2],
    pub g1: usize,
    pub g2: usize,
    pub last: usize,
    /// Values of the whole buffer.
    pub len: usize,
}

impl Layout {
    pub fn new() -> Self {
        let (mut tensors, mut len) = (Vec::new(), 0usize);
        let mut add = |names: &[String], rows: usize, cols: usize, form, woven| {
            tensors.push(Tensor { names: names.to_vec(), rows, cols, at: len, woven, form });
            len = (len + rows * cols).next_multiple_of(ALIGN);
            tensors.len() - 1
        };
        let tower = |n: &str| format!("model.vision_tower.{n}");
        let patch = add(&[tower("patch_embedder.patch_embedding.weight")], WIDTH, PATCH_IN, Form::Bf16, false);
        let places = add(&[tower("patch_embedder.position_embedding_table.weight")], SIDE * SIDE, WIDTH, Form::Bf16, false);
        let pre = ["weight", "bias"].map(|s| add(&[tower(&format!("ln_pre.{s}"))], 1, WIDTH, Form::Bf16, false));
        let mut layers = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            let n = |s: &str| tower(&format!("layers.{l}.{s}"));
            let norm = |add: &mut AddTensor, s: &str| {
                ["weight", "bias"].map(|e| add(&[n(&format!("{s}.{e}"))], 1, WIDTH, Form::Bf16, false))
            };
            let qkv = ["q", "k", "v"].map(|s| n(&format!("attn.{s}_proj")));
            layers.push(Layer {
                norm1: norm(&mut add, "norm1"),
                qkv: [add(&qkv, 3 * WIDTH, WIDTH, Form::Mxfp8, false), add(&qkv.clone().map(|s| s + ".bias"), 1, 3 * WIDTH, Form::Bf16, false)],
                proj: [add(&[n("attn.proj")], WIDTH, WIDTH, Form::Mxfp8, false), add(&[n("attn.proj.bias")], 1, WIDTH, Form::Bf16, false)],
                norm2: norm(&mut add, "norm2"),
                fc1: [add(&[n("mlp.fc1")], MLP, WIDTH, Form::Nvfp4, false), add(&[n("mlp.fc1.bias")], 1, MLP, Form::Bf16, false)],
                fc2: [add(&[n("mlp.fc2")], WIDTH, MLP, Form::Mxfp8, false), add(&[n("mlp.fc2.bias")], 1, WIDTH, Form::Bf16, false)],
            });
        }
        let post = ["weight", "bias"].map(|s| add(&[tower(&format!("ln_post.{s}"))], 1, WIDTH, Form::Bf16, false));
        let g1 = add(&["model.vision_adapter.fc1.weight".into()], ADAPTER, CELL, Form::Bf16, true);
        let g2 = add(&["model.vision_adapter.fc2.weight".into()], ADAPTER, ADAPTER, Form::Bf16, false);
        let last = add(&["model.vision_projection.weight".into()], dgx_shapes::HIDDEN, ADAPTER, Form::Bf16, false);
        Self { tensors, patch, places, pre, layers, post, g1, g2, last, len }
    }
}

impl Default for Layout {
    fn default() -> Self {
        Self::new()
    }
}

/// The checkpoint, whose names, forms and shapes [`Weights::open`] has checked.
pub struct Weights {
    pub layout: Layout,
    /// `fc1`'s FP32 factor of each layer.
    pub factor: Vec<f32>,
    index: CheckpointIndex,
    files: Vec<File>,
}

impl Weights {
    /// Checks every tensor's name, form and shape, and that the checkpoint has no other one of the encoder. Reads the factors and no matrix.
    pub fn open(dir: &Path) -> Result<Self> {
        let index = CheckpointIndex::open(dir).map_err(dgx_loader::Error::from)?;
        let files = index.shards.iter().map(|s| File::open(&s.path).map_err(|e| io(&s.path, e))).collect::<Result<_>>()?;
        let mut w = Self { layout: Layout::new(), factor: Vec::new(), index, files };
        let mut known = 0;
        for t in &w.layout.tensors {
            for (name, dtype, shape) in t.names.iter().flat_map(|n| t.parts(n)) {
                let e = w.index.get(&name).ok_or_else(|| Error::Other(format!("{name}: the checkpoint does not have this tensor of the picture encoder")))?;
                // A vector's shape is [n], and the one factor's is [1].
                let found: Vec<usize> = if shape.len() == 2 && e.shape.len() == 1 { [&[1], &e.shape[..]].concat() } else { e.shape.clone() };
                if format!("{:?}", e.dtype) != dtype || found != shape {
                    return Err(Error::Other(format!("{name}: {:?} {:?} in the checkpoint, the picture encoder needs {dtype} {shape:?}", e.dtype, e.shape)));
                }
                known += 1;
            }
        }
        let all = w.index.tensors.iter().filter(|t| t.name.starts_with("model.vision_")).count();
        if all != known {
            return Err(Error::Other(format!("the checkpoint has {all} tensors of the picture encoder, and {known} are known")));
        }
        for l in 0..LAYERS {
            let name = format!("{}.weight_scale_2", w.layout.tensors[w.layout.layers[l].fc1[0]].names[0]);
            let b = w.bytes(&name)?;
            let f = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            if !(f.is_finite() && f > 0.0) {
                return Err(Error::Other(format!("{name}: {f} is no factor")));
            }
            w.factor.push(f);
        }
        Ok(w)
    }

    fn bytes(&self, name: &str) -> Result<Vec<u8>> {
        let t = self.index.get(name).ok_or_else(|| Error::Other(format!("{name}: missing")))?;
        let mut b = vec![0u8; t.bytes as usize];
        self.files[t.shard].read_exact_at(&mut b, t.offset).map_err(|e| io(self.index.shard_path(t), e))?;
        Ok(b)
    }

    /// The values of tensor `i` of the layout as BF16, row by row.
    pub fn read(&self, i: usize) -> Result<Vec<u16>> {
        let t = &self.layout.tensors[i];
        let mut out = Vec::with_capacity(t.rows * t.cols);
        for n in &t.names {
            match t.form {
                Form::Bf16 => out.extend(self.bytes(n)?.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]))),
                Form::Mxfp8 => out.extend(expand_mxfp8(&self.bytes(&format!("{n}.weight"))?, &self.bytes(&format!("{n}.weight_scale_inv"))?)),
                Form::Nvfp4 => out.extend(expand_nvfp4(&self.bytes(&format!("{n}.weight"))?, &self.bytes(&format!("{n}.weight_scale"))?, 1.0)),
            }
        }
        if t.woven {
            for row in out.chunks_exact_mut(CELL) {
                let old = row.to_vec();
                for (at, v) in row.iter_mut().enumerate() {
                    *v = old[4 * (at % WIDTH) + at / WIDTH];
                }
            }
        }
        assert_eq!(out.len(), t.rows * t.cols, "{:?}", t.names);
        Ok(out)
    }
}

impl Tensor {
    /// The checkpoint's tensors that make up the part `name`: name, form, shape.
    fn parts(&self, name: &str) -> Vec<(String, &'static str, Vec<usize>)> {
        let rows = self.rows / self.names.len();
        let w = |s: &str| format!("{name}.{s}");
        match self.form {
            // Several vectors in one tensor stand beside each other, matrices below each other.
            Form::Bf16 if self.rows == 1 => vec![(name.into(), "BF16", vec![1, self.cols / self.names.len()])],
            Form::Bf16 => vec![(name.into(), "BF16", vec![rows, self.cols])],
            Form::Mxfp8 => vec![(w("weight"), "F8_E4M3", vec![rows, self.cols]), (w("weight_scale_inv"), "U8", vec![rows, self.cols / 32])],
            Form::Nvfp4 => vec![
                (w("weight"), "U8", vec![rows, self.cols / 2]),
                (w("weight_scale"), "F8_E4M3", vec![rows, self.cols / 16]),
                (w("weight_scale_2"), "F32", vec![1]),
            ],
        }
    }
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::Other(format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_buffer_holds_every_tensor_once_and_aligned() {
        let l = Layout::new();
        let mut end = 0;
        for t in &l.tensors {
            assert!(t.at >= end && t.at - end < ALIGN && t.at % ALIGN == 0, "{:?}", t.names);
            end = t.at + t.rows * t.cols;
        }
        assert!(l.len >= end && l.len - end < ALIGN);
        // 1,159 tensors in the checkpoint: 5 matrices of two tensors, one of three, 6 biases and 4 of the norms in a layer, 9 besides.
        assert_eq!(l.tensors.iter().map(|t| t.names.iter().map(|n| t.parts(n).len()).sum::<usize>()).sum::<usize>(), 50 * (5 * 2 + 3 + 6 + 4) + 9);
        assert_eq!(l.len * 2, 3_843_691_520, "bytes of the buffer");
    }

    /// Gate P1: the digests of a reference program in Python, which has its own decoder. The file has a line `name digest` for each tensor.
    #[test]
    #[ignore = "reads the checkpoint: DGX_TEST_MUSE_CHECKPOINT and DGX_TEST_VISION_DIGESTS"]
    fn every_value_is_the_references() {
        let env = |n: &str| std::env::var(n).unwrap_or_else(|_| panic!("{n} is not set"));
        let w = Weights::open(Path::new(&env("DGX_TEST_MUSE_CHECKPOINT"))).unwrap();
        let text = std::fs::read_to_string(env("DGX_TEST_VISION_DIGESTS")).unwrap();
        let want: std::collections::HashMap<&str, &str> = text.lines().filter_map(|l| l.split_once(' ')).collect();
        let (mut same, mut wrong) = (0, Vec::new());
        for (i, t) in w.layout.tensors.iter().enumerate() {
            let got = format!("{:016x}", digest(&w.read(i).unwrap()));
            if want.get(t.names[0].as_str()) == Some(&got.as_str()) { same += 1 } else { wrong.push(&t.names[0]) }
        }
        let factors = w.factor.iter().map(|f| format!("{:08x}", f.to_bits())).collect::<Vec<_>>().join(",");
        println!("P1: {same} of {} tensors have the reference's values, {} values; factors {}", w.layout.tensors.len(), w.layout.len, want.get("factors") == Some(&factors.as_str()));
        assert!(wrong.is_empty() && same == want.len() - 1, "{} differ, first {:?}", wrong.len(), wrong.first());
        assert_eq!(want.get("factors"), Some(&factors.as_str()));
    }

    /// The sum of (value + 1) (2 index + 1) times an odd constant over all values, in 64 bits: any single other value changes it, and so do two exchanged ones
    /// that differ.
    fn digest(v: &[u16]) -> u64 {
        v.iter().enumerate().fold(0u64, |s, (i, &x)| s.wrapping_add((x as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_mul(2 * i as u64 + 1)))
    }
}
