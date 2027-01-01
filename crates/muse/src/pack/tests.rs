//! The packer on a made-up checkpoint of random bytes, against the tile written out code by code.

use std::path::PathBuf;

use super::*;

const Z: Sizes =
    Sizes { vocab_size: 96, hidden_size: 256, intermediate_size: 384, num_hidden_layers: 2, num_attention_heads: 4, num_key_value_heads: 1, head_dim: 32 };

/// A tensor of the made-up checkpoint.
#[derive(Clone)]
pub(crate) struct T {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

fn made_up() -> Vec<T> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut random = move |n: usize| -> Vec<u8> {
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u8
        };
        (0..n).map(|_| next()).collect()
    };
    let mut all = Vec::new();
    let mut add = |name: String, dtype, shape: &[usize], bytes| all.push(T { name, dtype, shape: shape.to_vec(), bytes });
    let mut matrix = |name: String, rows: usize, k: usize, global: f32, shape: &[usize]| {
        add(format!("{name}.weight"), "U8", &[rows, k / 2], random(rows * k / 2));
        add(format!("{name}.weight_scale"), "F8_E4M3", &[rows, k / 16], random(rows * k / 16).iter().map(|b| b % 0x7F).collect());
        add(format!("{name}.weight_scale_2"), "F32", shape, global.to_le_bytes().to_vec());
    };
    let (h, i, q, v) = (256, 384, 128, 32);
    for l in 0..Z.num_hidden_layers {
        let g = 1.0 + l as f32;
        for (n, rows) in [("q", q), ("k", v), ("v", v), ("gate", q)] {
            matrix(format!("{LM}layers.{l}.self_attn.{n}_proj"), rows, h, g * 0.5, &[1]);
        }
        matrix(format!("{LM}layers.{l}.self_attn.o_proj"), h, q, g * 0.25, &[1]);
        matrix(format!("{LM}layers.{l}.mlp.gate_proj"), i, h, g * 0.125, &[]);
        matrix(format!("{LM}layers.{l}.mlp.up_proj"), i, h, g * 0.125, &[]);
        matrix(format!("{LM}layers.{l}.mlp.down_proj"), h, i, g * 0.0625, &[]);
    }
    matrix("lm_head".into(), Z.vocab_size, h, 7.0, &[1]);
    matrix(format!("{LM}embed_tokens"), Z.vocab_size, h, 9.0, &[1]);
    for l in 0..Z.num_hidden_layers {
        for n in ["input", "post_attention", "pre_feedforward", "post_feedforward"] {
            add(format!("{LM}layers.{l}.{n}_layernorm.weight"), "BF16", &[h], random(2 * h));
        }
        for (n, s) in [("gate", 3.0f32), ("up", 4.0), ("down", 5.0)] {
            add(format!("{LM}layers.{l}.mlp.{n}_proj.input_scale"), "F32", &[], (s + l as f32).to_le_bytes().to_vec());
        }
    }
    add(format!("{LM}norm.weight"), "BF16", &[h], random(2 * h));
    add("model.vision_tower.x.weight".into(), "BF16", &[4], random(8));
    all
}

/// A checkpoint in a folder of its own, removed at the end.
pub(crate) struct Checkpoint {
    pub root: PathBuf,
    pub index: CheckpointIndex,
}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.root).ok();
    }
}

/// Saves `tensors` in two shards; the folder's name is the revision.
pub(crate) fn save(test: &str, tensors: &[T]) -> Checkpoint {
    let root = std::env::temp_dir().join(format!("muse-pack-{}-{test}", std::process::id()));
    let dir = root.join("0123abcd");
    std::fs::create_dir_all(&dir).unwrap();
    for (n, half) in tensors.chunks(tensors.len().div_ceil(2)).enumerate() {
        let (mut header, mut data) = (Vec::new(), Vec::new());
        for t in half {
            let from = data.len();
            data.extend_from_slice(&t.bytes);
            header.push(format!(r#""{}":{{"dtype":"{}","shape":{:?},"data_offsets":[{from},{}]}}"#, t.name, t.dtype, t.shape, data.len()));
        }
        let header = format!("{{{}}}", header.join(","));
        let file = [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &data].concat();
        std::fs::write(dir.join(format!("model-{n}.safetensors")), file).unwrap();
    }
    let index = CheckpointIndex::open(&dir).unwrap();
    assert_eq!(index.tensors.len(), tensors.len());
    Checkpoint { root, index }
}

/// The tiles of `rows`, code by code and scale by scale as the format describes them.
pub(super) fn tiles(parts: &[(&[u8], &[u8])], k: usize) -> Vec<u8> {
    let w = parts.iter().map(|p| p.0).collect::<Vec<_>>().concat();
    let s = parts.iter().map(|p| p.1).collect::<Vec<_>>().concat();
    let rows = w.len() / (k / 2);
    let mut out = vec![0u8; rows * k / 128 / 32 * TILE_BYTES];
    for row in 0..rows {
        let r = row % 32;
        for input in 0..k {
            let (tile, c) = ((row / 32) * (k / 128) + input / 128, input % 128);
            let byte = w[row * (k / 2) + input / 2];
            let code = if input % 2 == 0 { byte & 15 } else { byte >> 4 };
            let word = 32 * (c / 32) + 4 * (r % 8) + (c % 32) / 8;
            let nibble = [0, 4, 1, 5, 2, 6, 3, 7][c % 8];
            out[tile * TILE_BYTES + 16 * word + 4 * (r / 8) + nibble / 2] |= code << (4 * (nibble % 2));
            let scale = 128 + 2 * (r % 8) + (c % 32) / 16;
            out[tile * TILE_BYTES + 16 * scale + 4 * (c / 32) + r / 8] = s[row * (k / 16) + input / 16];
        }
    }
    out
}

#[test]
fn every_code_and_scale_has_its_place() {
    let all = made_up();
    let c = save("place", &all);
    let p = plan(&c.index, &Z).unwrap();
    assert_eq!(p.tensors, all.len() - 1, "all but the picture tensor");
    let path = c.root.join("a.dgxw");
    // More threads than a file of this size has work for, too.
    for threads in [1, 3, 64] {
        p.write(&c.index, &path, threads).unwrap();
        let file = std::fs::read(&path).unwrap();
        let have = dgxw::read_manifest(&path, "0123abcd").unwrap();
        assert_eq!(file.len() as u64, dgxw::file_bytes(&have));
        let offs = dgxw::region_offsets(&have);
        let entry = |n: &str| {
            let e = have.get(n).unwrap_or_else(|| panic!("no entry {n}"));
            &file[(offs[e.region as usize] + e.offset) as usize..][..e.bytes as usize]
        };
        let t = |n: String| all.iter().find(|t| t.name == n).unwrap().bytes.as_slice();
        let tiled = |names: &[String], k| {
            let parts: Vec<_> = names.iter().map(|n| (t(format!("{n}.weight")), t(format!("{n}.weight_scale")))).collect();
            tiles(&parts, k)
        };
        for l in 0..Z.num_hidden_layers {
            let a = |n: &str| format!("{LM}layers.{l}.self_attn.{n}_proj");
            let m = |n: &str| format!("{LM}layers.{l}.mlp.{n}_proj");
            assert_eq!(entry(&format!("L{l}.attn.in")), tiled(&[a("q"), a("k"), a("v"), a("gate")], 256));
            assert_eq!(entry(&format!("L{l}.attn.out")), tiled(&[a("o")], 128));
            assert_eq!(entry(&format!("L{l}.mlp.in")), tiled(&[m("gate"), m("up")], 256));
            assert_eq!(entry(&format!("L{l}.mlp.out")), tiled(&[m("down")], 384));
            let g = 1.0 + l as f32;
            let want: Vec<u8> = [g * 0.5, g * 0.25, g * 0.125, g * 0.0625].iter().flat_map(|x: &f32| x.to_le_bytes()).collect();
            assert_eq!(entry(&format!("L{l}.scale2")), want);
            let want: Vec<u8> = [3.0, 4.0, 5.0].iter().flat_map(|x: &f32| (x + l as f32).to_le_bytes()).collect();
            assert_eq!(entry(&format!("L{l}.input_scale")), want);
            let norms = ["input", "post_attention", "pre_feedforward", "post_feedforward"].map(|n| t(format!("{LM}layers.{l}.{n}_layernorm.weight")));
            assert_eq!(entry(&format!("L{l}.norms")), norms.concat());
        }
        assert_eq!(entry("lm_head"), tiled(&["lm_head".into()], 256));
        assert_eq!(entry("lm_head.scale2"), 7.0f32.to_le_bytes());
        assert_eq!(entry("embed"), [t(format!("{LM}embed_tokens.weight")), t(format!("{LM}embed_tokens.weight_scale"))].concat());
        assert_eq!(entry("embed.scale2"), 9.0f32.to_le_bytes());
        assert_eq!(entry("final.norm"), t(format!("{LM}norm.weight")));
        assert_eq!(have.entries.len(), 7 * Z.num_hidden_layers + 5);
        p.check_header(&path).unwrap();
    }
}

#[test]
fn a_repeat_finds_every_changed_byte() {
    let c = save("repeat", &made_up());
    let p = plan(&c.index, &Z).unwrap();
    let path = c.root.join("a.dgxw");
    p.write(&c.index, &path, 4).unwrap();
    p.check(&c.index, &path, 2).unwrap();
    let good = std::fs::read(&path).unwrap();
    let changed = |at: usize| {
        let mut b = good.clone();
        b[at] ^= 1;
        std::fs::write(&path, b).unwrap();
        p.check(&c.index, &path, 4).unwrap_err().to_string()
    };
    let e = p.manifest.get("L1.mlp.out").unwrap();
    let at = (dgxw::HEADER_BYTES + e.offset) as usize;
    assert!(changed(at + 5000).contains("L1.mlp.out differs at its byte 5000"));
    let gap = p.manifest.get("L0.scale2").unwrap();
    assert!(changed((dgxw::HEADER_BYTES + gap.offset + gap.bytes) as usize).contains("the space between entries differs"));
    assert!(changed(20).contains("the header differs at its byte 20"));
    assert!(changed(good.len() - 1).contains("differs"));
    std::fs::write(&path, [&good[..], &[0; 4096]].concat()).unwrap();
    assert!(p.check(&c.index, &path, 4).is_err());
}

/// A tiled entry and the embedding, which is copied in rows: neither takes a scale that is no positive number.
#[test]
fn a_damaged_block_scale_is_refused() {
    for (i, name) in ["layers.1.mlp.down_proj.weight_scale", "embed_tokens.weight_scale"].into_iter().enumerate() {
        for (j, byte) in [0x7E, 0x7F, 0x80, 0xFF].into_iter().enumerate() {
            let mut all = made_up();
            let t = all.iter_mut().find(|t| t.name.ends_with(name)).unwrap();
            *t.bytes.last_mut().unwrap() = byte;
            let c = save(&format!("damaged-{i}-{j}"), &all);
            let done = plan(&c.index, &Z).unwrap().write(&c.index, &c.root.join("a.dgxw"), 3).map_err(|e| e.to_string());
            match byte {
                0x7E => assert_eq!(done, Ok(())),
                _ => assert!(done.as_ref().is_err_and(|e| e.contains(&format!("is {byte:#04x}"))), "{name}, {byte:#x}: {done:?}"),
            }
        }
    }
}

/// A checkpoint that the file cannot hold as it is, is refused by the tensor's name.
#[test]
fn a_checkpoint_of_another_form_is_refused() {
    let all = made_up();
    let refused = |test: &str, name: &str, change: &dyn Fn(&mut Vec<T>, usize)| {
        let mut t = all.clone();
        let at = t.iter().position(|t| t.name.ends_with(name)).unwrap();
        change(&mut t, at);
        plan(&save(test, &t).index, &Z).unwrap_err().to_string()
    };
    for name in ["layers.1.self_attn.k_proj.weight_scale_2", "layers.0.self_attn.gate_proj.weight_scale_2", "layers.1.mlp.up_proj.weight_scale_2"] {
        let e = refused("scale", name, &|t, at| t[at].bytes = 0.75f32.to_le_bytes().to_vec());
        assert!(e.contains(name) && e.contains("0.75") && e.contains("one entry holds both"), "{e}");
    }
    let name = "layers.1.mlp.down_proj.weight";
    let e = refused("shape", name, &|t, at| t[at].shape = vec![128, 384]);
    assert!(e.contains(name) && e.contains("[128, 384]") && e.contains("[256, 192]"), "{e}");
    let name = "layers.0.input_layernorm.weight";
    let e = refused("dtype", name, &|t, at| t[at].dtype = "F16");
    assert!(e.contains(name) && e.contains("F16") && e.contains("BF16"), "{e}");
    let e = refused("missing", name, &|t, at| drop(t.remove(at)));
    assert!(e.contains(name) && e.contains("missing"), "{e}");
    let e = refused("extra", name, &|t, at| {
        let more = T { name: format!("{LM}layers.0.extra.weight"), ..t[at].clone() };
        t.push(more);
    });
    assert!(e.contains("layers.0.extra.weight") && e.contains("no place"), "{e}");
}

#[test]
fn a_file_of_another_kind_is_refused() {
    let c = save("kind", &made_up());
    let p = plan(&c.index, &Z).unwrap();
    let path = c.root.join("a.dgxw");
    let refusal = || p.check_header(&path).unwrap_err().to_string();
    let zeros = |_: &Entry, out: &mut [u8]| {
        out.fill(0);
        Ok(())
    };
    // Another revision.
    dgxw::write_host(&p.manifest, "another", &path, zeros).unwrap();
    assert!(refusal().contains("revision another, expected 0123abcd"), "{}", refusal());
    // A Qwen file, even with this checkpoint's revision.
    let mut qwen = Manifest::default();
    qwen.add("L0.hc_attn.norm", Region::Dense, 512);
    dgxw::write_host(&qwen, "0123abcd", &path, zeros).unwrap();
    assert!(refusal().contains("entry L0.attn.in is missing"), "{}", refusal());
    // An entry too many.
    let mut more = p.manifest.clone();
    more.add("L9.norms", Region::Dense, 512);
    dgxw::write_host(&more, "0123abcd", &path, zeros).unwrap();
    assert!(refusal().contains("entries that this model does not"), "{}", refusal());
    // A copy that stopped early.
    p.write(&c.index, &path, 4).unwrap();
    p.check_header(&path).unwrap();
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(dgxw::file_bytes(&p.manifest) - 1).unwrap();
    assert!(refusal().contains("the file is incomplete"), "{}", refusal());
}

/// A run that stops leaves no file, or the earlier one as it was.
#[test]
fn a_stopped_run_leaves_no_half_file() {
    let c = save("stopped", &made_up());
    let p = plan(&c.index, &Z).unwrap();
    let path = c.root.join("a.dgxw");
    let files = || std::fs::read_dir(&c.root).unwrap().count();
    let stop = |e: &Entry, _: &mut [u8]| if e.name == "L1.norms" { Err(Error::Format("x".into(), "stopped".into())) } else { Ok(()) };
    assert!(dgxw::write_host(&p.manifest, "0123abcd", &path, stop).is_err());
    assert_eq!(files(), 1, "only the checkpoint's folder");
    p.write(&c.index, &path, 4).unwrap();
    // The checkpoint loses its end after it was opened.
    let shard = std::fs::OpenOptions::new().write(true).open(&c.index.shards[1].path).unwrap();
    shard.set_len(c.index.shards[1].data_start + 10).unwrap();
    assert!(p.write(&c.index, &path, 4).is_err());
    assert_eq!(files(), 2, "the folder and the earlier file");
    p.check_header(&path).unwrap();
}

/// While one packer writes, a second one for the same file is refused, and the first one's file stays whole.
#[test]
fn a_second_writer_is_refused() {
    let c = save("two-writers", &made_up());
    let p = plan(&c.index, &Z).unwrap();
    let path = c.root.join("a.dgxw");
    let mut second = None;
    let fill = |e: &Entry, out: &mut [u8]| {
        out.fill(7);
        if e.name == "L1.norms" {
            second = Some(p.write(&c.index, &path, 1).unwrap_err().to_string());
        }
        Ok(())
    };
    dgxw::write_host(&p.manifest, "0123abcd", &path, fill).unwrap();
    let second = second.unwrap();
    assert!(second.contains("a.dgxw.part") && second.contains("another process writes this file"), "{second}");
    let sevens = |_: &Entry, out: &mut [u8]| {
        out.fill(7);
        Ok(())
    };
    dgxw::check_host(&p.manifest, "0123abcd", &path, sevens).unwrap();
    assert_eq!(std::fs::read_dir(&c.root).unwrap().count(), 2, "the checkpoint's folder and the file");
    // What a killed writer left behind is no hindrance: its lock ended with it.
    std::fs::write(c.root.join("a.dgxw.part"), vec![9; 3 << 20]).unwrap();
    p.write(&c.index, &path, 1).unwrap();
    p.check(&c.index, &path, 1).unwrap();
    assert_eq!(std::fs::read_dir(&c.root).unwrap().count(), 2);
}

/// The released checkpoint has a place for every text tensor, and the file is as large as they are.
#[test]
#[ignore = "needs DGX_CHECKPOINT, a released Muse Glimmer checkpoint"]
fn the_released_checkpoint_has_the_planned_form() {
    let dir = dgx_model::default_checkpoint_dir().expect("DGX_CHECKPOINT");
    let sizes = Sizes::from(&crate::load::check_model(&dir).unwrap().text_config);
    let p = plan(&CheckpointIndex::open(&dir).unwrap(), &sizes).unwrap();
    assert_eq!(p.tensors, 1619);
    let bytes: u64 = p.manifest.entries.iter().map(|e| e.bytes).sum();
    // The text tensors' 15,670,316,280 bytes, less four for each global scale that a layer's entry shares: four a layer.
    assert_eq!(bytes, 15_670_316_280 - 52 * 4 * 4);
}
