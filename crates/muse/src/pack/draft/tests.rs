//! The drafter's packed file on a made-up checkpoint of random bytes, against the tiles written out code by code (`tiles` of the text weights' tests).

use super::super::tests::{T, save, tiles};
use super::*;
use dgx_loader::dgxw;

pub(crate) const Z: DraftSizes = DraftSizes { vocab: 48, hidden: 128, intermediate: 256, layers: 2, taps: 3, heads: 4, kv_heads: 2, head_dim: 32, conv: 32, rank: 16 };

pub(crate) fn made_up() -> Vec<T> {
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut random = move |n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 32) as u8
            })
            .collect()
    };
    let mut all = Vec::new();
    let mut add = |name: String, dtype, shape: &[usize], bytes| all.push(T { name, dtype, shape: shape.to_vec(), bytes });
    let (h, i, q, v) = (Z.hidden, Z.intermediate, Z.heads * Z.head_dim, Z.kv_heads * Z.head_dim);
    let mut matrix = |name: String, rows: usize, k: usize, global: f32| {
        add(format!("{name}.weight"), "U8", &[rows, k / 2], random(rows * k / 2));
        add(format!("{name}.weight_scale"), "F8_E4M3", &[rows, k / 16], random(rows * k / 16).iter().map(|b| b % 0x7F).collect());
        add(format!("{name}.weight_scale_2"), "F32", &[], global.to_le_bytes().to_vec());
    };
    matrix("fc".into(), h, Z.taps * h, 9.0);
    for l in 0..Z.layers {
        let g = 1.0 + l as f32;
        for (n, rows) in [("q", q), ("k", v), ("v", v)] {
            matrix(format!("layers.{l}.self_attn.{n}_proj"), rows, h, g * 0.5);
        }
        matrix(format!("layers.{l}.self_attn.o_proj"), h, q, g * 0.25);
        matrix(format!("layers.{l}.mlp.gate_proj"), i, h, g * 0.125);
        matrix(format!("layers.{l}.mlp.up_proj"), i, h, g * 0.125);
        matrix(format!("layers.{l}.mlp.down_proj"), h, i, g * 0.0625);
    }
    let mut plain = |name: String, shape: &[usize]| add(name, "BF16", shape, random(2 * shape.iter().product::<usize>()));
    for l in 0..Z.layers {
        for (n, shape) in [
            ("input_layernorm.weight", &[h][..]),
            ("post_attention_layernorm.weight", &[h]),
            ("self_attn.q_norm.weight", &[Z.head_dim]),
            ("self_attn.k_norm.weight", &[Z.head_dim]),
            ("attention_conv.base_kernel", &[2, 2, h]),
            ("mlp_conv.base_kernel", &[2, 2, h]),
            ("attention_conv.kernel_projection.weight", &[Z.conv, h]),
            ("mlp_conv.kernel_projection.weight", &[Z.conv, h]),
        ] {
            plain(format!("layers.{l}.{n}"), shape);
        }
    }
    plain("hidden_norm.weight".into(), &[h]);
    plain("norm.weight".into(), &[h]);
    plain("candidate_selector.hidden_projection.weight".into(), &[Z.rank, h]);
    plain("candidate_selector.predecessor_codebook".into(), &[Z.vocab, Z.rank]);
    plain("candidate_selector.successor_codebook".into(), &[Z.vocab, Z.rank]);
    all
}

#[test]
fn every_tensor_of_the_drafter_has_its_place() {
    let all = made_up();
    let c = save("draft-place", &all);
    let p = plan_draft(&c.index, &Z).unwrap();
    assert_eq!(p.tensors, all.len());
    let path = c.root.join("d.dgxw");
    p.write(&c.index, &path, 3).unwrap();
    p.check(&c.index, &path, 2).unwrap();
    p.check_header(&path).unwrap();
    let file = std::fs::read(&path).unwrap();
    let have = dgxw::read_manifest(&path, "0123abcd").unwrap();
    let offs = dgxw::region_offsets(&have);
    let entry = |n: &str| {
        let e = have.get(n).unwrap_or_else(|| panic!("no entry {n}"));
        &file[(offs[e.region as usize] + e.offset) as usize..][..e.bytes as usize]
    };
    let t = |n: &str| all.iter().find(|t| t.name == n).unwrap_or_else(|| panic!("no tensor {n}")).bytes.as_slice();
    let tiled = |names: &[String], k| {
        let parts: Vec<_> = names.iter().map(|n| (t(&format!("{n}.weight")), t(&format!("{n}.weight_scale")))).collect();
        tiles(&parts, k)
    };
    assert_eq!(entry("D.fc"), tiled(&["fc".into()], 384));
    assert_eq!(entry("D.fc.scale2"), 9.0f32.to_le_bytes());
    for l in 0..Z.layers {
        let (a, m) = (|n: &str| format!("layers.{l}.self_attn.{n}_proj"), |n: &str| format!("layers.{l}.mlp.{n}_proj"));
        assert_eq!(entry(&format!("D{l}.attn.in")), tiled(&[a("k"), a("v"), a("q")], 128), "keys and values first");
        assert_eq!(entry(&format!("D{l}.attn.out")), tiled(&[a("o")], 128));
        assert_eq!(entry(&format!("D{l}.mlp.in")), tiled(&[m("gate"), m("up")], 128));
        assert_eq!(entry(&format!("D{l}.mlp.out")), tiled(&[m("down")], 256));
        let g = 1.0 + l as f32;
        let want: Vec<u8> = [g * 0.5, g * 0.25, g * 0.125, g * 0.0625].iter().flat_map(|x: &f32| x.to_le_bytes()).collect();
        assert_eq!(entry(&format!("D{l}.scale2")), want);
        let of = |names: &[&str]| names.iter().flat_map(|n| t(&format!("layers.{l}.{n}")).to_vec()).collect::<Vec<u8>>();
        assert_eq!(entry(&format!("D{l}.norms")), of(&["input_layernorm.weight", "post_attention_layernorm.weight"]));
        assert_eq!(entry(&format!("D{l}.head_norms")), of(&["self_attn.q_norm.weight", "self_attn.k_norm.weight"]));
        assert_eq!(entry(&format!("D{l}.conv_base")), of(&["attention_conv.base_kernel", "mlp_conv.base_kernel"]));
        assert_eq!(entry(&format!("D{l}.attn.conv")), of(&["attention_conv.kernel_projection.weight"]));
        assert_eq!(entry(&format!("D{l}.mlp.conv")), of(&["mlp_conv.kernel_projection.weight"]));
    }
    assert_eq!(entry("D.norms"), [t("hidden_norm.weight"), t("norm.weight")].concat());
    assert_eq!(entry("D.select.hidden"), t("candidate_selector.hidden_projection.weight"));
    assert_eq!(entry("D.select.pred"), t("candidate_selector.predecessor_codebook"));
    assert_eq!(entry("D.select.succ"), t("candidate_selector.successor_codebook"));
    assert_eq!(have.entries.len(), 10 * Z.layers + 6);
}

/// Another form is refused by the tensor's name: a scale of its own for the queries, a shape, and a tensor too many.
#[test]
fn another_drafter_is_refused() {
    let all = made_up();
    let refused = |test: &str, name: &str, change: &dyn Fn(&mut Vec<T>, usize)| {
        let mut t = all.clone();
        let at = t.iter().position(|t| t.name == name).unwrap();
        change(&mut t, at);
        plan_draft(&save(test, &t).index, &Z).unwrap_err().to_string()
    };
    let name = "layers.1.self_attn.q_proj.weight_scale_2";
    let e = refused("draft-scale", name, &|t, at| t[at].bytes = 0.75f32.to_le_bytes().to_vec());
    assert!(e.contains(name) && e.contains("0.75") && e.contains("one entry holds both"), "{e}");
    let name = "candidate_selector.successor_codebook";
    let e = refused("draft-shape", name, &|t, at| t[at].shape = vec![Z.rank, Z.vocab]);
    assert!(e.contains(name) && e.contains("[16, 48]"), "{e}");
    let e = refused("draft-extra", name, &|t, at| {
        let more = T { name: "embed_tokens.weight".into(), ..t[at].clone() };
        t.push(more);
    });
    assert!(e.contains("embed_tokens.weight") && e.contains("no place"), "{e}");
}

/// The released drafter has a place for every tensor, and the file is as large as they are.
#[test]
#[ignore = "needs MUSE_DRAFTER, the folder of the released drafter"]
fn the_released_drafter_has_the_planned_form() {
    let dir = std::path::PathBuf::from(std::env::var_os("MUSE_DRAFTER").expect("MUSE_DRAFTER"));
    dgx_model::muse::check_drafter(&dir.join("config.json")).unwrap();
    let index = CheckpointIndex::open(&dir).unwrap();
    let p = plan_draft(&index, &DraftSizes::RELEASED).unwrap();
    assert_eq!(p.tensors, index.tensors.len());
    let bytes: u64 = p.manifest.entries.iter().map(|e| e.bytes).sum();
    let tensors: u64 = index.tensors.iter().map(|t| t.bytes).sum();
    // Less four for each global scale that an entry shares: k and v with q, gate with up.
    assert_eq!(bytes, tensors - 5 * 3 * 4);
}
