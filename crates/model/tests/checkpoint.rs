//! Tests against a real checkpoint of the model this build serves. They read headers and three small I64
//! buffers only. Skipped (with a message) when the checkpoint is absent or is another model's: the default one is
//! Qwen3.8's, so a Qwen4 build needs `DGX_CHECKPOINT`. The tests of one revision's exact numbers run on that one only.
//!
//! Muse Glimmer has its own: the config in src/muse.rs, the tensors in crates/muse/src/pack/tests.rs.
#![cfg(not(dgx_muse))]

use std::collections::HashMap;

use dgx_model::{CHECKPOINT_REPO, CHECKPOINT_REVISION_PREFIX, CheckpointIndex, Component, ModelConfig, default_checkpoint_dir};
use safetensors::Dtype;

/// The checkpoint directory, or None (with the reason) when there is none for this build's model.
fn checkpoint() -> Option<std::path::PathBuf> {
    let Some(d) = default_checkpoint_dir() else {
        eprintln!("skipped: checkpoint not found; set DGX_CHECKPOINT");
        return None;
    };
    // Read as plain JSON: the tests check the typed reader.
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("config.json")).unwrap()).unwrap();
    let hidden = v["text_config"]["hidden_size"].as_u64().unwrap() as usize;
    if hidden != dgx_shapes::HIDDEN {
        let (m, want) = (dgx_shapes::MODEL, dgx_shapes::HIDDEN);
        eprintln!("skipped: {} has hidden_size {hidden}, this build serves {m} ({want}); set DGX_CHECKPOINT to a checkpoint of {m}", d.display());
        return None;
    }
    Some(d)
}

/// [`checkpoint`] when it is the revision whose exact numbers the tests hold.
fn reference_checkpoint() -> Option<std::path::PathBuf> {
    let d = checkpoint()?;
    if !d.file_name()?.to_string_lossy().starts_with(CHECKPOINT_REVISION_PREFIX) {
        eprintln!("skipped: the numbers are those of {CHECKPOINT_REPO} {CHECKPOINT_REVISION_PREFIX}, not of {}", d.display());
        return None;
    }
    Some(d)
}

#[test]
fn config_parses_and_matches_engine_shapes() {
    let Some(dir) = checkpoint() else { return };
    let cfg = ModelConfig::from_file(&dir.join("config.json")).unwrap();
    let t = &cfg.text_config;
    t.check_engine_shapes().unwrap();
    assert_eq!(t.split_ngram_parts, 128);
    if reference_checkpoint().is_none() {
        return;
    }
    assert_eq!(cfg.model_type, "qwen4_exp");
    assert_eq!(t.eos_token_id, 248_044);
    assert_eq!((t.ngram_size, t.heads_per_ngram, t.ple_embed_dim), (3, 8, 2560));
    assert_eq!(t.ngram_vocab_size_base, 20_000_000);
    assert_eq!(cfg.vision_config.depth, 27);
}

#[test]
fn index_matches_headers_and_component_budgets() {
    let Some(dir) = reference_checkpoint() else { return };
    let idx = CheckpointIndex::open(&dir).unwrap();
    assert_eq!(idx.shards.len(), 11);
    assert_eq!(idx.tensors.len(), 299_545);

    // Every tensor's shard agrees with model.safetensors.index.json.
    let map: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json")).unwrap()).unwrap();
    let weight_map = map["weight_map"].as_object().unwrap();
    assert_eq!(weight_map.len(), idx.tensors.len());
    for t in &idx.tensors {
        let file = idx.shard_path(t).file_name().unwrap().to_str().unwrap();
        assert_eq!(weight_map[&t.name].as_str().unwrap(), file, "{}", t.name);
    }
    let total: u64 = idx.tensors.iter().map(|t| t.bytes).sum();
    assert_eq!(total, map["metadata"]["total_size"].as_u64().unwrap());
    assert_eq!(total, 132_639_846_394);

    // Dtype counts.
    let mut dtypes: HashMap<String, usize> = HashMap::new();
    for t in &idx.tensors {
        *dtypes.entry(format!("{:?}", t.dtype)).or_default() += 1;
    }
    let want: HashMap<String, usize> =
        [("F32", 147_456), ("F8_E4M3", 75_392), ("U8", 73_728), ("BF16", 2_966), ("I64", 3)]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
    assert_eq!(dtypes, want);

    // Component byte sums (exact, from the headers; GB = 1e9 bytes).
    let c = idx.component_bytes();
    let gb = |k| c[&k] as f64 / 1e9;
    for k in [
        Component::RoutedExperts,
        Component::PleTable,
        Component::Dense,
        Component::Mtp,
        Component::EmbedTokens,
        Component::LmHead,
        Component::Vision,
    ] {
        println!("{k:?}: {} bytes = {:.2} GB", c[&k], gb(k));
    }
    assert_eq!(c[&Component::RoutedExperts], 67_948_314_624);
    assert_eq!(format!("{:.2}", gb(Component::RoutedExperts)), "67.95");
    assert_eq!(c[&Component::PleTable], 51_200_245_760);
    assert_eq!(format!("{:.2}", gb(Component::PleTable)), "51.20");
    assert_eq!(c[&Component::LmHead], 1_271_398_400);
    assert_eq!(c[&Component::EmbedTokens], 1_271_398_400);
    assert_eq!(format!("{:.2}", gb(Component::Vision)), "0.90");
    assert_eq!(c[&Component::Mtp], 2_698_026_496);
    assert_eq!(c[&Component::Dense], 7_352_600_602);

    // Spot checks: an NVFP4 expert weight and the PLE shards.
    let w = idx.get("model.language_model.layers.0.mlp.experts.0.gate_proj.weight").unwrap();
    assert_eq!((w.dtype, w.shape.as_slice()), (Dtype::U8, &[640usize, 1280][..]));
    let shards: Vec<_> = idx.tensors.iter().filter(|t| t.component() == Component::PleTable).collect();
    assert_eq!(shards.len(), 128);
    assert!(shards.iter().all(|t| t.dtype == Dtype::F8_E4M3 && t.shape == [2_500_012, 160]));
    let s0 = idx.get("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight").unwrap();
    assert_eq!(s0.offset, 8 + 416_360 + 2);
}

#[test]
fn ple_hash_buffers_are_readable() {
    let Some(dir) = checkpoint() else { return };
    let idx = CheckpointIndex::open(&dir).unwrap();
    let p = "model.language_model.layers.1.ple.ple_embedding.";
    let mult = idx.read_i64(&format!("{p}layer_multipliers")).unwrap();
    let offsets = idx.read_i64(&format!("{p}ngram_heads_offsets")).unwrap();
    let sizes = idx.read_i64(&format!("{p}ngram_heads_vocab_sizes")).unwrap();
    assert_eq!((mult.len(), offsets.len(), sizes.len()), (3, 16, 16));
    assert_eq!(offsets[0], 0);
    for h in 1..16 {
        assert_eq!(offsets[h], offsets[h - 1] + sizes[h - 1]);
    }
    let rows: i64 = sizes.iter().sum();
    // The table is the rows, padded to a multiple of 512, in 128 equal shards.
    let shard = idx.get(&format!("{p}ngram_embedding.shard_0.weight")).unwrap().shape[0] as i64;
    assert_eq!((rows as u64).next_multiple_of(512) as i64, 128 * shard, "{rows} rows");
    // Refuses to read weights.
    assert!(idx.read_small("lm_head.weight").is_err());
}

// The packer and the serving load refuse a checkpoint whose
// shapes differ from the compiled kernels. T0: the real checkpoint passes unchanged.
#[test]
fn real_checkpoint_passes_the_shape_gate() {
    let Some(dir) = checkpoint() else { return };
    let cfg = ModelConfig::from_file(&dir.join("config.json")).unwrap();
    let idx = CheckpointIndex::open(&dir).unwrap();
    idx.check_engine_shapes(&cfg.text_config).unwrap();
}

#[test]
fn mis_shaped_config_fixture_is_refused() {
    let Some(dir) = checkpoint() else { return };
    // Fixture: the real config.json with hidden_size changed (a "resized" model).
    let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
    v["text_config"]["hidden_size"] = 3072.into();
    let path = std::env::temp_dir().join(format!("dgx-misshaped-config-{}.json", std::process::id()));
    std::fs::write(&path, serde_json::to_vec(&v).unwrap()).unwrap();
    let cfg = ModelConfig::from_file(&path).unwrap();
    std::fs::remove_file(&path).ok();
    let err = cfg.text_config.check_engine_shapes().unwrap_err().to_string();
    assert!(err.contains("hidden_size = 3072"), "{err}");
}

#[test]
fn mis_shaped_tensor_fixture_is_refused() {
    let Some(dir) = checkpoint() else { return };
    let cfg = ModelConfig::from_file(&dir.join("config.json")).unwrap();
    let idx = CheckpointIndex::open(&dir).unwrap();
    let real = |n: &str| idx.get(n).map(|t| (format!("{:?}", t.dtype), t.shape.clone()));
    // Tiny fixture: the real headers, with one tensor altered or removed.
    // A middle expert: every header is checked. NVFP4 packs two values per byte.
    let bad = &format!("model.language_model.layers.7.mlp.experts.{}.down_proj.weight", dgx_shapes::NEXP / 2 + 44);
    let (h, k) = (dgx_shapes::HIDDEN, dgx_shapes::INTER / 2);
    let resized = |n: &str| if n == bad { Some(("U8".to_string(), vec![h, k + 64])) } else { real(n) };
    let err = cfg.text_config.check_tensor_shapes(resized).unwrap_err().to_string();
    assert!(err.contains(bad) && err.contains(&format!("[{h}, {}]", k + 64)) && err.contains(&format!("[{h}, {k}]")), "{err}");
    let gone = "model.language_model.layers.3.self_attn.q_proj.weight";
    let missing = |n: &str| if n == gone { None } else { real(n) };
    let err = cfg.text_config.check_tensor_shapes(missing).unwrap_err().to_string();
    assert!(err.contains(gone) && err.contains("missing"), "{err}");
    // A re-quantised dense weight (BF16 instead of FP8) with the same shape is not a shape change: it passes.
    let requant = |n: &str| real(n).map(|(d, s)| if n.ends_with("in_proj_z.weight") { ("BF16".to_string(), s) } else { (d, s) });
    cfg.text_config.check_tensor_shapes(requant).unwrap();
}
