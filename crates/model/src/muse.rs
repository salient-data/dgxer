//! `config.json` of Muse Glimmer 1.5, typed: only the fields the engine reads. The kernels hard-code the shapes, so
//! [`TextConfig::check_engine_shapes`] refuses a checkpoint whose shapes differ.

use std::path::Path;

use serde::Deserialize;

use crate::config::{ConfigError, check_family};

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub model_type: String,
    pub image_token_id: u32,
    pub text_config: TextConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub max_position_embeddings: usize,
    pub layer_types: Vec<LayerType>,
    /// Zero: the layer has no rotary step. The value itself is not used.
    pub layer_rope_theta: Vec<f64>,
    pub rope_parameters: RopeParameters,
    pub rms_norm_eps: f64,
    pub post_norm_eps: f64,
    pub qk_scale_factor: f64,
    pub output_multiplier: f64,
    pub final_logit_softcapping: f64,
    pub hidden_activation: String,
    pub attention_bias: bool,
    pub tie_word_embeddings: bool,
}

/// What the sizes of the text weights follow from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct Sizes {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
}

impl Sizes {
    /// The sizes in a `config.json`, unchecked: for made-up checkpoints. An engine takes them from a checked [`TextConfig`].
    pub fn from_file(path: &Path) -> Result<Self, ConfigError> {
        #[derive(Deserialize)]
        struct File {
            text_config: Sizes,
        }
        let p = path.display().to_string();
        let text = std::fs::read_to_string(path).map_err(|e| ConfigError::Io(p.clone(), e))?;
        serde_json::from_str::<File>(&text).map(|f| f.text_config).map_err(|e| ConfigError::Json(p, e))
    }
}

impl From<&TextConfig> for Sizes {
    fn from(c: &TextConfig) -> Self {
        Self {
            vocab_size: c.vocab_size,
            hidden_size: c.hidden_size,
            intermediate_size: c.intermediate_size,
            num_hidden_layers: c.num_hidden_layers,
            num_attention_heads: c.num_attention_heads,
            num_key_value_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    /// Sees the last `sliding_window` tokens, its own included.
    SlidingAttention,
    /// Sees every token.
    FullAttention,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f64,
    pub rope_type: String,
}

impl Config {
    pub fn from_file(path: &Path) -> Result<Self, ConfigError> {
        let p = path.display().to_string();
        let text = std::fs::read_to_string(path).map_err(|e| ConfigError::Io(p.clone(), e))?;
        check_family(&text)?;
        serde_json::from_str(&text).map_err(|e| ConfigError::Json(p, e))
    }
}

impl TextConfig {
    /// Fails unless every shape and constant that the kernels hard-code matches this config.
    pub fn check_engine_shapes(&self) -> Result<(), ConfigError> {
        let wrong = |name: &str, got: &dyn std::fmt::Display, want: &dyn std::fmt::Display| {
            Err(ConfigError::Shape(format!("{name} = {got}, engine (built for {}) expects {want}", dgx_shapes::MODEL)))
        };
        let sizes = [
            ("vocab_size", self.vocab_size, 202_048),
            ("hidden_size", self.hidden_size, 6656),
            ("intermediate_size", self.intermediate_size, 19_968),
            ("num_hidden_layers", self.num_hidden_layers, 52),
            ("num_attention_heads", self.num_attention_heads, 32),
            ("num_key_value_heads", self.num_key_value_heads, 2),
            ("head_dim", self.head_dim, 128),
            ("sliding_window", self.sliding_window, 2048),
            ("max_position_embeddings", self.max_position_embeddings, 1_048_576),
        ];
        for (name, got, want) in sizes {
            if got != want {
                return wrong(name, &got, &want);
            }
        }
        let values = [
            ("rope_theta", self.rope_parameters.rope_theta, 500_000.0),
            ("rms_norm_eps", self.rms_norm_eps, 1e-5),
            ("post_norm_eps", self.post_norm_eps, 1e-8),
            ("qk_scale_factor", self.qk_scale_factor, 3.87),
            ("output_multiplier", self.output_multiplier, 0.19611613513818404),
            ("final_logit_softcapping", self.final_logit_softcapping, 20.0),
        ];
        for (name, got, want) in values {
            if got != want {
                return wrong(name, &got, &want);
            }
        }
        if self.rope_parameters.rope_type != "default" || self.hidden_activation != "silu" || self.attention_bias || self.tie_word_embeddings {
            return Err(ConfigError::Shape("rope_type, hidden_activation, attention_bias or tie_word_embeddings differ from default, silu, false, false".into()));
        }
        // Three window layers with the rotary step, then one global layer without it.
        let global = |l: usize| l % 4 == 3;
        let kind = |l: usize| if global(l) { LayerType::FullAttention } else { LayerType::SlidingAttention };
        if self.layer_types.len() != self.num_hidden_layers || self.layer_types.iter().enumerate().any(|(l, &t)| t != kind(l)) {
            return Err(ConfigError::Shape("layer_types is not three sliding_attention, then one full_attention, repeated".into()));
        }
        if self.layer_rope_theta.len() != self.num_hidden_layers || self.layer_rope_theta.iter().enumerate().any(|(l, &t)| (t == 0.0) != global(l)) {
            return Err(ConfigError::Shape("layer_rope_theta is not zero exactly in the full_attention layers".into()));
        }
        Ok(())
    }
}

/// Refuses a drafter whose `config.json` differs from the released one in anything that the drafter's kernels hard-code.
pub fn check_drafter(path: &Path) -> Result<(), ConfigError> {
    let p = path.display().to_string();
    let text = std::fs::read_to_string(path).map_err(|e| ConfigError::Io(p.clone(), e))?;
    drafter_shapes(&serde_json::from_str(&text).map_err(|e| ConfigError::Json(p, e))?)
}

/// Every setting of the released drafter that its weights or kernels depend on, by its place in the file.
const DRAFTER: &str = r#"{
    "/architectures": ["DFlash2DraftModel"], "/hidden_size": 6656, "/intermediate_size": 19968, "/num_hidden_layers": 5, "/num_attention_heads": 32,
    "/num_key_value_heads": 8, "/head_dim": 128, "/vocab_size": 202048, "/rms_norm_eps": 1e-05, "/rope_parameters/rope_theta": 500000.0,
    "/rope_parameters/rope_type": "default", "/hidden_act": "silu", "/attention_bias": false, "/is_causal": false, "/num_target_layers": 52,
    "/sliding_window": 2048, "/use_sliding_window": true, "/max_window_layers": 5, "/dflash_config/block_size": 16, "/dflash_config/mask_token_id": 201818,
    "/dflash_config/target_layer_ids": [1, 13, 25, 37, 49], "/dflash_config/conv_kernel_size": 2, "/dflash_config/conv_group_size": 16,
    "/dflash_config/selector_rank": 256, "/dflash_config/selector_top_k": 16
}"#;

fn drafter_shapes(have: &serde_json::Value) -> Result<(), ConfigError> {
    let want: serde_json::Map<String, serde_json::Value> = serde_json::from_str(DRAFTER).expect("the list above");
    for (at, want) in &want {
        match have.pointer(at) {
            Some(v) if v == want => {}
            v => return Err(ConfigError::Shape(format!("drafter: {at} = {}, the engine expects {want}", v.map_or("nothing".into(), |v| v.to_string())))),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The released drafter's settings pass. Each one, changed or left out alone, is refused by its name.
    #[test]
    fn every_changed_setting_of_a_drafter_is_refused() {
        let list: serde_json::Map<String, serde_json::Value> = serde_json::from_str(DRAFTER).unwrap();
        let good = || {
            let mut v = serde_json::json!({"rope_parameters": {}, "dflash_config": {}, "use_cache": false});
            for (at, x) in &list {
                match at[1..].split_once('/') {
                    Some((a, b)) => v[a][b] = x.clone(),
                    None => v[&at[1..]] = x.clone(),
                }
            }
            v
        };
        drafter_shapes(&good()).unwrap();
        for at in list.keys() {
            for bad in [serde_json::json!("another"), serde_json::Value::Null] {
                let mut v = good();
                *v.pointer_mut(at).unwrap() = bad;
                let e = drafter_shapes(&v).unwrap_err().to_string();
                assert!(e.contains(&format!("{at} = ")), "{at}: {e}");
            }
        }
        let mut v = good();
        v.as_object_mut().unwrap().remove("dflash_config");
        drafter_shapes(&v).unwrap_err();
    }

    fn good() -> serde_json::Value {
        let kinds: Vec<&str> = (0..52).map(|l| if l % 4 == 3 { "full_attention" } else { "sliding_attention" }).collect();
        let thetas: Vec<f64> = (0..52).map(|l| if l % 4 == 3 { 0.0 } else { 500_000.0 }).collect();
        serde_json::json!({
            "vocab_size": 202048, "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 52,
            "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128, "sliding_window": 2048,
            "max_position_embeddings": 1048576, "layer_types": kinds, "layer_rope_theta": thetas,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0,
            "hidden_activation": "silu", "attention_bias": false, "tie_word_embeddings": false
        })
    }

    fn check(v: serde_json::Value) -> Result<(), ConfigError> {
        serde_json::from_value::<TextConfig>(v).unwrap().check_engine_shapes()
    }

    #[test]
    fn the_released_shapes_pass() {
        check(good()).unwrap();
    }

    /// Each value the kernels hard-code, changed alone, is refused, and the refusal names it.
    #[test]
    fn every_changed_value_is_refused() {
        let numbers = [
            "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
            "sliding_window", "max_position_embeddings", "rms_norm_eps", "post_norm_eps", "qk_scale_factor", "output_multiplier", "final_logit_softcapping",
        ];
        for name in numbers {
            let mut v = good();
            v[name] = if v[name].is_u64() { (v[name].as_u64().unwrap() + 1).into() } else { (v[name].as_f64().unwrap() * 1.01).into() };
            let e = check(v).unwrap_err().to_string();
            assert!(e.contains(&format!("{name} = ")), "{name}: {e}");
        }
        let texts = [("hidden_activation", "gelu".into()), ("attention_bias", true.into()), ("tie_word_embeddings", true.into())];
        for (name, bad) in texts {
            let mut v = good();
            v[name] = bad;
            check(v).unwrap_err();
        }
        let mut v = good();
        v["layer_types"][3] = "sliding_attention".into();
        check(v).unwrap_err();
        let mut v = good();
        v["layer_rope_theta"][3] = 500_000.0.into();
        check(v).unwrap_err();
        let mut v = good();
        v["layer_rope_theta"][4] = 0.0.into();
        check(v).unwrap_err();
        let mut v = good();
        v["rope_parameters"]["rope_theta"] = 10_000.0.into();
        check(v).unwrap_err();
    }

    /// A program refuses the checkpoint of a model it is not built for, by name.
    #[test]
    fn a_config_of_the_other_kind_is_refused() {
        let (own, other) = if dgx_shapes::IS_MUSE { ("muse_glimmer", "another_model") } else { ("another_model", "muse_glimmer") };
        check_family(&format!(r#"{{"model_type": "{own}"}}"#)).unwrap();
        let e = check_family(&format!(r#"{{"model_type": "{other}"}}"#)).unwrap_err().to_string();
        assert!(e.contains(other) && e.contains(dgx_shapes::MODEL), "{e}");
        // What no parser can read is not this check's to report.
        check_family("{").unwrap();
        check_family("{}").unwrap();
    }

    #[test]
    #[ignore = "needs DGX_MUSE_CONFIG, the path of a released config.json"]
    fn a_released_config() {
        let path = std::env::var("DGX_MUSE_CONFIG").expect("DGX_MUSE_CONFIG");
        let read = Config::from_file(Path::new(&path));
        if dgx_shapes::IS_MUSE {
            read.unwrap().text_config.check_engine_shapes().unwrap();
        } else {
            let e = read.unwrap_err().to_string();
            assert!(e.contains("muse_glimmer"), "{e}");
            let e = crate::ModelConfig::from_file(Path::new(&path)).unwrap_err().to_string();
            assert!(e.contains("muse_glimmer"), "{e}");
        }
    }
}
