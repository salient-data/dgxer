//! `config.json`, typed. Only the fields the engine reads are declared; the
//! engine's kernels hard-code the shapes, so [`TextConfig::check_engine_shapes`]
//! rejects any checkpoint whose shapes differ.

use std::path::Path;

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub tie_word_embeddings: bool,
    pub text_config: TextConfig,
    pub vision_config: VisionConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<LayerType>,
    pub full_attention_interval: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub rms_norm_eps: f64,
    pub max_position_embeddings: usize,

    // Hyper-connections.
    pub hc_count: usize,
    pub hc_lowrank: usize,

    // Sparse full attention (QSA).
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f64,
    pub output_gate_type: String,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_head_dim: usize,
    pub indexer_kv_heads: usize,
    pub indexer_n_heads: usize,
    pub rope_parameters: RopeParameters,

    // Gated DeltaNet.
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub mamba_ssm_dtype: String,

    // MoE.
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    /// The MoE kernels always renormalise the top-k weights. The FP4-Local
    /// checkpoint's config omits the key; the model's default is true.
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,

    // PLE n-gram memory.
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: u64,
    pub make_ngram_vocab_size_divisible_by: u64,
    pub split_ngram_parts: usize,
    /// Seed of the n-gram hash multipliers. Unused: the engine reads the
    /// multipliers from the checkpoint (`ple_embedding.layer_multipliers`).
    /// The FP4-Local checkpoint's config omits it.
    #[serde(default)]
    pub seed: u64,

    // MTP.
    pub mtp_num_hidden_layers: usize,
    pub mtp_use_dedicated_embeddings: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    LinearAttention,
    FullAttention,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f64,
    pub rope_type: String,
    pub partial_rotary_factor: f64,
    pub mrope_interleaved: bool,
    pub mrope_section: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub out_hidden_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    /// Blocks whose outputs have their own merger. Empty in every supported checkpoint.
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
}

impl VisionConfig {
    /// The `vision_config` of the config file `path`; the rest of the file is not read.
    pub fn from_config_file(path: &Path) -> Result<Self, ConfigError> {
        #[derive(Deserialize)]
        struct Top {
            vision_config: VisionConfig,
        }
        let p = path.display().to_string();
        let text = std::fs::read_to_string(path).map_err(|e| ConfigError::Io(p.clone(), e))?;
        serde_json::from_str::<Top>(&text).map(|t| t.vision_config).map_err(|e| ConfigError::Json(p, e))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("reading {0}: {1}")]
    Io(String, std::io::Error),
    #[error("parsing {0}: {1}")]
    Json(String, serde_json::Error),
    #[error("checkpoint shape differs from the engine's compiled shape: {0}")]
    Shape(String),
}

/// Refuses the config of a model of another kind by its `model_type`, before the missing fields of the wrong kind would
/// be reported one by one. A file without a readable `model_type` passes: its parser reports what is wrong with it.
pub(crate) fn check_family(text: &str) -> Result<(), ConfigError> {
    #[derive(Deserialize)]
    struct Top {
        model_type: String,
    }
    let Ok(Top { model_type }) = serde_json::from_str(text) else { return Ok(()) };
    if (model_type == "muse_glimmer") != dgx_shapes::IS_MUSE {
        return Err(ConfigError::Shape(format!("the checkpoint is of model type {model_type}, and this program is built for {}", dgx_shapes::MODEL)));
    }
    Ok(())
}

impl ModelConfig {
    pub fn from_file(path: &Path) -> Result<Self, ConfigError> {
        let p = path.display().to_string();
        let text = std::fs::read_to_string(path).map_err(|e| ConfigError::Io(p.clone(), e))?;
        check_family(&text)?;
        serde_json::from_str(&text).map_err(|e| ConfigError::Json(p, e))
    }
}

impl TextConfig {
    /// Number of PLE n-gram heads: (ngram_size - 1) × heads_per_ngram = 16.
    pub fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Values per PLE row: ple_embed_dim / ngram_heads (160 for Qwen3.8, 128 for Qwen4). The name is from when
    /// every row was FP8, one byte a value; a Qwen4 BF16 row is twice this many bytes (`dgx_shapes::PLE_ROW_BYTES`).
    pub fn ple_row_bytes(&self) -> usize {
        self.ple_embed_dim / self.ngram_heads()
    }

    /// Fails unless every shape the kernels hard-code matches this config. The model sizes are
    /// those of the model this build serves (`dgx_shapes`, selected by `DGX_MODEL`).
    pub fn check_engine_shapes(&self) -> Result<(), ConfigError> {
        use dgx_shapes as s;
        let checks: [(&str, usize, usize); 20] = [
            ("vocab_size", self.vocab_size, 248_320),
            ("hidden_size", self.hidden_size, s::HIDDEN),
            ("num_hidden_layers", self.num_hidden_layers, s::LAYERS),
            ("full_attention_interval", self.full_attention_interval, 4),
            ("hc_count", self.hc_count, s::HC),
            ("hc_lowrank", self.hc_lowrank, s::RANK),
            ("num_attention_heads", self.num_attention_heads, s::NQ),
            ("num_key_value_heads", self.num_key_value_heads, s::NKV),
            ("head_dim", self.head_dim, s::HEAD_DIM),
            ("linear_num_key_heads", self.linear_num_key_heads, s::NK),
            ("linear_num_value_heads", self.linear_num_value_heads, s::NV),
            ("linear_key_head_dim", self.linear_key_head_dim, s::GDN_DIM),
            ("linear_value_head_dim", self.linear_value_head_dim, s::GDN_DIM),
            ("num_experts", self.num_experts, s::NEXP),
            ("num_experts_per_tok", self.num_experts_per_tok, s::TOPK),
            ("moe_intermediate_size", self.moe_intermediate_size, s::INTER),
            ("shared_expert_intermediate_size", self.shared_expert_intermediate_size, s::SHARED_INTER),
            ("ple_embed_dim", self.ple_embed_dim, s::PLE_DIM),
            ("ngram_heads", self.ngram_heads(), s::NGRAM_HEADS),
            ("ple_row_bytes", self.ple_row_bytes(), s::PLE_HEAD),
        ];
        for (name, got, want) in checks {
            if got != want {
                return Err(ConfigError::Shape(format!("{name} = {got}, engine (built for {}) expects {want}", s::MODEL)));
            }
        }
        let expected_layer = |i: usize| {
            if (i + 1).is_multiple_of(self.full_attention_interval) { LayerType::FullAttention } else { LayerType::LinearAttention }
        };
        if self.layer_types.len() != self.num_hidden_layers
            || self.layer_types.iter().enumerate().any(|(i, &t)| t != expected_layer(i))
        {
            return Err(ConfigError::Shape("layer_types is not 3 x GDN then 1 x QSA, repeated".into()));
        }
        Ok(())
    }
}

impl TextConfig {
    /// Fails unless the checkpoint's tensor headers have the shapes the kernels
    /// hard-code. [`Self::check_engine_shapes`] checks the
    /// config; this checks that the tensors agree with it, so a re-quantised or
    /// resized checkpoint cannot pack or load onto kernels built for other shapes.
    /// `get(name)` returns a tensor's dtype name (safetensors spelling, e.g.
    /// "BF16", "U8") and shape, or None when the tensor is absent.
    pub fn check_tensor_shapes(&self, get: impl Fn(&str) -> Option<(String, Vec<usize>)>) -> Result<(), ConfigError> {
        const LM: &str = "model.language_model.";
        let h = self.hidden_size;
        let (nk, dk, nv, dv) = (self.linear_num_key_heads, self.linear_key_head_dim, self.linear_num_value_heads, self.linear_value_head_dim);
        let (nq, nkv, hd) = (self.num_attention_heads, self.num_key_value_heads, self.head_dim);
        let (ne, inter) = (self.num_experts, self.moe_intermediate_size);
        let mut want: Vec<(String, Vec<usize>)> = vec![
            (format!("{LM}embed_tokens.weight"), vec![self.vocab_size, h]),
            ("lm_head.weight".into(), vec![self.vocab_size, h]),
        ];
        for (l, t) in self.layer_types.iter().enumerate() {
            let p = format!("{LM}layers.{l}.");
            match t {
                LayerType::LinearAttention => {
                    let g = format!("{p}linear_attn.");
                    let qkv = 2 * nk * dk + nv * dv;
                    want.push((format!("{g}in_proj_qkv.weight"), vec![qkv, h]));
                    want.push((format!("{g}in_proj_z.weight"), vec![nv * dv, h]));
                    want.push((format!("{g}in_proj_a.weight"), vec![nv, h]));
                    want.push((format!("{g}in_proj_b.weight"), vec![nv, h]));
                    want.push((format!("{g}out_proj.weight"), vec![h, nv * dv]));
                    want.push((format!("{g}A_log"), vec![nv]));
                    want.push((format!("{g}dt_bias"), vec![nv]));
                    want.push((format!("{g}conv1d.weight"), vec![qkv, 1, self.linear_conv_kernel_dim]));
                }
                LayerType::FullAttention => {
                    let a = format!("{p}self_attn.");
                    // q_proj carries the output gate: 2 x heads x head_dim rows
                    want.push((format!("{a}q_proj.weight"), vec![2 * nq * hd, h]));
                    want.push((format!("{a}k_proj.weight"), vec![nkv * hd, h]));
                    want.push((format!("{a}v_proj.weight"), vec![nkv * hd, h]));
                    want.push((format!("{a}o_proj.weight"), vec![h, nq * hd]));
                }
            }
            want.push((format!("{p}mlp.gate.weight"), vec![ne, h]));
            // Every expert's header (checking only experts 0 and 511 would miss a resize of any other).
            for e in 0..ne {
                let x = format!("{p}mlp.experts.{e}.");
                want.push((format!("{x}gate_proj.weight"), vec![inter, h]));
                want.push((format!("{x}up_proj.weight"), vec![inter, h]));
                want.push((format!("{x}down_proj.weight"), vec![h, inter]));
            }
        }
        for (name, mut shape) in want {
            // compressed-tensors NVFP4 (RedHatAI Qwen4) names a routed expert's packed codes `weight_packed`.
            let packed = name.contains(".mlp.experts.").then(|| name.replace(".weight", ".weight_packed"));
            let (dtype, got) = get(&name)
                .or_else(|| packed.as_deref().and_then(&get))
                .ok_or_else(|| ConfigError::Shape(format!("{name} is missing")))?;
            // NVFP4 (U8) packs two 4-bit values per byte along K, the last dimension
            if dtype == "U8" {
                let k = shape.last_mut().unwrap();
                *k /= 2;
            }
            if got != shape {
                return Err(ConfigError::Shape(format!("{name} is {dtype} {got:?}, engine expects {shape:?}")));
            }
        }
        Ok(())
    }
}

fn default_true() -> bool {
    true
}
