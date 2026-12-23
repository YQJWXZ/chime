//! Platform-neutral model architecture and quantization config parsed from `config.json`.

use serde::{Deserialize, Serialize};

/// Quantization section inside `config.json` (`quantization` or `quantization_config`).
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
pub struct QuantConfig {
    /// Linear layer weight bit width (`4` or `8`).
    #[serde(default = "default_bits")]
    pub bits: u32,
    /// Affine quantization group size (`64` or `128`).
    #[serde(default = "default_group_size")]
    pub group_size: u32,
    /// Optional separate bit width for `embed_tokens` / `lm_head` (`4` or `8`).
    #[serde(default)]
    pub embed_bits: Option<u32>,
    /// Optional separate group size for `embed_tokens` / `lm_head`.
    #[serde(default)]
    pub embed_group_size: Option<u32>,
}

const fn default_bits() -> u32 {
    4
}
const fn default_group_size() -> u32 {
    64
}

impl Default for QuantConfig {
    fn default() -> Self {
        Self {
            bits: 4,
            group_size: 64,
            embed_bits: Some(8),
            embed_group_size: None,
        }
    }
}

/// Model architecture hyperparameters parsed from `config.json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelConfig {
    /// Vocabulary size (`36864` for BI-12L, `51648` for `edit_tagger`, `151936` for
    /// Qwen3-1.7B/4B).
    pub vocab_size: usize,
    /// Hidden dimension (`1024` / `2048` / `2560`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension (`3072` / `6144` / `9728`).
    pub intermediate_size: usize,
    /// Number of Transformer layers (`6` / `12` / `28` / `36`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`16` / `32`).
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (`8`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128` on Qwen3).
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    /// `RMSNorm` epsilon (`1e-6`).
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    /// `RoPE` base theta (`1_000_000.0`).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Self-Normalizing LM Head log partition constant (`Some(12.521881)` for BI-12L SNLM).
    #[serde(default)]
    pub snlm_log_z: Option<f32>,
    /// Optional `tie_word_embeddings` flag.
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    /// Native `mlx-lm` quantization metadata.
    #[serde(default)]
    pub quantization: Option<QuantConfig>,
    /// Alternate `HuggingFace` / MLX quantization metadata field.
    #[serde(default)]
    pub quantization_config: Option<QuantConfig>,
}

impl ModelConfig {
    /// Returns effective quantization config (`quantization`, then `quantization_config`, then
    /// BI-12L default).
    #[must_use]
    pub fn effective_quant(&self) -> QuantConfig {
        self.quantization
            .or(self.quantization_config)
            .unwrap_or_default()
    }

    /// Returns effective per-head dimension (`head_dim` if non-zero, otherwise
    /// `hidden_size / num_attention_heads`).
    #[must_use]
    pub const fn effective_head_dim(&self) -> usize {
        if self.head_dim > 0 {
            self.head_dim
        } else if let Some(hd) = self.hidden_size.checked_div(self.num_attention_heads) {
            hd
        } else {
            128
        }
    }
}

const fn default_head_dim() -> usize {
    128
}
const fn default_eps() -> f32 {
    1e-6
}
const fn default_rope_theta() -> f32 {
    1_000_000.0
}
