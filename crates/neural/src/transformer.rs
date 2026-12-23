//! Configuration schemas (`ModelConfig`, `QuantizationConfig`) for Chime's MLX Metal
//! Qwen3/Qwen2.5 rerankers.

use serde::{Deserialize, Serialize};

/// Optional MLX affine quantization metadata (`group_size = 64, bits = 4`, with optional
/// mixed-precision override for `embed_tokens` / tied `lm_head`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizationConfig {
    /// Group size along input dimension for transformer layers (typically `64` or `32`).
    pub group_size: i32,
    /// Bits per quantized weight for transformer layers (`4`, `6`, or `8`).
    pub bits: i32,
    /// Optional precision override for `embed_tokens` and tied `lm_head` (`4`, `6`, `8`, or `16`
    /// when stored as dense `FP16`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_bits: Option<i32>,
    /// Optional group size override for `embed_tokens` and tied `lm_head`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_group_size: Option<i32>,
}

/// Hyperparameters for the compact Causal Transformer reranker (`config.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Hidden embedding dimension (`d_model`, e.g. 1024 for `Qwen3-0.6B`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension (`d_ff`, e.g. 3072 for `Qwen3-0.6B`).
    pub intermediate_size: usize,
    /// Number of transformer decoder blocks.
    pub num_hidden_layers: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value heads (Grouped-Query Attention).
    pub num_key_value_heads: usize,
    /// Optional explicit per-head dimension (`128` in `Qwen3-0.6B`, `None` defaults to
    /// `hidden_size / num_attention_heads`).
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Compact vocabulary size (e.g. 24,576).
    pub vocab_size: usize,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f32,
    /// Rotary embedding base frequency (`theta`).
    pub rope_theta: f32,
    /// Optional native MLX 4-bit/8-bit quantization config.
    #[serde(default)]
    pub quantization: Option<QuantizationConfig>,
    /// Optional conditioning mode (e.g. `"pinyin_char_v1"` for full-sentence Pinyin lookahead).
    #[serde(default)]
    pub conditioning: Option<String>,
    /// Optional Self-Normalizing LM Head constant `C ≈ E[logsumexp(logits)]`. When set on a
    /// tied-embedding model, native Metal 3.1 `BI-12L` skips the full `[B, vocab_size]` `lm_head`
    /// projection + `logsumexp` and evaluates only the allowed candidate rows (`h @ E_sub^T - C`).
    #[serde(default)]
    pub snlm_log_z: Option<f32>,
}

impl ModelConfig {
    /// Returns the explicit `head_dim` if configured (`Qwen3`), or `hidden_size /
    /// num_attention_heads`.
    #[must_use]
    pub const fn effective_head_dim(&self) -> usize {
        match self.head_dim {
            Some(hd) if hd > 0 => hd,
            _ => self.hidden_size / self.num_attention_heads,
        }
    }

    /// Returns true if this bundle was trained for Pinyin-conditioned decoding (`pinyin_char_v1`).
    #[must_use]
    pub fn is_pinyin_conditioned(&self) -> bool {
        self.conditioning.as_deref() == Some("pinyin_char_v1")
    }
}
