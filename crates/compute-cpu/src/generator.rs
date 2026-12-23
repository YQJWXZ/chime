//! Portable pure-Rust Qwen3 causal decoder with incremental KV cache and optional MLX-style `LoRA`.

use std::{fs, path::Path};

use chime_compute::ComputeError;
use chime_tensor::{ModelConfig, load_tensor_f32};
use safetensors::SafeTensors;
use serde::Deserialize;

type TensorF32 = (Vec<usize>, Vec<f32>);

use crate::{
    model::{
        apply_head_rms_norm, apply_rope, build_rope_freqs, load_linear, load_norm,
        load_optional_norm, rms_norm, sqrt_f32, validate_config,
    },
    weights::LinearWeights,
};

/// Optional `LoRA` configuration (`rewrite_lora_config.json`) controlling adapter scaling.
#[derive(Debug, Deserialize)]
struct LoraConfig {
    #[serde(default)]
    rank: Option<f32>,
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    scale: Option<f32>,
}

/// One low-rank adapter `(lora_A [rank, in_dim], lora_B [out_dim, rank])` stored in `f32`.
#[derive(Debug, Clone)]
struct LoraPair {
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
    a: Vec<f32>,
    b: Vec<f32>,
}

impl LoraPair {
    fn load(
        st: &SafeTensors<'_>,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        scale: f32,
    ) -> Result<Option<Self>, ComputeError> {
        let a = load_optional_f32(
            st,
            &format!("{prefix}.lora_A"),
            &format!("{prefix}.lora_A.weight"),
        )?;
        let b = load_optional_f32(
            st,
            &format!("{prefix}.lora_B"),
            &format!("{prefix}.lora_B.weight"),
        )?;
        let (Some((a_shape, a_data)), Some((b_shape, b_data))) = (a, b) else {
            return Ok(None);
        };
        let rank = *a_shape
            .first()
            .ok_or_else(|| ComputeError::Weights(format!("`{prefix}.lora_A` lacks rank dim")))?;
        if a_shape.as_slice() != [rank, in_dim] {
            return Err(ComputeError::Weights(format!(
                "`{prefix}.lora_A` shape {a_shape:?} does not match expected [{rank}, {in_dim}]"
            )));
        }
        if b_shape.as_slice() != [out_dim, rank] {
            return Err(ComputeError::Weights(format!(
                "`{prefix}.lora_B` shape {b_shape:?} does not match expected [{out_dim}, {rank}]"
            )));
        }
        if a_data.len() != rank.saturating_mul(in_dim)
            || b_data.len() != out_dim.saturating_mul(rank)
        {
            return Err(ComputeError::Weights(format!(
                "`{prefix}` LoRA tensor element count mismatch"
            )));
        }
        Ok(Some(Self {
            rank,
            in_dim,
            out_dim,
            scale,
            a: a_data,
            b: b_data,
        }))
    }

    fn apply(&self, x: &[f32], y: &mut [f32]) {
        let mut latent = vec![0.0f32; self.rank];
        for r in 0..self.rank {
            let row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            let mut sum = 0.0f32;
            for (&a, &x) in row.iter().zip(x) {
                sum += a * x;
            }
            latent[r] = sum;
        }
        for o in 0..self.out_dim {
            let row = &self.b[o * self.rank..(o + 1) * self.rank];
            let mut sum = 0.0f32;
            for (&b, &z) in row.iter().zip(&latent) {
                sum += b * z;
            }
            y[o] += self.scale * sum;
        }
    }
}

fn load_optional_f32(
    st: &SafeTensors<'_>,
    name: &str,
    fallback_name: &str,
) -> Result<Option<TensorF32>, ComputeError> {
    for candidate in [name, fallback_name] {
        if st.tensor(candidate).is_ok() {
            let loaded =
                load_tensor_f32(st, candidate).map_err(|e| ComputeError::Weights(e.to_string()))?;
            return Ok(Some(loaded));
        }
    }
    Ok(None)
}

#[derive(Debug)]
struct LayerLora {
    q: Option<LoraPair>,
    k: Option<LoraPair>,
    v: Option<LoraPair>,
    o: Option<LoraPair>,
    gate: Option<LoraPair>,
    up: Option<LoraPair>,
    down: Option<LoraPair>,
}

impl LayerLora {
    fn none() -> Self {
        Self {
            q: None,
            k: None,
            v: None,
            o: None,
            gate: None,
            up: None,
            down: None,
        }
    }

    fn load(
        st: &SafeTensors<'_>,
        layer_idx: usize,
        config: &ModelConfig,
        head_dim: usize,
        scale: f32,
    ) -> Result<Self, ComputeError> {
        let d = config.hidden_size;
        let q_dim = config.num_attention_heads.saturating_mul(head_dim);
        let kv_dim = config.num_key_value_heads.saturating_mul(head_dim);
        let inter = config.intermediate_size;
        let base = format!("model.layers.{layer_idx}");
        Ok(Self {
            q: LoraPair::load(st, &format!("{base}.self_attn.q_proj"), q_dim, d, scale)?,
            k: LoraPair::load(st, &format!("{base}.self_attn.k_proj"), kv_dim, d, scale)?,
            v: LoraPair::load(st, &format!("{base}.self_attn.v_proj"), kv_dim, d, scale)?,
            o: LoraPair::load(st, &format!("{base}.self_attn.o_proj"), d, q_dim, scale)?,
            gate: LoraPair::load(st, &format!("{base}.mlp.gate_proj"), inter, d, scale)?,
            up: LoraPair::load(st, &format!("{base}.mlp.up_proj"), inter, d, scale)?,
            down: LoraPair::load(st, &format!("{base}.mlp.down_proj"), d, inter, scale)?,
        })
    }
}

#[derive(Debug)]
struct GeneratorLayer {
    input_norm: Vec<f32>,
    q_proj: LinearWeights,
    k_proj: LinearWeights,
    v_proj: LinearWeights,
    o_proj: LinearWeights,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    post_norm: Vec<f32>,
    gate_proj: LinearWeights,
    up_proj: LinearWeights,
    down_proj: LinearWeights,
    lora: LayerLora,
}

/// A loaded portable pure-Rust Qwen3 causal model with incremental key/value cache.
#[derive(Debug)]
pub struct CpuQwen3Generator {
    config: ModelConfig,
    embed: LinearWeights,
    final_norm: Vec<f32>,
    lm_head: LinearWeights,
    layers: Vec<GeneratorLayer>,
    q_dim: usize,
    kv_dim: usize,
    head_dim: usize,
    rope_freqs: Vec<f32>,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    position: usize,
}

impl CpuQwen3Generator {
    /// Loads a Qwen3 model directory containing `config.json`, `model.safetensors`, and an
    /// optional `rewrite_lora.safetensors` + `rewrite_lora_config.json` adapter pair.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError`] if required files are missing or any tensor is invalid.
    pub fn load_dir(dir: &Path) -> Result<Self, ComputeError> {
        let cfg_bytes = fs::read(dir.join("config.json"))?;
        let config: ModelConfig = serde_json::from_slice(&cfg_bytes)?;
        let model_path = dir.join("model.safetensors");
        if !model_path.is_file() {
            return Err(ComputeError::Weights(format!(
                "missing model.safetensors in {} (sharded index files are not yet supported)",
                dir.display()
            )));
        }
        let model_bytes = fs::read(&model_path)?;
        let st = SafeTensors::deserialize(&model_bytes)
            .map_err(|e| ComputeError::Weights(format!("invalid model.safetensors: {e}")))?;

        let lora_path = dir.join("rewrite_lora.safetensors");
        let layers_lora = if lora_path.is_file() {
            let bytes = fs::read(&lora_path)?;
            let lst = SafeTensors::deserialize(&bytes).map_err(|e| {
                ComputeError::Weights(format!("invalid rewrite_lora.safetensors: {e}"))
            })?;
            let scale = parse_lora_scale(dir)?;
            let head_dim = config.effective_head_dim();
            let mut adapters = Vec::with_capacity(config.num_hidden_layers);
            for i in 0..config.num_hidden_layers {
                adapters.push(LayerLora::load(&lst, i, &config, head_dim, scale)?);
            }
            Some(adapters)
        } else {
            None
        };
        Self::from_safetensors(&st, layers_lora, config)
    }

    /// Loads a portable decoder directly from an already-parsed safetensors map and
    /// [`ModelConfig`], without an external `LoRA` adapter. Used by the CPU ASR backend, whose
    /// audio encoder and text decoder share one `model.safetensors` file.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError`] if the configuration is invalid or any decoder weight is missing.
    pub(crate) fn from_safetensors_no_lora(
        st: &SafeTensors<'_>,
        config: ModelConfig,
    ) -> Result<Self, ComputeError> {
        Self::from_safetensors(st, None, config)
    }

    /// Returns the loaded architecture/quantization configuration.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Clears the incremental key/value cache and resets the decode position.
    pub fn reset_cache(&mut self) {
        for keys in &mut self.keys {
            keys.clear();
        }
        for values in &mut self.values {
            values.clear();
        }
        self.position = 0;
    }

    /// Returns the number of token positions currently held in the key/value cache.
    #[must_use]
    pub const fn cached_tokens(&self) -> usize {
        self.position
    }

    /// Runs one token through the decoder at the current cache position and returns full-vocabulary
    /// next-token logits. Call [`Self::reset_cache`] to start a new sequence.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidInput`] if `token` is outside the vocabulary.
    pub fn forward_token(&mut self, token: u32) -> Result<Vec<f32>, ComputeError> {
        let vocab_size = u64::try_from(self.config.vocab_size).unwrap_or(u64::MAX);
        if u64::from(token) >= vocab_size {
            return Err(ComputeError::InvalidInput(format!(
                "token {token} out of range for vocab_size {}",
                self.config.vocab_size
            )));
        }
        let hidden = self.embed.row(token as usize);
        Ok(self.forward_hidden_inner(hidden))
    }

    /// Runs one arbitrary hidden-state vector (for example an audio embedding) through the
    /// decoder at the current cache position and returns full-vocabulary next-token logits.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidInput`] if `hidden.len()` does not match `hidden_size`.
    pub(crate) fn forward_hidden(&mut self, hidden: Vec<f32>) -> Result<Vec<f32>, ComputeError> {
        if hidden.len() != self.config.hidden_size {
            return Err(ComputeError::InvalidInput(format!(
                "hidden vector length {} does not match hidden_size {}",
                hidden.len(),
                self.config.hidden_size
            )));
        }
        Ok(self.forward_hidden_inner(hidden))
    }

    #[allow(clippy::too_many_lines)]
    fn forward_hidden_inner(&mut self, mut hidden: Vec<f32>) -> Vec<f32> {
        let position = self.position;
        let eps = self.config.rms_norm_eps;
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let head_dim = self.head_dim;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let normed = rms_norm(&hidden, &layer.input_norm, eps);
            let mut q = layer.q_proj.matvec(&normed);
            if let Some(lora) = &layer.lora.q {
                lora.apply(&normed, &mut q);
            }
            if let Some(weight) = &layer.q_norm {
                apply_head_rms_norm(&mut q, n_heads, head_dim, weight, eps);
            }
            apply_rope(&mut q, n_heads, head_dim, &self.rope_freqs, position);

            let mut k = layer.k_proj.matvec(&normed);
            if let Some(lora) = &layer.lora.k {
                lora.apply(&normed, &mut k);
            }
            if let Some(weight) = &layer.k_norm {
                apply_head_rms_norm(&mut k, n_kv, head_dim, weight, eps);
            }
            apply_rope(&mut k, n_kv, head_dim, &self.rope_freqs, position);

            let mut v = layer.v_proj.matvec(&normed);
            if let Some(lora) = &layer.lora.v {
                lora.apply(&normed, &mut v);
            }

            self.keys[layer_idx].extend_from_slice(&k);
            self.values[layer_idx].extend_from_slice(&v);
            let attn =
                self.attention_step(&q, &self.keys[layer_idx], &self.values[layer_idx], position);
            let mut delta = layer.o_proj.matvec(&attn);
            if let Some(lora) = &layer.lora.o {
                lora.apply(&attn, &mut delta);
            }
            for (hidden_i, &d_i) in hidden.iter_mut().zip(&delta) {
                *hidden_i += d_i;
            }

            let normed = rms_norm(&hidden, &layer.post_norm, eps);
            let mut gate = layer.gate_proj.matvec(&normed);
            if let Some(lora) = &layer.lora.gate {
                lora.apply(&normed, &mut gate);
            }
            let mut up = layer.up_proj.matvec(&normed);
            if let Some(lora) = &layer.lora.up {
                lora.apply(&normed, &mut up);
            }
            let mut mlp = Vec::with_capacity(gate.len());
            for (&g, &u) in gate.iter().zip(&up) {
                let silu = g / (1.0 + (-g).exp());
                mlp.push(silu * u);
            }
            let mut down = layer.down_proj.matvec(&mlp);
            if let Some(lora) = &layer.lora.down {
                lora.apply(&mlp, &mut down);
            }
            for (hidden_i, &d_i) in hidden.iter_mut().zip(&down) {
                *hidden_i += d_i;
            }
        }

        self.position += 1;
        let normed = rms_norm(&hidden, &self.final_norm, eps);
        self.lm_head.matvec(&normed)
    }

    /// Resets the cache, prefills `prompt_tokens`, and returns the next-token logits after the
    /// final prompt token.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidInput`] if `prompt_tokens` is empty or has an invalid token.
    pub fn prefill(&mut self, prompt_tokens: &[u32]) -> Result<Vec<f32>, ComputeError> {
        if prompt_tokens.is_empty() {
            return Err(ComputeError::InvalidInput(
                "prompt_tokens must not be empty".to_owned(),
            ));
        }
        self.reset_cache();
        let mut logits = Vec::new();
        for &token in prompt_tokens {
            logits = self.forward_token(token)?;
        }
        Ok(logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_step(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        position: usize,
    ) -> Vec<f32> {
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let head_dim = self.head_dim;
        let kv_dim = self.kv_dim;
        let heads_per_kv = n_heads / n_kv;
        let scale = 1.0 / sqrt_f32(head_dim);
        let mut out = vec![0.0f32; self.q_dim];
        let mut scores = vec![0.0f32; position + 1];

        for h in 0..n_heads {
            let kvh = h / heads_per_kv;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            for (s, score_slot) in scores.iter_mut().enumerate() {
                let kh = &k_cache[s * kv_dim + kvh * head_dim..s * kv_dim + (kvh + 1) * head_dim];
                let mut dot = 0.0f32;
                for (&qv, &kv) in qh.iter().zip(kh) {
                    dot += qv * kv;
                }
                *score_slot = dot * scale;
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut denom = 0.0f32;
            for score in &mut scores {
                *score = (*score - max).exp();
                denom += *score;
            }
            let inv = 1.0 / denom;
            let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
            for (s, &w) in scores.iter().enumerate() {
                let weight = w * inv;
                let vh = &v_cache[s * kv_dim + kvh * head_dim..s * kv_dim + (kvh + 1) * head_dim];
                for (slot, &v) in out_head.iter_mut().zip(vh) {
                    *slot += v * weight;
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_lines)]
    fn from_safetensors(
        st: &SafeTensors<'_>,
        layers_lora: Option<Vec<LayerLora>>,
        config: ModelConfig,
    ) -> Result<Self, ComputeError> {
        validate_config(&config)?;
        let d = config.hidden_size;
        let head_dim = config.effective_head_dim();
        let q_dim = config
            .num_attention_heads
            .checked_mul(head_dim)
            .ok_or_else(|| ComputeError::Weights("q_dim overflow".to_owned()))?;
        let kv_dim = config
            .num_key_value_heads
            .checked_mul(head_dim)
            .ok_or_else(|| ComputeError::Weights("kv_dim overflow".to_owned()))?;
        let quant = config.effective_quant();
        let layer_bits = usize::try_from(quant.bits)
            .map_err(|_| ComputeError::Weights("quantization bits overflow".to_owned()))?;
        let layer_group = usize::try_from(quant.group_size)
            .map_err(|_| ComputeError::Weights("quantization group_size overflow".to_owned()))?;
        let embed_bits = usize::try_from(quant.embed_bits.unwrap_or(quant.bits))
            .map_err(|_| ComputeError::Weights("embed_bits overflow".to_owned()))?;
        let embed_group = usize::try_from(quant.embed_group_size.unwrap_or(quant.group_size))
            .map_err(|_| ComputeError::Weights("embed_group_size overflow".to_owned()))?;

        let embed = load_linear(
            st,
            "model.embed_tokens",
            config.vocab_size,
            d,
            embed_bits,
            embed_group,
        )?;
        let final_norm = load_norm(st, "model.norm.weight", d)?;
        let lm_head = if st.tensor("lm_head.weight").is_ok() {
            load_linear(st, "lm_head", config.vocab_size, d, embed_bits, embed_group)?
        } else if config.tie_word_embeddings == Some(false) {
            return Err(ComputeError::Weights(
                "config sets tie_word_embeddings=false but lm_head.weight is missing".to_owned(),
            ));
        } else {
            embed.clone()
        };

        let mut layers_lora = layers_lora;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let input_norm = load_norm(st, &format!("{p}.input_layernorm.weight"), d)?;
            let q_proj = load_linear(
                st,
                &format!("{p}.self_attn.q_proj"),
                q_dim,
                d,
                layer_bits,
                layer_group,
            )?;
            let k_proj = load_linear(
                st,
                &format!("{p}.self_attn.k_proj"),
                kv_dim,
                d,
                layer_bits,
                layer_group,
            )?;
            let v_proj = load_linear(
                st,
                &format!("{p}.self_attn.v_proj"),
                kv_dim,
                d,
                layer_bits,
                layer_group,
            )?;
            let o_proj = load_linear(
                st,
                &format!("{p}.self_attn.o_proj"),
                d,
                q_dim,
                layer_bits,
                layer_group,
            )?;
            let q_norm = load_optional_norm(st, &format!("{p}.self_attn.q_norm.weight"), head_dim)?;
            let k_norm = load_optional_norm(st, &format!("{p}.self_attn.k_norm.weight"), head_dim)?;
            let post_norm = load_norm(st, &format!("{p}.post_attention_layernorm.weight"), d)?;
            let gate_proj = load_linear(
                st,
                &format!("{p}.mlp.gate_proj"),
                config.intermediate_size,
                d,
                layer_bits,
                layer_group,
            )?;
            let up_proj = load_linear(
                st,
                &format!("{p}.mlp.up_proj"),
                config.intermediate_size,
                d,
                layer_bits,
                layer_group,
            )?;
            let down_proj = load_linear(
                st,
                &format!("{p}.mlp.down_proj"),
                d,
                config.intermediate_size,
                layer_bits,
                layer_group,
            )?;
            let lora = layers_lora
                .as_mut()
                .and_then(|adapters| adapters.get_mut(i))
                .map_or_else(LayerLora::none, |slot| {
                    std::mem::replace(slot, LayerLora::none())
                });
            layers.push(GeneratorLayer {
                input_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                post_norm,
                gate_proj,
                up_proj,
                down_proj,
                lora,
            });
        }

        let n_layers = config.num_hidden_layers;
        let rope_freqs = build_rope_freqs(&config, head_dim);
        Ok(Self {
            config,
            embed,
            final_norm,
            lm_head,
            layers,
            q_dim,
            kv_dim,
            head_dim,
            rope_freqs,
            keys: (0..n_layers).map(|_| Vec::new()).collect(),
            values: (0..n_layers).map(|_| Vec::new()).collect(),
            position: 0,
        })
    }
}

fn parse_lora_scale(dir: &Path) -> Result<f32, ComputeError> {
    let cfg_path = dir.join("rewrite_lora_config.json");
    if !cfg_path.is_file() {
        return Ok(1.0);
    }
    let cfg: LoraConfig = serde_json::from_slice(&fs::read(&cfg_path)?)?;
    if let Some(scale) = cfg.scale
        && scale.is_finite()
    {
        return Ok(scale);
    }
    if let (Some(alpha), Some(rank)) = (cfg.alpha, cfg.rank)
        && rank > 0.0
        && alpha.is_finite()
        && rank.is_finite()
    {
        return Ok(alpha / rank);
    }
    Ok(1.0)
}
