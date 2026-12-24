//! Portable pure-Rust Qwen3 causal decoder with incremental KV cache and optional MLX-style `LoRA`.

use std::{fs, path::Path};

use chime_compute::ComputeError;
use chime_tensor::{ModelConfig, load_tensor_f32};
use rayon::prelude::*;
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
    /// `lora_B` stored transposed as `[rank, out_dim]` for vectorized row axpy updates.
    b_t: Vec<f32>,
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
        let mut b_t = vec![0.0f32; rank * out_dim];
        for o in 0..out_dim {
            for r in 0..rank {
                b_t[r * out_dim + o] = b_data[o * rank + r];
            }
        }
        Ok(Some(Self {
            rank,
            in_dim,
            out_dim,
            scale,
            a: a_data,
            b_t,
        }))
    }

    fn apply(&self, x: &[f32], y: &mut [f32]) {
        let mut latent = [0.0f32; 64];
        let latent = if self.rank <= latent.len() {
            &mut latent[..self.rank]
        } else {
            return self.apply_slow(x, y);
        };
        for r in 0..self.rank {
            let row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            latent[r] = crate::simd::dot_dense(row, x);
        }
        for r in 0..self.rank {
            let row = &self.b_t[r * self.out_dim..(r + 1) * self.out_dim];
            crate::simd::axpy(&mut y[..self.out_dim], row, latent[r] * self.scale);
        }
    }

    fn apply_slow(&self, x: &[f32], y: &mut [f32]) {
        let mut latent = vec![0.0f32; self.rank];
        for r in 0..self.rank {
            let row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            latent[r] = crate::simd::dot_dense(row, x);
        }
        for r in 0..self.rank {
            let row = &self.b_t[r * self.out_dim..(r + 1) * self.out_dim];
            crate::simd::axpy(&mut y[..self.out_dim], row, latent[r] * self.scale);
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
    /// Token IDs whose post-prefill KV state is saved in `prefix_keys` / `prefix_values`.
    prefix_tokens: Vec<u32>,
    prefix_keys: Vec<Vec<f32>>,
    prefix_values: Vec<Vec<f32>>,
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
        let model_file = fs::File::open(&model_path)?;
        // SAFETY: the model file is opened read-only and the mapping stays alive for the entire
        // deserialization; all tensors are copied into owned buffers before this function returns.
        let model_mmap = unsafe { memmap2::Mmap::map(&model_file)? };
        let st = SafeTensors::deserialize(&model_mmap)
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

    /// Clears the incremental key/value cache, the saved prefix cache, and resets the decode
    /// position.
    pub fn reset_cache(&mut self) {
        for keys in &mut self.keys {
            keys.clear();
        }
        for values in &mut self.values {
            values.clear();
        }
        for keys in &mut self.prefix_keys {
            keys.clear();
        }
        for values in &mut self.prefix_values {
            values.clear();
        }
        self.prefix_tokens.clear();
        self.position = 0;
    }

    /// Clears all KV caches and releases their backing buffers (for idle/trim requests).
    pub fn release_cache(&mut self) {
        self.reset_cache();
        for keys in &mut self.keys {
            keys.shrink_to_fit();
        }
        for values in &mut self.values {
            values.shrink_to_fit();
        }
        for keys in &mut self.prefix_keys {
            keys.shrink_to_fit();
        }
        for values in &mut self.prefix_values {
            values.shrink_to_fit();
        }
        self.prefix_tokens.shrink_to_fit();
    }

    /// Returns the number of prompt tokens currently saved in the reusable prefix KV cache.
    #[must_use]
    pub const fn cached_prefix_tokens(&self) -> usize {
        self.prefix_tokens.len()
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
        self.validate_token(token)?;
        let hidden = self.embed.row(token as usize);
        Ok(self.forward_hidden_inner(hidden))
    }

    fn validate_token(&self, token: u32) -> Result<(), ComputeError> {
        let vocab_size = u64::try_from(self.config.vocab_size).unwrap_or(u64::MAX);
        if u64::from(token) >= vocab_size {
            return Err(ComputeError::InvalidInput(format!(
                "token {token} out of range for vocab_size {}",
                self.config.vocab_size
            )));
        }
        Ok(())
    }

    fn forward_hidden_inner(&mut self, hidden: Vec<f32>) -> Vec<f32> {
        let hidden = self.forward_hidden_body(hidden);
        self.position += 1;
        let normed = rms_norm(&hidden, &self.final_norm, self.config.rms_norm_eps);
        self.lm_head.matvec(&normed)
    }

    #[allow(clippy::too_many_lines)]
    fn forward_hidden_body(&mut self, mut hidden: Vec<f32>) -> Vec<f32> {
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

        hidden
    }

    /// Runs a chunk of already-embedded hidden vectors `[batch, hidden]` through every layer
    /// using batched linear projections while appending their keys/values to the incremental KV
    /// cache. Tokens within a chunk attend causally to the cached prefix and earlier chunk
    /// tokens. Returns the resulting hidden matrix `[batch, hidden]` without applying the final
    /// norm or vocabulary head.
    #[allow(clippy::too_many_lines)]
    fn forward_hidden_chunk(&mut self, mut hidden: Vec<f32>, batch: usize) -> Vec<f32> {
        let d = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let head_dim = self.head_dim;
        let kv_dim = self.kv_dim;
        let q_dim = self.q_dim;
        let base_pos = self.position;
        debug_assert_eq!(hidden.len(), batch * d);

        for layer_idx in 0..self.layers.len() {
            let layer = &self.layers[layer_idx];
            let mut normed = vec![0.0f32; batch * d];
            for b in 0..batch {
                let row = rms_norm(&hidden[b * d..(b + 1) * d], &layer.input_norm, eps);
                normed[b * d..(b + 1) * d].copy_from_slice(&row);
            }
            let mut q = layer.q_proj.matmul_batched(&normed, batch);
            if let Some(lora) = &layer.lora.q {
                for b in 0..batch {
                    lora.apply(
                        &normed[b * d..(b + 1) * d],
                        &mut q[b * q_dim..(b + 1) * q_dim],
                    );
                }
            }
            if let Some(weight) = &layer.q_norm {
                for b in 0..batch {
                    apply_head_rms_norm(
                        &mut q[b * q_dim..(b + 1) * q_dim],
                        n_heads,
                        head_dim,
                        weight,
                        eps,
                    );
                }
            }
            for b in 0..batch {
                apply_rope(
                    &mut q[b * q_dim..(b + 1) * q_dim],
                    n_heads,
                    head_dim,
                    &self.rope_freqs,
                    base_pos + b,
                );
            }

            let mut k = layer.k_proj.matmul_batched(&normed, batch);
            if let Some(lora) = &layer.lora.k {
                for b in 0..batch {
                    lora.apply(
                        &normed[b * d..(b + 1) * d],
                        &mut k[b * kv_dim..(b + 1) * kv_dim],
                    );
                }
            }
            if let Some(weight) = &layer.k_norm {
                for b in 0..batch {
                    apply_head_rms_norm(
                        &mut k[b * kv_dim..(b + 1) * kv_dim],
                        n_kv,
                        head_dim,
                        weight,
                        eps,
                    );
                }
            }
            for b in 0..batch {
                apply_rope(
                    &mut k[b * kv_dim..(b + 1) * kv_dim],
                    n_kv,
                    head_dim,
                    &self.rope_freqs,
                    base_pos + b,
                );
            }

            let mut v = layer.v_proj.matmul_batched(&normed, batch);
            if let Some(lora) = &layer.lora.v {
                for b in 0..batch {
                    lora.apply(
                        &normed[b * d..(b + 1) * d],
                        &mut v[b * kv_dim..(b + 1) * kv_dim],
                    );
                }
            }
            self.keys[layer_idx].extend_from_slice(&k);
            self.values[layer_idx].extend_from_slice(&v);

            let mut attn = vec![0.0f32; batch * q_dim];
            {
                let keys = &self.keys[layer_idx];
                let values = &self.values[layer_idx];
                let scale = 1.0 / sqrt_f32(head_dim);
                if batch == 1 {
                    let out = attention_at(
                        &q[..q_dim],
                        keys,
                        values,
                        base_pos + 1,
                        n_heads,
                        n_kv,
                        head_dim,
                        scale,
                    );
                    attn.copy_from_slice(&out);
                } else {
                    attn.par_chunks_mut(q_dim).enumerate().for_each(|(b, dst)| {
                        let out = attention_at(
                            &q[b * q_dim..(b + 1) * q_dim],
                            keys,
                            values,
                            base_pos + b + 1,
                            n_heads,
                            n_kv,
                            head_dim,
                            scale,
                        );
                        dst.copy_from_slice(&out);
                    });
                }
            }

            let mut delta = layer.o_proj.matmul_batched(&attn, batch);
            if let Some(lora) = &layer.lora.o {
                for b in 0..batch {
                    lora.apply(
                        &attn[b * q_dim..(b + 1) * q_dim],
                        &mut delta[b * d..(b + 1) * d],
                    );
                }
            }
            for (h, delta) in hidden.iter_mut().zip(&delta) {
                *h += *delta;
            }

            let mut normed = vec![0.0f32; batch * d];
            for b in 0..batch {
                let row = rms_norm(&hidden[b * d..(b + 1) * d], &layer.post_norm, eps);
                normed[b * d..(b + 1) * d].copy_from_slice(&row);
            }
            let inter = self.config.intermediate_size;
            let mut gate = layer.gate_proj.matmul_batched(&normed, batch);
            if let Some(lora) = &layer.lora.gate {
                for b in 0..batch {
                    lora.apply(
                        &normed[b * d..(b + 1) * d],
                        &mut gate[b * inter..(b + 1) * inter],
                    );
                }
            }
            let mut up = layer.up_proj.matmul_batched(&normed, batch);
            if let Some(lora) = &layer.lora.up {
                for b in 0..batch {
                    lora.apply(
                        &normed[b * d..(b + 1) * d],
                        &mut up[b * inter..(b + 1) * inter],
                    );
                }
            }
            let mut mlp = vec![0.0f32; batch * inter];
            mlp.par_iter_mut()
                .zip(&gate)
                .zip(&up)
                .for_each(|((slot, &g), &u)| {
                    let silu = g / (1.0 + (-g).exp());
                    *slot = silu * u;
                });
            let mut down = layer.down_proj.matmul_batched(&mlp, batch);
            if let Some(lora) = &layer.lora.down {
                for b in 0..batch {
                    lora.apply(
                        &mlp[b * inter..(b + 1) * inter],
                        &mut down[b * d..(b + 1) * d],
                    );
                }
            }
            for (h, d) in hidden.iter_mut().zip(&down) {
                *h += *d;
            }
        }

        self.position += batch;
        hidden
    }

    /// Appends a batch of precomputed hidden vectors (for example ASR audio frames) to the KV
    /// cache and returns the final hidden vector produced for the last batch element.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidInput`] if `hidden.len() != batch * hidden_size` or `batch`
    /// is zero.
    pub(crate) fn forward_hidden_batch(
        &mut self,
        hidden: &[f32],
        batch: usize,
    ) -> Result<Vec<f32>, ComputeError> {
        let d = self.config.hidden_size;
        if batch == 0 || hidden.len() != batch.saturating_mul(d) {
            return Err(ComputeError::InvalidInput(format!(
                "hidden batch length {} does not match batch {batch} * hidden_size {d}",
                hidden.len()
            )));
        }
        let out = self.forward_hidden_chunk(hidden.to_vec(), batch);
        Ok(out[(batch - 1) * d..batch * d].to_vec())
    }

    /// Runs token IDs through the decoder in chunks without applying the vocabulary head and
    /// returns the final hidden vector. The caller must reset the cache beforehand when starting
    /// a fresh sequence.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidInput`] if `tokens` is empty or any token is out of range.
    pub(crate) fn forward_tokens_hidden(
        &mut self,
        tokens: &[u32],
    ) -> Result<Vec<f32>, ComputeError> {
        const TOKEN_CHUNK: usize = 16;
        if tokens.is_empty() {
            return Err(ComputeError::InvalidInput(
                "tokens must not be empty".to_owned(),
            ));
        }
        for &token in tokens {
            self.validate_token(token)?;
        }
        let d = self.config.hidden_size;
        let mut last = Vec::new();
        for chunk in tokens.chunks(TOKEN_CHUNK) {
            let mut hidden = Vec::with_capacity(chunk.len() * d);
            for &token in chunk {
                hidden.extend_from_slice(&self.embed.row(token as usize));
            }
            let out = self.forward_hidden_chunk(hidden, chunk.len());
            last = out[(chunk.len() - 1) * d..chunk.len() * d].to_vec();
        }
        Ok(last)
    }

    /// Applies the final `RMSNorm` and vocabulary projection to one hidden vector.
    pub(crate) fn logits_from_hidden(&self, hidden: &[f32]) -> Vec<f32> {
        let normed = rms_norm(hidden, &self.final_norm, self.config.rms_norm_eps);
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
        for &token in prompt_tokens {
            self.validate_token(token)?;
        }
        self.reset_cache();
        let hidden = self.forward_tokens_hidden(prompt_tokens)?;
        Ok(self.logits_from_hidden(&hidden))
    }

    /// Prefills `prompt_tokens` while reusing the longest KV-cached prefix from the previous
    /// prompt, then saves the new prompt's KV state as the prefix cache for the next call.
    ///
    /// The final prompt token is always evaluated so next-token logits are available; all earlier
    /// matching token positions reuse saved keys/values. This is bit-equivalent to
    /// [`Self::prefill`] on a fresh cache (up to floating-point associativity across batch
    /// boundaries) and is intended for resident workers serving prompts with a shared system
    /// prefix.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidInput`] if `prompt_tokens` is empty or has an invalid token.
    pub fn prefill_reusing_prefix(
        &mut self,
        prompt_tokens: &[u32],
    ) -> Result<Vec<f32>, ComputeError> {
        if prompt_tokens.is_empty() {
            return Err(ComputeError::InvalidInput(
                "prompt_tokens must not be empty".to_owned(),
            ));
        }
        for &token in prompt_tokens {
            self.validate_token(token)?;
        }
        let lcp = self
            .prefix_tokens
            .iter()
            .zip(prompt_tokens)
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt_tokens.len().saturating_sub(1));
        for layer in 0..self.layers.len() {
            self.keys[layer].clear();
            self.keys[layer].extend_from_slice(&self.prefix_keys[layer][..lcp * self.kv_dim]);
            self.values[layer].clear();
            self.values[layer].extend_from_slice(&self.prefix_values[layer][..lcp * self.kv_dim]);
        }
        self.position = lcp;
        let hidden = self.forward_tokens_hidden(&prompt_tokens[lcp..])?;
        let logits = self.logits_from_hidden(&hidden);
        if self.prefix_tokens != prompt_tokens {
            self.prefix_tokens.clear();
            self.prefix_tokens.extend_from_slice(prompt_tokens);
            let used = prompt_tokens.len() * self.kv_dim;
            for (layer, prefix) in self.prefix_keys.iter_mut().enumerate() {
                prefix.clear();
                prefix.extend_from_slice(&self.keys[layer][..used]);
            }
            for (layer, prefix) in self.prefix_values.iter_mut().enumerate() {
                prefix.clear();
                prefix.extend_from_slice(&self.values[layer][..used]);
            }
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
        attention_at(
            q,
            k_cache,
            v_cache,
            position + 1,
            self.config.num_attention_heads,
            self.config.num_key_value_heads,
            self.head_dim,
            1.0 / sqrt_f32(self.head_dim),
        )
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
            prefix_tokens: Vec::new(),
            prefix_keys: (0..n_layers).map(|_| Vec::new()).collect(),
            prefix_values: (0..n_layers).map(|_| Vec::new()).collect(),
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

#[allow(clippy::too_many_arguments)]
fn attention_at(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_keys: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f32,
) -> Vec<f32> {
    let kv_dim = n_kv * head_dim;
    let heads_per_kv = n_heads / n_kv;
    let mut out = vec![0.0f32; n_heads * head_dim];
    let mut scores = vec![0.0f32; n_keys];
    for h in 0..n_heads {
        let kvh = h / heads_per_kv;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        for (s, score_slot) in scores.iter_mut().enumerate() {
            let kh = &k_cache[s * kv_dim + kvh * head_dim..s * kv_dim + (kvh + 1) * head_dim];
            *score_slot = crate::simd::dot_dense(qh, kh) * scale;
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
