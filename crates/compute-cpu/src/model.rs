//! Qwen3/Qwen2.5 CPU forward pass and candidate scoring over loaded reranker weights.

use std::{cell::RefCell, path::Path};

use chime_compute::{ComputeError, RerankBackend, RerankBackendKind, RerankRequest};
use chime_tensor::{CompactVocab, ModelConfig, load_tensor_f32};
use safetensors::SafeTensors;

use crate::weights::LinearWeights;

/// Incremental per-layer KV cache for the shared-prefix scoring fast path.
#[derive(Debug)]
struct PrefixCache {
    prefix_ids: Vec<u32>,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    len: usize,
    last_hidden: Vec<f32>,
}

impl PrefixCache {
    fn new(num_layers: usize) -> Self {
        Self {
            prefix_ids: Vec::new(),
            keys: (0..num_layers).map(|_| Vec::new()).collect(),
            values: (0..num_layers).map(|_| Vec::new()).collect(),
            len: 0,
            last_hidden: Vec::new(),
        }
    }

    fn truncate(&mut self, prefix_len: usize, kv_dim: usize) {
        let keep = prefix_len * kv_dim;
        for keys in &mut self.keys {
            keys.truncate(keep);
        }
        for values in &mut self.values {
            values.truncate(keep);
        }
        self.len = prefix_len;
    }
}

/// A loaded Qwen3/Qwen2.5 reranker model that runs inference entirely on the CPU.
#[derive(Debug)]
pub struct CpuRerankModel {
    config: ModelConfig,
    vocab: CompactVocab,
    embed: LinearWeights,
    final_norm: Vec<f32>,
    lm_head: Option<LinearWeights>,
    layers: Vec<LayerWeights>,
    q_dim: usize,
    kv_dim: usize,
    head_dim: usize,
    rope_freqs: Vec<f32>,
    prefix_cache: RefCell<PrefixCache>,
}

#[derive(Debug)]
struct LayerWeights {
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
}

impl CpuRerankModel {
    /// Loads a model bundle directory containing `config.json`, `vocab.json`, and
    /// `model.safetensors`.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError`] if any bundle file is missing, malformed, uses an unsupported
    /// architecture/quantization layout, or fails dimension validation.
    pub fn load_dir(dir: &Path) -> Result<Self, ComputeError> {
        let config: ModelConfig = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        let vocab_tokens: Vec<String> =
            serde_json::from_slice(&std::fs::read(dir.join("vocab.json"))?)?;
        if vocab_tokens.len() != config.vocab_size {
            return Err(ComputeError::Weights(format!(
                "vocab.json has {} entries but config.vocab_size is {}",
                vocab_tokens.len(),
                config.vocab_size
            )));
        }
        let vocab = CompactVocab::from_tokens(&vocab_tokens);
        let bytes = std::fs::read(dir.join("model.safetensors"))?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| ComputeError::Weights(format!("invalid model.safetensors: {e}")))?;
        Self::from_safetensors(&st, config, vocab)
    }

    /// Returns the parsed model configuration.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Returns the model's compact tokenizer vocabulary.
    #[must_use]
    pub const fn vocab(&self) -> &CompactVocab {
        &self.vocab
    }

    #[allow(clippy::too_many_lines)]
    fn from_safetensors(
        st: &SafeTensors<'_>,
        config: ModelConfig,
        vocab: CompactVocab,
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
            .map_err(|_| ComputeError::Weights("quantization embed_bits overflow".to_owned()))?;
        let embed_group = usize::try_from(quant.embed_group_size.unwrap_or(quant.group_size))
            .map_err(|_| {
                ComputeError::Weights("quantization embed_group_size overflow".to_owned())
            })?;

        let embed = load_linear(
            st,
            "model.embed_tokens",
            config.vocab_size,
            d,
            embed_bits,
            embed_group,
        )?;
        if embed.rows() != config.vocab_size {
            return Err(ComputeError::Weights(format!(
                "embedding has {} rows, expected vocab_size {}",
                embed.rows(),
                config.vocab_size
            )));
        }
        let lm_head = if st.tensor("lm_head.weight").is_ok() {
            Some(load_linear(
                st,
                "lm_head",
                config.vocab_size,
                d,
                embed_bits,
                embed_group,
            )?)
        } else {
            None
        };
        let final_norm = load_norm(st, "model.norm.weight", d)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let prefix = format!("model.layers.{i}");
            let attn = format!("{prefix}.self_attn");
            let mlp = format!("{prefix}.mlp");
            let input_norm = load_norm(st, &format!("{prefix}.input_layernorm.weight"), d)?;
            let q_proj = load_linear(
                st,
                &format!("{attn}.q_proj"),
                q_dim,
                d,
                layer_bits,
                layer_group,
            )?;
            let k_proj = load_linear(
                st,
                &format!("{attn}.k_proj"),
                kv_dim,
                d,
                layer_bits,
                layer_group,
            )?;
            let v_proj = load_linear(
                st,
                &format!("{attn}.v_proj"),
                kv_dim,
                d,
                layer_bits,
                layer_group,
            )?;
            let o_proj = load_linear(
                st,
                &format!("{attn}.o_proj"),
                d,
                q_dim,
                layer_bits,
                layer_group,
            )?;
            let q_norm = load_optional_norm(st, &format!("{attn}.q_norm.weight"), head_dim)?;
            let k_norm = load_optional_norm(st, &format!("{attn}.k_norm.weight"), head_dim)?;
            if q_norm.is_some() != k_norm.is_some() {
                return Err(ComputeError::Weights(format!(
                    "layer {i} must define both q_norm and k_norm, or neither"
                )));
            }
            let post_norm = load_norm(st, &format!("{prefix}.post_attention_layernorm.weight"), d)?;
            let gate_proj = load_linear(
                st,
                &format!("{mlp}.gate_proj"),
                config.intermediate_size,
                d,
                layer_bits,
                layer_group,
            )?;
            let up_proj = load_linear(
                st,
                &format!("{mlp}.up_proj"),
                config.intermediate_size,
                d,
                layer_bits,
                layer_group,
            )?;
            let down_proj = load_linear(
                st,
                &format!("{mlp}.down_proj"),
                d,
                config.intermediate_size,
                layer_bits,
                layer_group,
            )?;
            layers.push(LayerWeights {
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
            });
        }

        Ok(Self {
            q_dim,
            kv_dim,
            head_dim,
            rope_freqs: build_rope_freqs(&config, head_dim),
            prefix_cache: RefCell::new(PrefixCache::new(config.num_hidden_layers)),
            config,
            vocab,
            embed,
            final_norm,
            lm_head,
            layers,
        })
    }

    /// Runs the transformer over `token_ids` and returns final `RMSNorm` hidden states for every
    /// position (shape `[token_ids.len(), hidden_size]`).
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidInput`] if `token_ids` is empty or contains an out-of-range
    /// token ID.
    #[allow(clippy::too_many_lines, clippy::many_single_char_names)]
    pub fn forward_hidden_normed(&self, token_ids: &[u32]) -> Result<Vec<Vec<f32>>, ComputeError> {
        if token_ids.is_empty() {
            return Err(ComputeError::InvalidInput(
                "token_ids must not be empty".to_owned(),
            ));
        }
        for &token in token_ids {
            self.ensure_token(token)?;
        }

        let n = token_ids.len();
        let d = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let head_dim = self.head_dim;
        let q_dim = self.q_dim;
        let kv_dim = self.kv_dim;
        let heads_per_kv = n_heads / n_kv;

        let mut hidden: Vec<Vec<f32>> = token_ids
            .iter()
            .map(|&token| self.embed.row(token as usize))
            .collect();
        debug_assert_eq!(hidden[0].len(), d);

        for layer in &self.layers {
            let mut q_all = vec![0.0f32; n * q_dim];
            let mut k_all = vec![0.0f32; n * kv_dim];
            let mut v_all = vec![0.0f32; n * kv_dim];
            for t in 0..n {
                let normed = rms_norm(&hidden[t], &layer.input_norm, eps);
                let mut q = layer.q_proj.matvec(&normed);
                if let Some(weight) = &layer.q_norm {
                    apply_head_rms_norm(&mut q, n_heads, head_dim, weight, eps);
                }
                apply_rope(&mut q, n_heads, head_dim, &self.rope_freqs, t);
                q_all[t * q_dim..(t + 1) * q_dim].copy_from_slice(&q);

                let mut k = layer.k_proj.matvec(&normed);
                if let Some(weight) = &layer.k_norm {
                    apply_head_rms_norm(&mut k, n_kv, head_dim, weight, eps);
                }
                apply_rope(&mut k, n_kv, head_dim, &self.rope_freqs, t);
                k_all[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&k);

                let v = layer.v_proj.matvec(&normed);
                v_all[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&v);
            }

            let scale = 1.0 / sqrt_f32(head_dim);
            let mut attn_out = vec![0.0f32; n * q_dim];
            for t in 0..n {
                for h in 0..n_heads {
                    let kvh = h / heads_per_kv;
                    let qh = &q_all[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                    let mut scores = Vec::with_capacity(t + 1);
                    for s in 0..=t {
                        let kh =
                            &k_all[s * kv_dim + kvh * head_dim..s * kv_dim + (kvh + 1) * head_dim];
                        let mut dot = 0.0f32;
                        for (&q, &k) in qh.iter().zip(kh) {
                            dot += q * k;
                        }
                        scores.push(dot * scale);
                    }
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut denom = 0.0f32;
                    for score in &mut scores {
                        *score = (*score - max).exp();
                        denom += *score;
                    }
                    let inv = 1.0 / denom;
                    let mut out_head = vec![0.0f32; head_dim];
                    for (s, &w) in scores.iter().enumerate() {
                        let weight = w * inv;
                        let vh =
                            &v_all[s * kv_dim + kvh * head_dim..s * kv_dim + (kvh + 1) * head_dim];
                        for (slot, &v) in out_head.iter_mut().zip(vh) {
                            *slot += v * weight;
                        }
                    }
                    attn_out[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim]
                        .copy_from_slice(&out_head);
                }
            }

            for t in 0..n {
                let delta = layer.o_proj.matvec(&attn_out[t * q_dim..(t + 1) * q_dim]);
                for (hidden_i, &d_i) in hidden[t].iter_mut().zip(&delta) {
                    *hidden_i += d_i;
                }
                let normed = rms_norm(&hidden[t], &layer.post_norm, eps);
                let gate = layer.gate_proj.matvec(&normed);
                let up = layer.up_proj.matvec(&normed);
                let mut mlp = Vec::with_capacity(gate.len());
                for (&g, &u) in gate.iter().zip(&up) {
                    let silu = g / (1.0 + (-g).exp());
                    mlp.push(silu * u);
                }
                let down = layer.down_proj.matvec(&mlp);
                for (hidden_i, &d_i) in hidden[t].iter_mut().zip(&down) {
                    *hidden_i += d_i;
                }
            }
        }

        for h in &mut hidden {
            let normed = rms_norm(h, &self.final_norm, eps);
            h.copy_from_slice(&normed);
        }
        Ok(hidden)
    }

    /// Returns the next-token log probability of `next_token` given `context_ids`.
    ///
    /// For SNLM models (`snlm_log_z` set), this is the gather-only `h @ E[token] - log_z` score
    /// matching Metal's native path; otherwise it is a full log-softmax over the tied
    /// `embed_tokens` or untied `lm_head` projection.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidInput`] if any token is out of range or `context_ids` is
    /// empty.
    pub fn logprob_of_next_token(
        &self,
        context_ids: &[u32],
        next_token: u32,
    ) -> Result<f32, ComputeError> {
        self.ensure_token(next_token)?;
        let hidden = self.forward_hidden_normed(context_ids)?;
        let last = hidden.last().ok_or_else(|| {
            ComputeError::InvalidInput("context_ids must not be empty".to_owned())
        })?;
        self.token_logprob(last, next_token)
    }

    /// Runs one token through all decoder layers, appending its rotated K/V vectors to `cache` at
    /// `position`, and returns the un-normalized hidden state for that position.
    fn forward_token_with_cache(
        &self,
        token: u32,
        position: usize,
        cache: &mut PrefixCache,
    ) -> Vec<f32> {
        let eps = self.config.rms_norm_eps;
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let head_dim = self.head_dim;
        let mut hidden = self.embed.row(token as usize);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let normed = rms_norm(&hidden, &layer.input_norm, eps);
            let mut q = layer.q_proj.matvec(&normed);
            if let Some(weight) = &layer.q_norm {
                apply_head_rms_norm(&mut q, n_heads, head_dim, weight, eps);
            }
            apply_rope(&mut q, n_heads, head_dim, &self.rope_freqs, position);

            let mut k = layer.k_proj.matvec(&normed);
            if let Some(weight) = &layer.k_norm {
                apply_head_rms_norm(&mut k, n_kv, head_dim, weight, eps);
            }
            apply_rope(&mut k, n_kv, head_dim, &self.rope_freqs, position);
            let v = layer.v_proj.matvec(&normed);

            cache.keys[layer_idx].extend_from_slice(&k);
            cache.values[layer_idx].extend_from_slice(&v);
            let attn = self.attention_step(
                &q,
                &cache.keys[layer_idx],
                &cache.values[layer_idx],
                position,
            );
            let delta = layer.o_proj.matvec(&attn);
            for (hidden_i, &d_i) in hidden.iter_mut().zip(&delta) {
                *hidden_i += d_i;
            }

            let normed = rms_norm(&hidden, &layer.post_norm, eps);
            let gate = layer.gate_proj.matvec(&normed);
            let up = layer.up_proj.matvec(&normed);
            let mut mlp = Vec::with_capacity(gate.len());
            for (&g, &u) in gate.iter().zip(&up) {
                let silu = g / (1.0 + (-g).exp());
                mlp.push(silu * u);
            }
            let down = layer.down_proj.matvec(&mlp);
            for (hidden_i, &d_i) in hidden.iter_mut().zip(&down) {
                *hidden_i += d_i;
            }
        }
        hidden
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

    /// Ensures `prefix_cache` holds the exact prefix K/V state for `prefix_ids`, reusing it when
    /// consecutive scoring calls share the same left context.
    fn ensure_prefix_cache(&self, prefix_ids: &[u32]) {
        let kv_dim = self.kv_dim;
        let prefix_len = prefix_ids.len();
        let mut cache = self.prefix_cache.borrow_mut();
        if cache.prefix_ids == prefix_ids && !cache.last_hidden.is_empty() {
            cache.truncate(prefix_len, kv_dim);
            return;
        }

        cache.prefix_ids.clear();
        cache.prefix_ids.extend_from_slice(prefix_ids);
        for layer_cache in &mut cache.keys {
            layer_cache.clear();
        }
        for layer_cache in &mut cache.values {
            layer_cache.clear();
        }
        cache.len = 0;
        cache.last_hidden.clear();
        for (position, &token) in prefix_ids.iter().enumerate() {
            let raw = self.forward_token_with_cache(token, position, &mut cache);
            if position + 1 == prefix_len {
                cache.last_hidden = rms_norm(&raw, &self.final_norm, self.config.rms_norm_eps);
            }
        }
        cache.len = prefix_len;
    }

    fn score_one_cached(
        &self,
        cache: &mut PrefixCache,
        candidate: &[u32],
        closure_ids: &[u32],
        closure_weight: f32,
    ) -> Result<f32, ComputeError> {
        let eps = self.config.rms_norm_eps;
        let mut score = self.token_logprob(&cache.last_hidden, candidate[0])?;
        let mut last_normed = Vec::new();
        for (idx, &token) in candidate.iter().enumerate() {
            let position = cache.len;
            let raw = self.forward_token_with_cache(token, position, cache);
            cache.len += 1;
            let normed = rms_norm(&raw, &self.final_norm, eps);
            if idx + 1 < candidate.len() {
                score += self.token_logprob(&normed, candidate[idx + 1])?;
            }
            last_normed = normed;
        }
        if closure_weight > 0.0 && !closure_ids.is_empty() {
            let mut closure_probs = Vec::with_capacity(closure_ids.len());
            for &closure_token in closure_ids {
                closure_probs.push(self.token_logprob(&last_normed, closure_token)?);
            }
            let max = closure_probs
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = closure_probs.iter().map(|&p| (p - max).exp()).sum::<f32>();
            let logsumexp = max + sum.ln();
            score += closure_weight * logsumexp.clamp(-9.5, 0.0);
        }
        Ok(score)
    }

    /// Scores `candidate_ids` given a non-empty `prefix_ids` using the same token log-probability
    /// accumulation as Metal's `score_candidates_with_closure`.
    ///
    /// For each non-empty candidate `C` with prefix length `p`:
    /// - `score = log p(C[0] | prefix) + sum_{s=1..|C|} log p(C[s] | prefix + C[..=s])`
    /// - when `closure_weight > 0` and `closure_ids` is non-empty, adds `closure_weight *
    ///   clamp(logsumexp(log p(cl | prefix + C)), -9.5, 0.0)`.
    ///
    /// Empty candidates score `0.0` (matching the Metal backend's zero-length guard). Results are
    /// returned in the same order as `candidate_ids`.
    ///
    /// Prefix K/V state is computed once per unique prefix and reused across all candidates in the
    /// batch (and across consecutive calls with the same left context).
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidInput`] for empty prefix, out-of-range token IDs, or a
    /// non-finite closure weight/prefix problem.
    pub fn score_candidates_with_closure(
        &self,
        prefix_ids: &[u32],
        candidate_ids: &[Vec<u32>],
        closure_ids: &[u32],
        closure_weight: f32,
    ) -> Result<Vec<f32>, ComputeError> {
        if prefix_ids.is_empty() {
            return Err(ComputeError::InvalidInput(
                "prefix_ids must not be empty".to_owned(),
            ));
        }
        if !closure_weight.is_finite() {
            return Err(ComputeError::InvalidInput(format!(
                "closure_weight must be finite, got {closure_weight}"
            )));
        }
        for &token in prefix_ids {
            self.ensure_token(token)?;
        }
        for candidate in candidate_ids {
            for &token in candidate {
                self.ensure_token(token)?;
            }
        }
        if closure_weight > 0.0 {
            for &token in closure_ids {
                self.ensure_token(token)?;
            }
        }

        self.ensure_prefix_cache(prefix_ids);
        let prefix_len = prefix_ids.len();
        let kv_dim = self.kv_dim;
        let mut scores = Vec::with_capacity(candidate_ids.len());
        for candidate in candidate_ids {
            if candidate.is_empty() {
                scores.push(0.0);
                continue;
            }
            let mut cache = self.prefix_cache.borrow_mut();
            cache.truncate(prefix_len, kv_dim);
            let result = self.score_one_cached(&mut cache, candidate, closure_ids, closure_weight);
            cache.truncate(prefix_len, kv_dim);
            scores.push(result?);
        }
        Ok(scores)
    }

    /// Scores candidates without punctuation closure.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidInput`] for empty prefix or out-of-range token IDs.
    pub fn score_candidates(
        &self,
        prefix_ids: &[u32],
        candidate_ids: &[Vec<u32>],
    ) -> Result<Vec<f32>, ComputeError> {
        self.score_candidates_with_closure(prefix_ids, candidate_ids, &[], 0.0)
    }

    fn ensure_token(&self, token: u32) -> Result<(), ComputeError> {
        let idx = usize::try_from(token)
            .map_err(|_| ComputeError::InvalidInput(format!("invalid token id {token}")))?;
        if idx >= self.config.vocab_size {
            return Err(ComputeError::InvalidInput(format!(
                "token id {token} out of range for vocab size {}",
                self.config.vocab_size
            )));
        }
        Ok(())
    }

    fn token_logprob(&self, hidden: &[f32], token: u32) -> Result<f32, ComputeError> {
        let idx = token as usize;
        if let Some(log_z) = self.config.snlm_log_z {
            let dot = self.embed.dot_row(idx, hidden);
            return Ok(dot - log_z);
        }
        let logits = match &self.lm_head {
            Some(lm_head) => lm_head.matvec(hidden),
            None => self.embed.matvec(hidden),
        };
        if idx >= logits.len() {
            return Err(ComputeError::InvalidInput(format!(
                "token id {token} out of range for logits length {}",
                logits.len()
            )));
        }
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = logits.iter().map(|&l| (l - max).exp()).sum();
        Ok(logits[idx] - (max + sum.ln()))
    }
}

impl RerankBackend for CpuRerankModel {
    fn kind(&self) -> RerankBackendKind {
        RerankBackendKind::Cpu
    }

    fn score_candidates_with_closure(
        &mut self,
        request: &RerankRequest<'_>,
    ) -> Result<Vec<f32>, ComputeError> {
        Self::score_candidates_with_closure(
            self,
            request.prefix_ids,
            request.candidate_ids,
            request.closure_ids,
            request.closure_weight,
        )
    }
}

pub(crate) fn validate_config(config: &ModelConfig) -> Result<(), ComputeError> {
    if config.vocab_size == 0
        || config.hidden_size == 0
        || config.intermediate_size == 0
        || config.num_hidden_layers == 0
        || config.num_attention_heads == 0
        || config.num_key_value_heads == 0
    {
        return Err(ComputeError::Weights(
            "model config contains a zero dimension".to_owned(),
        ));
    }
    let head_dim = config.effective_head_dim();
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(ComputeError::Weights(format!(
            "head_dim {head_dim} must be a positive even number"
        )));
    }
    if !config
        .num_attention_heads
        .is_multiple_of(config.num_key_value_heads)
    {
        return Err(ComputeError::Weights(format!(
            "num_attention_heads {} must be divisible by num_key_value_heads {}",
            config.num_attention_heads, config.num_key_value_heads
        )));
    }
    if !config.rms_norm_eps.is_finite() || config.rms_norm_eps <= 0.0 {
        return Err(ComputeError::Weights(format!(
            "rms_norm_eps must be finite and positive, got {}",
            config.rms_norm_eps
        )));
    }
    if !config.rope_theta.is_finite() || config.rope_theta <= 0.0 {
        return Err(ComputeError::Weights(format!(
            "rope_theta must be finite and positive, got {}",
            config.rope_theta
        )));
    }
    if let Some(log_z) = config.snlm_log_z
        && !log_z.is_finite()
    {
        return Err(ComputeError::Weights(format!(
            "snlm_log_z must be finite, got {log_z}"
        )));
    }
    Ok(())
}

pub(crate) fn load_linear(
    st: &SafeTensors<'_>,
    prefix: &str,
    rows: usize,
    cols: usize,
    bits: usize,
    group_size: usize,
) -> Result<LinearWeights, ComputeError> {
    let bias_name = format!("{prefix}.bias");
    if st.tensor(&bias_name).is_ok() {
        return Err(ComputeError::Weights(format!(
            "`{prefix}` bias tensors are not supported"
        )));
    }
    LinearWeights::load(st, prefix, rows, cols, bits, group_size)
}

pub(crate) fn load_norm(
    st: &SafeTensors<'_>,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, ComputeError> {
    let (shape, data) =
        load_tensor_f32(st, name).map_err(|e| ComputeError::Weights(e.to_string()))?;
    if shape.as_slice() != [expected_len] || data.len() != expected_len {
        return Err(ComputeError::Weights(format!(
            "`{name}` shape {shape:?} does not match expected [{expected_len}]"
        )));
    }
    Ok(data)
}

pub(crate) fn load_optional_norm(
    st: &SafeTensors<'_>,
    name: &str,
    expected_len: usize,
) -> Result<Option<Vec<f32>>, ComputeError> {
    if st.tensor(name).is_err() {
        return Ok(None);
    }
    Ok(Some(load_norm(st, name, expected_len)?))
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn build_rope_freqs(config: &ModelConfig, head_dim: usize) -> Vec<f32> {
    let half = head_dim / 2;
    (0..half)
        .map(|i| {
            let exponent = 2.0 * (i as f32) / (head_dim as f32);
            config.rope_theta.powf(-exponent)
        })
        .collect()
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter().zip(weight).map(|(&v, &w)| v * inv * w).collect()
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn apply_rope(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    freqs: &[f32],
    pos: usize,
) {
    let half = head_dim / 2;
    let pos_f = pos as f32;
    for h in 0..n_heads {
        let base = h * head_dim;
        for (i, &freq) in freqs.iter().enumerate() {
            let angle = pos_f * freq;
            let (sin, cos) = angle.sin_cos();
            let x0 = vec[base + i];
            let x1 = vec[base + i + half];
            vec[base + i] = x0 * cos - x1 * sin;
            vec[base + i + half] = x1 * cos + x0 * sin;
        }
    }
}

pub(crate) fn apply_head_rms_norm(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) {
    for h in 0..n_heads {
        let start = h * head_dim;
        let normed = rms_norm(&vec[start..start + head_dim], weight, eps);
        vec[start..start + head_dim].copy_from_slice(&normed);
    }
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn sqrt_f32(value: usize) -> f32 {
    (value as f32).sqrt()
}
