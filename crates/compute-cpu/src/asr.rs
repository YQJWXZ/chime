//! Portable pure-Rust `Qwen3-ASR` audio encoder and greedy decoder.
//!
//! Mirrors the Metal `AuT` encoder (`conv2d1/2/3 + conv_out + pos_emb`, 18-layer windowed
//! `AudioTower`, `ln_post`, `proj1/proj2`) and injects audio feature frames directly into the
//! portable [`CpuQwen3Generator`] text decoder, exactly like the native Metal prefill path.

use chime_compute::ComputeError;
use chime_tensor::{ModelConfig, QuantConfig, load_tensor_f32};
use rayon::prelude::*;
use safetensors::SafeTensors;
use serde::Deserialize;

use crate::{CpuQwen3Generator, weights::LinearWeights};

/// Per-step logit bias hook for [`CpuQwen3Asr::transcribe_greedy_with_bias`].
///
/// `apply` mutates the decoder logits before greedy argmax; `advance` receives every emitted token
/// (excluding EOS) so stateful biases such as prefix tries can advance cleanly.
pub trait GreedyDecodeBias {
    /// Adds bounded biases to `logits` before the next greedy token selection.
    fn apply(&mut self, logits: &mut [f32]);
    /// Advances the bias state after `token` was emitted.
    fn advance(&mut self, token: u32);
}

/// Per-component quantization specification from `voice_config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct AsrQuantConfig {
    /// Quantization mode (`"affine"`).
    #[serde(default)]
    pub mode: String,
    /// Affine group size (`64`).
    pub group_size: i32,
    /// Audio tower linear bit width (`4`, `8`, or `16`).
    pub audio_bits: i32,
    /// Tied embedding bit width (`4`, `8`, or `16`).
    pub embed_bits: i32,
    /// Text decoder linear bit width (`4`, `8`, or `16`).
    pub decoder_bits: i32,
}

/// `AuT` audio encoder hyperparameters from `voice_config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct AsrAudioConfig {
    /// Log-mel bins (`128`).
    pub num_mel_bins: usize,
    /// Transformer hidden dimension (`896`).
    pub d_model: usize,
    /// Conv2d channel width (`480`).
    pub downsample_hidden_size: usize,
    /// Encoder attention heads (`14`).
    pub encoder_attention_heads: usize,
    /// Encoder FFN intermediate width (`3584`).
    pub encoder_ffn_dim: usize,
    /// Encoder transformer layers (`18`).
    pub encoder_layers: usize,
    /// Maximum sinusoidal position table length (`1500`).
    pub max_source_positions: usize,
    /// Chunk half-window (`50`; `chunk_size = 2 * n_window = 100`).
    pub n_window: usize,
    /// Block-attention window in mel frames (`800`).
    pub n_window_infer: usize,
    /// Output feature dimension matching the decoder hidden size (`1024`).
    pub output_dim: usize,
}

/// Qwen3 text decoder hyperparameters from `voice_config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct AsrTextConfig {
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Hidden size.
    pub hidden_size: usize,
    /// `SwiGLU` intermediate size.
    pub intermediate_size: usize,
    /// Decoder layers.
    pub num_hidden_layers: usize,
    /// Query attention heads.
    pub num_attention_heads: usize,
    /// Key/value attention heads.
    pub num_key_value_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f32,
    /// `RoPE` theta.
    pub rope_theta: f32,
}

/// Complete `voice_config.json` schema needed by the CPU ASR runtime.
#[derive(Debug, Clone, Deserialize)]
pub struct AsrConfig {
    /// Pack format identifier.
    #[serde(default)]
    pub format: String,
    /// Native `mode: written` conditioning support.
    #[serde(default)]
    pub supports_written_style: bool,
    /// Native two-pass `mode: deliver` support.
    #[serde(default)]
    pub supports_deliver_mode: bool,
    /// Quantization sections.
    pub quantization: AsrQuantConfig,
    /// Stop token IDs.
    #[serde(default)]
    pub eos_token_ids: Vec<i32>,
    /// Audio tower config.
    pub audio: AsrAudioConfig,
    /// Text decoder config.
    pub text: AsrTextConfig,
}

#[derive(Debug)]
struct LinearLayer {
    weights: LinearWeights,
    bias: Option<Vec<f32>>,
}

impl LinearLayer {
    fn load(
        st: &SafeTensors<'_>,
        prefix: &str,
        rows: usize,
        cols: usize,
        width: i32,
        group_size: usize,
        has_bias: bool,
    ) -> Result<Self, ComputeError> {
        let (weight_bits, group_size) = effective_bits(width, group_size, prefix)?;
        let weights = LinearWeights::load(st, prefix, rows, cols, weight_bits, group_size)?;
        let bias = if has_bias {
            Some(load_bias(st, &format!("{prefix}.bias"), rows)?)
        } else {
            None
        };
        Ok(Self { weights, bias })
    }

    fn load_dense_inferred(
        st: &SafeTensors<'_>,
        prefix: &str,
        has_bias: bool,
    ) -> Result<Self, ComputeError> {
        let weight_name = format!("{prefix}.weight");
        let view = st
            .tensor(&weight_name)
            .map_err(|e| ComputeError::Weights(format!("missing tensor `{weight_name}`: {e}")))?;
        let shape = view.shape();
        let rows = *shape
            .first()
            .ok_or_else(|| ComputeError::Weights(format!("`{weight_name}` has no rank")))?;
        let cols = shape
            .get(1..)
            .map_or(1usize, |dims| dims.iter().product::<usize>());
        let weights = LinearWeights::load(st, prefix, rows, cols, 8, 64)?;
        let bias = if has_bias {
            Some(load_bias(st, &format!("{prefix}.bias"), rows)?)
        } else {
            None
        };
        Ok(Self { weights, bias })
    }

    fn apply_batch(&self, x: &[f32], batch: usize) -> Vec<f32> {
        let rows = self.weights.rows();
        let mut y = self.weights.matmul_batched(x, batch);
        if let Some(bias) = &self.bias {
            for row in y.chunks_mut(rows) {
                for (slot, &b) in row.iter_mut().zip(bias) {
                    *slot += b;
                }
            }
        }
        y
    }

    fn apply_gelu_batch(&self, x: &[f32], batch: usize) -> Vec<f32> {
        let mut y = self.apply_batch(x, batch);
        for value in &mut y {
            *value = gelu_exact(*value);
        }
        y
    }
}

#[derive(Debug)]
struct Conv2d {
    out_ch: usize,
    in_ch: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
}

impl Conv2d {
    fn load(
        st: &SafeTensors<'_>,
        prefix: &str,
        out_ch: usize,
        in_ch: usize,
    ) -> Result<Self, ComputeError> {
        let weight_name = format!("{prefix}.weight");
        let (shape, weights) =
            load_tensor_f32(st, &weight_name).map_err(|e| ComputeError::Weights(e.to_string()))?;
        if shape.len() != 4
            || shape[0] != out_ch
            || shape[1] != 3
            || shape[2] != 3
            || shape[3] != in_ch
        {
            return Err(ComputeError::Weights(format!(
                "`{weight_name}` shape {shape:?} does not match OHWI [{out_ch}, 3, 3, {in_ch}]"
            )));
        }
        let bias = load_bias(st, &format!("{prefix}.bias"), out_ch)?;
        Ok(Self {
            out_ch,
            in_ch,
            weights,
            bias,
        })
    }

    /// Stride-2, padding-1, 3x3 convolution with bias and exact GELU. Input and output are NHWC.
    fn forward(&self, input: &[f32], h_in: usize, w_in: usize) -> (Vec<f32>, usize, usize) {
        let h_out = (h_in - 1) / 2 + 1;
        let w_out = (w_in - 1) / 2 + 1;
        let mut out = vec![0.0f32; h_out * w_out * self.out_ch];
        let col_len = 9 * self.in_ch;
        let parallel = h_out * w_out >= 4 && self.out_ch * col_len >= (1 << 15);

        let compute_pixel = |pixel: usize, out_pixel: &mut [f32], col: &mut [f32]| {
            let ho = pixel / w_out;
            let wo = pixel % w_out;
            col.fill(0.0);
            for kh in 0..3usize {
                let Some(hi) = window_index(ho * 2 + kh) else {
                    continue;
                };
                if hi >= h_in {
                    continue;
                }
                for kw in 0..3usize {
                    let Some(wi) = window_index(wo * 2 + kw) else {
                        continue;
                    };
                    if wi >= w_in {
                        continue;
                    }
                    let src = &input[(hi * w_in + wi) * self.in_ch..][..self.in_ch];
                    let dst = &mut col[(kh * 3 + kw) * self.in_ch..][..self.in_ch];
                    dst.copy_from_slice(src);
                }
            }
            for (o, slot) in out_pixel.iter_mut().enumerate() {
                let row = &self.weights[o * col_len..][..col_len];
                let sum = self.bias[o] + crate::simd::dot_dense(row, col);
                *slot = gelu_exact(sum);
            }
        };

        if parallel {
            out.par_chunks_mut(self.out_ch).enumerate().for_each_init(
                || vec![0.0f32; col_len],
                |col, (pixel, out_pixel)| {
                    compute_pixel(pixel, out_pixel, col);
                },
            );
        } else {
            let mut col = vec![0.0f32; col_len];
            for (pixel, out_pixel) in out.chunks_mut(self.out_ch).enumerate() {
                compute_pixel(pixel, out_pixel, &mut col);
            }
        }
        (out, h_out, w_out)
    }
}

#[derive(Debug)]
struct AudioLayer {
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    v_proj: LinearLayer,
    out_proj: LinearLayer,
    final_ln_w: Vec<f32>,
    final_ln_b: Vec<f32>,
    fc1: LinearLayer,
    fc2: LinearLayer,
}

#[derive(Debug)]
struct AudioTower {
    conv1: Conv2d,
    conv2: Conv2d,
    conv3: Conv2d,
    conv_out: LinearLayer,
    layers: Vec<AudioLayer>,
    ln_post_w: Vec<f32>,
    ln_post_b: Vec<f32>,
    proj1: LinearLayer,
    proj2: LinearLayer,
    pos_emb: Vec<f32>,
}

/// Portable `Qwen3-ASR` model: `AuT` audio encoder + tied-embedding Qwen3 text decoder.
#[derive(Debug)]
pub struct CpuQwen3Asr {
    cfg: AsrConfig,
    audio: AudioTower,
    decoder: CpuQwen3Generator,
}

impl CpuQwen3Asr {
    /// Loads the audio tower and text decoder from a parsed `model.safetensors` map.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError`] if config dimensions are invalid or any tensor is missing.
    #[allow(clippy::too_many_lines)]
    pub fn load(st: &SafeTensors<'_>, cfg: AsrConfig) -> Result<Self, ComputeError> {
        validate_config(&cfg)?;
        let group_size = usize::try_from(cfg.quantization.group_size).map_err(|_| {
            ComputeError::Weights("quantization group_size must be positive".into())
        })?;
        let q = &cfg.quantization;
        let a = &cfg.audio;
        let c_hid = a.downsample_hidden_size;
        let d_model = a.d_model;
        let ffn_dim = a.encoder_ffn_dim;

        let conv1 = Conv2d::load(st, "audio_tower.conv2d1", c_hid, 1)?;
        let conv2 = Conv2d::load(st, "audio_tower.conv2d2", c_hid, c_hid)?;
        let conv3 = Conv2d::load(st, "audio_tower.conv2d3", c_hid, c_hid)?;

        let freq_out = conv_out_dim(a.num_mel_bins);
        let conv_out_in = c_hid
            .checked_mul(freq_out)
            .ok_or_else(|| ComputeError::Weights("conv_out input width overflow".into()))?;
        let conv_out = LinearLayer::load(
            st,
            "audio_tower.conv_out",
            d_model,
            conv_out_in,
            q.audio_bits,
            group_size,
            false,
        )?;

        let mut layers = Vec::with_capacity(a.encoder_layers);
        for i in 0..a.encoder_layers {
            let p = format!("audio_tower.layers.{i}");
            let (attn_ln_w, attn_ln_b) =
                load_affine_norm(st, &format!("{p}.self_attn_layer_norm"), d_model)?;
            let q_proj = LinearLayer::load(
                st,
                &format!("{p}.self_attn.q_proj"),
                d_model,
                d_model,
                q.audio_bits,
                group_size,
                true,
            )?;
            let k_proj = LinearLayer::load(
                st,
                &format!("{p}.self_attn.k_proj"),
                d_model,
                d_model,
                q.audio_bits,
                group_size,
                true,
            )?;
            let v_proj = LinearLayer::load(
                st,
                &format!("{p}.self_attn.v_proj"),
                d_model,
                d_model,
                q.audio_bits,
                group_size,
                true,
            )?;
            let out_proj = LinearLayer::load(
                st,
                &format!("{p}.self_attn.out_proj"),
                d_model,
                d_model,
                q.audio_bits,
                group_size,
                true,
            )?;
            let (final_ln_w, final_ln_b) =
                load_affine_norm(st, &format!("{p}.final_layer_norm"), d_model)?;
            let fc1 = LinearLayer::load(
                st,
                &format!("{p}.fc1"),
                ffn_dim,
                d_model,
                q.audio_bits,
                group_size,
                true,
            )?;
            let fc2 = LinearLayer::load(
                st,
                &format!("{p}.fc2"),
                d_model,
                ffn_dim,
                q.audio_bits,
                group_size,
                true,
            )?;
            layers.push(AudioLayer {
                attn_ln_w,
                attn_ln_b,
                q_proj,
                k_proj,
                v_proj,
                out_proj,
                final_ln_w,
                final_ln_b,
                fc1,
                fc2,
            });
        }

        let (ln_post_w, ln_post_b) = load_affine_norm(st, "audio_tower.ln_post", d_model)?;
        let proj1 = LinearLayer::load_dense_inferred(st, "audio_tower.proj1", true)?;
        let proj2 = LinearLayer::load_dense_inferred(st, "audio_tower.proj2", true)?;
        let pos_emb = build_sinusoidal_pos_emb(a.max_source_positions, d_model);

        if proj1.weights.rows() != d_model
            || proj1.weights.cols() != d_model
            || proj2.weights.rows() != a.output_dim
            || proj2.weights.cols() != d_model
        {
            return Err(ComputeError::Weights(format!(
                "audio proj shapes ({}x{}, {}x{}) do not match d_model {d_model} / output_dim {}",
                proj1.weights.rows(),
                proj1.weights.cols(),
                proj2.weights.rows(),
                proj2.weights.cols(),
                a.output_dim
            )));
        }
        let audio = AudioTower {
            conv1,
            conv2,
            conv3,
            conv_out,
            layers,
            ln_post_w,
            ln_post_b,
            proj1,
            proj2,
            pos_emb,
        };

        let t = &cfg.text;
        let decoder_config = ModelConfig {
            vocab_size: t.vocab_size,
            hidden_size: t.hidden_size,
            intermediate_size: t.intermediate_size,
            num_hidden_layers: t.num_hidden_layers,
            num_attention_heads: t.num_attention_heads,
            num_key_value_heads: t.num_key_value_heads,
            head_dim: t.head_dim,
            rms_norm_eps: t.rms_norm_eps,
            rope_theta: t.rope_theta,
            snlm_log_z: None,
            tie_word_embeddings: Some(true),
            quantization: Some(QuantConfig {
                bits: default_bits(q.decoder_bits),
                group_size: u32::try_from(q.group_size).unwrap_or(64),
                embed_bits: Some(default_bits(q.embed_bits)),
                embed_group_size: Some(u32::try_from(q.group_size).unwrap_or(64)),
            }),
            quantization_config: None,
        };
        let decoder = CpuQwen3Generator::from_safetensors_no_lora(st, decoder_config)?;
        Ok(Self {
            cfg,
            audio,
            decoder,
        })
    }

    /// Returns the parsed configuration.
    #[must_use]
    pub const fn config(&self) -> &AsrConfig {
        &self.cfg
    }

    /// Clears the decoder KV cache, releasing transient key/value memory.
    pub fn trim_memory(&mut self) {
        self.decoder.reset_cache();
    }

    /// Encodes `[n_mels, feat_len]` row-major log-mel frames into `[seq_len, output_dim]` audio
    /// feature frames.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidInput`] when the mel buffer is empty or too small.
    pub fn encode_audio(
        &self,
        mel: &[f32],
        feat_len: usize,
    ) -> Result<(Vec<f32>, usize), ComputeError> {
        self.encode_audio_cancellable(mel, feat_len, &|| false)?
            .ok_or_else(|| ComputeError::InvalidInput("encode cancelled unexpectedly".to_owned()))
    }

    /// Encodes log-mel frames like [`Self::encode_audio`], returning `Ok(None)` as soon as
    /// `cancel` reports `true` (checked between CNN chunks and audio-transformer layers).
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidInput`] when the mel buffer is empty, too small, or `cancel`
    /// returned an error-shaped cancellation without a real cancellation handle.
    pub fn encode_audio_cancellable(
        &self,
        mel: &[f32],
        feat_len: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Option<(Vec<f32>, usize)>, ComputeError> {
        if feat_len == 0 {
            return Err(ComputeError::InvalidInput(
                "empty mel spectrogram".to_owned(),
            ));
        }
        let n_mels = self.cfg.audio.num_mel_bins;
        let needed = n_mels
            .checked_mul(feat_len)
            .ok_or_else(|| ComputeError::InvalidInput("mel buffer size overflow".into()))?;
        if mel.len() < needed {
            return Err(ComputeError::InvalidInput(format!(
                "mel buffer has {} values, need at least {needed}",
                mel.len()
            )));
        }
        let chunk_size = self.cfg.audio.n_window.saturating_mul(2).max(1);
        let num_chunks = feat_len.div_ceil(chunk_size);
        let w_in = if num_chunks > 1 { chunk_size } else { feat_len };
        let d_model = self.cfg.audio.d_model;
        let mut cnn_feats = Vec::new();
        for chunk_idx in 0..num_chunks {
            if cancel() {
                return Ok(None);
            }
            let t0 = chunk_idx * chunk_size;
            let clen = chunk_size.min(feat_len - t0);
            let chunk = self.run_cnn_chunk(mel, feat_len, t0, clen, w_in);
            let valid = asr_feat_out_len(clen);
            cnn_feats.extend_from_slice(&chunk[..valid * d_model]);
        }
        let seq_len = cnn_feats.len() / d_model;
        let Some(feats) = self.run_audio_transformer_cancellable(&cnn_feats, seq_len, cancel)
        else {
            return Ok(None);
        };
        Ok(Some((feats, seq_len)))
    }

    /// Runs greedy decoding over `prefix_ids + audio frames + suffix_ids` and returns generated
    /// token IDs (excluding EOS).
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidInput`] if the prompt is empty or dimensions mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn transcribe_greedy(
        &mut self,
        prefix_ids: &[u32],
        audio_feats: &[f32],
        audio_len: usize,
        suffix_ids: &[u32],
        max_tokens: usize,
        eos_ids: &[i32],
    ) -> Result<Vec<u32>, ComputeError> {
        self.transcribe_greedy_with_bias(
            prefix_ids,
            audio_feats,
            audio_len,
            suffix_ids,
            max_tokens,
            eos_ids,
            None,
        )
    }

    /// Greedy decoding with an optional per-token logit bias callback (for example a
    /// `HotwordBiasTrie` adapter supplied by callers).
    ///
    /// The callback's [`GreedyDecodeBias::apply`] runs on the full logit vector before `argmax`;
    /// [`GreedyDecodeBias::advance`] runs with every emitted token except EOS.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidInput`] if the prompt is empty or dimensions mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn transcribe_greedy_with_bias(
        &mut self,
        prefix_ids: &[u32],
        audio_feats: &[f32],
        audio_len: usize,
        suffix_ids: &[u32],
        max_tokens: usize,
        eos_ids: &[i32],
        bias: Option<&mut dyn GreedyDecodeBias>,
    ) -> Result<Vec<u32>, ComputeError> {
        self.transcribe_greedy_with_bias_cancellable(
            prefix_ids,
            audio_feats,
            audio_len,
            suffix_ids,
            max_tokens,
            eos_ids,
            bias,
            &|| false,
        )?
        .ok_or_else(|| ComputeError::InvalidInput("decode cancelled unexpectedly".to_owned()))
    }

    /// Cancellable greedy decoding with an optional per-token logit bias callback.
    ///
    /// Returns `Ok(None)` when `cancel` becomes `true` between prompt chunks, audio chunks, or
    /// generated tokens; this lets streaming previews abort promptly on key-up without waiting
    /// for a full CPU decode.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError::InvalidInput`] if the prompt is empty or dimensions mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn transcribe_greedy_with_bias_cancellable(
        &mut self,
        prefix_ids: &[u32],
        audio_feats: &[f32],
        audio_len: usize,
        suffix_ids: &[u32],
        max_tokens: usize,
        eos_ids: &[i32],
        mut bias: Option<&mut dyn GreedyDecodeBias>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<u32>>, ComputeError> {
        let hidden = self.cfg.text.hidden_size;
        let expected = audio_len
            .checked_mul(hidden)
            .ok_or_else(|| ComputeError::InvalidInput("audio feature size overflow".into()))?;
        if audio_feats.len() < expected {
            return Err(ComputeError::InvalidInput(format!(
                "audio features have {} values, need at least {expected}",
                audio_feats.len()
            )));
        }
        if prefix_ids.is_empty() && audio_len == 0 && suffix_ids.is_empty() {
            return Err(ComputeError::InvalidInput(
                "ASR prompt must not be empty".to_owned(),
            ));
        }
        self.decoder.reset_cache();
        let mut last_hidden: Option<Vec<f32>> = None;
        if cancel() {
            return Ok(None);
        }
        if !prefix_ids.is_empty() {
            last_hidden = Some(self.decoder.forward_tokens_hidden(prefix_ids)?);
        }
        if audio_len > 0 {
            const AUDIO_CHUNK_FRAMES: usize = 16;
            let audio = &audio_feats[..audio_len * hidden];
            for chunk in audio.chunks(AUDIO_CHUNK_FRAMES * hidden) {
                if cancel() {
                    return Ok(None);
                }
                let batch = chunk.len() / hidden;
                last_hidden = Some(self.decoder.forward_hidden_batch(chunk, batch)?);
            }
        }
        if !suffix_ids.is_empty() {
            if cancel() {
                return Ok(None);
            }
            last_hidden = Some(self.decoder.forward_tokens_hidden(suffix_ids)?);
        }
        let Some(last_hidden) = last_hidden else {
            return Err(ComputeError::InvalidInput(
                "ASR prompt produced no positions".to_owned(),
            ));
        };
        let mut logits = self.decoder.logits_from_hidden(&last_hidden);
        let mut out = Vec::new();
        for _ in 0..max_tokens {
            if cancel() {
                return Ok(None);
            }
            if let Some(cb) = bias.as_deref_mut() {
                cb.apply(&mut logits);
            }
            let token = argmax(&logits);
            if eos_ids
                .iter()
                .any(|&eos| eos >= 0 && eos.cast_unsigned() == token)
            {
                break;
            }
            out.push(token);
            if let Some(cb) = bias.as_deref_mut() {
                cb.advance(token);
            }
            if out.len() == max_tokens {
                break;
            }
            logits = self.decoder.forward_token(token)?;
        }
        Ok(Some(out))
    }

    /// Runs greedy decoding for a text-only prompt (for example Pass-2 `mode: deliver`).
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError`] if decoding fails.
    pub fn decode_text_greedy(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        eos_ids: &[i32],
    ) -> Result<Vec<u32>, ComputeError> {
        self.transcribe_greedy(&[], &[], 0, prompt_ids, max_tokens, eos_ids)
    }

    fn run_cnn_chunk(
        &self,
        mel: &[f32],
        feat_len: usize,
        t0: usize,
        clen: usize,
        w_in: usize,
    ) -> Vec<f32> {
        let a = &self.cfg.audio;
        let n_mels = a.num_mel_bins;
        let c_hid = a.downsample_hidden_size;
        let d_model = a.d_model;
        let mut packed = vec![0.0f32; n_mels * w_in];
        for f in 0..n_mels {
            let src = &mel[f * feat_len + t0..f * feat_len + t0 + clen];
            packed[f * w_in..f * w_in + clen].copy_from_slice(src);
        }
        let (c1, h1, w1) = self.audio.conv1.forward(&packed, n_mels, w_in);
        let (c2, h2, w2) = self.audio.conv2.forward(&c1, h1, w1);
        let (c3, h3, w3) = self.audio.conv3.forward(&c2, h2, w2);

        // [F=h3, T=w3, C=c_hid] -> [T, C*F]
        let f_count = h3;
        let c_total = c_hid * f_count;
        let mut reordered = vec![0.0f32; w3 * c_total];
        for t in 0..w3 {
            let dst_row = &mut reordered[t * c_total..(t + 1) * c_total];
            for c in 0..c_hid {
                for f in 0..f_count {
                    dst_row[c * f_count + f] = c3[(f * w3 + t) * c_hid + c];
                }
            }
        }
        let projected = self.audio.conv_out.apply_batch(&reordered, w3);
        let mut out = vec![0.0f32; w3 * d_model];
        for t in 0..w3 {
            let pos = &self.audio.pos_emb[t * d_model..(t + 1) * d_model];
            let dst = &mut out[t * d_model..(t + 1) * d_model];
            let proj = &projected[t * d_model..(t + 1) * d_model];
            for i in 0..d_model {
                dst[i] = proj[i] + pos[i];
            }
        }
        out
    }

    #[allow(clippy::many_single_char_names)]
    fn run_audio_transformer_cancellable(
        &self,
        cnn_feats: &[f32],
        seq_len: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Option<Vec<f32>> {
        let a = &self.cfg.audio;
        let d_model = a.d_model;
        let out_dim = a.output_dim;
        let n_heads = a.encoder_attention_heads;
        let head_dim = d_model / n_heads;
        let chunk_size = a.n_window.saturating_mul(2).max(1);
        let chunk_cnn = asr_feat_out_len(chunk_size);
        let chunks_per_win = (a.n_window_infer / chunk_size).max(1);
        let win_size = (chunk_cnn * chunks_per_win).max(1);
        let max_block = win_size.saturating_mul(4).max(1);
        let mut all_out = Vec::with_capacity(seq_len * out_dim);
        let mut frame_off = 0usize;
        while frame_off < seq_len {
            if cancel() {
                return None;
            }
            let s = (seq_len - frame_off).min(max_block);
            let mut h = cnn_feats[frame_off * d_model..(frame_off + s) * d_model].to_vec();
            for layer in &self.audio.layers {
                if cancel() {
                    return None;
                }
                let mut normed = vec![0.0f32; s * d_model];
                for m in 0..s {
                    let norm = layer_norm(
                        &h[m * d_model..(m + 1) * d_model],
                        &layer.attn_ln_w,
                        &layer.attn_ln_b,
                        1e-5,
                    );
                    normed[m * d_model..(m + 1) * d_model].copy_from_slice(&norm);
                }
                let q = layer.q_proj.apply_batch(&normed, s);
                let k = layer.k_proj.apply_batch(&normed, s);
                let v = layer.v_proj.apply_batch(&normed, s);
                let mut qkv = vec![0.0f32; s * d_model * 3];
                for m in 0..s {
                    let row = &mut qkv[m * 3 * d_model..(m + 1) * 3 * d_model];
                    let base = m * d_model;
                    row[..d_model].copy_from_slice(&q[base..base + d_model]);
                    row[d_model..2 * d_model].copy_from_slice(&k[base..base + d_model]);
                    row[2 * d_model..].copy_from_slice(&v[base..base + d_model]);
                }
                let attn = windowed_attention(&qkv, s, n_heads, head_dim, win_size);
                let mut delta = layer.out_proj.apply_batch(&attn, s);
                for (slot, d) in h.iter_mut().zip(&mut delta) {
                    *slot += *d;
                }
                let mut normed = vec![0.0f32; s * d_model];
                for m in 0..s {
                    let norm = layer_norm(
                        &h[m * d_model..(m + 1) * d_model],
                        &layer.final_ln_w,
                        &layer.final_ln_b,
                        1e-5,
                    );
                    normed[m * d_model..(m + 1) * d_model].copy_from_slice(&norm);
                }
                let ff = layer.fc1.apply_gelu_batch(&normed, s);
                let mut delta = layer.fc2.apply_batch(&ff, s);
                for (slot, d) in h.iter_mut().zip(&mut delta) {
                    *slot += *d;
                }
            }
            let mut normed = vec![0.0f32; s * d_model];
            for m in 0..s {
                let norm = layer_norm(
                    &h[m * d_model..(m + 1) * d_model],
                    &self.audio.ln_post_w,
                    &self.audio.ln_post_b,
                    1e-5,
                );
                normed[m * d_model..(m + 1) * d_model].copy_from_slice(&norm);
            }
            let p1 = self.audio.proj1.apply_gelu_batch(&normed, s);
            let p2 = self.audio.proj2.apply_batch(&p1, s);
            for m in 0..s {
                all_out.extend_from_slice(&p2[m * out_dim..(m + 1) * out_dim]);
            }
            frame_off += s;
        }
        Some(all_out)
    }
}

/// Loads `<prefix>.weight` and optional affine bias `<prefix>.weight`'s matching `.bias` for
/// LayerNorm-style tensors.
fn load_affine_norm(
    st: &SafeTensors<'_>,
    prefix: &str,
    dim: usize,
) -> Result<(Vec<f32>, Vec<f32>), ComputeError> {
    let (w_shape, w) = load_tensor_f32(st, &format!("{prefix}.weight"))
        .map_err(|e| ComputeError::Weights(e.to_string()))?;
    let (b_shape, b) = load_tensor_f32(st, &format!("{prefix}.bias"))
        .map_err(|e| ComputeError::Weights(e.to_string()))?;
    if w.len() != dim || b.len() != dim {
        return Err(ComputeError::Weights(format!(
            "`{prefix}` norm shapes {w_shape:?}/{b_shape:?} do not match dim {dim}"
        )));
    }
    Ok((w, b))
}

fn load_bias(st: &SafeTensors<'_>, name: &str, dim: usize) -> Result<Vec<f32>, ComputeError> {
    let (shape, data) =
        load_tensor_f32(st, name).map_err(|e| ComputeError::Weights(e.to_string()))?;
    if data.len() != dim {
        return Err(ComputeError::Weights(format!(
            "`{name}` shape {shape:?} has {} values, expected {dim}",
            data.len()
        )));
    }
    Ok(data)
}

/// Maps a component bit width to `(bits_for_loader, group_size)`; `16` means dense and the
/// loader ignores the quantization arguments for non-`U32` tensors.
fn effective_bits(
    bits: i32,
    group_size: usize,
    prefix: &str,
) -> Result<(usize, usize), ComputeError> {
    match bits {
        4 | 8 => Ok((usize::try_from(bits).unwrap_or(8), group_size)),
        16 => Ok((8, 64)),
        other => Err(ComputeError::Weights(format!(
            "`{prefix}` has unsupported quantization width {other} (expected 4, 8, or 16)"
        ))),
    }
}

const fn default_bits(bits: i32) -> u32 {
    if bits == 4 { 4 } else { 8 }
}

fn validate_config(cfg: &AsrConfig) -> Result<(), ComputeError> {
    let a = &cfg.audio;
    let t = &cfg.text;
    if a.num_mel_bins == 0
        || a.d_model == 0
        || a.downsample_hidden_size == 0
        || a.encoder_attention_heads == 0
        || a.encoder_ffn_dim == 0
        || a.encoder_layers == 0
        || a.output_dim == 0
        || t.vocab_size == 0
        || t.hidden_size == 0
        || t.intermediate_size == 0
        || t.num_hidden_layers == 0
        || t.num_attention_heads == 0
        || t.num_key_value_heads == 0
        || t.head_dim == 0
    {
        return Err(ComputeError::Weights(
            "ASR configuration contains zero dimensions".to_owned(),
        ));
    }
    if !a.d_model.is_multiple_of(a.encoder_attention_heads) {
        return Err(ComputeError::Weights(format!(
            "audio d_model {} is not divisible by heads {}",
            a.d_model, a.encoder_attention_heads
        )));
    }
    if a.output_dim != t.hidden_size {
        return Err(ComputeError::Weights(format!(
            "audio output_dim {} must equal text hidden_size {}",
            a.output_dim, t.hidden_size
        )));
    }
    if !t.num_attention_heads.is_multiple_of(t.num_key_value_heads) {
        return Err(ComputeError::Weights(
            "text query heads must be divisible by kv heads".to_owned(),
        ));
    }
    if let Err(err) = usize::try_from(cfg.quantization.group_size) {
        return Err(ComputeError::Weights(format!(
            "invalid quantization group_size: {err}"
        )));
    }
    if cfg.quantization.group_size <= 0 {
        return Err(ComputeError::Weights(
            "quantization group_size must be positive".to_owned(),
        ));
    }
    Ok(())
}

const fn conv_out_dim(input: usize) -> usize {
    let mut n = input;
    let mut i = 0;
    while i < 3 {
        n = (n - 1) / 2 + 1;
        i += 1;
    }
    n
}

fn asr_feat_out_len(input_len: usize) -> usize {
    if input_len == 0 {
        return 0;
    }
    let chunk_size = 100usize;
    let full = input_len / chunk_size;
    let leave = input_len % chunk_size;
    if leave == 0 {
        return full * conv_out_dim(chunk_size);
    }
    full * conv_out_dim(chunk_size) + conv_out_dim(leave)
}

fn build_sinusoidal_pos_emb(length: usize, channels: usize) -> Vec<f32> {
    let half = channels / 2;
    if half == 0 {
        return vec![0.0f32; length * channels];
    }
    #[allow(clippy::cast_precision_loss)]
    let log_inc = (10_000.0_f64).ln() / ((half - 1).max(1) as f64);
    let inv: Vec<f64> = (0..half)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            (-log_inc * (i as f64)).exp()
        })
        .collect();
    let mut out = vec![0.0f32; length * channels];
    for pos in 0..length {
        #[allow(clippy::cast_precision_loss)]
        let p = pos as f64;
        let row = pos * channels;
        for (i, &w) in inv.iter().enumerate() {
            let ang = p * w;
            #[allow(clippy::cast_possible_truncation)]
            {
                out[row + i] = ang.sin() as f32;
                out[row + half + i] = ang.cos() as f32;
            }
        }
    }
    out
}

fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    #[allow(clippy::cast_precision_loss)]
    let inv_n = 1.0f32 / (n as f32);
    let mean = x.iter().sum::<f32>() * inv_n;
    let var = x
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        * inv_n;
    let inv_std = 1.0 / (var + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| ((v - mean) * inv_std).mul_add(weight[i], bias[i]))
        .collect()
}

/// Abramowitz-Stegun `erf` approximation matching the Metal `gelu_exact` kernel.
#[allow(clippy::excessive_precision)]
fn gelu_exact(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf_abs = 1.0 - poly * (-z * z).exp();
    let erf_x = if x >= 0.0 { erf_abs } else { -erf_abs };
    0.5 * x * (1.0 + erf_x)
}

#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn windowed_attention(
    qkv: &[f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    win_size: usize,
) -> Vec<f32> {
    let d = n_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; seq_len * d];
    let mut scores = Vec::with_capacity(win_size);
    for m in 0..seq_len {
        let win_start = (m / win_size) * win_size;
        let win_end = (win_start + win_size).min(seq_len);
        let row = &qkv[m * 3 * d..(m + 1) * 3 * d];
        for h in 0..n_heads {
            let q = &row[h * head_dim..(h + 1) * head_dim];
            scores.clear();
            let mut max_score = f32::NEG_INFINITY;
            for j in win_start..win_end {
                let k = &qkv[j * 3 * d + d + h * head_dim..][..head_dim];
                let dot = q.iter().zip(k).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                if dot > max_score {
                    max_score = dot;
                }
                scores.push(dot);
            }
            let mut denom = 0.0f32;
            for score in &mut scores {
                *score = (*score - max_score).exp();
                denom += *score;
            }
            let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            let out_head = &mut out[m * d + h * head_dim..m * d + (h + 1) * head_dim];
            for (idx, j) in (win_start..win_end).enumerate() {
                let weight = scores[idx] * inv;
                let v = &qkv[j * 3 * d + 2 * d + h * head_dim..][..head_dim];
                for (slot, &v_i) in out_head.iter_mut().zip(v) {
                    *slot += weight * v_i;
                }
            }
        }
    }
    out
}

/// Maps `stride * out_pos + kernel_pos` to an input index after padding 1 (returns `None` for
/// the left/top padding position, where `out_pos == 0` and `kernel_pos == 0`).
const fn window_index(stride_pos_kernel: usize) -> Option<usize> {
    if stride_pos_kernel == 0 {
        None
    } else {
        Some(stride_pos_kernel - 1)
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best {
            best = v;
            best_idx = i;
        }
    }
    u32::try_from(best_idx).unwrap_or(u32::MAX)
}
