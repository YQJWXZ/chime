//! Portable pure-Rust `Qwen3-ASR` engine for non-Apple platforms.
//!
//! This is the CPU counterpart to the Metal 3.1 engine in `model.rs`: the same Whisper log-mel
//! frontend, Qwen3 tokenizer, `AuT` audio tower, and tied-embedding Qwen3 decoder, executed through
//! [`chime_compute_cpu::CpuQwen3Asr`]. Streaming previews currently decode the active PCM window
//! without the Metal acoustic-window cache; output semantics match the deterministic pipeline.

use std::{fs, path::Path, sync::Mutex};

use chime_compute_cpu::{
    AsrAudioConfig, AsrConfig, AsrQuantConfig, AsrTextConfig, ComputeError, CpuQwen3Asr,
    GreedyDecodeBias,
};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::{
    VoiceError,
    hotword_trie::{HotwordBiasTrie, HotwordTrieConfig, HotwordTrieState},
    mel::{WhisperMelExtractor, has_speech_energy, normalize_low_gain_speech_pcm},
    tokenizer::{ASR_TEXT_TAG, Qwen3Tokenizer, parse_asr_output},
};

struct HotwordTrieBias<'a> {
    trie: &'a HotwordBiasTrie,
    state: HotwordTrieState,
}

impl<'a> HotwordTrieBias<'a> {
    fn new(trie: &'a HotwordBiasTrie) -> Self {
        Self {
            trie,
            state: trie.new_state(),
        }
    }
}

impl GreedyDecodeBias for HotwordTrieBias<'_> {
    fn apply(&mut self, logits: &mut [f32]) {
        for (token, bonus) in self.trie.next_biases(&self.state) {
            if let Ok(idx) = usize::try_from(token)
                && let Some(slot) = logits.get_mut(idx)
            {
                *slot += bonus;
            }
        }
    }

    fn advance(&mut self, token: u32) {
        self.trie
            .advance(&mut self.state, i32::try_from(token).unwrap_or(i32::MAX));
    }
}

/// Per-utterance Pass-1 acoustic decoding confidence summary.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TranscriptConfidence {
    /// Chosen-token log-probabilities.
    pub token_logprobs: Vec<f32>,
    /// Mean log-probability.
    pub mean_logprob: f32,
    /// Minimum log-probability.
    pub min_logprob: f32,
    /// Number of measured tokens.
    pub token_count: usize,
}

impl TranscriptConfidence {
    /// Builds summary statistics from content-token log-probabilities.
    #[must_use]
    pub fn from_logprobs(token_logprobs: Vec<f32>) -> Self {
        let token_count = token_logprobs.len();
        if token_count == 0 {
            return Self::default();
        }
        let mut sum = 0.0_f64;
        let mut min_lp = f32::INFINITY;
        for &lp in &token_logprobs {
            sum += f64::from(lp);
            if lp < min_lp {
                min_lp = lp;
            }
        }
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let mean_logprob = (sum / (token_count as f64)) as f32;
        Self {
            token_logprobs,
            mean_logprob,
            min_logprob: if min_lp.is_finite() { min_lp } else { 0.0 },
            token_count,
        }
    }
}

/// Lock-free preview cancellation handle shared with the worker control path.
#[derive(Debug, Clone, Copy)]
pub struct PreviewCancel<'a> {
    generation: &'a std::sync::atomic::AtomicU64,
    expected: u64,
}

impl<'a> PreviewCancel<'a> {
    /// Captures the current control generation.
    #[must_use]
    pub const fn new(generation: &'a std::sync::atomic::AtomicU64, expected: u64) -> Self {
        Self {
            generation,
            expected,
        }
    }

    /// Returns `true` once a newer control frame invalidates this preview.
    #[must_use]
    pub fn is_cancelled(self) -> bool {
        self.generation.load(std::sync::atomic::Ordering::Acquire) != self.expected
    }
}

/// Quantization specification stored in `voice_config.json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceQuantConfig {
    /// Quantization mode (`"affine"`).
    pub mode: String,
    /// Affine group size (default `64`).
    pub group_size: i32,
    /// Audio tower linear bit width (`4`, `8`, or `16`).
    pub audio_bits: i32,
    /// Tied embedding bit width (`4`, `8`, or `16`).
    pub embed_bits: i32,
    /// Qwen3 decoder linear bit width (`4`, `8`, or `16`).
    pub decoder_bits: i32,
}

/// `AuT` audio encoder hyperparameters.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AudioTowerConfig {
    /// Mel bins (`128`).
    pub num_mel_bins: usize,
    /// Transformer hidden dim (`896`).
    pub d_model: usize,
    /// Conv2d hidden channels (`480`).
    pub downsample_hidden_size: usize,
    /// Encoder attention heads (`14`).
    pub encoder_attention_heads: usize,
    /// Encoder FFN intermediate width (`3584`).
    pub encoder_ffn_dim: usize,
    /// Encoder transformer layers (`18`).
    pub encoder_layers: usize,
    /// Maximum positional embedding length (`1500`).
    pub max_source_positions: usize,
    /// Base chunk half-window (`50`).
    pub n_window: usize,
    /// Inference block-attention window (`800` mel frames).
    pub n_window_infer: usize,
    /// Output projection dimension matching decoder hidden size.
    pub output_dim: usize,
}

/// Qwen3 text decoder hyperparameters.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextDecoderConfig {
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Hidden dimension.
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension.
    pub intermediate_size: usize,
    /// Number of decoder layers.
    pub num_hidden_layers: usize,
    /// Query attention heads.
    pub num_attention_heads: usize,
    /// Key/value attention heads.
    pub num_key_value_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f32,
    /// `RoPE` base theta.
    pub rope_theta: f32,
}

/// Top-level `voice_config.json` schema.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceModelConfig {
    /// Pack format identifier.
    pub format: String,
    /// Whether this pack supports native `mode: written`.
    #[serde(default)]
    pub supports_written_style: bool,
    /// Whether this pack supports two-pass `mode: deliver`.
    #[serde(default)]
    pub supports_deliver_mode: bool,
    /// Quantization config.
    pub quantization: VoiceQuantConfig,
    /// Stop token IDs.
    pub eos_token_ids: Vec<i32>,
    /// Audio encoder config.
    pub audio: AudioTowerConfig,
    /// Text decoder config.
    pub text: TextDecoderConfig,
}

impl VoiceModelConfig {
    fn to_asr_config(&self) -> AsrConfig {
        AsrConfig {
            format: self.format.clone(),
            supports_written_style: self.supports_written_style,
            supports_deliver_mode: self.supports_deliver_mode,
            quantization: AsrQuantConfig {
                mode: self.quantization.mode.clone(),
                group_size: self.quantization.group_size,
                audio_bits: self.quantization.audio_bits,
                embed_bits: self.quantization.embed_bits,
                decoder_bits: self.quantization.decoder_bits,
            },
            eos_token_ids: self.eos_token_ids.clone(),
            audio: AsrAudioConfig {
                num_mel_bins: self.audio.num_mel_bins,
                d_model: self.audio.d_model,
                downsample_hidden_size: self.audio.downsample_hidden_size,
                encoder_attention_heads: self.audio.encoder_attention_heads,
                encoder_ffn_dim: self.audio.encoder_ffn_dim,
                encoder_layers: self.audio.encoder_layers,
                max_source_positions: self.audio.max_source_positions,
                n_window: self.audio.n_window,
                n_window_infer: self.audio.n_window_infer,
                output_dim: self.audio.output_dim,
            },
            text: AsrTextConfig {
                vocab_size: self.text.vocab_size,
                hidden_size: self.text.hidden_size,
                intermediate_size: self.text.intermediate_size,
                num_hidden_layers: self.text.num_hidden_layers,
                num_attention_heads: self.text.num_attention_heads,
                num_key_value_heads: self.text.num_key_value_heads,
                head_dim: self.text.head_dim,
                rms_norm_eps: self.text.rms_norm_eps,
                rope_theta: self.text.rope_theta,
            },
        }
    }
}

/// Cross-preview streaming state. The portable backend decodes the full active PCM window on each
/// call, so this only records the latest final-pass confidence for API parity with Metal.
#[derive(Debug, Default)]
pub struct StreamCache {
    last_system_prompt: String,
    last_confidence: Option<TranscriptConfidence>,
}

impl StreamCache {
    /// Returns the most recent final-pass confidence summary.
    #[must_use]
    pub const fn last_confidence(&self) -> Option<&TranscriptConfidence> {
        self.last_confidence.as_ref()
    }

    /// Resets all cached preview state.
    pub fn reset(&mut self) {
        self.last_system_prompt.clear();
        self.last_confidence = None;
    }

    /// Resets acoustic cache state while preserving draft information.
    pub fn reset_audio_keep_draft(&mut self) {
        self.last_system_prompt.clear();
    }
}

/// Complete portable `Qwen3-ASR` engine (Mel + `AuT` encoder + Qwen3 decoder + tokenizer).
#[derive(Debug)]
pub struct Qwen3AsrEngine {
    cfg: VoiceModelConfig,
    mel: WhisperMelExtractor,
    tokenizer: Qwen3Tokenizer,
    asr: Mutex<CpuQwen3Asr>,
    model_version: String,
}

impl Qwen3AsrEngine {
    /// Loads a quantized Chime `Qwen3-ASR` voice pack directory for CPU inference.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if required files are missing, corrupted, or fail validation.
    pub fn load_from_dir(dir: &Path) -> Result<Self, VoiceError> {
        let cfg_path = dir.join("voice_config.json");
        let cfg_raw = fs::read_to_string(&cfg_path).map_err(|e| {
            VoiceError::InvalidPack(format!("cannot read {}: {e}", cfg_path.display()))
        })?;
        let cfg: VoiceModelConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| VoiceError::Parse(format!("invalid voice_config.json: {e}")))?;

        let st_path = dir.join("model.safetensors");
        if !st_path.is_file() {
            return Err(VoiceError::InvalidPack(format!(
                "missing {}",
                st_path.display()
            )));
        }
        let st_bytes = fs::read(&st_path).map_err(|e| {
            VoiceError::InvalidPack(format!("cannot read {}: {e}", st_path.display()))
        })?;
        let st = SafeTensors::deserialize(&st_bytes)
            .map_err(|e| VoiceError::InvalidPack(format!("invalid model.safetensors: {e}")))?;
        let asr = CpuQwen3Asr::load(&st, cfg.to_asr_config()).map_err(map_compute)?;

        let mel = WhisperMelExtractor::new()?;
        let tokenizer = Qwen3Tokenizer::from_dir(dir)?;
        let model_version = resolve_model_version(dir);
        Ok(Self {
            cfg,
            mel,
            tokenizer,
            asr: Mutex::new(asr),
            model_version,
        })
    }

    /// Returns `false` (portable CPU runtime, not Metal).
    #[must_use]
    pub const fn is_native_metal(&self) -> bool {
        false
    }

    /// Clears the decoder KV cache to release transient memory between idle periods.
    pub fn trim_memory(&self) {
        if let Ok(mut guard) = self.asr.lock() {
            guard.trim_memory();
        }
    }

    /// Returns `false` (no legacy EAGLE drafter).
    #[must_use]
    pub const fn has_eagle_drafter(&self) -> bool {
        false
    }

    /// Returns the loaded voice pack version stamp.
    #[must_use]
    pub fn model_version(&self) -> &str {
        &self.model_version
    }

    /// Returns the number of external `LoRA` adapters (currently always zero on CPU).
    #[must_use]
    pub const fn active_lora_count(&self) -> usize {
        0
    }

    /// Returns `true` when this voice pack natively supports `mode: written`.
    #[must_use]
    pub const fn supports_written_style(&self) -> bool {
        self.cfg.supports_written_style
    }

    /// Returns `true` when this voice pack natively supports two-pass `mode: deliver`.
    #[must_use]
    pub const fn supports_deliver_mode(&self) -> bool {
        self.cfg.supports_deliver_mode
    }

    /// Returns the loaded tokenizer.
    #[must_use]
    pub const fn tokenizer(&self) -> &Qwen3Tokenizer {
        &self.tokenizer
    }

    /// Performs a tiny encoder/decoder pass to warm CPU caches (best effort).
    pub fn warmup(&self) {
        let silence = vec![0.0_f32; 1_600];
        let (mel, feat_len, _) = self.mel.extract_f32_with_max(&silence);
        if feat_len == 0 {
            return;
        }
        if let Ok(guard) = self.asr.lock() {
            let _ = guard.encode_audio(&mel, feat_len);
        }
    }

    /// Transcribes `16 kHz` mono `f32` PCM into UTF-8 text.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Compute`] if inference fails.
    pub fn transcribe(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        max_tokens: usize,
    ) -> Result<String, VoiceError> {
        self.transcribe_with_hotwords(pcm_16k, system_prompt, &[], max_tokens)
    }

    /// Transcribes `16 kHz` mono `f32` PCM with optional decoding-time hotword trie logit biasing.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Compute`] if inference fails.
    pub fn transcribe_with_hotwords(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        hotword_terms: &[String],
        max_tokens: usize,
    ) -> Result<String, VoiceError> {
        self.transcribe_with_hotwords_cancellable(
            pcm_16k,
            system_prompt,
            hotword_terms,
            max_tokens,
            None,
            true,
        )?
        .ok_or_else(|| VoiceError::Compute("CPU ASR cancelled unexpectedly".to_owned()))
    }

    /// Cancellable variant of [`Self::transcribe_with_hotwords`].
    ///
    /// When `cancel` fires between encoder chunks, decoder audio chunks, or generated tokens this
    /// returns `Ok(None)` promptly, leaving the mutex and decoder cache reusable for the final
    /// decode. `allow_retry` controls whether the suspicious-output/prompt-echo retry runs.
    fn transcribe_with_hotwords_cancellable(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        hotword_terms: &[String],
        max_tokens: usize,
        cancel: Option<PreviewCancel<'_>>,
        allow_retry: bool,
    ) -> Result<Option<String>, VoiceError> {
        let is_cancelled = || cancel.is_some_and(PreviewCancel::is_cancelled);
        if !has_speech_energy(pcm_16k) {
            return Ok(Some(String::new()));
        }
        if is_cancelled() {
            return Ok(None);
        }
        let normalized_pcm = normalize_low_gain_speech_pcm(pcm_16k);
        let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let (prefix_ids, suffix_ids) = self.tokenizer.build_asr_prompt_parts(system_prompt);
        let (mel_f32, feat_len, _mel_max) = self.mel.extract_f32_with_max(&normalized_pcm);
        let hotword_trie = if hotword_terms.is_empty() {
            None
        } else {
            let trie = HotwordBiasTrie::build(
                hotword_terms,
                &self.tokenizer,
                HotwordTrieConfig::default(),
            );
            (!trie.is_empty()).then_some(trie)
        };
        let mut guard = self
            .asr
            .lock()
            .map_err(|_| VoiceError::Compute("CPU ASR mutex poisoned".to_owned()))?;
        let Some((audio_feats, audio_len)) = guard
            .encode_audio_cancellable(&mel_f32, feat_len, &is_cancelled)
            .map_err(map_compute)?
        else {
            return Ok(None);
        };
        let Some(mut out_ids) = self.decode_with_parts(
            &mut guard,
            &prefix_ids,
            &audio_feats,
            audio_len,
            &suffix_ids,
            max_tokens,
            hotword_trie.as_ref(),
            cancel,
        )?
        else {
            return Ok(None);
        };
        let raw_check = self.tokenizer.decode_raw(&out_ids);
        let (_, text_check) = parse_asr_output(&raw_check);
        if allow_retry
            && !system_prompt.is_empty()
            && (is_suspicious_asr_output(&out_ids, false, asr_tag_id, pcm_16k.len())
                || is_pass1_prompt_echo(&text_check, system_prompt))
        {
            let (empty_prefix, empty_suffix) = self.tokenizer.build_asr_prompt_parts("");
            let Some(retried) = self.decode_with_parts(
                &mut guard,
                &empty_prefix,
                &audio_feats,
                audio_len,
                &empty_suffix,
                max_tokens,
                None,
                cancel,
            )?
            else {
                return Ok(None);
            };
            out_ids = retried;
        }
        let raw = self.tokenizer.decode_raw(&out_ids);
        let (_, text) = parse_asr_output(&raw);
        Ok(Some(text))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_with_parts(
        &self,
        asr: &mut CpuQwen3Asr,
        prefix_ids: &[i32],
        audio_feats: &[f32],
        audio_len: usize,
        suffix_ids: &[i32],
        max_tokens: usize,
        hotword_trie: Option<&HotwordBiasTrie>,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<Option<Vec<i32>>, VoiceError> {
        let p_u32: Vec<u32> = prefix_ids
            .iter()
            .map(|&id| u32::try_from(id).unwrap_or(0))
            .collect();
        let s_u32: Vec<u32> = suffix_ids
            .iter()
            .map(|&id| u32::try_from(id).unwrap_or(0))
            .collect();
        let eos = self.eos_ids();
        let mut bias = hotword_trie.map(HotwordTrieBias::new);
        let is_cancelled = || cancel.is_some_and(PreviewCancel::is_cancelled);
        let Some(out) = asr
            .transcribe_greedy_with_bias_cancellable(
                &p_u32,
                audio_feats,
                audio_len,
                &s_u32,
                max_tokens,
                &eos,
                bias.as_mut().map(|b| b as &mut dyn GreedyDecodeBias),
                &is_cancelled,
            )
            .map_err(map_compute)?
        else {
            return Ok(None);
        };
        let mut i32_ids: Vec<i32> = out
            .into_iter()
            .map(|id| i32::try_from(id).unwrap_or(i32::MAX))
            .collect();
        // Trim trailing repetition loops to guard against greedy decoding degeneration.
        if let Some(trimmed) = detect_repetition_loop(&i32_ids) {
            i32_ids.truncate(trimmed);
        }
        Ok(Some(i32_ids))
    }

    fn eos_ids(&self) -> Vec<i32> {
        if self.cfg.eos_token_ids.is_empty() {
            vec![151_645, 151_643]
        } else {
            self.cfg.eos_token_ids.clone()
        }
    }

    /// Runs Pass-2 (`mode: deliver`) text-only delivery on the CPU decoder.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Compute`] if inference fails.
    pub fn deliver_text(
        &self,
        system_prompt: &str,
        user_text: &str,
        max_tokens: usize,
    ) -> Result<String, VoiceError> {
        self.deliver_text_inner(system_prompt, user_text, max_tokens)
    }

    /// Greedy reference baseline equivalent to [`Self::deliver_text`] on the CPU backend.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Compute`] if inference fails.
    pub fn deliver_text_greedy(
        &self,
        system_prompt: &str,
        user_text: &str,
        max_tokens: usize,
    ) -> Result<String, VoiceError> {
        self.deliver_text_inner(system_prompt, user_text, max_tokens)
    }

    fn deliver_text_inner(
        &self,
        system_prompt: &str,
        user_text: &str,
        max_tokens: usize,
    ) -> Result<String, VoiceError> {
        let trimmed = user_text.trim();
        if trimmed.is_empty() || max_tokens == 0 {
            return Ok(String::new());
        }
        let prompt_ids = self
            .tokenizer
            .build_chat_prompt_ids(system_prompt, user_text);
        let p_u32: Vec<u32> = prompt_ids
            .iter()
            .map(|&id| u32::try_from(id).unwrap_or(0))
            .collect();
        let eos = self.eos_ids();
        let mut guard = self
            .asr
            .lock()
            .map_err(|_| VoiceError::Compute("CPU ASR mutex poisoned".to_owned()))?;
        let out = guard
            .decode_text_greedy(&p_u32, max_tokens, &eos)
            .map_err(map_compute)?;
        let i32_ids: Vec<i32> = out
            .into_iter()
            .map(|id| i32::try_from(id).unwrap_or(i32::MAX))
            .collect();
        Ok(self.tokenizer.decode_raw(&i32_ids).trim().to_string())
    }

    /// Decodes the current active PCM window without cross-preview acoustic caching.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Compute`] if inference fails.
    pub fn transcribe_streaming(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        max_tokens: usize,
        cache: &mut StreamCache,
        is_final: bool,
    ) -> Result<String, VoiceError> {
        system_prompt.clone_into(&mut cache.last_system_prompt);
        if is_final {
            cache.last_confidence = Some(TranscriptConfidence::default());
        }
        self.transcribe(pcm_16k, system_prompt, max_tokens)
    }

    /// Cancellable streaming transcription.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Compute`] if inference fails.
    pub fn transcribe_streaming_cancellable(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        max_tokens: usize,
        cache: &mut StreamCache,
        is_final: bool,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<Option<String>, VoiceError> {
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(None);
        }
        self.transcribe_streaming_with_hotwords(
            pcm_16k,
            system_prompt,
            &[],
            max_tokens,
            cache,
            is_final,
            cancel,
        )
    }

    /// Cancellable streaming transcription with hotword/history terms accepted for API parity.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Compute`] if inference fails.
    #[allow(clippy::too_many_arguments)]
    pub fn transcribe_streaming_with_hotwords(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        hotword_terms: &[String],
        max_tokens: usize,
        cache: &mut StreamCache,
        is_final: bool,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<Option<String>, VoiceError> {
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(None);
        }
        system_prompt.clone_into(&mut cache.last_system_prompt);
        if is_final {
            cache.last_confidence = Some(TranscriptConfidence::default());
        }
        self.transcribe_with_hotwords_cancellable(
            pcm_16k,
            system_prompt,
            hotword_terms,
            max_tokens,
            cancel,
            is_final || cancel.is_none(),
        )
    }
}

fn map_compute(err: ComputeError) -> VoiceError {
    match err {
        ComputeError::Weights(msg) | ComputeError::InvalidInput(msg) => {
            VoiceError::InvalidPack(msg)
        }
        other => VoiceError::Compute(other.to_string()),
    }
}

fn resolve_model_version(dir: &Path) -> String {
    let manifest_path = dir.join("manifest.json");
    fs::read_to_string(&manifest_path)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| {
            v.get("model_version")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .or_else(|| {
                    let pid = v
                        .get("pack_id")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("qwen3-asr");
                    let sha8 = v
                        .get("files")
                        .and_then(serde_json::Value::as_array)
                        .and_then(|arr| {
                            arr.iter().find(|item| {
                                item.get("name").and_then(serde_json::Value::as_str)
                                    == Some("model.safetensors")
                            })
                        })
                        .and_then(|item| item.get("sha256").and_then(serde_json::Value::as_str))
                        .map_or("unknown", |s| &s[..s.len().min(8)]);
                    Some(format!("{pid}@{sha8}"))
                })
        })
        .unwrap_or_else(|| {
            dir.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_owned()
        })
}

fn is_suspicious_asr_output(
    out_ids: &[i32],
    hit_loop: bool,
    asr_tag_id: i32,
    pcm_len: usize,
) -> bool {
    if hit_loop {
        return true;
    }
    let text_tokens = out_ids
        .iter()
        .position(|&id| id == asr_tag_id)
        .map_or(out_ids.len(), |pos| out_ids.len().saturating_sub(pos + 1));
    let max_plausible = (pcm_len * 10 / 16_000).saturating_add(18);
    text_tokens > max_plausible
}

fn is_pass1_prompt_echo(transcript: &str, system_prompt: &str) -> bool {
    let t = transcript.trim();
    let p = system_prompt.trim();
    if t.is_empty() || p.is_empty() {
        return false;
    }
    let prompt_terms: Vec<String> = p
        .lines()
        .filter(|ln| {
            let l = ln.trim();
            !l.is_empty() && !l.starts_with("mode:") && !l.starts_with("prev:")
        })
        .flat_map(|ln| ln.split([',', '，', ';', '；']))
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if prompt_terms.len() < 2 {
        return false;
    }
    let t_clean = t
        .trim_end_matches(['.', '。', ',', '，', '!', '！', '?', '？'])
        .trim()
        .to_ascii_lowercase();
    let p_lower = p.to_ascii_lowercase();
    if t_clean.contains(',') || t_clean.contains('，') {
        if p_lower.contains(&t_clean) && t_clean.split([',', '，']).count() >= 2 {
            return true;
        }
        let t_parts: Vec<&str> = t_clean
            .split([',', '，'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if t_parts.len() >= 3 {
            let matched = t_parts
                .iter()
                .filter(|part| prompt_terms.iter().any(|pt| pt == *part))
                .count();
            if matched * 10 >= t_parts.len() * 6 {
                return true;
            }
        }
    }
    let mut cursor = 0usize;
    let mut ordered_hits = 0usize;
    let mut matched_chars = 0usize;
    for pt in &prompt_terms {
        if let Some(pos) = t_clean[cursor..].find(pt.as_str()) {
            ordered_hits += 1;
            matched_chars += pt.chars().filter(|c| c.is_alphanumeric()).count();
            cursor += pos + pt.len();
        }
    }
    let total_alnum = t_clean.chars().filter(|c| c.is_alphanumeric()).count();
    ordered_hits >= 3 && total_alnum > 0 && matched_chars * 100 >= total_alnum * 65
}

fn detect_repetition_loop(ids: &[i32]) -> Option<usize> {
    let n = ids.len();
    if n >= 8 && ids[n - 8..].iter().all(|&t| t == ids[n - 1]) {
        return Some(n - 7);
    }
    for period in 2..=8 {
        let span = period * 4;
        if n < span {
            continue;
        }
        let tail = &ids[n - period..n];
        if ids[n - period * 2..n - period] == *tail
            && ids[n - period * 3..n - period * 2] == *tail
            && ids[n - span..n - period * 3] == *tail
        {
            return Some(n - period * 3);
        }
    }
    None
}

#[cfg(test)]
pub(crate) mod tests {
    #![allow(
        clippy::cast_lossless,
        clippy::cast_precision_loss,
        clippy::expect_used,
        clippy::needless_pass_by_value,
        clippy::too_many_lines,
        clippy::unwrap_used
    )]

    use std::collections::HashMap;

    use safetensors::{Dtype, tensor::TensorView};
    use tempfile::tempdir;

    use super::{
        AudioTowerConfig, Qwen3AsrEngine, TextDecoderConfig, VoiceModelConfig, VoiceQuantConfig,
    };

    type RawTensors = HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

    fn insert(raw: &mut RawTensors, name: &str, shape: Vec<usize>, values: Vec<f32>) {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        raw.insert(name.to_owned(), (Dtype::F32, shape, bytes));
    }

    fn pattern(len: usize, mul: usize, add: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i * mul + add) % 13) as f32 - 6.0) * scale)
            .collect()
    }

    fn byte_unicode_table() -> Vec<(u32, char)> {
        let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
            .chain(0xA1..=0xAC)
            .chain(0xAE..=0xFF)
            .collect();
        let mut cs = bs.clone();
        let mut n = 0u32;
        for b in 0u32..=255 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        bs.into_iter()
            .zip(cs)
            .map(|(b, c)| (b, char::from_u32(c).unwrap_or('?')))
            .collect()
    }

    fn write_vocab(dir: &std::path::Path, vocab_size: usize) {
        let mut vocab = serde_json::Map::new();
        for (idx, &(_, ch)) in byte_unicode_table().iter().enumerate() {
            vocab.insert(ch.to_string(), serde_json::Value::from(idx));
        }
        for (offset, tok) in [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<|audio_pad|>",
            "<asr_text>",
        ]
        .iter()
        .enumerate()
        {
            let id = 256 + offset;
            assert!(id < vocab_size);
            vocab.insert((*tok).to_owned(), serde_json::Value::from(id));
        }
        std::fs::write(
            dir.join("vocab.json"),
            serde_json::to_string(&vocab).unwrap(),
        )
        .unwrap();
        std::fs::write(dir.join("merges.txt"), "#version: 0.2\n").unwrap();
    }

    pub(crate) fn write_tiny_pack(dir: &std::path::Path) {
        const VOCAB: usize = 264;
        write_vocab(dir, VOCAB);
        let cfg = VoiceModelConfig {
            format: "chime-qwen3-asr-mlx-v1".to_owned(),
            supports_written_style: false,
            supports_deliver_mode: false,
            quantization: VoiceQuantConfig {
                mode: "affine".to_owned(),
                group_size: 4,
                audio_bits: 16,
                embed_bits: 16,
                decoder_bits: 16,
            },
            eos_token_ids: vec![256],
            audio: AudioTowerConfig {
                num_mel_bins: 8,
                d_model: 8,
                downsample_hidden_size: 4,
                encoder_attention_heads: 2,
                encoder_ffn_dim: 16,
                encoder_layers: 1,
                max_source_positions: 32,
                n_window: 50,
                n_window_infer: 400,
                output_dim: 8,
            },
            text: TextDecoderConfig {
                vocab_size: VOCAB,
                hidden_size: 8,
                intermediate_size: 16,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: 4,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
            },
        };
        std::fs::write(
            dir.join("voice_config.json"),
            serde_json::to_string(&cfg).unwrap(),
        )
        .unwrap();

        let mut raw = RawTensors::new();
        let d = 8usize;
        let inter = 16usize;
        let c = 4usize;
        let a_d = 8usize;
        let a_ffn = 16usize;

        insert(
            &mut raw,
            "audio_tower.conv2d1.weight",
            vec![c, 3, 3, 1],
            pattern(c * 9, 7, 1, 0.03),
        );
        insert(
            &mut raw,
            "audio_tower.conv2d1.bias",
            vec![c],
            pattern(c, 3, 0, 0.02),
        );
        for (idx, in_ch) in [(2usize, c), (3usize, c)] {
            insert(
                &mut raw,
                &format!("audio_tower.conv2d{idx}.weight"),
                vec![c, 3, 3, in_ch],
                pattern(c * 9 * in_ch, idx + 3, idx, 0.01),
            );
            insert(
                &mut raw,
                &format!("audio_tower.conv2d{idx}.bias"),
                vec![c],
                pattern(c, 3, idx, 0.01),
            );
        }
        insert(
            &mut raw,
            "audio_tower.conv_out.weight",
            vec![a_d, c],
            pattern(a_d * c, 5, 2, 0.02),
        );
        let p = "audio_tower.layers.0";
        for (suffix, len, val) in [
            ("self_attn_layer_norm.weight", a_d, 1.0),
            ("self_attn_layer_norm.bias", a_d, 0.0),
            ("final_layer_norm.weight", a_d, 1.0),
            ("final_layer_norm.bias", a_d, 0.0),
        ] {
            insert(
                &mut raw,
                &format!("{p}.{suffix}"),
                vec![len],
                vec![val; len],
            );
        }
        for (name, rows, cols, mul) in [
            ("self_attn.q_proj", a_d, a_d, 3usize),
            ("self_attn.k_proj", a_d, a_d, 5usize),
            ("self_attn.v_proj", a_d, a_d, 7usize),
            ("self_attn.out_proj", a_d, a_d, 9usize),
        ] {
            insert(
                &mut raw,
                &format!("{p}.{name}.weight"),
                vec![rows, cols],
                pattern(rows * cols, mul, 1, 0.015),
            );
            insert(
                &mut raw,
                &format!("{p}.{name}.bias"),
                vec![rows],
                pattern(rows, mul, 2, 0.01),
            );
        }
        insert(
            &mut raw,
            &format!("{p}.fc1.weight"),
            vec![a_ffn, a_d],
            pattern(a_ffn * a_d, 11, 3, 0.01),
        );
        insert(
            &mut raw,
            &format!("{p}.fc1.bias"),
            vec![a_ffn],
            pattern(a_ffn, 13, 1, 0.01),
        );
        insert(
            &mut raw,
            &format!("{p}.fc2.weight"),
            vec![a_d, a_ffn],
            pattern(a_d * a_ffn, 15, 4, 0.01),
        );
        insert(
            &mut raw,
            &format!("{p}.fc2.bias"),
            vec![a_d],
            pattern(a_d, 17, 2, 0.01),
        );
        insert(
            &mut raw,
            "audio_tower.ln_post.weight",
            vec![a_d],
            vec![1.0; a_d],
        );
        insert(
            &mut raw,
            "audio_tower.ln_post.bias",
            vec![a_d],
            vec![0.0; a_d],
        );
        insert(
            &mut raw,
            "audio_tower.proj1.weight",
            vec![a_d, a_d],
            pattern(a_d * a_d, 19, 1, 0.015),
        );
        insert(
            &mut raw,
            "audio_tower.proj1.bias",
            vec![a_d],
            pattern(a_d, 21, 2, 0.01),
        );
        insert(
            &mut raw,
            "audio_tower.proj2.weight",
            vec![a_d, a_d],
            pattern(a_d * a_d, 23, 3, 0.015),
        );
        insert(
            &mut raw,
            "audio_tower.proj2.bias",
            vec![a_d],
            pattern(a_d, 25, 4, 0.01),
        );

        insert(
            &mut raw,
            "model.embed_tokens.weight",
            vec![VOCAB, d],
            pattern(VOCAB * d, 3, 5, 0.05),
        );
        insert(&mut raw, "model.norm.weight", vec![d], vec![1.0; d]);
        insert(
            &mut raw,
            "model.layers.0.input_layernorm.weight",
            vec![d],
            vec![1.0; d],
        );
        insert(
            &mut raw,
            "model.layers.0.post_attention_layernorm.weight",
            vec![d],
            vec![1.0; d],
        );
        insert(
            &mut raw,
            "model.layers.0.self_attn.q_norm.weight",
            vec![4],
            vec![1.0; 4],
        );
        insert(
            &mut raw,
            "model.layers.0.self_attn.k_norm.weight",
            vec![4],
            vec![1.0; 4],
        );
        for (name, rows, cols, mul) in [
            ("self_attn.q_proj", d, d, 3usize),
            ("self_attn.k_proj", 4usize, d, 5usize),
            ("self_attn.v_proj", 4usize, d, 7usize),
            ("self_attn.o_proj", d, d, 9usize),
            ("mlp.gate_proj", inter, d, 11usize),
            ("mlp.up_proj", inter, d, 13usize),
            ("mlp.down_proj", d, inter, 15usize),
        ] {
            insert(
                &mut raw,
                &format!("model.layers.0.{name}.weight"),
                vec![rows, cols],
                pattern(rows * cols, mul, 1, 0.02),
            );
        }
        let views: Vec<(&str, TensorView<'_>)> = raw
            .iter()
            .map(|(name, (dtype, shape, bytes))| {
                (
                    name.as_str(),
                    TensorView::new(*dtype, shape.clone(), bytes).unwrap(),
                )
            })
            .collect();
        std::fs::write(
            dir.join("model.safetensors"),
            safetensors::serialize(views, None).unwrap(),
        )
        .unwrap();
    }

    pub(crate) fn speech_like_pcm() -> Vec<f32> {
        (0..3_200).map(|i| (i as f32 * 0.11).sin() * 0.5).collect()
    }

    #[test]
    fn loads_tiny_pack_and_runs_transcribe_and_deliver() {
        let dir = tempdir().unwrap();
        write_tiny_pack(dir.path());
        let engine = Qwen3AsrEngine::load_from_dir(dir.path()).expect("load CPU engine");
        assert!(!engine.is_native_metal());
        assert_eq!(engine.active_lora_count(), 0);
        assert_eq!(
            engine.model_version(),
            dir.path().file_name().unwrap().to_str().unwrap()
        );
        assert!(!engine.has_eagle_drafter());
        assert_eq!(engine.transcribe(&vec![0.0; 3_200], "", 8).unwrap(), "");

        let pcm = speech_like_pcm();
        let first = engine.transcribe(&pcm, "联系人: 张三, 李四", 8).unwrap();
        let second = engine.transcribe(&pcm, "联系人: 张三, 李四", 8).unwrap();
        assert_eq!(first, second);

        let delivered = engine
            .deliver_text_greedy("mode: deliver", "测试一下", 4)
            .unwrap();
        assert_eq!(
            delivered,
            engine
                .deliver_text_greedy("mode: deliver", "测试一下", 4)
                .unwrap()
        );
        assert_eq!(
            engine
                .deliver_text_greedy("mode: deliver", "  ", 4)
                .unwrap(),
            ""
        );

        let mut cache = super::StreamCache::default();
        let streamed = engine
            .transcribe_streaming(&pcm, "", 8, &mut cache, true)
            .unwrap();
        assert_eq!(streamed, engine.transcribe(&pcm, "", 8).unwrap());
        assert!(cache.last_confidence().is_some());
        let hotword_terms = vec!["Qwen3-ASR".to_owned(), "张三".to_owned()];
        let hotw = engine
            .transcribe_with_hotwords(&pcm, "terms: 张三\nmemory: Qwen3-ASR", &hotword_terms, 8)
            .unwrap();
        assert_eq!(
            hotw,
            engine
                .transcribe_with_hotwords(&pcm, "terms: 张三\nmemory: Qwen3-ASR", &hotword_terms, 8)
                .unwrap()
        );
        engine.trim_memory();
    }
}
