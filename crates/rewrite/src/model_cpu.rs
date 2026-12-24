//! Portable pure-Rust Qwen3 Instruct causal generator for offline selected-text rewriting.
//!
//! This is the non-Apple-Silicon counterpart to the native Metal backend in `model.rs`. It shares
//! the same `ChatML` tokenizer, sampling contract, repetition guard, and voice-polish gates, and
//! executes the transformer on the CPU through [`chime_compute_cpu::CpuQwen3Generator`].

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    fs,
    path::Path,
    time::Instant,
};

use chime_compute_cpu::CpuQwen3Generator;
use chime_tensor::ByteLevelBpe;
use serde::{Deserialize, Serialize};

use crate::{
    RewriteError,
    prompt::{
        FollowUpTurn, build_qwen3_chatml_prompt, compute_max_tokens, has_repetition_loop,
        strip_conversational_wrapper,
    },
};

/// Default Qwen3 `<|endoftext|>` special token ID.
pub const DEFAULT_ENDOFTEXT_ID: u32 = 151_643;
/// Default Qwen3 `<|im_start|>` special token ID.
pub const DEFAULT_IM_START_ID: u32 = 151_644;
/// Default Qwen3 `<|im_end|>` special token ID.
pub const DEFAULT_IM_END_ID: u32 = 151_645;
/// Default Qwen3 ` thinking` special token ID.
pub const DEFAULT_THINK_START_ID: u32 = 151_667;
/// Default Qwen3 `</think>` special token ID.
pub const DEFAULT_THINK_END_ID: u32 = 151_668;

/// Deserializes either a single integer or an array of integers for `eos_token_id` in
/// `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosTokenIds {
    /// Single EOS token ID.
    Single(u32),
    /// Multiple EOS token IDs (e.g. `[151645, 151643]`).
    Multiple(Vec<u32>),
}

impl EosTokenIds {
    /// Returns all configured EOS token IDs.
    #[must_use]
    pub fn into_vec(self) -> Vec<u32> {
        match self {
            Self::Single(id) => vec![id],
            Self::Multiple(ids) => ids,
        }
    }
}

/// Optional quantization parameters parsed from `config.json` (`quantization` or
/// `quantization_config`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewriteQuantConfig {
    /// Quantization group size (typically `64` or `32`).
    pub group_size: i32,
    /// Quantization bit-width (`3`, `4`, `6`, or `8`).
    pub bits: i32,
    /// Optional bit-width override for `embed_tokens` / `lm_head`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_bits: Option<i32>,
    /// Optional group-size override for `embed_tokens` / `lm_head`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_group_size: Option<i32>,
}

/// Qwen3 Instruct model hyperparameters loaded from `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen3Config {
    /// Hidden dimension (`d_model`, e.g. `2048` for Qwen3-1.7B, `2560` for Qwen3-4B).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension.
    pub intermediate_size: usize,
    /// Number of decoder transformer layers.
    pub num_hidden_layers: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (GQA).
    pub num_key_value_heads: usize,
    /// Explicit per-head dimension (`128` on Qwen3-1.7B / Qwen3-4B).
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Vocabulary size (`151936` on Qwen3 Instruct).
    pub vocab_size: usize,
    /// `RMSNorm` epsilon (defaults to `1e-6`).
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// Rotary embedding base frequency (defaults to `1_000_000.0`).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Whether `lm_head` shares weights with `embed_tokens`.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Optional EOS token ID(s) declared in `config.json`.
    #[serde(default)]
    pub eos_token_id: Option<EosTokenIds>,
    /// Native `mlx-lm` affine quantization configuration.
    #[serde(default)]
    pub quantization: Option<RewriteQuantConfig>,
    /// Alternate `HuggingFace` / MLX quantization configuration field name.
    #[serde(default)]
    pub quantization_config: Option<RewriteQuantConfig>,
}

const fn default_rms_norm_eps() -> f32 {
    1e-6
}

const fn default_rope_theta() -> f32 {
    1_000_000.0
}

impl Qwen3Config {
    /// Returns the effective per-head dimension (`head_dim` if set and non-zero, otherwise
    /// `hidden_size / num_attention_heads`).
    #[must_use]
    pub const fn effective_head_dim(&self) -> usize {
        match self.head_dim {
            Some(hd) if hd > 0 => hd,
            _ if self.num_attention_heads > 0 => self.hidden_size / self.num_attention_heads,
            _ => 0,
        }
    }

    /// Returns the active quantization configuration (`quantization` taking precedence over
    /// `quantization_config`).
    #[must_use]
    pub const fn effective_quant(&self) -> Option<RewriteQuantConfig> {
        match self.quantization {
            Some(q) => Some(q),
            None => self.quantization_config,
        }
    }
}

/// Decoding and sampling parameters for [`Qwen3RewriteModel`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingConfig {
    /// Softmax sampling temperature (`0.0` = deterministic greedy argmax, default `0.2`).
    pub temperature: f32,
    /// Nucleus (`top-p`) cumulative probability mass threshold (default `0.9`).
    pub top_p: f32,
    /// Deterministic PRNG seed for reproducible non-greedy sampling.
    pub seed: u64,
    /// Optional hard token budget override; when `None`, uses [`compute_max_tokens`].
    pub max_tokens: Option<usize>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.2,
            top_p: 0.9,
            seed: 0x517c_c1b7_2722_0a95,
            max_tokens: None,
        }
    }
}

impl SamplingConfig {
    /// Deterministic greedy decoding configuration (`temperature = 0.0`).
    #[must_use]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            max_tokens: None,
        }
    }
}

/// Telemetry and text output produced by a completed rewrite generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RewriteGenerationResult {
    /// Raw decoded model text before conversational-wrapper stripping.
    pub raw_text: String,
    /// Cleaned rewritten text ready for preview and replacement.
    pub final_text: String,
    /// Total number of generated tokens (excluding stop token).
    pub tokens_generated: usize,
    /// Time to first emitted token in milliseconds.
    pub ttft_ms: u64,
    /// End-to-end generation time in milliseconds.
    pub total_ms: u64,
    /// `true` if generation was terminated early by the 4-gram repetition loop guard.
    pub stopped_by_repetition_guard: bool,
}

/// Pure-Rust Qwen3 Instruct tokenizer backed by [`chime_tensor::ByteLevelBpe`].
#[derive(Debug, Clone)]
pub struct RewriteTokenizer {
    bpe: ByteLevelBpe,
    special_tokens: Vec<(String, u32)>,
    special_ids: HashMap<u32, String>,
    eos_ids: HashSet<u32>,
}

impl RewriteTokenizer {
    /// Loads tokenizer tables from `model_dir`, supporting `vocab.json` + `merges.txt` (with
    /// optional `tokenizer_config.json`) as well as single-file `HuggingFace` `tokenizer.json`.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError::InvalidPack`] or [`RewriteError::Parse`] if tokenizer assets are
    /// missing or malformed.
    pub fn load_dir(model_dir: &Path, cfg: &Qwen3Config) -> Result<Self, RewriteError> {
        let mut special_map: HashMap<String, u32> = HashMap::new();
        let vocab_path = model_dir.join("vocab.json");
        let merges_path = model_dir.join("merges.txt");
        let tokenizer_json_path = model_dir.join("tokenizer.json");

        let bpe = if vocab_path.is_file() && merges_path.is_file() {
            ByteLevelBpe::from_dir(model_dir)?
        } else if tokenizer_json_path.is_file() {
            load_bpe_from_tokenizer_json(&tokenizer_json_path, &mut special_map)?
        } else {
            return Err(RewriteError::InvalidPack(format!(
                "missing tokenizer files in {} (expected vocab.json+merges.txt or tokenizer.json)",
                model_dir.display()
            )));
        };

        if vocab_path.is_file() && merges_path.is_file() && tokenizer_json_path.is_file() {
            let _ = ingest_added_tokens_from_tokenizer_json(&tokenizer_json_path, &mut special_map);
        }

        let tok_cfg_path = model_dir.join("tokenizer_config.json");
        if tok_cfg_path.is_file()
            && let Ok(raw) = fs::read_to_string(&tok_cfg_path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
            && let Some(added) = val
                .get("added_tokens_decoder")
                .and_then(serde_json::Value::as_object)
        {
            for (id_str, entry) in added {
                if let (Ok(id), Some(content)) = (
                    id_str.parse::<u32>(),
                    entry.get("content").and_then(serde_json::Value::as_str),
                ) {
                    special_map.insert(content.to_owned(), id);
                }
            }
        }

        for tok in [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            " thinking",
            "</think>",
        ] {
            if let Some(id) = bpe.raw_token_id(tok) {
                special_map.insert(tok.to_owned(), id);
            }
        }

        if cfg.vocab_size > DEFAULT_THINK_END_ID as usize {
            for &(tok, default_id) in &[
                ("<|endoftext|>", DEFAULT_ENDOFTEXT_ID),
                ("<|im_start|>", DEFAULT_IM_START_ID),
                ("<|im_end|>", DEFAULT_IM_END_ID),
                (" thinking", DEFAULT_THINK_START_ID),
                ("</think>", DEFAULT_THINK_END_ID),
            ] {
                special_map.entry(tok.to_owned()).or_insert(default_id);
            }
        }

        let mut special_ids: HashMap<u32, String> = HashMap::with_capacity(special_map.len());
        let mut special_tokens: Vec<(String, u32)> = Vec::with_capacity(special_map.len());
        for (tok, id) in special_map {
            if (id as usize) < cfg.vocab_size {
                special_ids.insert(id, tok.clone());
                special_tokens.push((tok, id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let mut eos_ids = HashSet::new();
        if let Some(eos) = cfg.eos_token_id.clone() {
            for id in eos.into_vec() {
                if (id as usize) < cfg.vocab_size {
                    eos_ids.insert(id);
                }
            }
        }
        for (tok, id) in &special_tokens {
            if tok == "<|im_end|>" || tok == "<|endoftext|>" {
                eos_ids.insert(*id);
            }
        }
        if eos_ids.is_empty() && cfg.vocab_size > DEFAULT_IM_END_ID as usize {
            eos_ids.insert(DEFAULT_IM_END_ID);
            eos_ids.insert(DEFAULT_ENDOFTEXT_ID);
        }

        Ok(Self {
            bpe,
            special_tokens,
            special_ids,
            eos_ids,
        })
    }

    /// Encodes a `ChatML` prompt string into `i32` token IDs, matching special tokens atomically
    /// and encoding regular text spans with Qwen3 byte-level BPE.
    #[must_use]
    pub fn encode_chatml(&self, prompt: &str) -> Vec<i32> {
        let mut ids = Vec::with_capacity(prompt.len() / 2 + 16);
        let mut cursor = 0usize;
        let bytes_len = prompt.len();

        while cursor < bytes_len {
            let mut next_match: Option<(usize, usize, u32)> = None;
            let rest = &prompt[cursor..];
            for (tok, id) in &self.special_tokens {
                if let Some(rel) = rest.find(tok.as_str()) {
                    let abs = cursor + rel;
                    let is_better = match next_match {
                        None => true,
                        Some((best_abs, best_len, _)) => {
                            abs < best_abs || (abs == best_abs && tok.len() > best_len)
                        }
                    };
                    if is_better {
                        next_match = Some((abs, tok.len(), *id));
                    }
                }
            }

            if let Some((match_pos, match_len, special_id)) = next_match {
                if match_pos > cursor {
                    ids.extend(self.bpe.encode_i32(&prompt[cursor..match_pos]));
                }
                if let Ok(sid) = i32::try_from(special_id) {
                    ids.push(sid);
                }
                cursor = match_pos + match_len;
            } else {
                ids.extend(self.bpe.encode_i32(&prompt[cursor..]));
                break;
            }
        }
        ids
    }

    /// Returns `true` if `token_id` is an EOS/stop token (`<|im_end|>`, `<|endoftext|>`, etc.).
    #[must_use]
    pub fn is_eos(&self, token_id: u32) -> bool {
        self.eos_ids.contains(&token_id)
    }

    /// Appends raw decoded bytes for a non-special token ID into `buf`.
    pub fn append_token_bytes(&self, token_id: u32, buf: &mut Vec<u8>) {
        if self.special_ids.contains_key(&token_id) {
            return;
        }
        buf.extend_from_slice(self.bpe.decode_id_bytes(token_id));
    }

    /// Decodes a sequence of generated token IDs into UTF-8 text, omitting special tokens.
    #[must_use]
    pub fn decode_tokens(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(tokens.len() * 3);
        for &tok in tokens {
            self.append_token_bytes(tok, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn load_bpe_from_tokenizer_json(
    path: &Path,
    special_map: &mut HashMap<String, u32>,
) -> Result<ByteLevelBpe, RewriteError> {
    let raw = fs::read_to_string(path)?;
    let root: serde_json::Value = serde_json::from_str(&raw)?;
    let model = root
        .get("model")
        .ok_or_else(|| RewriteError::Parse("tokenizer.json missing `model` object".into()))?;
    let vocab_obj = model
        .get("vocab")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| RewriteError::Parse("tokenizer.json missing `model.vocab`".into()))?;

    let mut token_to_id = HashMap::with_capacity(vocab_obj.len());
    for (tok, id_val) in vocab_obj {
        if let Some(id_u64) = id_val.as_u64()
            && let Ok(id_u32) = u32::try_from(id_u64)
        {
            token_to_id.insert(tok.clone(), id_u32);
        }
    }

    let mut merges_raw = String::new();
    if let Some(merges_arr) = model.get("merges").and_then(serde_json::Value::as_array) {
        merges_raw.reserve(merges_arr.len() * 12);
        for item in merges_arr {
            if let Some(line) = item.as_str() {
                merges_raw.push_str(line);
                merges_raw.push('\n');
            } else if let Some(pair) = item.as_array()
                && pair.len() == 2
                && let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
            {
                merges_raw.push_str(a);
                merges_raw.push(' ');
                merges_raw.push_str(b);
                merges_raw.push('\n');
            }
        }
    }

    extract_added_tokens(&root, special_map);
    Ok(ByteLevelBpe::from_parts(token_to_id, &merges_raw))
}

fn ingest_added_tokens_from_tokenizer_json(
    path: &Path,
    special_map: &mut HashMap<String, u32>,
) -> Result<(), RewriteError> {
    let raw = fs::read_to_string(path)?;
    let root: serde_json::Value = serde_json::from_str(&raw)?;
    extract_added_tokens(&root, special_map);
    Ok(())
}

fn extract_added_tokens(root: &serde_json::Value, special_map: &mut HashMap<String, u32>) {
    if let Some(added) = root
        .get("added_tokens")
        .and_then(serde_json::Value::as_array)
    {
        for entry in added {
            if let (Some(content), Some(id_u64)) = (
                entry.get("content").and_then(serde_json::Value::as_str),
                entry.get("id").and_then(serde_json::Value::as_u64),
            ) && let Ok(id_u32) = u32::try_from(id_u64)
            {
                special_map.insert(content.to_owned(), id_u32);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct LoraCapabilities(u8);

impl LoraCapabilities {
    const SELF_REPAIR_GATE: u8 = 1 << 0;
    const UNIFIED_POLISH: u8 = 1 << 1;
    const HISTORY_CONTEXT: u8 = 1 << 2;
    const KEEP_EARLY_EXIT: u8 = 1 << 3;
    const OPEN_HOMOPHONE_RESCUE: u8 = 1 << 4;
    const GENERAL_NUMERIC_ITN: u8 = 1 << 5;

    const fn from_config(cfg: &RewriteLoraConfig) -> Self {
        let mut bits = 0u8;
        if cfg.supports_self_repair_gate {
            bits |= Self::SELF_REPAIR_GATE;
        }
        if cfg.supports_unified_polish {
            bits |= Self::UNIFIED_POLISH;
        }
        if cfg.supports_history_context {
            bits |= Self::HISTORY_CONTEXT;
        }
        if cfg.supports_keep_early_exit {
            bits |= Self::KEEP_EARLY_EXIT;
        }
        if cfg.supports_open_homophone_rescue {
            bits |= Self::OPEN_HOMOPHONE_RESCUE;
        }
        if cfg.supports_general_numeric_itn {
            bits |= Self::GENERAL_NUMERIC_ITN;
        }
        Self(bits)
    }

    const fn has(self, flag: u8) -> bool {
        (self.0 & flag) != 0
    }
}

#[derive(Debug, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
struct RewriteLoraConfig {
    #[serde(default)]
    supports_self_repair_gate: bool,
    #[serde(default)]
    supports_unified_polish: bool,
    #[serde(default)]
    supports_history_context: bool,
    #[serde(default)]
    supports_keep_early_exit: bool,
    #[serde(default)]
    supports_open_homophone_rescue: bool,
    #[serde(default)]
    supports_general_numeric_itn: bool,
}

fn load_lora_capabilities(model_dir: &Path) -> Result<LoraCapabilities, RewriteError> {
    if !model_dir.join("rewrite_lora_config.json").is_file() {
        return Ok(LoraCapabilities::default());
    }
    let cfg_path = model_dir.join("rewrite_lora_config.json");
    let bytes = fs::read(&cfg_path).map_err(|e| {
        RewriteError::InvalidPack(format!("failed to read {}: {e}", cfg_path.display()))
    })?;
    let cfg: RewriteLoraConfig = serde_json::from_slice(&bytes)?;
    Ok(LoraCapabilities::from_config(&cfg))
}

/// Decision emitted by [`Qwen3RewriteModel::run_voice_self_repair_gate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceRepairDecision {
    /// No spoken self-correction detected (`KEEP` early-exit on token 0).
    Keep,
    /// Intra-utterance self-correction applied to the current utterance (`EDIT:<repaired>`).
    Edit(String),
    /// Cross-sentence self-correction amending the immediately preceding committed utterance
    /// (`REPLACE:<repaired_prev>`).
    ReplacePrev(String),
    /// Speaker asked to abort/discard the entire utterance (`CANCEL` early-exit on token 0).
    Cancel,
}

fn validate_repaired_span(reference: &str, candidate: &str) -> Option<String> {
    let cleaned = crate::prompt::strip_conversational_wrapper(reference, candidate.trim());
    let trimmed = cleaned.trim();
    let ref_chars = reference.trim().chars().count();
    let out_chars = trimmed.chars().count();
    if trimmed.is_empty()
        || ref_chars == 0
        || out_chars * 5 < ref_chars
        || out_chars * 100 > ref_chars * 145 + 24
    {
        return None;
    }
    Some(trimmed.to_string())
}

/// Pure-Rust CPU Qwen3 Instruct model for offline selected-text rewriting on non-Apple hosts.
#[derive(Debug)]
pub struct Qwen3RewriteModel {
    config: Qwen3Config,
    tokenizer: RewriteTokenizer,
    generator: RefCell<CpuQwen3Generator>,
    capabilities: LoraCapabilities,
}

impl Qwen3RewriteModel {
    /// Loads a Qwen3 Instruct model directory (`config.json`, tokenizer files,
    /// `model.safetensors`, and optional `rewrite_lora.safetensors` +
    /// `rewrite_lora_config.json`) for CPU inference.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] if configuration, tokenizer, or safetensors loading fails.
    pub fn load(model_dir: &Path) -> Result<Self, RewriteError> {
        let cfg_path = model_dir.join("config.json");
        let cfg_bytes = fs::read(&cfg_path).map_err(|e| {
            RewriteError::InvalidPack(format!("failed to read {}: {e}", cfg_path.display()))
        })?;
        let config: Qwen3Config = serde_json::from_slice(&cfg_bytes)?;
        if config.num_attention_heads == 0
            || config.num_key_value_heads == 0
            || config.num_hidden_layers == 0
            || config.vocab_size == 0
            || config.effective_head_dim() == 0
        {
            return Err(RewriteError::InvalidPack(
                "invalid Qwen3Config dimensions (zero layer/head/vocab count)".into(),
            ));
        }

        let tokenizer = RewriteTokenizer::load_dir(model_dir, &config)?;
        let capabilities = load_lora_capabilities(model_dir)?;
        let generator = CpuQwen3Generator::load_dir(model_dir)
            .map_err(|e| RewriteError::Compute(e.to_string()))?;
        Ok(Self {
            config,
            tokenizer,
            generator: RefCell::new(generator),
            capabilities,
        })
    }

    /// Returns `false`: this backend executes on the host CPU.
    #[must_use]
    pub const fn is_native_metal(&self) -> bool {
        false
    }

    /// Releases cached KV memory while idle.
    pub fn trim_memory(&self) {
        self.generator.borrow_mut().release_cache();
    }

    /// Returns the loaded model's configuration.
    #[must_use]
    pub const fn config(&self) -> &Qwen3Config {
        &self.config
    }

    /// Returns a reference to the loaded tokenizer.
    #[must_use]
    pub const fn tokenizer(&self) -> &RewriteTokenizer {
        &self.tokenizer
    }

    /// Returns `true` when the loaded `rewrite_lora` supports the `KEEP` / `EDIT:` self-repair
    /// gate.
    #[must_use]
    pub const fn supports_self_repair_gate(&self) -> bool {
        self.capabilities.has(LoraCapabilities::SELF_REPAIR_GATE)
    }

    /// Returns `true` when the loaded `rewrite_lora` supports the Stage 2B unified voice polish
    /// contract (`POLISH:` / `REPLACE:` / `CANCEL`).
    #[must_use]
    pub const fn supports_unified_polish(&self) -> bool {
        self.capabilities.has(LoraCapabilities::UNIFIED_POLISH)
    }

    /// Returns `true` when the loaded `rewrite_lora` supports `[HISTORY]` discourse context.
    #[must_use]
    pub const fn supports_history_context(&self) -> bool {
        self.capabilities.has(LoraCapabilities::HISTORY_CONTEXT)
    }

    /// Returns `true` when the loaded `rewrite_lora` supports 1-token `KEEP` early-exit.
    #[must_use]
    pub const fn supports_keep_early_exit(&self) -> bool {
        self.capabilities.has(LoraCapabilities::KEEP_EARLY_EXIT)
    }

    /// Returns `true` when the loaded `rewrite_lora` supports open-domain homophone rescue.
    #[must_use]
    pub const fn supports_open_homophone_rescue(&self) -> bool {
        self.capabilities
            .has(LoraCapabilities::OPEN_HOMOPHONE_RESCUE)
    }

    /// Returns `true` when the loaded `rewrite_lora` supports universal spoken-number ITN.
    #[must_use]
    pub const fn supports_general_numeric_itn(&self) -> bool {
        self.capabilities.has(LoraCapabilities::GENERAL_NUMERIC_ITN)
    }

    fn effective_voice_polish_instruction(&self) -> &'static str {
        if self.supports_general_numeric_itn() {
            crate::prompt::VOICE_UNIFIED_POLISH_V16_INSTRUCTION
        } else if self.supports_open_homophone_rescue() {
            crate::prompt::VOICE_UNIFIED_POLISH_V15_INSTRUCTION
        } else if self.supports_history_context() || self.supports_keep_early_exit() {
            crate::prompt::VOICE_UNIFIED_POLISH_V13_INSTRUCTION
        } else {
            crate::prompt::VOICE_UNIFIED_POLISH_INSTRUCTION
        }
    }

    /// Pre-warms the CPU KV prefix cache for the small, prompt-invariant `ChatML` header
    /// (`<|im_start|>system ... <|im_start|>user`) shared by every rewrite and voice-polish
    /// request.
    ///
    /// Only the invariant header is warmed: prefilling the long voice-polish instruction on CPU
    /// would cost ~20 s on first worker startup, which is worse than lazily caching each request's
    /// full prompt on first use.
    pub fn warmup_voice_polish_prefix(&self) {
        let probe = build_qwen3_chatml_prompt("", "", &[]);
        let user_header = "<|im_start|>user\n";
        let Some(pos) = probe.find(user_header) else {
            return;
        };
        let prefix_only = &probe[..pos + user_header.len()];
        let prompt_ids = self.tokenizer.encode_chatml(prefix_only);
        if prompt_ids.is_empty() {
            return;
        }
        let Ok(ids) = token_ids_to_u32(&prompt_ids) else {
            return;
        };
        let mut generator = self.generator.borrow_mut();
        let _ = generator.prefill_reusing_prefix(&ids);
    }

    /// Runs the unified voice polish contract (`POLISH:` / `REPLACE:` / `CANCEL`) on CPU.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] when CPU inference fails.
    pub fn run_voice_unified_polish_speculative_with_history(
        &self,
        draft: &str,
        ctx_terms: &[String],
        prev_commit: Option<&str>,
        history: Option<&str>,
    ) -> Result<(VoiceRepairDecision, u64, u64), RewriteError> {
        let instruction = self.effective_voice_polish_instruction();
        let effective_history = self.supports_history_context().then_some(history).flatten();
        let payload = crate::prompt::format_voice_unified_polish_input_with_history(
            draft,
            ctx_terms,
            prev_commit,
            effective_history,
        );
        let prompt = build_qwen3_chatml_prompt(&payload, instruction, &[]);
        let prompt_ids = self.tokenizer.encode_chatml(&prompt);
        if prompt_ids.is_empty() {
            return Ok((VoiceRepairDecision::Keep, 0, 0));
        }
        let source_text = prev_commit
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map_or_else(|| draft.to_owned(), |p| format!("{draft}\n{p}"));
        let max_tokens = self
            .tokenizer
            .encode_chatml(&source_text)
            .len()
            .saturating_mul(2)
            .saturating_add(36)
            .clamp(48, 240);
        let start = Instant::now();
        let generated = self.greedy_ids(&prompt_ids, max_tokens)?;
        let total_ms = elapsed_ms_u64(start);
        let raw_text = self.tokenizer.decode_tokens(&generated);
        let raw_trimmed = raw_text.trim();
        if raw_trimmed == "CANCEL" {
            return Ok((VoiceRepairDecision::Cancel, total_ms, total_ms));
        }
        if let Some(prev) = prev_commit.map(str::trim).filter(|p| !p.is_empty())
            && let Some(rest) = raw_trimmed.strip_prefix("REPLACE:")
        {
            if let Some(valid) = validate_repaired_span(prev, rest)
                && valid != prev
            {
                return Ok((VoiceRepairDecision::ReplacePrev(valid), total_ms, total_ms));
            }
            return Ok((VoiceRepairDecision::Keep, total_ms, total_ms));
        }
        let body_opt = raw_trimmed
            .strip_prefix("POLISH:")
            .or_else(|| raw_trimmed.strip_prefix("POLISH："));
        if let Some(rest) = body_opt
            && let Some(valid) = validate_repaired_span(draft, rest)
        {
            let num_verified =
                crate::numeric_guard::verify_and_repair_numeric_fidelity(draft, &valid);
            let verified =
                crate::entity_guard::verify_and_repair_entity_fidelity(draft, &num_verified);
            if verified != draft.trim() {
                return Ok((VoiceRepairDecision::Edit(verified), total_ms, total_ms));
            }
        }
        Ok((VoiceRepairDecision::Keep, total_ms, total_ms))
    }

    /// Runs the voice self-repair gate (`KEEP` / `EDIT:` / `REPLACE:` / `CANCEL`) on CPU.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] when CPU inference fails.
    pub fn run_voice_self_repair_gate(
        &self,
        draft: &str,
        prev_commit: Option<&str>,
        _rag_hits: &[String],
    ) -> Result<(VoiceRepairDecision, u64, u64), RewriteError> {
        let instruction = crate::prompt::VOICE_SELF_REPAIR_INSTRUCTION;
        let payload = crate::prompt::format_voice_self_repair_input(draft, prev_commit);
        let prompt = build_qwen3_chatml_prompt(&payload, instruction, &[]);
        let prompt_ids = self.tokenizer.encode_chatml(&prompt);
        if prompt_ids.is_empty() {
            return Ok((VoiceRepairDecision::Keep, 0, 0));
        }
        let start = Instant::now();
        let generated = self.greedy_ids(&prompt_ids, 220)?;
        let total_ms = elapsed_ms_u64(start);
        let raw_text = self.tokenizer.decode_tokens(&generated);
        let raw_trimmed = raw_text.trim();
        if raw_trimmed.starts_with("CANCEL") {
            return Ok((VoiceRepairDecision::Cancel, total_ms, total_ms));
        }
        if let Some(prev) = prev_commit.map(str::trim).filter(|p| !p.is_empty())
            && let Some(rest) = raw_trimmed.strip_prefix("REPLACE:")
        {
            if let Some(valid) = validate_repaired_span(prev, rest)
                && valid != prev
            {
                return Ok((VoiceRepairDecision::ReplacePrev(valid), total_ms, total_ms));
            }
            return Ok((VoiceRepairDecision::Keep, total_ms, total_ms));
        }
        if let Some(rest) = raw_trimmed.strip_prefix("EDIT:")
            && let Some(valid) = validate_repaired_span(draft, rest)
            && valid != draft.trim()
        {
            return Ok((VoiceRepairDecision::Edit(valid), total_ms, total_ms));
        }
        Ok((VoiceRepairDecision::Keep, total_ms, total_ms))
    }

    /// Runs the 1-token selection intent gate (`COMMAND` vs `INSERT`) on CPU.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] when CPU inference fails.
    pub fn run_selection_intent_gate(
        &self,
        selected_text: &str,
        spoken_utterance: &str,
    ) -> Result<(crate::intent::SelectionIntent, u64), RewriteError> {
        let trimmed_utt = spoken_utterance.trim();
        if selected_text.trim().is_empty() || trimmed_utt.is_empty() {
            return Ok((crate::intent::SelectionIntent::DirectReplace, 0));
        }
        let payload = crate::prompt::format_selection_intent_input(selected_text, trimmed_utt);
        let prompt =
            build_qwen3_chatml_prompt(&payload, crate::prompt::SELECTION_INTENT_INSTRUCTION, &[]);
        let prompt_ids = self.tokenizer.encode_chatml(&prompt);
        if prompt_ids.is_empty() {
            return Ok((crate::intent::SelectionIntent::DirectReplace, 0));
        }
        let cmd_ids = self.tokenizer.encode_chatml("COMMAND");
        let ins_ids = self.tokenizer.encode_chatml("INSERT");
        if cmd_ids.is_empty() || ins_ids.is_empty() || cmd_ids[0] == ins_ids[0] {
            return Ok((
                crate::intent::classify_selection_intent(selected_text, trimmed_utt, false),
                0,
            ));
        }
        let start = Instant::now();
        let logits = self.prefill(&prompt_ids)?;
        let latency_ms = elapsed_ms_u64(start);
        let lg_cmd = logits_at(&logits, cmd_ids[0]);
        let lg_ins = logits_at(&logits, ins_ids[0]);
        let decision = if lg_cmd > lg_ins {
            crate::intent::SelectionIntent::Rewrite {
                normalized_instruction: trimmed_utt.to_string(),
            }
        } else {
            crate::intent::SelectionIntent::DirectReplace
        };
        Ok((decision, latency_ms))
    }

    /// Runs streaming `ChatML` generation for `selected_text` under `instruction`.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] if CPU inference fails or generation is cancelled.
    pub fn generate_stream<F>(
        &self,
        selected_text: &str,
        instruction: &str,
        follow_up_history: &[FollowUpTurn],
        sampling: &SamplingConfig,
        on_delta: F,
    ) -> Result<RewriteGenerationResult, RewriteError>
    where
        F: FnMut(&str) -> bool,
    {
        let prompt = build_qwen3_chatml_prompt(selected_text, instruction, follow_up_history);
        self.generate_prompt_stream(&prompt, selected_text, sampling, on_delta)
    }

    /// Runs streaming generation over a pre-built `ChatML` prompt string.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] if CPU inference fails or generation is cancelled.
    #[allow(clippy::too_many_lines)]
    pub fn generate_prompt_stream<F>(
        &self,
        prompt: &str,
        original_text: &str,
        sampling: &SamplingConfig,
        mut on_delta: F,
    ) -> Result<RewriteGenerationResult, RewriteError>
    where
        F: FnMut(&str) -> bool,
    {
        let start = Instant::now();
        let prompt_ids = self.tokenizer.encode_chatml(prompt);
        if prompt_ids.is_empty() {
            return Err(RewriteError::Parse("encoded prompt is empty".into()));
        }
        let max_tokens = sampling
            .max_tokens
            .unwrap_or_else(|| compute_max_tokens(prompt_ids.len()));
        let mut logits = self.prefill(&prompt_ids)?;
        let mut rng_state = if sampling.seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            sampling.seed
        };

        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens.min(256));
        let mut decoded_bytes: Vec<u8> = Vec::with_capacity(max_tokens.min(256) * 3);
        let mut emitted_valid_utf8_len = 0usize;
        let mut ttft_ms: Option<u64> = None;
        let mut stopped_by_repetition_guard = false;

        for step in 0..max_tokens {
            let next_tok = sample_from_logits(&logits, sampling, &mut rng_state)?;
            if self.tokenizer.is_eos(next_tok) {
                break;
            }
            if ttft_ms.is_none() {
                ttft_ms = Some(elapsed_ms_u64(start));
            }
            generated.push(next_tok);
            if has_repetition_loop(&generated) {
                stopped_by_repetition_guard = true;
                let trimmed_len = generated.len().saturating_sub(8);
                generated.truncate(trimmed_len);
                break;
            }

            self.tokenizer
                .append_token_bytes(next_tok, &mut decoded_bytes);
            let valid_len = utf8_valid_prefix_len(&decoded_bytes);
            if valid_len > emitted_valid_utf8_len {
                if let Ok(chunk) =
                    std::str::from_utf8(&decoded_bytes[emitted_valid_utf8_len..valid_len])
                {
                    emitted_valid_utf8_len = valid_len;
                    if !on_delta(chunk) {
                        return Err(RewriteError::Cancelled);
                    }
                }
            } else if !on_delta("") {
                return Err(RewriteError::Cancelled);
            }

            if step + 1 < max_tokens {
                logits = self.forward_token(next_tok)?;
            }
        }

        let raw_text = self.tokenizer.decode_tokens(&generated);
        let final_text = strip_conversational_wrapper(original_text, &raw_text);
        let total_ms = elapsed_ms_u64(start);
        Ok(RewriteGenerationResult {
            raw_text,
            final_text,
            tokens_generated: generated.len(),
            ttft_ms: ttft_ms.unwrap_or(total_ms),
            total_ms,
            stopped_by_repetition_guard,
        })
    }

    /// Runs greedy generation over a pre-built `ChatML` prompt.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] when CPU inference fails.
    pub fn generate_prompt_speculative_greedy(
        &self,
        prompt: &str,
        source_text: &str,
        max_tokens: usize,
    ) -> Result<RewriteGenerationResult, RewriteError> {
        let sampling = SamplingConfig {
            max_tokens: Some(max_tokens.max(1)),
            ..SamplingConfig::greedy()
        };
        self.generate_prompt_stream(prompt, source_text, &sampling, |_| true)
    }

    fn prefill(&self, prompt_ids: &[i32]) -> Result<Vec<f32>, RewriteError> {
        let ids = token_ids_to_u32(prompt_ids)?;
        self.generator
            .borrow_mut()
            .prefill_reusing_prefix(&ids)
            .map_err(|e| RewriteError::Compute(e.to_string()))
    }

    fn forward_token(&self, token: u32) -> Result<Vec<f32>, RewriteError> {
        self.generator
            .borrow_mut()
            .forward_token(token)
            .map_err(|e| RewriteError::Compute(e.to_string()))
    }

    fn greedy_ids(&self, prompt_ids: &[i32], max_tokens: usize) -> Result<Vec<u32>, RewriteError> {
        let mut logits = self.prefill(prompt_ids)?;
        let mut generated = Vec::with_capacity(max_tokens.min(256));
        for step in 0..max_tokens {
            let next = argmax_logits(&logits);
            if self.tokenizer.is_eos(next) {
                break;
            }
            generated.push(next);
            if has_repetition_loop(&generated) {
                generated.truncate(generated.len().saturating_sub(8));
                break;
            }
            if step + 1 < max_tokens {
                logits = self.forward_token(next)?;
            }
        }
        Ok(generated)
    }
}

fn token_ids_to_u32(tokens: &[i32]) -> Result<Vec<u32>, RewriteError> {
    tokens
        .iter()
        .map(|&t| {
            u32::try_from(t)
                .map_err(|_| RewriteError::Compute(format!("invalid negative token id {t}")))
        })
        .collect()
}

fn argmax_logits(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    u32::try_from(best_i).unwrap_or(0)
}

fn logits_at(logits: &[f32], token_id: i32) -> f32 {
    usize::try_from(token_id)
        .ok()
        .and_then(|i| logits.get(i).copied())
        .unwrap_or(f32::NEG_INFINITY)
}

fn sample_from_logits(
    logits: &[f32],
    sampling: &SamplingConfig,
    rng_state: &mut u64,
) -> Result<u32, RewriteError> {
    if logits.is_empty() {
        return Err(RewriteError::Compute("empty logits slice".into()));
    }
    if sampling.temperature <= 1e-5 {
        return Ok(argmax_logits(logits));
    }
    let inv_t = 1.0_f32 / sampling.temperature.max(1e-4);
    let mut max_scaled = f32::NEG_INFINITY;
    for &v in logits {
        let s = v * inv_t;
        if s.is_finite() && s > max_scaled {
            max_scaled = s;
        }
    }
    if !max_scaled.is_finite() {
        return Ok(0);
    }
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(256);
    let mut sum_exp = 0.0_f64;
    for (idx, &v) in logits.iter().enumerate() {
        let shifted = v * inv_t - max_scaled;
        if shifted > -20.0
            && let Ok(id) = u32::try_from(idx)
        {
            let e = shifted.exp();
            sum_exp += f64::from(e);
            probs.push((id, e));
        }
    }
    if probs.is_empty() || sum_exp <= 0.0 {
        return Ok(0);
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top_p = f64::from(sampling.top_p.clamp(0.01, 1.0));
    let mut kept_sum = 0.0_f64;
    let mut keep_count = 0usize;
    for &(_, weight) in &probs {
        kept_sum += f64::from(weight);
        keep_count += 1;
        if kept_sum / sum_exp >= top_p {
            break;
        }
    }
    probs.truncate(keep_count.max(1));
    let u = next_uniform_f64(rng_state) * kept_sum;
    let mut acc = 0.0_f64;
    for &(id, weight) in &probs {
        acc += f64::from(weight);
        if acc >= u {
            return Ok(id);
        }
    }
    Ok(probs.first().map_or(0, |&(id, _)| id))
}

fn next_uniform_f64(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let mixed = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
    #[allow(clippy::cast_precision_loss)]
    let denom = (1u64 << 53) as f64;
    #[allow(clippy::cast_precision_loss)]
    let numer = (mixed >> 11) as f64;
    numer / denom
}

fn utf8_valid_prefix_len(bytes: &[u8]) -> usize {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes.len(),
        Err(e) => e.valid_up_to(),
    }
}

fn elapsed_ms_u64(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}
