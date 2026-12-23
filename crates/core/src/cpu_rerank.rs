//! Optional pure-Rust CPU reranker adapter for non-Metal platforms (Linux/Windows/BSD).
//!
//! The adapter mirrors the zero-meaned scoring manifold of the Apple Metal
//! `SafetensorsReranker` while running the portable `chime-compute-cpu` forward pass. Missing or
//! invalid model bundles are treated as absent: Stage-1 lattice/lexicon decoding continues without
//! interruption.

use std::sync::{Arc, Mutex};

use chime_compute::{ComputeError, RerankBackend, RerankRequest};
use chime_compute_cpu::CpuRerankModel;
use chime_decoder::Candidate;
use chime_tensor::CompactVocab;

use crate::NeuralReranker;

/// Right-boundary punctuation closure weight used for complete closed sentences.
const CLOSURE_WEIGHT: f32 = 1.05;
/// Neutral scoring scale applied to context-free closed sentences.
const WEIGHT_SCALE: f32 = 1.02;

/// Which contextual scoring manifold a candidate batch is evaluated on.
#[derive(Clone, Copy, Debug)]
enum CpuScoringMode {
    ClosedSentence,
    OpenContextual,
    BeamPrefixGuidance,
}

/// Thread-safe handle to the loaded CPU reranker shared by the engine status and decoder hook.
#[derive(Debug, Clone)]
pub(crate) struct CpuRerankAdapter {
    inner: Arc<CpuRerankInner>,
}

#[derive(Debug)]
struct CpuRerankInner {
    model: Mutex<CpuRerankModel>,
    vocab: CompactVocab,
    vocab_size: usize,
    closure_token_ids: Vec<u32>,
}

impl CpuRerankAdapter {
    /// Loads a compatible text reranker bundle (`config.json`, `vocab.json`,
    /// `model.safetensors`) from `dir`.
    ///
    /// # Errors
    ///
    /// Returns [`ComputeError`] if the bundle is missing, malformed, or uses an unsupported
    /// architecture/quantization layout.
    pub(crate) fn load(dir: &std::path::Path) -> Result<Self, ComputeError> {
        let raw_config = std::fs::read(dir.join("config.json"))?;
        if serde_json::from_slice::<serde_json::Value>(&raw_config)
            .ok()
            .and_then(|config| {
                config
                    .get("conditioning")
                    .and_then(|value| value.as_str())
                    .map(str::to_owned)
            })
            .is_some_and(|conditioning| conditioning == "pinyin_char_v1")
        {
            return Err(ComputeError::InvalidInput(
                "pinyin-conditioned (pinyin_char_v1) neural bundles are not supported by the CPU \
                 text reranker"
                    .to_owned(),
            ));
        }
        let model = CpuRerankModel::load_dir(dir)?;
        let vocab = model.vocab().clone();
        let vocab_size = model.config().vocab_size;
        let closure_token_ids = ["。", "，", "？", "！"]
            .into_iter()
            .filter_map(|piece| vocab.token_id(piece))
            .collect();
        Ok(Self {
            inner: Arc::new(CpuRerankInner {
                model: Mutex::new(model),
                vocab,
                vocab_size,
                closure_token_ids,
            }),
        })
    }

    #[allow(clippy::too_many_lines)]
    fn score_with_mode(
        &self,
        left_context: &str,
        candidates: &[Candidate],
        mode: CpuScoringMode,
    ) -> Vec<f32> {
        let count = candidates.len();
        if count == 0 {
            return Vec::new();
        }

        let trimmed_ctx = left_context.trim();
        let has_left_ctx = !trimmed_ctx.is_empty();
        let unk = self.inner.vocab.unk_token();

        let mut valid_mask = Vec::with_capacity(count);
        let mut char_lens = Vec::with_capacity(count);
        let mut encoded = Vec::with_capacity(count);
        let mut max_char_len = 0usize;
        for candidate in candidates {
            let ids = self.inner.vocab.encode(&candidate.text, false);
            let char_len = candidate
                .text
                .chars()
                .filter(|ch| !ch.is_whitespace())
                .count()
                .max(1);
            let valid = !ids.is_empty() && !ids.contains(&unk);
            if valid
                && candidate
                    .text
                    .chars()
                    .any(|ch| ('\u{4E00}'..='\u{9FA5}').contains(&ch))
            {
                max_char_len = max_char_len.max(char_len);
            }
            valid_mask.push(valid);
            char_lens.push(char_len);
            encoded.push(if valid { ids } else { Vec::new() });
        }

        let valid_count = valid_mask.iter().filter(|&&valid| valid).count();
        // Preserve the exact Stage-1 prior skip conditions of the Apple Metal reranker.
        if valid_count < 2 || (!has_left_ctx && max_char_len <= 3) {
            return vec![0.0; count];
        }

        // Bound the context to the trailing 96 characters and anchor RoPE position 0 with "。".
        let bounded_ctx: String = if has_left_ctx {
            let chars: Vec<char> = trimmed_ctx.chars().collect();
            let start = chars.len().saturating_sub(96);
            let slice: String = chars[start..].iter().collect();
            if slice.starts_with('。') {
                slice
            } else {
                format!("。{slice}")
            }
        } else {
            "。".to_string()
        };

        let mut prefix_ids = self.inner.vocab.encode(&bounded_ctx, false);
        prefix_ids.retain(|&id| id != unk);
        if prefix_ids.is_empty() {
            prefix_ids.push(self.inner.vocab.bos_token());
        }

        let closure_weight = match mode {
            CpuScoringMode::ClosedSentence => CLOSURE_WEIGHT,
            CpuScoringMode::OpenContextual | CpuScoringMode::BeamPrefixGuidance => 0.0,
        };

        let joint_lps = {
            let mut model = match self.inner.model.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            let request = RerankRequest {
                prefix_ids: &prefix_ids,
                candidate_ids: &encoded,
                closure_ids: &self.inner.closure_token_ids,
                closure_weight,
            };
            match RerankBackend::score_candidates_with_closure(&mut *model, &request) {
                Ok(scores) if scores.len() == count => scores,
                _ => return vec![0.0; count],
            }
        };

        let split_pen = if self.inner.vocab_size >= 32_768 {
            0.0
        } else {
            1.85
        };
        let (norm_scores, mean_lp) = normalize_with_bpe_compression_prior(
            joint_lps,
            &char_lens,
            &encoded,
            &valid_mask,
            valid_count,
            split_pen,
        );

        let eff_scale = match mode {
            CpuScoringMode::BeamPrefixGuidance => 0.42,
            CpuScoringMode::OpenContextual => 1.18,
            CpuScoringMode::ClosedSentence => {
                if has_left_ctx {
                    1.18
                } else {
                    WEIGHT_SCALE
                }
            }
        };

        norm_scores
            .into_iter()
            .zip(valid_mask)
            .map(|(score, valid)| {
                if valid {
                    (score - mean_lp) * eff_scale
                } else {
                    0.0
                }
            })
            .collect()
    }
}

impl NeuralReranker for CpuRerankAdapter {
    fn score_batch(
        &self,
        left_context: &str,
        _app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        self.score_with_mode(left_context, candidates, CpuScoringMode::ClosedSentence)
    }

    fn score_open_prefix_batch(
        &self,
        left_context: &str,
        _app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        self.score_with_mode(left_context, candidates, CpuScoringMode::BeamPrefixGuidance)
    }

    fn score_contextual_open_batch(
        &self,
        left_context: &str,
        _app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        self.score_with_mode(left_context, candidates, CpuScoringMode::OpenContextual)
    }
}

#[allow(clippy::cast_precision_loss)]
fn normalize_with_bpe_compression_prior(
    joint_lps: Vec<f32>,
    char_lens: &[usize],
    encoded: &[Vec<u32>],
    valid_mask: &[bool],
    valid_count: usize,
    split_pen: f32,
) -> (Vec<f32>, f32) {
    let mean_clen: f32 = char_lens
        .iter()
        .zip(valid_mask.iter())
        .filter_map(|(&char_len, &valid)| valid.then_some(char_len as f32))
        .sum::<f32>()
        / (valid_count as f32);
    let min_tok_per_char: f32 = encoded
        .iter()
        .zip(char_lens.iter())
        .zip(valid_mask.iter())
        .filter_map(|((ids, &char_len), &valid)| {
            (valid && char_len >= 2).then_some((ids.len() as f32) / (char_len as f32))
        })
        .fold(1.0_f32, f32::min);
    let norm_scores: Vec<f32> = joint_lps
        .into_iter()
        .zip(char_lens.iter())
        .zip(encoded.iter())
        .map(|((lp, &char_len), ids)| {
            let rel_denom = ((char_len as f32) / mean_clen.max(1.0)).powf(0.42);
            let extra_splits = if char_len >= 2 {
                ((ids.len() as f32) - min_tok_per_char * (char_len as f32)).max(0.0)
            } else {
                0.0
            };
            (lp - split_pen * extra_splits) / rel_denom
        })
        .collect();
    let mean_lp: f32 = norm_scores
        .iter()
        .zip(valid_mask.iter())
        .filter_map(|(&score, &valid)| valid.then_some(score))
        .sum::<f32>()
        / (valid_count as f32);
    (norm_scores, mean_lp)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]

    use chime_decoder::MatchKind;
    use chime_tensor::TinyModelBuilder;

    use super::*;
    use crate::{ChimeEngine, config::ChimeConfig};

    fn candidate(text: &str) -> Candidate {
        Candidate {
            text: text.to_owned(),
            score: 1.0,
            kind: MatchKind::Exact,
            consumed_bytes: 0,
        }
    }

    fn write_demo_bundle(dir: &std::path::Path) {
        TinyModelBuilder::write_demo_bundle(dir, &[("端侧", "量化")])
            .expect("write tiny demo bundle");
    }

    #[test]
    fn adapter_ranks_context_associated_candidate_and_centers_scores() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_demo_bundle(dir.path());
        let adapter = CpuRerankAdapter::load(dir.path()).expect("load adapter");
        let candidates = [candidate("量化"), candidate("亮化")];

        let closed = adapter.score_batch("端侧", "", &candidates);
        assert_eq!(closed.len(), 2);
        assert!(closed.iter().all(|score| score.is_finite()), "{closed:?}");
        assert!(closed[0] > closed[1], "closed scores={closed:?}");
        assert!(
            (closed[0] + closed[1]).abs() < 1e-3,
            "zero-mean bonus expected, got {closed:?}"
        );

        let open_prefix = adapter.score_open_prefix_batch("端侧", "", &candidates);
        assert!(open_prefix.iter().all(|score| score.is_finite()));
        assert!(open_prefix[0] > open_prefix[1]);

        let contextual = adapter.score_contextual_open_batch("端侧", "", &candidates);
        assert!(contextual.iter().all(|score| score.is_finite()));
        assert!(contextual[0] > contextual[1]);
    }

    #[test]
    fn adapter_preserves_stage_one_guards() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_demo_bundle(dir.path());
        let adapter = CpuRerankAdapter::load(dir.path()).expect("load adapter");

        let single = adapter.score_batch("端侧", "", &[candidate("量化")]);
        assert_eq!(single, vec![0.0]);

        // Short context-free words keep Stage-1 priors untouched.
        let short_no_ctx = adapter.score_batch("", "", &[candidate("量化"), candidate("亮化")]);
        assert_eq!(short_no_ctx, vec![0.0, 0.0]);

        // OOV/empty candidates degrade to zero bonus rather than failing the batch.
        let with_oov = adapter.score_batch("端侧", "", &[candidate("量化"), candidate("🌊")]);
        assert_eq!(with_oov, vec![0.0, 0.0]);
    }

    #[test]
    fn invalid_bundle_returns_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert!(CpuRerankAdapter::load(dir.path()).is_err());
    }

    #[test]
    fn rejects_pinyin_conditioned_bundle() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_demo_bundle(dir.path());
        let config_path = dir.path().join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&config_path).expect("read config"))
                .expect("parse config");
        config["conditioning"] = serde_json::Value::String("pinyin_char_v1".to_owned());
        std::fs::write(
            &config_path,
            serde_json::to_vec(&config).expect("serialize config"),
        )
        .expect("write config");
        assert!(CpuRerankAdapter::load(dir.path()).is_err());
    }

    #[test]
    fn engine_loads_cpu_reranker_from_data_dir_model() {
        let data = tempfile::tempdir().expect("tempdir");
        write_demo_bundle(&data.path().join("neural"));
        let engine = ChimeEngine::with_data_dir(data.path(), None).expect("engine");
        let status = engine.status();
        assert!(status.neural_loaded, "CPU model should be loaded");
        assert!(!status.tier2_loaded);
        assert_eq!(status.active_loras, 0);
    }

    #[test]
    fn engine_falls_back_to_stage_one_when_model_is_missing_or_corrupt() {
        let missing = tempfile::tempdir().expect("tempdir");
        let engine = ChimeEngine::with_data_dir(missing.path(), None).expect("engine");
        assert!(!engine.status().neural_loaded);

        let corrupt = tempfile::tempdir().expect("tempdir");
        let neural = corrupt.path().join("neural");
        std::fs::create_dir_all(&neural).expect("create neural dir");
        std::fs::write(neural.join("model.safetensors"), b"not a safetensors file")
            .expect("write corrupt weights");
        std::fs::write(neural.join("config.json"), b"{}").expect("write corrupt config");
        std::fs::write(neural.join("vocab.json"), b"[]").expect("write corrupt vocab");
        let engine = ChimeEngine::with_data_dir(corrupt.path(), None).expect("engine");
        assert!(!engine.status().neural_loaded);
    }

    #[test]
    fn engine_respects_cpu_rerank_config_and_hot_reload() {
        let data = tempfile::tempdir().expect("tempdir");
        write_demo_bundle(&data.path().join("neural"));
        let mut engine = ChimeEngine::with_data_dir(data.path(), None).expect("engine");
        assert!(engine.status().neural_loaded);

        let disabled = ChimeConfig {
            cpu_rerank_enabled: false,
            ..ChimeConfig::default()
        };
        disabled
            .save(&data.path().join("config.toml"))
            .expect("save config");
        engine.reload_assets();
        assert!(!engine.status().neural_loaded);

        let enabled = ChimeConfig {
            cpu_rerank_enabled: true,
            ..ChimeConfig::default()
        };
        enabled
            .save(&data.path().join("config.toml"))
            .expect("save config");
        engine.reload_assets();
        assert!(engine.status().neural_loaded);

        std::fs::remove_dir_all(data.path().join("neural")).expect("remove model");
        engine.reload_assets();
        assert!(!engine.status().neural_loaded);
    }
}
