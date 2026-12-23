//! Optional pure-Rust CPU reranker adapter for non-Metal platforms (Linux/Windows/BSD).
//!
//! The adapter mirrors the zero-meaned scoring manifold of the Apple Metal
//! `SafetensorsReranker` while running the portable `chime-compute-cpu` forward pass. Missing or
//! invalid model bundles are treated as absent: Stage-1 lattice/lexicon decoding continues without
//! interruption.

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        mpsc::{self, RecvTimeoutError, Sender},
    },
    thread,
    time::{Duration, Instant},
};

use chime_compute::{ComputeError, RerankBackend, RerankRequest};
use chime_compute_cpu::CpuRerankModel;
use chime_decoder::{Candidate, MatchKind};
use chime_phonetics::ShuangpinScheme;
use chime_tensor::CompactVocab;

use crate::{AsyncWakeCallback, ChimeEngine, NeuralReranker};

/// Right-boundary punctuation closure weight used for complete closed sentences.
const CLOSURE_WEIGHT: f32 = 1.05;
/// Neutral scoring scale applied to context-free closed sentences.
const WEIGHT_SCALE: f32 = 1.02;

/// Which contextual scoring manifold a candidate batch is evaluated on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CpuScoringMode {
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

    /// Scores Stage-1 candidate surface strings using the same text manifold as
    /// [`NeuralReranker::score_batch`] / [`NeuralReranker::score_contextual_open_batch`].
    pub(crate) fn score_texts(
        &self,
        left_context: &str,
        texts: &[String],
        mode: CpuScoringMode,
    ) -> Vec<f32> {
        let candidates: Vec<Candidate> = texts
            .iter()
            .map(|text| Candidate {
                text: text.clone(),
                score: 0.0,
                kind: MatchKind::Exact,
                consumed_bytes: 0,
            })
            .collect();
        self.score_with_mode(left_context, &candidates, mode)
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

/// Job submitted to the background CPU reranker thread.
#[derive(Debug)]
struct CpuAsyncJob {
    session_id: u64,
    generation_id: u64,
    left_context: String,
    candidate_texts: Vec<String>,
    mode: CpuScoringMode,
    dispatched_at: Instant,
}

/// Completed asynchronous CPU rerank result delivered back to the engine poll loop.
#[derive(Debug, Clone)]
pub(crate) struct CpuAsyncRerankResult {
    pub(crate) session_id: u64,
    pub(crate) generation_id: u64,
    pub(crate) bonus_scores: Vec<f32>,
    pub(crate) elapsed_ms: u64,
}

/// Quiet period after the last submitted keystroke batch before the worker starts a CPU forward
/// pass. Keystrokes arriving inside a typing burst coalesce into one score of the latest state.
const CPU_RERANK_DEBOUNCE_QUIET: Duration = Duration::from_millis(60);
/// Upper bound on debounce for continuous typing so a fast typist still gets refreshed bonuses.
const CPU_RERANK_DEBOUNCE_MAX: Duration = Duration::from_millis(200);

/// Background worker executing CPU rerank batches off the keystroke hot path.
///
/// Jobs are intentionally lossy and debounced: a typing burst is coalesced per session for up to
/// [`CPU_RERANK_DEBOUNCE_MAX`], and only the latest keystroke generation is scored once typing
/// pauses for [`CPU_RERANK_DEBOUNCE_QUIET`]. The model's own prefix cache makes repeated
/// keystroke batches cheap after the shared left context has been prefilled.
pub(crate) struct CpuAsyncReranker {
    tx: Option<Sender<CpuAsyncJob>>,
    results: Arc<Mutex<Vec<CpuAsyncRerankResult>>>,
    wake_cb: Arc<Mutex<Option<AsyncWakeCallback>>>,
}

impl std::fmt::Debug for CpuAsyncReranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let pending_results = self.results.lock().map_or(0, |guard| guard.len());
        let has_wake_cb = self.wake_cb.lock().is_ok_and(|guard| guard.is_some());
        f.debug_struct("CpuAsyncReranker")
            .field("running", &self.tx.is_some())
            .field("pending_results", &pending_results)
            .field("has_wake_cb", &has_wake_cb)
            .finish()
    }
}

impl CpuAsyncReranker {
    /// Spawns the dedicated background thread. Returns `None` if thread creation fails.
    pub(crate) fn spawn(
        adapter: CpuRerankAdapter,
        wake_cb: Option<AsyncWakeCallback>,
    ) -> Option<Self> {
        let (tx, rx) = mpsc::channel::<CpuAsyncJob>();
        let results = Arc::new(Mutex::new(Vec::<CpuAsyncRerankResult>::new()));
        let wake_slot = Arc::new(Mutex::new(wake_cb));
        let thread_results = Arc::clone(&results);
        let thread_wake_slot = Arc::clone(&wake_slot);
        thread::Builder::new()
            .name("chime-cpu-rerank".to_owned())
            .spawn(move || {
                while let Ok(first_job) = rx.recv() {
                    let burst_started = Instant::now();
                    let mut last_arrival = burst_started;
                    let mut latest: HashMap<u64, CpuAsyncJob> = HashMap::new();
                    latest.insert(first_job.session_id, first_job);
                    while let Ok(next_job) = rx.try_recv() {
                        last_arrival = Instant::now();
                        latest.insert(next_job.session_id, next_job);
                    }
                    // Settle until the typing burst goes quiet or the max debounce expires,
                    // keeping only the latest generation per session.
                    loop {
                        let deadline = (last_arrival + CPU_RERANK_DEBOUNCE_QUIET)
                            .min(burst_started + CPU_RERANK_DEBOUNCE_MAX);
                        let Some(remaining) = deadline.checked_duration_since(Instant::now())
                        else {
                            break;
                        };
                        match rx.recv_timeout(remaining) {
                            Ok(job) => {
                                last_arrival = Instant::now();
                                latest.insert(job.session_id, job);
                                while let Ok(next_job) = rx.try_recv() {
                                    last_arrival = Instant::now();
                                    latest.insert(next_job.session_id, next_job);
                                }
                            }
                            Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => {
                                break;
                            }
                        }
                    }
                    for job in latest.into_values() {
                        let bonuses =
                            adapter.score_texts(&job.left_context, &job.candidate_texts, job.mode);
                        let elapsed_ms = u64::try_from(job.dispatched_at.elapsed().as_millis())
                            .unwrap_or(u64::MAX);
                        if let Ok(mut guard) = thread_results.lock() {
                            guard.push(CpuAsyncRerankResult {
                                session_id: job.session_id,
                                generation_id: job.generation_id,
                                bonus_scores: bonuses,
                                elapsed_ms,
                            });
                        }
                        if let Ok(guard) = thread_wake_slot.lock()
                            && let Some(cb) = guard.as_ref()
                        {
                            cb();
                        }
                    }
                }
            })
            .ok()?;
        Some(Self {
            tx: Some(tx),
            results,
            wake_cb: wake_slot,
        })
    }

    pub(crate) fn set_wake_callback(&self, cb: Option<AsyncWakeCallback>) {
        if let Ok(mut guard) = self.wake_cb.lock() {
            *guard = cb;
        }
    }

    pub(crate) fn submit(
        &self,
        session_id: u64,
        generation_id: u64,
        left_context: String,
        candidate_texts: Vec<String>,
        mode: CpuScoringMode,
    ) -> bool {
        let Some(tx) = self.tx.as_ref() else {
            return false;
        };
        tx.send(CpuAsyncJob {
            session_id,
            generation_id,
            left_context,
            candidate_texts,
            mode,
            dispatched_at: Instant::now(),
        })
        .is_ok()
    }

    pub(crate) fn drain_results(&self) -> Vec<CpuAsyncRerankResult> {
        self.results.lock().map_or_else(
            |poisoned| std::mem::take(&mut *poisoned.into_inner()),
            |mut guard| std::mem::take(&mut *guard),
        )
    }
}

impl ChimeEngine {
    /// Dispatches an asynchronous CPU rerank batch for the current session candidates. The
    /// Stage-1 snapshot returned to the host stays completely untouched; completed bonuses are
    /// applied on the next [`ChimeEngine::poll_async_rerank`] call.
    pub(crate) fn dispatch_cpu_rerank(&mut self, idx: usize, raw: &str, effective_left: &str) {
        let Some(worker) = self.cpu_async_reranker.as_ref() else {
            return;
        };
        let Some(sess) = self.sessions.get(idx) else {
            return;
        };
        if raw.is_empty() || sess.user_touched_candidates || !sess.partial_prefix.is_empty() {
            return;
        }

        let mut displayed = sess.all_candidates.clone();
        crate::emoji::strip_emoji_candidates(&mut displayed);
        let best_non_comp = displayed
            .iter()
            .find(|c| c.consumed_bytes == raw.len() && c.kind != MatchKind::Completion)
            .map_or(f32::NEG_INFINITY, |c| c.score);
        let candidate_texts: Vec<String> = displayed
            .iter()
            .filter(|c| {
                c.consumed_bytes == raw.len()
                    && c.kind != MatchKind::Completion
                    && c.score >= best_non_comp - 5.4
            })
            .take(10)
            .map(|c| c.text.clone())
            .collect();
        if candidate_texts.len() < 2 {
            return;
        }

        let lower_raw = raw.to_ascii_lowercase();
        let has_left_ctx = !effective_left.trim().is_empty();
        let is_single_syl_ctx = has_left_ctx
            && self.config.scheme == ShuangpinScheme::Full
            && !raw.contains('\'')
            && chime_phonetics::is_valid_syllable(&lower_raw);
        let mode = if is_single_syl_ctx || !sess.right_context.trim().is_empty() {
            CpuScoringMode::OpenContextual
        } else {
            CpuScoringMode::ClosedSentence
        };
        let session_id = sess.id;
        let generation_id = sess.generation_id;
        if worker.submit(
            session_id,
            generation_id,
            effective_left.to_owned(),
            candidate_texts,
            mode,
        ) && let Some(sess) = self.sessions.get_mut(idx)
        {
            sess.pending_rerank_gen = Some(generation_id);
        }
    }
}

impl Drop for CpuAsyncReranker {
    fn drop(&mut self) {
        // Closing the channel lets the worker finish the current batch and exit without blocking
        // hot-reload on a potentially long CPU forward pass.
        self.tx.take();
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
    fn worker_debounces_typing_burst_to_latest_generation() {
        use std::time::{Duration, Instant};

        let dir = tempfile::tempdir().expect("tempdir");
        write_demo_bundle(dir.path());
        let adapter = CpuRerankAdapter::load(dir.path()).expect("load adapter");
        let worker = CpuAsyncReranker::spawn(adapter, None).expect("spawn worker");
        let candidates = vec!["量化".to_owned(), "亮化".to_owned()];
        for generation_id in 1..=3 {
            assert!(worker.submit(
                7,
                generation_id,
                "端侧".to_owned(),
                candidates.clone(),
                CpuScoringMode::ClosedSentence,
            ));
        }

        let deadline = Instant::now() + Duration::from_secs(2);
        let mut results = Vec::new();
        while Instant::now() < deadline {
            results.extend(worker.drain_results());
            if !results.is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let delivered: Vec<u64> = results.iter().map(|r| r.generation_id).collect();
        assert_eq!(
            delivered,
            vec![3],
            "burst should coalesce to the latest job"
        );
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
    fn engine_async_worker_wakes_and_poll_delivers_rerank_result() {
        use std::{
            sync::{
                Arc,
                atomic::{AtomicBool, Ordering},
            },
            time::{Duration, Instant},
        };

        use crate::KeyEvent;

        let data = tempfile::tempdir().expect("tempdir");
        write_demo_bundle(&data.path().join("neural"));
        let mut engine = ChimeEngine::with_data_dir(data.path(), None).expect("engine");
        let close = || KeyEvent {
            ascii_char: 0,
            key_code: 0,
            shift: false,
            has_command_or_ctrl: false,
            secure_input: false,
        };
        let ascii = |ch: u8| KeyEvent {
            ascii_char: ch,
            ..close()
        };
        let woke = Arc::new(AtomicBool::new(false));
        let woke_thread = Arc::clone(&woke);
        engine.set_async_wake_callback(Some(Arc::new(move || {
            woke_thread.store(true, Ordering::SeqCst);
        })));

        let sid = engine.create_session("com.example.async");
        for ch in b"shi" {
            let _ = engine.process_key(sid, ascii(*ch), 1_700_000_000);
        }

        let deadline = Instant::now() + Duration::from_secs(3);
        let mut updated = None;
        while Instant::now() < deadline {
            if let Some(resp) = engine.poll_async_rerank(sid) {
                updated = Some(resp);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            updated.is_some(),
            "async CPU rerank result should be delivered through poll_async_rerank"
        );
        assert!(
            woke.load(Ordering::SeqCst),
            "background CPU reranker should invoke the wake callback"
        );
        assert!(!engine.has_pending_async_work(sid));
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
