//! 100% offline `Qwen3-ASR-0.6B` voice dictation engine and isolated worker protocol for Chime.
//!
//! On Apple platforms this crate includes the native zero-MLX Metal 3.1 inference runtime
//! (`chime-metal`), edit tagger, streaming coordinator, and worker protocol. On Linux it exposes
//! the portable pure-Rust CPU Qwen3-ASR engine, isolated `--voice-worker` protocol loop, host
//! coordinator, plus the portable deterministic pipeline: transcript polishing, mel/VAD feature
//! extraction, phonetic RAG, hotword trie, protocol framing, and tokenizer helpers.

#![forbid(unsafe_code)]

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod edit_tagger;
mod error;
mod hotword_trie;
mod mel;
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod model;
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
#[path = "model_cpu.rs"]
mod model;
mod phonetic_rag;
mod postprocess;
mod protocol;
mod session;
mod tokenizer;
mod vad;
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod worker;
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
mod worker_cpu;
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod worker_guards;

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
pub use crate::worker_cpu::{DEFAULT_IDLE_EXIT_SECS, deliver_single_utterance, run_stdio_worker};
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub use crate::{
    edit_tagger::{BidirEditTagger, EditTagDecision, reconstruct_from_tags, split_edit_atoms},
    worker::{
        DEFAULT_IDLE_EXIT_SECS, deliver_single_utterance, finalize_voice_deterministic,
        run_stdio_worker,
    },
};
pub use crate::{
    error::VoiceError,
    hotword_trie::{HotwordBiasTrie, HotwordTrieConfig, HotwordTrieState},
    mel::{
        HOP_LENGTH, N_FFT, NUM_MEL_BINS, SAMPLE_RATE, WhisperMelExtractor, compress_long_silences,
        compute_level, find_low_energy_split, has_speech_energy, normalize_low_gain_speech_pcm,
    },
    model::{
        AudioTowerConfig, PreviewCancel, Qwen3AsrEngine, StreamCache, TextDecoderConfig,
        TranscriptConfidence, VoiceModelConfig, VoiceQuantConfig,
    },
    phonetic_rag::{
        PackDictRag, PersonalConfusionGraph, PhoneticMemoryIndex, normalize_fuzzy_syllable,
        parse_confusions_control_line,
    },
    postprocess::{VoiceOutputStyle, clean_transcript, clean_transcript_with_style},
    protocol::{
        HostMsg, InboundHostFrame, VoiceDebugTrace, VoiceLmRescueRpcRequest,
        VoiceLmRescueRpcResponse, WorkerMsg, read_host_frame, read_worker_msg, write_json_frame,
        write_pcm_frame,
    },
    session::{StartSessionRequest, VoiceCoordinator, VoiceLmRescuer, VoiceSnapshot, VoiceState},
    tokenizer::{Qwen3Tokenizer, parse_asr_output},
    vad::{CausalMelVad, VadFrame, VadStreamState, VadTrimStats, discover_vad_model_path},
};

/// Canonical cross-platform offline voice transcript polishing pipeline (Stage C: filler cleanup,
/// algebraic double-punctuation collapse, and optional script punctuation/spacing normalization),
/// shared identically by macOS, iOS, and Linux.
#[must_use]
pub fn polish_voice_transcript(raw: &str, style: VoiceOutputStyle, pangu_spacing: bool) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || style == VoiceOutputStyle::Raw {
        return trimmed.to_string();
    }
    let cleaned = postprocess::clean_transcript_with_style(trimmed, style);
    let collapsed = postprocess::collapse_impossible_double_punctuation(&cleaned);
    if pangu_spacing {
        postprocess::normalize_script_punctuation_and_spacing(&collapsed)
    } else {
        collapsed.into_owned()
    }
}
