//! 100% offline selected-text voice rewrite engine (`chime-rewrite`).
//!
//! On Apple platforms this crate includes the native Metal 3.1 Qwen3 Instruct generator and
//! isolated worker protocol. On every platform (including Linux) it exposes the deterministic,
//! dependency-free building blocks shared with the macOS/iOS path:
//!
//! - [`classify_selection_intent`]: deterministic `< 0.2 ms` router distinguishing spoken Zh/En
//!   rewrite instructions from direct typo/phrase replacements.
//! - [`build_qwen3_chatml_prompt`], [`strip_conversational_wrapper`], [`has_repetition_loop`], and
//!   [`compute_max_tokens`]: Qwen3 Instruct `/no_think` prompting and safety guards.
//! - Entity fidelity and spoken-Chinese numeric guard verification.

#![forbid(unsafe_code)]

pub mod entity_guard;
pub mod error;
pub mod intent;
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod model;
pub mod numeric_guard;
pub mod numeric_itn;
pub mod prompt;
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod worker;

pub use entity_guard::verify_and_repair_entity_fidelity;
pub use error::RewriteError;
pub use intent::{SelectionIntent, classify_selection_intent};
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub use model::{
    EosTokenIds, Qwen3Config, Qwen3RewriteModel, RewriteGenerationResult, RewriteQuantConfig,
    RewriteTokenizer, SamplingConfig, VoiceRepairDecision,
};
pub use numeric_guard::{
    contains_candidate_spoken_chinese_number, is_zh_numeral_char,
    verified_numeric_compression_slack, verify_and_repair_numeric_fidelity,
};
pub use numeric_itn::normalize_structured_numeric_itn;
pub use prompt::{
    FollowUpTurn, REWRITE_SYSTEM_PROMPT, SELECTION_INTENT_INSTRUCTION,
    VOICE_SELF_REPAIR_INSTRUCTION, VOICE_UNIFIED_POLISH_INSTRUCTION,
    VOICE_UNIFIED_POLISH_V13_INSTRUCTION, VOICE_UNIFIED_POLISH_V15_INSTRUCTION,
    VOICE_UNIFIED_POLISH_V16_INSTRUCTION, build_qwen3_chatml_prompt, compute_max_tokens,
    format_selection_intent_input, format_voice_self_repair_input,
    format_voice_unified_polish_input, format_voice_unified_polish_input_with_history,
    has_repetition_loop, strip_conversational_wrapper,
};
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub use worker::{
    DEFAULT_IDLE_EXIT_SECS, InboundRewriteCommand, OutboundRewriteEvent, VoiceRepairRpcRequest,
    VoiceRepairRpcResponse, default_repair_socket_path, run_worker_main,
    run_worker_main_with_idle_timeout, try_remote_nightly_review, try_remote_selection_intent_gate,
    try_remote_voice_repair_gate, try_remote_voice_unified_polish,
    try_remote_voice_unified_polish_with_history, try_remote_voice_unified_prepolish_with_history,
};
