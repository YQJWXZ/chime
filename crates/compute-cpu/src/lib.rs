//! Portable pure-Rust CPU inference for Chime Qwen3/Qwen2.5 reranker bundles.
//!
//! This crate is the non-Apple-Silicon counterpart to `chime-metal`'s reranker engine. It loads
//! native MLX affine-quantized (`4`/`8`-bit group quantization) or dense `F16`/`F32`/`BF16`
//! `.safetensors` bundles and runs the full Qwen3/Qwen2.5 forward pass (`RMSNorm`, `RoPE`, `GQA`,
//! `SwiGLU`) on the CPU to score the same candidate-token sequences as the Metal backend.

#![forbid(unsafe_code)]

mod model;
#[cfg(test)]
mod tests;
mod weights;

use thiserror::Error;

pub use crate::model::CpuRerankModel;

/// Errors raised while loading or running a CPU reranker model.
#[derive(Debug, Error)]
pub enum ComputeError {
    /// Invalid `config.json` or `vocab.json`.
    #[error("invalid model JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// Underlying filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Invalid or missing tensor weights, or unsupported model layout.
    #[error("model weight error: {0}")]
    Weights(String),
    /// Invalid input token sequence, candidate list, or configuration.
    #[error("invalid input: {0}")]
    InvalidInput(String),
}
