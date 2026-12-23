//! Shared error type returned by compute backends.

use thiserror::Error;

/// Errors raised while loading or running an inference backend.
#[derive(Debug, Error)]
pub enum ComputeError {
    /// Invalid model configuration or vocabulary JSON.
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
    /// Runtime failure reported by a concrete backend (for example Metal execution).
    #[error("compute backend error: {0}")]
    Backend(String),
}
