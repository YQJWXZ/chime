//! Error types for platform-neutral tensor, config, and tokenizer loading.

use thiserror::Error;

/// Result alias for `chime-tensor`.
pub type Result<T> = std::result::Result<T, TensorError>;

/// Errors raised while loading model configs, tokenizers, or `.safetensors` tensors.
#[derive(Debug, Error)]
pub enum TensorError {
    /// Missing or invalid tensor in `.safetensors` or `config.json`.
    #[error("model weight/config error: {0}")]
    Weights(String),
    /// Underlying filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
