//! Error types for offline native Metal 3.1 selected-text voice rewriting and worker IPC.

use std::io;

use thiserror::Error;

/// Errors produced by `chime-rewrite`.
#[derive(Debug, Error)]
pub enum RewriteError {
    /// Model directory or required pack file is missing or invalid.
    #[error("invalid rewrite model pack: {0}")]
    InvalidPack(String),
    /// Failed to parse JSON metadata, config, or tokenizer tables.
    #[error("rewrite metadata parse error: {0}")]
    Parse(String),
    /// Native Metal 3.1 tensor or operator failure.
    #[error("Metal rewrite inference error: {0}")]
    Mlx(String),
    /// Portable CPU inference failure.
    #[error("CPU rewrite inference error: {0}")]
    Compute(String),
    /// Filesystem or worker stdio I/O failure.
    #[error("rewrite I/O error: {0}")]
    Io(#[from] io::Error),
    /// NDJSON worker protocol error.
    #[error("rewrite worker protocol error: {0}")]
    Protocol(String),
    /// Active generation was cancelled by host request or shutdown.
    #[error("rewrite generation cancelled")]
    Cancelled,
}

impl From<chime_tensor::TensorError> for RewriteError {
    fn from(err: chime_tensor::TensorError) -> Self {
        match err {
            chime_tensor::TensorError::Weights(msg) => Self::InvalidPack(msg),
            chime_tensor::TensorError::Io(e) => Self::Io(e),
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl From<chime_metal::MetalError> for RewriteError {
    fn from(err: chime_metal::MetalError) -> Self {
        match err {
            chime_metal::MetalError::Weights(msg) => Self::InvalidPack(msg),
            other => Self::Mlx(other.to_string()),
        }
    }
}

impl From<serde_json::Error> for RewriteError {
    fn from(err: serde_json::Error) -> Self {
        Self::Parse(err.to_string())
    }
}
