//! Platform-neutral model assets shared by Chime inference backends.
//!
//! This crate contains everything needed to read Chime's model bundles without touching a specific
//! GPU runtime:
//! - [`ByteLevelBpe`] tokenizer shared by keyboard rerankers, ASR, and rewrite models;
//! - [`ModelConfig`] / [`QuantConfig`] parsed from `config.json`;
//! - host-side `.safetensors` decoding helpers ([`load_tensor_f32`],
//!   [`load_optional_tensors_f32`]).

pub mod bpe;
pub mod config;
pub mod error;
pub mod weights;

pub use half::f16;

pub use crate::{
    bpe::{ByteLevelBpe, build_gpt2_byte_encoder, pretokenize_qwen3},
    config::{ModelConfig, QuantConfig},
    error::{Result, TensorError},
    weights::{F32TensorMap, load_optional_tensors_f32, load_tensor_f32},
};
