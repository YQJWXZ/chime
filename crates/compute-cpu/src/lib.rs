//! Portable pure-Rust CPU inference for Chime Qwen3/Qwen2.5 reranker bundles.
//!
//! This crate is the non-Apple-Silicon counterpart to `chime-metal`'s reranker engine. It loads
//! native MLX affine-quantized (`4`/`8`-bit group quantization) or dense `F16`/`F32`/`BF16`
//! `.safetensors` bundles and runs the full Qwen3/Qwen2.5 forward pass (`RMSNorm`, `RoPE`, `GQA`,
//! `SwiGLU`) on the CPU to score the same candidate-token sequences as the Metal backend.

#![forbid(unsafe_code)]

mod generator;
#[cfg(test)]
mod generator_tests;
mod model;
#[cfg(test)]
mod tests;
mod weights;

pub use chime_compute::ComputeError;

pub use crate::{generator::CpuQwen3Generator, model::CpuRerankModel};
