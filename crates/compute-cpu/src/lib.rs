//! Portable pure-Rust CPU inference for Chime reranker, rewrite, and ASR Qwen3 models.
//!
//! This crate is the non-Apple-Silicon counterpart to `chime-metal`: it loads native MLX affine-
//! quantized (`4`/`8`-bit group quantization) or dense `F16`/`F32`/`BF16` `.safetensors` bundles
//! and runs the full Qwen3/Qwen2.5 forward pass (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`) on CPU for
//! reranking, causal generation, and `Qwen3-ASR` audio encoding/transcription.

#![deny(unsafe_op_in_unsafe_fn)]

mod asr;
#[cfg(test)]
mod asr_tests;
mod generator;
#[cfg(test)]
mod generator_tests;
mod model;
mod simd;
#[cfg(test)]
mod tests;
mod weights;

pub use chime_compute::ComputeError;

pub use crate::{
    asr::{
        AsrAudioConfig, AsrConfig, AsrQuantConfig, AsrTextConfig, CpuQwen3Asr, GreedyDecodeBias,
    },
    generator::CpuQwen3Generator,
    model::CpuRerankModel,
};
