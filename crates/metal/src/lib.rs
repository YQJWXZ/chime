//! Zero-MLX native Apple Metal 3.1 AOT inference runtime for Chime (`clade:RFC-66`).
//!
//! Isolates the minimal `objc2-metal` `unsafe` FFI boundary in one crate so all higher-level
//! Chime crates remain `#![forbid(unsafe_code)]`.

#![cfg(any(target_os = "macos", target_os = "ios"))]

pub mod asr;
/// Re-export of the platform-neutral BPE tokenizer (`chime-tensor`) for API compatibility.
pub mod bpe {
    pub use chime_tensor::bpe::*;
}
pub mod buffer;
pub mod context;
pub mod error;
pub mod heads;
pub mod loader;
pub mod lora;
pub mod lora_trainer;
pub mod model;
pub mod qwen3;

pub use chime_tensor::{
    ByteLevelBpe, F32TensorMap, ModelConfig as MetalModelConfig, QuantConfig as MetalQuantConfig,
    TensorError, build_gpt2_byte_encoder, load_optional_tensors_f32, load_tensor_f32,
    pretokenize_qwen3,
};
pub use half::f16;

pub use crate::{
    asr::{
        AsrAudioConfig, AsrQuantConfig, AsrTextConfig, AsrVoiceConfig, MetalAsrAudioCache,
        MetalQwen3Asr, asr_feat_out_len,
    },
    buffer::{ARENA_ALIGN, BufferView, MetalBuffer, ScratchArena, StorageMode},
    context::{CommandBatch, ComputePipeline, MetalContext},
    error::{MetalError, Result},
    heads::{MetalEagleHead, MetalLoraRouterHead, MetalSmartPunctHead},
    loader::{
        LoadedBi12lWeights, LoadedQwen3Weights, MetalQwen3Layer, QuantLinear, load_qwen3_weights,
    },
    lora::{MetalLoraAdapter, MetalLoraLayer, MetalLoraPair},
    lora_trainer::{
        HiddenSupervisionSample, MicroLoraTrainConfig, MicroLoraTrainStats,
        train_bi12l_micro_lora_from_hidden, train_bi12l_micro_lora_on_metal,
    },
    model::{MetalBeamKv, MetalBi12lModel},
    qwen3::{MetalBidirQwen3, MetalCausalQwen3},
};
