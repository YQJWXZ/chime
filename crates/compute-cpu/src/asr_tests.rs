//! Tests for the portable CPU Qwen3-ASR audio encoder + greedy decoder.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::cast_precision_loss
)]

use std::collections::HashMap;

use safetensors::{Dtype, SafeTensors, tensor::TensorView};

use crate::{
    AsrAudioConfig, AsrConfig, AsrQuantConfig, AsrTextConfig, CpuQwen3Asr, GreedyDecodeBias,
};

type RawTensors = HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

fn insert_f32(map: &mut RawTensors, name: &str, shape: Vec<usize>, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    map.insert(name.to_owned(), (Dtype::F32, shape, bytes));
}

fn insert_tensor(map: &mut RawTensors, name: &str, shape: Vec<usize>, values: &[f32]) {
    insert_f32(map, name, shape, values);
}

fn tiny_config() -> AsrConfig {
    AsrConfig {
        format: "chime-qwen3-asr-mlx-v1".to_owned(),
        supports_written_style: false,
        supports_deliver_mode: false,
        quantization: AsrQuantConfig {
            mode: "affine".to_owned(),
            group_size: 4,
            audio_bits: 16,
            embed_bits: 16,
            decoder_bits: 16,
        },
        eos_token_ids: vec![7],
        audio: AsrAudioConfig {
            num_mel_bins: 8,
            d_model: 8,
            downsample_hidden_size: 4,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 16,
            encoder_layers: 1,
            max_source_positions: 32,
            n_window: 50,
            n_window_infer: 400,
            output_dim: 8,
        },
        text: AsrTextConfig {
            vocab_size: 8,
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
        },
    }
}

fn pattern(len: usize, mul: usize, add: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * mul + add) % 13) as f32 - 6.0) * scale)
        .collect()
}

#[allow(clippy::too_many_lines)]
fn tiny_tensors() -> RawTensors {
    let mut raw = RawTensors::new();
    let d = 8usize;
    let inter = 16usize;
    let c = 4usize;
    let a_d = 8usize;
    let a_ffn = 16usize;

    // Audio conv stack.
    insert_tensor(
        &mut raw,
        "audio_tower.conv2d1.weight",
        vec![c, 3, 3, 1],
        &pattern(c * 9, 7, 1, 0.03),
    );
    insert_tensor(
        &mut raw,
        "audio_tower.conv2d1.bias",
        vec![c],
        &pattern(c, 3, 0, 0.02),
    );
    for (idx, in_ch) in [(2usize, c), (3usize, c)] {
        insert_tensor(
            &mut raw,
            &format!("audio_tower.conv2d{idx}.weight"),
            vec![c, 3, 3, in_ch],
            &pattern(c * 9 * in_ch, idx + 3, idx, 0.01),
        );
        insert_tensor(
            &mut raw,
            &format!("audio_tower.conv2d{idx}.bias"),
            vec![c],
            &pattern(c, 3, idx, 0.01),
        );
    }
    // 8 mel bins downsample to 1 frequency frame; conv_out maps 4 channels to d_model 8.
    insert_tensor(
        &mut raw,
        "audio_tower.conv_out.weight",
        vec![a_d, c],
        &pattern(a_d * c, 5, 2, 0.02),
    );

    for i in 0..1usize {
        let p = format!("audio_tower.layers.{i}");
        insert_tensor(
            &mut raw,
            &format!("{p}.self_attn_layer_norm.weight"),
            vec![a_d],
            &vec![1.0; a_d],
        );
        insert_tensor(
            &mut raw,
            &format!("{p}.self_attn_layer_norm.bias"),
            vec![a_d],
            &vec![0.0; a_d],
        );
        insert_tensor(
            &mut raw,
            &format!("{p}.final_layer_norm.weight"),
            vec![a_d],
            &vec![1.0; a_d],
        );
        insert_tensor(
            &mut raw,
            &format!("{p}.final_layer_norm.bias"),
            vec![a_d],
            &vec![0.0; a_d],
        );
        for (name, rows, cols, mul) in [
            ("self_attn.q_proj", a_d, a_d, 3usize),
            ("self_attn.k_proj", a_d, a_d, 5usize),
            ("self_attn.v_proj", a_d, a_d, 7usize),
            ("self_attn.out_proj", a_d, a_d, 9usize),
        ] {
            insert_tensor(
                &mut raw,
                &format!("{p}.{name}.weight"),
                vec![rows, cols],
                &pattern(rows * cols, mul, 1, 0.015),
            );
            insert_tensor(
                &mut raw,
                &format!("{p}.{name}.bias"),
                vec![rows],
                &pattern(rows, mul, 2, 0.01),
            );
        }
        insert_tensor(
            &mut raw,
            &format!("{p}.fc1.weight"),
            vec![a_ffn, a_d],
            &pattern(a_ffn * a_d, 11, 3, 0.01),
        );
        insert_tensor(
            &mut raw,
            &format!("{p}.fc1.bias"),
            vec![a_ffn],
            &pattern(a_ffn, 13, 1, 0.01),
        );
        insert_tensor(
            &mut raw,
            &format!("{p}.fc2.weight"),
            vec![a_d, a_ffn],
            &pattern(a_d * a_ffn, 15, 4, 0.01),
        );
        insert_tensor(
            &mut raw,
            &format!("{p}.fc2.bias"),
            vec![a_d],
            &pattern(a_d, 17, 2, 0.01),
        );
    }
    insert_tensor(
        &mut raw,
        "audio_tower.ln_post.weight",
        vec![a_d],
        &vec![1.0; a_d],
    );
    insert_tensor(
        &mut raw,
        "audio_tower.ln_post.bias",
        vec![a_d],
        &vec![0.0; a_d],
    );
    insert_tensor(
        &mut raw,
        "audio_tower.proj1.weight",
        vec![a_d, a_d],
        &pattern(a_d * a_d, 19, 1, 0.015),
    );
    insert_tensor(
        &mut raw,
        "audio_tower.proj1.bias",
        vec![a_d],
        &pattern(a_d, 21, 2, 0.01),
    );
    insert_tensor(
        &mut raw,
        "audio_tower.proj2.weight",
        vec![a_d, a_d],
        &pattern(a_d * a_d, 23, 3, 0.015),
    );
    insert_tensor(
        &mut raw,
        "audio_tower.proj2.bias",
        vec![a_d],
        &pattern(a_d, 25, 4, 0.01),
    );

    // Tied-embedding Qwen3 text decoder (no lm_head tensor).
    insert_tensor(
        &mut raw,
        "model.embed_tokens.weight",
        vec![8, d],
        &pattern(8 * d, 3, 5, 0.05),
    );
    insert_tensor(&mut raw, "model.norm.weight", vec![d], &vec![1.0; d]);
    insert_tensor(
        &mut raw,
        "model.layers.0.input_layernorm.weight",
        vec![d],
        &vec![1.0; d],
    );
    insert_tensor(
        &mut raw,
        "model.layers.0.post_attention_layernorm.weight",
        vec![d],
        &vec![1.0; d],
    );
    insert_tensor(
        &mut raw,
        "model.layers.0.self_attn.q_norm.weight",
        vec![4],
        &vec![1.0; 4],
    );
    insert_tensor(
        &mut raw,
        "model.layers.0.self_attn.k_norm.weight",
        vec![4],
        &vec![1.0; 4],
    );
    for (name, rows, cols, mul) in [
        ("self_attn.q_proj", d, d, 3usize),
        ("self_attn.k_proj", 4usize, d, 5usize),
        ("self_attn.v_proj", 4usize, d, 7usize),
        ("self_attn.o_proj", d, d, 9usize),
        ("mlp.gate_proj", inter, d, 11usize),
        ("mlp.up_proj", inter, d, 13usize),
        ("mlp.down_proj", d, inter, 15usize),
    ] {
        insert_tensor(
            &mut raw,
            &format!("model.layers.0.{name}.weight"),
            vec![rows, cols],
            &pattern(rows * cols, mul, 1, 0.02),
        );
    }
    raw
}

fn load_tiny() -> CpuQwen3Asr {
    let raw = tiny_tensors();
    let views: Vec<(&str, TensorView<'_>)> = raw
        .iter()
        .map(|(name, (dtype, shape, bytes))| {
            (
                name.as_str(),
                TensorView::new(*dtype, shape.clone(), bytes).expect("valid tensor view"),
            )
        })
        .collect();
    let bytes = safetensors::serialize(views, None).expect("serialize");
    let st = SafeTensors::deserialize(&bytes).expect("deserialize");
    CpuQwen3Asr::load(&st, tiny_config()).expect("load tiny ASR")
}

#[test]
fn encodes_single_and_multi_chunk_mel_into_finite_features() {
    let model = load_tiny();
    let n_mels = 8usize;

    let (single, seq) = model
        .encode_audio(&vec![0.1f32; n_mels * 20], 20)
        .expect("single chunk");
    // 20 -> 10 -> 5 -> 3 convolution frames.
    assert_eq!(seq, 3);
    assert_eq!(single.len(), 3 * 8);
    assert!(single.iter().all(|v| v.is_finite()), "{single:?}");

    let (multi, seq_multi) = model
        .encode_audio(&vec![0.05f32; n_mels * 120], 120)
        .expect("multi chunk");
    // First 100-frame chunk gives 13 CNN frames; trailing 20 gives 3.
    assert_eq!(seq_multi, 16);
    assert_eq!(multi.len(), 16 * 8);
    assert!(multi.iter().all(|v| v.is_finite()), "{multi:?}");
}

#[test]
fn rejects_invalid_mel_inputs() {
    let model = load_tiny();
    assert!(model.encode_audio(&[], 0).is_err());
    assert!(model.encode_audio(&[0.0; 7], 1).is_err());
}

#[test]
fn greedy_decode_mixes_prefix_audio_and_suffix() {
    let mut model = load_tiny();
    let (feats, audio_len) = model
        .encode_audio(&vec![0.02f32; 8 * 8], 8)
        .expect("encode");
    let a = model
        .transcribe_greedy(&[1, 2], &feats, audio_len, &[3, 4], 4, &[7])
        .expect("audio decode");
    let b = model
        .transcribe_greedy(&[1, 2], &feats, audio_len, &[3, 4], 4, &[7])
        .expect("audio decode again");
    assert_eq!(a, b);
    assert!(a.len() <= 4);
    assert!(a.iter().all(|&token| token < 8 && token != 7), "{a:?}");

    let text = model
        .decode_text_greedy(&[1, 4, 5], 3, &[7])
        .expect("text decode");
    assert!(text.len() <= 3);
    assert!(
        text.iter().all(|&token| token < 8 && token != 7),
        "{text:?}"
    );
    assert!(model.transcribe_greedy(&[], &[], 0, &[], 2, &[7]).is_err());
    assert!(
        model
            .transcribe_greedy(&[1], &[0.0; 3], 1, &[], 2, &[7])
            .is_err()
    );
}

#[test]
fn greedy_bias_applies_before_argmax_and_advances_per_emitted_token() {
    struct ForceToken {
        target: u32,
        advanced: Vec<u32>,
    }
    impl GreedyDecodeBias for ForceToken {
        fn apply(&mut self, logits: &mut [f32]) {
            logits[self.target as usize] += 100.0;
        }
        fn advance(&mut self, token: u32) {
            self.advanced.push(token);
        }
    }

    let mut model = load_tiny();
    let (feats, audio_len) = model
        .encode_audio(&vec![0.02f32; 8 * 8], 8)
        .expect("encode");
    let mut bias = ForceToken {
        target: 5,
        advanced: Vec::new(),
    };
    let out = model
        .transcribe_greedy_with_bias(
            &[1, 2],
            &feats,
            audio_len,
            &[3, 4],
            3,
            &[7],
            Some(&mut bias),
        )
        .expect("biased decode");
    assert_eq!(out, vec![5, 5, 5]);
    assert_eq!(bias.advanced, vec![5, 5, 5]);
}
