//! Tests for the portable CPU Qwen3 causal generator.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::cast_precision_loss
)]

use std::{collections::HashMap, fs, path::Path};

use chime_tensor::ModelConfig;
use safetensors::{Dtype, tensor::TensorView};
use tempfile::tempdir;

use crate::CpuQwen3Generator;

type RawTensors = HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

fn insert_f32(map: &mut RawTensors, name: &str, shape: Vec<usize>, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    map.insert(name.to_owned(), (Dtype::F32, shape, bytes));
}

fn write_safetensors(path: &Path, raw: &RawTensors) {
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
    fs::write(path, bytes).expect("write safetensors");
}

fn tiny_config() -> ModelConfig {
    ModelConfig {
        vocab_size: 6,
        hidden_size: 8,
        intermediate_size: 16,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        snlm_log_z: None,
        tie_word_embeddings: Some(false),
        quantization: None,
        quantization_config: None,
    }
}

#[allow(clippy::too_many_lines)]
fn tiny_tensors() -> RawTensors {
    let mut raw = RawTensors::new();
    let d = 8usize;
    let inter = 16usize;

    // 6 x 8 embeddings with distinct values.
    let embed: Vec<f32> = (0..6 * d).map(|i| ((i % 13) as f32 - 6.0) * 0.07).collect();
    insert_f32(&mut raw, "model.embed_tokens.weight", vec![6, d], &embed);

    let ones = vec![1.0f32; d];
    insert_f32(&mut raw, "model.norm.weight", vec![d], &ones);
    insert_f32(
        &mut raw,
        "model.layers.0.input_layernorm.weight",
        vec![d],
        &ones,
    );
    insert_f32(
        &mut raw,
        "model.layers.0.post_attention_layernorm.weight",
        vec![d],
        &ones,
    );
    let head_ones = vec![1.0f32; 4];
    insert_f32(
        &mut raw,
        "model.layers.0.self_attn.q_norm.weight",
        vec![4],
        &head_ones,
    );
    insert_f32(
        &mut raw,
        "model.layers.0.self_attn.k_norm.weight",
        vec![4],
        &head_ones,
    );

    let diag = |rows: usize, cols: usize, scale: f32| -> Vec<f32> {
        let mut m = vec![0.0f32; rows * cols];
        for i in 0..rows.min(cols) {
            m[i * cols + i] = scale;
        }
        m
    };
    let small: Vec<f32> = (0..8 * 8)
        .map(|i| ((i * 7) % 11) as f32 * 0.015 - 0.05)
        .collect();
    insert_f32(
        &mut raw,
        "model.layers.0.self_attn.q_proj.weight",
        vec![8, 8],
        &small,
    );
    let k_small: Vec<f32> = (0..4 * 8)
        .map(|i| ((i * 5) % 9) as f32 * 0.02 - 0.04)
        .collect();
    insert_f32(
        &mut raw,
        "model.layers.0.self_attn.k_proj.weight",
        vec![4, 8],
        &k_small,
    );
    let v_small: Vec<f32> = (0..4 * 8)
        .map(|i| ((i * 3) % 7) as f32 * 0.025 - 0.03)
        .collect();
    insert_f32(
        &mut raw,
        "model.layers.0.self_attn.v_proj.weight",
        vec![4, 8],
        &v_small,
    );
    insert_f32(
        &mut raw,
        "model.layers.0.self_attn.o_proj.weight",
        vec![8, 8],
        &diag(8, 8, 0.4),
    );

    let gate: Vec<f32> = (0..inter * d)
        .map(|i| ((i * 11) % 17) as f32 * 0.01 - 0.08)
        .collect();
    let up: Vec<f32> = (0..inter * d)
        .map(|i| ((i * 13) % 19) as f32 * 0.01 - 0.09)
        .collect();
    let down: Vec<f32> = (0..d * inter)
        .map(|i| ((i * 17) % 23) as f32 * 0.008 - 0.09)
        .collect();
    insert_f32(
        &mut raw,
        "model.layers.0.mlp.gate_proj.weight",
        vec![inter, d],
        &gate,
    );
    insert_f32(
        &mut raw,
        "model.layers.0.mlp.up_proj.weight",
        vec![inter, d],
        &up,
    );
    insert_f32(
        &mut raw,
        "model.layers.0.mlp.down_proj.weight",
        vec![d, inter],
        &down,
    );

    let lm_head: Vec<f32> = (0..6 * d)
        .map(|i| ((i * 3) % 7) as f32 * 0.02 - 0.06)
        .collect();
    insert_f32(&mut raw, "lm_head.weight", vec![6, d], &lm_head);
    raw
}

fn write_bundle(dir: &Path) -> ModelConfig {
    let config = tiny_config();
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&config).expect("serialize config"),
    )
    .expect("write config");
    write_safetensors(&dir.join("model.safetensors"), &tiny_tensors());
    config
}

#[test]
fn prefill_returns_finite_logits_and_is_reproducible() {
    let dir = tempdir().expect("tempdir");
    let _ = write_bundle(dir.path());
    let mut model = CpuQwen3Generator::load_dir(dir.path()).expect("load generator");

    let logits_a = model.prefill(&[0, 1, 2]).expect("prefill");
    assert_eq!(logits_a.len(), 6);
    assert!(logits_a.iter().all(|v| v.is_finite()), "{logits_a:?}");
    assert_eq!(model.cached_tokens(), 3);

    let logits_b = model.prefill(&[0, 1, 2]).expect("prefill again");
    assert_eq!(logits_a, logits_b);
}

#[test]
fn prefix_cache_reuses_common_tokens_and_matches_fresh_prefill() {
    let dir = tempdir().expect("tempdir");
    let _ = write_bundle(dir.path());
    let mut expected = CpuQwen3Generator::load_dir(dir.path()).expect("load expected");
    let mut cached = CpuQwen3Generator::load_dir(dir.path()).expect("load cached");

    let max_diff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };

    let want = expected.prefill(&[0, 1, 2, 3, 4, 5]).expect("prefill full");
    cached
        .prefill_reusing_prefix(&[0, 1, 2])
        .expect("warm prefix");
    assert_eq!(cached.cached_prefix_tokens(), 3);
    let got = cached
        .prefill_reusing_prefix(&[0, 1, 2, 3, 4, 5])
        .expect("prefill suffix");
    assert_eq!(cached.cached_tokens(), 6);
    assert_eq!(cached.cached_prefix_tokens(), 6);
    assert!(
        max_diff(&want, &got) < 1e-5,
        "cached prompt diverged: {}",
        max_diff(&want, &got)
    );

    // Diverging prompt: only the shared [0, 1] prefix is reused.
    expected.reset_cache();
    let want = expected.prefill(&[0, 1, 4, 3]).expect("prefill diverged");
    let got = cached
        .prefill_reusing_prefix(&[0, 1, 4, 3])
        .expect("prefill diverged cached");
    assert_eq!(cached.cached_tokens(), 4);
    assert_eq!(cached.cached_prefix_tokens(), 4);
    assert!(max_diff(&want, &got) < 1e-5);

    // Repeating the exact same prompt still evaluates the final token and matches.
    let repeated = cached
        .prefill_reusing_prefix(&[0, 1, 4, 3])
        .expect("prefill repeated");
    assert_eq!(cached.cached_tokens(), 4);
    assert!(max_diff(&want, &repeated) < 1e-5);

    cached.reset_cache();
    assert_eq!(cached.cached_tokens(), 0);
    assert_eq!(cached.cached_prefix_tokens(), 0);
}

#[test]
fn incremental_forward_matches_prefill() {
    let dir = tempdir().expect("tempdir");
    let _ = write_bundle(dir.path());
    let mut model = CpuQwen3Generator::load_dir(dir.path()).expect("load generator");

    let prefilled = model.prefill(&[0, 1, 2]).expect("prefill");
    model.reset_cache();
    assert_eq!(model.cached_tokens(), 0);
    let a = model.forward_token(0).expect("token 0");
    assert_eq!(a.len(), 6);
    let _ = model.forward_token(1).expect("token 1");
    let last = model.forward_token(2).expect("token 2");
    assert_eq!(model.cached_tokens(), 3);
    assert_eq!(prefilled, last);
}

#[test]
fn context_changes_next_token_logits() {
    let dir = tempdir().expect("tempdir");
    let _ = write_bundle(dir.path());
    let mut model = CpuQwen3Generator::load_dir(dir.path()).expect("load generator");

    let one = model.prefill(&[0]).expect("prefill one");
    model.reset_cache();
    let two = model.prefill(&[0, 1]).expect("prefill two");
    assert_ne!(one, two);
}

#[test]
fn lora_adapter_changes_logits_and_zero_adapter_is_identity() {
    let dir = tempdir().expect("tempdir");
    let _ = write_bundle(dir.path());
    let mut base_model = CpuQwen3Generator::load_dir(dir.path()).expect("load base");
    let base_logits = base_model.prefill(&[0, 1]).expect("base logits");

    // Non-zero rank-2 adapter on v_proj: scale alpha/rank = 4/2 = 2.0.
    let mut lora = RawTensors::new();
    let rank = 2usize;
    let a: Vec<f32> = (0..rank * 8).map(|i| (i as f32 + 1.0) * 0.02).collect();
    let b: Vec<f32> = (0..4 * rank)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.03)
        .collect();
    insert_f32(
        &mut lora,
        "model.layers.0.self_attn.v_proj.lora_A",
        vec![rank, 8],
        &a,
    );
    insert_f32(
        &mut lora,
        "model.layers.0.self_attn.v_proj.lora_B",
        vec![4, rank],
        &b,
    );
    write_safetensors(&dir.path().join("rewrite_lora.safetensors"), &lora);
    fs::write(
        dir.path().join("rewrite_lora_config.json"),
        r#"{"rank": 2.0, "alpha": 4.0}"#,
    )
    .expect("write lora config");

    let mut lora_model = CpuQwen3Generator::load_dir(dir.path()).expect("load lora");
    let lora_logits = lora_model.prefill(&[0, 1]).expect("lora logits");
    assert!(lora_logits.iter().all(|v| v.is_finite()));
    assert_ne!(base_logits, lora_logits);

    // Explicit zero `scale` must leave the base model unchanged.
    fs::write(
        dir.path().join("rewrite_lora_config.json"),
        r#"{"rank": 2.0, "alpha": 4.0, "scale": 0.0}"#,
    )
    .expect("write zero-scale config");
    let mut zero_model = CpuQwen3Generator::load_dir(dir.path()).expect("load zero lora");
    let zero_logits = zero_model.prefill(&[0, 1]).expect("zero lora logits");
    assert_eq!(base_logits, zero_logits);
}

#[test]
fn rejects_out_of_range_token() {
    let dir = tempdir().expect("tempdir");
    let _ = write_bundle(dir.path());
    let mut model = CpuQwen3Generator::load_dir(dir.path()).expect("load generator");
    let err = model.forward_token(99).expect_err("must reject token");
    assert!(matches!(err, crate::ComputeError::InvalidInput(_)));
}
