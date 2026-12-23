//! Portable CPU rewrite golden tests mirroring the Apple Metal tiny-model fixture.
#![cfg(not(any(target_os = "macos", target_os = "ios")))]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]

use std::{collections::HashMap, fs, path::Path};

use chime_rewrite::{
    EosTokenIds, Qwen3Config, Qwen3RewriteModel, RewriteError, RewriteQuantConfig, SamplingConfig,
};
use chime_tensor::{build_gpt2_byte_encoder, f16};
use safetensors::{Dtype, tensor::TensorView};
use tempfile::tempdir;

fn insert_f16(
    map: &mut HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    key: &str,
    shape: Vec<usize>,
    values: &[f32],
) {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect();
    map.insert(key.to_owned(), (Dtype::F16, shape, bytes));
}

fn insert_quant(
    map: &mut HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    prefix: &str,
    rows: usize,
    cols: usize,
    bits: usize,
    group_size: usize,
    values: &[f32],
) {
    let n_groups = cols / group_size;
    let max_q = ((1u32 << bits) - 1) as f32;
    let words_per_row = (cols * bits) / 32;
    let elems_per_word = 32 / bits;
    let mut w_words = vec![0u32; rows * words_per_row];
    let mut scales = Vec::with_capacity(rows * n_groups);
    let mut biases = Vec::with_capacity(rows * n_groups);
    for r in 0..rows {
        let row = &values[r * cols..(r + 1) * cols];
        for grp in 0..n_groups {
            let slice = &row[grp * group_size..(grp + 1) * group_size];
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for &x in slice {
                min_v = min_v.min(x);
                max_v = max_v.max(x);
            }
            let span = max_v - min_v;
            let sc = if span > 1e-7 { span / max_q } else { 1.0 };
            let bi = min_v;
            scales.push(f16::from_f32(sc));
            biases.push(f16::from_f32(bi));
            for (i, &x) in slice.iter().enumerate() {
                let c = grp * group_size + i;
                let q = if span > 1e-7 {
                    ((x - bi) / sc).round().clamp(0.0, max_q) as u32
                } else {
                    0
                };
                let word_idx = r * words_per_row + (c / elems_per_word);
                let shift = (c % elems_per_word) * bits;
                w_words[word_idx] |= q << shift;
            }
        }
    }
    let w_bytes: Vec<u8> = w_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let s_bytes: Vec<u8> = scales.iter().flat_map(|h| h.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = biases.iter().flat_map(|h| h.to_le_bytes()).collect();
    map.insert(
        format!("{prefix}.weight"),
        (Dtype::U32, vec![rows, words_per_row], w_bytes),
    );
    map.insert(
        format!("{prefix}.scales"),
        (Dtype::F16, vec![rows, n_groups], s_bytes),
    );
    map.insert(
        format!("{prefix}.biases"),
        (Dtype::F16, vec![rows, n_groups], b_bytes),
    );
}

fn write_tiny_tokenizer_files(dir: &Path) -> (u32, u32) {
    let enc = build_gpt2_byte_encoder();
    let mut vocab: HashMap<String, u32> = HashMap::new();
    for (i, &ch) in enc.iter().enumerate() {
        vocab.insert(ch.to_string(), i as u32);
    }
    let im_start_id = 256u32;
    let im_end_id = 257u32;
    let endoftext_id = 258u32;
    let think_start_id = 259u32;
    let think_end_id = 260u32;
    vocab.insert("<|im_start|>".into(), im_start_id);
    vocab.insert("<|im_end|>".into(), im_end_id);
    vocab.insert("<|endoftext|>".into(), endoftext_id);
    vocab.insert(" thinking".into(), think_start_id);
    vocab.insert("</think>".into(), think_end_id);
    fs::write(
        dir.join("vocab.json"),
        serde_json::to_string(&vocab).unwrap(),
    )
    .unwrap();
    fs::write(dir.join("merges.txt"), "#version: 0.2\n").unwrap();
    (im_end_id, endoftext_id)
}

fn insert_tiny_layer_weights(
    tensors: &mut HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    cfg: &Qwen3Config,
    layer_idx: usize,
) {
    let d_model = cfg.hidden_size;
    let ff_dim = cfg.intermediate_size;
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let head_dim = cfg.effective_head_dim();
    let g = 64usize;

    let norm_ones = vec![1.0f32; d_model];
    let head_ones = vec![1.0f32; head_dim];
    let q_zeros = vec![0.0f32; (n_heads * head_dim) * d_model];
    let kv_zeros = vec![0.0f32; (n_kv * head_dim) * d_model];
    let proj_zeros = vec![0.0f32; d_model * d_model];
    let mlp_zeros = vec![0.0f32; ff_dim * d_model];

    let p = format!("model.layers.{layer_idx}");
    insert_f16(
        tensors,
        &format!("{p}.input_layernorm.weight"),
        vec![d_model],
        &norm_ones,
    );
    insert_quant(
        tensors,
        &format!("{p}.self_attn.q_proj"),
        n_heads * head_dim,
        d_model,
        4,
        g,
        &q_zeros,
    );
    insert_f16(
        tensors,
        &format!("{p}.self_attn.q_norm.weight"),
        vec![head_dim],
        &head_ones,
    );
    insert_quant(
        tensors,
        &format!("{p}.self_attn.k_proj"),
        n_kv * head_dim,
        d_model,
        4,
        g,
        &kv_zeros,
    );
    insert_f16(
        tensors,
        &format!("{p}.self_attn.k_norm.weight"),
        vec![head_dim],
        &head_ones,
    );
    insert_quant(
        tensors,
        &format!("{p}.self_attn.v_proj"),
        n_kv * head_dim,
        d_model,
        4,
        g,
        &kv_zeros,
    );
    insert_quant(
        tensors,
        &format!("{p}.self_attn.o_proj"),
        d_model,
        n_heads * head_dim,
        4,
        g,
        &proj_zeros,
    );
    insert_f16(
        tensors,
        &format!("{p}.post_attention_layernorm.weight"),
        vec![d_model],
        &norm_ones,
    );
    insert_quant(
        tensors,
        &format!("{p}.mlp.gate_proj"),
        ff_dim,
        d_model,
        4,
        g,
        &mlp_zeros,
    );
    insert_quant(
        tensors,
        &format!("{p}.mlp.up_proj"),
        ff_dim,
        d_model,
        4,
        g,
        &mlp_zeros,
    );
    insert_quant(
        tensors,
        &format!("{p}.mlp.down_proj"),
        d_model,
        ff_dim,
        4,
        g,
        &mlp_zeros,
    );
}

fn build_tiny_weights(
    cfg: &Qwen3Config,
    im_end_id: u32,
) -> HashMap<String, (Dtype, Vec<usize>, Vec<u8>)> {
    let vocab_size = cfg.vocab_size;
    let d_model = cfg.hidden_size;
    let g = 64usize;

    let tok_o = usize::from(b'O');
    let tok_k = usize::from(b'K');
    let tok_excl = usize::from(b'!');
    let mut embed = vec![0.0f32; vocab_size * d_model];
    for id in 0..vocab_size {
        embed[id * d_model + (id % d_model)] = 1.0;
    }
    let nl = usize::from(b'\n');
    for row in [nl, tok_o, tok_k, tok_excl] {
        for c in 0..d_model {
            embed[row * d_model + c] = 0.0;
        }
    }
    embed[nl * d_model] = 1.0;
    embed[tok_o * d_model + 1] = 1.0;
    embed[tok_k * d_model + 2] = 1.0;
    embed[tok_excl * d_model + 3] = 1.0;

    let mut lm_head = vec![0.0f32; vocab_size * d_model];
    lm_head[tok_o * d_model] = 8.0;
    lm_head[tok_k * d_model + 1] = 8.0;
    lm_head[tok_excl * d_model + 2] = 8.0;
    lm_head[(im_end_id as usize) * d_model + 3] = 8.0;

    let norm_ones = vec![1.0f32; d_model];
    let mut tensors: HashMap<String, (Dtype, Vec<usize>, Vec<u8>)> = HashMap::new();
    insert_quant(
        &mut tensors,
        "model.embed_tokens",
        vocab_size,
        d_model,
        8,
        g,
        &embed,
    );
    insert_f16(&mut tensors, "model.norm.weight", vec![d_model], &norm_ones);
    insert_quant(&mut tensors, "lm_head", vocab_size, d_model, 8, g, &lm_head);
    for l in 0..cfg.num_hidden_layers {
        insert_tiny_layer_weights(&mut tensors, cfg, l);
    }
    tensors
}

fn write_tiny_qwen3_model(dir: &Path) {
    let (im_end_id, endoftext_id) = write_tiny_tokenizer_files(dir);
    let cfg = Qwen3Config {
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 1,
        num_key_value_heads: 1,
        head_dim: Some(64),
        vocab_size: 264,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        tie_word_embeddings: false,
        eos_token_id: Some(EosTokenIds::Multiple(vec![im_end_id, endoftext_id])),
        quantization: Some(RewriteQuantConfig {
            group_size: 64,
            bits: 4,
            embed_bits: Some(8),
            embed_group_size: Some(64),
        }),
        quantization_config: None,
    };
    fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let tensors = build_tiny_weights(&cfg, im_end_id);
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .filter_map(|(k, (dtype, shape, data))| {
            TensorView::new(*dtype, shape.clone(), data)
                .ok()
                .map(|tv| (k.as_str(), tv))
        })
        .collect();
    let bytes = safetensors::serialize(views, None).unwrap();
    fs::write(dir.join("model.safetensors"), bytes).unwrap();
}

#[test]
fn synthetic_tiny_qwen3_streams_and_cancels_on_cpu() {
    let tmp = tempdir().unwrap();
    write_tiny_qwen3_model(tmp.path());

    let model = Qwen3RewriteModel::load(tmp.path()).expect("CPU model loads");
    assert!(!model.is_native_metal());
    assert_eq!(model.tokenizer().encode_chatml("OK!").len(), 3);

    let mut streamed = String::new();
    let mut delta_calls = 0usize;
    let res = model
        .generate_stream(
            "rough draft",
            "polish this",
            &[],
            &SamplingConfig::greedy(),
            |chunk| {
                streamed.push_str(chunk);
                delta_calls += 1;
                true
            },
        )
        .expect("CPU generate_stream succeeds");
    assert_eq!(streamed, "OK!");
    assert_eq!(res.raw_text, "OK!");
    assert_eq!(res.final_text, "OK!");
    assert_eq!(res.tokens_generated, 3);
    assert_eq!(delta_calls, 3);
    assert!(!res.stopped_by_repetition_guard);

    let mut cancel_seen = String::new();
    let cancelled = model.generate_stream(
        "rough draft",
        "polish this",
        &[],
        &SamplingConfig::greedy(),
        |chunk| {
            cancel_seen.push_str(chunk);
            false
        },
    );
    assert!(matches!(cancelled, Err(RewriteError::Cancelled)));
    assert_eq!(cancel_seen, "O");

    let sampled = model
        .generate_stream(
            "rough draft",
            "polish this",
            &[],
            &SamplingConfig {
                temperature: 0.2,
                top_p: 0.9,
                seed: 7,
                max_tokens: Some(8),
            },
            |_| true,
        )
        .expect("sampled CPU decode succeeds");
    assert!(sampled.tokens_generated <= 8);
}

#[test]
fn missing_weights_reports_clear_error() {
    let tmp = tempdir().unwrap();
    let err = Qwen3RewriteModel::load(tmp.path()).expect_err("missing config must fail");
    assert!(matches!(err, RewriteError::InvalidPack(_)));
}
