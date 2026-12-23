//! Integration tests for the portable CPU reranker forward pass and scoring semantics.

#![allow(
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use chime_tensor::TinyModelBuilder;

use crate::{ComputeError, CpuRerankModel};

fn demo_model() -> (tempfile::TempDir, CpuRerankModel) {
    let dir = tempfile::tempdir().expect("tempdir");
    TinyModelBuilder::write_demo_bundle(dir.path(), &[("端侧", "量化")]).expect("demo bundle");
    let model = CpuRerankModel::load_dir(dir.path()).expect("load model");
    (dir, model)
}

#[test]
fn ranks_associated_candidate_above_unrelated_candidate() {
    let (_dir, model) = demo_model();
    let vocab = model.vocab();
    let prefix = vocab.encode("端侧", true);
    let target = vocab.encode("量化", false);
    let other = vocab.encode("亮化", false);
    let scores = model
        .score_candidates(&prefix, &[target, other])
        .expect("score");
    assert_eq!(scores.len(), 2);
    assert!(scores.iter().all(|s| s.is_finite()), "scores={scores:?}");
    assert!(
        scores[0] > scores[1] + 1.0,
        "associated candidate should outrank unrelated one, scores={scores:?}"
    );
}

#[test]
fn rerank_backend_trait_dispatches_to_cpu_model() {
    use chime_compute::{RerankBackend, RerankBackendKind, RerankRequest};

    let (_dir, model) = demo_model();
    let vocab = model.vocab();
    let prefix = vocab.encode("端侧", true);
    let candidates = vec![vocab.encode("量化", false), vocab.encode("亮化", false)];
    let expected = model
        .score_candidates(&prefix, &candidates)
        .expect("inherent score");
    let mut backend = model;
    assert_eq!(backend.kind(), RerankBackendKind::Cpu);
    let request = RerankRequest {
        prefix_ids: &prefix,
        candidate_ids: &candidates,
        closure_ids: &[],
        closure_weight: 0.0,
    };
    let actual =
        RerankBackend::score_candidates_with_closure(&mut backend, &request).expect("trait score");
    assert_eq!(actual, expected);
    let default_scores = RerankBackend::score_candidates(&mut backend, &prefix, &candidates)
        .expect("default trait score");
    assert_eq!(default_scores, expected);
}

#[test]
fn no_closure_score_equals_manual_next_token_logprob_sum() {
    let (_dir, model) = demo_model();
    let vocab = model.vocab();
    let prefix = vocab.encode("端侧", true);
    let candidate = vocab.encode("量化模型", false);
    let scores = model
        .score_candidates(&prefix, std::slice::from_ref(&candidate))
        .expect("score");
    let mut manual = 0.0f32;
    for (i, &token) in candidate.iter().enumerate() {
        let mut context = prefix.clone();
        context.extend_from_slice(&candidate[..i]);
        manual += model
            .logprob_of_next_token(&context, token)
            .expect("next token logprob");
    }
    assert!(
        (scores[0] - manual).abs() < 1e-4,
        "score={} manual={}",
        scores[0],
        manual
    );
}

#[test]
fn closure_weight_adds_clamped_logsumexp_over_closure_tokens() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_dense_bundle(dir.path(), false);
    let model = CpuRerankModel::load_dir(dir.path()).expect("load dense model");
    let prefix = vec![0u32, 2];
    let candidate = vec![2u32];
    let closure_ids = vec![2u32, 3u32];
    let no_closure = model
        .score_candidates(&prefix, std::slice::from_ref(&candidate))
        .expect("score");
    let weight = 0.7f32;
    let with_closure = model
        .score_candidates_with_closure(
            &prefix,
            std::slice::from_ref(&candidate),
            &closure_ids,
            weight,
        )
        .expect("score with closure");

    let mut sequence = prefix.clone();
    sequence.extend_from_slice(&candidate);
    let probs: Vec<f32> = closure_ids
        .iter()
        .map(|&id| model.logprob_of_next_token(&sequence, id).expect("logprob"))
        .collect();
    let max = probs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = probs.iter().map(|&p| (p - max).exp()).sum();
    let lse = (max + sum.ln()).clamp(-9.5, 0.0);
    let expected = no_closure[0] + weight * lse;
    assert!(
        (with_closure[0] - expected).abs() < 1e-4,
        "with_closure={} expected={expected} (base={} lse={lse})",
        with_closure[0],
        no_closure[0]
    );
    assert!(
        (with_closure[0] - no_closure[0]).abs() > 0.1,
        "closure should be active on the dense fixture: base={} with={}",
        no_closure[0],
        with_closure[0]
    );

    let empty_closure = model
        .score_candidates_with_closure(&prefix, std::slice::from_ref(&candidate), &[], weight)
        .expect("empty closure");
    assert!((empty_closure[0] - no_closure[0]).abs() < 1e-6);
}

#[test]
fn alternating_prefixes_reuse_cached_kv_without_stale_state() {
    let (_dir, model) = demo_model();
    let vocab = model.vocab();
    let prefix_a = vocab.encode("端侧", true);
    let prefix_b = vocab.encode("今天", true);
    let candidates_a = vec![vocab.encode("量化", false), vocab.encode("亮化", false)];
    let candidates_b = vec![vocab.encode("使用", false), vocab.encode("模型", false)];

    let a1 = model
        .score_candidates(&prefix_a, &candidates_a)
        .expect("score a1");
    let b1 = model
        .score_candidates(&prefix_b, &candidates_b)
        .expect("score b1");
    let a2 = model
        .score_candidates(&prefix_a, &candidates_a)
        .expect("score a2");
    let b2 = model
        .score_candidates(&prefix_b, &candidates_b)
        .expect("score b2");
    assert_eq!(a1, a2);
    assert_eq!(b1, b2);
    assert_ne!(a1, b1);
}

#[test]
fn reverse_tags_within_boundary() {
    let (_dir, model) = demo_model();
    let vocab = model.vocab();
    let prefix = vocab.encode("端侧", true);
    let candidates = vec![vocab.encode("量化", false), vocab.encode("量化模型", false)];
    let forward = model
        .score_candidates(&prefix, &candidates)
        .expect("forward");
    let reverse = model
        .score_candidates(&prefix, &[candidates[1].clone(), candidates[0].clone()])
        .expect("reverse");
    assert!((forward[0] - reverse[1]).abs() < 1e-6);
    assert!((forward[1] - reverse[0]).abs() < 1e-6);
}

#[test]
fn preserves_candidate_order_and_rejects_invalid_inputs() {
    let (_dir, model) = demo_model();
    let vocab = model.vocab();
    let prefix = vocab.encode("端侧", true);
    let target = vocab.encode("量化", false);
    let other = vocab.encode("亮化", false);
    let forward = model
        .score_candidates(&prefix, &[target.clone(), other.clone()])
        .expect("forward");
    let reverse = model
        .score_candidates(&prefix, &[other, target])
        .expect("reverse");
    assert!((forward[0] - reverse[1]).abs() < 1e-6);
    assert!((forward[1] - reverse[0]).abs() < 1e-6);

    let empty = model
        .score_candidates(&prefix, &[Vec::new()])
        .expect("empty candidate");
    assert_eq!(empty, vec![0.0]);

    let empty_prefix = model.score_candidates(&[], &[vocab.encode("量化", false)]);
    assert!(matches!(empty_prefix, Err(ComputeError::InvalidInput(_))));

    let bad_token = model.score_candidates(
        &prefix,
        &[vec![u32::try_from(vocab.len()).expect("fits") + 100]],
    );
    assert!(matches!(bad_token, Err(ComputeError::InvalidInput(_))));
}

#[test]
fn cpu_reference_golden_scores_match_fixture() {
    let dir = tempfile::tempdir().expect("tempdir");
    TinyModelBuilder::write_demo_bundle(
        dir.path(),
        &[("端侧", "量化"), ("今天", "使用"), ("使用", "模型")],
    )
    .expect("demo bundle");
    let model = CpuRerankModel::load_dir(dir.path()).expect("load model");
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../testdata/tiny_demo_golden.json"))
            .expect("valid fixture JSON");
    let cases = fixture["cases"].as_array().expect("cases array");
    assert_ne!(cases.len(), 0);
    for case in cases {
        let prefix: Vec<u32> = case["prefix_ids"]
            .as_array()
            .expect("prefix")
            .iter()
            .map(|v| u32::try_from(v.as_u64().expect("u64")).expect("u32"))
            .collect();
        let candidates: Vec<Vec<u32>> = case["candidate_ids"]
            .as_array()
            .expect("candidates")
            .iter()
            .map(|cand| {
                cand.as_array()
                    .expect("candidate")
                    .iter()
                    .map(|v| u32::try_from(v.as_u64().expect("u64")).expect("u32"))
                    .collect()
            })
            .collect();
        let closure: Vec<u32> = case["closure_ids"]
            .as_array()
            .expect("closure")
            .iter()
            .map(|v| u32::try_from(v.as_u64().expect("u64")).expect("u32"))
            .collect();
        let weight = case["closure_weight"].as_f64().expect("weight") as f32;
        let expected: Vec<f32> = case["scores"]
            .as_array()
            .expect("scores")
            .iter()
            .map(|v| v.as_f64().expect("score") as f32)
            .collect();
        let tolerance = case["tolerance"].as_f64().expect("tolerance") as f32;
        let actual = model
            .score_candidates_with_closure(&prefix, &candidates, &closure, weight)
            .expect("score");
        assert_eq!(actual.len(), expected.len());
        for (idx, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (a - e).abs() <= tolerance,
                "case {case:?} candidate {idx}: actual={a} expected={e}"
            );
        }
    }
}

#[test]
fn rejects_truncated_or_invalid_bundle() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("config.json"), b"{}").expect("write");
    assert!(CpuRerankModel::load_dir(dir.path()).is_err());

    let (_demo_dir, _model) = demo_model();
    let bad = tempfile::tempdir().expect("tempdir");
    TinyModelBuilder::write_demo_bundle(bad.path(), &[]).expect("bundle");
    std::fs::write(bad.path().join("model.safetensors"), b"not safetensors").expect("write");
    assert!(matches!(
        CpuRerankModel::load_dir(bad.path()),
        Err(ComputeError::Weights(_))
    ));
}

#[allow(clippy::too_many_lines)]
fn write_dense_bundle(dir: &std::path::Path, f16_weights: bool) {
    use std::collections::HashMap;

    use chime_tensor::{ModelConfig, f16};
    use safetensors::{Dtype, tensor::TensorView};

    let d = 4usize;
    let ff = 4usize;
    let v = 4usize;
    let cfg = ModelConfig {
        vocab_size: v,
        hidden_size: d,
        intermediate_size: ff,
        num_hidden_layers: 1,
        num_attention_heads: 1,
        num_key_value_heads: 1,
        head_dim: 2,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        snlm_log_z: None,
        tie_word_embeddings: Some(true),
        quantization: None,
        quantization_config: None,
    };
    let vocab = vec!["<bos>", "<unk>", "甲", "乙"];

    let mut embed = vec![0.0f32; v * d];
    for i in 0..v {
        embed[i * d + i] = 1.0;
    }
    let ones_d = vec![1.0f32; d];
    let zeros_qd = vec![0.0f32; 2 * d];
    let zeros_dq = vec![0.0f32; d * 2];
    let zeros_ffd = vec![0.0f32; ff * d];
    let zeros_dff = vec![0.0f32; d * ff];

    let mut tensors: HashMap<&str, (Vec<usize>, &[f32])> = HashMap::new();
    tensors.insert("model.embed_tokens.weight", (vec![v, d], &embed));
    tensors.insert("model.norm.weight", (vec![d], &ones_d));
    tensors.insert("model.layers.0.input_layernorm.weight", (vec![d], &ones_d));
    tensors.insert(
        "model.layers.0.self_attn.q_proj.weight",
        (vec![2, d], &zeros_qd),
    );
    tensors.insert(
        "model.layers.0.self_attn.k_proj.weight",
        (vec![2, d], &zeros_qd),
    );
    tensors.insert(
        "model.layers.0.self_attn.v_proj.weight",
        (vec![2, d], &zeros_qd),
    );
    tensors.insert(
        "model.layers.0.self_attn.o_proj.weight",
        (vec![d, 2], &zeros_dq),
    );
    tensors.insert(
        "model.layers.0.post_attention_layernorm.weight",
        (vec![d], &ones_d),
    );
    tensors.insert(
        "model.layers.0.mlp.gate_proj.weight",
        (vec![ff, d], &zeros_ffd),
    );
    tensors.insert(
        "model.layers.0.mlp.up_proj.weight",
        (vec![ff, d], &zeros_ffd),
    );
    tensors.insert(
        "model.layers.0.mlp.down_proj.weight",
        (vec![d, ff], &zeros_dff),
    );

    let mut raw: HashMap<&str, (Dtype, Vec<usize>, Vec<u8>)> = HashMap::new();
    for (name, (shape, values)) in tensors {
        let bytes: Vec<u8> = if f16_weights {
            values
                .iter()
                .flat_map(|&x| f16::from_f32(x).to_le_bytes())
                .collect()
        } else {
            values.iter().flat_map(|&x| x.to_le_bytes()).collect()
        };
        raw.insert(
            name,
            (
                if f16_weights { Dtype::F16 } else { Dtype::F32 },
                shape,
                bytes,
            ),
        );
    }
    let views: Vec<(&str, TensorView<'_>)> = raw
        .iter()
        .map(|(name, (dtype, shape, bytes))| {
            (
                *name,
                TensorView::new(*dtype, shape.clone(), bytes).expect("tensor view"),
            )
        })
        .collect();
    let serialized = safetensors::serialize(views, None).expect("serialize");
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&cfg).expect("config json"),
    )
    .expect("write config");
    std::fs::write(
        dir.join("vocab.json"),
        serde_json::to_vec(&vocab).expect("vocab json"),
    )
    .expect("write vocab");
    std::fs::write(dir.join("model.safetensors"), serialized).expect("write weights");
}

#[test]
fn dense_f16_and_f32_weights_load_and_score_consistently() {
    let mut results = Vec::new();
    for f16_weights in [false, true] {
        let dir = tempfile::tempdir().expect("tempdir");
        write_dense_bundle(dir.path(), f16_weights);
        let model = CpuRerankModel::load_dir(dir.path()).expect("load dense model");
        let next_same = model.logprob_of_next_token(&[0, 2], 2).expect("next same");
        let next_other = model.logprob_of_next_token(&[0, 2], 3).expect("next other");
        assert!(
            next_same > next_other,
            "same={next_same} other={next_other}"
        );
        let scores = model
            .score_candidates(&[0], &[vec![2, 2], vec![2, 3]])
            .expect("score dense");
        assert!(scores.iter().all(|s| s.is_finite()), "scores={scores:?}");
        assert!(scores[0] > scores[1], "scores={scores:?}");
        results.push(scores);
    }
    for (a, b) in results[0].iter().zip(&results[1]) {
        assert!((a - b).abs() < 1e-3, "f32={a} f16={b}");
    }
}
