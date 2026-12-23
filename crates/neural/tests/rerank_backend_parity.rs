//! macOS Metal vs CPU backend parity on the shared synthetic tiny reranker bundle.
#![cfg(any(target_os = "macos", target_os = "ios"))]

use chime_compute::{RerankBackend, RerankBackendKind, RerankRequest};
use chime_compute_cpu::CpuRerankModel;
use chime_neural::SafetensorsReranker;
use chime_tensor::TinyModelBuilder;

#[test]
fn metal_and_cpu_rerank_backends_agree_on_tiny_bundle() {
    if !chime_neural::is_metal_available() {
        return;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    TinyModelBuilder::write_demo_bundle(
        dir.path(),
        &[("端侧", "量化"), ("今天", "使用"), ("使用", "模型")],
    )
    .expect("demo bundle");

    let mut metal = SafetensorsReranker::load_dir(dir.path()).expect("load metal reranker");
    let mut cpu = CpuRerankModel::load_dir(dir.path()).expect("load cpu reranker");
    assert_eq!(RerankBackend::kind(&metal), RerankBackendKind::Metal);
    assert_eq!(RerankBackend::kind(&cpu), RerankBackendKind::Cpu);

    let vocab = cpu.vocab();
    let prefix = vocab.encode("端侧", true);
    let candidates = vec![
        vocab.encode("量化", false),
        vocab.encode("亮化", false),
        vocab.encode("量化模型", false),
    ];
    let closure = vec![
        vocab.token_id("量化").expect("量化 token"),
        vocab.token_id("亮化").expect("亮化 token"),
    ];

    for closure_weight in [0.0f32, 0.7f32] {
        let request = RerankRequest {
            prefix_ids: &prefix,
            candidate_ids: &candidates,
            closure_ids: if closure_weight > 0.0 { &closure } else { &[] },
            closure_weight,
        };
        let metal_scores =
            RerankBackend::score_candidates_with_closure(&mut metal, &request).expect("metal");
        let cpu_scores =
            RerankBackend::score_candidates_with_closure(&mut cpu, &request).expect("cpu");
        assert_eq!(metal_scores.len(), cpu_scores.len());
        for (idx, (metal_score, cpu_score)) in metal_scores.iter().zip(&cpu_scores).enumerate() {
            assert!(
                (metal_score - cpu_score).abs() < 1e-1,
                "closure_weight={closure_weight} candidate={idx}: metal={metal_score} \
                 cpu={cpu_score}"
            );
        }
        assert!(
            cpu_scores[0] > cpu_scores[1] && metal_scores[0] > metal_scores[1],
            "associated candidate should outrank unrelated candidate; metal={metal_scores:?} \
             cpu={cpu_scores:?}"
        );
    }
}
