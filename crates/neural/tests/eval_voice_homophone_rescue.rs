//! Real-Metal `BI-12L` benchmark harness for open-domain Chinese voice ASR homophone rescue
//! (`clade:RFC-99` M0 + M1).
#![cfg(any(target_os = "macos", target_os = "ios"))]

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::cast_precision_loss)]

use std::path::PathBuf;

use chime_neural::{SafetensorsReranker, VoiceLmRescueRequest};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct BenchmarkSuite {
    positive_cases: Vec<PositiveCase>,
    negative_cases: Vec<NegativeCase>,
}

#[derive(Debug, Deserialize)]
struct PositiveCase {
    id: String,
    #[serde(default)]
    left_context: String,
    draft: String,
    expected_fixes: Vec<[String; 2]>,
    #[serde(default)]
    protect_terms: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct NegativeCase {
    id: String,
    draft: String,
    #[serde(default)]
    protect_terms: Vec<String>,
}

fn find_local_bi12l_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("CHIME_NEURAL_DIR") {
        let p = PathBuf::from(env_dir);
        if p.join("model.safetensors").is_file() {
            return Some(p);
        }
    }
    let home = std::env::var_os("HOME")?;
    let base = PathBuf::from(home).join("Library/Application Support/Chime/neural");
    if base.join("model.safetensors").is_file() {
        return Some(base);
    }
    for entry in std::fs::read_dir(&base).ok()?.flatten() {
        let p = entry.path();
        if p.join("model.safetensors").is_file() {
            return Some(p);
        }
    }
    None
}

#[test]
#[ignore = "requires local BI-12L Metal model in ~/Library/Application Support/Chime/neural"]
fn eval_open_domain_homophone_benchmark_real_bi12l() {
    let model_dir = find_local_bi12l_dir().expect("local BI-12L model dir not found");
    println!("Loading BI-12L from {}", model_dir.display());
    let mut reranker =
        SafetensorsReranker::load_dir(&model_dir).expect("failed to load BI-12L Metal model");

    let bench_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/voice_homophone_open_domain.json");
    let raw = std::fs::read_to_string(&bench_path).expect("cannot read M0 benchmark json");
    let suite: BenchmarkSuite = serde_json::from_str(&raw).expect("invalid M0 benchmark json");

    let mut total_expected = 0usize;
    let mut total_fixed = 0usize;
    let mut lat_ms: Vec<u64> = Vec::new();
    let mut char_deletions = 0usize;

    println!("\n=== POSITIVE CASES ===");
    for case in &suite.positive_cases {
        let res = reranker.analyze_and_rescue_voice_draft(&VoiceLmRescueRequest {
            left_context: case.left_context.clone(),
            draft: case.draft.clone(),
            protect_terms: case.protect_terms.clone(),
            time_budget_ms: 0,
        });
        lat_ms.push(res.elapsed_ms);
        if res.rescued_draft.chars().count() != case.draft.chars().count() {
            char_deletions += 1;
        }
        let mut case_hits = 0usize;
        for [bad, good] in &case.expected_fixes {
            total_expected += 1;
            if res.rescued_draft.contains(good) && !res.rescued_draft.contains(bad) {
                total_fixed += 1;
                case_hits += 1;
            }
        }
        println!(
            "[{}] {}/{} fixed | {}ms | max_nll={:.2} | anom={:?} | intra={:?}",
            case.id,
            case_hits,
            case.expected_fixes.len(),
            res.elapsed_ms,
            res.max_span_nll,
            res.anomalous_spans,
            res.intra_entities
        );
        if !res.edits.is_empty() {
            for e in &res.edits {
                println!(
                    "    EDIT: {} -> {} (raw_nll={:.2}, gain={:.2})",
                    e.original, e.replacement, e.raw_mean_nll, e.net_gain
                );
            }
        }
        if case_hits < case.expected_fixes.len() {
            println!("    OUT:  {}", res.rescued_draft);
        }
    }

    println!("\n=== NEGATIVE CASES (MUST REMAIN 100% UNCHANGED) ===");
    let mut neg_false_edits = 0usize;
    for case in &suite.negative_cases {
        let res = reranker.analyze_and_rescue_voice_draft(&VoiceLmRescueRequest {
            left_context: String::new(),
            draft: case.draft.clone(),
            protect_terms: case.protect_terms.clone(),
            time_budget_ms: 0,
        });
        lat_ms.push(res.elapsed_ms);
        if res.rescued_draft != case.draft {
            neg_false_edits += 1;
            println!(
                "[FALSE EDIT {}] {}ms | edits={:?}\n    ORIG: {}\n    GOT:  {}",
                case.id, res.elapsed_ms, res.edits, case.draft, res.rescued_draft
            );
        } else {
            println!(
                "[OK {}] {}ms | max_nll={:.2} | anom={:?}",
                case.id, res.elapsed_ms, res.max_span_nll, res.anomalous_spans
            );
        }
    }

    lat_ms.sort_unstable();
    let p50 = lat_ms[lat_ms.len() / 2];
    let p95 = lat_ms[(lat_ms.len() * 95) / 100];
    let recall_pct = (total_fixed as f64) * 100.0 / (total_expected.max(1) as f64);
    let fpr_pct = (neg_false_edits as f64) * 100.0 / (suite.negative_cases.len().max(1) as f64);
    println!(
        "\n=== SUMMARY ===\nPositive recall: {total_fixed}/{total_expected} \
         ({recall_pct:.1}%)\nNegative false edits: {neg_false_edits}/{} ({fpr_pct:.2}%)\nChar \
         length changes: {char_deletions}\nLatency: p50={p50}ms p95={p95}ms",
        suite.negative_cases.len()
    );
    assert_eq!(char_deletions, 0, "P0 must never delete or add characters");
}
