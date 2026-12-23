//! Benchmark the portable CPU reranker on a real bundle directory.
//!
//! Usage:
//!   `cargo run --release -p chime-compute-cpu --example bench_rerank -- <model_dir> [iterations]`

use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

use chime_compute_cpu::CpuRerankModel;

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model_dir = args
        .next()
        .map(PathBuf::from)
        .ok_or("usage: bench_rerank <model_dir> [iterations]")?;
    let iterations: usize = args
        .next()
        .map_or(Ok(5), |raw| raw.parse::<usize>())?
        .max(1);

    let load_started = Instant::now();
    let model = CpuRerankModel::load_dir(&model_dir)?;
    let load_ms = ms(load_started.elapsed());
    let cfg = model.config();
    println!(
        "model: layers={} hidden={} intermediate={} vocab={} load_ms={:.2}",
        cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size, load_ms
    );

    let vocab = model.vocab();
    let prefix = vocab.encode("我们今天讨论端侧神经网络的输入", true);
    let candidates =
        ["法", "发", "书", "方法", "法案", "模型"].map(|text| vocab.encode(text, false));
    let closure_ids: Vec<u32> = ["。", "，", "？", "！"]
        .into_iter()
        .filter_map(|piece| vocab.token_id(piece))
        .collect();
    let weight = 1.05f32;

    let first_started = Instant::now();
    let first = model.score_candidates_with_closure(&prefix, &candidates, &closure_ids, weight)?;
    let first_ms = ms(first_started.elapsed());
    assert!(
        first.iter().all(|score| score.is_finite()),
        "non-finite scores: {first:?}"
    );
    println!(
        "cold: prefix_tokens={} candidates={} elapsed_ms={:.2} scores={:?}",
        prefix.len(),
        candidates.len(),
        first_ms,
        first
    );

    let mut warm = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let started = Instant::now();
        let scores =
            model.score_candidates_with_closure(&prefix, &candidates, &closure_ids, weight)?;
        assert_eq!(scores.len(), candidates.len());
        warm.push(ms(started.elapsed()));
    }
    warm.sort_by(f64::total_cmp);
    let warm_median = warm[warm.len() / 2];
    let warm_best = warm[0];
    println!(
        "warm_same_prefix: n={iterations} median_ms={warm_median:.2} best_ms={warm_best:.2} \
         all_ms={warm:?}"
    );

    // A changed prefix forces a full prefix prefill, matching the first keystroke after a commit
    // or app-context jump.
    let mut fresh = Vec::with_capacity(iterations);
    for idx in 0..iterations {
        let changed_prefix = vocab.encode(&format!("第{}次今天的讨论", idx + 1), true);
        let started = Instant::now();
        let scores = model.score_candidates_with_closure(
            &changed_prefix,
            &candidates,
            &closure_ids,
            weight,
        )?;
        assert_eq!(scores.len(), candidates.len());
        fresh.push(ms(started.elapsed()));
    }
    fresh.sort_by(f64::total_cmp);
    println!(
        "cold_changed_prefix: n={} median_ms={:.2} best_ms={:.2} all_ms={:?}",
        iterations,
        fresh[fresh.len() / 2],
        fresh[0],
        fresh
    );

    println!(
        "summary: load_ms={:.2} first_total_ms={:.2} warm_same_prefix_median_ms={:.2} \
         cold_changed_prefix_median_ms={:.2}",
        load_ms,
        first_ms,
        warm_median,
        fresh[fresh.len() / 2]
    );
    Ok(())
}
