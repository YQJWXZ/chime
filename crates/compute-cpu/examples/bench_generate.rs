//! Benchmark portable CPU decoder prefill and generation on a model directory.
//!
//! Usage:
//!   `cargo run --release -p chime-compute-cpu --example bench_generate -- <model_dir>
//! [prompt_tokens] [gen_tokens]`

use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

use chime_compute_cpu::CpuQwen3Generator;

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

#[allow(clippy::cast_precision_loss)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model_dir = args
        .next()
        .map(PathBuf::from)
        .ok_or("usage: bench_generate <model_dir> [prompt_tokens] [gen_tokens]")?;
    let prompt_tokens: usize = args.next().map_or(Ok(128), |raw| raw.parse::<usize>())?;
    let gen_tokens: usize = args.next().map_or(Ok(16), |raw| raw.parse::<usize>())?;

    let load_started = Instant::now();
    let mut generator = CpuQwen3Generator::load_dir(&model_dir)?;
    let load_ms = ms(load_started.elapsed());
    let cfg = generator.config();
    println!(
        "model: layers={} hidden={} intermediate={} vocab={} load_ms={:.2}",
        cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size, load_ms
    );

    let prompt: Vec<u32> = (0..prompt_tokens.max(1))
        .map(|i| {
            #[allow(clippy::cast_possible_truncation)]
            let token = 1000u32 + (i as u32) % 10_000;
            token
        })
        .collect();
    let started = Instant::now();
    let mut logits = generator.prefill(&prompt)?;
    let prefill_ms = ms(started.elapsed());
    println!(
        "prefill: tokens={} elapsed_ms={:.2} ms_per_token={:.2} logits={}",
        prompt.len(),
        prefill_ms,
        prefill_ms / prompt.len() as f64,
        logits.len()
    );

    let mut decode_ms = Vec::with_capacity(gen_tokens);
    for _ in 0..gen_tokens {
        let next = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| u32::try_from(idx).unwrap_or(u32::MAX));
        let started = Instant::now();
        logits = generator.forward_token(next)?;
        decode_ms.push(ms(started.elapsed()));
    }
    let median = if decode_ms.is_empty() {
        0.0
    } else {
        let mut sorted = decode_ms.clone();
        sorted.sort_by(f64::total_cmp);
        sorted[sorted.len() / 2]
    };
    println!(
        "decode: tokens={} median_ms_per_token={:.2} total_ms={:.2}",
        decode_ms.len(),
        median,
        decode_ms.iter().sum::<f64>()
    );
    println!(
        "summary: load_ms={load_ms:.2} prefill_ms={prefill_ms:.2} decode_median_ms={median:.2}"
    );
    Ok(())
}
