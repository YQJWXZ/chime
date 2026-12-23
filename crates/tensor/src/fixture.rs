//! Synthetic tiny Qwen2.5-architecture test bundle generator shared by inference backends.

use std::{collections::HashMap, path::Path};

use safetensors::{Dtype, tensor::TensorView};

use crate::{ModelConfig, QuantConfig, TensorError};

/// Helper to create a valid Qwen2.5-arch `.safetensors` reranker bundle for tests and local
/// bootstrapping.
#[derive(Debug)]
pub struct TinyModelBuilder;

impl TinyModelBuilder {
    /// Writes a self-contained tiny Qwen2.5-arch bundle (`config.json`, `vocab.json`,
    /// `model.safetensors`) encoding contextual associations `associations` (e.g. `[("端侧",
    /// "量化")]`).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError`] if serialization or file writing fails.
    #[allow(clippy::too_many_lines)]
    pub fn write_demo_bundle(
        out_dir: &Path,
        associations: &[(&str, &str)],
    ) -> Result<(), TensorError> {
        std::fs::create_dir_all(out_dir)?;
        let mut vocab_list: Vec<String> = vec![
            "<bos>".into(),
            "<unk>".into(),
            "端侧".into(),
            "模型".into(),
            "量化".into(),
            "亮化".into(),
            "帮我".into(),
            "review".into(),
            "这个".into(),
            "PR".into(),
            "个人".into(),
            "macOS".into(),
            "GitHub".into(),
        ];
        for &(ctx, tgt) in associations {
            if !vocab_list.iter().any(|s| s == ctx) {
                vocab_list.push(ctx.to_string());
            }
            if !vocab_list.iter().any(|s| s == tgt) {
                vocab_list.push(tgt.to_string());
            }
        }

        let d = 64usize;
        let ff = 128usize;
        let g = 64usize;
        let v = vocab_list.len();
        let cfg = ModelConfig {
            vocab_size: v,
            hidden_size: d,
            intermediate_size: ff,
            num_hidden_layers: 1,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: d,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            snlm_log_z: Some(0.0),
            tie_word_embeddings: Some(true),
            quantization: Some(QuantConfig {
                bits: 4,
                group_size: 64,
                embed_bits: Some(8),
                embed_group_size: Some(64),
            }),
            quantization_config: None,
        };

        // Construct orthogonal basis embeddings so context -> target associations score
        // deterministically higher through tied 8-bit `embed_tokens` + 4-bit `v_proj`/`o_proj`.
        let mut embed = vec![0.0f32; v * d];
        for tok_idx in 0..v {
            embed[tok_idx * d + (tok_idx % d)] = 1.0;
        }

        let ones_d = vec![1.0f32; d];
        let zeros_dd = vec![0.0f32; d * d];
        let zeros_ffd = vec![0.0f32; ff * d];

        let mut v_proj = vec![0.0f32; d * d];
        let mut o_proj = vec![0.0f32; d * d];
        for i in 0..d {
            v_proj[i * d + i] = 1.0;
            o_proj[i * d + i] = 0.5;
        }
        for &(ctx_word, tgt_word) in associations {
            if let (Some(c_idx), Some(t_idx)) = (
                vocab_list.iter().position(|w| w == ctx_word),
                vocab_list.iter().position(|w| w == tgt_word),
            ) {
                o_proj[(t_idx % d) * d + (c_idx % d)] += 3.5;
            }
        }

        let mut raw_tensors: HashMap<String, (Dtype, Vec<usize>, Vec<u8>)> = HashMap::new();
        insert_quant_tensor(&mut raw_tensors, "model.embed_tokens", v, d, 8, g, &embed);
        insert_f16_tensor(&mut raw_tensors, "model.norm.weight", vec![d], &ones_d);
        insert_f16_tensor(
            &mut raw_tensors,
            "model.layers.0.input_layernorm.weight",
            vec![d],
            &ones_d,
        );
        insert_quant_tensor(
            &mut raw_tensors,
            "model.layers.0.self_attn.q_proj",
            d,
            d,
            4,
            g,
            &zeros_dd,
        );
        insert_quant_tensor(
            &mut raw_tensors,
            "model.layers.0.self_attn.k_proj",
            d,
            d,
            4,
            g,
            &zeros_dd,
        );
        insert_quant_tensor(
            &mut raw_tensors,
            "model.layers.0.self_attn.v_proj",
            d,
            d,
            4,
            g,
            &v_proj,
        );
        insert_quant_tensor(
            &mut raw_tensors,
            "model.layers.0.self_attn.o_proj",
            d,
            d,
            4,
            g,
            &o_proj,
        );
        insert_f16_tensor(
            &mut raw_tensors,
            "model.layers.0.post_attention_layernorm.weight",
            vec![d],
            &ones_d,
        );
        insert_quant_tensor(
            &mut raw_tensors,
            "model.layers.0.mlp.gate_proj",
            ff,
            d,
            4,
            g,
            &zeros_ffd,
        );
        insert_quant_tensor(
            &mut raw_tensors,
            "model.layers.0.mlp.up_proj",
            ff,
            d,
            4,
            g,
            &zeros_ffd,
        );
        insert_quant_tensor(
            &mut raw_tensors,
            "model.layers.0.mlp.down_proj",
            d,
            ff,
            4,
            g,
            &zeros_ffd,
        );

        let views: Vec<(&str, TensorView<'_>)> = raw_tensors
            .iter()
            .filter_map(|(name, (dtype, shape, bytes))| {
                TensorView::new(*dtype, shape.clone(), bytes)
                    .ok()
                    .map(|tv| (name.as_str(), tv))
            })
            .collect();
        let serialized =
            safetensors::serialize(views, None).map_err(|e| TensorError::Weights(e.to_string()))?;

        std::fs::write(
            out_dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg).map_err(|e| TensorError::Weights(e.to_string()))?,
        )?;
        std::fs::write(
            out_dir.join("vocab.json"),
            serde_json::to_vec_pretty(&vocab_list)
                .map_err(|e| TensorError::Weights(e.to_string()))?,
        )?;
        std::fs::write(out_dir.join("model.safetensors"), serialized)?;
        Ok(())
    }
}

fn insert_f16_tensor(
    map: &mut HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    name: &str,
    shape: Vec<usize>,
    values: &[f32],
) {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
        .collect();
    map.insert(name.to_string(), (Dtype::F16, shape, bytes));
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn insert_quant_tensor(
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
            scales.push(half::f16::from_f32(sc));
            biases.push(half::f16::from_f32(bi));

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::expect_used)]
    fn writes_demo_bundle_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        TinyModelBuilder::write_demo_bundle(dir.path(), &[("端侧", "量化")]).expect("bundle");
        assert!(dir.path().join("config.json").is_file());
        assert!(dir.path().join("vocab.json").is_file());
        assert!(dir.path().join("model.safetensors").is_file());
    }
}
