//! Linear weight storage and CPU matvec kernels for dense and affine-quantized tensors.

use std::fmt;

use chime_tensor::load_tensor_f32;
use safetensors::{Dtype, SafeTensors};

use crate::ComputeError;

/// A row-major linear projection `[rows, cols]` stored either densely in `f32` or as native MLX
/// affine-quantized `U32` packed words plus per-group `scales`/`biases`.
#[derive(Clone)]
pub(crate) enum LinearWeights {
    Dense {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    Quant {
        rows: usize,
        cols: usize,
        bits: usize,
        group_size: usize,
        words_per_row: usize,
        words: Vec<u32>,
        scales: Vec<f32>,
        biases: Vec<f32>,
    },
}

impl fmt::Debug for LinearWeights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dense { rows, cols, .. } => f
                .debug_struct("LinearWeights::Dense")
                .field("rows", rows)
                .field("cols", cols)
                .finish(),
            Self::Quant {
                rows,
                cols,
                bits,
                group_size,
                ..
            } => f
                .debug_struct("LinearWeights::Quant")
                .field("rows", rows)
                .field("cols", cols)
                .field("bits", bits)
                .field("group_size", group_size)
                .finish(),
        }
    }
}

impl LinearWeights {
    /// Loads `<prefix>.weight` from `st`; `U32` weights are unpacked as MLX affine quantization,
    /// while floating-point dtypes are decoded densely.
    pub(crate) fn load(
        st: &SafeTensors<'_>,
        prefix: &str,
        rows: usize,
        cols: usize,
        bits: usize,
        group_size: usize,
    ) -> Result<Self, ComputeError> {
        if rows == 0 || cols == 0 {
            return Err(ComputeError::Weights(format!(
                "`{prefix}` has empty dimensions ({rows} x {cols})"
            )));
        }
        let weight_name = format!("{prefix}.weight");
        let view = st
            .tensor(&weight_name)
            .map_err(|e| ComputeError::Weights(format!("missing tensor `{weight_name}`: {e}")))?;
        if view.dtype() == Dtype::U32 {
            Self::load_quant(st, prefix, rows, cols, bits, group_size)
        } else {
            let (shape, data) = load_tensor_f32(st, &weight_name)
                .map_err(|e| ComputeError::Weights(e.to_string()))?;
            if shape.as_slice() != [rows, cols] {
                return Err(ComputeError::Weights(format!(
                    "`{weight_name}` shape {shape:?} does not match expected [{rows}, {cols}]"
                )));
            }
            Ok(Self::Dense { rows, cols, data })
        }
    }

    fn load_quant(
        st: &SafeTensors<'_>,
        prefix: &str,
        rows: usize,
        cols: usize,
        bits: usize,
        group_size: usize,
    ) -> Result<Self, ComputeError> {
        if !matches!(bits, 4 | 8) {
            return Err(ComputeError::Weights(format!(
                "`{prefix}` uses unsupported quantization width {bits} bits (expected 4 or 8)"
            )));
        }
        if group_size == 0 || !cols.is_multiple_of(group_size) {
            return Err(ComputeError::Weights(format!(
                "`{prefix}` cols {cols} is not divisible by group_size {group_size}"
            )));
        }
        let Some(total_bits) = cols.checked_mul(bits) else {
            return Err(ComputeError::Weights(format!(
                "`{prefix}` cols {cols} overflows bit packing"
            )));
        };
        if !total_bits.is_multiple_of(32) {
            return Err(ComputeError::Weights(format!(
                "`{prefix}` cols {cols} * {bits} bits is not word aligned"
            )));
        }
        let words_per_row = total_bits / 32;
        let n_groups = cols / group_size;
        let weight_name = format!("{prefix}.weight");
        let view = st
            .tensor(&weight_name)
            .map_err(|e| ComputeError::Weights(format!("missing tensor `{weight_name}`: {e}")))?;
        if view.shape() != [rows, words_per_row] {
            return Err(ComputeError::Weights(format!(
                "`{weight_name}` shape {:?} does not match expected [{rows}, {words_per_row}]",
                view.shape()
            )));
        }
        let data = view.data();
        if data.len() != rows * words_per_row * 4 {
            return Err(ComputeError::Weights(format!(
                "`{weight_name}` byte length {} does not match packed U32 words",
                data.len()
            )));
        }
        let mut words = Vec::with_capacity(rows * words_per_row);
        for chunk in data.as_chunks::<4>().0 {
            words.push(u32::from_le_bytes(*chunk));
        }

        let scales_name = format!("{prefix}.scales");
        let (scale_shape, scales) =
            load_tensor_f32(st, &scales_name).map_err(|e| ComputeError::Weights(e.to_string()))?;
        if scale_shape.as_slice() != [rows, n_groups] {
            return Err(ComputeError::Weights(format!(
                "`{scales_name}` shape {scale_shape:?} does not match expected [{rows}, \
                 {n_groups}]"
            )));
        }
        let biases_name = format!("{prefix}.biases");
        let (bias_shape, biases) =
            load_tensor_f32(st, &biases_name).map_err(|e| ComputeError::Weights(e.to_string()))?;
        if bias_shape.as_slice() != [rows, n_groups] {
            return Err(ComputeError::Weights(format!(
                "`{biases_name}` shape {bias_shape:?} does not match expected [{rows}, {n_groups}]"
            )));
        }

        Ok(Self::Quant {
            rows,
            cols,
            bits,
            group_size,
            words_per_row,
            words,
            scales,
            biases,
        })
    }

    pub(crate) const fn rows(&self) -> usize {
        match self {
            Self::Dense { rows, .. } | Self::Quant { rows, .. } => *rows,
        }
    }

    #[allow(dead_code)]
    pub(crate) const fn cols(&self) -> usize {
        match self {
            Self::Dense { cols, .. } | Self::Quant { cols, .. } => *cols,
        }
    }

    /// Returns `weight @ x`, where `x` has length `cols`.
    pub(crate) fn matvec(&self, x: &[f32]) -> Vec<f32> {
        match self {
            Self::Dense { rows, cols, data } => {
                debug_assert_eq!(x.len(), *cols);
                let mut out = vec![0.0f32; *rows];
                for (r, slot) in out.iter_mut().enumerate() {
                    let row = &data[r * cols..(r + 1) * cols];
                    *slot = dense_dot(row, x);
                }
                out
            }
            Self::Quant {
                rows,
                cols,
                bits,
                group_size,
                words_per_row,
                words,
                scales,
                biases,
            } => {
                debug_assert_eq!(x.len(), *cols);
                let mut out = vec![0.0f32; *rows];
                for (r, slot) in out.iter_mut().enumerate() {
                    *slot = quant_row_dot(
                        r,
                        *cols,
                        *bits,
                        *group_size,
                        *words_per_row,
                        words,
                        scales,
                        biases,
                        x,
                    );
                }
                out
            }
        }
    }

    /// Returns dot(`weight[row, :]`, `x`) without allocating a dequantized row copy.
    pub(crate) fn dot_row(&self, row: usize, x: &[f32]) -> f32 {
        match self {
            Self::Dense { cols, data, .. } => {
                debug_assert_eq!(x.len(), *cols);
                dense_dot(&data[row * cols..(row + 1) * cols], x)
            }
            Self::Quant {
                cols,
                bits,
                group_size,
                words_per_row,
                words,
                scales,
                biases,
                ..
            } => {
                debug_assert_eq!(x.len(), *cols);
                quant_row_dot(
                    row,
                    *cols,
                    *bits,
                    *group_size,
                    *words_per_row,
                    words,
                    scales,
                    biases,
                    x,
                )
            }
        }
    }

    /// Returns a single row `weight[row, :]` dequantized into `f32`.
    pub(crate) fn row(&self, row: usize) -> Vec<f32> {
        match self {
            Self::Dense { cols, data, .. } => data[row * cols..(row + 1) * cols].to_vec(),
            Self::Quant {
                cols,
                bits,
                group_size,
                words_per_row,
                words,
                scales,
                biases,
                ..
            } => {
                let n_groups = cols / group_size;
                let mut out = vec![0.0f32; *cols];
                for (c, slot) in out.iter_mut().enumerate() {
                    let g = c / group_size;
                    let q = f32::from(extract_q(words, *words_per_row, row, c, *bits));
                    *slot = q.mul_add(scales[row * n_groups + g], biases[row * n_groups + g]);
                }
                out
            }
        }
    }
}

/// Four-way unrolled dense dot product: breaks the serial FMA dependency chain and lets LLVM
/// vectorize the hot matvec loop.
#[inline]
fn dense_dot(row: &[f32], x: &[f32]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let (row_chunks, row_rem) = row.as_chunks::<4>();
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    for (w, v) in row_chunks.iter().zip(x_chunks) {
        acc0 = w[0].mul_add(v[0], acc0);
        acc1 = w[1].mul_add(v[1], acc1);
        acc2 = w[2].mul_add(v[2], acc2);
        acc3 = w[3].mul_add(v[3], acc3);
    }
    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    for (&w, &v) in row_rem.iter().zip(x_rem) {
        acc = w.mul_add(v, acc);
    }
    acc
}

/// Computes one quantized affine row dot product. When a quantization group is word-aligned
/// (all supported Chime models: 4/8-bit with 32/64-element groups), packed words are unpacked
/// sequentially without per-element bit-position division; otherwise it falls back to the
/// generic extractor.
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn quant_row_dot(
    row: usize,
    cols: usize,
    bits: usize,
    group_size: usize,
    words_per_row: usize,
    words: &[u32],
    scales: &[f32],
    biases: &[f32],
    x: &[f32],
) -> f32 {
    let n_groups = cols / group_size;
    let elems_per_word = 32 / bits;
    let word_aligned_group = elems_per_word > 0
        && group_size.is_multiple_of(elems_per_word)
        && (group_size * bits).is_multiple_of(32);
    let row_word_base = row * words_per_row;
    let mut acc = 0.0f32;
    if word_aligned_group {
        let words_per_group = group_size / elems_per_word;
        let mask = (1u32 << bits) - 1;
        for g in 0..n_groups {
            let x_group = &x[g * group_size..(g + 1) * group_size];
            let x_sum: f32 = x_group.iter().sum();
            let group_words = &words
                [row_word_base + g * words_per_group..row_word_base + (g + 1) * words_per_group];
            let mut dot = 0.0f32;
            for (wi, &word) in group_words.iter().enumerate() {
                let x_off = wi * elems_per_word;
                let mut shift = 0u32;
                for k in 0..elems_per_word {
                    let q = f32::from(((word >> shift) & mask) as u8);
                    dot = q.mul_add(x_group[x_off + k], dot);
                    shift += bits as u32;
                }
            }
            let s = scales[row * n_groups + g];
            let b = biases[row * n_groups + g];
            acc = dot.mul_add(s, x_sum.mul_add(b, acc));
        }
        return acc;
    }

    for g in 0..n_groups {
        let base = g * group_size;
        let mut dot = 0.0f32;
        let mut x_sum = 0.0f32;
        for (j, &xv) in x[base..base + group_size].iter().enumerate() {
            let q = extract_q(words, words_per_row, row, base + j, bits);
            dot = f32::from(q).mul_add(xv, dot);
            x_sum += xv;
        }
        let s = scales[row * n_groups + g];
        let b = biases[row * n_groups + g];
        acc = dot.mul_add(s, x_sum.mul_add(b, acc));
    }
    acc
}

/// Extracts one `bits`-wide unsigned integer from an MLX packed `U32` weight row. Both 4- and
/// 8-bit elements are naturally aligned inside 32-bit words and never straddle a word boundary.
fn extract_q(words: &[u32], words_per_row: usize, row: usize, col: usize, bits: usize) -> u8 {
    let bit_pos = col * bits;
    let word = words[row * words_per_row + bit_pos / 32];
    let shift = bit_pos % 32;
    let mask = (1u32 << bits) - 1;
    // The masked value is at most 255 for supported widths, so the truncation is lossless.
    #[allow(clippy::cast_possible_truncation)]
    let q = ((word >> shift) & mask) as u8;
    q
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_q_packs_4_and_8_bit_naturally() {
        let words = [0x7654_3210u32, 0xFEDC_BA98u32];
        assert_eq!(extract_q(&words, 2, 0, 0, 4), 0);
        assert_eq!(extract_q(&words, 2, 0, 1, 4), 1);
        assert_eq!(extract_q(&words, 2, 0, 7, 4), 7);
        assert_eq!(extract_q(&words, 2, 0, 15, 4), 0xF);
        assert_eq!(extract_q(&words, 2, 0, 0, 8), 0x10);
        assert_eq!(extract_q(&words, 2, 0, 7, 8), 0xFE);
    }

    #[test]
    fn dense_matvec_and_row() {
        let w = LinearWeights::Dense {
            rows: 2,
            cols: 2,
            data: vec![1.0, 2.0, 3.0, 4.0],
        };
        assert_eq!(w.rows(), 2);
        assert_eq!(w.cols(), 2);
        assert_eq!(w.matvec(&[1.0, 1.0]), vec![3.0, 7.0]);
        assert_eq!(w.row(1), vec![3.0, 4.0]);
    }

    #[test]
    fn quant_matvec_matches_dequantized_row() {
        // One 8-element 8-bit row, group_size 4: group0 scale 0.5 bias 0.0, group1 scale 0.25 bias
        // 1.0.
        let mut words = [0u32; 2];
        for c in 0u32..4 {
            words[0] |= (c + 1) << (c * 8);
            words[1] |= (4 - c) << (c * 8);
        }
        let w = LinearWeights::Quant {
            rows: 1,
            cols: 8,
            bits: 8,
            group_size: 4,
            words_per_row: 2,
            words: words.to_vec(),
            scales: vec![0.5, 0.25],
            biases: vec![0.0, 1.0],
        };
        let x = vec![1.0f32; 8];
        // group0: (1+2+3+4)*0.5 = 5.0; group1: ((4+3+2+1)*0.25 + 4*1.0) = 2.5 + 4.0 = 6.5.
        let v = w.matvec(&x)[0];
        assert!((v - 11.5).abs() < 1e-6, "got {v}");
        assert!((w.dot_row(0, &x) - v).abs() < 1e-6);
        let row = w.row(0);
        let dot: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot - v).abs() < 1e-6);
    }
}
