//! Linear weight storage and CPU matvec kernels for dense and affine-quantized tensors.

use std::fmt;

use chime_tensor::load_tensor_f32;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};

use crate::ComputeError;
#[cfg(target_arch = "x86_64")]
use crate::simd;

/// A row-major linear projection `[rows, cols]` stored either densely in `f32` or as MLX
/// affine-quantized weights unpacked once at load into one byte per element (4-bit or 8-bit)
/// plus per-group `scales`/`biases`.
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
        /// Row-major packed bytes: 4-bit codes pack two per byte (low nibble first), 8-bit codes
        /// store one byte per element. Keeping weights packed halves memory traffic for 4-bit
        /// models instead of expanding them to one byte per element.
        data: Vec<u8>,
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

    #[allow(clippy::cast_possible_truncation)]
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
        let codes = unpack_raw_quant(view.data(), bits);
        debug_assert_eq!(codes.len(), rows * cols);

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
            data: codes,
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
                let parallel = use_parallel_rows(*rows, *cols);
                #[cfg(target_arch = "x86_64")]
                if simd::has_avx2_fma() {
                    let dot = |r: usize| {
                        let row = &data[r * cols..(r + 1) * cols];
                        // SAFETY: AVX2 and FMA were detected above; row and x lengths match.
                        unsafe { simd::dense_dot_avx2(row, x) }
                    };
                    if parallel {
                        out.par_iter_mut()
                            .enumerate()
                            .for_each(|(r, slot)| *slot = dot(r));
                    } else {
                        for (r, slot) in out.iter_mut().enumerate() {
                            *slot = dot(r);
                        }
                    }
                    return out;
                }
                if parallel {
                    out.par_iter_mut().enumerate().for_each(|(r, slot)| {
                        *slot = dense_dot(&data[r * cols..(r + 1) * cols], x);
                    });
                } else {
                    for (r, slot) in out.iter_mut().enumerate() {
                        *slot = dense_dot(&data[r * cols..(r + 1) * cols], x);
                    }
                }
                out
            }
            Self::Quant {
                rows,
                cols,
                group_size,
                data,
                scales,
                biases,
                ..
            } => {
                debug_assert_eq!(x.len(), *cols);
                let x_sums: Vec<f32> = x
                    .chunks_exact(*group_size)
                    .map(|group| group.iter().sum())
                    .collect();
                let mut out = vec![0.0f32; *rows];
                let parallel = use_parallel_rows(*rows, *cols);
                #[cfg(target_arch = "x86_64")]
                if simd::has_avx2_fma() {
                    let dot = |r: usize| {
                        // SAFETY: AVX2 and FMA were detected above; dimensions match by
                        // construction of `LinearWeights::Quant`.
                        unsafe {
                            simd::quant_row_dot_avx2(
                                r,
                                *cols,
                                *group_size,
                                data,
                                scales,
                                biases,
                                x,
                                &x_sums,
                            )
                        }
                    };
                    if parallel {
                        out.par_iter_mut()
                            .enumerate()
                            .for_each(|(r, slot)| *slot = dot(r));
                    } else {
                        for (r, slot) in out.iter_mut().enumerate() {
                            *slot = dot(r);
                        }
                    }
                    return out;
                }
                if parallel {
                    out.par_iter_mut().enumerate().for_each(|(r, slot)| {
                        *slot =
                            quant_row_dot(r, *cols, *group_size, data, scales, biases, x, &x_sums);
                    });
                } else {
                    for (r, slot) in out.iter_mut().enumerate() {
                        *slot =
                            quant_row_dot(r, *cols, *group_size, data, scales, biases, x, &x_sums);
                    }
                }
                out
            }
        }
    }

    /// Returns `X @ weight^T`, where `x` is a row-major `[batch, cols]` matrix and the output is
    /// row-major `[batch, rows]`. Work is tiled over rows so every packed weight row is read once
    /// and reused across the batch, which makes prompt prefill and batched audio encoding less
    /// memory-bandwidth bound.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn matmul_batched(&self, x: &[f32], batch: usize) -> Vec<f32> {
        if batch == 0 {
            return Vec::new();
        }
        if batch == 1 {
            return self.matvec(x);
        }
        match self {
            Self::Dense { rows, cols, data } => {
                debug_assert_eq!(x.len(), batch * cols);
                let mut tmp = vec![0.0f32; rows * batch];
                let row_block = matmul_row_block(*rows, *cols, batch);
                let parallel = use_parallel_batched(*rows, *cols, batch);
                #[cfg(target_arch = "x86_64")]
                if simd::has_avx2_fma() {
                    let rows_per_chunk = row_block;
                    if parallel {
                        tmp.par_chunks_mut(rows_per_chunk * batch)
                            .enumerate()
                            .for_each(|(chunk_idx, chunk)| {
                                let r0 = chunk_idx * rows_per_chunk;
                                for (local_r, out_row) in chunk.chunks_mut(batch).enumerate() {
                                    let r = r0 + local_r;
                                    let row = &data[r * cols..(r + 1) * cols];
                                    for (b, slot) in out_row.iter_mut().enumerate() {
                                        let xb = &x[b * cols..(b + 1) * cols];
                                        // SAFETY: AVX2/FMA checked above; dimensions match.
                                        *slot = unsafe { simd::dense_dot_avx2(row, xb) };
                                    }
                                }
                            });
                    } else {
                        for (r, out_row) in tmp.chunks_mut(batch).enumerate() {
                            let row = &data[r * cols..(r + 1) * cols];
                            for (b, slot) in out_row.iter_mut().enumerate() {
                                let xb = &x[b * cols..(b + 1) * cols];
                                // SAFETY: AVX2/FMA checked above; dimensions match.
                                *slot = unsafe { simd::dense_dot_avx2(row, xb) };
                            }
                        }
                    }
                    return transpose_rows_batch(&tmp, *rows, batch);
                }
                if parallel {
                    tmp.par_chunks_mut(row_block * batch).enumerate().for_each(
                        |(chunk_idx, chunk)| {
                            let r0 = chunk_idx * row_block;
                            for (local_r, out_row) in chunk.chunks_mut(batch).enumerate() {
                                let r = r0 + local_r;
                                let row = &data[r * cols..(r + 1) * cols];
                                for (b, slot) in out_row.iter_mut().enumerate() {
                                    *slot = dense_dot(row, &x[b * cols..(b + 1) * cols]);
                                }
                            }
                        },
                    );
                } else {
                    for (r, out_row) in tmp.chunks_mut(batch).enumerate() {
                        let row = &data[r * cols..(r + 1) * cols];
                        for (b, slot) in out_row.iter_mut().enumerate() {
                            *slot = dense_dot(row, &x[b * cols..(b + 1) * cols]);
                        }
                    }
                }
                transpose_rows_batch(&tmp, *rows, batch)
            }
            Self::Quant {
                rows,
                cols,
                group_size,
                data,
                scales,
                biases,
                ..
            } => {
                debug_assert_eq!(x.len(), batch * cols);
                let n_groups = cols / group_size;
                let mut x_sums = vec![0.0f32; batch * n_groups];
                for b in 0..batch {
                    let xb = &x[b * cols..(b + 1) * cols];
                    for (g, group) in xb.chunks_exact(*group_size).enumerate() {
                        x_sums[b * n_groups + g] = group.iter().sum();
                    }
                }
                let mut tmp = vec![0.0f32; rows * batch];
                let row_block = matmul_row_block(*rows, *cols, batch);
                let parallel = use_parallel_batched(*rows, *cols, batch);
                #[cfg(target_arch = "x86_64")]
                if simd::has_avx2_fma() {
                    if parallel && batch >= 8 {
                        let rows_per_chunk = row_block;
                        tmp.par_chunks_mut(rows_per_chunk * batch)
                            .enumerate()
                            .for_each(|(chunk_idx, chunk)| {
                                let r0 = chunk_idx * rows_per_chunk;
                                let rows_here = chunk.len() / batch;
                                // SAFETY: AVX2/FMA checked above; dimensions match.
                                unsafe {
                                    simd::quant_rows_batch_avx2(
                                        r0,
                                        r0 + rows_here,
                                        *cols,
                                        *group_size,
                                        data,
                                        scales,
                                        biases,
                                        x,
                                        &x_sums,
                                        batch,
                                        chunk,
                                    );
                                }
                            });
                    } else {
                        for (r, out_row) in tmp.chunks_mut(batch).enumerate() {
                            for (b, slot) in out_row.iter_mut().enumerate() {
                                let xb = &x[b * cols..(b + 1) * cols];
                                let sums = &x_sums[b * n_groups..(b + 1) * n_groups];
                                // SAFETY: AVX2/FMA checked above; dimensions match.
                                *slot = unsafe {
                                    simd::quant_row_dot_avx2(
                                        r,
                                        *cols,
                                        *group_size,
                                        data,
                                        scales,
                                        biases,
                                        xb,
                                        sums,
                                    )
                                };
                            }
                        }
                    }
                    return transpose_rows_batch(&tmp, *rows, batch);
                }
                if parallel {
                    tmp.par_chunks_mut(row_block * batch).enumerate().for_each(
                        |(chunk_idx, chunk)| {
                            let r0 = chunk_idx * row_block;
                            for (local_r, out_row) in chunk.chunks_mut(batch).enumerate() {
                                let r = r0 + local_r;
                                for (b, slot) in out_row.iter_mut().enumerate() {
                                    *slot = quant_row_dot(
                                        r,
                                        *cols,
                                        *group_size,
                                        data,
                                        scales,
                                        biases,
                                        &x[b * cols..(b + 1) * cols],
                                        &x_sums[b * n_groups..(b + 1) * n_groups],
                                    );
                                }
                            }
                        },
                    );
                } else {
                    for (r, out_row) in tmp.chunks_mut(batch).enumerate() {
                        for (b, slot) in out_row.iter_mut().enumerate() {
                            *slot = quant_row_dot(
                                r,
                                *cols,
                                *group_size,
                                data,
                                scales,
                                biases,
                                &x[b * cols..(b + 1) * cols],
                                &x_sums[b * n_groups..(b + 1) * n_groups],
                            );
                        }
                    }
                }
                transpose_rows_batch(&tmp, *rows, batch)
            }
        }
    }

    /// Returns dot(`weight[row, :]`, `x`) without allocating a dequantized row copy.
    pub(crate) fn dot_row(&self, row: usize, x: &[f32]) -> f32 {
        match self {
            Self::Dense { cols, data, .. } => {
                debug_assert_eq!(x.len(), *cols);
                let row_slice = &data[row * cols..(row + 1) * cols];
                #[cfg(target_arch = "x86_64")]
                if simd::has_avx2_fma() {
                    // SAFETY: AVX2 and FMA were detected above; lengths match.
                    return unsafe { simd::dense_dot_avx2(row_slice, x) };
                }
                dense_dot(row_slice, x)
            }
            Self::Quant {
                cols,
                group_size,
                data,
                scales,
                biases,
                ..
            } => {
                debug_assert_eq!(x.len(), *cols);
                let x_sums: Vec<f32> = x
                    .chunks_exact(*group_size)
                    .map(|group| group.iter().sum())
                    .collect();
                #[cfg(target_arch = "x86_64")]
                if simd::has_avx2_fma() {
                    // SAFETY: AVX2 and FMA were detected above; dimensions match.
                    return unsafe {
                        simd::quant_row_dot_avx2(
                            row,
                            *cols,
                            *group_size,
                            data,
                            scales,
                            biases,
                            x,
                            &x_sums,
                        )
                    };
                }
                quant_row_dot(row, *cols, *group_size, data, scales, biases, x, &x_sums)
            }
        }
    }

    /// Returns a single row `weight[row, :]` dequantized into `f32`.
    pub(crate) fn row(&self, row: usize) -> Vec<f32> {
        match self {
            Self::Dense { cols, data, .. } => data[row * cols..(row + 1) * cols].to_vec(),
            Self::Quant {
                cols,
                group_size,
                data,
                scales,
                biases,
                ..
            } => {
                let n_groups = cols / group_size;
                let row_data = &data[row * cols..(row + 1) * cols];
                let mut out = vec![0.0f32; *cols];
                let scale_row = &scales[row * n_groups..(row + 1) * n_groups];
                let bias_row = &biases[row * n_groups..(row + 1) * n_groups];
                for (g, (&s, &b)) in scale_row.iter().zip(bias_row).enumerate() {
                    let col = g * group_size;
                    for j in 0..*group_size {
                        out[col + j] = f32::from(row_data[col + j]) * s + b;
                    }
                }
                out
            }
        }
    }
}

/// Returns `true` when a matvec has enough work to amortize distributing rows over the Rayon
/// pool. Tiny synthetic/test matrices stay sequential and avoid thread-pool overhead.
fn use_parallel_rows(rows: usize, cols: usize) -> bool {
    rows >= 32
        && cols >= 128
        && rows.saturating_mul(cols) >= (1 << 18)
        && rayon::current_num_threads() > 1
}

fn matmul_row_block(rows: usize, cols: usize, batch: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    let target_tasks = threads.saturating_mul(4);
    let by_rows = rows / target_tasks.max(1);
    let by_work = (1usize << 20) / (cols.saturating_mul(batch).max(1));
    by_rows.max(by_work).clamp(1, 64)
}

fn use_parallel_batched(rows: usize, cols: usize, batch: usize) -> bool {
    rows >= 16
        && cols >= 64
        && rows.saturating_mul(cols).saturating_mul(batch) >= (1 << 18)
        && rayon::current_num_threads() > 1
}

fn transpose_rows_batch(tmp: &[f32], rows: usize, batch: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * batch];
    for r in 0..rows {
        let src = &tmp[r * batch..(r + 1) * batch];
        for (b, &value) in src.iter().enumerate() {
            out[b * rows + r] = value;
        }
    }
    out
}

/// Four-way unrolled dense dot product: breaks the serial FMA dependency chain and lets LLVM
/// vectorize the hot matvec loop.
#[inline]
pub(crate) fn dense_dot(row: &[f32], x: &[f32]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let (row_chunks, row_rem) = row.as_chunks::<4>();
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    for (w, v) in row_chunks.iter().zip(x_chunks) {
        acc0 += w[0] * v[0];
        acc1 += w[1] * v[1];
        acc2 += w[2] * v[2];
        acc3 += w[3] * v[3];
    }
    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    for (&w, &v) in row_rem.iter().zip(x_rem) {
        acc += w * v;
    }
    acc
}

/// Unpacks MLX affine-quantized `U32` words (little-endian nibbles/bytes, row-major) from raw
/// safetensors bytes into one byte per element, parallelized over large chunks so model loading
/// does not serialize the unpack loop on one core.
fn unpack_raw_quant(raw: &[u8], bits: usize) -> Vec<u8> {
    const CHUNK_WORDS: usize = 8192;
    let codes_per_word = 32 / bits;
    let n_words = raw.len() / 4;
    let mut codes = vec![0u8; n_words * codes_per_word];
    if n_words == 0 {
        return codes;
    }
    let codes_chunk = CHUNK_WORDS * codes_per_word;
    codes
        .par_chunks_mut(codes_chunk)
        .zip(raw.par_chunks(CHUNK_WORDS * 4))
        .for_each(|(out, raw_chunk)| {
            for (wi, bytes) in raw_chunk.as_chunks::<4>().0.iter().enumerate() {
                let bytes = *bytes;
                let word = u32::from_le_bytes(bytes);
                let base = wi * codes_per_word;
                if bits == 4 {
                    for k in 0..8 {
                        #[allow(clippy::cast_possible_truncation)]
                        let code = ((word >> (k * 4)) & 0xF) as u8;
                        out[base + k] = code;
                    }
                } else {
                    out[base..base + 4].copy_from_slice(&bytes);
                }
            }
        });
    codes
}

/// Scalar fallback for an eight-bit unpacked row dot product.
#[inline]
fn dot_u8_f32(codes: &[u8], x: &[f32]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let (code_chunks, code_rem) = codes.as_chunks::<4>();
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    for (q, v) in code_chunks.iter().zip(x_chunks) {
        acc0 += f32::from(q[0]) * v[0];
        acc1 += f32::from(q[1]) * v[1];
        acc2 += f32::from(q[2]) * v[2];
        acc3 += f32::from(q[3]) * v[3];
    }
    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    for (&q, &v) in code_rem.iter().zip(x_rem) {
        acc += f32::from(q) * v;
    }
    acc
}

/// Computes one quantized affine row dot product using unpacked codes and precomputed per-group
/// activation sums. Caller guarantees `x.len() == cols` and `x_sums.len() == cols / group_size`.
#[allow(clippy::too_many_arguments)]
fn quant_row_dot(
    row: usize,
    cols: usize,
    group_size: usize,
    codes: &[u8],
    scales: &[f32],
    biases: &[f32],
    x: &[f32],
    x_sums: &[f32],
) -> f32 {
    let n_groups = cols / group_size;
    let row_codes = &codes[row * cols..(row + 1) * cols];
    let mut acc = 0.0f32;
    for g in 0..n_groups {
        let base = g * group_size;
        let code_group = &row_codes[base..base + group_size];
        let x_group = &x[base..base + group_size];
        let dot = dot_u8_f32(code_group, x_group);
        let s = scales[row * n_groups + g];
        let b = biases[row * n_groups + g];
        acc += dot * s + x_sums[g] * b;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpack_raw_quant_unpacks_4_and_8_bit_naturally() {
        let raw: Vec<u8> = [0x7654_3210u32, 0xFEDC_BA98u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let codes4 = unpack_raw_quant(&raw, 4);
        assert_eq!(codes4, (0u8..16).collect::<Vec<_>>());
        let codes8 = unpack_raw_quant(&raw, 8);
        assert_eq!(codes8, raw);
        assert_eq!(codes8[0], 0x10);
        assert_eq!(codes8[7], 0xFE);
        assert_eq!(codes8.len(), 8);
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
        let w = LinearWeights::Quant {
            rows: 1,
            cols: 8,
            bits: 8,
            group_size: 4,
            data: vec![1, 2, 3, 4, 4, 3, 2, 1],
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

    #[test]
    fn quant_4bit_matvec_matches_dequantized_row() {
        // Nibbles from one U32 word unpack to codes [0, 1, 2, 3, 4, 5, 6, 7].
        let codes = unpack_raw_quant(&0x7654_3210u32.to_le_bytes(), 4);
        let w = LinearWeights::Quant {
            rows: 1,
            cols: 8,
            bits: 4,
            group_size: 4,
            data: codes,
            scales: vec![0.5, 0.25],
            biases: vec![0.0, 1.0],
        };
        assert_eq!(w.row(0), vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.25, 2.5, 2.75]);
        let x = vec![1.0, 2.0, -1.0, 0.5, 0.25, 0.5, 1.0, -2.0];
        let expected: f32 = w.row(0).iter().zip(&x).map(|(a, b)| a * b).sum();
        let v = w.matvec(&x)[0];
        assert!((v - expected).abs() < 1e-5, "got {v}, expected {expected}");
        assert!((w.dot_row(0, &x) - v).abs() < 1e-5);
    }
}
