//! Runtime-dispatched SIMD kernels for the CPU linear algebra hot paths.
//!
//! Only the x86-64 AVX2/FMA kernels use `unsafe`; every pointer operation is confined to a
//! `#[target_feature]` function guarded by `has_avx2_fma()`. All other targets fall back to the
//! portable scalar kernels in `weights.rs`.

/// Returns `true` when AVX2 and FMA can be used on this CPU.
#[cfg(any(target_arch = "x86_64", test))]
#[inline]
pub(crate) fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Horizontal sum of eight `f32` lanes.
///
/// # Safety
///
/// The caller must have AVX enabled.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps,
        _mm256_castps256_ps128, _mm256_extractf128_ps,
    };
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum = _mm_add_ps(lo, hi);
    let sums = _mm_add_ps(sum, _mm_movehdup_ps(sum));
    let sums = _mm_add_ss(sums, _mm_movehl_ps(sums, sums));
    _mm_cvtss_f32(sums)
}

/// Dense `row` dot `x`, using AVX2/FMA when available and a portable scalar loop otherwise.
#[inline]
pub(crate) fn dot_dense(row: &[f32], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were detected above; dot kernels tolerate length mismatch via
        // debug assertions and callers always pass matching slices.
        return unsafe { dense_dot_avx2(row, x) };
    }
    crate::weights::dense_dot(row, x)
}

/// AVX2/FMA dense `row` dot `x`.
///
/// # Safety
///
/// The CPU must support AVX2 and FMA, and `row.len() == x.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dense_dot_avx2(row: &[f32], x: &[f32]) -> f32 {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps};
    debug_assert_eq!(row.len(), x.len());
    let len = row.len().min(x.len());
    let mut i = 0usize;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    unsafe {
        let rp = row.as_ptr();
        let xp = x.as_ptr();
        while i + 32 <= len {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(rp.add(i)), _mm256_loadu_ps(xp.add(i)), a0);
            a1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(rp.add(i + 8)),
                _mm256_loadu_ps(xp.add(i + 8)),
                a1,
            );
            a2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(rp.add(i + 16)),
                _mm256_loadu_ps(xp.add(i + 16)),
                a2,
            );
            a3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(rp.add(i + 24)),
                _mm256_loadu_ps(xp.add(i + 24)),
                a3,
            );
            i += 32;
        }
    }
    let mut acc = unsafe { hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) };
    while i < len {
        acc += row[i] * x[i];
        i += 1;
    }
    acc
}

/// One quantized affine row dot product using AVX2/FMA per-group kernels.
///
/// # Safety
///
/// The CPU must support AVX2 and FMA; caller guarantees dimensions as for `quant_row_dot`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn quant_row_dot_avx2(
    row: usize,
    cols: usize,
    group_size: usize,
    codes: &[u8],
    scales: &[f32],
    biases: &[f32],
    x: &[f32],
    x_sums: &[f32],
) -> f32 {
    use std::arch::x86_64::{
        _mm_loadl_epi64, _mm256_add_ps, _mm256_cvtepi32_ps, _mm256_cvtepu8_epi32, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_setzero_ps,
    };
    let n_groups = cols / group_size;
    let row_codes = &codes[row * cols..(row + 1) * cols];
    let scale_row = &scales[row * n_groups..(row + 1) * n_groups];
    let bias_row = &biases[row * n_groups..(row + 1) * n_groups];
    let mut acc = 0.0f32;
    for g in 0..n_groups {
        let base = g * group_size;
        let code_group = &row_codes[base..base + group_size];
        let x_group = &x[base..base + group_size];
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        unsafe {
            let cp = code_group.as_ptr();
            let xp = x_group.as_ptr();
            while i + 32 <= group_size {
                let c0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(cp.add(i).cast()));
                let c1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(cp.add(i + 8).cast()));
                let c2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(cp.add(i + 16).cast()));
                let c3 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(cp.add(i + 24).cast()));
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c0), _mm256_loadu_ps(xp.add(i)), a0);
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c1), _mm256_loadu_ps(xp.add(i + 8)), a1);
                a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c2), _mm256_loadu_ps(xp.add(i + 16)), a2);
                a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c3), _mm256_loadu_ps(xp.add(i + 24)), a3);
                i += 32;
            }
        }
        let mut dot =
            unsafe { hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) };
        while i < group_size {
            dot += f32::from(code_group[i]) * x_group[i];
            i += 1;
        }
        acc += dot * scale_row[g] + x_sums[g] * bias_row[g];
    }
    acc
}

/// Computes a contiguous range of quantized output rows for a batch of activation vectors.
///
/// For every group of eight tokens the weight codes are loaded and converted from `u8` to `f32`
/// once, then multiplied against all eight activation vectors. This removes the repeated code
/// unpack/conversion work from batched prefill while preserving the packed activation layout
/// (`xs` is `[batch, cols]`, `out_chunk` is `[rows_end - rows_start, batch]`).
///
/// # Safety
///
/// The CPU must support AVX2 and FMA; dimensions must match the `LinearWeights::Quant` invariants
/// and `out_chunk.len() == (rows_end - rows_start) * batch`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) unsafe fn quant_rows_batch_avx2(
    rows_start: usize,
    rows_end: usize,
    cols: usize,
    group_size: usize,
    codes: &[u8],
    scales: &[f32],
    biases: &[f32],
    xs: &[f32],
    x_sums: &[f32],
    batch: usize,
    out_chunk: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm_loadl_epi64, _mm256_cvtepi32_ps, _mm256_cvtepu8_epi32, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps,
    };
    let n_groups = cols / group_size;
    for local_r in 0..rows_end.saturating_sub(rows_start) {
        let r = rows_start + local_r;
        let row_codes = &codes[r * cols..(r + 1) * cols];
        let scale_row = &scales[r * n_groups..(r + 1) * n_groups];
        let bias_row = &biases[r * n_groups..(r + 1) * n_groups];
        let out_row = &mut out_chunk[local_r * batch..(local_r + 1) * batch];
        let mut b0 = 0usize;
        while b0 + 8 <= batch {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut acc4 = _mm256_setzero_ps();
            let mut acc5 = _mm256_setzero_ps();
            let mut acc6 = _mm256_setzero_ps();
            let mut acc7 = _mm256_setzero_ps();
            // Scalar tail + per-group bias contributions for each of the eight tokens.
            let mut extras = [0.0f32; 8];
            for g in 0..n_groups {
                let base = g * group_size;
                let code_group = &row_codes[base..base + group_size];
                let (chunks, tail) = code_group.as_chunks::<8>();
                let scale_vec = _mm256_set1_ps(scale_row[g]);
                let mut i = 0usize;
                unsafe {
                    let cp = code_group.as_ptr();
                    let x0 = xs.as_ptr().add(b0 * cols + base);
                    let x1 = x0.add(cols);
                    let x2 = x1.add(cols);
                    let x3 = x2.add(cols);
                    let x4 = x3.add(cols);
                    let x5 = x4.add(cols);
                    let x6 = x5.add(cols);
                    let x7 = x6.add(cols);
                    for _ in chunks {
                        let c = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                                cp.add(i).cast(),
                            ))),
                            scale_vec,
                        );
                        acc0 = _mm256_fmadd_ps(c, _mm256_loadu_ps(x0.add(i)), acc0);
                        acc1 = _mm256_fmadd_ps(c, _mm256_loadu_ps(x1.add(i)), acc1);
                        acc2 = _mm256_fmadd_ps(c, _mm256_loadu_ps(x2.add(i)), acc2);
                        acc3 = _mm256_fmadd_ps(c, _mm256_loadu_ps(x3.add(i)), acc3);
                        acc4 = _mm256_fmadd_ps(c, _mm256_loadu_ps(x4.add(i)), acc4);
                        acc5 = _mm256_fmadd_ps(c, _mm256_loadu_ps(x5.add(i)), acc5);
                        acc6 = _mm256_fmadd_ps(c, _mm256_loadu_ps(x6.add(i)), acc6);
                        acc7 = _mm256_fmadd_ps(c, _mm256_loadu_ps(x7.add(i)), acc7);
                        i += 8;
                    }
                }
                let scale = scale_row[g];
                for (t, &code) in tail.iter().enumerate() {
                    let col = base + i + t;
                    let weighted = f32::from(code) * scale;
                    extras[0] += weighted * xs[b0 * cols + col];
                    extras[1] += weighted * xs[(b0 + 1) * cols + col];
                    extras[2] += weighted * xs[(b0 + 2) * cols + col];
                    extras[3] += weighted * xs[(b0 + 3) * cols + col];
                    extras[4] += weighted * xs[(b0 + 4) * cols + col];
                    extras[5] += weighted * xs[(b0 + 5) * cols + col];
                    extras[6] += weighted * xs[(b0 + 6) * cols + col];
                    extras[7] += weighted * xs[(b0 + 7) * cols + col];
                }
                let bias = bias_row[g];
                extras[0] += x_sums[b0 * n_groups + g] * bias;
                extras[1] += x_sums[(b0 + 1) * n_groups + g] * bias;
                extras[2] += x_sums[(b0 + 2) * n_groups + g] * bias;
                extras[3] += x_sums[(b0 + 3) * n_groups + g] * bias;
                extras[4] += x_sums[(b0 + 4) * n_groups + g] * bias;
                extras[5] += x_sums[(b0 + 5) * n_groups + g] * bias;
                extras[6] += x_sums[(b0 + 6) * n_groups + g] * bias;
                extras[7] += x_sums[(b0 + 7) * n_groups + g] * bias;
            }
            let sums = unsafe {
                [
                    hsum256(acc0),
                    hsum256(acc1),
                    hsum256(acc2),
                    hsum256(acc3),
                    hsum256(acc4),
                    hsum256(acc5),
                    hsum256(acc6),
                    hsum256(acc7),
                ]
            };
            for (j, sum) in sums.into_iter().enumerate() {
                out_row[b0 + j] = sum + extras[j];
            }
            b0 += 8;
        }
        while b0 < batch {
            let dot = unsafe {
                quant_row_dot_avx2(
                    r,
                    cols,
                    group_size,
                    codes,
                    scales,
                    biases,
                    &xs[b0 * cols..(b0 + 1) * cols],
                    &x_sums[b0 * n_groups..(b0 + 1) * n_groups],
                )
            };
            out_row[b0] = dot;
            b0 += 1;
        }
    }
}

/// Adds `scale * src` into `dst` in place using AVX2/FMA when available.
#[inline]
pub(crate) fn axpy(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: AVX2 and FMA were detected at runtime and all loads/stores stay within
            // the equal-length slices.
            unsafe {
                axpy_avx2(dst, src, scale);
            }
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};
    let len = dst.len();
    let mut idx = 0;
    // SAFETY: every access is bounded by `idx + 8 <= len`.
    unsafe {
        let vscale = _mm256_set1_ps(scale);
        while idx + 8 <= len {
            let dst_vec = _mm256_loadu_ps(dst.as_ptr().add(idx));
            let src_vec = _mm256_loadu_ps(src.as_ptr().add(idx));
            let acc = _mm256_fmadd_ps(src_vec, vscale, dst_vec);
            _mm256_storeu_ps(dst.as_mut_ptr().add(idx), acc);
            idx += 8;
        }
    }
    for rem in idx..len {
        dst[rem] += src[rem] * scale;
    }
}
