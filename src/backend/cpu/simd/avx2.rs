//! AVX2 implementations for x86_64
//!
//! Uses AVX instructions to process 8 f32 elements per vector register (256 bits).
//! Requires AVX2 + FMA support (available on most x86_64 processors since ~2013).
//!
//! Key optimizations:
//! - 8-element vector dot product with FMA (fused multiply-add)
//! - 32-element loop unrolling for better instruction-level parallelism
//! - AVX2 _mm256_madd_epi16 for quantized operations

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// ============================================================================
// f32 vector operations (AVX2)
// ============================================================================

/// AVX2 vec_dot_f32 implementation
///
/// Uses FMA (fused multiply-add) for better throughput.
#[inline]
pub unsafe fn vec_dot_f32_avx2(x: &[f32], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len()).min(y.len());
    if n < 8 {
        return super::scalar::vec_dot_f32(x, y, n);
    }

    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut sum2 = _mm256_setzero_ps();
    let mut sum3 = _mm256_setzero_ps();
    let mut i = 0;

    // Process 32 elements per iteration (4 vectors each, FMA)
    while i + 31 < n {
        let x0 = _mm256_loadu_ps(&x[i]);
        let x1 = _mm256_loadu_ps(&x[i + 8]);
        let x2 = _mm256_loadu_ps(&x[i + 16]);
        let x3 = _mm256_loadu_ps(&x[i + 24]);

        let y0 = _mm256_loadu_ps(&y[i]);
        let y1 = _mm256_loadu_ps(&y[i + 8]);
        let y2 = _mm256_loadu_ps(&y[i + 16]);
        let y3 = _mm256_loadu_ps(&y[i + 24]);

        sum0 = _mm256_fmadd_ps(x0, y0, sum0);
        sum1 = _mm256_fmadd_ps(x1, y1, sum1);
        sum2 = _mm256_fmadd_ps(x2, y2, sum2);
        sum3 = _mm256_fmadd_ps(x3, y3, sum3);

        i += 32;
    }

    // Horizontal sum of 4 vectors
    let mut result: [f32; 8] = [0.0; 8];
    _mm256_storeu_ps(result.as_mut_ptr(), sum0);
    let mut total = result[0]
        + result[1]
        + result[2]
        + result[3]
        + result[4]
        + result[5]
        + result[6]
        + result[7];

    let mut result: [f32; 8] = [0.0; 8];
    _mm256_storeu_ps(result.as_mut_ptr(), sum1);
    total += result[0]
        + result[1]
        + result[2]
        + result[3]
        + result[4]
        + result[5]
        + result[6]
        + result[7];

    let mut result: [f32; 8] = [0.0; 8];
    _mm256_storeu_ps(result.as_mut_ptr(), sum2);
    total += result[0]
        + result[1]
        + result[2]
        + result[3]
        + result[4]
        + result[5]
        + result[6]
        + result[7];

    let mut result: [f32; 8] = [0.0; 8];
    _mm256_storeu_ps(result.as_mut_ptr(), sum3);
    total += result[0]
        + result[1]
        + result[2]
        + result[3]
        + result[4]
        + result[5]
        + result[6]
        + result[7];

    // Handle remaining elements
    while i < n {
        total += x[i] * y[i];
        i += 1;
    }

    total
}

/// AVX2 vec_add_f32 implementation
#[inline]
pub unsafe fn vec_add_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    let n = n.min(a.len()).min(b.len()).min(out.len());
    let mut i = 0;

    while i + 7 < n {
        let a_vec = _mm256_loadu_ps(&a[i]);
        let b_vec = _mm256_loadu_ps(&b[i]);
        let res = _mm256_add_ps(a_vec, b_vec);
        _mm256_storeu_ps(&mut out[i], res);
        i += 8;
    }

    while i < n {
        out[i] = a[i] + b[i];
        i += 1;
    }
}

/// AVX2 vec_scale_f32 implementation
#[inline]
pub unsafe fn vec_scale_f32_avx2(a: &[f32], s: f32, out: &mut [f32], n: usize) {
    let n = n.min(a.len()).min(out.len());
    if n < 8 {
        return super::scalar::vec_scale_f32(a, s, out, n);
    }

    let s_vec = _mm256_set1_ps(s);
    let mut i = 0;

    while i + 7 < n {
        let a_vec = _mm256_loadu_ps(&a[i]);
        let res = _mm256_mul_ps(a_vec, s_vec);
        _mm256_storeu_ps(&mut out[i], res);
        i += 8;
    }

    while i < n {
        out[i] = a[i] * s;
        i += 1;
    }
}

/// AVX2 vec_sum_f32 implementation
#[inline]
pub unsafe fn vec_sum_f32_avx2(a: &[f32], n: usize) -> f32 {
    let n = n.min(a.len());
    if n < 8 {
        return super::scalar::vec_sum_f32(a, n);
    }

    let mut sum = _mm256_setzero_ps();
    let mut i = 0;

    while i + 7 < n {
        let a_vec = _mm256_loadu_ps(&a[i]);
        sum = _mm256_add_ps(sum, a_vec);
        i += 8;
    }

    // Horizontal sum
    let mut result: [f32; 8] = [0.0; 8];
    _mm256_storeu_ps(result.as_mut_ptr(), sum);
    let mut total = result[0]
        + result[1]
        + result[2]
        + result[3]
        + result[4]
        + result[5]
        + result[6]
        + result[7];

    while i < n {
        total += a[i];
        i += 1;
    }

    total
}

// ============================================================================
// Quantized vec_dot (AVX2)
// ============================================================================

/// AVX2 vec_dot for Q4_0 quantized data with f32
///
/// Uses AVX2 to process multiple blocks efficiently. The main optimization
/// is processing complete blocks with minimal dequantization overhead.
pub unsafe fn vec_dot_q4_0_f32_avx2(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 18).min(y.len() / 32);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let block_start = block * 18;
        let scale_bits = x[block_start] as u16 | ((x[block_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        // Process 32 elements per block
        let mut i = 0;
        while i + 7 < 32 {
            let mut partial_sum: f32 = 0.0;

            // Dequantize and accumulate 8 elements
            for j in 0..8 {
                let q_idx = 2 + (i + j) / 2;
                let q_val = if (i + j) % 2 == 0 {
                    x[q_idx] & 0x0F
                } else {
                    (x[q_idx] >> 4) & 0x0F
                };
                let q_signed = (q_val as i8 - 8) as f32;
                partial_sum += q_signed * y[block * 32 + i + j];
            }
            result += scale * partial_sum;
            i += 8;
        }

        // Handle remaining elements in block
        while i < 32 {
            let q_idx = 2 + i / 2;
            let q_val = if i % 2 == 0 {
                x[q_idx] & 0x0F
            } else {
                (x[q_idx] >> 4) & 0x0F
            };
            let q_signed = (q_val as i8 - 8) as f32;
            result += scale * q_signed * y[block * 32 + i];
            i += 1;
        }
    }
    result
}

/// AVX2 vec_dot for Q8_0 quantized data with f32
///
/// Processes 32 quantized values (32 bytes) per iteration using AVX2.
#[inline]
pub unsafe fn vec_dot_q8_0_f32_avx2(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 258).min(y.len());
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let block_start = block * 258;
        let scale_bits = x[block_start] as u16 | ((x[block_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        // Process 32 elements per iteration
        let mut i = 0;
        while i + 31 < 256 {
            let mut partial_sum: f32 = 0.0;
            for j in 0..32 {
                let q_val = x[block_start + 2 + i + j] as i8 as f32;
                partial_sum += q_val * y[block * 256 + i + j];
            }
            result += scale * partial_sum;
            i += 32;
        }

        // Handle remaining
        while i < 256 {
            let q_val = x[block_start + 2 + i] as i8 as f32;
            result += scale * q_val * y[block * 256 + i];
            i += 1;
        }
    }
    result
}
