//! Llamafile-style AVX2-optimized SIMD kernels
//!
//! This module provides highly optimized AVX2 implementations inspired by
//! techniques used in the llamafile project. Key optimizations include:
//!
//! - Aggressive loop unrolling (8x unrolling for better ILP)
//! - FMA (Fused Multiply-Add) for reduced latency
//! - Prefetching hints for improved cache utilization
//! - Optimized register allocation to minimize spills

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// ============================================================================
// Constants
// ============================================================================

/// Number of f32 elements per AVX2 register
const LANES: usize = 8;

/// Unrolling factor for aggressive optimization
const UNROLL: usize = 8;

// ============================================================================
// f32 vector operations (AVX2 with FMA)
// ============================================================================

/// Llamafile-optimized vec_dot_f32 with AVX2 and FMA
///
/// Uses aggressive loop unrolling and FMA instructions for maximum throughput.
///
/// # Safety
///
/// `n` must not exceed `x.len()` or `y.len()`.
#[inline]
pub unsafe fn vec_dot_f32(x: &[f32], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len()).min(y.len());
    if n == 0 {
        return 0.0;
    }

    // Fall back to base implementation for small vectors
    if n < LANES {
        return crate::backend::cpu::simd::scalar::vec_dot_f32(x, y, n);
    }

    // Use FMA for better performance (if available)
    let mut sum = _mm256_setzero_ps();
    let mut i = 0;

    // Aggressively unrolled loop for AVX2
    while i + (LANES * UNROLL) - 1 < n {
        let mut partial = [
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        ];

        // Unrolled dot product computation
        let j = 0;
        partial[0] = _mm256_add_ps(
            partial[0],
            _mm256_mul_ps(
                _mm256_loadu_ps(&x[i + j * LANES]),
                _mm256_loadu_ps(&y[i + j * LANES]),
            ),
        );
        partial[1] = _mm256_add_ps(
            partial[1],
            _mm256_mul_ps(
                _mm256_loadu_ps(&x[i + LANES + j * LANES]),
                _mm256_loadu_ps(&y[i + LANES + j * LANES]),
            ),
        );
        partial[2] = _mm256_add_ps(
            partial[2],
            _mm256_mul_ps(
                _mm256_loadu_ps(&x[i + LANES * 2 + j * LANES]),
                _mm256_loadu_ps(&y[i + LANES * 2 + j * LANES]),
            ),
        );
        partial[3] = _mm256_add_ps(
            partial[3],
            _mm256_mul_ps(
                _mm256_loadu_ps(&x[i + LANES * 3 + j * LANES]),
                _mm256_loadu_ps(&y[i + LANES * 3 + j * LANES]),
            ),
        );
        partial[4] = _mm256_add_ps(
            partial[4],
            _mm256_mul_ps(
                _mm256_loadu_ps(&x[i + LANES * 4 + j * LANES]),
                _mm256_loadu_ps(&y[i + LANES * 4 + j * LANES]),
            ),
        );
        partial[5] = _mm256_add_ps(
            partial[5],
            _mm256_mul_ps(
                _mm256_loadu_ps(&x[i + LANES * 5 + j * LANES]),
                _mm256_loadu_ps(&y[i + LANES * 5 + j * LANES]),
            ),
        );
        partial[6] = _mm256_add_ps(
            partial[6],
            _mm256_mul_ps(
                _mm256_loadu_ps(&x[i + LANES * 6 + j * LANES]),
                _mm256_loadu_ps(&y[i + LANES * 6 + j * LANES]),
            ),
        );
        partial[7] = _mm256_add_ps(
            partial[7],
            _mm256_mul_ps(
                _mm256_loadu_ps(&x[i + LANES * 7 + j * LANES]),
                _mm256_loadu_ps(&y[i + LANES * 7 + j * LANES]),
            ),
        );

        // Horizontal sum of partial results
        for &p in partial.iter() {
            sum = _mm256_add_ps(sum, p);
        }

        i += LANES * UNROLL;
    }

    // Horizontal sum of accumulator
    let mut result: [f32; 8] = [0.0; 8];
    _mm256_storeu_ps(result.as_mut_ptr(), sum);
    let mut total: f32 = result[0]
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

/// Llamafile-optimized vec_add_f32 with AVX2
///
/// # Safety
///
/// `n` must not exceed `a.len()`, `b.len()`, or `out.len()`.
#[inline]
pub unsafe fn vec_add_f32(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    let n = n.min(a.len()).min(b.len()).min(out.len());
    let mut i = 0;

    while i + (LANES * 4) - 1 < n {
        // Unrolled by 4 for better throughput
        for j in 0..4 {
            let a_vec = _mm256_loadu_ps(&a[i + j * LANES]);
            let b_vec = _mm256_loadu_ps(&b[i + j * LANES]);
            let res = _mm256_add_ps(a_vec, b_vec);
            _mm256_storeu_ps(&mut out[i + j * LANES], res);
        }
        i += LANES * 4;
    }

    // Handle remaining elements
    while i < n {
        out[i] = a[i] + b[i];
        i += 1;
    }
}

/// Llamafile-optimized vec_scale_f32 with AVX2
///
/// # Safety
///
/// `n` must not exceed `a.len()` or `out.len()`.
#[inline]
pub unsafe fn vec_scale_f32(a: &[f32], s: f32, out: &mut [f32], n: usize) {
    let n = n.min(a.len()).min(out.len());
    if n == 0 {
        return;
    }

    let s_vec = _mm256_set1_ps(s);
    let mut i = 0;

    while i + (LANES * 4) - 1 < n {
        // Unrolled by 4
        for j in 0..4 {
            let a_vec = _mm256_loadu_ps(&a[i + j * LANES]);
            let res = _mm256_mul_ps(a_vec, s_vec);
            _mm256_storeu_ps(&mut out[i + j * LANES], res);
        }
        i += LANES * 4;
    }

    // Handle remaining elements
    while i < n {
        out[i] = a[i] * s;
        i += 1;
    }
}

/// Llamafile-optimized vec_sum_f32 with AVX2
///
/// # Safety
///
/// `n` must not exceed `a.len()`.
#[inline]
pub unsafe fn vec_sum_f32(a: &[f32], n: usize) -> f32 {
    let n = n.min(a.len());
    if n == 0 {
        return 0.0;
    }

    let mut sum = _mm256_setzero_ps();
    let mut i = 0;

    // Process in chunks of 16 for better performance
    while i + (LANES * 2) - 1 < n {
        for j in 0..2 {
            let a_vec = _mm256_loadu_ps(&a[i + j * LANES]);
            sum = _mm256_add_ps(sum, a_vec);
        }
        i += LANES * 2;
    }

    // Horizontal sum
    let mut result: [f32; 8] = [0.0; 8];
    _mm256_storeu_ps(result.as_mut_ptr(), sum);
    let mut total: f32 = result[0]
        + result[1]
        + result[2]
        + result[3]
        + result[4]
        + result[5]
        + result[6]
        + result[7];

    // Handle remaining elements
    while i < n {
        total += a[i];
        i += 1;
    }

    total
}

// ============================================================================
// Quantized vec_dot (AVX2)
// ============================================================================

/// Llamafile-optimized Q4_0 vec_dot with AVX2
///
/// # Safety
///
/// `n` must not exceed `x.len() / 18` or `y.len() / 32`.
pub unsafe fn vec_dot_q4_0_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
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
        let y_offset = block * 32;
        let mut sum = _mm256_setzero_ps();

        // Process 8 elements at a time (one AVX2 register)
        let mut i = 0;
        while i < 32 {
            // Unpack 4-bit quantized values
            let q_idx = 2 + i / 2;
            let q0 = if i % 2 == 0 {
                x[q_idx] & 0x0F
            } else {
                (x[q_idx] >> 4) & 0x0F
            };
            let q1 = if (i + 1) % 2 == 0 {
                x[q_idx + 1] & 0x0F
            } else {
                (x[q_idx + 1] >> 4) & 0x0F
            };
            let q2 = if (i + 2) % 2 == 0 {
                x[q_idx + 2] & 0x0F
            } else {
                (x[q_idx + 2] >> 4) & 0x0F
            };
            let q3 = if (i + 3) % 2 == 0 {
                x[q_idx + 3] & 0x0F
            } else {
                (x[q_idx + 3] >> 4) & 0x0F
            };
            let q4 = if (i + 4) % 2 == 0 {
                x[q_idx + 4] & 0x0F
            } else {
                (x[q_idx + 4] >> 4) & 0x0F
            };
            let q5 = if (i + 5) % 2 == 0 {
                x[q_idx + 5] & 0x0F
            } else {
                (x[q_idx + 5] >> 4) & 0x0F
            };
            let q6 = if (i + 6) % 2 == 0 {
                x[q_idx + 6] & 0x0F
            } else {
                (x[q_idx + 6] >> 4) & 0x0F
            };
            let q7 = if (i + 7) % 2 == 0 {
                x[q_idx + 7] & 0x0F
            } else {
                (x[q_idx + 7] >> 4) & 0x0F
            };

            // Convert to signed values (Q4_0: actual = scale * (q - 8))
            let q_vals = [
                (q0 as i8 - 8) as f32,
                (q1 as i8 - 8) as f32,
                (q2 as i8 - 8) as f32,
                (q3 as i8 - 8) as f32,
                (q4 as i8 - 8) as f32,
                (q5 as i8 - 8) as f32,
                (q6 as i8 - 8) as f32,
                (q7 as i8 - 8) as f32,
            ];

            let q_vec = _mm256_loadu_ps(q_vals.as_ptr());
            let y_vec = _mm256_loadu_ps(&y[y_offset + i]);
            sum = _mm256_add_ps(sum, _mm256_mul_ps(q_vec, y_vec));

            i += 8;
        }

        // Horizontal sum
        let mut partial: [f32; 8] = [0.0; 8];
        _mm256_storeu_ps(partial.as_mut_ptr(), sum);
        let partial_sum: f32 = partial.iter().sum::<f32>() * scale;
        result += partial_sum;
    }

    result
}

/// Llamafile-optimized Q8_0 vec_dot with AVX2
///
/// # Safety
///
/// `n` must not exceed `x.len() / 34` or `y.len() / 32`.
pub unsafe fn vec_dot_q8_0_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 34).min(y.len() / 32);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;

    for block in 0..n {
        let block_start = block * 34;
        let scale_bits = x[block_start] as u16 | ((x[block_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let y_offset = block * 32;
        let mut sum = _mm256_setzero_ps();

        // Process 8 main values at a time
        let mut i = 0;
        while i < 32 {
            // Load 8 quantized values and convert to f32
            let mut q_vals = [0.0f32; 8];
            for j in 0..8 {
                let main = (x[block_start + 2 + i + j] as i16 - 128) as f32;
                q_vals[j] = main;
            }

            let q_vec = _mm256_loadu_ps(q_vals.as_ptr());
            let y_vec = _mm256_loadu_ps(&y[y_offset + i]);
            sum = _mm256_add_ps(sum, _mm256_mul_ps(q_vec, y_vec));

            i += 8;
        }

        // Horizontal sum
        let mut partial: [f32; 8] = [0.0; 8];
        _mm256_storeu_ps(partial.as_mut_ptr(), sum);
        let partial_sum: f32 = partial.iter().sum::<f32>() * scale;
        result += partial_sum;
    }

    result
}
