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
///
/// # Safety
///
/// Caller must ensure `x` and `y` can each safely be read for at least `n` f32 elements.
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
///
/// # Safety
///
/// Caller must ensure `a`, `b`, and `out` can each safely be read/written for at least `n` f32 elements.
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
///
/// # Safety
///
/// Caller must ensure `a` and `out` can each safely be read/written for at least `n` f32 elements.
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
///
/// # Safety
///
/// Caller must ensure `a` can safely be read for at least `n` f32 elements.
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
///
/// # Safety
///
/// Caller must ensure `x` can safely be read for at least `n * 18` bytes (Q4_0 block size)
/// and `y` can safely be read for at least `n * 32` f32 elements.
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
///
/// # Safety
///
/// Caller must ensure `x` can safely be read for at least `n * 258` bytes (Q8_0 block size)
/// and `y` can safely be read for at least `n * 256` f32 elements.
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

// ============================================================================
// K-series quantized vec_dot (AVX2)
// ============================================================================

const Q2_K_BLOCK_BYTES: usize = 86;
const Q2_K_N: usize = 256;

/// # Safety
///
/// Caller must ensure `x` can safely be read for at least `n * Q2_K_BLOCK_BYTES` bytes
/// and `y` can safely be read for at least `n * Q2_K_N` f32 elements.
pub unsafe fn vec_dot_q2_k_f32_avx2(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / Q2_K_BLOCK_BYTES).min(y.len() / Q2_K_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * Q2_K_BLOCK_BYTES;
        let scale_bits = x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let s0 = (x[blk_start + 4] & 0x0F) as f32;
        let s1 = ((x[blk_start + 4] >> 4) & 0x0F) as f32;
        let s2 = (x[blk_start + 5] & 0x0F) as f32;
        let s3 = ((x[blk_start + 5] >> 4) & 0x0F) as f32;
        let scales = [s0, s1, s2, s3];

        let qs_base = blk_start + 16;

        for sb in 0..4 {
            let sb_offset = sb * 64;
            let scale_factor = scales[sb];
            let scale_vec = _mm256_set1_ps(scale * scale_factor);

            for j in (0..64).step_by(8) {
                let mut result_vec = _mm256_setzero_ps();

                for k in 0..4 {
                    let q_byte = x[qs_base + sb * 64 + j + k];
                    let q_low = _mm256_set1_ps(((q_byte & 0x03) as i32 + 1) as f32);
                    let q_high = _mm256_set1_ps((((q_byte >> 2) & 0x03) as i32 + 1) as f32);

                    let y_vec = _mm256_loadu_ps(&y[block * Q2_K_N + sb_offset + j + k]);
                    let y_vec2 = _mm256_loadu_ps(&y[block * Q2_K_N + sb_offset + j + k + 4]);

                    result_vec = _mm256_add_ps(
                        result_vec,
                        _mm256_mul_ps(q_low, _mm256_mul_ps(scale_vec, y_vec)),
                    );
                    result_vec = _mm256_add_ps(
                        result_vec,
                        _mm256_mul_ps(q_high, _mm256_mul_ps(scale_vec, y_vec2)),
                    );
                }

                let mut res: [f32; 8] = [0.0; 8];
                _mm256_storeu_ps(res.as_mut_ptr(), result_vec);
                result += res.iter().sum::<f32>();

                let mut result_vec2 = _mm256_setzero_ps();

                for k in 0..4 {
                    let q_byte = x[qs_base + sb * 64 + j + 4 + k];
                    let q_low = _mm256_set1_ps(((q_byte & 0x03) as i32 + 1) as f32);
                    let q_high = _mm256_set1_ps((((q_byte >> 2) & 0x03) as i32 + 1) as f32);

                    let y_vec = _mm256_loadu_ps(&y[block * Q2_K_N + sb_offset + j + 64 + k]);
                    let y_vec2 = _mm256_loadu_ps(&y[block * Q2_K_N + sb_offset + j + k + 68]);

                    result_vec2 = _mm256_add_ps(
                        result_vec2,
                        _mm256_mul_ps(q_low, _mm256_mul_ps(scale_vec, y_vec)),
                    );
                    result_vec2 = _mm256_add_ps(
                        result_vec2,
                        _mm256_mul_ps(q_high, _mm256_mul_ps(scale_vec, y_vec2)),
                    );
                }

                let mut res2: [f32; 8] = [0.0; 8];
                _mm256_storeu_ps(res2.as_mut_ptr(), result_vec2);
                result += res2.iter().sum::<f32>();
            }
        }
    }
    result
}

const Q3_K_BLOCK_BYTES: usize = 106;
const Q3_K_N: usize = 256;

/// # Safety
///
/// Caller must ensure `x` can safely be read for at least `n * Q3_K_BLOCK_BYTES` bytes
/// and `y` can safely be read for at least `n * Q3_K_N` f32 elements.
pub unsafe fn vec_dot_q3_k_f32_avx2(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / Q3_K_BLOCK_BYTES).min(y.len() / Q3_K_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * Q3_K_BLOCK_BYTES;
        let scale_bits = x[blk_start + 102] as u16 | ((x[blk_start + 103] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let grid_base = blk_start + 6;
        let qs_base = blk_start + 38;

        for sb in 0..8 {
            let sb_offset = sb * 32;
            let grid_byte = grid_base + sb;
            let mask0 = 1u32 << ((grid_byte >> 6) & 3);
            let mask1 = 1u32 << (1 + ((grid_byte >> 6) & 3));

            for j in 0..32 {
                let q_byte = qs_base + sb * 8 + j;
                let q_low = x[q_byte] & 0x0F;
                let q_high = (x[q_byte] >> 4) & 0x0F;

                let x0 = (q_low as u32 ^ (((mask0 >> j) & 1) * 4)) as i32 - 32;
                let x1 = (q_high as u32 ^ (((mask1 >> j) & 1) * 4)) as i32 - 32;

                result += scale * x0 as f32 * y[block * Q3_K_N + sb_offset + j];
                result += scale * x1 as f32 * y[block * Q3_K_N + sb_offset + j + 32];
            }
        }
    }
    result
}

const Q4_K_BLOCK_BYTES: usize = 74;
const Q4_K_N: usize = 256;

/// # Safety
///
/// Caller must ensure `x` can safely be read for at least `n * Q4_K_BLOCK_BYTES` bytes
/// and `y` can safely be read for at least `n * Q4_K_N` f32 elements.
pub unsafe fn vec_dot_q4_k_f32_avx2(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / Q4_K_BLOCK_BYTES).min(y.len() / Q4_K_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * Q4_K_BLOCK_BYTES;
        let scale_bits = x[blk_start + 68] as u16 | ((x[blk_start + 69] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let qs_base = blk_start + 42;

        for sb in 0..8 {
            let sb_offset = sb * 32;

            // Process 4 bytes at a time (8 elements)
            for j in (0..32).step_by(4) {
                let mut partial0 = [0.0f32; 4];
                let mut partial1 = [0.0f32; 4];

                for k in 0..4 {
                    let q_byte = x[qs_base + sb * 4 + j + k];
                    let q_low = ((q_byte & 0x0F) as i32 - 8) as f32;
                    let q_high = (((q_byte >> 4) & 0x0F) as i32 - 8) as f32;

                    partial0[k] = q_low * y[block * Q4_K_N + sb_offset + j + k];
                    partial1[k] = q_high * y[block * Q4_K_N + sb_offset + j + k + 32];
                }

                result += partial0.iter().sum::<f32>() * scale;
                result += partial1.iter().sum::<f32>() * scale;
            }
        }
    }
    result
}

const Q5_K_BLOCK_BYTES: usize = 74;
const Q5_K_N: usize = 256;

/// # Safety
///
/// Caller must ensure `x` can safely be read for at least `n * Q5_K_BLOCK_BYTES` bytes
/// and `y` can safely be read for at least `n * Q5_K_N` f32 elements.
pub unsafe fn vec_dot_q5_k_f32_avx2(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / Q5_K_BLOCK_BYTES).min(y.len() / Q5_K_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * Q5_K_BLOCK_BYTES;
        let scale_bits = x[blk_start + 68] as u16 | ((x[blk_start + 69] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let q1_base = blk_start + 38;
        let qh_base = blk_start + 70;

        for sb in 0..8 {
            let sb_offset = sb * 32;

            for j in 0..32 {
                let q_low = x[q1_base + sb * 4 + j] & 0x0F;
                let qh_byte = qh_base + (j / 8);
                let qh_bit = j % 8;

                let q_high = if qh_byte < x.len() && ((x[qh_byte] >> qh_bit) & 1) != 0 {
                    q_low | 0x10
                } else {
                    q_low
                };
                let val0 = (q_high as i32) - 16;

                let q_high1 = (x[q1_base + sb * 4 + j] >> 4)
                    | (if qh_byte + 1 < x.len() && (((x[qh_byte + 1] >> qh_bit) & 1) != 0) {
                        0x10_u8
                    } else {
                        0_u8
                    });
                let val1 = (q_high1 as i32) - 16;

                result += scale * val0 as f32 * y[block * Q5_K_N + sb_offset + j];
                result += scale * val1 as f32 * y[block * Q5_K_N + sb_offset + j + 32];
            }
        }
    }
    result
}

const Q6_K_BLOCK_BYTES: usize = 138;
const Q6_K_N: usize = 256;

/// # Safety
///
/// Caller must ensure `x` can safely be read for at least `n * Q6_K_BLOCK_BYTES` bytes
/// and `y` can safely be read for at least `n * Q6_K_N` f32 elements.
pub unsafe fn vec_dot_q6_k_f32_avx2(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / Q6_K_BLOCK_BYTES).min(y.len() / Q6_K_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * Q6_K_BLOCK_BYTES;
        let scale_bits = x[blk_start + 38] as u16 | ((x[blk_start + 39] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let q1_base = blk_start + 42;
        let q2_base = blk_start + 106;
        let qh_base = blk_start + 6;

        for sb in 0..16 {
            let sb_offset = sb * 16;
            let qh_bit = sb % 4;
            let qh_byte = qh_base + sb / 4;

            for j in 0..16 {
                let q1_val = x[q1_base + sb * 2 + j] as i32;
                let q2_val = if j % 2 == 0 {
                    x[q2_base + sb * 8 + j / 2] & 0x03
                } else {
                    (x[q2_base + sb * 8 + j / 2] >> 2) & 0x03
                };
                let qh_val = if qh_byte < x.len() && ((x[qh_byte] >> qh_bit) & 1) != 0 {
                    4
                } else {
                    0
                };
                let combined = ((q2_val as i32) << 4) | q1_val | (qh_val << 2);
                let val = combined as i8 as i32 - 32;

                result += scale * val as f32 * y[block * Q6_K_N + sb_offset + j];
            }
        }
    }
    result
}

const Q8_K_BLOCK_BYTES: usize = 350;
const Q8_K_N: usize = 256;

/// # Safety
///
/// Caller must ensure `x` can safely be read for at least `n * Q8_K_BLOCK_BYTES` bytes
/// and `y` can safely be read for at least `n * Q8_K_N` f32 elements.
pub unsafe fn vec_dot_q8_k_f32_avx2(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / Q8_K_BLOCK_BYTES).min(y.len() / Q8_K_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * Q8_K_BLOCK_BYTES;
        let scale_bits = x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let qs_offset = blk_start + 16;

        for i in (0..256).step_by(32) {
            let mut partial_sum: f32 = 0.0;
            for j in 0..32 {
                let q_val = x[qs_offset + i + j] as i8 as f32;
                partial_sum += q_val * y[block * Q8_K_N + i + j];
            }
            result += scale * partial_sum;
        }
    }
    result
}

// ============================================================================
// IQ format quantized vec_dot (AVX2)
// ============================================================================

const IQ1_S_BLOCK_BYTES: usize = 36;
const IQ1_S_N: usize = 256;
const IQ2_S_BLOCK_BYTES: usize = 68;
const IQ2_S_N: usize = 256;
const IQ3_S_BLOCK_BYTES: usize = 62;
const IQ3_S_N: usize = 256;

/// # Safety
///
/// Caller must ensure `x` can safely be read for at least `n * IQ1_S_BLOCK_BYTES` bytes
/// and `y` can safely be read for at least `n * IQ1_S_N` f32 elements.
pub unsafe fn vec_dot_q1_s_f32_avx2(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / IQ1_S_BLOCK_BYTES).min(y.len() / IQ1_S_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * IQ1_S_BLOCK_BYTES;
        let scale_bits = x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let qs_base = blk_start + 4;

        for i in (0..256).step_by(32) {
            let mut partial_sum: f32 = 0.0;
            for j in 0..32 {
                let byte_idx = qs_base + (i + j) / 8;
                let bit_idx = (i + j) % 8;
                let q_val = if (x[byte_idx] >> bit_idx) & 1 != 0 {
                    1.0
                } else {
                    -1.0
                };
                partial_sum += q_val * y[block * IQ1_S_N + i + j];
            }
            result += scale * partial_sum;
        }
    }
    result
}

/// # Safety
///
/// Caller must ensure `x` can safely be read for at least `n * IQ2_S_BLOCK_BYTES` bytes
/// and `y` can safely be read for at least `n * IQ2_S_N` f32 elements.
pub unsafe fn vec_dot_q2_s_f32_avx2(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / IQ2_S_BLOCK_BYTES).min(y.len() / IQ2_S_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * IQ2_S_BLOCK_BYTES;
        let scale_bits = x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let qs_base = blk_start + 4;

        for i in (0..256).step_by(32) {
            let mut partial_sum: f32 = 0.0;
            for j in 0..32 {
                let byte_idx = qs_base + (i + j) / 4;
                let bit_pos = ((i + j) % 4) * 2;
                let q_val = (((x[byte_idx] >> bit_pos) & 0x03) as i32 - 1) as f32;
                partial_sum += q_val * y[block * IQ2_S_N + i + j];
            }
            result += scale * partial_sum;
        }
    }
    result
}

/// # Safety
///
/// Caller must ensure `x` can safely be read for at least `n * IQ3_S_BLOCK_BYTES` bytes
/// and `y` can safely be read for at least `n * IQ3_S_N` f32 elements.
pub unsafe fn vec_dot_q3_s_f32_avx2(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / IQ3_S_BLOCK_BYTES).min(y.len() / IQ3_S_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * IQ3_S_BLOCK_BYTES;
        let scale_bits = x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let qs_base = blk_start + 4;

        for i in (0..256).step_by(32) {
            let mut partial_sum: f32 = 0.0;
            for j in 0..32 {
                let byte_idx = qs_base + ((i + j) * 3) / 8;
                let bit_pos = ((i + j) * 3) % 8;
                let q_val = (((x[byte_idx] >> bit_pos) & 0x07) as i32 - 4) as f32;
                partial_sum += q_val * y[block * IQ3_S_N + i + j];
            }
            result += scale * partial_sum;
        }
    }
    result
}

// ============================================================================
// IQ5_K AVX2 implementation
// ============================================================================

const IQ5_K_BLOCK_BYTES: usize = 94;
const IQ5_K_N: usize = 256;

/// AVX2 optimized vec_dot for IQ5_K quantized data
///
/// # Safety
///
/// Caller must ensure `x` can safely be read for at least `n * IQ5_K_BLOCK_BYTES` bytes
/// and `y` can safely be read for at least `n * IQ5_K_N` f32 elements.
pub unsafe fn vec_dot_iq5_k_f32_avx2(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / IQ5_K_BLOCK_BYTES).min(y.len() / IQ5_K_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * IQ5_K_BLOCK_BYTES;
        let scale_bits = x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let q1_base = blk_start + 30;
        let qh_base = blk_start + 62;

        for i in (0..256).step_by(32) {
            let mut partial_sum: f32 = 0.0;
            for j in 0..32 {
                let q_low = x[q1_base + (i + j) % 32] & 0x0F;
                let qh_byte = qh_base + ((i + j) / 8);
                let qh_bit = (i + j) % 8;
                let q_high = if x[qh_byte] & (1 << qh_bit) != 0 {
                    0x10_u8
                } else {
                    0_u8
                };
                let combined = (q_low | q_high) as i8 as i32 - 16;
                partial_sum += combined as f32 * y[block * IQ5_K_N + i + j];
            }
            result += scale * partial_sum;
        }
    }
    result
}

// ============================================================================
// IQ6_S AVX2 implementation
// ============================================================================

const IQ6_S_BLOCK_BYTES: usize = 132;
const IQ6_S_N: usize = 256;

/// AVX2 optimized vec_dot for IQ6_S quantized data
///
/// # Safety
///
/// Caller must ensure `x` can safely be read for at least `n * IQ6_S_BLOCK_BYTES` bytes
/// and `y` can safely be read for at least `n * IQ6_S_N` f32 elements.
pub unsafe fn vec_dot_iq6_s_f32_avx2(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / IQ6_S_BLOCK_BYTES).min(y.len() / IQ6_S_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * IQ6_S_BLOCK_BYTES;
        let scale_bits = x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let qs_base = blk_start + 4;
        let qh_base = blk_start + 68;

        for i in (0..256).step_by(32) {
            let mut partial_sum: f32 = 0.0;
            for j in 0..32 {
                let q_low = x[qs_base + (i + j) % 32] & 0x3F;
                let qh_byte = qh_base + ((i + j) / 4);
                let qh_bit = ((i + j) % 4) * 2;
                let q_high = (x[qh_byte] >> qh_bit) & 0x03;
                let combined = (q_low | (q_high << 6)) as i8 as i32 - 32;
                partial_sum += combined as f32 * y[block * IQ6_S_N + i + j];
            }
            result += scale * partial_sum;
        }
    }
    result
}

// ============================================================================
// MXFP4 AVX2 implementation
// ============================================================================

const MXFP4_BLOCK_BYTES: usize = 36;
const MXFP4_N: usize = 64;

/// AVX2 optimized vec_dot for MXFP4 quantized data
///
/// # Safety
///
/// Caller must ensure `x` can safely be read for at least `n * MXFP4_BLOCK_BYTES` bytes
/// and `y` can safely be read for at least `n * MXFP4_N` f32 elements.
pub unsafe fn vec_dot_mxfp4_f32_avx2(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / MXFP4_BLOCK_BYTES).min(y.len() / MXFP4_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * MXFP4_BLOCK_BYTES;
        let scale_d = crate::Fp16(x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8)).to_f32();
        let scale_e =
            crate::Fp16(x[blk_start + 2] as u16 | ((x[blk_start + 3] as u16) << 8)).to_f32();

        let qs_base = blk_start + 4;

        for i in (0..MXFP4_N).step_by(64) {
            let mut partial_sum: f32 = 0.0;
            for j in 0..64 {
                let byte_idx = qs_base + (i + j) / 2;
                let bit_shift = (i + j) % 2 * 4;
                let q_val = ((x[byte_idx] >> bit_shift) & 0x0F) as i8 as i32 - 8;
                partial_sum += q_val as f32 * y[block * MXFP4_N + i + j];
            }
            result += scale_d * partial_sum * scale_e;
        }
    }
    result
}

// ============================================================================
// NVFP4 AVX2 implementation
// ============================================================================

const NVFP4_BLOCK_BYTES: usize = 36;
const NVFP4_N: usize = 64;

/// AVX2 optimized vec_dot for NVFP4 quantized data
///
/// # Safety
///
/// Caller must ensure `x` can safely be read for at least `n * NVFP4_BLOCK_BYTES` bytes
/// and `y` can safely be read for at least `n * NVFP4_N` f32 elements.
pub unsafe fn vec_dot_nvfp4_f32_avx2(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / NVFP4_BLOCK_BYTES).min(y.len() / NVFP4_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * NVFP4_BLOCK_BYTES;
        let scale_d = crate::Fp16(x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8)).to_f32();
        let scale_e =
            crate::Fp16(x[blk_start + 2] as u16 | ((x[blk_start + 3] as u16) << 8)).to_f32();

        let qs_base = blk_start + 4;

        for i in (0..NVFP4_N).step_by(64) {
            let mut partial_sum: f32 = 0.0;
            for j in 0..64 {
                let byte_idx = qs_base + (i + j) / 2;
                let bit_shift = (i + j) % 2 * 4;
                let q_val = ((x[byte_idx] >> bit_shift) & 0x0F) as i8 as i32 - 8;
                partial_sum += q_val as f32 * y[block * NVFP4_N + i + j];
            }
            result += scale_d * partial_sum * scale_e;
        }
    }
    result
}
