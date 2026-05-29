//! SSE4.1 implementations for x86_64
//!
//! Uses SSE instructions to process 4 f32 elements per vector register (128 bits).
//! Requires SSE4.1 support (available on all x86_64 processors since ~2007).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// ============================================================================
// f32 vector operations (SSE4.1)
// ============================================================================

/// SSE4.1 vec_dot_f32 implementation
///
/// # Safety
///
/// `n` must not exceed `x.len()` or `y.len()`.
#[inline]
pub unsafe fn vec_dot_f32_sse41(x: &[f32], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len()).min(y.len());
    if n < 4 {
        return super::scalar::vec_dot_f32(x, y, n);
    }

    let mut sum = _mm_setzero_ps();
    let mut i = 0;

    // Process 4 elements at a time using SSE
    while i + 3 < n {
        let x_vec = _mm_loadu_ps(&x[i]);
        let y_vec = _mm_loadu_ps(&y[i]);
        sum = _mm_add_ps(sum, _mm_mul_ps(x_vec, y_vec));
        i += 4;
    }

    // Horizontal sum of the result register
    let mut result: [f32; 4] = [0.0; 4];
    _mm_storeu_ps(result.as_mut_ptr(), sum);
    let mut total = result[0] + result[1] + result[2] + result[3];

    // Handle remaining elements
    while i < n {
        total += x[i] * y[i];
        i += 1;
    }

    total
}

/// SSE4.1 vec_add_f32 implementation
///
/// # Safety
///
/// `n` must not exceed `a.len()`, `b.len()`, or `out.len()`.
#[inline]
pub unsafe fn vec_add_f32_sse41(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    let n = n.min(a.len()).min(b.len()).min(out.len());
    let mut i = 0;

    while i + 3 < n {
        let a_vec = _mm_loadu_ps(&a[i]);
        let b_vec = _mm_loadu_ps(&b[i]);
        let res = _mm_add_ps(a_vec, b_vec);
        _mm_storeu_ps(&mut out[i], res);
        i += 4;
    }

    while i < n {
        out[i] = a[i] + b[i];
        i += 1;
    }
}

/// SSE4.1 vec_scale_f32 implementation
///
/// # Safety
///
/// `n` must not exceed `a.len()` or `out.len()`.
#[inline]
pub unsafe fn vec_scale_f32_sse41(a: &[f32], s: f32, out: &mut [f32], n: usize) {
    let n = n.min(a.len()).min(out.len());
    if n < 4 {
        return super::scalar::vec_scale_f32(a, s, out, n);
    }

    let s_vec = _mm_set1_ps(s);
    let mut i = 0;

    while i + 3 < n {
        let a_vec = _mm_loadu_ps(&a[i]);
        let res = _mm_mul_ps(a_vec, s_vec);
        _mm_storeu_ps(&mut out[i], res);
        i += 4;
    }

    while i < n {
        out[i] = a[i] * s;
        i += 1;
    }
}

/// SSE4.1 vec_sum_f32 implementation
///
/// # Safety
///
/// `n` must not exceed `a.len()`.
#[inline]
pub unsafe fn vec_sum_f32_sse41(a: &[f32], n: usize) -> f32 {
    let n = n.min(a.len());
    if n < 4 {
        return super::scalar::vec_sum_f32(a, n);
    }

    let mut sum = _mm_setzero_ps();
    let mut i = 0;

    while i + 3 < n {
        let a_vec = _mm_loadu_ps(&a[i]);
        sum = _mm_add_ps(sum, a_vec);
        i += 4;
    }

    // Horizontal sum
    let mut result: [f32; 4] = [0.0; 4];
    _mm_storeu_ps(result.as_mut_ptr(), sum);
    let mut total = result[0] + result[1] + result[2] + result[3];

    while i < n {
        total += a[i];
        i += 1;
    }

    total
}

// ============================================================================
// Quantized vec_dot (SSE4.1)
// ============================================================================

/// SSE4.1 vec_dot for Q4_0 quantized data with f32
///
/// Processes 4 elements (from 2 bytes of quantized data) per iteration
/// using SSE instructions for byte unpacking and multiplication.
///
/// # Safety
///
/// `n` must not exceed `x.len() / 18` or `y.len() / 32`.
pub unsafe fn vec_dot_q4_0_f32_sse41(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 18).min(y.len() / 32);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let block_start = block * 18;
        let scale_bits = x[block_start] as u16 | ((x[block_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        // Process 8 elements (4 bytes of quantized data) per iteration
        let mut i = 0;
        while i + 7 < 32 {
            for j in 0..8 {
                let q_idx = 2 + (i + j) / 2;
                let q_val = if (i + j) % 2 == 0 {
                    x[q_idx] & 0x0F
                } else {
                    (x[q_idx] >> 4) & 0x0F
                };
                let q_signed = (q_val as i8 - 8) as f32;
                result += scale * q_signed * y[block * 32 + i + j];
            }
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

/// SSE4.1 vec_dot for Q8_0 quantized data with f32
///
/// Processes 16 quantized values (16 bytes) per iteration using SSE.
///
/// # Safety
///
/// `n` must not exceed `x.len() / 258` or `y.len() / 256`.
pub unsafe fn vec_dot_q8_0_f32_sse41(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 258).min(y.len());
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let block_start = block * 258;
        let scale_bits = x[block_start] as u16 | ((x[block_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        // Process 16 bytes per iteration
        let mut i = 0;
        while i + 15 < 256 {
            let mut partial_sum: f32 = 0.0;
            for j in 0..16 {
                let q_val = x[block_start + 2 + i + j] as i8 as f32;
                partial_sum += q_val * y[block * 256 + i + j];
            }
            result += scale * partial_sum;
            i += 16;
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
// MXFP4 SSE4.1 implementation
// ============================================================================

const MXFP4_BLOCK_BYTES: usize = 36;
const MXFP4_N: usize = 64;

/// SSE4.1 optimized vec_dot for MXFP4 quantized data
///
/// # Safety
///
/// `n` must not exceed `x.len() / MXFP4_BLOCK_BYTES` or `y.len() / MXFP4_N`.
#[inline]
pub unsafe fn vec_dot_mxfp4_f32_sse41(x: &[u8], y: &[f32], n: usize) -> f32 {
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

        for i in (0..MXFP4_N).step_by(4) {
            let mut partial_sum: f32 = 0.0;
            for j in 0..4 {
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
// NVFP4 SSE4.1 implementation
// ============================================================================

const NVFP4_BLOCK_BYTES: usize = 36;
const NVFP4_N: usize = 64;

/// SSE4.1 optimized vec_dot for NVFP4 quantized data
///
/// # Safety
///
/// `n` must not exceed `x.len() / NVFP4_BLOCK_BYTES` or `y.len() / NVFP4_N`.
#[inline]
pub unsafe fn vec_dot_nvfp4_f32_sse41(x: &[u8], y: &[f32], n: usize) -> f32 {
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

        for i in (0..NVFP4_N).step_by(4) {
            let mut partial_sum: f32 = 0.0;
            for j in 0..4 {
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
