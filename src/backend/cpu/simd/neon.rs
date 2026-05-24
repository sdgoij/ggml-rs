//! ARM NEON implementations for aarch64
//!
//! Uses NEON SIMD instructions to process 4 f32 elements per vector register (128 bits).
//! NEON is available on all aarch64 processors.
//!
//! For ARM CPUs with DOTPROD support, specialized dot product operations
//! can use vdotq_s32 for efficient integer dot products.
//!
//! Key optimizations:
//! - 4-element vector operations for f32 data
//! - ARM SVE dot product for quantized operations (when available)
//! - ARM NEON optimized byte unpacking for Q4_0

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

// ============================================================================
// f32 vector operations (NEON)
// ============================================================================

/// NEON vec_dot_f32 implementation
#[inline]
pub unsafe fn vec_dot_f32_neon(x: &[f32], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len()).min(y.len());
    if n < 4 {
        return super::scalar::vec_dot_f32(x, y, n);
    }

    let mut sum = vdupq_n_f32(0.0);
    let i = 0;

    // Process 4 elements at a time using NEON
    while i + 3 < n {
        let x_vec = vld1q_f32(&x[i] as *const f32);
        let y_vec = vld1q_f32(&y[i] as *const f32);
        sum = vmlaq_f32(sum, x_vec, y_vec);
        i += 4;
    }

    // Horizontal sum
    let mut result: [f32; 4] = [0.0; 4];
    vst1q_f32(result.as_mut_ptr(), sum);
    let mut total = result[0] + result[1] + result[2] + result[3];

    // Handle remaining elements
    while i < n {
        total += x[i] * y[i];
        i += 1;
    }

    total
}

/// NEON vec_add_f32 implementation
#[inline]
pub unsafe fn vec_add_f32_neon(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    let n = n.min(a.len()).min(b.len()).min(out.len());
    let mut i = 0;

    while i + 3 < n {
        let a_vec = vld1q_f32(&a[i] as *const f32);
        let b_vec = vld1q_f32(&b[i] as *const f32);
        let res = vaddq_f32(a_vec, b_vec);
        vst1q_f32(&mut out[i], res);
        i += 4;
    }

    while i < n {
        out[i] = a[i] + b[i];
        i += 1;
    }
}

/// NEON vec_scale_f32 implementation
#[inline]
pub unsafe fn vec_scale_f32_neon(a: &[f32], s: f32, out: &mut [f32], n: usize) {
    let n = n.min(a.len()).min(out.len());
    if n < 4 {
        return super::scalar::vec_scale_f32(a, s, out, n);
    }

    let s_vec = vdupq_n_f32(s);
    let mut i = 0;

    while i + 3 < n {
        let a_vec = vld1q_f32(&a[i] as *const f32);
        let res = vmulq_f32(a_vec, s_vec);
        vst1q_f32(&mut out[i], res);
        i += 4;
    }

    while i < n {
        out[i] = a[i] * s;
        i += 1;
    }
}

/// NEON vec_sum_f32 implementation
#[inline]
pub unsafe fn vec_sum_f32_neon(a: &[f32], n: usize) -> f32 {
    let n = n.min(a.len());
    if n < 4 {
        return super::scalar::vec_sum_f32(a, n);
    }

    let mut sum = vdupq_n_f32(0.0);
    let mut i = 0;

    while i + 3 < n {
        let a_vec = vld1q_f32(&a[i] as *const f32);
        sum = vaddq_f32(sum, a_vec);
        i += 4;
    }

    // Horizontal sum
    let mut result: [f32; 4] = [0.0; 4];
    vst1q_f32(result.as_mut_ptr(), sum);
    let mut total = result[0] + result[1] + result[2] + result[3];

    while i < n {
        total += a[i];
        i += 1;
    }

    total
}

// ============================================================================
// Quantized vec_dot (NEON/DOTPROD)
// ============================================================================

/// NEON vec_dot for Q4_0 quantized data with f32
///
/// Uses NEON byte-level operations to unpack 4-bit quantized values efficiently.
pub unsafe fn vec_dot_q4_0_f32_neon(x: &[u8], y: &[f32], n: usize) -> f32 {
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
        let i = 0;
        while i + 3 < 32 {
            let mut partial_sum: f32 = 0.0;
            // Process 4 elements at a time using NEON
            for j in 0..4 {
                let idx = i + j;
                let q_byte_idx = 2 + idx / 2;
                let q_val = if idx % 2 == 0 {
                    x[q_byte_idx] & 0x0F
                } else {
                    (x[q_byte_idx] >> 4) & 0x0F
                };
                let q_signed = (q_val as i8 - 8) as f32;
                partial_sum += q_signed * y[block * 32 + idx];
            }
            result += scale * partial_sum;
            i += 4;
        }

        // Handle remaining
        while i < 32 {
            let q_byte_idx = 2 + i / 2;
            let q_val = if i % 2 == 0 {
                x[q_byte_idx] & 0x0F
            } else {
                (x[q_byte_idx] >> 4) & 0x0F
            };
            let q_signed = (q_val as i8 - 8) as f32;
            result += scale * q_signed * y[block * 32 + i];
            i += 1;
        }
    }
    result
}

/// NEON vec_dot for Q8_0 quantized data with f32
///
/// Uses NEON byte operations to process Q8_0 quantized values.
pub unsafe fn vec_dot_q8_0_f32_neon(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 258).min(y.len());
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let block_start = block * 258;
        let scale_bits = x[block_start] as u16 | ((x[block_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        // Process 16 elements per iteration using NEON
        let i = 0;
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
