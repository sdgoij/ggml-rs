//! Llamafile-style NEON-optimized SIMD kernels for aarch64
//!
//! This module provides highly optimized NEON implementations inspired by
//! techniques used in llamafile for ARM processors.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

// ============================================================================
// Constants
// ============================================================================

/// Number of f32 elements per NEON register
const LANES: usize = 4;

/// Unrolling factor for NEON
const UNROLL: usize = 4;

// ============================================================================
// f32 vector operations (NEON)
// ============================================================================

/// Llamafile-optimized vec_dot_f32 with NEON
#[inline]
pub unsafe fn vec_dot_f32_optimized(x: &[f32], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len()).min(y.len());
    if n == 0 {
        return 0.0;
    }

    if n < LANES {
        return crate::backend::cpu::simd::scalar::vec_dot_f32(x, y, n);
    }

    let mut sum = vdupq_n_f32(0.0);
    let mut i = 0;

    // Process with unrolling for better ILP
    while i + (LANES * UNROLL) - 1 < n {
        for j in 0..UNROLL {
            let x_vec = vld1q_f32(&x[i + j * LANES] as *const f32);
            let y_vec = vld1q_f32(&y[i + j * LANES] as *const f32);
            sum = vmlaq_f32(sum, x_vec, y_vec);
        }
        i += LANES * UNROLL;
    }

    // Horizontal sum
    let mut result: [f32; 4] = [0.0; 4];
    vst1q_f32(result.as_mut_ptr(), sum);
    let mut total: f32 = result.iter().sum();

    // Handle remaining elements
    while i < n {
        total += x[i] * y[i];
        i += 1;
    }

    total
}

/// Llamafile-optimized vec_add_f32 with NEON
#[inline]
pub unsafe fn vec_add_f32_optimized(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    let n = n.min(a.len()).min(b.len()).min(out.len());
    let mut i = 0;

    while i + (LANES * 2) - 1 < n {
        for j in 0..2 {
            let a_vec = vld1q_f32(&a[i + j * LANES] as *const f32);
            let b_vec = vld1q_f32(&b[i + j * LANES] as *const f32);
            let res = vaddq_f32(a_vec, b_vec);
            vst1q_f32(&mut out[i + j * LANES], res);
        }
        i += LANES * 2;
    }

    while i < n {
        out[i] = a[i] + b[i];
        i += 1;
    }
}

/// Llamafile-optimized vec_scale_f32 with NEON
#[inline]
pub unsafe fn vec_scale_f32_optimized(a: &[f32], s: f32, out: &mut [f32], n: usize) {
    let n = n.min(a.len()).min(out.len());
    if n == 0 {
        return;
    }

    let s_vec = vdupq_n_f32(s);
    let mut i = 0;

    while i + (LANES * 2) - 1 < n {
        for j in 0..2 {
            let a_vec = vld1q_f32(&a[i + j * LANES] as *const f32);
            let res = vmulq_f32(a_vec, s_vec);
            vst1q_f32(&mut out[i + j * LANES], res);
        }
        i += LANES * 2;
    }

    while i < n {
        out[i] = a[i] * s;
        i += 1;
    }
}

/// Llamafile-optimized vec_sum_f32 with NEON
#[inline]
pub unsafe fn vec_sum_f32_optimized(a: &[f32], n: usize) -> f32 {
    let n = n.min(a.len());
    if n == 0 {
        return 0.0;
    }

    let mut sum = vdupq_n_f32(0.0);
    let mut i = 0;

    while i + LANES - 1 < n {
        let a_vec = vld1q_f32(&a[i] as *const f32);
        sum = vaddq_f32(sum, a_vec);
        i += LANES;
    }

    // Horizontal sum
    let mut result: [f32; 4] = [0.0; 4];
    vst1q_f32(result.as_mut_ptr(), sum);
    let mut total: f32 = result.iter().sum();

    while i < n {
        total += a[i];
        i += 1;
    }

    total
}

// ============================================================================
// DOTPROD optimizations (ARM SVE dot product instructions)
// ============================================================================

/// Llamafile-optimized vec_dot with ARM DOTPROD extension
///
/// Uses SQRDMAXH instructions for better performance on ARM CPUs with DOTPROD.
#[inline]
#[cfg(target_arch = "aarch64")]
pub unsafe fn vec_dot_dotprod(x: &[i32], y: &[i32], n: usize) -> i64 {
    let n = n.min(x.len()).min(y.len());
    if n == 0 {
        return 0;
    }

    let mut sum = vdupq_n_s32(0);
    let mut i = 0;

    // Process 4 elements at a time with dot product instruction
    while i + 3 < n {
        let x_vec = vld1q_s32(&x[i] as *const i32);
        let y_vec = vld1q_s32(&y[i] as *const i32);
        // Dot product instruction
        sum = vdotq_s32(sum, x_vec, y_vec);
        i += 4;
    }

    // Extract and sum
    let mut result: [i32; 4] = [0; 4];
    vst1q_s32(result.as_mut_ptr(), sum);
    let mut total: i64 = result.iter().map(|x| x as i64).sum();

    // Handle remaining
    while i < n {
        total += (x[i] * y[i]) as i64;
        i += 1;
    }

    total
}

// ============================================================================
// Quantized vec_dot (NEON)
// ============================================================================

/// Llamafile-optimized Q4_0 vec_dot with NEON
pub unsafe fn vec_dot_q4_0_f32_optimized(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 18).min(y.len() / 32);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;

    for block in 0..n {
        let block_start = block * 18;
        let scale_bits = x[block_start] as u16 | ((x[block_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let y_offset = block * 32;
        let mut sum = vdupq_n_f32(0.0);

        // Process 4 elements at a time with NEON
        let mut i = 0;
        while i < 32 {
            let mut q_vals = [0.0f32; 4];
            for j in 0..4 {
                let q_idx = 2 + (i + j) / 2;
                let q_val = if (i + j) % 2 == 0 {
                    x[q_idx] & 0x0F
                } else {
                    (x[q_idx] >> 4) & 0x0F
                } as u8;
                q_vals[j] = (q_val as i8 - 8) as f32;
            }

            let q_vec = vld1q_f32(q_vals.as_ptr());
            let y_vec = vld1q_f32(&y[y_offset + i] as *const f32);
            sum = vmlaq_f32(sum, q_vec, y_vec);

            i += 4;
        }

        // Horizontal sum
        let mut partial: [f32; 4] = [0.0; 4];
        vst1q_f32(partial.as_mut_ptr(), sum);
        let partial_sum: f32 = partial.iter().sum::<f32>() * scale;
        result += partial_sum;
    }

    result
}

/// Llamafile-optimized Q8_0 vec_dot with NEON
pub unsafe fn vec_dot_q8_0_f32_optimized(x: &[u8], y: &[f32], n: usize) -> f32 {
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
        let mut sum = vdupq_n_f32(0.0);

        // Process 4 elements at a time
        let mut i = 0;
        while i < 32 {
            let mut q_vals = [0.0f32; 4];
            for j in 0..4 {
                let main = (x[block_start + 2 + i + j] as i16 - 128) as f32;
                q_vals[j] = main;
            }

            let q_vec = vld1q_f32(q_vals.as_ptr());
            let y_vec = vld1q_f32(&y[y_offset + i] as *const f32);
            sum = vmlaq_f32(sum, q_vec, y_vec);

            i += 4;
        }

        // Horizontal sum
        let mut partial: [f32; 4] = [0.0; 4];
        vst1q_f32(partial.as_mut_ptr(), sum);
        let partial_sum: f32 = partial.iter().sum::<f32>() * scale;
        result += partial_sum;
    }

    result
}
