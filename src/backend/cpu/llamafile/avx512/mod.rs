//! Llamafile-style AVX-512-optimized SIMD kernels
//!
//! This module provides highly optimized AVX-512 implementations leveraging
//! 512-bit registers for maximum throughput on supported CPUs.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// ============================================================================
// Constants
// ============================================================================

/// Number of f32 elements per AVX-512 register
const LANES: usize = 16;

/// Unrolling factor for aggressive optimization
const UNROLL: usize = 4;

// ============================================================================
// f32 vector operations (AVX-512)
// ============================================================================

/// Llamafile-optimized vec_dot_f32 with AVX-512
///
/// Leverages 512-bit registers for 16-element processing.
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

    if n < LANES {
        return crate::backend::cpu::simd::scalar::vec_dot_f32(x, y, n);
    }

    let mut sum = _mm512_setzero_ps();
    let mut i = 0;

    // Process multiple elements per iteration
    while i + (LANES * UNROLL) - 1 < n {
        // Unrolled computation for better ILP
        for j in 0..UNROLL {
            let x_vec = _mm512_loadu_ps(&x[i + j * LANES]);
            let y_vec = _mm512_loadu_ps(&y[i + j * LANES]);
            sum = _mm512_add_ps(sum, _mm512_mul_ps(x_vec, y_vec));
        }
        i += LANES * UNROLL;
    }

    // Horizontal sum
    let mut result: [f32; 16] = [0.0; 16];
    _mm512_storeu_ps(result.as_mut_ptr(), sum);
    let mut total: f32 = result.iter().sum();

    // Handle remaining elements
    while i < n {
        total += x[i] * y[i];
        i += 1;
    }

    total
}

/// Llamafile-optimized vec_add_f32 with AVX-512
///
/// # Safety
///
/// `n` must not exceed `a.len()`, `b.len()`, or `out.len()`.
#[inline]
pub unsafe fn vec_add_f32(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    let n = n.min(a.len()).min(b.len()).min(out.len());
    let mut i = 0;

    while i + (LANES * 2) - 1 < n {
        for j in 0..2 {
            let a_vec = _mm512_loadu_ps(&a[i + j * LANES]);
            let b_vec = _mm512_loadu_ps(&b[i + j * LANES]);
            let res = _mm512_add_ps(a_vec, b_vec);
            _mm512_storeu_ps(&mut out[i + j * LANES], res);
        }
        i += LANES * 2;
    }

    while i < n {
        out[i] = a[i] + b[i];
        i += 1;
    }
}

/// Llamafile-optimized vec_scale_f32 with AVX-512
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

    let s_vec = _mm512_set1_ps(s);
    let mut i = 0;

    while i + (LANES * 2) - 1 < n {
        for j in 0..2 {
            let a_vec = _mm512_loadu_ps(&a[i + j * LANES]);
            let res = _mm512_mul_ps(a_vec, s_vec);
            _mm512_storeu_ps(&mut out[i + j * LANES], res);
        }
        i += LANES * 2;
    }

    while i < n {
        out[i] = a[i] * s;
        i += 1;
    }
}

/// Llamafile-optimized vec_sum_f32 with AVX-512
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

    let mut sum = _mm512_setzero_ps();
    let mut i = 0;

    while i + LANES - 1 < n {
        let a_vec = _mm512_loadu_ps(&a[i]);
        sum = _mm512_add_ps(sum, a_vec);
        i += LANES;
    }

    // Horizontal sum using AVX-512 instructions
    let mut result: [f32; 16] = [0.0; 16];
    _mm512_storeu_ps(result.as_mut_ptr(), sum);
    let mut total: f32 = result.iter().sum();

    while i < n {
        total += a[i];
        i += 1;
    }

    total
}

// ============================================================================
// Quantized vec_dot (AVX-512)
// ============================================================================

/// Llamafile-optimized Q8_0 vec_dot with AVX-512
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
        let mut sum = _mm512_setzero_ps();

        // Process 16 elements at a time with AVX-512
        let mut i: usize = 0;
        while i < 32 {
            let mut q_vals = [0.0f32; 16];
            for (j, qv) in q_vals.iter_mut().enumerate() {
                let idx = if j < 8 { j } else { j - 8 };
                let main = (x[block_start + 2 + i + idx] as i16 - 128) as f32;
                *qv = main;
            }

            let q_vec = _mm512_loadu_ps(q_vals.as_ptr());
            let y_vec = _mm512_loadu_ps(&y[y_offset + i]);
            sum = _mm512_add_ps(sum, _mm512_mul_ps(q_vec, y_vec));

            i += 16;
        }

        // Horizontal sum
        let mut partial: [f32; 16] = [0.0; 16];
        _mm512_storeu_ps(partial.as_mut_ptr(), sum);
        let partial_sum: f32 = partial.iter().sum::<f32>() * scale;
        result += partial_sum;
    }

    result
}
