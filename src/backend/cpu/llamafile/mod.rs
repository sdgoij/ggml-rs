//! Llamafile-optimized SIMD kernels for ggml-rs
//!
//! This module provides highly optimized SIMD implementations inspired by
//! the llamafile project (MozillaAI/llamafile). Key optimizations include:
//!
//! - Aggressive loop unrolling for better instruction-level parallelism
//! - Prefetching hints for better cache utilization
//! - FMA (Fused Multiply-Add) optimizations where available
//! - Optimized quantized dot product implementations
//! - Cache-friendly access patterns for matmul operations
//!
//! The implementations here are designed to complement the existing SIMD
//! module by providing more aggressive optimizations for target architectures.

pub mod avx2;
pub mod avx512;

#[cfg(target_arch = "aarch64")]
pub mod neon;

/// Check if Llamafile-optimized kernels should be used
/// Returns true if the CPU supports the required features
pub fn use_llamafile_kernels(level: crate::backend::cpu::simd::SimdLevel) -> bool {
    match level {
        #[cfg(target_arch = "x86_64")]
        crate::backend::cpu::simd::SimdLevel::Avx2 => true,
        #[cfg(target_arch = "x86_64")]
        crate::backend::cpu::simd::SimdLevel::Avx512 => true,
        #[cfg(target_arch = "aarch64")]
        crate::backend::cpu::simd::SimdLevel::Neon => true,
        #[cfg(target_arch = "aarch64")]
        crate::backend::cpu::simd::SimdLevel::ArmDotProd => true,
        _ => false,
    }
}

// ============================================================================
// Runtime dispatch for Llamafile-optimized operations
// ============================================================================

/// Llamafile-optimized vector dot product
pub fn llama_vec_dot_f32(x: &[f32], y: &[f32], n: usize) -> f32 {
    let level = crate::backend::cpu::simd::get_simd_level();

    if !use_llamafile_kernels(level) {
        return crate::backend::cpu::simd::vec_dot_f32(x, y, n);
    }

    match level {
        #[cfg(target_arch = "x86_64")]
        crate::backend::cpu::simd::SimdLevel::Avx512 => unsafe { avx512::vec_dot_f32(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        crate::backend::cpu::simd::SimdLevel::Avx2 => unsafe { avx2::vec_dot_f32(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        crate::backend::cpu::simd::SimdLevel::Neon
        | crate::backend::cpu::simd::SimdLevel::ArmDotProd => unsafe {
            neon::vec_dot_f32_optimized(x, y, n)
        },
        _ => crate::backend::cpu::simd::vec_dot_f32(x, y, n),
    }
}

/// Llamafile-optimized vector sum
pub fn llama_vec_sum_f32(a: &[f32], n: usize) -> f32 {
    let level = crate::backend::cpu::simd::get_simd_level();

    if !use_llamafile_kernels(level) {
        return crate::backend::cpu::simd::vec_sum_f32(a, n);
    }

    match level {
        #[cfg(target_arch = "x86_64")]
        crate::backend::cpu::simd::SimdLevel::Avx512 => unsafe { avx512::vec_sum_f32(a, n) },
        #[cfg(target_arch = "x86_64")]
        crate::backend::cpu::simd::SimdLevel::Avx2 => unsafe { avx2::vec_sum_f32(a, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_sum_f32_optimized(a, n) },
        _ => crate::backend::cpu::simd::vec_sum_f32(a, n),
    }
}

/// Llamafile-optimized vector scale
pub fn llama_vec_scale_f32(a: &[f32], s: f32, out: &mut [f32], n: usize) {
    let level = crate::backend::cpu::simd::get_simd_level();

    if !use_llamafile_kernels(level) {
        return crate::backend::cpu::simd::vec_scale_f32(a, s, out, n);
    }

    match level {
        #[cfg(target_arch = "x86_64")]
        crate::backend::cpu::simd::SimdLevel::Avx512 => unsafe {
            avx512::vec_scale_f32(a, s, out, n)
        },
        #[cfg(target_arch = "x86_64")]
        crate::backend::cpu::simd::SimdLevel::Avx2 => unsafe { avx2::vec_scale_f32(a, s, out, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_scale_f32_optimized(a, s, out, n) },
        _ => crate::backend::cpu::simd::vec_scale_f32(a, s, out, n),
    }
}

/// Llamafile-optimized vector add
pub fn llama_vec_add_f32(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    let level = crate::backend::cpu::simd::get_simd_level();

    if !use_llamafile_kernels(level) {
        return crate::backend::cpu::simd::vec_add_f32(a, b, out, n);
    }

    match level {
        #[cfg(target_arch = "x86_64")]
        crate::backend::cpu::simd::SimdLevel::Avx512 => unsafe {
            avx512::vec_add_f32(a, b, out, n)
        },
        #[cfg(target_arch = "x86_64")]
        crate::backend::cpu::simd::SimdLevel::Avx2 => unsafe { avx2::vec_add_f32(a, b, out, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_add_f32_optimized(a, b, out, n) },
        _ => crate::backend::cpu::simd::vec_add_f32(a, b, out, n),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_llama_vec_dot_f32() {
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![5.0, 6.0, 7.0, 8.0];
        let expected: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let result = llama_vec_dot_f32(&a, &b, 4);
        assert!((result - expected).abs() < f32::EPSILON);
    }

    #[test]
    fn test_llama_vec_sum_f32() {
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let expected = 10.0;
        let result = llama_vec_sum_f32(&a, 4);
        assert!((result - expected).abs() < f32::EPSILON);
    }

    #[test]
    fn test_llama_vec_scale_f32() {
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let expected = vec![2.0, 4.0, 6.0, 8.0];
        let mut out = vec![0.0; 4];
        llama_vec_scale_f32(&a, 2.0, &mut out, 4);
        for (a, b) in out.iter().zip(expected.iter()) {
            assert!((a - b).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_llama_vec_add_f32() {
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![5.0, 6.0, 7.0, 8.0];
        let expected = vec![6.0, 8.0, 10.0, 12.0];
        let mut out = vec![0.0; 4];
        llama_vec_add_f32(&a, &b, &mut out, 4);
        for (a, b) in out.iter().zip(expected.iter()) {
            assert!((a - b).abs() < f32::EPSILON);
        }
    }
}
