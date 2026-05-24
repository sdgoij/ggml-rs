//! SIMD-accelerated operations for ggml-rs CPU backend
//!
//! Provides runtime CPU feature detection and dispatches to the most
//! optimal SIMD implementation. Supports:
//!
//! - x86_64: SSE4.1, AVX2, AVX-512F
//! - aarch64: NEON, DOTPROD
//!
//! Key operations:
//! - vec_dot_f32: SIMD vector dot product (most critical for matmul)
//! - vec_add_f32: SIMD vector addition
//! - vec_scale_f32: SIMD vector scaling
//! - vec_sum_f32: SIMD vector summation

mod dispatch;
pub use dispatch::*;

mod scalar;

#[cfg(target_arch = "x86_64")]
mod sse41;
#[cfg(target_arch = "x86_64")]
pub use sse41::*;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
pub use avx2::*;

#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "x86_64")]
pub use avx512::*;

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
pub use neon::*;

// ============================================================================
// Quantized vec_dot implementations
// ============================================================================

/// SIMD-accelerated vec_dot for Q4_0 quantized data with f32
///
/// Q4_0 block format: [scale(2 bytes), quantized_values(16 bytes for 32 elems)] = 18 bytes
pub fn vec_dot_q4_0_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 18).min(y.len() / 32);
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_q4_0_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { sse41::vec_dot_q4_0_f32_sse41(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::ArmDotProd => unsafe { neon::vec_dot_q4_0_f32_neon(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe { neon::vec_dot_q4_0_f32_neon(x, y, n) },
        _ => scalar::vec_dot_q4_0_f32(x, y, n),
    }
}

/// SIMD-accelerated vec_dot for Q8_0 quantized data with f32
pub fn vec_dot_q8_0_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 32).min(y.len());
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_q8_0_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { sse41::vec_dot_q8_0_f32_sse41(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::ArmDotProd => unsafe { neon::vec_dot_q8_0_f32_neon(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe { neon::vec_dot_q8_0_f32_neon(x, y, n) },
        _ => scalar::vec_dot_q8_0_f32(x, y, n),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vec_dot_q4_0_basic() {
        // Q4_0 format: [scale(2 bytes), quantized_values(16 bytes for 32 elems)] = 18 bytes/block
        // Each quantized value: 4 bits, value 0-15, actual = scale * (q - 8)
        let mut x = vec![0u8; 18];
        x[0] = 0x00;
        x[1] = 0x3C; // scale = 1.0
                     // Quantized values: packed pairs. 0x88 = (8<<4)|8, both nibbles = 8
        for i in 0..16 {
            x[2 + i] = 0x88; // packed: (8 << 4) | 8
        }

        let y = vec![1.0f32; 32];
        let result = vec_dot_q4_0_f32(&x, &y, 1);
        assert!((result - 0.0).abs() < 0.1);
    }

    #[test]
    fn test_vec_dot_q8_0_basic() {
        // Q8_0 block: [scale(2), main_value(32)] = 34 bytes for 32 elements
        let mut x = vec![0u8; 34];
        x[0] = 0x00;
        x[1] = 0x3C; // scale = 1.0
                     // main values all 128 (which represents 0.0)
        for i in 2..34 {
            x[i] = 128;
        }

        let y = vec![1.0f32; 32];
        let result = vec_dot_q8_0_f32(&x, &y, 32);
        // All main values are 128 (representing 0.0), all y are 1.0
        assert!((result - 0.0).abs() < 0.1);
    }
}
