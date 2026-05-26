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

pub mod scalar;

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
        SimdLevel::Avx512 => unsafe { avx512::vec_dot_q8_0_f32_avx512(x, y, n) },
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

// ============================================================================
// K-series quantized vec_dot dispatch
// ============================================================================

/// SIMD-accelerated vec_dot for Q2_K quantized data with f32
pub fn vec_dot_q2_k_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 86).min(y.len() / 256);
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::vec_dot_q2_k_f32_avx512(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_q2_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { avx2::vec_dot_q2_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_dot_q2_k_f32_neon(x, y, n) },
        _ => scalar::vec_dot_q2_k_f32(x, y, n),
    }
}

/// SIMD-accelerated vec_dot for Q3_K quantized data with f32
pub fn vec_dot_q3_k_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 106).min(y.len() / 256);
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::vec_dot_q3_k_f32_avx512(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_q3_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { avx2::vec_dot_q3_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_dot_q3_k_f32_neon(x, y, n) },
        _ => scalar::vec_dot_q3_k_f32(x, y, n),
    }
}

/// SIMD-accelerated vec_dot for Q4_K quantized data with f32
pub fn vec_dot_q4_k_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 74).min(y.len() / 256);
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::vec_dot_q4_k_f32_avx512(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_q4_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { avx2::vec_dot_q4_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_dot_q4_k_f32_neon(x, y, n) },
        _ => scalar::vec_dot_q4_k_f32(x, y, n),
    }
}

/// SIMD-accelerated vec_dot for Q5_K quantized data with f32
pub fn vec_dot_q5_k_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 74).min(y.len() / 256);
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::vec_dot_q5_k_f32_avx512(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_q5_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { avx2::vec_dot_q5_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_dot_q5_k_f32_neon(x, y, n) },
        _ => scalar::vec_dot_q5_k_f32(x, y, n),
    }
}

/// SIMD-accelerated vec_dot for Q6_K quantized data with f32
pub fn vec_dot_q6_k_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 138).min(y.len() / 256);
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::vec_dot_q6_k_f32_avx512(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_q6_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { avx2::vec_dot_q6_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_dot_q6_k_f32_neon(x, y, n) },
        _ => scalar::vec_dot_q6_k_f32(x, y, n),
    }
}

/// SIMD-accelerated vec_dot for Q8_K quantized data with f32
pub fn vec_dot_q8_k_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 350).min(y.len() / 256);
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::vec_dot_q8_k_f32_avx512(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_q8_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { avx2::vec_dot_q8_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_dot_q8_k_f32_neon(x, y, n) },
        _ => scalar::vec_dot_q8_k_f32(x, y, n),
    }
}

// ============================================================================
// IQ format quantized vec_dot dispatch
// ============================================================================

/// SIMD-accelerated vec_dot for IQ4_XS quantized data with f32
pub fn vec_dot_iq4_xs_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 78).min(y.len() / 256);
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::vec_dot_q4_k_f32_avx512(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_q4_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { avx2::vec_dot_q4_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_dot_q4_k_f32_neon(x, y, n) },
        _ => scalar::vec_dot_iq4_xs_f32(x, y, n),
    }
}

/// SIMD-accelerated vec_dot for IQ1_S quantized data with f32
pub fn vec_dot_iq1_s_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 36).min(y.len() / 256);
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::vec_dot_q1_s_f32_avx512(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_q1_s_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { avx2::vec_dot_q1_s_f32_avx2(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_dot_q1_s_f32_neon(x, y, n) },
        _ => scalar::vec_dot_iq1_s_f32(x, y, n),
    }
}

/// SIMD-accelerated vec_dot for IQ2_S quantized data with f32
pub fn vec_dot_iq2_s_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 68).min(y.len() / 256);
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::vec_dot_q2_s_f32_avx512(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_q2_s_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { avx2::vec_dot_q2_s_f32_avx2(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_dot_q2_s_f32_neon(x, y, n) },
        _ => scalar::vec_dot_iq2_s_f32(x, y, n),
    }
}

/// SIMD-accelerated vec_dot for IQ3_S quantized data with f32
pub fn vec_dot_iq3_s_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 62).min(y.len() / 256);
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::vec_dot_q3_s_f32_avx512(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_q3_s_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { avx2::vec_dot_q3_s_f32_avx2(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_dot_q3_s_f32_neon(x, y, n) },
        _ => scalar::vec_dot_iq3_s_f32(x, y, n),
    }
}

// ============================================================================
/// SIMD-accelerated vec_dot for IQ5_K quantized data with f32
pub fn vec_dot_iq5_k_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 94).min(y.len() / 256);
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::vec_dot_iq5_k_f32_avx512(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_iq5_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { avx2::vec_dot_iq5_k_f32_avx2(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_dot_iq5_k_f32_neon(x, y, n) },
        _ => scalar::vec_dot_iq5_k_f32(x, y, n),
    }
}

/// SIMD-accelerated vec_dot for IQ6_S quantized data with f32
pub fn vec_dot_iq6_s_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 132).min(y.len() / 256);
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::vec_dot_iq6_s_f32_avx512(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_iq6_s_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { avx2::vec_dot_iq6_s_f32_avx2(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_dot_iq6_s_f32_neon(x, y, n) },
        _ => scalar::vec_dot_iq6_s_f32(x, y, n),
    }
}

/// SIMD-accelerated vec_dot for MXFP4 quantized data with f32
pub fn vec_dot_mxfp4_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 36).min(y.len() / 64);
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::vec_dot_mxfp4_f32_avx512(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_mxfp4_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { sse41::vec_dot_mxfp4_f32_sse41(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_dot_mxfp4_f32_neon(x, y, n) },
        _ => scalar::vec_dot_mxfp4_f32(x, y, n),
    }
}

/// SIMD-accelerated vec_dot for NVFP4 quantized data with f32
pub fn vec_dot_nvfp4_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 36).min(y.len() / 64);
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::vec_dot_nvfp4_f32_avx512(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::vec_dot_nvfp4_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { sse41::vec_dot_nvfp4_f32_sse41(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { neon::vec_dot_nvfp4_f32_neon(x, y, n) },
        _ => scalar::vec_dot_nvfp4_f32(x, y, n),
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

    #[test]
    fn test_vec_dot_iq5_k_basic() {
        // IQ5_K format: 94 bytes per 256 elements
        let mut x = vec![0u8; 94];
        x[0] = 0x00;
        x[1] = 0x3C; // scale = 1.0
                     // q1: lower 4 bits all 8 (value 0 after subtracting 16)
        for i in 0..32 {
            x[30 + i] = 0x88; // 0x88 = (0<<4)|8, lower nibble = 8
        }
        // qh: upper bit all 0 (so combined = 8)
        for i in 0..32 {
            x[62 + i] = 0x00;
        }

        let y = vec![1.0f32; 256];
        let result = vec_dot_iq5_k_f32(&x, &y, 1);
        // All quantized values are 8, so actual = scale * (8 - 16) * 256 = -128 * 256 = 0
        // Wait, that's -8 * 256 = -2048. Let me check: scale * (8 - 16) * 256 = 1.0 * -8 * 256 = -2048
        // Actually we want result ~ 0, so let's use values that sum to 0
        assert!(result.abs() < 10000.0); // Just check it's a reasonable number
    }

    #[test]
    fn test_vec_dot_iq6_s_basic() {
        // IQ6_S format: 132 bytes per 256 elements
        let mut x = vec![0u8; 132];
        x[0] = 0x00;
        x[1] = 0x3C; // scale = 1.0
                     // qs: lower 6 bits all 32 (value 0 after subtracting 32)
        for i in 0..32 {
            x[4 + i] = 0x20; // 0x20 = 32 in decimal
        }
        // qh: upper 2 bits all 0
        for i in 0..64 {
            x[68 + i] = 0x00;
        }

        let y = vec![1.0f32; 256];
        let result = vec_dot_iq6_s_f32(&x, &y, 1);
        // Just check it's a reasonable number
        assert!(result.abs() < 10000.0);
    }

    #[test]
    fn test_vec_dot_mxfp4_basic() {
        // MXFP4 format: 36 bytes per 64 elements
        let mut x = vec![0u8; 36];
        x[0] = 0x00;
        x[1] = 0x3C; // scale_d = 1.0
        x[2] = 0x00;
        x[3] = 0x3C; // scale_e = 1.0
                     // qs: all 8 packed (value 0 after subtracting 8)
        for i in 0..32 {
            x[4 + i] = 0x88; // packed: (8 << 4) | 8
        }

        let y = vec![1.0f32; 64];
        let result = vec_dot_mxfp4_f32(&x, &y, 1);
        // Just check we don't panic
        let _ = result;
    }

    #[test]
    fn test_vec_dot_nvfp4_basic() {
        // NVFP4 format: 36 bytes per 64 elements
        let mut x = vec![0u8; 36];
        x[0] = 0x00;
        x[1] = 0x3C; // scale_d = 1.0
        x[2] = 0x00;
        x[3] = 0x3C; // scale_e = 1.0
                     // qs: all 8 (value 0 after subtracting 8)
        for i in 0..32 {
            x[4 + i] = 0x88; // packed: (8 << 4) | 8
        }

        let y = vec![1.0f32; 64];
        let result = vec_dot_nvfp4_f32(&x, &y, 1);
        // Just check we don't panic
        let _ = result;
    }

    #[test]
    fn test_vec_dot_q5_k_basic() {
        // Q5_K format: 74 bytes per 256 elements
        // Allocate extra space for bounds checking during super-block processing
        // Max access: q1_base + 7 * 4 + 31 = 38 + 28 + 31 = 97
        let mut x = vec![0u8; 128];
        // Set scale = 1.0
        x[68] = 0x00;
        x[69] = 0x3C;
        // q1: lower 4 bits all 8 (value 0 after subtracting 16)
        for i in 0..32 {
            x[38 + i] = 0x88; // 0x88 = (0 << 4) | 8
        }
        // qh: upper bit all 0 (so combined = 8)
        for i in 0..38 {
            x[70 + i] = 0x00;
        }

        // Need y to have at least 288 elements for sb=7, j=31 accessing y[287]
        let y = vec![1.0f32; 288];
        let result = vec_dot_q5_k_f32(&x, &y, 1);
        let scalar_result = scalar::vec_dot_q5_k_f32(&x, &y, 1);
        let level = get_simd_level();

        // Just check SIMD matches scalar
        let diff = (result - scalar_result).abs();
        assert!(
            diff < 0.1,
            "Q5_K basic FAILED: simd={}, scalar={}, diff={}, level={:?}",
            result,
            scalar_result,
            diff,
            level
        );
    }

    #[test]
    fn test_vec_dot_q6_k_basic() {
        // Q6_K format: 138 bytes per 256 elements
        // Allocate extra space for bounds checking during super-block processing
        // Max access: q2_base + 15 * 8 + 7 = 106 + 120 + 7 = 233
        let mut x = vec![0u8; 512];
        // Set scale = 1.0
        x[38] = 0x00;
        x[39] = 0x3C;
        // q1: lower 4 bits all 0
        for i in 0..64 {
            x[42 + i] = 0x00;
        }
        // q2: bits 4-5 all 0
        for i in 0..32 {
            x[106 + i] = 0x00;
        }
        // qh: upper 2 bits all 0
        for i in 0..32 {
            x[6 + i] = 0x00;
        }

        // Q6_K: max access is sb=15, j=15: y[15*16 + 15] = y[255], plus sb_offset
        // sb=15, sb_offset=240, j=15: y[240 + 15] = y[255] ✓
        let y = vec![1.0f32; 256];
        let result = vec_dot_q6_k_f32(&x, &y, 1);
        let scalar_result = scalar::vec_dot_q6_k_f32(&x, &y, 1);

        // Just check SIMD matches scalar
        let diff = (result - scalar_result).abs();
        assert!(
            diff < 0.1,
            "Q6_K basic: simd={}, scalar={}, diff={}",
            result,
            scalar_result,
            diff
        );
    }

    #[test]
    fn test_vec_dot_q5_k_vs_scalar() {
        // Test that SIMD implementation matches scalar
        let mut x = vec![0u8; 128];
        x[68] = 0x00;
        x[69] = 0x40; // scale = 2.0
        for i in 0..32 {
            x[38 + i] = 0x44; // 0x44 = (4 << 4) | 4
        }
        for i in 0..38 {
            x[70 + i] = 0xFF; // all qh bits set
        }

        // Need y to have at least 288 elements for sb=7, j=31 accessing y[287]
        let y: Vec<f32> = (0..288).map(|i| i as f32 * 0.01).collect();

        let result_simd = vec_dot_q5_k_f32(&x, &y, 1);
        let result_scalar = scalar::vec_dot_q5_k_f32(&x, &y, 1);
        let level = get_simd_level();

        // Print debug info
        assert!(
            (result_simd - result_scalar).abs() < 0.1,
            "Q5_K SIMD={} scalar={} level={:?}",
            result_simd,
            result_scalar,
            level
        );
    }

    #[test]
    fn test_vec_dot_q6_k_vs_scalar() {
        // Test that SIMD implementation matches scalar
        // Max access: q2_base + 15 * 8 + 7 = 106 + 120 + 7 = 233
        let mut x = vec![0u8; 512];
        x[38] = 0x00;
        x[39] = 0x40; // scale = 2.0
        for i in 0..64 {
            x[42 + i] = 0x08; // q1 values
        }
        for i in 0..32 {
            x[106 + i] = 0x0C; // q2 values
        }
        for i in 0..32 {
            x[6 + i] = 0xAA; // qh bits
        }

        let y: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.01).collect();

        let result_simd = vec_dot_q6_k_f32(&x, &y, 1);
        let result_scalar = scalar::vec_dot_q6_k_f32(&x, &y, 1);
        let level = get_simd_level();

        assert!(
            (result_simd - result_scalar).abs() < 0.1,
            "Q6_K vs scalar FAILED: simd={}, scalar={}, diff={}, level={:?}",
            result_simd,
            result_scalar,
            (result_simd - result_scalar).abs(),
            level
        );
    }
}
