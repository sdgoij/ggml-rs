/// CPU feature detection and SIMD dispatch for ggml-rs
///
/// Provides runtime CPU feature detection and dispatches to the most
/// optimal SIMD implementation available on the current CPU.
///
/// On x86_64, supports:
/// - SSE4.1 (baseline for most x86_64 since ~2007)
/// - AVX2 (most x86_64 since ~2013)
/// - AVX-512F (high-end CPUs since ~2016)
///
/// On aarch64, supports:
/// - NEON (all aarch64)
/// - DOTPROD (ARM SVE dot product)

// ============================================================================
// x86_64 CPU feature detection
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod x86_features {
    pub fn has_sse41() -> bool {
        std::is_x86_feature_detected!("sse4.1")
    }

    pub fn has_avx2() -> bool {
        std::is_x86_feature_detected!("avx2")
    }

    pub fn has_avx512f() -> bool {
        std::is_x86_feature_detected!("avx512f")
    }

    pub fn has_fma() -> bool {
        std::is_x86_feature_detected!("fma")
    }

    #[allow(dead_code)]
    pub fn has_bmi2() -> bool {
        std::is_x86_feature_detected!("bmi2")
    }

    #[allow(dead_code)]
    pub fn has_f16c() -> bool {
        std::is_x86_feature_detected!("f16c")
    }

    pub fn has_amx_bf16() -> bool {
        // AMX-BF16 detection requires the x86_amx_intrinsics feature
        // For now, we assume it's not available unless the amx feature is enabled
        #[cfg(feature = "amx")]
        {
            unsafe { core::arch::x86::is_amx_bf16_enabled() }
        }
        #[cfg(not(feature = "amx"))]
        {
            false
        }
    }

    /// Get the highest supported SIMD ISA level
    #[inline]
    pub fn simd_level() -> super::SimdLevel {
        if has_amx_bf16() {
            super::SimdLevel::AMX
        } else if has_avx512f() && has_fma() {
            super::SimdLevel::Avx512
        } else if has_avx2() && has_fma() {
            super::SimdLevel::Avx2
        } else if has_sse41() {
            super::SimdLevel::SSE41
        } else {
            super::SimdLevel::Scalar
        }
    }
}

// ============================================================================
// ARM CPU feature detection
// ============================================================================

#[cfg(target_arch = "aarch64")]
mod arm_features {
    pub fn has_neon() -> bool {
        // NEON is always present on aarch64
        true
    }

    pub fn has_dotprod() -> bool {
        std::is_aarch64_feature_detected!("dotprod")
    }

    pub fn has_sme() -> bool {
        std::is_aarch64_feature_detected!("sme")
    }

    /// Get the highest supported SIMD ISA level on ARM
    #[inline]
    pub fn simd_level() -> super::SimdLevel {
        if has_dotprod() {
            super::SimdLevel::ArmDotProd
        } else {
            super::SimdLevel::Neon
        }
    }
}

// ============================================================================
// SIMD Level enum
// ============================================================================

/// Represents the highest SIMD ISA level supported by the CPU
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum SimdLevel {
    /// Scalar (no SIMD)
    #[default]
    Scalar = 0,
    /// SSE4.1 on x86_64
    SSE41 = 1,
    /// AVX2 on x86_64
    Avx2 = 2,
    /// AVX-512F on x86_64
    Avx512 = 3,
    /// ARM NEON
    Neon = 4,
    /// ARM SVE dot product
    ArmDotProd = 5,
    /// Intel AMX-BF16
    AMX = 6,
}

impl SimdLevel {
    #[inline]
    pub fn is_avx2_or_above(&self) -> bool {
        matches!(self, SimdLevel::Avx2 | SimdLevel::Avx512)
    }

    #[inline]
    pub fn is_sse41_or_above(&self) -> bool {
        matches!(self, SimdLevel::SSE41 | SimdLevel::Avx2 | SimdLevel::Avx512)
    }

    #[inline]
    pub fn is_neon_or_above(&self) -> bool {
        matches!(self, SimdLevel::Neon | SimdLevel::ArmDotProd)
    }

    #[inline]
    pub fn is_amx(&self) -> bool {
        matches!(self, SimdLevel::AMX)
    }
}

// ============================================================================
// Runtime CPU feature cache
// ===========================================================================

/// Cached CPU features, initialized on first use
struct CpuFeatures {
    simd_level: SimdLevel,
    cached: bool,
}

impl CpuFeatures {
    fn new() -> Self {
        CpuFeatures {
            simd_level: SimdLevel::Scalar,
            cached: false,
        }
    }

    #[inline]
    fn get(&mut self) -> SimdLevel {
        if !self.cached {
            self.simd_level = Self::detect();
            self.cached = true;
        }
        self.simd_level
    }

    #[cfg(target_arch = "x86_64")]
    fn detect() -> SimdLevel {
        x86_features::simd_level()
    }

    #[cfg(target_arch = "aarch64")]
    fn detect() -> SimdLevel {
        arm_features::simd_level()
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn detect() -> SimdLevel {
        SimdLevel::Scalar
    }
}

// ============================================================================
// Global feature cache (thread-safe via once_cell)
// ============================================================================

use std::sync::LazyLock;

static CPU_FEATURES: LazyLock<std::sync::Mutex<CpuFeatures>> =
    LazyLock::new(|| std::sync::Mutex::new(CpuFeatures::new()));

/// Get the detected SIMD level (cached, thread-safe)
pub fn get_simd_level() -> SimdLevel {
    CPU_FEATURES.lock().unwrap().get()
}

// ============================================================================
// SIMD width helpers
// ============================================================================

/// Vector width in f32 elements for the detected SIMD ISA
#[inline]
pub fn simd_width_f32() -> usize {
    match get_simd_level() {
        SimdLevel::Scalar => 1,
        SimdLevel::SSE41 | SimdLevel::Neon => 4,
        SimdLevel::Avx2 => 8,
        SimdLevel::Avx512 | SimdLevel::ArmDotProd | SimdLevel::AMX => 16,
    }
}

/// Vector width in i32 elements for the detected SIMD ISA
#[inline]
pub fn simd_width_i32() -> usize {
    simd_width_f32()
}

/// Vector width in i8 elements for the detected SIMD ISA
#[inline]
pub fn simd_width_i8() -> usize {
    simd_width_f32() * 4
}

// ============================================================================
// Runtime dispatch: vec_dot_f32
// ============================================================================

/// SIMD-accelerated vector dot product of two f32 slices.
///
/// Automatically dispatches to the optimal implementation based on
/// detected CPU capabilities.
pub fn vec_dot_f32(x: &[f32], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len()).min(y.len());
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { super::avx512::vec_dot_f32_avx512(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { super::avx2::vec_dot_f32_avx2(x, y, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { super::sse41::vec_dot_f32_sse41(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::ArmDotProd => unsafe { super::neon::vec_dot_f32_neon(x, y, n) },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe { super::neon::vec_dot_f32_neon(x, y, n) },
        _ => super::scalar::vec_dot_f32(x, y, n),
    }
}

/// SIMD-accelerated vector add: out = a + b
pub fn vec_add_f32(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    let n = n.min(a.len()).min(b.len()).min(out.len());
    if n == 0 {
        return;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { super::avx2::vec_add_f32_avx2(a, b, out, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { super::sse41::vec_add_f32_sse41(a, b, out, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { super::neon::vec_add_f32_neon(a, b, out, n) },
        _ => super::scalar::vec_add_f32(a, b, out, n),
    }
}

/// SIMD-accelerated vector scale: out = a * s
pub fn vec_scale_f32(a: &[f32], s: f32, out: &mut [f32], n: usize) {
    let n = n.min(a.len()).min(out.len());
    if n == 0 {
        return;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { super::avx2::vec_scale_f32_avx2(a, s, out, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { super::sse41::vec_scale_f32_sse41(a, s, out, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { super::neon::vec_scale_f32_neon(a, s, out, n) },
        _ => super::scalar::vec_scale_f32(a, s, out, n),
    }
}

/// SIMD-accelerated vector sum
pub fn vec_sum_f32(a: &[f32], n: usize) -> f32 {
    let n = n.min(a.len());
    if n == 0 {
        return 0.0;
    }

    match get_simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { super::avx512::vec_sum_f32_avx512(a, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { super::avx2::vec_sum_f32_avx2(a, n) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::SSE41 => unsafe { super::sse41::vec_sum_f32_sse41(a, n) },
        #[cfg(target_arch = "aarch64")]
        _ => unsafe { super::neon::vec_sum_f32_neon(a, n) },
        _ => super::scalar::vec_sum_f32(a, n),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_get_simd_level() {
        let level = get_simd_level();
        match level {
            SimdLevel::Scalar => {
                // On non-x86/non-aarch64, we expect scalar
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                assert!(matches!(level, SimdLevel::Scalar));
            }
            SimdLevel::SSE41 | SimdLevel::Avx2 | SimdLevel::Avx512 | SimdLevel::AMX => {
                // On x86_64, we should detect at least SSE41
                #[cfg(target_arch = "x86_64")]
                assert!(level.is_sse41_or_above());
            }
            SimdLevel::Neon | SimdLevel::ArmDotProd => {
                // On aarch64, we should detect at least NEON
                #[cfg(target_arch = "aarch64")]
                assert!(level.is_neon_or_above());
            }
        }
    }

    #[test]
    fn test_simd_width() {
        assert!(simd_width_f32() >= 1);
        assert!(simd_width_i32() >= 1);
        assert!(simd_width_i8() >= 1);
    }

    #[test]
    fn test_vec_dot_f32_basic() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [5.0, 6.0, 7.0, 8.0];
        let expected = 1.0 * 5.0 + 2.0 * 6.0 + 3.0 * 7.0 + 4.0 * 8.0; // 70.0
        let result = vec_dot_f32(&a, &b, 4);
        assert!((result - expected).abs() < f32::EPSILON);
    }

    #[test]
    fn test_vec_dot_f32_zeros() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [0.0, 0.0, 0.0, 0.0];
        let result = vec_dot_f32(&a, &b, 4);
        assert!((result - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_vec_add_f32_basic() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [5.0, 6.0, 7.0, 8.0];
        let expected = [6.0, 8.0, 10.0, 12.0];
        let mut out = [0.0; 4];
        vec_add_f32(&a, &b, &mut out, 4);
        for i in 0..4 {
            assert!((out[i] - expected[i]).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_vec_scale_f32_basic() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let expected = [2.0, 4.0, 6.0, 8.0];
        let mut out = [0.0; 4];
        vec_scale_f32(&a, 2.0, &mut out, 4);
        for i in 0..4 {
            assert!((out[i] - expected[i]).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_vec_sum_f32_basic() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let result = vec_sum_f32(&a, 4);
        assert!((result - 10.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_vec_dot_f32_larger() {
        // Test with larger arrays to exercise SIMD paths
        let n = 64;
        let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..n).map(|i| (n - i) as f32).collect();
        let expected: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let result = vec_dot_f32(&a, &b, n);
        assert!((result - expected).abs() / expected.abs() < 1e-5);
    }

    #[test]
    fn test_vec_add_f32_larger() {
        let n = 64;
        let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..n).map(|i| (i * 2) as f32).collect();
        let expected: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| x + y).collect();
        let mut out = vec![0.0f32; n];
        vec_add_f32(&a, &b, &mut out, n);
        for i in 0..n {
            assert!((out[i] - expected[i]).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_vec_scale_f32_larger() {
        let n = 64;
        let a: Vec<f32> = (1..=n).map(|i| i as f32).collect();
        let scale = 2.5;
        let expected: Vec<f32> = a.iter().map(|x| x * scale).collect();
        let mut out = vec![0.0f32; n];
        vec_scale_f32(&a, scale, &mut out, n);
        for i in 0..n {
            assert!((out[i] - expected[i]).abs() < 1e-3);
        }
    }

    #[test]
    fn test_vec_sum_f32_larger() {
        let n = 64;
        let a: Vec<f32> = (1..=n).map(|i| i as f32).collect();
        let expected: f32 = a.iter().sum();
        let result = vec_sum_f32(&a, n);
        assert!((result - expected).abs() < f32::EPSILON);
    }
}
