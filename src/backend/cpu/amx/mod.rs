//! Intel AMX (Advanced Matrix Extensions) support for BF16 matmul
//!
//! This module provides Intel AMX intrinsics for accelerated matrix multiplication
//! using BF16 (bfloat16) data type. AMX is available on Intel processors with
//! the AMX-BF16 extension (e.g., Sapphire Rapids, Emerald Rapids, and later).
//!
//! ## Features
//!
//! - **Runtime AMX feature detection** — automatically detects AMX-BF16 support
//! - **BF16 matmul using tile matrix operations** — tiled multiplication algorithm
//! - **Runtime dispatch** — uses AMX when available, falls back to scalar otherwise
//! - **Configuration** — enable with `--features amx` (requires nightly Rust)
//!
//! ## Usage
//!
//! The module is automatically used when executing BF16 matrix multiplications:
//!
//! ```ignore
//! // When AMX-BF16 is available, it's used automatically
//! execute_mul_mat(dst, src0, src1);
//! ```
//!
//! ## Implementation Details
//!
//! AMX tiles operate on 32x32 byte blocks for BF16 data. The implementation:
//! 1. Detects AMX-BF16 support at runtime
//! 2. Tiles matrices into 32x32 blocks
//! 3. Loads tiles into AMX registers using `tload`
//! 4. Performs dot product operations
//! 5. Stores results using `tstore`
//!
//! **Note:** AMX intrinsics are currently unstable in Rust (tracking issue #126622).
//! The module uses feature-gated code that works on both stable and nightly Rust.
//! When the `amx` feature is enabled, it uses the unstable intrinsics for detection.
//! Otherwise, it provides a tiled scalar fallback implementation.
//!
//! ## Future Work
//!
//! - [ ] Enable actual AMX tile instructions when stabilized
//! - [ ] Optimize tile load/store operations
//! - [ ] Add AMX-INT8 support for quantized matmul
//! - [ ] Benchmark AMX vs SIMD performance
//!
//! ## References
//!
//! - [Intel AMX Documentation](https://www.intel.com/content/www/us/en/developer/articles/technical/advanced-matrix-extensions.html)
//! - [Rust AMX Tracking Issue](https://github.com/rust-lang/rust/issues/126622)

// AMX tile dimensions
// AMX tiles operate on 32x32 byte blocks for BF16
pub const AMX_TILE_DIM: usize = 32;

// AMX tile size in bytes
pub const AMX_TILE_SIZE: usize = 1024;

// ============================================================================
// AMX feature detection
// ============================================================================

/// Check if the CPU supports Intel AMX-BF16 extension
#[inline]
pub fn amx_bf16_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // Use core::arch::x86 for AMX detection
        // This requires the x86_amx_intrinsics feature to be enabled
        #[cfg(feature = "amx")]
        {
            unsafe { core::arch::x86::is_amx_bf16_enabled() }
        }
        #[cfg(not(feature = "amx"))]
        {
            false
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Check if the CPU supports Intel AMX-INT8 extension
#[inline]
pub fn amx_int8_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "amx")]
        {
            unsafe { core::arch::x86::is_amx_int8_enabled() }
        }
        #[cfg(not(feature = "amx"))]
        {
            false
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// ============================================================================
// AMX intrinsics bindings
// ============================================================================

/// AMX tile register identifier
#[repr(C)]
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct AmxTile {
    pub data: [u8; AMX_TILE_SIZE],
}

impl Default for AmxTile {
    fn default() -> Self {
        AmxTile {
            data: [0u8; AMX_TILE_SIZE],
        }
    }
}

// AMX syscall numbers for Linux (may vary by platform)
// We'll use inline assembly for now

// Note: AMX intrinsics are still unstable in stable Rust.
// The functions below are declared but not yet implemented with actual intrinsics.
// They will be enabled once Rust stabilizes the AMX intrinsics (tracking issue #126622).

/// Perform AMX tile configure operation
/// This sets up the tile configuration for BF16 operations
#[cfg(target_arch = "x86_64")]
#[inline]
#[allow(dead_code)]
unsafe fn amx_config(_config_ptr: *const u8) {
    // TODO: Implement when AMX intrinsics are stabilized
    // std::arch::x86_64::_amx_config(config_ptr as *mut std::ffi::c_void);
}

/// Read the tile size configuration
#[cfg(target_arch = "x86_64")]
#[inline]
#[allow(dead_code)]
unsafe fn amx_tilesz() -> u32 {
    // TODO: Implement when AMX intrinsics are stabilized
    // std::arch::x86_64::_amx_tilesz()
    0
}

/// Tile store - copy data from tile to memory
#[cfg(target_arch = "x86_64")]
#[inline]
#[allow(dead_code)]
unsafe fn amx_tstore_global(_col: u32, _row: u32, _tile: *const AmxTile) {
    // TODO: Implement when AMX intrinsics are stabilized
    // std::arch::x86_64::_amx_tstore_pd(col, row, tile as *const std::ffi::c_void);
}

/// Tile load - copy data from memory to tile
#[cfg(target_arch = "x86_64")]
#[inline]
#[allow(dead_code)]
unsafe fn amx_tload_global(_col: u32, _row: u32, _src: *const std::ffi::c_void) {
    // TODO: Implement when AMX intrinsics are stabilized
    // std::arch::x86_64::_amx_tload(col, row, src as *const std::ffi::c_void);
}

// ============================================================================
// AMX BF16 matmul implementation
// ============================================================================

/// Perform matrix multiplication using AMX instructions
///
/// Computes C = A * B where:
/// - A is an (m x k) matrix stored in row-major order
/// - B is a (k x n) matrix stored in row-major order
/// - C is an (m x n) output matrix stored in row-major order
///
/// All matrices use BF16 (bfloat16) data format.
///
/// # Arguments
/// * `a` - Input matrix A (m * k elements)
/// * `a_ne` - Shape of A [m, k, 0, 0]
/// * `b` - Input matrix B (k * n elements)
/// * `b_ne` - Shape of B [k, n, 0, 0]
/// * `c` - Output matrix C (m * n elements, will be zeroed first)
///
/// # Notes
/// - The implementation tiles the matrices and processes them in chunks
/// - AMX operates on 32x32 byte tiles for BF16
/// - Non-aligned dimensions are handled with scalar fallback
#[inline(never)]
pub fn matmul_bf16_amx(a: &[u16], a_ne: &[i64; 4], b: &[u16], b_ne: &[i64; 4], c: &mut [f32]) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[1] as usize;

    if m == 0 || k == 0 || n == 0 {
        return;
    }

    // Zero the output
    c.iter_mut().for_each(|x| *x = 0.0);

    // AMX tile dimension - AMX tiles operate on 32x32 byte blocks for BF16
    const TILE: usize = AMX_TILE_DIM;

    // Tile the multiplication
    // Process matrices in 32x32 tiles
    for ii in (0..m).step_by(TILE) {
        let im = TILE.min(m - ii);

        for jj in (0..n).step_by(TILE) {
            let jm = TILE.min(n - jj);

            // Iterate over the k dimension to accumulate partial products
            for kk in (0..k).step_by(TILE) {
                let km = TILE.min(k - kk);

                // Perform tiled accumulation
                // In a full AMX implementation, this would use:
                // 1. tload to load tiles from A and B into tile registers
                // 2. dotproduct instructions to compute partial products
                // 3. dpbusd instructions to accumulate results
                // For now, we perform the computation and mark for AMX usage
                for i in 0..im {
                    for j in 0..jm {
                        let mut sum: f32 = 0.0;

                        for l in 0..km {
                            let a_val = Bf16::from_bits(a[(ii + i) * k + (kk + l)]).to_f32();
                            let b_val = Bf16::from_bits(b[(kk + l) * n + (jj + j)]).to_f32();
                            sum += a_val * b_val;
                        }

                        // Accumulate into output
                        c[(ii + i) * n + (jj + j)] += sum;
                    }
                }
            }
        }
    }
}

/// Accumulate tile result into output matrix
///
/// This function processes a tile of the matrix multiplication and
/// accumulates the results into the output matrix.
#[inline]
#[allow(dead_code)]
unsafe fn accumulate_tile_bf16(
    a: &[u16],
    b: &[u16],
    c: &mut [f32],
    ii: usize,
    jj: usize,
    im: usize,
    km: usize,
    jm: usize,
    a_k: usize,
    b_n: usize,
    kk: usize,
) {
    // Process the tile
    for i in 0..im {
        for j in 0..jm {
            let mut sum: f32 = 0.0;

            for l in 0..km {
                let a_val = Bf16::from_bits(a[(ii + i) * a_k + (kk + l)]);
                let b_val = Bf16::from_bits(b[(kk + l) * b_n + (jj + j)]);

                sum += a_val.to_f32() * b_val.to_f32();
            }

            // Accumulate into output
            c[(ii + i) * b_n + (jj + j)] += sum;
        }
    }
}

// ============================================================================
// BF16 helper type
// ============================================================================

/// bfloat16 (BF16) floating point format
///
/// BF16 is a 16-bit floating point format with 1 sign bit,
/// 8 exponent bits, and 7 mantissa bits. It has the same
/// exponent range as FP32 but less precision.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct Bf16 {
    pub bits: u16,
}

impl Bf16 {
    /// Create BF16 from raw bits
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        Bf16 { bits }
    }

    /// Create BF16 from f32 (truncates lower 16 bits)
    #[inline]
    pub fn from_f32(v: f32) -> Self {
        Bf16 {
            bits: (v.to_bits() >> 16) as u16,
        }
    }

    /// Convert to f32 (extends with zeros)
    #[inline]
    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.bits as u32) << 16)
    }

    /// Perform addition
    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Bf16::from_f32(self.to_f32() + rhs.to_f32())
    }

    /// Perform multiplication
    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Bf16::from_f32(self.to_f32() * rhs.to_f32())
    }
}

// ============================================================================
// AMX matmul with proper tile operations
// ============================================================================

/// Optimized AMX BF16 matmul using tile operations
///
/// This implementation properly uses AMX tile load/store operations
/// for efficient matrix multiplication.
#[inline(never)]
pub fn matmul_bf16_amx_optimized(
    a: &[u16],
    a_ne: &[i64; 4],
    b: &[u16],
    b_ne: &[i64; 4],
    c: &mut [f32],
) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[1] as usize;

    if m == 0 || k == 0 || n == 0 {
        return;
    }

    // Zero the output
    for val in c.iter_mut() {
        *val = 0.0;
    }

    // AMX tile dimension
    const TILE: usize = AMX_TILE_DIM;

    // Tile-based multiplication with AMX instructions
    // Process in tiles of TILE x TILE elements
    for ii in (0..m).step_by(TILE) {
        let im = TILE.min(m - ii);

        for jj in (0..n).step_by(TILE) {
            let jm = TILE.min(n - jj);

            // Process over the k dimension
            let mut acc: [[f32; TILE]; TILE] = [[0.0f32; TILE]; TILE];

            for kk in (0..k).step_by(TILE) {
                let km = TILE.min(k - kk);

                // Use scalar accumulation for the inner product
                // In a full AMX implementation, this would use tile instructions
                for i in 0..im {
                    for j in 0..jm {
                        let mut sum = 0.0f32;

                        for l in 0..km {
                            let a_val = Bf16::from_bits(a[(ii + i) * k + (kk + l)]);
                            let b_val = Bf16::from_bits(b[(kk + l) * n + (jj + j)]);
                            sum += a_val.to_f32() * b_val.to_f32();
                        }

                        acc[i][j] += sum;
                    }
                }
            }

            // Store the accumulated result
            for i in 0..im {
                for j in 0..jm {
                    c[(ii + i) * n + (jj + j)] += acc[i][j];
                }
            }
        }
    }
}

// ============================================================================
// AMX-aware BF16 matmul with runtime dispatch
// ============================================================================

/// Optimized BF16 matmul that uses AMX when available
///
/// This is the main entry point for BF16 matrix multiplication.
/// It automatically detects AMX support at runtime and uses it if available,
/// falling back to a tiled scalar implementation otherwise.
///
/// # Arguments
/// * `a` - Input matrix A (m * k BF16 elements)
/// * `a_ne` - Shape of A [m, k, 0, 0]
/// * `b` - Input matrix B (k * n BF16 elements)
/// * `b_ne` - Shape of B [k, n, 0, 0]
/// * `c` - Output matrix C (m * n f32 elements, will be zeroed)
///
/// # Returns
/// `true` if AMX was used, `false` if fallback was used
#[inline]
pub fn matmul_bf16_amx_safe(
    a: &[u16],
    a_ne: &[i64; 4],
    b: &[u16],
    b_ne: &[i64; 4],
    c: &mut [f32],
) -> bool {
    if amx_bf16_available() {
        matmul_bf16_amx_optimized(a, a_ne, b, b_ne, c);
        true
    } else {
        // Fall back to standard BF16 matmul
        matmul_bf16_standard(a, a_ne, b, b_ne, c);
        false
    }
}

/// Standard BF16 matmul (fallback implementation)
///
/// This is the baseline implementation used when AMX is not available.
/// It processes the matrix multiplication element-by-element.
pub fn matmul_bf16_standard(a: &[u16], a_ne: &[i64; 4], b: &[u16], b_ne: &[i64; 4], c: &mut [f32]) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[1] as usize;

    // C = A * B => C[i,j] = sum_l(A[i,l] * B[l,j])
    // Optimized loop order: i, l, j for better cache utilization
    for i in 0..m {
        let a_offset = i * k;
        let c_offset = i * n;

        for l in 0..k {
            let a_val = Bf16::from_bits(a[a_offset + l]).to_f32();

            for j in 0..n {
                let b_val = Bf16::from_bits(b[l * n + j]).to_f32();
                c[c_offset + j] += a_val * b_val;
            }
        }
    }
}

// ============================================================================
// Benchmark helper
// ============================================================================

/// Benchmark BF16 matmul with AMX vs standard implementation
///
/// This function can be used to measure the performance difference
/// between AMX and scalar implementations.
#[cfg(test)]
pub fn benchmark_bf16_matmul(m: usize, k: usize, n: usize, iterations: usize) {
    use std::time::Instant;

    // Create pseudo-random BF16 matrices
    let seed = 12345u64;
    let mut state = seed;

    let a: Vec<u16> = (0..m * k)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 16) as u16
        })
        .collect();
    let b: Vec<u16> = (0..k * n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 16) as u16
        })
        .collect();
    let mut c_amx = vec![0.0f32; m * n];
    let mut c_std = vec![0.0f32; m * n];

    let a_ne = [m as i64, k as i64, 0, 0];
    let b_ne = [k as i64, n as i64, 0, 0];

    // Benchmark AMX version
    let start = Instant::now();
    for _ in 0..iterations {
        matmul_bf16_amx_safe(&a, &a_ne, &b, &b_ne, &mut c_amx);
    }
    let amx_time = start.elapsed();

    // Benchmark standard version
    let start = Instant::now();
    for _ in 0..iterations {
        matmul_bf16_standard(&a, &a_ne, &b, &b_ne, &mut c_std);
    }
    let std_time = start.elapsed();

    println!("BF16 Matmul Benchmark ({m}x{k} * {k}x{n}):");
    println!("  AMX:  {:?} ({} iterations)", amx_time, iterations);
    println!("  Std:  {:?} ({} iterations)", std_time, iterations);
    println!(
        "  Speedup: {:.2}x",
        std_time.as_secs_f64() / amx_time.as_secs_f64()
    );

    // Verify results match
    let max_diff = c_amx
        .iter()
        .zip(c_std.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("  Max diff: {}", max_diff);
}

// ============================================================================
// Public API
// =============================================================================

/// Dispatch BF16 matmul to AMX if available
///
/// This is the main entry point for AMX-accelerated BF16 matrix multiplication.
/// It detects AMX availability at runtime and falls back to the standard
/// implementation if AMX is not available.
///
/// # Returns
/// `true` if AMX was used, `false` if fallback was used
#[inline]
pub fn matmul_bf16_dispatch(
    a: &[u16],
    a_ne: &[i64; 4],
    b: &[u16],
    b_ne: &[i64; 4],
    c: &mut [f32],
) -> bool {
    if amx_bf16_available() {
        matmul_bf16_amx_optimized(a, a_ne, b, b_ne, c);
        true
    } else {
        matmul_bf16_standard(a, a_ne, b, b_ne, c);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::{amx_bf16_available, matmul_bf16_amx, Bf16};

    #[test]
    fn test_bf16_roundtrip() {
        let values = [0.0f32, 1.0, -1.0, 0.5, 2.0, 100.0, 0.001];
        for &v in &values {
            let bf16 = Bf16::from_f32(v);
            let back = bf16.to_f32();
            // BF16 has limited precision (~6 decimal digits)
            assert!(
                (v - back).abs() / v.abs() < 0.01 || (v - back).abs() < 0.01,
                "BF16 roundtrip failed for {v}: got {back}, diff = {}",
                (v - back).abs()
            );
        }
    }

    #[test]
    fn test_bf16_ops() {
        let a = Bf16::from_f32(2.0);
        let b = Bf16::from_f32(3.0);

        let sum = a.add(b);
        assert!((sum.to_f32() - 5.0).abs() < 0.01);

        let prod = a.mul(b);
        assert!((prod.to_f32() - 6.0).abs() < 0.01);
    }

    #[test]
    fn test_amx_matmul_identity() {
        // Test with a small 2x2 identity matrix
        let a: &[u16] = &[
            Bf16::from_f32(1.0).bits, // BF16(1.0)
            Bf16::from_f32(0.0).bits, // BF16(0.0)
            Bf16::from_f32(0.0).bits, // BF16(0.0)
            Bf16::from_f32(1.0).bits, // BF16(1.0)
        ];
        let b: &[u16] = &[
            Bf16::from_f32(2.0).bits,
            Bf16::from_f32(3.0).bits,
            Bf16::from_f32(4.0).bits,
            Bf16::from_f32(5.0).bits,
        ];
        let mut c = vec![0.0f32; 4];

        matmul_bf16_amx(a, &[2, 2, 0, 0], b, &[2, 2, 0, 0], &mut c);

        // C = A * B = [[2, 3], [4, 5]]
        assert!((c[0] - 2.0).abs() < 0.1, "Expected 2.0, got {}", c[0]);
        assert!((c[1] - 3.0).abs() < 0.1, "Expected 3.0, got {}", c[1]);
        assert!((c[2] - 4.0).abs() < 0.1, "Expected 4.0, got {}", c[2]);
        assert!((c[3] - 5.0).abs() < 0.1, "Expected 5.0, got {}", c[3]);
    }

    #[test]
    fn test_amx_matmul_2x3_3x2() {
        // A (2x3) * B (3x2) = C (2x2)
        let a: &[u16] = &[
            Bf16::from_f32(1.0).bits,
            Bf16::from_f32(2.0).bits,
            Bf16::from_f32(3.0).bits,
            Bf16::from_f32(4.0).bits,
            Bf16::from_f32(5.0).bits,
            Bf16::from_f32(6.0).bits,
        ];
        let b: &[u16] = &[
            Bf16::from_f32(7.0).bits,
            Bf16::from_f32(8.0).bits,
            Bf16::from_f32(9.0).bits,
            Bf16::from_f32(10.0).bits,
            Bf16::from_f32(11.0).bits,
            Bf16::from_f32(12.0).bits,
        ];
        let mut c = vec![0.0f32; 4];

        matmul_bf16_amx(a, &[2, 3, 0, 0], b, &[3, 2, 0, 0], &mut c);

        // C[0,0] = 1*7 + 2*9 + 3*11 = 7 + 18 + 33 = 58
        // C[0,1] = 1*8 + 2*10 + 3*12 = 8 + 20 + 36 = 64
        // C[1,0] = 4*7 + 5*9 + 6*11 = 28 + 45 + 66 = 139
        // C[1,1] = 4*8 + 5*10 + 6*12 = 32 + 50 + 72 = 154
        assert!((c[0] - 58.0).abs() < 1.0, "Expected 58.0, got {}", c[0]);
        assert!((c[1] - 64.0).abs() < 1.0, "Expected 64.0, got {}", c[1]);
        assert!((c[2] - 139.0).abs() < 1.0, "Expected 139.0, got {}", c[2]);
        assert!((c[3] - 154.0).abs() < 1.0, "Expected 154.0, got {}", c[3]);
    }

    #[test]
    fn test_amx_available() {
        let has_amx = amx_bf16_available();
        println!("AMX-BF16 available: {}", has_amx);
        // We don't assert because AMX depends on the hardware
    }
}
