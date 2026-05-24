//! Scalar (baseline) implementations for SIMD operations.
//!
//! These are the fallback implementations used when no SIMD is available
//! or when there are fewer elements than the SIMD vector width.

// ============================================================================
// f32 vector operations (scalar)
// ============================================================================

/// Scalar vec_dot_f32 implementation
#[inline]
pub fn vec_dot_f32(x: &[f32], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len()).min(y.len());
    // Process 8 elements at a time for better cache behavior
    let mut sum0: f32 = 0.0;
    let mut sum1: f32 = 0.0;
    let mut sum2: f32 = 0.0;
    let mut sum3: f32 = 0.0;
    let mut sum4: f32 = 0.0;
    let mut sum5: f32 = 0.0;
    let mut sum6: f32 = 0.0;
    let mut sum7: f32 = 0.0;

    let mut i = 0;
    while i + 7 < n {
        sum0 += x[i] * y[i];
        sum1 += x[i + 1] * y[i + 1];
        sum2 += x[i + 2] * y[i + 2];
        sum3 += x[i + 3] * y[i + 3];
        sum4 += x[i + 4] * y[i + 4];
        sum5 += x[i + 5] * y[i + 5];
        sum6 += x[i + 6] * y[i + 6];
        sum7 += x[i + 7] * y[i + 7];
        i += 8;
    }

    // Remainder
    while i < n {
        sum0 += x[i] * y[i];
        i += 1;
    }

    sum0 + sum1 + sum2 + sum3 + sum4 + sum5 + sum6 + sum7
}

/// Scalar vec_add_f32 implementation
#[inline]
pub fn vec_add_f32(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    let n = n.min(a.len()).min(b.len()).min(out.len());
    for i in 0..n {
        out[i] = a[i] + b[i];
    }
}

/// Scalar vec_scale_f32 implementation
#[inline]
pub fn vec_scale_f32(a: &[f32], s: f32, out: &mut [f32], n: usize) {
    let n = n.min(a.len()).min(out.len());
    for i in 0..n {
        out[i] = a[i] * s;
    }
}

/// Scalar vec_sum_f32 implementation
#[inline]
pub fn vec_sum_f32(a: &[f32], n: usize) -> f32 {
    let n = n.min(a.len());
    let mut sum: f32 = 0.0;
    let mut i = 0;
    while i + 7 < n {
        sum += a[i] + a[i + 1] + a[i + 2] + a[i + 3];
        sum += a[i + 4] + a[i + 5] + a[i + 6] + a[i + 7];
        i += 8;
    }
    while i < n {
        sum += a[i];
        i += 1;
    }
    sum
}

// ============================================================================
// Quantized vec_dot (scalar)
// ============================================================================

/// Scalar vec_dot for Q4_0 quantized data with f32
///
/// Q4_0 block format (per 32 elements):
/// - bytes 0-1: scale (u16, f16 format, little-endian)
/// - bytes 2-17: quantized values (4 bits each, packed into 16 bytes)
pub fn vec_dot_q4_0_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 18).min(y.len() / 32);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let block_start = block * 18;
        // Read scale (u16, little-endian, f16 format)
        let scale_bits = x[block_start] as u16 | ((x[block_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();
        // Process 32 elements per block
        for i in 0..32 {
            let q_idx = 2 + i / 2;
            let q_val = if i % 2 == 0 {
                x[q_idx] & 0x0F
            } else {
                (x[q_idx] >> 4) & 0x0F
            };
            // Q4_0: quantized values are 0-15, actual = scale * (q - 8)
            let q_signed = (q_val as i8 - 8) as f32;
            let y_val = y[block * 32 + i];
            result += scale * q_signed * y_val;
        }
    }
    result
}

/// Scalar vec_dot for Q8_0 quantized data with f32
///
/// Q8_0 block format (per 256 elements):
/// - bytes 0-1: scale (u16, f16 format, little-endian)
/// - bytes 2-257: quantized values (i8, raw signed values)
pub fn vec_dot_q8_0_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / 258).min(y.len());
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let block_start = block * 258;
        let scale_bits = x[block_start] as u16 | ((x[block_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        for i in 0..256 {
            let q_val = x[block_start + 2 + i] as i8 as f32;
            result += scale * q_val * y[block * 256 + i];
        }
    }
    result
}
