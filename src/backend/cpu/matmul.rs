//! Matrix multiplication operations
//!
//! This module contains the actual computation logic for matrix multiplication,
//! mirroring the functionality in `ggml/src/ggml-cpu/ops.cpp`.

/// Matrix multiplication: C = A * B
///
/// For matrix A (MxK) and B (KxN), computes C (MxN).
/// Elements are stored in row-major order.
///
/// Optimized loop order for cache-friendly access pattern.
pub fn matmul_f32(a: &[f32], a_ne: &[i64; 4], b: &[f32], b_ne: &[i64; 4], c: &mut [f32]) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[1] as usize;

    // C = A * B => C[i,j] = sum_l(A[i,l] * B[l,j])
    // Optimized loop order: i, l, j for better cache utilization
    for i in 0..m {
        let a_offset = i * k;
        let c_offset = i * n;

        for l in 0..k {
            let a_val = a[a_offset + l];
            let b_offset = l * n;

            for j in 0..n {
                c[c_offset + j] += a_val * b[b_offset + j];
            }
        }
    }
}

/// Matrix multiplication with transposed A: C = A^T * B
pub fn matmul_transpose_f32(a: &[f32], a_ne: &[i64; 4], b: &[f32], b_ne: &[i64; 4], c: &mut [f32]) {
    let k = a_ne[0] as usize;
    let m = a_ne[1] as usize;
    let n = b_ne[1] as usize;

    // C = A^T * B => C[i,j] = sum_l(A[l,i] * B[l,j])
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for l in 0..k {
                sum += a[(l as usize) * m + (i as usize)] * b[(l as usize) * n + (j as usize)];
            }
            c[(i as usize) * n + (j as usize)] = sum;
        }
    }
}

/// Batch matrix multiplication
pub fn matmul_batch_f32(a: &[f32], b: &[f32], c: &mut [f32], m: i64, k: i64, n: i64, batch: usize) {
    let m = m as usize;
    let k = k as usize;
    let n = n as usize;
    let a_size = m * k;
    let b_size = k * n;
    let c_size = m * n;

    for b_idx in 0..batch {
        let a_start = b_idx * a_size;
        let b_start = b_idx * b_size;
        let c_start = b_idx * c_size;

        matmul_f32(
            &a[a_start..a_start + a_size],
            &[m as i64, k as i64, 0, 0],
            &b[b_start..b_start + b_size],
            &[k as i64, n as i64, 0, 0],
            &mut c[c_start..c_start + c_size],
        );
    }
}

/// Matrix multiplication: C = A * B^T (common in attention)
pub fn matmul_atb_f32(a: &[f32], a_ne: &[i64; 4], b: &[f32], b_ne: &[i64; 4], c: &mut [f32]) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[0] as usize;

    // C = A * B^T => C[i,j] = sum_l(A[i,l] * B[j,l])
    for i in 0..m {
        let a_offset = i * k;
        let c_offset = i * n;

        for j in 0..n {
            let b_offset = j * k;
            let mut sum = 0.0;

            for l in 0..k {
                sum += a[a_offset + l] * b[b_offset + l];
            }
            c[c_offset + j] = sum;
        }
    }
}

/// Matrix multiplication: C = A^T * B^T (both transposed)
pub fn matmul_abt_f32(a: &[f32], a_ne: &[i64; 4], b: &[f32], b_ne: &[i64; 4], c: &mut [f32]) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[1] as usize;

    // C = A^T * B^T => C[i,j] = sum_l(A[l,i] * B[j,l])
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for l in 0..k {
                sum += a[(l as usize) * m + (i as usize)] * b[(j as usize) * k + (l as usize)];
            }
            c[(i as usize) * n + (j as usize)] = sum;
        }
    }
}

// ============================================================================
// F16 Matrix Multiplication
// ============================================================================

/// Matrix multiplication: C = A * B (F16 inputs)
pub fn matmul_f16(a: &[u16], a_ne: &[i64; 4], b: &[u16], b_ne: &[i64; 4], c: &mut [f32]) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[1] as usize;

    for i in 0..m {
        let a_offset = i * k;
        let c_offset = i * n;

        for l in 0..k {
            let a_val = crate::Fp16(a[a_offset + l]).to_f32();
            let b_offset = l * n;

            for j in 0..n {
                c[c_offset + j] += a_val * crate::Fp16(b[b_offset + j]).to_f32();
            }
        }
    }
}

/// Matrix multiplication with transposed A: C = A^T * B (F16 inputs)
pub fn matmul_transpose_f16(a: &[u16], a_ne: &[i64; 4], b: &[u16], b_ne: &[i64; 4], c: &mut [f32]) {
    let k = a_ne[0] as usize;
    let m = a_ne[1] as usize;
    let n = b_ne[1] as usize;

    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for l in 0..k {
                sum += crate::Fp16(a[(l as usize) * m + (i as usize)]).to_f32()
                    * crate::Fp16(b[(l as usize) * n + (j as usize)]).to_f32();
            }
            c[(i as usize) * n + (j as usize)] = sum;
        }
    }
}

// ============================================================================
// BF16 Matrix Multiplication
// ============================================================================

/// Matrix multiplication: C = A * B (BF16 inputs)
pub fn matmul_bf16(a: &[u16], a_ne: &[i64; 4], b: &[u16], b_ne: &[i64; 4], c: &mut [f32]) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[1] as usize;

    for i in 0..m {
        let a_offset = i * k;
        let c_offset = i * n;

        for l in 0..k {
            let a_val = crate::Bf16 {
                bits: a[a_offset + l],
            }
            .to_f32();
            let b_offset = l * n;

            for j in 0..n {
                c[c_offset + j] += a_val
                    * crate::Bf16 {
                        bits: b[b_offset + j],
                    }
                    .to_f32();
            }
        }
    }
}

// ============================================================================
// Quantized Matrix Multiplication (Q4_0)
// ============================================================================

/// Matrix multiplication: C = A * B (Q4_0 quantized A, F32 B)
///
/// Q4_0 quantization: 64 elements per block, stored as (scale, delta) per 32 elements.
/// Each block of 64 elements is stored as 16 bytes.
pub fn matmul_q4_0_f32(
    a: &[u8],
    a_ne: &[i64; 4],
    b: &[f32],
    b_ne: &[i64; 4],
    c: &mut [f32],
    block_size: usize,
) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[1] as usize;

    // Number of Q4_0 blocks for matrix A along dimension k
    let n_blocks_k = (k + block_size - 1) / block_size;

    for i in 0..m {
        let c_offset = i * n;

        for j in 0..n {
            let mut sum = 0.0;

            // Process each Q4_0 block
            for blk in 0..n_blocks_k {
                let blk_start = blk * 16; // 16 bytes per Q4_0 block

                if blk_start + 16 > a.len() {
                    break;
                }

                // Read scale (2 bytes, little-endian)
                let scale_bits = a[blk_start] as u16 | ((a[blk_start + 1] as u16) << 8);
                let scale = crate::Fp16(scale_bits).to_f32();

                // Process 32 elements per block
                let k_start = blk * block_size;
                for l in 0..block_size.min(k - k_start) {
                    // Read quantized value (4 bits per element)
                    let q_idx = l / 2;
                    let q_offset = blk_start + 2 + q_idx;

                    if q_offset >= a.len() {
                        break;
                    }

                    let q_val = if l % 2 == 0 {
                        a[q_offset] & 0x0F
                    } else {
                        (a[q_offset] >> 4) & 0x0F
                    };

                    // Convert to signed (-8 to +7 for Q4_0)
                    let q_signed = q_val as i8 - 8;

                    let b_idx = (k_start + l) * n + j;
                    let b_val = if b_idx < b.len() { b[b_idx] } else { 0.0 };

                    sum += scale * (q_signed as f32) * b_val;
                }
            }

            c[c_offset + j] = sum;
        }
    }
}

/// Matrix multiplication: C = A * B^T (Q4_0 quantized A, F32 B)
pub fn matmul_q4_0_atb_f32(
    a: &[u8],
    a_ne: &[i64; 4],
    b: &[f32],
    b_ne: &[i64; 4],
    c: &mut [f32],
    block_size: usize,
) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[0] as usize;

    let n_blocks_k = (k + block_size - 1) / block_size;

    for i in 0..m {
        let c_offset = i * n;

        for j in 0..n {
            let mut sum = 0.0;

            for blk in 0..n_blocks_k {
                let blk_start = blk * 16;

                if blk_start + 16 > a.len() {
                    break;
                }

                let scale_bits = a[blk_start] as u16 | ((a[blk_start + 1] as u16) << 8);
                let scale = crate::Fp16(scale_bits).to_f32();

                let k_start = blk * block_size;
                for l in 0..block_size.min(k - k_start) {
                    let q_idx = l / 2;
                    let q_offset = blk_start + 2 + q_idx;

                    if q_offset >= a.len() {
                        break;
                    }

                    let q_val = if l % 2 == 0 {
                        a[q_offset] & 0x0F
                    } else {
                        (a[q_offset] >> 4) & 0x0F
                    };

                    let q_signed = q_val as i8 - 8;

                    let b_idx = j * k + (k_start + l);
                    let b_val = if b_idx < b.len() { b[b_idx] } else { 0.0 };

                    sum += scale * (q_signed as f32) * b_val;
                }
            }

            c[c_offset + j] = sum;
        }
    }
}

// ============================================================================
// Quantized Matrix Multiplication (Q8_0)
// ============================================================================

/// Matrix multiplication: C = A * B (Q8_0 quantized A, F32 B)
///
/// Q8_0 quantization: 256 elements per block, stored as (scale, values) per 256 elements.
/// Each block of 256 elements is stored as 258 bytes (2 bytes scale + 256 bytes i8).
pub fn matmul_q8_0_f32(
    a: &[u8],
    a_ne: &[i64; 4],
    b: &[f32],
    b_ne: &[i64; 4],
    c: &mut [f32],
    block_size: usize,
) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[1] as usize;

    // Number of Q8_0 blocks for matrix A along dimension k
    let n_blocks_k = (k + block_size - 1) / block_size;

    for i in 0..m {
        let c_offset = i * n;

        for j in 0..n {
            let mut sum = 0.0;

            // Process each Q8_0 block
            for blk in 0..n_blocks_k {
                let blk_start = blk * 258; // 258 bytes per Q8_0 block

                if blk_start + 258 > a.len() {
                    break;
                }

                // Read scale (2 bytes, little-endian)
                let scale_bits = a[blk_start] as u16 | ((a[blk_start + 1] as u16) << 8);
                let scale = crate::Fp16(scale_bits).to_f32();

                // Process 256 elements per block
                let k_start = blk * block_size;
                let elements_to_process = block_size.min(k - k_start) as usize;

                for l in 0..elements_to_process {
                    // Read quantized value (1 byte per element)
                    let q_offset = blk_start + 2 + l;

                    if q_offset >= a.len() {
                        break;
                    }

                    // Q8_0 values are i8 (already signed)
                    let q_val = a[q_offset] as i8 as f32;

                    let b_idx = (k_start as usize + l) * n + j;
                    let b_val = if b_idx < b.len() { b[b_idx] } else { 0.0 };

                    sum += scale * q_val * b_val;
                }
            }

            c[c_offset + j] = sum;
        }
    }
}

// ============================================================================
// K-quant Matrix Multiplication (Q2_K through Q8_K)
// ============================================================================

/// Matrix multiplication: C = A * B (Q2_K quantized A, F32 B)
///
/// Q2_K: 256 elements per block, 86 bytes per block
/// Uses 2-bit quantization with per-block and per-cluster scaling
pub fn matmul_q2_k_f32(
    a: &[u8],
    a_ne: &[i64; 4],
    b: &[f32],
    b_ne: &[i64; 4],
    c: &mut [f32],
    block_size: usize,
) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[1] as usize;
    let n_blocks_k = (k + block_size - 1) / block_size;
    const Q2_K_BLOCK_SIZE: usize = 256;
    const Q2_K_BLOCK_BYTES: usize = 86;

    for i in 0..m {
        let c_offset = i * n;

        for j in 0..n {
            let mut sum = 0.0;

            for blk in 0..n_blocks_k {
                let blk_start = blk * Q2_K_BLOCK_BYTES;
                if blk_start + Q2_K_BLOCK_BYTES > a.len() {
                    break;
                }

                // Read scale (2 bytes)
                let scale_bits = a[blk_start] as u16 | ((a[blk_start + 1] as u16) << 8);
                let scale = crate::Fp16(scale_bits).to_f32();

                let k_start = blk * Q2_K_BLOCK_SIZE;
                let elements_left = (Q2_K_BLOCK_SIZE as i64 - k_start as i64).max(0) as usize;
                let elements_to_process = elements_left.min(k - k_start);

                // Q2_K: 2-bit values with 4 clusters, each with its own scale
                // Scales are packed in bytes 10-15
                let s0 = (a[blk_start + 10] & 0x0F) as f32;
                let s1 = ((a[blk_start + 10] >> 4) & 0x0F) as f32;
                let s2 = (a[blk_start + 11] & 0x0F) as f32;
                let s3 = ((a[blk_start + 11] >> 4) & 0x0F) as f32;
                let scales = [s0, s1, s2, s3];

                // Quantized values are in bytes 16-79 (64 bytes)
                // Each byte contains 4 x 2-bit values
                for l in 0..elements_to_process {
                    let q_idx = l / 4;
                    let q_offset = blk_start + 16 + q_idx;
                    let bit_pos = (l % 4) * 2;

                    if q_offset >= a.len() {
                        break;
                    }

                    let q_val = ((a[q_offset] >> bit_pos) & 0x03) as i32;
                    // Q2_K uses bias of 1
                    let biased_val = (q_val + 1) as f32;

                    let b_idx = (k_start + l) * n + j;
                    let b_val = if b_idx < b.len() { b[b_idx] } else { 0.0 };

                    // Apply cluster scale
                    let cluster_id = l % 32 / 8;
                    sum += scale * biased_val * scales[cluster_id] * b_val;
                }
            }

            c[c_offset + j] = sum;
        }
    }
}

/// Matrix multiplication: C = A * B (Q4_K quantized A, F32 B)
///
/// Q4_K: 256 elements per block, 74 bytes per block
/// Uses 4-bit quantization with complex scaling
pub fn matmul_q4_k_f32(
    a: &[u8],
    a_ne: &[i64; 4],
    b: &[f32],
    b_ne: &[i64; 4],
    c: &mut [f32],
    block_size: usize,
) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[1] as usize;
    let n_blocks_k = (k + block_size - 1) / block_size;
    const QK_K: usize = 256;
    const Q4_K_BLOCK_BYTES: usize = 74;

    for i in 0..m {
        let c_offset = i * n;

        for j in 0..n {
            let mut sum = 0.0;

            for blk in 0..n_blocks_k {
                let blk_start = blk * Q4_K_BLOCK_BYTES;
                if blk_start + Q4_K_BLOCK_BYTES > a.len() {
                    break;
                }

                // Read scale (at offset 68-69 in Q4_K block)
                let scale_bits = a[blk_start + 68] as u16 | ((a[blk_start + 69] as u16) << 8);
                let scale = crate::Fp16(scale_bits).to_f32();

                let k_start = blk * QK_K;
                let elements_left = (QK_K as i64 - k_start as i64).max(0) as usize;
                let elements_to_process = elements_left.min(k - k_start);

                // Q4_K: 4-bit values stored in 32 bytes + 4 bytes of high bits
                for l in 0..elements_to_process {
                    let q_idx = l / 2;
                    let q_offset = blk_start + 36 + q_idx;

                    if q_offset >= a.len() {
                        break;
                    }

                    let q_val = if l % 2 == 0 {
                        (a[q_offset] & 0x0F) as i32 - 8
                    } else {
                        ((a[q_offset] >> 4) & 0x0F) as i32 - 8
                    };

                    let b_idx = (k_start + l) * n + j;
                    let b_val = if b_idx < b.len() { b[b_idx] } else { 0.0 };

                    sum += scale * (q_val as f32) * b_val;
                }
            }

            c[c_offset + j] = sum;
        }
    }
}

/// Matrix multiplication: C = A * B (Q6_K quantized A, F32 B)
///
/// Q6_K: 256 elements per block, 138 bytes per block
/// Uses 6-bit quantization with complex scaling
pub fn matmul_q6_k_f32(
    a: &[u8],
    a_ne: &[i64; 4],
    b: &[f32],
    b_ne: &[i64; 4],
    c: &mut [f32],
    block_size: usize,
) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[1] as usize;
    let n_blocks_k = (k + block_size - 1) / block_size;
    const QK_K: usize = 256;
    const Q6_K_BLOCK_BYTES: usize = 138;

    for i in 0..m {
        let c_offset = i * n;

        for j in 0..n {
            let mut sum = 0.0;

            for blk in 0..n_blocks_k {
                let blk_start = blk * Q6_K_BLOCK_BYTES;
                if blk_start + Q6_K_BLOCK_BYTES > a.len() {
                    break;
                }

                let k_start = blk * QK_K;
                let elements_left = (QK_K as i64 - k_start as i64).max(0) as usize;
                let elements_to_process = elements_left.min(k - k_start);

                // Q6_K: 6-bit values
                for l in 0..elements_to_process {
                    let q1_idx = blk_start + 34 + l;
                    let q2_bit = l / 4;
                    let q2_idx = blk_start + 2 + q2_bit;

                    if q1_idx >= a.len() || q2_idx >= a.len() {
                        break;
                    }

                    // Lower 4 bits in q1
                    let q1_val = a[q1_idx] as i32;
                    // Bits 4-5 in q2
                    let q2_val = if l % 4 < 2 {
                        (a[q2_idx] >> 0) & 0x03
                    } else {
                        (a[q2_idx] >> 2) & 0x03
                    };

                    // Combine: (q2 << 4) | q1
                    let q_signed = (((q2_val as i32) << 4) | q1_val) as i8 as i32 - 32;

                    let b_idx = (k_start + l) * n + j;
                    let b_val = if b_idx < b.len() { b[b_idx] } else { 0.0 };

                    sum += q_signed as f32 * b_val;
                }
            }

            c[c_offset + j] = sum;
        }
    }
}

/// Matrix multiplication: C = A * B (Q8_K quantized A, F32 B)
///
/// Q8_K: 256 elements per block
/// Uses 8-bit quantization with scaling
pub fn matmul_q8_k_f32(
    a: &[i8],
    a_ne: &[i64; 4],
    b: &[f32],
    b_ne: &[i64; 4],
    c: &mut [f32],
    block_size: usize,
    block_bytes: usize,
) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[1] as usize;
    let n_blocks_k = (k + block_size - 1) / block_size;
    const QK_K: usize = 256;

    for i in 0..m {
        let c_offset = i * n;

        for j in 0..n {
            let mut sum = 0.0;

            for blk in 0..n_blocks_k {
                let k_start = blk * QK_K;
                let elements_left = (QK_K as i64 - k_start as i64).max(0) as usize;
                let elements_to_process = elements_left.min(k - k_start);

                // Q8_K: i8 values directly usable
                let a_offset = blk * block_bytes;
                for l in 0..elements_to_process {
                    let q_val = a[a_offset + l] as f32;

                    let b_idx = (k_start + l) * n + j;
                    let b_val = if b_idx < b.len() { b[b_idx] } else { 0.0 };

                    sum += q_val * b_val;
                }
            }

            c[c_offset + j] = sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_matmul_2x3_3x2() {
        // A (2x3) * B (3x2) = C (2x2)
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut c = vec![0.0f32; 4];

        matmul_f32(&a, &[2, 3, 0, 0], &b, &[3, 2, 0, 0], &mut c);

        // C[0,0] = 1*7 + 2*9 + 3*11 = 58
        // C[0,1] = 1*8 + 2*10 + 3*12 = 64
        // C[1,0] = 4*7 + 5*9 + 6*11 = 139
        // C[1,1] = 4*8 + 5*10 + 6*12 = 154
        assert!((c[0] - 58.0).abs() < f32::EPSILON);
        assert!((c[1] - 64.0).abs() < f32::EPSILON);
        assert!((c[2] - 139.0).abs() < f32::EPSILON);
        assert!((c[3] - 154.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_matmul_identity() {
        // I (3x3) * A (3x2) = A
        let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut c = vec![0.0f32; 6];

        matmul_f32(&identity, &[3, 3, 0, 0], &a, &[3, 2, 0, 0], &mut c);

        assert!((c[0] - 1.0).abs() < f32::EPSILON);
        assert!((c[1] - 2.0).abs() < f32::EPSILON);
        assert!((c[2] - 3.0).abs() < f32::EPSILON);
        assert!((c[3] - 4.0).abs() < f32::EPSILON);
        assert!((c[4] - 5.0).abs() < f32::EPSILON);
        assert!((c[5] - 6.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_matmul_transpose() {
        // A is (3x2), so A^T is (2x3)
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        // B is (3x2), needs 3*2=6 elements
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        // C is (2x2), needs 2*2=4 elements
        let mut c = vec![0.0f32; 4];

        // A^T (2x3) * B (3x2) = C (2x2)
        matmul_transpose_f32(&a, &[3, 2, 0, 0], &b, &[3, 2, 0, 0], &mut c);

        // Debug output
        for (i, val) in c.iter().enumerate() {
            println!("c[{}] = {}", i, val);
        }
        assert!((c[0] - 89.0).abs() < f32::EPSILON, "c[0] = {}", c[0]);
        assert!((c[1] - 98.0).abs() < f32::EPSILON, "c[1] = {}", c[1]);
        assert!((c[2] - 116.0).abs() < f32::EPSILON, "c[2] = {}", c[2]);
        assert!((c[3] - 128.0).abs() < f32::EPSILON, "c[3] = {}", c[3]);
    }

    #[test]
    fn test_matmul_batch() {
        // a has 2 batches of 2x3 matrices = 2 * 6 = 12 elements
        let a = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        // b has 2 batches of 3x2 matrices = 2 * 6 = 12 elements
        let b = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        // c has 2 batches of 2x2 matrices = 2 * 4 = 8 elements
        let mut c = vec![0.0f32; 8];

        matmul_batch_f32(&a, &b, &mut c, 2, 3, 2, 2);

        // Batch 0: A0 (2x3) * B0 (3x2) = C0 (2x2)
        // B0 = [[1, 2], [3, 4], [5, 6]]
        // C0[0,0] = 1*1 + 2*3 + 3*5 = 1 + 6 + 15 = 22
        // C0[0,1] = 1*2 + 2*4 + 3*6 = 2 + 8 + 18 = 28
        // C0[1,0] = 4*1 + 5*3 + 6*5 = 4 + 15 + 30 = 49
        // C0[1,1] = 4*2 + 5*4 + 6*6 = 8 + 20 + 36 = 64
        assert!((c[0] - 22.0).abs() < f32::EPSILON);
        assert!((c[1] - 28.0).abs() < f32::EPSILON);
        assert!((c[2] - 49.0).abs() < f32::EPSILON);
        assert!((c[3] - 64.0).abs() < f32::EPSILON);

        // Batch 1: A1 (2x3) * B1 (3x2) = C1 (2x2)
        // A1 = [[7, 8, 9], [10, 11, 12]], B1 = [[7, 8], [9, 10], [11, 12]]
        // C1[0,0] = 7*7 + 8*9 + 9*11 = 49 + 72 + 99 = 220
        // C1[0,1] = 7*8 + 8*10 + 9*12 = 56 + 80 + 108 = 244
        // C1[1,0] = 10*7 + 11*9 + 12*11 = 70 + 99 + 132 = 301
        // C1[1,1] = 10*8 + 11*10 + 12*12 = 80 + 110 + 144 = 334
        assert!((c[4] - 220.0).abs() < f32::EPSILON);
        assert!((c[5] - 244.0).abs() < f32::EPSILON);
        assert!((c[6] - 301.0).abs() < f32::EPSILON);
        assert!((c[7] - 334.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_matmul_atb() {
        // A (2x3) * B^T (3x2) = C (2x2)
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut c = vec![0.0f32; 4];

        matmul_atb_f32(&a, &[2, 3, 0, 0], &b, &[2, 3, 0, 0], &mut c);

        // C[0,0] = 1*7 + 2*8 + 3*9 = 7 + 16 + 27 = 50
        // C[0,1] = 1*10 + 2*11 + 3*12 = 10 + 22 + 36 = 68
        // C[1,0] = 4*7 + 5*8 + 6*9 = 28 + 40 + 54 = 122
        // C[1,1] = 4*10 + 5*11 + 6*12 = 40 + 55 + 72 = 167
        assert!((c[0] - 50.0).abs() < f32::EPSILON);
        assert!((c[1] - 68.0).abs() < f32::EPSILON);
        assert!((c[2] - 122.0).abs() < f32::EPSILON);
        assert!((c[3] - 167.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_matmul_f16() {
        // Test F16 matrix multiplication
        let a: [u16; 6] = [0, 0, 0, 0, 0, 0]; // All zeros in F16
        let b: [u16; 6] = [0, 0, 0, 0, 0, 0]; // All zeros in F16
        let mut c = vec![0.0f32; 4];

        matmul_f16(&a, &[2, 3, 0, 0], &b, &[3, 2, 0, 0], &mut c);

        // Result should be zeros
        for val in c.iter() {
            assert!((val).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_matmul_bf16() {
        // Test BF16 matrix multiplication
        let a: [u16; 6] = [0, 0, 0, 0, 0, 0]; // All zeros in BF16
        let b: [u16; 6] = [0, 0, 0, 0, 0, 0]; // All zeros in BF16
        let mut c = vec![0.0f32; 4];

        matmul_bf16(&a, &[2, 3, 0, 0], &b, &[3, 2, 0, 0], &mut c);

        // Result should be zeros
        for val in c.iter() {
            assert!((val).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_matmul_q8_0_zeros() {
        // Test Q8_0 matrix multiplication with zero weights
        // A (2x4) quantized to Q8_0, B (4x2)
        let m: i64 = 2;
        let k: i64 = 4;
        let n: i64 = 2;
        let block_size = 256usize;
        let n_blocks_k = (k as usize + block_size - 1) / block_size;

        // Create Q8_0 data: n_blocks_k blocks * 258 bytes per block
        let q8_0_size = n_blocks_k * 258;
        let mut a = vec![0u8; q8_0_size];
        // Set scale to 0 (zeros)
        // Scale is stored as f16 at offset 0 of each block
        a[0] = 0; // scale = 0
        a[1] = 0;

        // B matrix (4x2)
        let b: [f32; 8] = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0];

        // C matrix (2x2)
        let mut c = vec![0.0f32; 4];

        matmul_q8_0_f32(&a, &[m, k, 0, 0], &b, &[k, n, 0, 0], &mut c, block_size);

        // Result should be zeros (scale = 0)
        for val in c.iter() {
            assert!((val).abs() < f32::EPSILON, "Expected zero, got {}", val);
        }
    }

    #[test]
    fn test_matmul_q8_0_identity_like() {
        // Test Q8_0 matrix multiplication with identity-like behavior
        let m: i64 = 3;
        let k: i64 = 4;
        let n: i64 = 3;
        let block_size = 256usize;
        let n_blocks_k = (k as usize + block_size - 1) / block_size;

        // Create Q8_0 data: n_blocks_k blocks * 258 bytes per block
        let q8_0_size = n_blocks_k * 258;
        let mut a = vec![0u8; q8_0_size];
        // Set scale to 1.0
        let scale_bits = crate::Fp16::from_f32(1.0).0;
        a[0] = scale_bits as u8;
        a[1] = (scale_bits >> 8) as u8;
        // Set first quantized value to 1 (i8 = 1)
        a[2] = 1;

        // B matrix (4x3)
        let b: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

        // C matrix (3x3) - should be close to identity
        let mut c = vec![0.0f32; 9];

        matmul_q8_0_f32(&a, &[m, k, 0, 0], &b, &[k, n, 0, 0], &mut c, block_size);

        // Result should have some non-zero values due to the first element being 1
        assert!(c[0] > 0.0, "c[0] should be > 0, got {}", c[0]);
    }

    #[test]
    fn test_matmul_q2_k() {
        // Test Q2_K matrix multiplication - verify no panic
        let m: i64 = 3;
        let k: i64 = 256;
        let n: i64 = 3;
        let block_size = 256usize;

        // Create Q2_K data: 1 block of 86 bytes
        let mut a = vec![0u8; 86];

        // B matrix (256x3)
        let b = vec![0.0f32; 768];

        // C matrix (3x3)
        let mut c = vec![0.0f32; 9];

        // Should not panic
        matmul_q2_k_f32(&a, &[m, k, 0, 0], &b, &[k, n, 0, 0], &mut c, block_size);

        // Result should be zeros since all inputs are zero
        assert!(
            c.iter().all(|&v| v == 0.0),
            "c should be zeros for zero input"
        );
    }

    #[test]
    fn test_matmul_q4_k() {
        // Test Q4_K matrix multiplication - verify no panic
        let m: i64 = 3;
        let k: i64 = 256;
        let n: i64 = 3;
        let block_size = 256usize;

        // Create Q4_K data: 1 block of 74 bytes
        let mut a = vec![0u8; 74];

        let b = vec![0.0f32; 768];
        let mut c = vec![0.0f32; 9];

        matmul_q4_k_f32(&a, &[m, k, 0, 0], &b, &[k, n, 0, 0], &mut c, block_size);

        assert!(
            c.iter().all(|&v| v == 0.0),
            "c should be zeros for zero input"
        );
    }

    #[test]
    fn test_matmul_q6_k() {
        // Test Q6_K matrix multiplication - verify no panic
        let m: i64 = 3;
        let k: i64 = 256;
        let n: i64 = 3;
        let block_size = 256usize;

        // Create Q6_K data: 1 block of 138 bytes
        let mut a = vec![0u8; 138];

        let b = vec![0.0f32; 768];
        let mut c = vec![0.0f32; 9];

        matmul_q6_k_f32(&a, &[m, k, 0, 0], &b, &[k, n, 0, 0], &mut c, block_size);

        assert!(
            c.iter().all(|&v| v == 0.0),
            "c should be zeros for zero input"
        );
    }

    #[test]
    fn test_matmul_q8_k() {
        // Test Q8_K matrix multiplication with scale=1.0
        let m: i64 = 3;
        let k: i64 = 256;
        let n: i64 = 3;
        let block_size = 256usize;

        // Create Q8_K data: 1 block of 196 bytes (18+2+12+256+8)
        let mut a = vec![0i8; 256];
        for i in 0..256 {
            a[i] = 1; // Set all i8 values to 1
        }

        let mut b = vec![0.0f32; 768];
        b[0] = 1.0;
        b[256] = 1.0;
        b[512] = 1.0;

        let mut c = vec![0.0f32; 9];

        matmul_q8_k_f32(
            &a,
            &[m, k, 0, 0],
            &b,
            &[k, n, 0, 0],
            &mut c,
            block_size,
            196,
        );

        assert!(c.iter().any(|&v| v != 0.0), "c should have non-zero values");
    }
}
