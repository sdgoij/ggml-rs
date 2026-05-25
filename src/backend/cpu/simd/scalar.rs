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

// ============================================================================
// K-series quantized vec_dot (scalar)
// ============================================================================

/// Scalar vec_dot for Q2_K quantized data with f32
///
/// Q2_K block format (per 256 elements = 4 super-blocks):
/// - bytes 0-1: scale (u16, f16)
/// - bytes 2-3: dmin (u16, f16)
/// - bytes 4-15: scales (12 bytes of packed 4-bit values)
/// - bytes 16-79: qs (64 bytes of 2-bit quantized values)
/// - byte 80: hmask (per-cluster upper 2 bits)
/// - byte 81: dcomp
/// - bytes 82-85: scales for cluster 2 and 3
/// Total: 86 bytes per block
const Q2_K_BLOCK_BYTES: usize = 86;
const Q2_K_N: usize = 256;

pub fn vec_dot_q2_k_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / Q2_K_BLOCK_BYTES).min(y.len() / Q2_K_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * Q2_K_BLOCK_BYTES;
        let scale_bits = x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        // Read per-cluster scales from bytes 4-15 (packed 4-bit values)
        let s0 = (x[blk_start + 4] & 0x0F) as f32;
        let s1 = ((x[blk_start + 4] >> 4) & 0x0F) as f32;
        let s2 = (x[blk_start + 5] & 0x0F) as f32;
        let s3 = ((x[blk_start + 5] >> 4) & 0x0F) as f32;

        let qs_base = blk_start + 16;

        // Process 4 super-blocks of 64 elements each
        for sb in 0..4 {
            let sb_offset = sb * 64;
            let scale_factor = match sb {
                0 => s0,
                1 => s1,
                2 => s2,
                _ => s3,
            };

            for j in 0..64 {
                let q_val = (x[qs_base + j] & 0x03) as f32 + 1.0;
                let q_val_high = ((x[qs_base + j] >> 2) & 0x03) as f32 + 1.0;
                let y0 = y[block * Q2_K_N + sb_offset + j];
                let y1 = y[block * Q2_K_N + sb_offset + j + 64];
                result += scale * q_val * scale_factor * y0;
                result += scale * q_val_high * scale_factor * y1;
            }
        }
    }
    result
}

/// Scalar vec_dot for Q3_K quantized data with f32
///
/// Q3_K block format (per 256 elements):
/// - bytes 0-5: scales (6 bytes)
/// - bytes 6-37: grid (32 bytes, lower 2 bits of 4-bit values)
/// - bytes 38-101: qs (64 bytes of 4-bit values)
/// - bytes 102-103: d (u16, f16 scale)
/// - bytes 104-105: dmin (u16, f16)
/// Total: 106 bytes per block
const Q3_K_BLOCK_BYTES: usize = 106;
const Q3_K_N: usize = 256;

pub fn vec_dot_q3_k_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / Q3_K_BLOCK_BYTES).min(y.len() / Q3_K_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * Q3_K_BLOCK_BYTES;
        let scale_bits = x[blk_start + 102] as u16 | ((x[blk_start + 103] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let grid_base = blk_start + 6;
        let qs_base = blk_start + 38;

        // Process 8 super-blocks of 32 elements each
        for sb in 0..8 {
            let sb_offset = sb * 32;
            let grid_byte = grid_base + sb;
            let mask0 = 1u32 << ((grid_byte >> 6) & 3) as u32;
            let mask1 = 1u32 << (1 + ((grid_byte >> 6) & 3)) as u32;

            for j in 0..32 {
                let q_byte = qs_base + sb * 8 + j;
                let q_low = x[q_byte] & 0x0F;
                let q_high = (x[q_byte] >> 4) & 0x0F;

                // Apply grid mask: if bit is set, add 4 to the value
                let x0 = (q_low as u32 ^ ((mask0 >> j) & 1) * 4) as i32 - 32;
                let x1 = (q_high as u32 ^ ((mask1 >> j) & 1) * 4) as i32 - 32;

                result += scale * x0 as f32 * y[block * Q3_K_N + sb_offset + j];
                result += scale * x1 as f32 * y[block * Q3_K_N + sb_offset + j + 32];
            }
        }
    }
    result
}

/// Scalar vec_dot for Q4_K quantized data with f32
///
/// Q4_K block format (per 256 elements):
/// - bytes 0-33: scales (34 bytes)
/// - bytes 34-35: d (u16, f16)
/// - bytes 36-37: dmin (u16, f16)
/// - bytes 38-41: qh (4 bytes, upper 4 bits)
/// - bytes 42-73: qs (32 bytes of 4-bit values)
/// Total: 74 bytes per block
const Q4_K_BLOCK_BYTES: usize = 74;
const Q4_K_N: usize = 256;

pub fn vec_dot_q4_k_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / Q4_K_BLOCK_BYTES).min(y.len() / Q4_K_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * Q4_K_BLOCK_BYTES;
        let scale_bits = x[blk_start + 68] as u16 | ((x[blk_start + 69] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let qs_base = blk_start + 42;

        // Process 8 super-blocks of 32 elements each
        for sb in 0..8 {
            let sb_offset = sb * 32;
            for j in 0..32 {
                let q_byte = qs_base + sb * 4 + j;
                let q_low = (x[q_byte] & 0x0F) as i32 - 8;
                let q_high = ((x[q_byte] >> 4) & 0x0F) as i32 - 8;

                result += scale * q_low as f32 * y[block * Q4_K_N + sb_offset + j];
                result += scale * q_high as f32 * y[block * Q4_K_N + sb_offset + j + 32];
            }
        }
    }
    result
}

/// Scalar vec_dot for Q5_K quantized data with f32
///
/// Q5_K block format (per 256 elements):
/// - bytes 0-33: scales (34 bytes)
/// - bytes 34-35: d (u16, f16)
/// - bytes 36-37: dmin (u16, f16)
/// - bytes 38-69: q1 (32 bytes, lower 4 bits)
/// - bytes 70-73: qh (4 bytes, upper 1 bit)
/// Total: 74 bytes per block
const Q5_K_BLOCK_BYTES: usize = 74;
const Q5_K_N: usize = 256;

pub fn vec_dot_q5_k_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / Q5_K_BLOCK_BYTES).min(y.len() / Q5_K_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * Q5_K_BLOCK_BYTES;
        let scale_bits = x[blk_start + 68] as u16 | ((x[blk_start + 69] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let q1_base = blk_start + 38;
        let qh_base = blk_start + 70;

        // Process 8 super-blocks of 32 elements each
        for sb in 0..8 {
            let sb_offset = sb * 32;
            for j in 0..32 {
                let q_low = (x[q1_base + sb * 4 + j] & 0x0F) as i32;
                // Combine low 4 bits with upper bit from qh
                let qh_byte = qh_base + (j / 8);
                let qh_bit = j % 8;
                let q_high = if (qh_byte < x.len()) && ((x[qh_byte] >> qh_bit) & 1) != 0 {
                    q_low | 0x10
                } else {
                    q_low
                };
                let val0 = q_high as i32 - 16;
                let val1 = ((x[q1_base + sb * 4 + j] >> 4) as i32)
                    | (if (qh_byte + 1 < x.len()) && (((x[qh_byte + 1] >> qh_bit) & 1) != 0) {
                        0x10
                    } else {
                        0
                    });
                let val1 = val1 - 16;

                result += scale * val0 as f32 * y[block * Q5_K_N + sb_offset + j];
                result += scale * val1 as f32 * y[block * Q5_K_N + sb_offset + j + 32];
            }
        }
    }
    result
}

/// Scalar vec_dot for Q6_K quantized data with f32
///
/// Q6_K block format (per 256 elements):
/// - bytes 0-5: scales (6 bytes)
/// - bytes 6-37: qh (32 bytes, upper 2 bits)
/// - bytes 38-39: d (u16, f16)
/// - bytes 40-41: dmin (u16, f16)
/// - bytes 42-105: q1 (64 bytes, lower 4 bits)
/// - bytes 106-137: q2 (32 bytes, bits 4-5)
/// Total: 138 bytes per block
const Q6_K_BLOCK_BYTES: usize = 138;
const Q6_K_N: usize = 256;

pub fn vec_dot_q6_k_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / Q6_K_BLOCK_BYTES).min(y.len() / Q6_K_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * Q6_K_BLOCK_BYTES;
        let scale_bits = x[blk_start + 38] as u16 | ((x[blk_start + 39] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let q1_base = blk_start + 42;
        let q2_base = blk_start + 106;
        let qh_base = blk_start + 6;

        // Process 16 super-blocks of 16 elements each
        for sb in 0..16 {
            let sb_offset = sb * 16;
            let qh_bit = sb % 4;
            let qh_byte = qh_base + sb / 4;
            let _mask = 1u32 << qh_bit;

            for j in 0..16 {
                let q1_val = x[q1_base + sb * 2 + j] as i32;
                let q2_val = if j < 2 {
                    (x[q2_base + sb * 8 + j / 2] >> (0)) & 0x03
                } else {
                    (x[q2_base + sb * 8 + j / 2] >> (2)) & 0x03
                };
                let qh_val = if (qh_byte < x.len()) && ((x[qh_byte] >> qh_bit) & 1) != 0 {
                    4
                } else {
                    0
                };
                let combined = ((q2_val as i32) << 4) | q1_val | ((qh_val as i32) << 2);
                let val = combined as i8 as i32 - 32;

                result += scale * val as f32 * y[block * Q6_K_N + sb_offset + j];
            }
        }
    }
    result
}

/// Scalar vec_dot for Q8_K quantized data with f32
///
/// Q8_K block format (per 256 elements):
/// - bytes 0-1: d (u16, f16 scale)
/// - bytes 2-3: dmin (u16, f16)
/// - bytes 4-15: s (12 bytes scales)
/// - bytes 16-271: qs (256 bytes of i8 quantized values)
/// - byte 272: h
/// Total: varies (but 258 bytes for the main data section)
const Q8_K_BLOCK_BYTES: usize = 350;
const Q8_K_N: usize = 256;

pub fn vec_dot_q8_k_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / Q8_K_BLOCK_BYTES).min(y.len() / Q8_K_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * Q8_K_BLOCK_BYTES;
        let scale_bits = x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        // Q8_K: qs are stored as i8 values at offset 16
        // However, the actual layout in ggml uses bytes starting at offset 2
        // Let's use the simpler approach matching the matmul implementation
        let qs_offset = blk_start + 16;
        for i in 0..256 {
            let q_val = (x[qs_offset + i] as i8) as f32;
            result += scale * q_val * y[block * Q8_K_N + i];
        }
    }
    result
}

// ============================================================================
// IQ format quantized vec_dot (scalar)
// ============================================================================

/// Scalar vec_dot for IQ4_XS quantized data with f32
///
/// IQ4_XS block format (per 256 elements):
/// - bytes 0-1: d (u16, f16)
/// - bytes 2-3: d_sub (u16, f16)
/// - bytes 4-35: qs[0] (32 bytes, lower 4 bits)
/// - bytes 36-67: qs[1] (32 bytes, upper 4 bits)
/// - bytes 68-77: scales (10 bytes)
/// Total: 78 bytes per block
const IQ4_XS_BLOCK_BYTES: usize = 78;
const IQ4_XS_N: usize = 256;

pub fn vec_dot_iq4_xs_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / IQ4_XS_BLOCK_BYTES).min(y.len() / IQ4_XS_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * IQ4_XS_BLOCK_BYTES;
        let scale_bits = x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let qs0_base = blk_start + 4;
        let qs1_base = blk_start + 36;

        // Process 8 super-blocks of 32 elements each
        for sb in 0..8 {
            let sb_offset = sb * 32;
            for j in 0..32 {
                let q_low = (x[qs0_base + sb * 4 + j] & 0x0F) as i32;
                let q_high = (x[qs1_base + sb * 4 + j] & 0x0F) as i32;
                let combined = ((q_high << 4) | q_low) as i8 as i32 - 8;

                result += scale * combined as f32 * y[block * IQ4_XS_N + sb_offset + j];
                result += scale
                    * ((combined >> 4) as i8 as i32) as f32
                    * y[block * IQ4_XS_N + sb_offset + j + 32];
            }
        }
    }
    result
}

/// Scalar vec_dot for IQ1_S quantized data with f32
///
/// IQ1_S block format (per 256 elements):
/// - bytes 0-1: d (u16, f16)
/// - bytes 2-3: d_sub (u16, f16)
/// - bytes 4-19: qs (16 bytes of 1-bit quantized values)
/// - bytes 20-27: pads (8 bytes)
/// - bytes 28-35: scales (8 bytes)
/// Total: 36 bytes per block
const IQ1_S_BLOCK_BYTES: usize = 36;
const IQ1_S_N: usize = 256;

pub fn vec_dot_iq1_s_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / IQ1_S_BLOCK_BYTES).min(y.len() / IQ1_S_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * IQ1_S_BLOCK_BYTES;
        let scale_bits = x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let qs_base = blk_start + 4;

        // IQ1_S: 1-bit quantization with per-block scaling
        for i in 0..256 {
            let byte_idx = qs_base + (i / 8);
            let bit_idx = i % 8;
            let q_val = if ((x[byte_idx] >> bit_idx) & 1) != 0 {
                1.0
            } else {
                -1.0
            };
            result += scale * q_val * y[block * IQ1_S_N + i];
        }
    }
    result
}

/// Scalar vec_dot for IQ2_S quantized data with f32
///
/// IQ2_S block format (per 256 elements):
/// - bytes 0-1: d (u16, f16)
/// - bytes 2-3: d_sub (u16, f16)
/// - bytes 4-51: qs (48 bytes of 2-bit quantized values)
/// - bytes 52-67: scales (16 bytes)
/// Total: 68 bytes per block
const IQ2_S_BLOCK_BYTES: usize = 68;
const IQ2_S_N: usize = 256;

pub fn vec_dot_iq2_s_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / IQ2_S_BLOCK_BYTES).min(y.len() / IQ2_S_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * IQ2_S_BLOCK_BYTES;
        let scale_bits = x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let qs_base = blk_start + 4;

        // IQ2_S: 2-bit quantization
        for i in 0..256 {
            let byte_idx = qs_base + (i / 4);
            let bit_pos = (i % 4) * 2;
            let q_val = ((x[byte_idx] >> bit_pos) & 0x03) as i32 - 1;
            result += scale * q_val as f32 * y[block * IQ2_S_N + i];
        }
    }
    result
}

/// Scalar vec_dot for IQ3_S quantized data with f32
///
/// IQ3_S block format (per 256 elements):
/// - bytes 0-1: d (u16, f16)
/// - bytes 2-3: d_sub (u16, f16)
/// - bytes 4-53: qs (50 bytes of 3-bit quantized values)
/// - bytes 54-61: scales (8 bytes)
/// Total: 62 bytes per block
const IQ3_S_BLOCK_BYTES: usize = 62;
const IQ3_S_N: usize = 256;

pub fn vec_dot_iq3_s_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / IQ3_S_BLOCK_BYTES).min(y.len() / IQ3_S_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * IQ3_S_BLOCK_BYTES;
        let scale_bits = x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let qs_base = blk_start + 4;

        // IQ3_S: 3-bit quantization
        for i in 0..256 {
            let byte_idx = qs_base + (i * 3 / 8);
            let bit_pos = (i * 3) % 8;
            let q_val = ((x[byte_idx] >> bit_pos) & 0x07) as i32 - 4;
            result += scale * q_val as f32 * y[block * IQ3_S_N + i];
        }
    }
    result
}

/// Scalar vec_dot for IQ5_K quantized data with f32
///
/// IQ5_K block format (per 256 elements):
/// - bytes 0-1: d (u16, f16) - global scale
/// - bytes 2-3: d_min (u16, f16) - min value scale
/// - bytes 4-29: scales (26 bytes) - per-group quantized scales
/// - bytes 30-61: q1 (32 bytes) - lower 4 bits of quantized values
/// - bytes 62-93: qh (32 bytes) - upper 1 bit of quantized values
/// Total: 94 bytes per block
const IQ5_K_BLOCK_BYTES: usize = 94;
const IQ5_K_N: usize = 256;

pub fn vec_dot_iq5_k_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / IQ5_K_BLOCK_BYTES).min(y.len() / IQ5_K_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * IQ5_K_BLOCK_BYTES;
        let scale_bits = x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let q1_base = blk_start + 30;
        let qh_base = blk_start + 62;

        // IQ5_K: 5-bit quantization (4 lower bits + 1 upper bit)
        for i in 0..256 {
            let q_low = x[q1_base + i % 32] & 0x0F;
            let qh_byte = qh_base + (i / 8);
            let qh_bit = i % 8;
            let q_high = if x[qh_byte] & (1 << qh_bit) != 0 {
                0x10_u8
            } else {
                0_u8
            };
            let combined = (q_low | q_high) as i8 as i32 - 16;
            result += scale * combined as f32 * y[block * IQ5_K_N + i];
        }
    }
    result
}

/// Scalar vec_dot for IQ6_S quantized data with f32
///
/// IQ6_S block format (per 256 elements):
/// - bytes 0-1: d (u16, f16) - global scale
/// - bytes 2-3: e (u16, f16) - secondary/exponent scale
/// - bytes 4-35: qs (32 bytes) - lower 6 bits of quantized values
/// - bytes 36-67: scales (32 bytes) - per-group scales
/// - bytes 68-131: qh (64 bytes) - upper 2 bits (bitmask)
/// Total: 132 bytes per block
const IQ6_S_BLOCK_BYTES: usize = 132;
const IQ6_S_N: usize = 256;

pub fn vec_dot_iq6_s_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / IQ6_S_BLOCK_BYTES).min(y.len() / IQ6_S_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * IQ6_S_BLOCK_BYTES;
        let scale_bits = x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8);
        let scale = crate::Fp16(scale_bits).to_f32();

        let qs_base = blk_start + 4;
        let qh_base = blk_start + 68;

        // IQ6_S: 6-bit quantization (6 lower bits + 2 upper bits)
        for i in 0..256 {
            let q_low = x[qs_base + i % 32] & 0x3F;
            let qh_byte = qh_base + (i / 4);
            let qh_bit = (i % 4) * 2;
            let q_high = ((x[qh_byte] >> qh_bit) & 0x03) as u8;
            let combined = (q_low | (q_high << 6)) as i8 as i32 - 32;
            result += scale * combined as f32 * y[block * IQ6_S_N + i];
        }
    }
    result
}

/// Scalar vec_dot for MXFP4 quantized data with f32
///
/// MXFP4 block format (per 64 elements):
/// - bytes 0-1: d (u16) - main scale (E4M3 encoded)
/// - bytes 2-3: e (u16) - exponent scale (E4M3 encoded)
/// - bytes 4-35: qs (32 bytes) - 4-bit quantized values (2 per byte, packed)
/// Total: 36 bytes per block
const MXFP4_BLOCK_BYTES: usize = 36;
const MXFP4_N: usize = 64;

pub fn vec_dot_mxfp4_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / MXFP4_BLOCK_BYTES).min(y.len() / MXFP4_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * MXFP4_BLOCK_BYTES;
        let scale_d = crate::Fp16(x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8)).to_f32();
        let scale_e =
            crate::Fp16(x[blk_start + 2] as u16 | ((x[blk_start + 3] as u16) << 8)).to_f32();

        let qs_base = blk_start + 4;

        // MXFP4: 4-bit quantization, 2 values per byte
        for i in 0..MXFP4_N {
            let byte_idx = qs_base + (i / 2);
            let bit_shift = (i % 2) * 4;
            let q_val = ((x[byte_idx] >> bit_shift) & 0x0F) as i8 as i32 - 8;
            result += scale_d * q_val as f32 * y[block * MXFP4_N + i] * scale_e;
        }
    }
    result
}

/// Scalar vec_dot for NVFP4 quantized data with f32
///
/// NVFP4 block format (per 256 elements):
/// - bytes 0-1: d (u16) - main scale (E4M3 encoded)
/// - bytes 2-3: e (u16) - exponent scale (E4M3 encoded)
/// - bytes 4-35: qs (32 bytes) - 4-bit quantized values (2 per byte, packed)
/// Total: 36 bytes per block
const NVFP4_BLOCK_BYTES: usize = 36;
const NVFP4_N: usize = 64;

pub fn vec_dot_nvfp4_f32(x: &[u8], y: &[f32], n: usize) -> f32 {
    let n = n.min(x.len() / NVFP4_BLOCK_BYTES).min(y.len() / NVFP4_N);
    if n == 0 {
        return 0.0;
    }

    let mut result: f32 = 0.0;
    for block in 0..n {
        let blk_start = block * NVFP4_BLOCK_BYTES;
        let scale_d = crate::Fp16(x[blk_start] as u16 | ((x[blk_start + 1] as u16) << 8)).to_f32();
        let scale_e =
            crate::Fp16(x[blk_start + 2] as u16 | ((x[blk_start + 3] as u16) << 8)).to_f32();

        let qs_base = blk_start + 4;

        // NVFP4: 4-bit quantization, 2 values per byte
        for i in 0..256 {
            let byte_idx = qs_base + (i / 2);
            let bit_shift = (i % 2) * 4;
            let q_val = ((x[byte_idx] >> bit_shift) & 0x0F) as i8 as i32 - 8;
            result += scale_d * q_val as f32 * y[block * NVFP4_N + i] * scale_e;
        }
    }
    result
}
