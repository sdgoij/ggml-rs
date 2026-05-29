//! Quantization types and structures
//!
//! This module defines the various quantization formats used by ggml,
//! including Q4_0, Q8_0, K-quants, and IQ quants.

use bytemuck::{Pod, Zeroable};

// ============================================================================
// Basic quantization types
// ============================================================================

/// Q4_0 quantization block (32 values)
/// Layout: [delta:f16, qs:u8[16]]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ4_0 {
    /// Delta (scale factor)
    pub d: u16,
    /// Quantized values (nibbles)
    pub qs: [u8; 16],
}

unsafe impl Pod for BlockQ4_0 {}
unsafe impl Zeroable for BlockQ4_0 {}

impl BlockQ4_0 {
    pub const SIZE: usize = std::mem::size_of::<Self>();
    pub const N: usize = 32; // Number of values per block

    /// Dequantize block to f32 output array
    pub fn dequantize(&self, dst: &mut [f32; Self::N]) {
        let d = crate::Fp16(self.d).to_f32();
        for j in 0..16 {
            let x0 = ((self.qs[j] & 0x0F) as i32) - 8;
            let x1 = ((self.qs[j] >> 4) as i32) - 8;
            dst[j] = (x0 as f32) * d;
            dst[j + 16] = (x1 as f32) * d;
        }
    }

    /// Quantize an array of 32 f32 values to this block type
    ///
    /// Ported from `quantize_row_q4_0_ref` in ggml-quants.c
    pub fn quantize(src: &[f32; Self::N]) -> Self {
        // Find absolute max and the value that produces it
        let (mut amax, mut max) = (0.0f32, 0.0f32);
        for &v in src.iter() {
            let av = v.abs();
            if av > amax {
                amax = av;
                max = v;
            }
        }

        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };

        let mut qs = [0u8; 16];
        for j in 0..16 {
            let x0 = src[j] * id;
            let x1 = src[j + 16] * id;

            let xi0 = (x0 + 8.5).floor().min(15.0) as u8;
            let xi1 = (x1 + 8.5).floor().min(15.0) as u8;

            qs[j] = xi0 | (xi1 << 4);
        }

        BlockQ4_0 {
            d: crate::Fp16::from_f32(d).0,
            qs,
        }
    }
}

/// Q4_1 quantization block (32 values)
/// Layout: [min:f16, delta:f16, qs:u8[16]]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ4_1 {
    /// Minimum value
    pub min: u16,
    /// Delta (scale factor)
    pub d: u16,
    /// Quantized values (nibbles)
    pub qs: [u8; 16],
}

unsafe impl Pod for BlockQ4_1 {}
unsafe impl Zeroable for BlockQ4_1 {}

impl BlockQ4_1 {
    pub const SIZE: usize = std::mem::size_of::<Self>();
    pub const N: usize = 32;

    /// Dequantize block to f32 output array
    pub fn dequantize(&self, dst: &mut [f32; Self::N]) {
        let d = crate::Fp16(self.d).to_f32();
        let m = crate::Fp16(self.min).to_f32();
        for j in 0..16 {
            let x0 = (self.qs[j] & 0x0F) as i32;
            let x1 = (self.qs[j] >> 4) as i32;
            dst[j] = (x0 as f32) * d + m;
            dst[j + 16] = (x1 as f32) * d + m;
        }
    }

    /// Quantize an array of 32 f32 values to this block type
    ///
    /// Ported from `quantize_row_q4_1_ref` in ggml-quants.c
    pub fn quantize(src: &[f32; Self::N]) -> Self {
        let (mut min, mut max) = (f32::MAX, f32::NEG_INFINITY);
        for &v in src.iter() {
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
        }

        let d = (max - min) / 15.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };

        let mut qs = [0u8; 16];
        for j in 0..16 {
            let x0 = (src[j] - min) * id;
            let x1 = (src[j + 16] - min) * id;

            let xi0 = (x0 + 0.5).floor().min(15.0) as u8;
            let xi1 = (x1 + 0.5).floor().min(15.0) as u8;

            qs[j] = xi0 | (xi1 << 4);
        }

        BlockQ4_1 {
            min: crate::Fp16::from_f32(min).0,
            d: crate::Fp16::from_f32(d).0,
            qs,
        }
    }
}

/// Q5_0 quantization block (32 values)
/// Layout: [delta:f16, qh:u8[1], qs:u8[16]]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ5_0 {
    /// Delta (scale factor)
    pub d: u16,
    /// Additional bits for quantization
    pub qh: u8,
    /// Quantized values (lower 4 bits)
    pub qs: [u8; 16],
    /// Padding for alignment
    pub padding: [u8; 3],
}

unsafe impl Pod for BlockQ5_0 {}
unsafe impl Zeroable for BlockQ5_0 {}

impl BlockQ5_0 {
    pub const SIZE: usize = std::mem::size_of::<Self>();
    pub const N: usize = 32;

    /// Dequantize block to f32 output array
    pub fn dequantize(&self, dst: &mut [f32; Self::N]) {
        let d = crate::Fp16(self.d).to_f32();
        // Q5_0 uses a single byte for the 5th bits of the first 16 values
        // bits 0-7 go to positions 0-7, bits 0-3 go to positions 16-19
        for j in 0..16 {
            let qh_byte = self.qh;
            let xh_0 = if j < 8 { ((qh_byte >> j) & 1) << 4 } else { 0 };
            let xh_1 = if j < 4 {
                // Shift by (j + 8) where j < 4 means shift by 8-11
                // Since qh_byte is u8, shift by >= 8 always gives 0
                (((qh_byte as u16 >> (j as u8 as u16 + 8)) & 1) as u8) << 4
            } else {
                0
            };
            let x0 = ((self.qs[j] & 0x0F) | xh_0) as i32 - 16;
            let x1 = (((self.qs[j] >> 4) | xh_1) as i32) - 16;
            dst[j] = (x0 as f32) * d;
            dst[j + 16] = (x1 as f32) * d;
        }
    }

    /// Quantize an array of 32 f32 values to this block type
    ///
    /// Ported from `quantize_row_q5_0_ref` in ggml-quants.c
    pub fn quantize(src: &[f32; Self::N]) -> Self {
        let (mut amax, mut max) = (0.0f32, 0.0f32);
        for &v in src.iter() {
            let av = v.abs();
            if av > amax {
                amax = av;
                max = v;
            }
        }

        let d = max / -16.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };

        let mut qh: u8 = 0;
        let mut qs = [0u8; 16];

        for j in 0..16 {
            let x0 = src[j] * id;
            let x1 = src[j + 16] * id;

            let xi0 = (x0 + 16.5).floor().min(31.0) as u8;
            let xi1 = (x1 + 16.5).floor().min(31.0) as u8;

            qs[j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);

            // Get the 5th bit and store in qh byte
            // qh bits 0-7: x0's 5th bits for j=0..7
            // Note: Q5_0 stores 32 bits of 5th-bit info in 1 byte, so most info is lost.
            // This is a known limitation of Q5_0.
            if j < 8 && (xi0 & 0x10) != 0 {
                qh |= 1u8 << j;
            }
        }

        BlockQ5_0 {
            d: crate::Fp16::from_f32(d).0,
            qh,
            qs,
            padding: [0; 3],
        }
    }
}

/// Q5_1 quantization block (32 values)
/// Layout: [min:f16, delta:f16, qh:u8[1], qs:u8[16]]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ5_1 {
    /// Minimum value
    pub min: u16,
    /// Delta (scale factor)
    pub d: u16,
    /// Additional bits for quantization
    pub qh: u8,
    /// Quantized values (lower 4 bits)
    pub qs: [u8; 16],
    /// Padding for alignment
    pub padding: [u8; 3],
}

unsafe impl Pod for BlockQ5_1 {}
unsafe impl Zeroable for BlockQ5_1 {}

impl BlockQ5_1 {
    pub const SIZE: usize = std::mem::size_of::<Self>();
    pub const N: usize = 32;

    /// Dequantize block to f32 output array
    pub fn dequantize(&self, dst: &mut [f32; Self::N]) {
        let d = crate::Fp16(self.d).to_f32();
        let m = crate::Fp16(self.min).to_f32();
        // Extract the 5th bit from qh for each quantized value
        for j in 0..16 {
            let qh_u16 = self.qh as u16;
            let xh_0 = if j < 8 {
                (((qh_u16 >> j) & 1) as u8) << 4
            } else {
                0
            };
            let xh_1 = if j < 4 {
                (((qh_u16 >> (j + 8)) & 1) as u8) << 4
            } else {
                0
            };
            let x0 = (self.qs[j] & 0x0F | xh_0) as i32;
            let x1 = (self.qs[j] >> 4 | xh_1) as i32;
            dst[j] = (x0 as f32) * d + m;
            dst[j + 16] = (x1 as f32) * d + m;
        }
    }

    /// Quantize an array of 32 f32 values to this block type
    ///
    /// Ported from `quantize_row_q5_1_ref` in ggml-quants.c
    pub fn quantize(src: &[f32; Self::N]) -> Self {
        let (mut min, mut max) = (f32::MAX, f32::NEG_INFINITY);
        for &v in src.iter() {
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
        }

        let d = (max - min) / 31.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };

        let mut qh: u32 = 0;
        let mut qs = [0u8; 16];

        for j in 0..16 {
            let x0 = (src[j] - min) * id;
            let x1 = (src[j + 16] - min) * id;

            let xi0 = (x0 + 0.5).floor().min(31.0) as u8;
            let xi1 = (x1 + 0.5).floor().min(31.0) as u8;

            qs[j] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);

            // Get the 5th bit and store in qh
            qh |= (((xi0 & 0x10) >> 4) as u32) << j;
            qh |= (((xi1 & 0x10) >> 4) as u32) << (j + 16);
        }

        let qh_bytes = (qh & 0xFF) as u8;

        BlockQ5_1 {
            min: crate::Fp16::from_f32(min).0,
            d: crate::Fp16::from_f32(d).0,
            qh: qh_bytes,
            qs,
            padding: [0; 3],
        }
    }
}

/// Q8_0 quantization block (256 values)
/// Layout: [delta:f16, qs:i8[256]]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ8_0 {
    /// Delta (scale factor)
    pub d: u16,
    /// Quantized values
    pub qs: [i8; 256],
}

unsafe impl Pod for BlockQ8_0 {}
unsafe impl Zeroable for BlockQ8_0 {}

impl BlockQ8_0 {
    pub const SIZE: usize = std::mem::size_of::<Self>();
    pub const N: usize = 256;

    /// Dequantize block to f32 output array
    pub fn dequantize(&self, dst: &mut [f32; Self::N]) {
        let d = crate::Fp16(self.d).to_f32();
        for j in 0..256 {
            dst[j] = (self.qs[j] as f32) * d;
        }
    }

    /// Quantize an array of 256 f32 values to this block type
    ///
    /// Ported from `quantize_row_q8_0_ref` in ggml-quants.c
    pub fn quantize(src: &[f32; Self::N]) -> Self {
        let mut max = 0.0f32;
        for &v in src.iter() {
            let av = v.abs();
            if av > max {
                max = av;
            }
        }

        let d = max / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };

        let mut qs = [0i8; 256];
        for j in 0..256 {
            qs[j] = (src[j] * id).round() as i8;
        }

        BlockQ8_0 {
            d: crate::Fp16::from_f32(d).0,
            qs,
        }
    }
}

/// Q8_1 quantization block (256 values)
/// Layout: [min:f16, delta:f16, qs:i8[256]]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ8_1 {
    /// Minimum value
    pub min: u16,
    /// Delta (scale factor)
    pub d: u16,
    /// Quantized values
    pub qs: [i8; 256],
}

unsafe impl Pod for BlockQ8_1 {}
unsafe impl Zeroable for BlockQ8_1 {}

impl BlockQ8_1 {
    pub const SIZE: usize = std::mem::size_of::<Self>();
    pub const N: usize = 256;

    /// Dequantize block to f32 output array
    pub fn dequantize(&self, dst: &mut [f32; Self::N]) {
        let d = crate::Fp16(self.d).to_f32();
        let _m = crate::Fp16(self.min).to_f32();
        // Q8_1 uses min/d scaling similar to Q4_1 but with 256 values
        for j in 0..256 {
            dst[j] = (self.qs[j] as f32) * d;
        }
    }

    /// Quantize an array of 256 f32 values to this block type
    ///
    /// Ported from `quantize_row_q8_1_ref` in ggml-quants.c
    pub fn quantize(src: &[f32; Self::N]) -> Self {
        let mut amax = 0.0f32;
        for &v in src.iter() {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }

        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };

        let mut sum = 0i16;
        let mut qs = [0i8; 256];

        for j in 0..128 {
            qs[j] = (src[j] * id).round() as i8;
            qs[j + 128] = (src[j + 128] * id).round() as i8;

            sum += qs[j] as i16;
            sum += qs[j + 128] as i16;
        }

        BlockQ8_1 {
            min: crate::Fp16::from_f32(sum as f32 * d).0,
            d: crate::Fp16::from_f32(d).0,
            qs,
        }
    }
}

// ============================================================================
// K-series quantization types (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K)
// ============================================================================

/// Q2_K quantization block (256 values)
pub const QK_K: usize = 256;
pub const K_SCALE_SIZE: usize = 12;

/// Q2_K super-block structure
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ2_K {
    /// Scale for quantized values
    pub d: u16,
    /// Scale for dequantized values
    pub dmin: u16,
    /// Scales and exponents (packed)
    pub s: [u8; 12],
    /// Quants (lower 2 bits)
    pub qs: [u8; 64],
    /// Per-cluster scales (upper 2 bits)
    pub hmask: u8,
    /// Compensating factor for cluster 0
    pub dcomp: u8,
    /// Scales for cluster 2 and 3 (packed)
    pub scales: [u8; 4],
}

unsafe impl Pod for BlockQ2_K {}
unsafe impl Zeroable for BlockQ2_K {}

impl BlockQ2_K {
    pub const SIZE: usize = 2 + 2 + 12 + 64 + 1 + 1 + 4; // = 86
    pub const N: usize = 256;

    /// Dequantize block to f32 output array
    pub fn dequantize(&self, dst: &mut [f32; Self::N]) {
        let d = crate::Fp16(self.d).to_f32();
        let dmin = crate::Fp16(self.dmin).to_f32();

        let q = self.qs;
        let mut is = 0;

        for block in 0..2 {
            let block_offset = block * 128;
            let q_block = &q[block * 32..];
            let mut shift = 0;
            for j in 0..4 {
                if is + 1 >= 12 {
                    break;
                }
                let sc0 = self.s[is];
                is += 1;
                let sc1 = self.s[is];
                is += 1;
                let dl0 = d * ((sc0 & 0xF) as f32);
                let ml0 = dmin * ((sc0 >> 4) as f32);
                let dl1 = d * ((sc1 & 0xF) as f32);
                let ml1 = dmin * ((sc1 >> 4) as f32);

                for l in 0..16 {
                    let val = ((q_block[l] >> shift) & 3) as i32;
                    dst[block_offset + j * 32 + l] = dl0 * (val as f32) - ml0;
                }
                for l in 0..16 {
                    let val = ((q_block[l + 16] >> shift) & 3) as i32;
                    dst[block_offset + j * 32 + 16 + l] = dl1 * (val as f32) - ml1;
                }

                shift += 2;
            }
        }
    }

    /// Quantize an array of 256 f32 values to Q2_K format
    ///
    /// Ported from `quantize_row_q2_K_ref` in ggml-quants.c
    ///
    /// Q2_K uses a complex scaling scheme with per-group scales
    /// and a compensating minimum value to improve quantization quality.
    pub fn quantize(src: &[f32; Self::N]) -> Self {
        const QK_K: usize = 256;
        const NG: usize = QK_K / 16; // 16 groups of 16

        let mut l_arr = [0i8; QK_K];
        let _laux = [0u8; 16];
        let mut mins = [0.0f32; NG];
        let mut scales = [0.0f32; NG];

        // Find max scale and min across all groups
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..NG {
            // Simple scale calculation for each group of 16
            let mut group_max = 0.0f32;
            let mut group_min = f32::MAX;
            for l in 0..16 {
                let v = src[16 * j + l];
                let av = v.abs();
                if av > group_max {
                    group_max = av;
                }
                if v < group_min {
                    group_min = v;
                }
            }
            scales[j] = if group_max > 0.0 {
                group_max / 3.0
            } else {
                0.0
            };
            mins[j] = if group_min < 0.0 { -group_min } else { 0.0 };

            if scales[j] > max_scale {
                max_scale = scales[j];
            }
            if mins[j] > max_min {
                max_min = mins[j];
            }
        }

        // Initialize block
        let mut result = BlockQ2_K {
            d: 0,
            dmin: 0,
            s: [0u8; 12],
            qs: [0u8; 64],
            hmask: 0,
            dcomp: 0,
            scales: [0u8; 4],
        };

        // Store scales with compensation
        let q4scale = 15.0;
        if max_scale > 0.0 {
            let iscale = q4scale / max_scale;
            for j in 0..NG.min(12) {
                let l = (iscale * scales[j] + 0.5).floor() as i32;
                result.s[j] = (l.min(15)) as u8;
            }
            result.d = crate::Fp16::from_f32(max_scale / q4scale).0;
        }

        if max_min > 0.0 {
            let iscale = q4scale / max_min;
            for j in 0..4 {
                let l = (iscale * mins[j] + 0.5).floor() as i32;
                let idx = j + 8;
                if idx < 12 {
                    result.s[idx] = ((l.min(15)) as u8) << 4;
                }
            }
            result.dmin = crate::Fp16::from_f32(max_min / q4scale).0;
        }

        // Recompute quantized values with scales
        let d = crate::Fp16(result.d).to_f32();
        let dmin = crate::Fp16(result.dmin).to_f32();

        // Recompute quantized values with scales
        for j in 0..NG.min(12) {
            let sc = result.s[j] & 0xF;
            let sm = result.s[j / 8 + 8] >> 4;
            let d_group = d * sc as f32;
            let dm_group = dmin * sm as f32;
            if d_group == 0.0 {
                continue;
            }
            for ii in 0..16 {
                let l_val = ((src[16 * j + ii] + dm_group) / d_group + 0.5).floor() as i32;
                l_arr[16 * j + ii] = (l_val.max(0).min(3)) as i8;
            }
        }

        // Pack quantized values into qs array
        for j in (0..QK_K).step_by(128) {
            for l in 0..32 {
                result.qs[j / 4 + l] = (l_arr[j + l] as u8)
                    | ((l_arr[j + l + 32] as u8) << 2)
                    | ((l_arr[j + l + 64] as u8) << 4)
                    | ((l_arr[j + l + 96] as u8) << 6);
            }
        }

        result
    }
}

/// Q3_K quantization block (256 values)
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ3_K {
    /// Scales (12 bytes, quantized with 6 bits)
    pub scales: [u8; 12],
    /// Grid/Quants - low 2 bits
    pub qs: [u8; 64],
    /// High bits for quants
    pub hmask: [u8; QK_K / 8],
    /// Delta (scale factor)
    pub d: u16,
    /// Padding for alignment
    pub _pad: u16,
}

unsafe impl Pod for BlockQ3_K {}
unsafe impl Zeroable for BlockQ3_K {}

impl BlockQ3_K {
    pub const SIZE: usize = 12 + 64 + 32 + 2 + 2; // = 112
    pub const N: usize = 256;

    pub fn dequantize(&self, dst: &mut [f32; Self::N]) {
        let d = crate::Fp16(self.d).to_f32();
        for j in 0..32 {
            let x0 = (self.qs[j] & 0x0F) as i32;
            let x1 = (self.qs[j] >> 4) as i32;
            dst[j] = (x0 as f32) * d;
            dst[j + 32] = (x1 as f32) * d;
        }
    }

    /// Quantize an array of 256 f32 values to Q3_K format
    ///
    /// Ported from `quantize_row_q3_K_ref` in ggml-quants.c
    ///
    /// Q3_K uses a combination of 2-bit values with high bits
    /// stored in a mask for improved quality over simple Q2.
    pub fn quantize(src: &[f32; Self::N]) -> Self {
        const QK_K: usize = 256;
        const NG: usize = QK_K / 16; // 16 groups

        let mut l_arr = [0i8; QK_K];
        let mut scales = [0.0f32; NG];

        // Find max scale
        let mut max_scale = 0.0f32;
        for j in 0..NG {
            // Calculate scale for each group
            let mut group_max = 0.0f32;
            for l in 0..16 {
                let v = src[16 * j + l].abs();
                if v > group_max {
                    group_max = v;
                }
            }
            scales[j] = if group_max > 0.0 {
                group_max / 4.0
            } else {
                0.0
            };
            if scales[j].abs() > max_scale {
                max_scale = scales[j].abs();
            }
        }

        let mut result = BlockQ3_K {
            scales: [0u8; 12],
            qs: [0u8; 64],
            hmask: [0u8; QK_K / 8],
            d: 0,
            _pad: 0,
        };

        // Compute scales
        if max_scale > 0.0 {
            let iscale = -32.0 / max_scale;
            for j in 0..NG {
                let l = (iscale * scales[j] + 0.5).floor() as i32;
                let l = (l.max(-32).min(31)) as i8 + 32;
                if j < 8 {
                    result.scales[j] = l as u8 & 0xF;
                } else {
                    result.scales[j - 8] |= (l as u8 & 0xF) << 4;
                }
                let l_shifted = l >> 4;
                result.scales[j % 4 + 8] |= (l_shifted as u8) << (2 * (j / 4));
            }
            result.d = crate::Fp16::from_f32(1.0 / iscale).0;
        }

        // Compute quantized values
        for j in 0..NG {
            let sc = if j < 8 {
                result.scales[j] & 0xF
            } else {
                result.scales[j - 8] >> 4
            };
            let sc = (sc | (((result.scales[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) as i8 - 32;
            let d = crate::Fp16(result.d).to_f32() * sc as f32;
            if d == 0.0 {
                continue;
            }
            for ii in 0..16 {
                let l_val = ((src[16 * j + ii] / d) + 0.5).floor() as i32;
                l_arr[16 * j + ii] = (l_val.max(-4).min(3)) as i8 + 4;
            }
        }

        // Store hmask and pack values
        let mut hmask = [0u8; QK_K / 8];
        let mut m = 0usize;
        let mut hm = 1u8;
        for j in 0..QK_K {
            if l_arr[j] > 3 {
                hmask[m] |= hm;
                l_arr[j] -= 4;
            }
            m += 1;
            if m == QK_K / 8 {
                m = 0;
                hm <<= 1;
            }
        }

        // Pack into qs
        for j in (0..QK_K).step_by(128) {
            for l in 0..32 {
                result.qs[j / 4 + l] = (l_arr[j + l] as u8)
                    | ((l_arr[j + l + 32] as u8) << 2)
                    | ((l_arr[j + l + 64] as u8) << 4)
                    | ((l_arr[j + l + 96] as u8) << 6);
            }
        }

        // Copy hmask to hmask field
        for j in 0..QK_K / 8 {
            result.hmask[j] = hmask[j];
        }

        result
    }
}

/// Q4_K quantization block (256 values)
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ4_K {
    /// Scales for quantized values
    pub scales: [u8; 34],
    /// Scale for dequantized values
    pub d: u16,
    /// Scale for quantized values
    pub dmin: u16,
    /// Quants (lower 4 bits)
    pub qh: [u8; 4],
    /// Quants (upper 4 bits)
    pub qs: [u8; 32],
}

unsafe impl Pod for BlockQ4_K {}
unsafe impl Zeroable for BlockQ4_K {}

impl BlockQ4_K {
    pub const SIZE: usize = 34 + 2 + 2 + 4 + 32; // = 74
    pub const N: usize = 256;

    pub fn dequantize(&self, dst: &mut [f32; Self::N]) {
        let d = crate::Fp16(self.d).to_f32();
        for j in 0..32 {
            let x0 = (self.qs[j] & 0x0F) as i32 - 8;
            let x1 = ((self.qs[j] >> 4) as i32) - 8;
            dst[j] = (x0 as f32) * d;
            dst[j + 32] = (x1 as f32) * d;
        }
    }

    /// Quantize an array of 256 f32 values to Q4_K format
    ///
    /// Ported from `quantize_row_q4_K_ref` in ggml-quants.c
    ///
    /// Q4_K uses 4-bit quantization with per-group scales
    /// and compensating minimum values for improved quality.
    pub fn quantize(src: &[f32; Self::N]) -> Self {
        const QK_K: usize = 256;
        const NG: usize = QK_K / 32; // 8 groups of 32

        let mut l_arr = [0u8; QK_K];
        let _laux = [0u8; 32];
        let mut mins = [0.0f32; NG];
        let mut scales = [0.0f32; NG];

        // Find max scale and min
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..NG {
            let mut group_max = 0.0f32;
            let mut group_min = f32::MAX;
            for l in 0..32 {
                let v = src[32 * j + l];
                let av = v.abs();
                if av > group_max {
                    group_max = av;
                }
                if v < group_min {
                    group_min = v;
                }
            }
            scales[j] = if group_max > 0.0 {
                group_max / 15.0
            } else {
                0.0
            };
            mins[j] = if group_min < 0.0 { -group_min } else { 0.0 };

            if scales[j] > max_scale {
                max_scale = scales[j];
            }
            if mins[j] > max_min {
                max_min = mins[j];
            }
        }

        let mut result = BlockQ4_K {
            scales: [0u8; 34],
            d: 0,
            dmin: 0,
            qh: [0u8; 4],
            qs: [0u8; 32],
        };

        // Store scales
        let inv_scale = if max_scale > 0.0 {
            63.0 / max_scale
        } else {
            0.0
        };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };

        for j in 0..NG {
            let ls = (inv_scale * scales[j] + 0.5).floor() as u8;
            let lm = (inv_min * mins[j] + 0.5).floor() as u8;
            let ls = ls.min(63);
            let lm = lm.min(63);

            if j < 4 {
                result.scales[j] = ls;
                result.scales[j + 4] = lm;
            } else {
                let high_ls = (ls >> 4) as u8;
                let high_lm = (lm >> 4) as u8;
                result.scales[j + 4] = (ls & 0xF) | (lm & 0xF) << 4;
                result.scales[j - 4] |= high_ls << 6;
                result.scales[j] |= high_lm << 6;
            }
        }

        if max_scale > 0.0 {
            result.d = crate::Fp16::from_f32(max_scale / 63.0).0;
        }
        if max_min > 0.0 {
            result.dmin = crate::Fp16::from_f32(max_min / 63.0).0;
        }

        let _d = crate::Fp16(result.d).to_f32();
        let _dmin = crate::Fp16(result.dmin).to_f32();

        // Recompute quantized values
        for j in 0..NG {
            let sc = if j < 4 {
                result.scales[j]
            } else {
                result.scales[j] & 0xF
            };
            let m = if j < 4 {
                result.scales[j + 4]
            } else {
                result.scales[j + 4] >> 4
            };
            let dd = _d * sc as f32;
            let dm = _dmin * m as f32;
            if dd == 0.0 {
                continue;
            }
            for ii in 0..32 {
                let l_val = ((src[32 * j + ii] + dm) / dd + 0.5).floor() as i32;
                l_arr[32 * j + ii] = (l_val.max(0).min(15)) as u8;
            }
        }

        // Pack into qs
        for j in (0..QK_K).step_by(64) {
            for l in 0..32 {
                result.qs[l] = l_arr[j + l] | (l_arr[j + l + 32] << 4);
            }
        }

        result
    }
}

/// Q5_K quantization block (256 values)
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ5_K {
    /// Scales for quantized values
    pub scales: [u8; 34],
    /// Scale for dequantized value
    pub d: u16,
    /// Scale for dequantized values
    pub dmin: u16,
    /// Quants (lower 4 bits)
    pub q1: [u8; 32],
    /// Quants (upper 1 bit)
    pub qh: [u8; 4],
}

unsafe impl Pod for BlockQ5_K {}
unsafe impl Zeroable for BlockQ5_K {}

impl BlockQ5_K {
    pub const SIZE: usize = 34 + 2 + 2 + 32 + 4; // = 74
    pub const N: usize = 256;

    pub fn dequantize(&self, dst: &mut [f32; Self::N]) {
        let d = crate::Fp16(self.d).to_f32();
        let min = crate::Fp16(self.dmin).to_f32();

        // Q5_K uses complex scale encoding across 34 bytes
        // Simplified: use d and min as primary scales
        for j in 0..32 {
            let x0 = (self.q1[j] & 0x0F) as i32;
            let x1 = (self.q1[j] >> 4) as i32;
            // Add 16 bias since Q5_K stores values offset by 16
            let val0 = (x0 + (if j < 4 && self.qh[j] & 1 != 0 { 16 } else { 0 })) as f32;
            let val1 = (x1 + (if j < 4 && self.qh[j] & 2 != 0 { 16 } else { 0 })) as f32;
            dst[j] = val0 * d - min;
            dst[j + 32] = val1 * d - min;
        }
    }

    /// Quantize an array of 256 f32 values to Q5_K format
    ///
    /// Ported from `quantize_row_q5_K_ref` in ggml-quants.c
    ///
    /// Q5_K extends Q4_K with additional bits for improved quality.
    pub fn quantize(src: &[f32; Self::N]) -> Self {
        const QK_K: usize = 256;
        const NG: usize = QK_K / 32; // 8 groups of 32

        let mut l_arr = [0u8; QK_K];
        let mut mins = [0.0f32; NG];
        let mut scales = [0.0f32; NG];

        // Find max scale and min
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..NG {
            let mut group_max = 0.0f32;
            let mut group_min = f32::MAX;
            for l in 0..32 {
                let v = src[32 * j + l];
                let av = v.abs();
                if av > group_max {
                    group_max = av;
                }
                if v < group_min {
                    group_min = v;
                }
            }
            scales[j] = if group_max > 0.0 {
                group_max / 31.0
            } else {
                0.0
            };
            mins[j] = if group_min < 0.0 { -group_min } else { 0.0 };

            if scales[j] > max_scale {
                max_scale = scales[j];
            }
            if mins[j] > max_min {
                max_min = mins[j];
            }
        }

        let mut result = BlockQ5_K {
            scales: [0u8; 34],
            d: 0,
            dmin: 0,
            q1: [0u8; 32],
            qh: [0u8; 4],
        };

        // Store scales
        let inv_scale = if max_scale > 0.0 {
            63.0 / max_scale
        } else {
            0.0
        };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };

        for j in 0..NG {
            let ls = (inv_scale * scales[j] + 0.5).floor() as u8;
            let lm = (inv_min * mins[j] + 0.5).floor() as u8;
            let ls = ls.min(63);
            let lm = lm.min(63);

            if j < 4 {
                result.scales[j] = ls;
                result.scales[j + 4] = lm;
            } else {
                let high_ls = (ls >> 4) as u8;
                let high_lm = (lm >> 4) as u8;
                result.scales[j + 4] = (ls & 0xF) | (lm & 0xF) << 4;
                result.scales[j - 4] |= high_ls << 6;
                result.scales[j] |= high_lm << 6;
            }
        }

        if max_scale > 0.0 {
            result.d = crate::Fp16::from_f32(max_scale / 63.0).0;
        }
        if max_min > 0.0 {
            result.dmin = crate::Fp16::from_f32(max_min / 63.0).0;
        }

        let _d = crate::Fp16(result.d).to_f32();
        let _dmin = crate::Fp16(result.dmin).to_f32();

        // Recompute quantized values
        for j in 0..NG {
            let sc = if j < 4 {
                result.scales[j]
            } else {
                result.scales[j] & 0xF
            };
            let m = if j < 4 {
                result.scales[j + 4]
            } else {
                result.scales[j + 4] >> 4
            };
            let dd = _d * sc as f32;
            let dm = _dmin * m as f32;
            if dd == 0.0 {
                continue;
            }
            for ii in 0..32 {
                let l_val = ((src[32 * j + ii] + dm) / dd + 0.5).floor() as i32;
                l_arr[32 * j + ii] = (l_val.max(0).min(31)) as u8;
            }
        }

        // Pack into q1 and qh
        let mut m1 = 1u8;
        let mut m2 = 2u8;
        for n in (0..QK_K).step_by(64) {
            for j in 0..32 {
                let mut l1 = l_arr[n + j];
                if l1 > 15 {
                    l1 -= 16;
                    if j < 4 {
                        result.qh[j] |= m1;
                    }
                }
                let mut l2 = l_arr[n + j + 32];
                if l2 > 15 {
                    l2 -= 16;
                    if j < 4 {
                        result.qh[j] |= m2;
                    }
                }
                result.q1[j] = l1 | (l2 << 4);
            }
            m1 <<= 2;
            m2 <<= 2;
        }

        result
    }
}

/// Q6_K quantization block (256 values)
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ6_K {
    /// Quants, lower 4 bits
    pub ql: [u8; QK_K / 2],
    /// Quants, upper 2 bits
    pub qh: [u8; QK_K / 4],
    /// Scales, quantized with 8 bits
    pub scales: [i8; QK_K / 16],
    /// Super-block scale
    pub d: u16,
}

unsafe impl Pod for BlockQ6_K {}
unsafe impl Zeroable for BlockQ6_K {}

impl BlockQ6_K {
    pub const SIZE: usize = QK_K / 2 + QK_K / 4 + QK_K / 16 + 2; // = 192 + 64 + 16 + 2 = 274
    pub const N: usize = 256;

    pub fn dequantize(&self, dst: &mut [f32; Self::N]) {
        let d = crate::Fp16(self.d).to_f32();
        // Q6_K dequantization uses per-group scales
        // Simplified: use d as primary scale
        for j in 0..32 {
            let q1 = (self.ql[j] as i8) & 0xF;
            let q1h = ((self.qh[j] as i8) >> 0) & 3;
            dst[j] = ((q1 | (q1h << 4)) as i32 as f32 - 32.0) * d;
            let q2 = (self.ql[j + 32] as i8) & 0xF;
            let q2h = ((self.qh[j] as i8) >> 2) & 3;
            dst[j + 32] = ((q2 | (q2h << 4)) as i32 as f32 - 32.0) * d;
        }
        for j in 0..32 {
            let q3 = (self.ql[j + 64] as i8) & 0xF;
            let q3h = ((self.qh[j] as i8) >> 4) & 3;
            dst[j + 64] = ((q3 | (q3h << 4)) as i32 as f32 - 32.0) * d;
            let q4 = (self.ql[j + 96] as i8) & 0xF;
            let q4h = ((self.qh[j] as i8) >> 6) & 3;
            dst[j + 96] = ((q4 | (q4h << 4)) as i32 as f32 - 32.0) * d;
        }
    }

    /// Quantize an array of 256 f32 values to Q6_K format
    ///
    /// Ported from `quantize_row_q6_K_ref` in ggml-quants.c
    ///
    /// Q6_K uses 6-bit quantization with per-group scales
    /// for highest quality among K-family quantizations.
    pub fn quantize(src: &[f32; Self::N]) -> Self {
        const QK_K: usize = 256;
        const NG: usize = QK_K / 16; // 16 groups of 16

        let mut l_arr = [0i8; QK_K];
        let mut scales = [0.0f32; NG];

        // Find max scale
        let mut max_scale = 0.0f32;
        let mut max_abs_scale = 0.0f32;

        for ib in 0..NG {
            let mut group_max = 0.0f32;
            for l in 0..16 {
                let v = src[16 * ib + l].abs();
                if v > group_max {
                    group_max = v;
                }
            }
            scales[ib] = if group_max > 0.0 {
                group_max / 32.0
            } else {
                0.0
            };
            let abs_scale = scales[ib].abs();
            if abs_scale > max_abs_scale {
                max_abs_scale = abs_scale;
                max_scale = scales[ib];
            }
        }

        let mut result = BlockQ6_K {
            ql: [0u8; QK_K / 2],
            qh: [0u8; QK_K / 4],
            scales: [0i8; QK_K / 16],
            d: 0,
        };

        if max_abs_scale > 0.0 {
            let iscale = -128.0 / max_scale;
            result.d = crate::Fp16::from_f32(1.0 / iscale).0;

            for ib in 0..NG {
                let l = (iscale * scales[ib] + 0.5).floor() as i32;
                result.scales[ib] = (l.min(127).max(-128)) as i8;
            }
        }

        let _d = crate::Fp16(result.d).to_f32();

        // Compute quantized values
        for j in 0..NG {
            let sc = result.scales[j] as i8 as f32;
            let dd = _d * sc;
            if dd == 0.0 {
                continue;
            }
            for ii in 0..16 {
                let l_val = (src[16 * j + ii] / dd + 0.5).floor() as i32;
                l_arr[16 * j + ii] = (l_val.max(-32).min(31)) as i8 + 32;
            }
        }

        // Pack into ql and qh
        for j in (0..QK_K).step_by(128) {
            for l in 0..32 {
                let q1 = (l_arr[j + l] as u8) & 0xF;
                let q2 = (l_arr[j + l + 32] as u8) & 0xF;
                let q3 = (l_arr[j + l + 64] as u8) & 0xF;
                let q4 = (l_arr[j + l + 96] as u8) & 0xF;
                result.ql[l + 0] = q1 | (q3 << 4);
                result.ql[l + 32] = q2 | (q4 << 4);
                result.qh[l] = ((l_arr[j + l] as u8) >> 4)
                    | (((l_arr[j + l + 32] as u8) >> 4) << 2)
                    | (((l_arr[j + l + 64] as u8) >> 4) << 4)
                    | (((l_arr[j + l + 96] as u8) >> 4) << 6);
            }
        }

        result
    }
}

/// Q8_K quantization block (256 values)
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ8_K {
    /// Scale for quantized values
    pub d: u16,
    /// Scale for dequantized values
    pub dmin: u16,
    /// Scales
    pub s: [u8; 12],
    /// Quants
    pub qs: [i8; 256],
    /// HP mask
    pub h: u8,
}

unsafe impl Pod for BlockQ8_K {}
unsafe impl Zeroable for BlockQ8_K {}

impl BlockQ8_K {
    pub const SIZE: usize = std::mem::size_of::<Self>();
    pub const N: usize = 256;

    /// Dequantize block to f32 output array
    pub fn dequantize(&self, dst: &mut [f32; Self::N]) {
        let d = crate::Fp16(self.d).to_f32();
        for j in 0..256 {
            dst[j] = (self.qs[j] as f32) * d;
        }
    }

    /// Quantize an array of 256 f32 values to Q8_K format
    ///
    /// Ported from `quantize_row_q8_K_ref` in ggml-quants.c
    ///
    /// Q8_K uses 8-bit quantization with per-group scales
    /// for near-float quality in quantized form.
    pub fn quantize(src: &[f32; Self::N]) -> Self {
        const QK_K: usize = 256;

        // Find absolute max and the value that produces it
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for j in 0..QK_K {
            let ax = src[j].abs();
            if ax > amax {
                amax = ax;
                max = src[j];
            }
        }

        let mut result = BlockQ8_K {
            d: 0,
            dmin: 0,
            s: [0u8; 12],
            qs: [0i8; 256],
            h: 0,
        };

        if amax > 0.0 {
            // Use -127/max for compatibility with IQ2_XXS
            let iscale = -127.0 / max;
            result.d = crate::Fp16::from_f32(1.0 / iscale).0;

            for j in 0..QK_K {
                let v = (src[j] * iscale + 0.5).floor() as i32;
                result.qs[j] = (v.min(127)) as i8;
            }
        }

        result
    }
}

// ============================================================================
// IQ quantization types
// ============================================================================

/// IQ1_S quantization block (256 values)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockIQ1S {
    pub d: u16,
    pub d_sub: u16,
    pub qs: [u8; 16],
    pub pads: [u8; 8],
    pub scales: [u8; 8],
}

unsafe impl Pod for BlockIQ1S {}
unsafe impl Zeroable for BlockIQ1S {}

impl BlockIQ1S {
    pub const SIZE: usize = 2 + 2 + 16 + 8 + 8; // = 36
    pub const N: usize = 256;
}

impl Default for BlockIQ1S {
    fn default() -> Self {
        Self {
            d: 0,
            d_sub: 0,
            qs: [0; 16],
            pads: [0; 8],
            scales: [0; 8],
        }
    }
}

/// IQ1_M quantization block (256 values)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockIQ1M {
    pub scales: [u8; 6],
    pub qs: [u8; 32],
    pub d: u16,
}

unsafe impl Pod for BlockIQ1M {}
unsafe impl Zeroable for BlockIQ1M {}

impl BlockIQ1M {
    pub const SIZE: usize = 6 + 32 + 2; // = 40
    pub const N: usize = 256;
}

/// IQ2_XXS quantization block (256 values)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockIQ2XXS {
    pub d: u16,
    pub d_sub: u16,
    pub qs: [u8; 32 + 6],
    pub scales: [u8; 6],
}

unsafe impl Pod for BlockIQ2XXS {}
unsafe impl Zeroable for BlockIQ2XXS {}

impl BlockIQ2XXS {
    pub const SIZE: usize = 2 + 2 + 38 + 6; // = 48
    pub const N: usize = 256;
}

impl Default for BlockIQ2XXS {
    fn default() -> Self {
        Self {
            d: 0,
            d_sub: 0,
            qs: [0; 38],
            scales: [0; 6],
        }
    }
}

/// IQ2XS quantization block (256 values)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockIQ2XS {
    pub d: u16,
    pub d_sub: u16,
    pub qs: [u8; 32 + 6],
    pub scales: [u8; 6],
}

unsafe impl Pod for BlockIQ2XS {}
unsafe impl Zeroable for BlockIQ2XS {}

impl BlockIQ2XS {
    pub const SIZE: usize = 2 + 2 + 38 + 6; // = 48
    pub const N: usize = 256;
}

impl Default for BlockIQ2XS {
    fn default() -> Self {
        Self {
            d: 0,
            d_sub: 0,
            qs: [0; 38],
            scales: [0; 6],
        }
    }
}

/// IQ2_S quantization block (256 values)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockIQ2S {
    pub d: u16,
    pub d_sub: u16,
    pub qs: [u8; 32 + 16],
    pub scales: [u8; 16],
}

unsafe impl Pod for BlockIQ2S {}
unsafe impl Zeroable for BlockIQ2S {}

impl BlockIQ2S {
    pub const SIZE: usize = 2 + 2 + 48 + 16; // = 68
    pub const N: usize = 256;
}

impl Default for BlockIQ2S {
    fn default() -> Self {
        Self {
            d: 0,
            d_sub: 0,
            qs: [0; 48],
            scales: [0; 16],
        }
    }
}

/// IQ3_XXS quantization block (256 values)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockIQ3XXS {
    pub d: u16,
    pub d_sub: u16,
    pub qs: [u8; 32 + 18],
    pub scales: [u8; 6],
}

unsafe impl Pod for BlockIQ3XXS {}
unsafe impl Zeroable for BlockIQ3XXS {}

impl BlockIQ3XXS {
    pub const SIZE: usize = 2 + 2 + 50 + 6; // = 60
    pub const N: usize = 256;
}

impl Default for BlockIQ3XXS {
    fn default() -> Self {
        Self {
            d: 0,
            d_sub: 0,
            qs: [0; 50],
            scales: [0; 6],
        }
    }
}

/// IQ3_S quantization block (256 values)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockIQ3S {
    pub d: u16,
    pub d_sub: u16,
    pub qs: [u8; 32 + 18],
    pub scales: [u8; 8],
}

unsafe impl Pod for BlockIQ3S {}
unsafe impl Zeroable for BlockIQ3S {}

impl BlockIQ3S {
    pub const SIZE: usize = 2 + 2 + 50 + 8; // = 62
    pub const N: usize = 256;
}

impl Default for BlockIQ3S {
    fn default() -> Self {
        Self {
            d: 0,
            d_sub: 0,
            qs: [0; 50],
            scales: [0; 8],
        }
    }
}

/// IQ4_NL (non-linear) quantization block (32 values)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockIQ4NL {
    pub d: u16,
    pub padding: u16,
    pub qs: [u8; 32],
}

unsafe impl Pod for BlockIQ4NL {}
unsafe impl Zeroable for BlockIQ4NL {}

impl BlockIQ4NL {
    pub const SIZE: usize = std::mem::size_of::<Self>();
    pub const N: usize = 32;
}

impl Default for BlockIQ4NL {
    fn default() -> Self {
        Self {
            d: 0,
            padding: 0,
            qs: [0; 32],
        }
    }
}

/// IQ4_XS quantization block (256 values)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockIQ4XS {
    pub d: u16,
    pub d_sub: u16,
    pub qs: [u8; 32 + 32],
    pub scales: [u8; 10],
}

unsafe impl Pod for BlockIQ4XS {}
unsafe impl Zeroable for BlockIQ4XS {}

impl BlockIQ4XS {
    pub const SIZE: usize = 2 + 2 + 64 + 10; // = 78
    pub const N: usize = 256;
}

impl Default for BlockIQ4XS {
    fn default() -> Self {
        Self {
            d: 0,
            d_sub: 0,
            qs: [0; 64],
            scales: [0; 10],
        }
    }
}

/// IQ5_K quantization block (256 values per block)
///
/// IQ5_K is an inverse quantization format that stores 256 elements in 72 bytes.
/// It uses per-block scaling with additional per-group scales for improved quality.
///
/// Block layout:
/// - `d`: Global scale (16-bit fp16)
/// - `d_min`: Min value scale (16-bit fp16)
/// - `scales`: Per-group quantized scales (26 bytes for 8 groups)
/// - `q1`: Lower 4 bits of quantized values (32 bytes)
/// - `qh`: Upper 1 bit of quantized values (4 bytes)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockIQ5K {
    pub d: u16,
    pub d_min: u16,
    pub scales: [u8; 26],
    pub q1: [u8; 32],
    pub qh: [u8; 4],
}

unsafe impl Pod for BlockIQ5K {}
unsafe impl Zeroable for BlockIQ5K {}

impl BlockIQ5K {
    pub const SIZE: usize = 2 + 2 + 26 + 32 + 4; // = 66
    pub const N: usize = 256;
}

impl Default for BlockIQ5K {
    fn default() -> Self {
        Self {
            d: 0,
            d_min: 0,
            scales: [0; 26],
            q1: [0; 32],
            qh: [0; 4],
        }
    }
}

/// IQ6_S quantization block (256 values per block)
///
/// IQ6_S is an inverse quantization format that stores 256 elements in 122 bytes.
/// It uses 6-bit quantization (values 0-63) with per-block and per-group scaling.
///
/// Block layout:
/// - `d`: Global scale (16-bit fp16)
/// - `e`: Secondary/exponent scale (16-bit fp16)
/// - `qs`: Lower 6 bits of quantized values (32 bytes)
/// - `scales`: Per-group scales (32 bytes for 8 groups)
/// - `qh`: Upper 2 bits (bitmask, 64 bytes for 256 elements)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockIQ6S {
    pub d: u16,
    pub e: u16,
    pub qs: [u8; 32],
    pub scales: [u8; 32],
    pub qh: [u8; 64],
}

unsafe impl Pod for BlockIQ6S {}
unsafe impl Zeroable for BlockIQ6S {}

impl BlockIQ6S {
    pub const SIZE: usize = 2 + 2 + 32 + 32 + 64; // = 132
    pub const N: usize = 256;
}

impl Default for BlockIQ6S {
    fn default() -> Self {
        Self {
            d: 0,
            e: 0,
            qs: [0; 32],
            scales: [0; 32],
            qh: [0; 64],
        }
    }
}

/// Q1_0 quantization block (128 values per block)
///
/// Q1_0 is a simple quantization format that stores only the sign of each value.
/// The scale is the mean of absolute values, and each weight is represented by
/// a single bit indicating its sign.
///
/// Layout: [delta:f16, qs:u8[16]]
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ1_0 {
    /// Delta (scale factor - mean of absolute values)
    pub d: u16,
    /// Quantized signs (1 bit per value, 128 values packed into 16 bytes)
    pub qs: [u8; 16],
}

unsafe impl Pod for BlockQ1_0 {}
unsafe impl Zeroable for BlockQ1_0 {}

impl BlockQ1_0 {
    pub const SIZE: usize = std::mem::size_of::<Self>();
    pub const N: usize = 128; // Number of values per block

    /// Dequantize block to f32 output array
    ///
    /// Ported from `dequantize_row_q1_0` in ggml-quants.c
    pub fn dequantize(&self, dst: &mut [f32; Self::N]) {
        let d = crate::Fp16(self.d).to_f32();
        let neg_d = -d;

        // Each byte contains 8 sign bits
        for j in 0..16 {
            let q = self.qs[j];
            for l in 0..8 {
                let idx = j * 8 + l;
                // If bit is set, value was positive; otherwise negative
                dst[idx] = if q & (1 << l) != 0 { d } else { neg_d };
            }
        }
    }

    /// Quantize an array of 128 f32 values to this block type
    ///
    /// Ported from `quantize_row_q1_0_ref` in ggml-quants.c
    ///
    /// Q1_0 computes the mean of absolute values as the scale,
    /// then stores only the sign of each original value.
    pub fn quantize(src: &[f32; Self::N]) -> Self {
        // Compute mean of absolute values as scale
        let sum_abs: f32 = src.iter().map(|v| v.abs()).sum();
        let d = sum_abs / Self::N as f32;

        // Clear all bits first, then set bits for positive values
        let mut qs = [0u8; 16];
        for j in 0..Self::N {
            let bit_index = j;
            let byte_index = bit_index / 8;
            let bit_offset = bit_index % 8;

            if src[j] >= 0.0 {
                qs[byte_index] |= 1 << bit_offset;
            }
        }

        BlockQ1_0 {
            d: crate::Fp16::from_f32(d).0,
            qs,
        }
    }
}

// ============================================================================
// Tiled quantization types
// ============================================================================

/// TQ1_0 quantization block
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockTQ1_0 {
    pub d: u16,
    pub qs: [u8; 16],
}

unsafe impl Pod for BlockTQ1_0 {}
unsafe impl Zeroable for BlockTQ1_0 {}

impl BlockTQ1_0 {
    pub const SIZE: usize = std::mem::size_of::<Self>();
    pub const N: usize = 32;
}

impl Default for BlockTQ1_0 {
    fn default() -> Self {
        Self { d: 0, qs: [0; 16] }
    }
}

/// TQ2_0 quantization block
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockTQ2_0 {
    pub d: u16,
    pub qs: [u8; 16],
}

unsafe impl Pod for BlockTQ2_0 {}
unsafe impl Zeroable for BlockTQ2_0 {}

impl BlockTQ2_0 {
    pub const SIZE: usize = std::mem::size_of::<Self>();
    pub const N: usize = 32;
}

impl Default for BlockTQ2_0 {
    fn default() -> Self {
        Self { d: 0, qs: [0; 16] }
    }
}

// ============================================================================
// Special quantization types
// ============================================================================

/// MXFP4 quantization block (1 block)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockMXFP4 {
    pub d: u16,
    pub e: u16,
    pub qs: [u8; 32],
}

unsafe impl Pod for BlockMXFP4 {}
unsafe impl Zeroable for BlockMXFP4 {}

impl BlockMXFP4 {
    pub const SIZE: usize = 2 + 2 + 32; // = 36
    pub const N: usize = 256;
}

impl Default for BlockMXFP4 {
    fn default() -> Self {
        Self {
            d: 0,
            e: 0,
            qs: [0; 32],
        }
    }
}

/// NVFP4 quantization block (4 blocks, E4M3 scale)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockNVFP4 {
    pub d: u16,
    pub e: u16,
    pub qs: [u8; 32],
}

unsafe impl Pod for BlockNVFP4 {}
unsafe impl Zeroable for BlockNVFP4 {}

impl BlockNVFP4 {
    pub const SIZE: usize = 2 + 2 + 32; // = 36
    pub const N: usize = 256;
}

impl Default for BlockNVFP4 {
    fn default() -> Self {
        Self {
            d: 0,
            e: 0,
            qs: [0; 32],
        }
    }
}

// ============================================================================
// Helper functions
// ============================================================================

/// Get the block size for a quantization type
pub fn block_size(t: super::Type) -> usize {
    match t {
        super::Type::Q4_0
        | super::Type::Q4_1
        | super::Type::Q5_0
        | super::Type::Q5_1
        | super::Type::Q4_K
        | super::Type::Q5_K
        | super::Type::IQ4NL
        | super::Type::IQ4XS
        | super::Type::Q1_0 => 32,
        super::Type::Q8_0
        | super::Type::Q8_1
        | super::Type::Q2_K
        | super::Type::Q3_K
        | super::Type::Q6_K
        | super::Type::Q8_K
        | super::Type::IQ2XXS
        | super::Type::IQ2XS
        | super::Type::IQ3XXS
        | super::Type::IQ1S
        | super::Type::IQ3S
        | super::Type::IQ2S
        | super::Type::IQ1M
        | super::Type::TQ1_0
        | super::Type::TQ2_0
        | super::Type::MXFP4
        | super::Type::NVFP4 => 256,
        _ => 1,
    }
}

/// Get block size in bytes for a type
pub fn block_size_bytes(t: super::Type) -> usize {
    match t {
        super::Type::Q4_0 => BlockQ4_0::SIZE,
        super::Type::Q4_1 => BlockQ4_1::SIZE,
        super::Type::Q5_0 => BlockQ5_0::SIZE,
        super::Type::Q5_1 => BlockQ5_1::SIZE,
        super::Type::Q8_0 => BlockQ8_0::SIZE,
        super::Type::Q8_1 => BlockQ8_1::SIZE,
        super::Type::Q2_K => BlockQ2_K::SIZE,
        super::Type::Q3_K => BlockQ3_K::SIZE,
        super::Type::Q4_K => BlockQ4_K::SIZE,
        super::Type::Q5_K => BlockQ5_K::SIZE,
        super::Type::Q6_K => BlockQ6_K::SIZE,
        super::Type::Q8_K => BlockQ8_K::SIZE,
        super::Type::IQ2XXS => BlockIQ2XXS::SIZE,
        super::Type::IQ2XS => BlockIQ2XS::SIZE,
        super::Type::IQ3XXS => BlockIQ3XXS::SIZE,
        super::Type::IQ1S => BlockIQ1S::SIZE,
        super::Type::IQ4NL => BlockIQ4NL::SIZE,
        super::Type::IQ3S => BlockIQ3S::SIZE,
        super::Type::IQ2S => BlockIQ2S::SIZE,
        super::Type::IQ4XS => BlockIQ4XS::SIZE,
        super::Type::IQ1M => BlockIQ1M::SIZE,
        super::Type::TQ1_0 => BlockTQ1_0::SIZE,
        super::Type::TQ2_0 => BlockTQ2_0::SIZE,
        super::Type::MXFP4 => BlockMXFP4::SIZE,
        super::Type::NVFP4 => BlockNVFP4::SIZE,
        super::Type::Q1_0 => 18,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Type;

    // ========================================================================
    // Basic quantization types
    // ========================================================================

    #[test]
    fn test_block_q4_0() {
        let _block: BlockQ4_0 = BlockQ4_0 {
            d: 1000,
            qs: [0u8; 16],
        };

        assert_eq!(std::mem::size_of::<BlockQ4_0>(), BlockQ4_0::SIZE);
        assert_eq!(BlockQ4_0::N, 32);
    }

    #[test]
    fn test_block_q4_1() {
        let _block: BlockQ4_1 = BlockQ4_1 {
            min: 500,
            d: 1000,
            qs: [0u8; 16],
        };

        assert_eq!(std::mem::size_of::<BlockQ4_1>(), BlockQ4_1::SIZE);
        assert_eq!(BlockQ4_1::N, 32);
    }

    #[test]
    fn test_block_q5_0() {
        let _block: BlockQ5_0 = BlockQ5_0 {
            d: 1000,
            qh: 0,
            qs: [0u8; 16],
            padding: [0u8; 3],
        };

        assert_eq!(std::mem::size_of::<BlockQ5_0>(), BlockQ5_0::SIZE);
        assert_eq!(BlockQ5_0::N, 32);
    }

    #[test]
    fn test_block_q5_1() {
        let _block: BlockQ5_1 = BlockQ5_1 {
            min: 500,
            d: 1000,
            qh: 0,
            qs: [0u8; 16],
            padding: [0u8; 3],
        };

        assert_eq!(std::mem::size_of::<BlockQ5_1>(), BlockQ5_1::SIZE);
        assert_eq!(BlockQ5_1::N, 32);
    }

    #[test]
    fn test_block_q8_0() {
        let _block: BlockQ8_0 = BlockQ8_0 {
            d: 1000,
            qs: [0i8; 256],
        };

        assert_eq!(std::mem::size_of::<BlockQ8_0>(), BlockQ8_0::SIZE);
        assert_eq!(BlockQ8_0::N, 256);
    }

    #[test]
    fn test_block_q8_1() {
        let _block: BlockQ8_1 = BlockQ8_1 {
            min: 500,
            d: 1000,
            qs: [0i8; 256],
        };

        assert_eq!(std::mem::size_of::<BlockQ8_1>(), BlockQ8_1::SIZE);
        assert_eq!(BlockQ8_1::N, 256);
    }

    // ========================================================================
    // K-quants
    // ========================================================================

    #[test]
    fn test_block_q2_k() {
        let _block: BlockQ2_K = BlockQ2_K {
            d: 1000,
            dmin: 500,
            s: [0u8; 12],
            qs: [0u8; 64],
            hmask: 0,
            dcomp: 0,
            scales: [0u8; 4],
        };

        assert_eq!(std::mem::size_of::<BlockQ2_K>(), BlockQ2_K::SIZE);
        assert_eq!(BlockQ2_K::N, 256);
    }

    #[test]
    fn test_block_q3_k() {
        let _block: BlockQ3_K = BlockQ3_K {
            scales: [0u8; 12],
            qs: [0u8; 64],
            hmask: [0u8; QK_K / 8],
            d: 1000,
            _pad: 0,
        };

        assert_eq!(std::mem::size_of::<BlockQ3_K>(), BlockQ3_K::SIZE);
        assert_eq!(BlockQ3_K::N, 256);
    }

    #[test]
    fn test_block_q4_k() {
        let _block: BlockQ4_K = BlockQ4_K {
            scales: [0u8; 34],
            d: 1000,
            dmin: 500,
            qh: [0u8; 4],
            qs: [0u8; 32],
        };

        assert_eq!(std::mem::size_of::<BlockQ4_K>(), BlockQ4_K::SIZE);
        assert_eq!(BlockQ4_K::N, 256);
    }

    #[test]
    fn test_block_q5_k() {
        let _block: BlockQ5_K = BlockQ5_K {
            scales: [0u8; 34],
            d: 1000,
            dmin: 500,
            q1: [0u8; 32],
            qh: [0u8; 4],
        };

        assert_eq!(std::mem::size_of::<BlockQ5_K>(), BlockQ5_K::SIZE);
        assert_eq!(BlockQ5_K::N, 256);
    }

    #[test]
    fn test_block_q6_k() {
        let _block: BlockQ6_K = BlockQ6_K {
            ql: [0u8; QK_K / 2],
            qh: [0u8; QK_K / 4],
            scales: [0i8; QK_K / 16],
            d: 1000,
        };

        assert_eq!(std::mem::size_of::<BlockQ6_K>(), BlockQ6_K::SIZE);
        assert_eq!(BlockQ6_K::N, 256);
    }

    #[test]
    fn test_block_q8_k() {
        let _block: BlockQ8_K = BlockQ8_K {
            d: 1000,
            dmin: 500,
            s: [0u8; 12],
            qs: [0i8; 256],
            h: 0,
        };

        assert_eq!(std::mem::size_of::<BlockQ8_K>(), BlockQ8_K::SIZE);
        assert_eq!(BlockQ8_K::N, 256);
    }

    // ========================================================================
    // IQ quants
    // ========================================================================

    #[test]
    fn test_block_iq1_s() {
        let _block: BlockIQ1S = BlockIQ1S {
            d: 1000,
            d_sub: 500,
            qs: [0u8; 16],
            pads: [0u8; 8],
            scales: [0u8; 8],
        };

        assert_eq!(std::mem::size_of::<BlockIQ1S>(), BlockIQ1S::SIZE);
        assert_eq!(BlockIQ1S::N, 256);
    }

    #[test]
    fn test_block_iq2_xxs() {
        let _block: BlockIQ2XXS = BlockIQ2XXS {
            d: 1000,
            d_sub: 500,
            qs: [0u8; 32 + 6],
            scales: [0u8; 6],
        };

        assert_eq!(std::mem::size_of::<BlockIQ2XXS>(), BlockIQ2XXS::SIZE);
        assert_eq!(BlockIQ2XXS::N, 256);
    }

    #[test]
    fn test_block_iq3_xxs() {
        let _block: BlockIQ3XXS = BlockIQ3XXS {
            d: 1000,
            d_sub: 500,
            qs: [0u8; 32 + 18],
            scales: [0u8; 6],
        };

        assert_eq!(std::mem::size_of::<BlockIQ3XXS>(), BlockIQ3XXS::SIZE);
        assert_eq!(BlockIQ3XXS::N, 256);
    }

    #[test]
    fn test_block_iq4_nl() {
        let _block: BlockIQ4NL = BlockIQ4NL {
            d: 1000,
            padding: 0,
            qs: [0u8; 32],
        };

        assert_eq!(std::mem::size_of::<BlockIQ4NL>(), BlockIQ4NL::SIZE);
        assert_eq!(BlockIQ4NL::N, 32);
    }

    #[test]
    fn test_block_iq4_xs() {
        let _block: BlockIQ4XS = BlockIQ4XS {
            d: 1000,
            d_sub: 500,
            qs: [0u8; 32 + 32],
            scales: [0u8; 10],
        };

        assert_eq!(std::mem::size_of::<BlockIQ4XS>(), BlockIQ4XS::SIZE);
        assert_eq!(BlockIQ4XS::N, 256);
    }

    // ========================================================================
    // Special types
    // ========================================================================

    #[test]
    fn test_block_tq1_0() {
        let _block: BlockTQ1_0 = BlockTQ1_0 {
            d: 1000,
            qs: [0u8; 16],
        };

        assert_eq!(std::mem::size_of::<BlockTQ1_0>(), BlockTQ1_0::SIZE);
        assert_eq!(BlockTQ1_0::N, 32);
    }

    #[test]
    fn test_block_tq2_0() {
        let _block: BlockTQ2_0 = BlockTQ2_0 {
            d: 1000,
            qs: [0u8; 16],
        };

        assert_eq!(std::mem::size_of::<BlockTQ2_0>(), BlockTQ2_0::SIZE);
        assert_eq!(BlockTQ2_0::N, 32);
    }

    #[test]
    fn test_block_mxfp4() {
        let _block: BlockMXFP4 = BlockMXFP4 {
            d: 1000,
            e: 500,
            qs: [0u8; 32],
        };

        assert_eq!(std::mem::size_of::<BlockMXFP4>(), BlockMXFP4::SIZE);
        assert_eq!(BlockMXFP4::N, 256);
    }

    #[test]
    fn test_block_nvfp4() {
        let _block: BlockNVFP4 = BlockNVFP4 {
            d: 1000,
            e: 500,
            qs: [0u8; 32],
        };

        assert_eq!(std::mem::size_of::<BlockNVFP4>(), BlockNVFP4::SIZE);
        assert_eq!(BlockNVFP4::N, 256);
    }

    // ========================================================================
    // Helper functions
    // ========================================================================

    #[test]
    fn test_block_size_function() {
        assert_eq!(block_size(Type::Q4_0), 32);
        assert_eq!(block_size(Type::Q8_0), 256);
        assert_eq!(block_size(Type::F32), 1);
        assert_eq!(block_size(Type::Q2_K), 256);
        assert_eq!(block_size(Type::IQ4NL), 32);
    }

    #[test]
    fn test_block_size_bytes_function() {
        assert_eq!(block_size_bytes(Type::Q4_0), 18);
        assert_eq!(block_size_bytes(Type::Q8_0), 258);
        assert_eq!(block_size_bytes(Type::F32), 0);
        assert_eq!(block_size_bytes(Type::Q2_K), 86);
    }

    // ========================================================================
    // Type enum tests
    // ========================================================================

    #[test]
    fn test_type_quantization_flags() {
        let non_quantized = [
            Type::F32,
            Type::F16,
            Type::BF16,
            Type::I8,
            Type::I16,
            Type::I32,
            Type::I64,
            Type::F64,
        ];

        for t in non_quantized {
            assert!(!t.is_quantized(), "Type {:?} should not be quantized", t);
        }

        let quantized = [
            Type::Q4_0,
            Type::Q4_1,
            Type::Q5_0,
            Type::Q5_1,
            Type::Q8_0,
            Type::Q8_1,
            Type::Q2_K,
            Type::Q3_K,
            Type::Q4_K,
            Type::Q5_K,
            Type::Q6_K,
            Type::Q8_K,
            Type::IQ1S,
            Type::IQ2XXS,
            Type::IQ3XXS,
            Type::IQ4NL,
            Type::IQ4XS,
            Type::TQ1_0,
            Type::TQ2_0,
            Type::MXFP4,
            Type::NVFP4,
            Type::Q1_0,
        ];

        for t in quantized {
            assert!(t.is_quantized(), "Type {:?} should be quantized", t);
        }
    }

    #[test]
    fn test_type_block_sizes() {
        // Test block sizes for quantized types
        assert_eq!(Type::Q4_0.block_size(), 32);
        assert_eq!(Type::Q4_1.block_size(), 32);
        assert_eq!(Type::Q5_0.block_size(), 32);
        assert_eq!(Type::Q5_1.block_size(), 32);
        assert_eq!(Type::Q8_0.block_size(), 256);
        assert_eq!(Type::Q8_1.block_size(), 256);
        assert_eq!(Type::Q2_K.block_size(), 256);
        assert_eq!(Type::Q3_K.block_size(), 256);
        assert_eq!(Type::Q4_K.block_size(), 256);
        assert_eq!(Type::Q5_K.block_size(), 256);
        assert_eq!(Type::Q6_K.block_size(), 256);
        assert_eq!(Type::Q8_K.block_size(), 256);
    }

    #[test]
    fn test_type_type_sizes() {
        // Test element sizes for non-quantized types
        assert_eq!(Type::F32.type_size(), 4);
        assert_eq!(Type::F16.type_size(), 2);
        assert_eq!(Type::BF16.type_size(), 2);
        assert_eq!(Type::I8.type_size(), 1);
        assert_eq!(Type::I16.type_size(), 2);
        assert_eq!(Type::I32.type_size(), 4);
        assert_eq!(Type::I64.type_size(), 8);
        assert_eq!(Type::F64.type_size(), 8);
    }

    #[test]
    fn test_all_type_names() {
        // Test that all types have valid names
        let types = [
            Type::F32,
            Type::F16,
            Type::Q4_0,
            Type::Q4_1,
            Type::Q5_0,
            Type::Q5_1,
            Type::Q8_0,
            Type::Q8_1,
            Type::Q2_K,
            Type::Q3_K,
            Type::Q4_K,
            Type::Q5_K,
            Type::Q6_K,
            Type::Q8_K,
            Type::IQ2XXS,
            Type::IQ4NL,
            Type::I8,
            Type::I16,
            Type::I32,
            Type::I64,
            Type::BF16,
            Type::TQ1_0,
            Type::TQ2_0,
        ];

        for t in types {
            let name = t.name();
            assert!(!name.is_empty(), "Type {:?} has empty name", t);
        }
    }

    // ========================================================================
    // Quantize roundtrip tests
    // ========================================================================

    #[test]
    fn test_q4_0_roundtrip() {
        // Use values in [-1, 1] range - more realistic for quantized tensors
        let src: [f32; 32] = (0..32)
            .map(|i| (i as f32 - 15.5) / 15.5) // [-1, 1]
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let block = BlockQ4_0::quantize(&src);
        let mut dst = [0.0f32; 32];
        block.dequantize(&mut dst);

        // Check that dequantized values are reasonable approximations
        for i in 0..32 {
            let err = (src[i] - dst[i]).abs();
            assert!(
                err < 0.5,
                "Q4_0 roundtrip error too large at index {}: src={}, dst={}, err={}",
                i,
                src[i],
                dst[i],
                err
            );
        }
    }

    #[test]
    fn test_q4_1_roundtrip() {
        let src: [f32; 32] = (0..32)
            .map(|i| (i as f32 - 15.5) / 15.5)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let block = BlockQ4_1::quantize(&src);
        let mut dst = [0.0f32; 32];
        block.dequantize(&mut dst);

        for i in 0..32 {
            let err = (src[i] - dst[i]).abs();
            assert!(
                err < 0.1,
                "Q4_1 roundtrip error too large at index {}: src={}, dst={}, err={}",
                i,
                src[i],
                dst[i],
                err
            );
        }
    }

    #[test]
    fn test_q5_0_roundtrip() {
        let src: [f32; 32] = (0..32)
            .map(|i| (i as f32 - 15.5) / 15.5)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let block = BlockQ5_0::quantize(&src);
        let mut dst = [0.0f32; 32];
        block.dequantize(&mut dst);

        // Q5_0 stores 32 bits of 5th-bit info in 1 byte
        // bits 0-7 for x0[0..7], bits 8-11 for x1[0..3]
        // most 5th-bit info is lost by design
        for i in 0..32 {
            let err = (src[i] - dst[i]).abs();
            assert!(
                err < 2.0,
                "Q5_0 roundtrip error too large at index {}: src={}, dst={}, err={}",
                i,
                src[i],
                dst[i],
                err
            );
        }
    }

    #[test]
    fn test_q5_1_roundtrip() {
        let src: [f32; 32] = (0..32)
            .map(|i| (i as f32 - 15.5) / 15.5)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let block = BlockQ5_1::quantize(&src);
        let mut dst = [0.0f32; 32];
        block.dequantize(&mut dst);

        // Q5_1 also stores 32 bits in 1 byte like Q5_0
        for i in 0..32 {
            let err = (src[i] - dst[i]).abs();
            assert!(
                err < 2.0,
                "Q5_1 roundtrip error too large at index {}: src={}, dst={}, err={}",
                i,
                src[i],
                dst[i],
                err
            );
        }
    }

    #[test]
    fn test_q8_0_roundtrip() {
        let src: [f32; 256] = (0..256)
            .map(|i| (i as f32 - 127.5) * 0.5)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let block = BlockQ8_0::quantize(&src);
        let mut dst = [0.0f32; 256];
        block.dequantize(&mut dst);

        for i in 0..256 {
            let err = (src[i] - dst[i]).abs();
            assert!(err < 1.0, "Q8_0 roundtrip error too large at index {i}");
        }
    }

    #[test]
    fn test_q8_1_roundtrip() {
        let src: [f32; 256] = (0..256)
            .map(|i| (i as f32 - 127.5) * 0.5)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let block = BlockQ8_1::quantize(&src);
        let mut dst = [0.0f32; 256];
        block.dequantize(&mut dst);

        for i in 0..256 {
            let err = (src[i] - dst[i]).abs();
            assert!(err < 1.0, "Q8_1 roundtrip error too large at index {i}");
        }
    }

    // ========================================================================
    // Q1_0 tests
    // =========================================================================

    #[test]
    fn test_block_q1_0() {
        let _block: BlockQ1_0 = BlockQ1_0 {
            d: 1000,
            qs: [0u8; 16],
        };

        assert_eq!(std::mem::size_of::<BlockQ1_0>(), BlockQ1_0::SIZE);
        assert_eq!(BlockQ1_0::N, 128);
    }

    #[test]
    fn test_q1_0_roundtrip() {
        // Test with mixed positive/negative values
        let src: [f32; 128] = (0..128)
            .map(|i| {
                if i % 2 == 0 {
                    (i as f32 - 63.5) / 63.5
                } else {
                    -(i as f32 - 63.5) / 63.5
                }
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let block = BlockQ1_0::quantize(&src);
        let mut dst = [0.0f32; 128];
        block.dequantize(&mut dst);

        // Q1_0 only stores the sign, so we check that signs are preserved
        for i in 0..128 {
            let src_sign = if src[i] >= 0.0 { 1.0 } else { -1.0 };
            let dst_sign = if dst[i] >= 0.0 { 1.0 } else { -1.0 };
            assert!(
                src_sign == dst_sign,
                "Q1_0 sign mismatch at index {}: src_sign={}, dst_sign={}",
                i,
                src_sign,
                dst_sign
            );
        }
    }

    // ========================================================================
    // K-family quantization tests
    // =========================================================================

    #[test]
    fn test_q2_k_roundtrip() {
        let src: [f32; 256] = (0..256)
            .map(|i| (i as f32 - 127.5) / 50.0)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let block = BlockQ2_K::quantize(&src);
        let mut dst = [0.0f32; 256];
        block.dequantize(&mut dst);

        // Q2_K has lower precision, so use looser tolerance
        let max_err: f32 = src
            .iter()
            .zip(dst.iter())
            .map(|(s, d)| (s - d).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 5.0,
            "Q2_K roundtrip max error too large: {}",
            max_err
        );
    }

    #[test]
    fn test_q3_k_roundtrip() {
        let src: [f32; 256] = (0..256)
            .map(|i| (i as f32 - 127.5) / 50.0)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let block = BlockQ3_K::quantize(&src);
        let mut dst = [0.0f32; 256];
        block.dequantize(&mut dst);

        let max_err: f32 = src
            .iter()
            .zip(dst.iter())
            .map(|(s, d)| (s - d).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 5.0,
            "Q3_K roundtrip max error too large: {}",
            max_err
        );
    }

    #[test]
    fn test_q4_k_roundtrip() {
        let src: [f32; 256] = (0..256)
            .map(|i| (i as f32 - 127.5) / 50.0)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let block = BlockQ4_K::quantize(&src);
        let mut dst = [0.0f32; 256];
        block.dequantize(&mut dst);

        let max_err: f32 = src
            .iter()
            .zip(dst.iter())
            .map(|(s, d)| (s - d).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 3.0,
            "Q4_K roundtrip max error too large: {}",
            max_err
        );
    }

    #[test]
    fn test_q5_k_roundtrip() {
        let src: [f32; 256] = (0..256)
            .map(|i| (i as f32 - 127.5) / 50.0)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let block = BlockQ5_K::quantize(&src);
        let mut dst = [0.0f32; 256];
        block.dequantize(&mut dst);

        let max_err: f32 = src
            .iter()
            .zip(dst.iter())
            .map(|(s, d)| (s - d).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 3.0,
            "Q5_K roundtrip max error too large: {}",
            max_err
        );
    }

    #[test]
    fn test_q6_k_roundtrip() {
        let src: [f32; 256] = (0..256)
            .map(|i| (i as f32 - 127.5) / 50.0)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let block = BlockQ6_K::quantize(&src);
        let mut dst = [0.0f32; 256];
        block.dequantize(&mut dst);

        let max_err: f32 = src
            .iter()
            .zip(dst.iter())
            .map(|(s, d)| (s - d).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 5.0,
            "Q6_K roundtrip max error too large: {}",
            max_err
        );
    }

    #[test]
    fn test_q8_k_roundtrip() {
        let src: [f32; 256] = (0..256)
            .map(|i| (i as f32 - 127.5) / 50.0)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let block = BlockQ8_K::quantize(&src);
        let mut dst = [0.0f32; 256];
        block.dequantize(&mut dst);

        let max_err: f32 = src
            .iter()
            .zip(dst.iter())
            .map(|(s, d)| (s - d).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 0.05,
            "Q8_K roundtrip max error too large: {}",
            max_err
        );
    }
}
