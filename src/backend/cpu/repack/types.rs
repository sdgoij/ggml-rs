//! Repacked block types for optimized SIMD matrix/vector operations.
//!
//! These types interleave multiple quantized blocks for better cache utilization
//! during matrix multiplication and vector operations.

#![allow(non_camel_case_types)]

use crate::types::quant::*;
use bytemuck::{Pod, Zeroable};

// ============================================================================
// Q4_0 repacked blocks
// ============================================================================

/// 4x4 repacked Q4_0 block — interleaves 4 Q4_0 blocks across 4 rows
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ4_0x4 {
    /// Scales for each of the 4 interleaved blocks (8 bytes each)
    pub d: [BlockQ4_0; 4],
    /// Quantized data: 16 elements per block, stored as 8 bytes (4-bit values)
    /// Total: 4 blocks × 8 bytes = 32 bytes of qs data
    pub qs: [u8; 32],
}

unsafe impl Pod for BlockQ4_0x4 {}
unsafe impl Zeroable for BlockQ4_0x4 {}

impl BlockQ4_0x4 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    /// Number of Q4_0 blocks interleaved
    pub const N: usize = 4;
}

/// 8x8 repacked Q4_0 block — interleaves 8 Q4_0 blocks across 8 rows
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ4_0x8 {
    /// Scales for each of the 8 interleaved blocks
    pub d: [BlockQ4_0; 8],
    /// Quantized data: 8 blocks × 8 bytes = 64 bytes
    pub qs: [u8; 64],
}

unsafe impl Pod for BlockQ4_0x8 {}
unsafe impl Zeroable for BlockQ4_0x8 {}

impl BlockQ4_0x8 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 8;
}

/// 16x1 repacked Q4_0 block — 16 blocks stacked for vector (GEMV) operations
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ4_0x16 {
    /// Scales for each of the 16 interleaved blocks
    pub d: [BlockQ4_0; 16],
    /// Quantized data: 16 blocks × 8 bytes = 128 bytes
    pub qs: [u8; 128],
}

unsafe impl Pod for BlockQ4_0x16 {}
unsafe impl Zeroable for BlockQ4_0x16 {}

impl BlockQ4_0x16 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 16;
}

// ============================================================================
// Q8_0 repacked blocks
// ============================================================================

/// 4x4 repacked Q8_0 block
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ8_0x4 {
    /// Scales for each of the 4 interleaved blocks
    pub d: [i32; 4],
    /// Quantized data: 4 blocks × 32 bytes = 128 bytes
    pub qs: [i8; 128],
}

unsafe impl Pod for BlockQ8_0x4 {}
unsafe impl Zeroable for BlockQ8_0x4 {}

impl BlockQ8_0x4 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 4;
}

/// 4x8 repacked Q8_0 block
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ8_0x4b {
    /// Scales for each of the 4 interleaved blocks
    pub d: [i32; 4],
    /// Quantized data: 4 blocks × 32 bytes = 128 bytes
    pub qs: [i8; 128],
}

unsafe impl Pod for BlockQ8_0x4b {}
unsafe impl Zeroable for BlockQ8_0x4b {}

impl BlockQ8_0x4b {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 4;
}

impl Default for BlockQ8_0x4b {
    fn default() -> Self {
        Self {
            d: [0; 4],
            qs: [0; 128],
        }
    }
}

/// 16x1 repacked Q8_0 block for GEMV operations
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ8_0x16 {
    /// Scales for each of the 16 interleaved blocks
    pub d: [i32; 16],
    /// Quantized data: 16 blocks × 32 bytes = 512 bytes
    pub qs: [i8; 512],
}

unsafe impl Pod for BlockQ8_0x16 {}
unsafe impl Zeroable for BlockQ8_0x16 {}

impl BlockQ8_0x16 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 16;
}

// ============================================================================
// Q4_K repacked blocks
// ============================================================================

/// 8x4 repacked Q4_K block
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ4_Kx8 {
    /// Super-block scales for quantized scales (8 x f16)
    pub d: [u16; 8],
    /// Super-block scales for quantized mins (8 x f16)
    pub dmin: [u16; 8],
    /// Scales and mins, quantized with 6 bits (48 primary + 48 secondary = 96 bytes)
    pub scales: [u8; 96],
    /// 4-bit quantized values (QK_K = 256 per block × 8 blocks = 2048 nibbles → 1024 bytes)
    pub qs: [u8; 1024],
}

unsafe impl Pod for BlockQ4_Kx8 {}
unsafe impl Zeroable for BlockQ4_Kx8 {}

impl BlockQ4_Kx8 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 8;
}

/// 4x8 repacked Q4_K block
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ4_Kx4 {
    /// Super-block scales for quantized scales (4 x f16)
    pub d: [u16; 4],
    /// Super-block scales for quantized mins (4 x f16)
    pub dmin: [u16; 4],
    /// Scales and mins, quantized with 6 bits (6 bytes per block × 4)
    pub scales: [u8; 24],
    /// 4-bit quantized values
    pub qs: [u8; 512],
}

unsafe impl Pod for BlockQ4_Kx4 {}
unsafe impl Zeroable for BlockQ4_Kx4 {}

impl Default for BlockQ4_Kx4 {
    fn default() -> Self {
        Self {
            d: [0; 4],
            dmin: [0; 4],
            scales: [0; 24],
            qs: [0; 512],
        }
    }
}

impl Default for BlockQ4_Kx8 {
    fn default() -> Self {
        Self {
            d: [0; 8],
            dmin: [0; 8],
            scales: [0; 96],
            qs: [0; 1024],
        }
    }
}

impl BlockQ4_Kx4 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 4;
}

/// 16x1 repacked Q4_K block for GEMV operations
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ4_Kx16 {
    /// Super-block scales for quantized scales (16 x f16)
    pub d: [u16; 16],
    /// Super-block scales for quantized mins (16 x f16)
    pub dmin: [u16; 16],
    /// Scales and mins, quantized with 6 bits (192 bytes for 16 blocks)
    pub scales: [u8; 192],
    /// 4-bit quantized values
    pub qs: [u8; 2048],
}

unsafe impl Pod for BlockQ4_Kx16 {}
unsafe impl Zeroable for BlockQ4_Kx16 {}

impl BlockQ4_Kx16 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 16;
}

impl Default for BlockQ4_Kx16 {
    fn default() -> Self {
        Self {
            d: [0; 16],
            dmin: [0; 16],
            scales: [0; 192],
            qs: [0; 2048],
        }
    }
}

// ============================================================================
// Q2_K repacked blocks
// ============================================================================

/// 8x8 repacked Q2_K block
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ2_Kx8 {
    /// Super-block scales for quantized scales (8 x f16)
    pub d: [u16; 8],
    /// Super-block scales for quantized mins (8 x f16)
    pub dmin: [u16; 8],
    /// Scales and mins, quantized with 4 bits (128 bytes)
    pub scales: [u8; 128],
    /// 2-bit quantized values (QK_K = 256 per block × 8 = 2048 bits → 256 bytes)
    pub qs: [u8; 512],
}

unsafe impl Pod for BlockQ2_Kx8 {}
unsafe impl Zeroable for BlockQ2_Kx8 {}

impl BlockQ2_Kx8 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 8;
}

impl Default for BlockQ2_Kx8 {
    fn default() -> Self {
        Self {
            d: [0; 8],
            dmin: [0; 8],
            scales: [0; 128],
            qs: [0; 512],
        }
    }
}

/// 16x1 repacked Q2_K block for GEMV operations
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ2_Kx16 {
    /// Super-block scales for quantized scales (16 x f16)
    pub d: [u16; 16],
    /// Super-block scales for quantized mins (16 x f16)
    pub dmin: [u16; 16],
    /// Scales and mins, quantized with 4 bits (256 bytes)
    pub scales: [u8; 256],
    /// 2-bit quantized values
    pub qs: [u8; 1024],
}

unsafe impl Pod for BlockQ2_Kx16 {}
unsafe impl Zeroable for BlockQ2_Kx16 {}

impl BlockQ2_Kx16 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 16;
}

impl Default for BlockQ2_Kx16 {
    fn default() -> Self {
        Self {
            d: [0; 16],
            dmin: [0; 16],
            scales: [0; 256],
            qs: [0; 1024],
        }
    }
}

// ============================================================================
// Q5_K repacked blocks
// ============================================================================

/// 8x4 repacked Q5_K block
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ5_Kx8 {
    /// Super-block scales for quantized scales (8 x f16)
    pub d: [u16; 8],
    /// Super-block scales for quantized mins (8 x f16)
    pub dmin: [u16; 8],
    /// Scales and mins, quantized with 6 bits (12 bytes per block × 8)
    pub scales: [u8; 96],
    /// High bits of 5-bit quantized values
    pub qh: [u8; 256],
    /// Low bits of 5-bit quantized values
    pub qs: [u8; 1024],
}

unsafe impl Pod for BlockQ5_Kx8 {}
unsafe impl Zeroable for BlockQ5_Kx8 {}

impl Default for BlockQ5_Kx8 {
    fn default() -> Self {
        Self {
            d: [0; 8],
            dmin: [0; 8],
            scales: [0; 96],
            qh: [0; 256],
            qs: [0; 1024],
        }
    }
}

impl BlockQ5_Kx8 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 8;
}

/// 4x8 repacked Q5_K block
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ5_Kx4 {
    /// Super-block scales for quantized scales (4 x f16)
    pub d: [u16; 4],
    /// Super-block scales for quantized mins (4 x f16)
    pub dmin: [u16; 4],
    /// Scales and mins, quantized with 6 bits (6 bytes per block × 4)
    pub scales: [u8; 24],
    /// High bits of 5-bit quantized values
    pub qh: [u8; 128],
    /// Low bits of 5-bit quantized values
    pub qs: [u8; 512],
}

unsafe impl Pod for BlockQ5_Kx4 {}
unsafe impl Zeroable for BlockQ5_Kx4 {}

impl Default for BlockQ5_Kx4 {
    fn default() -> Self {
        Self {
            d: [0; 4],
            dmin: [0; 4],
            scales: [0; 24],
            qh: [0; 128],
            qs: [0; 512],
        }
    }
}

impl BlockQ5_Kx4 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 4;
}

// ============================================================================
// Q5_K repacked blocks (continued)
// ============================================================================

/// 16x1 repacked Q5_K block for GEMV operations
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ5_Kx16 {
    /// Super-block scales for quantized scales (16 x f16)
    pub d: [u16; 16],
    /// Super-block scales for quantized mins (16 x f16)
    pub dmin: [u16; 16],
    /// Scales and mins, quantized with 6 bits (12 bytes per block × 16)
    pub scales: [u8; 192],
    /// High bits of 5-bit quantized values
    pub qh: [u8; 512],
    /// Low bits of 5-bit quantized values
    pub qs: [u8; 2048],
}

unsafe impl Pod for BlockQ5_Kx16 {}
unsafe impl Zeroable for BlockQ5_Kx16 {}

impl Default for BlockQ5_Kx16 {
    fn default() -> Self {
        Self {
            d: [0; 16],
            dmin: [0; 16],
            scales: [0; 192],
            qh: [0; 512],
            qs: [0; 2048],
        }
    }
}

impl BlockQ5_Kx16 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 16;
}

// ============================================================================
// Q6_K repacked blocks
// ============================================================================

/// 8x4 repacked Q6_K block
///
/// Layout: 8 source Q6_K blocks interleaved for GEMM operations.
/// - d[8]: super-block scales (16 bytes)
/// - scales[128]: interleaved 8-bit scales (128 bytes)
/// - ql[1024]: interleaved low bits (1024 bytes)
/// - qh[512]: interleaved high bits (512 bytes)
///   Total: 1678 bytes
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ6_Kx8 {
    /// Super-block scales (8 x f16)
    pub d: [u16; 8],
    /// Scales quantized (QK_K / 16 * 8 bytes)
    pub scales: [i8; 128],
    /// Low bits of 6-bit quantized values
    pub ql: [u8; 1024],
    /// High bits of 6-bit quantized values
    pub qh: [u8; 512],
}

unsafe impl Pod for BlockQ6_Kx8 {}
unsafe impl Zeroable for BlockQ6_Kx8 {}

impl Default for BlockQ6_Kx8 {
    fn default() -> Self {
        Self {
            d: [0; 8],
            scales: [0; 128],
            ql: [0; 1024],
            qh: [0; 512],
        }
    }
}

impl BlockQ6_Kx8 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 8;
}

/// 4x8 repacked Q6_K block
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ6_Kx4 {
    /// Super-block scales (4 x f16)
    pub d: [u16; 4],
    /// Scales quantized (QK_K / 16 * 4 bytes)
    pub scales: [i8; 64],
    /// Low bits of 6-bit quantized values
    pub ql: [u8; 512],
    /// High bits of 6-bit quantized values
    pub qh: [u8; 256],
}

unsafe impl Pod for BlockQ6_Kx4 {}
unsafe impl Zeroable for BlockQ6_Kx4 {}

impl Default for BlockQ6_Kx4 {
    fn default() -> Self {
        Self {
            d: [0; 4],
            scales: [0; 64],
            ql: [0; 512],
            qh: [0; 256],
        }
    }
}

impl BlockQ6_Kx4 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 4;
}

// ============================================================================
// IQ4_NL repacked blocks
// ============================================================================

/// 4x4 repacked IQ4_NL block
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockIQ4NLx4 {
    /// Scales for each of the 4 interleaved blocks
    pub d: [BlockIQ4NL; 4],
    /// Quantized data: 4 blocks × 32 bytes = 128 bytes
    pub qs: [u8; 128],
}

unsafe impl Pod for BlockIQ4NLx4 {}
unsafe impl Zeroable for BlockIQ4NLx4 {}

impl BlockIQ4NLx4 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 4;
}

impl Default for BlockIQ4NLx4 {
    fn default() -> Self {
        Self {
            d: [Default::default(); 4],
            qs: [0; 128],
        }
    }
}

/// 8x8 repacked IQ4_NL block
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockIQ4NLx8 {
    /// Scales for each of the 8 interleaved blocks
    pub d: [BlockIQ4NL; 8],
    /// Quantized data: 8 blocks × 32 bytes = 256 bytes
    pub qs: [u8; 256],
}

unsafe impl Pod for BlockIQ4NLx8 {}
unsafe impl Zeroable for BlockIQ4NLx8 {}

impl BlockIQ4NLx8 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 8;
}

impl Default for BlockIQ4NLx8 {
    fn default() -> Self {
        Self {
            d: [Default::default(); 8],
            qs: [0; 256],
        }
    }
}

/// 16x1 repacked IQ4_NL block for GEMV operations
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockIQ4NLx16 {
    /// Scales for each of the 16 interleaved blocks
    pub d: [BlockIQ4NL; 16],
    /// Quantized data: 16 blocks × 32 bytes = 512 bytes
    pub qs: [u8; 512],
}

unsafe impl Pod for BlockIQ4NLx16 {}
unsafe impl Zeroable for BlockIQ4NLx16 {}

impl BlockIQ4NLx16 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 16;
}

impl Default for BlockIQ4NLx16 {
    fn default() -> Self {
        Self {
            d: [Default::default(); 16],
            qs: [0; 512],
        }
    }
}

// ============================================================================
// MXFP4 repacked blocks
// ===========================================================================

/// 4x4 repacked MXFP4 block
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockMXFP4x4 {
    /// Scales for each of the 4 interleaved blocks
    pub d: [BlockMXFP4; 4],
    /// Exponents for each of the 4 interleaved blocks
    pub e: [BlockMXFP4; 4],
    /// Quantized data: 4 blocks × 32 bytes = 128 bytes
    pub qs: [u8; 128],
}

unsafe impl Pod for BlockMXFP4x4 {}
unsafe impl Zeroable for BlockMXFP4x4 {}

impl BlockMXFP4x4 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 4;
}

impl Default for BlockMXFP4x4 {
    fn default() -> Self {
        Self {
            d: [Default::default(); 4],
            e: [Default::default(); 4],
            qs: [0; 128],
        }
    }
}

/// 8x8 repacked MXFP4 block
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockMXFP4x8 {
    /// Scales for each of the 8 interleaved blocks
    pub d: [BlockMXFP4; 8],
    /// Exponents for each of the 8 interleaved blocks
    pub e: [BlockMXFP4; 8],
    /// Quantized data: 8 blocks × 32 bytes = 256 bytes
    pub qs: [u8; 256],
}

unsafe impl Pod for BlockMXFP4x8 {}
unsafe impl Zeroable for BlockMXFP4x8 {}

impl BlockMXFP4x8 {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    pub const N: usize = 8;
}

impl Default for BlockMXFP4x8 {
    fn default() -> Self {
        Self {
            d: [Default::default(); 8],
            e: [Default::default(); 8],
            qs: [0; 256],
        }
    }
}
