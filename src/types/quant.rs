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
}

// ============================================================================
// K-series quantization types (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K)
// ============================================================================

/// Q2_K quantization block (256 values)
pub const QK_K: usize = 256;
pub const K_SCALE_SIZE: usize = 12;

/// Q2_K super-block structure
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
}

/// Q3_K quantization block (256 values)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ3_K {
    /// Scale for quantized values (packed with grid)
    pub scales: [u8; 6],
    /// Grid for dequantization (packed)
    pub grid: [u8; 32],
    /// Quants (lower 4 bits, packed)
    pub qs: [u8; 64],
    /// Scales for quantized values
    pub d: u16,
    /// Scale for dequantized values
    pub dmin: u16,
}

unsafe impl Pod for BlockQ3_K {}
unsafe impl Zeroable for BlockQ3_K {}

impl BlockQ3_K {
    pub const SIZE: usize = 6 + 32 + 64 + 2 + 2; // = 106
    pub const N: usize = 256;
}

/// Q4_K quantization block (256 values)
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
}

/// Q5_K quantization block (256 values)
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
}

/// Q6_K quantization block (256 values)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ6_K {
    /// Scales for quantized values
    pub scales: [u8; 6],
    /// Quants (upper 2 bits)
    pub qh: [u8; 32],
    /// Scale for dequantized value
    pub d: u16,
    /// Scale for dequantized values
    pub dmin: u16,
    /// Quants (lower 4 bits)
    pub q1: [u8; 64],
    /// Quants (bits 4-5)
    pub q2: [u8; 32],
}

unsafe impl Pod for BlockQ6_K {}
unsafe impl Zeroable for BlockQ6_K {}

impl BlockQ6_K {
    pub const SIZE: usize = 6 + 32 + 2 + 2 + 64 + 32; // = 138
    pub const N: usize = 256;
}

/// Q8_K quantization block (256 values)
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
            scales: [0u8; 6],
            grid: [0u8; 32],
            qs: [0u8; 64],
            d: 1000,
            dmin: 500,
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
            scales: [0u8; 6],
            qh: [0u8; 32],
            d: 1000,
            dmin: 500,
            q1: [0u8; 64],
            q2: [0u8; 32],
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
}
