//! Quantization tests ported from test-quantize-fns.cpp
//!
//! Tests for quantization types, block sizes, and data structures

use ggml_rs::types::quant::*;
use ggml_rs::*;

#[cfg(test)]
mod tests {
    use super::*;

    // ========================================================================
    // Basic quantization types
    // ========================================================================

    #[test]
    fn test_block_q4_0() {
        let block: BlockQ4_0 = BlockQ4_0 {
            d: 1000,
            qs: [0u8; 16],
        };

        assert_eq!(std::mem::size_of::<BlockQ4_0>(), BlockQ4_0::SIZE);
        assert_eq!(BlockQ4_0::N, 32);
    }

    #[test]
    fn test_block_q4_1() {
        let block: BlockQ4_1 = BlockQ4_1 {
            min: 500,
            d: 1000,
            qs: [0u8; 16],
        };

        assert_eq!(std::mem::size_of::<BlockQ4_1>(), BlockQ4_1::SIZE);
        assert_eq!(BlockQ4_1::N, 32);
    }

    #[test]
    fn test_block_q5_0() {
        let block: BlockQ5_0 = BlockQ5_0 {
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
        let block: BlockQ5_1 = BlockQ5_1 {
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
        let block: BlockQ8_0 = BlockQ8_0 {
            d: 1000,
            qs: [0i8; 256],
        };

        assert_eq!(std::mem::size_of::<BlockQ8_0>(), BlockQ8_0::SIZE);
        assert_eq!(BlockQ8_0::N, 256);
    }

    #[test]
    fn test_block_q8_1() {
        let block: BlockQ8_1 = BlockQ8_1 {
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
        let block: BlockQ2_K = BlockQ2_K {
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
        let block: BlockQ3_K = BlockQ3_K {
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
        let block: BlockQ4_K = BlockQ4_K {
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
        let block: BlockQ5_K = BlockQ5_K {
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
        let block: BlockQ6_K = BlockQ6_K {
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
        let block: BlockQ8_K = BlockQ8_K {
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
        let block: BlockIQ1S = BlockIQ1S {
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
        let block: BlockIQ2XXS = BlockIQ2XXS {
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
        let block: BlockIQ3XXS = BlockIQ3XXS {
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
        let block: BlockIQ4NL = BlockIQ4NL {
            d: 1000,
            padding: 0,
            qs: [0u8; 32],
        };

        assert_eq!(std::mem::size_of::<BlockIQ4NL>(), BlockIQ4NL::SIZE);
        assert_eq!(BlockIQ4NL::N, 32);
    }

    #[test]
    fn test_block_iq4_xs() {
        let block: BlockIQ4XS = BlockIQ4XS {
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
        let block: BlockTQ1_0 = BlockTQ1_0 {
            d: 1000,
            qs: [0u8; 16],
        };

        assert_eq!(std::mem::size_of::<BlockTQ1_0>(), BlockTQ1_0::SIZE);
        assert_eq!(BlockTQ1_0::N, 32);
    }

    #[test]
    fn test_block_tq2_0() {
        let block: BlockTQ2_0 = BlockTQ2_0 {
            d: 1000,
            qs: [0u8; 16],
        };

        assert_eq!(std::mem::size_of::<BlockTQ2_0>(), BlockTQ2_0::SIZE);
        assert_eq!(BlockTQ2_0::N, 32);
    }

    #[test]
    fn test_block_mxfp4() {
        let block: BlockMXFP4 = BlockMXFP4 {
            d: 1000,
            e: 500,
            qs: [0u8; 32],
        };

        assert_eq!(std::mem::size_of::<BlockMXFP4>(), BlockMXFP4::SIZE);
        assert_eq!(BlockMXFP4::N, 256);
    }

    #[test]
    fn test_block_nvfp4() {
        let block: BlockNVFP4 = BlockNVFP4 {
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
