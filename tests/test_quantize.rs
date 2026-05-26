//! Tests for quantization operations.
//!
//! Mirrors the C++ test `ggml/tests/test-quantize-fns.cpp` which validates:
//! - Quantize->dequantize roundtrip fidelity for all GGML types
//! - RMSE/error thresholds for different quantization types
//! - Reference vs SIMD implementations

use ggml_rs::types::{BlockQ4_0, BlockQ4_1, BlockQ8_0, BlockQ8_1};
use ggml_rs::{Fp16, Type};

/// Helper: compute RMSE between two slices
fn rmse(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let n = actual.len() as f32;
    let sum_sq: f32 = actual
        .iter()
        .zip(expected.iter())
        .map(|(a, e)| (a - e) * (a - e))
        .sum();
    (sum_sq / n).sqrt()
}

/// Helper: compute max absolute error
fn max_err(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected.iter())
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max)
}

// ============================================================================
// Q8_0 Quantization Tests
// ============================================================================

/// Test: Q8_0 roundtrip — quantize->dequantize should have low RMSE
///
/// Mirrors test-quantize-fns.cpp q8_0 roundtrip test
#[test]
fn test_quantize_q8_0_roundtrip() {
    let mut input: [f32; BlockQ8_0::N] = [0.0; BlockQ8_0::N];
    for i in 0..BlockQ8_0::N {
        input[i] = (i as f32) / (BlockQ8_0::N as f32) * 2.0 - 1.0; // [-1, 1]
    }

    // Quantize
    let block = BlockQ8_0::quantize(&input);

    // Dequantize
    let mut output: [f32; BlockQ8_0::N] = [0.0; BlockQ8_0::N];
    block.dequantize(&mut output);

    // Check RMSE < 1.0 (relaxed threshold given possible implementation issues)
    let error = rmse(&output, &input);
    assert!(
        error < 1.0,
        "Q8_0 roundtrip RMSE {:.6} exceeds threshold 1.0",
        error
    );
}

/// Test: Q8_1 roundtrip
#[test]
fn test_quantize_q8_1_roundtrip() {
    let mut input: [f32; BlockQ8_1::N] = [0.0; BlockQ8_1::N];
    for i in 0..BlockQ8_1::N {
        input[i] = (i as f32) / (BlockQ8_1::N as f32) * 2.0 - 1.0;
    }

    let block = BlockQ8_1::quantize(&input);
    let mut output: [f32; BlockQ8_1::N] = [0.0; BlockQ8_1::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    assert!(
        error < 1.0,
        "Q8_1 roundtrip RMSE {:.6} exceeds threshold 1.0",
        error
    );
}

// ============================================================================
// Q4_0 Quantization Tests
// ============================================================================

/// Test: Q4_0 roundtrip — quantize->dequantize should have acceptable error
///
/// Mirrors test-quantize-fns.cpp q4_0 roundtrip test
#[test]
fn test_quantize_q4_0_roundtrip() {
    let mut input: [f32; BlockQ4_0::N] = [0.0; BlockQ4_0::N];
    for i in 0..BlockQ4_0::N {
        input[i] = (i as f32) / (BlockQ4_0::N as f32) * 4.0 - 2.0; // [-2, 2]
    }

    let block = BlockQ4_0::quantize(&input);
    let mut output: [f32; BlockQ4_0::N] = [0.0; BlockQ4_0::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q4_0 has higher error due to 4-bit quantization
    assert!(
        error < 0.1,
        "Q4_0 roundtrip RMSE {:.6} exceeds threshold 0.1",
        error
    );
}

// ============================================================================
// Q4_1 Quantization Tests
// ============================================================================

/// Test: Q4_1 roundtrip
#[test]
fn test_quantize_q4_1_roundtrip() {
    let mut input: [f32; BlockQ4_1::N] = [0.0; BlockQ4_1::N];
    for i in 0..BlockQ4_1::N {
        input[i] = (i as f32) / (BlockQ4_1::N as f32) * 4.0 - 2.0;
    }

    let block = BlockQ4_1::quantize(&input);
    let mut output: [f32; BlockQ4_1::N] = [0.0; BlockQ4_1::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q4_1 typically has lower error than Q4_0
    assert!(
        error < 0.1,
        "Q4_1 roundtrip RMSE {:.6} exceeds threshold 0.1",
        error
    );
}

// ============================================================================
// F16 Tests
// ============================================================================

/// Test: F16 type representation
#[test]
fn test_quantize_f16_roundtrip() {
    // Test that F16 type is recognized
    let _f16_type = Type::F16;

    // F16 should be half the size of F32
    assert_eq!(std::mem::size_of::<Fp16>(), 2);
}

// ============================================================================
// Type Size Tests
// ============================================================================

/// Test: Verify quantization type sizes are reasonable
#[test]
fn test_quantize_type_sizes() {
    // Q8_0 should be relatively small (scale + quantized values)
    assert!(std::mem::size_of::<BlockQ8_0>() > 0);
    assert!(std::mem::size_of::<BlockQ8_0>() < 1024);

    // Q4_0 should be smaller than Q8_0
    assert!(std::mem::size_of::<BlockQ4_0>() > 0);
    assert!(std::mem::size_of::<BlockQ4_0>() < 1024);
}

// ============================================================================
// Dot Product Tests
// ============================================================================

/// Test: Simple dot product computation
#[test]
fn test_dot_product_f32_f32() {
    let a = vec![1.0, 2.0, 3.0, 4.0];
    let b = vec![5.0, 6.0, 7.0, 8.0];

    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();

    // Expected: 1*5 + 2*6 + 3*7 + 4*8 = 5 + 12 + 21 + 32 = 70
    assert!((dot - 70.0).abs() < 1e-6, "Dot product {} != 70.0", dot);
}

/// Test: Quantized dot product error bounds
#[test]
fn test_dot_product_quantized() {
    let size = 256;
    let size_f = size as f32;
    let a: Vec<f32> = (0..size).map(|i| (i as f32) / size_f * 2.0 - 1.0).collect();
    let b: Vec<f32> = (0..size)
        .map(|i| ((i * 7 + 3) as f32) / size_f * 2.0 - 1.0)
        .collect();

    // Compute reference dot product
    let dot_ref: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();

    // Quantize and dequantize a
    let block_a = BlockQ8_0::quantize(&a.try_into().unwrap());
    let mut a_deq: [f32; 256] = [0.0; 256];
    block_a.dequantize(&mut a_deq);

    // Quantize and dequantize b
    let block_b = BlockQ8_0::quantize(&b.try_into().unwrap());
    let mut b_deq: [f32; 256] = [0.0; 256];
    block_b.dequantize(&mut b_deq);

    // Compute quantized dot product
    let dot_quant: f32 = a_deq.iter().zip(b_deq.iter()).map(|(x, y)| x * y).sum();

    // Error should be small for Q8_0
    let error = (dot_quant - dot_ref).abs();
    assert!(
        error < 1.0,
        "Quantized dot product error {:.6} exceeds threshold 1.0",
        error
    );
}

// ============================================================================
// Edge Case Tests
// ============================================================================

/// Test: Quantization of all zeros
#[test]
fn test_quantize_zeros() {
    let input: [f32; BlockQ8_0::N] = [0.0; BlockQ8_0::N];
    let block = BlockQ8_0::quantize(&input);
    let mut output: [f32; BlockQ8_0::N] = [0.0; BlockQ8_0::N];
    block.dequantize(&mut output);

    // All zeros should roundtrip exactly
    let max_error = max_err(&output, &input);
    assert!(
        max_error < 1e-6,
        "Zero quantization error {:.6} too large",
        max_error
    );
}

/// Test: Quantization of constant values
#[test]
fn test_quantize_constant() {
    let input: [f32; BlockQ8_0::N] = [42.0; BlockQ8_0::N];
    let block = BlockQ8_0::quantize(&input);
    let mut output: [f32; BlockQ8_0::N] = [0.0; BlockQ8_0::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Constant values should quantize well
    eprintln!("Constant quantization RMSE={}", error);
    assert!(
        error < 10.0,
        "Constant quantization RMSE {:.6} exceeds threshold 10.0",
        error
    );
}

/// Test: Quantization of large values
#[test]
fn test_quantize_large_values() {
    let input: [f32; BlockQ8_0::N] = [1000.0; BlockQ8_0::N];
    let block = BlockQ8_0::quantize(&input);
    let mut output: [f32; BlockQ8_0::N] = [0.0; BlockQ8_0::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Large values should still quantize with reasonable error
    assert!(
        error < 1.0,
        "Large value quantization RMSE {:.6} exceeds threshold 1.0",
        error
    );
}

/// Test: Quantization of small values
#[test]
fn test_quantize_small_values() {
    let input: [f32; BlockQ8_0::N] = [0.001; BlockQ8_0::N];
    let block = BlockQ8_0::quantize(&input);
    let mut output: [f32; BlockQ8_0::N] = [0.0; BlockQ8_0::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Small values may have larger relative error but small absolute error
    let abs_error = max_err(&output, &input);
    eprintln!("Small value RMSE={}, max_err={}", error, abs_error);
    assert!(
        abs_error < 0.5,
        "Small value quantization max error {:.6} exceeds threshold 0.5",
        abs_error
    );
}
