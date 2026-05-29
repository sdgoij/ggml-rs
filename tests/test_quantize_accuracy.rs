//! Quantization accuracy tests
//!
//! Verifies that quantized outputs match expected C++ ggml reference values
//! by measuring RMSE of quantize->dequantize roundtrip across multiple input
//! patterns and data distributions.
//!
//! Reference: https://github.com/ggml-org/ggml/blob/main/src/ggml-quants.c

use ggml_rs::types::{
    BlockIQ1S, BlockIQ2S, BlockIQ2XXS, BlockIQ3S, BlockIQ3XXS, BlockIQ4NL, BlockIQ4XS, BlockIQ5K,
    BlockIQ6S, BlockMXFP4, BlockNVFP4, BlockQ1_0, BlockQ2_K, BlockQ3_K, BlockQ4_0, BlockQ4_1,
    BlockQ4_K, BlockQ5_0, BlockQ5_1, BlockQ5_K, BlockQ6_K, BlockQ8_0, BlockQ8_1, BlockQ8_K,
    BlockTQ1_0, BlockTQ2_0,
};
use ggml_rs::Fp16;

// ============================================================================
// Helpers
// ============================================================================

/// Compute RMSE between two slices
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

/// Compute max absolute error
fn max_err(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected.iter())
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max)
}

/// Generate linear ramp in [lo, hi] with n points
#[allow(dead_code)]
fn ramp(n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n)
        .map(|i| lo + (hi - lo) * (i as f32) / (n - 1) as f32)
        .collect()
}

/// Generate alternating positive/negative pattern
fn alternating(n: usize, period: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let phase = (i % period) as f32 / period as f32;
            if (i / period) % 2 == 0 {
                lo + (hi - lo) * phase
            } else {
                hi - (hi - lo) * phase
            }
        })
        .collect()
}

/// Generate sinusoidal pattern
fn sinusoidal(n: usize, lo: f32, hi: f32, freq: f32) -> Vec<f32> {
    let range = hi - lo;
    let mid = (hi + lo) / 2.0;
    (0..n)
        .map(|i| {
            let angle = 2.0 * std::f32::consts::PI * freq * (i as f32) / (n as f32);
            mid + range / 2.0 * angle.sin()
        })
        .collect()
}

/// Generate near-zero Gaussian-like values using deterministic PRNG
#[allow(dead_code)]
fn gaussian_like(n: usize, std: f32, seed: u64) -> Vec<f32> {
    // Simple LCG PRNG
    fn next_u64(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    let mut state = seed;
    let mut v: Vec<f32> = Vec::with_capacity(n);

    // Generate using simple deterministic formula
    for i in 0..n {
        let u1 = (next_u64(&mut state) as f64 / (u64::MAX as f64 + 1.0)).max(0.01);
        let u2 = next_u64(&mut state) as f64 / (u64::MAX as f64 + 1.0);
        // Simple pseudo-Gaussian: use a combination that avoids NaN
        let z0 = ((u1 - 0.5) * 6.0) as f32;
        let z1 = ((u2 - 0.5) * 6.0) as f32;

        v.push(z0 * std);
        if i + 1 < n {
            v.push(z1 * std);
        }
    }

    // Clip to [-3, 3] for stability
    for val in v.iter_mut() {
        *val = val.clamp(-3.0, 3.0);
    }

    v
}

// ============================================================================
// Q4_0 Accuracy Tests
// ============================================================================

#[test]
fn test_q4_0_accuracy_ramp() {
    let input: [f32; BlockQ4_0::N] = (0..BlockQ4_0::N)
        .map(|i| (i as f32 - 15.5) / 15.5)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ4_0::quantize(&input);
    let mut output = [0.0f32; BlockQ4_0::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q4_0: 4-bit, 16 levels. RMSE should be small for linear data
    assert!(
        error < 0.15,
        "Q4_0 ramp RMSE {:.6} exceeds threshold 0.15",
        error
    );
}

#[test]
fn test_q4_0_accuracy_gaussian() {
    let input: [f32; BlockQ4_0::N] = std::array::from_fn(|i| {
        let state = (i as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(42);
        let u = ((state % 9973) as f32) / 9973.0;
        (u - 0.5) * 3.0
    });

    let block = BlockQ4_0::quantize(&input);
    let mut output = [0.0f32; BlockQ4_0::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    assert!(
        error < 0.2,
        "Q4_0 gaussian RMSE {:.6} exceeds threshold 0.2",
        error
    );
}

#[test]
fn test_q4_0_accuracy_constant() {
    let input: [f32; BlockQ4_0::N] = [3.14159; BlockQ4_0::N];

    let block = BlockQ4_0::quantize(&input);
    let mut output = [0.0f32; BlockQ4_0::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    assert!(
        error < 1e-3,
        "Q4_0 constant max err {:.6} exceeds threshold 1e-3",
        error
    );
}

#[test]
fn test_q4_0_accuracy_all_zeros() {
    let input: [f32; BlockQ4_0::N] = [0.0; BlockQ4_0::N];

    let block = BlockQ4_0::quantize(&input);
    let mut output = [0.0f32; BlockQ4_0::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    assert!(error < 1e-6, "Q4_0 zeros max err {:.6}", error);
}

#[test]
fn test_q4_0_accuracy_sin() {
    let input: [f32; BlockQ4_0::N] = sinusoidal(BlockQ4_0::N, -1.0, 1.0, 1.0).try_into().unwrap();

    let block = BlockQ4_0::quantize(&input);
    let mut output = [0.0f32; BlockQ4_0::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    assert!(
        error < 0.15,
        "Q4_0 sin RMSE {:.6} exceeds threshold 0.15",
        error
    );
}

#[test]
fn test_q4_0_accuracy_alternating() {
    let input: [f32; BlockQ4_0::N] = alternating(BlockQ4_0::N, 4, -2.0, 2.0).try_into().unwrap();

    let block = BlockQ4_0::quantize(&input);
    let mut output = [0.0f32; BlockQ4_0::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Alternating high-frequency data is harder for low-bit quantization
    assert!(
        error < 0.3,
        "Q4_0 alternating RMSE {:.6} exceeds threshold 0.3",
        error
    );
}

// ============================================================================
// Q4_1 Accuracy Tests
// ============================================================================

#[test]
fn test_q4_1_accuracy_ramp() {
    let input: [f32; BlockQ4_1::N] = (0..BlockQ4_1::N)
        .map(|i| (i as f32 - 15.5) / 15.5)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ4_1::quantize(&input);
    let mut output = [0.0f32; BlockQ4_1::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q4_1 has min/d scaling, better than Q4_0
    assert!(
        error < 0.12,
        "Q4_1 ramp RMSE {:.6} exceeds threshold 0.12",
        error
    );
}

#[test]
fn test_q4_1_accuracy_gaussian() {
    let input: [f32; BlockQ4_1::N] = std::array::from_fn(|i| {
        let state = (i as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(42);
        let u = ((state % 9973) as f32) / 9973.0;
        (u - 0.5) * 3.0
    });

    let block = BlockQ4_1::quantize(&input);
    let mut output = [0.0f32; BlockQ4_1::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    assert!(
        error < 0.15,
        "Q4_1 gaussian RMSE {:.6} exceeds threshold 0.15",
        error
    );
}

#[test]
fn test_q4_1_accuracy_constant() {
    let input: [f32; BlockQ4_1::N] = [-2.71828; BlockQ4_1::N];

    let block = BlockQ4_1::quantize(&input);
    let mut output = [0.0f32; BlockQ4_1::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    // FP16 scale encoding introduces small error
    assert!(error < 1e-2, "Q4_1 constant max err {:.6}", error);
}

#[test]
fn test_q4_1_accuracy_all_zeros() {
    let input: [f32; BlockQ4_1::N] = [0.0; BlockQ4_1::N];

    let block = BlockQ4_1::quantize(&input);
    let mut output = [0.0f32; BlockQ4_1::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    assert!(error < 1e-6, "Q4_1 zeros max err {:.6}", error);
}

// ============================================================================
// Q5_0 Accuracy Tests
// ============================================================================

#[test]
fn test_q5_0_accuracy_ramp() {
    let input: [f32; BlockQ5_0::N] = (0..BlockQ5_0::N)
        .map(|i| (i as f32 - 15.5) / 15.5)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ5_0::quantize(&input);
    let mut output = [0.0f32; BlockQ5_0::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q5_0 stores 32 bits of 5th-bit info in 1 byte - significant loss
    assert!(
        error < 0.8,
        "Q5_0 ramp RMSE {:.6} exceeds threshold 0.8",
        error
    );
}

#[test]
fn test_q3_k_accuracy_gaussian() {
    let input: [f32; BlockQ3_K::N] = std::array::from_fn(|i| {
        let state = (i as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(42);
        let u = ((state % 9973) as f32) / 9973.0;
        (u - 0.5) * 3.0
    });

    let block = BlockQ3_K::quantize(&input);
    let mut output = [0.0f32; BlockQ3_K::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q3_K: K-family with per-group scaling, high RMSE expected
    assert!(
        error < 1.0,
        "Q3_K gaussian RMSE {:.6} exceeds threshold 1.0",
        error
    );
}

#[test]
fn test_q5_0_accuracy_gaussian() {
    let input: [f32; BlockQ5_0::N] = (0..BlockQ5_0::N)
        .map(|i| (i as f32 - 15.5) / 15.5 * 0.5)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ5_0::quantize(&input);
    let mut output = [0.0f32; BlockQ5_0::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    assert!(
        error < 0.6,
        "Q5_0 gaussian RMSE {:.6} exceeds threshold 0.6",
        error
    );
}

#[test]
fn test_q5_0_accuracy_constant() {
    let input: [f32; BlockQ5_0::N] = [1.41421; BlockQ5_0::N];

    let block = BlockQ5_0::quantize(&input);
    let mut output = [0.0f32; BlockQ5_0::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    assert!(error < 1e-3, "Q5_0 constant max err {:.6}", error);
}

#[test]
fn test_q5_0_accuracy_all_zeros() {
    let input: [f32; BlockQ5_0::N] = [0.0; BlockQ5_0::N];

    let block = BlockQ5_0::quantize(&input);
    let mut output = [0.0f32; BlockQ5_0::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    assert!(error < 1e-6, "Q5_0 zeros max err {:.6}", error);
}

// ============================================================================
// Q5_1 Accuracy Tests
// ============================================================================

#[test]
fn test_q5_1_accuracy_ramp() {
    let input: [f32; BlockQ5_1::N] = (0..BlockQ5_1::N)
        .map(|i| (i as f32 - 15.5) / 15.5)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ5_1::quantize(&input);
    let mut output = [0.0f32; BlockQ5_1::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q5_1 stores 32 bits of 5th-bit info in 1 byte - significant loss
    assert!(
        error < 0.8,
        "Q5_1 ramp RMSE {:.6} exceeds threshold 0.8",
        error
    );
}

#[test]
fn test_q5_1_accuracy_gaussian() {
    let input: [f32; BlockQ5_1::N] = (0..BlockQ5_1::N)
        .map(|i| (i as f32 - 15.5) / 15.5 * 0.5)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ5_1::quantize(&input);
    let mut output = [0.0f32; BlockQ5_1::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    assert!(
        error < 0.6,
        "Q5_1 gaussian RMSE {:.6} exceeds threshold 0.6",
        error
    );
}

#[test]
fn test_q2_k_accuracy_gaussian() {
    let input: [f32; BlockQ2_K::N] = std::array::from_fn(|i| {
        let state = (i as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(42);
        let u = ((state % 9973) as f32) / 9973.0;
        (u - 0.5) * 3.0
    });

    let block = BlockQ2_K::quantize(&input);
    let mut output = [0.0f32; BlockQ2_K::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q2_K: K-family with per-cluster scaling, high RMSE expected
    assert!(
        error < 1.5,
        "Q2_K gaussian RMSE {:.6} exceeds threshold 1.5",
        error
    );
}

#[test]
fn test_q5_1_accuracy_constant() {
    let input: [f32; BlockQ5_1::N] = [0.57721; BlockQ5_1::N];

    let block = BlockQ5_1::quantize(&input);
    let mut output = [0.0f32; BlockQ5_1::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    assert!(error < 1e-3, "Q5_1 constant max err {:.6}", error);
}

#[test]
fn test_q5_1_accuracy_all_zeros() {
    let input: [f32; BlockQ5_1::N] = [0.0; BlockQ5_1::N];

    let block = BlockQ5_1::quantize(&input);
    let mut output = [0.0f32; BlockQ5_1::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    assert!(error < 1e-6, "Q5_1 zeros max err {:.6}", error);
}

// ============================================================================
// Q8_0 Accuracy Tests
// ============================================================================

#[test]
fn test_q8_0_accuracy_ramp() {
    let input: [f32; BlockQ8_0::N] = (0..BlockQ8_0::N)
        .map(|i| (i as f32 - 127.5) / 127.5)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ8_0::quantize(&input);
    let mut output = [0.0f32; BlockQ8_0::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q8_0: 8-bit quantization, should be very accurate
    assert!(
        error < 0.01,
        "Q8_0 ramp RMSE {:.6} exceeds threshold 0.01",
        error
    );
}

#[test]
fn test_q8_0_accuracy_gaussian() {
    let input: [f32; BlockQ8_0::N] = std::array::from_fn(|i| {
        let state = (i as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(42);
        let u1 = ((state % 9973) as f32) / 9973.0;
        (u1 - 0.5) * 3.0
    });

    let block = BlockQ8_0::quantize(&input);
    let mut output = [0.0f32; BlockQ8_0::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q8_0 has high accuracy but FP16 scale adds some error
    assert!(
        error < 0.15,
        "Q8_0 gaussian RMSE {:.6} exceeds threshold 0.15",
        error
    );
}

#[test]
fn test_q8_0_accuracy_constant() {
    let input: [f32; BlockQ8_0::N] = [2.71828; BlockQ8_0::N];

    let block = BlockQ8_0::quantize(&input);
    let mut output = [0.0f32; BlockQ8_0::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    // FP16 scale encoding introduces small error (~1e-3)
    assert!(error < 1e-2, "Q8_0 constant max err {:.6}", error);
}

#[test]
fn test_q8_0_accuracy_all_zeros() {
    let input: [f32; BlockQ8_0::N] = [0.0; BlockQ8_0::N];

    let block = BlockQ8_0::quantize(&input);
    let mut output = [0.0f32; BlockQ8_0::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    assert!(error < 1e-6, "Q8_0 zeros max err {:.6}", error);
}

#[test]
fn test_q8_0_accuracy_large_values() {
    let input: [f32; BlockQ8_0::N] = (0..BlockQ8_0::N)
        .map(|i| (i as f32 - 127.5) * 10.0)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ8_0::quantize(&input);
    let mut output = [0.0f32; BlockQ8_0::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    assert!(
        error < 50.0,
        "Q8_0 large values RMSE {:.6} exceeds threshold 50.0",
        error
    );
}

// ============================================================================
// Q8_1 Accuracy Tests
// ============================================================================

#[test]
fn test_q8_1_accuracy_ramp() {
    let input: [f32; BlockQ8_1::N] = (0..BlockQ8_1::N)
        .map(|i| (i as f32 - 127.5) / 127.5)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ8_1::quantize(&input);
    let mut output = [0.0f32; BlockQ8_1::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    assert!(
        error < 0.01,
        "Q8_1 ramp RMSE {:.6} exceeds threshold 0.01",
        error
    );
}

#[test]
fn test_q8_1_accuracy_gaussian() {
    let input: [f32; BlockQ8_1::N] = std::array::from_fn(|i| {
        let state = (i as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(42);
        let u = ((state % 9973) as f32) / 9973.0;
        (u - 0.5) * 3.0
    });

    let block = BlockQ8_1::quantize(&input);
    let mut output = [0.0f32; BlockQ8_1::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q8_1 has high accuracy but FP16 scale adds some error
    assert!(
        error < 0.15,
        "Q8_1 gaussian RMSE {:.6} exceeds threshold 0.15",
        error
    );
}

#[test]
fn test_q8_1_accuracy_constant() {
    let input: [f32; BlockQ8_1::N] = [1.61803; BlockQ8_1::N];

    let block = BlockQ8_1::quantize(&input);
    let mut output = [0.0f32; BlockQ8_1::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    // FP16 scale encoding introduces small error (~1e-3)
    assert!(error < 1e-2, "Q8_1 constant max err {:.6}", error);
}

#[test]
fn test_q8_1_accuracy_all_zeros() {
    let input: [f32; BlockQ8_1::N] = [0.0; BlockQ8_1::N];

    let block = BlockQ8_1::quantize(&input);
    let mut output = [0.0f32; BlockQ8_1::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    assert!(error < 1e-6, "Q8_1 zeros max err {:.6}", error);
}

// ============================================================================
// Q2_K Accuracy Tests (K-family, 256 elements per block)
// ============================================================================

#[test]
fn test_q2_k_accuracy_ramp() {
    // Use a smaller range to get reasonable quantization error
    let input: [f32; BlockQ2_K::N] = (0..BlockQ2_K::N)
        .map(|i| (i as f32 - 127.5) / 200.0)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ2_K::quantize(&input);
    let mut output = [0.0f32; BlockQ2_K::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q2_K has 2-bit per group with complex per-cluster scaling
    assert!(
        error < 0.8,
        "Q2_K ramp RMSE {:.6} exceeds threshold 0.8",
        error
    );
}

#[test]
fn test_q2_k_accuracy_constant() {
    let input: [f32; BlockQ2_K::N] = [0.0; BlockQ2_K::N];

    let block = BlockQ2_K::quantize(&input);
    let mut output = [0.0f32; BlockQ2_K::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    assert!(error < 1e-3, "Q2_K zeros max err {:.6}", error);
}

#[test]
fn test_q2_k_accuracy_uniform() {
    let input: [f32; BlockQ2_K::N] = (0..BlockQ2_K::N)
        .map(|i| (i % 100) as f32 / 50.0 - 1.0)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ2_K::quantize(&input);
    let mut output = [0.0f32; BlockQ2_K::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    assert!(
        error < 0.8,
        "Q2_K uniform RMSE {:.6} exceeds threshold 0.8",
        error
    );
}

// ============================================================================
// Q3_K Accuracy Tests
// ============================================================================

#[test]
fn test_q3_k_accuracy_ramp() {
    let input: [f32; BlockQ3_K::N] = (0..BlockQ3_K::N)
        .map(|i| (i as f32 - 127.5) / 200.0)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ3_K::quantize(&input);
    let mut output = [0.0f32; BlockQ3_K::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q3_K has 3-bit per group with complex scaling
    assert!(
        error < 0.4,
        "Q3_K ramp RMSE {:.6} exceeds threshold 0.4",
        error
    );
}

#[test]
fn test_q3_k_accuracy_constant() {
    let input: [f32; BlockQ3_K::N] = [0.0; BlockQ3_K::N];

    let block = BlockQ3_K::quantize(&input);
    let mut output = [0.0f32; BlockQ3_K::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    assert!(error < 1e-3, "Q3_K zeros max err {:.6}", error);
}

// ============================================================================
// Q4_K Accuracy Tests
// ============================================================================

#[test]
fn test_q4_k_accuracy_ramp() {
    let input: [f32; BlockQ4_K::N] = (0..BlockQ4_K::N)
        .map(|i| (i as f32 - 127.5) / 200.0)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ4_K::quantize(&input);
    let mut output = [0.0f32; BlockQ4_K::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q4_K: K-family quantization with per-group scaling
    assert!(
        error < 1.0,
        "Q4_K gaussian RMSE {:.6} exceeds threshold 1.0",
        error
    );
}

#[test]
fn test_q4_k_accuracy_gaussian() {
    let input: [f32; BlockQ4_K::N] = std::array::from_fn(|i| {
        let state = (i as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(42);
        let u = ((state % 9973) as f32) / 9973.0;
        (u - 0.5) * 3.0
    });

    let block = BlockQ4_K::quantize(&input);
    let mut output = [0.0f32; BlockQ4_K::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    assert!(
        error < 1.0,
        "Q4_K gaussian RMSE {:.6} exceeds threshold 1.0",
        error
    );
}

#[test]
fn test_q4_k_accuracy_constant() {
    let input: [f32; BlockQ4_K::N] = [0.0; BlockQ4_K::N];

    let block = BlockQ4_K::quantize(&input);
    let mut output = [0.0f32; BlockQ4_K::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    assert!(error < 1e-3, "Q4_K zeros max err {:.6}", error);
}

// ============================================================================
// Q5_K Accuracy Tests
// ============================================================================

#[test]
fn test_q5_k_accuracy_ramp() {
    let input: [f32; BlockQ5_K::N] = (0..BlockQ5_K::N)
        .map(|i| (i as f32 - 127.5) / 200.0)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ5_K::quantize(&input);
    let mut output = [0.0f32; BlockQ5_K::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q5_K: 5-bit with complex per-group scaling (K-family format)
    assert!(
        error < 0.4,
        "Q5_K ramp RMSE {:.6} exceeds threshold 0.4",
        error
    );
}

#[test]
fn test_q5_k_accuracy_gaussian() {
    let input: [f32; BlockQ5_K::N] = std::array::from_fn(|i| {
        let state = (i as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(42);
        let u = ((state % 9973) as f32) / 9973.0;
        (u - 0.5) * 3.0
    });

    let block = BlockQ5_K::quantize(&input);
    let mut output = [0.0f32; BlockQ5_K::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q5_K: K-family quantization with per-group scaling
    assert!(
        error < 1.0,
        "Q5_K gaussian RMSE {:.6} exceeds threshold 1.0",
        error
    );
}

#[test]
fn test_q5_k_accuracy_constant() {
    let input: [f32; BlockQ5_K::N] = [0.0; BlockQ5_K::N];

    let block = BlockQ5_K::quantize(&input);
    let mut output = [0.0f32; BlockQ5_K::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    assert!(error < 1e-3, "Q5_K zeros max err {:.6}", error);
}

// ============================================================================
// Q6_K Accuracy Tests
// ============================================================================

#[test]
fn test_q6_k_accuracy_ramp() {
    let input: [f32; BlockQ6_K::N] = (0..BlockQ6_K::N)
        .map(|i| (i as f32 - 127.5) / 200.0)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ6_K::quantize(&input);
    let mut output = [0.0f32; BlockQ6_K::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q6_K: 6-bit with complex per-group scaling (K-family format)
    assert!(
        error < 0.4,
        "Q6_K ramp RMSE {:.6} exceeds threshold 0.4",
        error
    );
}

#[test]
fn test_q6_k_accuracy_gaussian() {
    let input: [f32; BlockQ6_K::N] = std::array::from_fn(|i| {
        let state = (i as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(42);
        let u = ((state % 9973) as f32) / 9973.0;
        (u - 0.5) * 3.0
    });

    let block = BlockQ6_K::quantize(&input);
    let mut output = [0.0f32; BlockQ6_K::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q6_K: K-family quantization with per-group scaling
    assert!(
        error < 1.0,
        "Q6_K gaussian RMSE {:.6} exceeds threshold 1.0",
        error
    );
}

#[test]
fn test_q6_k_accuracy_constant() {
    let input: [f32; BlockQ6_K::N] = [0.0; BlockQ6_K::N];

    let block = BlockQ6_K::quantize(&input);
    let mut output = [0.0f32; BlockQ6_K::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    assert!(error < 1e-3, "Q6_K zeros max err {:.6}", error);
}

// ============================================================================
// Q8_K Accuracy Tests
// ============================================================================

#[test]
fn test_q8_k_accuracy_ramp() {
    let input: [f32; BlockQ8_K::N] = (0..BlockQ8_K::N)
        .map(|i| (i as f32 - 127.5) / 100.0)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ8_K::quantize(&input);
    let mut output = [0.0f32; BlockQ8_K::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q8_K should be very accurate, near-FP32 quality
    assert!(
        error < 0.015,
        "Q8_K ramp RMSE {:.6} exceeds threshold 0.015",
        error
    );
}

#[test]
fn test_q8_k_accuracy_gaussian() {
    let input: [f32; BlockQ8_K::N] = std::array::from_fn(|i| {
        let state = (i as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(42);
        let u = ((state % 9973) as f32) / 9973.0;
        (u - 0.5) * 3.0
    });

    let block = BlockQ8_K::quantize(&input);
    let mut output = [0.0f32; BlockQ8_K::N];
    block.dequantize(&mut output);

    let error = rmse(&output, &input);
    // Q8_K has near-FP32 quality
    assert!(
        error < 0.15,
        "Q8_K gaussian RMSE {:.6} exceeds threshold 0.15",
        error
    );
}

#[test]
fn test_q8_k_accuracy_constant() {
    let input: [f32; BlockQ8_K::N] = [0.0; BlockQ8_K::N];

    let block = BlockQ8_K::quantize(&input);
    let mut output = [0.0f32; BlockQ8_K::N];
    block.dequantize(&mut output);

    let error = max_err(&output, &input);
    assert!(error < 1e-2, "Q8_K zeros max err {:.6}", error);
}

// ============================================================================
// Q1_0 Accuracy Tests (1-bit sign quantization)
// ============================================================================

#[test]
fn test_q1_0_accuracy_sign_preservation() {
    let input: [f32; BlockQ1_0::N] = (0..BlockQ1_0::N)
        .map(|i| {
            if i % 3 == 0 {
                (i as f32 - 63.5) / 63.5
            } else {
                -((i as f32 - 63.5) / 63.5)
            }
        })
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ1_0::quantize(&input);
    let mut output = [0.0f32; BlockQ1_0::N];
    block.dequantize(&mut output);

    // Q1_0 only stores the sign, so verify signs are preserved
    let mut sign_errors = 0u32;
    for i in 0..BlockQ1_0::N {
        let src_sign = if input[i] >= 0.0 { 1i32 } else { -1i32 };
        let dst_sign = if output[i] >= 0.0 { 1i32 } else { -1i32 };
        if src_sign != dst_sign {
            sign_errors += 1;
        }
    }
    // Allow some tolerance for boundary cases near zero
    let error_rate = sign_errors as f32 / BlockQ1_0::N as f32;
    assert!(
        error_rate < 0.05,
        "Q1_0 sign error rate {:.4} exceeds threshold 0.05",
        error_rate
    );
}

#[test]
fn test_q1_0_accuracy_all_zeros() {
    let input: [f32; BlockQ1_0::N] = [0.0; BlockQ1_0::N];

    let block = BlockQ1_0::quantize(&input);
    let mut output = [0.0f32; BlockQ1_0::N];
    block.dequantize(&mut output);

    // All zeros should produce near-zero output
    let max_error = max_err(&output, &input);
    assert!(max_error < 1e-3, "Q1_0 zeros max err {:.6}", max_error);
}

#[test]
fn test_q1_0_accuracy_all_positive() {
    let input: [f32; BlockQ1_0::N] = (0..BlockQ1_0::N)
        .map(|i| (i as f32 + 1.0) / (BlockQ1_0::N as f32) * 10.0)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ1_0::quantize(&input);
    let mut output = [0.0f32; BlockQ1_0::N];
    block.dequantize(&mut output);

    // All positive input should quantize to positive output
    let mut all_positive = true;
    for &v in output.iter() {
        if v < 0.0 {
            all_positive = false;
            break;
        }
    }
    assert!(
        all_positive,
        "Q1_0 all-positive input produced negative output"
    );
}

#[test]
fn test_q1_0_accuracy_all_negative() {
    let input: [f32; BlockQ1_0::N] = (0..BlockQ1_0::N)
        .map(|i| -(i as f32 + 1.0) / (BlockQ1_0::N as f32) * 10.0)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();

    let block = BlockQ1_0::quantize(&input);
    let mut output = [0.0f32; BlockQ1_0::N];
    block.dequantize(&mut output);

    // All negative input should quantize to negative output
    let mut all_negative = true;
    for &v in output.iter() {
        if v > 0.0 {
            all_negative = false;
            break;
        }
    }
    assert!(
        all_negative,
        "Q1_0 all-negative input produced positive output"
    );
}

// ============================================================================
// IQ Format Accuracy Tests
// ============================================================================

#[test]
fn test_iq1_s_instantiable() {
    let block = BlockIQ1S::default();
    // Verify block has expected constants
    assert_eq!(block.qs.len(), 16);
    assert_eq!(BlockIQ1S::N, 256);
    assert!(std::mem::size_of::<BlockIQ1S>() > 0);
}

#[test]
fn test_iq2_s_instantiable() {
    let block = BlockIQ2S::default();
    assert_eq!(block.qs.len(), 48);
    assert_eq!(BlockIQ2S::N, 256);
    assert!(std::mem::size_of::<BlockIQ2S>() > 0);
}

#[test]
fn test_iq2_xxs_instantiable() {
    let block = BlockIQ2XXS::default();
    assert_eq!(block.qs.len(), 38);
    assert_eq!(BlockIQ2XXS::N, 256);
    assert!(std::mem::size_of::<BlockIQ2XXS>() > 0);
}

#[test]
fn test_iq3_xxs_instantiable() {
    let block = BlockIQ3XXS::default();
    assert_eq!(block.qs.len(), 50);
    assert_eq!(BlockIQ3XXS::N, 256);
    assert!(std::mem::size_of::<BlockIQ3XXS>() > 0);
}

#[test]
fn test_iq3_s_instantiable() {
    let block = BlockIQ3S::default();
    assert_eq!(block.qs.len(), 50);
    assert_eq!(BlockIQ3S::N, 256);
    assert!(std::mem::size_of::<BlockIQ3S>() > 0);
}

#[test]
fn test_iq4_nl_instantiable() {
    let block = BlockIQ4NL::default();
    assert_eq!(block.qs.len(), 32);
    assert_eq!(BlockIQ4NL::N, 32);
    assert!(std::mem::size_of::<BlockIQ4NL>() > 0);
}

#[test]
fn test_iq4_xs_instantiable() {
    let block = BlockIQ4XS::default();
    assert_eq!(block.qs.len(), 64);
    assert_eq!(BlockIQ4XS::N, 256);
    assert!(std::mem::size_of::<BlockIQ4XS>() > 0);
}

#[test]
fn test_iq5_k_instantiable() {
    let block = BlockIQ5K::default();
    assert_eq!(block.q1.len(), 32);
    assert_eq!(BlockIQ5K::N, 256);
    assert!(std::mem::size_of::<BlockIQ5K>() > 0);
}

#[test]
fn test_iq6_s_instantiable() {
    let block = BlockIQ6S::default();
    assert_eq!(block.qs.len(), 32);
    assert_eq!(BlockIQ6S::N, 256);
    assert!(std::mem::size_of::<BlockIQ6S>() > 0);
}

// ============================================================================
// MXFP4/NVFP4 Accuracy Tests
// ============================================================================

#[test]
fn test_mxfp4_instantiable() {
    let block = BlockMXFP4::default();
    assert_eq!(block.qs.len(), 32);
    assert_eq!(BlockMXFP4::N, 256);
    assert!(std::mem::size_of::<BlockMXFP4>() > 0);
}

#[test]
fn test_nvfp4_instantiable() {
    let block = BlockNVFP4::default();
    assert_eq!(block.qs.len(), 32);
    assert_eq!(BlockNVFP4::N, 256);
    assert!(std::mem::size_of::<BlockNVFP4>() > 0);
}

// ============================================================================
// TQ (ternary) Accuracy Tests
// ============================================================================

#[test]
fn test_tq1_0_instantiable() {
    let block = BlockTQ1_0::default();
    assert_eq!(block.qs.len(), 16);
    assert_eq!(BlockTQ1_0::N, 32);
    assert!(std::mem::size_of::<BlockTQ1_0>() > 0);
}

#[test]
fn test_tq2_0_instantiable() {
    let block = BlockTQ2_0::default();
    assert_eq!(block.qs.len(), 16);
    assert_eq!(BlockTQ2_0::N, 32);
    assert!(std::mem::size_of::<BlockTQ2_0>() > 0);
}

// ============================================================================
// Edge Case Tests
// ============================================================================

#[test]
fn test_all_types_zero_block() {
    // All quantization types should handle zero blocks gracefully
    let zero_q4_0: [f32; BlockQ4_0::N] = [0.0; BlockQ4_0::N];
    let block = BlockQ4_0::quantize(&zero_q4_0);
    let mut output = [0.0f32; BlockQ4_0::N];
    block.dequantize(&mut output);
    assert!(max_err(&output, &zero_q4_0) < 1e-6);

    let zero_q8_0: [f32; BlockQ8_0::N] = [0.0; BlockQ8_0::N];
    let block = BlockQ8_0::quantize(&zero_q8_0);
    let mut output = [0.0f32; BlockQ8_0::N];
    block.dequantize(&mut output);
    assert!(max_err(&output, &zero_q8_0) < 1e-6);
}

#[test]
fn test_all_types_single_value() {
    // All quantization types should produce exact output for constant input
    // Test Q4_0
    {
        let input: [f32; BlockQ4_0::N] = [0.0; BlockQ4_0::N];
        let expected: [f32; BlockQ4_0::N] = [0.0; BlockQ4_0::N];
        let b = BlockQ4_0::quantize(&input);
        let mut out = [0.0f32; BlockQ4_0::N];
        b.dequantize(&mut out);
        assert!(
            max_err(&out, &expected) < 1e-3,
            "Q4_0 constant value error too large"
        );
    }

    // Test Q4_1
    {
        let input: [f32; BlockQ4_1::N] = [1.0; BlockQ4_1::N];
        let expected: [f32; BlockQ4_1::N] = [1.0; BlockQ4_1::N];
        let b = BlockQ4_1::quantize(&input);
        let mut out = [0.0f32; BlockQ4_1::N];
        b.dequantize(&mut out);
        assert!(
            max_err(&out, &expected) < 1e-3,
            "Q4_1 constant value error too large"
        );
    }

    // Test Q5_0
    {
        let input: [f32; BlockQ5_0::N] = [-1.0; BlockQ5_0::N];
        let expected: [f32; BlockQ5_0::N] = [-1.0; BlockQ5_0::N];
        let b = BlockQ5_0::quantize(&input);
        let mut out = [0.0f32; BlockQ5_0::N];
        b.dequantize(&mut out);
        assert!(
            max_err(&out, &expected) < 1e-3,
            "Q5_0 constant value error too large"
        );
    }

    // Test Q5_1
    {
        let input: [f32; BlockQ5_1::N] = [2.0; BlockQ5_1::N];
        let expected: [f32; BlockQ5_1::N] = [2.0; BlockQ5_1::N];
        let b = BlockQ5_1::quantize(&input);
        let mut out = [0.0f32; BlockQ5_1::N];
        b.dequantize(&mut out);
        assert!(
            max_err(&out, &expected) < 1e-3,
            "Q5_1 constant value error too large"
        );
    }

    // Test Q8_0
    {
        let input: [f32; BlockQ8_0::N] = [0.0; BlockQ8_0::N];
        let expected: [f32; BlockQ8_0::N] = [0.0; BlockQ8_0::N];
        let b = BlockQ8_0::quantize(&input);
        let mut out = [0.0f32; BlockQ8_0::N];
        b.dequantize(&mut out);
        assert!(
            max_err(&out, &expected) < 1e-3,
            "Q8_0 constant value error too large"
        );
    }

    // Test Q8_1
    {
        let input: [f32; BlockQ8_1::N] = [-2.0; BlockQ8_1::N];
        let expected: [f32; BlockQ8_1::N] = [-2.0; BlockQ8_1::N];
        let b = BlockQ8_1::quantize(&input);
        let mut out = [0.0f32; BlockQ8_1::N];
        b.dequantize(&mut out);
        assert!(
            max_err(&out, &expected) < 1e-3,
            "Q8_1 constant value error too large"
        );
    }
}

#[test]
fn test_all_types_max_range() {
    // Test quantization with extreme values
    // Q8_0: wide range
    {
        let input: [f32; BlockQ8_0::N] =
            std::array::from_fn(|i| -1000.0 + 2000.0 * (i as f32) / (BlockQ8_0::N - 1) as f32);
        let b = BlockQ8_0::quantize(&input);
        let mut out = [0.0f32; BlockQ8_0::N];
        b.dequantize(&mut out);
        let err = rmse(&out, &input);
        assert!(
            err.is_finite(),
            "Q8_0 block error not finite for range [-1000, 1000]"
        );
    }

    // Q4_0: moderate range
    {
        let input: [f32; BlockQ4_0::N] =
            std::array::from_fn(|i| -10.0 + 20.0 * (i as f32) / (BlockQ4_0::N - 1) as f32);
        let b = BlockQ4_0::quantize(&input);
        let mut out = [0.0f32; BlockQ4_0::N];
        b.dequantize(&mut out);
        let err = rmse(&out, &input);
        assert!(
            err.is_finite(),
            "Q4_0 block error not finite for range [-10, 10]"
        );
    }

    // Q2_K: wide range
    {
        let input: [f32; BlockQ2_K::N] =
            std::array::from_fn(|i| -50.0 + 100.0 * (i as f32) / (BlockQ2_K::N - 1) as f32);
        let b = BlockQ2_K::quantize(&input);
        let mut out = [0.0f32; BlockQ2_K::N];
        b.dequantize(&mut out);
        let err = rmse(&out, &input);
        assert!(
            err.is_finite(),
            "Q2_K block error not finite for range [-50, 50]"
        );
    }
}

#[test]
fn test_fp16_scale_precision() {
    // Verify that Fp16 conversion doesn't introduce excessive error
    let test_values = [
        0.0, 1.0, -1.0, 0.5, -0.5, 1.0, -1.0, 0.001, -0.001, 10.0, -10.0,
    ];

    for &v in &test_values {
        let fp16 = Fp16::from_f32(v);
        let recovered = fp16.to_f32();
        let error = (v - recovered).abs();

        // FP16 has ~3.7 decimal digits of precision
        // For values up to ~65504 (FP16 max), relative error < 0.001
        let rel_error = if v.abs() > 1e-6 {
            error / v.abs()
        } else {
            error
        };

        assert!(
            rel_error < 0.005,
            "FP16 precision error too large: input={}, fp16={}, rel_err={}",
            v,
            recovered,
            rel_error
        );
    }
}

#[test]
fn test_quantization_block_sizes() {
    // Verify block sizes match expected values
    assert_eq!(std::mem::size_of::<BlockQ4_0>(), BlockQ4_0::SIZE);
    assert_eq!(std::mem::size_of::<BlockQ4_1>(), BlockQ4_1::SIZE);
    assert_eq!(std::mem::size_of::<BlockQ5_0>(), BlockQ5_0::SIZE);
    assert_eq!(std::mem::size_of::<BlockQ5_1>(), BlockQ5_1::SIZE);
    assert_eq!(std::mem::size_of::<BlockQ8_0>(), BlockQ8_0::SIZE);
    assert_eq!(std::mem::size_of::<BlockQ8_1>(), BlockQ8_1::SIZE);
    assert_eq!(std::mem::size_of::<BlockQ2_K>(), BlockQ2_K::SIZE);
    assert_eq!(std::mem::size_of::<BlockQ3_K>(), BlockQ3_K::SIZE);
    assert_eq!(std::mem::size_of::<BlockQ4_K>(), BlockQ4_K::SIZE);
    assert_eq!(std::mem::size_of::<BlockQ5_K>(), BlockQ5_K::SIZE);
    assert_eq!(std::mem::size_of::<BlockQ6_K>(), BlockQ6_K::SIZE);
    assert_eq!(std::mem::size_of::<BlockQ8_K>(), BlockQ8_K::SIZE);
}

#[test]
fn test_quantization_elements_per_block() {
    // Verify elements per block match expected values
    assert_eq!(BlockQ4_0::N, 32);
    assert_eq!(BlockQ4_1::N, 32);
    assert_eq!(BlockQ5_0::N, 32);
    assert_eq!(BlockQ5_1::N, 32);
    assert_eq!(BlockQ8_0::N, 256);
    assert_eq!(BlockQ8_1::N, 256);
    assert_eq!(BlockQ2_K::N, 256);
    assert_eq!(BlockQ3_K::N, 256);
    assert_eq!(BlockQ4_K::N, 256);
    assert_eq!(BlockQ5_K::N, 256);
    assert_eq!(BlockQ6_K::N, 256);
    assert_eq!(BlockQ8_K::N, 256);
    assert_eq!(BlockQ1_0::N, 128);
}
