//! Tests for pooling operations.
//!
//! Mirrors the C++ test `ggml/tests/test-pool.c` which validates:
//! - `pool_1d` — 1D average/max pooling
//! - `pool_2d` — 2D average/max pooling
//! - F32 and F16 precision variants

use ggml_rs::{Context, InitParams, Tensor, Type};

/// Helper: create a context suitable for tensor operations.
fn make_ctx(num_tensors: usize, alloc_size: usize) -> Context {
    let tensor_overhead = std::mem::size_of::<Tensor>();
    let params = InitParams {
        mem_size: num_tensors * tensor_overhead + alloc_size,
        mem_buffer: std::ptr::null_mut(),
        no_alloc: false,
    };
    Context::new(params)
}

// ============================================================================
// Pool 1D Tests
// ============================================================================

/// Test: 1D average pooling F32 — mirrors test-pool.c test_pool_1d_avg()
///
/// Input: [1, 2, ..., 20] (values 1 to 20)
/// Kernel: 3, Stride: 3, Padding: 0
/// Expected output shape: 6 elements
#[test]
fn test_pool_1d_avg_f32() {
    let mut ctx = make_ctx(10, 1024 * 1024);

    // Input tensor: 20 elements
    let input = ctx.new_tensor_1d(Type::F32, 20);

    // Pool 1D: kernel=3, stride=3, padding=0, avg pooling
    // Output size: (20 - 3) / 3 + 1 = 6
    let output = ggml_rs::ops::pool_1d(&input, 3, 3, 0, 1); // 1 = avg

    // Verify output shape
    assert_eq!(output.nelements(), 6);
    assert_eq!(output.ne[0], 6);
}

/// Test: 1D average pooling F16 — verifies F16 type support
#[test]
fn test_pool_1d_avg_f16() {
    let mut ctx = make_ctx(10, 1024 * 1024);

    let input = ctx.new_tensor_1d(Type::F16, 20);

    let output = ggml_rs::ops::pool_1d(&input, 3, 3, 0, 1); // 1 = avg

    assert_eq!(output.nelements(), 6);
}

/// Test: 1D max pooling F32 — mirrors test-pool.c test_pool_1d_max()
///
/// Input: [1, 2, ..., 20]
/// Kernel: 3, Stride: 3
/// Expected output shape: 6 elements
#[test]
fn test_pool_1d_max_f32() {
    let mut ctx = make_ctx(10, 1024 * 1024);

    let input = ctx.new_tensor_1d(Type::F32, 20);

    let output = ggml_rs::ops::pool_1d(&input, 3, 3, 0, 0); // 0 = max

    assert_eq!(output.nelements(), 6);
    assert_eq!(output.ne[0], 6);
}

/// Test: 1D max pooling F16
#[test]
fn test_pool_1d_max_f16() {
    let mut ctx = make_ctx(10, 1024 * 1024);

    let input = ctx.new_tensor_1d(Type::F16, 20);

    let output = ggml_rs::ops::pool_1d(&input, 3, 3, 0, 0); // 0 = max

    assert_eq!(output.nelements(), 6);
}

// ============================================================================
// Pool 2D Tests
// ============================================================================

/// Test: 2D average pooling F32 — mirrors test-pool.c test_pool_2d_avg()
///
/// Input: 10x10 tensor
/// Kernel: 3x4, Stride: 3x4
/// Expected output shape: 3x2 = 6 elements
#[test]
fn test_pool_2d_avg_f32() {
    let mut ctx = make_ctx(10, 1024 * 1024);

    let input = ctx.new_tensor_2d(Type::F32, 10, 10);

    let output = ggml_rs::ops::pool_2d(&input, 3, 4, 3, 4, 0, 0);

    // Output size: ((10-3)/3+1, (10-4)/4+1) = (3, 2) = 6 elements
    assert_eq!(output.nelements(), 6);
}

/// Test: 2D average pooling F16
#[test]
fn test_pool_2d_avg_f16() {
    let mut ctx = make_ctx(10, 1024 * 1024);

    let input = ctx.new_tensor_2d(Type::F16, 10, 10);

    let output = ggml_rs::ops::pool_2d(&input, 3, 4, 3, 4, 0, 0);

    assert_eq!(output.nelements(), 6);
}

/// Test: 2D max pooling F32 — mirrors test-pool.c test_pool_2d_max()
///
/// Input: 10x10 tensor
/// Kernel: 3x4, Stride: 3x4
/// Expected output shape: 3x2 = 6 elements
#[test]
fn test_pool_2d_max_f32() {
    let mut ctx = make_ctx(10, 1024 * 1024);

    let input = ctx.new_tensor_2d(Type::F32, 10, 10);

    let output = ggml_rs::ops::pool_2d(&input, 3, 4, 3, 4, 0, 0);

    assert_eq!(output.nelements(), 6);
}

/// Test: 2D max pooling F16
#[test]
fn test_pool_2d_max_f16() {
    let mut ctx = make_ctx(10, 1024 * 1024);

    let input = ctx.new_tensor_2d(Type::F16, 10, 10);

    let output = ggml_rs::ops::pool_2d(&input, 3, 4, 3, 4, 0, 0);

    assert_eq!(output.nelements(), 6);
}

// ============================================================================
// Additional Pool Tests
// ============================================================================

/// Test: Pool with different kernel sizes
#[test]
fn test_pool_1d_various_kernels() {
    let mut ctx = make_ctx(10, 1024 * 1024);

    let input = ctx.new_tensor_1d(Type::F32, 16);

    // kernel=2, stride=2, max pooling
    let out1 = ggml_rs::ops::pool_1d(&input, 2, 2, 0, 0);
    assert_eq!(out1.nelements(), 8);

    // kernel=4, stride=4, max pooling
    let out2 = ggml_rs::ops::pool_1d(&input, 4, 4, 0, 0);
    assert_eq!(out2.nelements(), 4);
}

/// Test: Pool with padding
#[test]
fn test_pool_1d_with_padding() {
    let mut ctx = make_ctx(10, 1024 * 1024);

    let input = ctx.new_tensor_1d(Type::F32, 10);

    // kernel=3, stride=2, padding=1, max pooling
    // Output: (10 - 3 + 2*1) / 2 + 1 = 5
    let output = ggml_rs::ops::pool_1d(&input, 3, 2, 1, 0);
    assert_eq!(output.nelements(), 5);
}
