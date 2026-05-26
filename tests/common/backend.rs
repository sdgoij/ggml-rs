//! Backend and graph execution helpers for tests.
//!
//! Mirrors the setup patterns used in ggml's C++ tests for creating
//! contexts, building graphs, and computing results.

use ggml_rs::{Context, InitParams, Tensor, Type};

/// Create a minimal context for tensor operations.
///
/// Mirrors the C++ test pattern:
/// ```cpp
/// struct ggml_init_params params = {
///     .mem_size = ggml_tensor_overhead() * num_tensors + alloc_size,
///     .mem_buffer = NULL,
///     .no_alloc = false,
/// };
/// ```
pub fn create_test_context(num_tensors: usize, alloc_size: usize) -> Context {
    let tensor_overhead = std::mem::size_of::<Tensor>();
    let params = InitParams {
        mem_size: num_tensors * tensor_overhead + alloc_size,
        mem_buffer: std::ptr::null_mut(),
        no_alloc: false,
    };
    Context::new(params)
}

/// Create a no-allocation context for graph building.
pub fn create_graph_build_context(num_tensors: usize) -> Context {
    let tensor_overhead = std::mem::size_of::<Tensor>();
    let params = InitParams {
        mem_size: num_tensors * tensor_overhead,
        mem_buffer: std::ptr::null_mut(),
        no_alloc: true,
    };
    Context::new(params)
}

/// Get tensor byte size for a given type and dimensions.
pub fn tensor_byte_size(type_: Type, ne: &[i64; 4]) -> usize {
    let nelements: i64 = ne.iter().product();
    match type_ {
        Type::F32 => (nelements as usize) * 4,
        Type::F16 => (nelements as usize) * 2,
        _ => (nelements as usize) * 4,
    }
}

/// Verify tensor shape matches expected dimensions.
pub fn assert_tensor_shape(tensor: &Tensor, expected_ne: &[i64; 4]) {
    for (i, (&actual, &expected)) in tensor.ne.iter().zip(expected_ne.iter()).enumerate() {
        assert_eq!(
            actual, expected,
            "Tensor dim[{}] mismatch: actual={}, expected={}",
            i, actual, expected
        );
    }
}

/// Helper to verify a tensor is contiguous.
pub fn assert_contiguous(tensor: &Tensor) {
    assert!(tensor.is_contiguous(), "Tensor is not contiguous");
}

/// Helper to verify a tensor is NOT contiguous.
pub fn assert_not_contiguous(tensor: &Tensor) {
    assert!(!tensor.is_contiguous(), "Tensor should not be contiguous");
}

/// Create F32 test tensors for testing operations.
pub fn create_f32_tensors(ctx: &mut Context, ne0: i64, ne1: i64) -> (Tensor, Tensor) {
    let a = ctx.new_tensor_2d(Type::F32, ne0, ne1);
    let b = ctx.new_tensor_2d(Type::F32, ne0, ne1);
    (a, b)
}

/// Create F32 test tensors for 1D operations.
pub fn create_f32_1d_tensors(ctx: &mut Context, ne0: i64) -> (Tensor, Tensor) {
    let a = ctx.new_tensor_1d(Type::F32, ne0);
    let b = ctx.new_tensor_1d(Type::F32, ne0);
    (a, b)
}
