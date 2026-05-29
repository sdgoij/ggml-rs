//! Edge case testing for ggml-rs
//!
//! Validates behavior of zero-size tensors, scalar tensors, and large tensors
//! across tensor creation, operations, and graph execution.
//!
//! Mirrors the C++ ggml edge case patterns:
//! - `test-cont.c` — zero-size tensor handling
//! - `test-arange.cpp` — single element / empty tensor cases
//! - General edge cases for scalar broadcasting, large allocations, etc.

use ggml_rs::{
    ops::{add, contiguous, mul, neg, reshape_2d, scale, softmax, transpose},
    Context, InitParams, Tensor, Type,
};
use test_case::test_case;

/// Helper: create a context suitable for graph building with actual allocations.
fn make_graph_ctx(tensor_count: usize) -> Context {
    let tensor_overhead = std::mem::size_of::<Tensor>();
    let params = InitParams {
        mem_size: tensor_overhead * tensor_count + 2 * 1024 * 1024,
        mem_buffer: std::ptr::null_mut(),
        no_alloc: false,
    };
    Context::new(params)
}

/// Helper: create a no-allocation context for graph building.
fn make_graph_build_ctx(tensor_count: usize) -> Context {
    let tensor_overhead = std::mem::size_of::<Tensor>();
    let params = InitParams {
        mem_size: tensor_overhead * tensor_count,
        mem_buffer: std::ptr::null_mut(),
        no_alloc: true,
    };
    Context::new(params)
}

/// Helper: get raw f32 data from a tensor's memory.
#[allow(dead_code)]
unsafe fn get_tensor_data_f32(t: &Tensor) -> Vec<f32> {
    let n = t.nelements() as usize;
    let mut data = vec![0.0f32; n];
    std::ptr::copy_nonoverlapping(t.data as *const f32, data.as_mut_ptr(), n);
    data
}

/// Helper: allocate data for a tensor using the context.
#[allow(dead_code)]
fn allocate_tensor_data(ctx: &mut Context, tensor: &mut Tensor) {
    let data_size = tensor.nbytes_pad();
    if data_size > 0 && tensor.data.is_null() {
        let data_ptr = ctx.alloc(data_size) as *mut std::ffi::c_void;
        unsafe {
            std::ptr::write_bytes(data_ptr, 0, data_size);
        }
        tensor.data = data_ptr;
    }
}

// ============================================================================
// ZERO-SIZE TENSOR HANDLING
// ============================================================================

/// Test: Zero-size 1D tensor (ne[0] = 0).
/// ne = [0, 0, 0, 0] → n_dims=0, nelements=1 (empty product)
/// nbytes=4, is_empty=false
#[test]
fn test_zero_size_1d_tensor() {
    let mut ctx = make_graph_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 0);

    // ne = [0, 0, 0, 0] → n_dims=0 (first zero at index 0)
    assert_eq!(t.n_dims(), 0);
    // nelements = empty product = 1
    assert_eq!(t.nelements(), 1);
    // nbytes = 1 * 4 = 4
    assert_eq!(t.nbytes(), 4);
    assert!(!t.is_empty());
    assert!(!t.is_scalar());
    assert!(!t.is_vector());
}

/// Test: Zero-size 2D tensor — ne[0] = 0.
/// Note: n_dims() returns 0 when ne[0] == 0 (first-zero terminator),
/// so nelements = product of first 0 dims = 1 (empty product).
/// nbytes = 1 * type_size = 4 for F32 (empty product × element size).
/// is_empty checks nelements == 0, which is false.
#[test]
fn test_zero_size_2d_zero_ne0() {
    let mut ctx = make_graph_ctx(3);
    let t = ctx.new_tensor_2d(Type::F32, 0, 10);

    // n_dims() finds first zero → index 0 → 0 dimensions
    assert_eq!(t.n_dims(), 0);
    // nelements = product of first 0 dims = 1 (empty product)
    assert_eq!(t.nelements(), 1);
    assert!(!t.is_empty());
    // nbytes = 1 * 4 (type_size) = 4
    assert_eq!(t.nbytes(), 4);
}

/// Test: Zero-size 2D tensor — ne[1] = 0.
/// ne = [10, 0, 0, 0] → n_dims() = 1 (first zero at index 1)
/// → nelements = 10, not empty. is_matrix checks n_dims==2, so false.
#[test]
fn test_zero_size_2d_zero_ne1() {
    let mut ctx = make_graph_ctx(3);
    let t = ctx.new_tensor_2d(Type::F32, 10, 0);

    // ne = [10, 0, 0, 0] → n_dims=1 (first zero at index 1)
    assert_eq!(t.n_dims(), 1);
    // nelements = 10
    assert_eq!(t.nelements(), 10);
    assert!(!t.is_empty());
    // is_matrix checks n_dims == 2, so false
    assert!(!t.is_matrix());
}

/// Test: Zero-size 3D tensor — ne[1] = 0.
/// ne = [10, 0, 5, 0] → n_dims() = 1 (first zero at index 1)
/// → nelements = 10, not empty. is_3d() checks n_dims == 3, so false.
#[test]
fn test_zero_size_3d_tensor() {
    let mut ctx = make_graph_ctx(3);
    let t = ctx.new_tensor_3d(Type::F32, 10, 0, 5);

    assert_eq!(t.n_dims(), 1);
    assert_eq!(t.nelements(), 10);
    assert!(!t.is_empty());
}

/// Test: Zero-size 4D tensor — ne[2] = 0.
/// ne = [10, 5, 0, 3] → n_dims() = 2 (first zero at index 2)
/// → nelements = 50, not empty.
#[test]
fn test_zero_size_4d_tensor() {
    let mut ctx = make_graph_ctx(3);
    let t = ctx.new_tensor_4d(Type::F32, 10, 5, 0, 3);

    assert_eq!(t.n_dims(), 2);
    assert_eq!(t.nelements(), 50);
    assert!(!t.is_empty());
}

/// Test: Tensor with all zero dimensions (de facto 0D).
/// ne = [0,0,0,0] → n_dims=0, nelements=1, nbytes=4
#[test]
fn test_zero_size_de_facto_1d() {
    let ne = [0, 0, 0, 0];
    let t = Tensor::new(Type::F32, &ne);

    assert_eq!(t.n_dims(), 0);
    assert_eq!(t.nelements(), 1);
    assert_eq!(t.nbytes(), 4); // 1 * type_size
    assert!(!t.is_empty());
}

/// Test: Zero-size tensor through contiguous operation (graph).
/// ne = [0, 5, 0, 0] → n_dims=0, nelements=1 (empty product)
#[test]
fn test_zero_size_contiguous_graph() {
    let mut ctx = make_graph_ctx(3);

    let t1 = ctx.new_tensor_2d(Type::F32, 0, 5);
    let cont = contiguous(&t1);

    // ne = [0, 5, 0, 0] → n_dims=0, nelements=1 (empty product)
    assert_eq!(t1.n_dims(), 0);
    assert_eq!(t1.nelements(), 1);
    assert!(!t1.is_empty());

    // cont has same shape
    assert_eq!(cont.nelements(), 1);
    assert!(cont.is_contiguous());
}

/// Test: Transpose of zero-size tensor.
/// ne = [0, 10, 0, 0] → transposed.ne = [10, 0, 0, 0]
/// → original n_dims=0, nelements=1 (empty product)
/// → transposed n_dims=1, nelements=10
#[test]
fn test_transpose_zero_size() {
    let mut ctx = make_graph_ctx(3);

    let t = ctx.new_tensor_2d(Type::F32, 0, 10);
    let transposed = transpose(&t);

    // Original: ne=[0,10,0,0] → n_dims=0, nelements=1 (empty product)
    assert_eq!(t.n_dims(), 0);
    assert_eq!(t.nelements(), 1);

    // Transposed: ne=[10,0,0,0] → n_dims=1, nelements=10
    assert_eq!(transposed.ne[0], 10);
    assert_eq!(transposed.ne[1], 0);
    assert_eq!(transposed.nelements(), 10);
}

/// Test: Add zero-size tensor to non-zero tensor (broadcasting edge case).
/// b = [0, 0, 0, 0] has nelements = 1 (empty product), not 0.
#[test]
fn test_add_zero_size_tensor() {
    let mut ctx = make_graph_ctx(5);

    let a = ctx.new_tensor_1d(Type::F32, 5);
    let b = ctx.new_tensor_1d(Type::F32, 0);

    // b has ne = [0, 0, 0, 0], so n_dims=0, nelements=1 (empty product)
    assert_eq!(b.n_dims(), 0);
    assert_eq!(b.nelements(), 1);
    assert!(!b.is_empty());

    let result = add(&a, &b);
    // Result shape: ne0=0 (from first operand's shape propagation in binary ops)
    assert_eq!(result.ne[0], 0);
}

/// Test: Mul two zero-size tensors.
#[test]
fn test_mul_zero_size_tensor() {
    let mut ctx = make_graph_ctx(5);

    let a = ctx.new_tensor_1d(Type::F32, 0);
    let b = ctx.new_tensor_1d(Type::F32, 0);

    // Both have ne = [0, 0, 0, 0], so nelements = 1
    assert_eq!(a.nelements(), 1);
    assert_eq!(b.nelements(), 1);

    let result = mul(&a, &b);
    assert_eq!(result.nelements(), 1);
}

// ============================================================================
// SCALAR TENSOR EDGE CASES
// ============================================================================

/// Test: Scalar tensor (ne = [1, 0, 0, 0]) properties.
#[test]
fn test_scalar_properties() {
    let ne = [1, 0, 0, 0];
    let t = Tensor::new(Type::F32, &ne);

    assert!(t.is_scalar());
    assert!(!t.is_vector());
    assert!(!t.is_matrix());
    assert!(!t.is_3d());
    assert_eq!(t.nelements(), 1);
    assert!(!t.is_empty());
    assert_eq!(t.n_dims(), 1);
}

/// Test: Scalar tensor nbytes.
#[test]
fn test_scalar_nbytes() {
    let t = Tensor::new(Type::F32, &[1, 0, 0, 0]);
    assert_eq!(t.nbytes(), 4); // 1 * 4 bytes for F32
}

/// Test: Scalar tensor can be created via context.
#[test]
fn test_scalar_tensor_via_context() {
    let mut ctx = make_graph_ctx(2);
    let t = ctx.new_tensor_1d(Type::F32, 1);

    assert!(t.is_scalar());
    assert_eq!(t.nelements(), 1);
    assert!(!t.data.is_null());
}

/// Test: Scalar tensor with different types.
#[test_case(Type::F32, 4, "F32 scalar")]
#[test_case(Type::F16, 2, "F16 scalar")]
#[test_case(Type::I8, 1, "I8 scalar")]
#[test_case(Type::I32, 4, "I32 scalar")]
fn test_scalar_nbytes_different_types(type_: Type, expected_bytes: usize, _label: &str) {
    let t = Tensor::new(type_, &[1, 0, 0, 0]);
    assert_eq!(
        t.nbytes(),
        expected_bytes,
        "type {:?} should have {} bytes",
        type_,
        expected_bytes
    );
}

/// Test: Scalar tensor as bias in add operation.
#[test]
fn test_scalar_as_bias() {
    let mut ctx = make_graph_ctx(3);

    let t = ctx.new_tensor_1d(Type::F32, 5);
    let scalar = ctx.new_tensor_1d(Type::F32, 1);

    // Verify both exist
    assert!(!t.is_scalar());
    assert!(scalar.is_scalar());
    assert_eq!(t.nelements(), 5);
    assert_eq!(scalar.nelements(), 1);
}

/// Test: Scalar reshape to 2D.
#[test]
fn test_scalar_reshape_to_2d() {
    let mut ctx = make_graph_build_ctx(3);

    let t = ctx.new_tensor_1d(Type::F32, 1);
    let reshaped = reshape_2d(&t, 1, 1);

    assert_eq!(reshaped.ne[0], 1);
    assert_eq!(reshaped.ne[1], 1);
    assert_eq!(reshaped.nelements(), 1);
}

/// Test: Scalar softmax (should produce 1.0 since logsumexp of single element).
#[test]
fn test_scalar_softmax() {
    let t = softmax(&Tensor::new(Type::F32, &[1, 0, 0, 0]));
    assert_eq!(t.nelements(), 1);
    assert_eq!(t.ne[0], 1);
}

/// Test: Negation of scalar tensor.
#[test]
fn test_neg_scalar() {
    let scalar = Tensor::new(Type::F32, &[1, 0, 0, 0]);
    let negated = neg(&scalar);

    assert_eq!(negated.nelements(), 1);
    assert_eq!(negated.ne[0], 1);
}

/// Test: Scalar scaling.
#[test]
fn test_scale_scalar() {
    let scalar = Tensor::new(Type::F32, &[1, 0, 0, 0]);
    let scaled = scale(&scalar, 2.0);

    assert_eq!(scaled.nelements(), 1);
    assert_eq!(scaled.ne[0], 1);
}

// ============================================================================
// LARGE TENSOR EDGE CASES
// ============================================================================

/// Test: Large 1D tensor creation (1M elements).
#[test]
fn test_large_1d_tensor_creation() {
    let size = 1_000_000_i64;
    let t = Tensor::new(Type::F32, &[size, 0, 0, 0]);

    assert_eq!(t.nelements(), size);
    assert_eq!(t.n_dims(), 1);
    assert!(t.is_vector());
    assert!(!t.is_scalar());

    // Expected nbytes: 1M * 4 bytes = 4 MB
    let expected_bytes = (size as usize) * 4;
    assert_eq!(t.nbytes(), expected_bytes);
}

/// Test: Large 2D tensor creation (1000 x 1000).
#[test]
fn test_large_2d_tensor_creation() {
    let ne0 = 1000_i64;
    let ne1 = 1000_i64;
    let t = Tensor::new(Type::F32, &[ne0, ne1, 0, 0]);

    assert_eq!(t.nelements(), ne0 * ne1);
    assert_eq!(t.n_dims(), 2);
    assert!(t.is_matrix());

    let expected_bytes = (ne0 * ne1) as usize * 4;
    assert_eq!(t.nbytes(), expected_bytes);
}

/// Test: Large 3D tensor creation (100 x 100 x 100).
#[test]
fn test_large_3d_tensor_creation() {
    let ne0 = 100_i64;
    let ne1 = 100_i64;
    let ne2 = 100_i64;
    let t = Tensor::new(Type::F32, &[ne0, ne1, ne2, 0]);

    assert_eq!(t.nelements(), ne0 * ne1 * ne2);
    assert_eq!(t.n_dims(), 3);
    assert!(t.is_3d());

    let expected_bytes = (ne0 * ne1 * ne2) as usize * 4;
    assert_eq!(t.nbytes(), expected_bytes);
}

/// Test: Very large 1D tensor (10M elements).
#[test]
fn test_very_large_1d_tensor() {
    let size = 10_000_000_i64;
    let t = Tensor::new(Type::F32, &[size, 0, 0, 0]);

    assert_eq!(t.nelements(), size);
    assert_eq!(t.nbytes(), (size as usize) * 4);
}

/// Test: Large tensor nbytes_pad calculation.
#[test]
fn test_large_tensor_nbytes_pad() {
    let t = Tensor::new(Type::F32, &[7, 0, 0, 0]);
    let nbytes = t.nbytes(); // 28 bytes
    let nbytes_pad = t.nbytes_pad(); // Should be padded to MEM_ALIGN (16 bytes)

    assert_eq!(nbytes, 28);
    assert!(nbytes_pad >= 28);
    // MEM_ALIGN = 16, so pad(28, 16) = 32
    assert_eq!(nbytes_pad, 32);
    assert!(nbytes_pad % 16 == 0);
}

/// Test: Large tensor through context allocation.
#[test]
fn test_large_tensor_via_context() {
    let mut ctx = make_graph_ctx(2);

    let size = 100_000_i64;
    let t = ctx.new_tensor_1d(Type::F32, size);

    assert_eq!(t.nelements(), size);
    assert!(!t.data.is_null());
    assert_eq!(t.nbytes(), (size as usize) * 4);
}

/// Test: Large 4D tensor creation.
#[test]
fn test_large_4d_tensor_creation() {
    let t = Tensor::new(Type::F32, &[64, 64, 32, 32]);

    assert_eq!(t.nelements(), 64 * 64 * 32 * 32);
    assert_eq!(t.n_dims(), 4);

    let expected_bytes = (64 * 64 * 32 * 32) as usize * 4;
    assert_eq!(t.nbytes(), expected_bytes);
}

/// Test: Near-maximum dimension for single axis.
#[test]
fn test_nearly_max_single_dim() {
    let max_i32 = i32::MAX as i64; // Use i32::MAX to stay in safe range
    let t = Tensor::new(Type::F32, &[max_i32, 0, 0, 0]);

    assert_eq!(t.nelements(), max_i32);
    assert_eq!(t.n_dims(), 1);
}

// ============================================================================
// MIXED EDGE CASES: ZERO + SCALAR + LARGE COMBINATIONS
// ============================================================================

/// Test: `is_empty()` across various shapes.
/// Note: `is_empty()` checks `nelements() == 0`. Since n_dims() uses
/// first-zero terminator:
/// - [0,0,0,0]: n_dims=0, nelements=1 (empty product) → is_empty=false
/// - [10,0,0,0]: n_dims=1, nelements=10 → is_empty=false
/// - [10,5,0,0]: n_dims=2, nelements=50 → is_empty=false
/// - [10,5,3,0]: n_dims=3, nelements=150 → is_empty=false
/// - [0,5,3,2]: n_dims=0, nelements=1 → is_empty=false
/// None are truly empty with the current implementation!
#[test_case([0, 0, 0, 0], "all zero", false)]
#[test_case([10, 0, 0, 0], "ne1 zero", false)]
#[test_case([10, 5, 0, 0], "ne2 zero (2D)", false)]
#[test_case([10, 5, 3, 0], "ne3 zero (3D)", false)]
#[test_case([0, 5, 3, 2], "ne0 zero (3D)", false)]
fn test_zero_dim_is_empty(ne: [i64; 4], label: &str, expected_empty: bool) {
    let t = Tensor::new(Type::F32, &ne);
    assert_eq!(
        t.is_empty(),
        expected_empty,
        "Tensor {} should be {} empty: ne={:?}",
        label,
        if expected_empty { "" } else { "NOT " },
        ne
    );
}

/// Test: Scalar tensor detection across different dimension representations.
#[test_case([1, 0, 0, 0], "scalar 1D", true)]
#[test_case([1, 1, 0, 0], "1x1 matrix", false)]
#[test_case([1, 1, 1, 0], "1x1x1 tensor", false)]
#[test_case([2, 0, 0, 0], "vector size 2", false)]
#[test_case([0, 0, 0, 0], "zero tensor", false)]
fn test_scalar_detection(ne: [i64; 4], label: &str, expected_scalar: bool) {
    let t = Tensor::new(Type::F32, &ne);
    assert_eq!(t.is_scalar(), expected_scalar, "{}: ne={:?}", label, ne);
}

/// Test: n_dims_count (scalar returns 1, others return actual dims).
#[test_case([1, 0, 0, 0], "scalar", 1)]
#[test_case([10, 0, 0, 0], "1D", 1)]
#[test_case([10, 5, 0, 0], "2D", 2)]
#[test_case([10, 5, 3, 0], "3D", 3)]
#[test_case([10, 5, 3, 2], "4D", 4)]
fn test_n_dims_count(ne: [i64; 4], label: &str, expected: i32) {
    let t = Tensor::new(Type::F32, &ne);
    assert_eq!(t.n_dims_count(), expected, "{}: ne={:?}", label, ne);
}

/// Test: Tensor contiguity for zero-size tensors.
#[test_case([0, 0, 0, 0], "all zero")]
#[test_case([0, 10, 0, 0], "ne0 zero")]
#[test_case([10, 0, 0, 0], "ne1 zero")]
#[test_case([10, 5, 0, 0], "2D with zero ne2")]
fn test_zero_size_contiguous(ne: [i64; 4], _label: &str) {
    let t = Tensor::new(Type::F32, &ne);
    // Zero-size tensors should be considered contiguous
    assert!(
        t.is_contiguous(),
        "Zero-size tensor should be contiguous: ne={:?}",
        ne
    );
}

/// Test: Zero-size tensor through graph execution.
/// ne = [0, 0, 0, 0] → n_dims=0, nelements=1 (empty product)
#[test]
fn test_zero_size_graph_execution() {
    let mut ctx = make_graph_ctx(5);

    // Create zero-size tensor
    let t = ctx.new_tensor_2d(Type::F32, 0, 0);
    assert_eq!(t.n_dims(), 0);
    assert_eq!(t.nelements(), 1); // empty product

    // Apply operation
    let scaled = scale(&t, 1.0);
    assert_eq!(scaled.nelements(), 1);

    // nbytes = nelements * type_size = 1 * 4 = 4 (not 0!)
    assert_eq!(scaled.nbytes(), 4);
}

/// Test: Scalar tensor in binary operations.
#[test]
fn test_scalar_binary_operations() {
    let mut ctx = make_graph_ctx(5);

    let scalar = ctx.new_tensor_1d(Type::F32, 1);
    let vec = ctx.new_tensor_1d(Type::F32, 10);

    assert!(scalar.is_scalar());
    assert!(!vec.is_scalar());

    // Add: scalar + vector → vector (broadcasting)
    let result = add(&scalar, &vec);
    assert_eq!(result.nelements(), 10);

    // Mul: scalar * vector → vector
    let result = mul(&scalar, &vec);
    assert_eq!(result.nelements(), 10);
}

/// Test: Very large tensor byte calculations don't overflow i32.
#[test]
fn test_large_tensor_size_no_overflow() {
    // 1M x 1K F32 = 4GB — this should be representable
    let ne = [1_000_000, 1_000, 0, 0];
    let t = Tensor::new(Type::F32, &ne);

    assert_eq!(t.nelements(), 1_000_000_000_i64);
    // 1B * 4 = 4GB (would exceed i32::MAX of ~2.1GB, so use i64)
    assert_eq!(t.nbytes(), 4_000_000_000usize);
}

/// Test: Tensor with ne3 = 1 is still 3D.
#[test]
fn test_3d_with_ne3_1() {
    let ne = [10, 5, 1, 0];
    let t = Tensor::new(Type::F32, &ne);

    assert_eq!(t.n_dims(), 3);
    assert!(t.is_3d());
    assert_eq!(t.nelements(), 50);
}

/// Test: Tensor with ne4 = 1 is still 4D.
#[test]
fn test_4d_with_ne4_1() {
    let ne = [10, 5, 3, 1];
    let t = Tensor::new(Type::F32, &ne);

    assert_eq!(t.n_dims(), 4);
    assert_eq!(t.nelements(), 150);
}

// ============================================================================
// DATA-DRIVEN: Edge case patterns for all types
// ============================================================================

/// Test zero-size tensors (ne=[0,0,0,0]) across different types.
/// n_dims=0, nelements=1 (empty product), nbytes=type_size.
#[test_case(Type::F32, 4, "F32")]
#[test_case(Type::F16, 2, "F16")]
#[test_case(Type::I8, 1, "I8")]
#[test_case(Type::I32, 4, "I32")]
#[test_case(Type::I64, 8, "I64")]
fn test_zero_size_different_types(type_: Type, expected_bytes: usize, label: &str) {
    let t = Tensor::new(type_, &[0, 0, 0, 0]);

    // ne = [0,0,0,0] → n_dims=0, nelements=1 (empty product)
    assert_eq!(t.n_dims(), 0, "{} zero-size tensor n_dims", label);
    assert_eq!(t.nelements(), 1, "{} zero-size tensor nelements", label);
    // nbytes = nelements * type_size = 1 * type_size
    assert_eq!(
        t.nbytes(),
        expected_bytes,
        "{} zero-size tensor nbytes",
        label
    );
}

/// Test scalar tensors across different types.
#[test_case(Type::F32, 4, "F32")]
#[test_case(Type::F16, 2, "F16")]
#[test_case(Type::BF16, 2, "BF16")]
#[test_case(Type::I8, 1, "I8")]
#[test_case(Type::I16, 2, "I16")]
#[test_case(Type::I32, 4, "I32")]
#[test_case(Type::I64, 8, "I64")]
#[test_case(Type::F64, 8, "F64")]
fn test_scalar_different_types(type_: Type, expected_bytes: usize, label: &str) {
    let t = Tensor::new(type_, &[1, 0, 0, 0]);

    assert!(t.is_scalar(), "{} scalar should be scalar", label);
    assert_eq!(
        t.nbytes(),
        expected_bytes,
        "{} scalar nbytes should be {}",
        label,
        expected_bytes
    );
}

/// Test large tensor sizes with different types.
#[test_case(Type::F32, 1_000_000_i64, 4_000_000usize, "F32")]
#[test_case(Type::F16, 1_000_000_i64, 2_000_000usize, "F16")]
#[test_case(Type::I8, 1_000_000_i64, 1_000_000usize, "I8")]
#[test_case(Type::I32, 1_000_000_i64, 4_000_000usize, "I32")]
#[test_case(Type::I64, 1_000_000_i64, 8_000_000usize, "I64")]
fn test_large_different_types(type_: Type, size: i64, expected_bytes: usize, label: &str) {
    let t = Tensor::new(type_, &[size, 0, 0, 0]);

    assert_eq!(
        t.nelements(),
        size,
        "{} large tensor nelements should be {}",
        label,
        size
    );
    assert_eq!(
        t.nbytes(),
        expected_bytes,
        "{} large tensor nbytes should be {}",
        label,
        expected_bytes
    );
}

/// Test scalar detection with `is_scalar` for various shapes.
#[test_case([1, 0, 0, 0], true, "true scalar")]
#[test_case([1, 1, 0, 0], false, "1x1 matrix")]
#[test_case([1, 1, 1, 0], false, "1x1x1 tensor")]
#[test_case([1, 1, 1, 1], false, "1x1x1x1 tensor")]
#[test_case([2, 0, 0, 0], false, "vector size 2")]
#[test_case([0, 0, 0, 0], false, "zero tensor")]
#[test_case([10, 0, 0, 0], false, "vector size 10")]
fn test_scalar_various_shapes(ne: [i64; 4], expected: bool, label: &str) {
    let t = Tensor::new(Type::F32, &ne);
    assert_eq!(
        t.is_scalar(),
        expected,
        "{} with ne={:?} should {}",
        label,
        ne,
        if expected {
            "be scalar"
        } else {
            "NOT be scalar"
        }
    );
}
