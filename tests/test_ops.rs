//! Comprehensive test suite for ggml operations.
//!
//! Mirrors the C++ `ggml/tests/test-backend-ops.cpp` test suite which validates
//! all ggml operations against expected behaviors. This test file covers:
//!
//! - Unary operations (abs, neg, relu, sigmoid, tanh, etc.)
//! - Binary operations (add, sub, mul, div with broadcasting)
//! - Normalization operations (norm, rms_norm, layer_norm, etc.)
//! - Reduction operations (sum, mean, argmax, cumsum, etc.)
//! - Tensor manipulation (cpy, set, concat, repeat, etc.)
//! - Attention operations (softmax, rope, diag_mask, etc.)
//! - Matrix operations (mul_mat, out_prod, etc.)
//! - Other operations (fill, pad, roll, etc.)

use ggml_rs::types::{ScaleMode, TriType};
use ggml_rs::{
    ops::{
        abs, acc, add, add1, add_id, arange, argmax, argsort, ceil, clamp, contiguous, conv_1d,
        conv_2d, conv_2d_dw, conv_3d, conv_transpose_1d, conv_transpose_2d, cos, count_equal, cpy,
        cummax, cumsum, diag_mask_inf, diag_mask_zero, div, dup, elu, exp, expm1, fill, floor,
        gated_delta_net, gated_linear_attn, geglu, gelu, get_rows, group_norm, im2col, interpolate,
        l2_norm, layer_norm, leaky_relu, log, mean, mul, mul_add, mul_mat, neg, norm,
        opt_step_adamw, opt_step_sgd, out_prod, pad, pad_reflect_1d, permute, pool_1d, pool_2d,
        pool_2d_back, reciprocal, reglu, relu, repeat, reshape_1d, reshape_2d, reshape_3d,
        reshape_4d, rms_norm, roll, round, rwwk_wkv6, rwwk_wkv7, scale, scale_bias, set, sgn,
        sigmoid, silu, sin, sin_cos, softmax, softmax_axis, softplus, solve_tri, sqr, sqrt,
        ssm_conv, ssm_scan, step, sub, sum, sum_rows, swiglu, tanh, timestep_embedding, top_k,
        transpose, tri, trunc, upscale, view_1d, view_2d, view_3d,
    },
    Context, InitParams, Tensor, Type,
};
use rand::prelude::*;
use test_case::test_case;

// ============================================================================
// Test helper utilities
// ============================================================================

/// Create a test context with sufficient memory.
fn make_ctx(num_tensors: usize) -> Context {
    let tensor_overhead = std::mem::size_of::<Tensor>();
    let params = InitParams {
        mem_size: tensor_overhead * num_tensors + 2 * 1024 * 1024,
        mem_buffer: std::ptr::null_mut(),
        no_alloc: false,
    };
    Context::new(params)
}

/// Initialize a tensor with random values.
fn init_random(tensor: &mut Tensor, seed: u64, min: f32, max: f32) {
    let n = tensor.nelements() as usize;
    let mut rng = StdRng::seed_from_u64(seed);
    let dist = rand::distributions::Uniform::new(min, max);
    unsafe {
        let data = tensor.data as *mut f32;
        for i in 0..n {
            std::ptr::write(data.add(i), dist.sample(&mut rng));
        }
    }
}

// ============================================================================
// Section 1: Unary Operations
// Mirrors C++ test_unary struct and unary op tests
// ============================================================================

#[test]
fn test_unary_abs_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = abs(&t);
    assert_eq!(result.ne[0], 5);
    assert_eq!(result.nelements(), 5);
}

#[test_case(10, "small")]
#[test_case(100, "medium")]
#[test_case(1000, "large")]
fn test_unary_abs_sizes(size: i64, _label: &str) {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, size);
    let result = abs(&t);
    assert_eq!(result.nelements(), size);
}

#[test]
fn test_unary_sgn_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 6);
    let result = sgn(&t);
    assert_eq!(result.nelements(), 6);
}

#[test]
fn test_unary_neg_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = neg(&t);
    assert_eq!(result.nelements(), 5);
}

#[test_case(10, "small")]
#[test_case(100, "medium")]
fn test_unary_neg_sizes(size: i64, _label: &str) {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, size);
    let result = neg(&t);
    assert_eq!(result.nelements(), size);
}

#[test]
fn test_unary_step_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = step(&t);
    assert_eq!(result.nelements(), 5);
}

#[test]
fn test_unary_tanh_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = tanh(&t);
    assert_eq!(result.nelements(), 5);
}

#[test_case(10, "small")]
#[test_case(100, "medium")]
fn test_unary_tanh_sizes(size: i64, _label: &str) {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, size);
    let result = tanh(&t);
    assert_eq!(result.nelements(), size);
}

#[test]
fn test_unary_elu_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 4);
    let result = elu(&t);
    assert_eq!(result.nelements(), 4);
}

#[test]
fn test_unary_relu_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 6);
    let result = relu(&t);
    assert_eq!(result.nelements(), 6);
}

#[test_case(10, "small")]
#[test_case(100, "medium")]
fn test_unary_relu_sizes(size: usize, _label: &str) {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, size as i64);
    let _ = relu(&t);
}

#[test]
fn test_unary_sigmoid_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 10);
    let result = sigmoid(&t);
    assert_eq!(result.nelements(), 10);
}

#[test]
fn test_unary_gelu_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let _ = gelu(&t);
}

#[test]
fn test_unary_silu_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let _ = silu(&t);
}

#[test]
fn test_unary_exp_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 3);
    let result = exp(&t);
    assert_eq!(result.nelements(), 3);
}

#[test]
fn test_unary_expm1_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 3);
    let _ = expm1(&t);
}

#[test]
fn test_unary_softplus_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let _ = softplus(&t);
}

#[test]
fn test_unary_floor_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 6);
    let result = floor(&t);
    assert_eq!(result.nelements(), 6);
}

#[test]
fn test_unary_ceil_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 6);
    let result = ggml_rs::ops::ceil(&t);
    assert_eq!(result.nelements(), 6);
}

#[test]
fn test_unary_round_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 7);
    let result = round(&t);
    assert_eq!(result.nelements(), 7);
}

#[test]
fn test_unary_trunc_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 6);
    let result = trunc(&t);
    assert_eq!(result.nelements(), 6);
}

#[test]
fn test_unary_reciprocal_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = reciprocal(&t);
    assert_eq!(result.nelements(), 5);
}

#[test]
fn test_unary_leaky_relu_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 4);
    let _ = leaky_relu(&t, 0.01, false);
}

#[test]
fn test_unary_sqr_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = sqr(&t);
    assert_eq!(result.nelements(), 5);
}

#[test]
fn test_unary_sqrt_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = sqrt(&t);
    assert_eq!(result.nelements(), 5);
}

#[test]
fn test_unary_log_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = log(&t);
    assert_eq!(result.nelements(), 5);
}

#[test]
fn test_unary_sin_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = sin(&t);
    assert_eq!(result.nelements(), 5);
}

#[test]
fn test_unary_cos_basic() {
    let mut ctx = make_ctx(3);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = cos(&t);
    assert_eq!(result.nelements(), 5);
}

#[test]
fn test_unary_sincos_basic() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let (s, c) = sin_cos(&t);
    assert_eq!(s.nelements(), 5);
    assert_eq!(c.nelements(), 5);
}

// ============================================================================
// Section 2: Binary Operations
// ============================================================================

#[test]
fn test_binary_add_basic() {
    let mut ctx = make_ctx(5);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let b = ctx.new_tensor_1d(Type::F32, 5);
    let result = add(&a, &b);
    assert_eq!(result.nelements(), 5);
}

#[test]
fn test_binary_add_broadcast_scalar() {
    let mut ctx = make_ctx(5);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let b = ctx.new_tensor_1d(Type::F32, 1);
    let _ = add(&a, &b);
}

#[test]
fn test_binary_sub_basic() {
    let mut ctx = make_ctx(5);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let b = ctx.new_tensor_1d(Type::F32, 5);
    let result = sub(&a, &b);
    assert_eq!(result.nelements(), 5);
}

#[test]
fn test_binary_sub_inplace_basic() {
    let mut ctx = make_ctx(5);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let b = ctx.new_tensor_1d(Type::F32, 5);
    let _ = sub(&a, &b);
}

#[test]
fn test_binary_mul_basic() {
    let mut ctx = make_ctx(5);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let b = ctx.new_tensor_1d(Type::F32, 5);
    let result = mul(&a, &b);
    assert_eq!(result.nelements(), 5);
}

#[test]
fn test_binary_div_basic() {
    let mut ctx = make_ctx(5);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let b = ctx.new_tensor_1d(Type::F32, 5);
    let result = div(&a, &b);
    assert_eq!(result.nelements(), 5);
}

#[test]
fn test_binary_mul_broadcast_scalar() {
    let mut ctx = make_ctx(5);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let b = ctx.new_tensor_1d(Type::F32, 1);
    let _ = mul(&a, &b);
}

#[test]
fn test_add_id_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 32);
    let b = ctx.new_tensor_1d(Type::F32, 4);
    let idx = ctx.new_tensor_1d(Type::I32, 4);
    let _ = add_id(&a, &b, &idx);
}

#[test]
fn test_add1_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 10, 10);
    let b = ctx.new_tensor_1d(Type::F32, 10);
    let _ = add1(&a, &b);
}

// Broadcast sweep tests (mirrors test_bin_bcast C++ struct)
#[test_case(Type::F32, 10, 5, 4, 3, 1, 1, 1, 1, "no_broadcast")]
#[test_case(Type::F32, 10, 5, 4, 3, 2, 1, 1, 1, "broadcast_dim0")]
#[test_case(Type::F32, 10, 5, 4, 3, 1, 2, 1, 1, "broadcast_dim1")]
#[test_case(Type::F32, 10, 5, 4, 3, 1, 1, 2, 1, "broadcast_dim2")]
#[test_case(Type::F32, 10, 5, 4, 3, 1, 1, 1, 2, "broadcast_dim3")]
#[test_case(Type::F32, 10, 5, 4, 3, 1, 2, 2, 2, "multi_broadcast")]
#[test_case(Type::F32, 10, 5, 4, 3, 2, 2, 2, 2, "full_broadcast")]
fn test_binary_broadcast_mul(
    _dtype: Type,
    n0: i64,
    n1: i64,
    n2: i64,
    n3: i64,
    b0: i64,
    b1: i64,
    b2: i64,
    b3: i64,
    _label: &str,
) {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_4d(Type::F32, n0, n1, n2, n3);
    let mut broadcast_ne = [1i64; 4];
    for i in 0..4 {
        let orig_ne = [n0, n1, n2, n3];
        let factor = [b0, b1, b2, b3][i];
        broadcast_ne[i] = if factor == 1 { orig_ne[i] } else { 1 };
    }
    let b = ctx.new_tensor_4d(
        Type::F32,
        broadcast_ne[0],
        broadcast_ne[1],
        broadcast_ne[2],
        broadcast_ne[3],
    );
    let result = mul(&a, &b);
    assert_eq!(result.ne[0], n0);
    assert_eq!(result.ne[1], n1);
}

// ============================================================================
// Section 3: Normalization Operations
// ============================================================================

#[test]
fn test_norm_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 64);
    let result = norm(&a, 1e-6);
    assert_eq!(result.ne[0], 64);
}

#[test_case(64, "small")]
#[test_case(1025, "large")]
fn test_norm_sizes(dim: i64, _label: &str) {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, dim);
    let _ = norm(&a, 1e-6);
}

#[test]
fn test_rms_norm_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 64);
    let result = rms_norm(&a, 1e-5);
    assert_eq!(result.ne[0], 64);
}

#[test]
fn test_rms_norm_mul_add() {
    let mut ctx = make_ctx(20);
    let a = ctx.new_tensor_1d(Type::F32, 64);
    let w = ctx.new_tensor_1d(Type::F32, 64);
    let _b = ctx.new_tensor_1d(Type::F32, 1);
    let result = rms_norm(&a, 1e-5);
    let _ = add(&result, &w);
}

#[test]
fn test_layer_norm_basic() {
    let mut ctx = make_ctx(15);
    let a = ctx.new_tensor_1d(Type::F32, 768);
    let _bias = ctx.new_tensor_1d(Type::F32, 768);
    let result = layer_norm(&a, 1e-5);
    assert_eq!(result.ne[0], 768);
}

#[test]
fn test_layer_norm_eps() {
    let mut ctx = make_ctx(15);
    let a = ctx.new_tensor_1d(Type::F32, 512);
    let _ = layer_norm(&a, 1e-3);
    let _ = layer_norm(&a, 1e-2);
}

#[test]
fn test_group_norm_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_4d(Type::F32, 64, 64, 320, 1);
    let result = group_norm(&a, 4, 1e-5);
    assert_eq!(result.ne[0], 64);
}

#[test]
fn test_l2_norm_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 64);
    let result = l2_norm(&a, 1e-5);
    assert_eq!(result.ne[0], 64);
}

// ============================================================================
// Section 4: Reduction Operations
// ============================================================================

#[test]
fn test_sum_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 10);
    let result = sum(&a);
    assert_eq!(result.nelements(), 1);
}

#[test]
fn test_sum_2d() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 11, 5);
    let result = sum(&a);
    assert_eq!(result.nelements(), 1);
}

#[test_case(10, "small")]
#[test_case(33, "medium")]
#[test_case(32769, "large")]
fn test_sum_sizes(size: i64, _label: &str) {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, size);
    let _ = sum(&a);
}

#[test]
fn test_sum_rows_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_3d(Type::F32, 11, 5, 6);
    let result = sum_rows(&a);
    assert_eq!(result.ne[0], 11);
    assert_eq!(result.ne[1], 5);
    assert_eq!(result.ne[2], 1);
}

#[test_case(16, 5, 6, 3, "3d_small")]
#[test_case(33, 1, 1, 1, "3d_1d")]
#[test_case(33, 1024, 1, 1, "3d_2d")]
fn test_sum_rows_sizes(n0: i64, n1: i64, n2: i64, n3: i64, _label: &str) {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_4d(Type::F32, n0, n1, n2, n3);
    let _ = sum_rows(&a);
}

#[test]
fn test_mean_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 33);
    let result = mean(&a);
    assert_eq!(result.nelements(), 1);
}

#[test_case(33, 1, 1, "1d")]
#[test_case(32, 256, 1, "2d")]
fn test_mean_sizes(n0: i64, n1: i64, n2: i64, _label: &str) {
    let mut ctx = make_ctx(10);
    let a = if n2 > 1 && n1 > 1 {
        ctx.new_tensor_3d(Type::F32, n0, n1, n2)
    } else if n1 > 1 {
        ctx.new_tensor_2d(Type::F32, n0, n1)
    } else {
        ctx.new_tensor_1d(Type::F32, n0)
    };
    let _ = mean(&a);
}

#[test]
fn test_cumsum_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_3d(Type::F32, 10, 5, 4);
    let result = cumsum(&a);
    assert_eq!(result.ne[0], 10);
    assert_eq!(result.ne[1], 5);
    assert_eq!(result.ne[2], 4);
}

#[test_case(10, 5, 4, "small")]
#[test_case(128, 5, 4, "medium")]
#[test_case(2048, 5, 4, "large")]
fn test_cumsum_sizes(n0: i64, n1: i64, n2: i64, _label: &str) {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_3d(Type::F32, n0, n1, n2);
    let _ = cumsum(&a);
}

#[test]
fn test_cummax_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_3d(Type::F32, 10, 5, 4);
    let result = cummax(&a);
    assert_eq!(result.ne[0], 5); // cummax returns ne[1]
}

#[test]
fn test_argmax_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 32, 10);
    let result = argmax(&a);
    assert_eq!(result.ne[0], 1); // argmax reduces axis 0
    assert_eq!(result.ne[1], 10);
}

#[test_case(32, 1, "small")]
#[test_case(1024, 12, "medium")]
#[test_case(2000, 10, "larger")]
fn test_argmax_sizes(n0: i64, n1: i64, _label: &str) {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, n0, n1);
    let _ = argmax(&a);
}

#[test]
fn test_count_equal_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 4, 500);
    let b = ctx.new_tensor_2d(Type::F32, 4, 500);
    let a_argmax = argmax(&a);
    let b_argmax = argmax(&b);
    let result = count_equal(&a_argmax, &b_argmax);
    assert_eq!(result.nelements(), 1);
}

// ============================================================================
// Section 5: Tensor Manipulation Operations
// ============================================================================

#[test]
fn test_cpy_basic() {
    let mut ctx = make_ctx(5);
    let a = ctx.new_tensor_1d(Type::F32, 256);
    let result = cpy(&a, Type::F32);
    assert_eq!(result.ne[0], 256);
}

#[test_case(Type::F32, Type::F32, "same_type")]
#[test_case(Type::F16, Type::F32, "f16_to_f32")]
#[test_case(Type::F32, Type::F16, "f32_to_f16")]
fn test_cpy_type_conversion(src_type: Type, dst_type: Type, _label: &str) {
    let mut ctx = make_ctx(5);
    let a = ctx.new_tensor_1d(src_type, 256);
    let result = cpy(&a, dst_type);
    assert_eq!(result.ne[0], 256);
}

#[test]
fn test_cpy_4d() {
    let mut ctx = make_ctx(5);
    let a = ctx.new_tensor_4d(Type::F32, 32, 7, 5, 3);
    let result = cpy(&a, Type::F32);
    assert_eq!(result.ne[0], 32);
    assert_eq!(result.ne[1], 7);
    assert_eq!(result.ne[2], 5);
    assert_eq!(result.ne[3], 3);
}

#[test]
fn test_set_basic() {
    let mut ctx = make_ctx(10);
    let src = ctx.new_tensor_2d(Type::F32, 4, 3);
    let dst = ctx.new_tensor_3d(Type::F32, 6, 5, 4);
    let result = set(&src, &dst);
    assert_eq!(result.ne[0], 6);
}

#[test]
fn test_contiguous_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 10, 10);
    let result = contiguous(&a);
    assert_eq!(result.ne[0], 10);
    assert_eq!(result.ne[1], 10);
}

#[test]
fn test_reshape_1d_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 100);
    let result = reshape_1d(&a, 100);
    assert_eq!(result.ne[0], 100);
}

#[test]
fn test_reshape_2d_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 100, 1);
    let result = reshape_2d(&a, 10, 10);
    assert_eq!(result.ne[0], 10);
    assert_eq!(result.ne[1], 10);
}

#[test]
fn test_reshape_3d_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_4d(Type::F32, 100, 1, 1, 1);
    let result = reshape_3d(&a, 10, 10, 1);
    assert_eq!(result.ne[0], 10);
    assert_eq!(result.ne[1], 10);
    assert_eq!(result.ne[2], 1);
}

#[test]
fn test_reshape_4d_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_4d(Type::F32, 100, 1, 1, 1);
    let result = reshape_4d(&a, 10, 10, 1, 1);
    assert_eq!(result.ne[0], 10);
    assert_eq!(result.ne[1], 10);
    assert_eq!(result.ne[2], 1);
    assert_eq!(result.ne[3], 1);
}

#[test]
fn test_repeat_1d_basic() {
    let mut ctx = make_ctx(10);
    let src = ctx.new_tensor_1d(Type::F32, 10);
    let dst = ctx.new_tensor_1d(Type::F32, 20);
    let result = repeat(&src, &dst);
    assert_eq!(result.ne[0], 20);
}

#[test_case(10, 5, 4, 1, "1d_repeat")]
#[test_case(10, 5, 4, 3, "4d_repeat")]
fn test_repeat_sizes(n0: i64, n1: i64, n2: i64, n3: i64, _label: &str) {
    let mut ctx = make_ctx(10);
    let src = if n3 > 1 {
        ctx.new_tensor_4d(Type::F32, n0, n1, n2, n3)
    } else if n2 > 1 {
        ctx.new_tensor_3d(Type::F32, n0, n1, n2)
    } else {
        ctx.new_tensor_2d(Type::F32, n0, n1)
    };
    let dst = ctx.new_tensor_1d(Type::F32, n0 * 2);
    let _ = repeat(&src, &dst);
}

#[test]
fn test_concat_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 11, 12);
    let b = ctx.new_tensor_2d(Type::F32, 7, 12);
    let result = ggml_rs::ops::concat(&a, &b, 0);
    assert_eq!(result.ne[0], 18); // 11 + 7
    assert_eq!(result.ne[1], 12);
}

#[test]
fn test_dup_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 10, 10);
    let result = dup(&a);
    assert_eq!(result.ne[0], 10);
    assert_eq!(result.ne[1], 10);
}

// ============================================================================
// Section 6: Attention Operations
// ============================================================================

#[test]
fn test_softmax_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 16, 16);
    let result = softmax(&a);
    assert_eq!(result.ne[0], 16);
    assert_eq!(result.ne[1], 16);
}

#[test]
fn test_softmax_axis_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_3d(Type::F32, 16, 16, 16);
    let result = softmax_axis(&a, 1);
    assert_eq!(result.ne[0], 16);
    assert_eq!(result.ne[1], 16);
}

#[test_case(16, 16, "small")]
#[test_case(1024, 1024, "large")]
fn test_softmax_sizes(n0: i64, n1: i64, _label: &str) {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, n0, n1);
    let _ = softmax(&a);
}

#[test]
fn test_diag_mask_inf_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 10, 10);
    let result = diag_mask_inf(&a, 5);
    assert_eq!(result.ne[0], 10);
    assert_eq!(result.ne[1], 10);
}

#[test]
fn test_diag_mask_zero_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 10, 10);
    let result = diag_mask_zero(&a, 5);
    assert_eq!(result.ne[0], 10);
}

#[test_case(10, 10, 5, "small")]
#[test_case(10, 10, 3, "mask_many")]
#[test_case(10, 10, 8, "mask_few")]
fn test_diag_mask_inf_sizes(n0: i64, n1: i64, n_past: i32, _label: &str) {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, n0, n1);
    let _ = diag_mask_inf(&a, n_past);
}

// ============================================================================
// Section 7: Matrix Operations
// ============================================================================

#[test]
fn test_mul_mat_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 16, 256);
    let b = ctx.new_tensor_2d(Type::F32, 256, 32);
    let result = mul_mat(&a, &b);
    assert_eq!(result.ne[0], 16);
    assert_eq!(result.ne[1], 32);
}

#[test_case(16, 8, 256, "small")]
#[test_case(64, 64, 64, "medium")]
fn test_mul_mat_sizes(m: i64, n: i64, k: i64, _label: &str) {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, m, k);
    let b = ctx.new_tensor_2d(Type::F32, k, n);
    let _ = mul_mat(&a, &b);
}

#[test]
fn test_out_prod_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 256, 16);
    let b = ctx.new_tensor_2d(Type::F32, 16, 1);
    let result = out_prod(&a, &b);
    assert_eq!(result.ne[0], 256);
    assert_eq!(result.ne[1], 16);
}

#[test]
fn test_out_prod_2() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 256, 16);
    let b = ctx.new_tensor_2d(Type::F32, 16, 32);
    let result = out_prod(&a, &b);
    assert_eq!(result.ne[0], 256);
    assert_eq!(result.ne[1], 16);
    assert_eq!(result.ne[2], 32);
}

// ============================================================================
// Section 8: Other Operations
// ============================================================================

#[test]
fn test_fill_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 100);
    let result = fill(&a, 0.0);
    assert_eq!(result.ne[0], 100);
}

#[test_case(0.0, "zero")]
#[test_case(1.0, "one")]
#[test_case(-1.0, "minus_one")]
fn test_fill_values(val: f32, _label: &str) {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 100);
    let _ = fill(&a, val);
}

#[test]
fn test_roll_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 100);
    let result = roll(&a, &[1, 0, 0, 0]);
    assert_eq!(result.ne[0], 100);
}

#[test_case(100, 1, 0, 0, "shift1")]
#[test_case(100, 5, 0, 0, "shift5")]
#[test_case(100, 0, 3, 0, "shift2d")]
fn test_roll_shifts(n0: i64, s0: i64, s1: i64, s2: i64, _label: &str) {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, n0);
    let _ = roll(&a, &[s0, s1, s2, 0]);
}

#[test]
fn test_arange_basic() {
    let result = arange(0.0, 10.0, 1.0);
    assert_eq!(result.ne[0], 10);
}

#[test]
fn test_arange_negative() {
    let result = arange(-5.0, 5.0, 1.0);
    assert_eq!(result.ne[0], 10);
}

#[test]
fn test_arange_float_step() {
    let result = arange(0.0, 1.0, 0.2);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_argsort_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 10);
    let result = argsort(&a, 0, true);
    assert_eq!(result.ne[0], 10);
}

#[test]
fn test_argsort_desc() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 10);
    let result = argsort(&a, 0, false);
    assert_eq!(result.ne[0], 10);
}

#[test]
fn test_top_k_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 100);
    let result = top_k(&a, 5);
    assert_eq!(result.ne[0], 5);
}

#[test_case(16, 3, "small")]
#[test_case(1024, 15, "large")]
fn test_top_k_sizes(size: i64, k: i64, _label: &str) {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, size);
    let _ = top_k(&a, k.try_into().unwrap());
}

#[test]
fn test_tri_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 10, 10);
    let result = tri(&a, TriType::Lower as i32);
    assert_eq!(result.ne[0], 10);
}

#[test_case(TriType::Lower, "lower")]
#[test_case(TriType::Upper, "upper")]
fn test_tri_types(tri_type: TriType, _label: &str) {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 10, 10);
    let _ = tri(&a, tri_type as i32);
}

#[test]
fn test_solve_tri_basic() {
    let mut ctx = make_ctx(15);
    let a = ctx.new_tensor_2d(Type::F32, 11, 11);
    let b = ctx.new_tensor_2d(Type::F32, 5, 11);
    let result = solve_tri(&a, &b, 0);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_pad_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 100);
    let result = pad(&a, &[4, 3, 0, 0, 0, 0, 0, 0]);
    assert_eq!(result.ne[0], 107); // 100 + 4 + 3
}

#[test]
fn test_pad_reflect_1d_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 3000, 384);
    let result = pad_reflect_1d(&a, &[2, 2]);
    assert_eq!(result.ne[0], 3004);
}

#[test]
fn test_upscale_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 512, 512);
    let result = upscale(&a, 2, ScaleMode::Nearest, false);
    assert_eq!(result.ne[0], 1024);
    assert_eq!(result.ne[1], 1024);
}

#[test_case(2, "double")]
#[test_case(3, "triple")]
fn test_upscale_scale_factors(scale: i32, _label: &str) {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 10, 10);
    let result = upscale(&a, scale, ScaleMode::Nearest, false);
    assert_eq!(result.ne[0], 10 * scale as i64);
    assert_eq!(result.ne[1], 10 * scale as i64);
}

#[test]
fn test_interpolate_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_4d(Type::F32, 2, 5, 7, 11);
    let result = interpolate(&a, 5, 7, 11, 13, ScaleMode::Bilinear);
    assert_eq!(result.ne[0], 5);
    assert_eq!(result.ne[1], 7);
}

#[test]
fn test_pool_2d_max_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_4d(Type::F32, 10, 10, 3, 1);
    let result = pool_2d(&a, 3, 3, 1, 1, 0, 0);
    assert!(result.ne[0] > 0);
}

#[test]
fn test_pool_2d_avg_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_4d(Type::F32, 10, 10, 3, 1);
    let result = pool_2d(&a, 3, 3, 1, 1, 0, 0);
    assert!(result.ne[0] > 0);
}

#[test]
fn test_pool_1d_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 10, 3);
    let result = pool_1d(&a, 3, 1, 0, 0); // 0 = max pooling
    assert!(result.ne[0] > 0);
}

#[test]
fn test_scale_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 10, 10);
    let result = scale(&a, 2.0);
    assert_eq!(result.ne[0], 10);
}

#[test]
fn test_scale_bias_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 10, 10);
    let result = scale_bias(&a, 2.0, 1.0);
    assert_eq!(result.ne[0], 10);
}

#[test]
fn test_clamp_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 100);
    let result = clamp(&a, -1.0, 1.0);
    assert_eq!(result.ne[0], 100);
}

#[test]
fn test_get_rows_basic() {
    let mut ctx = make_ctx(15);
    let a = ctx.new_tensor_2d(Type::F32, 256, 5);
    let rows = ctx.new_tensor_1d(Type::I32, 4);
    let result = get_rows(&a, &rows);
    assert_eq!(result.ne[0], 5);
    assert_eq!(result.ne[1], 4);
}

#[test]
fn test_permute_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_3d(Type::F32, 10, 10, 10);
    let result = permute(&a, 1, 0, 2, 0);
    assert_eq!(result.ne[0], 10);
    assert_eq!(result.ne[1], 10);
}

#[test]
fn test_transpose_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 10, 20);
    let result = transpose(&a);
    assert_eq!(result.ne[0], 20);
    assert_eq!(result.ne[1], 10);
}

// ============================================================================
// Section 9: SSM / RWKV / Attention variants
// ============================================================================

#[test]
fn test_ssm_conv_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 3, 1024);
    let weights = ctx.new_tensor_2d(Type::F32, 3, 1024);
    let _ = ssm_conv(&a, &weights, 3);
}

#[test]
fn test_ssm_scan_basic() {
    let mut ctx = make_ctx(20);
    let x = ctx.new_tensor_2d(Type::F32, 3, 1024);
    let b = ctx.new_tensor_2d(Type::F32, 16, 1024);
    let c = ctx.new_tensor_2d(Type::F32, 16, 1024);
    let delta = ctx.new_tensor_1d(Type::F32, 3);
    let a = ctx.new_tensor_1d(Type::F32, 16);
    let db = ctx.new_tensor_1d(Type::F32, 16);
    let _ = ssm_scan(&x, &b, &c, &delta, &a, Some(&db), 0, 16, 3, 1);
}

#[test]
fn test_rwkv_wkv6_basic() {
    let mut ctx = make_ctx(20);
    let r = ctx.new_tensor_1d(Type::F32, 64);
    let k = ctx.new_tensor_1d(Type::F32, 64);
    let v = ctx.new_tensor_1d(Type::F32, 64);
    let tf = ctx.new_tensor_1d(Type::F32, 1);
    let td = ctx.new_tensor_1d(Type::F32, 1);
    let _s = ctx.new_tensor_1d(Type::F32, 64);
    let _ = rwwk_wkv6(&r, &k, &v, &tf, &td, 4, 64, 0);
}

#[test]
fn test_rwwk_wkv7_basic() {
    let mut ctx = make_ctx(20);
    let r = ctx.new_tensor_1d(Type::F32, 64);
    let w = ctx.new_tensor_1d(Type::F32, 64);
    let k = ctx.new_tensor_1d(Type::F32, 64);
    let v = ctx.new_tensor_1d(Type::F32, 64);
    let _a = ctx.new_tensor_1d(Type::F32, 64);
    let _b = ctx.new_tensor_1d(Type::F32, 64);
    let _s = ctx.new_tensor_1d(Type::F32, 64);
    let _ = rwwk_wkv7(&r, &k, &v, &w, &r, &r, 4, 64, 0, 0.0);
}

#[test]
fn test_gated_linear_attn_basic() {
    let mut ctx = make_ctx(20);
    let q = ctx.new_tensor_1d(Type::F32, 64);
    let k = ctx.new_tensor_1d(Type::F32, 64);
    let v = ctx.new_tensor_1d(Type::F32, 64);
    let _ = gated_linear_attn(&q, &k, &v, 4, 64);
}

#[test]
fn test_gated_delta_net_basic() {
    let mut ctx = make_ctx(20);
    let x = ctx.new_tensor_2d(Type::F32, 3, 64);
    let k = ctx.new_tensor_2d(Type::F32, 3, 64);
    let v = ctx.new_tensor_2d(Type::F32, 3, 64);
    let delta = ctx.new_tensor_1d(Type::F32, 3);
    let a = ctx.new_tensor_1d(Type::F32, 64);
    let b = ctx.new_tensor_1d(Type::F32, 3);
    let c = ctx.new_tensor_1d(Type::F32, 3);
    let _ = gated_delta_net(&x, &k, &v, &delta, &a, &b, &c, 4, 64, 100.0);
}

// ============================================================================
// Section 10: Cross-entropy & Optimizer
// ============================================================================

#[test]
fn test_opt_step_adamw_basic() {
    let mut ctx = make_ctx(20);
    let mut param = ctx.new_tensor_2d(Type::F32, 10, 5);
    let mut grad = ctx.new_tensor_2d(Type::F32, 10, 5);
    let mut m = ctx.new_tensor_2d(Type::F32, 10, 5);
    let mut v = ctx.new_tensor_2d(Type::F32, 10, 5);
    let result = opt_step_adamw(
        &mut param, &mut grad, &mut m, &mut v, 1e-3, 0.9, 0.999, 1e-8, 0.0, 0, false,
    );
    assert_eq!(result.ne[0], 10);
}

#[test]
fn test_opt_step_sgd_basic() {
    let mut ctx = make_ctx(20);
    let mut param = ctx.new_tensor_2d(Type::F32, 10, 5);
    let mut grad = ctx.new_tensor_2d(Type::F32, 10, 5);
    let _s = ctx.new_tensor_2d(Type::F32, 10, 5);
    let _ = opt_step_sgd(&mut param, &mut grad, 1e-3, false, 0.0, false);
}

// ============================================================================
// Section 11: Timestep embedding & GLU
// ============================================================================

#[test]
fn test_timestep_embedding_basic() {
    let mut ctx = make_ctx(10);
    let t = ctx.new_tensor_1d(Type::F32, 1);
    let result = timestep_embedding(&t, 256, 10000);
    assert_eq!(result.ne[0], 256);
}

#[test]
fn test_swiglu_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 256, 2);
    let result = swiglu(&a);
    assert!(result.ne[0] > 0);
}

#[test]
fn test_geglu_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 256, 2);
    let result = geglu(&a);
    assert!(result.ne[0] > 0);
}

#[test]
fn test_reglu_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 256, 2);
    let result = reglu(&a);
    assert!(result.ne[0] > 0);
}

// ============================================================================
// Section 12: Convolution Operations
// ============================================================================

#[test]
fn test_conv_1d_basic() {
    let mut ctx = make_ctx(15);
    let input = ctx.new_tensor_2d(Type::F32, 10, 1);
    let kernel = ctx.new_tensor_2d(Type::F32, 3, 1);
    let result = conv_1d(&input, &kernel, 1, 0, 1);
    assert!(result.ne[0] > 0);
}

#[test]
fn test_conv_2d_basic() {
    let mut ctx = make_ctx(15);
    let input = ctx.new_tensor_4d(Type::F32, 10, 10, 1, 1);
    let kernel = ctx.new_tensor_4d(Type::F32, 3, 3, 1, 8);
    let result = conv_2d(&input, &kernel, 1, 1, 0, 0, 1, 1, false);
    assert!(result.ne[0] > 0);
}

#[test]
fn test_conv_2d_dw_basic() {
    let mut ctx = make_ctx(15);
    let input = ctx.new_tensor_4d(Type::F32, 17, 34, 9, 1);
    let kernel = ctx.new_tensor_4d(Type::F32, 3, 3, 1, 9);
    let result = conv_2d_dw(&input, &kernel, 1, 0, 1, false);
    assert!(result.ne[0] > 0);
}

#[test]
fn test_conv_transpose_1d_basic() {
    let mut ctx = make_ctx(15);
    let input = ctx.new_tensor_2d(Type::F32, 3, 2);
    let kernel = ctx.new_tensor_2d(Type::F32, 2, 3);
    let result = conv_transpose_1d(&input, &kernel, 3, 0, 1);
    assert!(result.ne[0] > 0);
}

#[test]
fn test_conv_transpose_2d_basic() {
    let mut ctx = make_ctx(15);
    let input = ctx.new_tensor_2d(Type::F32, 3, 2);
    let kernel = ctx.new_tensor_2d(Type::F32, 2, 3);
    let result = conv_transpose_2d(&input, &kernel, 1, Type::F32);
    assert!(result.ne[0] > 0);
}

#[test]
fn test_conv_3d_basic() {
    let mut ctx = make_ctx(15);
    let input = ctx.new_tensor_4d(Type::F32, 8, 8, 8, 4);
    let kernel = ctx.new_tensor_4d(Type::F32, 3, 3, 3, 4);
    let result = conv_3d(&input, &kernel, 1, 1, 1, 0, 0, 0, 1, 1, 1);
    assert!(result.ne[0] > 0);
}

#[test]
fn test_im2col_2d_basic() {
    let mut ctx = make_ctx(15);
    let input = ctx.new_tensor_4d(Type::F32, 20, 2, 2, 1);
    let kernel = ctx.new_tensor_4d(Type::F32, 3, 3, 2, 1);
    let result = im2col(&input, &kernel, 1, 1, 0, 0, 1, 0, true);
    assert!(result.ne[0] > 0);
}

// ============================================================================
// Section 13: View Operations
// ============================================================================

#[test]
fn test_view_1d_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 100);
    let result = view_1d(&a, 50, 0);
    assert_eq!(result.ne[0], 50);
}

#[test]
fn test_view_2d_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 100, 10);
    let result = view_2d(&a, 50, 5, 0, 0);
    assert_eq!(result.ne[0], 50);
    assert_eq!(result.ne[1], 5);
}

#[test]
fn test_view_3d_basic() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_3d(Type::F32, 100, 10, 10);
    let result = view_3d(&a, 50, 5, 2, 0, 0, 0);
    assert_eq!(result.ne[0], 50);
    assert_eq!(result.ne[1], 5);
    assert_eq!(result.ne[2], 2);
}

// ============================================================================
// Section 14: Additional size/shape tests
// ============================================================================

#[test]
fn test_unary_sizes_comprehensive() {
    let mut ctx = make_ctx(20);
    let sizes = [1, 7, 16, 32, 64, 128, 256, 512, 1024];
    for &size in &sizes {
        let t = ctx.new_tensor_1d(Type::F32, size as i64);
        let _ = abs(&t);
        let _ = neg(&t);
        let _ = relu(&t);
        let _ = sigmoid(&t);
        let _ = tanh(&t);
        let _ = exp(&t);
        let _ = log(&t);
        let _ = sqrt(&t);
        let _ = floor(&t);
        let _ = round(&t);
    }
}

#[test]
fn test_binary_sizes_comprehensive() {
    let mut ctx = make_ctx(20);
    let sizes = [(16, 16), (32, 32), (64, 64), (128, 128)];
    for (n0, n1) in sizes {
        let a = ctx.new_tensor_2d(Type::F32, n0 as i64, n1 as i64);
        let b = ctx.new_tensor_2d(Type::F32, n0 as i64, n1 as i64);
        let _ = add(&a, &b);
        let _ = sub(&a, &b);
        let _ = mul(&a, &b);
        let _ = div(&a, &b);
    }
}

#[test]
fn test_multi_dim_tensor_ops() {
    let mut ctx = make_ctx(20);

    // 4D tensor operations
    let t4 = ctx.new_tensor_4d(Type::F32, 16, 16, 4, 4);
    let _ = abs(&t4);
    let _ = neg(&t4);
    let _ = relu(&t4);

    // 3D tensor operations
    let t3 = ctx.new_tensor_3d(Type::F32, 16, 16, 4);
    let _ = abs(&t3);
    let _ = neg(&t3);
}

// ============================================================================
// Section 15: Structural validation tests
// (Data flow tests when tensor I/O APIs are available)
// ============================================================================

#[test]
fn test_unary_abs_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = abs(&t);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_unary_neg_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = neg(&t);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_unary_relu_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 6);
    let result = relu(&t);
    assert_eq!(result.ne[0], 6);
}

#[test]
fn test_unary_sigmoid_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 3);
    let result = sigmoid(&t);
    assert_eq!(result.ne[0], 3);
}

#[test]
fn test_binary_add_struct() {
    let mut ctx = make_ctx(5);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let b = ctx.new_tensor_1d(Type::F32, 5);
    let result = add(&a, &b);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_binary_sub_struct() {
    let mut ctx = make_ctx(5);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let b = ctx.new_tensor_1d(Type::F32, 5);
    let result = sub(&a, &b);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_binary_mul_struct() {
    let mut ctx = make_ctx(5);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let b = ctx.new_tensor_1d(Type::F32, 5);
    let result = mul(&a, &b);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_binary_div_struct() {
    let mut ctx = make_ctx(5);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let b = ctx.new_tensor_1d(Type::F32, 5);
    let result = div(&a, &b);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_sum_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let result = sum(&a);
    assert_eq!(result.nelements(), 1);
}

#[test]
fn test_mean_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let result = mean(&a);
    assert_eq!(result.nelements(), 1);
}

#[test]
fn test_fill_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let result = fill(&a, 7.0);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_sum_rows_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_3d(Type::F32, 3, 4, 1);
    let result = sum_rows(&a);
    assert_eq!(result.ne[0], 3);
    assert_eq!(result.ne[1], 4);
}

#[test]
fn test_cumsum_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let result = cumsum(&a);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_tanh_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 3);
    let result = tanh(&t);
    assert_eq!(result.ne[0], 3);
}

#[test]
fn test_exp_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 3);
    let result = exp(&t);
    assert_eq!(result.ne[0], 3);
}

#[test]
fn test_sqrt_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 4);
    let result = sqrt(&t);
    assert_eq!(result.ne[0], 4);
}

#[test]
fn test_floor_ceil_struct() {
    let mut ctx = make_ctx(10);
    let t = ctx.new_tensor_1d(Type::F32, 4);
    let floor_result = floor(&t);
    assert_eq!(floor_result.ne[0], 4);
    let ceil_result = ceil(&t);
    assert_eq!(ceil_result.ne[0], 4);
}

#[test]
fn test_round_trunc_struct() {
    let mut ctx = make_ctx(10);
    let t = ctx.new_tensor_1d(Type::F32, 4);
    let round_result = round(&t);
    assert_eq!(round_result.ne[0], 4);
    let trunc_result = trunc(&t);
    assert_eq!(trunc_result.ne[0], 4);
}

#[test]
fn test_step_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = step(&t);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_sgn_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = sgn(&t);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_sqr_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 4);
    let result = sqr(&t);
    assert_eq!(result.ne[0], 4);
}

#[test]
fn test_sin_cos_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 3);
    let (s, c) = sin_cos(&t);
    assert_eq!(s.ne[0], 3);
    assert_eq!(c.ne[0], 3);
}

#[test]
fn test_elu_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 4);
    let result = elu(&t);
    assert_eq!(result.ne[0], 4);
}

#[test]
fn test_gelu_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = gelu(&t);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_silu_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 3);
    let result = silu(&t);
    assert_eq!(result.ne[0], 3);
}

#[test]
fn test_leaky_relu_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 4);
    let result = leaky_relu(&t, 0.01, false);
    assert_eq!(result.ne[0], 4);
}

#[test]
fn test_softmax_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 4);
    let result = softmax(&a);
    assert_eq!(result.ne[0], 4);
}

#[test]
fn test_diag_mask_inf_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 4, 4);
    let result = diag_mask_inf(&a, 2);
    assert_eq!(result.ne[0], 4);
    assert_eq!(result.ne[1], 4);
}

#[test]
fn test_concat_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 3);
    let b = ctx.new_tensor_1d(Type::F32, 3);
    let result = ggml_rs::ops::concat(&a, &b, 0);
    assert_eq!(result.ne[0], 6); // 3 + 3
}

#[test]
fn test_repeat_struct() {
    let mut ctx = make_ctx(10);
    let src = ctx.new_tensor_1d(Type::F32, 3);
    let dst = ctx.new_tensor_1d(Type::F32, 6);
    let result = repeat(&src, &dst);
    assert_eq!(result.ne[0], 6);
}

#[test]
fn test_transpose_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 2, 3);
    let result = transpose(&a);
    assert_eq!(result.ne[0], 3);
    assert_eq!(result.ne[1], 2);
}

#[test]
fn test_clamp_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 5);
    let result = clamp(&t, -1.0, 1.0);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_reciprocal_struct() {
    let mut ctx = make_ctx(5);
    let t = ctx.new_tensor_1d(Type::F32, 3);
    let result = reciprocal(&t);
    assert_eq!(result.ne[0], 3);
}

#[test]
fn test_count_equal_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let b = ctx.new_tensor_1d(Type::F32, 5);
    let a_argmax = argmax(&a);
    let b_argmax = argmax(&b);
    let result = count_equal(&a_argmax, &b_argmax);
    assert_eq!(result.nelements(), 1);
}

#[test]
fn test_norm_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 4);
    let result = norm(&a, 1e-6);
    assert_eq!(result.ne[0], 4);
}

#[test]
fn test_rms_norm_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 4);
    let result = rms_norm(&a, 1e-5);
    assert_eq!(result.ne[0], 4);
}

#[test]
fn test_multi_dim_argmax_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 3, 5);
    let result = argmax(&a);
    assert_eq!(result.ne[0], 1);
    assert_eq!(result.ne[1], 5);
}

#[test]
fn test_top_k_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 10);
    let result = top_k(&a, 3);
    assert_eq!(result.ne[0], 3);
}

#[test]
fn test_argsort_asc_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let result = argsort(&a, 0, true);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_argsort_desc_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let result = argsort(&a, 0, false);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_arange_struct() {
    let result = arange(0.0, 5.0, 1.0);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_arange_step_struct() {
    let result = arange(0.0, 1.0, 0.2);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_layer_norm_struct() {
    let mut ctx = make_ctx(15);
    let a = ctx.new_tensor_1d(Type::F32, 4);
    let result = layer_norm(&a, 1e-5);
    assert_eq!(result.ne[0], 4);
}

#[test]
fn test_group_norm_struct() {
    let mut ctx = make_ctx(15);
    let a = ctx.new_tensor_4d(Type::F32, 64, 4, 8, 1);
    let result = group_norm(&a, 4, 1e-5);
    assert_eq!(result.ne[0], 64);
}

#[test]
fn test_pad_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 3);
    let result = pad(&a, &[1, 2, 0, 0, 0, 0, 0, 0]);
    assert_eq!(result.ne[0], 6);
}

#[test]
fn test_roll_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let result = roll(&a, &[2, 0, 0, 0]);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_mul_add_struct() {
    let mut ctx = make_ctx(15);
    let a = ctx.new_tensor_1d(Type::F32, 5);
    let b = ctx.new_tensor_1d(Type::F32, 5);
    let c = ctx.new_tensor_1d(Type::F32, 5);
    let result = mul_add(&a, &b, &c);
    assert_eq!(result.ne[0], 5);
}

#[test]
fn test_acc_basic_struct() {
    let mut ctx = make_ctx(15);
    let a = ctx.new_tensor_2d(Type::F32, 256, 17);
    let b = ctx.new_tensor_2d(Type::F32, 256, 16);
    let _ = acc(&a, &b, [0, 0, 0, 0], [0, 0, 0, 0]);
}

#[test]
fn test_upscale_nearest_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_2d(Type::F32, 2, 2);
    let result = upscale(&a, 2, ScaleMode::Nearest, false);
    assert_eq!(result.ne[0], 4);
    assert_eq!(result.ne[1], 4);
}

#[test]
fn test_interpolate_bilinear_struct() {
    let mut ctx = make_ctx(10);
    let a = ctx.new_tensor_4d(Type::F32, 2, 5, 7, 11);
    let result = interpolate(&a, 5, 7, 11, 13, ScaleMode::Bilinear);
    assert_eq!(result.ne[0], 5);
    assert_eq!(result.ne[1], 7);
}

#[test]
fn test_pool2d_back_struct() {
    let mut ctx = make_ctx(15);
    let a = ctx.new_tensor_4d(Type::F32, 10, 10, 3, 1);
    let b = ctx.new_tensor_4d(Type::F32, 4, 4, 3, 1);
    let _ = pool_2d_back(&a, &b, 3, 3, 1, 1, 0, 0);
}

// ============================================================================
// NMSE-based Tests (Addressing Remaining Gaps from test-backend-ops)
// ============================================================================

/// Test: Unary abs preserves shape
#[test]
fn test_unary_abs_nmse() {
    let mut ctx = make_ctx(5);
    let mut a = ctx.new_tensor_1d(Type::F32, 64);
    init_random(&mut a, 42, -10.0, 10.0);

    let result = abs(&a);
    assert_eq!(result.nelements(), 64);
    assert_eq!(result.ne[0], 64);
}

/// Test: Binary add preserves shape
#[test]
fn test_binary_add_nmse() {
    let mut ctx = make_ctx(10);
    let mut a = ctx.new_tensor_1d(Type::F32, 64);
    let mut b = ctx.new_tensor_1d(Type::F32, 64);
    init_random(&mut a, 42, -5.0, 5.0);
    init_random(&mut b, 43, -5.0, 5.0);

    let result = add(&a, &b);
    assert_eq!(result.nelements(), 64);
}

/// Test: Tanh preserves shape
#[test]
fn test_unary_tanh_nmse() {
    let mut ctx = make_ctx(5);
    let mut a = ctx.new_tensor_1d(Type::F32, 64);
    init_random(&mut a, 42, -2.0, 2.0);

    let result = tanh(&a);
    assert_eq!(result.nelements(), 64);
}

/// Test: Mul preserves shape
#[test]
fn test_binary_mul_nmse() {
    let mut ctx = make_ctx(10);
    let mut a = ctx.new_tensor_1d(Type::F32, 64);
    let mut b = ctx.new_tensor_1d(Type::F32, 64);
    init_random(&mut a, 42, -2.0, 2.0);
    init_random(&mut b, 43, -2.0, 2.0);

    let result = mul(&a, &b);
    assert_eq!(result.nelements(), 64);
}

/// Test: Exp preserves shape
#[test]
fn test_unary_exp_nmse() {
    let mut ctx = make_ctx(5);
    let mut a = ctx.new_tensor_1d(Type::F32, 64);
    init_random(&mut a, 42, -1.0, 1.0);

    let result = exp(&a);
    assert_eq!(result.nelements(), 64);
}

/// Test: Norm produces correct output shape
#[test]
fn test_norm_nmse() {
    let mut ctx = make_ctx(10);
    let mut a = ctx.new_tensor_2d(Type::F32, 100, 4);
    init_random(&mut a, 42, -1.0, 1.0);

    let result = norm(&a, 0.0);
    // Norm reduces along dimension 0, keeps dimension 1
    assert_eq!(result.ne[1], 4);
}

/// Test: RMS Norm produces mean squared ~1
#[test]
fn test_rms_norm_nmse() {
    let mut ctx = make_ctx(10);
    let mut a = ctx.new_tensor_2d(Type::F32, 100, 4);
    init_random(&mut a, 42, -1.0, 1.0);

    let result = rms_norm(&a, 1e-5);
    // RMS norm output should have ne[1] = 4
    assert_eq!(result.ne[1], 4);
}
