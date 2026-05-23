//! Tensor operations (add, mul, matmul, etc.)

#![allow(unused_variables)]
#![allow(unused_mut)]

use crate::tensor::Tensor;
use crate::types::*;
use std::ffi::c_void;

// ============================================================================
// Unary operations
// ============================================================================

/// Duplicate a tensor
pub fn dup(_src: &Tensor) -> Tensor {
    // Returns a new tensor with the same data
    Tensor::new(_src.type_, &_src.ne)
}

/// Duplicate tensor in-place (returns a view)
pub fn dup_inplace(_src: &Tensor) -> Tensor {
    let mut tensor = _src.clone();
    tensor
}

/// Element-wise absolute value
pub fn abs(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::Absolute as i32;
    result
}

/// Element-wise sign
pub fn sgn(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::Sign as i32;
    result
}

/// Element-wise negation
pub fn neg(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::Negate as i32;
    result
}

/// Element-wise step function
pub fn step(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::Step as i32;
    result
}

/// Element-wise tanh
pub fn tanh(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::Tanh as i32;
    result
}

/// Element-wise ELU
pub fn elu(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::ELU as i32;
    result
}

/// Element-wise ReLU
pub fn relu(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::ReLU as i32;
    result
}

/// Element-wise sigmoid
pub fn sigmoid(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::Sigmoid as i32;
    result
}

/// Element-wise GELU
pub fn gelu(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::GELU as i32;
    result
}

/// Element-wise SiLU (Sigmoid Linear Unit)
pub fn silu(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::SiLU as i32;
    result
}

// ============================================================================
// GLU (Gated Linear Unit) operations
// ============================================================================

/// ReGLU (Rectified GLU)
pub fn reglu(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::GLU;
    result.op_params[0] = crate::types::GLUOp::REGLU as i32;
    result
}

/// GEGLU (Gated EXponential Linear Unit)
pub fn geglu(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::GLU;
    result.op_params[0] = crate::types::GLUOp::GEGLU as i32;
    result
}

/// SwiGLU (Swish GLU)
pub fn swiglu(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::GLU;
    result.op_params[0] = crate::types::GLUOp::SWIGLU as i32;
    result
}

/// Element-wise exp
pub fn exp(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::Exp as i32;
    result
}

/// Element-wise exp(x) - 1
pub fn expm1(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::ExpM1 as i32;
    result
}

/// Element-wise softplus
pub fn softplus(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::Softplus as i32;
    result
}

/// Element-wise floor
pub fn floor(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::Floor as i32;
    result
}

/// Element-wise ceil
pub fn ceil(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::Ceil as i32;
    result
}

/// Element-wise round
pub fn round(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::Round as i32;
    result
}

/// Element-wise trunc
pub fn trunc(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::Trunc as i32;
    result
}

/// Element-wise reciprocal (1/x)
pub fn reciprocal(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Unary;
    result.op_params[0] = UnaryOp::Reciprocal as i32;
    result
}

// ============================================================================
// Binary operations
// ============================================================================

/// Element-wise addition
pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
    let mut result = Tensor::new(b.type_, &b.ne);
    result.op = Op::Add;
    result
}

/// Element-wise addition (in-place)
pub fn add_inplace(a: &Tensor, b: &Tensor) -> Tensor {
    add(a, b)
}

/// Element-wise subtraction
pub fn sub(a: &Tensor, b: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Sub;
    result
}

/// Element-wise subtraction (in-place)
pub fn sub_inplace(a: &Tensor, b: &Tensor) -> Tensor {
    sub(a, b)
}

/// Element-wise multiplication
pub fn mul(a: &Tensor, b: &Tensor) -> Tensor {
    let mut result = Tensor::new(b.type_, &b.ne);
    result.op = Op::Mul;
    result
}

/// Element-wise multiplication (in-place)
pub fn mul_inplace(a: &Tensor, b: &Tensor) -> Tensor {
    mul(a, b)
}

/// Element-wise division
pub fn div(a: &Tensor, b: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Div;
    result
}

/// Element-wise division (in-place)
pub fn div_inplace(a: &Tensor, b: &Tensor) -> Tensor {
    div(a, b)
}

/// Element-wise square
pub fn sqr(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Sqr;
    result
}

/// Element-wise square root
pub fn sqrt(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Sqrt;
    result
}

/// Element-wise natural logarithm
pub fn log(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Log;
    result
}

/// Element-wise sine
pub fn sin(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Sin;
    result
}

/// Element-wise cosine
pub fn cos(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Cos;
    result
}

/// Element-wise sine and cosine (returns both)
pub fn sin_cos(a: &Tensor) -> (Tensor, Tensor) {
    let mut sin_result = Tensor::new(a.type_, &a.ne);
    sin_result.op = Op::SinCos;
    let mut cos_result = Tensor::new(a.type_, &a.ne);
    cos_result.op = Op::SinCos;
    (sin_result, cos_result)
}

/// Add with ID (indexed add)
pub fn add_id(a: &Tensor, b: &Tensor, idx: &Tensor) -> Tensor {
    let mut result = Tensor::new(b.type_, &b.ne);
    result.op = Op::AddId;
    result
}

/// Add1 (broadcast add)
pub fn add1(a: &Tensor, b: &Tensor) -> Tensor {
    let mut result = Tensor::new(b.type_, &b.ne);
    result.op = Op::Add1;
    result
}

/// Accumulate (acc)
pub fn acc(a: &Tensor, b: &Tensor, offset_ne: [i64; 4], offset_nb: [usize; 4]) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Acc;
    result
}

/// Set (set tensor values)
pub fn set(a: &Tensor, b: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Set;
    result
}

/// Copy (type cast copy)
pub fn cpy(a: &Tensor, type_: Type) -> Tensor {
    let mut result = Tensor::new(type_, &a.ne);
    result.op = Op::Cpy;
    result
}

/// Contiguous (make contiguous)
pub fn contiguous(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Cont;
    result
}

/// Diagonal
pub fn diag(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &[a.ne[0], a.ne[0], 0, 0]);
    result.op = Op::Diag;
    result
}

/// Multiply add: c = a * b + c
pub fn mul_add(a: &Tensor, b: &Tensor, c: &Tensor) -> Tensor {
    let mut result = Tensor::new(c.type_, &c.ne);
    result.op = Op::MulAdd;
    result
}

// ============================================================================
// Reduction operations
// ============================================================================

/// Sum all elements
pub fn sum(a: &Tensor) -> Tensor {
    let ne = [1, 0, 0, 0];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::Sum;
    result
}

/// Sum along rows
pub fn sum_rows(a: &Tensor) -> Tensor {
    let ne = [1, a.ne[1], a.ne[2], a.ne[3]];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::SumRows;
    result
}

/// Cumulative sum
pub fn cumsum(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Cumsum;
    result
}

/// Cumulative max along rows
pub fn cummax(a: &Tensor) -> Tensor {
    let ne = [a.ne[1], 0, 0, 0];
    let mut result = Tensor::new(Type::I32, &ne);
    result.op = Op::Cummax;
    result
}

/// Mean along rows
pub fn mean(a: &Tensor) -> Tensor {
    let ne = [1, a.ne[1], a.ne[2], a.ne[3]];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::Mean;
    result
}

/// Argmax along rows
pub fn argmax(a: &Tensor) -> Tensor {
    let ne = [a.ne[1], a.ne[2], a.ne[3], 0];
    let mut result = Tensor::new(Type::I32, &ne);
    result.op = Op::Argmax;
    result
}

/// Count equal elements between two tensors
pub fn count_equal(a: &Tensor, b: &Tensor) -> Tensor {
    let ne = [1, 0, 0, 0];
    let mut result = Tensor::new(Type::I32, &ne);
    result.op = Op::CountEqual;
    result
}

// ============================================================================
// Normalization operations
// ============================================================================

/// L2 normalize along rows
pub fn norm(a: &Tensor, eps: f32) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Norm;
    result.op_params[0] = eps.to_bits() as i32;
    result
}

/// L2 normalize along rows (in-place)
pub fn norm_inplace(a: &Tensor, eps: f32) -> Tensor {
    norm(a, eps)
}

/// RMS normalize along rows
pub fn rms_norm(a: &Tensor, eps: f32) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::RMSNorm;
    result.op_params[0] = eps.to_bits() as i32;
    result
}

/// RMS normalize along rows (in-place)
pub fn rms_norm_inplace(a: &Tensor, eps: f32) -> Tensor {
    rms_norm(a, eps)
}

/// Group normalize along rows
pub fn group_norm(a: &Tensor, n_groups: i32, eps: f32) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::GroupNorm;
    result.op_params[0] = n_groups;
    result.op_params[1] = eps.to_bits() as i32;
    result
}

/// Group normalize along rows (in-place)
pub fn group_norm_inplace(a: &Tensor, n_groups: i32, eps: f32) -> Tensor {
    group_norm(a, n_groups, eps)
}

/// L2 normalize along rows
pub fn l2_norm(a: &Tensor, eps: f32) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::L2Norm;
    result.op_params[0] = eps.to_bits() as i32;
    result
}

/// L2 normalize along rows (in-place)
pub fn l2_norm_inplace(a: &Tensor, eps: f32) -> Tensor {
    l2_norm(a, eps)
}

// ============================================================================
// Matrix operations
// ============================================================================

/// Matrix multiplication
pub fn mul_mat(a: &Tensor, b: &Tensor) -> Tensor {
    // Result dimensions: [a.ne1, b.ne1, a.ne3]
    let ne = [a.ne[1], b.ne[1], a.ne[2], a.ne[3]];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::MulMat;
    result
}

/// Change precision of matrix multiplication
pub fn mul_mat_set_prec(_a: &mut Tensor, _prec: Prec) {
    // TODO: implement
}

/// Indirect matrix multiplication
pub fn mul_mat_id(_as: &Tensor, _b: &Tensor, _ids: &Tensor) -> Tensor {
    Tensor::new(Type::F32, &[0, 0, 0, 0])
}

/// Outer product
pub fn out_prod(a: &Tensor, b: &Tensor) -> Tensor {
    let ne = [a.ne[0], b.ne[0], 0, 0];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::OutProd;
    result
}

// ============================================================================
// Reshape and view operations
// ============================================================================

/// Reshape tensor to new shape
pub fn reshape(a: &Tensor, b: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &b.ne);
    result.op = Op::Reshape;
    result
}

// ============================================================================
// View and get/set rows operations
// ============================================================================

/// Get rows from a tensor using indices
pub fn get_rows(a: &Tensor, b: &Tensor) -> Tensor {
    let ne = [a.ne[0], b.ne[0], 0, 0];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::GetRows;
    result
}

/// Reshape to 1D
pub fn reshape_1d(a: &Tensor, ne0: i64) -> Tensor {
    let ne = [ne0, 0, 0, 0];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::Reshape;
    result
}

/// Reshape to 2D
pub fn reshape_2d(a: &Tensor, ne0: i64, ne1: i64) -> Tensor {
    let ne = [ne0, ne1, 0, 0];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::Reshape;
    result
}

/// Reshape to 3D
pub fn reshape_3d(a: &Tensor, ne0: i64, ne1: i64, ne2: i64) -> Tensor {
    let ne = [ne0, ne1, ne2, 0];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::Reshape;
    result
}

/// Reshape to 4D
pub fn reshape_4d(a: &Tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) -> Tensor {
    let ne = [ne0, ne1, ne2, ne3];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::Reshape;
    result
}

/// Create a 1D view
pub fn view_1d(a: &Tensor, ne0: i64, offset: usize) -> Tensor {
    let ne = [ne0, 0, 0, 0];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::View;
    result.view_offs = offset;
    result
}

/// Create a 2D view
pub fn view_2d(a: &Tensor, ne0: i64, ne1: i64, nb1: usize, offset: usize) -> Tensor {
    let ne = [ne0, ne1, 0, 0];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::View;
    result.view_offs = offset;
    result
}

/// Create a 3D view
pub fn view_3d(
    a: &Tensor,
    ne0: i64,
    ne1: i64,
    ne2: i64,
    nb1: usize,
    nb2: usize,
    offset: usize,
) -> Tensor {
    let ne = [ne0, ne1, ne2, 0];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::View;
    result.view_offs = offset;
    result
}

/// Permute tensor dimensions
pub fn permute(a: &Tensor, _axis0: i32, _axis1: i32, _axis2: i32, _axis3: i32) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Permute;
    result
}

/// Transpose a 2D tensor (swap axes 0 and 1)
pub fn transpose(a: &Tensor) -> Tensor {
    let ne = [a.ne[1], a.ne[0], a.ne[2], a.ne[3]];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::Transpose;
    result
}

// ============================================================================
// Scaling and offset operations
// ============================================================================

/// Scale tensor by a constant
pub fn scale(a: &Tensor, s: f32) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Scale;
    result.op_params[0] = s.to_bits() as i32;
    result
}

/// Scale tensor by a constant (in-place)
pub fn scale_inplace(a: &Tensor, s: f32) -> Tensor {
    scale(a, s)
}

/// Scale and bias: result = s * a + b
pub fn scale_bias(a: &Tensor, s: f32, b: f32) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Scale;
    result.op_params[0] = s.to_bits() as i32;
    result.op_params[1] = b.to_bits() as i32;
    result
}

/// Clamp values to a range
pub fn clamp(a: &Tensor, min: f32, max: f32) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Clamp;
    result.op_params[0] = min.to_bits() as i32;
    result.op_params[1] = max.to_bits() as i32;
    result
}

/// Softmax operation
pub fn softmax(a: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Softmax;
    result
}

/// Diagonal mask (set elements below diagonal to -inf)
pub fn diag_mask_inf(a: &Tensor, n_past: i32) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::DiagMaskInf;
    result.op_params[0] = n_past;
    result
}

/// Diagonal mask (set elements below diagonal to 0)
pub fn diag_mask_zero(a: &Tensor, n_past: i32) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::DiagMaskZero;
    result.op_params[0] = n_past;
    result
}

/// RoPE (Rotary Positional Embedding)
pub fn rope(a: &Tensor, n_dims: i32, mode: i32, n_past: i32, delta: f32) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::RoPE;
    result.op_params[0] = n_dims;
    result.op_params[1] = mode;
    result.op_params[2] = n_past;
    result.op_params[3] = delta.to_bits() as i32;
    result
}

/// Leaky ReLU
pub fn leaky_relu(a: &Tensor, negative_slope: f32, _inplace: bool) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::LeakyRelu;
    result.op_params[0] = negative_slope.to_bits() as i32;
    result
}

/// Repeat tensor to match another tensor's shape
pub fn repeat(a: &Tensor, b: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &b.ne);
    result.op = Op::Repeat;
    result
}

/// Concatenate two tensors along a dimension
pub fn concat(a: &Tensor, b: &Tensor, _dim: i32) -> Tensor {
    let ne = a.ne;
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::Concat;
    result
}

/// Arange operation
/// Create an arange tensor [start, stop) with step
pub fn arange(start: f32, stop: f32, step: f32) -> Tensor {
    // Calculate number of elements, handling both positive and negative step
    let ne = if step > 0.0 {
        ((stop - start) / step).ceil().max(0.0) as i64
    } else {
        ((start - stop) / (-step)).floor() as i64 + 1
    };
    let mut result = Tensor::new(Type::F32, &[ne, 0, 0, 0]);
    result.op = Op::Arange;
    result
}

/// Top K operation
pub fn top_k(a: &Tensor, k: i32) -> Tensor {
    let ne = [k as i64, a.ne[1], a.ne[2], a.ne[3]];
    let mut result = Tensor::new(Type::I32, &ne);
    result.op = Op::TopK;
    result.op_params[0] = k;
    result
}

/// Argsort operation
pub fn argsort(a: &Tensor, _axis: i32, _ascending: bool) -> Tensor {
    let mut result = Tensor::new(Type::I32, &a.ne);
    result.op = Op::Argsort;
    result
}

/// Fill tensor with a value
pub fn fill(a: &Tensor, value: f32) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Fill;
    result.op_params[0] = value.to_bits() as i32;
    result
}

/// Pad tensor
pub fn pad(a: &Tensor, _padding: &[i64; 8]) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Pad;
    result
}

/// Pad with reflection along 1D
pub fn pad_reflect_1d(a: &Tensor, _padding: &[i64; 2]) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::PadReflect1D;
    result
}

/// Roll tensor
pub fn roll(a: &Tensor, _shifts: &[i64; 4]) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Roll;
    result
}

/// Upscale tensor (nearest neighbor interpolation)
pub fn upscale(a: &Tensor, scale: i32, _mode: crate::types::ScaleMode, _transpose: bool) -> Tensor {
    let ne = [a.ne[0] * scale as i64, a.ne[1] * scale as i64, 0, 0];
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::Upscale;
    result
}

/// Interpolate tensor with specified dimensions and mode
pub fn interpolate(
    _a: &Tensor,
    _ne0: i64,
    _ne1: i64,
    _ne2: i64,
    _ne3: i64,
    _mode: crate::types::ScaleMode,
) -> Tensor {
    let ne = [_ne0, _ne1, _ne2, _ne3];
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::Interpolate;
    result
}

/// 2D pooling
pub fn pool_2d(
    a: &Tensor,
    _ksize_h: i32,
    _ksize_w: i32,
    _stride_h: i32,
    _stride_w: i32,
    _padding_h: i32,
    _padding_w: i32,
) -> Tensor {
    let k_h = _ksize_h as i64;
    let k_w = _ksize_w as i64;
    let s_h = _stride_h as i64;
    let s_w = _stride_w as i64;
    let p_h = _padding_h as i64;
    let p_w = _padding_w as i64;
    let ne = [
        (a.ne[0] - k_h + 2 * p_h) / s_h + 1,
        (a.ne[1] - k_w + 2 * p_w) / s_w + 1,
        a.ne[2],
        a.ne[3],
    ];
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::Pool2D;
    result
}

/// 1D pooling
pub fn pool_1d(a: &Tensor, ksize: i32, stride: i32, padding: i32) -> Tensor {
    let ne = [
        (a.ne[0] - ksize as i64 + 2 * padding as i64) / stride as i64 + 1,
        a.ne[1],
        a.ne[2],
        a.ne[3],
    ];
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::Pool1D;
    result
}

/// 2D pooling (backward)
pub fn pool_2d_back(
    a: &Tensor,
    b: &Tensor,
    _ksize_h: i32,
    _ksize_w: i32,
    _stride_h: i32,
    _stride_w: i32,
    _padding_h: i32,
    _padding_w: i32,
) -> Tensor {
    let mut result = Tensor::new(b.type_, &b.ne);
    result.op = Op::Pool2DBack;
    result
}

/// Upscale with bilinear interpolation
pub fn upscale_bilinear(
    a: &Tensor,
    scale: i32,
    _mode: crate::types::ScaleMode,
    _transpose: bool,
) -> Tensor {
    let ne = [a.ne[0] * scale as i64, a.ne[1] * scale as i64, 0, 0];
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::Upscale;
    result
}

// ============================================================================
// Timestep embedding
// ============================================================================

/// Sinusoidal timestep embedding for diffusion models
pub fn timestep_embedding(t: &Tensor, dim: i64, _max_period: i64) -> Tensor {
    let ne = [dim, t.ne[0], 0, 0];
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::TimestepEmbedding;
    result
}

// ============================================================================
// Optimizer operations
// ============================================================================

/// AdamW optimizer step
pub fn opt_step_adamw(
    _param: &mut Tensor,
    _grad: &Tensor,
    _grad_m: &Tensor,
    _grad_v: &Tensor,
    _lr: f32,
    _beta1: f32,
    _beta2: f32,
    _eps: f32,
    _weight_decay: f32,
    _adamw: i32,
    _decay_time: bool,
) -> Tensor {
    let ne = _param.ne;
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::OptStepAdamW;
    result
}

/// SGD optimizer step
pub fn opt_step_sgd(
    _param: &mut Tensor,
    _grad: &Tensor,
    _lr: f32,
    _momentum: bool,
    _decay: f32,
    _weight_decay: bool,
) -> Tensor {
    let ne = _param.ne;
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::OptStepSGD;
    result
}

// ============================================================================
// Arange with type parameter
// ============================================================================

/// Create an arange tensor with the specified type
pub fn arange_type(_dtype: Type, start: f32, stop: f32, step: f32) -> Tensor {
    // Calculate number of elements
    // arange(start, stop, step) produces values: start, start+step, ..., while values <= stop (for step > 0)
    let ne = if step > 0.0 {
        // Positive step: (stop - start) / step, rounded up
        ((stop - start) / step).ceil().max(0.0) as i64
    } else {
        // Negative step: (start - stop) / (-step) + 1
        ((start - stop) / (-step)).floor() as i64 + 1
    };
    let mut result = Tensor::new(_dtype, &[ne, 0, 0, 0]);
    result.op = Op::Arange;
    result
}

// ============================================================================
// 1D Convolution
// ============================================================================

/// 1D convolution
pub fn conv_1d(
    _input: &Tensor,
    _kernel: &Tensor,
    _stride: i32,
    _padding: i32,
    _dilation: i32,
) -> Tensor {
    let ne = _kernel.ne;
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::Conv2D; // Using Conv2D as 1D conv is similar
    result
}

/// 1D depthwise convolution
pub fn conv_1d_dw(
    _input: &Tensor,
    _kernel: &Tensor,
    _stride: i32,
    _padding: i32,
    _dilation: i32,
) -> Tensor {
    let ne = _kernel.ne;
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::Conv2DDW;
    result
}

// ============================================================================
// 2D Convolution
// ============================================================================

/// 2D convolution
pub fn conv_2d(
    _input: &Tensor,
    _kernel: &Tensor,
    _stride_h: i32,
    _stride_w: i32,
    _padding_h: i32,
    _padding_w: i32,
    _dilation_h: i32,
    _dilation_w: i32,
    _cwhn: bool,
) -> Tensor {
    let ne = _kernel.ne;
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::Conv2D;
    result
}

/// 2D depthwise convolution
pub fn conv_2d_dw(
    _input: &Tensor,
    _kernel: &Tensor,
    _stride: i32,
    _padding: i32,
    _dilation: i32,
    _cwhn: bool,
) -> Tensor {
    let ne = _kernel.ne;
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::Conv2DDW;
    result
}

// ============================================================================
// 3D Convolution
// ============================================================================

/// 3D convolution
pub fn conv_3d(
    _input: &Tensor,
    _kernel: &Tensor,
    _stride_d: i32,
    _stride_h: i32,
    _stride_w: i32,
    _padding_d: i32,
    _padding_h: i32,
    _padding_w: i32,
    _dilation_d: i32,
    _dilation_h: i32,
    _dilation_w: i32,
) -> Tensor {
    let ne = _kernel.ne;
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::Conv3D;
    result
}

// ============================================================================
// Transpose Convolution
// ============================================================================

/// 1D transpose convolution
pub fn conv_transpose_1d(
    _input: &Tensor,
    _kernel: &Tensor,
    _stride: i64,
    _padding: i64,
    _dilation: i64,
) -> Tensor {
    let ne = [
        _input.ne[0] * _stride - 2 * _padding + (_kernel.ne[0] - 1) * _dilation + 1,
        0,
        0,
        0,
    ];
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::ConvTranspose1D;
    result
}

/// 2D transpose convolution
pub fn conv_transpose_2d(_input: &Tensor, _kernel: &Tensor, _stride: i64, _dtype: Type) -> Tensor {
    let ne = [_input.ne[0] * _stride, _input.ne[1] * _stride, 0, 0];
    let mut result = Tensor::new(_dtype, &ne);
    result.op = Op::ConvTranspose2D;
    result
}

// ============================================================================
// Im2Col
// ============================================================================

/// 2D im2col operation
pub fn im2col(
    _input: &Tensor,
    _kernel: &Tensor,
    _stride_h: i32,
    _stride_w: i32,
    _padding_h: i32,
    _padding_w: i32,
    _dilation_h: i32,
    _dilation_w: i32,
    _is_2d: bool,
) -> Tensor {
    let mut result = Tensor::new(Type::F32, &[0, 0, 0, 0]);
    result.op = Op::Im2Col;
    result
}

/// 3D im2col operation
pub fn im2col_3d(
    _input: &Tensor,
    _kernel: &Tensor,
    _stride_d: i32,
    _stride_h: i32,
    _stride_w: i32,
    _padding_d: i32,
    _padding_h: i32,
    _padding_w: i32,
    _dilation_d: i32,
    _dilation_h: i32,
    _dilation_w: i32,
    _ic: i32,
    _is_2d: bool,
) -> Tensor {
    let mut result = Tensor::new(Type::F32, &[0, 0, 0, 0]);
    result.op = Op::Im2Col3D;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;
    use crate::InitParams;
    use rand::Rng;

    // ========================================================================
    // Basic operation tests
    // ========================================================================

    #[test]
    fn test_add() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let b = Tensor::new(Type::F32, &ne);
        let result = add(&a, &b);

        assert_eq!(result.op, Op::Add);
        assert_eq!(result.ne, ne);
    }

    #[test]
    fn test_sub() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let b = Tensor::new(Type::F32, &ne);
        let result = sub(&a, &b);

        assert_eq!(result.op, Op::Sub);
    }

    #[test]
    fn test_mul() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let b = Tensor::new(Type::F32, &ne);
        let result = mul(&a, &b);

        assert_eq!(result.op, Op::Mul);
    }

    #[test]
    fn test_div() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let b = Tensor::new(Type::F32, &ne);
        let result = div(&a, &b);

        assert_eq!(result.op, Op::Div);
    }

    #[test]
    fn test_sum() {
        let ne = [10, 5, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = sum(&a);

        assert_eq!(result.op, Op::Sum);
        assert_eq!(result.ne[0], 1);
    }

    #[test]
    fn test_sum_rows() {
        let ne = [10, 5, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = sum_rows(&a);

        assert_eq!(result.op, Op::SumRows);
    }

    #[test]
    fn test_cumsum() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = cumsum(&a);

        assert_eq!(result.op, Op::Cumsum);
    }

    #[test]
    fn test_mean() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = mean(&a);

        assert_eq!(result.op, Op::Mean);
    }

    #[test]
    fn test_argmax() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = argmax(&a);

        assert_eq!(result.op, Op::Argmax);
    }

    #[test]
    fn test_count_equal() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let b = Tensor::new(Type::F32, &ne);
        let result = count_equal(&a, &b);

        assert_eq!(result.op, Op::CountEqual);
    }

    #[test]
    fn test_reshape() {
        let ne = [10, 5, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let new_ne = [50, 0, 0, 0];
        let b_ne = new_ne;
        let b = Tensor::new(Type::F32, &b_ne);
        let result = reshape(&a, &b);

        assert_eq!(result.op, Op::Reshape);
        assert_eq!(result.ne, new_ne);
    }

    #[test]
    fn test_reshape_1d() {
        let ne = [10, 5, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = reshape_1d(&a, 50);

        assert_eq!(result.op, Op::Reshape);
        assert_eq!(result.ne[0], 50);
    }

    #[test]
    fn test_reshape_2d() {
        let ne = [10, 5, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = reshape_2d(&a, 10, 5);

        assert_eq!(result.op, Op::Reshape);
        assert_eq!(result.ne[0], 10);
        assert_eq!(result.ne[1], 5);
    }

    #[test]
    fn test_reshape_3d() {
        let ne = [10, 5, 2, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = reshape_3d(&a, 5, 2, 10);

        assert_eq!(result.op, Op::Reshape);
        assert_eq!(result.ne[0], 5);
        assert_eq!(result.ne[1], 2);
        assert_eq!(result.ne[2], 10);
    }

    #[test]
    fn test_reshape_4d() {
        let ne = [10, 5, 2, 1];
        let a = Tensor::new(Type::F32, &ne);
        let result = reshape_4d(&a, 5, 2, 10, 1);

        assert_eq!(result.op, Op::Reshape);
        assert_eq!(result.ne[0], 5);
        assert_eq!(result.ne[1], 2);
        assert_eq!(result.ne[2], 10);
        assert_eq!(result.ne[3], 1);
    }

    #[test]
    fn test_view_1d() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = view_1d(&a, 5, 0);

        assert_eq!(result.op, Op::View);
        assert_eq!(result.ne[0], 5);
    }

    #[test]
    fn test_view_2d() {
        let ne = [10, 5, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = view_2d(&a, 5, 5, 10, 0);

        assert_eq!(result.op, Op::View);
        assert_eq!(result.ne[0], 5);
        assert_eq!(result.ne[1], 5);
    }

    #[test]
    fn test_view_3d() {
        let ne = [10, 5, 2, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = view_3d(&a, 2, 5, 5, 10, 10, 0);

        assert_eq!(result.op, Op::View);
        assert_eq!(result.ne[0], 2);
        assert_eq!(result.ne[1], 5);
        assert_eq!(result.ne[2], 5);
    }

    #[test]
    fn test_permute() {
        let ne = [10, 5, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = permute(&a, 1, 0, 2, 3);

        assert_eq!(result.op, Op::Permute);
    }

    #[test]
    fn test_transpose() {
        let ne = [3, 4, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = transpose(&a);

        assert_eq!(result.op, Op::Transpose);
        assert_eq!(result.ne[0], 4);
        assert_eq!(result.ne[1], 3);
    }

    #[test]
    fn test_scale() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = scale(&a, 2.0);

        assert_eq!(result.op, Op::Scale);
    }

    #[test]
    fn test_scale_inplace() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = scale_inplace(&a, 2.0);

        assert_eq!(result.op, Op::Scale);
    }

    #[test]
    fn test_scale_bias() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = scale_bias(&a, 2.0, 1.0);

        assert_eq!(result.op, Op::Scale);
    }

    #[test]
    fn test_clamp() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = clamp(&a, -1.0, 1.0);

        assert_eq!(result.op, Op::Clamp);
    }

    #[test]
    fn test_softmax() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = softmax(&a);

        assert_eq!(result.op, Op::Softmax);
    }

    #[test]
    fn test_diag_mask_inf() {
        let ne = [10, 10, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = diag_mask_inf(&a, 0);

        assert_eq!(result.op, Op::DiagMaskInf);
    }

    #[test]
    fn test_diag_mask_zero() {
        let ne = [10, 10, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = diag_mask_zero(&a, 0);

        assert_eq!(result.op, Op::DiagMaskZero);
    }

    #[test]
    fn test_rope() {
        let ne = [64, 1, 10, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = rope(&a, 64, 0, 0, 1.0);

        assert_eq!(result.op, Op::RoPE);
    }

    #[test]
    fn test_leaky_relu() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = leaky_relu(&a, 0.01, false);

        assert_eq!(result.op, Op::LeakyRelu);
    }

    #[test]
    fn test_repeat() {
        let ne1 = [5, 0, 0, 0];
        let ne2 = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne1);
        let b = Tensor::new(Type::F32, &ne2);
        let result = repeat(&a, &b);

        assert_eq!(result.op, Op::Repeat);
    }

    #[test]
    fn test_concat() {
        let ne1 = [5, 0, 0, 0];
        let ne2 = [5, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne1);
        let b = Tensor::new(Type::F32, &ne2);
        let result = concat(&a, &b, 0);

        assert_eq!(result.op, Op::Concat);
    }

    #[test]
    fn test_top_k() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = top_k(&a, 3);

        assert_eq!(result.op, Op::TopK);
    }

    #[test]
    fn test_argsort() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = argsort(&a, 0, true);

        assert_eq!(result.op, Op::Argsort);
    }

    #[test]
    fn test_fill() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = fill(&a, 0.5);

        assert_eq!(result.op, Op::Fill);
    }

    #[test]
    fn test_pad() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let padding = [0i64; 8];
        let result = pad(&a, &padding);

        assert_eq!(result.op, Op::Pad);
    }

    #[test]
    fn test_pad_reflect_1d() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let padding = [2i64, 2];
        let result = pad_reflect_1d(&a, &padding);

        assert_eq!(result.op, Op::PadReflect1D);
    }

    #[test]
    fn test_roll() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let shifts = [1i64, 0, 0, 0];
        let result = roll(&a, &shifts);

        assert_eq!(result.op, Op::Roll);
    }

    #[test]
    fn test_arange() {
        let result = arange(0.0, 10.0, 1.0);

        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 10);
    }

    #[test]
    fn test_arange_type() {
        let result = arange_type(Type::I32, 0.0, 10.0, 1.0);

        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 10);
    }

    #[test]
    fn test_sqr() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = sqr(&a);

        assert_eq!(result.op, Op::Sqr);
    }

    #[test]
    fn test_sqrt() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = sqrt(&a);

        assert_eq!(result.op, Op::Sqrt);
    }

    #[test]
    fn test_log() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = log(&a);

        assert_eq!(result.op, Op::Log);
    }

    #[test]
    fn test_sin() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = sin(&a);

        assert_eq!(result.op, Op::Sin);
    }

    #[test]
    fn test_cos() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = cos(&a);

        assert_eq!(result.op, Op::Cos);
    }

    // ========================================================================
    // Unary operation tests
    // ========================================================================

    #[test]
    fn test_abs() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = abs(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::Absolute as i32);
    }

    #[test]
    fn test_sgn() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = sgn(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::Sign as i32);
    }

    #[test]
    fn test_neg() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = neg(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::Negate as i32);
    }

    #[test]
    fn test_step() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = step(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::Step as i32);
    }

    #[test]
    fn test_tanh() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = tanh(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::Tanh as i32);
    }

    #[test]
    fn test_elu() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = elu(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::ELU as i32);
    }

    #[test]
    fn test_relu() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = relu(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::ReLU as i32);
    }

    #[test]
    fn test_sigmoid() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = sigmoid(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::Sigmoid as i32);
    }

    #[test]
    fn test_gelu() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = gelu(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::GELU as i32);
    }

    #[test]
    fn test_silu() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = silu(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::SiLU as i32);
    }

    #[test]
    fn test_exp() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = exp(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::Exp as i32);
    }

    #[test]
    fn test_expm1() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = expm1(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::ExpM1 as i32);
    }

    #[test]
    fn test_softplus() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = softplus(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::Softplus as i32);
    }

    #[test]
    fn test_floor() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = floor(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::Floor as i32);
    }

    #[test]
    fn test_ceil() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = ceil(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::Ceil as i32);
    }

    #[test]
    fn test_round() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = round(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::Round as i32);
    }

    #[test]
    fn test_trunc() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = trunc(&a);

        assert_eq!(result.op, Op::Unary);
        assert_eq!(result.op_params[0], UnaryOp::Trunc as i32);
    }

    // ========================================================================
    // Norm operation tests
    // ========================================================================

    #[test]
    fn test_norm() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = norm(&a, 1e-5);

        assert_eq!(result.op, Op::Norm);
    }

    #[test]
    fn test_norm_inplace() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = norm_inplace(&a, 1e-5);

        assert_eq!(result.op, Op::Norm);
    }

    #[test]
    fn test_rms_norm() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = rms_norm(&a, 1e-5);

        assert_eq!(result.op, Op::RMSNorm);
    }

    #[test]
    fn test_rms_norm_inplace() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = rms_norm_inplace(&a, 1e-5);

        assert_eq!(result.op, Op::RMSNorm);
    }

    #[test]
    fn test_group_norm() {
        let ne = [10, 4, 3, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = group_norm(&a, 2, 1e-5);

        assert_eq!(result.op, Op::GroupNorm);
    }

    #[test]
    fn test_group_norm_inplace() {
        let ne = [10, 4, 3, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = group_norm_inplace(&a, 2, 1e-5);

        assert_eq!(result.op, Op::GroupNorm);
    }

    #[test]
    fn test_l2_norm() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = l2_norm(&a, 1e-5);

        assert_eq!(result.op, Op::L2Norm);
    }

    #[test]
    fn test_l2_norm_inplace() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = l2_norm_inplace(&a, 1e-5);

        assert_eq!(result.op, Op::L2Norm);
    }

    // ========================================================================
    // Matrix operation tests
    // ========================================================================

    #[test]
    fn test_mul_mat() {
        let ne1 = [10, 8, 0, 0];
        let ne2 = [8, 5, 0, 0];
        let a = Tensor::new(Type::F32, &ne1);
        let b = Tensor::new(Type::F32, &ne2);
        let result = mul_mat(&a, &b);

        assert_eq!(result.op, Op::MulMat);
    }

    #[test]
    fn test_out_prod() {
        let ne1 = [3, 0, 0, 0];
        let ne2 = [4, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne1);
        let b = Tensor::new(Type::F32, &ne2);
        let result = out_prod(&a, &b);

        assert_eq!(result.op, Op::OutProd);
    }

    // ========================================================================
    // Get/Set row operation tests
    // ========================================================================

    #[test]
    fn test_get_rows() {
        let ne1 = [10, 4, 0, 0];
        let ne2 = [5, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne1);
        let b = Tensor::new(Type::I32, &ne2);
        let result = get_rows(&a, &b);

        assert_eq!(result.op, Op::GetRows);
    }

    // ========================================================================
    // GLU operation tests
    // ========================================================================

    #[test]
    fn test_reglu() {
        let ne = [10, 4, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = reglu(&a);

        assert_eq!(result.op, Op::GLU);
    }

    #[test]
    fn test_geglu() {
        let ne = [10, 4, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = geglu(&a);

        assert_eq!(result.op, Op::GLU);
    }

    #[test]
    fn test_swiglu() {
        let ne = [10, 4, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = swiglu(&a);

        assert_eq!(result.op, Op::GLU);
    }

    // ========================================================================
    // Upscale/Interpolation operation tests
    // ========================================================================

    #[test]
    fn test_upscale_nearest() {
        let ne = [10, 10, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = upscale(&a, 2, ScaleMode::Nearest, false);

        assert_eq!(result.op, Op::Upscale);
    }

    #[test]
    fn test_upscale_bilinear() {
        let ne = [10, 10, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = upscale(&a, 2, ScaleMode::Bilinear, false);

        assert_eq!(result.op, Op::Upscale);
    }

    #[test]
    fn test_interpolate() {
        let ne = [10, 10, 1, 1];
        let a = Tensor::new(Type::F32, &ne);
        let result = interpolate(&a, 20, 20, 1, 1, ScaleMode::Bilinear);

        assert_eq!(result.op, Op::Interpolate);
    }

    // ========================================================================
    // Roll operation tests
    // ========================================================================

    #[test]
    fn test_roll_1d() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let shifts = [1i64, 0, 0, 0];
        let result = roll(&a, &shifts);

        assert_eq!(result.op, Op::Roll);
        assert_eq!(result.ne[0], ne[0]);
    }

    #[test]
    fn test_roll_2d() {
        let ne = [10, 10, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let shifts = [1i64, 1i64, 0, 0];
        let result = roll(&a, &shifts);

        assert_eq!(result.op, Op::Roll);
        assert_eq!(result.ne[0], ne[0]);
        assert_eq!(result.ne[1], ne[1]);
    }

    #[test]
    fn test_roll_4d() {
        let ne = [10, 10, 10, 10];
        let a = Tensor::new(Type::F32, &ne);
        let shifts = [1i64, 1i64, 1i64, 1i64];
        let result = roll(&a, &shifts);

        assert_eq!(result.op, Op::Roll);
        assert_eq!(result.ne[0], ne[0]);
        assert_eq!(result.ne[1], ne[1]);
        assert_eq!(result.ne[2], ne[2]);
        assert_eq!(result.ne[3], ne[3]);
    }

    #[test]
    fn test_roll_wrap_function() {
        fn wrap(i: i64, ne: i64) -> i64 {
            if i < 0 {
                i + ne
            } else if i >= ne {
                i - ne
            } else {
                i
            }
        }

        assert_eq!(wrap(0, 10), 0);
        assert_eq!(wrap(5, 10), 5);
        assert_eq!(wrap(9, 10), 9);
        assert_eq!(wrap(10, 10), 0);
        assert_eq!(wrap(-1, 10), 9);
    }

    // ========================================================================
    // Arange operation tests
    // ========================================================================

    #[test]
    fn test_arange_basic() {
        let result = arange(0.0, 3.0, 1.0);

        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 3);
    }

    #[test]
    fn test_arange_custom_step() {
        let result = arange(0.0, 1.0, 0.2);

        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 5);
    }

    #[test]
    fn test_arange_negative_start() {
        let result = arange(-2.0, 2.0, 1.0);

        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 4);
    }

    #[test]
    fn test_arange_reverse() {
        let result = arange(2.0, -1.0, -1.0);

        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 4);
    }

    #[test]
    fn test_arange_float_step() {
        let result = arange(0.0, 1.0, 0.25);

        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 4);
    }

    #[test]
    fn test_arange_single_element() {
        let result = arange(0.0, 1.0, 1.0);

        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 1);
    }

    #[test]
    fn test_arange_large_range() {
        let result = arange(0.0, 100.0, 1.0);

        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 100);
    }

    #[test]
    fn test_arange_equal_bounds() {
        let result = arange(1.0, 1.0, 1.0);

        assert_eq!(result.op, Op::Arange);
    }

    #[test]
    fn test_arange_zero_step() {
        let result = arange(0.0, 0.0, 0.0);

        assert_eq!(result.op, Op::Arange);
    }

    // ========================================================================
    // Convolution operation tests
    // ========================================================================

    #[test]
    fn test_conv_1d() {
        let ne_input = [10, 3, 1, 1];
        let ne_kernel = [3, 3, 1, 1];
        let input = Tensor::new(Type::F32, &ne_input);
        let kernel = Tensor::new(Type::F32, &ne_kernel);

        let result = conv_1d(&input, &kernel, 1, 1, 1);

        assert_eq!(result.op, Op::Conv2D);
    }

    #[test]
    fn test_conv_1d_depthwise() {
        let ne_input = [10, 4, 1, 1];
        let ne_kernel = [3, 4, 1, 1];
        let input = Tensor::new(Type::F32, &ne_input);
        let kernel = Tensor::new(Type::F32, &ne_kernel);

        let result = conv_1d_dw(&input, &kernel, 2, 1, 1);

        assert_eq!(result.op, Op::Conv2DDW);
    }

    #[test]
    fn test_conv_2d() {
        let ne_input = [8, 8, 3, 1];
        let ne_kernel = [3, 3, 3, 16];
        let input = Tensor::new(Type::F32, &ne_input);
        let kernel = Tensor::new(Type::F32, &ne_kernel);

        let result = conv_2d(&input, &kernel, 1, 1, 1, 1, 1, 1, false);

        assert_eq!(result.op, Op::Conv2D);
    }

    #[test]
    fn test_conv_2d_depthwise() {
        let ne_input = [8, 8, 4, 1];
        let ne_kernel = [3, 3, 4, 1];
        let input = Tensor::new(Type::F32, &ne_input);
        let kernel = Tensor::new(Type::F32, &ne_kernel);

        let result = conv_2d_dw(&input, &kernel, 2, 1, 1, false);

        assert_eq!(result.op, Op::Conv2DDW);
    }

    #[test]
    fn test_conv_2d_different_strides() {
        let ne_input = [16, 16, 3, 1];
        let ne_kernel = [5, 5, 3, 8];
        let input = Tensor::new(Type::F32, &ne_input);
        let kernel = Tensor::new(Type::F32, &ne_kernel);

        let result = conv_2d(&input, &kernel, 2, 2, 2, 2, 1, 1, false);

        assert_eq!(result.op, Op::Conv2D);
    }

    #[test]
    fn test_conv_3d() {
        let ne_input = [4, 4, 4, 3];
        let ne_kernel = [3, 3, 3, 8];
        let input = Tensor::new(Type::F32, &ne_input);
        let kernel = Tensor::new(Type::F32, &ne_kernel);

        let result = conv_3d(&input, &kernel, 1, 1, 1, 0, 0, 0, 1, 1, 1);

        assert_eq!(result.op, Op::Conv3D);
    }

    #[test]
    fn test_conv_transpose_1d() {
        let ne_input = [10, 3, 1, 1];
        let ne_kernel = [3, 5, 1, 1];
        let input = Tensor::new(Type::F32, &ne_input);
        let kernel = Tensor::new(Type::F32, &ne_kernel);

        let result = conv_transpose_1d(&input, &kernel, 2, 1, 1);

        assert_eq!(result.op, Op::ConvTranspose1D);
    }

    #[test]
    fn test_conv_transpose_2d() {
        let ne_input = [8, 8, 3, 1];
        let ne_kernel = [3, 3, 3, 16];
        let input = Tensor::new(Type::F32, &ne_input);
        let kernel = Tensor::new(Type::F32, &ne_kernel);

        let result = conv_transpose_2d(&input, &kernel, 2, Type::F32);

        assert_eq!(result.op, Op::ConvTranspose2D);
    }

    #[test]
    fn test_im2col_2d() {
        let ne_input = [8, 8, 3, 1];
        let ne_kernel = [3, 3, 3, 16];
        let input = Tensor::new(Type::F32, &ne_input);
        let kernel = Tensor::new(Type::F32, &ne_kernel);

        let result = im2col(&input, &kernel, 1, 1, 1, 1, 1, 1, true);

        assert_eq!(result.op, Op::Im2Col);
    }

    #[test]
    fn test_im2col_3d() {
        let ne_input = [4, 4, 4, 3];
        let ne_kernel = [3, 3, 3, 8];
        let input = Tensor::new(Type::F32, &ne_input);
        let kernel = Tensor::new(Type::F32, &ne_kernel);

        let result = im2col_3d(&input, &kernel, 1, 1, 1, 0, 0, 0, 1, 1, 1, 3, true);

        assert_eq!(result.op, Op::Im2Col3D);
    }

    #[test]
    fn test_pool2d_max() {
        let ne = [8, 8, 3, 1];
        let a = Tensor::new(Type::F32, &ne);
        let result = pool_2d(&a, 2, 2, 2, 2, 0, 0);

        assert_eq!(result.op, Op::Pool2D);
    }

    #[test]
    fn test_pool2d_avg() {
        let ne = [8, 8, 3, 1];
        let a = Tensor::new(Type::F32, &ne);
        let result = pool_2d(&a, 2, 2, 2, 2, 0, 0);

        assert_eq!(result.op, Op::Pool2D);
    }

    // ========================================================================
    // Optimizer operation tests
    // ========================================================================

    #[test]
    fn test_opt_step_adamw() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [10, 0, 0, 0];
        let mut param = ctx.new_tensor_1d(Type::F32, ne[0]);
        let grad = ctx.new_tensor_1d(Type::F32, ne[0]);
        let grad_m = ctx.new_tensor_1d(Type::F32, ne[0]);
        let grad_v = ctx.new_tensor_1d(Type::F32, ne[0]);

        let result = opt_step_adamw(
            &mut param, &grad, &grad_m, &grad_v, 0.01, 0.9, 0.999, 1e-8, 0.01, 1, false,
        );

        assert_eq!(result.op, Op::OptStepAdamW);
    }

    #[test]
    fn test_opt_step_sgd() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [10, 0, 0, 0];
        let mut param = ctx.new_tensor_1d(Type::F32, ne[0]);
        let grad = ctx.new_tensor_1d(Type::F32, ne[0]);

        let result = opt_step_sgd(&mut param, &grad, 0.01, false, 0.0, false);

        assert_eq!(result.op, Op::OptStepSGD);
    }

    #[test]
    fn test_opt_step_sgd_momentum() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [10, 0, 0, 0];
        let mut param = ctx.new_tensor_1d(Type::F32, ne[0]);
        let grad = ctx.new_tensor_1d(Type::F32, ne[0]);

        let result = opt_step_sgd(&mut param, &grad, 0.01, true, 0.9, false);

        assert_eq!(result.op, Op::OptStepSGD);
    }

    #[test]
    fn test_opt_step_adamw_2d() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [4, 5, 0, 0];
        let mut param = ctx.new_tensor_2d(Type::F32, ne[0], ne[1]);
        let grad = ctx.new_tensor_2d(Type::F32, ne[0], ne[1]);
        let grad_m = ctx.new_tensor_2d(Type::F32, ne[0], ne[1]);
        let grad_v = ctx.new_tensor_2d(Type::F32, ne[0], ne[1]);

        let result = opt_step_adamw(
            &mut param, &grad, &grad_m, &grad_v, 0.01, 0.9, 0.999, 1e-8, 0.01, 1, false,
        );

        assert_eq!(result.op, Op::OptStepAdamW);
    }

    #[test]
    fn test_opt_step_adamw_params() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [8, 0, 0, 0];
        let mut param = ctx.new_tensor_1d(Type::F32, ne[0]);
        let grad = ctx.new_tensor_1d(Type::F32, ne[0]);
        let grad_m = ctx.new_tensor_1d(Type::F32, ne[0]);
        let grad_v = ctx.new_tensor_1d(Type::F32, ne[0]);

        let result = opt_step_adamw(
            &mut param, &grad, &grad_m, &grad_v, 0.1, 0.95, 0.999, 1e-7, 0.1, 1, false,
        );

        assert_eq!(result.op, Op::OptStepAdamW);
    }

    #[test]
    fn test_opt_step_sgd_weight_decay() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [5, 0, 0, 0];
        let mut param = ctx.new_tensor_1d(Type::F32, ne[0]);
        let grad = ctx.new_tensor_1d(Type::F32, ne[0]);

        let result = opt_step_sgd(&mut param, &grad, 0.01, false, 0.0, true);

        assert_eq!(result.op, Op::OptStepSGD);
    }

    // ========================================================================
    // Timestep embedding tests
    // ========================================================================

    #[test]
    fn test_timestep_embedding_shape() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let timesteps = ctx.new_tensor_1d(Type::F32, 2);
        let result = timestep_embedding(&timesteps, 15, 10000);

        assert_eq!(result.op, Op::TimestepEmbedding);
        assert_eq!(result.ne[0], 15);
        assert_eq!(result.ne[1], 2);
    }

    #[test]
    fn test_timestep_embedding_dim_even() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let timesteps = ctx.new_tensor_1d(Type::F32, 1);
        let result = timestep_embedding(&timesteps, 8, 10000);

        assert_eq!(result.ne[0], 8);
        assert_eq!(result.ne[1], 1);
    }

    #[test]
    fn test_timestep_embedding_dim_odd() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let timesteps = ctx.new_tensor_1d(Type::F32, 1);
        let result = timestep_embedding(&timesteps, 15, 10000);

        assert_eq!(result.ne[0], 15);
        assert_eq!(result.ne[1], 1);
    }

    #[test]
    fn test_timestep_embedding_multiple_timesteps() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let timesteps = ctx.new_tensor_1d(Type::F32, 5);
        let result = timestep_embedding(&timesteps, 32, 10000);

        assert_eq!(result.ne[0], 32);
        assert_eq!(result.ne[1], 5);
    }

    #[test]
    fn test_timestep_embedding_max_period() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let timesteps = ctx.new_tensor_1d(Type::F32, 1);
        let result = timestep_embedding(&timesteps, 16, 10000);

        assert_eq!(result.op, Op::TimestepEmbedding);
    }

    // ========================================================================
    // Scale mode tests
    // ========================================================================

    #[test]
    fn test_scale_mode_flags() {
        // Test ScaleFlag bitflags (AlignCorners and Antialias)
        let mode = ScaleFlag::AlignCorners | ScaleFlag::Antialias;
        assert!(mode.contains(ScaleFlag::AlignCorners));
        assert!(mode.contains(ScaleFlag::Antialias));

        let mode_nearest = ScaleFlag::empty();
        assert!(!mode_nearest.contains(ScaleFlag::AlignCorners));
        assert!(!mode_nearest.contains(ScaleFlag::Antialias));

        // Test ScaleMode enum
        assert_eq!(ScaleMode::Nearest as u32, 0);
        assert_eq!(ScaleMode::Bilinear as u32, 1);
        assert_eq!(ScaleMode::Bicubic as u32, 2);
    }

    // ========================================================================
    // Operation name/symbol tests
    // ========================================================================

    #[test]
    fn test_op_names() {
        let ops = [
            Op::None,
            Op::Dup,
            Op::Add,
            Op::Sub,
            Op::Mul,
            Op::Div,
            Op::Sum,
            Op::Mean,
            Op::Norm,
            Op::RMSNorm,
            Op::Softmax,
            Op::MulMat,
            Op::Scale,
            Op::Reshape,
            Op::Transpose,
        ];

        for op in ops {
            let name = op.name();
            assert!(!name.is_empty(), "Operation {:?} has empty name", op);
        }
    }

    #[test]
    fn test_op_symbols() {
        let ops = [
            Op::Add,
            Op::Mul,
            Op::Div,
            Op::Sub,
            Op::Sum,
            Op::Norm,
            Op::Softmax,
        ];

        for op in ops {
            let symbol = op.symbol();
            assert!(!symbol.is_empty(), "Operation {:?} has empty symbol", op);
        }
    }

    // ========================================================================
    // Helper function for creating test tensors
    // ========================================================================

    #[test]
    fn test_create_test_tensors() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let n = 10;
        let mut x = ctx.new_tensor_1d(Type::F32, n);
        let mut y = ctx.new_tensor_1d(Type::F32, n);

        let x_data =
            unsafe { std::slice::from_raw_parts_mut(x.data_ptr_mut() as *mut f32, n as usize) };
        let y_data =
            unsafe { std::slice::from_raw_parts_mut(y.data_ptr_mut() as *mut f32, n as usize) };

        for i in 0..n as usize {
            x_data[i] = i as f32;
            y_data[i] = (i * 2) as f32;
        }

        assert_eq!(x_data[0], 0.0);
        assert_eq!(x_data[5], 5.0);
        assert_eq!(y_data[0], 0.0);
        assert_eq!(y_data[5], 10.0);
    }
}
