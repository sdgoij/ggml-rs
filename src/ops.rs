//! Tensor operations (add, mul, matmul, etc.)

#![allow(unused_variables)]
#![allow(unused_mut)]

use crate::tensor::Tensor;
use crate::types::*;
use crate::MAX_DIMS;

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
    _src.clone()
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

/// Element-wise addition: result = a + b
///
/// The result shape matches tensor b's shape.
#[allow(invalid_reference_casting)]
pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
    let mut result = Tensor::new(b.type_, &b.ne);
    result.op = Op::Add;
    // Store source tensor pointers for graph building and backprop
    result.set_src(0, unsafe { &mut *(a as *const Tensor as *mut Tensor) });
    result
}

/// Element-wise addition (in-place)
pub fn add_inplace(a: &Tensor, b: &Tensor) -> Tensor {
    add(a, b)
}

/// Element-wise subtraction: result = a - b
#[allow(invalid_reference_casting)]
pub fn sub(a: &Tensor, b: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Sub;
    result.set_src(0, unsafe { &mut *(a as *const Tensor as *mut Tensor) });
    result
}

/// Element-wise subtraction (in-place)
pub fn sub_inplace(a: &Tensor, b: &Tensor) -> Tensor {
    sub(a, b)
}

/// Element-wise multiplication: result = a * b
#[allow(invalid_reference_casting)]
pub fn mul(a: &Tensor, b: &Tensor) -> Tensor {
    // Compute broadcast shape: max of each dimension
    let mut ne = [0i64; 4];
    for (ne, (&a_dim, &b_dim)) in ne.iter_mut().zip(a.ne.iter().zip(b.ne.iter())) {
        *ne = if a_dim > 0 && b_dim > 0 {
            std::cmp::max(a_dim, b_dim)
        } else if a_dim > 0 {
            a_dim
        } else {
            b_dim
        };
    }
    let mut result = Tensor::new(b.type_, &ne);
    result.op = Op::Mul;
    result.set_src(0, unsafe { &mut *(a as *const Tensor as *mut Tensor) });
    result
}

/// Element-wise multiplication (in-place)
pub fn mul_inplace(a: &Tensor, b: &Tensor) -> Tensor {
    mul(a, b)
}

/// Element-wise division: result = a / b
#[allow(invalid_reference_casting)]
pub fn div(a: &Tensor, b: &Tensor) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Div;
    result.set_src(0, unsafe { &mut *(a as *const Tensor as *mut Tensor) });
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
///
/// Accumulates values from tensor b into tensor a starting at the specified offset.
/// This is equivalent to: a[offset...] += b
pub fn acc(a: &Tensor, b: &Tensor, offset_ne: [i64; 4], offset_nb: [usize; 4]) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Acc;
    // op_params: offset_ne (first 4 params), then offset_nb (next 4 params)
    result.op_params[0] = offset_ne[0] as i32;
    result.op_params[1] = offset_ne[1] as i32;
    result.op_params[2] = offset_ne[2] as i32;
    result.op_params[3] = offset_ne[3] as i32;
    result.op_params[4] = offset_nb[0] as i32;
    result.op_params[5] = offset_nb[1] as i32;
    result.op_params[6] = offset_nb[2] as i32;
    result.op_params[7] = offset_nb[3] as i32;
    result
}

/// Accumulate (simplified version with single offset)
pub fn acc1(a: &Tensor, b: &Tensor, offset: usize) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Acc;
    result.op_params[4] = offset as i32;
    result
}

/// Set (set tensor values)
pub fn set(a: &Tensor, b: &Tensor) -> Tensor {
    // Copy a into b, result has b's shape
    let mut result = Tensor::new(a.type_, &b.ne);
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
    let mut ne = a.ne;
    // Reduce along the last non-zero axis
    let last_axis = ne.iter().rposition(|&x| x > 0).unwrap_or(0);
    ne[last_axis] = 1;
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
    let ne = [1, a.ne[1], a.ne[2], a.ne[3]];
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

/// Layer normalize along rows
///
/// Layer normalization normalizes the mean and variance across all dimensions
/// except the batch dimension. Unlike RMSNorm, LayerNorm centers the data
/// by subtracting the mean before normalizing.
///
/// # Arguments
/// * `a` - Input tensor to normalize
/// * `eps` - Small constant for numerical stability
///
/// # Returns
/// A new tensor with layer-normalized values
pub fn layer_norm(a: &Tensor, eps: f32) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::LayerNorm;
    result.op_params[0] = eps.to_bits() as i32;
    result
}

/// Layer normalize along rows (in-place)
pub fn layer_norm_inplace(a: &Tensor, eps: f32) -> Tensor {
    layer_norm(a, eps)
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
#[allow(invalid_reference_casting)]
/// Mul mat (C = A * B)
pub fn mul_mat(a: &Tensor, b: &Tensor) -> Tensor {
    // Result dimensions: [a.ne0, b.ne1, a.ne2, a.ne3]
    let ne = [a.ne[0], b.ne[1], a.ne[2], a.ne[3]];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::MulMat;
    // Store source tensor pointers for graph building and backprop
    result.set_src(0, unsafe { &mut *(a as *const Tensor as *mut Tensor) });
    result.set_src(1, unsafe { &mut *(b as *const Tensor as *mut Tensor) });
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
    // Outer product: result dimensions include both input shapes
    let mut ne = [a.ne[0], b.ne[0], 0, 0];
    if b.ne.len() > 1 && b.ne[1] > 0 {
        ne[2] = b.ne[1];
    }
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
/// Get rows
pub fn get_rows(a: &Tensor, b: &Tensor) -> Tensor {
    // Result: [a.ne[1], b.ne[0], 0, 0]
    let ne = [a.ne[1], b.ne[0], 0, 0];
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
///
/// Reorders dimensions according to the specified axis order.
/// axis[i] specifies which dimension of the input becomes dimension i of the output.
pub fn permute(a: &Tensor, axis0: i32, axis1: i32, axis2: i32, axis3: i32) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Permute;
    result.op_params[0] = axis0;
    result.op_params[1] = axis1;
    result.op_params[2] = axis2;
    result.op_params[3] = axis3;
    result
}

/// Transpose a 2D tensor (swap axes 0 and 1)
///
/// For tensors with more than 2 dimensions, swaps axes 1 and 2 (the most common case).
pub fn transpose(a: &Tensor) -> Tensor {
    let ne = [a.ne[1], a.ne[0], a.ne[2], a.ne[3]];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::Transpose;
    result
}

/// Transpose with specific axes (2D only)
pub fn transpose_2d(a: &Tensor, axis0: i32, axis1: i32) -> Tensor {
    let ne = if axis0 == 1 && axis1 == 0 {
        [a.ne[1], a.ne[0], 0, 0]
    } else {
        a.ne
    };
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::Transpose;
    result.op_params[0] = axis0;
    result.op_params[1] = axis1;
    result
}

/// Get the resulting shape after permuting
pub fn permute_shape(
    ne: &[i64; MAX_DIMS],
    axis0: i32,
    axis1: i32,
    axis2: i32,
    axis3: i32,
) -> [i64; MAX_DIMS] {
    let axes = [axis0, axis1, axis2, axis3];
    let mut result = [0i64; MAX_DIMS];
    for i in 0..MAX_DIMS {
        result[i] = ne[axes[i] as usize];
    }
    result
}

/// Get the stride (nb) after permuting
pub fn permute_strides(
    nb: &[usize; MAX_DIMS],
    axis0: i32,
    axis1: i32,
    axis2: i32,
    axis3: i32,
) -> [usize; MAX_DIMS] {
    let axes = [axis0, axis1, axis2, axis3];
    let mut result = [0usize; MAX_DIMS];
    for i in 0..MAX_DIMS {
        result[i] = nb[axes[i] as usize];
    }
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

/// Softmax operation along axis 0
pub fn softmax(a: &Tensor) -> Tensor {
    softmax_axis(a, 0)
}

/// Softmax operation along specified axis
///
/// Computes softmax along the specified axis.
/// For axis k, the result is: exp(a) / sum(exp(a)) along axis k.
pub fn softmax_axis(a: &Tensor, axis: i32) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Softmax;
    result.op_params[0] = axis;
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
pub fn concat(a: &Tensor, b: &Tensor, dim: i32) -> Tensor {
    let dim = dim as usize;
    let mut ne = a.ne;
    // Check which dimensions are valid
    let a_len = a.ne.iter().filter(|&&x| x > 0).count();
    let b_len = b.ne.iter().filter(|&&x| x > 0).count();
    let max_len = std::cmp::max(a_len, b_len);

    if dim < max_len {
        ne[dim] = a.ne[dim] + b.ne.get(dim).copied().unwrap_or(0);
    }
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::Concat;
    result
}

/// Arange operation
/// Create an arange tensor [start, stop) with step
pub fn arange(start: f32, stop: f32, step: f32) -> Tensor {
    // Handle edge case where step is zero
    if step == 0.0 {
        let mut result = Tensor::new(Type::F32, &[0, 0, 0, 0]);
        result.op = Op::Arange;
        return result;
    }

    // Calculate number of elements for positive step:
    //   arange(start, stop, step) produces values: start, start+step, start+2*step, ...
    //   where last value < stop (for positive step)
    // For negative step:
    //   last value > stop
    let ne = if step > 0.0 {
        if stop <= start {
            0
        } else {
            ((stop - start) / step).ceil() as i64
        }
    } else {
        if start <= stop {
            0
        } else {
            ((start - stop) / (-step)).ceil() as i64
        }
    };

    let mut result = Tensor::new(Type::F32, &[ne, 0, 0, 0]);
    result.op = Op::Arange;
    // Store start, stop, step as f32 bit patterns in op_params
    result.op_params[0] = start.to_bits() as i32;
    result.op_params[1] = stop.to_bits() as i32;
    result.op_params[2] = step.to_bits() as i32;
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

/// Pad tensor - pads the first dimension with zeros
///
/// # Arguments
/// * `a` - Input tensor
/// * `padding` - Array of 8 padding values [pad_before, pad_after, ...]
pub fn pad(a: &Tensor, padding: &[i64; 8]) -> Tensor {
    let ne = [a.ne[0] + padding[0] + padding[1], a.ne[1], a.ne[2], a.ne[3]];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::Pad;
    result.op_params[0] = padding[0] as i32;
    result.op_params[1] = padding[1] as i32;
    result
}

/// Pad with reflection along 1D
///
/// # Arguments
/// * `a` - Input tensor
/// * `padding` - Array of 2 padding values [pad_before, pad_after]
pub fn pad_reflect_1d(a: &Tensor, padding: &[i64; 2]) -> Tensor {
    let ne = [a.ne[0] + padding[0] + padding[1], a.ne[1], a.ne[2], a.ne[3]];
    let mut result = Tensor::new(a.type_, &ne);
    result.op = Op::PadReflect1D;
    result.op_params[0] = padding[0] as i32;
    result
}

/// Roll tensor - circular shifts elements along specified axes
///
/// # Arguments
/// * `a` - Input tensor
/// * `shifts` - Array of 4 shift values [axis0_shift, axis1_shift, axis2_shift, axis3_shift]
pub fn roll(a: &Tensor, shifts: &[i64; 4]) -> Tensor {
    let mut result = Tensor::new(a.type_, &a.ne);
    result.op = Op::Roll;
    // Store shifts in op_params (only first one for now)
    result.op_params[0] = shifts[0] as i32;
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
///
/// Applies pooling over the first two dimensions of the input tensor.
///
/// # Arguments
/// * `a` - Input tensor
/// * `ksize_h` - Kernel height for pooling
/// * `ksize_w` - Kernel width for pooling
/// * `stride_h` - Stride height for pooling
/// * `stride_w` - Stride width for pooling
/// * `padding_h` - Padding height
/// * `padding_w` - Padding width
pub fn pool_2d(
    a: &Tensor,
    ksize_h: i32,
    ksize_w: i32,
    stride_h: i32,
    stride_w: i32,
    padding_h: i32,
    padding_w: i32,
) -> Tensor {
    let k_h = ksize_h as i64;
    let k_w = ksize_w as i64;
    let s_h = stride_h as i64;
    let s_w = stride_w as i64;
    let p_h = padding_h as i64;
    let p_w = padding_w as i64;
    let ne = [
        (a.ne[0] - k_h + 2 * p_h) / s_h + 1,
        (a.ne[1] - k_w + 2 * p_w) / s_w + 1,
        a.ne[2],
        a.ne[3],
    ];
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::Pool2D;
    // Store kernel size, stride, and padding in op_params
    result.op_params[0] = ksize_h;
    result.op_params[1] = ksize_w;
    result.op_params[2] = stride_h;
    result.op_params[3] = stride_w;
    result.op_params[4] = padding_h;
    result.op_params[5] = padding_w;
    result
}

/// 1D pooling (max or average)
///
/// Applies pooling over the first dimension of the input tensor.
///
/// # Arguments
/// * `a` - Input tensor
/// * `ksize` - Kernel size for pooling
/// * `stride` - Stride for pooling
/// * `padding` - Padding to apply
/// * `pool_type` - Pooling type: 0 = max pooling, 1 = average pooling
pub fn pool_1d(a: &Tensor, ksize: i32, stride: i32, padding: i32, pool_type: i32) -> Tensor {
    let ne = [
        (a.ne[0] - ksize as i64 + 2 * padding as i64) / stride as i64 + 1,
        a.ne[1],
        a.ne[2],
        a.ne[3],
    ];
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::Pool1D;
    // Store pool_type, kernel size, stride, and padding in op_params
    result.op_params[0] = pool_type;
    result.op_params[1] = ksize;
    result.op_params[2] = stride;
    result.op_params[3] = padding;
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
///
/// Implements the AdamW optimizer from:
/// https://arxiv.org/pdf/1711.05101v3.pdf
///
/// # Arguments
/// * `param` - Weight tensor to update
/// * `grad` - Gradient tensor
/// * `grad_m` - First moment tensor (exponentially weighted mean of gradients)
/// * `grad_v` - Second moment tensor (exponentially weighted variance of gradients)
/// * `lr` - Learning rate (alpha)
/// * `beta1` - First moment decay coefficient (typically 0.9)
/// * `beta2` - Second moment decay coefficient (typically 0.999)
/// * `eps` - Epsilon for numerical stability (typically 1e-8)
/// * `weight_decay` - Weight decay factor
/// * `adamw` - Use true AdamW (1) or Adam with L2 reg (0)
/// * `decay_time` - Whether to apply decay time correction
///
/// # Returns
/// Tensor with the same shape as `param`, ready for graph execution
pub fn opt_step_adamw(
    param: &mut Tensor,
    grad: &mut Tensor,
    grad_m: &mut Tensor,
    grad_v: &mut Tensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    adamw: i32,
    decay_time: bool,
) -> Tensor {
    let ne = param.ne;
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::OptStepAdamW;

    // Set up source tensors
    result.set_src(0, param); // weight
    result.set_src(1, grad); // gradient
    result.set_src(2, grad_m); // first moment
    result.set_src(3, grad_v); // second moment

    // Compute beta1^t and beta2^t for bias correction
    // In practice, these are accumulated over time steps
    let beta1h = if decay_time {
        // This would be computed based on the current time step
        // For now, use beta1 directly (first step)
        beta1
    } else {
        1.0
    };
    let beta2h = if decay_time { beta2 } else { 1.0 };

    // Parameters array: [alpha, beta1, beta2, eps, weight_decay, beta1h, beta2h]
    let params = [lr, beta1, beta2, eps, weight_decay, beta1h, beta2h];

    // Create parameters tensor
    let param_box = Box::new(params);
    result.data = Box::into_raw(param_box) as *mut std::ffi::c_void;

    // Store adamw flag in op_params
    result.op_params[0] = adamw;

    result
}

/// SGD optimizer step with weight decay
///
/// # Arguments
/// * `param` - Weight tensor to update
/// * `grad` - Gradient tensor
/// * `lr` - Learning rate
/// * `momentum` - Whether to use momentum
/// * `decay` - Momentum coefficient (if momentum is enabled)
/// * `weight_decay` - Weight decay factor
///
/// # Returns
/// Tensor with the same shape as `param`, ready for graph execution
pub fn opt_step_sgd(
    param: &mut Tensor,
    grad: &mut Tensor,
    lr: f32,
    momentum: bool,
    decay: f32,
    weight_decay: bool,
) -> Tensor {
    let ne = param.ne;
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::OptStepSGD;

    // Set up source tensors
    result.set_src(0, param); // weight
    result.set_src(1, grad); // gradient

    // Parameters array: [alpha, weight_decay]
    let wd = if weight_decay { 1.0 } else { 0.0 };
    let params = [lr, wd];

    // Create parameters tensor
    let param_box = Box::new(params);
    result.data = Box::into_raw(param_box) as *mut std::ffi::c_void;

    // Store momentum flag in op_params
    result.op_params[0] = if momentum { 1 } else { 0 };
    result.op_params[1] = decay.to_bits() as i32;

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
    input: &Tensor,
    kernel: &Tensor,
    _stride_h: i32,
    _stride_w: i32,
    _padding_h: i32,
    _padding_w: i32,
    _dilation_h: i32,
    _dilation_w: i32,
    _is_2d: bool,
) -> Tensor {
    // im2col output: [kernel_h * kernel_w * channels, output_h * output_w, 0, batches]
    let kernel_h = kernel.ne[0];
    let kernel_w = kernel.ne[1];
    let channels = kernel.ne[2];
    let batches = input.ne[3].max(1);
    let output_h = (input.ne[0] - kernel_h).max(0) + 1;
    let output_w = (input.ne[1] - kernel_w).max(0) + 1;
    let ne = [
        kernel_h * kernel_w * channels,
        output_h * output_w,
        0,
        batches,
    ];
    let mut result = Tensor::new(Type::F32, &ne);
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

// ============================================================================
// Computation implementations for F32 tensors
// ============================================================================

/// Compute unary operation element-wise on F32 data
///
/// This is the generic implementation for all unary operations.
pub fn compute_unary_f32<F>(src: &[f32], dst: &mut [f32], func: F, n: usize)
where
    F: Fn(f32) -> f32,
{
    let len = n.min(src.len()).min(dst.len());
    for i in 0..len {
        dst[i] = func(src[i]);
    }
}

/// Compute unary operation with two parameters
pub fn compute_unary_f32_2p<F>(
    src: &[f32],
    dst: &mut [f32],
    func: F,
    param1: f32,
    param2: f32,
    n: usize,
) where
    F: Fn(f32, f32, f32) -> f32,
{
    let len = n.min(src.len()).min(dst.len());
    for i in 0..len {
        dst[i] = func(src[i], param1, param2);
    }
}

/// Compute binary operation element-wise on F32 data
pub fn compute_binary_f32(
    a: &[f32],
    b: &[f32],
    dst: &mut [f32],
    op: impl Fn(f32, f32) -> f32,
    n: usize,
) {
    let len = n.min(a.len()).min(b.len()).min(dst.len());
    for i in 0..len {
        dst[i] = op(a[i], b[i]);
    }
}

/// Element-wise absolute value (with actual computation)
pub fn compute_abs(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, f32::abs, n);
}

/// Element-wise negation
pub fn compute_neg(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, |x| -x, n);
}

/// Element-wise step function (0 if x < 0, else 1)
pub fn compute_step(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, |x| if x < 0.0 { 0.0 } else { 1.0 }, n);
}

/// Element-wise tanh
pub fn compute_tanh(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, f32::tanh, n);
}

/// Element-wise ELU
pub fn compute_elu(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, |x| if x > 0.0 { x } else { x.exp() - 1.0 }, n);
}

/// Element-wise ReLU
pub fn compute_relu(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, |x| x.max(0.0), n);
}

/// Element-wise sigmoid
pub fn compute_sigmoid(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, |x| 1.0 / (1.0 + (-x).exp()), n);
}

/// Element-wise GELU (Gaussian Error Linear Unit) - approximate
pub fn compute_gelu(a: &[f32], dst: &mut [f32], n: usize) {
    // GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    let sqrt_2_over_pi = f32::sqrt(2.0 / std::f32::consts::PI);
    compute_unary_f32(
        a,
        dst,
        |x| 0.5 * x * (1.0 + (sqrt_2_over_pi * (x + 0.044715 * x * x * x)).tanh()),
        n,
    );
}

/// Element-wise SiLU (Sigmoid Linear Unit)
pub fn compute_silu(a: &[f32], dst: &mut [f32], n: usize) {
    // SiLU(x) = x * sigmoid(x)
    compute_unary_f32(a, dst, |x| x * (1.0 / (1.0 + (-x).exp())), n);
}

/// Element-wise exp
pub fn compute_exp(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, f32::exp, n);
}

/// Element-wise log
pub fn compute_log(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, |x| x.ln(), n);
}

/// Element-wise square root
pub fn compute_sqrt(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, f32::sqrt, n);
}

/// Element-wise square
pub fn compute_sqr(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, |x| x * x, n);
}

/// Element-wise reciprocal (1/x)
pub fn compute_reciprocal(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, |x| 1.0 / x, n);
}

/// Element-wise sine
pub fn compute_sin(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, f32::sin, n);
}

/// Element-wise cosine
pub fn compute_cos(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, f32::cos, n);
}

/// Element-wise floor
pub fn compute_floor(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, f32::floor, n);
}

/// Element-wise ceil
pub fn compute_ceil(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, f32::ceil, n);
}

/// Element-wise round
pub fn compute_round(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, f32::round, n);
}

/// Element-wise trunc
pub fn compute_trunc(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, f32::trunc, n);
}

/// Element-wise expm1 (exp(x) - 1)
pub fn compute_expm1(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, |x| x.exp() - 1.0, n);
}

/// Element-wise softplus (log(1 + exp(x)))
pub fn compute_softplus(a: &[f32], dst: &mut [f32], n: usize) {
    compute_unary_f32(a, dst, |x| (1.0 + x.exp()).ln(), n);
}

/// Element-wise sign function
pub fn compute_sgn(a: &[f32], dst: &mut [i8], n: usize) {
    let len = n.min(a.len()).min(dst.len());
    for i in 0..len {
        dst[i] = if a[i] > 0.0 {
            1
        } else if a[i] < 0.0 {
            -1
        } else {
            0
        };
    }
}

// ============================================================================
// Reduction operation implementations
// ============================================================================

/// Compute sum of all elements
pub fn compute_sum(a: &[f32], n: usize) -> f32 {
    let len = n.min(a.len());
    a[..len].iter().sum()
}

/// Compute mean of all elements
pub fn compute_mean(a: &[f32], n: usize) -> f32 {
    let len = n.min(a.len());
    if len == 0 {
        return 0.0;
    }
    compute_sum(a, len) / len as f32
}

/// Compute L2 norm (sqrt of sum of squares)
pub fn compute_norm(a: &[f32], n: usize) -> f32 {
    let len = n.min(a.len());
    a[..len].iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Compute RMS (root mean square)
pub fn compute_rms(a: &[f32], n: usize) -> f32 {
    let len = n.min(a.len());
    if len == 0 {
        return 0.0;
    }
    (a[..len].iter().map(|x| x * x).sum::<f32>() / len as f32).sqrt()
}

/// Softmax along axis (numerically stable)
pub fn compute_softmax(
    a: &[f32],
    dst: &mut [f32],
    axis: i32,
    ne: &[i64; MAX_DIMS],
    nb: &[usize; MAX_DIMS],
) {
    // Find max for numerical stability
    let n_dims = ne.iter().position(|&n| n == 0).unwrap_or(MAX_DIMS);
    let total_elements = ne[..n_dims].iter().product::<i64>() as usize;
    let len = total_elements.min(a.len());

    let mut max_val = f32::NEG_INFINITY;
    for &val in a.iter().take(len) {
        max_val = max_val.max(val);
    }

    // Compute exp(x - max) and sum
    let mut sum = 0.0;
    for (d, &val) in dst.iter_mut().zip(a.iter().take(len)) {
        let exp_val = (val - max_val).exp();
        *d = exp_val;
        sum += exp_val;
    }

    // Normalize
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 1.0 };
    for d in dst.iter_mut().take(len) {
        *d *= inv_sum;
    }
}

/// Cumulative sum along dimension 0
pub fn compute_cumsum(a: &[f32], dst: &mut [f32], n: usize) {
    let len = n.min(a.len()).min(dst.len());
    if len == 0 {
        return;
    }
    dst[0] = a[0];
    for i in 1..len {
        dst[i] = dst[i - 1] + a[i];
    }
}

// ============================================================================
// New operations from ggml - builder functions
// ============================================================================

/// Fast Walsh-Hadamard Transform
///
/// Computes the Walsh-Hadamard transform in-place on the tensor.
/// The Walsh-Hadamard transform is a linear transformation that can be computed
/// in O(n log n) time using a butterfly pattern.
///
/// # Arguments
/// * `tensor` - Input tensor (will be transformed in place)
pub fn fwht(tensor: &Tensor) -> Tensor {
    let mut result = Tensor::new(tensor.type_, &tensor.ne);
    result.op = Op::FWHT;
    result
}

/// SSM Convolution (State Space Model)
///
/// Part of the Mamba architecture. Applies a 1D causal convolution with
/// selective states to the input sequence.
///
/// # Arguments
/// * `tensor` - Input sequence tensor (shape: [seq_len, channels, 1, 1])
/// * `weights` - Convolution kernel weights
/// * `kernel_size` - Size of the 1D convolution kernel
pub fn ssm_conv(tensor: &Tensor, weights: &Tensor, kernel_size: i32) -> Tensor {
    let mut result = Tensor::new(tensor.type_, &tensor.ne);
    result.op = Op::SSMConv;
    result.op_params[0] = kernel_size;
    result
}

/// SSM Scan (State Space Model Scan)
///
/// The core of the Mamba architecture. Performs a parallel scan with
/// selective state accumulation.
///
/// # Arguments
/// * `x` - Input tensor
/// * `B` - B parameters (state expansion)
/// * `C` - C parameters (output mixing)
/// * `delta` - Delta parameters (input gating)
/// * `A` - A parameters (state decay)
/// * `delta_bias` - Optional delta bias
/// * `d_rank` - Rank of the internal state
/// * `d_state` - Number of states
/// * `n_groups` - Number of groups for grouped operation
pub fn ssm_scan(
    x: &Tensor,
    b: &Tensor,
    c: &Tensor,
    delta: &Tensor,
    a: &Tensor,
    delta_bias: Option<&Tensor>,
    d_rank: i32,
    d_state: i32,
    conv_kernel: i32,
    n_groups: i32,
) -> Tensor {
    let mut result = Tensor::new(x.type_, &x.ne);
    result.op = Op::SSMScan;
    result.op_params[0] = d_rank;
    result.op_params[1] = d_state;
    result.op_params[2] = conv_kernel;
    result.op_params[3] = n_groups;
    result
}

/// RWKV v6 Time Mixing (WKV6)
///
/// Implements the time-mixing operation from RWKV v6 with
/// exponential moving average and time decay.
///
/// # Arguments
/// * `x` - Input tensor
/// * `k` - K parameters
/// * `v` - V parameters
/// * `w` - W parameters (time decay)
/// * `q` - Q parameters
/// * `d_rank` - Rank of the internal state
/// * `d_embd` - Embedding dimension
/// * `time_shift` - Whether to shift time indices
pub fn rwwk_wkv6(
    x: &Tensor,
    k: &Tensor,
    v: &Tensor,
    w: &Tensor,
    q: &Tensor,
    d_rank: i32,
    d_embd: i32,
    time_shift: i32,
) -> Tensor {
    let mut result = Tensor::new(x.type_, &x.ne);
    result.op = Op::RWKWWKV6;
    result.op_params[0] = d_rank;
    result.op_params[1] = d_embd;
    result.op_params[2] = time_shift;
    result
}

/// RWKV v7 Time Mixing (WKV7)
///
/// Improved RWKV time-mixing with log-space time decay.
///
/// # Arguments
/// * `x` - Input tensor
/// * `k` - K parameters
/// * `v` - V parameters
/// * `w` - W parameters (time decay)
/// * `q` - Q parameters
/// * `inp_ff` - Input feed-forward tensor
/// * `d_rank` - Rank of the internal state
/// * `d_embd` - Embedding dimension
/// * `time_shift` - Whether to shift time indices
/// * `time_base` - Base for time decay calculation
pub fn rwwk_wkv7(
    x: &Tensor,
    k: &Tensor,
    v: &Tensor,
    w: &Tensor,
    q: &Tensor,
    inp_ff: &Tensor,
    d_rank: i32,
    d_embd: i32,
    time_shift: i32,
    time_base: f32,
) -> Tensor {
    let mut result = Tensor::new(x.type_, &x.ne);
    result.op = Op::RWKWWKV7;
    result.op_params[0] = d_rank;
    result.op_params[1] = d_embd;
    result.op_params[2] = time_shift;
    result.op_params[3] = time_base.to_bits() as i32;
    result
}

/// Gated Linear Attention
///
/// Implements the gated linear attention mechanism.
///
/// # Arguments
/// * `q` - Query tensor
/// * `k` - Key tensor
/// * `v` - Value tensor
/// * `d_rank` - Rank of the internal state
/// * `d_embd` - Embedding dimension
pub fn gated_linear_attn(q: &Tensor, k: &Tensor, v: &Tensor, d_rank: i32, d_embd: i32) -> Tensor {
    let mut result = Tensor::new(q.type_, &q.ne);
    result.op = Op::GatedLinearAttn;
    result.op_params[0] = d_rank;
    result.op_params[1] = d_embd;
    result
}

/// Gated DeltaNet
///
/// Implements the DeltaNet architecture with delta gating.
/// A state space model with learnable delta gating mechanism.
///
/// # Arguments
/// * `x` - Input tensor
/// * `k` - K parameters
/// * `v` - V parameters
/// * `delta` - Delta parameters
/// * `A` - A parameters (state decay)
/// * `B` - B parameters
/// * `C` - C parameters
/// * `d_rank` - Rank of the internal state
/// * `d_embd` - Embedding dimension
/// * `log_t_max` - Maximum log timestep
pub fn gated_delta_net(
    x: &Tensor,
    k: &Tensor,
    v: &Tensor,
    delta: &Tensor,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    d_rank: i32,
    d_embd: i32,
    log_t_max: f32,
) -> Tensor {
    let mut result = Tensor::new(x.type_, &x.ne);
    result.op = Op::GatedDeltaNet;
    result.op_params[0] = d_rank;
    result.op_params[1] = d_embd;
    result.op_params[2] = log_t_max.to_bits() as i32;
    result
}

/// Get Relative Position Embeddings
///
/// Returns a tensor containing relative position embeddings.
/// Used in Swin Transformer and similar architectures.
///
/// # Arguments
/// * `win_size` - Window size
/// * `rel_size` - Relative size
/// * `heads` - Number of attention heads
pub fn get_rel_pos(win_size: i32, rel_size: i32, heads: i32) -> Tensor {
    let ne = [(rel_size * heads) as i64, win_size as i64, 0, 0];
    let mut result = Tensor::new(Type::F32, &ne);
    result.op = Op::GetRelPos;
    result
}

/// Add Relative Position Embeddings
///
/// Adds position embeddings to the input tensor element-wise.
///
/// # Arguments
/// * `tensor` - Input tensor
/// * `pos` - Position embedding tensor
pub fn add_rel_pos(tensor: &Tensor, pos: &Tensor) -> Tensor {
    let mut result = Tensor::new(tensor.type_, &tensor.ne);
    result.op = Op::AddRelPos;
    result
}

/// Window Partition (Swin Transformer)
///
/// Partitions a tensor into non-overlapping windows.
/// Used in Swin Transformer for efficient attention computation.
///
/// # Arguments
/// * `tensor` - Input tensor
/// * `win_size` - Window size
/// * `shift_size` - Shift size for shifted windows
/// * `n_chunks` - Number of chunks
pub fn win_part(tensor: &Tensor, win_size: i32, shift_size: i32, n_chunks: i32) -> Tensor {
    let mut result = Tensor::new(tensor.type_, &tensor.ne);
    result.op = Op::WinPart;
    result.op_params[0] = win_size;
    result.op_params[1] = shift_size;
    result.op_params[2] = n_chunks;
    result
}

/// Window Unpartition (Swin Transformer)
///
/// Reconstructs a tensor from partitioned windows.
/// The inverse operation of win_part.
///
/// # Arguments
/// * `tensor` - Input tensor (partitioned windows)
/// * `win_size` - Window size
/// * `shift_size` - Shift size for shifted windows
/// * `n_chunks` - Number of chunks
pub fn win_unpart(tensor: &Tensor, win_size: i32, shift_size: i32, n_chunks: i32) -> Tensor {
    let mut result = Tensor::new(tensor.type_, &tensor.ne);
    result.op = Op::WinUnpart;
    result.op_params[0] = win_size;
    result.op_params[1] = shift_size;
    result.op_params[2] = n_chunks;
    result
}

/// Triangular Matrix Operation
///
/// Extracts or creates a triangular matrix from the input.
///
/// # Arguments
/// * `tensor` - Input tensor
/// * `tri_type` - Type of triangular operation (UpperDiag, Upper, LowerDiag, Lower)
pub fn tri(tensor: &Tensor, tri_type: i32) -> Tensor {
    let mut result = Tensor::new(tensor.type_, &tensor.ne);
    result.op = Op::Tri;
    result.op_params[0] = tri_type;
    result
}

/// Solve Triangular System
///
/// Solves the system Ax = b where A is a triangular matrix.
///
/// # Arguments
/// * `a` - Triangular matrix A
/// * `b` - Right-hand side vector b
/// * `trans` - Whether to use A^T instead of A (0 = no, 1 = yes)
pub fn solve_tri(a: &Tensor, b: &Tensor, trans: i32) -> Tensor {
    let mut result = Tensor::new(a.type_, &b.ne);
    result.op = Op::SolveTri;
    result.op_params[0] = trans;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;
    use crate::InitParams;
    // #[allow(unused_imports)]
    // use rand::Rng;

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
    fn test_layer_norm() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = layer_norm(&a, 1e-5);

        assert_eq!(result.op, Op::LayerNorm);
    }

    #[test]
    fn test_layer_norm_inplace() {
        let ne = [10, 0, 0, 0];
        let a = Tensor::new(Type::F32, &ne);
        let result = layer_norm_inplace(&a, 1e-5);

        assert_eq!(result.op, Op::LayerNorm);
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
        // arange(2, -1, -1) produces [2, 1, 0] (3 elements, values > -1)
        assert_eq!(result.ne[0], 3);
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
        // Zero step produces no elements (undefined behavior)
        assert_eq!(result.ne[0], 0);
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
        let mut grad = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad_m = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad_v = ctx.new_tensor_1d(Type::F32, ne[0]);

        let result = opt_step_adamw(
            &mut param,
            &mut grad,
            &mut grad_m,
            &mut grad_v,
            0.01,
            0.9,
            0.999,
            1e-8,
            0.01,
            1,
            false,
        );

        assert_eq!(result.op, Op::OptStepAdamW);
    }

    #[test]
    fn test_opt_step_sgd() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [10, 0, 0, 0];
        let mut param = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad = ctx.new_tensor_1d(Type::F32, ne[0]);

        let result = opt_step_sgd(&mut param, &mut grad, 0.01, false, 0.0, false);

        assert_eq!(result.op, Op::OptStepSGD);
    }

    #[test]
    fn test_opt_step_sgd_momentum() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [10, 0, 0, 0];
        let mut param = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad = ctx.new_tensor_1d(Type::F32, ne[0]);

        let result = opt_step_sgd(&mut param, &mut grad, 0.01, true, 0.9, false);

        assert_eq!(result.op, Op::OptStepSGD);
    }

    #[test]
    fn test_opt_step_adamw_2d() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [4, 5, 0, 0];
        let mut param = ctx.new_tensor_2d(Type::F32, ne[0], ne[1]);
        let mut grad = ctx.new_tensor_2d(Type::F32, ne[0], ne[1]);
        let mut grad_m = ctx.new_tensor_2d(Type::F32, ne[0], ne[1]);
        let mut grad_v = ctx.new_tensor_2d(Type::F32, ne[0], ne[1]);

        let result = opt_step_adamw(
            &mut param,
            &mut grad,
            &mut grad_m,
            &mut grad_v,
            0.01,
            0.9,
            0.999,
            1e-8,
            0.01,
            1,
            false,
        );

        assert_eq!(result.op, Op::OptStepAdamW);
    }

    #[test]
    fn test_opt_step_adamw_params() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [8, 0, 0, 0];
        let mut param = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad_m = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad_v = ctx.new_tensor_1d(Type::F32, ne[0]);

        let result = opt_step_adamw(
            &mut param,
            &mut grad,
            &mut grad_m,
            &mut grad_v,
            0.1,
            0.95,
            0.999,
            1e-7,
            0.1,
            1,
            false,
        );

        assert_eq!(result.op, Op::OptStepAdamW);
    }

    #[test]
    fn test_opt_step_sgd_weight_decay() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [5, 0, 0, 0];
        let mut param = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad = ctx.new_tensor_1d(Type::F32, ne[0]);

        let result = opt_step_sgd(&mut param, &mut grad, 0.01, false, 0.0, true);

        assert_eq!(result.op, Op::OptStepSGD);
    }

    // ========================================================================
    // Timestep embedding tests
    // ==========================================================================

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

    // ========================================================================
    // Computation implementation tests
    // ========================================================================

    #[test]
    fn test_compute_abs() {
        let input = [-3.0, -1.0, 0.0, 1.0, 3.0];
        let mut output = [0.0; 5];
        compute_abs(&input, &mut output, 5);
        assert!((output[0] - 3.0).abs() < f32::EPSILON);
        assert!((output[1] - 1.0).abs() < f32::EPSILON);
        assert!((output[2] - 0.0).abs() < f32::EPSILON);
        assert!((output[3] - 1.0).abs() < f32::EPSILON);
        assert!((output[4] - 3.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_compute_neg() {
        let input = [1.0, -2.0, 3.0];
        let mut output = [0.0; 3];
        compute_neg(&input, &mut output, 3);
        assert!((output[0] - (-1.0)).abs() < f32::EPSILON);
        assert!((output[1] - 2.0).abs() < f32::EPSILON);
        assert!((output[2] - (-3.0)).abs() < f32::EPSILON);
    }

    #[test]
    fn test_compute_relu() {
        let input = [-2.0, -1.0, 0.0, 1.0, 2.0];
        let mut output = [0.0; 5];
        compute_relu(&input, &mut output, 5);
        assert!((output[0] - 0.0).abs() < f32::EPSILON);
        assert!((output[1] - 0.0).abs() < f32::EPSILON);
        assert!((output[2] - 0.0).abs() < f32::EPSILON);
        assert!((output[3] - 1.0).abs() < f32::EPSILON);
        assert!((output[4] - 2.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_compute_sigmoid() {
        let input = [0.0];
        let mut output = [0.0; 1];
        compute_sigmoid(&input, &mut output, 1);
        // sigmoid(0) = 0.5
        assert!((output[0] - 0.5).abs() < 0.001);
    }

    #[test]
    fn test_compute_sum() {
        let input = [1.0, 2.0, 3.0, 4.0, 5.0];
        let result = compute_sum(&input, 5);
        assert!((result - 15.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_compute_mean() {
        let input = [1.0, 2.0, 3.0, 4.0, 5.0];
        let result = compute_mean(&input, 5);
        assert!((result - 3.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_compute_norm() {
        let input = [3.0, 4.0];
        let result = compute_norm(&input, 2);
        // sqrt(9 + 16) = sqrt(25) = 5
        assert!((result - 5.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_compute_rms() {
        let input = [3.0, 4.0];
        let result = compute_rms(&input, 2);
        // sqrt((9 + 16) / 2) = sqrt(12.5)
        assert!((result - 12.5_f32.sqrt()).abs() < f32::EPSILON);
    }

    #[test]
    fn test_compute_cumsum() {
        let input = [1.0, 2.0, 3.0, 4.0];
        let mut output = [0.0; 4];
        compute_cumsum(&input, &mut output, 4);
        assert!((output[0] - 1.0).abs() < f32::EPSILON);
        assert!((output[1] - 3.0).abs() < f32::EPSILON);
        assert!((output[2] - 6.0).abs() < f32::EPSILON);
        assert!((output[3] - 10.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_compute_softmax() {
        let input = [1.0, 2.0, 3.0];
        let mut output = [0.0; 3];
        let ne = [3, 0, 0, 0];
        let nb = [4, 0, 0, 0];
        compute_softmax(&input, &mut output, 0, &ne, &nb);

        // Softmax values should sum to 1
        let sum: f32 = output.iter().sum();
        assert!((sum - 1.0).abs() < 0.0001);

        // Values should be in (0, 1)
        for &v in &output {
            assert!(v > 0.0 && v < 1.0);
        }
    }

    #[test]
    fn test_compute_exp() {
        let input = [0.0, 1.0];
        let mut output = [0.0; 2];
        compute_exp(&input, &mut output, 2);
        assert!((output[0] - 1.0).abs() < f32::EPSILON);
        assert!((output[1] - std::f32::consts::E).abs() < 0.001);
    }

    #[test]
    fn test_compute_log() {
        let input = [1.0, std::f32::consts::E];
        let mut output = [0.0; 2];
        compute_log(&input, &mut output, 2);
        assert!((output[0] - 0.0).abs() < f32::EPSILON);
        assert!((output[1] - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_compute_sgn() {
        let input = [-2.0, -1.0, 0.0, 1.0, 2.0];
        let mut output = [0i8; 5];
        compute_sgn(&input, &mut output, 5);
        assert_eq!(output[0], -1);
        assert_eq!(output[1], -1);
        assert_eq!(output[2], 0);
        assert_eq!(output[3], 1);
        assert_eq!(output[4], 1);
    }

    #[test]
    fn test_compute_step() {
        let input = [-1.0, 0.0, 1.0];
        let mut output = [0.0; 3];
        compute_step(&input, &mut output, 3);
        assert!((output[0] - 0.0).abs() < f32::EPSILON);
        assert!((output[1] - 1.0).abs() < f32::EPSILON);
        assert!((output[2] - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_compute_tanh() {
        let input = [0.0];
        let mut output = [0.0; 1];
        compute_tanh(&input, &mut output, 1);
        assert!((output[0] - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_compute_binary_add() {
        let a = [1.0, 2.0, 3.0];
        let b = [4.0, 5.0, 6.0];
        let mut output = [0.0; 3];
        compute_binary_f32(&a, &b, &mut output, |x, y| x + y, 3);
        assert!((output[0] - 5.0).abs() < f32::EPSILON);
        assert!((output[1] - 7.0).abs() < f32::EPSILON);
        assert!((output[2] - 9.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_compute_binary_mul() {
        let a = [2.0, 3.0, 4.0];
        let b = [5.0, 6.0, 7.0];
        let mut output = [0.0; 3];
        compute_binary_f32(&a, &b, &mut output, |x, y| x * y, 3);
        assert!((output[0] - 10.0).abs() < f32::EPSILON);
        assert!((output[1] - 18.0).abs() < f32::EPSILON);
        assert!((output[2] - 28.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_compute_gelu() {
        let input = [0.0];
        let mut output = [0.0; 1];
        compute_gelu(&input, &mut output, 1);
        // GELU(0) should be close to 0
        assert!(output[0].abs() < 0.1);
    }

    #[test]
    fn test_compute_silu() {
        let input = [0.0];
        let mut output = [0.0; 1];
        compute_silu(&input, &mut output, 1);
        // SiLU(0) = 0 * sigmoid(0) = 0
        assert!(output[0].abs() < f32::EPSILON);
    }

    // ========================================================================
    // Permute/transpose helper tests
    // ========================================================================

    #[test]
    fn test_permute_shape() {
        let ne = [10, 20, 30, 40];
        // Identity permutation
        let result = permute_shape(&ne, 0, 1, 2, 3);
        assert_eq!(result, ne);

        // Swap 0 and 1
        let result = permute_shape(&ne, 1, 0, 2, 3);
        assert_eq!(result, [20, 10, 30, 40]);

        // Reverse order
        let result = permute_shape(&ne, 3, 2, 1, 0);
        assert_eq!(result, [40, 30, 20, 10]);
    }

    #[test]
    fn test_permute_strides() {
        let nb = [4, 40, 400, 4000];
        // Identity permutation
        let result = permute_strides(&nb, 0, 1, 2, 3);
        assert_eq!(result, nb);

        // Swap 0 and 1
        let result = permute_strides(&nb, 1, 0, 2, 3);
        assert_eq!(result, [40, 4, 400, 4000]);
    }

    // ========================================================================
    // Tests for new operations from ggml
    // ========================================================================

    #[test]
    fn test_fwht_op() {
        let ne = [8, 1, 1, 1];
        let tensor = Tensor::new(Type::F32, &ne);
        let result = fwht(&tensor);
        assert_eq!(result.op, Op::FWHT);
        assert_eq!(result.ne, ne);
    }

    #[test]
    fn test_ssm_conv_op() {
        let ne = [10, 4, 1, 1];
        let tensor = Tensor::new(Type::F32, &ne);
        let weights = Tensor::new(Type::F32, &[3, 1, 1, 1]);
        let result = ssm_conv(&tensor, &weights, 3);
        assert_eq!(result.op, Op::SSMConv);
        assert_eq!(result.ne, ne);
    }

    #[test]
    fn test_ssm_scan_op() {
        let ne = [10, 4, 1, 1];
        let x = Tensor::new(Type::F32, &ne);
        let b = Tensor::new(Type::F32, &[10, 2, 1, 1]);
        let c = Tensor::new(Type::F32, &[10, 2, 1, 1]);
        let delta = Tensor::new(Type::F32, &ne);
        let a = Tensor::new(Type::F32, &[4, 1, 1, 1]);
        let result = ssm_scan(&x, &b, &c, &delta, &a, None, 2, 4, 3, 1);
        assert_eq!(result.op, Op::SSMScan);
        assert_eq!(result.ne, ne);
        assert_eq!(result.op_params[0], 2); // d_rank
        assert_eq!(result.op_params[1], 4); // d_state
        assert_eq!(result.op_params[2], 3); // conv_kernel
        assert_eq!(result.op_params[3], 1); // n_groups
    }

    #[test]
    fn test_rwwk_wkv6_op() {
        let ne = [10, 8, 1, 1];
        let x = Tensor::new(Type::F32, &ne);
        let k = Tensor::new(Type::F32, &ne);
        let v = Tensor::new(Type::F32, &ne);
        let w = Tensor::new(Type::F32, &ne);
        let q = Tensor::new(Type::F32, &ne);
        let result = rwwk_wkv6(&x, &k, &v, &w, &q, 4, 8, 0);
        assert_eq!(result.op, Op::RWKWWKV6);
        assert_eq!(result.op_params[0], 4); // d_rank
        assert_eq!(result.op_params[1], 8); // d_embd
    }

    #[test]
    fn test_rwwk_wkv7_op() {
        let ne = [10, 8, 1, 1];
        let x = Tensor::new(Type::F32, &ne);
        let k = Tensor::new(Type::F32, &ne);
        let v = Tensor::new(Type::F32, &ne);
        let w = Tensor::new(Type::F32, &ne);
        let q = Tensor::new(Type::F32, &ne);
        let inp_ff = Tensor::new(Type::F32, &ne);
        let result = rwwk_wkv7(&x, &k, &v, &w, &q, &inp_ff, 4, 8, 0, 1000.0);
        assert_eq!(result.op, Op::RWKWWKV7);
        assert_eq!(result.op_params[0], 4); // d_rank
        assert_eq!(result.op_params[1], 8); // d_embd
        assert_eq!(result.op_params[2], 0); // time_shift
    }

    #[test]
    fn test_gated_linear_attn_op() {
        let ne = [10, 8, 1, 1];
        let q = Tensor::new(Type::F32, &ne);
        let k = Tensor::new(Type::F32, &ne);
        let v = Tensor::new(Type::F32, &ne);
        let result = gated_linear_attn(&q, &k, &v, 4, 8);
        assert_eq!(result.op, Op::GatedLinearAttn);
        assert_eq!(result.op_params[0], 4); // d_rank
        assert_eq!(result.op_params[1], 8); // d_embd
    }

    #[test]
    fn test_gated_delta_net_op() {
        let ne = [10, 8, 1, 1];
        let x = Tensor::new(Type::F32, &ne);
        let k = Tensor::new(Type::F32, &ne);
        let v = Tensor::new(Type::F32, &ne);
        let delta = Tensor::new(Type::F32, &ne);
        let a = Tensor::new(Type::F32, &[4, 1, 1, 1]);
        let b = Tensor::new(Type::F32, &[10, 2, 1, 1]);
        let c = Tensor::new(Type::F32, &[10, 2, 1, 1]);
        let result = gated_delta_net(&x, &k, &v, &delta, &a, &b, &c, 4, 8, 10.0);
        assert_eq!(result.op, Op::GatedDeltaNet);
        assert_eq!(result.op_params[0], 4); // d_rank
        assert_eq!(result.op_params[1], 8); // d_embd
    }

    #[test]
    fn test_get_rel_pos_op() {
        let result = get_rel_pos(14, 29, 4);
        assert_eq!(result.op, Op::GetRelPos);
        assert_eq!(result.ne[0], 29 * 4);
        assert_eq!(result.ne[1], 14);
    }

    #[test]
    fn test_add_rel_pos_op() {
        let tensor = Tensor::new(Type::F32, &[8, 8, 1, 1]);
        let pos = Tensor::new(Type::F32, &[8, 8, 1, 1]);
        let result = add_rel_pos(&tensor, &pos);
        assert_eq!(result.op, Op::AddRelPos);
        assert_eq!(result.ne, tensor.ne);
    }

    #[test]
    fn test_win_part_op() {
        let tensor = Tensor::new(Type::F32, &[14, 14, 3, 1]);
        let result = win_part(&tensor, 7, 0, 2);
        assert_eq!(result.op, Op::WinPart);
        assert_eq!(result.op_params[0], 7); // win_size
        assert_eq!(result.op_params[1], 0); // shift_size
        assert_eq!(result.op_params[2], 2); // n_chunks
    }

    #[test]
    fn test_win_unpart_op() {
        let tensor = Tensor::new(Type::F32, &[7, 7, 3, 2]);
        let result = win_unpart(&tensor, 7, 0, 2);
        assert_eq!(result.op, Op::WinUnpart);
        assert_eq!(result.op_params[0], 7); // win_size
        assert_eq!(result.op_params[1], 0); // shift_size
        assert_eq!(result.op_params[2], 2); // n_chunks
    }

    #[test]
    fn test_tri_op() {
        let tensor = Tensor::new(Type::F32, &[4, 4, 1, 1]);
        let result = tri(&tensor, 0); // UpperDiag
        assert_eq!(result.op, Op::Tri);
        assert_eq!(result.op_params[0], 0);
    }

    #[test]
    fn test_solve_tri_op() {
        let a = Tensor::new(Type::F32, &[4, 4, 1, 1]);
        let b = Tensor::new(Type::F32, &[4, 1, 1, 1]);
        let result = solve_tri(&a, &b, 0);
        assert_eq!(result.op, Op::SolveTri);
        assert_eq!(result.op_params[0], 0); // trans
    }

    #[test]
    fn test_new_op_names() {
        // Test that all new operations have valid names
        let ops = [
            Op::FWHT,
            Op::SSMConv,
            Op::SSMScan,
            Op::RWKWWKV6,
            Op::RWKWWKV7,
            Op::GatedLinearAttn,
            Op::GatedDeltaNet,
        ];
        for op in ops {
            let name = op.name();
            assert!(!name.is_empty(), "Operation {:?} has empty name", op);
        }
    }

    #[test]
    fn test_new_op_symbols() {
        // Test that all new operations have valid symbols
        let ops = [
            Op::FWHT,
            Op::SSMConv,
            Op::SSMScan,
            Op::RWKWWKV6,
            Op::RWKWWKV7,
            Op::GatedLinearAttn,
            Op::GatedDeltaNet,
        ];
        for op in ops {
            let symbol = op.symbol();
            assert!(!symbol.is_empty(), "Operation {:?} has empty symbol", op);
        }
    }
}
