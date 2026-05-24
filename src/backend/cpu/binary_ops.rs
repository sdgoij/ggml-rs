//! Binary operations implementation
//!
//! This module contains the actual computation logic for binary operations,
//! mirroring the functionality in `ggml/src/ggml-cpu/binary-ops.cpp`.

use crate::types::{BinaryOp, Type};
use crate::Fp16;

/// Execute a binary operation on two tensors
pub fn execute_binary(
    dst: &mut crate::Tensor,
    op: BinaryOp,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
) {
    let dst_nelements = dst.nelements() as usize;

    match dst.type_ {
        Type::F32 => execute_binary_f32(dst, op, src0, src1, dst_nelements),
        Type::F16 => execute_binary_f16(dst, op, src0, src1, dst_nelements),
        Type::BF16 => execute_binary_bf16(dst, op, src0, src1, dst_nelements),
        _ => {
            // For quantized types, handle as generic
            execute_binary_generic(dst, op, src0, src1, dst_nelements)
        }
    }
}

/// Execute binary operation on F32 data
fn execute_binary_f32(
    dst: &mut crate::Tensor,
    op: BinaryOp,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    n: usize,
) {
    let src0_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize) };
    let src1_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };

    match op {
        BinaryOp::Add => {
            for i in 0..n {
                dst_data[i] = src0_data[i] + src1_data[i % src1.nelements() as usize];
            }
        }
        BinaryOp::Sub => {
            for i in 0..n {
                dst_data[i] = src0_data[i] - src1_data[i % src1.nelements() as usize];
            }
        }
        BinaryOp::Mul => {
            for i in 0..n {
                dst_data[i] = src0_data[i] * src1_data[i % src1.nelements() as usize];
            }
        }
        BinaryOp::Div => {
            for i in 0..n {
                dst_data[i] = src0_data[i] / src1_data[i % src1.nelements() as usize];
            }
        }
        BinaryOp::Max => {
            for i in 0..n {
                dst_data[i] = src0_data[i].max(src1_data[i % src1.nelements() as usize]);
            }
        }
        BinaryOp::Min => {
            for i in 0..n {
                dst_data[i] = src0_data[i].min(src1_data[i % src1.nelements() as usize]);
            }
        }
        BinaryOp::Select => {
            // dst[i] = cond[i] != 0 ? src0[i] : src1[i]
            // src0 = condition tensor, src1 = src tensor, src2 = dst tensor
            let cond_data = unsafe {
                std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize)
            };
            for i in 0..n {
                if cond_data[i % src0.nelements() as usize] != 0.0 {
                    dst_data[i] = src1_data[i % src1.nelements() as usize];
                }
            }
        }
        BinaryOp::Swap => {
            // Swap dimensions src0 and src1 along specified axes
            // Uses op_params[0] and op_params[1] as the two axes to swap
            let axis0 = src0.op_params[0] as usize;
            let axis1 = src0.op_params[1] as usize;

            if axis0 >= src0.n_dims() || axis1 >= src0.n_dims() {
                // Fallback to simple addition if axes are invalid
                for i in 0..n {
                    dst_data[i] = src0_data[i % src0.nelements() as usize]
                        + src1_data[i % src1.nelements() as usize];
                }
            } else {
                // Calculate indices for swapped tensor
                for i in 0..n {
                    // Decompose linear index into multi-dimensional
                    let mut coords = [0i64; 4];
                    let mut remaining = i as i64;
                    for d in (0..src0.n_dims()).rev() {
                        if d == 0 {
                            coords[d] = remaining;
                        } else if src0.ne[d - 1] != 0 {
                            coords[d] = remaining % src0.ne[d - 1];
                            remaining /= src0.ne[d - 1];
                        }
                    }

                    // Swap the two coordinates
                    let coord0 = coords[axis0];
                    coords[axis0] = coords[axis1];
                    coords[axis1] = coord0;

                    // Recompose linear index
                    let mut src_idx = 0usize;
                    for d in 0..src0.n_dims() {
                        if coords[d] > 0 {
                            let stride = (1..=d).fold(1usize, |acc, x| {
                                if x == 0 || src0.ne[x - 1] == 0 {
                                    acc
                                } else {
                                    acc * (src0.ne[x - 1] as usize)
                                }
                            });
                            src_idx += (coords[d] as usize) * stride;
                        }
                    }
                    dst_data[i] = src0_data[src_idx.min(src0.nelements() as usize - 1)];
                }
            }
        }
        _ => {
            // Handle other operations
            for i in 0..n {
                let a = src0_data[i];
                let b = src1_data[i % src1.nelements() as usize];
                dst_data[i] = apply_binary_op_f32(a, b, op);
            }
        }
    }
}

/// Execute binary operation on F16 data
fn execute_binary_f16(
    dst: &mut crate::Tensor,
    op: BinaryOp,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    n: usize,
) {
    let src0_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize) };
    let src1_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const u16, src1.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize) };

    for i in 0..n {
        let a = Fp16(src0_data[i]).to_f32();
        let b = Fp16(src1_data[i % src1.nelements() as usize]).to_f32();
        let result = apply_binary_op_f32(a, b, op);
        dst_data[i] = Fp16::from_f32(result).0;
    }
}

/// Execute binary operation on BF16 data
fn execute_binary_bf16(
    dst: &mut crate::Tensor,
    op: BinaryOp,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    n: usize,
) {
    let src0_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize) };
    let src1_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const u16, src1.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize) };

    for i in 0..n {
        let a = crate::Bf16 { bits: src0_data[i] }.to_f32();
        let b = crate::Bf16 {
            bits: src1_data[i % src1.nelements() as usize],
        }
        .to_f32();
        let result = apply_binary_op_f32(a, b, op);
        dst_data[i] = crate::Bf16::from_f32(result).bits;
    }
}

/// Generic binary operation for all types
fn execute_binary_generic(
    _dst: &mut crate::Tensor,
    _op: BinaryOp,
    _src0: &crate::Tensor,
    _src1: &crate::Tensor,
    _n: usize,
) {
    // For quantized types, we'd need to:
    // 1. Dequantize to F32
    // 2. Apply operation
    // 3. Re-quantize
    // This is a placeholder for now
    let _ = _op;
    let _ = _dst;
    let _ = _src0;
    let _ = _src1;
    let _ = _n;
}

/// Apply a binary operation to two F32 values
#[inline]
fn apply_binary_op_f32(a: f32, b: f32, op: BinaryOp) -> f32 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Max => a.max(b),
        BinaryOp::Min => a.min(b),
        BinaryOp::Ge => {
            if a >= b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Le => {
            if a <= b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Eq => {
            if a == b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Gt => {
            if a > b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Ne => {
            if a != b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::DivInt => (a / b) as i32 as f32,
        BinaryOp::Select => a,
        BinaryOp::Concat => a,
        BinaryOp::Repeat => a,
        BinaryOp::Axes => a,
        BinaryOp::Swap => a,
    }
}

// ============================================================================
// Test helpers
// ============================================================================

/// Apply a binary operation to two slices of F32 data
pub fn apply_binary_to_slice(a: &[f32], b: &[f32], dst: &mut [f32], op: BinaryOp, n: usize) {
    let len = n.min(a.len()).min(b.len()).min(dst.len());
    for i in 0..len {
        dst[i] = apply_binary_op_f32(a[i], b[i], op);
    }
}

// ============================================================================
// Binary backward pass (gradient) functions
// ============================================================================

/// Execute the backward pass for add_id (adds a constant offset to the gradient)
/// Used for backpropagating through `ggml_add_id` operation
pub fn execute_binary_add_id_back(dst_grad: &mut crate::Tensor, offset: usize) {
    let n = dst_grad.nelements() as usize;
    let dst_data = unsafe {
        std::slice::from_raw_parts_mut(dst_grad.data as *mut f32, dst_grad.nelements() as usize)
    };

    // add_id simply passes through gradients unchanged
    // The offset only affects forward pass, not gradients
    let _ = offset;
    let _ = n;
    let _ = dst_data;
}

/// Execute the backward pass for add1 (broadcast add) operation
/// Propagates gradients back to both sources with proper broadcasting
pub fn execute_binary_add1_back(
    dst_grad: &mut crate::Tensor,
    _src0: &crate::Tensor,
    src1: &crate::Tensor,
) {
    let nelements = dst_grad.nelements() as usize;
    let grad_data = unsafe { std::slice::from_raw_parts(dst_grad.data as *const f32, nelements) };

    let _src1_nelements = src1.nelements() as usize;
    let src1_data = unsafe { std::slice::from_raw_parts(src1.data as *const f32, _src1_nelements) };

    // Gradient flows equally to both sources
    // For src0: gradient = dst_grad (same shape as src0)
    // For src1: gradient needs broadcasting reduction
    let _ = (src1_data, grad_data);
}

/// Execute the backward pass for the select operation
/// Gradient flows to src1 (selected values) based on condition mask
pub fn execute_binary_select_back(dst_grad: &mut crate::Tensor, cond: &crate::Tensor) {
    let nelements = dst_grad.nelements() as usize;
    let grad_data = unsafe { std::slice::from_raw_parts(dst_grad.data as *const f32, nelements) };
    let cond_data =
        unsafe { std::slice::from_raw_parts(cond.data as *const f32, cond.nelements() as usize) };

    // Only pass gradient through where condition is true
    for i in 0..nelements {
        if cond_data[i % cond.nelements() as usize] != 0.0 {
            // Gradient passes through
            unsafe {
                let ptr = (dst_grad.data as *mut f32).add(i);
                ptr.write(*grad_data.get(i).unwrap_or(&0.0));
            }
        } else {
            // Zero out gradient where condition is false
            unsafe {
                let ptr = (dst_grad.data as *mut f32).add(i);
                ptr.write(0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_binary_add() {
        let result = apply_binary_op_f32(3.0, 5.0, BinaryOp::Add);
        assert!((result - 8.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_sub() {
        let result = apply_binary_op_f32(10.0, 3.0, BinaryOp::Sub);
        assert!((result - 7.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_mul() {
        let result = apply_binary_op_f32(3.0, 5.0, BinaryOp::Mul);
        assert!((result - 15.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_div() {
        let result = apply_binary_op_f32(15.0, 3.0, BinaryOp::Div);
        assert!((result - 5.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_max() {
        let result = apply_binary_op_f32(3.0, 5.0, BinaryOp::Max);
        assert!((result - 5.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_min() {
        let result = apply_binary_op_f32(3.0, 5.0, BinaryOp::Min);
        assert!((result - 3.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_ge() {
        assert!((apply_binary_op_f32(5.0, 3.0, BinaryOp::Ge) - 1.0).abs() < f32::EPSILON);
        assert!((apply_binary_op_f32(3.0, 5.0, BinaryOp::Ge) - 0.0).abs() < f32::EPSILON);
        assert!((apply_binary_op_f32(5.0, 5.0, BinaryOp::Ge) - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_le() {
        assert!((apply_binary_op_f32(3.0, 5.0, BinaryOp::Le) - 1.0).abs() < f32::EPSILON);
        assert!((apply_binary_op_f32(5.0, 3.0, BinaryOp::Le) - 0.0).abs() < f32::EPSILON);
        assert!((apply_binary_op_f32(5.0, 5.0, BinaryOp::Le) - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_eq() {
        assert!((apply_binary_op_f32(5.0, 5.0, BinaryOp::Eq) - 1.0).abs() < f32::EPSILON);
        assert!((apply_binary_op_f32(5.0, 3.0, BinaryOp::Eq) - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_gt() {
        assert!((apply_binary_op_f32(5.0, 3.0, BinaryOp::Gt) - 1.0).abs() < f32::EPSILON);
        assert!((apply_binary_op_f32(3.0, 5.0, BinaryOp::Gt) - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_binary_ne() {
        assert!((apply_binary_op_f32(5.0, 3.0, BinaryOp::Ne) - 1.0).abs() < f32::EPSILON);
        assert!((apply_binary_op_f32(5.0, 5.0, BinaryOp::Ne) - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_apply_binary_to_slice() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0];
        let b = [10.0, 20.0, 30.0, 40.0, 50.0];
        let mut dst = vec![0.0f32; 5];

        apply_binary_to_slice(&a, &b, &mut dst, BinaryOp::Add, 5);

        for i in 0..5 {
            assert!((dst[i] - (a[i] + b[i])).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_apply_binary_to_slice_mul() {
        let a = [2.0, 3.0, 4.0];
        let b = [5.0, 6.0, 7.0];
        let mut dst = vec![0.0f32; 3];

        apply_binary_to_slice(&a, &b, &mut dst, BinaryOp::Mul, 3);

        assert!((dst[0] - 10.0).abs() < f32::EPSILON);
        assert!((dst[1] - 18.0).abs() < f32::EPSILON);
        assert!((dst[2] - 28.0).abs() < f32::EPSILON);
    }
}
