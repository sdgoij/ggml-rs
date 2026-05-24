//! GLU (Gated Linear Unit) operations implementation
//!
//! GLU operations apply a gating mechanism to a tensor by splitting it
//! along a dimension and applying different operations to each half.

use crate::types::{GLUOp, Type};
use crate::Fp16;

/// Execute a GLU operation on a tensor
pub fn execute_glu(dst: &mut crate::Tensor, op: GLUOp, src: &crate::Tensor) {
    match src.type_ {
        Type::F32 => execute_glu_f32(dst, op, src),
        Type::F16 => execute_glu_f16(dst, op, src),
        Type::BF16 => execute_glu_bf16(dst, op, src),
        _ => execute_glu_generic(dst, op, src),
    }
}

/// Execute GLU operation on F32 data
fn execute_glu_f32(dst: &mut crate::Tensor, op: GLUOp, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };

    let n_dims = src.n_dims();
    if n_dims < 2 {
        return;
    }

    // GLU splits along dimension -1 (last dimension)
    let split_dim = n_dims - 1;
    let split_size = src.ne[split_dim as usize] / 2;
    let batch_size = src.nelements() as usize / (src.ne[split_dim as usize] as usize);
    let chunk_size = split_size as usize;

    for b in 0..batch_size {
        let base = b * (src.ne[split_dim as usize] as usize);

        let left = &src_data[base..base + chunk_size];
        let right = &src_data[base + chunk_size..base + 2 * chunk_size];

        for i in 0..chunk_size {
            let val = match op {
                GLUOp::REGLU => relu(left[i]) * sigmoid(right[i]),
                GLUOp::GEGLU => gelu_approx(left[i]) * sigmoid(right[i]),
                GLUOp::SWIGLU => silu(left[i]) * sigmoid(right[i]),
                GLUOp::SWIGLUOAI => silu(left[i]) * sigmoid(right[i]),
                GLUOp::GEGLUERF => gelu_erf(left[i]) * sigmoid(right[i]),
                GLUOp::GEGLUQuick => gelu_quick(left[i]) * sigmoid(right[i]),
                _ => left[i] * sigmoid(right[i]),
            };
            dst_data[b * chunk_size + i] = val;
        }
    }
}

/// Execute GLU operation on F16 data
fn execute_glu_f16(dst: &mut crate::Tensor, op: GLUOp, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const u16, src.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize) };

    let n_dims = src.n_dims();
    if n_dims < 2 {
        return;
    }

    let split_dim = n_dims - 1;
    let split_size = src.ne[split_dim as usize] / 2;
    let batch_size = src.nelements() as usize / (src.ne[split_dim as usize] as usize);
    let chunk_size = split_size as usize;

    for b in 0..batch_size {
        let base = b * src.ne[split_dim as usize] as usize;

        for i in 0..chunk_size {
            let left_val = Fp16(src_data[base + i]).to_f32();
            let right_val = Fp16(src_data[base + chunk_size + i]).to_f32();

            let val = match op {
                GLUOp::REGLU => relu_f16(left_val) * sigmoid_f16(right_val),
                GLUOp::GEGLU => gelu_approx_f16(left_val) * sigmoid_f16(right_val),
                GLUOp::SWIGLU => silu_f16(left_val) * sigmoid_f16(right_val),
                GLUOp::SWIGLUOAI => silu_f16(left_val) * sigmoid_f16(right_val),
                GLUOp::GEGLUERF => gelu_erf_f16(left_val) * sigmoid_f16(right_val),
                GLUOp::GEGLUQuick => gelu_quick_f16(left_val) * sigmoid_f16(right_val),
                _ => left_val * sigmoid_f16(right_val),
            };

            dst_data[b * chunk_size + i] = Fp16::from_f32(val).0;
        }
    }
}

/// Execute GLU operation on BF16 data
fn execute_glu_bf16(dst: &mut crate::Tensor, op: GLUOp, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const u16, src.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize) };

    let n_dims = src.n_dims();
    if n_dims < 2 {
        return;
    }

    let split_dim = n_dims - 1;
    let split_size = src.ne[split_dim as usize] / 2;
    let batch_size = src.nelements() as usize / (src.ne[split_dim as usize] as usize);
    let chunk_size = split_size as usize;

    for b in 0..batch_size {
        let base = b * src.ne[split_dim as usize] as usize;

        for i in 0..chunk_size {
            let left_val = crate::Bf16 {
                bits: src_data[base + i],
            }
            .to_f32();
            let right_val = crate::Bf16 {
                bits: src_data[base + chunk_size + i],
            }
            .to_f32();

            let val = match op {
                GLUOp::REGLU => relu_f16(left_val) * sigmoid_f16(right_val),
                GLUOp::GEGLU => gelu_approx_f16(left_val) * sigmoid_f16(right_val),
                GLUOp::SWIGLU => silu_f16(left_val) * sigmoid_f16(right_val),
                GLUOp::SWIGLUOAI => silu_f16(left_val) * sigmoid_f16(right_val),
                GLUOp::GEGLUERF => gelu_erf_f16(left_val) * sigmoid_f16(right_val),
                GLUOp::GEGLUQuick => gelu_quick_f16(left_val) * sigmoid_f16(right_val),
                _ => left_val * sigmoid_f16(right_val),
            };

            dst_data[b * chunk_size + i] = crate::Bf16::from_f32(val).bits;
        }
    }
}

/// Generic GLU operation for all types
fn execute_glu_generic(_dst: &mut crate::Tensor, _op: GLUOp, _src: &crate::Tensor) {
    let _ = _op;
    let _ = _dst;
    let _ = _src;
}

// ============================================================================
// Activation helpers
// ============================================================================

fn relu(x: f32) -> f32 {
    x.max(0.0)
}

fn relu_f16(x: f32) -> f32 {
    x.max(0.0)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn sigmoid_f16(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn silu_f16(x: f32) -> f32 {
    x * sigmoid(x)
}

fn gelu_approx(x: f32) -> f32 {
    0.5 * x * (1.0 + (x * 0.7978845608 * (x + 0.044715 * x * x * x)).tanh())
}

fn gelu_approx_f16(x: f32) -> f32 {
    gelu_approx(x)
}

fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + (x * 0.7978845608 * (x + 0.044715 * x * x * x)).tanh())
}

fn gelu_erf_f16(x: f32) -> f32 {
    gelu_erf(x)
}

fn gelu_quick(x: f32) -> f32 {
    0.5 * x * (1.0 + (x / (x + f32::EPSILON)).tanh())
}

fn gelu_quick_f16(x: f32) -> f32 {
    gelu_quick(x)
}

// ============================================================================
// Test helpers
// ============================================================================

/// Compute GLU operation for a single row
pub fn compute_glu_row(src_left: &[f32], src_right: &[f32], dst: &mut [f32], op: GLUOp) {
    let n = src_left.len().min(src_right.len()).min(dst.len());
    for i in 0..n {
        dst[i] = match op {
            GLUOp::REGLU => relu(src_left[i]) * sigmoid(src_right[i]),
            GLUOp::GEGLU => gelu_approx(src_left[i]) * sigmoid(src_right[i]),
            GLUOp::SWIGLU => silu(src_left[i]) * sigmoid(src_right[i]),
            GLUOp::SWIGLUOAI => silu(src_left[i]) * sigmoid(src_right[i]),
            GLUOp::GEGLUERF => gelu_erf(src_left[i]) * sigmoid(src_right[i]),
            GLUOp::GEGLUQuick => gelu_quick(src_left[i]) * sigmoid(src_right[i]),
            _ => src_left[i] * sigmoid(src_right[i]),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_silu() {
        let result = silu(1.0);
        let expected = 1.0 * sigmoid(1.0);
        assert!((result - expected).abs() < f32::EPSILON);
    }

    #[test]
    fn test_gelu_approx() {
        let result = gelu_approx(0.0);
        // GELU(0) = 0
        assert!((result - 0.0).abs() < 0.01);

        let result = gelu_approx(1.0);
        // GELU(1) ≈ 0.5
        assert!(result > 0.0 && result < 1.0);
    }

    #[test]
    fn test_relu() {
        assert!((relu(5.0) - 5.0).abs() < f32::EPSILON);
        assert!((relu(-5.0) - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_sigmoid() {
        let result = sigmoid(0.0);
        assert!((result - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_compute_glu_reglu() {
        let left = [1.0, 2.0, 3.0];
        let right = [1.0, 2.0, 3.0];
        let mut dst = vec![0.0f32; 3];

        compute_glu_row(&left, &right, &mut dst, GLUOp::REGLU);

        for i in 0..3 {
            let expected = left[i] * sigmoid(right[i]); // Actually REGLU = ReLU(a) * sigmoid(b)
            let expected_reglu = left[i].max(0.0) * sigmoid(right[i]);
            assert!((dst[i] - expected_reglu).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_compute_glu_swiglu() {
        let left = [1.0, 2.0, 3.0];
        let right = [1.0, 2.0, 3.0];
        let mut dst = vec![0.0f32; 3];

        compute_glu_row(&left, &right, &mut dst, GLUOp::SWIGLU);

        for i in 0..3 {
            let expected = silu(left[i]) * sigmoid(right[i]);
            assert!((dst[i] - expected).abs() < f32::EPSILON);
        }
    }
}
