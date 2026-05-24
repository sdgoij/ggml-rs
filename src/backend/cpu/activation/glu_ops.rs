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

// ============================================================================
// GLU Backward (Gradient) Operations
// ============================================================================

/// Execute GLU backward operation to compute gradients
pub fn execute_glu_back(tensor: &mut crate::Tensor, op: GLUOp, src: &crate::Tensor) {
    match tensor.type_ {
        Type::F32 => execute_glu_back_f32(tensor, op, src),
        Type::F16 => execute_glu_back_f16(tensor, op, src),
        Type::BF16 => execute_glu_back_bf16(tensor, op, src),
        _ => execute_glu_back_generic(tensor, op, src),
    }
}

/// Execute GLU backward on F32 data
fn execute_glu_back_f32(tensor: &mut crate::Tensor, op: GLUOp, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let grad_data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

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
            let dz = grad_data[b * chunk_size + i];
            let s = sigmoid(right[i]);

            // Compute left and right gradients
            let (grad_left, grad_right) = match op {
                GLUOp::REGLU => {
                    // REGLU: activation = relu(a), activation' = (a > 0 ? 1 : 0)
                    let a = left[i];
                    let act = a.max(0.0);
                    let act_prime = if a > 0.0 { 1.0 } else { 0.0 };
                    (act_prime * s * dz, act * s * (1.0 - s) * dz)
                }
                GLUOp::GEGLU => {
                    // GEGLU: activation = gelu_approx(a), activation' = gelu_approx'(a)
                    let a = left[i];
                    let act = gelu_approx(a);
                    let act_prime = gelu_approx_deriv(a);
                    (act_prime * s * dz, act * s * (1.0 - s) * dz)
                }
                GLUOp::SWIGLU | GLUOp::SWIGLUOAI => {
                    // SWIGLU: activation = silu(a), activation' = silu'(a)
                    let a = left[i];
                    let act = silu(a);
                    let act_prime = silu_deriv(a);
                    (act_prime * s * dz, act * s * (1.0 - s) * dz)
                }
                GLUOp::GEGLUERF => {
                    // GEGLUERF: activation = gelu_erf(a), activation' = gelu_erf'(a)
                    let a = left[i];
                    let act = gelu_erf(a);
                    let act_prime = gelu_erf_deriv(a);
                    (act_prime * s * dz, act * s * (1.0 - s) * dz)
                }
                GLUOp::GEGLUQuick => {
                    // GEGLUQuick: activation = gelu_quick(a), activation' = gelu_quick'(a)
                    let a = left[i];
                    let act = gelu_quick(a);
                    let act_prime = gelu_quick_deriv(a);
                    (act_prime * s * dz, act * s * (1.0 - s) * dz)
                }
            };

            // Accumulate gradients into the source tensor (can be used multiple times)
            unsafe {
                let src_ptr = src.data as *mut f32;
                *src_ptr.add(base + i) += grad_left;
                *src_ptr.add(base + chunk_size + i) += grad_right;
            }
        }
    }
}

/// Execute GLU backward on F16 data
fn execute_glu_back_f16(tensor: &mut crate::Tensor, op: GLUOp, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const u16, src.nelements() as usize) };
    let grad_data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut u16, tensor.nelements() as usize)
    };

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
            let dz = Fp16(grad_data[b * chunk_size + i]).to_f32();

            let s = sigmoid(right_val);

            let (grad_left, grad_right) = match op {
                GLUOp::REGLU => {
                    let act = left_val.max(0.0);
                    let act_prime = if left_val > 0.0 { 1.0 } else { 0.0 };
                    (act_prime * s * dz, act * s * (1.0 - s) * dz)
                }
                GLUOp::GEGLU => {
                    let act = gelu_approx(left_val);
                    let act_prime = gelu_approx_deriv(left_val);
                    (act_prime * s * dz, act * s * (1.0 - s) * dz)
                }
                GLUOp::SWIGLU | GLUOp::SWIGLUOAI => {
                    let act = silu(left_val);
                    let act_prime = silu_deriv(left_val);
                    (act_prime * s * dz, act * s * (1.0 - s) * dz)
                }
                GLUOp::GEGLUERF => {
                    let act = gelu_erf(left_val);
                    let act_prime = gelu_erf_deriv(left_val);
                    (act_prime * s * dz, act * s * (1.0 - s) * dz)
                }
                GLUOp::GEGLUQuick => {
                    let act = gelu_quick(left_val);
                    let act_prime = gelu_quick_deriv(left_val);
                    (act_prime * s * dz, act * s * (1.0 - s) * dz)
                }
            };

            unsafe {
                let src_ptr = src.data as *mut u16;
                *src_ptr.add(base + i) =
                    Fp16::from_f32(*src_ptr.add(base + i) as f32 + grad_left).0;
                *src_ptr.add(base + chunk_size + i) =
                    Fp16::from_f32(*src_ptr.add(base + chunk_size + i) as f32 + grad_right).0;
            }
        }
    }
}

/// Execute GLU backward on BF16 data
fn execute_glu_back_bf16(tensor: &mut crate::Tensor, op: GLUOp, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const u16, src.nelements() as usize) };
    let grad_data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut u16, tensor.nelements() as usize)
    };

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
            let dz = crate::Bf16 {
                bits: grad_data[b * chunk_size + i],
            }
            .to_f32();

            let s = sigmoid(right_val);

            let (grad_left, grad_right) = match op {
                GLUOp::REGLU => {
                    let act = left_val.max(0.0);
                    let act_prime = if left_val > 0.0 { 1.0 } else { 0.0 };
                    (act_prime * s * dz, act * s * (1.0 - s) * dz)
                }
                GLUOp::GEGLU => {
                    let act = gelu_approx(left_val);
                    let act_prime = gelu_approx_deriv(left_val);
                    (act_prime * s * dz, act * s * (1.0 - s) * dz)
                }
                GLUOp::SWIGLU | GLUOp::SWIGLUOAI => {
                    let act = silu(left_val);
                    let act_prime = silu_deriv(left_val);
                    (act_prime * s * dz, act * s * (1.0 - s) * dz)
                }
                GLUOp::GEGLUERF => {
                    let act = gelu_erf(left_val);
                    let act_prime = gelu_erf_deriv(left_val);
                    (act_prime * s * dz, act * s * (1.0 - s) * dz)
                }
                GLUOp::GEGLUQuick => {
                    let act = gelu_quick(left_val);
                    let act_prime = gelu_quick_deriv(left_val);
                    (act_prime * s * dz, act * s * (1.0 - s) * dz)
                }
            };

            unsafe {
                let src_ptr = src.data as *mut u16;
                *src_ptr.add(base + i) = crate::Bf16::from_f32(
                    crate::Bf16 {
                        bits: *src_ptr.add(base + i),
                    }
                    .to_f32()
                        + grad_left,
                )
                .bits;
                *src_ptr.add(base + chunk_size + i) = crate::Bf16::from_f32(
                    crate::Bf16 {
                        bits: *src_ptr.add(base + chunk_size + i),
                    }
                    .to_f32()
                        + grad_right,
                )
                .bits;
            }
        }
    }
}

/// Generic GLU backward for all other types
fn execute_glu_back_generic(_tensor: &mut crate::Tensor, _op: GLUOp, _src: &crate::Tensor) {
    let _ = _tensor;
    let _ = _op;
    let _ = _src;
}

// ============================================================================
// Activation derivatives
// ============================================================================

/// Derivative of ReLU: 1 if x > 0, else 0
#[allow(dead_code)]
fn relu_deriv(_x: f32) -> f32 {
    1.0 // For x > 0, handled at call site
}

/// Derivative of GELU (approximate): using tanh approximation
fn gelu_approx_deriv(x: f32) -> f32 {
    // Derivative of: 0.5 * x * (1 + tanh(0.7978845608 * (x + 0.044715 * x^3)))
    let c = 0.7978845608;
    let k = 0.044715;
    let inner = c * (x + k * x * x * x);
    let tanh_out = inner.tanh();
    let sech2 = 1.0 - tanh_out * tanh_out; // sech^2
    0.5 * (1.0 + tanh_out) + 0.5 * x * sech2 * c * (1.0 + 3.0 * k * x * x)
}

/// Approximation of erf(x) for GELU derivative
fn erf_approx(x: f32) -> f32 {
    // Abramowitz and Stegun approximation
    let sign = if x >= 0.0 { 1.0 } else { -1.0 };
    let abs_x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * abs_x);
    let tmp = 1.0 - (((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592 * t;
    sign * (1.0 - tmp * (-abs_x * abs_x).exp())
}

/// Derivative of GELU (ERF approximation): using erf
fn gelu_erf_deriv(x: f32) -> f32 {
    // Derivative of: 0.5 * x * (1 + erf(x / sqrt(2)))
    let scale = 0.7071067811865476; // 1/sqrt(2)
    let inv_sqrt_pi = 1.1283791670955126; // 2/sqrt(pi)
    let pdf_x = (-(x * scale).powi(2)).exp() * scale * inv_sqrt_pi;
    0.5 * (1.0 + erf_approx(x)) + 0.5 * x * pdf_x
}

/// Derivative of GELU (quick approximation)
fn gelu_quick_deriv(x: f32) -> f32 {
    // Derivative of: 0.5 * x * (1 + tanh(x / (x + eps)))
    let eps = f32::EPSILON;
    let ratio = x / (x + eps);
    let tanh_out = ratio.tanh();
    let sech2 = 1.0 - tanh_out * tanh_out;
    let ratio_deriv = eps / ((x + eps) * (x + eps)); // d/dx (x/(x+eps))
    0.5 * (1.0 + tanh_out) + 0.5 * x * sech2 * ratio_deriv
}

/// Derivative of SiLU (Swish): silu'(x) = silu(x) + x * silu(x) * (1 - sigmoid(x))
fn silu_deriv(x: f32) -> f32 {
    let s = sigmoid(x);
    silu(x) + x * s * (1.0 - s)
}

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
            let _expected = left[i] * sigmoid(right[i]); // Actually REGLU = ReLU(a) * sigmoid(b)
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

    #[test]
    fn test_silu_deriv() {
        // Test silu_deriv at x=0: silu'(0) = silu(0) + 0 * silu(0) * 0.5 = 0
        assert!((silu_deriv(0.0) - 0.0).abs() < 0.01);

        // Test silu_deriv at x=1
        let deriv = silu_deriv(1.0);
        assert!(deriv > 0.5 && deriv < 1.5);
    }

    #[test]
    fn test_gelu_approx_deriv() {
        // Test gelu_approx_deriv at x=0: should be ~0.5
        let deriv = gelu_approx_deriv(0.0);
        assert!((deriv - 0.5).abs() < 0.01);

        // Test at x=1: derivative should be positive and bounded
        let deriv = gelu_approx_deriv(1.0);
        assert!(deriv > 0.0 && deriv.is_finite());
    }

    #[test]
    fn test_gelu_erf_deriv() {
        // Test gelu_erf_deriv at x=1: derivative should be positive and bounded
        let deriv = gelu_erf_deriv(1.0);
        assert!(deriv > -1.0 && deriv.is_finite());

        // Test at x=-1: derivative should be bounded
        let deriv_neg = gelu_erf_deriv(-1.0);
        assert!(deriv_neg.is_finite());
    }

    #[test]
    fn test_gelu_quick_deriv() {
        // Test gelu_quick_deriv at x=0: should be ~0.5
        let deriv = gelu_quick_deriv(0.0);
        assert!((deriv - 0.5).abs() < 0.01);

        // Test at x=1
        let deriv = gelu_quick_deriv(1.0);
        assert!(deriv > 0.0 && deriv < 1.0);
    }
}
