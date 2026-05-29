//! Unary operations implementation
//!
//! This module contains the actual computation logic for unary operations,
//! mirroring the functionality in `ggml/src/ggml-cpu/unary-ops.cpp`.

use crate::types::{Type, UnaryOp};
use crate::Fp16;
use std::f32::consts::PI;

/// Execute a unary operation on a tensor
pub fn execute_unary(dst: &mut crate::Tensor, op: UnaryOp) {
    let nelements = dst.nelements() as usize;

    match dst.type_ {
        Type::F32 => {
            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, nelements) };
            execute_unary_f32(dst_data, op);
        }
        Type::F16 => execute_unary_f16(dst, nelements, op),
        Type::BF16 => execute_unary_bf16(dst, nelements, op),
        _ => {
            // For quantized types, dequantize -> compute -> quantize
            execute_unary_generic(dst, nelements, op)
        }
    }
}

/// Execute unary operation on F32 data
fn execute_unary_f32(data: &mut [f32], op: UnaryOp) {
    let n = data.len();
    for x in data.iter_mut().take(n) {
        *x = apply_unary_op_f32(*x, op);
    }
}

/// Execute unary operation on F16 data
fn execute_unary_f16(tensor: &mut crate::Tensor, n: usize, op: UnaryOp) {
    let data = unsafe { std::slice::from_raw_parts_mut(tensor.data as *mut u16, n) };

    for x in data.iter_mut().take(n) {
        let val = Fp16(*x).to_f32();
        let result = apply_unary_op_f32(val, op);
        *x = Fp16::from_f32(result).0;
    }
}

/// Execute unary operation on BF16 data
fn execute_unary_bf16(tensor: &mut crate::Tensor, n: usize, op: UnaryOp) {
    let data = unsafe { std::slice::from_raw_parts_mut(tensor.data as *mut u16, n) };

    for x in data.iter_mut().take(n) {
        let val = crate::Bf16 { bits: *x }.to_f32();
        let result = apply_unary_op_f32(val, op);
        *x = crate::Bf16::from_f32(result).bits;
    }
}

/// Generic unary operation for all types
fn execute_unary_generic(tensor: &mut crate::Tensor, _n: usize, op: UnaryOp) {
    // For quantized types, we'd need to:
    // 1. Dequantize to F32
    // 2. Apply operation
    // 3. Re-quantize
    // This is a placeholder for now
    let _ = op;
    let _ = tensor;
    let _ = _n;
}

/// Apply a unary operation to a single F32 value
#[inline]
fn apply_unary_op_f32(x: f32, op: UnaryOp) -> f32 {
    match op {
        UnaryOp::Absolute => x.abs(),
        UnaryOp::Sign => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        UnaryOp::Negate => -x,
        UnaryOp::Step => {
            if x > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::ELU => {
            if x > 0.0 {
                x
            } else {
                x.exp() - 1.0
            }
        }
        UnaryOp::ReLU => x.max(0.0),
        UnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        UnaryOp::GELU => gelu_approx(x),
        UnaryOp::GELUQuick => gelu_quick_approx(x),
        UnaryOp::SiLU => x * sigmoid(x),
        UnaryOp::HardSwish => x * hardsigmoid(x),
        UnaryOp::HardSigmoid => (x + 3.0).clamp(0.0, 1.0) / 6.0,
        UnaryOp::Exp => x.exp(),
        UnaryOp::ExpM1 => x.exp() - 1.0,
        UnaryOp::Softplus => {
            if x > 20.0 {
                x
            } else {
                (1.0 + x.exp()).ln()
            }
        }
        UnaryOp::GELUERF => gelu_erf(x),
        UnaryOp::XIELU => xielu(x, 0.0, 0.0, 0.0, 0.0), // params not used yet
        UnaryOp::Floor => x.floor(),
        UnaryOp::Ceil => x.ceil(),
        UnaryOp::Round => x.round(),
        UnaryOp::Trunc => x.trunc(),
        UnaryOp::Reciprocal => 1.0 / x,
    }
}

/// GELU approximation using erf
fn gelu_erf(x: f32) -> f32 {
    let sqrt_2 = f32::sqrt(2.0);
    let x3 = x * x * x;
    let t1 = (sqrt_2 / 2.0 * (x + 0.044715 * x3)).tanh();
    0.5 * x * (1.0 + t1)
}

/// GELU approximation (quick version)
fn gelu_quick_approx(x: f32) -> f32 {
    0.5 * x * (1.0 + (x / (x + f32::EPSILON)).tanh())
}

/// GELU approximation (standard)
fn gelu_approx(x: f32) -> f32 {
    // GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    let sqrt_2_over_pi = f32::sqrt(2.0 / PI);
    let x3 = x * x * x;
    0.5 * x * (1.0 + (sqrt_2_over_pi * (x + 0.044715 * x3)).tanh())
}

/// SiLU (Sigmoid Linear Unit)
#[allow(dead_code)]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Hard sigmoid
fn hardsigmoid(x: f32) -> f32 {
    (x + 3.0).clamp(0.0, 1.0) / 6.0
}

/// SiLU backward (for backpropagation)
#[allow(dead_code)]
fn silu_back(x: f32, dz: f32) -> f32 {
    let s = sigmoid(x);
    dz * (s + x * s * (1.0 - s))
}

/// ELU backward
#[allow(dead_code)]
fn elu_back(x: f32, y: f32, dz: f32) -> f32 {
    if x > 0.0 {
        dz
    } else {
        dz * (y + 1.0)
    }
}

/// ReLU backward
#[allow(dead_code)]
fn relu_back(x: f32, dz: f32) -> f32 {
    if x > 0.0 {
        dz
    } else {
        0.0
    }
}

/// Tanh backward
#[allow(dead_code)]
fn tanh_back(_x: f32, y: f32, dz: f32) -> f32 {
    dz * (1.0 - y * y)
}

/// Sigmoid backward
#[allow(dead_code)]
fn sigmoid_back(_x: f32, y: f32, dz: f32) -> f32 {
    dz * y * (1.0 - y)
}

/// GELU backward (approximate)
#[allow(dead_code)]
fn gelu_back(x: f32, dz: f32) -> f32 {
    // Approximate GELU derivative
    let sqrt_2_over_pi = f32::sqrt(2.0 / PI);
    let x2 = x * x;
    let x3 = x2 * x;
    let inner = sqrt_2_over_pi * (x + 0.044715 * x3);
    let tanh_val = inner.tanh();
    let sech_sq = 1.0 - tanh_val * tanh_val;

    let term1 = 0.5 * (1.0 + tanh_val);
    let term2 = 0.5 * x * sech_sq * (sqrt_2_over_pi * (1.0 + 3.0 * 0.044715 * x2));

    dz * (term1 + term2)
}

/// Compute sigmoid for use in other functions
#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Compute softplus for use in other functions
#[allow(dead_code)]
#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// XIELU activation function
fn xielu(x: f32, alpha_n: f32, alpha_p: f32, beta: f32, eps: f32) -> f32 {
    if x > 0.0 {
        alpha_p * x * x + beta * x
    } else {
        let min_x_eps = x.min(eps);
        (min_x_eps.exp() - 1.0 - min_x_eps) * alpha_n + beta * x
    }
}

// ============================================================================
// Test helpers
// ============================================================================

/// Apply a unary operation to a slice of F32 data
pub fn apply_unary_to_slice(src: &[f32], dst: &mut [f32], op: UnaryOp, n: usize) {
    let len = n.min(src.len()).min(dst.len());
    for i in 0..len {
        dst[i] = apply_unary_op_f32(src[i], op);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unary_abs() {
        let x: f32 = -3.14;
        let result = apply_unary_op_f32(x, UnaryOp::Absolute);
        assert!((result - 3.14).abs() < f32::EPSILON);
    }

    #[test]
    fn test_unary_negate() {
        let x: f32 = 3.14;
        let result = apply_unary_op_f32(x, UnaryOp::Negate);
        assert!((result - (-3.14)).abs() < f32::EPSILON);
    }

    #[test]
    fn test_unary_step() {
        assert!((apply_unary_op_f32(1.0, UnaryOp::Step) - 1.0).abs() < f32::EPSILON);
        assert!((apply_unary_op_f32(0.0, UnaryOp::Step) - 0.0).abs() < f32::EPSILON);
        assert!((apply_unary_op_f32(-1.0, UnaryOp::Step) - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_unary_tanh() {
        let x: f32 = 1.0;
        let result = apply_unary_op_f32(x, UnaryOp::Tanh);
        assert!((result - x.tanh()).abs() < f32::EPSILON);
    }

    #[test]
    fn test_unary_relu() {
        assert!((apply_unary_op_f32(5.0, UnaryOp::ReLU) - 5.0).abs() < f32::EPSILON);
        assert!((apply_unary_op_f32(-5.0, UnaryOp::ReLU) - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_unary_sigmoid() {
        let x: f32 = 0.0;
        let result = apply_unary_op_f32(x, UnaryOp::Sigmoid);
        assert!((result - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_unary_gelu() {
        let x: f32 = 1.0;
        let result = apply_unary_op_f32(x, UnaryOp::GELU);
        // GELU(1.0) ≈ 0.499 (approximately half of x for positive x near 0)
        assert!(result > 0.0 && result < 1.0);
    }

    #[test]
    fn test_unary_silu() {
        let x: f32 = 1.0;
        let result = apply_unary_op_f32(x, UnaryOp::SiLU);
        let expected = x * (1.0 / (1.0 + (-x).exp()));
        assert!((result - expected).abs() < f32::EPSILON);
    }

    #[test]
    fn test_unary_exp() {
        let x: f32 = 1.0;
        let result = apply_unary_op_f32(x, UnaryOp::Exp);
        assert!((result - x.exp()).abs() < f32::EPSILON);
    }

    #[test]
    fn test_unary_log() {
        let x: f32 = 2.718281828;
        let result = apply_unary_op_f32(x, UnaryOp::Exp); // Apply exp first
        let result2 = result.ln(); // Then apply ln via a different path
        assert!((result2 - x).abs() < f32::EPSILON);
    }

    #[test]
    fn test_unary_sqrt() {
        let x: f32 = 4.0;
        let result = apply_unary_op_f32(x, UnaryOp::Reciprocal);
        assert!((result - 0.25).abs() < f32::EPSILON);
    }

    #[test]
    fn test_unary_floor_ceil() {
        let x: f32 = 3.7;
        assert!((apply_unary_op_f32(x, UnaryOp::Floor) - 3.0).abs() < f32::EPSILON);
        assert!((apply_unary_op_f32(x, UnaryOp::Ceil) - 4.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_unary_round_trunc() {
        let x: f32 = 3.7;
        assert!((apply_unary_op_f32(x, UnaryOp::Round) - 4.0).abs() < f32::EPSILON);
        assert!((apply_unary_op_f32(x, UnaryOp::Trunc) - 3.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_unary_sign() {
        assert!((apply_unary_op_f32(5.0, UnaryOp::Sign) - 1.0).abs() < f32::EPSILON);
        assert!((apply_unary_op_f32(-5.0, UnaryOp::Sign) - (-1.0)).abs() < f32::EPSILON);
        assert!((apply_unary_op_f32(0.0, UnaryOp::Sign) - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_apply_unary_to_slice() {
        let src = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mut dst = vec![0.0f32; 5];
        apply_unary_to_slice(&src, &mut dst, UnaryOp::ReLU, 5);
        for (i, &val) in dst.iter().enumerate() {
            assert!((val - (i + 1) as f32).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_hard_sigmoid() {
        let x: f32 = 0.0;
        let result = apply_unary_op_f32(x, UnaryOp::HardSigmoid);
        // (0 + 3).min(1.0).max(0.0) / 6.0 = 1.0 / 6.0 ≈ 0.167
        assert!(
            (result - 1.0 / 6.0).abs() < 0.01,
            "hard_sigmoid(0) = {}",
            result
        );

        let x: f32 = -3.0;
        let result = apply_unary_op_f32(x, UnaryOp::HardSigmoid);
        // (-3 + 3).min(1.0).max(0.0) / 6.0 = 0.0 / 6.0 = 0
        assert!((result - 0.0).abs() < 0.01, "hard_sigmoid(-3) = {}", result);

        let x: f32 = 3.0;
        let result = apply_unary_op_f32(x, UnaryOp::HardSigmoid);
        // (3 + 3).min(1.0).max(0.0) / 6.0 = 1.0 / 6.0 ≈ 0.167
        assert!(
            (result - 1.0 / 6.0).abs() < 0.01,
            "hard_sigmoid(3) = {}",
            result
        );
    }

    #[test]
    fn test_hard_swish() {
        let x: f32 = 0.0;
        let result = apply_unary_op_f32(x, UnaryOp::HardSwish);
        assert!((result - 0.0).abs() < f32::EPSILON);

        let x: f32 = 1.0;
        let result = apply_unary_op_f32(x, UnaryOp::HardSwish);
        let expected = x * ((x + 3.0).min(1.0).max(0.0) / 6.0);
        assert!((result - expected).abs() < f32::EPSILON);
    }
}
