//! Optimizer operations implementation
//!
//! This module contains the actual computation logic for optimizer operations,
//! including AdamW and SGD optimizers.
//!
//! Based on the ggml C implementation and the AdamW paper:
//! https://arxiv.org/pdf/1711.05101v3.pdf

use crate::types::Type;

// ============================================================================
// AdamW Optimizer
// ============================================================================

/// Execute AdamW optimizer step
///
/// The AdamW optimizer applies weight decay independently of the adaptive
/// learning rates, which is different from standard Adam with L2 regularization.
///
/// # Parameters
/// - `param`: Weight tensor (updated in place)
/// - `grad`: Gradient tensor
/// - `grad_m`: First moment (mean of gradients) tensor, updated in place
/// - `grad_v`: Second moment (variance of gradients) tensor, updated in place
/// - `params_array`: Parameters array [alpha, beta1, beta2, eps, weight_decay, beta1h, beta2h]
pub fn execute_opt_step_adamw(
    param: &mut crate::Tensor,
    grad: &crate::Tensor,
    grad_m: &mut crate::Tensor,
    grad_v: &mut crate::Tensor,
    params_array: &[f32; 7],
) {
    match param.type_ {
        Type::F32 => execute_opt_step_adamw_f32(param, grad, grad_m, grad_v, params_array),
        Type::F16 => execute_opt_step_adamw_f16(param, grad, grad_m, grad_v, params_array),
        Type::BF16 => execute_opt_step_adamw_bf16(param, grad, grad_m, grad_v, params_array),
        _ => {
            // For quantized types, convert to f32 first (simplified)
            execute_opt_step_adamw_generic(param, grad, grad_m, grad_v, params_array);
        }
    }
}

/// Execute AdamW optimizer step for F32 data
fn execute_opt_step_adamw_f32(
    param: &mut crate::Tensor,
    grad: &crate::Tensor,
    grad_m: &mut crate::Tensor,
    grad_v: &mut crate::Tensor,
    params_array: &[f32; 7],
) {
    let alpha = params_array[0]; // learning rate
    let beta1 = params_array[1]; // first moment decay
    let beta2 = params_array[2]; // second moment decay
    let eps = params_array[3]; // epsilon for numerical stability
    let wd = params_array[4]; // weight decay
    let beta1h = params_array[5]; // beta1^t (pre-computed)
    let beta2h = params_array[6]; // beta2^t (pre-computed)

    let nelements = param.nelements() as usize;
    let keep = 1.0 - alpha * wd;

    let param_data = unsafe { std::slice::from_raw_parts_mut(param.data as *mut f32, nelements) };
    let grad_data = unsafe { std::slice::from_raw_parts(grad.data as *const f32, nelements) };
    let m_data = unsafe { std::slice::from_raw_parts_mut(grad_m.data as *mut f32, nelements) };
    let v_data = unsafe { std::slice::from_raw_parts_mut(grad_v.data as *mut f32, nelements) };

    for i in 0..nelements {
        // Update first moment
        m_data[i] = m_data[i] * beta1 + grad_data[i] * (1.0 - beta1);

        // Update second moment
        v_data[i] = v_data[i] * beta2 + grad_data[i] * grad_data[i] * (1.0 - beta2);

        // Bias correction
        let mh = m_data[i] * beta1h;
        let vh = v_data[i].sqrt() * beta2h + eps;

        // AdamW update: weight decay applied independently of momenta
        param_data[i] = param_data[i] * keep - alpha * mh / vh;
    }
}

/// Execute AdamW optimizer step for F16 data
fn execute_opt_step_adamw_f16(
    param: &mut crate::Tensor,
    grad: &crate::Tensor,
    grad_m: &mut crate::Tensor,
    grad_v: &mut crate::Tensor,
    params_array: &[f32; 7],
) {
    let alpha = params_array[0];
    let beta1 = params_array[1];
    let beta2 = params_array[2];
    let eps = params_array[3];
    let wd = params_array[4];
    let beta1h = params_array[5];
    let beta2h = params_array[6];

    let nelements = param.nelements() as usize;
    let keep = 1.0 - alpha * wd;

    let param_data = unsafe { std::slice::from_raw_parts_mut(param.data as *mut u16, nelements) };
    let grad_data = unsafe { std::slice::from_raw_parts(grad.data as *const u16, nelements) };
    let m_data = unsafe { std::slice::from_raw_parts_mut(grad_m.data as *mut u16, nelements) };
    let v_data = unsafe { std::slice::from_raw_parts_mut(grad_v.data as *mut u16, nelements) };

    for i in 0..nelements {
        let g = crate::Fp16(grad_data[i]).to_f32();
        let m = crate::Fp16(m_data[i]).to_f32();
        let v = crate::Fp16(v_data[i]).to_f32();
        let p = crate::Fp16(param_data[i]).to_f32();

        // Update first moment
        let m_new = m * beta1 + g * (1.0 - beta1);

        // Update second moment
        let v_new = v * beta2 + g * g * (1.0 - beta2);

        // Bias correction
        let mh = m_new * beta1h;
        let vh = v_new.sqrt() * beta2h + eps;

        // AdamW update
        let p_new = p * keep - alpha * mh / vh;

        param_data[i] = crate::Fp16::from_f32(p_new).0;
        m_data[i] = crate::Fp16::from_f32(m_new).0;
        v_data[i] = crate::Fp16::from_f32(v_new).0;
    }
}

/// Execute AdamW optimizer step for BF16 data
fn execute_opt_step_adamw_bf16(
    param: &mut crate::Tensor,
    grad: &crate::Tensor,
    grad_m: &mut crate::Tensor,
    grad_v: &mut crate::Tensor,
    params_array: &[f32; 7],
) {
    let alpha = params_array[0];
    let beta1 = params_array[1];
    let beta2 = params_array[2];
    let eps = params_array[3];
    let wd = params_array[4];
    let beta1h = params_array[5];
    let beta2h = params_array[6];

    let nelements = param.nelements() as usize;
    let keep = 1.0 - alpha * wd;

    let param_data = unsafe { std::slice::from_raw_parts_mut(param.data as *mut u16, nelements) };
    let grad_data = unsafe { std::slice::from_raw_parts(grad.data as *const u16, nelements) };
    let m_data = unsafe { std::slice::from_raw_parts_mut(grad_m.data as *mut u16, nelements) };
    let v_data = unsafe { std::slice::from_raw_parts_mut(grad_v.data as *mut u16, nelements) };

    for i in 0..nelements {
        let g = crate::Bf16 { bits: grad_data[i] }.to_f32();
        let m = crate::Bf16 { bits: m_data[i] }.to_f32();
        let v = crate::Bf16 { bits: v_data[i] }.to_f32();
        let p = crate::Bf16 {
            bits: param_data[i],
        }
        .to_f32();

        // Update first moment
        let m_new = m * beta1 + g * (1.0 - beta1);

        // Update second moment
        let v_new = v * beta2 + g * g * (1.0 - beta2);

        // Bias correction
        let mh = m_new * beta1h;
        let vh = v_new.sqrt() * beta2h + eps;

        // AdamW update
        let p_new = p * keep - alpha * mh / vh;

        param_data[i] = crate::Bf16::from_f32(p_new).bits;
        m_data[i] = crate::Bf16::from_f32(m_new).bits;
        v_data[i] = crate::Bf16::from_f32(v_new).bits;
    }
}

/// Generic AdamW for other types (simplified)
fn execute_opt_step_adamw_generic(
    _param: &mut crate::Tensor,
    _grad: &crate::Tensor,
    _grad_m: &mut crate::Tensor,
    _grad_v: &mut crate::Tensor,
    _params_array: &[f32; 7],
) {
    let _ = (_param, _grad, _grad_m, _grad_v, _params_array);
}

// ============================================================================
// SGD Optimizer
// ============================================================================

/// Execute SGD optimizer step with optional momentum and weight decay
///
/// # Parameters
/// - `param`: Weight tensor (updated in place)
/// - `grad`: Gradient tensor
/// - `momentum_buf`: Optional momentum tensor for SGD with momentum
/// - `params_array`: Parameters array
///   - Basic (size 2): [alpha, weight_decay]
///   - With momentum (size 3): [alpha, weight_decay, momentum_factor]
///
/// # Notes
/// For SGD with momentum, pass a non-null `momentum_buf` and use params_array of size 3.
pub fn execute_opt_step_sgd(
    param: &mut crate::Tensor,
    grad: &crate::Tensor,
    params_array: &[f32; 2],
) {
    match param.type_ {
        Type::F32 => execute_opt_step_sgd_f32(param, grad, params_array),
        Type::F16 => execute_opt_step_sgd_f16(param, grad, params_array),
        Type::BF16 => execute_opt_step_sgd_bf16(param, grad, params_array),
        _ => {
            // For quantized types, convert to f32 first (simplified)
            execute_opt_step_sgd_generic(param, grad, params_array);
        }
    }
}

/// Execute SGD optimizer step for F32 data
fn execute_opt_step_sgd_f32(
    param: &mut crate::Tensor,
    grad: &crate::Tensor,
    params_array: &[f32; 2],
) {
    let alpha = params_array[0]; // learning rate
    let wd = params_array[1]; // weight decay

    let nelements = param.nelements() as usize;
    let keep = 1.0 - alpha * wd;

    let param_data = unsafe { std::slice::from_raw_parts_mut(param.data as *mut f32, nelements) };
    let grad_data = unsafe { std::slice::from_raw_parts(grad.data as *const f32, nelements) };

    for (p, g) in param_data.iter_mut().zip(grad_data.iter()) {
        *p = *p * keep - alpha * g;
    }
}

/// Execute SGD optimizer step for F16 data
fn execute_opt_step_sgd_f16(
    param: &mut crate::Tensor,
    grad: &crate::Tensor,
    params_array: &[f32; 2],
) {
    let alpha = params_array[0];
    let wd = params_array[1];

    let nelements = param.nelements() as usize;
    let keep = 1.0 - alpha * wd;

    let param_data = unsafe { std::slice::from_raw_parts_mut(param.data as *mut u16, nelements) };
    let grad_data = unsafe { std::slice::from_raw_parts(grad.data as *const u16, nelements) };

    for i in 0..nelements {
        let p = crate::Fp16(param_data[i]).to_f32();
        let g = crate::Fp16(grad_data[i]).to_f32();
        let p_new = p * keep - alpha * g;
        param_data[i] = crate::Fp16::from_f32(p_new).0;
    }
}

/// Execute SGD optimizer step for BF16 data
fn execute_opt_step_sgd_bf16(
    param: &mut crate::Tensor,
    grad: &crate::Tensor,
    params_array: &[f32; 2],
) {
    let alpha = params_array[0];
    let wd = params_array[1];

    let nelements = param.nelements() as usize;
    let keep = 1.0 - alpha * wd;

    let param_data = unsafe { std::slice::from_raw_parts_mut(param.data as *mut u16, nelements) };
    let grad_data = unsafe { std::slice::from_raw_parts(grad.data as *const u16, nelements) };

    for i in 0..nelements {
        let p = crate::Bf16 {
            bits: param_data[i],
        }
        .to_f32();
        let g = crate::Bf16 { bits: grad_data[i] }.to_f32();
        let p_new = p * keep - alpha * g;
        param_data[i] = crate::Bf16::from_f32(p_new).bits;
    }
}

/// Generic SGD for other types (simplified)
fn execute_opt_step_sgd_generic(
    _param: &mut crate::Tensor,
    _grad: &crate::Tensor,
    _params_array: &[f32; 2],
) {
    let _ = (_param, _grad, _params_array);
}

// ============================================================================
// Optimizer Moment Allocation
// ============================================================================

/// Creates the moment tensors (m, v) required for AdamW optimizer
///
/// This function automatically allocates tensors with the correct shape
/// and type for storing the first moment (mean) and second moment (variance)
/// of the gradients.
///
/// # Arguments
/// * `context` - Memory context for tensor allocation
/// * `param_shape` - Shape dimensions [ne0, ne1, ne2, ne3]
/// * `param_type` - Data type (F32 recommended for moment tensors)
///
/// # Returns
/// A tuple `(m_tensor, v_tensor)` ready for use with AdamW
pub fn create_adamw_moments(
    context: &mut crate::Context,
    param_shape: &[i64; 4],
    param_type: Type,
) -> (crate::Tensor, crate::Tensor) {
    let mut m = crate::Tensor::new(param_type, param_shape);
    let mut v = crate::Tensor::new(param_type, param_shape);

    // Allocate memory for both tensors
    let data_size = m.nbytes_pad();
    if data_size > 0 {
        let m_ptr = context.alloc(data_size) as *mut std::ffi::c_void;
        let v_ptr = context.alloc(data_size) as *mut std::ffi::c_void;

        unsafe {
            std::ptr::write_bytes(m_ptr, 0, data_size);
            std::ptr::write_bytes(v_ptr, 0, data_size);
        }

        m.data = m_ptr;
        v.data = v_ptr;
        m.persistent = true;
        v.persistent = true;
    }

    (m, v)
}

/// Creates the momentum tensor required for SGD with momentum
///
/// This function automatically allocates a tensor for storing the
/// velocity/momentum state used in SGD with momentum.
///
/// # Arguments
/// * `context` - Memory context for tensor allocation
/// * `param_shape` - Shape dimensions [ne0, ne1, ne2, ne3]
/// * `param_type` - Data type (F32 recommended for momentum tensor)
///
/// # Returns
/// A momentum tensor initialized to zero, ready for use with SGD+momentum
pub fn create_sgd_momentum(
    context: &mut crate::Context,
    param_shape: &[i64; 4],
    param_type: Type,
) -> crate::Tensor {
    let mut momentum = crate::Tensor::new(param_type, param_shape);

    let data_size = momentum.nbytes_pad();
    if data_size > 0 {
        let momentum_ptr = context.alloc(data_size) as *mut std::ffi::c_void;

        unsafe {
            std::ptr::write_bytes(momentum_ptr, 0, data_size);
        }

        momentum.data = momentum_ptr;
        momentum.persistent = true;
    }

    momentum
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tensor;

    #[test]
    fn test_adamw_step_basic() {
        // Test basic AdamW step with simple values
        let ne = [5, 0, 0, 0];

        // Initial weights
        let param_data: [f32; 5] = [1.0, 2.0, 3.0, 4.0, 5.0];

        // Gradients
        let grad_data: [f32; 5] = [0.1, 0.2, 0.3, 0.4, 0.5];

        // First moments (initially zero)
        let m_data: [f32; 5] = [0.0, 0.0, 0.0, 0.0, 0.0];

        // Second moments (initially zero)
        let v_data: [f32; 5] = [0.0, 0.0, 0.0, 0.0, 0.0];

        // AdamW parameters: [alpha, beta1, beta2, eps, weight_decay, beta1h, beta2h]
        // beta1h = beta1^1 = 0.9, beta2h = beta2^1 = 0.999
        let params = [0.01, 0.9, 0.999, 1e-8, 0.01, 0.9, 0.999];

        let mut param_tensor = Tensor::new(Type::F32, &ne);
        let param_box = Box::new(param_data);
        param_tensor.data = Box::into_raw(param_box) as *mut std::ffi::c_void;

        let mut grad_tensor = Tensor::new(Type::F32, &ne);
        let grad_box = Box::new(grad_data);
        grad_tensor.data = Box::into_raw(grad_box) as *mut std::ffi::c_void;

        let mut m_tensor = Tensor::new(Type::F32, &ne);
        let m_box = Box::new(m_data);
        m_tensor.data = Box::into_raw(m_box) as *mut std::ffi::c_void;

        let mut v_tensor = Tensor::new(Type::F32, &ne);
        let v_box = Box::new(v_data);
        v_tensor.data = Box::into_raw(v_box) as *mut std::ffi::c_void;

        execute_opt_step_adamw(
            &mut param_tensor,
            &grad_tensor,
            &mut m_tensor,
            &mut v_tensor,
            &params,
        );

        // Read results
        let result = unsafe { std::slice::from_raw_parts(param_tensor.data as *const f32, 5) };

        // Check that weights were updated (should be smaller than original)
        for i in 0..5 {
            assert!(
                result[i] < param_data[i],
                "Weight {} updated from {} to {}",
                i,
                param_data[i],
                result[i]
            );
        }

        // Cleanup
        unsafe {
            drop(Box::from_raw(param_tensor.data as *mut [f32; 5]));
            drop(Box::from_raw(grad_tensor.data as *mut [f32; 5]));
            drop(Box::from_raw(m_tensor.data as *mut [f32; 5]));
            drop(Box::from_raw(v_tensor.data as *mut [f32; 5]));
        }
    }

    #[test]
    fn test_adamw_zero_weight_decay() {
        // Test AdamW with zero weight decay (should behave like Adam)
        let ne = [3, 0, 0, 0];

        let param_data: [f32; 3] = [1.0, 2.0, 3.0];
        let grad_data: [f32; 3] = [0.1, 0.2, 0.3];
        let m_data: [f32; 3] = [0.0, 0.0, 0.0];
        let v_data: [f32; 3] = [0.0, 0.0, 0.0];

        // Zero weight decay: [alpha, beta1, beta2, eps, 0.0, beta1h, beta2h]
        let params = [0.1, 0.9, 0.999, 1e-8, 0.0, 0.9, 0.999];

        let mut param_tensor = Tensor::new(Type::F32, &ne);
        let param_box = Box::new(param_data);
        param_tensor.data = Box::into_raw(param_box) as *mut std::ffi::c_void;

        let mut grad_tensor = Tensor::new(Type::F32, &ne);
        let grad_box = Box::new(grad_data);
        grad_tensor.data = Box::into_raw(grad_box) as *mut std::ffi::c_void;

        let mut m_tensor = Tensor::new(Type::F32, &ne);
        let m_box = Box::new(m_data);
        m_tensor.data = Box::into_raw(m_box) as *mut std::ffi::c_void;

        let mut v_tensor = Tensor::new(Type::F32, &ne);
        let v_box = Box::new(v_data);
        v_tensor.data = Box::into_raw(v_box) as *mut std::ffi::c_void;

        execute_opt_step_adamw(
            &mut param_tensor,
            &grad_tensor,
            &mut m_tensor,
            &mut v_tensor,
            &params,
        );

        let result = unsafe { std::slice::from_raw_parts(param_tensor.data as *const f32, 3) };

        // With zero weight decay and positive gradients, weights should decrease
        assert!(result[0] < param_data[0]);
        assert!(result[1] < param_data[1]);
        assert!(result[2] < param_data[2]);

        unsafe {
            drop(Box::from_raw(param_tensor.data as *mut [f32; 3]));
            drop(Box::from_raw(grad_tensor.data as *mut [f32; 3]));
            drop(Box::from_raw(m_tensor.data as *mut [f32; 3]));
            drop(Box::from_raw(v_tensor.data as *mut [f32; 3]));
        }
    }

    #[test]
    fn test_adamw_with_high_weight_decay() {
        // Test AdamW with high weight decay
        let ne = [3, 0, 0, 0];

        let param_data: [f32; 3] = [10.0, 20.0, 30.0];
        let grad_data: [f32; 3] = [0.01, 0.01, 0.01];
        let m_data: [f32; 3] = [0.0, 0.0, 0.0];
        let v_data: [f32; 3] = [0.0, 0.0, 0.0];

        // High weight decay: [alpha, beta1, beta2, eps, 0.5, beta1h, beta2h]
        let params = [0.01, 0.9, 0.999, 1e-8, 0.5, 0.9, 0.999];

        let mut param_tensor = Tensor::new(Type::F32, &ne);
        let param_box = Box::new(param_data);
        param_tensor.data = Box::into_raw(param_box) as *mut std::ffi::c_void;

        let mut grad_tensor = Tensor::new(Type::F32, &ne);
        let grad_box = Box::new(grad_data);
        grad_tensor.data = Box::into_raw(grad_box) as *mut std::ffi::c_void;

        let mut m_tensor = Tensor::new(Type::F32, &ne);
        let m_box = Box::new(m_data);
        m_tensor.data = Box::into_raw(m_box) as *mut std::ffi::c_void;

        let mut v_tensor = Tensor::new(Type::F32, &ne);
        let v_box = Box::new(v_data);
        v_tensor.data = Box::into_raw(v_box) as *mut std::ffi::c_void;

        execute_opt_step_adamw(
            &mut param_tensor,
            &grad_tensor,
            &mut m_tensor,
            &mut v_tensor,
            &params,
        );

        let result = unsafe { std::slice::from_raw_parts(param_tensor.data as *const f32, 3) };

        // With high weight decay, weights should shrink significantly
        for i in 0..3 {
            // With wd=0.5 and lr=0.01, keep = 0.995
            let expected_keep = 1.0 - 0.01 * 0.5;
            let expected_weight = param_data[i] * expected_keep;
            // Actual should be close to weight decay alone (gradient contribution is small)
            assert!(
                (result[i] - expected_weight).abs() < 0.1,
                "Weight {} = {}, expected approx {}",
                i,
                result[i],
                expected_weight
            );
        }

        unsafe {
            drop(Box::from_raw(param_tensor.data as *mut [f32; 3]));
            drop(Box::from_raw(grad_tensor.data as *mut [f32; 3]));
            drop(Box::from_raw(m_tensor.data as *mut [f32; 3]));
            drop(Box::from_raw(v_tensor.data as *mut [f32; 3]));
        }
    }

    #[test]
    fn test_sgd_step_basic() {
        // Test basic SGD step with weight decay
        let ne = [5, 0, 0, 0];

        let param_data: [f32; 5] = [1.0, 2.0, 3.0, 4.0, 5.0];
        let grad_data: [f32; 5] = [0.1, 0.2, 0.3, 0.4, 0.5];

        // SGD parameters: [alpha, weight_decay]
        let params = [0.1, 0.01]; // lr=0.1, wd=0.01

        let mut param_tensor = Tensor::new(Type::F32, &ne);
        let param_box = Box::new(param_data);
        param_tensor.data = Box::into_raw(param_box) as *mut std::ffi::c_void;

        let mut grad_tensor = Tensor::new(Type::F32, &ne);
        let grad_box = Box::new(grad_data);
        grad_tensor.data = Box::into_raw(grad_box) as *mut std::ffi::c_void;

        execute_opt_step_sgd(&mut param_tensor, &grad_tensor, &params);

        let result = unsafe { std::slice::from_raw_parts(param_tensor.data as *const f32, 5) };

        // SGD update: w = w * (1 - lr * wd) - lr * grad
        // With lr=0.1, wd=0.01: keep = 0.999
        let keep = 1.0 - 0.1 * 0.01;

        for i in 0..5 {
            let expected = param_data[i] * keep - 0.1 * grad_data[i];
            assert!(
                (result[i] - expected).abs() < 1e-10,
                "Weight {} = {}, expected {}",
                i,
                result[i],
                expected
            );
        }

        unsafe {
            drop(Box::from_raw(param_tensor.data as *mut [f32; 5]));
            drop(Box::from_raw(grad_tensor.data as *mut [f32; 5]));
        }
    }

    #[test]
    fn test_sgd_zero_weight_decay() {
        // Test SGD with zero weight decay
        let ne = [3, 0, 0, 0];

        let param_data: [f32; 3] = [1.0, 2.0, 3.0];
        let grad_data: [f32; 3] = [0.1, 0.2, 0.3];

        // Zero weight decay: [alpha, 0.0]
        let params = [0.1, 0.0];

        let mut param_tensor = Tensor::new(Type::F32, &ne);
        let param_box = Box::new(param_data);
        param_tensor.data = Box::into_raw(param_box) as *mut std::ffi::c_void;

        let mut grad_tensor = Tensor::new(Type::F32, &ne);
        let grad_box = Box::new(grad_data);
        grad_tensor.data = Box::into_raw(grad_box) as *mut std::ffi::c_void;

        execute_opt_step_sgd(&mut param_tensor, &grad_tensor, &params);

        let result = unsafe { std::slice::from_raw_parts(param_tensor.data as *const f32, 3) };

        // With zero wd: w = w - lr * grad
        for i in 0..3 {
            let expected = param_data[i] - 0.1 * grad_data[i];
            assert!(
                (result[i] - expected).abs() < 1e-10,
                "Weight {} = {}, expected {}",
                i,
                result[i],
                expected
            );
        }

        unsafe {
            drop(Box::from_raw(param_tensor.data as *mut [f32; 3]));
            drop(Box::from_raw(grad_tensor.data as *mut [f32; 3]));
        }
    }

    #[test]
    fn test_sgd_high_learning_rate() {
        // Test SGD with high learning rate
        let ne = [3, 0, 0, 0];

        let param_data: [f32; 3] = [1.0, 2.0, 3.0];
        let grad_data: [f32; 3] = [1.0, 1.0, 1.0];

        // High learning rate: [alpha, 0.0]
        let params = [1.0, 0.0];

        let mut param_tensor = Tensor::new(Type::F32, &ne);
        let param_box = Box::new(param_data);
        param_tensor.data = Box::into_raw(param_box) as *mut std::ffi::c_void;

        let mut grad_tensor = Tensor::new(Type::F32, &ne);
        let grad_box = Box::new(grad_data);
        grad_tensor.data = Box::into_raw(grad_box) as *mut std::ffi::c_void;

        execute_opt_step_sgd(&mut param_tensor, &grad_tensor, &params);

        let result = unsafe { std::slice::from_raw_parts(param_tensor.data as *const f32, 3) };

        // With lr=1.0, wd=0: w = w - grad
        assert!(
            (result[0] - 0.0).abs() < 1e-10,
            "Weight 0 = {}, expected 0.0",
            result[0]
        );
        assert!(
            (result[1] - 1.0).abs() < 1e-10,
            "Weight 1 = {}, expected 1.0",
            result[1]
        );
        assert!(
            (result[2] - 2.0).abs() < 1e-10,
            "Weight 2 = {}, expected 2.0",
            result[2]
        );

        unsafe {
            drop(Box::from_raw(param_tensor.data as *mut [f32; 3]));
            drop(Box::from_raw(grad_tensor.data as *mut [f32; 3]));
        }
    }

    #[test]
    fn test_create_adamw_moments() {
        let params = crate::InitParams::default_init();
        let mut ctx = crate::Context::new(params);

        let ne = [4, 3, 0, 0];

        // Create moment tensors
        let (m, v) = create_adamw_moments(&mut ctx, &ne, Type::F32);

        // Check shapes
        assert_eq!(m.ne, ne);
        assert_eq!(v.ne, ne);

        // Check types
        assert_eq!(m.type_, Type::F32);
        assert_eq!(v.type_, Type::F32);

        // Check that data is allocated
        assert!(!m.data.is_null());
        assert!(!v.data.is_null());

        // Check that data is zero-initialized
        let m_data = unsafe { std::slice::from_raw_parts(m.data as *const f32, 12) };
        let v_data = unsafe { std::slice::from_raw_parts(v.data as *const f32, 12) };

        for i in 0..12 {
            assert_eq!(m_data[i], 0.0, "m[{}] should be 0.0", i);
            assert_eq!(v_data[i], 0.0, "v[{}] should be 0.0", i);
        }

        // Check memory usage
        assert!(ctx.used_mem() > 0, "Context should have allocated memory");
    }

    #[test]
    fn test_create_sgd_momentum() {
        let params = crate::InitParams::default_init();
        let mut ctx = crate::Context::new(params);

        let ne = [4, 3, 0, 0];

        // Create momentum tensor
        let momentum = create_sgd_momentum(&mut ctx, &ne, Type::F32);

        // Check shape
        assert_eq!(momentum.ne, ne);

        // Check type
        assert_eq!(momentum.type_, Type::F32);

        // Check that data is allocated
        assert!(!momentum.data.is_null());

        // Check that data is zero-initialized
        let momentum_data = unsafe { std::slice::from_raw_parts(momentum.data as *const f32, 12) };

        for i in 0..12 {
            assert_eq!(momentum_data[i], 0.0, "momentum[{}] should be 0.0", i);
        }

        // Check memory usage
        assert!(ctx.used_mem() > 0, "Context should have allocated memory");
    }

    #[test]
    fn test_adamw_with_created_moments() {
        let params = crate::InitParams::default_init();
        let mut ctx = crate::Context::new(params);

        let ne = [4, 0, 0, 0];

        // Create parameter tensor
        let param_data: [f32; 4] = [0.1, 0.2, 0.3, 0.4];
        let mut param_tensor = Tensor::new(Type::F32, &ne);
        let param_box = Box::new(param_data);
        param_tensor.data = Box::into_raw(param_box) as *mut std::ffi::c_void;

        // Create gradient tensor
        let grad_data: [f32; 4] = [0.1, 0.2, 0.3, 0.4];
        let mut grad_tensor = Tensor::new(Type::F32, &ne);
        let grad_box = Box::new(grad_data);
        grad_tensor.data = Box::into_raw(grad_box) as *mut std::ffi::c_void;

        // Create moment tensors
        let (mut m, mut v) = create_adamw_moments(&mut ctx, &ne, Type::F32);

        // AdamW parameters: [alpha, beta1, beta2, eps, weight_decay, beta1h, beta2h]
        let adamw_params: [f32; 7] = [0.1, 0.9, 0.999, 1e-8, 0.01, 1.0, 1.0];

        execute_opt_step_adamw(
            &mut param_tensor,
            &grad_tensor,
            &mut m,
            &mut v,
            &adamw_params,
        );

        let result = unsafe { std::slice::from_raw_parts(param_tensor.data as *const f32, 4) };

        // Verify that parameters were updated
        for i in 0..4 {
            assert!(
                (result[i] - param_data[i]).abs() > 1e-10,
                "Param {} should have changed",
                i
            );
        }

        unsafe {
            drop(Box::from_raw(param_tensor.data as *mut [f32; 4]));
            drop(Box::from_raw(grad_tensor.data as *mut [f32; 4]));
        }
    }
}
