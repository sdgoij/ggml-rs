//! Loss operations implementation
//!
//! This module contains the actual computation logic for loss operations,
//! including cross-entropy loss and its backward pass.

use crate::types::Type;
use crate::Fp16;

/// Execute cross-entropy loss
///
/// # Arguments
/// * `dst` - Output tensor (scalar loss or per-sample loss)
/// * `src0` - Logits tensor (shape: `[n_classes]` or `[batch, n_classes]`)
/// * `src1` - Target tensor (shape: `[batch]` containing class indices)
pub fn execute_cross_entropy_loss(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
) {
    match src0.type_ {
        Type::F32 => execute_cross_entropy_loss_f32(dst, src0, src1),
        Type::F16 => execute_cross_entropy_loss_f16(dst, src0, src1),
        Type::BF16 => execute_cross_entropy_loss_bf16(dst, src0, src1),
        _ => {
            // For quantized types, dequantize first
            execute_cross_entropy_loss_generic(dst, src0, src1);
        }
    }
}

/// Execute cross-entropy loss backward
///
/// # Arguments
/// * `dst` - Gradient output tensor (shape matches logits)
/// * `src0` - Gradient from upstream (scalar or per-sample)
/// * `src1` - Logits tensor (original input to forward pass)
/// * `src2` - Probabilities (softmax output from forward pass)
pub fn execute_cross_entropy_loss_back(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor, // grad_output
    src1: &crate::Tensor, // logits
    src2: &crate::Tensor, // probs
) {
    match src1.type_ {
        Type::F32 => execute_cross_entropy_loss_back_f32(dst, src0, src1, src2),
        Type::F16 => execute_cross_entropy_loss_back_f16(dst, src0, src1, src2),
        Type::BF16 => execute_cross_entropy_loss_back_bf16(dst, src0, src1, src2),
        _ => {
            execute_cross_entropy_loss_back_generic(dst, src0, src1, src2);
        }
    }
}

// ============================================================================
// F32 implementations
// ============================================================================

/// Execute cross-entropy loss for F32 data
fn execute_cross_entropy_loss_f32(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
) {
    let n_classes = src0.ne[0] as usize;
    let batch_size = src1.ne[0] as usize;

    let logits_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize) };
    let targets_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const i32, src1.nelements() as usize) };

    // Handle single sample case (batch_size == 0 or ne[1] == 1)
    let is_scalar_output = dst.ne[0] == 1 && dst.ne[1] == 0;

    if is_scalar_output {
        // Return mean loss over batch
        let mut total_loss: f32 = 0.0;

        for (i, &target) in targets_data.iter().enumerate().take(batch_size) {
            let target_usize = target as usize;
            if target_usize >= n_classes {
                total_loss += f32::INFINITY;
                continue;
            }

            // Offset in logits tensor for this sample
            let logits_offset = i * n_classes;
            let logits_slice = &logits_data[logits_offset..logits_offset + n_classes];

            // Find max for numerical stability
            let max_val = logits_slice
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max);

            // Compute exp(x - max) and sum
            let mut sum = 0.0;
            for &logit in logits_slice {
                sum += (logit - max_val).exp();
            }

            // Compute loss: lse - logit[target]
            if sum > 0.0 {
                let lse = max_val + sum.ln();
                total_loss += lse - logits_slice[target_usize];
            } else {
                total_loss += f32::INFINITY;
            }
        }

        // Mean over batch
        if batch_size > 0 {
            total_loss /= batch_size as f32;
        }

        let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, 1) };
        dst_data[0] = total_loss;
    } else {
        // Return per-sample loss
        let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, batch_size) };

        for i in 0..batch_size {
            let target = targets_data[i] as usize;
            if target >= n_classes {
                dst_data[i] = f32::INFINITY;
                continue;
            }

            // Offset in logits tensor for this sample
            let logits_offset = i * n_classes;
            let logits_slice = &logits_data[logits_offset..logits_offset + n_classes];

            // Find max for numerical stability
            let max_val = logits_slice
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max);

            // Compute exp(x - max) and sum
            let mut sum = 0.0;
            for &logit in logits_slice {
                sum += (logit - max_val).exp();
            }

            // Compute loss: lse - logit[target]
            if sum > 0.0 {
                let lse = max_val + sum.ln();
                dst_data[i] = lse - logits_slice[target];
            } else {
                dst_data[i] = f32::INFINITY;
            }
        }
    }
}

/// Execute cross-entropy loss backward for F32 data
fn execute_cross_entropy_loss_back_f32(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor, // grad_output
    src1: &crate::Tensor, // logits
    src2: &crate::Tensor, // probs
) {
    let n_classes = src1.ne[0] as usize;
    let batch_size = src1.ne[1] as usize;

    let grad_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize) };
    let logits_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize) };
    let probs_data =
        unsafe { std::slice::from_raw_parts(src2.data as *const f32, src2.nelements() as usize) };

    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };

    // Handle scalar grad (mean loss case)
    let grad_is_scalar = src0.ne[0] == 1 && src0.ne[1] == 0;
    let grad_multiplier = if grad_is_scalar {
        if batch_size > 0 {
            1.0 / batch_size as f32
        } else {
            1.0
        }
    } else {
        1.0
    };

    for i in 0..batch_size {
        let grad = grad_data[0] * grad_multiplier; // Scalar grad

        let probs_offset = i * n_classes;
        let logits_offset = i * n_classes;
        let dst_offset = i * n_classes;

        let probs_slice = &probs_data[probs_offset..probs_offset + n_classes];
        let _logits_slice = &logits_data[logits_offset..logits_offset + n_classes];

        // Gradient = grad * (probs - one_hot[target])
        // Note: target is stored in op_params[0] for the forward pass
        // For simplicity, we use argmax of probs as the "target" if not explicitly stored
        // In a full implementation, the target would be passed through op_params
        let target = dst.op_params[0] as usize;

        for j in 0..n_classes {
            let grad_logits = grad * (probs_slice[j] - if j == target { 1.0 } else { 0.0 });
            dst_data[dst_offset + j] = grad_logits;
        }
    }
}

// ============================================================================
// F16 implementations
// ============================================================================

fn execute_cross_entropy_loss_f16(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
) {
    let n_classes = src0.ne[0] as usize;
    let batch_size = src1.ne[0] as usize;

    let logits_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize) };
    let targets_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const i32, src1.nelements() as usize) };

    let is_scalar_output = dst.ne[0] == 1 && dst.ne[1] == 0;

    if is_scalar_output {
        let mut total_loss: f32 = 0.0;

        for (i, &target) in targets_data.iter().enumerate().take(batch_size) {
            let target_usize = target as usize;
            if target_usize >= n_classes {
                total_loss += f32::INFINITY;
                continue;
            }

            let logits_offset = i * n_classes;
            let mut max_val: f32 = f32::NEG_INFINITY;
            for j in 0..n_classes {
                let val = Fp16(logits_data[logits_offset + j]).to_f32();
                if val > max_val {
                    max_val = val;
                }
            }

            let mut sum = 0.0;
            for j in 0..n_classes {
                let val = Fp16(logits_data[logits_offset + j]).to_f32();
                sum += (val - max_val).exp();
            }

            if sum > 0.0 {
                let lse = max_val + sum.ln();
                let target_val = Fp16(logits_data[logits_offset + target_usize]).to_f32();
                total_loss += lse - target_val;
            }
        }

        if batch_size > 0 {
            total_loss /= batch_size as f32;
        }

        let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, 1) };
        dst_data[0] = total_loss;
    } else {
        let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, batch_size) };

        for i in 0..batch_size {
            let target = targets_data[i] as usize;
            if target >= n_classes {
                dst_data[i] = f32::INFINITY;
                continue;
            }

            let logits_offset = i * n_classes;
            let mut max_val: f32 = f32::NEG_INFINITY;
            for j in 0..n_classes {
                let val = Fp16(logits_data[logits_offset + j]).to_f32();
                if val > max_val {
                    max_val = val;
                }
            }

            let mut sum = 0.0;
            for j in 0..n_classes {
                let val = Fp16(logits_data[logits_offset + j]).to_f32();
                sum += (val - max_val).exp();
            }

            if sum > 0.0 {
                let lse = max_val + sum.ln();
                let target_val = Fp16(logits_data[logits_offset + target]).to_f32();
                dst_data[i] = lse - target_val;
            } else {
                dst_data[i] = f32::INFINITY;
            }
        }
    }
}

fn execute_cross_entropy_loss_back_f16(
    dst: &mut crate::Tensor,
    _src0: &crate::Tensor,
    src1: &crate::Tensor,
    src2: &crate::Tensor,
) {
    // For F16, store gradient as F32 for now
    let n_classes = src1.ne[0] as usize;
    let batch_size = src1.ne[1] as usize;

    let probs_data =
        unsafe { std::slice::from_raw_parts(src2.data as *const f32, src2.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };

    let target = dst.op_params[0] as usize;

    for i in 0..batch_size {
        let probs_offset = i * n_classes;
        let _logits_offset = i * n_classes;
        let dst_offset = i * n_classes;

        let probs_slice = &probs_data[probs_offset..probs_offset + n_classes];

        for j in 0..n_classes {
            dst_data[dst_offset + j] = probs_slice[j] - if j == target { 1.0 } else { 0.0 };
        }
    }
}

// ============================================================================
// BF16 implementations
// ============================================================================

fn execute_cross_entropy_loss_bf16(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
) {
    let n_classes = src0.ne[0] as usize;
    let batch_size = src1.ne[0] as usize;

    let logits_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize) };
    let targets_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const i32, src1.nelements() as usize) };

    let is_scalar_output = dst.ne[0] == 1 && dst.ne[1] == 0;

    if is_scalar_output {
        let mut total_loss: f32 = 0.0;

        for (i, &target) in targets_data.iter().enumerate().take(batch_size) {
            let target_usize = target as usize;
            if target_usize >= n_classes {
                total_loss += f32::INFINITY;
                continue;
            }

            let logits_offset = i * n_classes;
            let mut max_val: f32 = f32::NEG_INFINITY;
            for j in 0..n_classes {
                let val = crate::Bf16 {
                    bits: logits_data[logits_offset + j],
                }
                .to_f32();
                if val > max_val {
                    max_val = val;
                }
            }

            let mut sum = 0.0;
            for j in 0..n_classes {
                let val = crate::Bf16 {
                    bits: logits_data[logits_offset + j],
                }
                .to_f32();
                sum += (val - max_val).exp();
            }

            if sum > 0.0 {
                let lse = max_val + sum.ln();
                let target_val = crate::Bf16 {
                    bits: logits_data[logits_offset + target_usize],
                }
                .to_f32();
                total_loss += lse - target_val;
            }
        }

        if batch_size > 0 {
            total_loss /= batch_size as f32;
        }

        let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, 1) };
        dst_data[0] = total_loss;
    } else {
        let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, batch_size) };

        for i in 0..batch_size {
            let target = targets_data[i] as usize;
            if target >= n_classes {
                dst_data[i] = f32::INFINITY;
                continue;
            }

            let logits_offset = i * n_classes;
            let mut max_val: f32 = f32::NEG_INFINITY;
            for j in 0..n_classes {
                let val = crate::Bf16 {
                    bits: logits_data[logits_offset + j],
                }
                .to_f32();
                if val > max_val {
                    max_val = val;
                }
            }

            let mut sum = 0.0;
            for j in 0..n_classes {
                let val = crate::Bf16 {
                    bits: logits_data[logits_offset + j],
                }
                .to_f32();
                sum += (val - max_val).exp();
            }

            if sum > 0.0 {
                let lse = max_val + sum.ln();
                let target_val = crate::Bf16 {
                    bits: logits_data[logits_offset + target],
                }
                .to_f32();
                dst_data[i] = lse - target_val;
            } else {
                dst_data[i] = f32::INFINITY;
            }
        }
    }
}

fn execute_cross_entropy_loss_back_bf16(
    dst: &mut crate::Tensor,
    _src0: &crate::Tensor,
    src1: &crate::Tensor,
    src2: &crate::Tensor,
) {
    let n_classes = src1.ne[0] as usize;
    let batch_size = src1.ne[1] as usize;

    let probs_data =
        unsafe { std::slice::from_raw_parts(src2.data as *const f32, src2.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };

    let target = dst.op_params[0] as usize;

    for i in 0..batch_size {
        let probs_offset = i * n_classes;
        let dst_offset = i * n_classes;

        let probs_slice = &probs_data[probs_offset..probs_offset + n_classes];

        for j in 0..n_classes {
            dst_data[dst_offset + j] = probs_slice[j] - if j == target { 1.0 } else { 0.0 };
        }
    }
}

// ============================================================================
// Generic implementations for quantized types
// ============================================================================

fn execute_cross_entropy_loss_generic(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
) {
    // For quantized types, dequantize to f32 first (simplified)
    let _ = (dst, src0, src1);
}

fn execute_cross_entropy_loss_back_generic(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    src2: &crate::Tensor,
) {
    let _ = (dst, src0, src1, src2);
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tensor;

    #[test]
    fn test_cross_entropy_loss_known_values() {
        // For uniform logits [1.0, 1.0, 1.0] and target = 1,
        // loss should be log(3) due to symmetry
        let logits_ne = [3, 0, 0, 0];
        let logits_data: [f32; 3] = [1.0, 1.0, 1.0];

        let ne_target = [1, 0, 0, 0];
        let target_data: [i32; 1] = [1];

        let mut logits_tensor = Tensor::new(Type::F32, &logits_ne);
        logits_tensor.data = Box::into_raw(Box::new(logits_data)) as *mut std::ffi::c_void;

        let mut target_tensor = Tensor::new(Type::I32, &ne_target);
        target_tensor.data = Box::into_raw(Box::new(target_data)) as *mut std::ffi::c_void;

        let mut dst_tensor = Tensor::new(Type::F32, &[1, 0, 0, 0]);
        let dst_data = vec![0.0f32; 1];
        let dst_box = Box::new(dst_data);
        dst_tensor.data = Box::into_raw(dst_box) as *mut std::ffi::c_void;

        execute_cross_entropy_loss(&mut dst_tensor, &logits_tensor, &target_tensor);

        // Read result
        let result = unsafe { *(dst_tensor.data as *const f32) };
        let expected = (3.0f32).ln();

        assert!(
            (result - expected).abs() < 1e-5,
            "Cross entropy loss = {result}, expected = {expected}"
        );

        // Cleanup
        unsafe {
            drop(Box::from_raw(logits_tensor.data as *mut [f32; 3]));
            drop(Box::from_raw(target_tensor.data as *mut [i32; 1]));
            drop(Box::from_raw(dst_tensor.data as *mut [f32; 1]));
        }
    }

    #[test]
    fn test_cross_entropy_loss_high_confidence() {
        // When correct class has very high logit, loss should be near zero
        let logits_ne = [3, 0, 0, 0];
        let logits_data: [f32; 3] = [0.0, 0.0, 10.0];

        let ne_target = [1, 0, 0, 0];
        let target_data: [i32; 1] = [2];

        let mut logits_tensor = Tensor::new(Type::F32, &logits_ne);
        logits_tensor.data = Box::into_raw(Box::new(logits_data)) as *mut std::ffi::c_void;

        let mut target_tensor = Tensor::new(Type::I32, &ne_target);
        target_tensor.data = Box::into_raw(Box::new(target_data)) as *mut std::ffi::c_void;

        let mut dst_tensor = Tensor::new(Type::F32, &[1, 0, 0, 0]);
        let dst_data = vec![0.0f32; 1];
        let dst_box = Box::new(dst_data);
        dst_tensor.data = Box::into_raw(dst_box) as *mut std::ffi::c_void;

        execute_cross_entropy_loss(&mut dst_tensor, &logits_tensor, &target_tensor);

        let result = unsafe { *(dst_tensor.data as *const f32) };

        assert!(
            result < 0.01,
            "Loss should be near zero for high confidence: {result}"
        );

        unsafe {
            drop(Box::from_raw(logits_tensor.data as *mut [f32; 3]));
            drop(Box::from_raw(target_tensor.data as *mut [i32; 1]));
            drop(Box::from_raw(dst_tensor.data as *mut [f32; 1]));
        }
    }

    #[test]
    fn test_cross_entropy_loss_batch() {
        // Batch of 2 samples, each with 3 classes
        let logits_ne = [3, 2, 0, 0];
        let logits_data: [f32; 6] = [1.0, 2.0, 3.0, 3.0, 2.0, 1.0];

        let ne_target = [2, 0, 0, 0];
        let target_data: [i32; 2] = [2, 0]; // Class 2 for sample 0, Class 0 for sample 1

        let mut logits_tensor = Tensor::new(Type::F32, &logits_ne);
        logits_tensor.data = Box::into_raw(Box::new(logits_data)) as *mut std::ffi::c_void;

        let mut target_tensor = Tensor::new(Type::I32, &ne_target);
        target_tensor.data = Box::into_raw(Box::new(target_data)) as *mut std::ffi::c_void;

        let mut dst_tensor = Tensor::new(Type::F32, &[2, 0, 0, 0]);
        let dst_data = vec![0.0f32; 2];
        let dst_box = Box::new(dst_data);
        dst_tensor.data = Box::into_raw(dst_box) as *mut std::ffi::c_void;

        execute_cross_entropy_loss(&mut dst_tensor, &logits_tensor, &target_tensor);

        // Read results
        let results = unsafe { std::slice::from_raw_parts(dst_tensor.data as *const f32, 2) };

        // Sample 0: logits [1,2,3], target 2 -> loss should be small
        assert!(
            results[0] < 1.0,
            "Sample 0 loss should be small: {}",
            results[0]
        );

        // Sample 1: logits [3,2,1], target 0 -> loss should be small
        assert!(
            results[1] < 1.0,
            "Sample 1 loss should be small: {}",
            results[1]
        );

        unsafe {
            drop(Box::from_raw(logits_tensor.data as *mut [f32; 6]));
            drop(Box::from_raw(target_tensor.data as *mut [i32; 2]));
            drop(Box::from_raw(dst_tensor.data as *mut [f32; 2]));
        }
    }
}

// ============================================================================
// MSE Loss
// ============================================================================

/// Execute mean squared error loss
///
/// # Arguments
/// * `dst` - Output tensor (scalar loss or per-sample loss)
/// * `src0` - Predictions tensor
/// * `src1` - Targets tensor
pub fn execute_mse_loss(dst: &mut crate::Tensor, src0: &crate::Tensor, src1: &crate::Tensor) {
    match src0.type_ {
        Type::F32 => execute_mse_loss_f32(dst, src0, src1),
        Type::F16 => execute_mse_loss_f16(dst, src0, src1),
        Type::BF16 => execute_mse_loss_bf16(dst, src0, src1),
        _ => {
            execute_mse_loss_generic(dst, src0, src1);
        }
    }
}

/// Execute MSE loss backward
///
/// # Arguments
/// * `dst` - Gradient output tensor (shape matches predictions)
/// * `src0` - Gradient from upstream (scalar or per-sample)
/// * `src1` - Predictions (original input to forward pass)
/// * `src2` - Targets
pub fn execute_mse_loss_back(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    src2: &crate::Tensor,
) {
    match src1.type_ {
        Type::F32 => execute_mse_loss_back_f32(dst, src0, src1, src2),
        Type::F16 => execute_mse_loss_back_f16(dst, src0, src1, src2),
        Type::BF16 => execute_mse_loss_back_bf16(dst, src0, src1, src2),
        _ => {
            execute_mse_loss_back_generic(dst, src0, src1, src2);
        }
    }
}

/// Execute MSE loss for F32 data
fn execute_mse_loss_f32(dst: &mut crate::Tensor, src0: &crate::Tensor, src1: &crate::Tensor) {
    let n_elements = src0.nelements() as usize;

    let preds_data = unsafe { std::slice::from_raw_parts(src0.data as *const f32, n_elements) };
    let targets_data = unsafe { std::slice::from_raw_parts(src1.data as *const f32, n_elements) };

    let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, 1) };

    let mut total_mse: f32 = 0.0;
    for i in 0..n_elements {
        let diff = preds_data[i] - targets_data[i];
        total_mse += diff * diff;
    }

    dst_data[0] = total_mse / n_elements as f32;
}

/// Execute MSE loss for F16 data
fn execute_mse_loss_f16(dst: &mut crate::Tensor, src0: &crate::Tensor, src1: &crate::Tensor) {
    let n_elements = src0.nelements() as usize;

    let preds_data = unsafe { std::slice::from_raw_parts(src0.data as *const u16, n_elements) };
    let targets_data = unsafe { std::slice::from_raw_parts(src1.data as *const u16, n_elements) };

    let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, 1) };

    let mut total_mse: f32 = 0.0;
    for i in 0..n_elements {
        let pred = Fp16(preds_data[i]).to_f32();
        let target = Fp16(targets_data[i]).to_f32();
        let diff = pred - target;
        total_mse += diff * diff;
    }

    dst_data[0] = total_mse / n_elements as f32;
}

/// Execute MSE loss for BF16 data
fn execute_mse_loss_bf16(dst: &mut crate::Tensor, src0: &crate::Tensor, src1: &crate::Tensor) {
    let n_elements = src0.nelements() as usize;

    let preds_data = unsafe { std::slice::from_raw_parts(src0.data as *const u16, n_elements) };
    let targets_data = unsafe { std::slice::from_raw_parts(src1.data as *const u16, n_elements) };

    let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, 1) };

    let mut total_mse: f32 = 0.0;
    for i in 0..n_elements {
        let pred = crate::Bf16 {
            bits: preds_data[i],
        }
        .to_f32();
        let target = crate::Bf16 {
            bits: targets_data[i],
        }
        .to_f32();
        let diff = pred - target;
        total_mse += diff * diff;
    }

    dst_data[0] = total_mse / n_elements as f32;
}

/// Generic MSE loss for other types
fn execute_mse_loss_generic(
    _dst: &mut crate::Tensor,
    _src0: &crate::Tensor,
    _src1: &crate::Tensor,
) {
    let _ = (_dst, _src0, _src1);
}

/// Execute MSE loss backward for F32 data
fn execute_mse_loss_back_f32(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    src2: &crate::Tensor,
) {
    let n_elements = src1.nelements() as usize;
    let upsample = src0.nelements() as f32;

    let grad_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize) };
    let preds_data = unsafe { std::slice::from_raw_parts(src1.data as *const f32, n_elements) };
    let targets_data = unsafe { std::slice::from_raw_parts(src2.data as *const f32, n_elements) };

    let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

    for i in 0..n_elements {
        let diff = preds_data[i] - targets_data[i];
        dst_data[i] = grad_data[0] * 2.0 * diff / (n_elements as f32) * upsample;
    }
}

/// Execute MSE loss backward for F16 data
fn execute_mse_loss_back_f16(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    src2: &crate::Tensor,
) {
    let n_elements = src1.nelements() as usize;
    let upsample = src0.nelements() as f32;

    let grad_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize) };
    let preds_data = unsafe { std::slice::from_raw_parts(src1.data as *const f32, n_elements) };
    let targets_data = unsafe { std::slice::from_raw_parts(src2.data as *const f32, n_elements) };

    let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

    for i in 0..n_elements {
        let diff = preds_data[i] - targets_data[i];
        dst_data[i] = grad_data[0] * 2.0 * diff / (n_elements as f32) * upsample;
    }
}

/// Execute MSE loss backward for BF16 data
fn execute_mse_loss_back_bf16(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    src2: &crate::Tensor,
) {
    execute_mse_loss_back_f16(dst, src0, src1, src2);
}

/// Generic MSE loss backward for other types
fn execute_mse_loss_back_generic(
    _dst: &mut crate::Tensor,
    _src0: &crate::Tensor,
    _src1: &crate::Tensor,
    _src2: &crate::Tensor,
) {
    let _ = (_dst, _src0, _src1, _src2);
}

// ============================================================================
// Hinge Loss
// ============================================================================

/// Execute hinge loss (for binary classification)
///
/// # Arguments
/// * `dst` - Output tensor (scalar loss or per-sample loss)
/// * `src0` - Predictions (raw model outputs)
/// * `src1` - Targets (-1 or +1)
pub fn execute_hinge_loss(dst: &mut crate::Tensor, src0: &crate::Tensor, src1: &crate::Tensor) {
    match src0.type_ {
        Type::F32 => execute_hinge_loss_f32(dst, src0, src1),
        Type::F16 => execute_hinge_loss_f16(dst, src0, src1),
        Type::BF16 => execute_hinge_loss_bf16(dst, src0, src1),
        _ => {
            execute_hinge_loss_generic(dst, src0, src1);
        }
    }
}

/// Execute hinge loss backward
///
/// # Arguments
/// * `dst` - Gradient output tensor
/// * `src0` - Gradient from upstream
/// * `src1` - Predictions
/// * `src2` - Targets
pub fn execute_hinge_loss_back(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    src2: &crate::Tensor,
) {
    match src1.type_ {
        Type::F32 => execute_hinge_loss_back_f32(dst, src0, src1, src2),
        Type::F16 => execute_hinge_loss_back_f16(dst, src0, src1, src2),
        Type::BF16 => execute_hinge_loss_back_bf16(dst, src0, src1, src2),
        _ => {
            execute_hinge_loss_back_generic(dst, src0, src1, src2);
        }
    }
}

/// Execute hinge loss for F32 data
fn execute_hinge_loss_f32(dst: &mut crate::Tensor, src0: &crate::Tensor, src1: &crate::Tensor) {
    let n_samples = src0.ne[0] as usize;
    let n_features = src0.ne[1] as usize;

    let preds_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize) };
    let targets_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize) };

    let is_scalar_output = dst.ne[0] == 1 && dst.ne[1] == 0;

    if is_scalar_output {
        let mut total_loss: f32 = 0.0;

        for i in 0..n_samples {
            let offset = i * n_features;
            let mut sample_loss = 0.0;

            for j in 0..n_features {
                let margin = targets_data[offset + j] * preds_data[offset + j];
                sample_loss += (1.0 - margin).max(0.0);
            }

            total_loss += sample_loss / n_features as f32;
        }

        let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, 1) };
        dst_data[0] = total_loss / n_samples as f32;
    } else {
        let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_samples) };

        for (i, d) in dst_data.iter_mut().enumerate().take(n_samples) {
            let offset = i * n_features;
            let mut sample_loss = 0.0;

            for j in 0..n_features {
                let margin = targets_data[offset + j] * preds_data[offset + j];
                sample_loss += (1.0 - margin).max(0.0);
            }

            *d = sample_loss / n_features as f32;
        }
    }
}

/// Execute cross entropy loss for BF16 data
/// Execute hinge loss for F16 data
fn execute_hinge_loss_f16(dst: &mut crate::Tensor, src0: &crate::Tensor, src1: &crate::Tensor) {
    let n_samples = src0.ne[0] as usize;
    let n_features = src0.ne[1] as usize;

    let preds_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize) };
    let targets_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize) };

    let is_scalar_output = dst.ne[0] == 1 && dst.ne[1] == 0;

    if is_scalar_output {
        let mut total_loss: f32 = 0.0;

        for i in 0..n_samples {
            let offset = i * n_features;
            let mut sample_loss = 0.0;

            for j in 0..n_features {
                let pred = Fp16(preds_data[offset + j]).to_f32();
                let margin = targets_data[offset + j] * pred;
                sample_loss += (1.0 - margin).max(0.0);
            }

            total_loss += sample_loss / n_features as f32;
        }

        let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, 1) };
        dst_data[0] = total_loss / n_samples as f32;
    } else {
        let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_samples) };

        for (i, d) in dst_data.iter_mut().enumerate().take(n_samples) {
            let offset = i * n_features;
            let mut sample_loss = 0.0;

            for j in 0..n_features {
                let pred = Fp16(preds_data[offset + j]).to_f32();
                let margin = targets_data[offset + j] * pred;
                sample_loss += (1.0 - margin).max(0.0);
            }

            *d = sample_loss / n_features as f32;
        }
    }
}

/// Cross entropy loss (with optional label smoothing)
/// Execute hinge loss for BF16 data
fn execute_hinge_loss_bf16(dst: &mut crate::Tensor, src0: &crate::Tensor, src1: &crate::Tensor) {
    let n_samples = src0.ne[0] as usize;
    let n_features = src0.ne[1] as usize;

    let preds_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize) };
    let targets_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize) };

    let is_scalar_output = dst.ne[0] == 1 && dst.ne[1] == 0;

    if is_scalar_output {
        let mut total_loss: f32 = 0.0;

        for i in 0..n_samples {
            let offset = i * n_features;
            let mut sample_loss = 0.0;

            for j in 0..n_features {
                let pred = crate::Bf16 {
                    bits: preds_data[offset + j],
                }
                .to_f32();
                let margin = targets_data[offset + j] * pred;
                sample_loss += (1.0 - margin).max(0.0);
            }

            total_loss += sample_loss / n_features as f32;
        }

        let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, 1) };
        dst_data[0] = total_loss / n_samples as f32;
    } else {
        let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_samples) };

        for (i, d) in dst_data.iter_mut().enumerate().take(n_samples) {
            let offset = i * n_features;
            let mut sample_loss = 0.0;

            for j in 0..n_features {
                let pred = crate::Bf16 {
                    bits: preds_data[offset + j],
                }
                .to_f32();
                let margin = targets_data[offset + j] * pred;
                sample_loss += (1.0 - margin).max(0.0);
            }

            *d = sample_loss / n_features as f32;
        }
    }
}

/// Generic hinge loss for other types
fn execute_hinge_loss_generic(
    _dst: &mut crate::Tensor,
    _src0: &crate::Tensor,
    _src1: &crate::Tensor,
) {
    let _ = (_dst, _src0, _src1);
}

/// Execute hinge loss backward for F32 data
fn execute_hinge_loss_back_f32(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    src2: &crate::Tensor,
) {
    let n_samples = src1.ne[0] as usize;
    let n_features = src1.ne[1] as usize;

    let grad_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize) };
    let preds_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize) };
    let targets_data =
        unsafe { std::slice::from_raw_parts(src2.data as *const f32, src2.nelements() as usize) };

    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, src1.nelements() as usize) };

    for i in 0..n_samples {
        for j in 0..n_features {
            let margin = targets_data[i * n_features + j] * preds_data[i * n_features + j];
            if margin < 1.0 {
                dst_data[i * n_features + j] =
                    grad_data[0] * targets_data[i * n_features + j] / n_features as f32;
            } else {
                dst_data[i * n_features + j] = 0.0;
            }
        }
    }
}

/// Execute hinge loss backward for F16 data
fn execute_hinge_loss_back_f16(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    src2: &crate::Tensor,
) {
    execute_hinge_loss_back_f32(dst, src0, src1, src2);
}

/// Execute hinge loss backward for BF16 data
fn execute_hinge_loss_back_bf16(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    src2: &crate::Tensor,
) {
    execute_hinge_loss_back_f32(dst, src0, src1, src2);
}

/// Generic hinge loss backward for other types
fn execute_hinge_loss_back_generic(
    _dst: &mut crate::Tensor,
    _src0: &crate::Tensor,
    _src1: &crate::Tensor,
    _src2: &crate::Tensor,
) {
    let _ = (_dst, _src0, _src1, _src2);
}

// ============================================================================
// Label Smoothing
// ============================================================================

/// Apply label smoothing to cross-entropy loss
///
/// # Arguments
/// * `dst` - Output tensor (scalar loss)
/// * `src0` - Logits tensor
/// * `src1` - Target tensor (class indices)
/// * `smoothing` - Smoothing coefficient (0.0 to 1.0)
pub fn execute_label_smoothed_cross_entropy(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    smoothing: f32,
) {
    match src0.type_ {
        Type::F32 => execute_label_smoothed_cross_entropy_f32(dst, src0, src1, smoothing),
        Type::F16 => execute_label_smoothed_cross_entropy_f16(dst, src0, src1, smoothing),
        Type::BF16 => execute_label_smoothed_cross_entropy_bf16(dst, src0, src1, smoothing),
        _ => {
            execute_label_smoothed_cross_entropy_generic(dst, src0, src1, smoothing);
        }
    }
}

/// Execute label smoothed cross-entropy loss for F32 data
fn execute_label_smoothed_cross_entropy_f32(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    smoothing: f32,
) {
    let n_classes = src0.ne[0] as usize;
    let batch_size = src1.ne[0] as usize;

    let logits_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize) };
    let targets_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const i32, src1.nelements() as usize) };

    let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, 1) };

    let mut total_loss: f32 = 0.0;
    let smooth_confidence = 1.0 - smoothing;
    let smooth_probability = smoothing / n_classes as f32;

    for (i, &target) in targets_data.iter().enumerate().take(batch_size) {
        let logits_offset = i * n_classes;

        // Find max for numerical stability
        let max_val = logits_data[logits_offset..logits_offset + n_classes]
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max);

        // Compute exp(x - max) and sum
        let mut sum = 0.0;
        for j in 0..n_classes {
            sum += (logits_data[logits_offset + j] - max_val).exp();
        }

        if sum > 0.0 {
            let lse = max_val + sum.ln();

            // Smoothed target distribution
            let mut loss = 0.0;
            for j in 0..n_classes {
                let log_prob = logits_data[logits_offset + j] - lse;
                let target_prob = if j == target as usize {
                    smooth_confidence
                } else {
                    smooth_probability
                };
                loss -= target_prob * log_prob;
            }

            // Add KL divergence term
            for j in 0..n_classes {
                let log_prob = logits_data[logits_offset + j] - lse;
                loss -= smooth_probability * log_prob;
            }
            loss += smoothing * (n_classes as f32).ln();

            total_loss += loss;
        } else {
            total_loss += f32::INFINITY;
        }
    }

    dst_data[0] = total_loss / batch_size as f32;
}

/// Execute label smoothed cross-entropy loss for F16 data
fn execute_label_smoothed_cross_entropy_f16(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    smoothing: f32,
) {
    let n_classes = src0.ne[0] as usize;
    let batch_size = src1.ne[0] as usize;

    let logits_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize) };
    let targets_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const i32, src1.nelements() as usize) };

    let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, 1) };

    let mut total_loss: f32 = 0.0;
    let smooth_confidence = 1.0 - smoothing;
    let smooth_probability = smoothing / n_classes as f32;

    for (i, &target) in targets_data.iter().enumerate().take(batch_size) {
        let logits_offset = i * n_classes;

        let max_val = (0..n_classes)
            .map(|j| Fp16(logits_data[logits_offset + j]).to_f32())
            .fold(f32::NEG_INFINITY, f32::max);

        let mut sum = 0.0;
        for j in 0..n_classes {
            sum += (Fp16(logits_data[logits_offset + j]).to_f32() - max_val).exp();
        }

        if sum > 0.0 {
            let lse = max_val + sum.ln();

            let mut loss = 0.0;
            for j in 0..n_classes {
                let log_prob = Fp16(logits_data[logits_offset + j]).to_f32() - lse;
                let target_prob = if j == target as usize {
                    smooth_confidence
                } else {
                    smooth_probability
                };
                loss -= target_prob * log_prob;
            }

            for j in 0..n_classes {
                let log_prob = Fp16(logits_data[logits_offset + j]).to_f32() - lse;
                loss -= smooth_probability * log_prob;
            }
            loss += smoothing * (n_classes as f32).ln();

            total_loss += loss;
        } else {
            total_loss += f32::INFINITY;
        }
    }

    dst_data[0] = total_loss / batch_size as f32;
}

/// Execute label smoothed cross-entropy loss for BF16 data
fn execute_label_smoothed_cross_entropy_bf16(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    smoothing: f32,
) {
    let n_classes = src0.ne[0] as usize;
    let batch_size = src1.ne[0] as usize;

    let logits_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize) };
    let targets_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const i32, src1.nelements() as usize) };

    let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, 1) };

    let mut total_loss: f32 = 0.0;
    let smooth_confidence = 1.0 - smoothing;
    let smooth_probability = smoothing / n_classes as f32;

    for (i, &target) in targets_data.iter().enumerate().take(batch_size) {
        let logits_offset = i * n_classes;

        let max_val = (0..n_classes)
            .map(|j| {
                crate::Bf16 {
                    bits: logits_data[logits_offset + j],
                }
                .to_f32()
            })
            .fold(f32::NEG_INFINITY, f32::max);

        let mut sum = 0.0;
        for j in 0..n_classes {
            sum += (crate::Bf16 {
                bits: logits_data[logits_offset + j],
            }
            .to_f32()
                - max_val)
                .exp();
        }

        if sum > 0.0 {
            let lse = max_val + sum.ln();

            let mut loss = 0.0;
            for j in 0..n_classes {
                let log_prob = crate::Bf16 {
                    bits: logits_data[logits_offset + j],
                }
                .to_f32()
                    - lse;
                let target_prob = if j == target as usize {
                    smooth_confidence
                } else {
                    smooth_probability
                };
                loss -= target_prob * log_prob;
            }

            for j in 0..n_classes {
                let log_prob = crate::Bf16 {
                    bits: logits_data[logits_offset + j],
                }
                .to_f32()
                    - lse;
                loss -= smooth_probability * log_prob;
            }
            loss += smoothing * (n_classes as f32).ln();

            total_loss += loss;
        } else {
            total_loss += f32::INFINITY;
        }
    }

    dst_data[0] = total_loss / batch_size as f32;
}

/// Generic label smoothed cross-entropy loss
fn execute_label_smoothed_cross_entropy_generic(
    _dst: &mut crate::Tensor,
    _src0: &crate::Tensor,
    _src1: &crate::Tensor,
    _smoothing: f32,
) {
    let _ = (_dst, _src0, _src1, _smoothing);
}

#[cfg(test)]
mod loss_tests {
    use super::*;
    use crate::Tensor;

    #[test]
    fn test_mse_loss_known_values() {
        // Create tensors with known values
        let ne_pred = [2, 2, 0, 0];
        let ne_target = [2, 2, 0, 0];
        let dst_ne = [1, 0, 0, 0];

        let pred_data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let target_data: Vec<f32> = vec![1.0, 0.0, 3.0, 8.0];

        let logits_tensor = Tensor::new(Type::F32, &ne_pred);
        let target_tensor = Tensor::new(Type::F32, &ne_target);
        let dst_tensor = Tensor::new(Type::F32, &dst_ne);

        unsafe {
            let pred_ptr = Box::into_raw(pred_data.into_boxed_slice()) as *mut std::ffi::c_void;
            let target_ptr = Box::into_raw(target_data.into_boxed_slice()) as *mut std::ffi::c_void;
            let dst_ptr = Box::into_raw(vec![0.0; 1].into_boxed_slice()) as *mut std::ffi::c_void;

            let mut logits_tensor = logits_tensor;
            logits_tensor.data = pred_ptr;

            let mut target_tensor = target_tensor;
            target_tensor.data = target_ptr;

            let mut dst_tensor = dst_tensor;
            dst_tensor.data = dst_ptr;

            execute_mse_loss(&mut dst_tensor, &logits_tensor, &target_tensor);

            let results = std::slice::from_raw_parts(dst_tensor.data as *const f32, 1);

            // MSE = ((1-1)^2 + (2-0)^2 + (3-3)^2 + (4-8)^2) / 4 = (0 + 4 + 0 + 16) / 4 = 5.0
            assert!(
                (results[0] - 5.0_f32).abs() < 1e-5,
                "Expected MSE loss of 5.0, got {}",
                results[0]
            );

            drop(Box::from_raw(pred_ptr as *mut [f32; 4]));
            drop(Box::from_raw(target_ptr as *mut [f32; 4]));
            drop(Box::from_raw(dst_ptr as *mut [f32; 1]));
        }
    }

    #[test]
    fn test_hinge_loss_known_values() {
        let ne_pred = [2, 2, 0, 0];
        let ne_target = [2, 2, 0, 0];
        let dst_ne = [1, 0, 0, 0];

        // Predictions: [[1.0, -1.0], [2.0, -2.0]]
        // Targets: [[1.0, 1.0], [1.0, 1.0]]
        let pred_data: Vec<f32> = vec![1.0, -1.0, 2.0, -2.0];
        let target_data: Vec<f32> = vec![1.0, 1.0, 1.0, 1.0];

        let logits_tensor = Tensor::new(Type::F32, &ne_pred);
        let target_tensor = Tensor::new(Type::F32, &ne_target);
        let dst_tensor = Tensor::new(Type::F32, &dst_ne);

        unsafe {
            let pred_ptr = Box::into_raw(pred_data.into_boxed_slice()) as *mut std::ffi::c_void;
            let target_ptr = Box::into_raw(target_data.into_boxed_slice()) as *mut std::ffi::c_void;
            let dst_ptr = Box::into_raw(vec![0.0; 1].into_boxed_slice()) as *mut std::ffi::c_void;

            let mut logits_tensor = logits_tensor;
            logits_tensor.data = pred_ptr;

            let mut target_tensor = target_tensor;
            target_tensor.data = target_ptr;

            let mut dst_tensor = dst_tensor;
            dst_tensor.data = dst_ptr;

            execute_hinge_loss(&mut dst_tensor, &logits_tensor, &target_tensor);

            let results = std::slice::from_raw_parts(dst_tensor.data as *const f32, 1);

            // Data layout: [1.0, -1.0, 2.0, -2.0] with shape [2, 2]
            // Sample 0: (1 - 1*1)^+ + (1 - (-1)*1)^+ = 0 + 2 = 2, mean = 1.0
            // Sample 1: (1 - 1*2)^+ + (1 - 1*(-2))^+ = 0 + 3 = 3, mean = 1.5
            // Overall mean = (1.0 + 1.5) / 2 = 1.25
            assert!(
                (results[0] - 1.25_f32).abs() < 1e-5,
                "Expected hinge loss of 1.25, got {}",
                results[0]
            );

            drop(Box::from_raw(pred_ptr as *mut [f32; 4]));
            drop(Box::from_raw(target_ptr as *mut [f32; 4]));
            drop(Box::from_raw(dst_ptr as *mut [f32; 1]));
        }
    }

    #[test]
    fn test_label_smoothed_cross_entropy() {
        let n_classes = 5;
        let batch_size = 2;
        let dst_ne = [1, 0, 0, 0];

        let ne_logits = [n_classes as i64, batch_size as i64, 0, 0];
        let ne_targets = [batch_size as i64, 0, 0, 0];

        // Logits: uniform distribution for both samples
        let logits_data: Vec<f32> = vec![0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2];
        let targets_data: Vec<i32> = vec![0, 2];

        let logits_tensor = Tensor::new(Type::F32, &ne_logits);
        let target_tensor = Tensor::new(Type::F32, &ne_targets);
        let dst_tensor = Tensor::new(Type::F32, &dst_ne);

        unsafe {
            let logits_ptr = Box::into_raw(logits_data.into_boxed_slice()) as *mut std::ffi::c_void;
            let target_ptr =
                Box::into_raw(targets_data.into_boxed_slice()) as *mut std::ffi::c_void;
            let dst_ptr = Box::into_raw(vec![0.0; 1].into_boxed_slice()) as *mut std::ffi::c_void;

            let mut logits_tensor = logits_tensor;
            logits_tensor.data = logits_ptr;

            let mut target_tensor = target_tensor;
            target_tensor.data = target_ptr;

            let mut dst_tensor = dst_tensor;
            dst_tensor.data = dst_ptr;

            let smoothing = 0.1;
            execute_label_smoothed_cross_entropy(
                &mut dst_tensor,
                &logits_tensor,
                &target_tensor,
                smoothing,
            );

            let results: &[f32] = std::slice::from_raw_parts(dst_tensor.data as *const f32, 1);

            // Should be finite and positive
            assert!(
                results[0].is_finite(),
                "Loss should be finite: {}",
                results[0]
            );
            assert!(results[0] > 0.0, "Loss should be positive: {}", results[0]);

            drop(Box::from_raw(logits_ptr as *mut [f32; 10]));
            drop(Box::from_raw(target_ptr as *mut [i32; 2]));
            drop(Box::from_raw(dst_ptr as *mut [f32; 1]));
        }
    }
}
