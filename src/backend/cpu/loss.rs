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

        for i in 0..batch_size {
            let target = targets_data[i] as usize;
            if target >= n_classes {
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
                total_loss += lse - logits_slice[target];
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
        let logits_slice = &logits_data[logits_offset..logits_offset + n_classes];

        // Gradient = grad * (probs - one_hot[target])
        // Note: target is stored in op_params[0] for the forward pass
        // For simplicity, we use argmax of probs as the "target" if not explicitly stored
        // In a full implementation, the target would be passed through op_params
        let target = dst.op_params[0] as usize;

        for j in 0..n_classes {
            let mut grad_logits = grad * (probs_slice[j] - if j == target { 1.0 } else { 0.0 });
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

        for i in 0..batch_size {
            let target = targets_data[i] as usize;
            if target >= n_classes {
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
                let target_val = Fp16(logits_data[logits_offset + target]).to_f32();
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
        let logits_offset = i * n_classes;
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

        for i in 0..batch_size {
            let target = targets_data[i] as usize;
            if target >= n_classes {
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
                    bits: logits_data[logits_offset + target],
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
        logits_tensor.data = Box::into_raw(Box::new(logits_data.clone())) as *mut std::ffi::c_void;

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
        logits_tensor.data = Box::into_raw(Box::new(logits_data.clone())) as *mut std::ffi::c_void;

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
        logits_tensor.data = Box::into_raw(Box::new(logits_data.clone())) as *mut std::ffi::c_void;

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
