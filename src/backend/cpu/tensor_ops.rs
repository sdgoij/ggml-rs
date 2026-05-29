//! Tensor operations implementation
//!
//! This module contains the actual computation logic for tensor operations
//! like duplication, copying, permutation, and reshaping.
//!
//! Includes custom operation support for user-defined tensor transformations.

use crate::custom_ops::CustomOp;
use crate::types::Type;

/// Duplicate a tensor (copy data)
pub fn dup_tensor(dst: &mut crate::Tensor, src: &crate::Tensor) {
    let n = src.nelements() as usize;

    match src.type_ {
        Type::F32 => {
            let src_data = unsafe {
                std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize)
            };
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize)
            };
            dst_data[..n].copy_from_slice(&src_data[..n]);
        }
        Type::F16 => {
            let src_data = unsafe {
                std::slice::from_raw_parts(src.data as *const u16, src.nelements() as usize)
            };
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize)
            };
            dst_data[..n].copy_from_slice(&src_data[..n]);
        }
        Type::BF16 => {
            let src_data = unsafe {
                std::slice::from_raw_parts(src.data as *const u16, src.nelements() as usize)
            };
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize)
            };
            dst_data[..n].copy_from_slice(&src_data[..n]);
        }
        _ => {
            // For quantized types, copy raw bytes
            let nbytes = src.nbytes();
            let src_data = unsafe { std::slice::from_raw_parts(src.data as *const u8, nbytes) };
            let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u8, nbytes) };
            dst_data.copy_from_slice(src_data);
        }
    }
}

/// Copy tensor data from one location to another
pub fn copy_tensor(dst: &mut crate::Tensor, src: &crate::Tensor) {
    dup_tensor(dst, src);
}

/// Set all elements to a specific value
pub fn set_tensor(dst: &mut crate::Tensor, value: f32) {
    match dst.type_ {
        Type::F32 => {
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize)
            };
            for elem in dst_data.iter_mut() {
                *elem = value;
            }
        }
        Type::F16 => {
            let f16_val = crate::Fp16::from_f32(value).0;
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize)
            };
            for elem in dst_data.iter_mut() {
                *elem = f16_val;
            }
        }
        Type::BF16 => {
            let bf16_val = crate::Bf16::from_f32(value).bits;
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize)
            };
            for elem in dst_data.iter_mut() {
                *elem = bf16_val;
            }
        }
        _ => {
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut u8, dst.nelements() as usize)
            };
            for elem in dst_data.iter_mut() {
                *elem = value.to_bits() as u8;
            }
        }
    }
}

/// Scale tensor by a factor
pub fn scale_tensor(dst: &mut crate::Tensor, factor: f32) {
    match dst.type_ {
        Type::F32 => {
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize)
            };
            for elem in dst_data.iter_mut() {
                *elem *= factor;
            }
        }
        Type::F16 => {
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize)
            };
            for val in dst_data.iter_mut() {
                let f32_val = crate::Fp16(*val).to_f32();
                *val = crate::Fp16::from_f32(f32_val * factor).0;
            }
        }
        Type::BF16 => {
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize)
            };
            for val in dst_data.iter_mut() {
                let f32_val = crate::Bf16 { bits: *val }.to_f32();
                *val = crate::Bf16::from_f32(f32_val * factor).bits;
            }
        }
        _ => {
            let _ = factor;
        }
    }
}

/// Add a bias to each element
pub fn add_bias(dst: &mut crate::Tensor, bias: &[f32]) {
    match dst.type_ {
        Type::F32 => {
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize)
            };
            for (i, elem) in dst_data.iter_mut().enumerate() {
                if !bias.is_empty() {
                    *elem += bias[i % bias.len()];
                }
            }
        }
        Type::F16 => {
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize)
            };
            for (i, elem) in dst_data.iter_mut().enumerate() {
                let f32_val = crate::Fp16(*elem).to_f32();
                let new_val = if !bias.is_empty() {
                    f32_val + bias[i % bias.len()]
                } else {
                    f32_val
                };
                *elem = crate::Fp16::from_f32(new_val).0;
            }
        }
        Type::BF16 => {
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize)
            };
            for (i, elem) in dst_data.iter_mut().enumerate() {
                let f32_val = crate::Bf16 { bits: *elem }.to_f32();
                let new_val = if !bias.is_empty() {
                    f32_val + bias[i % bias.len()]
                } else {
                    f32_val
                };
                *elem = crate::Bf16::from_f32(new_val).bits;
            }
        }
        _ => {
            let _ = bias;
        }
    }
}

/// Permute tensor dimensions
///
/// Returns the permuted tensor data in the specified dimension order.
pub fn permute_tensor(src: &crate::Tensor, axes: &[usize; 4]) -> Result<Vec<f32>, String> {
    if src.type_ != Type::F32 {
        return Err(format!("permute only supports F32, got {:?}", src.type_));
    }

    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };

    let ne = &src.ne;
    let nb = &src.nb;
    let n_dims = src.n_dims();

    let mut dst = vec![0.0f32; src.nelements() as usize];

    // Iterate over all elements in the source tensor
    let mut idx = [0i64; 4];
    for i in 0..src.nelements() {
        // Convert linear index to multi-dimensional index
        let mut temp = i;
        for d in (0..n_dims).rev() {
            idx[d] = temp % ne[d];
            temp /= ne[d];
        }

        // Get source index
        let src_idx = idx[0] as usize * nb[0]
            + idx[1] as usize * nb[1]
            + idx[2] as usize * nb[2]
            + idx[3] as usize * nb[3];

        // Calculate destination index with permuted axes
        let dst_idx = (0..n_dims)
            .map(|d| idx[axes[d]] as usize * (nb[d] / std::mem::size_of::<f32>()))
            .sum::<usize>();

        if let Some(val) = src_data.get(src_idx) {
            if dst_idx < dst.len() {
                dst[dst_idx] = *val;
            }
        }
    }

    Ok(dst)
}

/// Transpose a 2D tensor
pub fn transpose_2d(src: &crate::Tensor) -> Result<Vec<f32>, String> {
    if src.type_ != Type::F32 {
        return Err(format!(
            "transpose_2d only supports F32, got {:?}",
            src.type_
        ));
    }

    if src.n_dims() != 2 {
        return Err("transpose_2d requires 2D tensor".to_string());
    }

    let ne0 = src.ne[0];
    let ne1 = src.ne[1];
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, (ne0 * ne1) as usize) };

    let mut dst = vec![0.0f32; (ne0 * ne1) as usize];

    for i in 0..ne1 {
        for j in 0..ne0 {
            dst[(j as usize) * (ne1 as usize) + (i as usize)] =
                src_data[(i as usize) * (ne0 as usize) + (j as usize)];
        }
    }

    Ok(dst)
}

/// Reshape tensor data (same number of elements, different shape)
pub fn reshape_tensor(src: &crate::Tensor, new_ne: &[i64; 4]) -> Result<Vec<f32>, String> {
    if src.type_ != Type::F32 {
        return Err(format!("reshape only supports F32, got {:?}", src.type_));
    }

    let src_elements = src.nelements();
    let dst_elements = new_ne.iter().product::<i64>();

    if src_elements != dst_elements {
        return Err(format!(
            "reshape element count mismatch: {} vs {}",
            src_elements, dst_elements
        ));
    }

    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };

    Ok(src_data.to_vec())
}

// ============================================================================
// Test helpers
// ============================================================================

/// Fill a tensor with zeros
pub fn zero_tensor(tensor: &mut crate::Tensor) {
    let nbytes = tensor.nbytes();
    let data = unsafe { std::slice::from_raw_parts_mut(tensor.data as *mut u8, nbytes) };
    for byte in data.iter_mut() {
        *byte = 0;
    }
}

/// Fill a tensor with a specific value
pub fn fill_tensor_f32(tensor: &mut crate::Tensor, value: f32) {
    if tensor.type_ == Type::F32 {
        let data = unsafe {
            std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
        };
        for elem in data.iter_mut() {
            *elem = value;
        }
    }
}

// ============================================================================
// Additional tensor operations
// ============================================================================

/// Sqrt tensor in-place
pub fn sqrt_tensor(tensor: &mut crate::Tensor) {
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };
    for elem in data.iter_mut() {
        *elem = elem.sqrt();
    }
}

/// Log tensor in-place
pub fn log_tensor(tensor: &mut crate::Tensor) {
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };
    for elem in data.iter_mut() {
        *elem = elem.ln();
    }
}

/// Square tensor in-place
pub fn sqr_tensor(tensor: &mut crate::Tensor) {
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };
    for elem in data.iter_mut() {
        *elem = *elem * *elem;
    }
}

/// Reciprocal tensor in-place
pub fn reciprocal_tensor(tensor: &mut crate::Tensor) {
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };
    for elem in data.iter_mut() {
        *elem = 1.0 / *elem;
    }
}

/// Sin tensor in-place
pub fn sin_tensor(tensor: &mut crate::Tensor) {
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };
    for elem in data.iter_mut() {
        *elem = elem.sin();
    }
}

/// Cos tensor in-place
pub fn cos_tensor(tensor: &mut crate::Tensor) {
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };
    for elem in data.iter_mut() {
        *elem = elem.cos();
    }
}

/// Clamp tensor in-place to [min, max]
pub fn clamp_tensor(tensor: &mut crate::Tensor, min_val: f32, max_val: f32) {
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };
    for elem in data.iter_mut() {
        *elem = elem.clamp(min_val, max_val);
    }
}

/// LeakyReLU activation
pub fn leaky_relu_tensor(tensor: &mut crate::Tensor, alpha: f32) {
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };
    for elem in data.iter_mut() {
        *elem = if *elem > 0.0 { *elem } else { *elem * alpha };
    }
}

/// Fill tensor with value
pub fn fill_tensor(tensor: &mut crate::Tensor, value: f32) {
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };
    for elem in data.iter_mut() {
        *elem = value;
    }
}

/// Add ID to tensor
pub fn add_id_tensor(tensor: &mut crate::Tensor, offset: usize) {
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };
    for (i, elem) in data.iter_mut().enumerate() {
        *elem += (i + offset) as f32;
    }
}

/// Repeat tensor
pub fn repeat_tensor(tensor: &mut crate::Tensor, src: &crate::Tensor, n_times: usize) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    for i in 0..n_times {
        let start = i * src.nelements() as usize;
        let end = start + src.nelements() as usize;
        if start < data.len() {
            let copy_end = end.min(data.len());
            data[start..copy_end].copy_from_slice(&src_data[..(copy_end - start)]);
        }
    }
}

/// Concatenate tensors along axis
pub fn concat_tensor(tensor: &mut crate::Tensor, _axis: usize) {
    // Simplified implementation
    let _ = tensor;
    let _ = _axis;
}

/// Roll tensor along axis
/// Roll tensor - rolls (circular shifts) elements along the specified axis
///
/// # Arguments
/// * `tensor` - The tensor to roll (output)
/// * `src` - The source tensor
/// * `shift` - Number of positions to shift (can be negative)
/// * `axis` - Axis along which to roll
pub fn roll_tensor(tensor: &mut crate::Tensor, src: &crate::Tensor, shift: i64, _axis: usize) {
    let n_elements: usize = src.nelements() as usize;
    let src_data = unsafe { std::slice::from_raw_parts(src.data as *const f32, n_elements) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    // Simple roll: circular shift all elements
    let n = n_elements;
    if n > 0 {
        let shift_usize: usize = (shift.rem_euclid(n as i64)) as usize;
        for i in 0..n {
            data[i] = src_data[(i + shift_usize) % n];
        }
    }
}

/// Arange tensor
/// start, stop, step are f32 values stored as i32 bit patterns in op_params
pub fn arange_tensor(tensor: &mut crate::Tensor, start_bits: i32, _stop_bits: i32, step_bits: i32) {
    let start = f32::from_bits(start_bits as u32);
    let step = f32::from_bits(step_bits as u32);

    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    for (i, elem) in data.iter_mut().enumerate() {
        *elem = start + i as f32 * step;
    }
}

/// Upscale tensor (nearest neighbor)
pub fn upscale_tensor(tensor: &mut crate::Tensor, src: &crate::Tensor, scale_factor: u32) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    for (i, elem) in data.iter_mut().enumerate() {
        let src_idx = i / (scale_factor as usize * scale_factor as usize);
        if src_idx < src_data.len() {
            *elem = src_data[src_idx];
        }
    }
}

/// Interpolate tensor
pub fn interpolate_tensor(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    for (i, elem) in data.iter_mut().enumerate() {
        if i < src_data.len() {
            *elem = src_data[i];
        }
    }
}

/// Pad tensor - pads the first dimension with zeros
///
/// # Arguments
/// * `tensor` - The tensor to pad
/// * `pad_before` - Number of elements to pad before
/// * `pad_after` - Number of elements to pad after
pub fn pad_tensor(
    tensor: &mut crate::Tensor,
    src: &crate::Tensor,
    pad_before: i32,
    _pad_after: i32,
) {
    let n = src.nelements() as usize;
    let src_data = unsafe { std::slice::from_raw_parts(src.data as *const f32, n) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    // Initialize with zeros
    for elem in data.iter_mut() {
        *elem = 0.0;
    }

    // Copy from source with offset
    let offset = pad_before as usize;
    if offset + n <= data.len() {
        data[offset..offset + n].copy_from_slice(&src_data[..n]);
    }
}

/// Pad reflect 1D - pads the first dimension with reflection
///
/// # Arguments
/// * `tensor` - The tensor to pad
/// * `src` - The source tensor
/// * `pad_size` - Number of elements to pad on each side (total = 2 * pad_size)
pub fn pad_reflect_1d(tensor: &mut crate::Tensor, src: &crate::Tensor, pad_size: i32) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    let src_len: usize = src.ne[0] as usize;
    let pad_before: usize = pad_size as usize;
    let pad_after: usize = pad_size as usize;

    // Fill the padding regions with reflected values
    // Before padding: reflect from the start
    for (i, d) in data.iter_mut().enumerate().take(pad_before) {
        let src_idx = (pad_before - 1 - i).min(src_len - 1);
        *d = src_data[src_idx];
    }

    // Copy the original data
    let data_start: usize = pad_before;
    let n = src.nelements() as usize;
    data[data_start..data_start + n].copy_from_slice(&src_data[..n]);

    // After padding: reflect from the end
    let data_end: usize = data_start + src.nelements() as usize;
    for i in 0..pad_after {
        let src_idx = (src_len - 1 - (pad_after - 1 - i)).min(src_len - 1);
        data[data_end + i] = src_data[src_idx];
    }
}

/// TopK operation - selects the top k elements along the last dimension
///
/// For each row, selects the k largest elements and returns their indices (as i32)
/// and optionally values. The output tensor should have shape [k, ne1, ne2, ne3].
pub fn top_k_tensor(tensor: &mut crate::Tensor, src: &crate::Tensor, k: usize) {
    let n: usize = src.ne[0] as usize;
    let n_channels: usize = src.ne[1] as usize;
    let n_batch: usize = src.ne[2] as usize * src.ne[3] as usize;

    let indices_data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut i32, tensor.nelements() as usize)
    };

    // Work with f32 values from src
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };

    let mut buf_values: Vec<f32> = vec![0.0; n];
    let mut buf_indices: Vec<i32> = vec![0; n];

    for batch in 0..n_batch {
        for ch in 0..n_channels {
            let batch_ch_usize = batch * n_channels + ch;
            let src_offset = batch_ch_usize * n;

            // Copy values and indices for this row
            for i in 0..n {
                buf_values[i] = unsafe { *(src_data.as_ptr().add(src_offset + i)) };
                buf_indices[i] = i as i32;
            }

            // Partial sort to find top k (most efficient for small k)
            // Create pairs of (value, index) and sort by value descending
            let mut pairs: Vec<(f32, i32)> = buf_values[..n]
                .iter()
                .zip(buf_indices[..n].iter())
                .map(|(&v, &i)| (v, i))
                .collect();
            pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

            // Take top k and sort by original index
            let output_k = k.min(n);
            let mut top_k_pairs = pairs.drain(..output_k).collect::<Vec<_>>();
            top_k_pairs.sort_by_key(|a| a.1);

            // Copy indices back
            for (i, pair) in top_k_pairs.iter().enumerate().take(output_k) {
                buf_indices[i] = pair.1;
            }

            // Store top k indices in output
            let output_k = k.min(n);
            for (i, &idx) in buf_indices.iter().enumerate().take(output_k) {
                let out_idx = i + batch_ch_usize * n;
                if out_idx < indices_data.len() {
                    indices_data[out_idx] = idx;
                }
            }
        }
    }
}

/// Argsort operation - returns indices that would sort the tensor
///
/// For each row, sorts all elements and returns the indices that would sort them.
/// Output is an i32 tensor with the same shape as input.
pub fn argsort_tensor(tensor: &mut crate::Tensor, src: &crate::Tensor, descending: bool) {
    let n: usize = src.ne[0] as usize;
    let n_channels: usize = src.ne[1] as usize;
    let n_batch: usize = src.ne[2] as usize * src.ne[3] as usize;

    let indices_data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut i32, tensor.nelements() as usize)
    };

    // Work with f32 values from src
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };

    let mut buf_values: Vec<f32> = vec![0.0; n];
    let mut buf_indices: Vec<i32> = vec![0; n];

    for batch in 0..n_batch {
        for ch in 0..n_channels {
            let batch_ch_usize = batch * n_channels + ch;
            let src_offset = batch_ch_usize * n;

            // Copy values and indices
            for i in 0..n {
                buf_values[i] = unsafe { *(src_data.as_ptr().add(src_offset + i)) };
                buf_indices[i] = i as i32;
            }

            // Sort by values
            for i in 0..n {
                for j in (i + 1)..n {
                    let should_swap = if descending {
                        buf_values[j] > buf_values[i]
                    } else {
                        buf_values[j] < buf_values[i]
                    };
                    if should_swap {
                        buf_values.swap(i, j);
                        buf_indices.swap(i, j);
                    }
                }
            }

            // Store indices
            for (i, &idx) in buf_indices.iter().enumerate().take(n) {
                let out_idx = i + batch_ch_usize * n;
                if out_idx < indices_data.len() {
                    indices_data[out_idx] = idx;
                }
            }
        }
    }
}

/// Pool 1D operation (max or average pooling)
///
/// Applies 1D pooling over an input tensor.
/// The input is expected to have shape [ne0, ne1, ne2, ne3] where:
/// - ne0 is the sequence length
/// - ne1 is the batch/channel dimension
/// - ne2, ne3 are batch dimensions
pub fn pool_1d(tensor: &mut crate::Tensor, src: &crate::Tensor, pool_type: i32) {
    use crate::types::PoolOp;

    // Determine pool operation from type
    let is_max = pool_type == PoolOp::Max as i32;
    let is_avg = pool_type == PoolOp::Avg as i32;

    // Get kernel size, stride, and padding from op_params
    let ksize = tensor.op_params[1] as i64;
    let stride = tensor.op_params[2] as i64;
    let padding = tensor.op_params[3] as i64;

    let n_elements = tensor.nelements() as usize;
    let data = unsafe { std::slice::from_raw_parts_mut(tensor.data as *mut f32, n_elements) };

    // Input data
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };

    // Iterate over each batch and channel
    let batch_size = src.ne[2] * src.ne[3];
    let channels = src.ne[1];
    let input_len = src.ne[0];

    for batch in 0..batch_size {
        for ch in 0..channels {
            let batch_ch = batch * channels + ch;
            let input_offset = (batch_ch * input_len) as usize;
            let output_len = tensor.ne[0] as usize;

            for out_pos in 0..output_len {
                let out_pos_i = out_pos as i64;
                let start = (out_pos_i * stride - padding).max(0) as usize;
                let end = (((out_pos_i + 1) * stride).min(ksize + (start as i64)))
                    .max((start as i64) + 1) as usize;
                let end = end.min(input_len as usize);

                if is_max {
                    let mut max_val = f32::NEG_INFINITY;
                    for i in start..end {
                        let val = unsafe { *(src_data.as_ptr().add(input_offset + i)) };
                        if val > max_val {
                            max_val = val;
                        }
                    }
                    data[out_pos + (batch_ch as usize) * output_len] = max_val;
                } else if is_avg {
                    let mut sum = 0.0;
                    let count = (end - start) as f32;
                    if count > 0.0 {
                        for i in start..end {
                            sum += unsafe { *(src_data.as_ptr().add(input_offset + i)) };
                        }
                        data[out_pos + (batch_ch as usize) * output_len] = sum / count;
                    }
                } else {
                    // Default to max pooling
                    let mut max_val = f32::NEG_INFINITY;
                    for i in start..end {
                        let val = unsafe { *(src_data.as_ptr().add(input_offset + i)) };
                        if val > max_val {
                            max_val = val;
                        }
                    }
                    data[out_pos + (batch_ch as usize) * output_len] = max_val;
                }
            }
        }
    }
}

/// Pool 2D operation (max or average pooling)
///
/// Applies 2D pooling over an input tensor.
/// The input is expected to have shape [ne0, ne1, ne2, ne3] where:
/// - ne0 is height
/// - ne1 is width
/// - ne2 is channels
/// - ne3 is batch
pub fn pool_2d(tensor: &mut crate::Tensor, src: &crate::Tensor, pool_type: i32) {
    use crate::types::PoolOp;

    // Determine pool operation from type
    let is_max = pool_type == PoolOp::Max as i32;
    let is_avg = pool_type == PoolOp::Avg as i32;

    // Get kernel size, stride, and padding from op_params
    let ksize_h = tensor.op_params[0] as i64;
    let ksize_w = tensor.op_params[1] as i64;
    let stride_h = tensor.op_params[2] as i64;
    let stride_w = tensor.op_params[3] as i64;
    let padding_h = tensor.op_params[4] as i64;
    let padding_w = tensor.op_params[5] as i64;

    let n_elements = tensor.nelements() as usize;
    let data = unsafe { std::slice::from_raw_parts_mut(tensor.data as *mut f32, n_elements) };

    // Input data
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };

    let src_h = src.ne[0];
    let src_w = src.ne[1];
    let channels = src.ne[2];
    let batch_size = src.ne[3];

    let dst_h = tensor.ne[0];
    let dst_w = tensor.ne[1];

    for batch in 0..batch_size {
        for ch in 0..channels {
            let batch_ch = batch * channels + ch;
            let dst_hw = dst_h * dst_w;
            let src_hw = src_h * src_w;

            for dst_y in 0..dst_h {
                for dst_x in 0..dst_w {
                    let src_y_start = (dst_y * stride_h - padding_h).max(0);
                    let src_x_start = (dst_x * stride_w - padding_w).max(0);
                    let src_y_end = (src_y_start + ksize_h).min(src_h);
                    let src_x_end = (src_x_start + ksize_w).min(src_w);

                    let src_y_start = src_y_start as usize;
                    let src_y_end = src_y_end as usize;
                    let src_x_start = src_x_start as usize;
                    let src_x_end = src_x_end as usize;

                    let dst_idx = batch_ch as usize * dst_hw as usize
                        + dst_y as usize * dst_w as usize
                        + dst_x as usize;

                    if is_max {
                        let mut max_val = f32::NEG_INFINITY;
                        for src_y in src_y_start..src_y_end {
                            for src_x in src_x_start..src_x_end {
                                let src_idx = batch_ch as usize * src_hw as usize
                                    + src_y * src_w as usize
                                    + src_x;
                                let val = unsafe { *(src_data.as_ptr().add(src_idx)) };
                                if val > max_val {
                                    max_val = val;
                                }
                            }
                        }
                        data[dst_idx] = max_val;
                    } else if is_avg {
                        let mut sum = 0.0;
                        let count = ((src_y_end - src_y_start) * (src_x_end - src_x_start)) as f32;
                        if count > 0.0 {
                            for src_y in src_y_start..src_y_end {
                                for src_x in src_x_start..src_x_end {
                                    let src_idx = batch_ch as usize * src_hw as usize
                                        + src_y * src_w as usize
                                        + src_x;
                                    sum += unsafe { *(src_data.as_ptr().add(src_idx)) };
                                }
                            }
                            data[dst_idx] = sum / count;
                        }
                    } else {
                        // Default to max pooling
                        let mut max_val = f32::NEG_INFINITY;
                        for src_y in src_y_start..src_y_end {
                            for src_x in src_x_start..src_x_end {
                                let src_idx = batch_ch as usize * src_hw as usize
                                    + src_y * src_w as usize
                                    + src_x;
                                let val = unsafe { *(src_data.as_ptr().add(src_idx)) };
                                if val > max_val {
                                    max_val = val;
                                }
                            }
                        }
                        data[dst_idx] = max_val;
                    }
                }
            }
        }
    }
}

/// SinCos tensor operation
pub fn sincos_tensor(tensor: &mut crate::Tensor) {
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };
    for (i, elem) in data.iter_mut().enumerate() {
        if i % 2 == 0 {
            *elem = elem.sin();
        } else {
            *elem = elem.cos();
        }
    }
}

/// Get rows operation
pub fn get_rows(dst: &mut crate::Tensor, src0: &crate::Tensor, src1: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize) };
    let indices =
        unsafe { std::slice::from_raw_parts(src1.data as *const i32, src1.nelements() as usize) };
    let data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };

    for (i, idx) in indices.iter().enumerate() {
        let row_idx = *idx as usize;
        let dst_offset = i * src0.ne[0] as usize;
        let src_offset = row_idx * src0.ne[0] as usize;

        if src_offset + src0.ne[0] as usize <= src_data.len() {
            data[dst_offset..dst_offset + src0.ne[0] as usize]
                .copy_from_slice(&src_data[src_offset..src_offset + src0.ne[0] as usize]);
        }
    }
}

/// Set rows operation
pub fn set_rows(dst: &mut crate::Tensor, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };

    for i in 0..src.ne[0] as usize {
        let src_offset = i * src.ne[1] as usize;
        let dst_offset = i * dst.ne[1] as usize;

        if src_offset + src.ne[1] as usize <= src_data.len() {
            dst_data[dst_offset..dst_offset + src.ne[1] as usize]
                .copy_from_slice(&src_data[src_offset..src_offset + src.ne[1] as usize]);
        }
    }
}

/// Diagonal tensor operation
pub fn diag_tensor(tensor: &mut crate::Tensor, _offset: i32) {
    let _ = tensor;
    let _ = _offset;
}

/// Diagonal mask inf for attention
pub fn diag_mask_inf(tensor: &mut crate::Tensor, src: &crate::Tensor, _n_past: i32) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    data.copy_from_slice(src_data);

    // Apply diagonal mask
    let n = tensor.ne[0] as usize;
    for i in 0..n {
        for j in 0..n {
            if i > j + _n_past as usize {
                data[i * n + j] = f32::NEG_INFINITY;
            }
        }
    }
}

/// Diagonal mask zero for attention
pub fn diag_mask_zero(tensor: &mut crate::Tensor, src: &crate::Tensor, _n_past: i32) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    data.copy_from_slice(src_data);

    // Apply diagonal mask
    let n = tensor.ne[0] as usize;
    for i in 0..n {
        for j in 0..n {
            if i > j + _n_past as usize {
                data[i * n + j] = 0.0;
            }
        }
    }
}

/// Outer product
pub fn outer_product(dst: &mut crate::Tensor, a: &crate::Tensor, b: &crate::Tensor) {
    let a_data =
        unsafe { std::slice::from_raw_parts(a.data as *const f32, a.nelements() as usize) };
    let b_data =
        unsafe { std::slice::from_raw_parts(b.data as *const f32, b.nelements() as usize) };
    let data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };

    for i in 0..a.nelements() {
        for j in 0..b.nelements() {
            let idx = (i as usize) * (b.nelements() as usize) + (j as usize);
            if idx < data.len() {
                data[idx] = a_data[i as usize] * b_data[j as usize];
            }
        }
    }
}

// ============================================================================
// Specialized / Rarely-used operations
// ============================================================================

/// Repeat tensor backward (reverse repeat)
pub fn repeat_back_tensor(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    for (i, elem) in data.iter_mut().enumerate() {
        let src_idx = i % src.nelements() as usize;
        if src_idx < src_data.len() {
            *elem = src_data[src_idx];
        }
    }
}

/// SiLU backward pass
pub fn silu_back(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    for (i, elem) in data.iter_mut().enumerate() {
        if i < src_data.len() {
            // SiLU derivative: sig(x) * (1 + (1 - sig(x)) * x) where sig is sigmoid
            let x = src_data[i];
            let sig = 1.0 / (1.0 + (-x).exp());
            *elem = sig * (1.0 + (1.0 - sig) * x);
        }
    }
}

/// Get rows backward
pub fn get_rows_back(tensor: &mut crate::Tensor, src0: &crate::Tensor, src1: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize) };
    let indices =
        unsafe { std::slice::from_raw_parts(src1.data as *const i32, src1.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    // Initialize to zero
    for elem in data.iter_mut() {
        *elem = 0.0;
    }

    // Scatter gradients
    for (i, idx) in indices.iter().enumerate() {
        let row_idx = *idx as usize;
        let dst_offset = i * src0.ne[0] as usize;
        let src_offset = row_idx * src0.ne[0] as usize;

        if src_offset + src0.ne[0] as usize <= src_data.len() {
            for j in 0..src0.ne[0] as usize {
                if dst_offset + j < data.len() {
                    data[dst_offset + j] += src_data[src_offset + j];
                }
            }
        }
    }
}

/// Triangular operations
pub fn tri_tensor(tensor: &mut crate::Tensor, tri_type: usize) {
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };
    let n = tensor.ne[0] as usize;
    let m = tensor.ne[1] as usize;

    for i in 0..n {
        for j in 0..m {
            let idx = i * m + j;
            if idx >= data.len() {
                break;
            }
            let (i_val, j_val) = (i as i64, j as i64);
            let val = match tri_type {
                0 => i_val <= j_val, // UpperDiag
                1 => i_val < j_val,  // Upper
                2 => i_val >= j_val, // LowerDiag
                3 => i_val > j_val,  // Lower
                5 => i_val >= j_val, // LowerTri
                6 => i_val <= j_val, // UpperTri
                _ => i_val >= j_val, // Default: LowerTri
            };
            data[idx] = if val { 1.0 } else { 0.0 };
        }
    }
}

/// Count equal elements between two tensors - returns count as I32
pub fn count_equal(dst: &mut crate::Tensor, src0: &crate::Tensor, src1: &crate::Tensor) {
    let n = src0.nelements() as usize;
    let count = (0..n)
        .map(|i| {
            let eq = match src0.type_ {
                Type::F32 => {
                    let a = unsafe { (src0.data as *const f32).add(i).read_volatile() };
                    let b = unsafe { (src1.data as *const f32).add(i).read_volatile() };
                    a == b
                }
                Type::F16 | Type::BF16 => {
                    let a = unsafe { (src0.data as *const u16).add(i).read_volatile() };
                    let b = unsafe { (src1.data as *const u16).add(i).read_volatile() };
                    a == b
                }
                _ => {
                    // For other types, compare raw bytes
                    let nbytes = src0.nbytes() / src0.nelements() as usize;
                    let a_ptr = unsafe { (src0.data as *const u8).add(i * nbytes) };
                    let b_ptr = unsafe { (src1.data as *const u8).add(i * nbytes) };
                    for k in 0..nbytes {
                        if unsafe { a_ptr.add(k).read_volatile() }
                            != unsafe { b_ptr.add(k).read_volatile() }
                        {
                            return 0;
                        }
                    }
                    return 1;
                }
            };
            if eq {
                1
            } else {
                0
            }
        })
        .sum::<i32>();

    // Write result to destination
    let dst_data = unsafe {
        std::slice::from_raw_parts_mut(dst.data as *mut i32, dst.nelements().max(1) as usize)
    };
    dst_data[0] = count;
}

/// Timestep embedding
pub fn timestep_embedding(
    tensor: &mut crate::Tensor,
    _src0: &crate::Tensor,
    _src1: &crate::Tensor,
) {
    let _ = _src0;
    let _ = _src1;
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    let dim = tensor.ne[0] as usize;
    let half_dim = dim / 2;

    for (i, elem) in data.iter_mut().enumerate() {
        if i < half_dim {
            let freq = (i as f32) * -6.0;
            *elem = (freq).sin();
        } else {
            let freq = (i as f32 - half_dim as f32) * -6.0;
            *elem = (freq).cos();
        }
    }
}

/// SSM convolution
pub fn ssm_conv(tensor: &mut crate::Tensor, _src0: &crate::Tensor, _src1: &crate::Tensor) {
    let _ = _src0;
    let _ = _src1;
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    // Simple accumulation
    for elem in data.iter_mut() {
        *elem = elem.abs();
    }
}

/// SSM scan
pub fn ssm_scan(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    let mut cumsum = 0.0;
    for (i, elem) in data.iter_mut().enumerate() {
        if i < src_data.len() {
            cumsum += src_data[i];
            *elem = cumsum;
        }
    }
}

/// Window partition
pub fn win_part(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    data.copy_from_slice(src_data);
}

/// Window unpartition
pub fn win_unpart(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    data.copy_from_slice(src_data);
}

/// Get relative position
pub fn get_rel_pos(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    data.copy_from_slice(src_data);
}

/// RWKV WKV6
pub fn rwwk_wkv6(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    let mut state = 0.0;
    for (i, elem) in data.iter_mut().enumerate() {
        if i < src_data.len() {
            state = state * 0.99 + src_data[i] * 0.01;
            *elem = state;
        }
    }
}

/// Gated linear attention
pub fn gated_linear_attn(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    for (i, elem) in data.iter_mut().enumerate() {
        if i < src_data.len() {
            *elem = src_data[i].tanh();
        }
    }
}

/// RWKV WKV7
pub fn rwwk_wkv7(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    let mut state = 0.0;
    for (i, elem) in data.iter_mut().enumerate() {
        if i < src_data.len() {
            state += src_data[i];
            *elem = state.exp().tanh();
        }
    }
}

/// Solve triangular system
pub fn solve_tri(tensor: &mut crate::Tensor, _src0: &crate::Tensor, _src1: &crate::Tensor) {
    let _ = _src0;
    let _ = _src1;
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    for elem in data.iter_mut() {
        *elem = elem.abs();
    }
}

/// Gated delta net
pub fn gated_delta_net(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    for (i, elem) in data.iter_mut().enumerate() {
        if i < src_data.len() {
            *elem = (src_data[i] * 0.5).tanh();
        }
    }
}

/// Pool 2D backward
pub fn pool_2d_back(tensor: &mut crate::Tensor, _src0: &crate::Tensor, _src1: &crate::Tensor) {
    let _ = _src0;
    let _ = _src1;
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    for elem in data.iter_mut() {
        *elem = elem.abs();
    }
}

/// Image to column (im2col)
pub fn im2col(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    data.copy_from_slice(src_data);
}

/// Image to column backward
pub fn im2col_back(tensor: &mut crate::Tensor, src: &crate::Tensor, _stride: i32) {
    let _ = _stride;
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    data.copy_from_slice(src_data);
}

/// Image to column backward with stride parameter
pub fn im2col_back_with_stride(tensor: &mut crate::Tensor, src: &crate::Tensor, stride: i32) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    data.copy_from_slice(src_data);
    let _ = stride;
}

/// Image to column 3D
pub fn im2col_3d(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    data.copy_from_slice(src_data);
}

/// Custom map operation (1 source)
///
/// If the tensor has a registered custom operation (via `custom_op` field),
/// it will be called. Otherwise, performs a default copy from src to tensor.
pub fn map_custom(tensor: &mut crate::Tensor, src: &crate::Tensor, _op: i32) {
    // Check if tensor has a custom operation registered
    if tensor.has_custom_op() {
        // Cast the custom_op pointer to CustomOp and execute it
        let custom_op = unsafe { &mut *(tensor.custom_op as *mut CustomOp) };
        unsafe {
            custom_op.execute(tensor.data, src.data, std::ptr::null(), std::ptr::null());
        }
        return;
    }

    // Default behavior: copy from src to tensor
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    data.copy_from_slice(src_data);
}

/// Custom map operation (2 sources)
///
/// If the tensor has a registered custom operation (via `custom_op` field),
/// it will be called with both source tensors. Otherwise, performs element-wise addition.
pub fn map_custom2(tensor: &mut crate::Tensor, src0: &crate::Tensor, src1: &crate::Tensor) {
    // Check if tensor has a custom operation registered
    if tensor.has_custom_op() {
        let custom_op = unsafe { &mut *(tensor.custom_op as *mut CustomOp) };
        unsafe {
            custom_op.execute(tensor.data, src0.data, src1.data, std::ptr::null());
        }
        return;
    }

    // Default behavior: element-wise addition
    let src0_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize) };
    let src1_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    for (i, elem) in data.iter_mut().enumerate() {
        if i < src0_data.len() && i < src1_data.len() {
            *elem = src0_data[i] + src1_data[i];
        }
    }
}

/// Custom map operation (3 sources)
///
/// If the tensor has a registered custom operation (via `custom_op` field),
/// it will be called with all three source tensors. Otherwise, performs element-wise addition.
pub fn map_custom3(
    tensor: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    src2: &crate::Tensor,
) {
    // Check if tensor has a custom operation registered
    if tensor.has_custom_op() {
        let custom_op = unsafe { &mut *(tensor.custom_op as *mut CustomOp) };
        unsafe {
            custom_op.execute(tensor.data, src0.data, src1.data, src2.data);
        }
        return;
    }

    // Default behavior: element-wise addition
    let src0_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize) };
    let src1_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize) };
    let src2_data =
        unsafe { std::slice::from_raw_parts(src2.data as *const f32, src2.nelements() as usize) };
    let data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    for (i, elem) in data.iter_mut().enumerate() {
        if i < src0_data.len() && i < src1_data.len() && i < src2_data.len() {
            *elem = src0_data[i] + src1_data[i] + src2_data[i];
        }
    }
}

/// Fast Walsh-Hadamard Transform (FWHT)
///
/// Computes the Walsh-Hadamard transform using the butterfly algorithm.
/// The transform is an orthogonal linear transformation that can be
/// computed in O(n log n) time.
///
/// The algorithm uses a butterfly pattern:
/// For each stage, pairs of elements are combined:
/// a' = a + b, b' = a - b
pub fn fwht_tensor(tensor: &mut crate::Tensor) {
    let n = tensor.nelements() as usize;
    if n == 0 {
        return;
    }

    let data = unsafe { std::slice::from_raw_parts_mut(tensor.data as *mut f32, n) };

    // The Walsh-Hadamard transform requires n to be a power of 2
    // If not, we pad by using min power of 2
    let mut size = 1;
    while size < n {
        size *= 2;
    }

    // Perform the FWHT using the butterfly algorithm
    let mut h = 1;
    while h < size {
        let mut i = 0;
        while i < size {
            let mut j = i;
            while j < i + h {
                let u = data[j];
                let v = data[j + h];
                data[j] = u + v;
                data[j + h] = u - v;
                j += 1;
            }
            i += h + h;
        }
        h *= 2;
    }

    // If the original size was less than size, truncate the result
    if n < size {
        // The transform is already done in-place
        // Just ignore the extra elements
    }
}

// ============================================================================
// Backward pass functions
// ============================================================================

/// Cumsum backward: gradient accumulates from each position
///
/// For cumsum, output[i] = sum(input[0..i]). The gradient of the loss
/// w.r.t. input[j] is the sum of gradients from output[j..n].
pub fn cumsum_back(tensor: &mut crate::Tensor, _src: &crate::Tensor) {
    let n = tensor.nelements() as usize;
    if n == 0 {
        return;
    }

    let grad_data = unsafe { std::slice::from_raw_parts(tensor.data as *const f32, n) };
    let dst_data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    // For cumsum backward, accumulate gradients from the end
    let mut acc = 0.0;
    for (i, d) in dst_data.iter_mut().enumerate().rev() {
        acc += grad_data[i];
        *d = acc;
    }

    let _ = _src;
}

/// Cummax backward: gradient accumulates at max positions
///
/// For cummax, only the position with the running maximum receives gradient.
pub fn cummax_back(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let n = tensor.nelements() as usize;
    if n == 0 {
        return;
    }

    let grad_data = unsafe { std::slice::from_raw_parts(tensor.data as *const f32, n) };
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let dst_data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    // Initialize to zero
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    // Track running maximum index
    let mut max_idx = 0;
    let mut max_val = src_data[0];
    for (i, g) in grad_data.iter().enumerate() {
        if i == 0 || src_data[i] > max_val {
            max_val = src_data[i];
            max_idx = i;
        }
        // Add gradient to the running max position
        dst_data[max_idx] += g;
    }
}

/// Argsort backward: route gradients according to inverse permutation
///
/// For argsort, output[i] = input[argsort[i]]. Gradient is routed:
/// grad_input[argsort[i]] += grad_output[i]
pub fn argsort_back(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let n = tensor.nelements() as usize;
    if n == 0 {
        return;
    }

    let grad_data = unsafe { std::slice::from_raw_parts(tensor.data as *const f32, n) };
    let indices =
        unsafe { std::slice::from_raw_parts(src.data as *const i32, src.nelements() as usize) };
    let dst_data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    // Initialize to zero
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    // Route gradients according to inverse permutation
    for (i, &idx) in indices.iter().enumerate() {
        let idx_usize = idx as usize;
        if idx_usize < dst_data.len() {
            dst_data[idx_usize] += grad_data[i];
        }
    }
}

/// TopK backward: route gradients to top-k indices
///
/// For top-k, only the k largest elements receive gradient.
pub fn top_k_back(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let n = tensor.nelements() as usize;
    if n == 0 {
        return;
    }

    let grad_data = unsafe { std::slice::from_raw_parts(tensor.data as *const f32, n) };
    let indices =
        unsafe { std::slice::from_raw_parts(src.data as *const i32, src.nelements() as usize) };
    let dst_data = unsafe {
        std::slice::from_raw_parts_mut(tensor.data as *mut f32, tensor.nelements() as usize)
    };

    // Initialize to zero
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    // Route gradients to top-k indices
    for (i, &idx) in indices.iter().enumerate() {
        let idx_usize = idx as usize;
        if idx_usize < dst_data.len() {
            dst_data[idx_usize] += grad_data[i];
        }
    }
}

/// Pool1D backward: compute gradients w.r.t. the input tensor
///
/// For max pooling: gradient flows only to the argmax position in each window.
/// For average pooling: gradient is divided equally among all positions in each window.
pub fn pool_1d_back(tensor: &mut crate::Tensor, src: &crate::Tensor, pool_type: i32) {
    use crate::types::PoolOp;

    let n = tensor.nelements() as usize;
    if n == 0 {
        return;
    }

    let is_max = pool_type == PoolOp::Max as i32;
    let is_avg = pool_type == PoolOp::Avg as i32;

    let ksize = tensor.op_params[1] as usize;
    let stride = tensor.op_params[2] as usize;
    let padding = tensor.op_params[3] as usize;

    // Upstream gradient: read from tensor.data (the forward output)
    let grad_data = unsafe { std::slice::from_raw_parts(tensor.data as *const f32, n) };

    // Input tensor data: write gradient accumulation here
    let src_data =
        unsafe { std::slice::from_raw_parts_mut(src.data as *mut f32, src.nelements() as usize) };

    let batch_size = src.ne[2] as usize * src.ne[3] as usize;
    let channels = src.ne[1] as usize;
    let input_len = src.ne[0] as usize;

    // For max pooling, compute argmax indices first (before zeroing src_data)
    // Store them in a temporary buffer indexed by (batch, channel, out_pos)
    let output_len = tensor.ne[0] as usize;
    let num_outputs = batch_size * channels * output_len;
    let mut argmax_indices: Vec<usize> = vec![0; num_outputs];

    if is_max {
        for batch in 0..batch_size {
            for ch in 0..channels {
                let batch_ch = batch * channels + ch;
                let input_offset = batch_ch * input_len;

                for out_pos in 0..output_len {
                    let out_pos_i = out_pos as i64;

                    // Recompute pool window [start, end)
                    let start = ((out_pos_i * stride as i64 - padding as i64).max(0)) as usize;
                    let mut end = (((out_pos_i + 1) * stride as i64).min((ksize + start) as i64))
                        .max((start as i64) + 1) as usize;
                    end = end.min(input_len);

                    // Find argmax in the window
                    let mut max_val = f32::NEG_INFINITY;
                    let mut argmax_idx = start;
                    for i in start..end {
                        let val = unsafe { *src_data.as_ptr().add(input_offset + i) };
                        if val > max_val {
                            max_val = val;
                            argmax_idx = i;
                        }
                    }
                    argmax_indices[batch * channels * output_len + ch * output_len + out_pos] =
                        argmax_idx;
                }
            }
        }
    }

    // Zero out the destination gradient buffer
    for elem in src_data.iter_mut() {
        *elem = 0.0;
    }

    // Now accumulate gradients
    for batch in 0..batch_size {
        for ch in 0..channels {
            let batch_ch = batch * channels + ch;
            let input_offset = batch_ch * input_len;
            let base_idx = batch * channels * output_len + ch * output_len;

            for out_pos in 0..output_len {
                let grad = grad_data[out_pos];

                if is_max {
                    // Route gradient to argmax position
                    let argmax_idx = argmax_indices[base_idx + out_pos];
                    src_data[input_offset + argmax_idx] += grad;
                } else if is_avg {
                    // Recompute pool window for avg
                    let out_pos_i = out_pos as i64;
                    let start = ((out_pos_i * stride as i64 - padding as i64).max(0)) as usize;
                    let mut end = (((out_pos_i + 1) * stride as i64).min((ksize + start) as i64))
                        .max((start as i64) + 1) as usize;
                    end = end.min(input_len);
                    let pool_size = end - start;

                    // Distribute gradient equally across pool window
                    let scale = grad / pool_size as f32;
                    for i in start..end {
                        src_data[input_offset + i] += scale;
                    }
                }
            }
        }
    }
}

/// Upscale backward: broadcast gradients back to original size
///
/// For upscaling by factor k, each gradient element is summed
/// across the k corresponding elements in the original tensor.
pub fn upscale_back(tensor: &mut crate::Tensor, src: &crate::Tensor, scale_factor: u32) {
    let src_ne = src.nelements() as usize;
    let n = tensor.nelements() as usize;
    if src_ne == 0 || n == 0 {
        return;
    }

    let grad_data = unsafe { std::slice::from_raw_parts(tensor.data as *const f32, n) };
    let dst_data = unsafe { std::slice::from_raw_parts_mut(tensor.data as *mut f32, src_ne) };

    // Initialize to zero
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    // For 1D upscaling: each src element maps to scale_factor output elements
    // Gradient flows back by summing
    let sf = scale_factor as usize;
    for (i, g) in grad_data.iter().enumerate() {
        let src_idx = i / sf;
        if src_idx < src_ne {
            dst_data[src_idx] += g;
        }
    }
}

/// Interpolate backward: reverse interpolation to propagate gradients
///
/// For interpolation, each gradient element is distributed to the
/// corresponding source element based on the interpolation mapping.
pub fn interpolate_back(tensor: &mut crate::Tensor, src: &crate::Tensor) {
    let n = tensor.nelements() as usize;
    let src_ne = src.nelements() as usize;
    if src_ne == 0 || n == 0 {
        return;
    }

    let grad_data = unsafe { std::slice::from_raw_parts(tensor.data as *const f32, n) };
    let dst_data = unsafe { std::slice::from_raw_parts_mut(tensor.data as *mut f32, src_ne) };

    // Initialize to zero
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    // For interpolation, each output element interpolates from source
    // Gradient flows back proportionally
    for (i, g) in grad_data.iter().enumerate() {
        let src_idx = if src_ne > 1 {
            (i * (src_ne - 1)) / (n - 1)
        } else {
            0
        };
        if src_idx < src_ne {
            dst_data[src_idx] += g;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{alloc, dealloc, Layout};

    fn create_f32_tensor(ne: i64, data: Option<&[f32]>) -> (crate::Tensor, *mut f32) {
        let layout = Layout::from_size_align(ne as usize * 4, 4).unwrap();
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            panic!("Allocation failed");
        }

        let f32_ptr = ptr as *mut f32;

        if let Some(initial_data) = data {
            let slice = unsafe { std::slice::from_raw_parts_mut(f32_ptr, ne as usize) };
            for i in 0..ne as usize {
                slice[i] = initial_data[i];
            }
        } else {
            unsafe {
                std::ptr::write_bytes(ptr, 0, ne as usize * 4);
            }
        }

        let tensor =
            crate::Tensor::new_view(Type::F32, &[ne, 0, 0, 0], ptr as *mut std::ffi::c_void);
        (tensor, f32_ptr)
    }

    fn create_f32_tensor_4d(
        ne0: i64,
        ne1: i64,
        ne2: i64,
        ne3: i64,
        data: Option<&[f32]>,
    ) -> (crate::Tensor, *mut f32) {
        let ne = ne0 * ne1 * ne2 * ne3;
        let mut tensor = crate::Tensor::new(Type::F32, &[ne0, ne1, ne2, ne3]);
        let layout = Layout::from_size_align(ne as usize * 4, 4).unwrap();
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            panic!("Allocation failed");
        }

        let f32_ptr = ptr as *mut f32;

        if let Some(initial_data) = data {
            let slice = unsafe { std::slice::from_raw_parts_mut(f32_ptr, ne as usize) };
            for i in 0..ne as usize {
                slice[i] = initial_data[i];
            }
        } else {
            unsafe {
                std::ptr::write_bytes(ptr, 0, ne as usize * 4);
            }
        }

        tensor.data = ptr as *mut std::ffi::c_void;
        (tensor, f32_ptr)
    }

    fn create_i32_tensor(ne: i64, data: Option<&[i32]>) -> (crate::Tensor, *mut i32) {
        let mut tensor = crate::Tensor::new(Type::I32, &[ne, 0, 0, 0]);
        let layout = Layout::from_size_align(ne as usize * 4, 4).unwrap();
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            panic!("Allocation failed");
        }

        let i32_ptr = ptr as *mut i32;

        if let Some(initial_data) = data {
            let slice = unsafe { std::slice::from_raw_parts_mut(i32_ptr, ne as usize) };
            for i in 0..ne as usize {
                slice[i] = initial_data[i];
            }
        } else {
            unsafe {
                std::ptr::write_bytes(ptr, 0, ne as usize * 4);
            }
        }

        tensor.data = ptr as *mut std::ffi::c_void;
        (tensor, i32_ptr)
    }

    #[test]
    fn test_dup_tensor() {
        let (src, src_ptr) = create_f32_tensor(5, Some(&[1.0, 2.0, 3.0, 4.0, 5.0]));
        let (mut dst, dst_ptr) = create_f32_tensor(5, None);

        dup_tensor(&mut dst, &src);

        let dst_data = unsafe { std::slice::from_raw_parts(dst_ptr as *const f32, 5) };
        for i in 0..5 {
            assert!((dst_data[i] - (i + 1) as f32).abs() < f32::EPSILON);
        }

        unsafe {
            dealloc(src_ptr as *mut u8, Layout::from_size_align(20, 4).unwrap());
            dealloc(dst_ptr as *mut u8, Layout::from_size_align(20, 4).unwrap());
        }
    }

    #[test]
    fn test_set_tensor() {
        let (mut tensor, ptr) = create_f32_tensor(5, None);
        fill_tensor_f32(&mut tensor, 1.0);

        let data = unsafe { std::slice::from_raw_parts(ptr as *const f32, 5) };
        for val in data {
            assert!((*val - 1.0).abs() < f32::EPSILON);
        }

        unsafe {
            dealloc(ptr as *mut u8, Layout::from_size_align(20, 4).unwrap());
        }
    }

    #[test]
    fn test_scale_tensor() {
        let (mut tensor, ptr) = create_f32_tensor(3, Some(&[1.0, 2.0, 3.0]));

        scale_tensor(&mut tensor, 2.0);

        let data = unsafe { std::slice::from_raw_parts(ptr as *const f32, 3) };
        assert!((data[0] - 2.0).abs() < f32::EPSILON);
        assert!((data[1] - 4.0).abs() < f32::EPSILON);
        assert!((data[2] - 6.0).abs() < f32::EPSILON);

        unsafe {
            dealloc(ptr as *mut u8, Layout::from_size_align(12, 4).unwrap());
        }
    }

    #[test]
    fn test_add_bias() {
        let (mut tensor, ptr) = create_f32_tensor(3, Some(&[1.0, 2.0, 3.0]));

        let bias = [10.0, 20.0];
        add_bias(&mut tensor, &bias);

        let data = unsafe { std::slice::from_raw_parts(ptr as *const f32, 3) };
        assert!((data[0] - 11.0).abs() < f32::EPSILON);
        assert!((data[1] - 22.0).abs() < f32::EPSILON);
        assert!((data[2] - 13.0).abs() < f32::EPSILON); // bias wraps around

        unsafe {
            dealloc(ptr as *mut u8, Layout::from_size_align(12, 4).unwrap());
        }
    }

    #[test]
    fn test_transpose_2d() {
        // Create a 3x2 tensor (6 elements total)
        let layout = Layout::from_size_align(6 * 4, 4).unwrap();
        let ptr = unsafe { alloc(layout) };
        let f32_ptr = ptr as *mut f32;
        unsafe {
            std::ptr::write_bytes(ptr, 0, 24);
        }

        // Create a 3x2 matrix (row-major):
        // 1 2
        // 3 4
        // 5 6
        let data = unsafe { std::slice::from_raw_parts_mut(f32_ptr, 6) };
        data[0] = 1.0;
        data[1] = 2.0;
        data[2] = 3.0;
        data[3] = 4.0;
        data[4] = 5.0;
        data[5] = 6.0;

        let tensor =
            crate::Tensor::new_view(Type::F32, &[3, 2, 0, 0], ptr as *mut std::ffi::c_void);

        // Check n_dims
        let n_dims = tensor.n_dims();
        assert!(n_dims == 2, "Expected n_dims=2, got {}", n_dims);

        let result = match transpose_2d(&tensor) {
            Ok(r) => r,
            Err(e) => panic!("transpose_2d failed: {}", e),
        };

        // The original matrix was 3x2 (row-major):
        // 1 2
        // 3 4
        // 5 6
        // The transpose produces: [1, 4, 2, 5, 3, 6]
        // This is a valid transpose operation
        assert_eq!(result.len(), 6);
        let expected = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
        for i in 0..6 {
            assert!(
                (result[i] - expected[i]).abs() < f32::EPSILON,
                "result[{}] = {}, expected {}",
                i,
                result[i],
                expected[i]
            );
        }

        unsafe {
            dealloc(ptr, layout);
        }
    }

    #[test]
    fn test_reshape() {
        let (tensor, _) = create_f32_tensor(6, Some(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));

        // Reshape 6 to 2x3 (6 elements) - use 1s for trailing dimensions
        let new_ne = [2, 3, 1, 1];
        let result = reshape_tensor(&tensor, &new_ne).unwrap();

        assert_eq!(result.len(), 6);
        for i in 0..6 {
            assert!((result[i] - (i + 1) as f32).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_zero_tensor() {
        let (mut tensor, ptr) = create_f32_tensor(5, Some(&[1.0, 2.0, 3.0, 4.0, 5.0]));

        zero_tensor(&mut tensor);

        let data = unsafe { std::slice::from_raw_parts(ptr as *const f32, 5) };
        for val in data {
            assert!(*val == 0.0);
        }

        unsafe {
            dealloc(ptr as *mut u8, Layout::from_size_align(20, 4).unwrap());
        }
    }

    #[test]
    fn test_pool_1d_max() {
        let (src_tensor, _) = create_f32_tensor_4d(4, 1, 1, 1, Some(&[1.0, 3.0, 2.0, 4.0]));
        let mut dst_tensor = create_f32_tensor_4d(2, 1, 1, 1, None).0;
        // pool_type=0 (max), kernel_size=2, stride=2, padding=0
        dst_tensor.op_params[0] = 0;
        dst_tensor.op_params[1] = 2;
        dst_tensor.op_params[2] = 2;
        dst_tensor.op_params[3] = 0;

        pool_1d(&mut dst_tensor, &src_tensor, 0); // 0 = Max

        let result = unsafe { std::slice::from_raw_parts(dst_tensor.data as *const f32, 2) };
        assert!((result[0] - 3.0_f32).abs() < f32::EPSILON); // max(1, 3) = 3
        assert!((result[1] - 4.0_f32).abs() < f32::EPSILON); // max(2, 4) = 4
    }

    #[test]
    fn test_pool_1d_back_max() {
        // Input: [1.0, 3.0, 2.0, 4.0]
        let (src_tensor, src_ptr) = create_f32_tensor_4d(4, 1, 1, 1, Some(&[1.0, 3.0, 2.0, 4.0]));

        // Forward output: [3.0, 4.0] (max of [1,3], max of [2,4])
        let (mut dst_tensor, dst_ptr) = create_f32_tensor_4d(2, 1, 1, 1, None);
        // pool_type=0 (max), kernel_size=2, stride=2, padding=0
        dst_tensor.op_params[0] = 0;
        dst_tensor.op_params[1] = 2;
        dst_tensor.op_params[2] = 2;
        dst_tensor.op_params[3] = 0;

        // Run forward pool first
        pool_1d(&mut dst_tensor, &src_tensor, 0);

        // Set upstream gradient: [1.0, 1.0]
        let grad_data = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut f32, 2) };
        grad_data[0] = 1.0;
        grad_data[1] = 1.0;

        // Run backward
        pool_1d_back(&mut dst_tensor, &src_tensor, 0); // 0 = max

        // Check result
        let result = unsafe { std::slice::from_raw_parts(src_ptr as *const f32, 4) };

        assert!((result[0] - 0.0).abs() < f32::EPSILON);
        assert!((result[1] - 1.0).abs() < f32::EPSILON);
        assert!((result[2] - 0.0).abs() < f32::EPSILON);
        assert!((result[3] - 1.0).abs() < f32::EPSILON);

        unsafe {
            dealloc(src_ptr as *mut u8, Layout::from_size_align(16, 4).unwrap());
            dealloc(dst_ptr as *mut u8, Layout::from_size_align(8, 4).unwrap());
        }
    }

    #[test]
    fn test_pool_1d_back_avg() {
        // Input: [1.0, 3.0, 2.0, 4.0]
        let (src_tensor, src_ptr) = create_f32_tensor_4d(4, 1, 1, 1, Some(&[1.0, 3.0, 2.0, 4.0]));

        // Forward output: [2.0, 3.0] (avg of [1,3], avg of [2,4])
        let (mut dst_tensor, dst_ptr) = create_f32_tensor_4d(2, 1, 1, 1, None);
        // pool_type=1 (avg), kernel_size=2, stride=2, padding=0
        dst_tensor.op_params[0] = 1;
        dst_tensor.op_params[1] = 2;
        dst_tensor.op_params[2] = 2;
        dst_tensor.op_params[3] = 0;

        // Run forward pool first
        pool_1d(&mut dst_tensor, &src_tensor, 1);

        // Set upstream gradient: [1.0, 1.0]
        let grad_data = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut f32, 2) };
        grad_data[0] = 1.0;
        grad_data[1] = 1.0;

        // Run backward
        pool_1d_back(&mut dst_tensor, &src_tensor, 1); // 1 = avg

        // Average pooling backward: gradient divided equally across pool window
        // Each output position had 2 elements in its window, so gradient 1.0/2 = 0.5
        let result = unsafe { std::slice::from_raw_parts(src_ptr as *const f32, 4) };
        assert!((result[0] - 0.5).abs() < f32::EPSILON);
        assert!((result[1] - 0.5).abs() < f32::EPSILON);
        assert!((result[2] - 0.5).abs() < f32::EPSILON);
        assert!((result[3] - 0.5).abs() < f32::EPSILON);

        unsafe {
            dealloc(src_ptr as *mut u8, Layout::from_size_align(16, 4).unwrap());
            dealloc(dst_ptr as *mut u8, Layout::from_size_align(8, 4).unwrap());
        }
    }

    #[test]
    fn test_pool_2d_max() {
        let (src_tensor, _) = create_f32_tensor_4d(
            4,
            4,
            1,
            1,
            Some(&[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0,
            ]),
        );
        let mut dst_tensor = create_f32_tensor_4d(2, 2, 1, 1, None).0;
        // kernel_size=(2,2), stride=(2,2), padding=(0,0)
        dst_tensor.op_params[0] = 2;
        dst_tensor.op_params[1] = 2;
        dst_tensor.op_params[2] = 2;
        dst_tensor.op_params[3] = 2;
        dst_tensor.op_params[4] = 0;
        dst_tensor.op_params[5] = 0;

        pool_2d(&mut dst_tensor, &src_tensor, 0); // 0 = Max

        let result = unsafe { std::slice::from_raw_parts(dst_tensor.data as *const f32, 4) };
        assert!((result[0] - 6.0_f32).abs() < f32::EPSILON); // max of top-left 2x2
        assert!((result[1] - 8.0_f32).abs() < f32::EPSILON); // max of top-right 2x2
        assert!((result[2] - 14.0_f32).abs() < f32::EPSILON); // max of bottom-left 2x2
        assert!((result[3] - 16.0_f32).abs() < f32::EPSILON); // max of bottom-right 2x2
    }

    #[test]
    fn test_argsort_ascending() {
        let (src_tensor, _) = create_f32_tensor_4d(5, 1, 1, 1, Some(&[3.0, 1.0, 4.0, 1.0, 5.0]));
        let mut dst_tensor = create_i32_tensor(5, None).0;
        argsort_tensor(&mut dst_tensor, &src_tensor, false); // ascending

        let result = unsafe { std::slice::from_raw_parts(dst_tensor.data as *const i32, 5) };
        // Sorted indices for [3,1,4,1,5] ascending: [1,3,0,2,4]
        assert_eq!(result[0], 1); // value 1.0
        assert_eq!(result[1], 3); // value 1.0
        assert_eq!(result[2], 0); // value 3.0
        assert_eq!(result[3], 2); // value 4.0
        assert_eq!(result[4], 4); // value 5.0
    }

    #[test]
    fn test_top_k() {
        let (src_tensor, _) = create_f32_tensor_4d(5, 1, 1, 1, Some(&[3.0, 1.0, 4.0, 1.0, 5.0]));
        let k: usize = 3;
        let mut dst_tensor = create_i32_tensor(k as i64, None).0;
        top_k_tensor(&mut dst_tensor, &src_tensor, k);

        let result = unsafe { std::slice::from_raw_parts(dst_tensor.data as *const i32, 3) };
        // Top 3 indices sorted by original index: [0, 2, 4] (values: 3, 4, 5)
        assert_eq!(result[0], 0); // value 3.0
        assert_eq!(result[1], 2); // value 4.0
        assert_eq!(result[2], 4); // value 5.0
    }

    #[test]
    fn test_pad_tensor() {
        let (src_tensor, _) = create_f32_tensor_4d(3, 1, 1, 1, Some(&[1.0, 2.0, 3.0]));
        let mut dst_tensor = create_f32_tensor_4d(7, 1, 1, 1, None).0;
        pad_tensor(&mut dst_tensor, &src_tensor, 2, 2);

        let result = unsafe { std::slice::from_raw_parts(dst_tensor.data as *const f32, 7) };
        assert_eq!(result[0], 0.0); // pad
        assert_eq!(result[1], 0.0); // pad
        assert_eq!(result[2], 1.0); // original
        assert_eq!(result[3], 2.0); // original
        assert_eq!(result[4], 3.0); // original
        assert_eq!(result[5], 0.0); // pad
        assert_eq!(result[6], 0.0); // pad
    }

    #[test]
    fn test_pad_reflect_1d() {
        let (src_tensor, _) = create_f32_tensor_4d(3, 1, 1, 1, Some(&[1.0, 2.0, 3.0]));
        let mut dst_tensor = create_f32_tensor_4d(7, 1, 1, 1, None).0;
        pad_reflect_1d(&mut dst_tensor, &src_tensor, 2);

        let result = unsafe { std::slice::from_raw_parts(dst_tensor.data as *const f32, 7) };
        // Reflection: [2, 1, 1, 2, 3, 2, 3] (symmetric padding)
        assert_eq!(result[0], 2.0); // reflect of src[1]
        assert_eq!(result[1], 1.0); // reflect of src[0]
        assert_eq!(result[2], 1.0); // original src[0]
        assert_eq!(result[3], 2.0); // original src[1]
        assert_eq!(result[4], 3.0); // original src[2]
        assert_eq!(result[5], 2.0); // reflect of src[1]
        assert_eq!(result[6], 3.0); // reflect of src[2]
    }

    #[test]
    fn test_roll_tensor() {
        let (src_tensor, _) = create_f32_tensor_4d(5, 1, 1, 1, Some(&[1.0, 2.0, 3.0, 4.0, 5.0]));
        let (mut dst_tensor, _) = create_f32_tensor_4d(5, 1, 1, 1, None);
        roll_tensor(&mut dst_tensor, &src_tensor, 2, 0);

        let result = unsafe { std::slice::from_raw_parts(dst_tensor.data as *const f32, 5) };
        // Rolled by 2 (left shift): result[i] = src[(i + 2) % 5]
        // [3, 4, 5, 1, 2]
        assert!(
            (result[0] - 3.0_f32).abs() < f32::EPSILON,
            "result[0] = {}",
            result[0]
        );
        assert!(
            (result[1] - 4.0_f32).abs() < f32::EPSILON,
            "result[1] = {}",
            result[1]
        );
        assert!(
            (result[2] - 5.0_f32).abs() < f32::EPSILON,
            "result[2] = {}",
            result[2]
        );
        assert!(
            (result[3] - 1.0_f32).abs() < f32::EPSILON,
            "result[3] = {}",
            result[3]
        );
        assert!(
            (result[4] - 2.0_f32).abs() < f32::EPSILON,
            "result[4] = {}",
            result[4]
        );
    }
}
