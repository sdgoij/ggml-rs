//! Normalization operations implementation
//!
//! This module contains the actual computation logic for normalization operations,
//! mirroring the functionality found in `ggml/src/ggml-cpu/ops.cpp`.

use crate::types::{NormalizationOp, Type};
use crate::Fp16;

/// Execute a normalization operation on a tensor
pub fn execute_normalization(
    dst: &mut crate::Tensor,
    op: NormalizationOp,
    src: &crate::Tensor,
    eps: f32,
) {
    match src.type_ {
        Type::F32 => {
            execute_normalization_f32(dst, op, src, eps);
        }
        Type::F16 => {
            execute_normalization_f16(dst, op, src, eps);
        }
        Type::BF16 => {
            execute_normalization_bf16(dst, op, src, eps);
        }
        _ => {
            // For quantized types, dequantize first
            execute_normalization_generic(dst, op, src, eps);
        }
    }
}

/// Execute normalization operation on F32 data
fn execute_normalization_f32(
    dst: &mut crate::Tensor,
    op: NormalizationOp,
    src: &crate::Tensor,
    eps: f32,
) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };

    match op {
        NormalizationOp::Norm => {
            execute_layer_norm_f32(dst, src, src_data, eps, false);
        }
        NormalizationOp::RMSNorm => {
            execute_rms_norm_f32(dst, src, src_data, eps);
        }
        NormalizationOp::LayerNorm => {
            execute_layer_norm_f32(dst, src, src_data, eps, true);
        }
        NormalizationOp::LayerNormBack => {
            execute_layer_norm_back_f32(dst, src, eps);
        }
        NormalizationOp::GroupNorm => {
            execute_group_norm_f32(dst, src, src_data, eps);
        }
        NormalizationOp::GroupNormBack => {
            execute_group_norm_back_f32(dst, src, eps);
        }
        NormalizationOp::L2Norm => {
            execute_l2_norm_f32(dst, src, src_data, eps);
        }
        NormalizationOp::L2NormBack => {
            execute_l2_norm_back_f32(dst, src, eps);
        }
        NormalizationOp::RMSNormBack => {
            execute_rms_norm_back_f32(dst, src, eps);
        }
    }
}

/// Execute normalization operation on F16 data
fn execute_normalization_f16(
    dst: &mut crate::Tensor,
    op: NormalizationOp,
    src: &crate::Tensor,
    eps: f32,
) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const u16, src.nelements() as usize) };

    match op {
        NormalizationOp::RMSNorm => {
            // Convert to f32, compute, convert back
            let f32_data: Vec<f32> = src_data.iter().map(|&x| Fp16(x).to_f32()).collect();
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize)
            };

            let _ne = src.ne[0];
            let n_dims = src.n_dims();

            if n_dims >= 2 {
                let channels = src.ne[n_dims - 2];
                let channel_size = src.ne[n_dims - 1];

                for c in 0..channels {
                    let start = c * channel_size;
                    let end = start + channel_size;
                    let channel_data = &f32_data[(start as usize)..(end as usize)];

                    let rms = (channel_data.iter().map(|x| x * x).sum::<f32>()
                        / (channel_size as f32))
                        .sqrt();

                    let scale = 1.0 / (rms + eps);

                    for i in 0..channel_size {
                        dst_data[(start + i) as usize] =
                            Fp16::from_f32(channel_data[i as usize] * scale).0;
                    }
                }
            }
        }
        NormalizationOp::LayerNormBack => {
            execute_layer_norm_back_f16(dst, src, eps);
        }
        NormalizationOp::RMSNormBack => {
            execute_rms_norm_back_f16(dst, src, eps);
        }
        NormalizationOp::GroupNorm => {
            let f32_data: Vec<f32> = src_data.iter().map(|&x| Fp16(x).to_f32()).collect();
            execute_group_norm_f16(dst, src, &f32_data, eps);
        }
        NormalizationOp::GroupNormBack => {
            execute_group_norm_back_f16(dst, src, eps);
        }
        NormalizationOp::L2Norm => {
            let f32_data: Vec<f32> = src_data.iter().map(|&x| Fp16(x).to_f32()).collect();
            execute_l2_norm_f16(dst, src, &f32_data, eps);
        }
        NormalizationOp::L2NormBack => {
            execute_l2_norm_back_f16(dst, src, eps);
        }
        _ => {
            let _ = (dst, op, src, eps);
        }
    }
}

/// Execute GroupNorm forward on F16 data
fn execute_group_norm_f16(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,
    src_data: &[f32],
    eps: f32,
) {
    let n_dims = src.n_dims();
    if n_dims < 3 {
        return;
    }
    let n_channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];
    let n_groups = if src.op_params[0] > 0 {
        src.op_params[0] as usize
    } else {
        n_channels as usize
    };
    let n_channels_per_group = n_channels.unsigned_abs() as usize / n_groups;

    for g in 0..n_groups {
        let start = g * n_channels_per_group;
        let end = (start + n_channels_per_group).min(n_channels.unsigned_abs() as usize);
        let total_elements = (end - start) as i64 * channel_size;

        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for c in start..end {
            let cs = (c as i64) * channel_size;
            let channel_data = &src_data[cs as usize..(cs + channel_size) as usize];
            for &x in channel_data {
                sum += x;
                sum_sq += x * x;
            }
        }
        let mean = sum / (total_elements as f32);
        let variance = sum_sq / (total_elements as f32) - mean * mean;
        let inv_stdev = 1.0 / (variance + eps).sqrt();

        for c in start..end {
            let cs = (c as i64) * channel_size;
            let channel_data = &src_data[cs as usize..(cs + channel_size) as usize];
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize)
            };
            for i in 0..channel_size {
                let val = (channel_data[i as usize] - mean) * inv_stdev;
                dst_data[(cs + i) as usize] = Fp16::from_f32(val).0;
            }
        }
    }
}

/// Execute L2Norm forward on F16 data
fn execute_l2_norm_f16(dst: &mut crate::Tensor, src: &crate::Tensor, src_data: &[f32], eps: f32) {
    let n_dims = src.n_dims();
    if n_dims < 2 {
        return;
    }
    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize) };

    for c in 0..channels {
        let start = c * channel_size;
        let channel_data = &src_data[start as usize..(start + channel_size) as usize];
        let norm = (channel_data.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
        let scale = 1.0 / norm;
        for i in 0..channel_size {
            dst_data[(start + i) as usize] = Fp16::from_f32(channel_data[i as usize] * scale).0;
        }
    }
}

/// Execute RMSNorm backward on F16 data
fn execute_rms_norm_back_f16(dst: &mut crate::Tensor, src: &crate::Tensor, _eps: f32) {
    let n_dims = src.n_dims();
    if n_dims < 2 {
        return;
    }

    let n_elements = src.nelements() as usize;
    let src_data_u16 = unsafe { std::slice::from_raw_parts(src.data as *const u16, n_elements) };
    let x_f32: Vec<f32> = src_data_u16.iter().map(|&x| Fp16(x).to_f32()).collect();
    let dy_data = unsafe {
        std::slice::from_raw_parts(
            dst.grad as *const f32,
            n_elements.min(dst.nelements() as usize),
        )
    };
    let grad_data = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut u16, n_elements) };

    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    for c in 0..channels {
        let start = c * channel_size;
        let channel_x = &x_f32[start as usize..(start + channel_size) as usize];
        let channel_dy = &dy_data[start as usize..(start + channel_size) as usize];
        let n = channel_size as f32;

        let rms = (channel_x.iter().map(|x| x * x).sum::<f32>() / n).sqrt();
        let inv_norm = 1.0 / rms;
        let norm3 = rms * rms * rms;
        let dot_x_dy: f32 = channel_x
            .iter()
            .zip(channel_dy.iter())
            .map(|(&xi, &dyi)| xi * dyi)
            .sum();

        for i in 0..channel_size {
            let dx_i = channel_dy[i as usize] * inv_norm - channel_x[i as usize] * dot_x_dy / norm3;
            grad_data[(start + i) as usize] = Fp16::from_f32(dx_i).0;
        }
    }
}

/// Execute GroupNorm backward on F16 data
fn execute_group_norm_back_f16(dst: &mut crate::Tensor, src: &crate::Tensor, eps: f32) {
    let n_dims = src.n_dims();
    if n_dims < 3 {
        return;
    }

    let n_elements = src.nelements() as usize;
    let src_data_u16 = unsafe { std::slice::from_raw_parts(src.data as *const u16, n_elements) };
    let x_f32: Vec<f32> = src_data_u16.iter().map(|&x| Fp16(x).to_f32()).collect();
    let dy_data = unsafe {
        std::slice::from_raw_parts(
            dst.grad as *const f32,
            n_elements.min(dst.nelements() as usize),
        )
    };
    let grad_data = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut u16, n_elements) };

    let n_channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];
    let n_groups = if src.op_params[0] > 0 {
        src.op_params[0] as usize
    } else {
        n_channels as usize
    };

    let grad_f32 = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut f32, n_elements) };

    normalize_group_back(
        &x_f32,
        dy_data,
        grad_f32,
        eps,
        n_groups,
        n_channels as usize,
        channel_size as usize,
    );
    for i in 0..n_elements {
        grad_data[i] = Fp16::from_f32(grad_f32[i]).0;
    }
}

/// Execute L2Norm backward on F16 data
fn execute_l2_norm_back_f16(dst: &mut crate::Tensor, src: &crate::Tensor, eps: f32) {
    let n_dims = src.n_dims();
    if n_dims < 2 {
        return;
    }

    let n_elements = src.nelements() as usize;
    let src_data_u16 = unsafe { std::slice::from_raw_parts(src.data as *const u16, n_elements) };
    let x_f32: Vec<f32> = src_data_u16.iter().map(|&x| Fp16(x).to_f32()).collect();
    let dy_data = unsafe {
        std::slice::from_raw_parts(
            dst.grad as *const f32,
            n_elements.min(dst.nelements() as usize),
        )
    };
    let grad_data = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut u16, n_elements) };

    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    for c in 0..channels {
        let start = c * channel_size;
        let channel_x = &x_f32[start as usize..(start + channel_size) as usize];
        let channel_dy = &dy_data[start as usize..(start + channel_size) as usize];

        let norm = (channel_x.iter().map(|x_val| x_val * x_val).sum::<f32>() + eps).sqrt();
        let norm3 = norm * norm * norm;
        let dot_x_dy: f32 = channel_x
            .iter()
            .zip(channel_dy.iter())
            .map(|(&xi, &dyi)| xi * dyi)
            .sum();
        let inv_norm = 1.0 / norm;

        for i in 0..channel_size {
            let i_usize = i as usize;
            let dx_i = channel_dy[i_usize] * inv_norm - channel_x[i_usize] * dot_x_dy / norm3;
            grad_data[(start + i) as usize] = Fp16::from_f32(dx_i).0;
        }
    }
}

/// Execute normalization operation on BF16 data
fn execute_normalization_bf16(
    dst: &mut crate::Tensor,
    op: NormalizationOp,
    src: &crate::Tensor,
    eps: f32,
) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const u16, src.nelements() as usize) };

    match op {
        NormalizationOp::RMSNorm => {
            let f32_data: Vec<f32> = src_data
                .iter()
                .map(|&x| crate::Bf16 { bits: x }.to_f32())
                .collect();
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize)
            };

            let _ne = src.ne[0];
            let n_dims = src.n_dims();

            if n_dims >= 2 {
                let channels = src.ne[n_dims - 2];
                let channel_size = src.ne[n_dims - 1];

                for c in 0..channels {
                    let start = c * channel_size;
                    let end = start + channel_size;
                    let channel_data = &f32_data[(start as usize)..(end as usize)];

                    let rms = (channel_data.iter().map(|x| x * x).sum::<f32>()
                        / (channel_size as f32))
                        .sqrt();

                    let scale = 1.0 / (rms + eps);

                    for i in 0..channel_size {
                        dst_data[(start + i) as usize] =
                            crate::Bf16::from_f32(channel_data[i as usize] * scale).bits;
                    }
                }
            }
        }
        NormalizationOp::LayerNormBack => {
            execute_layer_norm_back_bf16(dst, src, eps);
        }
        NormalizationOp::RMSNormBack => {
            execute_rms_norm_back_bf16(dst, src, eps);
        }
        NormalizationOp::GroupNorm => {
            let f32_data: Vec<f32> = src_data
                .iter()
                .map(|&x| crate::Bf16 { bits: x }.to_f32())
                .collect();
            execute_group_norm_bf16(dst, src, &f32_data, eps);
        }
        NormalizationOp::GroupNormBack => {
            execute_group_norm_back_bf16(dst, src, eps);
        }
        NormalizationOp::L2Norm => {
            let f32_data: Vec<f32> = src_data
                .iter()
                .map(|&x| crate::Bf16 { bits: x }.to_f32())
                .collect();
            execute_l2_norm_bf16(dst, src, &f32_data, eps);
        }
        NormalizationOp::L2NormBack => {
            execute_l2_norm_back_bf16(dst, src, eps);
        }
        _ => {
            let _ = (dst, op, src, eps);
        }
    }
}

/// Execute GroupNorm forward on BF16 data
fn execute_group_norm_bf16(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,
    src_data: &[f32],
    eps: f32,
) {
    let n_dims = src.n_dims();
    if n_dims < 3 {
        return;
    }
    let n_channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];
    let n_groups = if src.op_params[0] > 0 {
        src.op_params[0] as usize
    } else {
        n_channels as usize
    };
    let n_channels_per_group = n_channels.unsigned_abs() as usize / n_groups;

    for g in 0..n_groups {
        let start = g * n_channels_per_group;
        let end = (start + n_channels_per_group).min(n_channels.unsigned_abs() as usize);
        let total_elements = (end - start) as i64 * channel_size;

        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for c in start..end {
            let cs = (c as i64) * channel_size;
            let channel_data = &src_data[cs as usize..(cs + channel_size) as usize];
            for &x in channel_data {
                sum += x;
                sum_sq += x * x;
            }
        }
        let mean = sum / (total_elements as f32);
        let variance = sum_sq / (total_elements as f32) - mean * mean;
        let inv_stdev = 1.0 / (variance + eps).sqrt();

        for c in start..end {
            let cs = (c as i64) * channel_size;
            let channel_data = &src_data[cs as usize..(cs + channel_size) as usize];
            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize)
            };
            for i in 0..channel_size {
                let val = (channel_data[i as usize] - mean) * inv_stdev;
                dst_data[(cs + i) as usize] = crate::Bf16::from_f32(val).bits;
            }
        }
    }
}

/// Execute L2Norm forward on BF16 data
fn execute_l2_norm_bf16(dst: &mut crate::Tensor, src: &crate::Tensor, src_data: &[f32], eps: f32) {
    let n_dims = src.n_dims();
    if n_dims < 2 {
        return;
    }
    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize) };

    for c in 0..channels {
        let start = c * channel_size;
        let channel_data = &src_data[start as usize..(start + channel_size) as usize];
        let norm = (channel_data.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
        let scale = 1.0 / norm;
        for i in 0..channel_size {
            dst_data[(start + i) as usize] =
                crate::Bf16::from_f32(channel_data[i as usize] * scale).bits;
        }
    }
}

/// Execute RMSNorm backward on BF16 data
fn execute_rms_norm_back_bf16(dst: &mut crate::Tensor, src: &crate::Tensor, _eps: f32) {
    let n_dims = src.n_dims();
    if n_dims < 2 {
        return;
    }

    let n_elements = src.nelements() as usize;
    let src_data_u16 = unsafe { std::slice::from_raw_parts(src.data as *const u16, n_elements) };
    let x_f32: Vec<f32> = src_data_u16
        .iter()
        .map(|&x| crate::Bf16 { bits: x }.to_f32())
        .collect();
    let dy_data = unsafe {
        std::slice::from_raw_parts(
            dst.grad as *const f32,
            n_elements.min(dst.nelements() as usize),
        )
    };
    let grad_data = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut u16, n_elements) };

    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    for c in 0..channels {
        let start = c * channel_size;
        let channel_x = &x_f32[start as usize..(start + channel_size) as usize];
        let channel_dy = &dy_data[start as usize..(start + channel_size) as usize];
        let n = channel_size as f32;

        let rms = (channel_x.iter().map(|x| x * x).sum::<f32>() / n).sqrt();
        let inv_norm = 1.0 / rms;
        let norm3 = rms * rms * rms;
        let dot_x_dy: f32 = channel_x
            .iter()
            .zip(channel_dy.iter())
            .map(|(&xi, &dyi)| xi * dyi)
            .sum();

        for i in 0..channel_size {
            let dx_i = channel_dy[i as usize] * inv_norm - channel_x[i as usize] * dot_x_dy / norm3;
            grad_data[(start + i) as usize] = crate::Bf16::from_f32(dx_i).bits;
        }
    }
}

/// Execute GroupNorm backward on BF16 data
fn execute_group_norm_back_bf16(dst: &mut crate::Tensor, src: &crate::Tensor, eps: f32) {
    let n_dims = src.n_dims();
    if n_dims < 3 {
        return;
    }

    let n_elements = src.nelements() as usize;
    let src_data_u16 = unsafe { std::slice::from_raw_parts(src.data as *const u16, n_elements) };
    let x_f32: Vec<f32> = src_data_u16
        .iter()
        .map(|&x| crate::Bf16 { bits: x }.to_f32())
        .collect();
    let dy_data = unsafe {
        std::slice::from_raw_parts(
            dst.grad as *const f32,
            n_elements.min(dst.nelements() as usize),
        )
    };
    let grad_data = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut u16, n_elements) };

    let n_channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];
    let n_groups = if src.op_params[0] > 0 {
        src.op_params[0] as usize
    } else {
        n_channels as usize
    };

    let grad_f32 = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut f32, n_elements) };

    normalize_group_back(
        &x_f32,
        dy_data,
        grad_f32,
        eps,
        n_groups,
        n_channels as usize,
        channel_size as usize,
    );
    for i in 0..n_elements {
        grad_data[i] = crate::Bf16::from_f32(grad_f32[i]).bits;
    }
}

/// Execute L2Norm backward on BF16 data
fn execute_l2_norm_back_bf16(dst: &mut crate::Tensor, src: &crate::Tensor, eps: f32) {
    let n_dims = src.n_dims();
    if n_dims < 2 {
        return;
    }

    let n_elements = src.nelements() as usize;
    let src_data_u16 = unsafe { std::slice::from_raw_parts(src.data as *const u16, n_elements) };
    let x_f32: Vec<f32> = src_data_u16
        .iter()
        .map(|&x| crate::Bf16 { bits: x }.to_f32())
        .collect();
    let dy_data = unsafe {
        std::slice::from_raw_parts(
            dst.grad as *const f32,
            n_elements.min(dst.nelements() as usize),
        )
    };
    let grad_data = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut u16, n_elements) };

    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    for c in 0..channels {
        let start = c * channel_size;
        let channel_x = &x_f32[start as usize..(start + channel_size) as usize];
        let channel_dy = &dy_data[start as usize..(start + channel_size) as usize];

        let norm = (channel_x.iter().map(|x_val| x_val * x_val).sum::<f32>() + eps).sqrt();
        let norm3 = norm * norm * norm;
        let dot_x_dy: f32 = channel_x
            .iter()
            .zip(channel_dy.iter())
            .map(|(&xi, &dyi)| xi * dyi)
            .sum();
        let inv_norm = 1.0 / norm;

        for i in 0..channel_size {
            let i_usize = i as usize;
            let dx_i = channel_dy[i_usize] * inv_norm - channel_x[i_usize] * dot_x_dy / norm3;
            grad_data[(start + i) as usize] = crate::Bf16::from_f32(dx_i).bits;
        }
    }
}

/// Execute normalization operation on generic (quantized) data
fn execute_normalization_generic(
    dst: &mut crate::Tensor,
    op: NormalizationOp,
    src: &crate::Tensor,
    eps: f32,
) {
    // For quantized types, dequantize first, compute, then quantize back
    match op {
        NormalizationOp::LayerNormBack => {
            execute_layer_norm_back_generic(dst, src, eps);
        }
        NormalizationOp::GroupNormBack => {
            execute_group_norm_back_generic(dst, src, eps);
        }
        NormalizationOp::L2NormBack => {
            execute_l2_norm_back_generic(dst, src, eps);
        }
        _ => {
            let _ = (dst, op, src, eps);
        }
    }
}

/// Execute LayerNorm backward pass in F32
///
/// Computes the gradient of the loss with respect to the input x,
/// given the gradient of the loss with respect to the output y.
///
/// For LayerNorm: `y = (x - mean) / sqrt(var + eps)`
/// The backward formula is:
/// `dx = (1 / (N * std)) * (N * dy - sum(dy) - x_hat * sum(dy * x_hat))`
///
/// # Arguments
/// * `dst` - Forward output tensor (contains upstream gradient in `.grad`)
/// * `src` - Forward input tensor (gradient will be written to `.grad`)
/// * `eps` - Epsilon for numerical stability
fn execute_layer_norm_back_f32(dst: &mut crate::Tensor, src: &crate::Tensor, eps: f32) {
    let n_dims = src.n_dims();

    if n_dims < 2 {
        return;
    }

    // Read upstream gradient dy from dst.grad
    let n_elements = src.nelements() as usize;
    let dy_data = unsafe {
        std::slice::from_raw_parts(
            dst.grad as *const f32,
            n_elements.min(dst.nelements() as usize),
        )
    };

    // Read forward input x from src.data
    let x_data = unsafe { std::slice::from_raw_parts(src.data as *const f32, n_elements) };

    // Get gradient output buffer (src.grad)
    let grad_data = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut f32, n_elements) };

    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    for c in 0..channels {
        let start = c * channel_size;
        let channel_x = &x_data[start as usize..(start + channel_size) as usize];
        let channel_dy = &dy_data[start as usize..(start + channel_size) as usize];

        let n_f32 = channel_size as f32;

        // Compute mean
        let mean: f32 = channel_x.iter().sum::<f32>() / n_f32;

        // Compute variance
        let variance: f32 = channel_x
            .iter()
            .map(|x| (x - mean) * (x - mean))
            .sum::<f32>()
            / n_f32;

        let std = (variance + eps).sqrt();
        let inv_std = 1.0 / std;

        // Compute x_hat = (x - mean) / std
        let x_hat: Vec<f32> = channel_x.iter().map(|&x| (x - mean) * inv_std).collect();

        // Compute sum_dy = Σ(dy)
        let sum_dy: f32 = channel_dy.iter().sum();

        // Compute sum_dy_xhat = Σ(dy * x_hat)
        let sum_dy_xhat: f32 = channel_dy
            .iter()
            .zip(x_hat.iter())
            .map(|(&dy, &xh)| dy * xh)
            .sum();

        // Compute gradient: dx = (N * dy - sum_dy - x_hat * sum_dy_xhat) / (N * std)
        let scale = 1.0 / (n_f32 * std);

        for i in 0..channel_size {
            let dx_i =
                (channel_dy[i as usize] * n_f32 - sum_dy - x_hat[i as usize] * sum_dy_xhat) * scale;
            grad_data[(start + i) as usize] = dx_i;
        }
    }
}

/// Execute LayerNorm backward pass in F16
fn execute_layer_norm_back_f16(dst: &mut crate::Tensor, src: &crate::Tensor, eps: f32) {
    let n_dims = src.n_dims();

    if n_dims < 2 {
        return;
    }

    let n_elements = src.nelements() as usize;

    // Convert src.data (F16) to F32
    let src_data_u16 = unsafe { std::slice::from_raw_parts(src.data as *const u16, n_elements) };
    let x_f32: Vec<f32> = src_data_u16.iter().map(|&x| Fp16(x).to_f32()).collect();

    // Read upstream gradient dy from dst.grad (F32)
    let dy_data = unsafe {
        std::slice::from_raw_parts(
            dst.grad as *const f32,
            n_elements.min(dst.nelements() as usize),
        )
    };

    // Get gradient output buffer (src.grad as F16)
    let grad_data = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut u16, n_elements) };

    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    for c in 0..channels {
        let start = c * channel_size;
        let channel_x = &x_f32[start as usize..(start + channel_size) as usize];
        let channel_dy = &dy_data[start as usize..(start + channel_size) as usize];

        let n_f32 = channel_size as f32;

        // Compute mean
        let mean: f32 = channel_x.iter().sum::<f32>() / n_f32;

        // Compute variance
        let variance: f32 = channel_x
            .iter()
            .map(|x| (x - mean) * (x - mean))
            .sum::<f32>()
            / n_f32;

        let std = (variance + eps).sqrt();
        let inv_std = 1.0 / std;

        // Compute x_hat
        let x_hat: Vec<f32> = channel_x.iter().map(|&x| (x - mean) * inv_std).collect();

        // Compute sum_dy and sum_dy_xhat
        let sum_dy: f32 = channel_dy.iter().sum();
        let sum_dy_xhat: f32 = channel_dy
            .iter()
            .zip(x_hat.iter())
            .map(|(&dy, &xh)| dy * xh)
            .sum();

        // Compute gradient and convert to F16
        let scale = 1.0 / (n_f32 * std);

        for i in 0..channel_size {
            let dx_i =
                (channel_dy[i as usize] * n_f32 - sum_dy - x_hat[i as usize] * sum_dy_xhat) * scale;
            grad_data[(start + i) as usize] = Fp16::from_f32(dx_i).0;
        }
    }
}

/// Execute LayerNorm backward pass in BF16
fn execute_layer_norm_back_bf16(dst: &mut crate::Tensor, src: &crate::Tensor, eps: f32) {
    let n_dims = src.n_dims();

    if n_dims < 2 {
        return;
    }

    let n_elements = src.nelements() as usize;

    // Convert src.data (BF16) to F32
    let src_data_u16 = unsafe { std::slice::from_raw_parts(src.data as *const u16, n_elements) };
    let x_f32: Vec<f32> = src_data_u16
        .iter()
        .map(|&x| crate::Bf16 { bits: x }.to_f32())
        .collect();

    // Read upstream gradient dy from dst.grad (F32)
    let dy_data = unsafe {
        std::slice::from_raw_parts(
            dst.grad as *const f32,
            n_elements.min(dst.nelements() as usize),
        )
    };

    // Get gradient output buffer (src.grad as BF16)
    let grad_data = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut u16, n_elements) };

    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    for c in 0..channels {
        let start = c * channel_size;
        let channel_x = &x_f32[start as usize..(start + channel_size) as usize];
        let channel_dy = &dy_data[start as usize..(start + channel_size) as usize];

        let n_f32 = channel_size as f32;

        // Compute mean
        let mean: f32 = channel_x.iter().sum::<f32>() / n_f32;

        // Compute variance
        let variance: f32 = channel_x
            .iter()
            .map(|x| (x - mean) * (x - mean))
            .sum::<f32>()
            / n_f32;

        let std = (variance + eps).sqrt();
        let inv_std = 1.0 / std;

        // Compute x_hat
        let x_hat: Vec<f32> = channel_x.iter().map(|&x| (x - mean) * inv_std).collect();

        // Compute sum_dy and sum_dy_xhat
        let sum_dy: f32 = channel_dy.iter().sum();
        let sum_dy_xhat: f32 = channel_dy
            .iter()
            .zip(x_hat.iter())
            .map(|(&dy, &xh)| dy * xh)
            .sum();

        // Compute gradient and convert to BF16
        let scale = 1.0 / (n_f32 * std);

        for i in 0..channel_size {
            let dx_i =
                (channel_dy[i as usize] * n_f32 - sum_dy - x_hat[i as usize] * sum_dy_xhat) * scale;
            grad_data[(start + i) as usize] = crate::Bf16::from_f32(dx_i).bits;
        }
    }
}

/// Layer normalization (mean-centered)
fn execute_layer_norm_f32(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,
    src_data: &[f32],
    eps: f32,
    center: bool,
) {
    let _ne = src.ne;
    let n_dims = src.n_dims();
    let _nb = src.nb;

    if n_dims < 2 {
        return;
    }

    // Get the last two dimensions for normalization
    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    for c in 0..channels {
        let start = c * channel_size;
        let channel_data: Vec<f32> =
            src_data[start as usize..(start + channel_size) as usize].to_vec();

        // Compute mean
        let mean: f32 = channel_data.iter().sum::<f32>() / (channel_size as f32);

        // Compute variance
        let variance: f32 = channel_data
            .iter()
            .map(|x| (x - mean) * (x - mean))
            .sum::<f32>()
            / (channel_size as f32);

        // Normalize
        let inv_stdev = 1.0 / (variance + eps).sqrt();

        let dst_start = c * channel_size;
        let dst_data = unsafe {
            std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize)
        };

        for i in 0..channel_size {
            let val = if center {
                (channel_data[i as usize] - mean) * inv_stdev
            } else {
                channel_data[i as usize] * inv_stdev
            };
            dst_data[(dst_start + i) as usize] = val;
        }
    }
}

/// Root mean square normalization
fn execute_rms_norm_f32(dst: &mut crate::Tensor, src: &crate::Tensor, src_data: &[f32], eps: f32) {
    let _ne = src.ne;
    let n_dims = src.n_dims();
    let _nb = src.nb;

    if n_dims < 2 {
        return;
    }

    // Get the last two dimensions for normalization
    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    for c in 0..channels {
        let start = c * channel_size;
        let channel_data = &src_data[start as usize..(start + channel_size) as usize];

        // Compute RMS
        let sum_sq: f32 = channel_data.iter().map(|x| x * x).sum();
        let rms = (sum_sq / (channel_size as f32)).sqrt();

        // Scale
        let scale = 1.0 / (rms + eps);

        let dst_start = c * channel_size;
        let dst_data = unsafe {
            std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize)
        };

        for i in 0..channel_size {
            dst_data[(dst_start + i) as usize] = channel_data[i as usize] * scale;
        }
    }
}

/// Group normalization
fn execute_group_norm_f32(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,
    src_data: &[f32],
    eps: f32,
) {
    let n_dims = src.n_dims();

    if n_dims < 3 {
        return;
    }

    // Get group norm parameters from op_params
    let n_channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];
    let n_groups = if src.op_params[0] > 0 {
        src.op_params[0] as usize
    } else {
        n_channels as usize
    };
    let n_channels_usize = n_channels as usize;
    let channel_size_usize = channel_size as usize;
    let n_channels_per_group = n_channels_usize.div_ceil(n_groups);

    for g in 0..n_groups {
        let start = g * n_channels_per_group;
        let end = (start + n_channels_per_group).min(n_channels_usize);
        let step = end - start;
        let total_elements = (step as i64) * channel_size;

        // Accumulate statistics over the group
        let mut sum = 0.0;
        let mut sum_sq = 0.0;

        for c in start..end {
            let cs = (c as i64) * channel_size;
            let channel_data = &src_data[cs as usize..(cs as usize + channel_size_usize)];

            for &x in channel_data {
                sum += x;
                sum_sq += x * x;
            }
        }

        let mean = sum / (total_elements as f32);
        let variance = sum_sq / (total_elements as f32) - mean * mean;

        // Normalize
        let inv_stdev = 1.0 / (variance + eps).sqrt();

        for c in start..end {
            let cs = (c as i64) * channel_size;
            let channel_data = &src_data[cs as usize..(cs as usize + channel_size_usize)];
            let dst_start = cs as usize;

            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize)
            };

            for i in 0..channel_size_usize {
                dst_data[dst_start + i] = (channel_data[i] - mean) * inv_stdev;
            }
        }
    }
}

/// L2 normalization
fn execute_l2_norm_f32(dst: &mut crate::Tensor, src: &crate::Tensor, src_data: &[f32], eps: f32) {
    let n_dims = src.n_dims();

    if n_dims < 2 {
        return;
    }

    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    for c in 0..channels {
        let start = c * channel_size;
        let channel_data = &src_data[start as usize..(start + channel_size) as usize];

        // Compute L2 norm
        let norm = (channel_data.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
        let scale = 1.0 / norm;

        let dst_start = c * channel_size;
        let dst_data = unsafe {
            std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize)
        };

        for i in 0..channel_size {
            dst_data[(dst_start + i) as usize] = channel_data[i as usize] * scale;
        }
    }
}

// ============================================================================
// Test helpers
// ============================================================================

/// Compute layer normalization (mean-centered)
pub fn normalize_layer(data: &[f32], dst: &mut [f32], eps: f32) {
    let n = data.len();
    if n == 0 {
        return;
    }

    let mean: f32 = data.iter().sum::<f32>() / n as f32;
    let variance: f32 = data.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n as f32;
    let inv_stdev = 1.0 / (variance + eps).sqrt();

    for (d, x) in dst.iter_mut().zip(data.iter()) {
        *d = (*x - mean) * inv_stdev;
    }
}

/// Compute RMS normalization
pub fn normalize_rms(data: &[f32], dst: &mut [f32], eps: f32) {
    let n = data.len();
    if n == 0 {
        return;
    }

    let sum_sq: f32 = data.iter().map(|x| x * x).sum();
    let rms = (sum_sq / n as f32).sqrt();
    let scale = 1.0 / (rms + eps);

    for (d, x) in dst.iter_mut().zip(data.iter()) {
        *d = *x * scale;
    }
}

/// Compute L2 normalization
pub fn normalize_l2(data: &[f32], dst: &mut [f32], eps: f32) {
    let n = data.len();
    if n == 0 {
        return;
    }

    let norm = (data.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
    let scale = 1.0 / norm;

    for (d, x) in dst.iter_mut().zip(data.iter()) {
        *d = *x * scale;
    }
}

/// Compute layer normalization backward (gradient computation)
///
/// Given input x and upstream gradient dy, computes the gradient dx
/// with respect to the input.
pub fn normalize_layer_back(x: &[f32], dy: &[f32], dst: &mut [f32], eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }

    let n_f32 = n as f32;

    // Compute mean
    let mean: f32 = x.iter().sum::<f32>() / n_f32;

    // Compute variance
    let variance: f32 = x.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n_f32;

    let std = (variance + eps).sqrt();
    let inv_std = 1.0 / std;

    // Compute x_hat = (x - mean) / std
    let x_hat: Vec<f32> = x.iter().map(|&x| (x - mean) * inv_std).collect();

    // Compute sum_dy = Σ(dy)
    let sum_dy: f32 = dy.iter().sum();

    // Compute sum_dy_xhat = Σ(dy * x_hat)
    let sum_dy_xhat: f32 = dy.iter().zip(x_hat.iter()).map(|(&dy, &xh)| dy * xh).sum();

    // Compute gradient: dx = (N * dy - sum_dy - x_hat * sum_dy_xhat) / (N * std)
    let scale = 1.0 / (n_f32 * std);

    for (d, (&dy_val, &xh)) in dst.iter_mut().zip(dy.iter().zip(x_hat.iter())) {
        *d = (dy_val * n_f32 - sum_dy - xh * sum_dy_xhat) * scale;
    }
}

/// Compute group normalization backward (gradient computation)
///
/// For each group, normalizes like LayerNorm but independently,
/// so the backward pass operates per-group.
pub fn normalize_group_back(
    x: &[f32],
    dy: &[f32],
    dst: &mut [f32],
    eps: f32,
    n_groups: usize,
    n_channels: usize,
    channel_size: usize,
) {
    let n_elements = x.len();
    if n_elements == 0 {
        return;
    }

    let n_channels_per_group = n_channels.div_ceil(n_groups);

    // Initialize output gradient to zero
    for elem in dst.iter_mut() {
        *elem = 0.0;
    }

    let channel_size_usize = channel_size;
    for g in 0..n_groups {
        let start = g * n_channels_per_group;
        let end = (start + n_channels_per_group).min(n_channels);
        let step = end - start;
        let total_elements = (step as i64) * (channel_size as i64);

        // Accumulate statistics over this group
        let mut sum = 0.0;
        let mut sum_sq = 0.0;

        for c in start..end {
            let channel_start = (c as i64) * (channel_size as i64);
            let cs: usize = channel_start as usize;
            let channel_x = &x[cs..(cs + channel_size_usize)];
            for &x_val in channel_x {
                sum += x_val;
                sum_sq += x_val * x_val;
            }
        }

        let mean = sum / (total_elements as f32);
        let variance = sum_sq / (total_elements as f32) - mean * mean;
        let std = (variance + eps).sqrt();
        let inv_std = 1.0 / std;
        let n_f32 = total_elements as f32;

        // Compute x_hat and necessary sums for this group
        let mut x_hat_vals: Vec<f32> = Vec::with_capacity(total_elements as usize);
        let mut sum_dy = 0.0;
        let mut sum_dy_xhat = 0.0;

        for c in start..end {
            let cs: usize = ((c as i64) * (channel_size as i64)) as usize;
            let channel_x = &x[cs..(cs + channel_size_usize)];
            let channel_dy = &dy[cs..(cs + channel_size_usize)];

            for i in 0..channel_size_usize {
                let x_val = channel_x[i];
                let dy_val = channel_dy[i];
                let xh = (x_val - mean) * inv_std;
                x_hat_vals.push(xh);
                sum_dy += dy_val;
                sum_dy_xhat += dy_val * xh;
            }
        }

        let scale = 1.0 / (n_f32 * std);

        // Compute gradients for this group
        let mut xi = 0;
        for c in start..end {
            let cs = (c as i64) * (channel_size as i64);
            let channel_dy = &dy[cs as usize..(cs as usize + channel_size_usize)];

            for i in 0..channel_size_usize {
                let dy_val = channel_dy[i];
                let xh = x_hat_vals[xi];
                let dx_i = (dy_val * n_f32 - sum_dy - xh * sum_dy_xhat) * scale;
                dst[cs as usize + i] += dx_i;
                xi += 1;
            }
        }
    }
}

/// Compute L2 normalization backward (gradient computation)
///
/// For L2 normalization: `y = x / ||x||` where `||x|| = sqrt(sum(x²) + eps)`
/// The gradient is: `dx = dy / ||x|| - x * (x · dy) / ||x||³`
pub fn normalize_l2_back(x: &[f32], dy: &[f32], dst: &mut [f32], eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }

    let norm = (x.iter().map(|x_val| x_val * x_val).sum::<f32>() + eps).sqrt();
    let norm3 = norm * norm * norm;

    // Compute dot product x · dy
    let dot_x_dy: f32 = x.iter().zip(dy.iter()).map(|(&xi, &dyi)| xi * dyi).sum();

    let inv_norm = 1.0 / norm;

    for i in 0..n {
        let dx_i = dy[i] * inv_norm - x[i] * dot_x_dy / norm3;
        dst[i] = dx_i;
    }
}

/// Execute GroupNorm backward pass in F32
///
/// Computes the gradient of the loss with respect to the input x,
/// given the gradient of the loss with respect to the output y.
pub fn execute_group_norm_back_f32(dst: &mut crate::Tensor, src: &crate::Tensor, eps: f32) {
    let n_dims = src.n_dims();

    if n_dims < 3 {
        return;
    }

    let n_elements = src.nelements() as usize;

    // Read upstream gradient dy from dst.grad
    let dy_data = unsafe {
        std::slice::from_raw_parts(
            dst.grad as *const f32,
            n_elements.min(dst.nelements() as usize),
        )
    };

    // Read forward input x from src.data
    let x_data = unsafe { std::slice::from_raw_parts(src.data as *const f32, n_elements) };

    // Get gradient output buffer (src.grad)
    let grad_data = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut f32, n_elements) };

    // Get group norm parameters
    let n_channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];
    let n_groups = if src.op_params[0] > 0 {
        src.op_params[0] as usize
    } else {
        n_channels as usize
    };

    // Use the group normalization backward helper
    normalize_group_back(
        x_data,
        dy_data,
        grad_data,
        eps,
        n_groups,
        n_channels as usize,
        channel_size as usize,
    );
}

/// Execute L2Norm backward pass in F32
///
/// Computes the gradient of the loss with respect to the input x,
/// given the gradient of the loss with respect to the output y.
pub fn execute_l2_norm_back_f32(dst: &mut crate::Tensor, src: &crate::Tensor, eps: f32) {
    let n_dims = src.n_dims();

    if n_dims < 2 {
        return;
    }

    let n_elements = src.nelements() as usize;

    // Read upstream gradient dy from dst.grad
    let dy_data = unsafe {
        std::slice::from_raw_parts(
            dst.grad as *const f32,
            n_elements.min(dst.nelements() as usize),
        )
    };

    // Read forward input x from src.data
    let x_data = unsafe { std::slice::from_raw_parts(src.data as *const f32, n_elements) };

    // Get gradient output buffer (src.grad)
    let grad_data = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut f32, n_elements) };

    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    for c in 0..channels {
        let start = c * channel_size;
        let channel_x = &x_data[start as usize..(start + channel_size) as usize];
        let channel_dy = &dy_data[start as usize..(start + channel_size) as usize];
        let channel_grad = &mut grad_data[start as usize..(start + channel_size) as usize];

        // Compute L2 norm for this channel
        let norm = (channel_x.iter().map(|x_val| x_val * x_val).sum::<f32>() + eps).sqrt();
        let norm3 = norm * norm * norm;

        // Compute dot product x · dy for this channel
        let dot_x_dy: f32 = channel_x
            .iter()
            .zip(channel_dy.iter())
            .map(|(&xi, &dyi)| xi * dyi)
            .sum();

        let inv_norm = 1.0 / norm;

        for i in 0..channel_size {
            let i_usize = i as usize;
            let dx_i = channel_dy[i_usize] * inv_norm - channel_x[i_usize] * dot_x_dy / norm3;
            channel_grad[i_usize] = dx_i;
        }
    }
}

/// Execute RMSNorm backward pass in F32
fn execute_rms_norm_back_f32(dst: &mut crate::Tensor, src: &crate::Tensor, _eps: f32) {
    let n_dims = src.n_dims();
    if n_dims < 2 {
        return;
    }

    let n_elements = src.nelements() as usize;
    let x_data = unsafe { std::slice::from_raw_parts(src.data as *const f32, n_elements) };
    let dy_data = unsafe {
        std::slice::from_raw_parts(
            dst.grad as *const f32,
            n_elements.min(dst.nelements() as usize),
        )
    };
    let grad_data = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut f32, n_elements) };

    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    for c in 0..channels {
        let start = c * channel_size;
        let channel_x = &x_data[start as usize..(start + channel_size) as usize];
        let channel_dy = &dy_data[start as usize..(start + channel_size) as usize];
        let n = channel_size as f32;

        let rms = (channel_x.iter().map(|x| x * x).sum::<f32>() / n).sqrt();
        let inv_norm = 1.0 / rms;
        let norm3 = rms * rms * rms;
        let dot_x_dy: f32 = channel_x
            .iter()
            .zip(channel_dy.iter())
            .map(|(&xi, &dyi)| xi * dyi)
            .sum();

        for i in 0..channel_size {
            let dx_i = channel_dy[i as usize] * inv_norm - channel_x[i as usize] * dot_x_dy / norm3;
            grad_data[(start + i) as usize] = dx_i;
        }
    }
}

/// Helper: dequantize a tensor to f32, handling all supported types
fn dequantize_tensor_to_f32(tensor: &crate::Tensor) -> Vec<f32> {
    use crate::types::Type;

    let nelements = tensor.nelements() as usize;
    let mut data = vec![0.0_f32; nelements];

    match tensor.type_ {
        Type::F32 => {
            let src_data =
                unsafe { std::slice::from_raw_parts(tensor.data as *const f32, nelements) };
            data.copy_from_slice(src_data);
        }
        Type::F16 => {
            let src_data =
                unsafe { std::slice::from_raw_parts(tensor.data as *const u16, nelements) };
            for (i, &v) in src_data.iter().enumerate() {
                data[i] = crate::Fp16(v).to_f32();
            }
        }
        Type::BF16 => {
            let src_data =
                unsafe { std::slice::from_raw_parts(tensor.data as *const u16, nelements) };
            for (i, &v) in src_data.iter().enumerate() {
                data[i] = crate::Bf16 { bits: v }.to_f32();
            }
        }
        Type::Q4_0 => {
            let src_data =
                unsafe { std::slice::from_raw_parts(tensor.data as *const u8, tensor.nbytes()) };
            let block_size = 32usize;
            let block_bytes = 18usize; // BlockQ4_0 struct: [d:u16, qs:u8[16]]
            let n_blocks = nelements.div_ceil(block_size);
            for blk in 0..n_blocks {
                let blk_start = blk * block_bytes;
                if blk_start + block_bytes > src_data.len() {
                    break;
                }
                // BlockQ4_0 layout: [d:u16(2), qs:u8[16]]
                let d_bits = src_data[blk_start] as u16 | ((src_data[blk_start + 1] as u16) << 8);
                let d = crate::Fp16(d_bits).to_f32();
                // Read full 16 bytes of qs data (32 elements)
                let q_data = &src_data[blk_start + 2..blk_start + 2 + 16];
                for (q, &q_val) in q_data.iter().enumerate() {
                    let val_lo = q_val & 0x0F;
                    let val_hi = q_val >> 4;
                    let base = blk * block_size;
                    // BlockQ4_0: nibbles are in range [0, 15], mapped to [-8, 7]
                    for b in 0..4 {
                        // lo nibble element
                        let elem_idx = base + q * 2 + b;
                        if elem_idx < nelements {
                            let nibble_val = ((val_lo >> b) & 0x0F) as i32 - 8;
                            data[elem_idx] = nibble_val as f32 * d;
                        }
                        // hi nibble element
                        let elem_idx = base + q * 2 + 4 + b;
                        if elem_idx < nelements {
                            let nibble_val = ((val_hi >> b) & 0x0F) as i32 - 8;
                            data[elem_idx] = nibble_val as f32 * d;
                        }
                    }
                }
            }
        }
        Type::Q8_0 => {
            let src_data =
                unsafe { std::slice::from_raw_parts(tensor.data as *const u8, tensor.nbytes()) };
            let block_size = 256usize;
            let block_bytes = 258usize;
            let n_blocks = nelements.div_ceil(block_size);
            for blk in 0..n_blocks {
                let blk_start = blk * block_bytes;
                if blk_start + block_bytes > src_data.len() {
                    break;
                }
                let scale_bits =
                    src_data[blk_start] as u16 | ((src_data[blk_start + 1] as u16) << 8);
                let scale = crate::Fp16(scale_bits).to_f32();
                for q in 0..block_size {
                    let elem_idx = blk * block_size + q;
                    if elem_idx < nelements {
                        let val = src_data[blk_start + 2 + q] as i8 as i32;
                        data[elem_idx] = scale * val as f32;
                    }
                }
            }
        }
        _ => {
            // Unknown quantized type: zero-fill (gradients will be 0)
        }
    }

    data
}

/// Generic LayerNorm backward for quantized types (dequantize → compute → write f32 grad)
fn execute_layer_norm_back_generic(dst: &mut crate::Tensor, src: &crate::Tensor, eps: f32) {
    let n_dims = src.n_dims();
    if n_dims < 2 {
        return;
    }

    let n_elements = src.nelements() as usize;
    let x_f32 = dequantize_tensor_to_f32(src);

    let dy_data = unsafe {
        std::slice::from_raw_parts(
            dst.grad as *const f32,
            n_elements.min(dst.nelements() as usize),
        )
    };

    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    // Compute gradients in f32 first, then write back in the correct type
    let mut grad_f32 = vec![0.0_f32; n_elements];

    for c in 0..channels {
        let start = c * channel_size;
        let channel_x = &x_f32[start as usize..(start + channel_size) as usize];
        let channel_dy = &dy_data[start as usize..(start + channel_size) as usize];
        let n_f32 = channel_size as f32;

        let mean: f32 = channel_x.iter().sum::<f32>() / n_f32;
        let variance: f32 = channel_x
            .iter()
            .map(|x| (x - mean) * (x - mean))
            .sum::<f32>()
            / n_f32;

        let std = (variance + eps).sqrt();
        let inv_std = 1.0 / std;

        let x_hat: Vec<f32> = channel_x.iter().map(|&x| (x - mean) * inv_std).collect();

        let sum_dy: f32 = channel_dy.iter().sum();
        let sum_dy_xhat: f32 = channel_dy
            .iter()
            .zip(x_hat.iter())
            .map(|(&dy, &xh)| dy * xh)
            .sum();

        let scale = 1.0 / (n_f32 * std);

        for i in 0..channel_size {
            let dx_i =
                (channel_dy[i as usize] * n_f32 - sum_dy - x_hat[i as usize] * sum_dy_xhat) * scale;
            grad_f32[(start + i) as usize] = dx_i;
        }
    }

    // Write gradients back in the appropriate format
    match src.type_ {
        crate::types::Type::F32 => {
            let grad_data =
                unsafe { std::slice::from_raw_parts_mut(src.grad as *mut f32, n_elements) };
            grad_data.copy_from_slice(&grad_f32);
        }
        crate::types::Type::F16 => {
            let grad_data =
                unsafe { std::slice::from_raw_parts_mut(src.grad as *mut u16, n_elements) };
            for (i, &g) in grad_f32.iter().enumerate() {
                grad_data[i] = crate::Fp16::from_f32(g).0;
            }
        }
        crate::types::Type::BF16 => {
            let grad_data =
                unsafe { std::slice::from_raw_parts_mut(src.grad as *mut u16, n_elements) };
            for (i, &g) in grad_f32.iter().enumerate() {
                grad_data[i] = crate::Bf16::from_f32(g).bits;
            }
        }
        crate::types::Type::Q4_0 => {
            quantize_f32_slice_to_q4_0(&grad_f32, src.grad);
        }
        crate::types::Type::Q8_0 => {
            quantize_f32_slice_to_q8_0(&grad_f32, src.grad);
        }
        _ => {
            // Unknown type: leave gradients as zero (already initialized)
        }
    }
}

/// Write f32 gradients back to src.grad in the tensor's native format
fn write_grad_back(src: &crate::Tensor, grad_f32: &[f32]) {
    let n_elements = grad_f32.len();
    match src.type_ {
        crate::types::Type::F32 => {
            let grad_data =
                unsafe { std::slice::from_raw_parts_mut(src.grad as *mut f32, n_elements) };
            grad_data.copy_from_slice(grad_f32);
        }
        crate::types::Type::F16 => {
            let grad_data =
                unsafe { std::slice::from_raw_parts_mut(src.grad as *mut u16, n_elements) };
            for (i, &g) in grad_f32.iter().enumerate() {
                grad_data[i] = crate::Fp16::from_f32(g).0;
            }
        }
        crate::types::Type::BF16 => {
            let grad_data =
                unsafe { std::slice::from_raw_parts_mut(src.grad as *mut u16, n_elements) };
            for (i, &g) in grad_f32.iter().enumerate() {
                grad_data[i] = crate::Bf16::from_f32(g).bits;
            }
        }
        crate::types::Type::Q4_0 => {
            quantize_f32_slice_to_q4_0(grad_f32, src.grad);
        }
        crate::types::Type::Q8_0 => {
            quantize_f32_slice_to_q8_0(grad_f32, src.grad);
        }
        _ => {
            // Unknown type: leave gradients as zero (already initialized)
        }
    }
}

/// Quantize an f32 gradient slice to Q4_0 format, writing raw bytes to dst (u8 pointer)
/// Layout per block: [d:u16(2), qs:u8[16]] = 18 bytes (matching BlockQ4_0)
fn quantize_f32_slice_to_q4_0(src: &[f32], dst: *mut std::ffi::c_void) {
    const BLOCK_SIZE: usize = 32;
    const BLOCK_BYTES: usize = 18; // BlockQ4_0 struct size
    let n_elements = src.len();
    let n_blocks = n_elements.div_ceil(BLOCK_SIZE);
    let dst_bytes =
        unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, n_blocks * BLOCK_BYTES) };

    for blk in 0..n_blocks {
        let blk_start = blk * BLOCK_SIZE;
        let blk_end = (blk_start + BLOCK_SIZE).min(n_elements);
        let block = &src[blk_start..blk_end];

        // Find absolute max
        let (mut amax, mut max_val) = (0.0f32, 0.0f32);
        for &v in block.iter() {
            let av = v.abs();
            if av > amax {
                amax = av;
                max_val = v;
            }
        }

        // Q4_0: d = max / -8.0 (same as BlockQ4_0::quantize)
        let d = max_val / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };

        // Write d (delta) as Fp16 at bytes 0-1
        let d_bits = crate::Fp16::from_f32(d).0;
        dst_bytes[blk * BLOCK_BYTES] = d_bits as u8;
        dst_bytes[blk * BLOCK_BYTES + 1] = (d_bits >> 8) as u8;

        // Quantize: each q produces 1 byte of qs data (2 elements)
        // BlockQ4_0: quantized values are in range [-8, 7] stored as [0, 15]
        let block_len = blk_end - blk_start;
        for q in 0..block_len / 2 {
            let local_idx0 = q * 2;
            let local_idx1 = local_idx0 + 1;
            // Map to [-8, 7] range, then add 8 to get [0, 15]
            let val0 = if local_idx0 < block_len {
                (block[local_idx0] * id).round().clamp(-8.0, 7.0) as i32 + 8
            } else {
                8
            } as u8;
            let val1 = if local_idx1 < block_len {
                (block[local_idx1] * id).round().clamp(-8.0, 7.0) as i32 + 8
            } else {
                8
            } as u8;

            // Pack into single byte: low nibble = val0, high nibble = val1
            dst_bytes[blk * BLOCK_BYTES + 2 + q] = val0 | (val1 << 4);
        }

        // Zero out remaining qs bytes for partial last block
        let qs_bytes_used = blk_end - blk_start;
        for i in qs_bytes_used..16 {
            dst_bytes[blk * BLOCK_BYTES + 2 + i] = 0;
        }
    }
}

/// Quantize an f32 gradient slice to Q8_0 format, writing raw bytes to dst (u8 pointer)
/// Layout: [scale:f16, qs:i8[256]] = 258 bytes per block (matching BlockQ8_0 struct)
fn quantize_f32_slice_to_q8_0(src: &[f32], dst: *mut std::ffi::c_void) {
    const BLOCK_SIZE: usize = 256;
    const BLOCK_BYTES: usize = 258; // 2 header + 256 qs (matching BlockQ8_0)
    let n_elements = src.len();
    let n_blocks = n_elements.div_ceil(BLOCK_SIZE);
    let dst_bytes =
        unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, n_blocks * BLOCK_BYTES) };

    for blk in 0..n_blocks {
        let blk_start = blk * BLOCK_SIZE;
        let blk_end = (blk_start + BLOCK_SIZE).min(n_elements);
        let block = &src[blk_start..blk_end];

        // Find absolute max
        let mut max = 0.0f32;
        for &v in block.iter() {
            let av = v.abs();
            if av > max {
                max = av;
            }
        }

        let d = max / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };

        // Write scale as Fp16
        let scale_bits = crate::Fp16::from_f32(d).0;
        dst_bytes[blk * BLOCK_BYTES] = scale_bits as u8;
        dst_bytes[blk * BLOCK_BYTES + 1] = (scale_bits >> 8) as u8;

        // Quantize: write quantized values as raw i8 (not shifted, matching BlockQ8_0::quantize)
        for q in 0..(blk_end - blk_start) {
            let idx = blk_start + q;
            let val = if idx < blk_end {
                (block[idx] * id).round() as i8
            } else {
                0
            };
            dst_bytes[blk * BLOCK_BYTES + 2 + q] = val as u8;
        }

        // Zero out remaining qs bytes for partial last block
        let qs_used = blk_end - blk_start;
        for i in qs_used..BLOCK_SIZE {
            dst_bytes[blk * BLOCK_BYTES + 2 + i] = 0;
        }
    }
}

/// Generic GroupNorm backward for quantized types
fn execute_group_norm_back_generic(dst: &mut crate::Tensor, src: &crate::Tensor, eps: f32) {
    let n_dims = src.n_dims();
    if n_dims < 3 {
        return;
    }

    let n_elements = src.nelements() as usize;
    let x_f32 = dequantize_tensor_to_f32(src);

    let dy_data = unsafe {
        std::slice::from_raw_parts(
            dst.grad as *const f32,
            n_elements.min(dst.nelements() as usize),
        )
    };

    let n_channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];
    let n_groups = if src.op_params[0] > 0 {
        src.op_params[0] as usize
    } else {
        n_channels as usize
    };

    // Compute gradients in f32 first
    let mut grad_f32 = vec![0.0_f32; n_elements];
    normalize_group_back(
        &x_f32,
        dy_data,
        &mut grad_f32,
        eps,
        n_groups,
        n_channels as usize,
        channel_size as usize,
    );

    // Write back in the appropriate format
    write_grad_back(src, &grad_f32);
}

/// Generic L2Norm backward for quantized types
fn execute_l2_norm_back_generic(dst: &mut crate::Tensor, src: &crate::Tensor, eps: f32) {
    let n_dims = src.n_dims();
    if n_dims < 2 {
        return;
    }

    let n_elements = src.nelements() as usize;
    let x_f32 = dequantize_tensor_to_f32(src);

    let dy_data = unsafe {
        std::slice::from_raw_parts(
            dst.grad as *const f32,
            n_elements.min(dst.nelements() as usize),
        )
    };

    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    // Compute gradients in f32 first
    let mut grad_f32 = vec![0.0_f32; n_elements];

    for c in 0..channels {
        let start = c * channel_size;
        let channel_x = &x_f32[start as usize..(start + channel_size) as usize];
        let channel_dy = &dy_data[start as usize..(start + channel_size) as usize];

        let norm = (channel_x.iter().map(|x_val| x_val * x_val).sum::<f32>() + eps).sqrt();
        let norm3 = norm * norm * norm;
        let dot_x_dy: f32 = channel_x
            .iter()
            .zip(channel_dy.iter())
            .map(|(&xi, &dyi)| xi * dyi)
            .sum();
        let inv_norm = 1.0 / norm;

        for i in 0..channel_size {
            let i_usize = i as usize;
            let dx_i = channel_dy[i_usize] * inv_norm - channel_x[i_usize] * dot_x_dy / norm3;
            grad_f32[(start + i) as usize] = dx_i;
        }
    }

    // Write back in the appropriate format
    write_grad_back(src, &grad_f32);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_layer() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mut dst = vec![0.0f32; 5];
        normalize_layer(&data, &mut dst, 1e-5);

        let mean: f32 = dst.iter().sum::<f32>() / 5.0;
        let variance: f32 = dst.iter().map(|x| x * x).sum::<f32>() / 5.0;

        // After layer normalization, mean should be ~0 and variance should be ~1
        assert!(mean.abs() < 0.001, "Layer norm mean {} != 0", mean);
        assert!(
            (variance - 1.0).abs() < 0.001,
            "Layer norm variance {} != 1",
            variance
        );
    }

    #[test]
    fn test_normalize_rms() {
        let data = [3.0, 4.0];
        let mut dst = vec![0.0f32; 2];
        normalize_rms(&data, &mut dst, 1e-5);

        // After RMS normalization, the RMS should be 1
        let new_rms = ((dst[0] * dst[0] + dst[1] * dst[1]) / 2.0).sqrt();
        assert!((new_rms - 1.0).abs() < 0.001, "RMS norm {} != 1", new_rms);
    }

    #[test]
    fn test_normalize_l2() {
        let data = [3.0, 4.0];
        let mut dst = vec![0.0f32; 2];
        normalize_l2(&data, &mut dst, 1e-5);

        let norm = (dst[0] * dst[0] + dst[1] * dst[1]).sqrt();
        assert!((norm - 1.0).abs() < 0.001, "L2 norm {} != 1", norm);
    }

    #[test]
    fn test_rms_norm_specific() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mut dst = vec![0.0f32; 5];
        normalize_rms(&data, &mut dst, 1e-5);

        // Original RMS
        let original_rms = (data.iter().map(|x| x * x).sum::<f32>() / 5.0).sqrt();

        // New RMS should be 1
        let new_rms = (dst.iter().map(|x| x * x).sum::<f32>() / 5.0).sqrt();
        assert!((new_rms - 1.0).abs() < 0.001);

        // Check that values are scaled correctly
        for i in 0..5 {
            let expected = data[i] / original_rms;
            assert!((dst[i] - expected).abs() < 0.01);
        }
    }

    #[test]
    fn test_normalize_layer_back() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let dy = [1.0, 0.5, 0.3, 0.2, 0.1]; // upstream gradient
        let mut dx = vec![0.0f32; 5];
        normalize_layer_back(&x, &dy, &mut dx, 1e-5);

        // Verify the gradient is valid (finite values)
        for &val in &dx {
            assert!(val.is_finite(), "Gradient should be finite: {}", val);
        }

        // The gradient should sum to approximately zero (property of LayerNorm backward)
        let sum_dx: f32 = dx.iter().sum();
        assert!(
            sum_dx.abs() < 0.1,
            "Gradient sum {} should be close to 0",
            sum_dx
        );
    }

    #[test]
    fn test_layer_norm_back_generic_f32() {
        // Test LayerNormBack on a 2-channel, 4-element tensor (F32 type)
        let ne = [4, 2, 0, 0]; // 2 channels of 4
        let mut src = crate::Tensor::new(Type::F32, &ne);
        let n_elements = 8;

        // Allocate source data
        let src_layout = std::alloc::Layout::from_size_align(n_elements * 4, 4).unwrap();
        let src_ptr = unsafe { std::alloc::alloc(src_layout) };
        assert!(!src_ptr.is_null());
        let src_f32 = unsafe { std::slice::from_raw_parts_mut(src_ptr as *mut f32, n_elements) };

        // Fill with test data: channel 0 = [1, 2, 3, 4], channel 1 = [5, 6, 7, 8]
        src_f32.copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        src.data = src_ptr as *mut std::ffi::c_void;

        // Allocate gradient buffer (upstream dy)
        let grad_layout = std::alloc::Layout::from_size_align(n_elements * 4, 4).unwrap();
        let grad_ptr = unsafe { std::alloc::alloc(grad_layout) };
        assert!(!grad_ptr.is_null());
        let mut dst = crate::Tensor::new(Type::F32, &ne);
        dst.grad = grad_ptr as *mut std::ffi::c_void;

        // Set upstream gradient
        let dy_data = unsafe { std::slice::from_raw_parts_mut(grad_ptr as *mut f32, n_elements) };
        dy_data.copy_from_slice(&[1.0, 0.5, 0.3, 0.2, 0.1, 0.1, 0.1, 0.1]);

        // Allocate src.grad (gradient output)
        let src_grad_ptr = unsafe { std::alloc::alloc(grad_layout) };
        assert!(!src_grad_ptr.is_null());
        src.grad = src_grad_ptr as *mut std::ffi::c_void;
        let src_grad_f32 =
            unsafe { std::slice::from_raw_parts_mut(src_grad_ptr as *mut f32, n_elements) };
        for val in src_grad_f32 {
            *val = 0.0;
        }

        // Run backward pass
        execute_layer_norm_back_generic(&mut dst, &src, 1e-5);

        // Read and verify results
        let result = unsafe { std::slice::from_raw_parts(src_grad_ptr as *const f32, n_elements) };
        for &val in result {
            assert!(val.is_finite(), "Gradient should be finite: {}", val);
        }

        // Check that gradients are non-zero (non-trivial computation occurred)
        let non_zero_count = result.iter().filter(|&&x| x.abs() > 1e-10).count();
        assert!(
            non_zero_count > 0,
            "Expected some non-zero gradients, got none"
        );

        // Cleanup
        unsafe {
            std::alloc::dealloc(src_ptr, src_layout);
        }
        unsafe {
            std::alloc::dealloc(grad_ptr, grad_layout);
        }
        unsafe {
            std::alloc::dealloc(src_grad_ptr, grad_layout);
        }
    }

    #[test]
    fn test_layer_norm_back_generic_q4_0() {
        // Test LayerNormBack on a Q4_0 tensor
        let ne = [1, 64, 0, 0]; // 1 channel of 64 elements (2 Q4_0 blocks)
        let mut src = crate::Tensor::new(Type::Q4_0, &ne);

        // Allocate source data using tensor.nbytes()
        let nbytes = src.nbytes();
        let src_layout = std::alloc::Layout::from_size_align(nbytes, 16).unwrap();
        let src_ptr = unsafe { std::alloc::alloc(src_layout) };
        assert!(!src_ptr.is_null());
        src.data = src_ptr as *mut std::ffi::c_void;

        // Write simple test data, properly quantized to Q4_0 format
        let test_data: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) / 8.0).collect();
        let n_blocks = src.nbytes() / 18;
        let data_bytes =
            unsafe { std::slice::from_raw_parts_mut(src_ptr as *mut u8, src.nbytes()) };
        for blk in 0..n_blocks.min(2) {
            let blk_start = blk * 18;
            let block = &test_data[blk * 32..(blk * 32 + 32).min(64)];
            let block_ref: [f32; 32] = block
                .iter()
                .cloned()
                .chain(std::iter::repeat(0.0).take(32 - block.len()))
                .collect::<Vec<f32>>()
                .try_into()
                .unwrap();
            let block_q = crate::types::quant::BlockQ4_0::quantize(&block_ref);
            let block_q_bytes = bytemuck::bytes_of(&block_q);
            data_bytes[blk_start..blk_start + 18].copy_from_slice(block_q_bytes);
        }

        // Allocate gradient buffers
        let grad_layout = std::alloc::Layout::from_size_align(64 * 4, 4).unwrap();
        let grad_ptr = unsafe { std::alloc::alloc(grad_layout) };
        assert!(!grad_ptr.is_null());
        let mut dst = crate::Tensor::new(Type::F32, &ne);
        dst.grad = grad_ptr as *mut std::ffi::c_void;

        let dy_data = unsafe { std::slice::from_raw_parts_mut(grad_ptr as *mut f32, 64) };
        dy_data.copy_from_slice(&test_data);

        // Allocate src.grad using tensor.nbytes()
        let src_grad_bytes = src.nbytes();
        let src_grad_layout = std::alloc::Layout::from_size_align(src_grad_bytes, 16).unwrap();
        let src_grad_ptr = unsafe { std::alloc::alloc(src_grad_layout) };
        assert!(!src_grad_ptr.is_null());
        src.grad = src_grad_ptr as *mut std::ffi::c_void;

        // Run backward pass
        execute_layer_norm_back_generic(&mut dst, &src, 1e-5);

        // Verify the quantized output is non-trivial
        let grad_bytes =
            unsafe { std::slice::from_raw_parts(src_grad_ptr as *const u8, src_grad_bytes) };
        // Check that scale factors are non-zero (indicating non-trivial gradients)
        let mut has_nonzero = false;
        let block_bytes = 18usize;
        let n_blocks = src_grad_bytes / block_bytes;
        for blk in 0..n_blocks {
            let blk_start = blk * block_bytes;
            let d_bits = grad_bytes[blk_start] as u16 | ((grad_bytes[blk_start + 1] as u16) << 8);
            let d = crate::Fp16(d_bits).to_f32();
            eprintln!("DEBUG Q4_0: blk={}, d={}", blk, d);
            if d.abs() > 1e-6 {
                has_nonzero = true;
                break;
            }
        }
        eprintln!("DEBUG Q4_0: has_nonzero = {}", has_nonzero);
        assert!(has_nonzero, "Expected non-trivial Q4_0 gradients");

        unsafe {
            std::alloc::dealloc(src_ptr, src_layout);
        }
        unsafe {
            std::alloc::dealloc(grad_ptr, grad_layout);
        }
        unsafe {
            std::alloc::dealloc(src_grad_ptr, src_grad_layout);
        }
    }

    #[test]
    fn test_layer_norm_back_generic_q8_0() {
        // Test LayerNormBack on a Q8_0 tensor
        let ne = [1, 256, 0, 0]; // 1 channel of 256 elements (1 Q8_0 block)
        let mut src = crate::Tensor::new(Type::Q8_0, &ne);

        // Allocate source data using tensor.nbytes()
        let nbytes = src.nbytes();
        let src_layout = std::alloc::Layout::from_size_align(nbytes, 16).unwrap();
        let src_ptr = unsafe { std::alloc::alloc(src_layout) };
        assert!(!src_ptr.is_null());
        src.data = src_ptr as *mut std::ffi::c_void;

        // Write simple test data, properly quantized to Q8_0 format
        let test_data: Vec<f32> = (0..256).map(|i| (i as f32 - 127.5) / 32.0).collect();
        // Write as raw bytes to match Q8_0 block structure
        let n_blocks = src.nbytes() / 258;
        let data_bytes =
            unsafe { std::slice::from_raw_parts_mut(src_ptr as *mut u8, src.nbytes()) };
        for blk in 0..n_blocks.min(1) {
            let blk_start = blk * 258;
            let block = &test_data[blk * 256..(blk * 256 + 256).min(256)];
            let block_ref: [f32; 256] = block
                .iter()
                .cloned()
                .chain(std::iter::repeat(0.0).take(256 - block.len()))
                .collect::<Vec<f32>>()
                .try_into()
                .unwrap();
            let block_q = crate::types::quant::BlockQ8_0::quantize(&block_ref);
            let block_q_bytes = bytemuck::bytes_of(&block_q);
            data_bytes[blk_start..blk_start + 258].copy_from_slice(block_q_bytes);
        }

        // Allocate gradient buffers
        let grad_layout = std::alloc::Layout::from_size_align(256 * 4, 4).unwrap();
        let grad_ptr = unsafe { std::alloc::alloc(grad_layout) };
        assert!(!grad_ptr.is_null());
        let mut dst = crate::Tensor::new(Type::F32, &ne);
        dst.grad = grad_ptr as *mut std::ffi::c_void;

        let dy_data = unsafe { std::slice::from_raw_parts_mut(grad_ptr as *mut f32, 256) };
        dy_data.copy_from_slice(&test_data);

        let src_grad_bytes = src.nbytes();
        let src_grad_layout = std::alloc::Layout::from_size_align(src_grad_bytes, 16).unwrap();
        let src_grad_ptr = unsafe { std::alloc::alloc(src_grad_layout) };
        assert!(!src_grad_ptr.is_null());
        src.grad = src_grad_ptr as *mut std::ffi::c_void;

        // Run backward pass
        execute_layer_norm_back_generic(&mut dst, &src, 1e-5);

        // Verify the quantized output is non-trivial
        let grad_bytes =
            unsafe { std::slice::from_raw_parts(src_grad_ptr as *const u8, src_grad_bytes) };
        let mut has_nonzero = false;
        let block_bytes = 258usize;
        let n_blocks = src_grad_bytes / block_bytes;
        for blk in 0..n_blocks {
            let blk_start = blk * block_bytes;
            let d_bits = grad_bytes[blk_start] as u16 | ((grad_bytes[blk_start + 1] as u16) << 8);
            let d = crate::Fp16(d_bits).to_f32();
            if d.abs() > 1e-6 {
                has_nonzero = true;
                break;
            }
        }
        assert!(has_nonzero, "Expected non-trivial Q8_0 gradients");

        unsafe {
            std::alloc::dealloc(src_ptr, src_layout);
        }
        unsafe {
            std::alloc::dealloc(grad_ptr, grad_layout);
        }
        unsafe {
            std::alloc::dealloc(src_grad_ptr, src_grad_layout);
        }
    }

    #[test]
    fn test_layer_norm_back_generic_f16() {
        // Test LayerNormBack on an F16 tensor
        let ne = [4, 2, 0, 0]; // 2 channels of 4
        let mut src = crate::Tensor::new(Type::F16, &ne);
        let n_elements = 8;

        let src_layout = std::alloc::Layout::from_size_align(n_elements * 2, 2).unwrap();
        let src_ptr = unsafe { std::alloc::alloc(src_layout) };
        assert!(!src_ptr.is_null());
        src.data = src_ptr as *mut std::ffi::c_void;

        let test_data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let f16_slice = unsafe { std::slice::from_raw_parts_mut(src_ptr as *mut u16, n_elements) };
        for (i, &v) in test_data.iter().enumerate() {
            f16_slice[i] = crate::Fp16::from_f32(v).0;
        }

        let grad_layout = std::alloc::Layout::from_size_align(n_elements * 4, 4).unwrap();
        let grad_ptr = unsafe { std::alloc::alloc(grad_layout) };
        assert!(!grad_ptr.is_null());
        let mut dst = crate::Tensor::new(Type::F32, &ne);
        dst.grad = grad_ptr as *mut std::ffi::c_void;

        let dy_data = unsafe { std::slice::from_raw_parts_mut(grad_ptr as *mut f32, n_elements) };
        dy_data.copy_from_slice(&test_data);

        let src_grad_ptr = unsafe { std::alloc::alloc(grad_layout) };
        assert!(!src_grad_ptr.is_null());
        src.grad = src_grad_ptr as *mut std::ffi::c_void;

        execute_layer_norm_back_generic(&mut dst, &src, 1e-5);

        let result = unsafe { std::slice::from_raw_parts(src_grad_ptr as *const u16, n_elements) };
        let result_f32: Vec<f32> = result
            .iter()
            .map(|&bits| crate::Fp16(bits).to_f32())
            .collect();

        for &val in &result_f32 {
            assert!(val.is_finite(), "Gradient should be finite: {}", val);
        }

        let non_zero_count = result_f32.iter().filter(|&&x| x.abs() > 1e-5).count();
        assert!(
            non_zero_count > 0,
            "Expected some non-zero gradients, got none"
        );

        unsafe {
            std::alloc::dealloc(src_ptr, src_layout);
        }
        unsafe {
            std::alloc::dealloc(grad_ptr, grad_layout);
        }
        unsafe {
            std::alloc::dealloc(src_grad_ptr, grad_layout);
        }
    }

    #[test]
    fn test_l2_norm_back_generic() {
        // Test L2Norm backward on F32
        let ne = [4, 2, 0, 0];
        let mut src = crate::Tensor::new(Type::F32, &ne);
        let n_elements = 8;

        let src_layout = std::alloc::Layout::from_size_align(n_elements * 4, 4).unwrap();
        let src_ptr = unsafe { std::alloc::alloc(src_layout) };
        assert!(!src_ptr.is_null());
        let src_f32 = unsafe { std::slice::from_raw_parts_mut(src_ptr as *mut f32, n_elements) };
        src_f32.copy_from_slice(&[3.0, 0.0, 4.0, 0.0, 1.0, 5.0, 9.0, 2.0]);
        src.data = src_ptr as *mut std::ffi::c_void;

        let grad_layout = std::alloc::Layout::from_size_align(n_elements * 4, 4).unwrap();
        let grad_ptr = unsafe { std::alloc::alloc(grad_layout) };
        assert!(!grad_ptr.is_null());
        let mut dst = crate::Tensor::new(Type::F32, &ne);
        dst.grad = grad_ptr as *mut std::ffi::c_void;

        let dy_data = unsafe { std::slice::from_raw_parts_mut(grad_ptr as *mut f32, n_elements) };
        dy_data.copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        let src_grad_ptr = unsafe { std::alloc::alloc(grad_layout) };
        assert!(!src_grad_ptr.is_null());
        src.grad = src_grad_ptr as *mut std::ffi::c_void;

        execute_l2_norm_back_generic(&mut dst, &src, 1e-5);

        let result = unsafe { std::slice::from_raw_parts(src_grad_ptr as *const f32, n_elements) };
        for &val in result {
            assert!(val.is_finite(), "Gradient should be finite: {}", val);
        }

        unsafe {
            std::alloc::dealloc(src_ptr, src_layout);
        }
        unsafe {
            std::alloc::dealloc(grad_ptr, grad_layout);
        }
        unsafe {
            std::alloc::dealloc(src_grad_ptr, grad_layout);
        }
    }

    #[test]
    fn test_group_norm_back_generic() {
        // Test GroupNorm backward on F32
        let ne = [4, 4, 1, 0]; // 4 channels, each of 4 elements, 1 batch
        let mut src = crate::Tensor::new(Type::F32, &ne);
        let n_elements = 64; // 4 * 4 * 4

        let src_layout = std::alloc::Layout::from_size_align(n_elements * 4, 4).unwrap();
        let src_ptr = unsafe { std::alloc::alloc(src_layout) };
        assert!(!src_ptr.is_null());
        let src_f32 = unsafe { std::slice::from_raw_parts_mut(src_ptr as *mut f32, n_elements) };
        for i in 0..n_elements {
            src_f32[i] = (i as f32) / 10.0;
        }
        src.data = src_ptr as *mut std::ffi::c_void;
        src.op_params[0] = 2; // 2 groups

        let grad_layout = std::alloc::Layout::from_size_align(n_elements * 4, 4).unwrap();
        let grad_ptr = unsafe { std::alloc::alloc(grad_layout) };
        assert!(!grad_ptr.is_null());
        let mut dst = crate::Tensor::new(Type::F32, &ne);
        dst.grad = grad_ptr as *mut std::ffi::c_void;

        let dy_data = unsafe { std::slice::from_raw_parts_mut(grad_ptr as *mut f32, n_elements) };
        for i in 0..n_elements {
            dy_data[i] = ((n_elements - i) as f32) / 10.0;
        }

        let src_grad_ptr = unsafe { std::alloc::alloc(grad_layout) };
        assert!(!src_grad_ptr.is_null());
        src.grad = src_grad_ptr as *mut std::ffi::c_void;

        // Need to set channels properly for GroupNorm
        // GroupNorm normalizes across groups of channels
        let channels = 4; // src.ne[src.n_dims() - 2]
        let channel_size = 4; // src.ne[src.n_dims() - 1]
                              // Set ne to match the shape that GroupNorm expects
        src.ne[0] = channels as i64; // n_channels
        src.ne[1] = channel_size as i64; // channel_size
        src.ne[2] = 4; // batch dimension

        execute_group_norm_back_generic(&mut dst, &src, 1e-5);

        let result = unsafe { std::slice::from_raw_parts(src_grad_ptr as *const f32, n_elements) };
        for &val in result {
            assert!(val.is_finite(), "Gradient should be finite: {}", val);
        }

        unsafe {
            std::alloc::dealloc(src_ptr, src_layout);
        }
        unsafe {
            std::alloc::dealloc(grad_ptr, grad_layout);
        }
        unsafe {
            std::alloc::dealloc(src_grad_ptr, grad_layout);
        }
    }
}
