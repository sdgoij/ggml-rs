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
            let block_size = 64usize;
            let block_bytes = 16usize;
            let n_blocks = nelements.div_ceil(block_size);
            for blk in 0..n_blocks {
                let blk_start = blk * block_bytes;
                if blk_start + block_bytes > src_data.len() {
                    break;
                }
                let scale_bits =
                    src_data[blk_start] as u16 | ((src_data[blk_start + 1] as u16) << 8);
                let scale = crate::Fp16(scale_bits).to_f32();
                let delta_bits =
                    src_data[blk_start + 2] as u16 | ((src_data[blk_start + 3] as u16) << 8);
                let delta = crate::Fp16(delta_bits).to_f32();
                let q_data = &src_data[blk_start + 4..blk_start + 12];
                for (q, &q_val) in q_data.iter().enumerate() {
                    let val_lo = q_val & 0x0F;
                    let val_hi = q_val >> 4;
                    let idx = blk * block_size + q * 8;
                    for b in 0..8 {
                        let bit = ((if b < 4 { val_lo } else { val_hi }) >> (b % 4)) & 1;
                        let elem_idx = idx + b;
                        if elem_idx < nelements {
                            data[elem_idx] = scale * (bit as f32 * 2.0 - 1.0) + delta;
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
                for q in 0..128 {
                    let idx = blk * block_size + q * 2;
                    for b in 0..2 {
                        let elem_idx = idx + b;
                        if elem_idx < nelements {
                            let val = (src_data[blk_start + 2 + q * 2 + b] as i16 as i32) << 3;
                            data[elem_idx] = scale * val as f32;
                        }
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
    let grad_data = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut f32, n_elements) };

    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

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
            grad_data[(start + i) as usize] = dx_i;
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
    let grad_data = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut f32, n_elements) };

    let n_channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];
    let n_groups = if src.op_params[0] > 0 {
        src.op_params[0] as usize
    } else {
        n_channels as usize
    };

    normalize_group_back(
        &x_f32,
        dy_data,
        grad_data,
        eps,
        n_groups,
        n_channels as usize,
        channel_size as usize,
    );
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
    let grad_data = unsafe { std::slice::from_raw_parts_mut(src.grad as *mut f32, n_elements) };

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
            grad_data[(start + i) as usize] = dx_i;
        }
    }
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
}
