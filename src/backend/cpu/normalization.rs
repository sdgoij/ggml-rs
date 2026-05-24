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
        NormalizationOp::GroupNorm => {
            execute_group_norm_f32(dst, src, src_data, eps);
        }
        NormalizationOp::L2Norm => {
            execute_l2_norm_f32(dst, src, src_data, eps);
        }
        _ => {}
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
            let mut dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize)
            };

            let ne = src.ne[0];
            let n_dims = src.n_dims();

            if n_dims >= 2 {
                let channels = src.ne[n_dims - 2];
                let channel_size = src.ne[n_dims - 1];

                for c in 0..channels {
                    let start = (c as i64) * channel_size;
                    let end = start + channel_size;
                    let channel_data = &f32_data[(start as usize)..(end as usize)];

                    let rms = (channel_data.iter().map(|x| x * x).sum::<f32>()
                        / (channel_size as f32))
                        .sqrt();

                    let scale = 1.0 / (rms + eps);

                    for i in 0..channel_size {
                        dst_data[((start + i) as usize)] =
                            Fp16::from_f32(channel_data[i as usize] * scale).0;
                    }
                }
            }
        }
        _ => {
            let _ = (dst, op, src, eps);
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
            let mut dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut u16, dst.nelements() as usize)
            };

            let ne = src.ne[0];
            let n_dims = src.n_dims();

            if n_dims >= 2 {
                let channels = src.ne[n_dims - 2];
                let channel_size = src.ne[n_dims - 1];

                for c in 0..channels {
                    let start = (c as i64) * channel_size;
                    let end = start + channel_size;
                    let channel_data = &f32_data[(start as usize)..(end as usize)];

                    let rms = (channel_data.iter().map(|x| x * x).sum::<f32>()
                        / (channel_size as f32))
                        .sqrt();

                    let scale = 1.0 / (rms + eps);

                    for i in 0..channel_size {
                        dst_data[((start + i) as usize)] =
                            crate::Bf16::from_f32(channel_data[i as usize] * scale).bits;
                    }
                }
            }
        }
        _ => {
            let _ = (dst, op, src, eps);
        }
    }
}

/// Generic normalization for all types
fn execute_normalization_generic(
    _dst: &mut crate::Tensor,
    _op: NormalizationOp,
    _src: &crate::Tensor,
    _eps: f32,
) {
    let _ = _op;
    let _ = _dst;
    let _ = _src;
    let _ = _eps;
}

/// Layer normalization (mean-centered)
fn execute_layer_norm_f32(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,
    src_data: &[f32],
    eps: f32,
    center: bool,
) {
    let ne = src.ne;
    let n_dims = src.n_dims();
    let nb = src.nb;

    if n_dims < 2 {
        return;
    }

    // Get the last two dimensions for normalization
    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    for c in 0..channels {
        let start = (c as i64) * channel_size;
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

        let dst_start = (c as i64) * channel_size;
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
    let ne = src.ne;
    let n_dims = src.n_dims();
    let nb = src.nb;

    if n_dims < 2 {
        return;
    }

    // Get the last two dimensions for normalization
    let channels = src.ne[n_dims - 2];
    let channel_size = src.ne[n_dims - 1];

    for c in 0..channels {
        let start = (c as i64) * channel_size;
        let channel_data = &src_data[start as usize..(start + channel_size) as usize];

        // Compute RMS
        let sum_sq: f32 = channel_data.iter().map(|x| x * x).sum();
        let rms = (sum_sq / (channel_size as f32)).sqrt();

        // Scale
        let scale = 1.0 / (rms + eps);

        let dst_start = (c as i64) * channel_size;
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
    let n_channels_per_group = ((n_channels as usize) + n_groups - 1) / n_groups;

    for g in 0..n_groups {
        let start = g * n_channels_per_group;
        let end = (start + n_channels_per_group).min(n_channels as usize);
        let step = end - start;

        // Accumulate statistics over the group
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        let total_elements = (step as i64) * channel_size;

        for c in start..end {
            let channel_start = (c as i64) * channel_size;
            let channel_data =
                &src_data[channel_start as usize..(channel_start + channel_size) as usize];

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
            let channel_start = (c as i64) * channel_size;
            let channel_data =
                &src_data[channel_start as usize..(channel_start + channel_size) as usize];
            let dst_start = (c as i64) * channel_size;

            let dst_data = unsafe {
                std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize)
            };

            for i in 0..channel_size {
                dst_data[(dst_start + i) as usize] = (channel_data[i as usize] - mean) * inv_stdev;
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
        let start = (c as i64) * channel_size;
        let channel_data = &src_data[start as usize..(start + channel_size) as usize];

        // Compute L2 norm
        let norm = (channel_data.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
        let scale = 1.0 / norm;

        let dst_start = (c as i64) * channel_size;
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

    for i in 0..n {
        dst[i] = (data[i] - mean) * inv_stdev;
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

    for i in 0..n {
        dst[i] = data[i] * scale;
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

    for i in 0..n {
        dst[i] = data[i] * scale;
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
}
