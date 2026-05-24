//! Convolution operations implementation
//!
//! This module contains implementations of various convolution operations,
//! mirroring the functionality found in `ggml/src/ggml-cpu/ops.cpp`.
//!
//! Supported operations:
//! - `conv_2d`: Standard 2D convolution
//! - `conv_2d_dw`: 2D depthwise convolution
//! - `conv_transpose_1d`: 1D transposed convolution (deconvolution)
//! - `conv_transpose_2d`: 2D transposed convolution (deconvolution)

use crate::Fp16;

// ============================================================================
// 2D Convolution (conv_2d)
// ============================================================================

/// Parameters for 2D convolution
#[derive(Debug, Clone, Copy)]
pub struct Conv2DParams {
    /// Stride along x axis
    pub stride_x: i32,
    /// Stride along y axis
    pub stride_y: i32,
    /// Padding along x axis
    pub pad_x: i32,
    /// Padding along y axis
    pub pad_y: i32,
    /// Dilation along x axis
    pub dilation_x: i32,
    /// Dilation along y axis
    pub dilation_y: i32,
}

impl Default for Conv2DParams {
    fn default() -> Self {
        Self {
            stride_x: 1,
            stride_y: 1,
            pad_x: 0,
            pad_y: 0,
            dilation_x: 1,
            dilation_y: 1,
        }
    }
}

/// Execute 2D convolution (F32 kernel + F32 input -> F32 output)
///
/// This implements a standard 2D convolution using the im2col + GEMM approach.
///
/// # Tensor layouts:
/// - kernel: [KW, KH, IC, OC]
/// - src: [W, H, C, N]
/// - dst: [OW, OH, OC, N]
pub fn execute_conv_2d_f32(
    dst: &mut crate::Tensor,
    kernel: &crate::Tensor,
    src: &crate::Tensor,
    params: Conv2DParams,
    ith: usize,
    nth: usize,
) {
    let c_in = src.ne[2];
    let c_out = kernel.ne[3];
    let src_w = src.ne[0];
    let src_h = src.ne[1];
    let knl_w = kernel.ne[0];
    let knl_h = kernel.ne[1];
    let dst_w = dst.ne[0];
    let dst_h = dst.ne[1];

    // Get data slices
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };

    // Zero destination (we accumulate into it)
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    let knl_n = knl_w * knl_h * c_in;
    let patch_total = dst.ne[3] * dst_w * dst_h;

    // Parallelize over patches (output spatial positions × batches)
    let patches_per_thread = (patch_total + nth as i64 - 1) / nth as i64;
    let patch_start = (ith as i64) * patches_per_thread;
    let patch_end = (patch_start + patches_per_thread).min(patch_total);

    // Pre-compute kernel data for faster access
    // Kernel layout: [KW, KH, IC, OC] -> flattened
    let kernel_data = unsafe {
        std::slice::from_raw_parts(kernel.data as *const f32, kernel.nelements() as usize)
    };

    for p in patch_start..patch_end {
        let batch_n = p / (dst_w * dst_h);
        let src_x = (p / dst_w) % dst_h;
        let src_y = p % dst_w;

        // Build im2col patch
        let mut patch = vec![0.0f32; knl_n as usize * c_in as usize];

        for ic in 0..c_in {
            for ky in 0..knl_h {
                for kx in 0..knl_w {
                    let sy = src_x * (params.stride_y as i64) + ky * (params.dilation_y as i64)
                        - (params.pad_y as i64);
                    let sx = src_y * (params.stride_x as i64) + kx * (params.dilation_x as i64)
                        - (params.pad_x as i64);

                    let idx = (ic * (knl_h * knl_w) + ky * knl_w + kx) as usize;

                    let src_val = if sy >= 0 && sy < src_h && sx >= 0 && sx < src_w {
                        let src_ptr = unsafe {
                            (src_data.as_ptr() as *const u8)
                                .add(batch_n as usize * src.nb[3] as usize)
                                .add(sx as usize * src.nb[0] as usize)
                                .add(ic as usize * src.nb[2] as usize)
                                as *const f32
                        };
                        unsafe { *src_ptr }
                    } else {
                        0.0
                    };

                    patch[idx] = src_val;
                }
            }
        }

        // GEMM: patch x kernel -> output
        // patch: [knl_n * c_in] -> treated as [patch_n, knl_n]
        // kernel: [knl_n, c_out]
        for oc in 0..c_out {
            let mut sum = 0.0;
            for kn in 0..knl_n {
                // kernel[knl_n * c_out + kn * c_out + oc]
                let k_idx = (kn * c_out + oc) as usize;
                sum += patch[kn as usize] * kernel_data[k_idx];
            }

            // Write to output using offset calculation
            let dst_offset = (src_x as usize) * dst.nb[0] as usize
                + (src_y as usize) * dst.nb[1] as usize
                + (oc as usize) * dst.nb[2] as usize
                + (batch_n as usize) * dst.nb[3] as usize;

            dst_data[dst_offset] += sum;
        }
    }
}

/// Execute 2D convolution (F16 kernel + F32 input -> F32 output)
pub fn execute_conv_2d_f16_f32(
    dst: &mut crate::Tensor,
    kernel: &crate::Tensor,
    src: &crate::Tensor,
    params: Conv2DParams,
    ith: usize,
    nth: usize,
) {
    let c_in = src.ne[2];
    let c_out = kernel.ne[3];
    let src_w = src.ne[0];
    let src_h = src.ne[1];
    let knl_w = kernel.ne[0];
    let knl_h = kernel.ne[1];
    let dst_w = dst.ne[0];
    let dst_h = dst.ne[1];

    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };
    let kernel_data = unsafe {
        std::slice::from_raw_parts(kernel.data as *const u16, kernel.nelements() as usize)
    };

    // Zero destination
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    let knl_n = knl_w * knl_h * c_in;
    let patch_total = dst.ne[3] * dst_w * dst_h;

    let patches_per_thread = (patch_total + nth as i64 - 1) / nth as i64;
    let patch_start = (ith as i64) * patches_per_thread;
    let patch_end = (patch_start + patches_per_thread).min(patch_total);

    for p in patch_start..patch_end {
        let batch_n = p / (dst_w * dst_h);
        let src_x = (p / dst_w) % dst_h;
        let src_y = p % dst_w;

        // Build im2col patch (as F16)
        let mut patch_f16 = vec![0u16; (knl_n * c_in) as usize];
        let mut patch_f32 = vec![0.0f32; (knl_n * c_in) as usize];

        for ic in 0..c_in {
            for ky in 0..knl_h {
                for kx in 0..knl_w {
                    let sy = src_x * (params.stride_y as i64) + ky * (params.dilation_y as i64)
                        - (params.pad_y as i64);
                    let sx = src_y * (params.stride_x as i64) + kx * (params.dilation_x as i64)
                        - (params.pad_x as i64);

                    let idx = (ic * (knl_h * knl_w) + ky * knl_w + kx) as usize;

                    let src_val = if sy >= 0 && sy < src_h && sx >= 0 && sx < src_w {
                        let src_ptr = unsafe {
                            (src_data.as_ptr() as *const u8)
                                .add(batch_n as usize * src.nb[3] as usize)
                                .add(sx as usize * src.nb[0] as usize)
                                .add(ic as usize * src.nb[2] as usize)
                                as *const f32
                        };
                        unsafe { *src_ptr }
                    } else {
                        0.0
                    };

                    patch_f16[idx] = Fp16::from_f32(src_val).0;
                    patch_f32[idx] = src_val;
                }
            }
        }

        // GEMM with F16 kernel
        for oc in 0..c_out {
            let mut sum = 0.0;
            for kn in 0..knl_n {
                let k_val = Fp16(kernel_data[(kn * c_out + oc) as usize]).to_f32();
                sum += patch_f32[kn as usize] * k_val;
            }

            let dst_offset = (src_x as usize) * dst.nb[0] as usize
                + (src_y as usize) * dst.nb[1] as usize
                + (oc as usize) * dst.nb[2] as usize
                + (batch_n as usize) * dst.nb[3] as usize;

            dst_data[dst_offset] += sum;
        }
    }
}

// ============================================================================
// 2D Depthwise Convolution (conv_2d_dw)
// ============================================================================

/// Execute 2D depthwise convolution
///
/// In depthwise convolution, each input channel has its own filter.
/// kernel: [KW, KH, C, 1]
/// src: [W, H, C, N]
/// dst: [OW, OH, C, N]
pub fn execute_conv_2d_dw(
    dst: &mut crate::Tensor,
    kernel: &crate::Tensor,
    src: &crate::Tensor,
    params: Conv2DParams,
    ith: usize,
    nth: usize,
) {
    let c = src.ne[2];
    let src_w = src.ne[0];
    let src_h = src.ne[1];
    let knl_w = kernel.ne[0];
    let knl_h = kernel.ne[1];
    let dst_w = dst.ne[0];
    let dst_h = dst.ne[1];

    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };
    let kernel_data = unsafe {
        std::slice::from_raw_parts(kernel.data as *const f32, kernel.nelements() as usize)
    };

    // Zero destination
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    let patch_total = dst.ne[3] * dst_w * dst_h;

    let patches_per_thread = (patch_total + nth as i64 - 1) / nth as i64;
    let patch_start = (ith as i64) * patches_per_thread;
    let patch_end = (patch_start + patches_per_thread).min(patch_total);

    for p in patch_start..patch_end {
        let batch_n = p / (dst_w * dst_h);
        let src_x = (p / dst_w) % dst_h;
        let src_y = p % dst_w;

        // Process each channel independently
        for c_idx in 0..c {
            let mut sum = 0.0;

            for ky in 0..knl_h {
                for kx in 0..knl_w {
                    let sy = src_x * (params.stride_y as i64) + ky * (params.dilation_y as i64)
                        - (params.pad_y as i64);
                    let sx = src_y * (params.stride_x as i64) + kx * (params.dilation_x as i64)
                        - (params.pad_x as i64);

                    if sy >= 0 && sy < src_h && sx >= 0 && sx < src_w {
                        let src_ptr = unsafe {
                            (src_data.as_ptr() as *const u8)
                                .add(batch_n as usize * src.nb[3] as usize)
                                .add(sx as usize * src.nb[0] as usize)
                                .add(c_idx as usize * src.nb[2] as usize)
                                as *const f32
                        };
                        let k_idx = (kx + ky * knl_w + c_idx * knl_w * knl_h) as usize;
                        sum += unsafe { *src_ptr } * kernel_data[k_idx];
                    }
                }
            }

            let dst_offset = (src_x as usize) * dst.nb[0] as usize
                + (src_y as usize) * dst.nb[1] as usize
                + (c_idx as usize) * dst.nb[2] as usize
                + (batch_n as usize) * dst.nb[3] as usize;

            dst_data[dst_offset] += sum;
        }
    }
}

// ============================================================================
// 1D Transposed Convolution (conv_transpose_1d)
// ============================================================================

/// Execute 1D transposed convolution (deconvolution)
///
/// This is the gradient of conv_1d with respect to the input.
/// kernel: [K, Cout, Cin]
/// src: [L, Cin, N] (where L is sequence length)
/// dst: [L', Cout, N]
pub fn execute_conv_transpose_1d_f32(
    dst: &mut crate::Tensor,
    kernel: &crate::Tensor,
    src: &crate::Tensor,
    stride: i32,
    ith: usize,
    nth: usize,
) {
    let k = kernel.ne[0];
    let cout = kernel.ne[1];
    let cin = kernel.ne[2];
    let l = src.ne[0];
    let n = src.ne[1];

    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };
    let kernel_data = unsafe {
        std::slice::from_raw_parts(kernel.data as *const f32, kernel.nelements() as usize)
    };

    // Zero destination
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    // Parallelize over output positions
    let nr = dst.ne[1]; // total output rows
    let dr = (nr + nth as i64 - 1) / nth as i64;
    let ir0 = (ith as i64) * dr;
    let ir1 = (ir0 + dr).min(nr);

    for i1 in ir0..ir1 {
        let dst_base = (i1 as usize) * dst.nb[1] as usize;

        for i10 in 0..l {
            for i00 in 0..k {
                let dst_pos = i10 * (stride as i64) + i00;
                if dst_pos < dst.ne[0] {
                    let mut sum = 0.0;
                    for ic in 0..cin {
                        let src_idx = (i10 * l + i1) as usize * n as usize + ic as usize;
                        let src_val = src_data[src_idx];
                        let k_idx = (i00 * cout * cin + ic * cout + i1) as usize;
                        sum += src_val * kernel_data[k_idx];
                    }

                    dst_data[dst_base + (dst_pos as usize) * (dst.nb[0]) + i10 as usize] += sum;
                }
            }
        }
    }
}

pub fn execute_conv_transpose_1d_f16_f32(
    dst: &mut crate::Tensor,
    kernel: &crate::Tensor,
    src: &crate::Tensor,
    stride: i32,
    ith: usize,
    nth: usize,
) {
    let k = kernel.ne[0];
    let cout = kernel.ne[1];
    let cin = kernel.ne[2];
    let l = src.ne[0];
    let n = src.ne[1];

    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };
    let kernel_data = unsafe {
        std::slice::from_raw_parts(kernel.data as *const u16, kernel.nelements() as usize)
    };

    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    let nr = dst.ne[1];
    let dr = (nr + nth as i64 - 1) / nth as i64;
    let ir0 = (ith as i64) * dr;
    let ir1 = (ir0 + dr).min(nr);

    for i1 in ir0..ir1 {
        let dst_base = (i1 as usize) * dst.nb[1] as usize;

        for i10 in 0..l {
            for i00 in 0..k {
                let dst_pos = i10 * (stride as i64) + i00;
                if dst_pos < dst.ne[0] {
                    let mut sum = 0.0;
                    for ic in 0..cin {
                        let src_idx = (i10 * l + i1) as usize * n as usize + ic as usize;
                        let src_val = src_data[src_idx];
                        let k_idx = (i00 * cout * cin + ic * cout + i1 as i64) as usize;
                        let k_val = Fp16(kernel_data[k_idx]).to_f32();
                        sum += src_val * k_val;
                    }

                    dst_data[dst_base + (dst_pos as usize) * (dst.nb[0]) + i10 as usize] += sum;
                }
            }
        }
    }
}

// ============================================================================
// 2D Transposed Convolution (conv_transpose_2d)
// ============================================================================

/// Execute 2D transposed convolution (deconvolution)
///
/// kernel: [Kw, Kh, Cout, Cin]
/// src: [Sw, Sh, Cin, N]
/// dst: [OW, OH, Cout, N]
pub fn execute_conv_transpose_2d_f32(
    dst: &mut crate::Tensor,
    kernel: &crate::Tensor,
    src: &crate::Tensor,
    stride: i32,
    ith: usize,
    nth: usize,
) {
    let kw = kernel.ne[0];
    let kh = kernel.ne[1];
    let cout = kernel.ne[2];
    let cin = kernel.ne[3];
    let sw = src.ne[0];
    let sh = src.ne[1];

    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };
    let kernel_data = unsafe {
        std::slice::from_raw_parts(kernel.data as *const f32, kernel.nelements() as usize)
    };

    // Zero destination
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    // Parallelize over output channels
    let np = dst.ne[2]; // number of output channels
    let dp = (np + nth as i64 - 1) / nth as i64;
    let ip0 = (ith as i64) * dp;
    let ip1 = (ip0 + dp).min(np);

    for i2 in ip0..ip1 {
        let _dst_base = (i2 as usize) * dst.nb[2] as usize;

        for i11 in 0..sh {
            for i10 in 0..sw {
                let src_idx = i11 * sw + i10;
                let src_val = src_data[src_idx as usize];

                for i01 in 0..kh {
                    for i00 in 0..kw {
                        let dst_y = i11 * (stride as i64) + i01;
                        let dst_x = i10 * (stride as i64) + i00;

                        if dst_y < dst.ne[1] && dst_x < dst.ne[0] {
                            let i2_us = i2 as usize;
                            let i11_us = i11 as usize;
                            let _k_idx = (i00 * kh * cout * cin
                                + i01 * cout * cin
                                + i2_us as i64 * cin
                                + i11_us as i64) as usize;
                            // Actually: kernel[i00, i01, i2, i11]
                            let k_idx2 = (i00 * kh * cout * cin
                                + i01 * (cout * cin)
                                + i2_us as i64 * cin
                                + i11_us as i64) as usize;
                            dst_data[dst_y as usize * dst.nb[1] as usize
                                + dst_x as usize * dst.nb[0] as usize] +=
                                src_val * kernel_data[k_idx2];
                        }
                    }
                }
            }
        }
    }
}

pub fn execute_conv_transpose_2d_f16_f32(
    dst: &mut crate::Tensor,
    kernel: &crate::Tensor,
    src: &crate::Tensor,
    stride: i32,
    ith: usize,
    nth: usize,
) {
    let kw = kernel.ne[0];
    let kh = kernel.ne[1];
    let cout = kernel.ne[2];
    let cin = kernel.ne[3];
    let sw = src.ne[0];
    let sh = src.ne[1];

    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };
    let kernel_data = unsafe {
        std::slice::from_raw_parts(kernel.data as *const u16, kernel.nelements() as usize)
    };

    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    let np = dst.ne[2];
    let dp = (np + nth as i64 - 1) / nth as i64;
    let ip0 = (ith as i64) * dp;
    let ip1 = (ip0 + dp).min(np);

    for i2 in ip0..ip1 {
        let _dst_base = (i2 as usize) * dst.nb[2] as usize;

        for i11 in 0..sh {
            for i10 in 0..sw {
                let src_idx = i11 * sw + i10;
                let src_val = src_data[src_idx as usize];

                for i01 in 0..kh {
                    for i00 in 0..kw {
                        let dst_y = i11 * (stride as i64) + i01;
                        let dst_x = i10 * (stride as i64) + i00;

                        if dst_y < dst.ne[1] && dst_x < dst.ne[0] {
                            let i2_us = i2 as usize;
                            let i11_us = i11 as usize;
                            let k_val = Fp16(
                                kernel_data[(i00 * kh * cout * cin
                                    + i01 * (cout * cin)
                                    + i2_us as i64 * cin
                                    + i11_us as i64)
                                    as usize],
                            )
                            .to_f32();
                            dst_data[dst_y as usize * dst.nb[1] as usize
                                + dst_x as usize * dst.nb[0] as usize] += src_val * k_val;
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Public API
// ============================================================================

/// Execute convolution operation based on data types
pub fn execute_conv(
    dst: &mut crate::Tensor,
    kernel: &crate::Tensor,
    src: &crate::Tensor,
    params: Conv2DParams,
    conv_type: ConvType,
    ith: usize,
    nth: usize,
) {
    match conv_type {
        ConvType::Conv2D => {
            if kernel.type_ == crate::Type::F16 {
                execute_conv_2d_f16_f32(dst, kernel, src, params, ith, nth);
            } else {
                execute_conv_2d_f32(dst, kernel, src, params, ith, nth);
            }
        }
        ConvType::Conv2DDW => {
            execute_conv_2d_dw(dst, kernel, src, params, ith, nth);
        }
    }
}

/// Execute transposed convolution based on data types
pub fn execute_conv_transpose(
    dst: &mut crate::Tensor,
    kernel: &crate::Tensor,
    src: &crate::Tensor,
    stride: i32,
    conv_type: ConvTransposeType,
    ith: usize,
    nth: usize,
) {
    match conv_type {
        ConvTransposeType::Transpose1D => {
            if kernel.type_ == crate::Type::F16 {
                execute_conv_transpose_1d_f16_f32(dst, kernel, src, stride, ith, nth);
            } else {
                execute_conv_transpose_1d_f32(dst, kernel, src, stride, ith, nth);
            }
        }
        ConvTransposeType::Transpose2D => {
            if kernel.type_ == crate::Type::F16 {
                execute_conv_transpose_2d_f16_f32(dst, kernel, src, stride, ith, nth);
            } else {
                execute_conv_transpose_2d_f32(dst, kernel, src, stride, ith, nth);
            }
        }
    }
}

/// Convolution operation type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvType {
    /// Standard 2D convolution
    Conv2D,
    /// 2D depthwise convolution
    Conv2DDW,
}

/// Transposed convolution operation type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvTransposeType {
    /// 1D transposed convolution
    Transpose1D,
    /// 2D transposed convolution
    Transpose2D,
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_conv2d_params_default() {
        let params = Conv2DParams::default();
        assert_eq!(params.stride_x, 1);
        assert_eq!(params.stride_y, 1);
        assert_eq!(params.pad_x, 0);
        assert_eq!(params.pad_y, 0);
        assert_eq!(params.dilation_x, 1);
        assert_eq!(params.dilation_y, 1);
    }

    #[test]
    fn test_conv2d_params_custom() {
        let params = Conv2DParams {
            stride_x: 2,
            stride_y: 2,
            pad_x: 1,
            pad_y: 1,
            dilation_x: 1,
            dilation_y: 1,
        };
        assert_eq!(params.stride_x, 2);
        assert_eq!(params.stride_y, 2);
        assert_eq!(params.pad_x, 1);
        assert_eq!(params.pad_y, 1);
    }

    #[test]
    fn test_conv_output_shape() {
        // For a 2D conv with:
        // - input: [32, 32, 3, 1] (W, H, C, N)
        // - kernel: [3, 3, 3, 16] (KW, KH, IC, OC)
        // - stride: 1, pad: 0, dilation: 1
        // Output should be: [30, 30, 16, 1]
        let input_w = 32_i64;
        let input_h = 32_i64;
        let kernel_w = 3_i64;
        let kernel_h = 3_i64;
        let stride = 1_i32;
        let pad = 0_i32;
        let dilation = 1_i32;

        let output_w = (input_w - (kernel_w + (kernel_w - 1) * ((dilation - 1) as i64))
            + 2 * (pad as i64))
            / (stride as i64)
            + 1;
        let output_h = (input_h - (kernel_h + (kernel_h - 1) * ((dilation - 1) as i64))
            + 2 * (pad as i64))
            / (stride as i64)
            + 1;

        assert_eq!(output_w, 30);
        assert_eq!(output_h, 30);
    }

    #[test]
    fn test_conv_output_shape_with_stride() {
        // For stride=2:
        let input_w = 32_i64;
        let kernel_w = 3_i64;
        let stride = 2_i32;
        let pad = 0_i32;
        let _dilation = 1_i32;

        let output_w = (input_w - kernel_w + 2 * (pad as i64)) / (stride as i64) + 1;

        assert_eq!(output_w, 15);
    }

    #[test]
    fn test_conv_output_shape_with_padding() {
        // For stride=1, pad=1:
        let input_w = 32_i64;
        let kernel_w = 3_i64;
        let stride = 1_i32;
        let pad = 1_i32;
        let _dilation = 1_i32;

        let output_w = (input_w - kernel_w + 2 * (pad as i64)) / (stride as i64) + 1;

        assert_eq!(output_w, 32);
    }

    #[test]
    fn test_conv_transpose_output_shape() {
        // For transposed conv with stride=2:
        // input: [8, 8, C, N]
        // kernel: [3, 3, C, C]
        // output should be: [14, 14, C, N]
        let input_w = 8_i64;
        let kernel_w = 3_i64;
        let stride = 2_i32;

        // Formula for transposed conv: (input_w - 1) * stride + kernel_w
        let output_w = (input_w - 1) * (stride as i64) + kernel_w;

        assert_eq!(output_w, 17);
    }
}
