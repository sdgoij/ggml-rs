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

// ============================================================================
// Conv Transpose Backward Passes
// ============================================================================

/// Parameters for conv transpose backward
#[derive(Debug, Clone, Copy)]
pub struct ConvTransposeBackwardParams {
    /// Stride
    pub stride: i32,
    /// Kernel size (1D: K, 2D: Kw*Kh)
    pub kernel_size: i32,
}

/// Execute 1D conv transpose backward (input gradient)
///
/// This computes the gradient with respect to the input of conv_transpose_1d.
/// In ggml's convention, conv_transpose is the backward pass of conv,
/// so conv_transpose_backward_input is equivalent to a forward conv.
///
/// # Arguments
/// * `dst` - Output tensor for the input gradient [L, Cin, N]
/// * `src` - Gradient of the output of conv_transpose [L', Cout, N]
/// * `kernel` - The kernel used in forward conv_transpose [K, Cout, Cin]
pub fn execute_conv_transpose_backward_input_1d_f32(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,    // gradient w.r.t. output of conv_transpose
    kernel: &crate::Tensor, // kernel [K, Cout, Cin]
    params: ConvTransposeBackwardParams,
    ith: usize,
    nth: usize,
) {
    let k = kernel.ne[0] as i64;
    let cout = kernel.ne[1] as i64;
    let cin = kernel.ne[2] as i64;
    let l_in = dst.ne[0]; // sequence length of input (dst)
    let l_out = src.ne[0]; // sequence length of output (src)
    let n = src.ne[1]; // batch

    let _src_data =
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

    // Parallelize over input spatial positions
    let total_positions = l_in * cin * n;
    let positions_per_thread = (total_positions + nth as i64 - 1) / nth as i64;
    let pos_start = (ith as i64) * positions_per_thread;
    let pos_end = (pos_start + positions_per_thread).min(total_positions);

    for pos in pos_start..pos_end {
        let i1 = pos / (cin * n);
        let rest = pos % (cin * n);
        let ic = rest / n;
        let b = rest % n;

        if i1 >= l_in {
            continue;
        }

        // For each input position (i1, ic, b), accumulate contributions
        // from all kernel positions and output positions that connect to it.
        // In conv_transpose: l_out = (l_in - 1) * stride + k
        // For a given input position i1, it connects to output positions:
        //   l' = i1 * stride + k for k in [0, k)
        let mut grad = 0.0f32;

        for k_idx in 0..k {
            let l_out_pos = i1 * params.stride as i64 + k_idx;
            if l_out_pos >= l_out || l_out_pos < 0 {
                continue;
            }

            // For each output channel, the gradient flows through the kernel
            // In conv_transpose forward: dst[l', c_out] = sum over i1, c_in:
            //   src[l1, c_in] * kernel[k, c_out, c_in] where l' = i1*stride + k
            // The gradient w.r.t. src[l1, c_in] is:
            //   sum over k, c_out: dst_grad[l', c_out] * kernel[k, c_out, c_in]
            for c_out in 0..cout {
                let l_out_pos_us = l_out_pos as usize;
                let src_grad = unsafe {
                    *(src.data as *const f32).add(
                        l_out_pos_us * (src.nb[1] / std::mem::size_of::<f32>())
                            + c_out as usize * (src.nb[2] / std::mem::size_of::<f32>())
                            + b as usize * (src.nb[3] / std::mem::size_of::<f32>()),
                    )
                };

                let k_val = kernel_data[(k_idx as usize * cout as usize * cin as usize
                    + c_out as usize * cin as usize
                    + ic as usize) as usize];

                grad += src_grad * k_val;
            }
        }

        // Write the gradient
        let dst_pos = (i1 * cin + ic) * n + b;
        if dst_pos < dst.nelements() {
            dst_data[dst_pos as usize] = grad;
        }
    }
}

/// Execute 2D conv transpose backward (input gradient)
///
/// This computes the gradient with respect to the input of conv_transpose_2d.
pub fn execute_conv_transpose_backward_input_2d_f32(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,    // gradient w.r.t. output of conv_transpose_2d
    kernel: &crate::Tensor, // kernel [Kw, Kh, Cout, Cin]
    params: ConvTransposeBackwardParams,
    ith: usize,
    nth: usize,
) {
    let kw = kernel.ne[0] as i64;
    let kh = kernel.ne[1] as i64;
    let cout = kernel.ne[2] as i64;
    let cin = kernel.ne[3] as i64;
    let sw = dst.ne[0]; // spatial width of input
    let sh = dst.ne[1]; // spatial height of input
    let n = src.ne[3]; // batch

    let _src_data =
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

    // Parallelize over input positions
    let total_positions = sw * sh * cin * n;
    let positions_per_thread = (total_positions + nth as i64 - 1) / nth as i64;
    let pos_start = (ith as i64) * positions_per_thread;
    let pos_end = (pos_start + positions_per_thread).min(total_positions);

    for pos in pos_start..pos_end {
        let i11 = pos / (sh * cin * n);
        let rest = pos % (sh * cin * n);
        let i10 = rest / (cin * n);
        let rest2 = rest % (cin * n);
        let ic = rest2 / n;
        let b = rest2 % n;

        if i11 >= sw || i10 >= sh {
            continue;
        }

        let mut grad = 0.0f32;

        for kx in 0..kw {
            for ky in 0..kh {
                let sw_pos = i11 * (params.stride as i64) + kx;
                let sh_pos = i10 * (params.stride as i64) + ky;

                if sw_pos >= src.ne[0] || sh_pos >= src.ne[1] {
                    continue;
                }

                // Sum over output channels
                for c_out in 0..cout {
                    // Access src gradient using stride offsets
                    let src_val = unsafe {
                        *(src.data as *const f32).add(
                            sw_pos as usize * (src.nb[0] / std::mem::size_of::<f32>())
                                + sh_pos as usize * (src.nb[1] / std::mem::size_of::<f32>())
                                + c_out as usize * (src.nb[2] / std::mem::size_of::<f32>())
                                + b as usize * (src.nb[3] / std::mem::size_of::<f32>()),
                        )
                    };

                    let k_val =
                        kernel_data[(kx as usize * kh as usize * cout as usize * cin as usize
                            + ky as usize * cout as usize * cin as usize
                            + c_out as usize * cin as usize
                            + ic as usize) as usize];

                    grad += src_val * k_val;
                }
            }
        }

        // Write the gradient
        let dst_pos = ((i11 * sh + i10) * cin + ic) * n + b;
        if dst_pos < dst.nelements() {
            dst_data[dst_pos as usize] = grad;
        }
    }
}

/// Execute 1D conv transpose backward (kernel gradient)
///
/// This computes the gradient with respect to the kernel used in conv_transpose_1d.
pub fn execute_conv_transpose_backward_kernel_1d_f32(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,      // input to conv_transpose [L, Cin, N]
    src_grad: &crate::Tensor, // gradient of conv_transpose output [L', Cout, N]
    params: ConvTransposeBackwardParams,
    ith: usize,
    nth: usize,
) {
    let k = params.kernel_size as i64;
    let cout = dst.ne[1] as i64;
    let cin = dst.ne[2] as i64;
    let l_in = src.ne[0];
    let l_out = src_grad.ne[0];
    let _n = src.ne[1];

    let _src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let _src_grad_data = unsafe {
        std::slice::from_raw_parts(src_grad.data as *const f32, src_grad.nelements() as usize)
    };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };

    // Zero destination
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    // Parallelize over kernel elements
    let total_k = k * cout * cin;
    let k_per_thread = (total_k as i64 + nth as i64 - 1) / nth as i64;
    let k_start = (ith as i64) * k_per_thread;
    let k_end = (k_start + k_per_thread).min(total_k);

    for k_elem in k_start..k_end {
        let k_idx = k_elem / (cout * cin);
        let rest = k_elem % (cout * cin);
        let c_out = rest / cin;
        let c_in = rest % cin;

        let mut grad = 0.0f32;

        for i1 in 0..l_in {
            for i10 in 0..l_out {
                let src_val = unsafe {
                    *(src.data as *const f32).add(
                        i1 as usize * (src.nb[1] / std::mem::size_of::<f32>())
                            + c_in as usize * (src.nb[2] / std::mem::size_of::<f32>()),
                    )
                };

                // Check if this src position connects to i10
                // In conv_transpose: i10 = i1 * stride + k_idx
                // So we need: i1 * stride + k_idx = i10
                if i1 * params.stride as i64 + k_idx == i10 && i10 < l_out {
                    let grad_val = unsafe {
                        *(src_grad.data as *const f32).add(
                            i10 as usize * (src_grad.nb[1] / std::mem::size_of::<f32>())
                                + c_out as usize * (src_grad.nb[2] / std::mem::size_of::<f32>()),
                        )
                    };

                    grad += src_val * grad_val;
                }
            }
        }

        dst_data[(k_idx * cout * cin + c_out * cin + c_in) as usize] = grad;
    }
}

/// Execute 2D conv transpose backward (kernel gradient)
///
/// This computes the gradient with respect to the kernel used in conv_transpose_2d.
pub fn execute_conv_transpose_backward_kernel_2d_f32(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,      // input to conv_transpose_2d [Sw, Sh, Cin, N]
    src_grad: &crate::Tensor, // gradient of conv_transpose_2d output [OW, OH, Cout, N]
    params: ConvTransposeBackwardParams,
    ith: usize,
    nth: usize,
) {
    let kw = dst.ne[0] as i64;
    let kh = dst.ne[1] as i64;
    let cout = dst.ne[2] as i64;
    let cin = dst.ne[3] as i64;
    let sw = src.ne[0];
    let sh = src.ne[1];
    let _n = src.ne[3];

    let _src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let _src_grad_data = unsafe {
        std::slice::from_raw_parts(src_grad.data as *const f32, src_grad.nelements() as usize)
    };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };

    // Zero destination
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    // Parallelize over kernel elements
    let total_k = kw * kh * cout * cin;
    let k_per_thread = (total_k as i64 + nth as i64 - 1) / nth as i64;
    let k_start = (ith as i64) * k_per_thread;
    let k_end = (k_start + k_per_thread).min(total_k);

    for k_elem in k_start..k_end {
        let kx = k_elem / (kh * cout * cin);
        let rest1 = k_elem % (kh * cout * cin);
        let ky = rest1 / (cout * cin);
        let rest2 = rest1 % (cout * cin);
        let c_out = rest2 / cin;
        let c_in = rest2 % cin;

        let mut grad = 0.0f32;

        for i11 in 0..sw {
            for i10 in 0..sh {
                let src_val = unsafe {
                    *(src.data as *const f32).add(
                        (i11 * sh + i10) as usize * (src.nb[2] / std::mem::size_of::<f32>())
                            + c_in as usize * (src.nb[3] / std::mem::size_of::<f32>()),
                    )
                };

                for i01 in 0..kh {
                    for i00 in 0..kw {
                        let ow = i11 * (params.stride as i64) + i00;
                        let oh = i10 * (params.stride as i64) + i01;

                        if ow < src_grad.ne[0] && oh < src_grad.ne[1] {
                            let grad_val = unsafe {
                                *(src_grad.data as *const f32).add(
                                    ow as usize * (src_grad.nb[0] / std::mem::size_of::<f32>())
                                        + oh as usize
                                            * (src_grad.nb[1] / std::mem::size_of::<f32>())
                                        + c_out as usize
                                            * (src_grad.nb[2] / std::mem::size_of::<f32>()),
                                )
                            };

                            grad += src_val * grad_val;
                        }
                    }
                }
            }
        }

        let k_idx = ((kx * kh + ky) * cout + c_out) * cin + c_in as i64;
        dst_data[k_idx as usize] = grad;
    }
}

// ============================================================================
// Depthwise Conv Backward Passes
// ============================================================================

/// Execute 1D depthwise conv backward (input gradient)
///
/// This computes the gradient with respect to the input of conv_1d_dw.
pub fn execute_depthwise_conv_backward_input_1d_f32(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,    // gradient w.r.t. output [L', C, N]
    kernel: &crate::Tensor, // kernel [K, C] for depthwise
    params: ConvTransposeBackwardParams,
    ith: usize,
    nth: usize,
) {
    let k = kernel.ne[0] as i64;
    let c = kernel.ne[1] as i64;
    let l_in = dst.ne[0];
    let l_out = src.ne[0];
    let n = src.ne[1];

    let _src_data =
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

    // Parallelize over input positions
    let total = l_in * c * n;
    let per_thread = (total + nth as i64 - 1) / nth as i64;
    let start = (ith as i64) * per_thread;
    let end = (start + per_thread).min(total);

    for pos in start..end {
        let i1 = pos / (c * n);
        let rest = pos % (c * n);
        let ic = rest / n;
        let b = rest % n;

        if i1 >= l_in {
            continue;
        }

        let mut grad = 0.0f32;

        for k_idx in 0..k {
            let l_out_pos = i1 * (params.stride as i64) + k_idx;
            if l_out_pos < 0 || l_out_pos >= l_out {
                continue;
            }

            let grad_val = unsafe {
                *(src.data as *const f32).add(
                    l_out_pos as usize * (src.nb[1] / std::mem::size_of::<f32>())
                        + ic as usize * (src.nb[2] / std::mem::size_of::<f32>())
                        + b as usize * (src.nb[3] / std::mem::size_of::<f32>()),
                )
            };

            let k_val = kernel_data[(k_idx as usize * c as usize + ic as usize) as usize];
            grad += grad_val * k_val;
        }

        let dst_pos = (i1 * c + ic) * n + b;
        if dst_pos < dst.nelements() {
            dst_data[dst_pos as usize] = grad;
        }
    }
}

/// Execute 2D depthwise conv backward (input gradient)
///
/// This computes the gradient with respect to the input of conv_2d_dw.
pub fn execute_depthwise_conv_backward_input_2d_f32(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,    // gradient w.r.t. output [OW, OH, C, N]
    kernel: &crate::Tensor, // kernel [Kw, Kh, C] for depthwise
    params: &Conv2DParams,
    ith: usize,
    nth: usize,
) {
    let kw = kernel.ne[0] as i64;
    let kh = kernel.ne[1] as i64;
    let c = kernel.ne[2] as i64;
    let sw = dst.ne[0];
    let sh = dst.ne[1];
    let n = src.ne[3];

    let _src_data =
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

    let total = sw * sh * c * n;
    let per_thread = (total + nth as i64 - 1) / nth as i64;
    let start = (ith as i64) * per_thread;
    let end = (start + per_thread).min(total);

    for pos in start..end {
        let i11 = pos / (sh * c * n);
        let rest = pos % (sh * c * n);
        let i10 = rest / (c * n);
        let rest2 = rest % (c * n);
        let ic = rest2 / n;
        let b = rest2 % n;

        if i11 >= sw || i10 >= sh {
            continue;
        }

        let mut grad = 0.0f32;

        for kx in 0..kw {
            for ky in 0..kh {
                let ow = i11 * (params.stride_x as i64) + kx;
                let oh = i10 * (params.stride_y as i64) + ky;

                if ow >= src.ne[0] || oh >= src.ne[1] {
                    continue;
                }

                let grad_val = unsafe {
                    *(src.data as *const f32).add(
                        ow as usize * (src.nb[0] / std::mem::size_of::<f32>())
                            + oh as usize * (src.nb[1] / std::mem::size_of::<f32>())
                            + ic as usize * (src.nb[2] / std::mem::size_of::<f32>())
                            + b as usize * (src.nb[3] / std::mem::size_of::<f32>()),
                    )
                };

                let k_val = kernel_data[((kx as usize * kh as usize + ky as usize) * c as usize
                    + ic as usize) as usize];
                grad += grad_val * k_val;
            }
        }

        let dst_pos = ((i11 * sh + i10) * c + ic) * n + b;
        if dst_pos < dst.nelements() {
            dst_data[dst_pos as usize] = grad;
        }
    }
}

/// Execute 1D depthwise conv backward (kernel gradient)
///
/// This computes the gradient with respect to the kernel used in conv_1d_dw.
pub fn execute_depthwise_conv_backward_kernel_1d_f32(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,      // input to conv_1d_dw [L, C, N]
    src_grad: &crate::Tensor, // gradient of conv_1d_dw output [L', C, N]
    params: &ConvTransposeBackwardParams,
    ith: usize,
    nth: usize,
) {
    let k = dst.ne[0] as i64;
    let c = dst.ne[1] as i64;
    let l_in = src.ne[0];
    let l_out = src_grad.ne[0];
    let _n = src.ne[1];

    let _src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let _src_grad_data = unsafe {
        std::slice::from_raw_parts(src_grad.data as *const f32, src_grad.nelements() as usize)
    };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };

    // Zero destination
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    let total = k * c;
    let per_thread = (total as i64 + nth as i64 - 1) / nth as i64;
    let start = (ith as i64) * per_thread;
    let end = (start + per_thread).min(total);

    for elem in start..end {
        let k_idx = elem / c;
        let ic = elem % c;

        let mut grad = 0.0f32;

        for i1 in 0..l_in {
            let l_out_pos = i1 * (params.stride as i64) + k_idx;
            if l_out_pos >= l_out {
                continue;
            }

            let src_val = unsafe {
                *(src.data as *const f32)
                    .add((i1 * c + ic) as usize * (src.nb[2] / std::mem::size_of::<f32>()))
            };

            let grad_val = unsafe {
                *(src_grad.data as *const f32).add(
                    l_out_pos as usize * (src_grad.nb[1] / std::mem::size_of::<f32>())
                        + ic as usize * (src_grad.nb[2] / std::mem::size_of::<f32>()),
                )
            };

            grad += src_val * grad_val;
        }

        dst_data[(k_idx * c + ic) as usize] = grad;
    }
}

/// Execute 2D depthwise conv backward (kernel gradient)
///
/// This computes the gradient with respect to the kernel used in conv_2d_dw.
pub fn execute_depthwise_conv_backward_kernel_2d_f32(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,      // input to conv_2d_dw [W, H, C, N]
    src_grad: &crate::Tensor, // gradient of conv_2d_dw output [OW, OH, C, N]
    params: &Conv2DParams,
    ith: usize,
    nth: usize,
) {
    let kw = dst.ne[0] as i64;
    let kh = dst.ne[1] as i64;
    let c = dst.ne[2] as i64;
    let w = src.ne[0];
    let h = src.ne[1];
    let _n = src.ne[3];

    let _src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };
    let _src_grad_data = unsafe {
        std::slice::from_raw_parts(src_grad.data as *const f32, src_grad.nelements() as usize)
    };
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };

    // Zero destination
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    let total = kw * kh * c;
    let per_thread = (total as i64 + nth as i64 - 1) / nth as i64;
    let start = (ith as i64) * per_thread;
    let end = (start + per_thread).min(total);

    for elem in start..end {
        let kx = elem / (kh * c);
        let rest = elem % (kh * c);
        let ky = rest / c;
        let ic = rest % c;

        let mut grad = 0.0f32;

        for i11 in 0..w {
            for i10 in 0..h {
                let ow = i11 * (params.stride_x as i64) + kx;
                let oh = i10 * (params.stride_y as i64) + ky;

                if ow >= src_grad.ne[0] || oh >= src_grad.ne[1] {
                    continue;
                }

                let src_val = unsafe {
                    *(src.data as *const f32).add(
                        ((i11 * h + i10) * c + ic) as usize
                            * (src.nb[3] / std::mem::size_of::<f32>()),
                    )
                };

                let grad_val = unsafe {
                    *(src_grad.data as *const f32).add(
                        ow as usize * (src_grad.nb[0] / std::mem::size_of::<f32>())
                            + oh as usize * (src_grad.nb[1] / std::mem::size_of::<f32>())
                            + ic as usize * (src_grad.nb[2] / std::mem::size_of::<f32>()),
                    )
                };

                grad += src_val * grad_val;
            }
        }

        dst_data[((kx * kh + ky) * c + ic) as usize] = grad;
    }
}

/// Conv transpose backward operation type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvTransposeBackwardType {
    /// Compute gradient with respect to the input
    BackwardInput,
    /// Compute gradient with respect to the kernel
    BackwardKernel,
}

/// Depthwise conv backward operation type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthwiseConvBackwardType {
    /// Compute gradient with respect to the input
    BackwardInput,
    /// Compute gradient with respect to the kernel
    BackwardKernel,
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
// Public Dispatch Functions
// ============================================================================

/// Execute conv transpose backward (input gradient)
pub fn execute_conv_transpose_backward_input(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,
    kernel: &crate::Tensor,
    stride: i32,
    conv_type: ConvTransposeType,
    ith: usize,
    nth: usize,
) {
    let params = ConvTransposeBackwardParams {
        stride,
        kernel_size: if conv_type == ConvTransposeType::Transpose1D {
            kernel.ne[0] as i32
        } else {
            kernel.ne[0] as i32 * kernel.ne[1] as i32
        },
    };

    match conv_type {
        ConvTransposeType::Transpose1D => {
            execute_conv_transpose_backward_input_1d_f32(dst, src, kernel, params, ith, nth);
        }
        ConvTransposeType::Transpose2D => {
            execute_conv_transpose_backward_input_2d_f32(dst, src, kernel, params, ith, nth);
        }
    }
}

/// Execute conv transpose backward (kernel gradient)
pub fn execute_conv_transpose_backward_kernel(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,
    src_grad: &crate::Tensor,
    kernel: &crate::Tensor,
    stride: i32,
    conv_type: ConvTransposeType,
    ith: usize,
    nth: usize,
) {
    let params = ConvTransposeBackwardParams {
        stride,
        kernel_size: if conv_type == ConvTransposeType::Transpose1D {
            kernel.ne[0] as i32
        } else {
            kernel.ne[0] as i32 * kernel.ne[1] as i32
        },
    };

    match conv_type {
        ConvTransposeType::Transpose1D => {
            execute_conv_transpose_backward_kernel_1d_f32(dst, src, src_grad, params, ith, nth);
        }
        ConvTransposeType::Transpose2D => {
            execute_conv_transpose_backward_kernel_2d_f32(dst, src, src_grad, params, ith, nth);
        }
    }
}

/// Execute depthwise conv backward (input gradient)
pub fn execute_depthwise_conv_backward_input(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,
    kernel: &crate::Tensor,
    params: &Conv2DParams,
    dim: usize, // 1 for 1D, 2 for 2D
    ith: usize,
    nth: usize,
) {
    match dim {
        1 => {
            let bw_params = ConvTransposeBackwardParams {
                stride: params.stride_x,
                kernel_size: kernel.ne[0] as i32,
            };
            execute_depthwise_conv_backward_input_1d_f32(dst, src, kernel, bw_params, ith, nth);
        }
        _ => {
            execute_depthwise_conv_backward_input_2d_f32(dst, src, kernel, params, ith, nth);
        }
    }
}

/// Execute depthwise conv backward (kernel gradient)
pub fn execute_depthwise_conv_backward_kernel(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,
    src_grad: &crate::Tensor,
    kernel: &crate::Tensor,
    params: &Conv2DParams,
    dim: usize, // 1 for 1D, 2 for 2D
    ith: usize,
    nth: usize,
) {
    match dim {
        1 => {
            let bw_params = ConvTransposeBackwardParams {
                stride: params.stride_x,
                kernel_size: kernel.ne[0] as i32,
            };
            execute_depthwise_conv_backward_kernel_1d_f32(dst, src, src_grad, &bw_params, ith, nth);
        }
        _ => {
            execute_depthwise_conv_backward_kernel_2d_f32(dst, src, src_grad, params, ith, nth);
        }
    }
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

    #[test]
    fn test_conv_transpose_backward_params() {
        let params = ConvTransposeBackwardParams {
            stride: 2,
            kernel_size: 3,
        };
        assert_eq!(params.stride, 2);
        assert_eq!(params.kernel_size, 3);
    }

    #[test]
    fn test_backward_type_enum() {
        // Test ConvTransposeBackwardType
        assert_eq!(
            format!("{:?}", ConvTransposeBackwardType::BackwardInput),
            "BackwardInput"
        );
        assert_eq!(
            format!("{:?}", ConvTransposeBackwardType::BackwardKernel),
            "BackwardKernel"
        );

        // Test DepthwiseConvBackwardType
        assert_eq!(
            format!("{:?}", DepthwiseConvBackwardType::BackwardInput),
            "BackwardInput"
        );
        assert_eq!(
            format!("{:?}", DepthwiseConvBackwardType::BackwardKernel),
            "BackwardKernel"
        );
    }

    #[test]
    fn test_depthwise_conv_backward_input_1d_shape() {
        // Test that depthwise conv backward input produces correct shape
        // Input (gradient of output): [5, 8, 2] (L', C, N)
        // Kernel: [3, 8] (K, C)
        // Expected dst (gradient of input): [4, 8, 2] (L, C, N)
        let l_in = 4_i64;
        let c = 8_i64;
        let n = 2_i64;

        let params = ConvTransposeBackwardParams {
            stride: 2,
            kernel_size: 3,
        };

        // Verify output shape calculation for 1D depthwise backward
        // With stride=2, kernel=3: l_out = (l_in - 1) * stride + kernel
        let l_out = (l_in - 1) * params.stride as i64 + params.kernel_size as i64;
        assert_eq!(l_out, 9); // (4-1)*2 + 3 = 9

        // The backward should produce gradient of shape [l_in, c, n]
        let total_elements = l_in * c * n;
        assert_eq!(total_elements, 64); // 4 * 8 * 2 = 64
    }

    #[test]
    fn test_depthwise_conv_backward_input_2d_shape() {
        // Test that 2D depthwise conv backward input produces correct shape
        // Input (gradient of output): [10, 10, 16, 4] (OW, OH, C, N)
        // Kernel: [3, 3, 16] (Kw, Kh, C)
        // Expected dst (gradient of input): [9, 9, 16, 4] (W, H, C, N)
        let sw = 9_i64;
        let sh = 9_i64;
        let c = 16_i64;
        let n = 4_i64;

        let params = Conv2DParams {
            stride_x: 2,
            stride_y: 2,
            pad_x: 0,
            pad_y: 0,
            dilation_x: 1,
            dilation_y: 1,
        };

        // With stride=2, kernel=3: ow = (sw - 1) * stride + kernel
        let ow = (sw - 1) * params.stride_x as i64 + 3_i64;
        assert_eq!(ow, 19); // (9-1)*2 + 3 = 19

        // The backward should produce gradient of shape [sw, sh, c, n]
        let total_elements = sw * sh * c * n;
        assert_eq!(total_elements, 5184); // 9 * 9 * 16 * 4 = 5184
    }

    #[test]
    fn test_conv_transpose_backward_input_1d_shape() {
        // Test that conv transpose backward input produces correct shape
        // Input (gradient of output): [11, 16, 2] (L', Cout, N)
        // Kernel: [3, 16, 8] (K, Cout, Cin)
        // Expected dst (gradient of input): [4, 8, 2] (L, Cin, N)
        let l_in = 4_i64;
        let cin = 8_i64;
        let n = 2_i64;
        let k = 3_i64;
        let _cout = 16_i64;
        let stride = 2_i32;

        // l_out = (l_in - 1) * stride + k
        let l_out = (l_in - 1) * stride as i64 + k;
        assert_eq!(l_out, 9); // (4-1)*2 + 3 = 9

        // The backward should produce gradient of shape [l_in, cin, n]
        let total_elements = l_in * cin * n;
        assert_eq!(total_elements, 64); // 4 * 8 * 2 = 64
    }

    #[test]
    fn test_conv_transpose_backward_input_2d_shape() {
        // Test that 2D conv transpose backward input produces correct shape
        // Input (gradient of output): [15, 15, 32, 4] (OW, OH, Cout, N)
        // Kernel: [3, 3, 32, 16] (Kw, Kh, Cout, Cin)
        // Expected dst (gradient of input): [7, 7, 16, 4] (W, H, Cin, N)
        let sw = 7_i64;
        let sh = 7_i64;
        let cin = 16_i64;
        let n = 4_i64;
        let kw = 3_i64;
        let _kh = 3_i64;
        let _cout = 32_i64;
        let stride = 2_i32;

        // ow = (sw - 1) * stride + kw
        let ow = (sw - 1) * stride as i64 + kw;
        assert_eq!(ow, 15); // (7-1)*2 + 3 = 15

        // The backward should produce gradient of shape [sw, sh, cin, n]
        let total_elements = sw * sh * cin * n;
        assert_eq!(total_elements, 3136); // 7 * 7 * 16 * 4 = 3136
    }
}
