//! CPU backend operations
//!
//! This module contains the actual implementations of ggml operations for the CPU.
//! It mirrors the functionality found in `ggml/src/ggml-cpu/ops.cpp`.

pub mod activation;
pub mod amx;
pub mod r#async;
pub mod binary_ops;
pub mod conv;
pub mod flash_attn;
pub mod llamafile;
pub mod loss;
pub mod matmul;
pub mod normalization;
pub mod optim;
pub mod optimizer;
pub mod reduction_ops;
pub mod repack;
pub mod rope;
pub mod simd;
pub mod tensor_ops;
pub mod unary_ops;

// Re-export async types for convenience
pub use r#async::AsyncError;
pub use r#async::BackendAsync;
pub use r#async::BackendEvent;

// ============================================================================
// Public API for new operations
// ============================================================================

/// Execute RoPE (Rotary Positional Embedding) operation
pub fn execute_rope(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    src2: Option<&crate::Tensor>,
    n_dims: i32,
    mode: i32,
    n_ctx_orig: i32,
    freq_base: f32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    sections: &[i32; 4],
) {
    rope::execute_rope(
        dst,
        src0,
        src1,
        src2,
        n_dims,
        mode,
        n_ctx_orig,
        freq_base,
        freq_scale,
        ext_factor,
        attn_factor,
        beta_fast,
        beta_slow,
        sections,
    );
}

/// Execute Flash Attention operation
pub fn execute_flash_attn(
    q: &crate::Tensor,
    k: &crate::Tensor,
    v: &crate::Tensor,
    dst: &mut crate::Tensor,
    scale: f32,
    max_bias: f32,
    logit_softcap: f32,
    use_tiled: bool,
    ith: usize,
    nth: usize,
) {
    flash_attn::execute_flash_attn(
        q,
        k,
        v,
        dst,
        scale,
        max_bias,
        logit_softcap,
        use_tiled,
        ith,
        nth,
    );
}

/// Execute Flash Attention backward operation
pub fn execute_flash_attn_back(
    q: &crate::Tensor,
    k: &crate::Tensor,
    v: &crate::Tensor,
    ddst: &crate::Tensor,
    p: &crate::Tensor,
    l: &crate::Tensor,
    dst: &mut crate::Tensor,
    scale: f32,
    max_bias: f32,
    logit_softcap: f32,
    ith: usize,
    nth: usize,
) {
    flash_attn::execute_flash_attn_back(
        q,
        k,
        v,
        ddst,
        p,
        l,
        dst,
        scale,
        max_bias,
        logit_softcap,
        ith,
        nth,
    );
}

/// Execute multi-head Flash Attention operation with explicit head dimension support
///
/// This variant properly handles the multi-head attention pattern and supports
/// Grouped Query Attention (GQA) where the number of key-value heads differs
/// from the number of query heads.
pub fn execute_flash_attn_multi_head(
    q: &crate::Tensor,
    k: &crate::Tensor,
    v: &crate::Tensor,
    dst: &mut crate::Tensor,
    scale: f32,
    max_bias: f32,
    logit_softcap: f32,
    ith: usize,
    nth: usize,
) {
    flash_attn::execute_flash_attn_multi_head(
        q,
        k,
        v,
        dst,
        scale,
        max_bias,
        logit_softcap,
        ith,
        nth,
    );
}

/// Create a flash attention builder for configuring multi-head attention
pub fn flash_attn_builder(q_dim: i64) -> flash_attn::FlashAttnBuilder {
    flash_attn::FlashAttnBuilder::new(q_dim)
}

/// Execute convolution operation
pub fn execute_conv(
    dst: &mut crate::Tensor,
    kernel: &crate::Tensor,
    src: &crate::Tensor,
    params: crate::backend::cpu::conv::Conv2DParams,
    conv_type: crate::backend::cpu::conv::ConvType,
    ith: usize,
    nth: usize,
) {
    conv::execute_conv(dst, kernel, src, params, conv_type, ith, nth);
}

/// Execute transposed convolution operation
pub fn execute_conv_transpose(
    dst: &mut crate::Tensor,
    kernel: &crate::Tensor,
    src: &crate::Tensor,
    stride: i32,
    conv_type: crate::backend::cpu::conv::ConvTransposeType,
    ith: usize,
    nth: usize,
) {
    conv::execute_conv_transpose(dst, kernel, src, stride, conv_type, ith, nth);
}

/// Execute conv transpose backward (input gradient)
pub fn execute_conv_transpose_backward_input(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,
    kernel: &crate::Tensor,
    stride: i32,
    conv_type: crate::backend::cpu::conv::ConvTransposeType,
    ith: usize,
    nth: usize,
) {
    conv::execute_conv_transpose_backward_input(dst, src, kernel, stride, conv_type, ith, nth);
}

/// Execute conv transpose backward (kernel gradient)
pub fn execute_conv_transpose_backward_kernel(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,
    src_grad: &crate::Tensor,
    kernel: &crate::Tensor,
    stride: i32,
    conv_type: crate::backend::cpu::conv::ConvTransposeType,
    ith: usize,
    nth: usize,
) {
    conv::execute_conv_transpose_backward_kernel(
        dst, src, src_grad, kernel, stride, conv_type, ith, nth,
    );
}

/// Execute depthwise conv backward (input gradient)
pub fn execute_depthwise_conv_backward_input(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,
    kernel: &crate::Tensor,
    params: &crate::backend::cpu::conv::Conv2DParams,
    dim: usize,
    ith: usize,
    nth: usize,
) {
    conv::execute_depthwise_conv_backward_input(dst, src, kernel, params, dim, ith, nth);
}

/// Execute depthwise conv backward (kernel gradient)
pub fn execute_depthwise_conv_backward_kernel(
    dst: &mut crate::Tensor,
    src: &crate::Tensor,
    src_grad: &crate::Tensor,
    kernel: &crate::Tensor,
    params: &crate::backend::cpu::conv::Conv2DParams,
    dim: usize,
    ith: usize,
    nth: usize,
) {
    conv::execute_depthwise_conv_backward_kernel(dst, src, src_grad, kernel, params, dim, ith, nth);
}

/// Execute a unary operation on a tensor
pub fn execute_unary(dst: &mut crate::Tensor, op: crate::types::UnaryOp) {
    unary_ops::execute_unary(dst, op);
}

/// Execute a binary operation on two tensors
pub fn execute_binary(
    dst: &mut crate::Tensor,
    op: crate::types::BinaryOp,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
) {
    binary_ops::execute_binary(dst, op, src0, src1);
}

/// Execute a reduction operation on a tensor
pub fn execute_reduction(
    dst: &mut crate::Tensor,
    op: crate::types::ReductionOp,
    src: &crate::Tensor,
) {
    reduction_ops::execute_reduction(dst, op, src);
}

/// Execute a normalization operation on a tensor
pub fn execute_normalization(
    dst: &mut crate::Tensor,
    op: crate::types::NormalizationOp,
    src: &crate::Tensor,
    eps: f32,
) {
    normalization::execute_normalization(dst, op, src, eps);
}

/// Execute a GLU (Gated Linear Unit) operation
pub fn execute_glu(dst: &mut crate::Tensor, op: crate::types::GLUOp, src: &crate::Tensor) {
    activation::glu_ops::execute_glu(dst, op, src);
}

/// Execute a GLU (Gated Linear Unit) backward operation
pub fn execute_glu_back(dst: &mut crate::Tensor, op: crate::types::GLUOp, src: &crate::Tensor) {
    activation::glu_ops::execute_glu_back(dst, op, src);
}

/// Execute cross-entropy loss
pub fn execute_cross_entropy_loss(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor, // logits
    src1: &crate::Tensor, // target
) {
    loss::execute_cross_entropy_loss(dst, src0, src1);
}

/// Execute cross-entropy loss backward
pub fn execute_cross_entropy_loss_back(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor, // grad_output
    src1: &crate::Tensor, // logits
    src2: &crate::Tensor, // probs (softmax output)
) {
    loss::execute_cross_entropy_loss_back(dst, src0, src1, src2);
}

/// Execute AdamW optimizer step
pub fn execute_opt_step_adamw(
    param: &mut crate::Tensor,
    grad: &crate::Tensor,
    grad_m: &mut crate::Tensor,
    grad_v: &mut crate::Tensor,
    params_array: &[f32; 7],
) {
    optimizer::execute_opt_step_adamw(param, grad, grad_m, grad_v, params_array);
}

/// Execute SGD optimizer step
pub fn execute_opt_step_sgd(
    param: &mut crate::Tensor,
    grad: &crate::Tensor,
    params_array: &[f32; 2],
) {
    optimizer::execute_opt_step_sgd(param, grad, params_array);
}

/// Execute matrix multiplication: C = A * B
///
/// Dispatches to the appropriate matmul function based on tensor types.
/// Handles F32, F16, BF16, and quantized (Q4_0) data types.
///
/// For K-family quantized types (Q2_K, Q4_K, Q5_K, Q6_K), this function
/// automatically uses repacked buffers when the tensor dimensions are suitable,
/// providing better cache utilization during GEMM operations.
pub fn execute_mul_mat(dst: &mut crate::Tensor, src0: &crate::Tensor, src1: &crate::Tensor) {
    // Enable repacking for K-family types when dimensions are favorable
    const USE_REPACKED: bool = true;
    use crate::backend::cpu::matmul;
    use crate::types::Type;

    // Initialize destination to zero
    let n_elements = dst.nelements() as usize;
    match dst.type_ {
        Type::F32 => {
            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };
            for val in dst_data.iter_mut() {
                *val = 0.0;
            }
        }
        Type::F16 => {
            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u16, n_elements) };
            for val in dst_data.iter_mut() {
                *val = 0;
            }
        }
        Type::BF16 => {
            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u16, n_elements) };
            for val in dst_data.iter_mut() {
                *val = 0;
            }
        }
        _ => {
            // For other types, zero raw bytes
            let nbytes = dst.nbytes();
            let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u8, nbytes) };
            for byte in dst_data.iter_mut() {
                *byte = 0;
            }
        }
    }

    // Dispatch based on src0 type (both src0 and src1 should have same type for matmul)
    match src0.type_ {
        Type::F32 => {
            let src0_data = unsafe {
                std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize)
            };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            // Get the dimension array (ne) for both matrices
            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];

            matmul::matmul_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data);
        }
        Type::F16 => {
            let src0_data = unsafe {
                std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize)
            };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const u16, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];

            matmul::matmul_f16(src0_data, &a_ne, src1_data, &b_ne, dst_data);
        }
        Type::BF16 => {
            let src0_data = unsafe {
                std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize)
            };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const u16, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];

            // Use AMX-aware BF16 matmul if AMX-BF16 is available
            #[cfg(target_arch = "x86_64")]
            {
                if amx::amx_bf16_available() {
                    amx::matmul_bf16_amx_safe(src0_data, &a_ne, src1_data, &b_ne, dst_data);
                } else {
                    matmul::matmul_bf16(src0_data, &a_ne, src1_data, &b_ne, dst_data);
                }
            }

            #[cfg(not(target_arch = "x86_64"))]
            {
                matmul::matmul_bf16(src0_data, &a_ne, src1_data, &b_ne, dst_data);
            }
        }
        Type::Q4_0 => {
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const u8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];

            // Use default block_size for Q4_0
            matmul::matmul_q4_0_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 32);
        }
        Type::Q4_1 => {
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const u8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];

            matmul::matmul_q4_0_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 32);
        }
        Type::Q5_0 => {
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const u8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];

            matmul::matmul_q4_0_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 32);
        }
        Type::Q5_1 => {
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const u8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];

            matmul::matmul_q4_0_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 32);
        }
        Type::Q8_0 => {
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const u8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];

            // Use block_size for Q8_0
            matmul::matmul_q8_0_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 256);
        }
        Type::Q8_1 => {
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const u8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];

            matmul::matmul_q8_0_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 256);
        }
        Type::Q2_K => {
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const u8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];
            let a_nb = [src0.nb[0], src0.nb[1], src0.nb[2], src0.nb[3]];

            // Use repack-aware dispatch for better cache performance
            if let Err(e) = matmul::matmul_q2_k_with_repack(
                src0_data,
                &a_ne,
                &a_nb,
                src1_data,
                &b_ne,
                dst_data,
                USE_REPACKED,
            ) {
                eprintln!("execute_mul_mat: Q2_K repack error: {:?}", e);
                // Fall back to native path
                matmul::matmul_q2_k_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 256);
            }
        }
        Type::Q3_K => {
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const u8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];
            let a_nb = [src0.nb[0], src0.nb[1], src0.nb[2], src0.nb[3]];

            // Q3_K uses same repack infrastructure as Q2_K/Q4_K
            if let Err(e) = matmul::matmul_q2_k_with_repack(
                src0_data,
                &a_ne,
                &a_nb,
                src1_data,
                &b_ne,
                dst_data,
                USE_REPACKED,
            ) {
                eprintln!("execute_mul_mat: Q3_K repack error: {:?}", e);
                matmul::matmul_q2_k_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 256);
            }
        }
        Type::Q4_K => {
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const u8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];
            let a_nb = [src0.nb[0], src0.nb[1], src0.nb[2], src0.nb[3]];

            // Use repack-aware dispatch for better cache performance
            if let Err(e) = matmul::matmul_q4_k_with_repack(
                src0_data,
                &a_ne,
                &a_nb,
                src1_data,
                &b_ne,
                dst_data,
                USE_REPACKED,
            ) {
                eprintln!("execute_mul_mat: Q4_K repack error: {:?}", e);
                // Fall back to native path
                matmul::matmul_q4_k_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 256);
            }
        }
        Type::Q5_K => {
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const u8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];
            let a_nb = [src0.nb[0], src0.nb[1], src0.nb[2], src0.nb[3]];

            // Use repack-aware dispatch for Q5_K with 8x4 repack format
            if let Err(e) = matmul::matmul_q5_k_with_repack(
                src0_data,
                &a_ne,
                &a_nb,
                src1_data,
                &b_ne,
                dst_data,
                USE_REPACKED,
            ) {
                eprintln!("execute_mul_mat: Q5_K repack error: {:?}", e);
                // Fall back to native path
                matmul::matmul_q4_k_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 256);
            }
        }
        Type::Q6_K => {
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const u8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];
            let a_nb = [src0.nb[0], src0.nb[1], src0.nb[2], src0.nb[3]];

            // Use repack-aware dispatch for Q6_K with 8x4 repack format
            if let Err(e) = matmul::matmul_q6_k_with_repack(
                src0_data,
                &a_ne,
                &a_nb,
                src1_data,
                &b_ne,
                dst_data,
                USE_REPACKED,
            ) {
                eprintln!("execute_mul_mat: Q6_K repack error: {:?}", e);
                // Fall back to native path
                matmul::matmul_q6_k_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 256);
            }
        }
        Type::Q8_K => {
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const i8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];

            matmul::matmul_q8_k_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 256, 256);
        }
        Type::IQ2XXS
        | Type::IQ2XS
        | Type::IQ3XXS
        | Type::IQ1S
        | Type::IQ4NL
        | Type::IQ3S
        | Type::IQ2S
        | Type::IQ4XS
        | Type::IQ1M => {
            // IQ types use fallback to generic quantized matmul
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const u8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];

            matmul::matmul_q4_0_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 32);
        }
        Type::TQ1_0 => {
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const u8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];

            matmul::matmul_q4_0_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 32);
        }
        Type::TQ2_0 => {
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const u8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];

            matmul::matmul_q4_0_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 32);
        }
        Type::MXFP4 | Type::NVFP4 => {
            let src0_data =
                unsafe { std::slice::from_raw_parts(src0.data as *const u8, src0.nbytes()) };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };

            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let a_ne = [src0.ne[0], src0.ne[1], src0.ne[2], src0.ne[3]];
            let b_ne = [src1.ne[0], src1.ne[1], src1.ne[2], src1.ne[3]];

            matmul::matmul_q4_0_f32(src0_data, &a_ne, src1_data, &b_ne, dst_data, 32);
        }
        _ => {
            // Unsupported type
            eprintln!("execute_mul_mat: unsupported type {:?}", src0.type_);
        }
    }
}

/// Indirect matrix multiplication
///
/// For each index `indices[i]`, select row `indices[i]` from src0 and multiply by src1.
///
/// - `src0` = key matrix (rows x dim)
/// - `src1` = value matrix (dim x output_dim)
/// - `src[2]` = indices tensor
///
/// Result: output[i] = src0[indices[i]] * src1
pub fn execute_mul_mat_id(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    indices: &crate::Tensor,
) {
    use crate::types::Type;

    let n_indices = indices.nelements();
    let dim = src0.ne[1];
    let output_dim = src1.ne[1];

    // Zero the destination
    let n_elements = dst.nelements() as usize;
    for i in 0..n_elements {
        match dst.type_ {
            Type::F32 => unsafe {
                std::ptr::write(dst.data.add(i) as *mut f32, 0.0);
            },
            Type::F16 => unsafe {
                std::ptr::write(dst.data.add(i) as *mut u16, 0);
            },
            Type::BF16 => unsafe {
                std::ptr::write(dst.data.add(i) as *mut u16, 0);
            },
            _ => {
                let nbytes = dst.nbytes();
                let dst_data =
                    unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u8, nbytes) };
                for byte in dst_data.iter_mut() {
                    *byte = 0;
                }
            }
        }
    }

    match src0.type_ {
        Type::F32 => {
            let src0_data = unsafe {
                std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize)
            };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const f32, src1.nelements() as usize)
            };
            let indices_data = unsafe {
                std::slice::from_raw_parts(indices.data as *const i32, n_indices as usize)
            };
            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let row_size = dim as usize;
            let out_size = output_dim as usize;

            for (idx, &row_idx) in indices_data.iter().enumerate() {
                let row_idx = row_idx as usize;
                let row_start = row_idx * row_size;
                let out_start = idx * out_size;

                // Multiply single row by matrix: dst[out_start:out_start+out_size] = src0[row_start:row_start+row_size] * src1
                for j in 0..out_size {
                    let mut sum = 0.0_f32;
                    for k in 0..row_size {
                        sum += src0_data[row_start + k] * src1_data[k * out_size + j];
                    }
                    dst_data[out_start + j] = sum;
                }
            }
        }
        Type::F16 => {
            let src0_data = unsafe {
                std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize)
            };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const u16, src1.nelements() as usize)
            };
            let indices_data = unsafe {
                std::slice::from_raw_parts(indices.data as *const i32, n_indices as usize)
            };
            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let row_size = dim as usize;
            let out_size = output_dim as usize;

            for (idx, &row_idx) in indices_data.iter().enumerate() {
                let row_idx = row_idx as usize;
                let row_start = row_idx * row_size;
                let out_start = idx * out_size;

                for j in 0..out_size {
                    let mut sum = 0.0_f32;
                    for k in 0..row_size {
                        sum += crate::Fp16(src0_data[row_start + k]).to_f32()
                            * crate::Fp16(src1_data[k * out_size + j]).to_f32();
                    }
                    dst_data[out_start + j] = sum;
                }
            }
        }
        Type::BF16 => {
            let src0_data = unsafe {
                std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize)
            };
            let src1_data = unsafe {
                std::slice::from_raw_parts(src1.data as *const u16, src1.nelements() as usize)
            };
            let indices_data = unsafe {
                std::slice::from_raw_parts(indices.data as *const i32, n_indices as usize)
            };
            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let row_size = dim as usize;
            let out_size = output_dim as usize;

            for (idx, &row_idx) in indices_data.iter().enumerate() {
                let row_idx = row_idx as usize;
                let row_start = row_idx * row_size;
                let out_start = idx * out_size;

                for j in 0..out_size {
                    let mut sum = 0.0_f32;
                    for k in 0..row_size {
                        sum += crate::Bf16 {
                            bits: src0_data[row_start + k],
                        }
                        .to_f32()
                            * crate::Bf16 {
                                bits: src1_data[k * out_size + j],
                            }
                            .to_f32();
                    }
                    dst_data[out_start + j] = sum;
                }
            }
        }
        _ => {
            // Dequantize src0 and src1, then compute
            let src0_f32 = matmul::dequantize_to_f32(src0);
            let src1_f32 = matmul::dequantize_to_f32(src1);
            let indices_data = unsafe {
                std::slice::from_raw_parts(indices.data as *const i32, n_indices as usize)
            };
            let dst_data =
                unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, n_elements) };

            let row_size = dim as usize;
            let out_size = output_dim as usize;

            for (idx, &row_idx) in indices_data.iter().enumerate() {
                let row_idx = row_idx as usize;
                let row_start = row_idx * row_size;
                let out_start = idx * out_size;

                for j in 0..out_size {
                    let mut sum = 0.0_f32;
                    for k in 0..row_size {
                        sum += src0_f32[row_start + k] * src1_f32[k * out_size + j];
                    }
                    dst_data[out_start + j] = sum;
                }
            }
        }
    }
}

/// Indirect matrix multiplication backward.
///
/// Given `dst = A[idx] @ B` where:
/// - src0 (A) has shape (n_rows, dim)
/// - src1 (B) has shape (dim, output_dim)
/// - indices has shape (n_tokens)
///
/// Computes gradients:
/// - dA[idx[i]] += dy[i,:] @ B^T (scatter into indexed rows of src0)
/// - dB += A[idx]^T @ dy (gradient for B)
pub fn execute_mul_mat_id_back(
    dst: &mut crate::Tensor,
    src0: &crate::Tensor,
    src1: &crate::Tensor,
    indices: &crate::Tensor,
) {
    use crate::types::Type;

    let n_indices = indices.nelements() as usize;
    let dim = src0.ne[1];
    let output_dim = src1.ne[1];

    let ne0 = src0.nelements() as usize;
    let ne1 = src1.nelements() as usize;

    // Zero src0.grad and src1.grad before accumulating
    match src0.type_ {
        Type::F32 => {
            let d_a = unsafe { std::slice::from_raw_parts_mut(src0.grad as *mut f32, ne0) };
            for v in d_a.iter_mut() {
                *v = 0.0;
            }
        }
        Type::F16 => {
            let d_a = unsafe { std::slice::from_raw_parts_mut(src0.grad as *mut u16, ne0) };
            for v in d_a.iter_mut() {
                *v = 0;
            }
        }
        Type::BF16 => {
            let d_a = unsafe { std::slice::from_raw_parts_mut(src0.grad as *mut u16, ne0) };
            for v in d_a.iter_mut() {
                *v = 0;
            }
        }
        _ => {
            let nbytes = src0.nbytes();
            let d_a = unsafe { std::slice::from_raw_parts_mut(src0.grad as *mut u8, nbytes) };
            for byte in d_a.iter_mut() {
                *byte = 0;
            }
        }
    }

    match src1.type_ {
        Type::F32 => {
            let d_b = unsafe { std::slice::from_raw_parts_mut(src1.grad as *mut f32, ne1) };
            for v in d_b.iter_mut() {
                *v = 0.0;
            }
        }
        Type::F16 => {
            let d_b = unsafe { std::slice::from_raw_parts_mut(src1.grad as *mut u16, ne1) };
            for v in d_b.iter_mut() {
                *v = 0;
            }
        }
        Type::BF16 => {
            let d_b = unsafe { std::slice::from_raw_parts_mut(src1.grad as *mut u16, ne1) };
            for v in d_b.iter_mut() {
                *v = 0;
            }
        }
        _ => {
            let nbytes = src1.nbytes();
            let d_b = unsafe { std::slice::from_raw_parts_mut(src1.grad as *mut u8, nbytes) };
            for byte in d_b.iter_mut() {
                *byte = 0;
            }
        }
    }

    let indices_data = unsafe { std::slice::from_raw_parts(indices.data as *const i32, n_indices) };
    let dy_data =
        unsafe { std::slice::from_raw_parts(dst.data as *const f32, dst.nelements() as usize) };

    match src0.type_ {
        Type::F32 => {
            let src0_data = unsafe { std::slice::from_raw_parts(src0.data as *const f32, ne0) };
            let src1_data = unsafe { std::slice::from_raw_parts(src1.data as *const f32, ne1) };

            let d_a = unsafe { std::slice::from_raw_parts_mut(src0.grad as *mut f32, ne0) };
            let d_b = unsafe { std::slice::from_raw_parts_mut(src1.grad as *mut f32, ne1) };

            for (idx, &row_idx) in indices_data.iter().enumerate() {
                let row_idx = row_idx as usize;
                let row_start = row_idx * dim as usize;
                let dy_offset = idx * output_dim as usize;

                for k in 0..dim as usize {
                    let mut sum = 0.0_f32;
                    for j in 0..output_dim as usize {
                        sum += dy_data[dy_offset + j] * src1_data[k * output_dim as usize + j];
                    }
                    d_a[row_start + k] += sum;
                }

                // Accumulate into dB[k, j]: += dy[idx, j] * A[row_idx, k]
                for k in 0..dim as usize {
                    let val = src0_data[row_start + k];
                    for j in 0..output_dim as usize {
                        d_b[k * output_dim as usize + j] += dy_data[dy_offset + j] * val;
                    }
                }
            }
        }
        Type::F16 => {
            let src0_data = unsafe { std::slice::from_raw_parts(src0.data as *const u16, ne0) };
            let src1_data = unsafe { std::slice::from_raw_parts(src1.data as *const u16, ne1) };

            let d_a = unsafe { std::slice::from_raw_parts_mut(src0.grad as *mut f32, ne0) };
            let d_b = unsafe { std::slice::from_raw_parts_mut(src1.grad as *mut f32, ne1) };

            for (idx, &row_idx) in indices_data.iter().enumerate() {
                let row_idx = row_idx as usize;
                let row_start = row_idx * dim as usize;
                let dy_offset = idx * output_dim as usize;

                for k in 0..dim as usize {
                    let mut sum = 0.0_f32;
                    for j in 0..output_dim as usize {
                        sum += dy_data[dy_offset + j]
                            * crate::Fp16(src1_data[k * output_dim as usize + j]).to_f32();
                    }
                    d_a[row_start + k] += sum;
                }

                for k in 0..dim as usize {
                    let val = crate::Fp16(src0_data[row_start + k]).to_f32();
                    for j in 0..output_dim as usize {
                        d_b[k * output_dim as usize + j] += dy_data[dy_offset + j] * val;
                    }
                }
            }
        }
        Type::BF16 => {
            let src0_data = unsafe { std::slice::from_raw_parts(src0.data as *const u16, ne0) };
            let src1_data = unsafe { std::slice::from_raw_parts(src1.data as *const u16, ne1) };

            let d_a = unsafe { std::slice::from_raw_parts_mut(src0.grad as *mut f32, ne0) };
            let d_b = unsafe { std::slice::from_raw_parts_mut(src1.grad as *mut f32, ne1) };

            for (idx, &row_idx) in indices_data.iter().enumerate() {
                let row_idx = row_idx as usize;
                let row_start = row_idx * dim as usize;
                let dy_offset = idx * output_dim as usize;

                for k in 0..dim as usize {
                    let mut sum = 0.0_f32;
                    for j in 0..output_dim as usize {
                        sum += dy_data[dy_offset + j]
                            * crate::Bf16 {
                                bits: src1_data[k * output_dim as usize + j],
                            }
                            .to_f32();
                    }
                    d_a[row_start + k] += sum;
                }

                for k in 0..dim as usize {
                    let val = crate::Bf16 {
                        bits: src0_data[row_start + k],
                    }
                    .to_f32();
                    for j in 0..output_dim as usize {
                        d_b[k * output_dim as usize + j] += dy_data[dy_offset + j] * val;
                    }
                }
            }
        }
        _ => {
            // For quantized types, dequantize src0 and src1 to f32, compute gradients
            let src0_f32 = matmul::dequantize_to_f32(src0);
            let src1_f32 = matmul::dequantize_to_f32(src1);

            let d_a = unsafe { std::slice::from_raw_parts_mut(src0.grad as *mut f32, ne0) };
            let d_b = unsafe { std::slice::from_raw_parts_mut(src1.grad as *mut f32, ne1) };

            for (idx, &row_idx) in indices_data.iter().enumerate() {
                let row_idx = row_idx as usize;
                let row_start = row_idx * dim as usize;
                let dy_offset = idx * output_dim as usize;

                for k in 0..dim as usize {
                    let mut sum = 0.0_f32;
                    for j in 0..output_dim as usize {
                        sum += dy_data[dy_offset + j] * src1_f32[k * output_dim as usize + j];
                    }
                    d_a[row_start + k] += sum;
                }

                for k in 0..dim as usize {
                    let val = src0_f32[row_start + k];
                    for j in 0..output_dim as usize {
                        d_b[k * output_dim as usize + j] += dy_data[dy_offset + j] * val;
                    }
                }
            }
        }
    }
}
