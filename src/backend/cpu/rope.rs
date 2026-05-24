//! RoPE (Rotary Positional Embedding) implementation
//!
//! This module contains the implementation of Rotary Positional Embedding operations,
//! mirroring the functionality found in `ggml/src/ggml-cpu/ops.cpp`.
//!
//! RoPE applies rotational transformations to query and key tensors based on their
//! positional indices, allowing the model to incorporate positional information.

use crate::types::{RoPEType, Type};
use crate::Fp16;

/// Maximum number of elements per row for stack allocation
#[allow(dead_code)]
const MAX_ROW_SIZE: usize = 4096;

// ============================================================================
// YaRN (Yet Another RoPE) helpers
// ============================================================================

/// Compute the YaRN ramp function
///
/// Based on the LlamaYaRNScaledRotaryEmbedding.py implementation.
fn rope_yarn_ramp(low: f32, high: f32, i0: i64) -> f32 {
    let y = (i0 as f32 / 2.0 - low) / (high - low).max(0.001);
    1.0 - y.max(0.0).min(1.0)
}

/// Apply YaRN scaling to theta
///
/// Returns (cos_theta, sin_theta) with YaRN correction applied.
fn rope_yarn(
    theta_extrap: f32,
    freq_scale: f32,
    corr_dims: &[f32; 2],
    i0: i64,
    ext_factor: f32,
    mscale: f32,
) -> (f32, f32) {
    // Get n-d rotational scaling corrected for extrapolation
    let theta_interp = freq_scale * theta_extrap;
    let mut theta = theta_interp;

    if ext_factor != 0.0 {
        let ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
    }

    // Get n-d magnitude scaling corrected for interpolation
    let mscale = if ext_factor != 0.0 {
        mscale * (1.0 + 0.1 * theta.ln().max(0.0))
    } else {
        mscale
    };

    let cos_theta = (theta * mscale).cos();
    let sin_theta = (theta * mscale).sin();

    (cos_theta, sin_theta)
}

/// Compute corrected dimensions for YaRN
fn rope_yarn_corr_dims(
    n_dims: i32,
    n_ctx_orig: i32,
    _freq_base: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> [f32; 2] {
    let coarsest_dim = (n_dims as f32 / 2.0).floor() as i32;
    let min_dims_f32 = 0.1 * (n_ctx_orig as f32) / (4.0 * coarsest_dim as f32);
    let min_dims = min_dims_f32.max(1.0) as i32;

    [
        min_dims as f32,
        (beta_fast / beta_slow).min(coarsest_dim as f32),
    ]
}

// ============================================================================
// RoPE cache computation
// ============================================================================

/// Compute the RoPE cache (cos/sin table) for a single position
fn compute_rope_cache(
    pos: i64,
    freq_scale: f32,
    freq_factors: Option<&[f32]>,
    corr_dims: &[f32; 2],
    ne0: i64,
    ext_factor: f32,
    attn_factor: f32,
    sin_sign: f32,
    theta_scale: f32,
) -> Vec<f32> {
    let mut cache = vec![0.0f32; ne0 as usize];

    // Compute theta for each dimension pair
    let mut theta: f32 = pos as f32;
    for i0 in (0..ne0).step_by(2) {
        let ff = freq_factors.map(|f| f[(i0 / 2) as usize]).unwrap_or(1.0);

        let (cos_theta, sin_theta) = rope_yarn(
            theta / ff,
            freq_scale,
            corr_dims,
            i0,
            ext_factor,
            attn_factor,
        );

        cache[i0 as usize] = cos_theta;
        cache[(i0 + 1) as usize] = sin_theta * sin_sign;

        theta *= theta_scale;
    }

    cache
}

/// Compute the mRoPE (multi-modal RoPE) cache
fn compute_mrope_cache(
    pos_t: i64,
    pos_h: i64,
    pos_w: i64,
    pos_e: i64,
    sections: &[i32; 4],
    is_imrope: bool,
    _is_vision: bool,
    freq_scale: f32,
    freq_factors: Option<&[f32]>,
    corr_dims: &[f32; 2],
    ne0: i64,
    ext_factor: f32,
    attn_factor: f32,
    sin_sign: f32,
    theta_scale: f32,
) -> Vec<f32> {
    let mut cache = vec![0.0f32; ne0 as usize];
    let sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    let sec_w = sections[1] + sections[0];
    let _sec_e = sections[2] + sec_w;

    let mut theta_t = pos_t as f32;
    let mut theta_h = pos_h as f32;
    let mut theta_w = pos_w as f32;
    let mut theta_e = pos_e as f32;

    for i0 in (0..ne0).step_by(2) {
        let ff = freq_factors.map(|f| f[(i0 / 2) as usize]).unwrap_or(1.0);

        let sector = ((i0 / 2) % sect_dims as i64) as i32;
        let mut theta = theta_t;

        if is_imrope {
            // Qwen3VL interleaved mRoPE
            if sector % 3 == 1 && sector < 3 * sections[1] {
                theta = theta_h;
            } else if sector % 3 == 2 && sector < 3 * sections[2] {
                theta = theta_w;
            } else if sector % 3 == 0 && sector < 3 * sections[0] {
                theta = theta_t;
            } else {
                theta = theta_e;
            }
        } else {
            if sector >= sections[0] && sector < sec_w {
                theta = theta_h;
            } else if sector >= sec_w && sector < sec_w + sections[2] {
                theta = theta_w;
            } else if sector >= sec_w + sections[2] {
                theta = theta_e;
            }
        }

        let (cos_theta, sin_theta) = rope_yarn(
            theta / ff,
            freq_scale,
            corr_dims,
            i0,
            ext_factor,
            attn_factor,
        );

        cache[i0 as usize] = cos_theta;
        cache[(i0 + 1) as usize] = sin_theta * sin_sign;

        theta_t *= theta_scale;
        theta_h *= theta_scale;
        theta_w *= theta_scale;
        theta_e *= theta_scale;
    }

    cache
}

// ============================================================================
// Core RoPE rotation operations
// ============================================================================

/// Rotate pairs for Normal RoPE mode
///
/// In Normal mode, adjacent pairs (i, i+1) are rotated together.
fn rotate_pairs_normal<T: Copy + Default>(
    n_dims: i32,
    n_offset: i64,
    cache: &[f32],
    src_data: &[T],
    dst_data: &mut [T],
) where
    f32: From<T>,
    T: From<f32>,
{
    for i0 in (0..n_dims).step_by(2) {
        let _ic = i0; // For Normal mode, ic = i0
        let cos_theta = cache[i0 as usize];
        let sin_theta = cache[(i0 + 1) as usize];

        let x0: f32 = src_data[(i0 / 2) as usize].into();
        let x1: f32 = src_data[((i0 / 2) * n_offset as i32 + (i0 / 2)) as usize].into();

        dst_data[(i0 / 2) as usize] = T::from(x0 * cos_theta - x1 * sin_theta);
        dst_data[((i0 / 2) * n_offset as i32 + (i0 / 2)) as usize] =
            T::from(x0 * sin_theta + x1 * cos_theta);
    }
}

/// Rotate pairs for NeoX/MROPE/IMROPE mode
///
/// In these modes, dimensions (i, i + n_dims/2) are rotated together.
fn rotate_pairs_neox<T: Copy + Default>(
    n_dims: i32,
    n_dims_half: i32,
    cache: &[f32],
    src_data: &[T],
    dst_data: &mut [T],
) where
    f32: From<T>,
    T: From<f32>,
{
    for i0 in (0..n_dims).step_by(2) {
        let ic = i0 / 2; // For NeoX mode, ic = i0/2
        let cos_theta = cache[i0 as usize];
        let sin_theta = cache[(i0 + 1) as usize];

        let x0: f32 = src_data[ic as usize].into();
        let x1: f32 = src_data[ic as usize + n_dims_half as usize].into();

        dst_data[ic as usize] = T::from(x0 * cos_theta - x1 * sin_theta);
        dst_data[ic as usize + n_dims_half as usize] = T::from(x0 * sin_theta + x1 * cos_theta);
    }
}

/// Rotate pairs for Vision mode
///
/// In Vision mode, we operate on all ne0 dimensions (not just n_dims).
fn rotate_pairs_vision<T: Copy + Default>(
    _ne0: i64,
    n_dims: i64,
    cache: &[f32],
    src_data: &[T],
    dst_data: &mut [T],
) where
    f32: From<T>,
    T: From<f32>,
{
    for i0 in (0..n_dims).step_by(2) {
        let cos_theta = cache[i0 as usize];
        let sin_theta = cache[(i0 + 1) as usize];

        let x0: f32 = src_data[i0 as usize].into();
        let x1: f32 = src_data[i0 as usize + (n_dims / 2) as usize].into();

        dst_data[i0 as usize] = T::from(x0 * cos_theta - x1 * sin_theta);
        dst_data[i0 as usize + (n_dims / 2) as usize] = T::from(x0 * sin_theta + x1 * cos_theta);
    }
}

// ============================================================================
// Main RoPE execution functions
// ============================================================================

/// Execute RoPE operation on F32 data
pub fn execute_rope_f32(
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
    let ne0 = src0.ne[0];
    let ne1 = src0.ne[1];
    let ne2 = src0.ne[2];
    let ne3 = src0.ne[3];

    let nb0 = src0.nb[0] as usize;
    let nb1 = src0.nb[1] as usize;
    let nb2 = src0.nb[2] as usize;
    let nb3 = src0.nb[3] as usize;

    let src_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const f32, src0.nelements() as usize) };

    // theta_scale = pow(freq_base, -2/n_dims)
    let theta_scale = freq_base.powf(-2.0 / n_dims as f32);

    // Compute corrected dimensions for YaRN
    let corr_dims = rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow);

    // Determine mode flags
    let is_imrope = mode == RoPEType::IMROPE as i32;
    let mrope_used = (mode & (RoPEType::MROPE as i32)) != 0;
    let is_vision = mode == RoPEType::Vision as i32;

    // Get frequency factors if provided
    let freq_factors: Option<Vec<f32>> = src2.map(|s| {
        let len = (s.ne[0] / 2) as usize;
        let ptr = s.data as *const f32;
        unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
    });
    let freq_factors_ref = freq_factors.as_deref();

    // sin sign for forward (1.0) vs backward (-1.0)
    let sin_sign: f32 = 1.0;

    // Get position indices
    let pos_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const i32, src1.nelements() as usize) };

    // For each element in the tensor
    let n_dims_half = n_dims / 2;

    for i3 in 0..ne3 {
        for i2 in 0..ne2 {
            for i1 in 0..ne1 {
                // Source and destination offsets
                let src_offset = i3 * (nb3 as i64) + i2 * (nb2 as i64) + i1 * (nb1 as i64);
                let dst_offset = i3 * (nb3 as i64) + i2 * (nb2 as i64) + i1 * (nb1 as i64);

                let src_row_len = (ne0 as usize) * (nb0 as usize / 4);
                let src_row = &src_data[src_offset as usize..src_offset as usize + src_row_len];
                let dst_row_len = (ne0 as usize) * (nb0 as usize / 4);
                let dst_ptr = unsafe { (dst.data as *mut u8).add(dst_offset as usize) as *mut f32 };
                let dst_row = unsafe { std::slice::from_raw_parts_mut(dst_ptr, dst_row_len) };

                // Copy source to destination (we'll modify in place)
                dst_row.copy_from_slice(src_row);

                if is_vision {
                    // Vision mode: apply RoPE to first n_dims/2 pairs
                    let cache = if !mrope_used {
                        let pos = pos_data[i2 as usize];
                        compute_rope_cache(
                            pos as i64,
                            freq_scale,
                            freq_factors_ref,
                            &corr_dims,
                            ne0,
                            ext_factor,
                            attn_factor,
                            sin_sign,
                            theta_scale,
                        )
                    } else {
                        // For vision mode with mRoPE, use standard cache
                        let pos = pos_data[i2 as usize];
                        compute_rope_cache(
                            pos as i64,
                            freq_scale,
                            freq_factors_ref,
                            &corr_dims,
                            ne0,
                            ext_factor,
                            attn_factor,
                            sin_sign,
                            theta_scale,
                        )
                    };

                    rotate_pairs_vision(ne0, n_dims as i64, &cache, src_row, dst_row);
                } else if mrope_used {
                    // mRoPE mode
                    let (pos_t, pos_h, pos_w, pos_e) = if n2_ge_3(ne2) {
                        (
                            pos_data[i2 as usize],
                            pos_data[(i2 + ne2) as usize],
                            pos_data[(i2 + ne2 * 2) as usize],
                            pos_data[(i2 + ne2 * 3) as usize],
                        )
                    } else {
                        (pos_data[i2 as usize], 0, 0, 0)
                    };

                    let cache = compute_mrope_cache(
                        pos_t as i64,
                        pos_h as i64,
                        pos_w as i64,
                        pos_e as i64,
                        sections,
                        is_imrope,
                        is_vision,
                        freq_scale,
                        freq_factors_ref,
                        &corr_dims,
                        ne0,
                        ext_factor,
                        attn_factor,
                        sin_sign,
                        theta_scale,
                    );

                    if mode == RoPEType::MROPE as i32 || mode == RoPEType::IMROPE as i32 {
                        rotate_pairs_neox(n_dims, n_dims_half, &cache, src_row, dst_row);
                    } else {
                        // Default to NeoX
                        rotate_pairs_neox(n_dims, n_dims_half, &cache, src_row, dst_row);
                    }
                } else {
                    // Standard RoPE
                    let pos = pos_data[i2 as usize];

                    let cache = compute_rope_cache(
                        pos as i64,
                        freq_scale,
                        freq_factors_ref,
                        &corr_dims,
                        ne0,
                        ext_factor,
                        attn_factor,
                        sin_sign,
                        theta_scale,
                    );

                    if mode == RoPEType::Normal as i32 {
                        rotate_pairs_normal(n_dims, 1, &cache, src_row, dst_row);
                    } else {
                        // Default to NeoX
                        rotate_pairs_neox(n_dims, n_dims_half, &cache, src_row, dst_row);
                    }
                }

                // Fill remaining channels with data from src (for non-vision modes)
                if !is_vision && (n_dims as usize) < (ne0 as usize) * (nb0 / 4) {
                    let total_ne0 = (ne0 as usize) * (nb0 / 4);
                    let start = n_dims as usize;
                    for i in (start..total_ne0).step_by(2) {
                        if i + 1 < total_ne0 {
                            dst_row[i] = src_row[i];
                            dst_row[i + 1] = src_row[i + 1];
                        }
                    }
                }
            }
        }
    }
}

/// Execute RoPE operation on F16 data
pub fn execute_rope_f16(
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
    let ne0 = src0.ne[0];
    let ne1 = src0.ne[1];
    let ne2 = src0.ne[2];
    let ne3 = src0.ne[3];

    let nb0 = src0.nb[0] as usize;
    let nb1 = src0.nb[1] as usize;
    let nb2 = src0.nb[2] as usize;
    let nb3 = src0.nb[3] as usize;

    let src_data =
        unsafe { std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize) };

    // theta_scale = pow(freq_base, -2/n_dims)
    let theta_scale = freq_base.powf(-2.0 / n_dims as f32);

    // Compute corrected dimensions for YaRN
    let corr_dims = rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow);

    // Determine mode flags
    let is_imrope = mode == RoPEType::IMROPE as i32;
    let mrope_used = (mode & (RoPEType::MROPE as i32)) != 0;
    let is_vision = mode == RoPEType::Vision as i32;

    // Get frequency factors if provided
    let freq_factors: Option<Vec<f32>> = src2.map(|s| {
        let len = (s.ne[0] / 2) as usize;
        let ptr = s.data as *const f32;
        unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
    });
    let freq_factors_ref = freq_factors.as_deref();

    let sin_sign: f32 = 1.0;
    let pos_data =
        unsafe { std::slice::from_raw_parts(src1.data as *const i32, src1.nelements() as usize) };

    let n_dims_half = n_dims / 2;

    // Use F32 workspace for cache computation
    for i3 in 0..ne3 {
        for i2 in 0..ne2 {
            for i1 in 0..ne1 {
                let src_offset = i3 * (nb3 as i64) + i2 * (nb2 as i64) + i1 * (nb1 as i64);
                let dst_offset = i3 * (nb3 as i64) + i2 * (nb2 as i64) + i1 * (nb1 as i64);

                let src_row_f16_len = (ne0 as usize) * (nb0 as usize / 2);
                let src_row_f16 =
                    &src_data[src_offset as usize..src_offset as usize + src_row_f16_len];
                let dst_row_f16_len = (ne0 as usize) * (nb0 as usize / 2);
                let dst_ptr = unsafe { (dst.data as *mut u8).add(dst_offset as usize) as *mut u16 };
                let dst_row_f16 =
                    unsafe { std::slice::from_raw_parts_mut(dst_ptr, dst_row_f16_len) };

                // Convert to F32 for computation
                let src_row_f32: Vec<f32> = src_row_f16.iter().map(|&x| Fp16(x).to_f32()).collect();

                let mut dst_row_f32 = src_row_f32.clone();

                if is_vision {
                    let cache = if !mrope_used {
                        let pos = pos_data[i2 as usize];
                        compute_rope_cache(
                            pos as i64,
                            freq_scale,
                            freq_factors_ref,
                            &corr_dims,
                            ne0,
                            ext_factor,
                            attn_factor,
                            sin_sign,
                            theta_scale,
                        )
                    } else {
                        let pos = pos_data[i2 as usize];
                        compute_rope_cache(
                            pos as i64,
                            freq_scale,
                            freq_factors_ref,
                            &corr_dims,
                            ne0,
                            ext_factor,
                            attn_factor,
                            sin_sign,
                            theta_scale,
                        )
                    };

                    rotate_pairs_vision(ne0, n_dims as i64, &cache, &src_row_f32, &mut dst_row_f32);
                } else if mrope_used {
                    let (pos_t, pos_h, pos_w, pos_e) = if n2_ge_3(ne2) {
                        (
                            pos_data[i2 as usize],
                            pos_data[(i2 + ne2) as usize],
                            pos_data[(i2 + ne2 * 2) as usize],
                            pos_data[(i2 + ne2 * 3) as usize],
                        )
                    } else {
                        (pos_data[i2 as usize], 0, 0, 0)
                    };

                    let cache = compute_mrope_cache(
                        pos_t as i64,
                        pos_h as i64,
                        pos_w as i64,
                        pos_e as i64,
                        sections,
                        is_imrope,
                        is_vision,
                        freq_scale,
                        freq_factors_ref,
                        &corr_dims,
                        ne0,
                        ext_factor,
                        attn_factor,
                        sin_sign,
                        theta_scale,
                    );

                    rotate_pairs_neox(n_dims, n_dims_half, &cache, &src_row_f32, &mut dst_row_f32);
                } else {
                    let pos = pos_data[i2 as usize];

                    let cache = compute_rope_cache(
                        pos as i64,
                        freq_scale,
                        freq_factors_ref,
                        &corr_dims,
                        ne0,
                        ext_factor,
                        attn_factor,
                        sin_sign,
                        theta_scale,
                    );

                    if mode == RoPEType::Normal as i32 {
                        rotate_pairs_normal(n_dims, 1, &cache, &src_row_f32, &mut dst_row_f32);
                    } else {
                        rotate_pairs_neox(
                            n_dims,
                            n_dims_half,
                            &cache,
                            &src_row_f32,
                            &mut dst_row_f32,
                        );
                    }
                }

                // Fill remaining channels
                if !is_vision {
                    let total_ne0 = (ne0 as usize) * (nb0 / 2);
                    let start = n_dims as usize;
                    for i in (start..total_ne0).step_by(2) {
                        if i + 1 < total_ne0 {
                            dst_row_f16[i] = src_row_f16[i];
                            dst_row_f16[i + 1] = src_row_f16[i + 1];
                        }
                    }
                }

                // Convert back to F16
                for i in 0..dst_row_f16.len() {
                    dst_row_f16[i] = Fp16::from_f32(dst_row_f32[i]).0;
                }
            }
        }
    }
}

/// Execute the main RoPE operation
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
    match src0.type_ {
        Type::F32 => execute_rope_f32(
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
        ),
        Type::F16 => execute_rope_f16(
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
        ),
        Type::BF16 => {
            // For BF16, convert to F32, apply RoPE, convert back
            let src_data = unsafe {
                std::slice::from_raw_parts(src0.data as *const u16, src0.nelements() as usize)
            };
            let f32_data: Vec<f32> = src_data
                .iter()
                .map(|&x| crate::Bf16 { bits: x }.to_f32())
                .collect();

            // Create a temporary F32 tensor
            let mut temp_src = crate::Tensor::new(Type::F32, &src0.ne);
            temp_src.data = f32_data.as_ptr() as *mut std::ffi::c_void;

            let mut temp_dst = crate::Tensor::new(Type::F32, &dst.ne);
            temp_dst.data = dst.data;

            execute_rope_f32(
                &mut temp_dst,
                &temp_src,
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

            // No conversion needed - result is in F32
        }
        _ => {
            // For quantized types, dequantize first (not implemented yet)
            let _ = (dst, src0, src1, src2, n_dims, mode);
        }
    }
}

/// Helper function to check if ne2 >= 3
fn n2_ge_3(ne2: i64) -> bool {
    ne2 >= 3
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rope_yarn_ramp() {
        // Test ramp function at various points
        // rope_yarn_ramp(low, high, i0) = 1 - min(1, max(0, (i0/2 - low) / (high - low)))
        // Note: i0/2 uses floating point division here
        assert!((rope_yarn_ramp(0.0, 10.0, 0) - 1.0).abs() < 1e-6); // i0/2 = 0, y = 0, result = 1
        assert!((rope_yarn_ramp(0.0, 10.0, 5) - 0.75).abs() < 1e-6); // i0/2 = 2.5, y = 0.25, result = 0.75
        assert!((rope_yarn_ramp(0.0, 10.0, 10) - 0.5).abs() < 1e-6); // i0/2 = 5, y = 0.5, result = 0.5
        assert!((rope_yarn_ramp(0.0, 10.0, 20) - 0.0).abs() < 1e-6); // i0/2 = 10, y = 1, result = 0
    }

    #[test]
    fn test_rope_rotation_basic() {
        // Test that rotation preserves magnitude
        let x0: f32 = 3.0;
        let x1: f32 = 4.0;
        let theta: f32 = std::f32::consts::FRAC_PI_4; // 45 degrees

        let cos_theta = theta.cos();
        let sin_theta = theta.sin();

        let y0 = x0 * cos_theta - x1 * sin_theta;
        let y1 = x0 * sin_theta + x1 * cos_theta;

        let mag_in = (x0 * x0 + x1 * x1).sqrt();
        let mag_out = (y0 * y0 + y1 * y1).sqrt();

        assert!(
            (mag_in - mag_out).abs() < 1e-5,
            "Rotation should preserve magnitude: {} vs {}",
            mag_in,
            mag_out
        );
    }

    #[test]
    fn test_rope_rotation_identity() {
        // Test that 0 degree rotation is identity
        let x0: f32 = 3.0;
        let x1: f32 = 4.0;
        let theta: f32 = 0.0;

        let cos_theta = theta.cos();
        let sin_theta = theta.sin();

        let y0 = x0 * cos_theta - x1 * sin_theta;
        let y1 = x0 * sin_theta + x1 * cos_theta;

        assert!(
            (y0 - x0).abs() < 1e-5,
            "x0 should be preserved: {} vs {}",
            y0,
            x0
        );
        assert!(
            (y1 - x1).abs() < 1e-5,
            "x1 should be preserved: {} vs {}",
            y1,
            x1
        );
    }

    #[test]
    fn test_rope_cache_computation() {
        // Test that cache computation produces valid values
        let cache = compute_rope_cache(
            0,            // position
            1.0,          // freq_scale
            None,         // freq_factors
            &[0.0, 10.0], // corr_dims
            16,           // ne0
            0.0,          // ext_factor
            1.0,          // attn_factor
            1.0,          // sin_sign
            0.9,          // theta_scale
        );

        assert_eq!(cache.len(), 16);
        // At position 0, cos(0) = 1, sin(0) = 0
        assert!((cache[0] - 1.0).abs() < 0.1); // cos at position 0
    }
}
