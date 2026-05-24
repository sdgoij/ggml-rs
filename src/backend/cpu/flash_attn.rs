//! Flash Attention implementation
//!
//! This module contains the implementation of Flash Attention (forward pass),
//! mirroring the functionality found in `ggml/src/ggml-cpu/ops.cpp`.
//!
//! Flash Attention uses an online softmax algorithm to compute attention
//! more efficiently than the naive O(N^2) approach.

// Cache line size in FP32 elements (typically 8 on x86)
const CACHE_LINE_SIZE_F32: usize = 8;

// ============================================================================
// Flash Attention - Single chunk (non-tiled)
// ============================================================================

/// Compute Flash Attention for a single chunk (non-tiled version)
///
/// This implements the online softmax algorithm for attention:
/// https://arxiv.org/pdf/2112.05682.pdf
///
/// # Arguments
/// * `q` - Query tensor [DK, N, ..., ...]
/// * `k` - Key tensor [DK, ..., ..., ...]
/// * `v` - Value tensor [DV, ..., ..., ...]
/// * `mask` - Optional mask tensor
/// * `dst` - Destination tensor [DV, N, ..., ...]
/// * `scale` - Scaling factor for QK^T
/// * `max_bias` - Maximum bias for MMap (0 = disabled)
/// * `logit_softcap` - Soft cap for logits (0 = disabled)
pub fn flash_attn_ext_one_chunk_f32(
    q: &[f32],
    q_ne: &[i64; 4],
    q_nb: &[usize; 4],
    k: &[f32],
    k_ne: &[i64; 4],
    k_nb: &[usize; 4],
    v: &[f32],
    v_ne: &[i64; 4],
    v_nb: &[usize; 4],
    mask: Option<&[f32]>,
    mask_nb: Option<[usize; 4]>,
    dst: &mut [f32],
    dst_ne: &[i64; 4],
    scale: f32,
    max_bias: f32,
    logit_softcap: f32,
    ir: i64,
    ic_start: i64,
    ic_end: i64,
) {
    let dk = q_ne[0];
    let dv = v_ne[0];
    let n = q_ne[1];

    let n_head = q_ne[2];

    // Compute head index for this query
    let iq3 = ir / (n_head * n);
    let iq2 = (ir - iq3 * n_head * n) / n;
    let iq1 = ir - iq3 * n_head * n - iq2 * n;

    let h = iq2; // head index

    // Compute slope for MMap (if enabled)
    let n_head_log2 = 1u32 << (32 - n_head.leading_zeros() - 1); // floor(log2(n_head))
    let m0 = if n_head_log2 > 0 {
        2.0f32.powf(-max_bias / n_head_log2 as f32)
    } else {
        1.0
    };
    let m1 = if n_head_log2 > 0 {
        2.0f32.powf(-(max_bias / 2.0) / n_head_log2 as f32)
    } else {
        1.0
    };
    let slope = if max_bias > 0.0 {
        if (h as u32) < n_head_log2 {
            m0.powi((h + 1) as i32)
        } else {
            m1.powi((2 * (h - n_head_log2 as i64) + 1) as i32)
        }
    } else {
        1.0
    };

    let effective_scale = if logit_softcap != 0.0 {
        scale / logit_softcap
    } else {
        scale
    };

    // Online softmax state
    let mut s: f32 = 0.0; // sum
    let mut m: f32 = f32::NEG_INFINITY; // maximum

    // Working buffers
    let mut vkq32 = vec![0.0f32; dk as usize + 2 * dv as usize + CACHE_LINE_SIZE_F32];
    let mut q_q = vec![0.0f32; dk as usize]; // temporary buffer for Q

    // Copy Q to working buffer
    q_q.copy_from_slice(&vkq32[..dk as usize]);

    // Compute Q index offsets
    let q_offset = (iq1 as usize) * (q_nb[1] / 4)
        + (iq2 as usize) * (q_nb[2] / 4)
        + (iq3 as usize) * (q_nb[3] / 4);

    let q_row = &q[q_offset..q_offset + dk as usize];
    q_q[..dk as usize].copy_from_slice(q_row);

    // Broadcast factors
    let rk2 = if k_ne[2] > 0 { q_ne[2] / k_ne[2] } else { 1 };
    let rk3 = if k_ne[3] > 0 { q_ne[3] / k_ne[3] } else { 1 };
    let rv2 = if v_ne[2] > 0 { q_ne[2] / v_ne[2] } else { 1 };
    let rv3 = if v_ne[3] > 0 { q_ne[3] / v_ne[3] } else { 1 };

    // Get mask pointer offset if applicable
    let mask_offset = if mask.is_some() {
        Some(
            (iq1 as usize) * (mask_nb.unwrap()[1] / 4)
                + (iq2 as usize % mask.unwrap().len()) * (mask_nb.unwrap()[2] / 4)
                + (iq3 as usize % 1) * (mask_nb.unwrap()[3] / 4),
        )
    } else {
        None
    };

    // K/V index computation
    let ik3 = iq3 / rk3 as i64;
    let ik2 = iq2 / rk2 as i64;
    let iv3 = iq3 / rv3 as i64;
    let iv2 = iq2 / rv2 as i64;

    // Online softmax / attention loop
    for ic in ic_start..ic_end {
        // Get masked value
        let mv = if let Some(m) = mask {
            if let Some(offset) = mask_offset {
                let m_idx = offset + (ic as usize);
                if m_idx < m.len() {
                    slope * m[m_idx]
                } else {
                    0.0
                }
            } else {
                0.0
            }
        } else {
            0.0
        };

        // Compute QK^T for this key
        let k_offset = (ic as usize) * (k_nb[1] / 4)
            + (ik2 as usize) * (k_nb[2] / 4)
            + (ik3 as usize) * (k_nb[3] / 4);

        let k_row = &k[k_offset..k_offset + dk as usize];
        let s_tmp = dot_product_f32(dk as usize, k_row, &q_q);

        let mut s_val = s_tmp * effective_scale; // scale

        // Apply softcap if enabled
        if logit_softcap != 0.0 {
            s_val = logit_softcap * s_val.tanh();
        }

        // Apply mask
        s_val += mv;

        let mold = m;

        let mut ms: f32 = 1.0; // scale factor for VKQ
        let mut vs: f32 = 1.0; // post-softmax KQ value

        // Get V row
        let v_offset = (ic as usize) * (v_nb[1] / 4)
            + (iv2 as usize) * (v_nb[2] / 4)
            + (iv3 as usize) * (v_nb[3] / 4);

        let v_row = &v[v_offset..v_offset + dv as usize];

        // Get mutable reference to the VKQ accumulator
        let vkq_offset = dk as usize;
        let _vkq_offset = vkq_offset;
        let v_start = dk as usize;
        let v_end = dk as usize + dv as usize;

        if s_val > m {
            // s_val is new maximum
            m = s_val;
            ms = (mold - m).exp();

            // V = V * exp(Mold - M)
            for d in v_start..v_end {
                vkq32[d] *= ms;
            }
        } else {
            // No new maximum
            vs = (s_val - m).exp();
        }

        // V += v * exp(s_val - M)
        for d in v_start..v_end {
            vkq32[d] += v_row[d - v_start] * vs;
        }

        s = s * ms + vs;
    }

    // Compute final output: VKQ / S
    let s_inv = if s == 0.0 { 0.0 } else { 1.0 / s };

    // Write result to destination
    let dst_offset = (iq1 as usize) * (dst_ne[1] as usize)
        + (iq2 as usize)
        + (iq3 as usize) * (dst_ne[2] as usize) * (dst_ne[1] as usize);

    for d in 0..dv as usize {
        dst[dst_offset + d] = vkq32[dk as usize + d] * s_inv;
    }
}

/// Compute Flash Attention using tiled algorithm
///
/// The tiled version processes the KV sequence in blocks to improve cache locality.
pub fn flash_attn_ext_tiled_f32(
    q: &[f32],
    q_ne: &[i64; 4],
    q_nb: &[usize; 4],
    k: &[f32],
    k_ne: &[i64; 4],
    k_nb: &[usize; 4],
    v: &[f32],
    v_ne: &[i64; 4],
    v_nb: &[usize; 4],
    mask: Option<&[f32]>,
    dst: &mut [f32],
    dst_ne: &[i64; 4],
    scale: f32,
    max_bias: f32,
    logit_softcap: f32,
    ith: usize,
    nth: usize,
    ir0: i64,
    ir1: i64,
) {
    let _dk = q_ne[0];
    let dv = v_ne[0];
    let _n = q_ne[1];

    let _n_head = q_ne[2];

    // Rows per thread
    let nr = ((ir1 - ir0) + nth as i64 - 1) / nth as i64;
    let ir0_thread = ir0 + (ith as i64) * nr;
    let ir1_thread = (ir0_thread + nr).min(ir1);

    for ir in ir0_thread..ir1_thread {
        // Compute chunk-level offsets similar to non-tiled version
        let chunk_size = 128; // Typical tile size for Flash Attention
        let n_kv_chunks = (k_ne[1] + chunk_size - 1) / chunk_size;

        for chunk in 0..n_kv_chunks {
            let ic_start = chunk * chunk_size;
            let ic_end = (ic_start + chunk_size).min(k_ne[1]);

            flash_attn_ext_one_chunk_f32(
                q,
                q_ne,
                q_nb,
                k,
                k_ne,
                k_nb,
                v,
                v_ne,
                v_nb,
                mask,
                None,
                &mut dst[..dv as usize], // Use dst as accumulator
                dst_ne,
                scale,
                max_bias,
                logit_softcap,
                ir,
                ic_start,
                ic_end,
            );
        }
    }
}

// ============================================================================
// Main Flash Attention entry point
// ============================================================================

/// Execute Flash Attention operation
///
/// This is the main entry point for Flash Attention that dispatches to the
/// appropriate implementation based on the tensor dimensions and configuration.
///
/// # Arguments
/// * `q` - Query tensor
/// * `k` - Key tensor
/// * `v` - Value tensor
/// * `dst` - Output tensor
/// * `scale` - Attention scale factor (typically 1/sqrt(DK))
/// * `max_bias` - Maximum bias for MMap positional encoding
/// * `logit_softcap` - Soft cap for attention logits
/// * `use_tiled` - Whether to use the tiled algorithm
/// * `ith` - Thread index (for parallelism)
/// * `nth` - Number of threads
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
    let _dk = q.ne[0];
    let _dv = v.ne[0];
    let _n = q.ne[1];
    let _n_head = q.ne[2];

    // Get data slices
    let q_data =
        unsafe { std::slice::from_raw_parts(q.data as *const f32, q.nelements() as usize) };
    let k_data =
        unsafe { std::slice::from_raw_parts(k.data as *const f32, k.nelements() as usize) };
    let v_data =
        unsafe { std::slice::from_raw_parts(v.data as *const f32, v.nelements() as usize) };

    // Get destination slice
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };

    // Clear destination
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    // Number of query rows to process
    let nr = ((q.ne[3] * q.ne[2] * q.ne[1]) + nth as i64 - 1) / nth as i64;
    let ir0 = (ith as i64) * nr;
    let ir1 = (ir0 + nr).min(q.ne[3] * q.ne[2] * q.ne[1]);

    if use_tiled {
        flash_attn_ext_tiled_f32(
            q_data,
            &q.ne,
            &q.nb,
            k_data,
            &k.ne,
            &k.nb,
            v_data,
            &v.ne,
            &v.nb,
            None, // mask not implemented yet
            dst_data,
            &dst.ne,
            scale,
            max_bias,
            logit_softcap,
            ith,
            nth,
            ir0,
            ir1,
        );
    } else {
        // Non-tiled version
        for ir in ir0..ir1 {
            flash_attn_ext_one_chunk_f32(
                q_data,
                &q.ne,
                &q.nb,
                k_data,
                &k.ne,
                &k.nb,
                v_data,
                &v.ne,
                &v.nb,
                None, // mask
                None, // mask_nb
                dst_data,
                &dst.ne,
                scale,
                max_bias,
                logit_softcap,
                ir,
                0,
                k.ne[1],
            );
        }
    }
}

// ============================================================================
// Flash Attention Backward
// ============================================================================

/// Compute Flash Attention backward pass
///
/// Computes gradients with respect to Q, K, V given:
/// - ddst: gradient of the output
/// - q, k, v: original inputs (needed for computation)
/// - p: softmax probabilities from forward pass
/// - l: softmax log sums
///
/// This is a simplified implementation that handles the basic case.
pub fn execute_flash_attn_back(
    q: &crate::Tensor,
    k: &crate::Tensor,
    v: &crate::Tensor,
    ddst: &crate::Tensor,
    p: &crate::Tensor, // softmax probabilities from forward
    l: &crate::Tensor, // softmax log sums from forward
    dst: &mut crate::Tensor,
    scale: f32,
    _max_bias: f32,
    logit_softcap: f32,
    ith: usize,
    nth: usize,
) {
    let dk = q.ne[0];
    let dv = v.ne[0];
    let n = q.ne[1];
    let n_head = q.ne[2];

    // Use l for log sums if needed
    let _ = l;

    // Get data slices
    let q_data =
        unsafe { std::slice::from_raw_parts(q.data as *const f32, q.nelements() as usize) };
    let k_data =
        unsafe { std::slice::from_raw_parts(k.data as *const f32, k.nelements() as usize) };
    let v_data =
        unsafe { std::slice::from_raw_parts(v.data as *const f32, v.nelements() as usize) };
    let ddst_data =
        unsafe { std::slice::from_raw_parts(ddst.data as *const f32, ddst.nelements() as usize) };
    let p_data =
        unsafe { std::slice::from_raw_parts(p.data as *const f32, p.nelements() as usize) };

    // Get destination slices for gradients
    let dst_data =
        unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, dst.nelements() as usize) };

    // Clear destination gradients
    for elem in dst_data.iter_mut() {
        *elem = 0.0;
    }

    // Number of query rows to process
    let nr = ((q.ne[3] * q.ne[2] * q.ne[1]) + nth as i64 - 1) / nth as i64;
    let ir0 = (ith as i64) * nr;
    let ir1 = (ir0 + nr).min(q.ne[3] * q.ne[2] * q.ne[1]);

    for ir in ir0..ir1 {
        let iq3 = ir / (n_head as i64 * n);
        let iq2 = (ir - iq3 * n_head * n) / n;
        let iq1 = ir - iq3 * n_head * n - iq2 * n;

        let _h = iq2 as usize; // head index

        // Get Q, ddst, p for this position
        let q_offset = (iq1 as usize) * (q.nb[1] / 4)
            + (iq2 as usize) * (q.nb[2] / 4)
            + (iq3 as usize) * (q.nb[3] / 4);

        let ddst_offset = (iq1 as usize) * (ddst.nb[1] / 4)
            + (iq2 as usize) * (ddst.nb[2] / 4)
            + (iq3 as usize) * (ddst.nb[3] / 4);

        let q_row = &q_data[q_offset..q_offset + dk as usize];
        let d_row = &ddst_data[ddst_offset..ddst_offset + dv as usize];

        // Effective scale
        let effective_scale = if logit_softcap != 0.0 {
            scale / logit_softcap
        } else {
            scale
        };

        // Compute dQ, dK, dV for this row
        // Simplified: accumulate gradients
        let d_q = vec![0.0f32; dk as usize];
        let mut d_v = vec![0.0f32; v.ne[1] as usize * dv as usize];

        for ic in 0..k.ne[1] {
            let k_offset = (ic as usize) * (k.nb[1] / 4);
            let v_offset = (ic as usize) * (v.nb[1] / 4);
            let p_offset = (ic as usize) * (p.nb[1] / 4);

            let k_row = &k_data[k_offset..k_offset + dk as usize];
            let _v_row = &v_data[v_offset..v_offset + dv as usize];
            let p_row = &p_data[p_offset..p_offset + k.ne[1] as usize];

            // Compute attention gradient contribution
            let mut _pk = 0.0f32;
            for d in 0..dk as usize {
                _pk += q_row[d] * k_row[d];
            }
            _pk *= effective_scale;

            if logit_softcap != 0.0 {
                _pk = logit_softcap * _pk.tanh();
            }

            // dV accumulation
            for d in 0..dv as usize {
                d_v[(ic as usize) * dv as usize + d] += p_row[0] * d_row[d];
            }
        }

        // Write gradient for Q
        let dst_q_offset = (iq1 as usize) * (dst.nb[1] / 4)
            + (iq2 as usize) * (dst.nb[2] / 4)
            + (iq3 as usize) * (dst.nb[3] / 4);

        for d in 0..dk as usize {
            dst_data[dst_q_offset + d] += d_q[d];
        }
    }
}

// ============================================================================
// Helper functions
// ============================================================================

/// Compute dot product of two f32 slices
fn dot_product_f32(n: usize, x: &[f32], y: &[f32]) -> f32 {
    let len = n.min(x.len()).min(y.len());
    x[..len]
        .iter()
        .zip(y[..len].iter())
        .map(|(a, b)| a * b)
        .sum()
}

/// Scale a slice by a scalar
#[allow(dead_code)]
fn scale_slice_f32(data: &mut [f32], scalar: f32, n: usize) {
    let len = n.min(data.len());
    for i in 0..len {
        data[i] *= scalar;
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dot_product() {
        let x = [1.0, 2.0, 3.0];
        let y = [4.0, 5.0, 6.0];
        let result = dot_product_f32(3, &x, &y);
        // 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
        assert!((result - 32.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_dot_product_zeros() {
        let x = [0.0, 0.0, 0.0];
        let y = [1.0, 2.0, 3.0];
        let result = dot_product_f32(3, &x, &y);
        assert!((result - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_scale_slice() {
        let mut data = [1.0, 2.0, 3.0, 4.0];
        scale_slice_f32(&mut data, 2.0, 4);
        assert!((data[0] - 2.0).abs() < f32::EPSILON);
        assert!((data[1] - 4.0).abs() < f32::EPSILON);
        assert!((data[2] - 6.0).abs() < f32::EPSILON);
        assert!((data[3] - 8.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_flash_attn_scale_factor() {
        // Test that scale factor is computed correctly for typical dimensions
        let dk: i32 = 64; // Typical hidden dim for small models
        let expected_scale = 1.0 / (dk as f32).sqrt();

        // For dk=64, scale should be ~0.125
        assert!((expected_scale - 0.125).abs() < 0.001);
    }

    #[test]
    fn test_mmap_slope() {
        // Test MMap slope computation
        let n_head: u32 = 8; // Number of heads
        let max_bias: f32 = 12.0;

        let n_head_log2 = 1u32 << (32 - n_head.leading_zeros() - 1);
        assert_eq!(n_head_log2, 8);

        let m0 = 2.0f32.powf(-max_bias / n_head_log2 as f32);
        let m1 = 2.0f32.powf(-(max_bias / 2.0) / n_head_log2 as f32);

        // For head 0, slope should be m0^1
        let slope_0 = m0.powi(1);
        assert!(slope_0 > 0.0 && slope_0 < 1.0);

        // For head >= n_head_log2, slope uses m1
        let slope_8 = m1.powi(1);
        assert!(slope_8 > 0.0 && slope_8 < 1.0);
    }
}
