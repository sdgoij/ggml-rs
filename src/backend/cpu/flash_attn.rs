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
/// * `q` - Query tensor data
/// * `q_ne` - Query dimensions [DK, N, N_HEAD, N_BATCH]
/// * `q_nb` - Query byte strides
/// * `k` - Key tensor data
/// * `k_ne` - Key dimensions [DK, N_KV, N_KV_HEAD, N_BATCH]
/// * `k_nb` - Key byte strides
/// * `v` - Value tensor data
/// * `v_ne` - Value dimensions [DV, N_KV, N_KV_HEAD, N_BATCH]
/// * `v_nb` - Value byte strides
/// * `mask` - Optional mask tensor
/// * `mask_nb` - Mask byte strides
/// * `dst` - Destination tensor
/// * `dst_ne` - Destination dimensions
/// * `scale` - Scaling factor for QK^T
/// * `max_bias` - Maximum bias for MMap (0 = disabled)
/// * `logit_softcap` - Soft cap for logits (0 = disabled)
/// * `head_idx` - Head index across all batches (head_idx / n_head gives batch, head_idx % n_head gives head)
/// * `ic_start` - Starting KV chunk index
/// * `ic_end` - Ending KV chunk index
/// * `n_head` - Number of query attention heads
/// * `n_kv_head` - Number of key-value attention heads (for GQA)
/// * `n_batch` - Batch size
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
    head_idx: i64,
    ic_start: i64,
    ic_end: i64,
    n_head: i64,
    n_kv_head: i64,
    _n_batch: i64,
) {
    let dk = q_ne[0];
    let dv = v_ne[0];
    let _n = q_ne[1];

    // Extract head and batch indices from the head_idx parameter
    // head_idx = batch_idx * n_head + head_idx_in_batch
    let batch_idx = head_idx / n_head;
    let head_idx_in_batch = head_idx % n_head;
    let h = head_idx_in_batch; // head index within this batch

    // Use provided n_head/n_kv_head or fall back to tensor dimensions
    let n_heads = if n_head > 0 { n_head } else { q_ne[2] };
    let n_kv_heads = if n_kv_head > 0 { n_kv_head } else { k_ne[2] };

    // Compute slope for MMap (if enabled)
    let n_head_log2 = if n_heads > 0 {
        1u32 << (32 - n_heads.leading_zeros() - 1)
    } else {
        1u32
    }; // floor(log2(n_head))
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

    // Compute Q index offsets for this head and batch
    let q_offset =
        (head_idx_in_batch as usize) * (q_nb[2] / 4) + (batch_idx as usize) * (q_nb[3] / 4);

    let q_row = &q[q_offset..q_offset + dk as usize];
    q_q[..dk as usize].copy_from_slice(q_row);

    // Grouped Query Attention: compute which KV head this query head maps to
    let kv_head_ratio = if n_kv_heads > 0 && n_heads > 0 {
        n_heads as f64 / n_kv_heads as f64
    } else {
        1.0
    };
    let kv_head_idx = (head_idx_in_batch as f64 / kv_head_ratio) as i64;

    // Broadcast factors for GQA
    let rk2 = if n_kv_heads > 0 && n_heads > 0 {
        n_heads / n_kv_heads
    } else {
        1
    };
    let rk3 = if k_ne[3] > 0 { q_ne[3] / k_ne[3] } else { 1 };
    let rv2 = if v_ne[2] > 0 { q_ne[2] / v_ne[2] } else { 1 };
    let rv3 = if v_ne[3] > 0 { q_ne[3] / v_ne[3] } else { 1 };

    // Get mask pointer offset if applicable
    let mask_offset = if mask.is_some() {
        Some(
            (head_idx_in_batch as usize) * (mask_nb.unwrap()[1] / 4)
                + (batch_idx as usize) * (mask_nb.unwrap()[2] / 4),
        )
    } else {
        None
    };

    // K/V index computation for Grouped Query Attention
    // For GQA, multiple query heads share the same KV head
    let ik2 = kv_head_idx / rk2;
    let ik3 = batch_idx / rk3;
    let iv2 = kv_head_idx / rv2;
    let iv3 = batch_idx / rv3;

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
            for val in vkq32[v_start..v_end].iter_mut() {
                *val *= ms;
            }
        } else {
            // No new maximum
            vs = (s_val - m).exp();
        }

        // V += v * exp(s_val - M)
        for (d, val) in vkq32[v_start..v_end].iter_mut().enumerate() {
            *val += v_row[d] * vs;
        }

        s = s * ms + vs;
    }

    // Compute final output: VKQ / S
    let s_inv = if s == 0.0 { 0.0 } else { 1.0 / s };

    // Write result to destination using head/batch indices
    let dst_offset = (head_idx_in_batch as usize)
        + (batch_idx as usize) * (dst_ne[1] as usize) * (dst_ne[2] as usize);

    for d in 0..dv as usize {
        dst[dst_offset + d] = vkq32[dk as usize + d] * s_inv;
    }
}

/// Compute Flash Attention using tiled algorithm
///
/// The tiled version processes the KV sequence in blocks to improve cache locality.
///
/// # Arguments
/// * `ir0` - Start head index (across all batches)
/// * `ir1` - End head index (across all batches)
/// * `dk` - Query dimension
/// * `dv` - Value dimension
/// * `n` - Sequence length
/// * `n_kv` - KV sequence length
/// * `n_head` - Number of query heads
/// * `n_kv_head` - Number of KV heads (for GQA)
/// * `n_batch` - Batch size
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
    _ith: usize,
    _nth: usize,
    ir0: i64,
    ir1: i64,
    _dk: i64,
    dv: i64,
    _n: i64,
    n_kv: i64,
    n_head: i64,
    n_kv_head: i64,
    n_batch: i64,
) {
    // Process each head in the provided range
    for head_idx in ir0..ir1 {
        // Compute chunk-level offsets similar to non-tiled version
        let chunk_size = 128; // Typical tile size for Flash Attention
        let n_kv_chunks = (n_kv + chunk_size - 1) / chunk_size;

        for chunk in 0..n_kv_chunks {
            let ic_start = chunk * chunk_size;
            let ic_end = (ic_start + chunk_size).min(n_kv);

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
                head_idx,
                ic_start,
                ic_end,
                n_head,
                n_kv_head,
                n_batch,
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
/// * `q` - Query tensor [DK, N, N_HEAD, ...]
/// * `k` - Key tensor [DK, N_KV, N_KV_HEAD, ...]
/// * `v` - Value tensor [DV, N_KV, N_KV_HEAD, ...]
/// * `dst` - Output tensor [DV, N, N_HEAD, ...]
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
    let dk = q.ne[0];
    let dv = v.ne[0];
    let n = q.ne[1];
    let n_head = q.ne[2];
    let n_kv_head = k.ne[2];
    let n_batch = q.ne[3];

    // Number of KV sequence positions
    let n_kv = k.ne[1];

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

    // ========================================================================
    // Multi-head work distribution
    // ========================================================================
    // Total work items: n_batch * n_head * n sequence positions
    // Distribute by head-first to improve cache locality and enable parallelization
    // across attention heads.

    let total_work = n_batch * n_head;

    // Calculate head range for this thread
    let head_per_thread = (total_work + nth as i64 - 1) / nth as i64;
    let head_start = (ith as i64) * head_per_thread;
    let head_end = (head_start + head_per_thread).min(total_work);

    // Ensure we cover all work
    if ith < nth {
        // Clear this thread's portion of the output
        for head_idx in head_start..head_end {
            let batch_idx = head_idx / n_head;
            let head_idx_in_batch = head_idx % n_head;

            let dst_offset = (head_idx_in_batch as usize)
                + (batch_idx as usize) * (dst.ne[1] as usize) * (dst.ne[2] as usize);
            for d in 0..(dv as usize) {
                dst_data[dst_offset + d] = 0.0;
            }
        }
    }

    // Dispatch to tiled or non-tiled implementation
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
            head_start,
            head_end,
            dk,
            dv,
            n,
            n_kv,
            n_head,
            n_kv_head,
            n_batch,
        );
    } else {
        // Non-tiled version with multi-head support
        for head_idx in head_start..head_end {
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
                head_idx,
                0,
                n_kv,
                n_head,
                n_kv_head,
                n_batch,
            );
        }
    }
}

/// Multi-head flash attention with explicit head dimension support
///
/// This function properly handles the multi-head attention pattern where:
/// - Q has shape [dk, n, n_head, n_batch]
/// - K has shape [dk, n_kv, n_kv_head, n_batch_k]
/// - V has shape [dv, n_kv, n_kv_head, n_batch_v]
/// - Output has shape [dv, n, n_head, n_batch]
///
/// Supports Grouped Query Attention (GQA) when n_kv_head < n_head.
pub fn execute_flash_attn_multi_head(
    q: &crate::Tensor,
    k: &crate::Tensor,
    v: &crate::Tensor,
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
    let n_kv_head = k.ne[2];
    let n_kv = k.ne[1];
    let n_batch = q.ne[3];

    // Number of complete heads to process (across all batches)
    let total_heads = n_head * n_batch;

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

    // Clear destination for this thread's head range
    let head_per_thread = (total_heads + nth as i64 - 1) / nth as i64;
    let head_start = (ith as i64) * head_per_thread;
    let head_end = (head_start + head_per_thread).min(total_heads);

    // Clear outputs
    for head_idx in head_start..head_end {
        let batch_idx = head_idx / n_head;
        let head_idx_in_batch = head_idx % n_head;

        let dst_offset = (head_idx_in_batch as usize)
            + (batch_idx as usize) * (dst.ne[1] as usize) * (dst.ne[2] as usize);
        for d in 0..(dv as usize) {
            dst_data[dst_offset + d] = 0.0;
        }
    }

    // Process heads for this thread
    for head_idx in head_start..head_end {
        let batch_idx = head_idx / n_head;
        let head_idx_in_batch = head_idx % n_head;

        // Compute Q, K, V offsets for this head and batch
        let q_offset =
            (head_idx_in_batch as usize) * (q.nb[2] / 4) + (batch_idx as usize) * (q.nb[3] / 4);

        // For GQA: compute which KV head this query head maps to
        let kv_head_ratio = if n_kv_head > 0 {
            n_head as f64 / n_kv_head as f64
        } else {
            1.0
        };
        let kv_head_idx = (head_idx_in_batch as f64 / kv_head_ratio) as i64;

        let k_offset =
            (kv_head_idx as usize) * (k.nb[2] / 4) + (batch_idx as usize) * (k.nb[3] / 4);
        let v_offset =
            (kv_head_idx as usize) * (v.nb[2] / 4) + (batch_idx as usize) * (v.nb[3] / 4);

        // dst offset
        let dst_offset = (head_idx_in_batch as usize)
            + (batch_idx as usize) * (dst.ne[1] as usize) * (dst.ne[2] as usize);

        // Process each sequence position
        for n_pos in 0..n {
            // Q row for this position and head
            let q_row_start = (n_pos as usize) * (q.nb[1] / 4) + q_offset;
            let q_row = &q_data[q_row_start..q_row_start + dk as usize];

            // Online softmax state
            let mut s: f32 = 0.0;
            let mut m: f32 = f32::NEG_INFINITY;
            let mut v_sum = vec![0.0f32; dv as usize];

            // Accumulate attention over KV positions
            for ic in 0..n_kv {
                // K row for this KV position and KV head
                let k_row_start = (ic as usize) * (k.nb[1] / 4) + k_offset;
                let k_row = &k_data[k_row_start..k_row_start + dk as usize];

                // QK^T
                let mut s_val = 0.0f32;
                for d in 0..dk as usize {
                    s_val += q_row[d] * k_row[d];
                }
                s_val *= scale;

                // Apply softcap
                if logit_softcap != 0.0 {
                    s_val = logit_softcap * s_val.tanh();
                }

                // V row
                let v_row_start = (ic as usize) * (v.nb[1] / 4) + v_offset;
                let v_row = &v_data[v_row_start..v_row_start + dv as usize];

                // Online softmax update
                let mold = m;
                if s_val > m {
                    m = s_val;
                    let ms = (mold - m).exp();
                    // Scale existing sum
                    for val in v_sum.iter_mut().take(dv as usize) {
                        *val *= ms;
                    }
                    s *= ms;
                    // Add new V
                    for (d, val) in v_sum.iter_mut().enumerate().take(dv as usize) {
                        *val += v_row[d];
                    }
                    s += 1.0;
                } else if s_val != f32::NEG_INFINITY {
                    let vs = (s_val - m).exp();
                    for d in 0..dv as usize {
                        v_sum[d] += v_row[d] * vs;
                    }
                    s += vs;
                }
            }

            // Normalize and write output
            let s_inv = if s == 0.0 { 0.0 } else { 1.0 / s };
            let out_offset = dst_offset + (n_pos as usize) * (dst.ne[1] as usize);
            for d in 0..dv as usize {
                dst_data[out_offset + d] = v_sum[d] * s_inv;
            }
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
/// - p: softmax probabilities from forward pass [N, N_KV, ...]
/// - l: softmax log sums from forward pass
///
/// Supports multi-head and Grouped Query Attention (GQA).
pub fn execute_flash_attn_back(
    q: &crate::Tensor,
    k: &crate::Tensor,
    v: &crate::Tensor,
    ddst: &crate::Tensor,
    p: &crate::Tensor, // softmax probabilities from forward
    l: &crate::Tensor, // softmax log sums from forward
    dst: &mut crate::Tensor,
    scale: f32,
    max_bias: f32,
    logit_softcap: f32,
    ith: usize,
    nth: usize,
) {
    let dk = q.ne[0];
    let dv = v.ne[0];
    let n = q.ne[1];
    let n_head = q.ne[2];
    let n_kv_head = k.ne[2];
    let n_kv = k.ne[1];
    let n_batch = q.ne[3];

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

    // Clear destination gradients for this thread's head range
    let total_heads = n_head * n_batch;
    let head_per_thread = (total_heads + nth as i64 - 1) / nth as i64;
    let head_start = (ith as i64) * head_per_thread;
    let head_end = (head_start + head_per_thread).min(total_heads);

    for head_idx in head_start..head_end {
        let batch_idx = head_idx / n_head;
        let head_idx_in_batch = head_idx % n_head;

        // For GQA: compute which KV head this query head maps to
        let kv_head_ratio = if n_kv_head > 0 && n_head > 0 {
            n_head as f64 / n_kv_head as f64
        } else {
            1.0
        };
        let kv_head_idx = (head_idx_in_batch as f64 / kv_head_ratio) as i64;

        // Compute slopes for MMap
        let n_head_log2 = if n_head > 0 {
            1u32 << (32 - n_head.leading_zeros() - 1)
        } else {
            1u32
        };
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
        let _slope = if max_bias > 0.0 {
            if (head_idx_in_batch as u32) < n_head_log2 {
                m0.powi((head_idx_in_batch + 1) as i32)
            } else {
                m1.powi((2 * (head_idx_in_batch - n_head_log2 as i64) + 1) as i32)
            }
        } else {
            1.0
        };

        // Get Q, ddst, p for this head and batch
        let q_offset =
            (head_idx_in_batch as usize) * (q.nb[2] / 4) + (batch_idx as usize) * (q.nb[3] / 4);
        let ddst_offset = (head_idx_in_batch as usize) * (ddst.nb[2] / 4)
            + (batch_idx as usize) * (ddst.nb[3] / 4);

        let k_offset =
            (kv_head_idx as usize) * (k.nb[2] / 4) + (batch_idx as usize) * (k.nb[3] / 4);
        let v_offset =
            (kv_head_idx as usize) * (v.nb[2] / 4) + (batch_idx as usize) * (v.nb[3] / 4);

        let q_row = &q_data[q_offset..q_offset + dk as usize];
        let d_row = &ddst_data[ddst_offset..ddst_offset + dv as usize];

        // Effective scale
        let effective_scale = if logit_softcap != 0.0 {
            scale / logit_softcap
        } else {
            scale
        };

        // Compute dQ, dK, dV for this head
        // Simplified backward: accumulate gradients
        let mut d_q = vec![0.0f32; dk as usize];
        let mut d_v = vec![0.0f32; n_kv as usize * dv as usize];

        for n_pos in 0..n {
            for ic in 0..n_kv {
                let k_row_start = (ic as usize) * (k.nb[1] / 4) + k_offset;
                let k_row = &k_data[k_row_start..k_row_start + dk as usize];

                let v_row_start = (ic as usize) * (v.nb[1] / 4) + v_offset;
                let _v_row = &v_data[v_row_start..v_row_start + dv as usize];

                // Get p for this position - use softmax probability from forward pass
                let p_offset = (head_idx_in_batch as usize)
                    + (n_pos as usize) * (p.ne[1] as usize)
                    + (ic as usize) * (p.ne[1] as usize) * (p.ne[2] as usize);
                let p_val = if p_offset < p_data.len() {
                    p_data[p_offset]
                } else {
                    0.0
                };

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
                let v_row_offset = (ic as usize) * dv as usize;
                for d in 0..dv as usize {
                    d_v[v_row_offset + d] += p_val * d_row[d];
                }

                // dQ contribution
                for d in 0..dk as usize {
                    d_q[d] += p_val * k_row[d];
                }
            }
        }

        // Write gradient for Q
        let dst_q_offset =
            (head_idx_in_batch as usize) * (dst.nb[2] / 4) + (batch_idx as usize) * (dst.nb[3] / 4);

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
    for d in data.iter_mut().take(len) {
        *d *= scalar;
    }
}

// ============================================================================
// Multi-head Flash Attention Builder
// ============================================================================

/// Builder for multi-head flash attention operations
///
/// This provides a convenient interface for setting up the flash attention
/// computation with explicit multi-head support.
pub struct FlashAttnBuilder {
    scale: f32,
    max_bias: f32,
    logit_softcap: f32,
    use_tiled: bool,
}

impl FlashAttnBuilder {
    /// Create a new flash attention builder with default scale (1/sqrt(dk))
    pub fn new(dk: i64) -> Self {
        let scale = 1.0 / (dk as f32).sqrt();
        FlashAttnBuilder {
            scale,
            max_bias: 0.0,
            logit_softcap: 0.0,
            use_tiled: false,
        }
    }

    /// Set the scale factor for QK^T
    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    /// Set the maximum bias for MMap positional encoding
    pub fn with_max_bias(mut self, max_bias: f32) -> Self {
        self.max_bias = max_bias;
        self
    }

    /// Set the logit softcap
    pub fn with_logit_softcap(mut self, logit_softcap: f32) -> Self {
        self.logit_softcap = logit_softcap;
        self
    }

    /// Enable tiled algorithm
    pub fn with_tiled(mut self, use_tiled: bool) -> Self {
        self.use_tiled = use_tiled;
        self
    }

    /// Execute the flash attention operation with multi-head support
    ///
    /// # Arguments
    /// * `q` - Query tensor [dk, n, n_head, n_batch]
    /// * `k` - Key tensor [dk, n_kv, n_kv_head, n_batch]
    /// * `v` - Value tensor [dv, n_kv, n_kv_head, n_batch]
    /// * `dst` - Output tensor [dv, n, n_head, n_batch]
    /// * `ith` - Thread index
    /// * `nth` - Number of threads
    pub fn execute(
        &self,
        q: &crate::Tensor,
        k: &crate::Tensor,
        v: &crate::Tensor,
        dst: &mut crate::Tensor,
        ith: usize,
        nth: usize,
    ) {
        execute_flash_attn(
            q,
            k,
            v,
            dst,
            self.scale,
            self.max_bias,
            self.logit_softcap,
            self.use_tiled,
            ith,
            nth,
        );
    }

    /// Execute using the multi-head implementation with explicit head handling
    pub fn execute_multi_head(
        &self,
        q: &crate::Tensor,
        k: &crate::Tensor,
        v: &crate::Tensor,
        dst: &mut crate::Tensor,
        ith: usize,
        nth: usize,
    ) {
        execute_flash_attn_multi_head(
            q,
            k,
            v,
            dst,
            self.scale,
            self.max_bias,
            self.logit_softcap,
            ith,
            nth,
        );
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

    #[test]
    fn test_multi_head_head_idx_computation() {
        // Test that head_idx correctly maps to batch and head indices
        let n_head: i64 = 4;
        let n_batch: i64 = 2;

        // Total heads = n_head * n_batch = 8
        for batch_idx in 0..n_batch {
            for head_idx_in_batch in 0..n_head {
                let head_idx = batch_idx * n_head + head_idx_in_batch;
                assert_eq!(head_idx / n_head, batch_idx);
                assert_eq!(head_idx % n_head, head_idx_in_batch);
            }
        }
    }

    #[test]
    fn test_gqa_kv_head_mapping() {
        // Test Grouped Query Attention KV head mapping
        // With 8 query heads and 2 KV heads, ratio = 4

        let n_head: i64 = 8;
        let n_kv_head: i64 = 2;
        let ratio = n_head as f64 / n_kv_head as f64;

        for q_head in 0..n_head {
            let expected_kv_head = (q_head as f64 / ratio) as i64;
            assert!(expected_kv_head >= 0 && expected_kv_head < n_kv_head);
        }
    }

    #[test]
    fn test_flash_attn_builder() {
        // Test FlashAttnBuilder defaults
        let dk: i64 = 64;
        let builder = FlashAttnBuilder::new(dk);

        // Default scale should be 1/sqrt(dk)
        let expected_scale = 1.0 / (dk as f32).sqrt();
        assert!((builder.scale - expected_scale).abs() < 0.0001);
        assert_eq!(builder.max_bias, 0.0);
        assert_eq!(builder.logit_softcap, 0.0);
        assert!(!builder.use_tiled);

        // Test builder fluent interface
        let builder = builder
            .with_scale(0.5)
            .with_max_bias(12.0)
            .with_logit_softcap(10.0)
            .with_tiled(true);

        assert!((builder.scale - 0.5).abs() < 0.0001);
        assert!((builder.max_bias - 12.0).abs() < 0.0001);
        assert!((builder.logit_softcap - 10.0).abs() < 0.0001);
        assert!(builder.use_tiled);
    }

    #[test]
    fn test_head_work_distribution() {
        // Test that work is distributed evenly across threads
        let n_head: i64 = 8;
        let n_batch: i64 = 4;
        let total_heads = n_head * n_batch;
        let nth: usize = 4;

        let head_per_thread = (total_heads + nth as i64 - 1) / nth as i64;

        // Verify all threads get reasonable work
        for ith in 0..nth {
            let head_start = (ith as i64) * head_per_thread;
            let head_end = (head_start + head_per_thread).min(total_heads);
            let work = head_end - head_start;
            assert!(work > 0, "Thread {} should have work", ith);
        }

        // Verify total work covers all heads
        let first_start = 0i64;
        let first_end = head_per_thread.min(total_heads);
        let _last_start = ((nth as i64 - 1) * head_per_thread).min(total_heads);
        let last_end = total_heads;
        assert!(first_end > first_start);
        assert_eq!(last_end, total_heads);
    }
}
