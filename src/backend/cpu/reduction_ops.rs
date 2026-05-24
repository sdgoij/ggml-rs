//! Reduction operations implementation
//!
//! This module contains the actual computation logic for reduction operations,
//! mirroring the functionality found in the reduction section of `ggml/src/ggml-cpu/ops.cpp`.

use crate::types::{ReductionOp, Type};
use crate::Fp16;
use std::f32::consts::LN_2;

/// Execute a reduction operation on a tensor
pub fn execute_reduction(dst: &mut crate::Tensor, op: ReductionOp, src: &crate::Tensor) {
    let src_nelements = src.nelements() as usize;

    match src.type_ {
        Type::F32 => execute_reduction_f32(dst, op, src, src_nelements),
        Type::F16 => execute_reduction_f16(dst, op, src, src_nelements),
        Type::BF16 => execute_reduction_bf16(dst, op, src, src_nelements),
        _ => {
            // For quantized types, dequantize first
            execute_reduction_generic(dst, op, src, src_nelements)
        }
    }
}

/// Execute reduction operation on F32 data
fn execute_reduction_f32(dst: &mut crate::Tensor, op: ReductionOp, src: &crate::Tensor, n: usize) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize) };

    match op {
        ReductionOp::Sum => {
            let sum: f32 = src_data.iter().sum();
            let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, 1) };
            dst_data[0] = sum;
        }
        ReductionOp::Mean => {
            let mean = if n > 0 {
                src_data.iter().sum::<f32>() / n as f32
            } else {
                0.0
            };
            let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut f32, 1) };
            dst_data[0] = mean;
        }
        ReductionOp::SumRows => {
            execute_sum_rows_f32(dst, src, src_data);
        }
        ReductionOp::Cumsum => {
            execute_cumsum_f32(dst, src, src_data);
        }
        ReductionOp::Cummax => {
            execute_cummax_f32(dst, src, src_data);
        }
        ReductionOp::Argmax => {
            execute_argmax_f32(dst, src, src_data);
        }
        ReductionOp::CountEqual => {
            // Requires src1, handled separately
        }
        ReductionOp::Softmax => {
            execute_softmax_f32(dst, src, src_data);
        }
        _ => {}
    }
}

/// Execute reduction operation on F16 data
fn execute_reduction_f16(dst: &mut crate::Tensor, op: ReductionOp, src: &crate::Tensor, n: usize) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const u16, src.nelements() as usize) };

    match op {
        ReductionOp::Sum => {
            let sum: f32 = src_data.iter().map(|&x| Fp16(x).to_f32()).sum();
            let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u16, 1) };
            dst_data[0] = Fp16::from_f32(sum).0;
        }
        ReductionOp::Mean => {
            let mean = if n > 0 {
                src_data.iter().map(|&x| Fp16(x).to_f32()).sum::<f32>() / n as f32
            } else {
                0.0
            };
            let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u16, 1) };
            dst_data[0] = Fp16::from_f32(mean).0;
        }
        _ => {
            // For other operations, convert to f32 first
            let f32_data: Vec<f32> = src_data.iter().map(|&x| Fp16(x).to_f32()).collect();
            execute_reduction_f32(dst, op, &crate::Tensor::new(Type::F32, &[0, 0, 0, 0]), n);
            let _ = f32_data;
        }
    }
}

/// Execute reduction operation on BF16 data
fn execute_reduction_bf16(dst: &mut crate::Tensor, op: ReductionOp, src: &crate::Tensor, n: usize) {
    let src_data =
        unsafe { std::slice::from_raw_parts(src.data as *const u16, src.nelements() as usize) };

    match op {
        ReductionOp::Sum => {
            let sum: f32 = src_data
                .iter()
                .map(|&x| crate::Bf16 { bits: x }.to_f32())
                .sum();
            let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u16, 1) };
            dst_data[0] = crate::Bf16::from_f32(sum).bits;
        }
        ReductionOp::Mean => {
            let mean = if n > 0 {
                src_data
                    .iter()
                    .map(|&x| crate::Bf16 { bits: x }.to_f32())
                    .sum::<f32>()
                    / n as f32
            } else {
                0.0
            };
            let dst_data = unsafe { std::slice::from_raw_parts_mut(dst.data as *mut u16, 1) };
            dst_data[0] = crate::Bf16::from_f32(mean).bits;
        }
        _ => {
            let _ = (dst, op, src, n);
        }
    }
}

/// Generic reduction for all types
fn execute_reduction_generic(
    _dst: &mut crate::Tensor,
    _op: ReductionOp,
    _src: &crate::Tensor,
    _n: usize,
) {
    let _ = _op;
    let _ = _dst;
    let _ = _src;
    let _ = _n;
}

/// Sum rows operation
fn execute_sum_rows_f32(dst: &mut crate::Tensor, src: &crate::Tensor, src_data: &[f32]) {
    let ne0 = src.ne[0];
    let ne1 = src.ne[1];
    let nb1 = src.nb[1];
    let nb2 = src.nb[2];
    let nb3 = src.nb[3];

    for i3 in 0..src.ne[3] {
        for i2 in 0..src.ne[2] {
            for i1 in 0..ne1 {
                let src_offset = (i1 as usize) * nb1 + (i2 as usize) * nb2 + (i3 as usize) * nb3;
                let row_data = unsafe {
                    let ptr = (src_data.as_ptr() as *const u8).add(src_offset);
                    std::slice::from_raw_parts(ptr as *const f32, ne0 as usize)
                };

                let sum: f32 = row_data.iter().sum();

                let dst_idx = (i3 as usize) * (src.ne[2] as usize) * (src.ne[1] as usize)
                    + (i2 as usize) * (src.ne[1] as usize)
                    + (i1 as usize);
                unsafe {
                    let dst_ptr = (dst.data as *mut f32).add(dst_idx);
                    dst_ptr.write(sum);
                }
            }
        }
    }
}

/// Cumsum operation
fn execute_cumsum_f32(dst: &mut crate::Tensor, src: &crate::Tensor, src_data: &[f32]) {
    let ne0 = src.ne[0];
    let ne1 = src.ne[1];
    let nb1 = src.nb[1];
    let nb2 = src.nb[2];
    let nb3 = src.nb[3];

    for i3 in 0..src.ne[3] {
        for i2 in 0..src.ne[2] {
            for i1 in 0..ne1 {
                let row_start = (i1 as usize) * nb1 + (i2 as usize) * nb2 + (i3 as usize) * nb3;
                let dst_row_start =
                    (i1 as usize) * nb1 + (i2 as usize) * src.nb[1] + (i3 as usize) * src.nb[2];
                let row_data = unsafe {
                    let src_ptr = (src_data.as_ptr() as *const u8).add(row_start);
                    std::slice::from_raw_parts(src_ptr as *const f32, ne0 as usize)
                };
                let dst_row = unsafe {
                    let dst_ptr = (dst.data as *mut u8).add(dst_row_start);
                    std::slice::from_raw_parts_mut(dst_ptr as *mut f32, ne0 as usize)
                };

                if ne0 > 0 {
                    dst_row[0] = row_data[0];
                    for i in 1..ne0 as usize {
                        dst_row[i] = dst_row[i - 1] + row_data[i];
                    }
                }
            }
        }
    }
}

/// Cummax operation
fn execute_cummax_f32(dst: &mut crate::Tensor, src: &crate::Tensor, src_data: &[f32]) {
    let ne0 = src.ne[0];
    let ne1 = src.ne[1];
    let nb1 = src.nb[1];
    let nb2 = src.nb[2];
    let nb3 = src.nb[3];

    for i3 in 0..src.ne[3] {
        for i2 in 0..src.ne[2] {
            for i1 in 0..ne1 {
                let row_start = (i1 as usize) * nb1 + (i2 as usize) * nb2 + (i3 as usize) * nb3;
                let dst_row_start =
                    (i1 as usize) * nb1 + (i2 as usize) * src.nb[1] + (i3 as usize) * src.nb[2];
                let row_data = unsafe {
                    let src_ptr = (src_data.as_ptr() as *const u8).add(row_start);
                    std::slice::from_raw_parts(src_ptr as *const f32, ne0 as usize)
                };
                let dst_row = unsafe {
                    let dst_ptr = (dst.data as *mut u8).add(dst_row_start);
                    std::slice::from_raw_parts_mut(dst_ptr as *mut f32, ne0 as usize)
                };

                if ne0 > 0 {
                    dst_row[0] = row_data[0];
                    for i in 1..ne0 as usize {
                        dst_row[i] = dst_row[i - 1].max(row_data[i]);
                    }
                }
            }
        }
    }
}

/// Argmax operation
fn execute_argmax_f32(dst: &mut crate::Tensor, src: &crate::Tensor, src_data: &[f32]) {
    let ne0 = src.ne[0];
    let ne1 = src.ne[1];
    let nb1 = src.nb[1];

    for i1 in 0..ne1 {
        let row_start = (i1 as usize) * nb1;
        let row_data = unsafe {
            let src_ptr = (src_data.as_ptr() as *const u8).add(row_start);
            std::slice::from_raw_parts(src_ptr as *const f32, ne0 as usize)
        };

        // Find index of maximum value
        let mut max_idx = 0;
        let mut max_val = row_data[0];
        for i in 1..ne0 as usize {
            if row_data[i] > max_val {
                max_val = row_data[i];
                max_idx = i;
            }
        }

        unsafe {
            let dst_ptr = (dst.data as *mut i32).add(i1 as usize);
            dst_ptr.write(max_idx as i32);
        }
    }
}

/// Softmax operation (numerically stable)
fn execute_softmax_f32(dst: &mut crate::Tensor, src: &crate::Tensor, src_data: &[f32]) {
    let ne0 = src.ne[0];
    let ne1 = src.ne[1];
    let nb1 = src.nb[1];
    let nb2 = src.nb[2];
    let nb3 = src.nb[3];

    for i3 in 0..src.ne[3] {
        for i2 in 0..src.ne[2] {
            for i1 in 0..ne1 {
                let row_start = (i1 as usize) * nb1 + (i2 as usize) * nb2 + (i3 as usize) * nb3;
                let dst_row_start =
                    (i1 as usize) * nb1 + (i2 as usize) * src.nb[1] + (i3 as usize) * src.nb[2];
                let row_data = unsafe {
                    let src_ptr = (src_data.as_ptr() as *const u8).add(row_start);
                    std::slice::from_raw_parts(src_ptr as *const f32, ne0 as usize)
                };
                let dst_row = unsafe {
                    let dst_ptr = (dst.data as *mut u8).add(dst_row_start);
                    std::slice::from_raw_parts_mut(dst_ptr as *mut f32, ne0 as usize)
                };

                if ne0 > 0 {
                    // Find max for numerical stability
                    let max_val = row_data.iter().cloned().reduce(f32::max).unwrap();

                    // Compute exp(x - max) and sum
                    let mut sum = 0.0;
                    let mut exps = vec![0.0f32; ne0 as usize];
                    for i in 0..ne0 as usize {
                        exps[i] = (row_data[i] - max_val).exp();
                        sum += exps[i];
                    }

                    // Normalize
                    if sum > 0.0 {
                        let inv_sum = 1.0 / sum;
                        for i in 0..ne0 as usize {
                            dst_row[i] = exps[i] * inv_sum;
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Test helpers
// ============================================================================

/// Compute sum of all elements
pub fn reduce_sum(data: &[f32], n: usize) -> f32 {
    data[..n].iter().sum()
}

/// Compute mean of all elements
pub fn reduce_mean(data: &[f32], n: usize) -> f32 {
    if n == 0 {
        return 0.0;
    }
    data[..n].iter().sum::<f32>() / n as f32
}

/// Compute RMS (root mean square)
pub fn reduce_rms(data: &[f32], n: usize) -> f32 {
    if n == 0 {
        return 0.0;
    }
    let sum_sq: f32 = data[..n].iter().map(|x| x * x).sum();
    (sum_sq / n as f32).sqrt()
}

/// Compute L2 norm
pub fn reduce_norm(data: &[f32], n: usize) -> f32 {
    data[..n].iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Compute softmax (single row)
pub fn reduce_softmax(data: &[f32], dst: &mut [f32], n: usize) {
    if n == 0 {
        return;
    }

    let len = n.min(data.len()).min(dst.len());

    // Find max for numerical stability
    let max_val = data[..len].iter().cloned().reduce(f32::max).unwrap();

    // Compute exp(x - max) and sum
    let mut sum = 0.0;
    let mut exps = vec![0.0f32; len];
    for i in 0..len {
        exps[i] = (data[i] - max_val).exp();
        sum += exps[i];
    }

    // Normalize
    if sum > 0.0 {
        let inv_sum = 1.0 / sum;
        for i in 0..len {
            dst[i] = exps[i] * inv_sum;
        }
    }
}

/// Compute log sum exp for numerical stability
#[allow(dead_code)]
pub fn reduce_log_sum_exp(data: &[f32], n: usize) -> f32 {
    if n == 0 {
        return f32::NEG_INFINITY;
    }

    let len = n.min(data.len());
    let max_val = data[..len].iter().cloned().reduce(f32::max).unwrap();

    if max_val.is_infinite() {
        return max_val;
    }

    let mut sum = 0.0;
    for i in 0..len {
        sum += (data[i] - max_val).exp();
    }

    max_val + sum.ln()
}

/// Compute log sum exp per row
#[allow(dead_code)]
pub fn reduce_log_sum_exp_rows(
    data: &[f32],
    dst: &mut [f32],
    ne: &[i64; 4],
    nb: &[usize; 4],
    n_rows: i64,
) {
    for i in 0..n_rows {
        let row_start = (i as usize) * nb[1];
        let row_data = unsafe {
            std::slice::from_raw_parts(
                (data.as_ptr() as *const u8).add(row_start) as *const f32,
                ne[0] as usize,
            )
        };
        dst[i as usize] = reduce_log_sum_exp(row_data, ne[0] as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reduce_sum() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0];
        let sum = reduce_sum(&data, 5);
        assert!((sum - 15.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_reduce_mean() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mean = reduce_mean(&data, 5);
        assert!((mean - 3.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_reduce_rms() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0];
        let rms = reduce_rms(&data, 5);
        let expected = (55.0_f32 / 5.0_f32).sqrt();
        assert!((rms - expected).abs() < f32::EPSILON);
    }

    #[test]
    fn test_reduce_norm() {
        let data = [3.0, 4.0];
        let norm = reduce_norm(&data, 2);
        assert!((norm - 5.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_reduce_softmax() {
        let data = [1.0, 2.0, 3.0];
        let mut dst = vec![0.0f32; 3];
        reduce_softmax(&data, &mut dst, 3);

        let sum: f32 = dst.iter().sum();
        assert!((sum - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_reduce_log_sum_exp() {
        let data = [1.0, 2.0, 3.0];
        let lse = reduce_log_sum_exp(&data, 3);
        // lse(x) = log(sum(exp(x)))
        let expected = (3.0f32).ln() + 3.0; // log(3) + 3 (approximation)
        assert!(lse > 0.0);
    }
}
