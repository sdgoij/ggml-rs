//! Compute operations for executing computation graphs

use crate::graph::{Graph, GraphPlan};
use crate::tensor::Tensor;
use crate::types::*;
use crate::Status;

/// Compute a graph
///
/// Executes the computation graph and stores results in the output tensors.
#[allow(dead_code)]
pub fn graph_compute(_graph: &mut Graph, _plan: &mut GraphPlan) -> Status {
    // TODO: Implement graph computation
    Status::Success
}

/// Compute a single tensor operation
pub fn compute(_tensor: &Tensor, _plan: &mut GraphPlan, _op: Op) -> Status {
    // TODO: Implement tensor computation
    Status::Success
}

/// Get the operation name for logging
pub fn op_name(op: Op) -> &'static str {
    op.name()
}

/// Get the tensor descriptor for logging
pub fn op_desc(_tensor: &Tensor) -> String {
    format!("{:?} {:?}", _tensor.op, _tensor.ne)
}

/// Check if a tensor is allocated
pub fn is_allocated(_tensor: &Tensor) -> bool {
    !_tensor.data.is_null()
}

/// Reset tensor grad
pub fn reset_grad(_tensor: &mut Tensor) {
    // TODO: Reset gradient
}

/// Get the max device count
pub fn max_devices() -> usize {
    1 // Default to 1 device (CPU)
}

// ============================================================================
// CPU-specific operations
// ============================================================================

/// Check SSE3 support
pub fn cpu_has_sse3() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("sse3")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Check SSSE3 support
pub fn cpu_has_ssse3() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("ssse3")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Check AVX support
pub fn cpu_has_avx() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Check AVX2 support
pub fn cpu_has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Check FMA support
pub fn cpu_has_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Check AVX512 support
pub fn cpu_has_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Check BMI2 support
pub fn cpu_has_bmi2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Check F16C support
pub fn cpu_has_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Check NEON support (ARM)
pub fn cpu_has_neon() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Check ARM dot product support
pub fn cpu_has_dotprod() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Get the number of CPU threads
pub fn get_n_threads() -> usize {
    num_cpus::get()
}

// ============================================================================
// From / to float conversion
// ============================================================================

/// Convert float array to F32
pub fn fp32_to_fp32(src: &[f32], dst: &mut [f32], n: usize) {
    let len = n.min(src.len()).min(dst.len());
    dst[..len].copy_from_slice(&src[..len]);
}

/// Convert float array to F16
pub fn fp32_to_fp16(src: &[f32], dst: &mut [u16], n: usize) {
    let len = n.min(src.len());
    for i in 0..len {
        dst[i] = crate::Fp16::from_f32(src[i]).0;
    }
}

/// Convert F16 array to F32
pub fn fp16_to_fp32(src: &[u16], dst: &mut [f32], n: usize) {
    let len = n.min(src.len()).min(dst.len());
    for i in 0..len {
        dst[i] = crate::Fp16(src[i]).to_f32();
    }
}

/// Convert float array to BF16
pub fn fp32_to_bf16(src: &[f32], dst: &mut [u16], n: usize) {
    let len = n.min(src.len());
    for i in 0..len {
        dst[i] = crate::Bf16::from_f32(src[i]).bits;
    }
}

/// Convert BF16 array to F32
pub fn bf16_to_fp32(src: &[u16], dst: &mut [f32], n: usize) {
    let len = n.min(src.len()).min(dst.len());
    for i in 0..len {
        dst[i] = crate::Bf16 { bits: src[i] }.to_f32();
    }
}

/// Convert float to int32
pub fn fp32_to_i32(src: &[f32], dst: &mut [i32], n: usize) {
    let len = n.min(src.len()).min(dst.len());
    for i in 0..len {
        dst[i] = src[i] as i32;
    }
}

/// Convert int32 to float
pub fn i32_to_fp32(src: &[i32], dst: &mut [f32], n: usize) {
    let len = n.min(src.len()).min(dst.len());
    for i in 0..len {
        dst[i] = src[i] as f32;
    }
}

// ============================================================================
// Vector operations (simplified implementations)
// ============================================================================

/// Vector dot product
pub fn vec_dot_f32_f16(x: &[f32], y: &[crate::Fp16], n: usize) -> f32 {
    let len = n.min(x.len()).min(y.len());
    x[..len]
        .iter()
        .zip(y[..len].iter())
        .map(|(a, b)| a * b.to_f32())
        .sum()
}

/// Vector add
pub fn vec_add(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    let len = n.min(a.len()).min(b.len()).min(out.len());
    for i in 0..len {
        out[i] = a[i] + b[i];
    }
}

/// Vector sub
pub fn vec_sub(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    let len = n.min(a.len()).min(b.len()).min(out.len());
    for i in 0..len {
        out[i] = a[i] - b[i];
    }
}

/// Vector mul
pub fn vec_mul(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    let len = n.min(a.len()).min(b.len()).min(out.len());
    for i in 0..len {
        out[i] = a[i] * b[i];
    }
}

/// Vector div
pub fn vec_div(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    let len = n.min(a.len()).min(b.len()).min(out.len());
    for i in 0..len {
        out[i] = a[i] / b[i];
    }
}

/// Vector scale
pub fn vec_scale(a: &[f32], s: f32, out: &mut [f32], n: usize) {
    let len = n.min(a.len()).min(out.len());
    for i in 0..len {
        out[i] = a[i] * s;
    }
}

/// Vector sum
pub fn vec_sum(a: &[f32], n: usize) -> f32 {
    let len = n.min(a.len());
    a[..len].iter().sum()
}

/// Vector set
pub fn vec_set(a: &mut [f32], v: f32, n: usize) {
    let len = n.min(a.len());
    for i in 0..len {
        a[i] = v;
    }
}

/// Vector norm
pub fn vec_norm(a: &[f32], n: usize) -> f32 {
    let len = n.min(a.len());
    a[..len].iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Vector abs
pub fn vec_abs(a: &[f32], out: &mut [f32], n: usize) {
    let len = n.min(a.len()).min(out.len());
    for i in 0..len {
        out[i] = a[i].abs();
    }
}

/// Vector sgn
pub fn vec_sgn(a: &[f32], out: &mut [i8], n: usize) {
    let len = n.min(a.len()).min(out.len());
    for i in 0..len {
        out[i] = if a[i] > 0.0 {
            1
        } else if a[i] < 0.0 {
            -1
        } else {
            0
        };
    }
}

/// Vector neg
pub fn vec_neg(a: &[f32], out: &mut [f32], n: usize) {
    let len = n.min(a.len()).min(out.len());
    for i in 0..len {
        out[i] = -a[i];
    }
}

// ============================================================================
// Matrix multiplication
// ============================================================================

/// Matrix multiplication: C = A * B
///
/// For matrix A (MxK) and B (KxN), computes C (MxN)
/// where C[i,j] = sum_k(A[i,k] * B[k,j])
pub fn matmul(
    a: &[f32],
    a_ne: &[i64; 4],
    _a_nb: &[usize; 4],
    b: &[f32],
    b_ne: &[i64; 4],
    _b_nb: &[usize; 4],
    c: &mut [f32],
    _c_ne: &[i64; 4],
) {
    let m = a_ne[0];
    let k = a_ne[1];
    let n = b_ne[1];

    // Iterate over output matrix
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for l in 0..k {
                let a_idx = (i as usize) * (k as usize) + (l as usize);
                let b_idx = (l as usize) * (n as usize) + (j as usize);
                sum += a[a_idx] * b[b_idx];
            }
            c[(i as usize) * (n as usize) + (j as usize)] = sum;
        }
    }
}

/// Matrix multiplication with transposition: C = A^T * B
pub fn matmul_transpose(a: &[f32], a_ne: &[i64; 4], b: &[f32], b_ne: &[i64; 4], c: &mut [f32]) {
    let k = a_ne[0];
    let m = a_ne[1];
    let n = b_ne[1];

    // C = A^T * B means C[j,i] = sum_l(A[l,j] * B[l,i])
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for l in 0..k {
                sum += a[(l as usize) * (m as usize) + (i as usize)]
                    * b[(l as usize) * (n as usize) + (j as usize)];
            }
            c[(j as usize) * (m as usize) + (i as usize)] = sum;
        }
    }
}

/// Matrix multiplication for batches: C[i] = A[i] * B[i]
pub fn matmul_batch(a: &[f32], b: &[f32], c: &mut [f32], m: i64, k: i64, n: i64, batch: usize) {
    let _a_row_size = k;
    let _b_col_size = n;
    let a_size = m * k;
    let b_size = k * n;
    let c_size = m * n;

    for b_idx in 0..batch {
        let a_start = b_idx * a_size as usize;
        let b_start = b_idx * b_size as usize;
        let c_start = b_idx * c_size as usize;

        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for l in 0..k {
                    sum += a[a_start + (i as usize) * (k as usize) + (l as usize)]
                        * b[b_start + (l as usize) * (n as usize) + (j as usize)];
                }
                c[c_start + (i as usize) * (n as usize) + (j as usize)] = sum;
            }
        }
    }
}

// ============================================================================
// Softmax implementation
// ============================================================================

/// Compute softmax along a specific axis
#[allow(dead_code)]
pub fn softmax_axis(data: &[f32], result: &mut [f32], ne: &[i64; 4], _nb: &[usize; 4], axis: i32) {
    let n_dims = ne.iter().position(|&n| n == 0).unwrap_or(4);
    let _total_elems: i64 = ne[..n_dims].iter().product();

    match axis {
        0 => {
            // Softmax along dimension 0
            let ne0 = ne[0];
            let rest: i64 = ne[1..n_dims].iter().product();
            for group in 0..rest {
                let base = group * ne0;
                let mut max_val = f32::NEG_INFINITY;
                for i in 0..ne0 {
                    max_val = max_val.max(data[base as usize + i as usize]);
                }
                let mut sum = 0.0;
                for i in 0..ne0 {
                    let exp_val = (data[base as usize + i as usize] - max_val).exp();
                    result[base as usize + i as usize] = exp_val;
                    sum += exp_val;
                }
                if sum > 0.0 {
                    let inv_sum = 1.0 / sum;
                    for i in 0..ne0 {
                        result[base as usize + i as usize] *= inv_sum;
                    }
                }
            }
        }
        _ => {
            // Generic softmax along other axes
            let mut dim_size = 1i64;
            for i in (axis as usize + 1)..n_dims {
                dim_size *= ne[i];
            }
            let stride = dim_size;

            let n_groups: i64 = ne[..axis as usize].iter().product();
            for g in 0..n_groups {
                let base = g * stride;
                let mut max_val = f32::NEG_INFINITY;
                for i in 0..dim_size {
                    max_val = max_val.max(data[base as usize + i as usize]);
                }
                let mut sum = 0.0;
                for i in 0..dim_size {
                    let exp_val = (data[base as usize + i as usize] - max_val).exp();
                    result[base as usize + i as usize] = exp_val;
                    sum += exp_val;
                }
                if sum > 0.0 {
                    let inv_sum = 1.0 / sum;
                    for i in 0..dim_size {
                        result[base as usize + i as usize] *= inv_sum;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vec_add() {
        let a = [1.0, 2.0, 3.0];
        let b = [4.0, 5.0, 6.0];
        let mut out = [0.0; 3];

        vec_add(&a, &b, &mut out, 3);

        assert!((out[0] - 5.0).abs() < f32::EPSILON);
        assert!((out[1] - 7.0).abs() < f32::EPSILON);
        assert!((out[2] - 9.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_vec_mul() {
        let a = [2.0, 3.0, 4.0];
        let b = [5.0, 6.0, 7.0];
        let mut out = [0.0; 3];

        vec_mul(&a, &b, &mut out, 3);

        assert!((out[0] - 10.0).abs() < f32::EPSILON);
        assert!((out[1] - 18.0).abs() < f32::EPSILON);
        assert!((out[2] - 28.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_vec_sum() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let sum = vec_sum(&a, 4);
        assert!((sum - 10.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_vec_scale() {
        let a = [1.0, 2.0, 3.0];
        let mut out = [0.0; 3];

        vec_scale(&a, 2.0, &mut out, 3);

        assert!((out[0] - 2.0).abs() < f32::EPSILON);
        assert!((out[1] - 4.0).abs() < f32::EPSILON);
        assert!((out[2] - 6.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_fp16_roundtrip() {
        let values = [0.0f32, 1.0, -1.0, 0.5, 2.0, 100.0];
        let mut f16_buf = vec![0u16; values.len()];
        let mut f32_buf = vec![0.0f32; values.len()];

        fp32_to_fp16(&values, &mut f16_buf, values.len());
        fp16_to_fp32(&f16_buf, &mut f32_buf, values.len());

        for (a, b) in values.iter().zip(f32_buf.iter()) {
            assert!(
                (a - b).abs() < 0.1,
                "fp16 roundtrip failed: {} -> {} -> {}",
                a,
                f16_buf[0],
                b
            );
        }
    }

    #[test]
    fn test_bf16_roundtrip() {
        let values = [0.0f32, 1.0, -1.0, 0.5, 2.0];
        let mut bf16_buf = vec![0u16; values.len()];
        let mut f32_buf = vec![0.0f32; values.len()];

        fp32_to_bf16(&values, &mut bf16_buf, values.len());
        bf16_to_fp32(&bf16_buf, &mut f32_buf, values.len());

        for (a, b) in values.iter().zip(f32_buf.iter()) {
            assert!(
                (a - b).abs() < 0.01,
                "bf16 roundtrip failed: {} -> {} -> {}",
                a,
                bf16_buf[0],
                b
            );
        }
    }
}
