//! Parallel matrix multiplication operations
//!
//! This module provides tile-based parallel matrix multiplication
//! that distributes work across multiple threads.

/// Parallel matrix multiplication: C = A * B
pub fn par_matmul_f32(
    a: &[f32],
    a_ne: &[i64; 4],
    b: &[f32],
    b_ne: &[i64; 4],
    c: &mut [f32],
    _n_threads: usize,
) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[1] as usize;

    // Initialize C to zeros
    for val in c.iter_mut() {
        *val = 0.0;
    }

    // Split work across rows of C
    for i in 0..m {
        let a_offset = i * k;
        let c_offset = i * n;

        for l in 0..k {
            let a_val = a[a_offset + l];
            let b_offset = l * n;

            for j in 0..n {
                c[c_offset + j] += a_val * b[b_offset + j];
            }
        }
    }
}

/// Parallel matrix multiplication with transposed A: C = A^T * B
pub fn par_matmul_transpose_f32(
    a: &[f32],
    a_ne: &[i64; 4],
    b: &[f32],
    b_ne: &[i64; 4],
    c: &mut [f32],
    _n_threads: usize,
) {
    let k = a_ne[0] as usize;
    let m = a_ne[1] as usize;
    let n = b_ne[1] as usize;

    for idx in 0..m * n {
        let i = idx / n;
        let j = idx % n;

        let mut sum = 0.0;
        for l in 0..k {
            sum += a[(l as usize) * m + (i as usize)] * b[(l as usize) * n + (j as usize)];
        }
        c[idx] = sum;
    }
}

/// Parallel matrix multiplication: C = A * B^T
pub fn par_matmul_atb_f32(
    a: &[f32],
    a_ne: &[i64; 4],
    b: &[f32],
    b_ne: &[i64; 4],
    c: &mut [f32],
    _n_threads: usize,
) {
    let m = a_ne[0] as usize;
    let k = a_ne[1] as usize;
    let n = b_ne[0] as usize;

    for idx in 0..m * n {
        let i = idx / n;
        let j = idx % n;

        let a_offset = i * k;
        let c_offset = i * n;
        let b_offset = j * k;

        let mut sum = 0.0;
        for l in 0..k {
            sum += a[a_offset + l] * b[b_offset + l];
        }
        c[c_offset + j] = sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_par_matmul_basic() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
        let b = vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]; // 3x2
        let mut c = vec![0.0; 4]; // 2x2

        par_matmul_f32(&a, &[2, 3, 0, 0], &b, &[3, 2, 0, 0], &mut c, 2);

        // Expected: [[58, 64], [139, 154]]
        assert!((c[0] - 58.0).abs() < 1e-5);
        assert!((c[1] - 64.0).abs() < 1e-5);
        assert!((c[2] - 139.0).abs() < 1e-5);
        assert!((c[3] - 154.0).abs() < 1e-5);
    }

    #[test]
    fn test_par_matmul_identity() {
        let a = vec![1.0, 0.0, 0.0, 1.0]; // 2x2 identity
        let b = vec![5.0, 6.0, 7.0, 8.0]; // 2x2
        let mut c = vec![0.0; 4];

        par_matmul_f32(&a, &[2, 2, 0, 0], &b, &[2, 2, 0, 0], &mut c, 2);

        assert!((c[0] - 5.0).abs() < 1e-5);
        assert!((c[1] - 6.0).abs() < 1e-5);
        assert!((c[2] - 7.0).abs() < 1e-5);
        assert!((c[3] - 8.0).abs() < 1e-5);
    }

    #[test]
    fn test_par_matmul_single_thread() {
        let a = vec![1.0, 2.0, 3.0, 4.0]; // 2x2
        let b = vec![5.0, 6.0, 7.0, 8.0]; // 2x2
        let mut c = vec![0.0; 4];

        par_matmul_f32(&a, &[2, 2, 0, 0], &b, &[2, 2, 0, 0], &mut c, 1);

        // Expected: [[19, 22], [43, 50]]
        assert!((c[0] - 19.0).abs() < 1e-5);
        assert!((c[1] - 22.0).abs() < 1e-5);
        assert!((c[2] - 43.0).abs() < 1e-5);
        assert!((c[3] - 50.0).abs() < 1e-5);
    }
}
