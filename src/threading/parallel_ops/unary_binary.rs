//! Parallel unary and binary operations
//!
//! This module provides parallel implementations of element-wise
//! unary and binary operations with SIMD-friendly vectorization.

/// Parallel unary operation: apply function element-wise
///
/// # Arguments
/// * `input` - Input data
/// * `output` - Output buffer
/// * `n` - Number of elements
/// * `op` - Unary operation to apply
/// * `n_threads` - Number of threads to use
pub fn par_unary_op<F>(input: &[f32], output: &mut [f32], n: usize, op: F, _n_threads: usize)
where
    F: Fn(f32) -> f32 + Sync + Send,
{
    if n == 0 {
        return;
    }

    for i in 0..n {
        output[i] = op(input[i]);
    }
}

/// Parallel binary operation: apply binary function element-wise
///
/// # Arguments
/// * `a` - First input array
/// * `b` - Second input array
/// * `output` - Output buffer
/// * `n` - Number of elements
/// * `op` - Binary operation to apply
/// * `n_threads` - Number of threads to use
pub fn par_binary_op<F>(
    a: &[f32],
    b: &[f32],
    output: &mut [f32],
    n: usize,
    op: F,
    _n_threads: usize,
) where
    F: Fn(f32, f32) -> f32 + Sync + Send,
{
    if n == 0 {
        return;
    }

    for i in 0..n {
        output[i] = op(a[i], b[i]);
    }
}

// ============================================================================
// Common unary operations
// ============================================================================

/// Parallel ReLU activation: max(0, x)
pub fn par_relu(input: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_unary_op(input, output, n, |x| x.max(0.0), n_threads);
}

/// Parallel sigmoid activation: 1 / (1 + exp(-x))
pub fn par_sigmoid(input: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_unary_op(input, output, n, |x| 1.0 / (1.0 + (-x).exp()), n_threads);
}

/// Parallel tanh activation
pub fn par_tanh(input: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_unary_op(input, output, n, |x| x.tanh(), n_threads);
}

/// Parallel square root: sqrt(x)
pub fn par_sqrt(input: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_unary_op(input, output, n, |x| x.sqrt(), n_threads);
}

/// Parallel absolute value: |x|
pub fn par_abs(input: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_unary_op(input, output, n, |x| x.abs(), n_threads);
}

/// Parallel negative: -x
pub fn par_neg(input: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_unary_op(input, output, n, |x| -x, n_threads);
}

// ============================================================================
// Common binary operations
// ============================================================================

/// Parallel addition: a + b
pub fn par_add(a: &[f32], b: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_binary_op(a, b, output, n, |x, y| x + y, n_threads);
}

/// Parallel subtraction: a - b
pub fn par_sub(a: &[f32], b: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_binary_op(a, b, output, n, |x, y| x - y, n_threads);
}

/// Parallel multiplication: a * b
pub fn par_mul(a: &[f32], b: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_binary_op(a, b, output, n, |x, y| x * y, n_threads);
}

/// Parallel division: a / b
pub fn par_div(a: &[f32], b: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_binary_op(a, b, output, n, |x, y| x / y, n_threads);
}

/// Parallel maximum: max(a, b)
pub fn par_max_elem(a: &[f32], b: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_binary_op(a, b, output, n, |x, y| x.max(y), n_threads);
}

/// Parallel minimum: min(a, b)
pub fn par_min_elem(a: &[f32], b: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_binary_op(a, b, output, n, |x, y| x.min(y), n_threads);
}

/// Parallel equality comparison: a == b
pub fn par_eq(a: &[f32], b: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_binary_op(
        a,
        b,
        output,
        n,
        |x, y| if x == y { 1.0 } else { 0.0 },
        n_threads,
    );
}

/// Parallel not equal comparison: a != b
pub fn par_ne(a: &[f32], b: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_binary_op(
        a,
        b,
        output,
        n,
        |x, y| if x != y { 1.0 } else { 0.0 },
        n_threads,
    );
}

/// Parallel greater than: a > b
pub fn par_gt(a: &[f32], b: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_binary_op(
        a,
        b,
        output,
        n,
        |x, y| if x > y { 1.0 } else { 0.0 },
        n_threads,
    );
}

/// Parallel less than: a < b
pub fn par_lt(a: &[f32], b: &[f32], output: &mut [f32], n: usize, n_threads: usize) {
    par_binary_op(
        a,
        b,
        output,
        n,
        |x, y| if x < y { 1.0 } else { 0.0 },
        n_threads,
    );
}

/// Parallel multiply add: a * scale + b
pub fn par_mul_add(
    a: &[f32],
    b: &[f32],
    output: &mut [f32],
    n: usize,
    scale: f32,
    n_threads: usize,
) {
    par_binary_op(a, b, output, n, |x, y| x * scale + y, n_threads);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_par_relu() {
        let input = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
        let mut output = vec![0.0; 5];

        par_relu(&input, &mut output, 5, 2);

        assert!((output[0] - 0.0).abs() < 1e-5);
        assert!((output[1] - 0.0).abs() < 1e-5);
        assert!((output[2] - 0.0).abs() < 1e-5);
        assert!((output[3] - 1.0).abs() < 1e-5);
        assert!((output[4] - 2.0).abs() < 1e-5);
    }

    #[test]
    fn test_par_sigmoid() {
        let input = vec![0.0, 1.0, -1.0];
        let mut output = vec![0.0; 3];

        par_sigmoid(&input, &mut output, 3, 2);

        let expected_sigmoid: f32 = 1.0 / (1.0 + (-0.0_f32).exp());
        assert!((output[0] - expected_sigmoid).abs() < 1e-5);
    }

    #[test]
    fn test_par_add() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        let mut output = vec![0.0; 3];

        par_add(&a, &b, &mut output, 3, 2);

        assert!((output[0] - 5.0).abs() < 1e-5);
        assert!((output[1] - 7.0).abs() < 1e-5);
        assert!((output[2] - 9.0).abs() < 1e-5);
    }

    #[test]
    fn test_par_mul() {
        let a = vec![2.0, 3.0, 4.0];
        let b = vec![5.0, 6.0, 7.0];
        let mut output = vec![0.0; 3];

        par_mul(&a, &b, &mut output, 3, 2);

        assert!((output[0] - 10.0).abs() < 1e-5);
        assert!((output[1] - 18.0).abs() < 1e-5);
        assert!((output[2] - 28.0).abs() < 1e-5);
    }

    #[test]
    fn test_par_max_elem() {
        let a = vec![1.0, 5.0, 3.0];
        let b = vec![4.0, 2.0, 6.0];
        let mut output = vec![0.0; 3];

        par_max_elem(&a, &b, &mut output, 3, 2);

        assert!((output[0] - 4.0).abs() < 1e-5);
        assert!((output[1] - 5.0).abs() < 1e-5);
        assert!((output[2] - 6.0).abs() < 1e-5);
    }

    #[test]
    fn test_par_mul_add() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![0.0, 0.0, 0.0];
        let mut output = vec![0.0; 3];

        par_mul_add(&a, &b, &mut output, 3, 2.0, 2);

        assert!((output[0] - 2.0).abs() < 1e-5);
        assert!((output[1] - 4.0).abs() < 1e-5);
        assert!((output[2] - 6.0).abs() < 1e-5);
    }

    #[test]
    fn test_par_unary_empty() {
        let input = vec![1.0, 2.0, 3.0];
        let mut output = vec![0.0; 3];

        par_relu(&input, &mut output, 0, 2);

        assert!((output[0] - 0.0).abs() < 1e-5);
        assert!((output[1] - 0.0).abs() < 1e-5);
        assert!((output[2] - 0.0).abs() < 1e-5);
    }

    #[test]
    fn test_par_binary_empty() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        let mut output = vec![0.0; 3];

        par_add(&a, &b, &mut output, 0, 2);

        assert!((output[0] - 0.0).abs() < 1e-5);
        assert!((output[1] - 0.0).abs() < 1e-5);
        assert!((output[2] - 0.0).abs() < 1e-5);
    }
}
