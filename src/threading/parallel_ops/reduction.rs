//! Parallel reduction operations
//!
//! This module provides parallel implementations of common reduction
//! operations like sum, mean, min, max, and argmax.

use rayon::prelude::*;

/// Parallel sum of an array
pub fn par_sum(data: &[f32], n: usize, _n_threads: usize) -> f32 {
    if n == 0 {
        return 0.0;
    }

    (0..n).into_par_iter().map(|i| data[i]).sum()
}

/// Parallel mean of an array
pub fn par_mean(data: &[f32], n: usize, n_threads: usize) -> f32 {
    if n == 0 {
        return 0.0;
    }

    par_sum(data, n, n_threads) / n as f32
}

/// Parallel minimum value in an array
pub fn par_min(data: &[f32], n: usize, _n_threads: usize) -> f32 {
    if n == 0 {
        return f32::MAX;
    }

    (0..n)
        .into_par_iter()
        .map(|i| data[i])
        .fold(|| f32::MAX, |acc, x| x.min(acc))
        .reduce(|| f32::MAX, |a, b| a.min(b))
}

/// Parallel maximum value in an array
pub fn par_max(data: &[f32], n: usize, _n_threads: usize) -> f32 {
    if n == 0 {
        return f32::MIN;
    }

    (0..n)
        .into_par_iter()
        .map(|i| data[i])
        .fold(|| f32::MIN, |acc, x| x.max(acc))
        .reduce(|| f32::MIN, |a, b| a.max(b))
}

/// Parallel argmax - find index of maximum value
pub fn par_argmax(data: &[f32], n: usize, _n_threads: usize) -> usize {
    if n == 0 {
        return 0;
    }

    (0..n)
        .into_par_iter()
        .map(|i| (data[i], i))
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Less))
        .map(|(_, i)| i)
        .unwrap_or(0)
}

/// Parallel softmax computation
pub fn par_softmax(data: &[f32], n: usize, c: &mut [f32], n_threads: usize) {
    if n == 0 {
        return;
    }

    // Find max for numerical stability
    let max_val = par_max(data, n, n_threads);

    // Compute exp(x - max)
    let exp_data: Vec<f32> = data.iter().map(|x| (x - max_val).exp()).collect();

    // Sum of exp values
    let sum = par_sum(&exp_data, n, n_threads);

    // Normalize
    if sum > 0.0 {
        for i in 0..n {
            c[i] = exp_data[i] / sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_par_sum() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let sum = par_sum(&data, 5, 2);
        assert!((sum - 15.0).abs() < 1e-5);
    }

    #[test]
    fn test_par_sum_empty() {
        let data = vec![1.0, 2.0, 3.0];
        let sum = par_sum(&data, 0, 2);
        assert!((sum - 0.0).abs() < 1e-5);
    }

    #[test]
    fn test_par_mean() {
        let data = vec![2.0, 4.0, 6.0, 8.0];
        let mean = par_mean(&data, 4, 2);
        assert!((mean - 5.0).abs() < 1e-5);
    }

    #[test]
    fn test_par_min() {
        let data = vec![3.0, 1.0, 4.0, 1.5, 9.0];
        let min = par_min(&data, 5, 2);
        assert!((min - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_par_max() {
        let data = vec![3.0, 1.0, 4.0, 1.5, 9.0];
        let max = par_max(&data, 5, 2);
        assert!((max - 9.0).abs() < 1e-5);
    }

    #[test]
    fn test_par_argmax() {
        let data = vec![3.0, 1.0, 4.0, 1.5, 9.0];
        let idx = par_argmax(&data, 5, 2);
        assert_eq!(idx, 4);
    }

    #[test]
    fn test_par_softmax() {
        let data = vec![1.0, 2.0, 3.0];
        let mut c = vec![0.0; 3];

        par_softmax(&data, 3, &mut c, 2);

        // Sum should be approximately 1.0
        let sum: f32 = c.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);

        // Values should be in (0, 1)
        for &val in &c {
            assert!(val > 0.0 && val < 1.0);
        }
    }

    #[test]
    fn test_par_reduction_single_thread() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];

        assert!((par_sum(&data, 5, 1) - 15.0).abs() < 1e-5);
        assert!((par_mean(&data, 5, 1) - 3.0).abs() < 1e-5);
        assert!((par_min(&data, 5, 1) - 1.0).abs() < 1e-5);
        assert!((par_max(&data, 5, 1) - 5.0).abs() < 1e-5);
        assert_eq!(par_argmax(&data, 5, 1), 4);
    }
}
