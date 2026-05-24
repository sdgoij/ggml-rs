//! Loss functions for machine learning

pub mod cross_entropy;
pub mod mean_squared_error;

pub use cross_entropy::*;
pub use mean_squared_error::*;

// ============================================================================
// Common loss utilities
// ============================================================================

/// Compute softmax with numerical stability
pub fn compute_softmax_stable(logits: &[f32], output: &mut [f32]) {
    let n = logits.len();
    if n == 0 {
        return;
    }

    // Find max for numerical stability
    let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    // Compute exp(x - max) and sum
    let mut sum = 0.0;
    let mut exps = vec![0.0f32; n];
    for i in 0..n {
        exps[i] = (logits[i] - max_val).exp();
        sum += exps[i];
    }

    // Normalize
    if sum > 0.0 {
        let inv_sum = 1.0 / sum;
        for i in 0..n {
            output[i] = exps[i] * inv_sum;
        }
    }
}

/// Compute log of sum of exp (log-sum-exp)
pub fn log_sum_exp(values: &[f32]) -> f32 {
    let n = values.len();
    if n == 0 {
        return f32::NEG_INFINITY;
    }

    let max_val = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    if max_val.is_infinite() {
        return max_val;
    }

    let mut sum = 0.0;
    for &v in values {
        sum += (v - max_val).exp();
    }

    max_val + sum.ln()
}

/// Compute log of sum of exp per class
pub fn log_sum_exp_per_class(
    logits: &[f32],
    n_classes: usize,
    n_samples: usize,
    output: &mut [f32],
) {
    for i in 0..n_samples {
        let start = i * n_classes;
        let end = start + n_classes;
        output[i] = log_sum_exp(&logits[start..end]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_softmax() {
        let logits = [1.0, 2.0, 3.0];
        let mut output = vec![0.0f32; 3];
        compute_softmax_stable(&logits, &mut output);

        let sum: f32 = output.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "Softmax should sum to 1");
    }

    #[test]
    fn test_log_sum_exp() {
        let values = [1.0, 2.0, 3.0];
        let lse = log_sum_exp(&values);

        // log_sum_exp should be >= max
        assert!(lse >= 3.0);
        // log_sum_exp should be <= max + log(n)
        assert!(lse <= 3.0 + (3.0).ln());
    }

    #[test]
    fn test_log_sum_exp_single() {
        let values = [5.0];
        let lse = log_sum_exp(&values);

        assert!((lse - 5.0).abs() < 1e-5);
    }

    #[test]
    fn test_log_sum_exp_empty() {
        let values: [f32; 0] = [];
        let lse = log_sum_exp(&values);

        assert!(lse.is_infinite() && lse.is_sign_negative());
    }
}
