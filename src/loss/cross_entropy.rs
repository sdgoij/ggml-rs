//! Cross-entropy loss functions

/// Compute cross-entropy loss for a single sample
pub fn cross_entropy_loss(logits: &[f32], target: usize) -> f32 {
    let n = logits.len();
    if n == 0 || target >= n {
        return f32::INFINITY;
    }

    // Find max for numerical stability
    let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    // Compute log-sum-exp
    let mut sum = 0.0;
    for &logit in logits {
        sum += (logit - max_val).exp();
    }
    let lse = max_val + sum.ln();

    // Cross-entropy = lse - logit[target]
    lse - logits[target]
}

/// Compute cross-entropy loss for multiple samples
pub fn cross_entropy_loss_batch(logits: &[f32], targets: &[usize], n_classes: usize) -> f32 {
    let n_samples = targets.len();
    if n_samples == 0 {
        return 0.0;
    }

    let mut total_loss = 0.0;
    for i in 0..n_samples {
        let start = i * n_classes;
        let end = start + n_classes;
        total_loss += cross_entropy_loss(&logits[start..end], targets[i]);
    }

    total_loss / n_samples as f32
}

/// Compute gradient of cross-entropy loss with respect to logits
pub fn cross_entropy_gradient(logits: &[f32], target: usize, output: &mut [f32]) {
    let n = logits.len();
    if n == 0 || target >= n {
        return;
    }

    // Compute softmax
    let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    let mut exps = vec![0.0f32; n];
    for i in 0..n {
        exps[i] = (logits[i] - max_val).exp();
        sum += exps[i];
    }
    let inv_sum = 1.0 / sum;

    // Gradient = softmax - one_hot[target]
    for i in 0..n {
        output[i] = exps[i] * inv_sum - if i == target { 1.0 } else { 0.0 };
    }
}

/// Softmax cross-entropy loss with gradient computation
pub fn softmax_cross_entropy(
    logits: &[f32],
    target: usize,
    probs: Option<&mut [f32]>,
    gradient: Option<&mut [f32]>,
) -> f32 {
    let n = logits.len();
    if n == 0 {
        return f32::INFINITY;
    }

    // Compute softmax if requested
    if let Some(probs) = probs {
        let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        let mut exps = vec![0.0f32; n];
        for i in 0..n {
            exps[i] = (logits[i] - max_val).exp();
            sum += exps[i];
        }
        let inv_sum = 1.0 / sum;
        for i in 0..n {
            probs[i] = exps[i] * inv_sum;
        }
    }

    // Compute gradient if requested
    if let Some(gradient) = gradient {
        cross_entropy_gradient(logits, target, gradient);
    }

    // Return loss
    cross_entropy_loss(logits, target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cross_entropy_single() {
        // One-hot like logits (class 2 has highest logit)
        let logits = [0.0, 0.0, 10.0];
        let loss = cross_entropy_loss(&logits, 2);

        // Loss should be small when correct class has high logit
        assert!(loss < 1.0, "Loss should be small: {loss}");
    }

    #[test]
    fn test_cross_entropy_wrong_class() {
        let logits = [10.0, 0.0, 0.0];
        let loss = cross_entropy_loss(&logits, 2);

        // Loss should be large when correct class has low logit
        assert!(loss > 5.0, "Loss should be large: {loss}");
    }

    #[test]
    fn test_cross_entropy_uniform() {
        let logits = [1.0, 1.0, 1.0];
        let loss = cross_entropy_loss(&logits, 1);

        // For uniform logits, loss should be log(n)
        let expected = (3.0).ln();
        assert!(
            (loss - expected).abs() < 1e-5,
            "Loss = {loss}, expected = {expected}"
        );
    }

    #[test]
    fn test_cross_entropy_gradient() {
        let logits = [1.0, 2.0, 3.0];
        let mut gradient = vec![0.0f32; 3];
        cross_entropy_gradient(&logits, 2, &mut gradient);

        // Gradient should sum to 0
        let sum: f32 = gradient.iter().sum();
        assert!((sum).abs() < 1e-5, "Gradient should sum to 0: {sum}");
    }

    #[test]
    fn test_softmax_cross_entropy() {
        let logits = [1.0, 2.0, 3.0];
        let mut probs = vec![0.0f32; 3];
        let mut gradient = vec![0.0f32; 3];

        let loss = softmax_cross_entropy(&logits, 2, Some(&mut probs), Some(&mut gradient));

        // Loss should be positive
        assert!(loss > 0.0);

        // Probs should sum to 1
        let prob_sum: f32 = probs.iter().sum();
        assert!((prob_sum - 1.0).abs() < 1e-5);
    }
}
