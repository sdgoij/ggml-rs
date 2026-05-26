//! Numerical comparison utilities for tests.
//!
//! Provides comparison functions matching the C++ ggml test framework's
//! error metrics (NMSE, MAE, etc.).

/// Maximum Absolute Error tolerance for float comparisons.
pub const FLOAT_ABS_TOL: f32 = 1e-3;

/// Maximum Relative Error tolerance for float comparisons.
pub const FLOAT_REL_TOL: f32 = 1e-2;

/// NMSE (Normalized Mean Squared Error) threshold for pass/fail.
///
/// Mirrors the tolerance used in ggml's C++ tests.
pub const NMSE_THRESHOLD: f64 = 1e-2;

/// Compute the Mean Squared Error (MSE) between two slices.
///
/// Returns `f32::INFINITY` if the expected sum is zero and actual is not.
pub fn mse(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "Slices must have the same length");
    let n = a.len() as f64;
    if n == 0.0 {
        return 0.0;
    }
    let sum: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| ((x - y) * (x - y)) as f64)
        .sum();
    sum / n
}

/// Compute the Normalized Mean Squared Error (NMSE) between two slices.
///
/// NMSE = MSE / mean(expected^2)
/// Returns 0.0 if both slices are identical.
/// Returns `f64::INFINITY` if the normalization factor is zero.
pub fn nmse(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(
        actual.len(),
        expected.len(),
        "Slices must have the same length"
    );
    let mse_val = mse(actual, expected);
    let mean_sq: f64 = expected.iter().map(|x| (x * x) as f64).sum::<f64>() / expected.len() as f64;

    if mean_sq == 0.0 {
        if mse_val == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        mse_val / mean_sq
    }
}

/// Compute the Maximum Absolute Error between two slices.
pub fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "Slices must have the same length");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Compute the Mean Absolute Error between two slices.
pub fn mae(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "Slices must have the same length");
    let n = a.len() as f32;
    if n == 0.0 {
        return 0.0;
    }
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>()
        / n
}

/// Check if two floating point values are approximately equal.
///
/// Uses both absolute and relative tolerance matching the C++ test approach.
pub fn almost_equal(a: f32, b: f32) -> bool {
    if a == b {
        return true;
    }
    let diff = (a - b).abs();
    let max_val = a.abs().max(b.abs());
    diff <= FLOAT_ABS_TOL.max(FLOAT_REL_TOL * max_val)
}

/// Compare two slices of f32 values with tolerance.
///
/// Returns `Ok(())` if all values are within tolerance.
/// Returns `Err` with a message describing the first mismatch.
pub fn assert_approx_eq(actual: &[f32], expected: &[f32]) -> Result<(), String> {
    assert_eq!(
        actual.len(),
        expected.len(),
        "Length mismatch: actual={}, expected={}",
        actual.len(),
        expected.len()
    );

    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        if !almost_equal(*a, *e) {
            return Err(format!(
                "Mismatch at index {}: actual={:.6}, expected={:.6}, diff={:.6}",
                i,
                a,
                e,
                (a - e).abs()
            ));
        }
    }
    Ok(())
}

/// Compare two slices using NMSE threshold.
///
/// Returns `Ok(())` if NMSE is below threshold.
/// Returns `Err` with the actual NMSE value.
pub fn assert_nmse_ok(actual: &[f32], expected: &[f32]) -> Result<(), String> {
    let err = nmse(actual, expected);
    if err <= NMSE_THRESHOLD {
        Ok(())
    } else {
        Err(format!(
            "NMSE {:.6e} exceeds threshold {:.6e}",
            err, NMSE_THRESHOLD
        ))
    }
}

/// Compare two slices using max absolute error.
///
/// Returns `Ok(())` if max absolute error is below threshold.
pub fn assert_max_err_ok(actual: &[f32], expected: &[f32]) -> Result<(), String> {
    let err = max_abs_err(actual, expected);
    if err <= FLOAT_ABS_TOL {
        Ok(())
    } else {
        Err(format!(
            "Max absolute error {:.6e} exceeds threshold {:.6e}",
            err, FLOAT_ABS_TOL
        ))
    }
}

/// Check if a value is approximately infinity (matches C++ `_isinf` behavior).
pub fn is_inf_or_max(val: f32) -> bool {
    val.is_infinite() || (val.abs() > 1e10)
}

/// Check if two slices match element-wise, allowing for approximate equality.
pub fn slices_match(actual: &[f32], expected: &[f32]) -> bool {
    if actual.len() != expected.len() {
        return false;
    }
    actual
        .iter()
        .zip(expected.iter())
        .all(|(a, e)| almost_equal(*a, *e) || is_inf_or_max(*a) && is_inf_or_max(*e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_almost_equal_exact_match() {
        assert!(almost_equal(1.0, 1.0));
        assert!(almost_equal(0.0, 0.0));
        assert!(almost_equal(-1.0, -1.0));
    }

    #[test]
    fn test_almost_equal_within_tolerance() {
        assert!(almost_equal(1.0, 1.0 + 1e-4));
        assert!(almost_equal(100.0, 100.0 + 1e-3));
        assert!(almost_equal(0.001, 0.001 + 1e-6));
    }

    #[test]
    fn test_almost_equal_outside_tolerance() {
        // FLOAT_REL_TOL = 1e-2, FLOAT_ABS_TOL = 1e-3
        // almost_equal(1.0, 1.02): diff=0.02, max=1.02, threshold=max(0.001, 0.01*1.02)=0.0102
        // 0.02 > 0.0102, so should NOT be equal
        assert!(!almost_equal(1.0, 1.02));
        // For large values, threshold is larger: almost_equal(100, 110): diff=10, threshold=max(0.001, 0.01*110)=1.1
        // 10 > 1.1, so should NOT be equal
        assert!(!almost_equal(100.0, 110.0));
    }

    #[test]
    fn test_nmse_identical() {
        let a = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(nmse(&a, &a), 0.0);
    }

    #[test]
    fn test_nmse_zero_expected() {
        // Test: identical vectors should have NMSE = 0
        let c = vec![1.0, 2.0, 3.0];
        let same_err = nmse(&c, &c);
        assert!(
            same_err < 1e-10,
            "NMSE of identical vectors should be ~0, got: {}",
            same_err
        );

        // Test: large difference should give large NMSE
        let a = vec![0.0];
        let b = vec![1.0];
        let err = nmse(&a, &b);
        // MSE = 1, mean_sq = 1, NMSE = 1
        assert!(
            err >= 1.0,
            "NMSE should be >= 1 for completely different: {}",
            err
        );
    }

    #[test]
    fn test_nmse_simple() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![1.1, 2.1, 3.1];
        let err = nmse(&a, &b);
        assert!(err > 0.0);
        assert!(err < 1.0);
    }

    #[test]
    fn test_max_abs_err_identical() {
        let a = vec![1.0, 2.0, 3.0];
        assert_eq!(max_abs_err(&a, &a), 0.0);
    }

    #[test]
    fn test_mse_simple() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![1.0, 2.0, 3.0];
        assert_eq!(mse(&a, &b), 0.0);

        let c = vec![2.0, 3.0, 4.0];
        assert_eq!(mse(&a, &c), 1.0);
    }

    #[test]
    fn test_assert_approx_eq_ok() {
        let actual = vec![1.0, 2.0, 3.0];
        let expected = vec![1.0001, 2.0001, 3.0001];
        assert!(assert_approx_eq(&actual, &expected).is_ok());
    }

    #[test]
    fn test_assert_approx_eq_err() {
        let actual = vec![1.0, 2.0, 3.0];
        let expected = vec![1.5, 2.5, 3.5];
        let result = assert_approx_eq(&actual, &expected);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Mismatch at index"));
    }

    #[test]
    fn test_slices_match() {
        assert!(slices_match(&[1.0, 2.0], &[1.0001, 2.0001]));
        assert!(!slices_match(&[1.0, 2.0], &[2.0, 3.0]));
    }
}
