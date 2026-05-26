//! Optimizer result state tracking
//!
//! Mirrors `struct ggml_opt_result` from the C implementation.
//! Tracks the state of the optimizer across forward/backward passes.

/// Result state for the optimizer.
///
/// This struct tracks the results of optimization passes:
/// - `ndata`: Number of data points processed
/// - `loss`: Current/average loss value
/// - `loss_unc`: Loss uncertainty (standard deviation)
/// - `nan_flag`: Set to true if a NaN was detected
/// - `backprop_na`: Set to true if backpropagation failed
///
/// This mirrors `struct ggml_opt_result` from `ggml.c`:
/// ```cpp
/// struct ggml_opt_result {
///     int ndata;
///     float loss;
///     float loss_unc;
///     bool nan_flag;
///     bool backprop_na;
/// };
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct OptResult {
    /// Number of data points processed so far
    pub ndata: i64,

    /// Current loss value
    pub loss: f32,

    /// Loss uncertainty (standard deviation of loss values)
    pub loss_unc: f32,

    /// True if a NaN value was detected during computation
    pub nan_flag: bool,

    /// True if backpropagation was not available for the current step
    pub backprop_na: bool,
}

impl OptResult {
    /// Create a new OptResult with all fields zeroed/false
    pub fn new() -> Self {
        Self::default()
    }

    /// Reset all fields to their initial values
    pub fn reset(&mut self) {
        self.ndata = 0;
        self.loss = 0.0;
        self.loss_unc = 0.0;
        self.nan_flag = false;
        self.backprop_na = false;
    }

    /// Set the NaN flag and reset ndata
    pub fn set_nan_flag(&mut self, value: bool) {
        self.nan_flag = value;
        if value {
            self.ndata = 0;
        }
    }

    /// Increment the data point counter
    ///
    /// Called after each `opt_eval` to track how many data points
    /// have been processed in the current optimization session.
    pub fn increment_ndata(&mut self) {
        self.ndata += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_opt_result_default() {
        let result = OptResult::default();
        assert_eq!(result.ndata, 0);
        assert_eq!(result.loss, 0.0);
        assert_eq!(result.loss_unc, 0.0);
        assert!(!result.nan_flag);
        assert!(!result.backprop_na);
    }

    #[test]
    fn test_opt_result_reset() {
        let mut result = OptResult::default();

        // Modify all fields
        result.ndata = 42;
        result.loss = 3.14;
        result.loss_unc = 2.71;
        result.nan_flag = true;
        result.backprop_na = true;

        // Reset
        result.reset();

        // Verify all fields are reset
        assert_eq!(result.ndata, 0);
        assert_eq!(result.loss, 0.0);
        assert_eq!(result.loss_unc, 0.0);
        assert!(!result.nan_flag);
        assert!(!result.backprop_na);
    }

    #[test]
    fn test_opt_result_nan_flag() {
        let mut result = OptResult::default();

        assert!(!result.nan_flag);

        result.set_nan_flag(true);
        assert!(result.nan_flag);
        assert_eq!(
            result.ndata, 0,
            "ndata should reset to 0 when nan_flag is set"
        );

        result.set_nan_flag(false);
        assert!(!result.nan_flag);
        // ndata stays at 0 after clearing nan_flag
    }

    #[test]
    fn test_opt_result_increment_ndata() {
        let mut result = OptResult::default();

        assert_eq!(result.ndata, 0);
        result.increment_ndata();
        assert_eq!(result.ndata, 1);
        result.increment_ndata();
        assert_eq!(result.ndata, 2);
        result.increment_ndata();
        assert_eq!(result.ndata, 3);
    }

    #[test]
    fn test_opt_result_new() {
        let result = OptResult::new();
        let default = OptResult::default();

        assert_eq!(result.ndata, default.ndata);
        assert_eq!(result.loss, default.loss);
        assert_eq!(result.loss_unc, default.loss_unc);
        assert_eq!(result.nan_flag, default.nan_flag);
        assert_eq!(result.backprop_na, default.backprop_na);
    }
}
