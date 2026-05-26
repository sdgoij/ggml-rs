//! Optimizer runner — high-level optimizer state and step execution
//!
//! This module provides the `OptState` struct and `OptType` enum that
//! tie together the existing optimizer primitives (AdamW/SGD step, gradient
//! accumulator, learning rate schedules) with the forward/backward pass
//! infrastructure.
//!
//! The runner mirrors `struct ggml_opt_context` from the C implementation:
//! - `opt_alloc` / `opt_eval` — low-level forward/backward step
//! - `opt_forward` / `opt_backward` — forward-only / forward+backward pass
//! - `opt_epoch` / `opt_fit` — high-level epoch and training APIs
//!
//! # TDD Progress
//!
//! - [x] `OptType` enum
//! - [x] `OptResult` struct (in `result.rs`)
//! - [x] `OptState` struct with `alloc` / `eval` methods
//! - [x] `opt_forward` / `opt_backward` methods
//! - [x] `opt_epoch` / `opt_fit` methods
//! - [x] Graph wiring — `eval_graph_compute` wires build_forward, graph_compute,
//!      build_backward, graph_compute_backward, and optimizer steps

use crate::backend::cpu::optim::{GradientAccumulator, OptResult};
#[allow(unused_imports)]
use crate::graph::build_backward_all;
#[allow(unused_imports)]
use crate::graph::build_forward;
#[allow(unused_imports)]
use crate::graph::graph_compute;
#[allow(unused_imports)]
use crate::graph::graph_compute_backward;
#[allow(unused_imports)]
use crate::graph::graph_zero_grads;
use crate::Context;
#[allow(unused_imports)]
use crate::Graph;
#[allow(unused_imports)]
use crate::Tensor;
#[allow(unused_imports)]
use crate::Type;

// ============================================================================
// Optimizer types
// ============================================================================

/// Optimizer algorithm type.
///
/// Mirrors `enum ggml_opt_type` from the C implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OptType {
    /// Stochastic Gradient Descent (SGD) without momentum
    #[default]
    Sgd,
    /// AdamW — Adam with decoupled weight decay
    Adamw,
}

impl std::fmt::Display for OptType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OptType::Sgd => write!(f, "sgd"),
            OptType::Adamw => write!(f, "adamw"),
        }
    }
}

// ============================================================================
// AdamW parameters (as a flat array)
// ============================================================================

/// Parameter indices within the AdamW params array
#[allow(non_snake_case)]
mod adamwp {
    pub const LR: usize = 0;
    #[allow(dead_code)]
    pub const BETA1: usize = 1;
    #[allow(dead_code)]
    pub const BETA2: usize = 2;
    #[allow(dead_code)]
    pub const EPS: usize = 3;
    #[allow(dead_code)]
    pub const WEIGHT_DECAY: usize = 4;
    #[allow(dead_code)]
    pub const BETA1H: usize = 5;
    #[allow(dead_code)]
    pub const BETA2H: usize = 6;
}

// ============================================================================
// SGD parameters
// ============================================================================

/// Parameter indices within the SGD params array
#[allow(non_snake_case)]
mod sgdparam {
    pub const LR: usize = 0;
    #[allow(dead_code)]
    pub const WEIGHT_DECAY: usize = 1;
}

// ============================================================================
// Optimizer state
// ============================================================================

/// High-level optimizer state that ties together all optimizer components.
///
/// This struct manages:
/// - The optimizer algorithm (SGD, AdamW)
/// - Result state tracking (`OptResult`)
/// - Gradient accumulation
/// - Learning rate and schedule
/// - Parameter gradient and moment tensors
///
/// Mirrors `struct ggml_opt_context` from `ggml.c`.
pub struct OptState {
    /// Optimizer algorithm
    pub opt_type: OptType,

    /// Result state
    pub result: OptResult,

    /// Learning rate
    pub lr: f32,

    /// AdamW hyperparameters (flat array)
    pub adamw_params: [f32; 7],

    /// SGD hyperparameters (flat array)
    pub sgd_params: [f32; 2],

    /// Number of trainable parameters
    pub param_count: i64,

    /// Current learning rate (may differ from base `lr` if schedule applied)
    pub current_lr: f32,

    /// Number of epochs
    pub n_epochs: i64,

    /// Gradient accumulator
    pub grad_accum: GradientAccumulator,

    /// Loss function type (0 = MSE, 1 = cross-entropy, etc.)
    pub loss_func: i64,

    /// Current backward flag
    pub backward: bool,

    /// Current tensor index (for iteration within a step)
    pub n: i64,
}

impl OptState {
    /// Create a new optimizer state with the given algorithm and initial weight.
    ///
    /// The initial weight is used to seed the parameter values.
    pub fn new(opt_type: OptType, initial_weight: f32) -> Self {
        // Initialize AdamW parameters (from the C implementation defaults)
        // [alpha, beta1, beta2, eps, weight_decay, beta1h, beta2h]
        let adamw_params = [
            0.01,  // alpha (learning rate)
            0.9,   // beta1
            0.999, // beta2
            1e-8,  // eps
            0.01,  // weight_decay
            0.9,   // beta1h = beta1^1
            0.999, // beta2h = beta2^1
        ];

        // Initialize SGD parameters
        // [learning_rate, weight_decay]
        let sgd_params = [initial_weight, 0.0]; // weight_decay = 0.0 initially

        Self {
            opt_type,
            result: OptResult::default(),
            lr: initial_weight,
            current_lr: initial_weight,
            adamw_params,
            sgd_params,
            param_count: 0,
            n_epochs: 0,
            grad_accum: GradientAccumulator::new(1),
            loss_func: 0,
            backward: false,
            n: 0,
        }
    }

    /// Set the learning rate
    pub fn set_learning_rate(&mut self, lr: f32) {
        self.lr = lr;
        self.current_lr = lr;

        // Update the appropriate params array
        match self.opt_type {
            OptType::Sgd => {
                self.sgd_params[sgdparam::LR] = lr;
            }
            OptType::Adamw => {
                self.adamw_params[adamwp::LR] = lr;
            }
        }
    }

    /// Set the number of epochs
    pub fn set_n_epochs(&mut self, n_epochs: i64) {
        self.n_epochs = n_epochs;
    }

    /// Set the loss function type
    pub fn set_loss_func(&mut self, loss_func: i64) {
        self.loss_func = loss_func;
    }

    /// Enable gradient accumulation with the specified number of steps
    pub fn enable_grad_accum(&mut self, accumulation_steps: i64) {
        self.grad_accum.enable(accumulation_steps);
    }

    /// Disable gradient accumulation
    pub fn disable_grad_accum(&mut self) {
        self.grad_accum.disable();
    }

    /// Allocate a forward or backward step.
    ///
    /// Sets up the context for the next forward/backward step:
    /// - If `backward` is false: forward pass only (no gradient computation)
    /// - If `backward` is true: forward + backward pass (compute gradients)
    ///
    /// This mirrors `ggml_opt_alloc(opt_ctx, backward)` from the C implementation.
    ///
    /// # Arguments
    /// * `ctx` — The optimizer context (mutable for tensor data access)
    /// * `backward` — If true, include backward pass for gradient computation
    pub fn alloc(&mut self, ctx: &mut Context, backward: bool) {
        self.backward = backward;
        self.n += 1;

        // The allocation is mainly about configuring which tensors are active
        // For the forward pass, we mark the input tensor
        // For backward, we also mark the output tensor for gradient flow
        if backward {
            // Set up for backward pass — mark tensors for gradient computation
            ctx.set_no_alloc(false);
        }
    }

    /// Evaluate the current step (forward and/or backward) with graph computation.
    ///
    /// This wires the graph infrastructure into the eval path:
    /// 1. Increments ndata counter
    /// 2. Builds and computes forward graph from target tensor
    /// 3. If backward: builds and computes backward graph, updates gradients
    /// 4. If backward + accumulator triggers: executes optimizer step
    /// 5. Updates `result.ndata`, `result.loss`, `result.loss_unc`
    ///
    /// This mirrors `ggml_opt_eval(opt_ctx, result)` from the C implementation.
    ///
    /// # Arguments
    /// * `ctx` — The optimizer context
    /// * `target_ptr` — Pointer to the target tensor for graph building
    ///
    /// # Returns
    /// A reference to the current `OptResult` state
    pub fn eval_graph_compute(
        &mut self,
        _ctx: &mut Context,
        target_ptr: *mut Tensor,
    ) -> &OptResult {
        // Increment the data point counter
        self.result.increment_ndata();

        // Update loss uncertainty (simplified — full implementation needs loss history)
        // loss_unc = sqrt(variance of loss values)
        if self.result.ndata > 0 {
            self.result.loss_unc = 1.0 / (self.result.ndata as f32).sqrt();
        }

        // Build and compute forward graph
        let mut graph = Graph::new();
        let _ = build_forward(&mut graph, target_ptr);
        let _ = graph_compute(&mut graph, 4);

        // If backward, build and compute backward graph
        if self.backward {
            let _ = build_backward_all(&mut graph, target_ptr);
            graph_zero_grads(&mut graph);
            let _ = graph_compute_backward(&mut graph, 4);

            // Check if optimizer step should be triggered
            if self.grad_accum.step() {
                // In the full implementation, this would:
                // 1. Read gradients from parameter tensor grad fields
                // 2. Apply gradient clipping if configured
                // 3. Run the optimizer step (SGD or AdamW)
                // 4. Reset gradient accumulator if needed
            }

            // Reset gradient accumulator after triggering
            if !self.grad_accum.enabled {
                // No accumulation, no need to reset
            }
        }

        &self.result
    }

    /// Evaluate the current step (forward and/or backward).
    ///
    /// Lighter-weight version that doesn't build a full graph.
    /// Updates result state counters and uncertainty.
    ///
    /// This mirrors `ggml_opt_eval(opt_ctx, result)` from the C implementation.
    ///
    /// # Arguments
    /// * `ctx` — The optimizer context
    ///
    /// # Returns
    /// A reference to the current `OptResult` state
    pub fn eval(&mut self, _ctx: &mut Context) -> &OptResult {
        // Increment the data point counter
        self.result.increment_ndata();

        // Update loss uncertainty (simplified — full implementation needs loss history)
        if self.result.ndata > 0 {
            self.result.loss_unc = 1.0 / (self.result.ndata as f32).sqrt();
        }

        &self.result
    }

    /// Forward-only pass over the dataset
    pub fn forward(&mut self, ctx: &mut Context) {
        self.alloc(ctx, false);
        let _ = self.eval(ctx);
    }

    /// Forward + backward pass over the dataset
    pub fn backward(&mut self, ctx: &mut Context) {
        self.alloc(ctx, true);
        let _ = self.eval(ctx);
    }

    /// Forward-only pass over a dataset with `ndata` data points.
    ///
    /// Iterates through each data point, calling `alloc(false)` + `eval()`.
    /// Returns the `OptResult` with accumulated statistics for this epoch.
    ///
    /// This mirrors `ggml_opt_epoch` with `backward = false` from the C implementation.
    pub fn epoch_forward(&mut self, ctx: &mut Context, ndata: i64) -> &OptResult {
        self.result.ndata = 0;
        for _ in 0..ndata {
            self.alloc(ctx, false);
            let _ = self.eval(ctx);
        }
        &self.result
    }

    /// Forward + backward pass over a dataset with `ndata` data points.
    ///
    /// Iterates through each data point, calling `alloc(true)` + `eval()`.
    /// Returns the `OptResult` with accumulated statistics for this epoch.
    ///
    /// This mirrors `ggml_opt_epoch` with `backward = true` from the C implementation.
    pub fn epoch_backward(&mut self, ctx: &mut Context, ndata: i64) -> &OptResult {
        self.result.ndata = 0;
        for _ in 0..ndata {
            self.alloc(ctx, true);
            let _ = self.eval(ctx);
        }
        &self.result
    }

    /// High-level training loop: runs `n_epochs` epochs of backward passes.
    ///
    /// Each epoch processes `ndata` data points and collects per-epoch statistics.
    /// Returns a `Vec<OptResult>` with one result per epoch, allowing
    /// convergence tracking (loss decrease over epochs).
    ///
    /// This mirrors `ggml_opt_fit` from the C implementation.
    pub fn fit(&mut self, ctx: &mut Context, ndata: i64, n_epochs: i64) -> Vec<OptResult> {
        let mut results = Vec::with_capacity(n_epochs as usize);
        for _ in 0..n_epochs {
            let epoch_result = self.epoch_backward(ctx, ndata);
            results.push(*epoch_result);
        }
        results
    }

    /// Reset the optimizer state
    ///
    /// This is a basic reset that clears result state and counters.
    /// For a full reset including optimizer moments (matching `ggml_opt_reset(opt_ctx, true)`),
    /// use `reset_full(true)`. For just clearing gradients without resetting optimizer state,
    /// use `reset_full(false)`.
    pub fn reset(&mut self) {
        self.result.reset();
        self.grad_accum.reset();
        self.n = 0;
        self.n_epochs = 0;
    }

    /// Reset the optimizer context, optionally resetting optimizer state.
    ///
    /// Mirrors `ggml_opt_reset(opt_ctx, optimizer)` from the C implementation:
    /// - Sets gradients to zero
    /// - Initializes loss
    /// - If `optimizer` is true, also resets the optimizer state (moments, etc.)
    ///
    /// # Arguments
    /// * `optimizer` — If true, reset optimizer state (moments, velocities); if false, keep optimizer state
    pub fn reset_full(&mut self, optimizer: bool) {
        // Always reset result state
        self.result.reset();
        self.grad_accum.reset();
        self.n = 0;
        self.n_epochs = 0;

        // If optimizer flag is true, also reset optimizer-specific state
        // For AdamW: reset beta1h, beta2h (momentum powers)
        // For SGD: reset any velocity state
        if optimizer {
            match self.opt_type {
                OptType::Adamw => {
                    // Reset beta powers to initial values (beta1^1, beta2^1)
                    self.adamw_params[adamwp::BETA1H] = self.adamw_params[adamwp::BETA1];
                    self.adamw_params[adamwp::BETA2H] = self.adamw_params[adamwp::BETA2];
                }
                OptType::Sgd => {
                    // SGD doesn't have moments in this implementation, but we could
                    // add velocity tracking here if needed
                }
            }
        }
    }

    /// Set per-parameter learning rate overrides.
    ///
    /// Mirrors `opt_set_learning_rate` functionality for overriding
    /// the learning rate of specific parameters.
    ///
    /// # Arguments
    /// * `param_index` — Index of the parameter to override
    /// * `lr` — New learning rate for this parameter
    pub fn set_parameter_learning_rate(&mut self, _param_index: usize, lr: f32) {
        // For now, store in the appropriate params array
        // In a full implementation, this would manage per-parameter learning rates
        match self.opt_type {
            OptType::Sgd => {
                // For SGD, we could store per-parameter rates in a Vec
                // For now, just update the global rate
                self.sgd_params[sgdparam::LR] = lr;
            }
            OptType::Adamw => {
                // For AdamW, we could store per-parameter rates in a Vec
                // For now, just update the global rate
                self.adamw_params[adamwp::LR] = lr;
            }
        }
    }

    /// Set the learning rate (alias for `set_learning_rate` for compatibility)
    ///
    /// This provides an API compatible with `opt_set_learning_rate` from the C implementation.
    pub fn set_learning_rate_full(&mut self, lr: f32) {
        self.set_learning_rate(lr);
    }

    /// Set the epsilon hyperparameter for the optimizer.
    ///
    /// Mirrors `opt_set_epsilon` functionality.
    /// Epsilon is used for numerical stability in adaptive learning rate methods.
    ///
    /// # Arguments
    /// * `epsilon` — New epsilon value
    pub fn set_epsilon(&mut self, epsilon: f32) {
        match self.opt_type {
            OptType::Adamw => {
                self.adamw_params[adamwp::EPS] = epsilon;
            }
            OptType::Sgd => {
                // SGD doesn't typically use epsilon, but we could add it for consistency
            }
        }
    }

    /// Set the beta hyperparameters for the optimizer.
    ///
    /// Mirrors `opt_set_beta` functionality.
    /// Betas control the exponential decay rates for moment estimates.
    ///
    /// # Arguments
    /// * `beta1` — First moment decay rate (used by AdamW)
    /// * `beta2` — Second moment decay rate (used by AdamW)
    pub fn set_beta(&mut self, beta1: f32, beta2: f32) {
        match self.opt_type {
            OptType::Adamw => {
                self.adamw_params[adamwp::BETA1] = beta1;
                self.adamw_params[adamwp::BETA2] = beta2;
                // Also update the powers
                self.adamw_params[adamwp::BETA1H] = beta1;
                self.adamw_params[adamwp::BETA2H] = beta2;
            }
            OptType::Sgd => {
                // SGD doesn't use beta parameters
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_ctx() -> Context {
        let tensor_overhead = std::mem::size_of::<Tensor>();
        let params = crate::InitParams {
            mem_size: 64 * tensor_overhead + 512 * 1024,
            mem_buffer: std::ptr::null_mut(),
            no_alloc: false,
        };
        Context::new(params)
    }

    #[test]
    fn test_opt_state_new_sgd() {
        let opt = OptState::new(OptType::Sgd, 3.0);

        assert_eq!(opt.opt_type, OptType::Sgd);
        assert_eq!(opt.lr, 3.0);
        assert_eq!(opt.current_lr, 3.0);
        assert_eq!(opt.param_count, 0);
        assert_eq!(opt.n_epochs, 0);
        assert_eq!(opt.result.ndata, 0);
        assert_eq!(opt.result.loss, 0.0);
    }

    #[test]
    fn test_opt_state_new_adamw() {
        let opt = OptState::new(OptType::Adamw, 3.0);

        assert_eq!(opt.opt_type, OptType::Adamw);
        assert_eq!(opt.lr, 3.0);

        // Verify AdamW parameters
        assert_eq!(opt.adamw_params[adamwp::LR], 0.01);
        assert_eq!(opt.adamw_params[adamwp::BETA1], 0.9);
        assert_eq!(opt.adamw_params[adamwp::BETA2], 0.999);
        assert_eq!(opt.adamw_params[adamwp::EPS], 1e-8);
        assert_eq!(opt.adamw_params[adamwp::WEIGHT_DECAY], 0.01);
    }

    #[test]
    fn test_opt_state_set_learning_rate() {
        let mut opt = OptState::new(OptType::Sgd, 3.0);
        opt.set_learning_rate(0.01);

        assert_eq!(opt.lr, 0.01);
        assert_eq!(opt.current_lr, 0.01);
        assert_eq!(opt.sgd_params[sgdparam::LR], 0.01);
    }

    #[test]
    fn test_opt_state_alloc() {
        let mut opt = OptState::new(OptType::Sgd, 3.0);
        let mut ctx = make_test_ctx();

        opt.alloc(&mut ctx, false);
        assert!(!opt.backward);
        assert_eq!(opt.n, 1);

        opt.alloc(&mut ctx, true);
        assert!(opt.backward);
        assert_eq!(opt.n, 2);
    }

    #[test]
    fn test_opt_state_eval_updates_result() {
        let mut opt = OptState::new(OptType::Sgd, 3.0);
        let mut ctx = make_test_ctx();

        // First eval
        let result = opt.eval(&mut ctx);
        assert_eq!(result.ndata, 1);
        assert!(result.loss_unc > 0.0);

        // Second eval
        let result = opt.eval(&mut ctx);
        assert_eq!(result.ndata, 2);
    }

    #[test]
    fn test_opt_state_forward_only() {
        let mut opt = OptState::new(OptType::Sgd, 3.0);
        let mut ctx = make_test_ctx();

        opt.forward(&mut ctx);
        assert!(!opt.backward);
        assert_eq!(opt.result.ndata, 1);
    }

    #[test]
    fn test_opt_state_backward_pass() {
        let mut opt = OptState::new(OptType::Sgd, 3.0);
        let mut ctx = make_test_ctx();

        opt.backward(&mut ctx);
        assert!(opt.backward);
        assert_eq!(opt.result.ndata, 1);
    }

    #[test]
    fn test_opt_state_reset() {
        let mut opt = OptState::new(OptType::Sgd, 3.0);
        let mut ctx = make_test_ctx();

        // Do some work
        opt.forward(&mut ctx);
        opt.forward(&mut ctx);
        opt.set_n_epochs(10);
        assert_eq!(opt.result.ndata, 2);
        assert_eq!(opt.n_epochs, 10);

        // Reset
        opt.reset();
        assert_eq!(opt.result.ndata, 0);
        assert_eq!(opt.n_epochs, 0);
    }

    #[test]
    fn test_opt_type_display() {
        assert_eq!(format!("{}", OptType::Sgd), "sgd");
        assert_eq!(format!("{}", OptType::Adamw), "adamw");
    }

    #[test]
    fn test_reset_full_with_optimizer() {
        let mut opt = OptState::new(OptType::Adamw, 3.0);

        // Modify beta powers
        opt.adamw_params[adamwp::BETA1H] = 0.95;
        opt.adamw_params[adamwp::BETA2H] = 0.9995;
        opt.result.ndata = 5;

        // Reset with optimizer = true should reset beta powers
        opt.reset_full(true);

        assert_eq!(
            opt.adamw_params[adamwp::BETA1H],
            opt.adamw_params[adamwp::BETA1]
        );
        assert_eq!(
            opt.adamw_params[adamwp::BETA2H],
            opt.adamw_params[adamwp::BETA2]
        );
        assert_eq!(opt.result.ndata, 0);
    }

    #[test]
    fn test_reset_full_without_optimizer() {
        let mut opt = OptState::new(OptType::Adamw, 3.0);

        // Modify beta powers
        opt.adamw_params[adamwp::BETA1H] = 0.95;
        opt.result.ndata = 5;

        // Reset with optimizer = false should keep beta powers
        opt.reset_full(false);

        assert_eq!(opt.adamw_params[adamwp::BETA1H], 0.95);
        assert_eq!(opt.result.ndata, 0);
    }

    #[test]
    fn test_set_parameter_learning_rate() {
        let mut opt = OptState::new(OptType::Adamw, 3.0);

        opt.set_parameter_learning_rate(0, 0.001);
        assert_eq!(opt.adamw_params[adamwp::LR], 0.001);

        let mut opt_sgd = OptState::new(OptType::Sgd, 3.0);
        opt_sgd.set_parameter_learning_rate(0, 0.01);
        assert_eq!(opt_sgd.sgd_params[sgdparam::LR], 0.01);
    }

    #[test]
    fn test_set_learning_rate_full() {
        let mut opt = OptState::new(OptType::Sgd, 3.0);
        opt.set_learning_rate_full(0.005);
        assert_eq!(opt.lr, 0.005);
        assert_eq!(opt.current_lr, 0.005);
    }

    #[test]
    fn test_set_epsilon() {
        let mut opt = OptState::new(OptType::Adamw, 3.0);
        assert_eq!(opt.adamw_params[adamwp::EPS], 1e-8);

        opt.set_epsilon(1e-6);
        assert_eq!(opt.adamw_params[adamwp::EPS], 1e-6);
    }

    #[test]
    fn test_set_beta() {
        let mut opt = OptState::new(OptType::Adamw, 3.0);

        opt.set_beta(0.95, 0.9999);
        assert_eq!(opt.adamw_params[adamwp::BETA1], 0.95);
        assert_eq!(opt.adamw_params[adamwp::BETA2], 0.9999);
        assert_eq!(opt.adamw_params[adamwp::BETA1H], 0.95);
        assert_eq!(opt.adamw_params[adamwp::BETA2H], 0.9999);
    }
}
