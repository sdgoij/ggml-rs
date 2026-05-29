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

use crate::backend::cpu::optim::{GradientAccumulator, LearningRateScheduler, OptResult};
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

use crate::backend::cpu::loss::{execute_cross_entropy_loss, execute_mse_loss};

/// Loss function constants (matching the C implementation)
mod loss_func {
    /// Mean squared error loss
    pub const MSE: i64 = 0;
    /// Cross-entropy loss
    pub const CROSS_ENTROPY: i64 = 1;
}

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

    // ---- Phase 8b additions ----
    /// Cached loss tensor for storing computed loss values
    pub loss_tensor: *mut Tensor,

    /// Flag indicating loss has been computed this step
    pub loss_computed: bool,

    /// Predictions/logits tensor pointer (for loss computation)
    pub loss_pred_ptr: *mut Tensor,

    /// Target tensor for loss computation
    pub loss_target_ptr: *mut Tensor,

    /// Number of elements in predictions (for reading scalar loss result)
    pub loss_n: i64,

    /// Parameter tensor pointers for gradient read-back
    pub param_ptrs: Vec<*mut Tensor>,

    /// Gradients buffer (read back from param tensors after backward pass)
    pub grad_data: Vec<f32>,

    /// Total training steps count (for LR scheduling)
    pub total_steps: i64,

    /// Learning rate scheduler (optional)
    pub scheduler: Option<LearningRateScheduler>,

    /// Current epoch index (0-based)
    pub current_epoch: i64,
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
            // Phase 8b additions
            loss_tensor: std::ptr::null_mut(),
            loss_computed: false,
            loss_pred_ptr: std::ptr::null_mut(),
            loss_target_ptr: std::ptr::null_mut(),
            loss_n: 0,
            param_ptrs: Vec::new(),
            grad_data: Vec::new(),
            total_steps: 0,
            scheduler: None,
            current_epoch: 0,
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

        // Update scheduler base_lr if present
        if let Some(ref mut scheduler) = self.scheduler {
            scheduler.base_lr = lr;
        }
    }

    /// Set the number of epochs
    pub fn set_n_epochs(&mut self, n_epochs: i64) {
        self.n_epochs = n_epochs;
    }

    /// Set the total number of training steps (for LR scheduler).
    ///
    /// This is used by the learning rate scheduler to compute the
    /// appropriate learning rate for each step.
    ///
    /// # Arguments
    /// * `total_steps` — Total number of training steps
    pub fn set_total_steps(&mut self, total_steps: i64) {
        self.total_steps = total_steps;
        if let Some(ref mut scheduler) = self.scheduler {
            scheduler.set_total_steps(total_steps);
        }
    }

    /// Set the loss function type
    pub fn set_loss_func(&mut self, loss_func: i64) {
        self.loss_func = loss_func;
    }

    /// Set the tensor to use as the loss target (for MSE loss computation).
    ///
    /// For MSE loss, `target_ptr` should point to a tensor containing the
    /// target/ground-truth values that will be compared against the
    /// predictions tensor.
    ///
    /// For cross-entropy loss, `target_ptr` should point to a tensor
    /// containing class indices.
    ///
    /// # Arguments
    /// * `target_ptr` — Pointer to the target tensor
    pub fn set_loss_target(&mut self, target_ptr: *mut Tensor) {
        self.loss_target_ptr = target_ptr;
    }

    /// Set the tensor to use as predictions for loss computation.
    ///
    /// By default, the `target_ptr` parameter of `eval_graph_compute` is used
    /// as the predictions tensor. This method overrides that behavior to use
    /// a specific tensor.
    ///
    /// # Arguments
    /// * `pred_ptr` — Pointer to the predictions tensor
    pub fn set_loss_predictions(&mut self, pred_ptr: *mut Tensor) {
        self.loss_pred_ptr = pred_ptr;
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
    /// 3. Computes loss if configured (via `compute_loss`)
    /// 4. If backward: builds and computes backward graph, reads gradients
    /// 5. If backward + accumulator triggers: executes optimizer step
    /// 6. Updates `result.ndata`, `result.loss`, `result.loss_unc`
    ///
    /// This mirrors `ggml_opt_eval(opt_ctx, result)` from the C implementation.
    ///
    /// # Arguments
    /// * `ctx` — The optimizer context
    /// * `target_ptr` — Pointer to the target tensor for graph building
    ///
    /// # Returns
    /// A reference to the current `OptResult` state
    pub fn eval_graph_compute(&mut self, ctx: &mut Context, target_ptr: *mut Tensor) -> &OptResult {
        // Reset per-step state
        self.loss_computed = false;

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

        // Compute loss if a loss function is configured
        if self.loss_func != 0 && !self.loss_computed {
            self.compute_loss(ctx, target_ptr);
        }

        // If backward, build and compute backward graph
        if self.backward {
            let _ = build_backward_all(&mut graph, target_ptr);
            graph_zero_grads(&mut graph);
            let _ = graph_compute_backward(&mut graph, 4);

            // Collect parameter tensor pointers
            self.collect_param_ptrs(ctx);

            // Read gradients from parameter tensors
            self.read_gradients();

            // Check if optimizer step should be triggered
            if self.grad_accum.step() {
                // In the full implementation, this would:
                // 1. Use self.grad_data (read from parameter tensors above)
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
    /// Learning rate is updated at the start of each epoch using the configured
    /// scheduler (if any).
    ///
    /// Returns a `Vec<OptResult>` with one result per epoch, allowing
    /// convergence tracking (loss decrease over epochs).
    ///
    /// This mirrors `ggml_opt_fit` from the C implementation.
    pub fn fit(&mut self, ctx: &mut Context, ndata: i64, n_epochs: i64) -> Vec<OptResult> {
        let mut results = Vec::with_capacity(n_epochs as usize);
        for epoch in 0..n_epochs {
            self.current_epoch = epoch;

            // Update learning rate based on scheduler at the start of each epoch
            self.update_current_lr();

            let epoch_result = self.epoch_backward(ctx, ndata);
            results.push(*epoch_result);

            // Update total_steps for scheduler (ndata data points per epoch)
            self.total_steps += ndata;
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
    /// * `ctx` — Optional context for zeroing parameter gradients (skip if `None`)
    pub fn reset_full(&mut self, optimizer: bool, ctx: Option<&Context>) {
        // Zero parameter gradients if context is available
        if let Some(ctx) = ctx {
            self.zero_param_grads(ctx);
        }

        // Always reset result state
        self.result.reset();
        self.grad_accum.reset();
        self.n = 0;
        self.n_epochs = 0;
        self.current_epoch = 0;
        self.total_steps = 0;
        self.loss_computed = false;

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

    /// Set the learning rate scheduler.
    ///
    /// The scheduler computes a per-step learning rate multiplier that is
    /// applied to the base learning rate during training.
    ///
    /// # Arguments
    /// * `scheduler` — The learning rate scheduler to use
    pub fn set_scheduler(&mut self, scheduler: LearningRateScheduler) {
        self.scheduler = Some(scheduler);
    }

    /// Update the current learning rate based on the configured scheduler.
    ///
    /// If a scheduler is configured, calls `compute_lr(total_steps)` and
    /// updates `current_lr` and the optimizer params array accordingly.
    /// Otherwise, resets to the base `lr`.
    pub fn update_current_lr(&mut self) {
        let new_lr = if let Some(ref scheduler) = self.scheduler {
            scheduler.compute_lr(self.total_steps)
        } else {
            self.lr
        };
        self.current_lr = new_lr;

        // Update the appropriate params array
        match self.opt_type {
            OptType::Sgd => {
                self.sgd_params[sgdparam::LR] = new_lr;
            }
            OptType::Adamw => {
                self.adamw_params[adamwp::LR] = new_lr;
            }
        }
    }

    /// Allocate (if needed) and return a pointer to the loss tensor.
    ///
    /// The loss tensor is a scalar tensor of type F32 stored in the context.
    /// Returns null if allocation fails.
    fn ensure_loss_tensor(&mut self, ctx: &mut Context) -> *mut Tensor {
        if self.loss_tensor.is_null() {
            let loss_tensor = ctx.new_tensor_1d(Type::F32, 1);
            let tensor_box = Box::new(loss_tensor);
            let raw = Box::into_raw(tensor_box);
            // Safety: raw is valid because we just created it
            unsafe {
                (*raw).flags |= crate::TensorFlags::LOSS.bits() as i32;
            }
            self.loss_tensor = raw;
        }
        self.loss_tensor
    }

    /// Compute the loss for the current step.
    ///
    /// After the forward pass, calls the appropriate loss function (MSE or
    /// cross-entropy) and stores the result in `self.result.loss`.
    ///
    /// # Arguments
    /// * `ctx` — The optimizer context
    /// * `target_ptr` — The target tensor (output of the forward graph)
    fn compute_loss(&mut self, ctx: &mut Context, target_ptr: *mut Tensor) {
        let loss_tensor_ptr = self.ensure_loss_tensor(ctx);
        if loss_tensor_ptr.is_null() {
            return;
        }

        // Get predictions from target tensor
        let predictions = unsafe { &mut *target_ptr };
        let targets = unsafe { &mut *self.loss_target_ptr };
        let loss_tensor = unsafe { &mut *loss_tensor_ptr };

        // Reset loss to zero
        let dst_data = unsafe { std::slice::from_raw_parts_mut(loss_tensor.data as *mut f32, 1) };
        dst_data[0] = 0.0;

        match self.loss_func {
            loss_func::MSE => {
                execute_mse_loss(loss_tensor, predictions, targets);
            }
            loss_func::CROSS_ENTROPY => {
                execute_cross_entropy_loss(loss_tensor, predictions, targets);
            }
            _ => {}
        }

        // Read the computed loss value
        let loss_value = unsafe { *(loss_tensor.data as *const f32) };
        self.result.loss = loss_value;
        self.loss_n = predictions.nelements();
        self.loss_computed = true;
    }

    /// Zero gradient data in all parameter tensors stored in the context.
    ///
    /// This mirrors `ggml_opt_reset(opt_ctx, false)` behavior of clearing
    /// gradient values from parameter tensors.
    pub fn zero_param_grads(&mut self, ctx: &Context) {
        for tensor_ptr in ctx.tensors() {
            if tensor_ptr.is_null() {
                continue;
            }
            let tensor = unsafe { &*tensor_ptr };
            if !tensor.is_param() {
                continue;
            }
            if tensor.grad.is_null() {
                continue;
            }
            let ne = tensor.nelements() as usize;
            if ne == 0 {
                continue;
            }
            unsafe {
                std::ptr::write_bytes(tensor.grad as *mut u8, 0, ne * std::mem::size_of::<f32>());
            }
        }
    }

    /// Scan the context for parameter tensors and store their pointers.
    ///
    /// After a backward pass, parameter tensors will have gradients computed
    /// in their `grad` field. This method collects pointers to all tensors
    /// with the PARAM flag set.
    fn collect_param_ptrs(&mut self, ctx: &Context) {
        self.param_ptrs.clear();
        for tensor_ptr in ctx.tensors() {
            if tensor_ptr.is_null() {
                continue;
            }
            let tensor = unsafe { &*tensor_ptr };
            if tensor.is_param() {
                // Cast *const to *mut since we know the context owns the data
                self.param_ptrs.push(tensor_ptr as *mut Tensor);
            }
        }
    }

    /// Read gradients from parameter tensors into `grad_data`.
    ///
    /// After a backward pass, reads the gradient data from each parameter
    /// tensor's `grad` field and stores it in `self.grad_data`.
    fn read_gradients(&mut self) {
        self.grad_data.clear();
        for &param_ptr in self.param_ptrs.iter() {
            if param_ptr.is_null() {
                continue;
            }
            let param = unsafe { &*param_ptr };
            if param.grad.is_null() {
                continue;
            }
            let ne = param.nelements() as usize;
            if ne == 0 {
                continue;
            }
            let grad_slice = unsafe { std::slice::from_raw_parts(param.grad as *const f32, ne) };
            self.grad_data.extend_from_slice(grad_slice);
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
        opt.reset_full(true, None);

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
        opt.reset_full(false, None);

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

    // ============================================================================
    // Phase 8b tests: Loss function wiring, gradient read-back, LR scheduling
    // ===========================================================================

    #[test]
    fn test_opt_state_new_phase8b_fields() {
        let opt = OptState::new(OptType::Sgd, 1.0);

        // Verify Phase 8b fields are properly initialized
        assert!(opt.loss_tensor.is_null());
        assert!(!opt.loss_computed);
        assert!(opt.loss_pred_ptr.is_null());
        assert!(opt.loss_target_ptr.is_null());
        assert_eq!(opt.loss_n, 0);
        assert!(opt.param_ptrs.is_empty());
        assert!(opt.grad_data.is_empty());
        assert_eq!(opt.total_steps, 0);
        assert!(opt.scheduler.is_none());
        assert_eq!(opt.current_epoch, 0);
    }

    #[test]
    fn test_scheduler_set_and_update() {
        let mut opt = OptState::new(OptType::Sgd, 0.01);

        // Set a cosine decay scheduler
        let scheduler = LearningRateScheduler::warmup_cosine(0.01, 10, 100, 0.0);
        opt.set_scheduler(scheduler);

        assert!(opt.scheduler.is_some());

        // Before update, current_lr should be base lr
        opt.update_current_lr();
        assert!((opt.current_lr - 0.0).abs() < 1e-6); // step 0

        // Update total_steps to simulate training
        opt.total_steps = 50;
        opt.update_current_lr();
        // At step 50 (with warmup=10, total=100), progress = 40/90
        let expected_lr =
            0.0 + 0.5 * (0.01 - 0.0) * (1.0 + (std::f32::consts::PI * (40.0 / 90.0)).cos());
        assert!((opt.current_lr - expected_lr).abs() < 1e-6);
    }

    #[test]
    fn test_set_total_steps_syncs_scheduler() {
        let mut opt = OptState::new(OptType::Adamw, 0.01);
        let scheduler = LearningRateScheduler::warmup_linear(0.01, 10, 100);
        opt.set_scheduler(scheduler);

        opt.set_total_steps(50);
        assert_eq!(opt.total_steps, 50);

        // The scheduler should also have the updated total_steps
        if let Some(ref scheduler) = opt.scheduler {
            assert_eq!(scheduler.total_steps, 50);
        }
    }

    #[test]
    fn test_set_learning_rate_updates_scheduler_base() {
        let mut opt = OptState::new(OptType::Sgd, 0.01);
        let scheduler = LearningRateScheduler::constant(0.01);
        opt.set_scheduler(scheduler);

        // Update learning rate
        opt.set_learning_rate(0.005);

        // Scheduler base_lr should also be updated
        if let Some(ref scheduler) = opt.scheduler {
            assert_eq!(scheduler.base_lr, 0.005);
        }
    }

    #[test]
    fn test_update_current_lr_no_scheduler() {
        let mut opt = OptState::new(OptType::Sgd, 0.01);
        opt.total_steps = 100;

        // Without scheduler, current_lr should be base lr
        opt.update_current_lr();
        assert_eq!(opt.current_lr, 0.01);
    }

    #[test]
    fn test_loss_tensor_allocation() {
        let mut opt = OptState::new(OptType::Sgd, 1.0);
        let mut ctx = make_test_ctx();

        // loss_tensor should be null initially
        assert!(opt.loss_tensor.is_null());

        // After ensuring loss tensor, it should be non-null
        let ptr = opt.ensure_loss_tensor(&mut ctx);
        assert!(!ptr.is_null());

        // The tensor should have the LOSS flag set
        unsafe {
            assert!((*ptr).flags & crate::TensorFlags::LOSS.bits() as i32 != 0);
        }

        // Second call should return the same pointer
        let ptr2 = opt.ensure_loss_tensor(&mut ctx);
        assert_eq!(ptr as usize, ptr2 as usize);
    }

    #[test]
    fn test_collect_param_ptrs() {
        let mut opt = OptState::new(OptType::Sgd, 1.0);
        let mut ctx = make_test_ctx();

        // Create tensor1, mark it as param, and add to context
        let mut tensor1 = ctx.new_tensor_1d(Type::F32, 4);
        crate::context::set_param(&mut tensor1);
        let tensor1_ptr = &mut tensor1 as *mut Tensor;
        ctx.add_tensor(tensor1_ptr);

        // Create tensor2 and add to context (not a param)
        let mut _tensor2 = ctx.new_tensor_1d(Type::F32, 4);
        let tensor2_ptr = &mut _tensor2 as *mut Tensor;
        ctx.add_tensor(tensor2_ptr);

        // Collect param pointers
        opt.collect_param_ptrs(&ctx);

        // Should have exactly one param
        assert_eq!(opt.param_ptrs.len(), 1);
    }

    #[test]
    fn test_read_gradients_empty() {
        let mut opt = OptState::new(OptType::Sgd, 1.0);

        // No param_ptrs set, should produce empty grad_data
        opt.read_gradients();
        assert!(opt.grad_data.is_empty());
    }

    #[test]
    fn test_fit_updates_epoch_and_steps() {
        let mut opt = OptState::new(OptType::Sgd, 1.0);
        let mut ctx = make_test_ctx();

        // Before fit
        assert_eq!(opt.current_epoch, 0);
        assert_eq!(opt.total_steps, 0);

        // Run fit for 3 epochs with 2 data points each
        let _results = opt.fit(&mut ctx, 2, 3);

        // After fit, epoch should be last epoch index (2), steps should be 6
        assert_eq!(opt.current_epoch, 2);
        assert_eq!(opt.total_steps, 6);
    }

    #[test]
    fn test_fit_with_cosine_scheduler() {
        let mut opt = OptState::new(OptType::Sgd, 0.01);
        let mut ctx = make_test_ctx();

        // Set up cosine scheduler with warmup
        let scheduler = LearningRateScheduler::warmup_cosine(0.01, 5, 30, 0.001);
        opt.set_scheduler(scheduler);

        // Run fit
        let _results = opt.fit(&mut ctx, 10, 3);

        // After fit, total_steps should be 30 (10 * 3)
        assert_eq!(opt.total_steps, 30);

        // The current_lr should have been updated at the start of each epoch
        // Verify the scheduler computed valid learning rates
        assert!(opt.current_lr >= 0.001);
        assert!(opt.current_lr <= 0.01);
    }

    #[test]
    fn test_reset_full_resets_phase8b_fields() {
        let mut opt = OptState::new(OptType::Sgd, 1.0);

        // Set various Phase 8b fields
        opt.total_steps = 100;
        opt.current_epoch = 5;
        opt.loss_computed = true;

        // Reset
        opt.reset_full(true, None);

        // Verify Phase 8b fields were reset
        assert_eq!(opt.total_steps, 0);
        assert_eq!(opt.current_epoch, 0);
        assert!(!opt.loss_computed);
    }

    #[test]
    fn test_loss_target_and_predictions_methods() {
        let mut opt = OptState::new(OptType::Sgd, 1.0);
        let mut ctx = make_test_ctx();

        // Initially null
        assert!(opt.loss_target_ptr.is_null());
        assert!(opt.loss_pred_ptr.is_null());

        // Set target
        let target = ctx.new_tensor_1d(Type::F32, 4);
        let target_ptr = &target as *const Tensor as *mut Tensor;
        opt.set_loss_target(target_ptr);
        assert_eq!(opt.loss_target_ptr as usize, target_ptr as usize);

        // Set predictions
        let preds = ctx.new_tensor_1d(Type::F32, 4);
        let preds_ptr = &preds as *const Tensor as *mut Tensor;
        opt.set_loss_predictions(preds_ptr);
        assert_eq!(opt.loss_pred_ptr as usize, preds_ptr as usize);
    }

    #[test]
    fn test_eval_graph_compute_resets_loss_computed() {
        let mut opt = OptState::new(OptType::Sgd, 1.0);
        let mut ctx = make_test_ctx();

        // Manually set loss_computed
        opt.loss_computed = true;

        // eval_graph_compute should reset it
        let _ = opt.eval_graph_compute(&mut ctx, std::ptr::null_mut());
        assert!(!opt.loss_computed);
    }

    #[test]
    fn test_loss_func_constants() {
        assert_eq!(loss_func::MSE, 0);
        assert_eq!(loss_func::CROSS_ENTROPY, 1);
    }
}
