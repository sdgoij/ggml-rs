//! Learning rate schedulers and optimizer utilities
//!
//! This module provides learning rate scheduling strategies and
//! auxiliary optimizer functionality including gradient accumulation,
//! gradient clipping, and result state tracking.
//!
//! # Module Layout
//!
//! - `scheduler` — Learning rate schedules (constant, linear, cosine, warmup)
//! - `gradient` — Gradient accumulation and clipping
//! - `result` — Result state tracking (`OptResult`)
//! - `runner` — High-level optimizer state and step execution (`OptState`, `OptType`)
//! - `loss` — Loss function types (re-exported from `crate::backend::cpu::loss`)

pub mod gradient;
pub mod result;
pub mod runner;
pub mod scheduler;

pub use gradient::*;
pub use result::*;
pub use runner::*;
pub use scheduler::*;

// Re-export loss functions for convenience
pub use crate::backend::cpu::loss::{
    execute_cross_entropy_loss, execute_cross_entropy_loss_back, execute_hinge_loss,
    execute_hinge_loss_back, execute_label_smoothed_cross_entropy, execute_mse_loss,
    execute_mse_loss_back,
};
