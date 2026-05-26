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

pub mod gradient;
pub mod result;
pub mod runner;
pub mod scheduler;

pub use gradient::*;
pub use result::*;
pub use runner::*;
pub use scheduler::*;
