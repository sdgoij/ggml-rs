//! Optimizer test suite — ported from `ggml/tests/test-opt.cpp`.
//!
//! Mirrors the C++ optimizer test framework which validates:
//! - Dataset API (shuffling, batch retrieval, shard sizes)
//! - Gradient tracking and accumulation
//! - Forward/backward pass modes (high-level epoch API + low-level per-step)
//! - Epoch vs fit consistency
//! - Data split during training
//! - Gradient accumulation with different batch sizes
//! - Training convergence (linear regression with SGD/AdamW)

pub mod common;
pub mod test_dataset;

// Future subtask modules (to be implemented in subsequent sprints)
// pub mod test_accum;
// pub mod test_epoch;
// pub mod test_fwd_bwd;
// pub mod test_grad;
// pub mod test_regression;
// pub mod test_split;
