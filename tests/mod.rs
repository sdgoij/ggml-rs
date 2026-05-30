//! ggml-rs test suite — Phase 1: Numerical Validation
//!
//! This crate contains integration tests that validate the Rust ggml
//! implementation against expected behaviors from the C++ ggml reference.
//!
//! ## Test Categories
//!
//! - **test_cont.rs** — Tensor contiguity operations (mirrors `ggml/tests/test-cont.c`)
//! - **test_arange.rs** — Arange tensor generation (mirrors `ggml/tests/test-arange.cpp`)
//! - **test_tensor_ops.rs** — Basic tensor operations (add, sub, mul, div)
//! - **test_unary_ops.rs** — Unary operations (abs, neg, relu, sigmoid, etc.)
//! - **test_binary_ops.rs** — Binary operations (add, sub, mul, div, etc.)
//! - **test_norm.rs** — Normalization operations (norm, rms_norm, layer_norm, etc.)
//! - **test_graph.rs** — Graph execution tests
//! - **test_edge_cases.rs** — Edge case testing (zero-size, scalar, large tensors)
//!
//! ## Running Tests
//!
//! ```bash
//! # All tests
//! cargo test --test '*'
//!
//! # Specific test file
//! cargo test --test test_cont
//!
//! # With logging
//! RUST_LOG=debug cargo test --test test_cont -- --nocapture
//! ```

pub mod common;

// Phase 1 tests
mod test_arange;
mod test_cont;

// Phase 6: Edge case testing (P0 priority)
mod test_edge_cases;

// Phase 2: test-backend-ops.cpp port
pub mod test_ops;

// Phase 3: Pool tests
mod test_pool;

// Phase 4: Quantization tests
mod test_quantize;
mod test_quantize_accuracy;

// Phase 5: Optimizer tests
pub mod test_opt;

// Phase 12: Per-op backward gradient tests
mod test_bwd;
mod test_grad;
