//! Common test utilities for ggml-rs test suite.
//!
//! This module provides shared infrastructure for running numerical tests
//! that validate the Rust implementation matches the C++ ggml behavior.

pub mod backend;
pub mod compare;
pub mod init;

pub use backend::*;
pub use compare::*;
pub use init::*;
