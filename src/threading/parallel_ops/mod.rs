//! Parallel operations for tensor computations
//!
//! This module provides parallel implementations of common tensor operations
//! that can leverage multiple CPU cores for improved performance.

pub mod matmul;
pub mod reduction;
pub mod unary_binary;

pub use matmul::*;
pub use reduction::*;
pub use unary_binary::*;
