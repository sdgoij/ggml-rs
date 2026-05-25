//! Tensor repacking for optimal cache usage during quantized matmul/gemv operations.
//!
//! This module provides repacking operations that transform quantized tensors
//! from their native block layout into interleaved formats optimized for SIMD
//! matrix multiplication and vector operations.
//!
//! The repack operations are essential for performance because they:
//! - Interleave multiple blocks across rows/columns for better cache utilization
//! - Arrange data for optimal SIMD width (e.g., 4x4, 8x8, 16x1 layouts)
//! - Enable efficient block loading during quantized matrix operations
//!
//! ### Supported repack types:
//!
//! - `Q4_0`: Repacked to 4x4, 4x8, 8x8, 16x1 block layouts
//! - `Q4_K`: Repacked to 4x8 (8x4), 8x8, 16x1 block layouts
//! - `Q2_K`: Repacked to 8x8, 16x1 block layouts
//! - `Q5_K`: Repacked to 4x8 (8x4), 8x8, 16x1 block layouts
//! - `Q6_K`: Repacked to 4x8 (8x4), 8x8 block layouts
//! - `Q8_0`: Repacked to 4x4, 4x8, 16x1 block layouts
//! - `IQ4_NL`: Repacked to 4x4, 8x8, 16x1 block layouts
//! - `MXFP4`: Repacked to 4x4, 8x8 block layouts

pub mod repack_ops;
pub mod types;

pub use repack_ops::*;
pub use types::*;
