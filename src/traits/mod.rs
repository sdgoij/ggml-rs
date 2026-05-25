//! Tensor trait analysis and optimization hints
//!
//! This module provides comprehensive analysis of tensor properties to enable
//! intelligent optimization decisions during computation.
//!
//! # Overview
//!
//! The traits module analyzes tensors across multiple dimensions:
//!
//! - **Alignment**: Memory alignment requirements for different data types
//! - **Contiguity**: Memory layout characteristics (contiguous, strided, etc.)
//! - **Shape**: Tensor geometry (scalar, vector, matrix, 3D, square, etc.)
//! - **Data Type**: Properties of the underlying type (floating point, quantized, etc.)
//! - **Optimization Hints**: Derived recommendations for computation strategies
//!
//! # Examples
//!
//! ## Analyzing a single tensor
//!
//! ```ignore
//! use ggml_rs::traits::TensorTraits;
//! use ggml_rs::types::Type;
//!
//! let tensor = /* ... */;
//! let traits = TensorTraits::analyze(&tensor);
//!
//! if traits.is_compute_optimized() {
//!     // Use SIMD-optimized kernel
//! }
//! ```
//!
//! ## Batch tensor analysis
//!
//! ```ignore
//! use ggml_rs::traits::BatchAnalysis;
//!
//! let tensors: Vec<&Tensor> = /* ... */;
//! let analysis = BatchAnalysis::analyze_tensors(&tensors);
//!
//! for rec in analysis.recommendations() {
//!     println!("Recommendation: {}", rec);
//! }
//! ```

pub mod tensor_traits;

pub use tensor_traits::*;
