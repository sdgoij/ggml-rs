//! Type definitions for ggml-rs
//!
//! This module contains all the core type definitions used throughout the library,
//! including tensor types, operation enums, and quantization structures.

pub mod enums;
pub mod quant;

pub use enums::*;
pub use quant::*;

// Re-export common constants from ggml.h

/// Number of bytes for F32 type
pub const F32_SIZE: usize = std::mem::size_of::<f32>();
/// Number of bytes for F16 type
pub const F16_SIZE: usize = std::mem::size_of::<super::Fp16>();
/// Number of bytes for BF16 type
pub const BF16_SIZE: usize = std::mem::size_of::<super::Bf16>();
/// Number of bytes for I8 type
pub const I8_SIZE: usize = std::mem::size_of::<i8>();
/// Number of bytes for I16 type
pub const I16_SIZE: usize = std::mem::size_of::<i16>();
/// Number of bytes for I32 type
pub const I32_SIZE: usize = std::mem::size_of::<i32>();
/// Number of bytes for I64 type
pub const I64_SIZE: usize = std::mem::size_of::<i64>();
/// Number of bytes for F64 type
pub const F64_SIZE: usize = std::mem::size_of::<f64>();
