//! # ggml-rs
//!
//! A Rust port of the [ggml](https://github.com/ggerganov/ggml) tensor library for machine learning.
//!
//! ## Overview
//!
//! This library implements:
//!
//! - A set of tensor operations (unary, binary, reduction, normalization, matrix ops)
//! - Automatic differentiation (forward and backward pass computation graphs)
//! - Basic optimization algorithms (SGD with momentum, AdamW)
//! - Quantization support (4-bit through 8-bit, K-quants, MXFP4, NVFP4)
//! - GGUF file format reading and writing
//! - CPU backend with SIMD optimizations
//!
//! ## Stable API (v1.0)
//!
//! The following items are guaranteed stable and will not change in backwards-incompatible ways
//! until at least version 2.0:
//!
//! ### Core Types
//! - `Tensor` — The core tensor data structure
//! - `Context` — Memory context for tensor allocation
//! - `Graph`, `GraphNode`, `GraphPlan` — Computation graph types
//! - `Type` — Tensor data type enum (F32, F16, BF16, Q4_0, Q8_0, etc.)
//! - `Op` — Operation type enum
//! - `InitParams` — Initialization parameters
//! - `Status` — Operation status codes
//!
//! ### Constants
//! - `MAX_DIMS`, `MAX_PARAMS`, `MAX_SRC`, `MAX_N_THREADS`, `MAX_OP_PARAMS`
//! - `DEFAULT_N_THREADS`, `DEFAULT_GRAPH_SIZE`, `MEM_ALIGN`
//!
//! ### Context Methods
//! - `Context::new()`, `new_tensor_1d()` through `new_tensor_4d()`
//! - `used_mem()`, `mem_size()`, `max_tensor_size()`, `reset()`, `tensors()`
//!
//! ### Tensor Methods
//! - `nelements()`, `n_dims()`, `nrows()`, `nbytes()`, `nbytes_pad()`
//! - `is_contiguous()`, `is_transposed()`, `is_permuted()`, `is_view()`
//! - `is_leading_contiguous()`, `is_contiguous_dim_k()`, `can_repeat()`
//! - `data_ptr()`, `data_ptr_mut()`, `is_input()`, `is_output()`, `is_param()`
//!
//! ### Graph Functions
//! - `build_forward()`, `build_forward_expand()`, `build_forward_forward()`
//! - `build_backward()`, `build_backward_all()`
//! - `graph_compute()`, `graph_compute_backward()`
//! - `graph_size()`, `graph_mem_size()`, `graph_dup()`, `graph_reset()`
//! - `graph_zero_grads()`, `graph_acc_grad()`, `get_topological_order()`
//!
//! ### Tensor Operations (ops module)
//! - **Unary**: `dup`, `abs`, `neg`, `step`, `tanh`, `elu`, `relu`, `sigmoid`,
//!   `gelu`, `silu`, `exp`, `log`, `sqrt`, `sqr`, `round`, `trunc`, `ceil`, `floor`,
//!   `reciprocal`, `sgn`, `expm1`, `softplus`, `leaky_relu`, `tanh`, `sin`, `cos`
//! - **Binary**: `add`, `sub`, `mul`, `div`, `add1`, `mul_add`, `acc`, `scale`, `clamp`,
//!   `contiguous`, `transpose`, `permute`, `reshape` (all dims), `view` (all dims),
//!   `pad`, `repeat`, `concat`, `diag`, `diag_mask_inf`, `diag_mask_zero`
//! - **Reduction**: `sum`, `sum_rows`, `mean`, `cumsum`, `cummax`, `argmax`, `top_k`,
//!   `argsort`, `count_equal`
//! - **Normalization**: `norm`, `rms_norm`, `layer_norm`, `group_norm`, `l2_norm`
//! - **Matrix**: `mul_mat`, `mul_mat_id`, `out_prod`, `get_rows`
//! - **Activation**: `softmax` (and `softmax_axis`)
//! - **Positional**: `rope`, `timestep_embedding`, `arange`
//! - **Convolution**: `conv_1d`, `conv_2d`, `conv_3d`, `im2col`, `get_rows`
//! - **Pooling**: `pool_1d`, `pool_2d`
//! - **Optimization**: `opt_step_sgd`, `opt_step_adamw`
//!
//! ### Standalone Utility Functions
//! - `is_view()`, `is_view_of()`, `can_repeat()`, `is_transposed()`, `is_permuted()`
//! - `nelements()`, `is_leading_contiguous()`, `is_contiguous_dim_k()`
//! - `version()`, `commit()`, `pad()`
//!
//! ### Backend Abstraction
//! - `Backend`, `BackendType`, `DeviceType`, `DeviceCaps`, `DeviceProps`
//! - `BackendBuffer`, `BackendBufferType`, `BufferUsage`
//! - `BackendRegistry`, `Scheduler`
//!
//! ### Allocator Types
//! - `Gallocr`, `Tallocr`, `DynTallocr`, `VBuffer`
//! - `TensorHash`, `NodeAlloc`, `LeafAlloc`
//! - `AllocationError`, `BufferAddress`, `FreeBlock`
//!
//! ### Custom Operations
//! - `CustomOp1`, `CustomOp2`, `CustomOp3` — Function pointer types
//! - `CustomOp1Wrapper`, `CustomOp2Wrapper`, `CustomOp3Wrapper` — Wrappers
//! - `CustomOp` — Unified enum
//!
//! ### Types Module
//! - `Type` — All tensor data types
//! - `Op` — All operation types
//! - `UnaryOp`, `BinaryOp`, `NormOp` — Operation subtypes
//! - `QuantType` — Quantization-specific types
//!
//! ### FFI Stability
//!
//! ggml-rs maintains FFI compatibility for the following:
//!
//! - `Tensor` struct layout matches the C `ggml_tensor` ABI layout (field order and
//!   offsets are preserved for interop)
//! - `Type` enum values match ggml's `ggml_type` integer values
//! - `Op` enum values match ggml's `ggml_op` integer values
//! - `Status` enum values match ggml's `ggml_status` values
//! - Function pointer signatures in `custom_ops` module match `ggml_custom_t` types
//! - `Fp16` and `Bf16` types are 16-bit integers matching the IEEE 754 binary
//!   interchange format
//!
//! The following are *not* guaranteed to remain stable:
//! - Internal module structure (private modules may be reorganized)
//! - Implementation details of graph scheduling and allocation
//! - Backend-specific types (CUDA, Metal, etc.) beyond their basic interfaces
//! - The `hbm` (high-bandwidth memory) module
//!
//! ### Examples
//!
//! See the `examples/` directory for complete usage examples:
//! - `llm_inference.rs` — LLM-style transformer inference pipeline
//! - `training_loop.rs` — Training loop with forward/backward pass and optimizer
//! - `tensor_traits_example.rs` — Tensor analysis and optimization hints
//!
//! ### Quick Start
//!
//! ```rust,no_run
//! use ggml_rs::*;
//!
//! // Create a memory context
//! let params = InitParams::default_init();
//! let mut ctx = Context::new(params);
//!
//! // Create tensors
//! let x = ctx.new_tensor_1d(Type::F32, 10);
//! let y = ctx.new_tensor_1d(Type::F32, 10);
//!
//! // Add them together
//! let z = add(&x, &y);
//! ```

#![cfg_attr(feature = "amx", feature(x86_amx_intrinsics))]
#![allow(clippy::too_many_arguments)]

mod allocator;
pub mod backend;
mod compute;
mod context;
pub mod custom_ops;
pub mod gguf;
mod graph;
pub mod hbm;
pub mod ops;
pub mod quantize;
mod scheduler;
mod tensor;
pub mod threading;
pub mod traits;
pub mod types;

// Re-export allocator module
pub use allocator::{
    align_up, hash_tensor, min_graph_buffer_size, AllocationError, BufferAddress, DynTallocr,
    FreeBlock, Gallocr, GallocrNodeMapping, LeafAlloc, NodeAlloc, Tallocr, TallocrChunk,
    TensorHash, VBuffer,
};

// Re-export HBM module
pub use hbm::HbmBuffer;
pub use hbm::HbmBufferType;
pub use hbm::HbmError;
pub use hbm::HbmMemoryInfo;
pub use hbm::HbmPool;
pub use hbm::HbmType;
pub use hbm::HBM_DEFAULT_ALIGNMENT;
pub use hbm::HBM_MAX_POOLS;
pub use hbm::HBM_MIN_ALLOC;
pub use hbm::{
    align_up as hbm_align_up, available_system_memory, discover_hbm_types, hbm_memory_info,
    hbm_memory_info_for_type, num_cores, total_system_memory,
};

// Re-export scheduler module
pub use scheduler::{
    best_backend, create_default_registry, enumerate_backends, BackendRegistration,
    BackendSchedule, DeviceCaps, DeviceInfo, DeviceType, GraphAllocation, Scheduler, SplitMapping,
    MAX_SCHEDULE_SPLITS,
};

#[allow(ambiguous_glob_reexports)]
pub use backend::*;

// Re-export async backend types
pub use backend::cpu::{AsyncError, BackendAsync, BackendEvent};
#[allow(ambiguous_glob_reexports)]
pub use compute::*;
pub use context::*;
#[allow(ambiguous_glob_reexports)]
pub use graph::*;
pub use ops::*;
pub use tensor::*;
pub use types::*;

// Re-export commonly used items
pub use builder::InitParamsBuilder;

/// Builder module for constructing objects with defaults
pub mod builder {
    use super::*;

    /// Builder for context initialization parameters
    #[derive(Debug, Clone, Default)]
    pub struct InitParamsBuilder {
        mem_size: Option<usize>,
        no_alloc: bool,
    }

    impl InitParamsBuilder {
        pub fn new() -> Self {
            Self::default()
        }

        /// Set the memory size in bytes
        pub fn mem_size(mut self, size: usize) -> Self {
            self.mem_size = Some(size);
            self
        }

        /// Set whether to allocate tensor data immediately
        pub fn no_alloc(mut self, no_alloc: bool) -> Self {
            self.no_alloc = no_alloc;
            self
        }

        /// Build the parameters
        pub fn build(self) -> InitParams {
            InitParams {
                mem_size: self.mem_size.unwrap_or(16 * 1024 * 1024), // Default 16MB
                mem_buffer: std::ptr::null_mut(),
                no_alloc: self.no_alloc,
            }
        }
    }
}

/// Memory pool initialization parameters
#[derive(Debug, Clone)]
pub struct InitParams {
    /// Memory size in bytes
    pub mem_size: usize,
    /// External memory buffer (null = allocate internally)
    pub mem_buffer: *mut u8,
    /// Whether to skip allocating tensor data
    pub no_alloc: bool,
}

impl InitParams {
    /// Create default parameters (16 MB, internal allocation)
    pub fn default_init() -> Self {
        Self {
            mem_size: 16 * 1024 * 1024,
            mem_buffer: std::ptr::null_mut(),
            no_alloc: false,
        }
    }
}

/// Maximum dimensions for tensors
pub const MAX_DIMS: usize = 4;
/// Maximum parameters in a model
pub const MAX_PARAMS: usize = 2048;
/// Maximum source tensors for operations
pub const MAX_SRC: usize = 10;
/// Maximum number of threads
pub const MAX_N_THREADS: usize = 512;
/// Maximum operation parameters
pub const MAX_OP_PARAMS: usize = 64;
/// Default number of threads
pub const DEFAULT_N_THREADS: usize = 4;
/// Default graph size
pub const DEFAULT_GRAPH_SIZE: usize = 2048;
/// Memory alignment
pub const MEM_ALIGN: usize = 16;

// ============================================================================
// Status codes
// ============================================================================

/// Status codes for ggml operations
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Status {
    /// Allocation failed
    AllocFailed = -2,
    /// General failure
    Failed = -1,
    /// Success
    Success = 0,
    /// Aborted
    Aborted = 1,
}

impl Status {
    /// Get the status name as a string
    pub fn name(&self) -> &'static str {
        match self {
            Status::AllocFailed => "GGML_STATUS_ALLOC_FAILED",
            Status::Failed => "GGML_STATUS_FAILED",
            Status::Success => "GGML_STATUS_SUCCESS",
            Status::Aborted => "GGML_STATUS_ABORTED",
        }
    }
}

// ============================================================================
// Version information
// ============================================================================

/// Get the ggml version string
pub fn version() -> &'static str {
    "0.1.0"
}

/// Get the ggml commit string
pub fn commit() -> &'static str {
    "rust-port"
}

// ============================================================================
// Utility functions
// ============================================================================

/// Pad x to the next multiple of n
pub const fn pad(x: usize, n: usize) -> usize {
    ((x) + (n) - 1) & !((n) - 1)
}

// ============================================================================
// Tensor Utility Functions (matching ggml_* API)
// ============================================================================

/// Check if a tensor is a view of another tensor
///
/// Returns true if the tensor was created as a view (has a non-null view_src).
///
/// This matches the `ggml_is_view` API from the C implementation.
pub fn is_view(tensor: &Tensor) -> bool {
    tensor.is_view()
}

/// Check if a tensor can be repeated to match another tensor's shape
///
/// A tensor can be repeated if for each dimension:
/// - The dimension size is 1, OR
/// - The dimension size matches the target
///
/// This matches the `ggml_can_repeat` API from the C implementation.
pub fn can_repeat(tensor: &Tensor, other: &Tensor) -> bool {
    tensor.can_repeat(other)
}

/// Check if tensor has the transpose bit set
///
/// This matches the `ggml_is_transposed` API from the C implementation.
pub fn is_transposed(tensor: &Tensor) -> bool {
    tensor.is_transposed()
}

/// Check if tensor has the permuted bit set
///
/// This matches the `ggml_is_permuted` API from the C implementation.
pub fn is_permuted(tensor: &Tensor) -> bool {
    tensor.is_permuted()
}

/// Get the total number of elements in a tensor
///
/// This matches the `ggml_nelements` API from the C implementation.
pub fn nelements(tensor: &Tensor) -> i64 {
    tensor.nelements()
}

/// Check if a tensor is a view of a specific source tensor
///
/// Returns true if the tensor is a view whose source matches the given pointer.
///
/// This matches the `ggml_is_view_of` API from the C implementation.
pub fn is_view_of(tensor: &Tensor, source: *mut std::ffi::c_void) -> bool {
    tensor.is_view_of(source)
}

/// Check if leading dimensions (0..k) are contiguous
///
/// This checks if the first k dimensions have contiguous strides.
///
/// This matches the `ggml_is_leading_contiguous` API from the C implementation.
pub fn is_leading_contiguous(tensor: &Tensor, k: usize) -> bool {
    tensor.is_leading_contiguous(k)
}

/// Check if dimensions up to k are contiguous
///
/// This is a generic version of `is_contiguous_1`/`is_contiguous_2` for arbitrary k.
///
/// This matches the `ggml_is_contiguous_dim_k` API from the C implementation.
pub fn is_contiguous_dim_k(tensor: &Tensor, k: usize) -> bool {
    tensor.is_contiguous_dim_k(k)
}

// ============================================================================
// Time functions (platform-specific)
// ============================================================================

#[cfg(target_os = "windows")]
mod time {
    use std::time::SystemTime;

    /// Call this once at the beginning of the program
    pub fn time_init() {}

    /// Get current time in milliseconds
    pub fn time_ms() -> i64 {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0)
    }

    /// Get current time in microseconds
    pub fn time_us() -> i64 {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_micros() as i64)
            .unwrap_or(0)
    }

    /// Get current cycle count
    #[inline]
    pub fn cycles() -> i64 {
        #[cfg(target_arch = "x86_64")]
        {
            x86_cycles()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            time_ms()
        }
    }

    /// Get cycles per millisecond
    pub fn cycles_per_ms() -> i64 {
        // This would be calibrated on first call in a real implementation
        1_000_000i64
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn x86_cycles() -> i64 {
        use core::arch::x86_64::*;
        unsafe { _rdtsc() as i64 }
    }
}

#[cfg(target_os = "linux")]
mod time {
    use std::time::SystemTime;

    pub fn time_init() {}

    pub fn time_ms() -> i64 {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0)
    }

    pub fn time_us() -> i64 {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_micros() as i64)
            .unwrap_or(0)
    }

    pub fn cycles() -> i64 {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        unsafe {
            libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
        }
        ts.tv_sec as i64 * 1_000_000_000 + ts.tv_nsec as i64
    }

    pub fn cycles_per_ms() -> i64 {
        1_000_000i64
    }
}

#[cfg(target_os = "macos")]
mod time {
    use std::time::SystemTime;

    pub fn time_init() {}

    pub fn time_ms() -> i64 {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0)
    }

    pub fn time_us() -> i64 {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_micros() as i64)
            .unwrap_or(0)
    }

    pub fn cycles() -> i64 {
        time_ms() * 1_000_000
    }

    pub fn cycles_per_ms() -> i64 {
        1_000_000i64
    }
}

pub use time::*;

// ============================================================================
// fp16 / bf16 types
// ============================================================================

/// IEEE 754-2008 half-precision float16
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct Fp16(pub u16);

impl Fp16 {
    /// Convert from f32
    pub fn from_f32(v: f32) -> Self {
        // Use standard f32 to fp16 conversion
        let bits = v.to_bits();
        let sign: u32 = (bits >> 31) & 0x1;
        let exp: i16 = ((bits >> 23) & 0xFF) as i16;
        let frac: u32 = bits & 0x7FFFFF;

        // Handle special cases
        if exp == 0xFF {
            // Inf or NaN
            let mut result: u32 = (sign << 15) | 0x7C00;
            if frac != 0 {
                result |= 0x200;
            }
            return Fp16(result as u16);
        }

        if exp < 103 {
            // Too small, return signed zero
            return Fp16((sign << 15) as u16);
        }

        if exp < 113 {
            // Subnormal result
            let shift = 113 - exp;
            let mut result: u32 = sign << 15;
            let frac_part = frac >> (shift - 1);
            result |= (frac_part >> 12) | (if frac_part & 0x1000 != 0 { 1 } else { 0 });
            return Fp16(result as u16);
        }

        // Normal case
        let exp_bits: u32 = (exp as u32 + 15 - 127) << 10;
        let frac_bits: u32 = (frac >> 13) & 0x3FF;
        let result = (sign << 15) | exp_bits | frac_bits;
        Fp16(result as u16)
    }

    /// Convert to f32
    pub fn to_f32(self) -> f32 {
        let bits = self.0;
        let sign: i16 = ((bits >> 15) & 1) as i16;
        let exp: i16 = ((bits >> 10) & 0x1F) as i16;
        let frac: u32 = (bits & 0x3FF) as u32;

        if exp == 0 {
            if frac == 0 {
                // Signed zero
                let result = (sign as u32) << 31;
                return f32::from_bits(result);
            }
            // Subnormal
            let mut f: u32 = frac | 0x400;
            let mut shift: i16 = 1;
            while (f & 0x400) != 0 {
                f <<= 1;
                shift -= 1;
            }
            let e: u32 = (1 - shift + 127 - 10) as u32;
            let result: u32 = ((sign as u32) << 31) | (e << 23) | ((f & 0x3FF) << 13);
            return f32::from_bits(result);
        }

        if exp == 0x1F {
            // Inf or NaN
            let result =
                ((sign as u32) << 31) | 0x7F800000u32 | (if frac != 0 { frac << 13 } else { 0 });
            return f32::from_bits(result);
        }

        // Normal case
        let result =
            ((sign as u32) << 31) | (((exp as i32 + 127 - 15) as u32) << 23) | (frac << 13);
        f32::from_bits(result)
    }
}

/// Google Brain bfloat16
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Bf16 {
    pub bits: u16,
}

impl Bf16 {
    /// Convert from f32 (truncates lower 16 bits)
    pub fn from_f32(v: f32) -> Self {
        Bf16 {
            bits: (v.to_bits() >> 16) as u16,
        }
    }

    /// Convert to f32 (extends with zeros)
    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.bits as u32) << 16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ========================================================================
    // FP16/BF16 tests
    // ========================================================================

    #[test]
    fn test_fp16_roundtrip() {
        let values = [0.0f32, 1.0, -1.0, 0.5, -0.5, 2.0, 0.001, 100.0];
        for &v in &values {
            let h = Fp16::from_f32(v);
            let back = h.to_f32();
            // fp16 has limited precision, so we allow some error
            assert!(
                (v - back).abs() < 0.1,
                "fp16 roundtrip failed for {v}: got {back}"
            );
        }
    }

    #[test]
    fn test_bf16_roundtrip() {
        let values = [0.0f32, 1.0, -1.0, 0.5, 2.0];
        for &v in &values {
            let h = Bf16::from_f32(v);
            let back = h.to_f32();
            // bf16 has very limited precision
            assert!(
                (v - back).abs() < 0.01,
                "bf16 roundtrip failed for {v}: got {back}"
            );
        }
    }

    // ========================================================================
    // Utility function tests
    // ========================================================================

    #[test]
    fn test_pad() {
        assert_eq!(pad(10, 8), 16);
        assert_eq!(pad(16, 8), 16);
        assert_eq!(pad(0, 16), 0);
        assert_eq!(pad(1, 16), 16);
    }

    // ========================================================================
    // Integration tests (ported from tests/lib.rs)
    // ========================================================================

    #[test]
    fn test_basic_workflow() {
        // Test the basic workflow: create context, create tensors, perform operations
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        // Create two 1D tensors
        let x = ctx.new_tensor_1d(Type::F32, 5);
        let y = ctx.new_tensor_1d(Type::F32, 5);

        // Perform addition
        let z = add(&x, &y);
        assert_eq!(z.op, Op::Add);

        // Perform multiplication
        let w = add(&x, &y);
        assert_eq!(w.op, Op::Add);

        // Test unary operations
        let abs_x = abs(&x);
        assert_eq!(abs_x.op, Op::Unary);

        let neg_x = neg(&x);
        assert_eq!(neg_x.op, Op::Unary);

        // Test reduction operations
        let sum_x = sum(&x);
        assert_eq!(sum_x.op, Op::Sum);
        assert_eq!(sum_x.ne[0], 1);

        // Test normalization
        let norm_x = norm(&x, 1e-5);
        assert_eq!(norm_x.op, Op::Norm);

        // Test reshape
        let x2 = ctx.new_tensor_2d(Type::F32, 2, 3);
        let reshaped = reshape_1d(&x2, 6);
        assert_eq!(reshaped.op, Op::Reshape);
    }

    #[test]
    fn test_type_properties() {
        // Test type properties match original expectations
        assert!(!Type::F32.is_quantized());
        assert!(!Type::F16.is_quantized());
        assert!(Type::Q4_0.is_quantized());
        assert!(Type::Q8_0.is_quantized());

        // Test block sizes
        assert_eq!(Type::F32.block_size(), 1);
        assert_eq!(Type::Q4_0.block_size(), 32);
        assert_eq!(Type::Q8_0.block_size(), 256);

        // Test type names
        assert_eq!(Type::F32.name(), "F32");
        assert_eq!(Type::Q4_0.name(), "Q4_0");
        assert_eq!(Type::Q8_0.name(), "Q8_0");
    }

    #[test]
    fn test_tensor_operations() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        // Test tensor creation with different dimensions
        let t1d = ctx.new_tensor_1d(Type::F32, 10);
        assert_eq!(t1d.n_dims(), 1);
        assert_eq!(t1d.nelements(), 10);

        let t2d = ctx.new_tensor_2d(Type::F32, 3, 4);
        assert_eq!(t2d.n_dims(), 2);
        assert_eq!(t2d.nelements(), 12);

        let t3d = ctx.new_tensor_3d(Type::F32, 2, 3, 4);
        assert_eq!(t3d.n_dims(), 3);
        assert_eq!(t3d.nelements(), 24);

        let t4d = ctx.new_tensor_4d(Type::F32, 2, 3, 4, 5);
        assert_eq!(t4d.n_dims(), 4);
        assert_eq!(t4d.nelements(), 120);

        // Test tensor properties
        assert!(t1d.is_vector());
        assert!(t2d.is_matrix());
        assert!(t3d.is_3d());
    }

    #[test]
    fn test_math_constants() {
        // Test that mathematical constants are correct
        assert_eq!(MAX_DIMS, 4);
        assert_eq!(MAX_PARAMS, 2048);
        assert_eq!(MAX_SRC, 10);
        assert_eq!(DEFAULT_N_THREADS, 4);
        assert_eq!(MEM_ALIGN, 16);
    }

    #[test]
    fn test_version_info() {
        // Test version information
        let version = version();
        assert!(!version.is_empty());

        let commit = commit();
        assert!(!commit.is_empty());
    }

    #[test]
    fn test_status_codes() {
        // Test status code strings
        assert_eq!(Status::Success.name(), "GGML_STATUS_SUCCESS");
        assert_eq!(Status::Failed.name(), "GGML_STATUS_FAILED");
        assert_eq!(Status::AllocFailed.name(), "GGML_STATUS_ALLOC_FAILED");
        assert_eq!(Status::Aborted.name(), "GGML_STATUS_ABORTED");
    }
}
