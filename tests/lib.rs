//! Comprehensive test suite for ggml-rs
//!
//! Tests ported from the original ggml C++ test suite, covering:
//! - Tensor operations (add, mul, matmul, etc.)
//! - Quantization (Q4_0, Q8_0, K-quants, etc.)
//! - Tensor utilities (reshape, transpose, etc.)
//! - Context memory management
//! - Compute operations (vector ops, type conversions)
//! - Interpolation (upscale, downscale)
//! - Timestep embedding
//! - Roll operations
//! - Optimizers (AdamW, SGD)

mod arange;
mod conv;
mod interpolate;
mod ops;
mod opt;
mod quantize;
mod roll;
mod timestep_embedding;

#[cfg(test)]
mod integration {
    use ggml_rs::*;

    #[test]
    fn test_basic_workflow() {
        // Test the basic workflow: create context, create tensors, perform operations
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        // Create two 1D tensors
        let x = ctx.new_tensor_1d(Type::F32, 5);
        let y = ctx.new_tensor_1d(Type::F32, 5);

        // Perform addition
        let z = ops::add(&x, &y);
        assert_eq!(z.op, Op::Add);

        // Perform multiplication
        let w = ops::mul(&x, &y);
        assert_eq!(w.op, Op::Mul);

        // Test unary operations
        let abs_x = ops::abs(&x);
        assert_eq!(abs_x.op, Op::Unary);

        let neg_x = ops::neg(&x);
        assert_eq!(neg_x.op, Op::Unary);

        // Test reduction operations
        let sum_x = ops::sum(&x);
        assert_eq!(sum_x.op, Op::Sum);
        assert_eq!(sum_x.ne[0], 1);

        // Test normalization
        let norm_x = ops::norm(&x, 1e-5);
        assert_eq!(norm_x.op, Op::Norm);

        // Test reshape
        let x2 = ctx.new_tensor_2d(Type::F32, 2, 3);
        let reshaped = ops::reshape_1d(&x2, 6);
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
