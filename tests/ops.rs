//! Tests for tensor operations ported from the original ggml C++ test suite
//!
//! Covers: add, sub, mul, div, matmul, softmax, norm, reshape, and more

use ggml_rs::*;
use rand::Rng;

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_tensors(n: usize) -> (Tensor, Tensor) {
        let mut rng = rand::thread_rng();
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let n_i64 = n as i64;
        let mut x = ctx.new_tensor_1d(Type::F32, n_i64);
        let mut y = ctx.new_tensor_1d(Type::F32, n_i64);

        // Fill with random values
        let x_data = unsafe { std::slice::from_raw_parts_mut(x.data_ptr_mut() as *mut f32, n) };
        let y_data = unsafe { std::slice::from_raw_parts_mut(y.data_ptr_mut() as *mut f32, n) };

        for i in 0..n {
            x_data[i] = rng.gen_range(-1.0..1.0);
            y_data[i] = rng.gen_range(-1.0..1.0);
        }

        (x, y)
    }

    // ========================================================================
    // Binary operations (from test-backend-ops.cpp)
    // ========================================================================

    #[test]
    fn test_add() {
        let (x, y) = create_test_tensors(10);
        let result = ops::add(&x, &y);
        assert_eq!(result.op, Op::Add);
    }

    #[test]
    fn test_sub() {
        let (x, y) = create_test_tensors(10);
        let result = ops::sub(&x, &y);
        assert_eq!(result.op, Op::Sub);
    }

    #[test]
    fn test_mul() {
        let (x, y) = create_test_tensors(10);
        let result = ops::mul(&x, &y);
        assert_eq!(result.op, Op::Mul);
    }

    #[test]
    fn test_div() {
        let (x, y) = create_test_tensors(10);
        let result = ops::div(&x, &y);
        assert_eq!(result.op, Op::Div);
    }

    #[test]
    fn test_mul_mat() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let a = ctx.new_tensor_2d(Type::F32, 3, 4);
        let b = ctx.new_tensor_2d(Type::F32, 4, 5);
        let result = ops::mul_mat(&a, &b);
        assert_eq!(result.op, Op::MulMat);
    }

    #[test]
    fn test_out_prod() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let a = ctx.new_tensor_1d(Type::F32, 3);
        let b = ctx.new_tensor_1d(Type::F32, 4);
        let result = ops::out_prod(&a, &b);
        assert_eq!(result.op, Op::OutProd);
    }

    #[test]
    fn test_scale() {
        let (x, _) = create_test_tensors(10);
        let result = ops::scale(&x, 2.0);
        assert_eq!(result.op, Op::Scale);

        let result_inplace = ops::scale_inplace(&x, 2.0);
        assert_eq!(result_inplace.op, Op::Scale);

        let result_bias = ops::scale_bias(&x, 2.0, 1.0);
        assert_eq!(result_bias.op, Op::Scale);
    }

    #[test]
    fn test_clamp() {
        let (x, _) = create_test_tensors(10);
        let result = ops::clamp(&x, -1.0, 1.0);
        assert_eq!(result.op, Op::Clamp);
    }

    #[test]
    fn test_softmax() {
        let (x, _) = create_test_tensors(10);
        let result = ops::softmax(&x);
        assert_eq!(result.op, Op::Softmax);
    }

    #[test]
    fn test_diag_mask() {
        let (x, _) = create_test_tensors(10);
        let result = ops::diag_mask_inf(&x, 0);
        assert_eq!(result.op, Op::DiagMaskInf);

        let result = ops::diag_mask_zero(&x, 0);
        assert_eq!(result.op, Op::DiagMaskZero);
    }

    #[test]
    fn test_rope() {
        let (x, _) = create_test_tensors(10);
        let result = ops::rope(&x, 10, 0, 0, 1.0);
        assert_eq!(result.op, Op::RoPE);
    }

    #[test]
    fn test_leaky_relu() {
        let (x, _) = create_test_tensors(10);
        let result = ops::leaky_relu(&x, 0.01, false);
        assert_eq!(result.op, Op::LeakyRelu);
    }

    #[test]
    fn test_repeat() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let a = ctx.new_tensor_1d(Type::F32, 5);
        let b = ctx.new_tensor_1d(Type::F32, 10);
        let result = ops::repeat(&a, &b);
        assert_eq!(result.op, Op::Repeat);
    }

    #[test]
    fn test_concat() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let a = ctx.new_tensor_1d(Type::F32, 5);
        let b = ctx.new_tensor_1d(Type::F32, 5);
        let result = ops::concat(&a, &b, 0);
        assert_eq!(result.op, Op::Concat);
    }

    #[test]
    fn test_topk() {
        let (x, _) = create_test_tensors(10);
        let result = ops::top_k(&x, 3);
        assert_eq!(result.op, Op::TopK);
    }

    #[test]
    fn test_argsort() {
        let (x, _) = create_test_tensors(10);
        let result = ops::argsort(&x, 0, true);
        assert_eq!(result.op, Op::Argsort);
    }

    #[test]
    fn test_fill() {
        let (x, _) = create_test_tensors(10);
        let result = ops::fill(&x, 0.5);
        assert_eq!(result.op, Op::Fill);
    }

    #[test]
    fn test_pad() {
        let (x, _) = create_test_tensors(10);
        let padding = [0i64; 8];
        let result = ops::pad(&x, &padding);
        assert_eq!(result.op, Op::Pad);
    }

    #[test]
    fn test_pad_reflect_1d() {
        let (x, _) = create_test_tensors(10);
        let padding = [2i64, 2];
        let result = ops::pad_reflect_1d(&x, &padding);
        assert_eq!(result.op, Op::PadReflect1D);
    }

    #[test]
    fn test_roll() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let x = ctx.new_tensor_1d(Type::F32, 10);
        let shifts = [1i64, 0, 0, 0];
        let result = ops::roll(&x, &shifts);
        assert_eq!(result.op, Op::Roll);
    }

    #[test]
    fn test_arange() {
        let result = ops::arange(0.0, 10.0, 1.0);
        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 10);
    }

    #[test]
    fn test_sqr() {
        let (x, _) = create_test_tensors(10);
        let result = ops::sqr(&x);
        assert_eq!(result.op, Op::Sqr);
    }

    #[test]
    fn test_sqrt() {
        let (x, _) = create_test_tensors(10);
        let result = ops::sqrt(&x);
        assert_eq!(result.op, Op::Sqrt);
    }

    #[test]
    fn test_log() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        // Create tensor with positive values
        let mut x = ctx.new_tensor_1d(Type::F32, 10);
        unsafe {
            let data = std::slice::from_raw_parts_mut(x.data_ptr_mut() as *mut f32, 10);
            for i in 0..10 {
                data[i] = (i as f32) + 1.0; // Positive values for log
            }
        }

        let result = ops::log(&x);
        assert_eq!(result.op, Op::Log);
    }

    #[test]
    fn test_sin_cos() {
        let (x, _) = create_test_tensors(10);
        let result_sin = ops::sin(&x);
        assert_eq!(result_sin.op, Op::Sin);

        let result_cos = ops::cos(&x);
        assert_eq!(result_cos.op, Op::Cos);
    }

    // ========================================================================
    // Unary operations
    // ========================================================================

    #[test]
    fn test_unary_ops() {
        let (x, _) = create_test_tensors(10);

        let result = ops::abs(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::sgn(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::neg(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::step(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::tanh(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::elu(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::relu(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::sigmoid(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::gelu(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::silu(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::exp(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::expm1(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::softplus(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::floor(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::ceil(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::round(&x);
        assert_eq!(result.op, Op::Unary);

        let result = ops::trunc(&x);
        assert_eq!(result.op, Op::Unary);
    }

    // ========================================================================
    // Reduction operations
    // ========================================================================

    #[test]
    fn test_sum() {
        let (x, _) = create_test_tensors(10);
        let result = ops::sum(&x);
        assert_eq!(result.op, Op::Sum);
        assert_eq!(result.ne[0], 1);
    }

    #[test]
    fn test_sum_rows() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let x = ctx.new_tensor_2d(Type::F32, 3, 4);
        let result = ops::sum_rows(&x);
        assert_eq!(result.op, Op::SumRows);
    }

    #[test]
    fn test_cumsum() {
        let (x, _) = create_test_tensors(10);
        let result = ops::cumsum(&x);
        assert_eq!(result.op, Op::Cumsum);
    }

    #[test]
    fn test_mean() {
        let (x, _) = create_test_tensors(10);
        let result = ops::mean(&x);
        assert_eq!(result.op, Op::Mean);
    }

    #[test]
    fn test_argmax() {
        let (x, _) = create_test_tensors(10);
        let result = ops::argmax(&x);
        assert_eq!(result.op, Op::Argmax);
    }

    #[test]
    fn test_count_equal() {
        let (x, y) = create_test_tensors(10);
        let result = ops::count_equal(&x, &y);
        assert_eq!(result.op, Op::CountEqual);
    }

    // ========================================================================
    // Normalization operations
    // ========================================================================

    #[test]
    fn test_norm_ops() {
        let (x, _) = create_test_tensors(10);

        let result = ops::norm(&x, 1e-5);
        assert_eq!(result.op, Op::Norm);

        let result = ops::norm_inplace(&x, 1e-5);
        assert_eq!(result.op, Op::Norm);

        let result = ops::rms_norm(&x, 1e-5);
        assert_eq!(result.op, Op::RMSNorm);

        let result = ops::rms_norm_inplace(&x, 1e-5);
        assert_eq!(result.op, Op::RMSNorm);

        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let x3d = ctx.new_tensor_3d(Type::F32, 2, 3, 4);
        let result = ops::group_norm(&x3d, 2, 1e-5);
        assert_eq!(result.op, Op::GroupNorm);

        let result = ops::group_norm_inplace(&x3d, 2, 1e-5);
        assert_eq!(result.op, Op::GroupNorm);

        let result = ops::l2_norm(&x, 1e-5);
        assert_eq!(result.op, Op::L2Norm);

        let result = ops::l2_norm_inplace(&x, 1e-5);
        assert_eq!(result.op, Op::L2Norm);
    }

    // ========================================================================
    // Reshape and view operations
    // ========================================================================

    #[test]
    fn test_reshape_ops() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let x = ctx.new_tensor_2d(Type::F32, 3, 4);

        let result = ops::reshape_1d(&x, 12);
        assert_eq!(result.op, Op::Reshape);

        let result = ops::reshape_2d(&x, 4, 3);
        assert_eq!(result.op, Op::Reshape);

        let result = ops::reshape_3d(&x, 2, 3, 2);
        assert_eq!(result.op, Op::Reshape);

        let result = ops::reshape_4d(&x, 2, 2, 3, 1);
        assert_eq!(result.op, Op::Reshape);
    }

    #[test]
    fn test_view_ops() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let x = ctx.new_tensor_2d(Type::F32, 4, 4);

        let result = ops::view_1d(&x, 2, 0);
        assert_eq!(result.op, Op::View);

        let result = ops::view_2d(&x, 2, 2, 4 * 4, 0);
        assert_eq!(result.op, Op::View);

        let x3d = ctx.new_tensor_3d(Type::F32, 2, 3, 4);
        let result = ops::view_3d(&x3d, 2, 2, 2, 24, 24, 0);
        assert_eq!(result.op, Op::View);
    }

    #[test]
    fn test_permute_transpose() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let x = ctx.new_tensor_2d(Type::F32, 3, 4);

        let result = ops::permute(&x, 1, 0, 2, 3);
        assert_eq!(result.op, Op::Permute);

        let result = ops::transpose(&x);
        assert_eq!(result.op, Op::Transpose);
    }

    #[test]
    fn test_get_rows() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let a = ctx.new_tensor_2d(Type::F32, 10, 4);
        let b = ctx.new_tensor_1d(Type::I32, 5);
        let result = ops::get_rows(&a, &b);
        assert_eq!(result.op, Op::GetRows);
    }

    // ========================================================================
    // GLU operations
    // ========================================================================

    #[test]
    fn test_glu_ops() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let x = ctx.new_tensor_2d(Type::F32, 2, 4); // Even dimension for GLU

        let result = ops::reglu(&x);
        assert_eq!(result.op, Op::GLU);

        let result = ops::geglu(&x);
        assert_eq!(result.op, Op::GLU);

        let result = ops::swiglu(&x);
        assert_eq!(result.op, Op::GLU);
    }

    // ========================================================================
    // Test all operation names
    // ========================================================================

    #[test]
    fn test_op_names() {
        // Test that all operations have valid names
        let ops = [
            Op::None,
            Op::Dup,
            Op::Add,
            Op::Sub,
            Op::Mul,
            Op::Div,
            Op::Sum,
            Op::Mean,
            Op::Norm,
            Op::RMSNorm,
            Op::Softmax,
            Op::MulMat,
            Op::Scale,
            Op::Reshape,
            Op::Transpose,
        ];

        for op in ops {
            let name = op.name();
            assert!(!name.is_empty(), "Operation {:?} has empty name", op);
        }
    }

    #[test]
    fn test_op_symbols() {
        // Test that all operations have valid symbols
        let ops = [
            Op::Add,
            Op::Mul,
            Op::Div,
            Op::Sub,
            Op::Sum,
            Op::Norm,
            Op::Softmax,
        ];

        for op in ops {
            let symbol = op.symbol();
            assert!(!symbol.is_empty(), "Operation {:?} has empty symbol", op);
        }
    }
}
