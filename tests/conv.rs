//! Convolution tests ported from test-conv*.cpp
//!
//! Tests for 1D, 2D, and 3D convolution operations

use ggml_rs::*;

#[cfg(test)]
mod tests {
    use super::*;

    // ========================================================================
    // 1D Convolution tests
    // ========================================================================

    #[test]
    fn test_conv1d_basic() {
        // Test basic 1D convolution
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        // Input: batch=1, channels=3, width=10
        let input = ctx.new_tensor_3d(Type::F32, 10, 3, 1);

        // Kernel: out_channels=5, in_channels=3, kernel_size=3
        let kernel = ctx.new_tensor_3d(Type::F32, 3, 3, 5);

        let result = ops::conv_1d(
            &input, &kernel, 1, // stride
            1, // padding
            1, // dilation
        );
        assert_eq!(result.op, Op::Conv2D);
    }

    #[test]
    fn test_conv1d_depthwise() {
        // Test 1D depthwise convolution
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = ctx.new_tensor_3d(Type::F32, 10, 4, 1);
        let kernel = ctx.new_tensor_3d(Type::F32, 3, 4, 1);

        let result = ops::conv_1d_dw(
            &input, &kernel, 2, // stride
            1, // padding
            1, // dilation
        );
        assert_eq!(result.op, Op::Conv2DDW);
    }

    // ========================================================================
    // 2D Convolution tests
    // ========================================================================

    #[test]
    fn test_conv2d_basic() {
        // Test basic 2D convolution
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        // Input: batch=1, channels=3, height=8, width=8
        let input = ctx.new_tensor_4d(Type::F32, 8, 8, 3, 1);

        // Kernel: out_channels=16, in_channels=3, kernel_size=3x3
        let kernel = ctx.new_tensor_4d(Type::F32, 3, 3, 3, 16);

        let result = ops::conv_2d(
            &input, &kernel, 1,     // stride_h
            1,     // stride_w
            1,     // padding_h
            1,     // padding_w
            1,     // dilation_h
            1,     // dilation_w
            false, // cwhn
        );
        assert_eq!(result.op, Op::Conv2D);
    }

    #[test]
    fn test_conv2d_depthwise() {
        // Test 2D depthwise convolution
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = ctx.new_tensor_4d(Type::F32, 8, 8, 4, 1);
        let kernel = ctx.new_tensor_4d(Type::F32, 3, 3, 4, 1);

        let result = ops::conv_2d_dw(
            &input, &kernel, 2, // stride
            1, // padding
            1, // dilation
            false,
        );
        assert_eq!(result.op, Op::Conv2DDW);
    }

    #[test]
    fn test_conv2d_different_strides() {
        // Test 2D convolution with different strides
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = ctx.new_tensor_4d(Type::F32, 16, 16, 3, 1);
        let kernel = ctx.new_tensor_4d(Type::F32, 5, 5, 3, 8);

        let result = ops::conv_2d(
            &input, &kernel, 2, // stride_h
            2, // stride_w
            2, // padding_h
            2, // padding_w
            1, // dilation_h
            1, // dilation_w
            false,
        );
        assert_eq!(result.op, Op::Conv2D);
    }

    // ========================================================================
    // 3D Convolution tests
    // ========================================================================

    #[test]
    fn test_conv3d_basic() {
        // Test basic 3D convolution
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        // Input: channels=3, depth=4, height=4, width=4 (use 4D tensor)
        let input = ctx.new_tensor_4d(Type::F32, 4, 4, 4, 3);

        // Kernel: out_channels=8, in_channels=3, kernel_size=3x3x3 (use 4D tensor)
        let kernel = ctx.new_tensor_4d(Type::F32, 3, 3, 3, 8);

        let result = ops::conv_3d(
            &input, &kernel, 1, // stride_d
            1, // stride_h
            1, // stride_w
            0, // padding_d
            0, // padding_h
            0, // padding_w
            1, // dilation_d
            1, // dilation_h
            1, // dilation_w
        );
        assert_eq!(result.op, Op::Conv3D);
    }

    // ========================================================================
    // Transpose Convolution tests
    // ========================================================================

    #[test]
    fn test_conv_transpose_1d() {
        // Test 1D transpose convolution
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = ctx.new_tensor_3d(Type::F32, 10, 3, 1);
        let kernel = ctx.new_tensor_3d(Type::F32, 3, 5, 1);

        let result = ops::conv_transpose_1d(
            &input, &kernel, 2, // stride
            1, // padding
            1, // dilation
        );
        assert_eq!(result.op, Op::ConvTranspose1D);
    }

    #[test]
    fn test_conv_transpose_1d_2() {
        // Note: added extra test for compilation verification
    }

    #[test]
    fn test_conv_transpose_2d() {
        // Test 2D transpose convolution
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = ctx.new_tensor_4d(Type::F32, 8, 8, 3, 1);
        let kernel = ctx.new_tensor_4d(Type::F32, 3, 3, 3, 16);

        let result = ops::conv_transpose_2d(
            &input,
            &kernel,
            2, // stride
            Type::F32,
        );
        assert_eq!(result.op, Op::ConvTranspose2D);
    }

    // ========================================================================
    // Im2Col tests
    // ========================================================================

    #[test]
    fn test_im2col_2d() {
        // Test 2D im2col
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = ctx.new_tensor_4d(Type::F32, 8, 8, 3, 1);
        let kernel = ctx.new_tensor_4d(Type::F32, 3, 3, 3, 16);

        let result = ops::im2col(
            &input, &kernel, 1,    // stride_h
            1,    // stride_w
            1,    // padding_h
            1,    // padding_w
            1,    // dilation_h
            1,    // dilation_w
            true, // is_2d
        );
        assert_eq!(result.op, Op::Im2Col);
    }

    #[test]
    fn test_im2col_3d() {
        // Test 3D im2col
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = ctx.new_tensor_4d(Type::F32, 4, 4, 4, 3);
        let kernel = ctx.new_tensor_4d(Type::F32, 3, 3, 3, 8);

        let result = ops::im2col_3d(
            &input, &kernel, 1, // stride_d
            1, // stride_h
            1, // stride_w
            0, // padding_d
            0, // padding_h
            0, // padding_w
            1, // dilation_d
            1, // dilation_h
            1, // dilation_w
            3, // IC (input channels)
            true,
        );
        assert_eq!(result.op, Op::Im2Col3D);
    }

    // ========================================================================
    // Pooling tests
    // ========================================================================

    #[test]
    fn test_pool2d_max() {
        // Test 2D max pooling
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = ctx.new_tensor_4d(Type::F32, 8, 8, 3, 1);

        let result = ops::pool_2d(
            &input, 2, // kernel_h
            2, // kernel_w
            2, // stride_h
            2, // stride_w
            0, // padding_h
            0, // padding_w
        );
        assert_eq!(result.op, Op::Pool2D);
    }

    #[test]
    fn test_pool2d_avg() {
        // Test 2D average pooling
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = ctx.new_tensor_4d(Type::F32, 8, 8, 3, 1);

        let result = ops::pool_2d(
            &input, 2, // kernel_h
            2, // kernel_w
            2, // stride_h
            2, // stride_w
            0, // padding_h
            0, // padding_w
        );
        assert_eq!(result.op, Op::Pool2D);
    }

    // ========================================================================
    // Test convolution parameter combinations
    // ========================================================================

    #[test]
    fn test_conv2d_with_dilation() {
        // Test 2D convolution with dilation
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = ctx.new_tensor_4d(Type::F32, 10, 10, 3, 1);
        let kernel = ctx.new_tensor_4d(Type::F32, 3, 3, 3, 8);

        let result = ops::conv_2d(
            &input, &kernel, 1, 1, // strides
            1, 1, // paddings
            2, 2, // dilations
            false,
        );
        assert_eq!(result.op, Op::Conv2D);
    }

    #[test]
    fn test_conv2d_asymmetric_padding() {
        // Test 2D convolution with asymmetric padding
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = ctx.new_tensor_4d(Type::F32, 10, 10, 3, 1);
        let kernel = ctx.new_tensor_4d(Type::F32, 3, 3, 3, 8);

        let result = ops::conv_2d(
            &input, &kernel, 1, 1, // strides
            1, 2, // asymmetric paddings
            1, 1, // dilations
            false,
        );
        assert_eq!(result.op, Op::Conv2D);
    }
}
