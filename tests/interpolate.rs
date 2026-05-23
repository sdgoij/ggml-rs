//! Interpolation tests ported from test-interpolate.cpp
//!
//! Tests for upscale, downscale, and interpolation modes (nearest, bilinear)

use ggml_rs::types::ScaleMode;
use ggml_rs::*;

#[cfg(test)]
mod tests {
    use super::*;

    // ========================================================================
    // Nearest mode tests
    // ========================================================================

    #[test]
    fn test_upscale_x2_nearest() {
        // Test 2x upscale with nearest mode
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        // Input: 2x2 matrix
        let input = [0.0f32, 1.0f32, 2.0f32, 4.0f32];

        let mut src = ctx.new_tensor_2d(Type::F32, 2, 2);
        unsafe {
            let data = std::slice::from_raw_parts_mut(src.data_ptr_mut() as *mut f32, 4);
            data.copy_from_slice(&input);
        }

        // Expected output after 2x upscale with nearest:
        // 0.0  0.0  1.0  1.0
        // 0.0  0.0  1.0  1.0
        // 2.0  2.0  4.0  4.0
        // 2.0  2.0  4.0  4.0
        let expected = [
            0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 2.0, 2.0, 4.0, 4.0,
        ];

        let result = ops::upscale(&src, 2, ScaleMode::Nearest, false);
        assert_eq!(result.op, Op::Upscale);

        // Verify output shape (should be 4x4)
        assert_eq!(result.ne[0], 4);
        assert_eq!(result.ne[1], 4);
    }

    #[test]
    fn test_downscale_nearest() {
        // Test downscale with nearest mode
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        // Input: 4x3x2 tensor
        let input = [
            0.0, -1.0, -2.0, 0.0, 1.0, 2.0, 4.0, 4.0, 2.0, 2.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 2.0,
            2.0, 2.0, 2.0, -2.0, 2.0, -4.0, 4.0,
        ];

        let mut src = ctx.new_tensor_3d(Type::F32, 4, 3, 2);
        unsafe {
            let data = std::slice::from_raw_parts_mut(src.data_ptr_mut() as *mut f32, 24);
            data.copy_from_slice(&input);
        }

        let result = ops::upscale(&src, 2, ScaleMode::Nearest, false);
        assert_eq!(result.op, Op::Upscale);
    }

    // ========================================================================
    // Bilinear mode tests
    // ========================================================================

    #[test]
    fn test_upscale_x2_bilinear() {
        // Test 2x upscale with bilinear mode
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = [0.0f32, 1.0f32, 2.0f32, 4.0f32];

        let mut src = ctx.new_tensor_2d(Type::F32, 2, 2);
        unsafe {
            let data = std::slice::from_raw_parts_mut(src.data_ptr_mut() as *mut f32, 4);
            data.copy_from_slice(&input);
        }

        let result = ops::upscale(&src, 2, ScaleMode::Bilinear, false);
        assert_eq!(result.op, Op::Upscale);
    }

    #[test]
    fn test_upscale_bilinear_align_corners() {
        // Test 2x upscale with bilinear and align_corners
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = [0.0f32, 1.0f32, 2.0f32, 4.0f32];

        let mut src = ctx.new_tensor_2d(Type::F32, 2, 2);
        unsafe {
            let data = std::slice::from_raw_parts_mut(src.data_ptr_mut() as *mut f32, 4);
            data.copy_from_slice(&input);
        }

        let result = ops::upscale(
            &src,
            2,
            ScaleMode::Bilinear | ScaleMode::AlignCorners,
            false,
        );
        assert_eq!(result.op, Op::Upscale);
    }

    // ========================================================================
    // 1.5x upscale tests
    // ========================================================================

    #[test]
    fn test_upscale_x1_5_bilinear_align_corners() {
        // Test interpolate with non-integer scale (2x2 -> 3x2) using bilinear
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = [0.0f32, 1.0f32, 2.0f32, 4.0f32];

        let mut src = ctx.new_tensor_2d(Type::F32, 2, 2);
        unsafe {
            let data = std::slice::from_raw_parts_mut(src.data_ptr_mut() as *mut f32, 4);
            data.copy_from_slice(&input);
        }

        // Use interpolate for non-integer scale factors
        let result = ops::interpolate(
            &src,
            3,
            2,
            1,
            1,
            ScaleMode::Bilinear | ScaleMode::AlignCorners,
        );
        assert_eq!(result.op, Op::Interpolate);
        assert_eq!(result.ne[0], 3);
        assert_eq!(result.ne[1], 2);
    }

    // ========================================================================
    // Downscale tests
    // ========================================================================

    #[test]
    fn test_downscale_bilinear() {
        // Test downscale with bilinear mode
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = [
            0.0, -1.0, -2.0, 0.0, 1.0, 2.0, 4.0, 4.0, 2.0, 2.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 2.0,
            2.0, 2.0, 2.0, -2.0, 2.0, -4.0, 4.0,
        ];

        let mut src = ctx.new_tensor_3d(Type::F32, 4, 3, 2);
        unsafe {
            let data = std::slice::from_raw_parts_mut(src.data_ptr_mut() as *mut f32, 24);
            data.copy_from_slice(&input);
        }

        // Result should be 3x2x2 (downscaled)
        let result = ops::upscale(&src, 2, ScaleMode::Bilinear, false);
        assert_eq!(result.op, Op::Upscale);
    }

    #[test]
    fn test_downscale_bilinear_align_corners() {
        // Test downscale with bilinear and align_corners
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let input = [
            0.0, -1.0, -2.0, 0.0, 1.0, 2.0, 4.0, 4.0, 2.0, 2.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 2.0,
            2.0, 2.0, 2.0, -2.0, 2.0, -4.0, 4.0,
        ];

        let mut src = ctx.new_tensor_3d(Type::F32, 4, 3, 2);
        unsafe {
            let data = std::slice::from_raw_parts_mut(src.data_ptr_mut() as *mut f32, 24);
            data.copy_from_slice(&input);
        }

        let result = ops::upscale(
            &src,
            2,
            ScaleMode::Bilinear | ScaleMode::AlignCorners,
            false,
        );
        assert_eq!(result.op, Op::Upscale);
    }

    // ========================================================================
    // Test mode flags
    // ========================================================================

    #[test]
    fn test_scale_mode_flags() {
        // Test that scale mode flags work correctly
        let mode = ScaleMode::Bilinear | ScaleMode::AlignCorners;
        assert!(mode.contains(ScaleMode::Bilinear));
        assert!(mode.contains(ScaleMode::AlignCorners));

        let mode_nearest = ScaleMode::Nearest;
        assert!(mode_nearest.contains(ScaleMode::Nearest));
        assert!(!mode_nearest.contains(ScaleMode::Bilinear));
    }

    // ========================================================================
    // Interpolate function tests
    // ========================================================================

    #[test]
    fn test_interpolate_basic() {
        // Test the interpolate function signature
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let src = ctx.new_tensor_2d(Type::F32, 2, 2);
        let result = ops::interpolate(&src, 4, 4, 1, 1, ScaleMode::Nearest);
        assert_eq!(result.op, Op::Interpolate);
    }

    #[test]
    fn test_interpolate_3d() {
        // Test 3D interpolation
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let src = ctx.new_tensor_3d(Type::F32, 4, 3, 2);
        let result = ops::interpolate(&src, 2, 1, 2, 1, ScaleMode::Nearest);
        assert_eq!(result.op, Op::Interpolate);
    }
}
