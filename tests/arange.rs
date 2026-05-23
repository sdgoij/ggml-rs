//! Arange operation tests ported from test-arange.c
//!
//! Tests for the arange tensor operation which creates a range of values

use ggml_rs::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arange_basic() {
        // Test basic arange: arange(0, 3, 1) = [0, 1, 2]
        let result = ops::arange(0.0, 3.0, 1.0);

        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 3);
    }

    #[test]
    fn test_arange_custom_step() {
        // Test arange with custom step
        let result = ops::arange(0.0, 1.0, 0.2);

        assert_eq!(result.op, Op::Arange);
        // Number of elements = ceil((stop - start) / step)
        assert_eq!(result.ne[0], 5);
    }

    #[test]
    fn test_arange_negative_start() {
        // Test arange with negative start
        let result = ops::arange(-2.0, 2.0, 1.0);

        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 4);
    }

    #[test]
    fn test_arange_reverse() {
        // Test arange with negative step (reverse)
        let result = ops::arange(2.0, -1.0, -1.0);

        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 4);
    }

    #[test]
    fn test_arange_float_step() {
        // Test arange with floating point step
        let result = ops::arange(0.0, 1.0, 0.25);

        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 4);
    }

    #[test]
    fn test_arange_single_element() {
        // Test arange that produces single element
        let result = ops::arange(0.0, 1.0, 1.0);

        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 1);
    }

    #[test]
    fn test_arange_large_range() {
        // Test arange with large range
        let result = ops::arange(0.0, 100.0, 1.0);

        assert_eq!(result.op, Op::Arange);
        assert_eq!(result.ne[0], 100);
    }

    #[test]
    fn test_arange_type() {
        // Test arange with different output types
        let result_f32 = ops::arange(0.0, 5.0, 1.0);
        assert_eq!(result_f32.type_, Type::F32);

        let result_i32 = ops::arange_type(Type::I32, 0.0, 5.0, 1.0);
        assert_eq!(result_i32.type_, Type::I32);
        assert_eq!(result_i32.op, Op::Arange);
    }

    #[test]
    fn test_arange_equal_bounds() {
        // Test arange with equal start and stop
        let result = ops::arange(1.0, 1.0, 1.0);

        assert_eq!(result.op, Op::Arange);
        // When start == stop, result is empty or single element depending on implementation
    }

    #[test]
    fn test_arange_zero_step() {
        // Test edge case with zero step
        let result = ops::arange(0.0, 0.0, 0.0);

        assert_eq!(result.op, Op::Arange);
    }
}
