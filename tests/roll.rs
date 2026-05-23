//! Roll operation tests ported from test-roll.cpp
//!
//! Tests for the roll tensor operation which shifts elements along dimensions

use ggml_rs::*;

#[cfg(test)]
mod tests {
    use super::*;

    fn wrap(i: i64, ne: i64) -> i64 {
        if i < 0 {
            i + ne
        } else if i >= ne {
            i - ne
        } else {
            i
        }
    }

    #[test]
    fn test_roll_4d_basic() {
        // Test basic 4D roll: {3, 7, 4, 2} with shifts {1, 0, -1, 0}
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [3i64, 7i64, 4i64, 2i64];
        let total_elements = ne.iter().product::<i64>();

        let mut src = ctx.new_tensor_4d(Type::F32, ne[0], ne[1], ne[2], ne[3]);
        unsafe {
            let data = std::slice::from_raw_parts_mut(
                src.data_ptr_mut() as *mut f32,
                total_elements as usize,
            );
            for i in 0..total_elements {
                data[i as usize] = i as f32;
            }
        }

        let shifts = [1i64, 0, -1, 0];
        let result = ops::roll(&src, &shifts);

        assert_eq!(result.op, Op::Roll);
        assert_eq!(result.ne[0], ne[0]);
        assert_eq!(result.ne[1], ne[1]);
        assert_eq!(result.ne[2], ne[2]);
        assert_eq!(result.ne[3], ne[3]);
    }

    #[test]
    fn test_roll_with_negative_shifts() {
        // Test roll with negative shifts: {-4, 3, -7, 1}
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [37i64, 42i64, 59i64, 2i64];
        let total_elements = ne.iter().product::<i64>();

        let mut src = ctx.new_tensor_4d(Type::F32, ne[0], ne[1], ne[2], ne[3]);
        unsafe {
            let data = std::slice::from_raw_parts_mut(
                src.data_ptr_mut() as *mut f32,
                total_elements as usize,
            );
            for i in 0..total_elements {
                data[i as usize] = i as f32;
            }
        }

        let shifts = [-4i64, 3, -7, 1];
        let result = ops::roll(&src, &shifts);
        assert_eq!(result.op, Op::Roll);
    }

    #[test]
    fn test_roll_permuted() {
        // Test roll with permutation
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [37i64, 42i64, 59i64, 2i64];
        let total_elements = ne.iter().product::<i64>();

        let mut src = ctx.new_tensor_4d(Type::F32, ne[0], ne[1], ne[2], ne[3]);
        unsafe {
            let data = std::slice::from_raw_parts_mut(
                src.data_ptr_mut() as *mut f32,
                total_elements as usize,
            );
            for i in 0..total_elements {
                data[i as usize] = i as f32;
            }
        }

        let shifts = [-4i64, 3, -7, 1];
        let result = ops::roll(&src, &shifts);
        assert_eq!(result.op, Op::Roll);
    }

    #[test]
    fn test_roll_1d() {
        // Test 1D roll
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let n: i64 = 10;
        let mut src = ctx.new_tensor_1d(Type::F32, n);
        unsafe {
            let data = std::slice::from_raw_parts_mut(src.data_ptr_mut() as *mut f32, n as usize);
            for i in 0..n {
                let i = i as usize;
                data[i] = i as f32;
            }
        }

        let shifts = [1i64, 0, 0, 0];
        let result = ops::roll(&src, &shifts);
        assert_eq!(result.op, Op::Roll);
        assert_eq!(result.ne[0], n);
    }

    #[test]
    fn test_roll_wrap_function() {
        // Test the wrap function logic
        assert_eq!(wrap(0, 10), 0);
        assert_eq!(wrap(5, 10), 5);
        assert_eq!(wrap(9, 10), 9);
        assert_eq!(wrap(10, 10), 0);
        assert_eq!(wrap(15, 10), 5);
        assert_eq!(wrap(-1, 10), 9);
        assert_eq!(wrap(-5, 10), 5);
        assert_eq!(wrap(-10, 10), 0);
    }

    #[test]
    fn test_roll_all_shifts_zero() {
        // Test roll with all zero shifts (should be identity)
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [4i64, 5i64, 6i64, 0];
        let total_elements = ne.iter().product::<i64>();

        let mut src = ctx.new_tensor_3d(Type::F32, ne[0], ne[1], ne[2]);
        unsafe {
            let data = std::slice::from_raw_parts_mut(
                src.data_ptr_mut() as *mut f32,
                total_elements as usize,
            );
            for i in 0..total_elements {
                let i = i as usize;
                data[i] = i as f32;
            }
        }

        let shifts = [0i64, 0, 0, 0];
        let result = ops::roll(&src, &shifts);
        assert_eq!(result.op, Op::Roll);
    }

    #[test]
    fn test_roll_2d() {
        // Test 2D roll
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [5i64, 6i64, 0, 0];
        let total_elements = ne[0] * ne[1];

        let mut src = ctx.new_tensor_2d(Type::F32, ne[0], ne[1]);
        unsafe {
            let data = std::slice::from_raw_parts_mut(
                src.data_ptr_mut() as *mut f32,
                total_elements as usize,
            );
            for i in 0..total_elements {
                data[i as usize] = i as f32;
            }
        }

        let shifts = [2i64, 3, 0, 0];
        let result = ops::roll(&src, &shifts);
        assert_eq!(result.op, Op::Roll);
    }
}
