//! Optimizer tests ported from test-opt.cpp
//!
//! Tests for optimization algorithms including AdamW and SGD

use ggml_rs::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_opt_step_adamw() {
        // Test AdamW optimizer step
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [10i64, 0, 0, 0];
        let mut param = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad_m = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad_v = ctx.new_tensor_1d(Type::F32, ne[0]);

        // Initialize with values
        unsafe {
            let ne_usize = ne[0] as usize;
            let param_data =
                std::slice::from_raw_parts_mut(param.data_ptr_mut() as *mut f32, ne_usize);
            let grad_data =
                std::slice::from_raw_parts_mut(grad.data_ptr_mut() as *mut f32, ne_usize);
            let m_data =
                std::slice::from_raw_parts_mut(grad_m.data_ptr_mut() as *mut f32, ne_usize);
            let v_data =
                std::slice::from_raw_parts_mut(grad_v.data_ptr_mut() as *mut f32, ne_usize);

            for i in 0..ne_usize {
                param_data[i] = 1.0;
                grad_data[i] = 0.1;
                m_data[i] = 0.0;
                v_data[i] = 0.0;
            }
        }

        // Call AdamW step
        let result = ops::opt_step_adamw(
            &mut param, &grad, &grad_m, &grad_v, 0.01,  // lr
            0.9,   // beta1
            0.999, // beta2
            1e-8,  // eps
            0.01,  // weight_decay
            1,     // adamw
            false, // decay_time
        );
        assert_eq!(result.op, Op::OptStepAdamW);
    }

    #[test]
    fn test_opt_step_sgd() {
        // Test SGD optimizer step
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [10i64, 0, 0, 0];
        let mut param = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad = ctx.new_tensor_1d(Type::F32, ne[0]);

        unsafe {
            let ne_usize = ne[0] as usize;
            let param_data =
                std::slice::from_raw_parts_mut(param.data_ptr_mut() as *mut f32, ne_usize);
            let grad_data =
                std::slice::from_raw_parts_mut(grad.data_ptr_mut() as *mut f32, ne_usize);

            for i in 0..ne_usize {
                param_data[i] = 1.0;
                grad_data[i] = 0.1;
            }
        }

        // Call SGD step
        let result = ops::opt_step_sgd(
            &mut param, &grad, 0.01,  // lr
            false, // momentum
            0.0,   // decay
            false, // weight_decay
        );
        assert_eq!(result.op, Op::OptStepSGD);
    }

    #[test]
    fn test_opt_step_adamw_2d() {
        // Test AdamW with 2D tensor
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [4i64, 5i64, 0, 0];
        let mut param = ctx.new_tensor_2d(Type::F32, ne[0], ne[1]);
        let mut grad = ctx.new_tensor_2d(Type::F32, ne[0], ne[1]);
        let mut grad_m = ctx.new_tensor_2d(Type::F32, ne[0], ne[1]);
        let mut grad_v = ctx.new_tensor_2d(Type::F32, ne[0], ne[1]);

        let nelements = ne[0] * ne[1];
        let nelements_usize = nelements as usize;
        unsafe {
            let param_data =
                std::slice::from_raw_parts_mut(param.data_ptr_mut() as *mut f32, nelements_usize);
            let grad_data =
                std::slice::from_raw_parts_mut(grad.data_ptr_mut() as *mut f32, nelements_usize);
            let m_data =
                std::slice::from_raw_parts_mut(grad_m.data_ptr_mut() as *mut f32, nelements_usize);
            let v_data =
                std::slice::from_raw_parts_mut(grad_v.data_ptr_mut() as *mut f32, nelements_usize);

            for i in 0..nelements_usize {
                param_data[i] = 1.0;
                grad_data[i] = 0.1;
                m_data[i] = 0.0;
                v_data[i] = 0.0;
            }
        }

        let result = ops::opt_step_adamw(
            &mut param, &grad, &grad_m, &grad_v, 0.01, 0.9, 0.999, 1e-8, 0.01, 1, false,
        );
        assert_eq!(result.op, Op::OptStepAdamW);
    }

    #[test]
    fn test_opt_step_sgd_momentum() {
        // Test SGD with momentum
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [10i64, 0, 0, 0];
        let mut param = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad = ctx.new_tensor_1d(Type::F32, ne[0]);

        unsafe {
            let ne_usize = ne[0] as usize;
            let param_data =
                std::slice::from_raw_parts_mut(param.data_ptr_mut() as *mut f32, ne_usize);
            let grad_data =
                std::slice::from_raw_parts_mut(grad.data_ptr_mut() as *mut f32, ne_usize);

            for i in 0..ne_usize {
                param_data[i] = 1.0;
                grad_data[i] = 0.1;
            }
        }

        let result = ops::opt_step_sgd(
            &mut param, &grad, 0.01, true, // momentum enabled
            0.9,  // momentum value
            false,
        );
        assert_eq!(result.op, Op::OptStepSGD);
    }

    #[test]
    fn test_opt_step_adamw_params() {
        // Test with different optimizer parameters
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [8i64, 0, 0, 0];
        let mut param = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad_m = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad_v = ctx.new_tensor_1d(Type::F32, ne[0]);

        unsafe {
            let ne_usize = ne[0] as usize;
            let param_data =
                std::slice::from_raw_parts_mut(param.data_ptr_mut() as *mut f32, ne_usize);
            let grad_data =
                std::slice::from_raw_parts_mut(grad.data_ptr_mut() as *mut f32, ne_usize);

            for i in 0..ne_usize {
                param_data[i] = 0.5;
                grad_data[i] = -0.2;
            }
        }

        // Test with larger learning rate
        let result = ops::opt_step_adamw(
            &mut param, &grad, &grad_m, &grad_v, 0.1,   // larger lr
            0.95,  // beta1
            0.999, // beta2
            1e-7,  // larger eps
            0.1,   // larger weight_decay
            1, false,
        );
        assert_eq!(result.op, Op::OptStepAdamW);
    }

    #[test]
    fn test_opt_step_sgd_weight_decay() {
        // Test SGD with weight decay
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let ne = [5i64, 0, 0, 0];
        let mut param = ctx.new_tensor_1d(Type::F32, ne[0]);
        let mut grad = ctx.new_tensor_1d(Type::F32, ne[0]);

        unsafe {
            let ne_usize = ne[0] as usize;
            let param_data =
                std::slice::from_raw_parts_mut(param.data_ptr_mut() as *mut f32, ne_usize);
            let grad_data =
                std::slice::from_raw_parts_mut(grad.data_ptr_mut() as *mut f32, ne_usize);

            for i in 0..ne_usize {
                param_data[i] = 1.0;
                grad_data[i] = 0.1;
            }
        }

        let result = ops::opt_step_sgd(
            &mut param, &grad, 0.01, false, 0.0, true, // weight_decay enabled
        );
        assert_eq!(result.op, Op::OptStepSGD);
    }
}
