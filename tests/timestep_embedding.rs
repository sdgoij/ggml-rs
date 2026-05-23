//! Timestep embedding tests ported from test-timestep_embedding.cpp
//!
//! Tests for sinusoidal timestep embeddings used in diffusion models

use ggml_rs::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_timestep_embedding_shape() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        // Create timesteps tensor with 2 values
        let mut timesteps = ctx.new_tensor_1d(Type::F32, 2);
        unsafe {
            let data = std::slice::from_raw_parts_mut(timesteps.data_ptr_mut() as *mut f32, 2);
            data[0] = 12.0;
            data[1] = 24.0;
        }

        // Call timestep embedding
        let dim = 15;
        let max_period = 10000;
        let result = ops::timestep_embedding(&timesteps, dim, max_period);

        // Output shape should be [dim, num_timesteps]
        assert_eq!(result.op, Op::TimestepEmbedding);
        assert_eq!(result.ne[0], dim as i64);
        assert_eq!(result.ne[1], 2);
    }

    #[test]
    fn test_timestep_embedding_dim_even() {
        // Test with even dimension
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let mut timesteps = ctx.new_tensor_1d(Type::F32, 1);
        unsafe {
            let data = std::slice::from_raw_parts_mut(timesteps.data_ptr_mut() as *mut f32, 1);
            data[0] = 100.0;
        }

        let result = ops::timestep_embedding(&timesteps, 8, 10000);
        assert_eq!(result.ne[0], 8);
        assert_eq!(result.ne[1], 1);
    }

    #[test]
    fn test_timestep_embedding_dim_odd() {
        // Test with odd dimension (extra element should be 0)
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let mut timesteps = ctx.new_tensor_1d(Type::F32, 1);
        unsafe {
            let data = std::slice::from_raw_parts_mut(timesteps.data_ptr_mut() as *mut f32, 1);
            data[0] = 100.0;
        }

        let result = ops::timestep_embedding(&timesteps, 15, 10000);
        assert_eq!(result.ne[0], 15);
        assert_eq!(result.ne[1], 1);
    }

    #[test]
    fn test_timestep_embedding_multiple_timesteps() {
        // Test with multiple timesteps
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let mut timesteps = ctx.new_tensor_1d(Type::F32, 5);
        unsafe {
            let data = std::slice::from_raw_parts_mut(timesteps.data_ptr_mut() as *mut f32, 5);
            for i in 0..5 {
                data[i] = (i * 10) as f32;
            }
        }

        let result = ops::timestep_embedding(&timesteps, 32, 10000);
        assert_eq!(result.ne[0], 32);
        assert_eq!(result.ne[1], 5);
    }

    #[test]
    fn test_timestep_embedding_max_period() {
        // Test with different max_period values
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let mut timesteps = ctx.new_tensor_1d(Type::F32, 1);
        unsafe {
            let data = std::slice::from_raw_parts_mut(timesteps.data_ptr_mut() as *mut f32, 1);
            data[0] = 50.0;
        }

        // Test with default max_period
        let result1 = ops::timestep_embedding(&timesteps, 16, 10000);
        assert_eq!(result1.op, Op::TimestepEmbedding);

        // Test with custom max_period
        let result2 = ops::timestep_embedding(&timesteps, 16, 1000);
        assert_eq!(result2.op, Op::TimestepEmbedding);
    }
}
