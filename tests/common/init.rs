//! Tensor initialization utilities for tests.
//!
//! Provides helper functions to initialize tensors with known values
//! matching the C++ ggml test framework behavior.

use ggml_rs::{Context, InitParams, Tensor, Type};
use rand::prelude::*;

/// Default random seed for reproducible tests
pub const DEFAULT_SEED: u64 = 42;

/// Initialize a context for testing with default parameters.
///
/// This mirrors `ggml_init` with default parameters used in the C++ tests.
pub fn test_init_context() -> Context {
    let params = InitParams::default_init();
    Context::new(params)
}

/// Initialize a context with custom memory size for testing.
pub fn test_init_context_with_size(mem_size: usize) -> Context {
    let params = InitParams {
        mem_size,
        mem_buffer: std::ptr::null_mut(),
        no_alloc: false,
    };
    Context::new(params)
}

/// Initialize a tensor with sequential values [0, 1, 2, ..., n-1].
///
/// Mirrors the behavior of initializing with `i / n` pattern used in C++ tests.
pub fn init_sequential(_ctx: &mut Context, tensor: &mut Tensor, start: f32, step: f32) {
    let n = tensor.nelements() as usize;
    unsafe {
        let data = tensor.data as *mut f32;
        for i in 0..n {
            std::ptr::write(data.add(i), start + (i as f32) * step);
        }
    }
}

/// Initialize a tensor with constant value.
pub fn init_constant(_ctx: &mut Context, tensor: &mut Tensor, value: f32) {
    let n = tensor.nelements() as usize;
    unsafe {
        let data = tensor.data as *mut f32;
        for i in 0..n {
            std::ptr::write(data.add(i), value);
        }
    }
}

/// Initialize a tensor with random values in [0, 1).
///
/// Uses a fixed seed by default for reproducible tests.
pub fn init_random_f32(_ctx: &mut Context, tensor: &mut Tensor, seed: u64, min: f32, max: f32) {
    let n = tensor.nelements() as usize;
    let mut rng = StdRng::seed_from_u64(seed);
    let dist = rand::distributions::Uniform::new(min, max);

    unsafe {
        let data = tensor.data as *mut f32;
        for i in 0..n {
            std::ptr::write(data.add(i), dist.sample(&mut rng));
        }
    }
}

/// Initialize a tensor with small random values in [-0.1, 0.1].
pub fn init_random_small(ctx: &mut Context, tensor: &mut Tensor, seed: u64) {
    init_random_f32(ctx, tensor, seed, -0.1, 0.1);
}

/// Initialize a tensor with values from a slice.
pub fn init_from_slice(_ctx: &mut Context, tensor: &mut Tensor, data: &[f32]) {
    assert!(
        data.len() == tensor.nelements() as usize,
        "Data length {} does not match tensor nelements {}",
        data.len(),
        tensor.nelements()
    );
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), tensor.data as *mut f32, data.len());
    }
}

/// Initialize a 1D tensor with values 0..n-1.
///
/// Convenience wrapper matching `ggml_new_tensor_1d` pattern.
pub fn create_and_init_1d<T: Into<Type>>(
    ctx: &mut Context,
    ne0: i64,
    type_: T,
    seed: u64,
) -> Tensor {
    let t = type_.into();
    let mut tensor = match t {
        Type::F32 => ctx.new_tensor_1d(Type::F32, ne0),
        Type::F16 => ctx.new_tensor_1d(Type::F16, ne0),
        _ => ctx.new_tensor_1d(t, ne0),
    };
    init_random_f32(ctx, &mut tensor, seed, 0.0, 1.0);
    tensor
}

/// Create a 2D tensor with random values.
pub fn create_and_init_2d<T: Into<Type>>(
    ctx: &mut Context,
    ne0: i64,
    ne1: i64,
    type_: T,
    seed: u64,
) -> Tensor {
    let t = type_.into();
    let mut tensor = match t {
        Type::F32 => ctx.new_tensor_2d(Type::F32, ne0, ne1),
        Type::F16 => ctx.new_tensor_2d(Type::F16, ne0, ne1),
        _ => ctx.new_tensor_2d(t, ne0, ne1),
    };
    init_random_f32(ctx, &mut tensor, seed, 0.0, 1.0);
    tensor
}

/// Create a tensor filled with sequential values.
pub fn create_sequential_1d(ctx: &mut Context, ne0: i64) -> Tensor {
    let mut tensor = ctx.new_tensor_1d(Type::F32, ne0);
    init_sequential(ctx, &mut tensor, 0.0, 1.0);
    tensor
}

/// Get a slice of tensor data as f32.
///
/// Safety: Caller must ensure the tensor data is valid and readable.
pub unsafe fn get_data_f32(tensor: &Tensor) -> Vec<f32> {
    let n = tensor.nelements() as usize;
    let mut data = vec![0.0f32; n];
    std::ptr::copy_nonoverlapping(tensor.data as *const f32, data.as_mut_ptr(), n);
    data
}
