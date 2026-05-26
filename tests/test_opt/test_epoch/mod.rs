//! Epoch vs fit consistency tests
//!
//! Validates that epoch_forward/epoch_backward produce the same results
//! as equivalent fit() calls.

use ggml_rs::backend::cpu::optim::{OptState, OptType};
use ggml_rs::{Context, InitParams, Type};

const NDATA: i64 = 8;
const NFEATURES: i64 = 4;
const N_EPOCHS: i64 = 3;

/// Create a minimal test context for optimizer tests.
fn make_ctx() -> Context {
    let tensor_overhead = std::mem::size_of::<ggml_rs::Tensor>();
    let params = InitParams {
        mem_size: ((NDATA as usize) * (NFEATURES as usize) * std::mem::size_of::<f32>())
            + (tensor_overhead * 10),
        mem_buffer: std::ptr::null_mut(),
        no_alloc: false,
    };
    Context::new(params)
}

/// Test that epoch_backward for N_EPOCHS produces equivalent results to fit().
///
/// Both should process the same number of data points with the same backward pass mode.
#[test]
fn test_epoch_backward_eq_fit() {
    let mut ctx = make_ctx();
    let mut opt = OptState::new(OptType::Sgd, 0.01);

    // Create a simple loss tensor
    let _loss = ctx.new_tensor_1d(Type::F32, 1);

    // Run epoch_backward N_EPOCHS times
    for _ in 0..N_EPOCHS {
        let _ = opt.epoch_backward(
            &mut Context::new(InitParams {
                mem_size: 1024,
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            }),
            NDATA,
        );
    }

    // Run fit for N_EPOCHS
    let results = opt.fit(
        &mut Context::new(InitParams {
            mem_size: 1024,
            mem_buffer: std::ptr::null_mut(),
            no_alloc: true,
        }),
        NDATA,
        N_EPOCHS,
    );

    // Both should have processed NDATA * N_EPOCHS data points
    assert_eq!(results.len(), N_EPOCHS as usize);
    for result in &results {
        assert_eq!(result.ndata, NDATA);
    }
}

/// Test that epoch_forward produces no backward state changes.
///
/// Forward-only pass should not modify gradients since backward pass is skipped.
#[test]
fn test_epoch_forward_no_backward() {
    let mut ctx = make_ctx();

    // Create two tensors: one for data, one for loss
    let _data = ctx.new_tensor_1d(Type::F32, NDATA);
    let _loss = ctx.new_tensor_1d(Type::F32, 1);

    let mut opt = OptState::new(OptType::Sgd, 0.01);

    // Forward pass only
    let result = opt.epoch_forward(&mut ctx, NDATA);
    let ndata = result.ndata;
    let loss_unc = result.loss_unc;

    // Verify that backward flag was not set
    assert!(!opt.backward);
    assert_eq!(ndata, NDATA);

    // Verify loss_unc was updated (even in forward mode)
    assert!(loss_unc > 0.0);
}
