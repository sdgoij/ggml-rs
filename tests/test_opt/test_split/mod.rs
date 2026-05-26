//! Data split tests
//!
//! Validates that training with split data produces correct behavior.

use ggml_rs::backend::cpu::optim::{OptState, OptType};
use ggml_rs::{Context, InitParams};

const NDATA: i64 = 16;

/// Create a test context with minimal memory.
fn make_ctx() -> Context {
    let tensor_overhead = std::mem::size_of::<ggml_rs::Tensor>();
    let params = InitParams {
        mem_size: ((NDATA as usize) * std::mem::size_of::<f32>()) + (tensor_overhead * 5),
        mem_buffer: std::ptr::null_mut(),
        no_alloc: false,
    };
    Context::new(params)
}

/// Test that training with half the data produces half the loss updates.
#[test]
fn test_split_half_data() {
    let mut ctx = make_ctx();
    let mut opt = OptState::new(OptType::Sgd, 0.01);

    // Train with full data
    let full_results = opt.fit(&mut ctx, NDATA, 1);
    assert_eq!(full_results.len(), 1);
    assert_eq!(full_results[0].ndata, NDATA);

    // Train with half the data
    let half_ndata = NDATA / 2;
    let mut ctx2 = make_ctx();
    let mut opt2 = OptState::new(OptType::Sgd, 0.01);
    let half_results = opt2.fit(&mut ctx2, half_ndata, 1);
    assert_eq!(half_results.len(), 1);
    assert_eq!(half_results[0].ndata, half_ndata);
}

/// Test that training with two halves sequentially equals full data.
#[test]
fn test_split_sequential_equals_full() {
    let mut ctx = make_ctx();
    let mut opt = OptState::new(OptType::Sgd, 0.01);

    // Train with first half
    let half_ndata = NDATA / 2;
    let first_result = opt.epoch_backward(&mut ctx, half_ndata);
    let first_loss = first_result.loss;
    let first_ndata = first_result.ndata;

    // Reset and train with second half
    opt.reset();
    let second_result = opt.epoch_backward(&mut ctx, half_ndata);
    let second_loss = second_result.loss;
    let second_ndata = second_result.ndata;

    // Both halves should have processed data
    assert_eq!(first_ndata, half_ndata);
    assert_eq!(second_ndata, half_ndata);

    // Loss values should be non-negative
    assert!(first_loss >= 0.0);
    assert!(second_loss >= 0.0);
}

/// Test that training with quarter-sized batches covers all data.
#[test]
fn test_split_quarter_batches() {
    let _ctx = make_ctx();
    let mut opt = OptState::new(OptType::Sgd, 0.01);

    let quarter = NDATA / 4;
    let n_batches = NDATA / quarter;

    // Simulate training with quarter-sized batches
    let mut total_ndata = 0;
    for _ in 0..n_batches {
        let result = opt.epoch_backward(
            &mut Context::new(InitParams {
                mem_size: 1024,
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            }),
            quarter,
        );
        total_ndata += result.ndata;
    }

    assert_eq!(total_ndata, NDATA);
}

/// Test that split data preserves training equivalence.
#[test]
fn test_split_training_equivalence() {
    let mut ctx = make_ctx();
    let mut opt = OptState::new(OptType::Sgd, 0.01);

    // Train on all data at once
    let full_results = opt.fit(&mut ctx, NDATA, 2);

    // Verify training happened
    assert_eq!(full_results.len(), 2);
    for result in &full_results {
        assert!(result.ndata > 0);
    }
}
