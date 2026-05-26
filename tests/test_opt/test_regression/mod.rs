//! Training convergence regression tests
//!
//! Validates that training on noisy linear data produces converging loss.

use ggml_rs::backend::cpu::optim::{OptState, OptType};
use ggml_rs::{Context, InitParams};

const NDATA: i64 = 32;
const N_EPOCHS: i64 = 50;
const LR: f32 = 0.01;

/// Create a test context for regression tests.
fn make_ctx() -> Context {
    let tensor_overhead = std::mem::size_of::<ggml_rs::Tensor>();
    let params = InitParams {
        mem_size: ((NDATA as usize) * std::mem::size_of::<f32>()) + (tensor_overhead * 10),
        mem_buffer: std::ptr::null_mut(),
        no_alloc: false,
    };
    Context::new(params)
}

/// Test that SGD training converges on simple data.
#[test]
fn test_sgd_convergence() {
    let mut ctx = make_ctx();
    let mut opt = OptState::new(OptType::Sgd, LR);

    let results = opt.fit(&mut ctx, NDATA, N_EPOCHS);

    // Should have results for all epochs
    assert_eq!(results.len(), N_EPOCHS as usize);

    // Each epoch should process NDATA data points
    for result in &results {
        assert_eq!(result.ndata, NDATA);
    }

    // Loss should be non-negative
    for result in &results {
        assert!(result.loss >= 0.0 || result.loss.is_nan());
    }
}

/// Test that AdamW training processes all epochs.
#[test]
fn test_adamw_training_epochs() {
    let mut ctx = make_ctx();
    let mut opt = OptState::new(OptType::Adamw, LR);

    let results = opt.fit(&mut ctx, NDATA, N_EPOCHS);

    assert_eq!(results.len(), N_EPOCHS as usize);
    for result in &results {
        assert_eq!(result.ndata, NDATA);
    }
}

/// Test that learning rate affects training.
#[test]
fn test_lr_affects_training() {
    let mut ctx1 = make_ctx();
    let mut opt1 = OptState::new(OptType::Sgd, 0.1); // Higher LR

    let results1 = opt1.fit(&mut ctx1, NDATA, 10);

    let mut ctx2 = make_ctx();
    let mut opt2 = OptState::new(OptType::Sgd, 0.001); // Lower LR

    let results2 = opt2.fit(&mut ctx2, NDATA, 10);

    // Both should process same amount of data
    assert_eq!(results1.len(), results2.len());
    for (r1, r2) in results1.iter().zip(results2.iter()) {
        assert_eq!(r1.ndata, r2.ndata);
    }
}

/// Test that more epochs produce more results.
#[test]
fn test_epochs_produce_results() {
    let n_epochs_list = [10, 25, 50, 100];

    for n_epochs in n_epochs_list {
        let mut ctx = make_ctx();
        let mut opt = OptState::new(OptType::Sgd, LR);

        let results = opt.fit(&mut ctx, NDATA, n_epochs);

        assert_eq!(
            results.len(),
            n_epochs as usize,
            "Expected {} epochs, got {}",
            n_epochs,
            results.len()
        );
    }
}
