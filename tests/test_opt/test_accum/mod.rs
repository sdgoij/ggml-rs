//! Gradient accumulation tests
//!
//! Validates that gradient accumulation works correctly with different batch sizes.

use ggml_rs::backend::cpu::optim::{GradientAccumulator, OptState, OptType};
use ggml_rs::{Context, InitParams};

const NDATA: i64 = 16;
const ACCUM_STEPS: i64 = 4;

/// Create a test context for gradient accumulation tests.
fn make_ctx() -> Context {
    let tensor_overhead = std::mem::size_of::<ggml_rs::Tensor>();
    let params = InitParams {
        mem_size: ((NDATA as usize) * std::mem::size_of::<f32>()) + (tensor_overhead * 5),
        mem_buffer: std::ptr::null_mut(),
        no_alloc: false,
    };
    Context::new(params)
}

/// Test that gradient accumulator triggers at the right step.
#[test]
fn test_accumulator_triggers_at_step() {
    let mut accum = GradientAccumulator::new(ACCUM_STEPS);
    accum.enable(ACCUM_STEPS);

    // First (ACCUM_STEPS - 1) steps should not trigger
    for _ in 0..ACCUM_STEPS - 1 {
        assert!(!accum.step());
    }

    // ACCUM_STEPS-th step should trigger
    assert!(accum.step());
}

/// Test that gradient accumulator resets correctly.
#[test]
fn test_accumulator_reset() {
    let mut accum = GradientAccumulator::new(ACCUM_STEPS);
    accum.enable(ACCUM_STEPS);

    // Advance partway
    for _ in 0..2 {
        accum.step();
    }

    // Reset
    accum.reset();

    // After reset, should be back to initial state
    assert_eq!(accum.current_step, 0);
}

/// Test gradient accumulation with batch size = ndata / acc_steps.
#[test]
fn test_accum_batch_size_divides_ndata() {
    let batch_size = NDATA / ACCUM_STEPS;

    let mut ctx = make_ctx();
    let mut opt = OptState::new(OptType::Sgd, 0.01);
    opt.enable_grad_accum(ACCUM_STEPS);

    // Process data in batches
    let mut total_processed = 0;

    for i in 0..ACCUM_STEPS {
        let result = opt.epoch_backward(&mut ctx, batch_size);
        total_processed += result.ndata;
        // After the last accumulation step, optimizer should trigger
        if i == ACCUM_STEPS - 1 {
            assert!(opt.grad_accum.should_optimize());
        }
    }

    assert_eq!(total_processed, NDATA);
}

/// Test gradient accumulation with different accumulation steps.
#[test]
fn test_accum_different_step_counts() {
    let acc_steps_list = [2, 4, 8];

    for acc_steps in acc_steps_list {
        let mut accum = GradientAccumulator::new(acc_steps);
        accum.enable(acc_steps);

        let mut triggered = 0;
        for _ in 0..acc_steps {
            if accum.step() {
                triggered += 1;
            }
        }

        assert_eq!(triggered, 1, "Expected 1 trigger for {} steps", acc_steps);
    }
}

/// Test that gradient accumulation can be disabled.
#[test]
fn test_accum_disabled() {
    let mut accum = GradientAccumulator::new(4);
    accum.disable();

    // Should always trigger when disabled
    assert!(accum.step());
    assert!(accum.step());
    assert!(accum.step());
    assert!(accum.should_optimize());
}

/// Test gradient accumulation state transitions.
#[test]
fn test_accum_state_transitions() {
    let mut accum = GradientAccumulator::new(3);
    accum.enable(3);

    // Initial state
    assert!(!accum.step()); // step 1
    assert!(!accum.should_optimize());

    // After second step
    assert!(!accum.step()); // step 2
    assert!(!accum.should_optimize());

    // After third step
    assert!(accum.step()); // step 3 - triggers
    assert!(accum.should_optimize());
}

/// Test gradient accumulation with opt_enable_grad_accum.
#[test]
fn test_opt_enable_grad_accum() {
    let mut opt = OptState::new(OptType::Sgd, 0.01);

    // Initially disabled
    assert!(!opt.grad_accum.enabled);

    // Enable
    opt.enable_grad_accum(ACCUM_STEPS);
    assert!(opt.grad_accum.enabled);
    assert_eq!(opt.grad_accum.accumulation_steps, ACCUM_STEPS);

    // Disable
    opt.disable_grad_accum();
    assert!(!opt.grad_accum.enabled);
}

/// Test gradient accumulation with zero accumulation steps.
#[test]
fn test_accum_zero_steps() {
    let mut accum = GradientAccumulator::new(0);
    accum.enable(1);

    // With 1 accumulation step, should trigger immediately
    assert!(accum.step());
}
