//! Learning rate schedulers
//!
//! This module implements various learning rate scheduling strategies
//! commonly used in optimization algorithms.

/// Learning rate scheduler type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedulerType {
    /// Linear warmup followed by constant learning rate
    WarmupConstant,
    /// Linear warmup followed by cosine decay to zero
    WarmupCosine,
    /// Linear warmup followed by linear decay
    WarmupLinear,
    /// Exponential decay
    Exponential,
    /// Polynomial decay
    Polynomial,
    /// Constant learning rate (no scheduling)
    Constant,
}

/// Learning rate scheduler
///
/// Computes the learning rate multiplier based on the current step,
/// total steps, and the scheduling strategy.
#[derive(Debug, Clone)]
pub struct LearningRateScheduler {
    /// Scheduler type
    pub scheduler_type: SchedulerType,
    /// Base learning rate
    pub base_lr: f32,
    /// Number of warmup steps
    pub warmup_steps: i64,
    /// Total number of training steps
    pub total_steps: i64,
    /// Decay factor (for exponential/polynomial decay)
    pub decay_factor: f32,
    /// Power for polynomial decay
    pub polynomial_power: f32,
    /// Minimum learning rate (for cosine decay)
    pub min_lr: f32,
}

impl LearningRateScheduler {
    /// Create a new constant scheduler (no scheduling)
    pub fn constant(base_lr: f32) -> Self {
        Self {
            scheduler_type: SchedulerType::Constant,
            base_lr,
            warmup_steps: 0,
            total_steps: 0,
            decay_factor: 0.0,
            polynomial_power: 2.0,
            min_lr: 0.0,
        }
    }

    /// Create a warmup-constant scheduler
    ///
    /// # Arguments
    /// * `base_lr` - Maximum learning rate after warmup
    /// * `warmup_steps` - Number of warmup steps
    pub fn warmup_constant(base_lr: f32, warmup_steps: i64) -> Self {
        Self {
            scheduler_type: SchedulerType::WarmupConstant,
            base_lr,
            warmup_steps,
            total_steps: 0,
            decay_factor: 0.0,
            polynomial_power: 2.0,
            min_lr: 0.0,
        }
    }

    /// Create a warmup-cosine scheduler
    ///
    /// # Arguments
    /// * `base_lr` - Maximum learning rate after warmup
    /// * `warmup_steps` - Number of warmup steps
    /// * `total_steps` - Total number of training steps
    /// * `min_lr` - Minimum learning rate (typically 0.0 or very small)
    pub fn warmup_cosine(base_lr: f32, warmup_steps: i64, total_steps: i64, min_lr: f32) -> Self {
        Self {
            scheduler_type: SchedulerType::WarmupCosine,
            base_lr,
            warmup_steps,
            total_steps,
            decay_factor: 0.0,
            polynomial_power: 2.0,
            min_lr,
        }
    }

    /// Create a warmup-linear scheduler
    ///
    /// # Arguments
    /// * `base_lr` - Maximum learning rate after warmup
    /// * `warmup_steps` - Number of warmup steps
    /// * `total_steps` - Total number of training steps
    pub fn warmup_linear(base_lr: f32, warmup_steps: i64, total_steps: i64) -> Self {
        Self {
            scheduler_type: SchedulerType::WarmupLinear,
            base_lr,
            warmup_steps,
            total_steps,
            decay_factor: 0.0,
            polynomial_power: 2.0,
            min_lr: 0.0,
        }
    }

    /// Create an exponential decay scheduler
    ///
    /// # Arguments
    /// * `base_lr` - Initial learning rate
    /// * `total_steps` - Total number of training steps
    /// * `decay_factor` - Decay factor per step (e.g., 0.99)
    pub fn exponential(base_lr: f32, total_steps: i64, decay_factor: f32) -> Self {
        Self {
            scheduler_type: SchedulerType::Exponential,
            base_lr,
            warmup_steps: 0,
            total_steps,
            decay_factor,
            polynomial_power: 2.0,
            min_lr: 0.0,
        }
    }

    /// Create a polynomial decay scheduler
    ///
    /// # Arguments
    /// * `base_lr` - Initial learning rate
    /// * `total_steps` - Total number of training steps
    /// * `power` - Power for polynomial decay (e.g., 2.0 for quadratic)
    /// * `min_lr` - Minimum learning rate
    pub fn polynomial(base_lr: f32, total_steps: i64, power: f32, min_lr: f32) -> Self {
        Self {
            scheduler_type: SchedulerType::Polynomial,
            base_lr,
            warmup_steps: 0,
            total_steps,
            decay_factor: 0.0,
            polynomial_power: power,
            min_lr,
        }
    }

    /// Set the total number of steps
    pub fn set_total_steps(&mut self, total_steps: i64) {
        self.total_steps = total_steps;
    }

    /// Compute the learning rate for a given step
    ///
    /// # Arguments
    /// * `step` - Current training step (0-indexed)
    ///
    /// # Returns
    /// The learning rate multiplier (0.0 to 1.0) times the base learning rate
    pub fn compute_lr(&self, step: i64) -> f32 {
        match self.scheduler_type {
            SchedulerType::Constant => self.base_lr,
            SchedulerType::WarmupConstant => self.warmup_constant_lr(step),
            SchedulerType::WarmupCosine => self.warmup_cosine_lr(step),
            SchedulerType::WarmupLinear => self.warmup_linear_lr(step),
            SchedulerType::Exponential => self.exponential_lr(step),
            SchedulerType::Polynomial => self.polynomial_lr(step),
        }
    }

    /// Warmup-constant learning rate schedule
    fn warmup_constant_lr(&self, step: i64) -> f32 {
        if step < self.warmup_steps {
            // Linear warmup
            self.base_lr * (step as f32 / self.warmup_steps as f32)
        } else {
            // Constant learning rate
            self.base_lr
        }
    }

    /// Warmup-cosine learning rate schedule
    fn warmup_cosine_lr(&self, step: i64) -> f32 {
        if step < self.warmup_steps {
            // Linear warmup
            self.base_lr * (step as f32 / self.warmup_steps as f32)
        } else if step >= self.total_steps {
            // Minimum learning rate
            self.min_lr
        } else {
            // Cosine annealing
            let progress =
                (step - self.warmup_steps) as f32 / (self.total_steps - self.warmup_steps) as f32;
            self.min_lr
                + 0.5
                    * (self.base_lr - self.min_lr)
                    * (1.0 + (std::f32::consts::PI * progress).cos())
        }
    }

    /// Warmup-linear learning rate schedule
    fn warmup_linear_lr(&self, step: i64) -> f32 {
        if step < self.warmup_steps {
            // Linear warmup
            self.base_lr * (step as f32 / self.warmup_steps as f32)
        } else {
            // Linear decay
            let progress =
                (step - self.warmup_steps) as f32 / (self.total_steps - self.warmup_steps) as f32;
            self.base_lr * (1.0 - progress)
        }
    }

    /// Exponential decay learning rate schedule
    fn exponential_lr(&self, step: i64) -> f32 {
        self.base_lr * self.decay_factor.powi(step as i32)
    }

    /// Polynomial decay learning rate schedule
    fn polynomial_lr(&self, step: i64) -> f32 {
        if self.total_steps <= 0 {
            return self.base_lr;
        }
        let progress = step as f32 / self.total_steps as f32;
        let decay = 1.0 - progress.powf(self.polynomial_power);
        self.min_lr + self.base_lr * decay
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constant_scheduler() {
        let scheduler = LearningRateScheduler::constant(0.001);
        assert!((scheduler.compute_lr(0) - 0.001).abs() < 1e-6);
        assert!((scheduler.compute_lr(100) - 0.001).abs() < 1e-6);
        assert!((scheduler.compute_lr(1000) - 0.001).abs() < 1e-6);
    }

    #[test]
    fn test_warmup_constant_scheduler() {
        let scheduler = LearningRateScheduler::warmup_constant(0.001, 10);

        // During warmup (step 0)
        assert!((scheduler.compute_lr(0) - 0.0).abs() < 1e-6);

        // During warmup (step 5)
        assert!((scheduler.compute_lr(5) - 0.0005).abs() < 1e-6);

        // During warmup (step 10)
        assert!((scheduler.compute_lr(10) - 0.001).abs() < 1e-6);

        // After warmup (step 100)
        assert!((scheduler.compute_lr(100) - 0.001).abs() < 1e-6);
    }

    #[test]
    fn test_warmup_cosine_scheduler() {
        let scheduler = LearningRateScheduler::warmup_cosine(0.001, 10, 100, 0.0);

        // During warmup (step 5)
        assert!((scheduler.compute_lr(5) - 0.0005).abs() < 1e-6);

        // At end of warmup (step 10)
        assert!((scheduler.compute_lr(10) - 0.001).abs() < 1e-6);

        // Quarter through cosine phase (step 32.5 approx)
        let lr_q1 = scheduler.compute_lr(32);
        assert!(lr_q1 > 0.0005 && lr_q1 < 0.001);

        // Halfway through cosine phase (should be at min_lr + base_lr/2)
        let lr_half = scheduler.compute_lr(55);
        assert!((lr_half - 0.0005).abs() < 1e-6);

        // End of training (should be at min_lr)
        assert!((scheduler.compute_lr(100) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_warmup_linear_scheduler() {
        let scheduler = LearningRateScheduler::warmup_linear(0.001, 10, 100);

        // During warmup (step 5)
        assert!((scheduler.compute_lr(5) - 0.0005).abs() < 1e-6);

        // At end of warmup (step 10)
        assert!((scheduler.compute_lr(10) - 0.001).abs() < 1e-6);

        // Quarter through decay (step 32.5 approx)
        let lr_q1 = scheduler.compute_lr(32);
        assert!(lr_q1 > 0.0 && lr_q1 < 0.001);

        // Halfway through decay
        let lr_half = scheduler.compute_lr(55);
        assert!((lr_half - 0.0005).abs() < 1e-6);

        // End of training
        assert!((scheduler.compute_lr(100) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_exponential_scheduler() {
        let scheduler = LearningRateScheduler::exponential(0.001, 1000, 0.99);

        // Initial learning rate
        assert!((scheduler.compute_lr(0) - 0.001).abs() < 1e-6);

        // After some steps
        let lr_10 = scheduler.compute_lr(10);
        assert!(lr_10 < 0.001);
        assert!(lr_10 > 0.0005);
    }

    #[test]
    fn test_polynomial_scheduler() {
        let scheduler = LearningRateScheduler::polynomial(0.001, 100, 2.0, 0.0);

        // Initial learning rate
        assert!((scheduler.compute_lr(0) - 0.001).abs() < 1e-6);

        // Quarter through (should have decayed)
        let lr_q1 = scheduler.compute_lr(25);
        assert!(lr_q1 < 0.001);
        assert!(lr_q1 > 0.0);

        // Halfway through (polynomial decay with power=2)
        // progress = 0.5, decay = 1 - 0.5^2 = 0.75, lr = 0.001 * 0.75 = 0.00075
        let lr_half = scheduler.compute_lr(50);
        assert!((lr_half - 0.00075).abs() < 1e-6); // Should be exactly 0.00075

        // End of training
        assert!((scheduler.compute_lr(100) - 0.0).abs() < 1e-6);
    }
}
