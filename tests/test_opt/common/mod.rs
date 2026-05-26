//! Common utilities for optimizer tests.
//!
//! Provides helper types and functions used across the optimizer test suite,
//! including test parameters, dataset setup, and convergence helpers.

use ggml_rs::{Context, InitParams, Tensor, Type};

// ============================================================================
// Constants matching C++ test-opt.cpp
// ============================================================================

/// Number of elements per datapoint (fixed for dataset tests)
pub const NE_DATAPoint: i64 = 16;

/// Number of elements per label (fixed for dataset tests)
pub const NE_LABEL: i64 = 16;

/// Total number of data points used in tests
pub const NDATA: i64 = 16;

// ============================================================================
// Test parameter helpers
// ============================================================================

/// Default SGD learning rate for regression tests
pub const DEFAULT_SGD_LR: f32 = 0.01;

/// Default number of epochs for regression tests
pub const DEFAULT_N_EPOCHS: i64 = 100;

// ============================================================================
// Dataset helper types
// ============================================================================

/// Wraps a pair of data and label tensors for testing.
#[derive(Debug)]
pub struct TestDataset {
    /// Data tensor: shape [ne_datapoint, ndata]
    pub data: Tensor,
    /// Labels tensor: shape [ne_label, ndata]
    pub labels: Tensor,
    /// Total number of data points
    pub ndata: i64,
    /// Number of data points per shard (shuffle granularity)
    pub ndata_shard: i64,
    /// Number of elements per datapoint
    pub ne_datapoint: i64,
    /// Number of elements per label
    pub ne_label: i64,
}

impl TestDataset {
    /// Create a new test dataset with random data.
    ///
    /// The data is initialized with sequential values: data[i*ne_datapoint + j] = i*ne_datapoint + j
    /// The labels are initialized as: labels[i*ne_label] = ne_label * (ne_datapoint * i + j)
    pub fn new(
        ctx: &mut Context,
        ne_datapoint: i64,
        ne_label: i64,
        ndata: i64,
        ndata_shard: i64,
    ) -> Self {
        assert!(ne_datapoint > 0, "ne_datapoint must be > 0");
        assert!(ne_label >= 0, "ne_label must be >= 0");
        assert!(ndata > 0, "ndata must be > 0");
        assert!(ndata_shard > 0, "ndata_shard must be > 0");

        // Create data tensor [ne_datapoint, ndata]
        let mut data = ctx.new_tensor_2d(Type::F32, ne_datapoint, ndata);

        // Create labels tensor [ne_label, ndata]
        let mut labels = if ne_label > 0 {
            ctx.new_tensor_2d(Type::F32, ne_label, ndata)
        } else {
            // If ne_label is 0, create an empty tensor
            ctx.new_tensor_2d(Type::F32, ne_label, ndata)
        };

        // Initialize with deterministic sequential data
        Self::init_sequential(&mut data, &mut labels, ndata, ne_datapoint, ne_label);

        TestDataset {
            data,
            labels,
            ndata,
            ndata_shard,
            ne_datapoint,
            ne_label,
        }
    }

    /// Initialize data and labels with sequential values matching C++ test pattern.
    ///
    /// Pattern: data[i*ne_datapoint + j] = 16*i + j
    ///          labels[i*ne_label + j] = 16*(16*i + j)
    pub fn init_sequential(
        data: &mut Tensor,
        labels: &mut Tensor,
        ndata: i64,
        ne_datapoint: i64,
        ne_label: i64,
    ) {
        let n_data_elements = (ndata * ne_datapoint) as usize;
        let data_ptr =
            unsafe { std::slice::from_raw_parts_mut(data.data as *mut f32, n_data_elements) };

        let n_label_elements = (ndata * ne_label) as usize;
        let labels_ptr = if ne_label > 0 && n_label_elements > 0 {
            unsafe { std::slice::from_raw_parts_mut(labels.data as *mut f32, n_label_elements) }
        } else {
            &mut []
        };

        for i in 0..ndata {
            for j in 0..ne_datapoint {
                data_ptr[((i * ne_datapoint + j) as usize)] = 16.0 * (i as f32) + (j as f32);
            }
        }

        for i in 0..ndata {
            for j in 0..ne_label {
                labels_ptr[((i * ne_label + j) as usize)] = 16.0 * (16.0 * (i as f32) + (j as f32));
            }
        }
    }

    /// Get the number of batches for a given batch size.
    pub fn n_batches(&self, batch_size: i64) -> i64 {
        assert!(
            self.ndata % batch_size == 0,
            "batch_size {} must divide ndata {}",
            batch_size,
            self.ndata
        );
        self.ndata / batch_size
    }

    /// Validate that a batch of data matches the expected pattern.
    ///
    /// For unshuffled data with batch index `ibatch` and local index `idata_batch`,
    /// the expected data values are: 16*(ibatch*batch_size + idata_batch) + feature_idx
    pub fn validate_data_batch(
        &self,
        batch_data: &[f32],
        ibatch: i64,
        batch_size: i64,
        shuffled: bool,
    ) -> bool {
        let n_elements = batch_data.len();
        assert_eq!(
            n_elements as i64,
            self.ne_datapoint * batch_size,
            "batch_data size mismatch"
        );

        if !shuffled {
            // Unshuffled: data at ibatch*batch_size + idata_batch should be predictable
            for idata_batch in 0..batch_size {
                let global_id = ibatch * batch_size + idata_batch;
                for feature_idx in 0..self.ne_datapoint {
                    let expected = 16.0 * (global_id as f32) + (feature_idx as f32);
                    let idx = (idata_batch * self.ne_datapoint + feature_idx as i64) as usize;
                    let actual = batch_data[idx];
                    if (actual - expected).abs() > 1e-5 {
                        return false;
                    }
                }
            }
            true
        } else {
            // Shuffled: just validate shape, not specific values
            true
        }
    }

    /// Validate that labels in a batch match the expected pattern.
    pub fn validate_labels_batch(
        &self,
        batch_labels: &[f32],
        ibatch: i64,
        batch_size: i64,
        shuffled: bool,
    ) -> bool {
        let n_elements = batch_labels.len();
        assert_eq!(
            n_elements as i64,
            self.ne_label * batch_size,
            "batch_labels size mismatch"
        );

        if !shuffled && self.ne_label > 0 {
            for idata_batch in 0..batch_size {
                let global_id = ibatch * batch_size + idata_batch;
                for label_idx in 0..self.ne_label {
                    let expected = 16.0 * (16.0 * (global_id as f32) + (label_idx as f32));
                    let idx = (idata_batch * self.ne_label + label_idx as i64) as usize;
                    let actual = batch_labels[idx];
                    if (actual - expected).abs() > 1e-5 {
                        return false;
                    }
                }
            }
            true
        } else if self.ne_label > 0 {
            // Shuffled: just validate shape
            true
        } else {
            // No labels
            true
        }
    }
}

// ============================================================================
// Context helper
// ============================================================================

/// Create a test context with sufficient memory for optimizer tests.
pub fn make_optimizer_ctx(tensor_count: usize, extra_bytes: usize) -> Context {
    let tensor_overhead = std::mem::size_of::<Tensor>();
    let params = InitParams {
        mem_size: tensor_count * tensor_overhead + extra_bytes,
        mem_buffer: std::ptr::null_mut(),
        no_alloc: false,
    };
    Context::new(params)
}

/// Check if two floats are approximately equal within tolerance.
pub fn almost_equal(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() < tol
}

/// Check if two float arrays are approximately equal within tolerance.
pub fn almost_equal_vec(a: &[f32], b: &[f32], tol: f32) -> bool {
    assert_eq!(a.len(), b.len(), "vectors must have same length");
    a.iter().zip(b.iter()).all(|(&x, &y)| (x - y).abs() < tol)
}

// ============================================================================
// Convergence helpers
// ============================================================================

/// Assert that a value has converged to within tolerance of an expected value.
pub fn assert_converged(actual: f32, expected: f32, tol: f32, name: &str) {
    assert!(
        (actual - expected).abs() < tol,
        "{}: expected {} within tolerance {}, got {}",
        name,
        expected,
        tol,
        actual
    );
}

/// Helper to create standard SGD parameters.
pub fn make_sgd_params(lr: f32, weight_decay: f32) -> (f32, f32) {
    (lr, weight_decay)
}
