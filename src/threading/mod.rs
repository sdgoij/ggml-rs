//! Threading and parallelism support
//!
//! This module provides primitives for parallel execution of tensor operations,
//! mirroring the threading support in the C++ ggml library.

pub mod thread_pool;
pub mod thread_pool_impl;

pub use thread_pool::ThreadPool;
pub use thread_pool_impl::default_thread_pool;

pub mod numa;
pub mod parallel_ops;
pub mod task_graph;
pub mod work_buffer;

pub use numa::{get_numa_info, get_numa_node_count, NumAINfo, NumAThreadPool};
pub use task_graph::TaskGraph;
pub use work_buffer::*;

// ============================================================================
// Threading utilities
// ============================================================================

/// Get the number of available threads
pub fn get_available_threads() -> usize {
    num_cpus::get()
}

/// Get the default number of threads to use
pub fn default_thread_count() -> usize {
    // Use 4 threads by default, or fewer if fewer CPUs are available
    num_cpus::get().min(4)
}

/// Create a work splitter for parallel execution
pub struct WorkSplitter {
    /// Total work units
    pub total: usize,
    /// Number of threads
    pub n_threads: usize,
}

impl WorkSplitter {
    /// Create a new work splitter
    pub fn new(total: usize, n_threads: usize) -> Self {
        Self {
            total,
            n_threads: n_threads.max(1),
        }
    }

    /// Split work for a specific thread
    pub fn split_for_thread(&self, ith: usize, nth: usize) -> WorkRange {
        let nth = nth.max(1);
        let ith = ith % nth;

        if self.total == 0 {
            return WorkRange { start: 0, end: 0 };
        }

        let base = self.total / nth;
        let remainder = self.total % nth;

        let start = ith * base + ith.min(remainder);
        let end = start + base + if ith < remainder { 1 } else { 0 };

        WorkRange {
            start: start.min(self.total),
            end: end.min(self.total),
        }
    }

    /// Get the number of work units
    pub fn total_work(&self) -> usize {
        self.total
    }

    /// Get the number of threads
    pub fn n_threads(&self) -> usize {
        self.n_threads
    }
}

/// A range of work units for a thread
#[derive(Debug, Clone, Copy)]
pub struct WorkRange {
    /// Start index (inclusive)
    pub start: usize,
    /// End index (exclusive)
    pub end: usize,
}

impl WorkRange {
    /// Check if this range is empty
    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// Get the number of work units in this range
    pub fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Get an iterator over this range
    pub fn iter(&self) -> std::ops::Range<usize> {
        self.start..self.end
    }
}

/// Barrier synchronization primitive
#[allow(dead_code)]
pub struct Barrier {
    count: usize,
    current: usize,
}

impl Barrier {
    /// Create a new barrier
    pub fn new(count: usize) -> Self {
        Self { count, current: 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_work_splitter_basic() {
        let splitter = WorkSplitter::new(100, 4);

        for i in 0..4 {
            let range = splitter.split_for_thread(i, 4);
            assert!(!range.is_empty(), "Thread {} should have work", i);
            assert!(range.len() > 0);
        }
    }

    #[test]
    fn test_work_splitter_even_distribution() {
        let splitter = WorkSplitter::new(100, 4);

        let mut total = 0;
        for i in 0..4 {
            let range = splitter.split_for_thread(i, 4);
            total += range.len();
        }

        assert_eq!(total, 100, "All work should be distributed");
    }

    #[test]
    fn test_work_splitter_uneven() {
        let splitter = WorkSplitter::new(10, 3);

        let mut total = 0;
        for i in 0..3 {
            let range = splitter.split_for_thread(i, 3);
            total += range.len();
        }

        assert_eq!(total, 10, "All work should be distributed");
    }

    #[test]
    fn test_work_splitter_single_thread() {
        let splitter = WorkSplitter::new(100, 1);
        let range = splitter.split_for_thread(0, 1);

        assert_eq!(range.start, 0);
        assert_eq!(range.end, 100);
    }

    #[test]
    fn test_work_range() {
        let range = WorkRange { start: 10, end: 20 };

        assert!(!range.is_empty());
        assert_eq!(range.len(), 10);
        assert_eq!(range.iter().count(), 10);
    }

    #[test]
    fn test_work_range_empty() {
        let range = WorkRange { start: 10, end: 10 };

        assert!(range.is_empty());
        assert_eq!(range.len(), 0);
    }
}
