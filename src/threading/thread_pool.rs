//! Thread pool abstraction using Rayon

use rayon::prelude::*;
use std::sync::Arc;

/// A thread pool for parallel execution using Rayon
pub struct ThreadPool {
    /// Number of threads
    n_threads: usize,
    /// Whether the pool is active
    active: bool,
}

impl ThreadPool {
    /// Create a new thread pool
    pub fn new(n_threads: usize) -> Self {
        Self {
            n_threads: n_threads.max(1),
            active: false,
        }
    }

    /// Get the number of threads
    pub fn n_threads(&self) -> usize {
        self.n_threads
    }

    /// Check if the pool is active
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Initialize the thread pool (Rayon manages threads automatically)
    pub fn spawn(&mut self) {
        rayon::ThreadPoolBuilder::new()
            .num_threads(self.n_threads)
            .build_global()
            .ok(); // Ignore error if already initialized
        self.active = true;
    }

    /// Wait for all threads to complete
    pub fn join(&mut self) {
        self.active = false;
    }

    /// Parallel iterate over a range [start, end)
    ///
    /// # Arguments
    /// * `work_range` - The range of work to distribute
    /// * `work_fn` - Function to execute for each iteration, receives (index, thread_id)
    pub fn par_iter<F>(&mut self, work_range: crate::threading::WorkRange, work_fn: F)
    where
        F: Fn(usize, usize) + Send + Sync + Clone + 'static,
    {
        if !self.active {
            self.spawn();
        }

        rayon::scope(|s| {
            for i in work_range.start..work_range.end {
                let work_fn = work_fn.clone();
                s.spawn(move |_| {
                    let idx = rayon::current_thread_index().unwrap_or(0);
                    work_fn(i, idx);
                });
            }
        });
    }

    /// Parallel for loop over a range
    ///
    /// # Arguments
    /// * `n_threads` - Number of threads to use
    /// * `work_range` - The range of work to distribute
    /// * `work_fn` - Function to execute for each iteration, receives (index, thread_id)
    pub fn par_for<F>(n_threads: usize, work_range: crate::threading::WorkRange, work_fn: F)
    where
        F: Fn(usize, usize) + Send + Sync + 'static,
    {
        let n_threads = n_threads.max(1);
        let len = work_range.len();

        if len == 0 {
            return;
        }

        // Split work evenly across threads
        let base = len / n_threads;
        let remainder = len % n_threads;

        let work_fn = std::sync::Arc::new(work_fn);

        rayon::scope(|s| {
            for ith in 0..n_threads {
                let start = ith * base + ith.min(remainder);
                let end = start + base + if ith < remainder { 1 } else { 0 };

                if start < end {
                    let work_fn = work_fn.clone();
                    s.spawn(move |_| {
                        for i in start..end {
                            work_fn(i, ith);
                        }
                    });
                }
            }
        });
    }

    /// Parallel fold over a range with an initial value
    ///
    /// # Arguments
    /// * `work_range` - The range of work to distribute
    /// * `init` - Initial value for the fold
    /// * `fold_fn` - Function to combine value with element
    /// * `combine_fn` - Function to combine two accumulated values
    pub fn par_fold_with<F, G, T>(
        work_range: crate::threading::WorkRange,
        init: T,
        fold_fn: F,
        combine_fn: G,
    ) -> T
    where
        F: Fn(T, usize) -> T + Send + Sync,
        G: Fn(T, T) -> T + Send + Sync,
        T: Send + Sync + Clone,
    {
        let len = work_range.len();
        if len == 0 {
            return init;
        }

        (work_range.start..work_range.end)
            .into_par_iter()
            .fold(|| init.clone(), |acc, i| fold_fn(acc, i))
            .reduce(|| init.clone(), combine_fn)
    }

    /// Execute a closure in the thread pool and wait for it to complete
    pub fn execute<F>(&mut self, f: F)
    where
        F: FnOnce() + Send + 'static,
    {
        rayon::scope(|s| {
            s.spawn(move |_| f());
        });
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.join();
    }
}

impl Default for ThreadPool {
    fn default() -> Self {
        Self::new(crate::threading::default_thread_count())
    }
}

/// Default thread pool instance
pub fn default_thread_pool() -> Arc<ThreadPool> {
    Arc::new(ThreadPool::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_thread_pool_creation() {
        let pool = ThreadPool::new(4);
        assert_eq!(pool.n_threads(), 4);
        assert!(!pool.is_active());
    }

    #[test]
    fn test_thread_pool_spawn() {
        let mut pool = ThreadPool::new(4);
        pool.spawn();
        assert!(pool.is_active());
    }

    #[test]
    fn test_default_thread_pool() {
        let pool = default_thread_pool();
        assert!(pool.n_threads() > 0);
    }

    #[test]
    fn test_thread_pool_par_for() {
        let mut pool = ThreadPool::new(4);
        pool.spawn();

        let sum = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sum_clone = sum.clone();
        let work_range = crate::threading::WorkRange { start: 0, end: 100 };

        ThreadPool::par_for(4, work_range, move |i, _thread_id| {
            sum_clone.fetch_add(i, std::sync::atomic::Ordering::SeqCst);
        });

        // Sum of 0..100 = 4950
        assert_eq!(sum.load(std::sync::atomic::Ordering::SeqCst), 4950);
    }

    #[test]
    fn test_thread_pool_par_iter() {
        let mut pool = ThreadPool::new(4);
        pool.spawn();

        let results = std::sync::Arc::new(std::sync::Mutex::new(vec![0usize; 10]));
        let results_clone = results.clone();
        let work_range = crate::threading::WorkRange { start: 0, end: 10 };

        pool.par_iter(work_range, move |i, _thread_id| {
            let mut r = results_clone.lock().unwrap();
            r[i] = i * 2;
        });

        let r = results.lock().unwrap();
        for (i, &val) in r.iter().enumerate() {
            assert_eq!(val, i * 2);
        }
    }

    #[test]
    fn test_thread_pool_par_fold() {
        let work_range = crate::threading::WorkRange { start: 0, end: 100 };

        let sum = ThreadPool::par_fold_with(work_range, 0usize, |acc, i| acc + i, |a, b| a + b);

        assert_eq!(sum, 4950);
    }

    #[test]
    fn test_thread_pool_execute() {
        let mut pool = ThreadPool::new(4);
        pool.spawn();

        let counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter_clone = counter.clone();

        pool.execute(move || {
            counter_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });

        // No delay needed - execute waits for completion

        assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn test_thread_pool_empty_range() {
        let work_range = crate::threading::WorkRange { start: 10, end: 10 };
        let count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count_clone = count.clone();
        ThreadPool::par_for(4, work_range, move |_i, _| {
            count_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });

        assert_eq!(count.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[test]
    fn test_thread_pool_single_thread() {
        let mut pool = ThreadPool::new(1);
        pool.spawn();

        let sum = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sum_clone = sum.clone();
        let work_range = crate::threading::WorkRange { start: 0, end: 100 };

        ThreadPool::par_for(1, work_range, move |i, _thread_id| {
            sum_clone.fetch_add(i, std::sync::atomic::Ordering::SeqCst);
        });

        assert_eq!(sum.load(std::sync::atomic::Ordering::SeqCst), 4950);
    }

    #[test]
    fn test_thread_pool_large_range() {
        let sum = ThreadPool::par_fold_with(
            crate::threading::WorkRange {
                start: 0,
                end: 1000000,
            },
            0u64,
            |acc, i| acc + i as u64,
            |a, b| a + b,
        );

        // Sum of 0..1000000 = 1000000 * 999999 / 2
        let expected = 1000000u64 * 999999 / 2;
        assert_eq!(sum, expected);
    }
}
