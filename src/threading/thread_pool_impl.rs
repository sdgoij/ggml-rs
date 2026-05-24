//! Default thread pool implementation

use super::ThreadPool;

/// Create a default thread pool
pub fn default_thread_pool() -> super::ThreadPool {
    ThreadPool::new(super::default_thread_count())
}

/// Parallelize a loop over a range
pub fn parallel_for<F>(n_threads: usize, work_range: super::WorkRange, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    for i in work_range.iter() {
        f(i, n_threads);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_thread_pool_creation() {
        let pool = default_thread_pool();
        assert!(pool.n_threads() > 0);
    }
}
