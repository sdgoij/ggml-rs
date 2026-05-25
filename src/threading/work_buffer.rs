//! Thread-local work buffers for allocation-free parallel compute
//!
//! This module provides thread-local storage for temporary buffers
//! that can be reused across parallel operations, avoiding repeated
//! memory allocations during compute.

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

/// Thread-local work buffer
#[derive(Debug)]
pub struct WorkBuffer {
    /// Buffer data
    data: Vec<u8>,
    /// Buffer size in elements
    element_size: usize,
    /// Number of elements
    n_elements: usize,
}

impl WorkBuffer {
    /// Create a new work buffer
    pub fn new(element_size: usize, n_elements: usize) -> Self {
        let data = vec![0u8; element_size * n_elements];

        Self {
            data,
            element_size,
            n_elements,
        }
    }

    /// Get the buffer data as a slice
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// Get the buffer data as a mutable slice
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Get the element size in bytes
    pub fn element_size(&self) -> usize {
        self.element_size
    }

    /// Get the number of elements
    pub fn n_elements(&self) -> usize {
        self.n_elements
    }

    /// Get the buffer size in bytes
    pub fn size(&self) -> usize {
        self.data.len()
    }

    /// Resize the buffer
    pub fn resize(&mut self, element_size: usize, n_elements: usize) {
        self.element_size = element_size;
        self.n_elements = n_elements;
        self.data.resize(element_size * n_elements, 0);
    }
}

/// Thread-local work buffer manager
#[derive(Debug)]
pub struct WorkBufferManager {
    /// Default element size
    default_element_size: usize,
    /// Default number of elements
    default_n_elements: usize,
}

impl WorkBufferManager {
    /// Create a new work buffer manager
    pub fn new(default_element_size: usize, default_n_elements: usize) -> Self {
        Self {
            default_element_size: default_element_size,
            default_n_elements: default_n_elements,
        }
    }

    /// Get a thread-local work buffer
    pub fn get_buffer(&self) -> WorkBuffer {
        WorkBuffer::new(self.default_element_size, self.default_n_elements)
    }

    /// Get a work buffer with specific dimensions
    pub fn get_buffer_with(&self, element_size: usize, n_elements: usize) -> WorkBuffer {
        WorkBuffer::new(element_size, n_elements)
    }
}

impl Default for WorkBufferManager {
    fn default() -> Self {
        Self::new(std::mem::size_of::<f32>(), 1024)
    }
}

thread_local! {
    /// Static thread-local buffer for small allocations
    static THREAD_LOCAL_BUFFER: RefCell<WorkBuffer> = RefCell::new(WorkBuffer::new(
        std::mem::size_of::<f32>(),
        256,
    ));
}

/// Get a thread-local work buffer
///
/// This function provides fast access to a thread-local buffer
/// without allocation overhead.
pub fn with_thread_local_buffer<F, R>(f: F) -> R
where
    F: FnOnce(&mut WorkBuffer) -> R,
{
    THREAD_LOCAL_BUFFER.with(|buffer| {
        let mut buf = buffer.borrow_mut();
        f(&mut buf)
    })
}

/// Get the size of f32 type
pub fn f32_buffer_size(n_elements: usize) -> usize {
    std::mem::size_of::<f32>() * n_elements
}

/// Get the size of i8 type
pub fn i8_buffer_size(n_elements: usize) -> usize {
    std::mem::size_of::<i8>() * n_elements
}

/// Get the size of i32 type
pub fn i32_buffer_size(n_elements: usize) -> usize {
    std::mem::size_of::<i32>() * n_elements
}

/// Parallel work buffer for distributed allocation
pub struct ParallelWorkBuffer {
    /// Buffer for each thread
    buffers: Vec<WorkBuffer>,
    /// Number of threads
    n_threads: usize,
}

impl ParallelWorkBuffer {
    /// Create a new parallel work buffer
    ///
    /// Allocates one buffer per thread to avoid contention.
    pub fn new(element_size: usize, n_elements: usize, n_threads: usize) -> Self {
        let buffers = (0..n_threads)
            .map(|_| WorkBuffer::new(element_size, n_elements))
            .collect();

        Self { buffers, n_threads }
    }

    /// Get a buffer for a specific thread
    pub fn get_thread_buffer(&self, thread_id: usize) -> &WorkBuffer {
        let thread_id = thread_id % self.n_threads;
        &self.buffers[thread_id]
    }

    /// Get a mutable buffer for a specific thread
    pub fn get_thread_buffer_mut(&mut self, thread_id: usize) -> &mut WorkBuffer {
        let thread_id = thread_id % self.n_threads;
        &mut self.buffers[thread_id]
    }

    /// Get the number of threads
    pub fn n_threads(&self) -> usize {
        self.n_buffers()
    }

    /// Get the number of buffers
    pub fn n_buffers(&self) -> usize {
        self.buffers.len()
    }

    /// Get the element size
    pub fn element_size(&self) -> usize {
        self.buffers[0].element_size()
    }

    /// Get the number of elements per buffer
    pub fn n_elements(&self) -> usize {
        self.buffers[0].n_elements()
    }
}

/// Shared work buffer for cross-thread communication
#[derive(Debug)]
pub struct SharedWorkBuffer {
    /// Buffer data
    data: Arc<Mutex<Vec<u8>>>,
    /// Element size
    element_size: usize,
    /// Number of elements
    n_elements: usize,
}

impl SharedWorkBuffer {
    /// Create a new shared work buffer
    pub fn new(element_size: usize, n_elements: usize) -> Self {
        Self {
            data: Arc::new(Mutex::new(vec![0u8; element_size * n_elements])),
            element_size,
            n_elements,
        }
    }

    /// Read from the buffer
    pub fn read<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        let guard = self.data.lock().unwrap();
        f(&guard)
    }

    /// Write to the buffer
    pub fn write<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        let mut guard = self.data.lock().unwrap();
        f(&mut guard)
    }

    /// Get the element size
    pub fn element_size(&self) -> usize {
        self.element_size
    }

    /// Get the number of elements
    pub fn n_elements(&self) -> usize {
        self.n_elements
    }
}

impl Clone for SharedWorkBuffer {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            element_size: self.element_size,
            n_elements: self.n_elements,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_work_buffer_creation() {
        let buffer = WorkBuffer::new(4, 10);
        assert_eq!(buffer.element_size(), 4);
        assert_eq!(buffer.n_elements(), 10);
        assert_eq!(buffer.size(), 40);
    }

    #[test]
    fn test_work_buffer_resize() {
        let mut buffer = WorkBuffer::new(4, 10);
        buffer.resize(8, 20);
        assert_eq!(buffer.element_size(), 8);
        assert_eq!(buffer.n_elements(), 20);
        assert_eq!(buffer.size(), 160);
    }

    #[test]
    fn test_work_buffer_manager() {
        let manager = WorkBufferManager::new(4, 10);
        let buffer = manager.get_buffer();
        assert_eq!(buffer.element_size(), 4);
        assert_eq!(buffer.n_elements(), 10);
    }

    #[test]
    fn test_work_buffer_manager_with() {
        let manager = WorkBufferManager::default();
        let buffer = manager.get_buffer_with(8, 20);
        assert_eq!(buffer.element_size(), 8);
        assert_eq!(buffer.n_elements(), 20);
    }

    #[test]
    fn test_parallel_work_buffer() {
        let buffer = ParallelWorkBuffer::new(4, 10, 4);
        assert_eq!(buffer.n_buffers(), 4);
        assert_eq!(buffer.element_size(), 4);
        assert_eq!(buffer.n_elements(), 10);

        let thread_buf = buffer.get_thread_buffer(0);
        assert_eq!(thread_buf.size(), 40);
    }

    #[test]
    fn test_parallel_work_buffer_thread_mod() {
        let buffer = ParallelWorkBuffer::new(4, 10, 4);

        // Test with thread IDs larger than n_threads
        for i in 0..20 {
            let thread_buf = buffer.get_thread_buffer(i);
            assert_eq!(thread_buf.size(), 40);
        }
    }

    #[test]
    fn test_shared_work_buffer() {
        let buffer = SharedWorkBuffer::new(4, 10);

        buffer.write(|data| {
            for byte in data.iter_mut() {
                *byte = 42;
            }
        });

        buffer.read(|data| {
            for &byte in data.iter() {
                assert_eq!(byte, 42);
            }
        });
    }

    #[test]
    fn test_shared_work_buffer_clone() {
        let buffer1 = SharedWorkBuffer::new(4, 10);
        let buffer2 = buffer1.clone();

        buffer1.write(|data| {
            for byte in data.iter_mut() {
                *byte = 100;
            }
        });

        buffer2.read(|data| {
            for &byte in data.iter() {
                assert_eq!(byte, 100);
            }
        });
    }

    #[test]
    fn test_buffer_size_helpers() {
        assert_eq!(f32_buffer_size(10), 40);
        assert_eq!(i8_buffer_size(10), 10);
        assert_eq!(i32_buffer_size(10), 40);
    }
}
