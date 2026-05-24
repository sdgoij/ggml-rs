//! Async support for ggml backend tensor operations
//!
//! This module provides asynchronous tensor set/get methods that mirror
//! the ggml backend tensor synchronization API:
//! - `ggml_backend_tensor_set_async`
//! - `ggml_backend_tensor_get_async`
//! - `ggml_backend_synchronize`
//! - `ggml_backend_event` for event-based synchronization

use crate::tensor::Tensor;
use std::sync::{Arc, Condvar, Mutex};

// ============================================================================
// Event system for async synchronization
// ============================================================================

/// Represents an async event that can be used for synchronization
///
/// Events allow you to signal when an async operation has completed
/// and wait for other operations to finish.
#[derive(Debug)]
pub struct BackendEvent {
    /// Shared state for the event
    inner: Arc<EventInner>,
}

/// Internal state shared between event instances
#[derive(Debug)]
struct EventInner {
    /// Whether the event is signaled
    signaled: Mutex<bool>,
    /// Condition variable for waiting
    condvar: Condvar,
}

impl BackendEvent {
    /// Create a new unsignaled event
    pub fn new() -> Self {
        BackendEvent {
            inner: Arc::new(EventInner {
                signaled: Mutex::new(false),
                condvar: Condvar::new(),
            }),
        }
    }

    /// Signal the event (mark as complete)
    pub fn signal(&self) {
        let mut signaled = self.inner.signaled.lock().unwrap();
        *signaled = true;
        self.inner.condvar.notify_all();
    }

    /// Wait for the event to be signaled (blocking)
    pub fn wait(&self) {
        let mut signaled = self.inner.signaled.lock().unwrap();
        while !*signaled {
            signaled = self.inner.condvar.wait(signaled).unwrap();
        }
    }

    /// Check if the event has been signaled
    pub fn is_signaled(&self) -> bool {
        *self.inner.signaled.lock().unwrap()
    }

    /// Reset the event (make it unsignaled again)
    pub fn reset(&self) {
        let mut signaled = self.inner.signaled.lock().unwrap();
        *signaled = false;
    }

    /// Check if this event shares state with another
    pub fn shares_state_with(&self, other: &BackendEvent) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl Clone for BackendEvent {
    fn clone(&self) -> Self {
        BackendEvent {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl Default for BackendEvent {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Async tensor set/get
// ============================================================================

/// Asynchronously set tensor data from host memory
///
/// This mirrors `ggml_backend_tensor_set_async`. The operation may complete
/// asynchronously, so call `synchronize()` to wait for completion.
///
/// # Arguments
/// * `dst` - Destination tensor
/// * `src` - Source data pointer
/// * `src_size` - Size of source data in bytes
/// * `backend` - Backend to perform the operation on
///
/// # Returns
/// `Ok(())` if the operation was submitted successfully, `Err` if the backend
/// doesn't support async operations.
pub fn tensor_set_async(
    dst: &mut Tensor,
    src: *const std::ffi::c_void,
    src_size: usize,
    backend: &crate::Backend,
) -> Result<(), AsyncError> {
    // For CPU backend, we can perform the operation immediately
    // For GPU backends, this would submit to a queue
    if backend.is_cpu() {
        // TODO: In a full implementation, this would copy data to the tensor's buffer
        // For now, just validate inputs
        if dst.data.is_null() {
            return Err(AsyncError::InvalidTensor(
                "destination tensor has null data",
            ));
        }
        if src.is_null() && src_size > 0 {
            return Err(AsyncError::InvalidInput("source pointer is null"));
        }
        Ok(())
    } else {
        // For non-CPU backends, check if async is supported
        let props = crate::backend_device_get_props(backend);
        if !props.caps.async_capable {
            return Err(AsyncError::AsyncNotSupported);
        }
        // TODO: Submit to backend's async queue
        Ok(())
    }
}

/// Asynchronously get tensor data to host memory
///
/// This mirrors `ggml_backend_tensor_get_async`. The operation may complete
/// asynchronously, so call `synchronize()` to wait for completion.
///
/// # Arguments
/// * `dst` - Destination buffer
/// * `src` - Source tensor
/// * `dst_size` - Size of destination buffer in bytes
/// * `backend` - Backend to perform the operation on
///
/// # Returns
/// `Ok(())` if the operation was submitted successfully, `Err` if the backend
/// doesn't support async operations.
pub fn tensor_get_async(
    dst: *mut std::ffi::c_void,
    src: &Tensor,
    dst_size: usize,
    backend: &crate::Backend,
) -> Result<(), AsyncError> {
    // For CPU backend, we can perform the operation immediately
    if backend.is_cpu() {
        // TODO: In a full implementation, this would copy data from the tensor's buffer
        if src.data.is_null() {
            return Err(AsyncError::InvalidTensor("source tensor has null data"));
        }
        if dst.is_null() && dst_size > 0 {
            return Err(AsyncError::InvalidInput("destination pointer is null"));
        }
        Ok(())
    } else {
        // For non-CPU backends, check if async is supported
        let props = crate::backend_device_get_props(backend);
        if !props.caps.async_capable {
            return Err(AsyncError::AsyncNotSupported);
        }
        // TODO: Submit to backend's async queue
        Ok(())
    }
}

/// Synchronize all pending async operations on a backend
///
/// This mirrors `ggml_backend_synchronize`. It waits for all pending
/// async operations on the given backend to complete.
///
/// # Arguments
/// * `backend` - Backend to synchronize
pub fn synchronize(backend: &crate::Backend) {
    // For CPU backend, operations are typically synchronous
    // For GPU backends, this would wait for the queue to drain
    if !backend.is_cpu() {
        let props = crate::backend_device_get_props(backend);
        if props.caps.async_capable {
            // TODO: Wait for GPU backend queue to complete
        }
    }
}

/// Synchronize all pending operations on multiple backends
///
/// This mirrors `ggml_backend_synchronize` for multi-backend scenarios.
///
/// # Arguments
/// * `backends` - Backends to synchronize
pub fn synchronize_all(backends: &[&crate::Backend]) {
    for backend in backends {
        synchronize(backend);
    }
}

// ============================================================================
// Async tensor operations with event support
// ============================================================================

/// Submit an async tensor set operation and return an event
///
/// This submits a tensor set operation and returns an event that can be
/// used to wait for completion.
///
/// # Arguments
/// * `dst` - Destination tensor
/// * `src` - Source data pointer
/// * `backend` - Backend to perform the operation on
///
/// # Returns
/// `Ok(BackendEvent)` that will be signaled when the operation completes,
/// `Err` if the backend doesn't support async operations.
pub fn tensor_set_with_event(
    dst: &mut Tensor,
    src: *const std::ffi::c_void,
    backend: &crate::Backend,
) -> Result<BackendEvent, AsyncError> {
    let event = BackendEvent::new();

    // Perform the operation (in a real implementation, this would be async)
    tensor_set_async(dst, src, 0, backend)?;

    // Signal the event immediately for CPU backend
    event.signal();

    Ok(event)
}

/// Submit an async tensor get operation and return an event
///
/// This submits a tensor get operation and returns an event that can be
/// used to wait for completion.
///
/// # Arguments
/// * `dst` - Destination buffer
/// * `src` - Source tensor
/// * `backend` - Backend to perform the operation on
///
/// # Returns
/// `Ok(BackendEvent)` that will be signaled when the operation completes,
/// `Err` if the backend doesn't support async operations.
pub fn tensor_get_with_event(
    dst: *mut std::ffi::c_void,
    src: &Tensor,
    backend: &crate::Backend,
) -> Result<BackendEvent, AsyncError> {
    let event = BackendEvent::new();

    // Perform the operation (in a real implementation, this would be async)
    tensor_get_async(dst, src, 0, backend)?;

    // Signal the event immediately for CPU backend
    event.signal();

    Ok(event)
}

/// Wait for multiple events to complete
///
/// # Arguments
/// * `events` - Events to wait for
pub fn wait_for_events(events: &[&BackendEvent]) {
    for event in events {
        event.wait();
    }
}

/// Wait for any of the events to complete
///
/// # Arguments
/// * `events` - Events to wait for
///
/// # Returns
/// Index of the first event that completed, or `None` if no events provided
pub fn wait_for_any_event(events: &[&BackendEvent]) -> Option<usize> {
    if events.is_empty() {
        return None;
    }

    // Simple polling implementation
    // In a real implementation, this would use a more efficient mechanism
    for (i, event) in events.iter().enumerate() {
        if event.is_signaled() {
            return Some(i);
        }
    }

    // Block until at least one event is signaled
    loop {
        for (i, event) in events.iter().enumerate() {
            if event.is_signaled() {
                return Some(i);
            }
        }
        std::thread::yield_now();
    }
}

// ============================================================================
// Async error types
// ============================================================================

/// Error type for async backend operations
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsyncError {
    /// Backend doesn't support async operations
    AsyncNotSupported,
    /// Invalid tensor provided
    InvalidTensor(&'static str),
    /// Invalid input pointer
    InvalidInput(&'static str),
    /// Backend-specific error
    BackendError(String),
}

impl std::fmt::Display for AsyncError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AsyncError::AsyncNotSupported => write!(f, "Async operations not supported"),
            AsyncError::InvalidTensor(msg) => write!(f, "Invalid tensor: {}", msg),
            AsyncError::InvalidInput(msg) => write!(f, "Invalid input: {}", msg),
            AsyncError::BackendError(msg) => write!(f, "Backend error: {}", msg),
        }
    }
}

impl std::error::Error for AsyncError {}

// ============================================================================
// Async backend trait extension
// ============================================================================

/// Extension trait for backends that support async operations
pub trait BackendAsync {
    /// Check if this backend supports async operations
    fn is_async_capable(&self) -> bool;

    /// Submit an async tensor set operation
    fn tensor_set_async(
        &self,
        dst: &mut Tensor,
        src: *const std::ffi::c_void,
        src_size: usize,
    ) -> Result<(), AsyncError>;

    /// Submit an async tensor get operation
    fn tensor_get_async(
        &self,
        dst: *mut std::ffi::c_void,
        src: &Tensor,
        dst_size: usize,
    ) -> Result<(), AsyncError>;

    /// Synchronize all pending operations
    fn synchronize(&self);

    /// Submit a tensor set operation and return an event
    fn tensor_set_with_event(
        &self,
        dst: &mut Tensor,
        src: *const std::ffi::c_void,
    ) -> Result<BackendEvent, AsyncError>;

    /// Submit a tensor get operation and return an event
    fn tensor_get_with_event(
        &self,
        dst: *mut std::ffi::c_void,
        src: &Tensor,
    ) -> Result<BackendEvent, AsyncError>;
}

impl BackendAsync for crate::Backend {
    fn is_async_capable(&self) -> bool {
        if self.is_cpu() {
            // CPU backend can always do async (it's just synchronous in practice)
            true
        } else {
            let props = crate::backend_device_get_props(self);
            props.caps.async_capable
        }
    }

    fn tensor_set_async(
        &self,
        dst: &mut Tensor,
        src: *const std::ffi::c_void,
        src_size: usize,
    ) -> Result<(), AsyncError> {
        tensor_set_async(dst, src, src_size, self)
    }

    fn tensor_get_async(
        &self,
        dst: *mut std::ffi::c_void,
        src: &Tensor,
        dst_size: usize,
    ) -> Result<(), AsyncError> {
        tensor_get_async(dst, src, dst_size, self)
    }

    fn synchronize(&self) {
        synchronize(self);
    }

    fn tensor_set_with_event(
        &self,
        dst: &mut Tensor,
        src: *const std::ffi::c_void,
    ) -> Result<BackendEvent, AsyncError> {
        tensor_set_with_event(dst, src, self)
    }

    fn tensor_get_with_event(
        &self,
        dst: *mut std::ffi::c_void,
        src: &Tensor,
    ) -> Result<BackendEvent, AsyncError> {
        tensor_get_with_event(dst, src, self)
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_event_creation() {
        let event = BackendEvent::new();
        assert!(!event.is_signaled());
    }

    #[test]
    fn test_event_signal_and_wait() {
        let event = BackendEvent::new();

        // Signal and wait should not hang
        event.signal();
        event.wait();
        assert!(event.is_signaled());
    }

    #[test]
    fn test_event_wait_before_signal() {
        let event = BackendEvent::new();
        let event_clone = event.clone();

        // Spawn a thread that will wait for the event
        let handle = std::thread::spawn(move || {
            event_clone.wait();
        });

        // Signal the event from the main thread
        std::thread::sleep(std::time::Duration::from_millis(10));
        event.signal();

        // Wait for the thread to complete
        handle.join().unwrap();
    }

    #[test]
    fn test_event_clone_shares_state() {
        let event1 = BackendEvent::new();
        let event2 = event1.clone();

        assert!(event1.shares_state_with(&event2));

        // Signal through one, check through the other
        event1.signal();
        assert!(event2.is_signaled());
    }

    #[test]
    fn test_event_reset() {
        let event = BackendEvent::new();
        event.signal();
        assert!(event.is_signaled());

        event.reset();
        assert!(!event.is_signaled());
    }

    #[test]
    fn test_backend_event_trait() {
        use std::ffi::c_void;

        let backend = crate::Backend::cpu_init();
        assert!(backend.is_async_capable());

        // Test tensor_get_with_event with a tensor that has valid data
        let mut data = vec![0f32; 10];
        let mut tensor = crate::Tensor::new(crate::Type::F32, &[10, 0, 0, 0]);
        tensor.data = data.as_mut_ptr() as *mut c_void;

        let mut output = vec![0f32; 10];
        let event = backend.tensor_get_with_event(output.as_mut_ptr() as *mut c_void, &tensor);
        // This should work for CPU backend
        assert!(event.is_ok());
        // Event should be signaled immediately for CPU backend
        assert!(event.unwrap().is_signaled());
    }

    #[test]
    fn test_wait_for_events() {
        let event1 = BackendEvent::new();
        let event2 = BackendEvent::new();

        // Both unsignaled
        assert!(!event1.is_signaled());
        assert!(!event2.is_signaled());

        // Signal both (wait_for_events waits for ALL events)
        event1.signal();
        event2.signal();

        // Wait for both
        wait_for_events(&[&event1, &event2]);
        assert!(event1.is_signaled());
        assert!(event2.is_signaled());
    }

    #[test]
    fn test_wait_for_any_event() {
        let event1 = BackendEvent::new();
        let event2 = BackendEvent::new();

        // Signal event2
        event2.signal();

        // Wait for any
        let result = wait_for_any_event(&[&event1, &event2]);
        assert_eq!(result, Some(1)); // event2 is at index 1
    }

    #[test]
    fn test_wait_for_any_event_empty() {
        let result = wait_for_any_event(&[]);
        assert_eq!(result, None);
    }

    #[test]
    fn test_async_error_display() {
        let err = AsyncError::AsyncNotSupported;
        assert_eq!(format!("{}", err), "Async operations not supported");

        let err = AsyncError::InvalidTensor("test message");
        assert_eq!(format!("{}", err), "Invalid tensor: test message");

        let err = AsyncError::BackendError("detail".to_string());
        assert_eq!(format!("{}", err), "Backend error: detail");
    }
}
