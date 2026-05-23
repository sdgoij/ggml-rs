//! Backend abstraction for compute devices

use crate::tensor::Tensor;
use crate::types::*;
use crate::Status;
use std::ffi::c_void;

/// Backend buffer type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendBufferType {
    /// Device pointer
    device: *mut BackendDevice,

    /// Type ID
    type_id: u32,
}

/// Backend device (GPU, CPU, etc.)
#[derive(Debug)]
pub struct BackendDevice {
    /// Device name
    name: String,

    /// Device type
    dev_type: DeviceType,

    /// Memory info
    memory_free: usize,
    memory_total: usize,

    /// Capabilities
    caps: DeviceCaps,

    /// Properties
    props: DeviceProps,
}

/// Device type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DeviceType {
    /// CPU device
    Cpu = 0,
    /// GPU device
    Gpu = 1,
    /// Integrated GPU
    Igpu = 2,
    /// Accelerator
    Accel = 3,
    /// Meta device
    Meta = 4,
}

/// Device capabilities
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceCaps {
    /// Supports async operations
    pub async_capable: bool,
    /// Supports host buffer
    pub host_buffer: bool,
    /// Supports buffer from host pointer
    pub buffer_from_host_ptr: bool,
    /// Supports events
    pub events: bool,
}

/// Device properties
#[derive(Debug, Clone)]
pub struct DeviceProps {
    /// Device name
    pub name: String,
    /// Device description
    pub description: String,
    /// Free memory
    pub memory_free: usize,
    /// Total memory
    pub memory_total: usize,
    /// Device type
    pub type_: DeviceType,
    /// Device ID
    pub device_id: String,
    /// Capabilities
    pub caps: DeviceCaps,
}

/// Backend (compute device)
#[derive(Debug, Clone)]
pub struct Backend {
    /// Backend type
    backend_type: BackendType,

    /// Device
    device: *mut BackendDevice,

    /// Name
    name: String,

    /// GUID
    guid: [u8; 16],
}

/// Backend type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendType {
    /// Unknown backend
    Unknown,
    /// CPU backend
    CPU,
    /// CUDA backend
    CUDA,
    /// Metal backend
    Metal,
    /// Vulkan backend
    Vulkan,
    /// SYCL backend
    SYCL,
    /// Hip backend
    Hip,
    /// OpenCL backend
    OpenCL,
}

impl Backend {
    /// Create a new CPU backend
    pub fn cpu_init() -> Self {
        Backend {
            backend_type: BackendType::CPU,
            device: std::ptr::null_mut(),
            name: "CPU".to_string(),
            guid: [0u8; 16],
        }
    }

    /// Check if this is a CPU backend
    pub fn is_cpu(&self) -> bool {
        self.backend_type == BackendType::CPU
    }

    /// Get the backend name
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Get the backend GUID
    pub fn guid(&self) -> &[u8; 16] {
        &self.guid
    }
}

impl Default for Backend {
    fn default() -> Self {
        Self::cpu_init()
    }
}

/// Backend buffer for tensor allocation
#[derive(Debug)]
pub struct BackendBuffer {
    /// Buffer type
    buft: BackendBufferType,

    /// Buffer size
    size: usize,

    /// Base pointer
    base: *mut u8,

    /// Alignment
    alignment: usize,

    /// Max size
    max_size: usize,

    /// Usage
    usage: BufferUsage,
}

/// Buffer usage
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum BufferUsage {
    /// Any usage
    Any = 0,
    /// Weights
    Weights = 1,
    /// Compute
    Compute = 2,
}

impl BackendBuffer {
    /// Get the base pointer
    pub fn base(&self) -> *mut u8 {
        self.base
    }

    /// Get the buffer size
    pub fn size(&self) -> usize {
        self.size
    }

    /// Get the alignment
    pub fn alignment(&self) -> usize {
        self.alignment
    }
}

/// Backend registry
#[derive(Debug)]
pub struct BackendRegistry {
    /// Registered backends
    backends: Vec<Backend>,
}

impl BackendRegistry {
    /// Create a new registry
    pub fn new() -> Self {
        BackendRegistry {
            backends: Vec::new(),
        }
    }

    /// Register a backend
    pub fn register(&mut self, backend: Backend) {
        self.backends.push(backend);
    }

    /// Get the number of registered backends
    pub fn len(&self) -> usize {
        self.backends.len()
    }

    /// Check if there are any registered backends
    pub fn is_empty(&self) -> bool {
        self.backends.is_empty()
    }

    /// Get a backend by index
    pub fn get(&self, index: usize) -> Option<&Backend> {
        self.backends.get(index)
    }

    /// Find a backend by name
    pub fn by_name(&self, name: &str) -> Option<&Backend> {
        self.backends.iter().find(|b| b.name() == name)
    }

    /// Get the best backend for computation
    pub fn best(&self) -> Option<&Backend> {
        // Prefer GPU backends over CPU
        self.backends
            .iter()
            .find(|b| !b.is_cpu())
            .or_else(|| self.backends.first())
    }
}

impl Default for BackendRegistry {
    fn default() -> Self {
        let mut reg = Self::new();
        reg.register(Backend::cpu_init());
        reg
    }
}

/// Backend scheduler for managing multiple backends
#[derive(Debug)]
pub struct Scheduler {
    /// Registered backends
    backends: Vec<Backend>,

    /// Number of backends
    n_backends: usize,

    /// Number of splits
    n_splits: usize,

    /// Number of copies
    n_copies: usize,

    /// Allocator
    allocator: *mut c_void,
}

impl Scheduler {
    /// Create a new scheduler with the given backends
    pub fn new(backends: &[Backend]) -> Self {
        Scheduler {
            backends: backends.to_vec(),
            n_backends: backends.len(),
            n_splits: 1,
            n_copies: 1,
            allocator: std::ptr::null_mut(),
        }
    }

    /// Get the number of backends
    pub fn n_backends(&self) -> usize {
        self.n_backends
    }

    /// Get the number of splits
    pub fn n_splits(&self) -> usize {
        self.n_splits
    }
}

/// Copy tensor data between backends
pub fn tensor_copy(_dst: &Tensor, _src: &Tensor) {
    // TODO: implement tensor copying
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backend_creation() {
        let backend = Backend::cpu_init();
        assert!(backend.is_cpu());
        assert_eq!(backend.name(), "CPU");
    }

    #[test]
    fn test_registry() {
        let mut reg = BackendRegistry::new();

        assert!(reg.is_empty());

        reg.register(Backend::cpu_init());
        assert!(!reg.is_empty());
        assert_eq!(reg.len(), 1);

        assert!(reg.by_name("CPU").is_some());
        assert!(reg.by_name("GPU").is_none());
    }

    #[test]
    fn test_scheduler() {
        let backends = vec![Backend::cpu_init()];
        let sched = Scheduler::new(&backends);

        assert_eq!(sched.n_backends(), 1);
        assert_eq!(sched.n_splits(), 1);
    }
}
