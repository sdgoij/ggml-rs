//! Backend abstraction for compute devices

pub mod cpu;

use crate::tensor::Tensor;
#[allow(unused_imports)]
use crate::types::*;
use crate::MEM_ALIGN;
use std::ffi::c_void;

// ============================================================================
// FFI bindings for ggml C++ library
// ============================================================================

#[cfg(feature = "cpu")]
extern "C" {
    fn ggml_backend_cpu_init() -> *mut c_void;
    #[allow(dead_code)]
    fn ggml_backend_cpu_set_n_threads(backend: *mut c_void, n_threads: i32);
}

/// Extern functions for the CUDA backend
#[cfg(feature = "cuda")]
extern "C" {
    fn ggml_backend_cuda_init(device_id: i32) -> *mut c_void;
}

/// Backend buffer type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendBufferType {
    /// Device pointer
    device: *mut BackendDevice,

    /// Type ID
    type_id: u32,

    /// Maximum buffer size
    max_size: usize,

    /// Alignment requirement
    alignment: usize,
}

impl BackendBufferType {
    /// Create a new backend buffer type
    pub fn new(device: *mut BackendDevice, type_id: u32) -> Self {
        Self {
            device,
            type_id,
            max_size: usize::MAX,
            alignment: MEM_ALIGN,
        }
    }

    /// Get the maximum buffer size
    pub fn get_max_size(&self) -> Option<usize> {
        if self.max_size == usize::MAX {
            None
        } else {
            Some(self.max_size)
        }
    }

    /// Get the alignment requirement
    pub fn alignment(&self) -> usize {
        self.alignment
    }
}

/// Backend device (GPU, CPU, etc.)
#[allow(dead_code)]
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
#[allow(dead_code)]
pub struct Backend {
    /// Backend type
    backend_type: BackendType,

    /// Opaque device pointer (either Rust BackendDevice or C++ ggml_backend_t)
    device_ptr: *mut c_void,

    /// Whether this backend is linked to C++ ggml library
    #[allow(dead_code)]
    is_native: bool,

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
            device_ptr: std::ptr::null_mut(),
            is_native: true,
            name: "CPU".to_string(),
            guid: [0u8; 16],
        }
    }

    /// Initialize the C++ CPU backend via FFI
    #[cfg(feature = "cpu")]
    pub fn cpu_init_native() -> Option<Self> {
        let ptr = unsafe { ggml_backend_cpu_init() };
        if ptr.is_null() {
            return None;
        }
        Some(Backend {
            backend_type: BackendType::CPU,
            device_ptr: ptr,
            is_native: true,
            name: "CPU".to_string(),
            guid: [0u8; 16],
        })
    }

    /// Initialize the C++ CUDA backend via FFI
    #[cfg(feature = "cuda")]
    pub fn cuda_init(device_id: i32) -> Option<Self> {
        let ptr = unsafe { ggml_backend_cuda_init(device_id) };
        if ptr.is_null() {
            return None;
        }
        Some(Backend {
            backend_type: BackendType::CUDA,
            device_ptr: ptr,
            is_native: true,
            name: format!("CUDA:{}", device_id),
            guid: [0u8; 16],
        })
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

    /// Get the native device pointer
    pub fn device_ptr(&self) -> *mut c_void {
        self.device_ptr
    }
}

impl Default for Backend {
    fn default() -> Self {
        Self::cpu_init()
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        // If this is a native backend, the C++ library will manage its own lifetime
        // We don't need to do anything here
    }
}

/// Backend buffer for tensor allocation
#[allow(dead_code)]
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
    /// Create a new backend buffer
    pub fn new(buft: BackendBufferType, size: usize, usage: BufferUsage) -> Self {
        Self {
            buft,
            size,
            base: std::ptr::null_mut(),
            alignment: 1,
            max_size: size,
            usage,
        }
    }

    /// Get the base pointer
    pub fn base(&self) -> *mut u8 {
        self.base
    }

    /// Get the buffer type
    pub fn buft(&self) -> &BackendBufferType {
        &self.buft
    }

    /// Get the buffer size
    pub fn size(&self) -> usize {
        self.size
    }

    /// Get the alignment
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Get the max size
    pub fn max_size(&self) -> usize {
        self.max_size
    }

    /// Get the buffer usage
    pub fn usage(&self) -> BufferUsage {
        self.usage
    }
}

/// Backend registry
#[allow(dead_code)]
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
        #[cfg(feature = "cpu")]
        {
            if let Some(native) = Backend::cpu_init_native() {
                // Only register native if it's different from our Rust fallback
                if !native.name().is_empty() {
                    reg.register(native);
                }
            }
        }
        #[cfg(feature = "cuda")]
        {
            if let Some(cuda) = Backend::cuda_init(0) {
                reg.register(cuda);
            }
        }
        reg
    }
}

/// Backend scheduler for managing multiple backends (legacy, moved to scheduler.rs)
#[derive(Debug)]
pub struct Scheduler {
    /// Registered backends
    #[allow(dead_code)]
    backends: Vec<Backend>,

    /// Number of backends
    #[allow(dead_code)]
    n_backends: usize,

    /// Number of splits
    #[allow(dead_code)]
    n_splits: usize,

    /// Number of copies
    #[allow(dead_code)]
    n_copies: usize,

    /// Allocator
    #[allow(dead_code)]
    allocator: *mut c_void,
}

#[allow(dead_code)]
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

// ============================================================================
// Backend functions mirroring ggml.h
// ============================================================================

/// Backend buffer type
pub fn backend_buffer_type(_backend: &Backend, _type: crate::Type) -> BackendBufferType {
    // TODO: Implement proper buffer type creation
    BackendBufferType::new(std::ptr::null_mut(), _type as u32)
}

/// Backend buffer allocation
pub fn backend_buffer_alloc(
    _buft: &BackendBufferType,
    _size: usize,
    _alignment: usize,
) -> Option<BackendBuffer> {
    Some(BackendBuffer {
        buft: _buft.clone(),
        size: _size,
        base: std::ptr::null_mut(),
        alignment: _alignment,
        max_size: _size,
        usage: BufferUsage::Any,
    })
}

/// Backend buffer freeing
pub fn backend_buffer_free(_buffer: &mut BackendBuffer) {
    // TODO: Implement proper buffer freeing
}

/// Backend buffer mapping
pub fn backend_buffer_map(
    _buffer: &BackendBuffer,
    _data: *mut std::ffi::c_void,
) -> *mut std::ffi::c_void {
    _buffer.base() as *mut std::ffi::c_void
}

/// Backend buffer unmap
pub fn backend_buffer_unmap(_buffer: &BackendBuffer) {}

/// Backend buffer data pointer
pub fn backend_buffer_data(buffer: &BackendBuffer) -> *mut std::ffi::c_void {
    buffer.base() as *mut std::ffi::c_void
}

/// Backend buffer size
pub fn backend_buffer_size(buffer: &BackendBuffer) -> usize {
    buffer.size()
}

/// Backend buffer alignment
pub fn backend_buffer_alignment(buffer: &BackendBuffer) -> usize {
    buffer.alignment()
}

/// Backend buffer max size
pub fn backend_buffer_max_size(buffer: &BackendBuffer) -> usize {
    buffer.max_size()
}

/// Backend buffer usage
pub fn backend_buffer_usage(buffer: &BackendBuffer) -> BufferUsage {
    buffer.usage()
}

/// Backend buffer set usage
pub fn backend_buffer_set_usage(_buffer: &mut BackendBuffer, _usage: BufferUsage) {
    // TODO: Implement
}

/// Backend buffer type name
pub fn backend_buffer_type_name(_type: &BackendBufferType) -> &'static str {
    "unknown"
}

/// Backend device count
pub fn backend_device_count() -> i32 {
    1 // Only CPU for now
}

/// Backend device by index
pub fn backend_device_by_index(_device_index: i32) -> Option<Backend> {
    Some(Backend::cpu_init())
}

/// Backend device by name
pub fn backend_device_by_name(_name: &str) -> Option<Backend> {
    Some(Backend::cpu_init())
}

/// Backend device get props
pub fn backend_device_get_props(device: &Backend) -> DeviceProps {
    if device.is_cpu() {
        // CPU backend supports async operations (they're synchronous by default)
        DeviceProps {
            name: "CPU".to_string(),
            description: "CPU device".to_string(),
            memory_free: usize::MAX,
            memory_total: usize::MAX,
            type_: DeviceType::Cpu,
            device_id: "0".to_string(),
            caps: DeviceCaps {
                async_capable: true,
                host_buffer: true,
                buffer_from_host_ptr: true,
                events: true,
            },
        }
    } else {
        // For non-CPU backends, use provided values or defaults
        DeviceProps {
            name: device.name.clone(),
            description: format!("{} device", device.name),
            memory_free: 0,
            memory_total: 0,
            type_: DeviceType::Gpu,
            device_id: "0".to_string(),
            caps: DeviceCaps {
                async_capable: false,
                host_buffer: false,
                buffer_from_host_ptr: false,
                events: false,
            },
        }
    }
}

/// Backend get GUID
pub fn backend_guid(backend: &Backend) -> &[u8; 16] {
    backend.guid()
}

/// Backend matches GUID
pub fn backend_guid_matches(_guid: &[u8; 16], _target: &[u8; 16]) -> bool {
    true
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
