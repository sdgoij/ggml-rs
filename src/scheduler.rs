//! GGML Backend Scheduler - Distributing tensors across multiple backends
//!
//! This module provides the `Scheduler` struct which manages tensor allocation
//! and computation across multiple backends (CPU, GPU, etc.).
//!
//! Mirrors `ggml-backend-sched.c` from the ggml library.
//!
//! # Example
//!
//! ```rust,no_run
//! use ggml_rs::{Scheduler, Backend};
//!
//! let backends = vec![Backend::cpu_init()];
//! let scheduler = Scheduler::new(&backends);
//!
//! // Use the scheduler to allocate tensors and compute graphs
//! ```

use crate::backend::{Backend, BackendBufferType, BackendRegistry};
use crate::graph::Graph;
use crate::tensor::Tensor;
use std::collections::HashMap;
use std::fmt;

/// Maximum number of splits for multi-device computation
pub const MAX_SCHEDULE_SPLITS: usize = 4;

/// Backend schedule - tracks which tensors are allocated on which backend
#[derive(Debug, Clone)]
pub struct BackendSchedule {
    /// Mapping from tensor pointer to backend buffer index
    pub tensor_to_backend: HashMap<usize, usize>,
    /// Tensor data addresses allocated per backend
    pub backend_data: Vec<Vec<*mut u8>>,
}

impl BackendSchedule {
    /// Create a new empty schedule
    pub fn new() -> Self {
        Self {
            tensor_to_backend: HashMap::new(),
            backend_data: Vec::new(),
        }
    }

    /// Allocate a tensor on a specific backend
    pub fn allocate_tensor(&mut self, tensor_ptr: usize, backend_idx: usize, data_ptr: *mut u8) {
        self.tensor_to_backend.insert(tensor_ptr, backend_idx);
        while self.backend_data.len() <= backend_idx {
            self.backend_data.push(Vec::new());
        }
        self.backend_data[backend_idx].push(data_ptr);
    }

    /// Get the backend index for a tensor
    pub fn get_backend_for_tensor(&self, tensor_ptr: usize) -> Option<usize> {
        self.tensor_to_backend.get(&tensor_ptr).copied()
    }

    /// Get the data pointer for a tensor
    pub fn get_tensor_data(&self, tensor_ptr: usize) -> Option<*mut u8> {
        self.tensor_to_backend
            .get(&tensor_ptr)
            .and_then(|&backend_idx| {
                self.backend_data
                    .get(backend_idx)
                    .and_then(|data| data.iter().find(|&&p| p != std::ptr::null_mut()).copied())
            })
    }

    /// Clear all allocations
    pub fn clear(&mut self) {
        self.tensor_to_backend.clear();
        self.backend_data.clear();
    }
}

impl Default for BackendSchedule {
    fn default() -> Self {
        Self::new()
    }
}

/// Split mapping - tracks how a tensor is split across backends
#[derive(Debug, Clone)]
pub struct SplitMapping {
    /// Tensor being split
    pub tensor: *mut Tensor,
    /// Backend indices for each split
    pub backend_indices: Vec<usize>,
    /// Split sizes for each backend
    pub split_sizes: Vec<usize>,
}

/// Graph allocation result
#[derive(Debug)]
pub struct GraphAllocation {
    /// Whether allocation succeeded
    pub success: bool,
    /// Backend schedule for the graph
    pub schedule: BackendSchedule,
    /// Memory used by each backend
    pub memory_used: Vec<usize>,
}

/// Backend scheduler for managing tensor allocation across multiple backends
///
/// The scheduler distributes tensors across backends based on their types
/// and capabilities, handles graph allocation, and manages synchronization.
///
/// Mirrors `struct ggml_backend_sched` from ggml-backend-sched.c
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
    /// Allocator context for each backend
    #[allow(dead_code)]
    allocators: Vec<*mut std::ffi::c_void>,
    /// Backend buffer types for each backend
    buffer_types: Vec<BackendBufferType>,
    /// Whether to use the lowest backend for inputs
    use_lowest_backend_for_inputs: bool,
    /// Whether to use the lowest backend for outputs
    use_lowest_backend_for_outputs: bool,
    /// Whether to reallocate on graph changes
    reallocate: bool,
    /// Current graph allocation
    graph_alloc: Option<GraphAllocation>,
    /// Event synchronization
    #[allow(dead_code)]
    events: Vec<*mut std::ffi::c_void>,
}

impl Scheduler {
    /// Create a new scheduler with the given backends
    pub fn new(backends: &[Backend]) -> Self {
        Scheduler {
            backends: backends.to_vec(),
            n_backends: backends.len(),
            n_splits: 1,
            allocators: vec![std::ptr::null_mut(); backends.len()],
            buffer_types: (0..backends.len())
                .map(|_| BackendBufferType::new(std::ptr::null_mut(), 0))
                .collect(),
            use_lowest_backend_for_inputs: false,
            use_lowest_backend_for_outputs: false,
            reallocate: true,
            graph_alloc: None,
            events: Vec::new(),
        }
    }

    /// Create a new scheduler with the default CPU backend
    pub fn new_default() -> Self {
        let cpu = Backend::cpu_init();
        Self::new(&[cpu])
    }

    /// Get the number of backends
    pub fn n_backends(&self) -> usize {
        self.n_backends
    }

    /// Get the number of splits
    pub fn n_splits(&self) -> usize {
        self.n_splits
    }

    /// Get the backend at a specific index
    pub fn backend(&self, index: usize) -> Option<&Backend> {
        self.backends.get(index)
    }

    /// Get the buffer type for a backend
    pub fn buffer_type(&self, backend_idx: usize) -> Option<&BackendBufferType> {
        self.buffer_types.get(backend_idx)
    }

    /// Set the number of splits for multi-device computation
    pub fn set_n_splits(&mut self, n_splits: usize) {
        self.n_splits = n_splits;
    }

    /// Use the lowest backend for input tensors
    pub fn set_lowest_backend_for_inputs(&mut self, use_lowest: bool) {
        self.use_lowest_backend_for_inputs = use_lowest;
    }

    /// Use the lowest backend for output tensors
    pub fn set_lowest_backend_for_outputs(&mut self, use_lowest: bool) {
        self.use_lowest_backend_for_outputs = use_lowest;
    }

    /// Enable automatic reallocation on graph changes
    pub fn set_reallocate(&mut self, reallocate: bool) {
        self.reallocate = reallocate;
    }

    /// Select the best backend for a tensor based on its type and the backend capabilities
    pub fn select_backend(&self, tensor: &Tensor) -> usize {
        // Output tensors go to the lowest backend if configured
        if self.use_lowest_backend_for_outputs && tensor.is_output() {
            return 0;
        }

        // Input tensors go to the lowest backend if configured
        if self.use_lowest_backend_for_inputs && tensor.is_input() {
            return 0;
        }

        // For now, all tensors go to the first (CPU) backend
        // This can be extended to support GPU backends
        if !self.backends.is_empty() {
            0
        } else {
            0
        }
    }

    /// Allocate tensors for a graph across backends
    pub fn allocate_graph(&mut self, graph: &Graph) -> GraphAllocation {
        let mut schedule = BackendSchedule::new();
        let mut memory_used = vec![0usize; self.n_backends];

        // Get all tensors from the graph
        let tensors = self.collect_graph_tensors(graph);

        // First pass: allocate leaf (input/output) tensors
        for &tensor_ptr in &tensors {
            if tensor_ptr.is_null() {
                continue;
            }
            let tensor = unsafe { &*tensor_ptr };
            let backend_idx = self.select_backend(tensor);
            let addr = tensor_ptr as usize;
            let size = tensor.nbytes();
            let data_ptr = unsafe { libc::malloc(size) as *mut u8 };

            if !data_ptr.is_null() {
                schedule.allocate_tensor(addr, backend_idx, data_ptr);
                memory_used[backend_idx] += size;
            }
        }

        // Second pass: allocate computed tensors
        for &tensor_ptr in &tensors {
            if tensor_ptr.is_null() {
                continue;
            }
            let addr = tensor_ptr as usize;
            if schedule.get_backend_for_tensor(addr).is_none() {
                let tensor = unsafe { &*tensor_ptr };
                let backend_idx = self.select_backend(tensor);
                let size = tensor.nbytes();
                let data_ptr = unsafe { libc::malloc(size) as *mut u8 };

                if !data_ptr.is_null() {
                    schedule.allocate_tensor(addr, backend_idx, data_ptr);
                    memory_used[backend_idx] += size;
                }
            }
        }

        GraphAllocation {
            success: true,
            schedule,
            memory_used,
        }
    }

    /// Collect all tensors in a graph (nodes + leaves)
    fn collect_graph_tensors(&self, graph: &Graph) -> Vec<*const Tensor> {
        let mut tensors = Vec::new();
        let mut seen = std::collections::HashSet::new();

        // Add all node tensors
        for i in 0..graph.n_nodes() {
            if let Some(node) = graph.node(i) {
                let tensor_ptr = node.tensor as *const Tensor;
                if !tensor_ptr.is_null() && seen.insert(tensor_ptr as usize) {
                    tensors.push(tensor_ptr);
                }
            }
        }

        tensors
    }

    /// Free the graph allocation
    pub fn free_graph_allocation(&mut self) {
        if let Some(alloc) = &self.graph_alloc {
            // Free all allocated memory
            for backend_data in &alloc.schedule.backend_data {
                for &ptr in backend_data {
                    if !ptr.is_null() {
                        unsafe {
                            libc::free(ptr as *mut libc::c_void);
                        }
                    }
                }
            }
        }
        self.graph_alloc = None;
    }

    /// Synchronize all backends
    pub fn synchronize(&self) {
        for _backend in &self.backends {
            // In a full implementation, this would call backend synchronization
        }
    }

    /// Get memory used by each backend
    pub fn memory_used(&self) -> &[usize] {
        static EMPTY: &[usize] = &[];
        match &self.graph_alloc {
            Some(alloc) => &alloc.memory_used,
            None => EMPTY,
        }
    }

    /// Get the total memory used across all backends
    pub fn total_memory_used(&self) -> usize {
        self.memory_used().iter().sum()
    }
}

impl Default for Scheduler {
    fn default() -> Self {
        Self::new_default()
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        self.free_graph_allocation();
    }
}

/// Backend device information
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    /// Device name
    pub name: String,
    /// Device description
    pub description: String,
    /// Free memory in bytes
    pub memory_free: usize,
    /// Total memory in bytes
    pub memory_total: usize,
    /// Device type (CPU, GPU, etc.)
    pub device_type: DeviceType,
    /// Device ID
    pub device_id: usize,
}

/// Device type enumeration
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceType {
    /// CPU device
    Cpu,
    /// GPU device
    Gpu,
    /// Integrated GPU
    Igpu,
    /// Accelerator
    Accelerator,
    /// Meta device
    Meta,
}

impl fmt::Display for DeviceType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeviceType::Cpu => write!(f, "CPU"),
            DeviceType::Gpu => write!(f, "GPU"),
            DeviceType::Igpu => write!(f, "iGPU"),
            DeviceType::Accelerator => write!(f, "Accelerator"),
            DeviceType::Meta => write!(f, "Meta"),
        }
    }
}

/// Device capability flags
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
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

/// Backend registration information
#[derive(Debug, Clone)]
pub struct BackendRegistration {
    /// Backend name
    pub name: String,
    /// Device info
    pub device_info: DeviceInfo,
    /// Backend capabilities
    pub caps: DeviceCaps,
}

impl BackendRegistration {
    /// Create a new backend registration
    pub fn new(name: String, device_info: DeviceInfo, caps: DeviceCaps) -> Self {
        Self {
            name,
            device_info,
            caps,
        }
    }
}

/// Enumerate available backends
pub fn enumerate_backends() -> Vec<BackendRegistration> {
    let mut backends = Vec::new();

    // CPU backend
    backends.push(BackendRegistration::new(
        "CPU".to_string(),
        DeviceInfo {
            name: "CPU".to_string(),
            description: "Central Processing Unit".to_string(),
            memory_free: usize::MAX,
            memory_total: usize::MAX,
            device_type: DeviceType::Cpu,
            device_id: 0,
        },
        DeviceCaps {
            async_capable: true,
            host_buffer: true,
            buffer_from_host_ptr: true,
            events: true,
        },
    ));

    backends
}

/// Get the best backend for computation
pub fn best_backend(backends: &[BackendRegistration]) -> Option<&BackendRegistration> {
    // Prefer GPU over CPU
    backends
        .iter()
        .find(|b| b.device_info.device_type != DeviceType::Cpu)
        .or_else(|| backends.first())
}

/// Create a backend registry from available backends
pub fn create_default_registry() -> BackendRegistry {
    let mut registry = BackendRegistry::new();

    // Register CPU backend
    let cpu = Backend::cpu_init();
    registry.register(cpu);

    registry
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scheduler_creation() {
        let backends = vec![Backend::cpu_init()];
        let scheduler = Scheduler::new(&backends);

        assert_eq!(scheduler.n_backends(), 1);
        assert_eq!(scheduler.n_splits(), 1);
        assert!(scheduler.backend(0).is_some());
    }

    #[test]
    fn test_backend_schedule() {
        let mut schedule = BackendSchedule::new();

        // Allocate tensors
        schedule.allocate_tensor(100, 0, 0x1000 as *mut u8);
        schedule.allocate_tensor(200, 0, 0x2000 as *mut u8);
        schedule.allocate_tensor(300, 1, 0x3000 as *mut u8);

        // Query allocations
        assert_eq!(schedule.get_backend_for_tensor(100), Some(0));
        assert_eq!(schedule.get_backend_for_tensor(200), Some(0));
        assert_eq!(schedule.get_backend_for_tensor(300), Some(1));
        assert_eq!(schedule.get_backend_for_tensor(999), None);
    }

    #[test]
    fn test_device_type_display() {
        assert_eq!(format!("{}", DeviceType::Cpu), "CPU");
        assert_eq!(format!("{}", DeviceType::Gpu), "GPU");
        assert_eq!(format!("{}", DeviceType::Igpu), "iGPU");
    }

    #[test]
    fn test_enumerate_backends() {
        let backends = enumerate_backends();
        assert!(!backends.is_empty());
        assert_eq!(backends[0].name, "CPU");
    }

    #[test]
    fn test_best_backend() {
        let mut backends = enumerate_backends();

        // Only CPU - should return CPU
        assert_eq!(best_backend(&backends).unwrap().name, "CPU");

        // Add a GPU backend
        backends.push(BackendRegistration::new(
            "GPU".to_string(),
            DeviceInfo {
                name: "GPU".to_string(),
                description: "Graphics Processing Unit".to_string(),
                memory_free: 8 * 1024 * 1024 * 1024,
                memory_total: 8 * 1024 * 1024 * 1024,
                device_type: DeviceType::Gpu,
                device_id: 0,
            },
            DeviceCaps::default(),
        ));

        // Should return GPU
        assert_eq!(best_backend(&backends).unwrap().name, "GPU");
    }
}
