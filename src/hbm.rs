//! High Bandwidth Memory (HBM) support for ggml-rs
//!
//! Provides abstractions for allocating and managing tensors in high-bandwidth
//! memory regions. This includes:
//!
//! - **HBM buffer types** — allocate tensors in HBM or large-page memory
//! - **Memory pool management** — manage HBM regions with fine-grained control
//! - **External memory wrapping** — wrap existing memory as an HBM buffer
//! - **Memory queries** — discover available HBM memory on the system
//!
//! ## Design
//!
//! HBM support in ggml maps to the following concepts from `ggml-backend.h`:
//!
//! - `ggml_backend_dev_host_buffer_type()` — host-accessible buffer type
//! - `ggml_backend_dev_buffer_from_host_ptr()` — wrap external memory
//! - `ggml_backend_dev_memory()` — query device memory
//!
//! In this Rust port, we provide Rust-native implementations that work
//! alongside the existing CPU backend without requiring external FFI dependencies.

// ============================================================================
// HBM Buffer Type Constants
// ============================================================================

/// Default alignment for HBM buffers (must be page-aligned for large pages)
pub const HBM_DEFAULT_ALIGNMENT: usize = 4096;

/// Minimum allocation size for HBM (1 MiB)
pub const HBM_MIN_ALLOC: usize = 1 << 20;

/// Maximum number of HBM pools per device
pub const HBM_MAX_POOLS: usize = 16;

// ============================================================================
// HBM Memory Type
// ============================================================================

/// Represents a type of high-bandwidth memory
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum HbmType {
    /// Default/unspecified HBM type
    #[default]
    Default = 0,
    /// GPU HBM (HBM2/HBM2e) — typically on discrete GPUs
    GpuHbm = 1,
    /// Apple Unified Memory — CPU and GPU share the same physical memory
    AppleUnified = 2,
    /// Intel GPU Memory — iGPU shared memory
    IntelGpu = 3,
    /// Large Page Memory — OS-level large page allocation on CPU
    LargePage = 4,
    /// Memory-mapped I/O region
    Mmio = 5,
}

impl HbmType {
    /// Returns the human-readable name for this HBM type
    pub fn name(&self) -> &'static str {
        match self {
            HbmType::Default => "default",
            HbmType::GpuHbm => "gpu_hbm",
            HbmType::AppleUnified => "apple_unified",
            HbmType::IntelGpu => "intel_gpu",
            HbmType::LargePage => "large_page",
            HbmType::Mmio => "mmio",
        }
    }

    /// Whether this HBM type is host-accessible (can be read/written directly by CPU)
    pub fn is_host_accessible(&self) -> bool {
        matches!(
            self,
            HbmType::AppleUnified | HbmType::IntelGpu | HbmType::LargePage | HbmType::Mmio
        )
    }

    /// Typical bandwidth for this HBM type in GB/s (approximate)
    pub fn typical_bandwidth_gbs(&self) -> f64 {
        match self {
            HbmType::Default => 0.0,
            HbmType::GpuHbm => 3000.0,      // HBM2e ~3 GB/s per die
            HbmType::AppleUnified => 400.0, // Apple Silicon unified memory
            HbmType::IntelGpu => 100.0,     // iGPU shared memory
            HbmType::LargePage => 50.0,     // Similar to regular RAM
            HbmType::Mmio => 8.0,           // PCIe bandwidth
        }
    }
}

// ============================================================================
// HBM Buffer Type
// ============================================================================

/// A buffer type that allocates from HBM or special memory regions
#[derive(Debug, Clone)]
pub struct HbmBufferType {
    /// The type of HBM
    hbm_type: HbmType,

    /// Alignment requirement
    alignment: usize,

    /// Maximum buffer size (0 = unlimited)
    max_size: usize,

    /// Whether this buffer type is host-accessible
    host_accessible: bool,

    /// Name identifier for this buffer type
    name: String,
}

impl HbmBufferType {
    /// Create a new HBM buffer type
    pub fn new(hbm_type: HbmType) -> Self {
        Self {
            hbm_type,
            alignment: HBM_DEFAULT_ALIGNMENT,
            max_size: 0,
            host_accessible: hbm_type.is_host_accessible(),
            name: format!("hbm/{}", hbm_type.name()),
        }
    }

    /// Create a GPU HBM buffer type
    pub fn gpu_hbm() -> Self {
        Self::new(HbmType::GpuHbm)
    }

    /// Create an Apple Unified Memory buffer type
    pub fn apple_unified() -> Self {
        Self::new(HbmType::AppleUnified)
    }

    /// Create a large-page memory buffer type
    pub fn large_page() -> Self {
        Self::new(HbmType::LargePage)
    }

    /// Create an Intel GPU memory buffer type
    pub fn intel_gpu() -> Self {
        Self::new(HbmType::IntelGpu)
    }

    /// Create a memory-mapped I/O buffer type
    pub fn mmio() -> Self {
        Self::new(HbmType::Mmio)
    }

    /// Get the HBM type
    pub fn hbm_type(&self) -> HbmType {
        self.hbm_type
    }

    /// Get the alignment requirement
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Set the alignment requirement
    pub fn with_alignment(mut self, alignment: usize) -> Self {
        self.alignment = alignment;
        self
    }

    /// Get the maximum buffer size
    pub fn max_size(&self) -> usize {
        self.max_size
    }

    /// Set the maximum buffer size
    pub fn with_max_size(mut self, max_size: usize) -> Self {
        self.max_size = max_size;
        self
    }

    /// Whether this buffer type is host-accessible
    pub fn is_host_accessible(&self) -> bool {
        self.host_accessible
    }

    /// Get the name identifier
    pub fn name(&self) -> &str {
        &self.name
    }
}

// ============================================================================
// HBM Buffer
// ============================================================================

/// A buffer allocated from or wrapping HBM
#[derive(Debug)]
pub struct HbmBuffer {
    /// The buffer type
    buft: HbmBufferType,

    /// Buffer size in bytes
    size: usize,

    /// Base pointer
    base: *mut u8,

    /// Whether we own the memory (and need to free it)
    owns_memory: bool,

    /// Alignment used for this allocation
    alignment: usize,

    /// Usage hint
    usage: crate::backend::BufferUsage,
}

impl HbmBuffer {
    /// Allocate a new HBM buffer
    pub fn alloc(buft: &HbmBufferType, size: usize) -> Result<Self, HbmError> {
        let alignment = buft.alignment();
        let size = align_up(size, alignment);

        // Allocate memory with appropriate alignment
        let base = allocate_aligned(size, alignment)?;

        Ok(Self {
            buft: buft.clone(),
            size,
            base,
            owns_memory: true,
            alignment,
            usage: crate::backend::BufferUsage::Any,
        })
    }

    /// Wrap an existing memory region
    pub fn wrap(buft: HbmBufferType, base: *mut u8, size: usize) -> Self {
        let alignment = buft.alignment();
        Self {
            buft,
            size,
            base,
            owns_memory: false,
            alignment,
            usage: crate::backend::BufferUsage::Any,
        }
    }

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

    /// Get the buffer type
    pub fn buft(&self) -> &HbmBufferType {
        &self.buft
    }

    /// Get the buffer usage
    pub fn usage(&self) -> crate::backend::BufferUsage {
        self.usage
    }

    /// Set the buffer usage
    pub fn set_usage(&mut self, usage: crate::backend::BufferUsage) {
        self.usage = usage;
    }

    /// Whether this buffer owns its memory
    pub fn owns_memory(&self) -> bool {
        self.owns_memory
    }

    /// Whether the memory is host-accessible
    pub fn is_host_accessible(&self) -> bool {
        self.buft.is_host_accessible()
    }
}

impl Drop for HbmBuffer {
    fn drop(&mut self) {
        if self.owns_memory && !self.base.is_null() {
            free_aligned(self.base, self.size);
        }
    }
}

// ============================================================================
// HBM Memory Pool
// ============================================================================

/// A pool of pre-allocated HBM for fast allocation
#[derive(Debug)]
pub struct HbmPool {
    /// The buffer type for this pool
    buft: HbmBufferType,

    /// Total capacity of the pool
    capacity: usize,

    /// Used bytes
    used: usize,

    /// Whether the pool is active
    active: bool,
}

impl HbmPool {
    /// Create a new HBM pool
    pub fn new(buft: HbmBufferType, capacity: usize) -> Self {
        Self {
            buft,
            capacity,
            used: 0,
            active: true,
        }
    }

    /// Get the pool capacity
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Get the number of bytes used
    pub fn used(&self) -> usize {
        self.used
    }

    /// Get the remaining free space
    pub fn free(&self) -> usize {
        if self.active {
            self.capacity.saturating_sub(self.used)
        } else {
            0
        }
    }

    /// Get the utilization ratio (0.0 - 1.0)
    pub fn utilization(&self) -> f64 {
        if self.capacity == 0 {
            return 0.0;
        }
        self.used as f64 / self.capacity as f64
    }

    /// Check if the pool is active
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Activate or deactivate the pool
    #[allow(dead_code)]
    pub fn set_active(&mut self, active: bool) {
        self.active = active;
    }

    /// Try to allocate from this pool
    pub fn try_alloc(&mut self, size: usize) -> Result<usize, HbmError> {
        if !self.active {
            return Err(HbmError::PoolInactive);
        }

        let alignment = self.buft.alignment();
        let size = align_up(size, alignment);

        if size > self.free() {
            return Err(HbmError::PoolOutOfMemory {
                needed: size,
                available: self.free(),
            });
        }

        let offset = align_up(self.used, alignment);
        self.used = offset + size;
        Ok(offset)
    }

    /// Reset the pool (free all allocations)
    pub fn reset(&mut self) {
        self.used = 0;
    }
}

// ============================================================================
// HBM Memory Info
// ============================================================================

/// Information about available HBM on a device
#[derive(Debug, Clone)]
pub struct HbmMemoryInfo {
    /// The HBM type
    pub hbm_type: HbmType,

    /// Total memory in bytes
    pub memory_total: usize,

    /// Free memory in bytes
    pub memory_free: usize,

    /// Maximum single allocation size
    pub max_single_allocation: usize,

    /// Bandwidth in GB/s
    pub bandwidth_gbs: f64,

    /// Whether the memory is host-accessible
    pub host_accessible: bool,
}

impl HbmMemoryInfo {
    /// Create new HBM memory info
    pub fn new(hbm_type: HbmType, total: usize) -> Self {
        Self {
            hbm_type,
            memory_total: total,
            memory_free: total,
            max_single_allocation: total,
            bandwidth_gbs: hbm_type.typical_bandwidth_gbs(),
            host_accessible: hbm_type.is_host_accessible(),
        }
    }

    /// Get used memory
    pub fn memory_used(&self) -> usize {
        self.memory_total.saturating_sub(self.memory_free)
    }

    /// Get utilization ratio
    pub fn utilization(&self) -> f64 {
        if self.memory_total == 0 {
            return 0.0;
        }
        self.memory_used() as f64 / self.memory_total as f64
    }
}

// ============================================================================
// HBM Error
// ============================================================================

/// Errors that can occur during HBM operations
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HbmError {
    /// Out of HBM memory
    OutOfMemory {
        /// Bytes needed
        needed: usize,
        /// Bytes available
        available: usize,
    },
    /// Alignment constraint not met
    Alignment {
        /// Required alignment
        required: usize,
        /// Actual alignment achieved
        actual: usize,
    },
    /// HBM pool is not active
    PoolInactive,
    /// Pool is out of memory
    PoolOutOfMemory {
        /// Bytes needed
        needed: usize,
        /// Bytes available
        available: usize,
    },
    /// Invalid memory pointer
    InvalidPointer,
    /// Failed to allocate aligned memory
    AllocFailed,
    /// HBM type not supported on this platform
    NotSupported(HbmType),
}

impl std::fmt::Display for HbmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HbmError::OutOfMemory { needed, available } => {
                write!(
                    f,
                    "HBM out of memory: need {} bytes, {} available",
                    needed, available
                )
            }
            HbmError::Alignment { required, actual } => {
                write!(
                    f,
                    "Alignment error: required {} bytes, got {} bytes",
                    required, actual
                )
            }
            HbmError::PoolInactive => write!(f, "HBM pool is not active"),
            HbmError::PoolOutOfMemory { needed, available } => {
                write!(
                    f,
                    "HBM pool out of memory: need {} bytes, {} available",
                    needed, available
                )
            }
            HbmError::InvalidPointer => write!(f, "Invalid memory pointer"),
            HbmError::AllocFailed => write!(f, "Failed to allocate aligned memory"),
            HbmError::NotSupported(hbm_type) => {
                write!(f, "HBM type {:?} not supported", hbm_type)
            }
        }
    }
}

impl std::error::Error for HbmError {}

// ============================================================================
// HBM Discovery
// ============================================================================

/// Query available HBM memory on the system
pub fn hbm_memory_info() -> Vec<HbmMemoryInfo> {
    let mut infos = Vec::new();

    // Always report default HBM (regular RAM)
    let total = total_system_memory();
    infos.push(HbmMemoryInfo::new(HbmType::Default, total));

    // Report large page memory info
    infos.push(discover_large_page());

    // Platform-specific HBM types
    #[cfg(target_os = "macos")]
    {
        infos.push(discover_apple_unified());
    }

    infos
}

/// Query available HBM memory for a specific type
pub fn hbm_memory_info_for_type(hbm_type: HbmType) -> Option<HbmMemoryInfo> {
    match hbm_type {
        HbmType::Default => Some(HbmMemoryInfo::new(HbmType::Default, total_system_memory())),
        #[cfg(target_os = "macos")]
        HbmType::AppleUnified => Some(discover_apple_unified()),
        HbmType::LargePage => Some(discover_large_page()),
        _ => None,
    }
}

/// Discover large page memory availability
fn discover_large_page() -> HbmMemoryInfo {
    // Large pages typically use 2 MiB pages
    let page_size = 2 * 1024 * 1024;
    let total_memory = total_system_memory();

    // Estimate: typically 50-75% of RAM can be used for large pages
    let available_large = total_memory / 2;
    let num_large_pages = available_large / page_size;
    let total_large = num_large_pages * page_size;

    HbmMemoryInfo::new(HbmType::LargePage, total_large.min(total_memory))
}

/// Discover available HBM types on the system
pub fn discover_hbm_types() -> Vec<HbmType> {
    let mut types = Vec::new();

    // Always have default HBM type available (regular RAM treated as HBM)
    types.push(HbmType::Default);

    #[cfg(target_os = "macos")]
    {
        types.push(HbmType::AppleUnified);
    }

    types.push(HbmType::LargePage);

    types
}

// ============================================================================
// System HBM Info (platform-specific)
// ============================================================================

/// Get the total physical memory on the system
pub fn total_system_memory() -> usize {
    #[cfg(target_os = "macos")]
    {
        discover_apple_unified().memory_total
    }
    #[cfg(target_os = "linux")]
    {
        linux_total_memory()
    }
    #[cfg(target_os = "windows")]
    {
        windows_total_memory()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        // Default to a reasonable minimum
        1 << 30 // 1 GB
    }
}

/// Get the available (free) physical memory
pub fn available_system_memory() -> usize {
    #[cfg(target_os = "macos")]
    {
        discover_apple_unified().memory_free
    }
    #[cfg(target_os = "linux")]
    {
        linux_available_memory()
    }
    #[cfg(target_os = "windows")]
    {
        windows_available_memory()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        // Default to a reasonable minimum
        1 << 30 // 1 GB
    }
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Align a value up to the nearest multiple of `align`
pub const fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

/// Get the number of CPU cores (useful for HBM pool sizing)
pub fn num_cores() -> usize {
    num_cpus::get()
}

// ============================================================================
// Platform-specific implementations
// ============================================================================

#[cfg(target_os = "macos")]
mod apple {
    use super::*;
    use std::process::Command;

    /// Discover Apple Unified Memory info
    pub fn discover_apple_unified() -> HbmMemoryInfo {
        let mut total = 0usize;

        let result = Command::new("sysctl").args(&["-n", "hw.memsize"]).output();

        match result {
            Ok(output) if output.status.success() => {
                if let Ok(mem_str) = String::from_utf8(output.stdout) {
                    if let Ok(mem_bytes) = mem_str.trim().parse::<usize>() {
                        total = mem_bytes;
                    }
                }
            }
            _ => {}
        }

        if total == 0 {
            total = 1 << 33; // 8 GB fallback
        }

        HbmMemoryInfo::new(HbmType::AppleUnified, total)
    }
}

#[cfg(target_os = "macos")]
pub use apple::discover_apple_unified;

#[cfg(target_os = "linux")]
mod linux {
    use super::*;

    /// Get total system memory on Linux
    pub fn total_system_memory() -> usize {
        let mut total = 0usize;

        if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
            for line in content.lines() {
                if line.starts_with("MemTotal:") {
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() >= 2 {
                        if let Ok(kb) = parts[1].parse::<usize>() {
                            total = kb * 1024;
                        }
                    }
                    break;
                }
            }
        }

        if total == 0 {
            total = 1 << 30;
        }
        total
    }

    /// Get available memory on Linux
    pub fn available_memory() -> usize {
        let mut available = 0usize;

        if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
            for line in content.lines() {
                if line.starts_with("MemAvailable:") {
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() >= 2 {
                        if let Ok(kb) = parts[1].parse::<usize>() {
                            available = kb * 1024;
                        }
                    }
                    break;
                }
            }
        }

        if available == 0 {
            if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
                for line in content.lines() {
                    if line.starts_with("MemFree:") {
                        let parts: Vec<&str> = line.split_whitespace().collect();
                        if parts.len() >= 2 {
                            if let Ok(kb) = parts[1].parse::<usize>() {
                                available = kb * 1024;
                            }
                        }
                        break;
                    }
                }
            }
            if available == 0 {
                available = 1 << 30;
            }
        }
        available
    }
}

#[cfg(target_os = "linux")]
pub use linux::{
    available_memory as available_system_memory, total_system_memory as linux_total_memory,
};

#[cfg(target_os = "windows")]
mod windows {
    use std::ffi::c_void;
    use std::mem;

    extern "system" {
        fn GlobalMemoryStatusEx(lpBuffer: *mut c_void) -> i32;
    }

    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        dwl_total_phys: u64,
        dwl_available_phys: u64,
        dwl_total_page_file: u64,
        dwl_available_page_file: u64,
        dwl_total_virtual: u64,
        dwl_available_virtual: u64,
        dwl_available_extended_virtual: u64,
    }

    /// Get total system memory on Windows
    pub fn total_system_memory() -> usize {
        let mut memory_status: MemoryStatusEx = MemoryStatusEx {
            dw_length: mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            dwl_total_phys: 0,
            dwl_available_phys: 0,
            dwl_total_page_file: 0,
            dwl_available_page_file: 0,
            dwl_total_virtual: 0,
            dwl_available_virtual: 0,
            dwl_available_extended_virtual: 0,
        };

        unsafe {
            let ptr = &mut memory_status as *mut MemoryStatusEx as *mut c_void;
            let success = GlobalMemoryStatusEx(ptr);
            if success != 0 {
                return memory_status.dwl_total_phys as usize;
            }
        }
        1 << 30 // 1 GB fallback
    }

    /// Get available memory on Windows
    pub fn available_system_memory() -> usize {
        let mut memory_status: MemoryStatusEx = MemoryStatusEx {
            dw_length: mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            dwl_total_phys: 0,
            dwl_available_phys: 0,
            dwl_total_page_file: 0,
            dwl_available_page_file: 0,
            dwl_total_virtual: 0,
            dwl_available_virtual: 0,
            dwl_available_extended_virtual: 0,
        };

        unsafe {
            let ptr = &mut memory_status as *mut MemoryStatusEx as *mut c_void;
            let success = GlobalMemoryStatusEx(ptr);
            if success != 0 {
                return memory_status.dwl_available_phys as usize;
            }
        }
        // Fallback
        1 << 30 // 1 GB fallback
    }
}

#[cfg(target_os = "windows")]
pub use windows::{
    available_system_memory as windows_available_memory,
    total_system_memory as windows_total_memory,
};

// ============================================================================
// Aligned allocation (platform-specific)
// ============================================================================

/// Allocate memory with the given alignment
fn allocate_aligned(size: usize, alignment: usize) -> Result<*mut u8, HbmError> {
    // Alignment must be a power of 2
    debug_assert!(alignment.is_power_of_two());
    // Alignment must be at least pointer-sized
    debug_assert!(alignment >= std::mem::align_of::<usize>());

    // Use std::alloc for cross-platform aligned allocation
    unsafe {
        let aligned_size = align_up(size, alignment);

        // Align up to the next multiple of alignment
        let ptr = std::alloc::alloc(std::alloc::Layout::from_size_align_unchecked(
            aligned_size,
            alignment,
        )) as *mut u8;

        if !ptr.is_null() {
            // Zero-initialize the memory
            std::ptr::write_bytes(ptr, 0, aligned_size);
            Ok(ptr)
        } else {
            Err(HbmError::AllocFailed)
        }
    }
}

/// Free aligned memory
fn free_aligned(ptr: *mut u8, size: usize) {
    if !ptr.is_null() {
        unsafe {
            std::alloc::dealloc(ptr, std::alloc::Layout::from_size_align_unchecked(size, 1));
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hbm_type_names() {
        assert_eq!(HbmType::Default.name(), "default");
        assert_eq!(HbmType::GpuHbm.name(), "gpu_hbm");
        assert_eq!(HbmType::AppleUnified.name(), "apple_unified");
        assert_eq!(HbmType::LargePage.name(), "large_page");
    }

    #[test]
    fn test_hbm_type_host_accessible() {
        assert!(HbmType::AppleUnified.is_host_accessible());
        assert!(HbmType::LargePage.is_host_accessible());
        assert!(HbmType::IntelGpu.is_host_accessible());
        assert!(HbmType::Mmio.is_host_accessible());
        assert!(!HbmType::GpuHbm.is_host_accessible());
    }

    #[test]
    fn test_hbm_buffer_type_creation() {
        let gpu = HbmBufferType::gpu_hbm();
        assert_eq!(gpu.hbm_type(), HbmType::GpuHbm);
        assert!(!gpu.is_host_accessible());

        let unified = HbmBufferType::apple_unified();
        assert_eq!(unified.hbm_type(), HbmType::AppleUnified);
        assert!(unified.is_host_accessible());

        let large_page = HbmBufferType::large_page();
        assert_eq!(large_page.hbm_type(), HbmType::LargePage);
    }

    #[test]
    fn test_hbm_buffer_type_with_options() {
        let buft = HbmBufferType::gpu_hbm()
            .with_alignment(8192)
            .with_max_size(1 << 30);

        assert_eq!(buft.alignment(), 8192);
        assert_eq!(buft.max_size(), 1 << 30);
    }

    #[test]
    fn test_hbm_pool() {
        // Use a pool with alignment that fits within our test capacity
        let buft = HbmBufferType::gpu_hbm().with_alignment(64);
        let mut pool = HbmPool::new(buft, 4096);

        assert_eq!(pool.capacity(), 4096);
        assert_eq!(pool.used(), 0);
        assert_eq!(pool.free(), 4096);
        assert!(pool.is_active());

        // Allocate some space
        let offset = pool.try_alloc(256).unwrap();
        assert_eq!(offset, 0);
        assert_eq!(pool.used(), 256);
        assert_eq!(pool.free(), 3840);

        // Allocate aligned
        let offset = pool.try_alloc(100).unwrap();
        // Should be aligned to 64
        assert_eq!(offset % 64, 0);

        // Pool is inactive
        pool.set_active(false);
        assert!(!pool.is_active());
        assert_eq!(pool.free(), 0);

        // Reset
        pool.set_active(true);
        pool.reset();
        assert_eq!(pool.used(), 0);
        assert_eq!(pool.free(), 4096);
    }

    #[test]
    fn test_hbm_pool_out_of_memory() {
        let buft = HbmBufferType::gpu_hbm().with_alignment(64);
        let mut pool = HbmPool::new(buft, 1024);

        // Try to allocate more than available
        let result = pool.try_alloc(2048);
        assert!(matches!(
            result,
            Err(HbmError::PoolOutOfMemory {
                needed: 2048,
                available: 1024
            })
        ));
    }

    #[test]
    fn test_align_up() {
        assert_eq!(align_up(0, 64), 0);
        assert_eq!(align_up(1, 64), 64);
        assert_eq!(align_up(64, 64), 64);
        assert_eq!(align_up(65, 64), 128);
        assert_eq!(align_up(1024, 4096), 4096);
        assert_eq!(align_up(4097, 4096), 8192);
    }

    #[test]
    fn test_hbm_memory_info() {
        let infos = hbm_memory_info();
        assert!(!infos.is_empty());

        // Default type should always be available
        let default_info = infos.iter().find(|i| i.hbm_type == HbmType::Default);
        assert!(default_info.is_some());
        assert!(default_info.unwrap().memory_total > 0);
    }

    #[test]
    fn test_hbm_pool_utilization() {
        let buft = HbmBufferType::gpu_hbm().with_alignment(64);
        let pool = HbmPool::new(buft, 1024);

        assert_eq!(pool.utilization(), 0.0);

        let mut pool = pool;
        pool.try_alloc(512).unwrap();
        assert!((pool.utilization() - 0.5).abs() < f64::EPSILON);
    }
}
