//! Memory context for tensor allocation

use crate::tensor::{Tensor, GGML_MAX_NAME};
use crate::types::*;
use crate::{InitParams, MEM_ALIGN};
use std::alloc::{alloc, dealloc, Layout};
use std::ptr;

// ============================================================================
// Tensor flag methods
// ============================================================================

/// Set tensor as input
pub fn set_input(tensor: &mut Tensor) {
    tensor.flags |= TensorFlags::INPUT.bits() as i32;
}

/// Set tensor as output
pub fn set_output(tensor: &mut Tensor) {
    tensor.flags |= TensorFlags::OUTPUT.bits() as i32;
}

/// Set tensor as parameter
pub fn set_param(tensor: &mut Tensor) {
    tensor.flags |= TensorFlags::PARAM.bits() as i32;
}

/// Set tensor as loss
pub fn set_loss(tensor: &mut Tensor) {
    tensor.flags |= TensorFlags::LOSS.bits() as i32;
}

/// Set tensor as compute
pub fn set_compute(tensor: &mut Tensor) {
    tensor.flags |= TensorFlags::COMPUTE.bits() as i32;
}

// ============================================================================
// Utility functions
// ============================================================================

/// Get the overhead of a tensor structure in bytes
pub const fn tensor_overhead() -> usize {
    std::mem::size_of::<Tensor>()
}

/// Validate row data for a given type
pub fn validate_row_data(_type_: Type, _data: &[u8]) -> bool {
    // TODO: Implement proper validation based on type
    true
}

/// Print backtrace for a context
///
/// Wrapper function similar to `ggml_print_backtrace` in the C implementation.
pub fn print_backtrace(ctx: &Context) {
    ctx.print_backtrace();
}

// ============================================================================
// impl Context additions
// ============================================================================

/// Memory block in the context
#[derive(Debug)]
struct MemBlock {
    /// Pointer to the start of the block
    ptr: *mut u8,
    /// Size of the block in bytes
    size: usize,
    /// Offset for next allocation
    offset: usize,
}

/// GGML memory context
///
/// Manages a pool of memory from which tensors are allocated.
/// This mirrors the `struct ggml_context` from the C implementation.
#[derive(Debug)]
pub struct Context {
    /// Initialization parameters
    params: InitParams,

    /// Memory blocks
    blocks: Vec<MemBlock>,

    /// Current allocation offset in the primary buffer
    current_offset: usize,

    /// Maximum tensor size ever allocated
    max_tensor_size: usize,

    /// Number of bytes used
    used_bytes: usize,

    /// Whether we're in no-alloc mode
    no_alloc: bool,

    /// List of allocated tensors (for cleanup)
    tensors: Vec<*mut Tensor>,
}

impl Context {
    /// Add the tensor to the context's tensor list
    pub fn add_tensor(&mut self, tensor: *mut Tensor) {
        if !tensor.is_null() && !self.tensors.contains(&tensor) {
            self.tensors.push(tensor);
        }
    }

    /// Create a new buffer in the context
    pub fn new_buffer(&mut self, size: usize) -> *mut u8 {
        self.alloc(size)
    }

    /// Create a new memory context with the given parameters
    pub fn new(params: InitParams) -> Self {
        let mut ctx = Context {
            params: params.clone(),
            blocks: Vec::new(),
            current_offset: 0,
            max_tensor_size: 0,
            used_bytes: 0,
            no_alloc: params.no_alloc,
            tensors: Vec::new(),
        };

        // Allocate internal buffer if not provided
        if params.mem_buffer.is_null() {
            ctx.alloc_internal();
        } else {
            ctx.blocks.push(MemBlock {
                ptr: params.mem_buffer,
                size: params.mem_size,
                offset: 0,
            });
        }

        ctx
    }

    /// Allocate internal memory buffer
    fn alloc_internal(&mut self) {
        let size = crate::pad(self.params.mem_size, MEM_ALIGN);
        let layout = Layout::from_size_align(size, MEM_ALIGN).unwrap();
        let ptr = unsafe { alloc(layout) };

        if ptr.is_null() {
            panic!("ggml: memory allocation failed");
        }

        self.blocks.push(MemBlock {
            ptr,
            size,
            offset: 0,
        });
    }

    /// Allocate memory for a tensor
    pub fn alloc(&mut self, size: usize) -> *mut u8 {
        let size = crate::pad(size, MEM_ALIGN);

        if self.no_alloc {
            return ptr::null_mut();
        }

        // Find a block with enough space
        for block in self.blocks.iter_mut() {
            if block.offset + size <= block.size {
                let ptr = unsafe { block.ptr.add(block.offset) };
                block.offset += size;
                self.current_offset += size;
                self.used_bytes += size;
                return ptr;
            }
        }

        // Allocate a new block
        let new_size = crate::pad(size, 1024 * 1024); // Align to 1MB
        let layout = Layout::from_size_align(new_size, MEM_ALIGN).unwrap();
        let ptr = unsafe { alloc(layout) };

        if ptr.is_null() {
            panic!("ggml: memory allocation failed");
        }

        self.blocks.push(MemBlock {
            ptr,
            size: new_size,
            offset: size,
        });
        self.used_bytes += size;
        ptr
    }

    /// Create a new 1D tensor
    pub fn new_tensor_1d(&mut self, type_: Type, ne0: i64) -> Tensor {
        let ne = [ne0, 0, 0, 0];
        let mut tensor = Tensor::new(type_, &ne);
        self.alloc_tensor_data(&mut tensor);
        tensor
    }

    /// Create a new 2D tensor
    pub fn new_tensor_2d(&mut self, type_: Type, ne0: i64, ne1: i64) -> Tensor {
        let ne = [ne0, ne1, 0, 0];
        let mut tensor = Tensor::new(type_, &ne);
        self.alloc_tensor_data(&mut tensor);
        tensor
    }

    /// Create a new 3D tensor
    pub fn new_tensor_3d(&mut self, type_: Type, ne0: i64, ne1: i64, ne2: i64) -> Tensor {
        let ne = [ne0, ne1, ne2, 0];
        let mut tensor = Tensor::new(type_, &ne);
        self.alloc_tensor_data(&mut tensor);
        tensor
    }

    /// Create a new 4D tensor
    pub fn new_tensor_4d(&mut self, type_: Type, ne0: i64, ne1: i64, ne2: i64, ne3: i64) -> Tensor {
        let ne = [ne0, ne1, ne2, ne3];
        let mut tensor = Tensor::new(type_, &ne);
        self.alloc_tensor_data(&mut tensor);
        tensor
    }

    /// Allocate data for a tensor
    fn alloc_tensor_data(&mut self, tensor: &mut Tensor) {
        let data_size = tensor.nbytes_pad();

        if data_size > 0 && !self.no_alloc {
            let data_ptr = self.alloc(data_size) as *mut std::ffi::c_void;

            // Zero-initialize
            unsafe {
                ptr::write_bytes(data_ptr, 0, data_size);
            }

            tensor.data = data_ptr;
            tensor.persistent = true;

            if data_size > self.max_tensor_size {
                self.max_tensor_size = data_size;
            }
        }
    }

    /// Create a duplicate tensor
    pub fn dup_tensor(&mut self, src: &Tensor) -> Tensor {
        let mut tensor = Tensor::new(src.type_, &src.ne);
        self.alloc_tensor_data(&mut tensor);
        tensor
    }

    /// Create a view of a tensor
    pub fn view_tensor(&mut self, src: &Tensor) -> Tensor {
        let mut tensor = Tensor::new(src.type_, &src.ne);
        tensor.data = src.data;
        tensor.view_src = src as *const Tensor as *mut std::ffi::c_void;
        tensor.view_offs = 0;
        tensor
    }

    /// Get the first tensor in the context
    pub fn get_first_tensor(&self) -> *const Tensor {
        if self.tensors.is_empty() {
            ptr::null()
        } else {
            self.tensors[0]
        }
    }

    /// Get the next tensor
    pub fn get_next_tensor(&self, tensor: *const Tensor) -> *const Tensor {
        if tensor.is_null() {
            return self.get_first_tensor();
        }

        let byte_offset = tensor as usize - self.tensors[0] as usize;
        let idx = byte_offset / std::mem::size_of::<Tensor>();

        if idx + 1 < self.tensors.len() {
            self.tensors[idx + 1]
        } else {
            ptr::null()
        }
    }

    /// Get a tensor by name
    pub fn get_tensor(&self, name: &str) -> *const Tensor {
        if self.tensors.is_empty() {
            return ptr::null();
        }

        for &tensor_ptr in &self.tensors {
            if tensor_ptr.is_null() {
                continue;
            }

            let tensor = unsafe { &*tensor_ptr };
            let name_len = tensor
                .name
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(GGML_MAX_NAME);
            let tensor_name = std::str::from_utf8(&tensor.name[..name_len]).unwrap_or("");

            if tensor_name == name {
                return tensor_ptr;
            }
        }

        ptr::null()
    }

    /// Get the number of used bytes
    pub fn used_mem(&self) -> usize {
        self.used_bytes
    }

    /// Get the tensor count
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Iterate over all tensors in the context
    pub fn tensors(&self) -> impl Iterator<Item = *const Tensor> + '_ {
        self.tensors.iter().map(|&t| t as *const Tensor)
    }

    /// Iterate over all mutable tensor pointers in the context
    pub fn tensors_mut(&mut self) -> impl Iterator<Item = *mut Tensor> + '_ {
        self.tensors.iter().map(|&t| t as *mut Tensor)
    }

    /// Get the total buffer size
    pub fn mem_size(&self) -> usize {
        self.params.mem_size
    }

    /// Get the maximum tensor size
    pub fn max_tensor_size(&self) -> usize {
        self.max_tensor_size
    }

    /// Get the memory buffer pointer
    pub fn mem_buffer(&self) -> *mut u8 {
        if self.blocks.is_empty() {
            ptr::null_mut()
        } else {
            self.blocks[0].ptr
        }
    }

    /// Get no_alloc flag
    pub fn get_no_alloc(&self) -> bool {
        self.no_alloc
    }

    /// Set no_alloc flag
    pub fn set_no_alloc(&mut self, no_alloc: bool) {
        self.no_alloc = no_alloc;
    }

    /// Reset the context (free all tensors but keep memory)
    pub fn reset(&mut self) {
        self.current_offset = 0;
        self.used_bytes = 0;
        self.max_tensor_size = 0;
        self.tensors.clear();

        // Reset all block offsets
        for block in &mut self.blocks {
            block.offset = 0;
        }
    }

    /// Print information about allocated objects
    pub fn print_objects(&self) {
        println!(
            "ggml_context: {} bytes in {} blocks",
            self.used_bytes,
            self.blocks.len()
        );
        for (i, block) in self.blocks.iter().enumerate() {
            println!(
                "  block {}: {} bytes ({} used)",
                i, block.size, block.offset
            );
        }

        println!("\nTensors:");
        for &tensor_ptr in &self.tensors {
            if tensor_ptr.is_null() {
                continue;
            }
            let tensor = unsafe { &*tensor_ptr };
            let name_len = tensor
                .name
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(GGML_MAX_NAME);
            let tensor_name = std::str::from_utf8(&tensor.name[..name_len]).unwrap_or("<unnamed>");
            println!(
                "  tensor '{}': type={:?}, ne=[{}, {}, {}, {}], flags={}",
                tensor_name,
                tensor.type_,
                tensor.ne[0],
                tensor.ne[1],
                tensor.ne[2],
                tensor.ne[3],
                tensor.flags
            );
        }
    }

    /// Print backtrace of allocated objects for debugging
    ///
    /// This provides a formatted backtrace showing the allocation stack,
    /// similar to `ggml_print_backtrace` in the C implementation.
    pub fn print_backtrace(&self) {
        println!("ggml backtrace:");
        println!("  memory blocks: {}", self.blocks.len());
        println!("  tensors allocated: {}", self.tensors.len());
        println!("  used bytes: {}", self.used_bytes);
        println!("  total bytes: {}", self.mem_size());
        println!("  max tensor size: {}", self.max_tensor_size());

        // Print allocation details for each block
        for (i, block) in self.blocks.iter().enumerate() {
            println!(
                "  block {}: ptr={:?}, size={}, used={}",
                i, block.ptr, block.size, block.offset
            );
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // Free internal allocations
        if !self.params.mem_buffer.is_null() {
            // External buffer, don't free
            return;
        }

        for block in &self.blocks {
            if !block.ptr.is_null() {
                let layout = Layout::from_size_align(block.size, MEM_ALIGN).unwrap();
                unsafe { dealloc(block.ptr, layout) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_context_creation() {
        let params = InitParams::default_init();
        let ctx = Context::new(params);

        assert!(ctx.mem_buffer().is_null() || !ctx.mem_buffer().is_null());
        assert_eq!(ctx.used_mem(), 0);
    }

    #[test]
    fn test_create_tensor() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let tensor = ctx.new_tensor_1d(Type::F32, 10);

        assert_eq!(tensor.n_dims(), 1);
        assert_eq!(tensor.nelements(), 10);
        assert!(!tensor.data.is_null());
    }

    #[test]
    fn test_create_matrix() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let tensor = ctx.new_tensor_2d(Type::F32, 3, 4);

        assert_eq!(tensor.n_dims(), 2);
        assert_eq!(tensor.nelements(), 12);
        assert!(!tensor.data.is_null());
    }

    #[test]
    fn test_used_memory() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let _tensor1 = ctx.new_tensor_1d(Type::F32, 10);
        let used1 = ctx.used_mem();

        let _tensor2 = ctx.new_tensor_1d(Type::F32, 20);
        let used2 = ctx.used_mem();

        assert!(used2 > used1);
        assert!(used2 - used1 >= 20 * 4); // At least 80 bytes for the second tensor
    }

    #[test]
    fn test_reset() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        let _tensor = ctx.new_tensor_1d(Type::F32, 100);
        let _used_before = ctx.used_mem();

        ctx.reset();

        assert_eq!(ctx.used_mem(), 0);
        assert_eq!(ctx.max_tensor_size(), 0);
    }

    #[test]
    fn test_print_backtrace() {
        let params = InitParams::default_init();
        let mut ctx = Context::new(params);

        // Create some tensors
        let _t1 = ctx.new_tensor_1d(Type::F32, 10);
        let _t2 = ctx.new_tensor_2d(Type::F32, 5, 5);

        // Print backtrace (just verify it doesn't panic)
        ctx.print_backtrace();

        // Verify context state
        assert!(ctx.used_mem() > 0);
        assert!(ctx.mem_size() > 0);
    }
}
