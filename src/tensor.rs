//! Tensor structure and operations

use crate::types::*;
use crate::{MAX_DIMS, MAX_OP_PARAMS, MAX_SRC, MEM_ALIGN};

/// GGML tensor - the core data structure for storing tensor data
///
/// This mirrors the `struct ggml_tensor` from the C implementation.
/// The tensor stores n-dimensional data with stride information
/// allowing for non-contiguous memory layouts.
#[derive(Debug)]
pub struct Tensor {
    /// Data type (F32, F16, Q4_0, etc.)
    pub type_: Type,

    /// Tensor data pointer
    pub data: *mut std::ffi::c_void,

    /// Number of elements in each dimension
    pub ne: [i64; MAX_DIMS],

    /// Stride in bytes for each dimension
    /// nb[0] = type_size(type)
    /// nb[1] = nb[0] * (ne[0] / block_size(type)) + padding
    /// nb[i] = nb[i-1] * ne[i-1]
    pub nb: [usize; MAX_DIMS],

    /// Operation that produced this tensor
    pub op: Op,

    /// Operation parameters (aligned to i32)
    pub op_params: [i32; MAX_OP_PARAMS],

    /// Tensor flags (input, output, param, loss, compute)
    pub flags: i32,

    /// Source tensors (for operations)
    pub src: [*mut std::ffi::c_void; MAX_SRC],

    /// Source tensor for views (if this is a view)
    pub view_src: *mut std::ffi::c_void,

    /// Offset in bytes for views
    pub view_offs: usize,

    /// Tensor name
    pub name: [u8; GGML_MAX_NAME],

    /// Extra data (for backend-specific use)
    pub extra: *mut std::ffi::c_void,

    /// Padding for alignment
    pub padding: [u8; 8],

    /// Gradient tensor (for backpropagation)
    pub grad: *mut std::ffi::c_void,

    /// Backward source tensor
    pub prev: *mut std::ffi::c_void,

    /// Whether this tensor's data is allocated internally
    pub persistent: bool,

    /// Custom operation function pointer (for Op::Custom, Op::MapCustom1/2/3)
    /// When non-null, points to a custom_ops::CustomOp
    pub custom_op: *mut std::ffi::c_void,

    /// Custom operation parameters (aligned to i32)
    pub custom_params: [i32; MAX_OP_PARAMS],
}

/// Maximum length for tensor names
pub const GGML_MAX_NAME: usize = 64;

impl Tensor {
    /// Create a new tensor with the given type and dimensions
    pub fn new(type_: Type, ne: &[i64; MAX_DIMS]) -> Self {
        let n_dims = ne.iter().position(|&n| n == 0).unwrap_or(MAX_DIMS);

        // Calculate strides
        let mut nb = [0usize; MAX_DIMS];
        if n_dims > 0 && ne[0] > 0 {
            let block_size = type_.block_size();
            let type_size = type_.type_size();

            if type_.is_quantized() {
                // For quantized types
                nb[0] = type_size;
                nb[1] = (nb[0] / block_size * ne[0] as usize) + (nb[0] % block_size);
                for i in 2..n_dims.min(MAX_DIMS) {
                    if ne[i - 1] > 0 {
                        nb[i] = nb[i - 1] * ne[i - 1] as usize;
                    }
                }
            } else {
                // For non-quantized types
                nb[0] = type_size;
                for i in 1..n_dims.min(MAX_DIMS) {
                    if ne[i - 1] > 0 {
                        nb[i] = nb[i - 1] * ne[i - 1] as usize;
                    }
                }
            }
        }

        Tensor {
            type_,
            data: std::ptr::null_mut(),
            ne: *ne,
            nb,
            op: Op::None,
            op_params: [0; MAX_OP_PARAMS],
            flags: 0,
            src: [std::ptr::null_mut(); MAX_SRC],
            view_src: std::ptr::null_mut(),
            view_offs: 0,
            name: [0; GGML_MAX_NAME],
            extra: std::ptr::null_mut(),
            padding: [0; 8],
            grad: std::ptr::null_mut(),
            prev: std::ptr::null_mut(),
            persistent: false,
            custom_op: std::ptr::null_mut(),
            custom_params: [0; MAX_OP_PARAMS],
        }
    }

    /// Create a new tensor from raw data pointer
    pub fn new_view(type_: Type, ne: &[i64; MAX_DIMS], data: *mut std::ffi::c_void) -> Self {
        let mut tensor = Self::new(type_, ne);
        tensor.data = data;
        tensor
    }

    /// Number of dimensions (non-trivial)
    pub fn n_dims(&self) -> usize {
        self.ne.iter().position(|&n| n == 0).unwrap_or(MAX_DIMS)
    }

    /// Total number of elements
    pub fn nelements(&self) -> i64 {
        self.ne[..self.n_dims()].iter().product()
    }

    /// Number of rows (for matrix tensors)
    pub fn nrows(&self) -> i64 {
        if self.n_dims() >= 3 {
            self.ne[1] * self.ne[2]
        } else if self.n_dims() >= 2 {
            self.ne[1]
        } else {
            1
        }
    }

    /// Size in bytes (raw data size)
    pub fn nbytes(&self) -> usize {
        if self.nelements() == 0 {
            return 0;
        }

        if self.type_.is_quantized() {
            let block_size = self.type_.block_size();
            let block_bytes = self.type_.block_size_bytes();
            let nelements = self.nelements() as usize;
            ((nelements + block_size - 1) / block_size) * block_bytes
        } else {
            self.nelements() as usize * self.type_.type_size()
        }
    }

    /// Size in bytes, padded to MEM_ALIGN
    pub fn nbytes_pad(&self) -> usize {
        crate::pad(self.nbytes(), MEM_ALIGN)
    }

    /// Whether the tensor is empty (no elements)
    pub fn is_empty(&self) -> bool {
        self.nelements() == 0
    }

    /// Whether the tensor is a scalar
    pub fn is_scalar(&self) -> bool {
        self.n_dims() == 1 && self.ne[0] == 1
    }

    /// Whether the tensor is a vector
    pub fn is_vector(&self) -> bool {
        self.n_dims() == 1 && self.ne[0] > 1
    }

    /// Whether the tensor is a matrix
    pub fn is_matrix(&self) -> bool {
        self.n_dims() == 2
    }

    /// Whether the tensor is 3D
    pub fn is_3d(&self) -> bool {
        self.n_dims() == 3
    }

    /// Number of dimensions (returns 1 for scalars)
    pub fn n_dims_count(&self) -> i32 {
        if self.is_scalar() {
            1
        } else {
            self.n_dims() as i32
        }
    }

    /// Whether elements are contiguous in memory
    pub fn is_contiguous(&self) -> bool {
        if self.n_dims() == 0 {
            return true;
        }

        if self.type_.is_quantized() {
            let block_size = self.type_.block_size() as usize;
            let expected_nb0 = self.type_.block_size_bytes();
            let expected_nb1 =
                (expected_nb0 / block_size * self.ne[0] as usize) + (expected_nb0 % block_size);

            self.nb[0] == expected_nb0
                && (self.n_dims() < 2 || self.nb[1] == expected_nb1)
                && (self.n_dims() < 3 || self.nb[2] == self.nb[1] * self.ne[1] as usize)
                && (self.n_dims() < 4 || self.nb[3] == self.nb[2] * self.ne[2] as usize)
        } else {
            let expected_nb0 = self.type_.type_size();
            let expected_nb1 = expected_nb0 * self.ne[0] as usize;

            self.nb[0] == expected_nb0
                && (self.n_dims() < 2 || self.nb[1] == expected_nb1)
                && (self.n_dims() < 3 || self.nb[2] == self.nb[1] * self.ne[1] as usize)
                && (self.n_dims() < 4 || self.nb[3] == self.nb[2] * self.ne[2] as usize)
        }
    }

    /// Whether elements are contiguous in dimension >= 1
    pub fn is_contiguous_1(&self) -> bool {
        if self.n_dims() < 2 {
            return true;
        }
        if self.type_.is_quantized() {
            let block_size = self.type_.block_size();
            let nb0 = self.type_.block_size_bytes();
            self.nb[1] == (nb0 / block_size * self.ne[0] as usize) + (nb0 % block_size)
        } else {
            self.nb[1] == self.type_.type_size() * self.ne[0] as usize
        }
    }

    /// Whether elements are contiguous in dimension >= 2
    pub fn is_contiguous_2(&self) -> bool {
        if self.n_dims() < 3 {
            return true;
        }
        if self.type_.is_quantized() {
            let block_size = self.type_.block_size();
            let nb0 = self.type_.block_size_bytes();
            let nb1 = (nb0 / block_size * self.ne[0] as usize) + (nb0 % block_size);
            self.nb[2] == nb1 * self.ne[1] as usize
        } else {
            self.nb[2] == self.nb[1] * self.ne[1] as usize
        }
    }

    /// Whether the tensor is contiguously allocated (single memory block)
    pub fn is_contiguously_allocated(&self) -> bool {
        self.is_contiguous_1() && self.is_contiguous_2()
    }

    /// Whether elements in dimension 0 are contiguous (or only 1 block)
    pub fn is_contiguous_rows(&self) -> bool {
        if self.ne[0] <= self.type_.block_size() as i64 {
            return true;
        }
        self.is_contiguous_1()
    }

    /// Get the block size for this tensor type
    pub fn block_size(&self) -> usize {
        self.type_.block_size()
    }

    /// Whether tensors have the same shape
    pub fn are_same_shape(t0: &Tensor, t1: &Tensor) -> bool {
        t0.n_dims() == t1.n_dims() && (0..t0.n_dims()).all(|i| t0.ne[i] == t1.ne[i])
    }

    /// Whether tensors have the same stride
    pub fn are_same_stride(t0: &Tensor, t1: &Tensor) -> bool {
        t0.n_dims() == t1.n_dims() && (0..t0.n_dims()).all(|i| t0.nb[i] == t1.nb[i])
    }

    /// Get element at index (for 1D tensors)
    pub unsafe fn get_f32_1d(&self, i: usize) -> f32 {
        debug_assert!(self.type_ == Type::F32);
        *(self.data as *const f32).add(i)
    }

    /// Set element at index (for 1D tensors)
    pub unsafe fn set_f32_1d(&mut self, i: usize, value: f32) {
        debug_assert!(self.type_ == Type::F32);
        *(self.data as *mut f32).add(i) = value;
    }

    /// Get element at multi-dimensional index
    pub unsafe fn get_f32_nd(&self, i0: usize, i1: usize, i2: usize, i3: usize) -> f32 {
        debug_assert!(self.type_ == Type::F32);
        let ptr = (self.data as *const u8)
            .add(i0 * self.nb[0] + i1 * self.nb[1] + i2 * self.nb[2] + i3 * self.nb[3])
            as *const f32;
        *ptr
    }

    /// Set element at multi-dimensional index
    pub unsafe fn set_f32_nd(&mut self, i0: usize, i1: usize, i2: usize, i3: usize, value: f32) {
        debug_assert!(self.type_ == Type::F32);
        let ptr = (self.data as *mut u8)
            .add(i0 * self.nb[0] + i1 * self.nb[1] + i2 * self.nb[2] + i3 * self.nb[3])
            as *mut f32;
        *ptr = value;
    }

    /// Get raw data pointer
    pub fn data_ptr(&self) -> *const std::ffi::c_void {
        self.data
    }

    /// Get mutable raw data pointer
    pub fn data_ptr_mut(&mut self) -> *mut std::ffi::c_void {
        self.data
    }

    // ========================================================================
    // Source tensor management
    // ========================================================================

    /// Set a source tensor by index
    pub fn set_src(&mut self, idx: usize, tensor: &mut Tensor) {
        if idx < MAX_SRC {
            self.src[idx] = tensor as *mut Tensor as *mut std::ffi::c_void;
        }
    }

    /// Get a source tensor by index (raw pointer)
    pub fn get_src(&self, idx: usize) -> *mut std::ffi::c_void {
        if idx < MAX_SRC {
            self.src[idx]
        } else {
            std::ptr::null_mut()
        }
    }

    /// Set gradient tensor
    pub fn set_grad(&mut self, grad: *mut std::ffi::c_void) {
        self.grad = grad;
    }

    /// Set previous (backprop) tensor
    pub fn set_prev(&mut self, prev: *mut std::ffi::c_void) {
        self.prev = prev;
    }

    /// Set tensor as input
    pub fn set_input(&mut self) {
        self.flags |= TensorFlags::INPUT.bits() as i32;
    }

    /// Set tensor as output
    pub fn set_output(&mut self) {
        self.flags |= TensorFlags::OUTPUT.bits() as i32;
    }

    /// Set tensor as parameter
    pub fn set_param(&mut self) {
        self.flags |= TensorFlags::PARAM.bits() as i32;
    }

    /// Set tensor as loss
    pub fn set_loss(&mut self) {
        self.flags |= TensorFlags::LOSS.bits() as i32;
    }

    /// Set tensor as compute
    pub fn set_compute(&mut self) {
        self.flags |= TensorFlags::COMPUTE.bits() as i32;
    }

    /// Check if tensor has input flag
    pub fn is_input(&self) -> bool {
        self.flags & TensorFlags::INPUT.bits() as i32 != 0
    }

    /// Check if tensor has output flag
    pub fn is_output(&self) -> bool {
        self.flags & TensorFlags::OUTPUT.bits() as i32 != 0
    }

    /// Check if tensor has param flag
    pub fn is_param(&self) -> bool {
        self.flags & TensorFlags::PARAM.bits() as i32 != 0
    }

    /// Check if tensor has loss flag
    pub fn is_loss(&self) -> bool {
        self.flags & TensorFlags::LOSS.bits() as i32 != 0
    }

    /// Set tensor name
    pub fn set_name(&mut self, name: &str) {
        self.name = [0u8; GGML_MAX_NAME];
        let name_bytes = name.as_bytes();
        let len = name_bytes.len().min(GGML_MAX_NAME - 1);
        self.name[..len].copy_from_slice(&name_bytes[..len]);
    }

    // ========================================================================
    // Custom operation methods
    // ========================================================================

    /// Check if this tensor has a custom operation
    pub fn has_custom_op(&self) -> bool {
        !self.custom_op.is_null()
    }

    /// Set the custom operation function pointer.
    ///
    /// The `op_ptr` should point to a `custom_ops::CustomOp` or one of its wrappers.
    /// This is used for `Op::Custom`, `Op::MapCustom1`, `Op::MapCustom2`, and `Op::MapCustom3`.
    pub fn set_custom_op(&mut self, op_ptr: *mut std::ffi::c_void) {
        self.custom_op = op_ptr;
    }

    /// Get the custom operation function pointer
    pub fn get_custom_op(&self) -> *mut std::ffi::c_void {
        self.custom_op
    }

    /// Set custom operation parameters
    pub fn set_custom_params(&mut self, params: [i32; MAX_OP_PARAMS]) {
        self.custom_params = params;
    }

    /// Get custom operation parameters
    pub fn get_custom_params(&self) -> &[i32; MAX_OP_PARAMS] {
        &self.custom_params
    }
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        Tensor {
            type_: self.type_,
            data: self.data,
            ne: self.ne,
            nb: self.nb,
            op: self.op,
            op_params: self.op_params.clone(),
            flags: self.flags,
            src: self.src,
            view_src: self.view_src,
            view_offs: self.view_offs,
            name: self.name.clone(),
            extra: self.extra,
            padding: self.padding.clone(),
            grad: self.grad,
            prev: self.prev,
            persistent: self.persistent,
            custom_op: self.custom_op,
            custom_params: self.custom_params.clone(),
        }
    }
}

/// Iterator over tensor elements
#[allow(dead_code)]
pub struct TensorIterator<'a> {
    tensor: &'a Tensor,
    index: i64,
    end: i64,
}

impl<'a> TensorIterator<'a> {
    /// Create a new iterator over the tensor's elements
    pub fn new(tensor: &'a Tensor) -> Self {
        Self {
            tensor,
            index: 0,
            end: tensor.nelements(),
        }
    }
}

impl<'a> Iterator for TensorIterator<'a> {
    type Item = i64;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index < self.end {
            let idx = self.index;
            self.index += 1;
            Some(idx)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tensor_creation() {
        let ne = [10, 0, 0, 0];
        let tensor = Tensor::new(Type::F32, &ne);

        assert_eq!(tensor.n_dims(), 1);
        assert_eq!(tensor.nelements(), 10);
        assert_eq!(tensor.nbytes(), 40); // 10 * 4 bytes
        assert!(tensor.is_vector());
        assert!(!tensor.is_scalar());
    }

    #[test]
    fn test_matrix_tensor() {
        let ne = [3, 4, 0, 0];
        let tensor = Tensor::new(Type::F32, &ne);

        assert_eq!(tensor.n_dims(), 2);
        assert_eq!(tensor.nelements(), 12);
        assert_eq!(tensor.nbytes(), 48); // 12 * 4 bytes
        assert!(tensor.is_matrix());
    }

    #[test]
    fn test_3d_tensor() {
        let ne = [2, 3, 4, 0];
        let tensor = Tensor::new(Type::F32, &ne);

        assert_eq!(tensor.n_dims(), 3);
        assert_eq!(tensor.nelements(), 24);
        assert!(tensor.is_3d());
    }

    #[test]
    fn test_scalar_tensor() {
        let ne = [1, 0, 0, 0];
        let tensor = Tensor::new(Type::F32, &ne);

        assert!(tensor.is_scalar());
        assert!(!tensor.is_vector());
    }

    #[test]
    fn test_contiguous() {
        let ne = [10, 5, 0, 0];
        let tensor = Tensor::new(Type::F32, &ne);

        assert!(tensor.is_contiguous());
        assert!(tensor.is_contiguous_1());
        assert!(tensor.is_contiguous_2());
    }

    #[test]
    fn test_same_shape() {
        let ne1 = [10, 5, 0, 0];
        let ne2 = [10, 5, 0, 0];
        let ne3 = [10, 6, 0, 0];

        let t1 = Tensor::new(Type::F32, &ne1);
        let t2 = Tensor::new(Type::F32, &ne2);
        let t3 = Tensor::new(Type::F32, &ne3);

        assert!(Tensor::are_same_shape(&t1, &t2));
        assert!(!Tensor::are_same_shape(&t1, &t3));
    }
}
