//! Custom Operations
//!
//! Provides infrastructure for user-defined operations that can be registered
//! and executed within the compute graph. This mirrors ggml's `ggml_custom1_t`,
//! `ggml_custom2_t`, and `ggml_custom3_t` function pointer types.
//!
//! # Overview
//!
//! Custom operations allow users to define their own tensor transformations
//! that integrate seamlessly with the graph execution system. Three variants
//! are supported based on the number of input sources:
//!
//! - **Custom1**: Single source tensor (`map_custom`)
//! - **Custom2**: Two source tensors (`map_custom2`)
//! - **Custom3**: Three source tensors (`map_custom3`)
//!
//! # Usage Example
//!
//! ```ignore
//! use ggml_rs::custom_ops::CustomOp1;
//! use ggml_rs::Tensor;
//!
//! // Define a custom operation function (raw pointer signature)
//! extern "C" fn my_op(
//!     dst: *mut std::ffi::c_void,
//!     src: *const std::ffi::c_void,
//!     thread: usize,
//! ) {
//!     // Custom computation here
//! }
//!
//! // CustomOp1 is a type alias for the function pointer type
//! let _: CustomOp1 = my_op;
//! ```

/// Function type for single-source custom operations.
///
/// Mirrors ggml's `ggml_custom1_t` typedef. The function receives:
/// - `dst`: Output tensor to write results to
/// - `src`: Input tensor to read from
/// - `thread`: Current thread index (for parallelization)
pub type CustomOp1 = fn(dst: *mut std::ffi::c_void, src: *const std::ffi::c_void, thread: usize);

/// Function type for two-source custom operations.
///
/// Mirrors ggml's `ggml_custom2_t` typedef. The function receives:
/// - `dst`: Output tensor to write results to
/// - `src0`: First input tensor
/// - `src1`: Second input tensor
/// - `thread`: Current thread index (for parallelization)
pub type CustomOp2 = fn(
    dst: *mut std::ffi::c_void,
    src0: *const std::ffi::c_void,
    src1: *const std::ffi::c_void,
    thread: usize,
);

/// Function type for three-source custom operations.
///
/// Mirrors ggml's `ggml_custom3_t` typedef. The function receives:
/// - `dst`: Output tensor to write results to
/// - `src0`: First input tensor
/// - `src1`: Second input tensor
/// - `src2`: Third input tensor
/// - `thread`: Current thread index (for parallelization)
pub type CustomOp3 = fn(
    dst: *mut std::ffi::c_void,
    src0: *const std::ffi::c_void,
    src1: *const std::ffi::c_void,
    src2: *const std::ffi::c_void,
    thread: usize,
);

/// Wrapper for single-source custom operations.
///
/// Stores a function pointer along with optional userdata for the custom op.
#[derive(Debug, Clone, Copy)]
pub struct CustomOp1Wrapper {
    /// The custom operation function
    pub func: CustomOp1,
    /// Optional user-provided data pointer
    pub userdata: *mut std::ffi::c_void,
}

impl CustomOp1Wrapper {
    /// Create a new custom operation wrapper with no userdata.
    pub fn new(func: CustomOp1) -> Self {
        Self {
            func,
            userdata: std::ptr::null_mut(),
        }
    }

    /// Create a new custom operation wrapper with userdata.
    pub fn with_userdata(func: CustomOp1, userdata: *mut std::ffi::c_void) -> Self {
        Self { func, userdata }
    }

    /// Execute the custom operation on the given tensors.
    ///
    /// # Safety
    ///
    /// `dst` and `src` must be valid pointers with lifetimes at least as long
    /// as this call. The pointed-to memory must be properly aligned and
    /// readable/writable as required by the custom operation.
    pub unsafe fn execute(&self, dst: *mut std::ffi::c_void, src: *const std::ffi::c_void) {
        (self.func)(dst, src, 0);
    }
}

/// Wrapper for two-source custom operations.
#[derive(Debug, Clone, Copy)]
pub struct CustomOp2Wrapper {
    /// The custom operation function
    pub func: CustomOp2,
    /// Optional user-provided data pointer
    pub userdata: *mut std::ffi::c_void,
}

impl CustomOp2Wrapper {
    /// Create a new custom operation wrapper with no userdata.
    pub fn new(func: CustomOp2) -> Self {
        Self {
            func,
            userdata: std::ptr::null_mut(),
        }
    }

    /// Create a new custom operation wrapper with userdata.
    pub fn with_userdata(func: CustomOp2, userdata: *mut std::ffi::c_void) -> Self {
        Self { func, userdata }
    }

    /// Execute the custom operation on the given tensors.
    ///
    /// # Safety
    ///
    /// `dst`, `src0`, and `src1` must be valid pointers with lifetimes at
    /// least as long as this call. The pointed-to memory must be properly
    /// aligned and readable/writable as required by the custom operation.
    pub unsafe fn execute(
        &self,
        dst: *mut std::ffi::c_void,
        src0: *const std::ffi::c_void,
        src1: *const std::ffi::c_void,
    ) {
        (self.func)(dst, src0, src1, 0);
    }
}

/// Wrapper for three-source custom operations.
#[derive(Debug, Clone, Copy)]
pub struct CustomOp3Wrapper {
    /// The custom operation function
    pub func: CustomOp3,
    /// Optional user-provided data pointer
    pub userdata: *mut std::ffi::c_void,
}

impl CustomOp3Wrapper {
    /// Create a new custom operation wrapper with no userdata.
    pub fn new(func: CustomOp3) -> Self {
        Self {
            func,
            userdata: std::ptr::null_mut(),
        }
    }

    /// Create a new custom operation wrapper with userdata.
    pub fn with_userdata(func: CustomOp3, userdata: *mut std::ffi::c_void) -> Self {
        Self { func, userdata }
    }

    /// Execute the custom operation on the given tensors.
    ///
    /// # Safety
    ///
    /// `dst`, `src0`, `src1`, and `src2` must be valid pointers with
    /// lifetimes at least as long as this call. The pointed-to memory must
    /// be properly aligned and readable/writable as required by the
    /// custom operation.
    pub unsafe fn execute(
        &self,
        dst: *mut std::ffi::c_void,
        src0: *const std::ffi::c_void,
        src1: *const std::ffi::c_void,
        src2: *const std::ffi::c_void,
    ) {
        (self.func)(dst, src0, src1, src2, 0);
    }
}

/// Unified custom operation enum that can hold any of the three variants.
///
/// This is used internally to dispatch custom operations without knowing
/// the exact variant at compile time.
#[derive(Debug, Clone, Copy)]
pub enum CustomOp {
    /// Single-source custom operation
    Custom1(CustomOp1Wrapper),
    /// Two-source custom operation
    Custom2(CustomOp2Wrapper),
    /// Three-source custom operation
    Custom3(CustomOp3Wrapper),
}

impl CustomOp {
    /// Create a CustomOp from a single-source function.
    pub fn from_op1(func: CustomOp1) -> Self {
        CustomOp::Custom1(CustomOp1Wrapper::new(func))
    }

    /// Create a CustomOp from a two-source function.
    pub fn from_op2(func: CustomOp2) -> Self {
        CustomOp::Custom2(CustomOp2Wrapper::new(func))
    }

    /// Create a CustomOp from a three-source function.
    pub fn from_op3(func: CustomOp3) -> Self {
        CustomOp::Custom3(CustomOp3Wrapper::new(func))
    }

    /// Execute the custom operation, returning the operation type used.
    ///
    /// # Safety
    ///
    /// `dst`, `src0`, `src1`, and `src2` must be valid pointers with
    /// lifetimes at least as long as this call. The pointed-to memory must
    /// be properly aligned and readable/writable as required by the
    /// custom operation.
    pub unsafe fn execute(
        &self,
        dst: *mut std::ffi::c_void,
        src0: *const std::ffi::c_void,
        src1: *const std::ffi::c_void,
        src2: *const std::ffi::c_void,
    ) -> OpVariant {
        match self {
            CustomOp::Custom1(op) => {
                op.execute(dst, src0);
                OpVariant::Custom1
            }
            CustomOp::Custom2(op) => {
                op.execute(dst, src0, src1);
                OpVariant::Custom2
            }
            CustomOp::Custom3(op) => {
                op.execute(dst, src0, src1, src2);
                OpVariant::Custom3
            }
        }
    }
}

/// Identifies which variant of custom operation was executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpVariant {
    /// Single-source operation (Op::MapCustom1 or Op::Custom)
    Custom1,
    /// Two-source operation (Op::MapCustom2)
    Custom2,
    /// Three-source operation (Op::MapCustom3)
    Custom3,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_op1(_dst: *mut std::ffi::c_void, _src: *const std::ffi::c_void, _thread: usize) {}

    fn dummy_op2(
        _dst: *mut std::ffi::c_void,
        _src0: *const std::ffi::c_void,
        _src1: *const std::ffi::c_void,
        _thread: usize,
    ) {
    }

    fn dummy_op3(
        _dst: *mut std::ffi::c_void,
        _src0: *const std::ffi::c_void,
        _src1: *const std::ffi::c_void,
        _src2: *const std::ffi::c_void,
        _thread: usize,
    ) {
    }

    #[test]
    fn test_custom_op1_wrapper() {
        let wrapper = CustomOp1Wrapper::new(dummy_op1);
        assert!(wrapper.userdata.is_null());
        assert_eq!(wrapper.func as usize, dummy_op1 as *const () as usize);
    }

    #[test]
    fn test_custom_op1_with_userdata() {
        let userdata = Box::into_raw(Box::new(42i32)) as *mut std::ffi::c_void;
        let wrapper = CustomOp1Wrapper::with_userdata(dummy_op1, userdata);
        assert!(!wrapper.userdata.is_null());
        unsafe {
            assert_eq!(*(userdata as *const i32), 42);
        }
        unsafe {
            drop(Box::from_raw(userdata as *mut i32));
        }
    }

    #[test]
    fn test_custom_op2_wrapper() {
        let wrapper = CustomOp2Wrapper::new(dummy_op2);
        assert!(wrapper.userdata.is_null());
        assert_eq!(wrapper.func as usize, dummy_op2 as *const () as usize);
    }

    #[test]
    fn test_custom_op3_wrapper() {
        let wrapper = CustomOp3Wrapper::new(dummy_op3);
        assert!(wrapper.userdata.is_null());
        assert_eq!(wrapper.func as usize, dummy_op3 as *const () as usize);
    }

    #[test]
    fn test_custom_op_enum() {
        let op1 = CustomOp::from_op1(dummy_op1);
        assert!(matches!(op1, CustomOp::Custom1(_)));

        let op2 = CustomOp::from_op2(dummy_op2);
        assert!(matches!(op2, CustomOp::Custom2(_)));

        let op3 = CustomOp::from_op3(dummy_op3);
        assert!(matches!(op3, CustomOp::Custom3(_)));
    }

    #[test]
    fn test_op_variant() {
        assert_eq!(OpVariant::Custom1 as u8, 0);
        assert_eq!(OpVariant::Custom2 as u8, 1);
        assert_eq!(OpVariant::Custom3 as u8, 2);
    }
}
