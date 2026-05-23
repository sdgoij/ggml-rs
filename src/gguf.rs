//! GGUF (GPT-Generated Unified Format) reading and writing

/// GGUF magic number
pub const GGUF_MAGIC: u32 = 0x46554747; // "GGUF"

/// GGUF file version
pub const GGUF_VERSION: u32 = 3;

/// GGUF tensor info size
pub const GGUF_TENSOR_INFO_SIZE: usize = 16;

/// GGUF value types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgufType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F16 = 6,
    F32 = 7,
    F64 = 8,
    Bool = 9,
    String = 10,
    Array = 11,
    U64 = 12,
    I64 = 13,
    F128 = 14,
}

/// GGUF metadata
#[derive(Debug, Clone)]
pub struct GgufMeta {
    /// Alignment
    pub alignment: usize,
    /// Keys
    pub keys: Vec<String>,
    /// Values
    pub values: Vec<GgufValue>,
    /// Tensor count
    pub tensor_count: usize,
}

/// GGUF value
#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    ArrayU8(Vec<u8>),
    ArrayI8(Vec<i8>),
    ArrayU16(Vec<u16>),
    ArrayI16(Vec<i16>),
    ArrayU32(Vec<u32>),
    ArrayI32(Vec<i32>),
    ArrayF32(Vec<f32>),
    ArrayF64(Vec<f64>),
    ArrayBool(Vec<bool>),
    ArrayString(Vec<String>),
    ArrayU64(Vec<u64>),
    ArrayI64(Vec<i64>),
}

impl GgufMeta {
    /// Create a new GGUF metadata
    pub fn new() -> Self {
        GgufMeta {
            alignment: 32,
            keys: Vec::new(),
            values: Vec::new(),
            tensor_count: 0,
        }
    }
}

impl Default for GgufMeta {
    fn default() -> Self {
        Self::new()
    }
}

/// GGUF tensor info
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    /// Tensor name
    pub name: String,
    /// Number of dimensions
    pub n_dims: usize,
    /// Dimensions
    pub ne: [i64; 4],
    /// Tensor type
    pub type_: crate::Type,
    /// Offset in file
    pub offset: usize,
}
