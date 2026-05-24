//! GGUF type definitions and constants

// ============================================================================
// Constants
// ============================================================================

/// GGUF magic number: "GGUF" in little-endian
pub const GGUF_MAGIC: u32 = 0x46554747;

/// Maximum supported GGUF version
pub const GGUF_VERSION: u32 = 3;

/// Default alignment in bytes
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;

/// Maximum string length (1 GB)
pub const GGUF_MAX_STRING_LENGTH: u64 = 1024 * 1024 * 1024;

/// Maximum array elements
pub const GGUF_MAX_ARRAY_ELEMENTS: u64 = 1024 * 1024 * 1024;

// ============================================================================
// GGUF value types
// ============================================================================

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
    /// Array: the following field stores the element type
    Array = 11,
    U64 = 12,
    I64 = 13,
    F128 = 14,
}

impl GgufType {
    /// Create from a raw u32 value
    pub fn from_u32(v: u32) -> Option<GgufType> {
        match v {
            0 => Some(GgufType::U8),
            1 => Some(GgufType::I8),
            2 => Some(GgufType::U16),
            3 => Some(GgufType::I16),
            4 => Some(GgufType::U32),
            5 => Some(GgufType::I32),
            6 => Some(GgufType::F16),
            7 => Some(GgufType::F32),
            8 => Some(GgufType::F64),
            9 => Some(GgufType::Bool),
            10 => Some(GgufType::String),
            11 => Some(GgufType::Array),
            12 => Some(GgufType::U64),
            13 => Some(GgufType::I64),
            14 => Some(GgufType::F128),
            _ => None,
        }
    }

    /// Get the type name for debugging
    pub fn name(self) -> &'static str {
        match self {
            GgufType::U8 => "u8",
            GgufType::I8 => "i8",
            GgufType::U16 => "u16",
            GgufType::I16 => "i16",
            GgufType::U32 => "u32",
            GgufType::I32 => "i32",
            GgufType::F16 => "f16",
            GgufType::F32 => "f32",
            GgufType::F64 => "f64",
            GgufType::Bool => "bool",
            GgufType::String => "str",
            GgufType::Array => "arr",
            GgufType::U64 => "u64",
            GgufType::I64 => "i64",
            GgufType::F128 => "f128",
        }
    }

    /// Get the size in bytes of this type (0 for strings/arrays)
    pub fn size(self) -> usize {
        match self {
            GgufType::U8 => 1,
            GgufType::I8 => 1,
            GgufType::U16 => 2,
            GgufType::I16 => 2,
            GgufType::U32 => 4,
            GgufType::I32 => 4,
            GgufType::F16 => 2,
            GgufType::F32 => 4,
            GgufType::F64 => 8,
            GgufType::Bool => 1,
            GgufType::String => 0,
            GgufType::Array => 0,
            GgufType::U64 => 8,
            GgufType::I64 => 8,
            GgufType::F128 => 16,
        }
    }
}

// ============================================================================
// GGUF metadata and values
// ============================================================================

/// GGUF metadata
#[derive(Debug, Clone)]
pub struct GgufMeta {
    /// Alignment
    pub alignment: usize,
    /// Keys (parallel to values)
    pub keys: Vec<String>,
    /// Values (parallel to keys)
    pub values: Vec<GgufValue>,
    /// Tensor count
    pub tensor_count: usize,
    /// Tensor infos (name, shape, type, offset)
    pub tensor_infos: Vec<GgufTensorInfo>,
}

impl Default for GgufMeta {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufMeta {
    pub fn new() -> Self {
        Self {
            alignment: GGUF_DEFAULT_ALIGNMENT,
            keys: Vec::new(),
            values: Vec::new(),
            tensor_count: 0,
            tensor_infos: Vec::new(),
        }
    }

    pub fn find(&self, key: &str) -> Option<usize> {
        self.keys.iter().position(|k| k.as_str() == key)
    }

    pub fn get_value(&self, key: &str) -> Option<&GgufValue> {
        self.find(key).and_then(|i| self.values.get(i))
    }

    pub fn get_string(&self, key: &str) -> Option<&str> {
        self.get_value(key).and_then(|v| v.as_str())
    }

    pub fn get_i32(&self, key: &str) -> Option<i32> {
        self.get_value(key).and_then(|v| v.as_i32())
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get_value(key).and_then(|v| v.as_u64())
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.get_value(key).and_then(|v| v.as_f32())
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get_value(key).and_then(|v| v.as_bool())
    }

    pub fn get_tensor_type(&self, index: usize) -> Option<crate::Type> {
        self.tensor_infos.get(index).map(|t| t.type_)
    }

    pub fn get_tensor_info(&self, index: usize) -> Option<&GgufTensorInfo> {
        self.tensor_infos.get(index)
    }

    pub fn get_tensor_info_by_name(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensor_infos.iter().find(|t| t.name.as_str() == name)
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

// ============================================================================
// GGUF value types
// ============================================================================

/// GGUF value
#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F16(u16),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    ArrayU8(Vec<u8>),
    ArrayI8(Vec<i8>),
    ArrayU16(Vec<u16>),
    ArrayI16(Vec<i16>),
    ArrayU32(Vec<u32>),
    ArrayI32(Vec<i32>),
    ArrayF16(Vec<u16>),
    ArrayF32(Vec<f32>),
    ArrayF64(Vec<f64>),
    ArrayBool(Vec<bool>),
    ArrayString(Vec<String>),
    ArrayU64(Vec<u64>),
    ArrayI64(Vec<i64>),
}

impl GgufValue {
    pub fn gguf_type(&self) -> GgufType {
        match self {
            GgufValue::U8(_) => GgufType::U8,
            GgufValue::I8(_) => GgufType::I8,
            GgufValue::U16(_) => GgufType::U16,
            GgufValue::I16(_) => GgufType::I16,
            GgufValue::U32(_) => GgufType::U32,
            GgufValue::I32(_) => GgufType::I32,
            GgufValue::F16(_) => GgufType::F16,
            GgufValue::F32(_) => GgufType::F32,
            GgufValue::F64(_) => GgufType::F64,
            GgufValue::Bool(_) => GgufType::Bool,
            GgufValue::String(_) => GgufType::String,
            GgufValue::U64(_) => GgufType::U64,
            GgufValue::I64(_) => GgufType::I64,
            _ => GgufType::Array,
        }
    }

    pub fn array_type(&self) -> Option<GgufType> {
        match self {
            GgufValue::ArrayU8(_) => Some(GgufType::U8),
            GgufValue::ArrayI8(_) => Some(GgufType::I8),
            GgufValue::ArrayU16(_) => Some(GgufType::U16),
            GgufValue::ArrayI16(_) => Some(GgufType::I16),
            GgufValue::ArrayU32(_) => Some(GgufType::U32),
            GgufValue::ArrayI32(_) => Some(GgufType::I32),
            GgufValue::ArrayF16(_) => Some(GgufType::F16),
            GgufValue::ArrayF32(_) => Some(GgufType::F32),
            GgufValue::ArrayF64(_) => Some(GgufType::F64),
            GgufValue::ArrayBool(_) => Some(GgufType::Bool),
            GgufValue::ArrayString(_) => Some(GgufType::String),
            GgufValue::ArrayU64(_) => Some(GgufType::U64),
            GgufValue::ArrayI64(_) => Some(GgufType::I64),
            _ => None,
        }
    }

    pub fn ne(&self) -> usize {
        match self {
            GgufValue::ArrayU8(v) => v.len(),
            GgufValue::ArrayI8(v) => v.len(),
            GgufValue::ArrayU16(v) => v.len(),
            GgufValue::ArrayI16(v) => v.len(),
            GgufValue::ArrayU32(v) => v.len(),
            GgufValue::ArrayI32(v) => v.len(),
            GgufValue::ArrayF16(v) => v.len(),
            GgufValue::ArrayF32(v) => v.len(),
            GgufValue::ArrayF64(v) => v.len(),
            GgufValue::ArrayBool(v) => v.len(),
            GgufValue::ArrayString(v) => v.len(),
            GgufValue::ArrayU64(v) => v.len(),
            GgufValue::ArrayI64(v) => v.len(),
            _ => 1,
        }
    }

    pub fn as_i32(&self) -> Option<i32> {
        match self {
            GgufValue::U8(v) => Some(*v as i32),
            GgufValue::I8(v) => Some(*v as i32),
            GgufValue::U16(v) => Some(*v as i32),
            GgufValue::I16(v) => Some(*v as i32),
            GgufValue::U32(v) => Some(*v as i32),
            GgufValue::I32(v) => Some(*v),
            GgufValue::U64(v) => Some(*v as i32),
            GgufValue::I64(v) => Some(*v as i32),
            GgufValue::F32(v) => Some(*v as i32),
            GgufValue::F64(v) => Some(*v as i32),
            GgufValue::F16(v) => Some(GgufValue::fp16_to_f32(*v) as i32),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::U8(v) => Some(*v as u64),
            GgufValue::I8(v) => Some(*v as u64),
            GgufValue::U16(v) => Some(*v as u64),
            GgufValue::I16(v) => Some(*v as u64),
            GgufValue::U32(v) => Some(*v as u64),
            GgufValue::I32(v) => Some(*v as u64),
            GgufValue::U64(v) => Some(*v),
            GgufValue::I64(v) => Some(*v as u64),
            GgufValue::F32(v) => Some(*v as u64),
            GgufValue::F64(v) => Some(*v as u64),
            GgufValue::F16(v) => Some(GgufValue::fp16_to_f32(*v) as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::U8(v) => Some(*v as f32),
            GgufValue::I8(v) => Some(*v as f32),
            GgufValue::U16(v) => Some(*v as f32),
            GgufValue::I16(v) => Some(*v as f32),
            GgufValue::U32(v) => Some(*v as f32),
            GgufValue::I32(v) => Some(*v as f32),
            GgufValue::U64(v) => Some(*v as f32),
            GgufValue::I64(v) => Some(*v as f32),
            GgufValue::F32(v) => Some(*v),
            GgufValue::F64(v) => Some(*v as f32),
            GgufValue::F16(v) => Some(GgufValue::fp16_to_f32(*v)),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufValue::Bool(v) => Some(*v),
            GgufValue::U8(v) => Some(*v != 0),
            GgufValue::I8(v) => Some(*v != 0),
            GgufValue::U16(v) => Some(*v != 0),
            GgufValue::I16(v) => Some(*v != 0),
            GgufValue::U32(v) => Some(*v != 0),
            GgufValue::I32(v) => Some(*v != 0),
            GgufValue::U64(v) => Some(*v != 0),
            GgufValue::I64(v) => Some(*v != 0),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(v) => Some(v.as_str()),
            _ => None,
        }
    }

    fn fp16_to_f32(bits: u16) -> f32 {
        let sign = ((bits >> 15) & 1) as u32;
        let exp = ((bits >> 10) & 0x1F) as u32;
        let frac = (bits & 0x3FF) as u32;

        if exp == 0 {
            if frac == 0 {
                return f32::from_bits(sign << 31);
            }
            let mut f = frac | 0x400;
            let mut shift: i32 = 1;
            while (f & 0x400) != 0 {
                f <<= 1;
                shift -= 1;
            }
            let e = (1 - shift + 127 - 10) as u32;
            return f32::from_bits((sign << 31) | (e << 23) | ((f & 0x3FF) << 13));
        }

        if exp == 0x1F {
            return f32::from_bits(
                (sign << 31) | 0x7F800000u32 | (if frac != 0 { frac << 13 } else { 0 }),
            );
        }

        let result = (sign << 31) | ((exp as i32 + 127 - 15) as u32) << 23 | (frac << 13);
        f32::from_bits(result)
    }
}

// ============================================================================
// Error types
// ============================================================================

/// Result of GGUF reading operations
#[derive(Debug)]
pub enum GgufError {
    Io(std::io::Error),
    InvalidMagic(u32),
    UnsupportedVersion(u32),
    InvalidType(i32),
    InvalidTensorType(i32),
    InvalidDimension(u32),
    NegativeDimension { dim: u32, ne: i64 },
    SizeMismatch { expected: usize, got: usize },
    StringTooLong { len: u64, max: u64 },
    TooManyDimensions { n: u32, max: u32 },
    InvalidBlockAlignment(i64),
    InvalidBackendType(String),
    IoErrorAfterRead(String),
    Other(String),
}

impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GgufError::Io(e) => write!(f, "IO error: {e}"),
            GgufError::InvalidMagic(got) => {
                write!(f, "Invalid magic: 0x{got:08X}, expected 0x{GGUF_MAGIC:08X}")
            }
            GgufError::UnsupportedVersion(ver) => {
                write!(f, "Unsupported GGUF version: {ver}")
            }
            GgufError::InvalidType(t) => write!(f, "Invalid GGUF type: {t}"),
            GgufError::InvalidTensorType(t) => write!(f, "Invalid tensor type: {t}"),
            GgufError::InvalidDimension(n) => write!(f, "Invalid number of dimensions: {n}"),
            GgufError::NegativeDimension { dim, ne } => {
                write!(f, "Dimension {dim} has negative size: {ne}")
            }
            GgufError::SizeMismatch { expected, got } => {
                write!(f, "Size mismatch: expected {expected}, got {got}")
            }
            GgufError::StringTooLong { len, max } => {
                write!(f, "String too long: {len} > {max}")
            }
            GgufError::TooManyDimensions { n, max } => {
                write!(f, "Too many dimensions: {n} > {max}")
            }
            GgufError::InvalidBlockAlignment(offset) => {
                write!(f, "Invalid block alignment: {offset}")
            }
            GgufError::InvalidBackendType(s) => write!(f, "Invalid backend type: {s}"),
            GgufError::IoErrorAfterRead(s) => write!(f, "IO error after partial read: {s}"),
            GgufError::Other(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for GgufError {}

impl From<std::io::Error> for GgufError {
    fn from(e: std::io::Error) -> Self {
        GgufError::Io(e)
    }
}

pub type GgufResult<T> = Result<T, GgufError>;
