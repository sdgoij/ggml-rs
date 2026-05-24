//! GGUF file reader

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::gguf::types::*;

/// Reads a GGUF file from disk and parses its header, KV pairs, and tensor info.
///
/// The actual tensor data is not loaded into memory - only the metadata is parsed.
/// Use `GgufMeta::get_tensor_info()` to query tensor metadata.
#[allow(dead_code)]
pub struct GgufReader {
    /// Parsed metadata
    pub meta: GgufMeta,
    /// File path (if available)
    pub file_path: Option<std::path::PathBuf>,
    /// File handle for data access
    file: Option<File>,
}

impl GgufReader {
    /// Initialize from a GGUF file path
    pub fn init_from_file<P: AsRef<Path>>(path: P) -> GgufResult<GgufMeta> {
        let path = path.as_ref();
        let file = File::open(&path)?;
        let mut reader = BufReader::new(file);

        let mut meta = GgufMeta::new();

        // ===== Read header =====

        // Magic number (4 bytes)
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        let magic_val = u32::from_le_bytes(magic);
        if magic_val != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic(magic_val));
        }

        // Version (u32)
        let version_bytes: [u8; 4] = Self::read_array(&mut reader)?;
        let version = u32::from_le_bytes(version_bytes);
        if version > GGUF_VERSION {
            return Err(GgufError::UnsupportedVersion(version));
        }

        // Tensor count (u64)
        let tensor_count_bytes: [u8; 8] = Self::read_array(&mut reader)?;
        let tensor_count = u64::from_le_bytes(tensor_count_bytes) as usize;

        // KV pair count (u64)
        let kv_count_bytes: [u8; 8] = Self::read_array(&mut reader)?;
        let kv_count = u64::from_le_bytes(kv_count_bytes) as usize;

        meta.tensor_count = tensor_count;

        // ===== Read KV pairs =====

        for _ in 0..kv_count {
            let key = Self::read_string(&mut reader)?;
            let value_type = Self::read_u32(&mut reader)?;
            let gguf_type = GgufType::from_u32(value_type)
                .ok_or_else(|| GgufError::InvalidType(value_type as i32))?;

            let value = Self::read_value(&mut reader, gguf_type)?;

            meta.keys.push(key);
            meta.values.push(value);
        }

        // ===== Read tensor info =====

        for _ in 0..tensor_count {
            let name = Self::read_string(&mut reader)?;
            let n_dims = Self::read_u32(&mut reader)?;

            if n_dims > 4 {
                return Err(GgufError::TooManyDimensions { n: n_dims, max: 4 });
            }

            let mut ne = [0i64; 4];
            for i in 0..n_dims {
                let dim_bytes: [u8; 8] = Self::read_array(&mut reader)?;
                ne[i as usize] = i64::from_le_bytes(dim_bytes);
                if ne[i as usize] < 0 {
                    return Err(GgufError::NegativeDimension {
                        dim: i,
                        ne: ne[i as usize],
                    });
                }
            }

            let type_val = Self::read_u32(&mut reader)?;
            let type_ = crate::Type::from_i32(type_val as i32)
                .ok_or_else(|| GgufError::InvalidTensorType(type_val as i32))?;

            let offset_bytes: [u8; 8] = Self::read_array(&mut reader)?;
            let data_offset = u64::from_le_bytes(offset_bytes) as usize;

            meta.tensor_infos.push(GgufTensorInfo {
                name,
                n_dims: n_dims as usize,
                ne,
                type_,
                offset: data_offset,
            });
        }

        // Align file pointer to GGUF_DEFAULT_ALIGNMENT
        let current_pos = reader.stream_position()?;
        let alignment = meta.alignment;
        let padding = (alignment - (current_pos as usize % alignment)) % alignment;
        if padding > 0 {
            let mut pad_buf = vec![0u8; padding];
            reader.read_exact(&mut pad_buf)?;
        }

        Ok(meta)
    }

    /// Read a fixed-size array from the reader
    fn read_array<R: Read, const N: usize>(reader: &mut R) -> GgufResult<[u8; N]> {
        let mut buf = [0u8; N];
        reader
            .read_exact(&mut buf)
            .map_err(|e| GgufError::IoErrorAfterRead(e.to_string()))?;
        Ok(buf)
    }

    /// Read a u32 value
    fn read_u32<R: Read>(reader: &mut R) -> GgufResult<u32> {
        let bytes: [u8; 4] = Self::read_array(reader)?;
        Ok(u32::from_le_bytes(bytes))
    }

    /// Read a string value
    fn read_string<R: Read>(reader: &mut R) -> GgufResult<String> {
        let len_bytes: [u8; 8] = Self::read_array(reader)?;
        let len = u64::from_le_bytes(len_bytes) as usize;
        if len as u64 > GGUF_MAX_STRING_LENGTH {
            return Err(GgufError::StringTooLong {
                len: len as u64,
                max: GGUF_MAX_STRING_LENGTH,
            });
        }
        let mut bytes = vec![0u8; len];
        reader.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|e| GgufError::Other(e.to_string()))
    }

    /// Read a GGUF value
    fn read_value<R: Read>(reader: &mut R, gguf_type: GgufType) -> GgufResult<GgufValue>
    where
        Self: Sized,
    {
        match gguf_type {
            GgufType::U8 => {
                let b: [u8; 1] = Self::read_array(reader)?;
                Ok(GgufValue::U8(b[0]))
            }
            GgufType::I8 => {
                let b: [u8; 1] = Self::read_array(reader)?;
                Ok(GgufValue::I8(b[0] as i8))
            }
            GgufType::U16 => {
                let b: [u8; 2] = Self::read_array(reader)?;
                Ok(GgufValue::U16(u16::from_le_bytes(b)))
            }
            GgufType::I16 => {
                let b: [u8; 2] = Self::read_array(reader)?;
                Ok(GgufValue::I16(i16::from_le_bytes(b)))
            }
            GgufType::U32 => {
                let b: [u8; 4] = Self::read_array(reader)?;
                Ok(GgufValue::U32(u32::from_le_bytes(b)))
            }
            GgufType::I32 => {
                let b: [u8; 4] = Self::read_array(reader)?;
                Ok(GgufValue::I32(i32::from_le_bytes(b)))
            }
            GgufType::F16 => {
                let b: [u8; 2] = Self::read_array(reader)?;
                Ok(GgufValue::F16(u16::from_le_bytes(b)))
            }
            GgufType::F32 => {
                let b: [u8; 4] = Self::read_array(reader)?;
                Ok(GgufValue::F32(f32::from_bits(u32::from_le_bytes(b))))
            }
            GgufType::F64 => {
                let b: [u8; 8] = Self::read_array(reader)?;
                Ok(GgufValue::F64(f64::from_bits(u64::from_le_bytes(b))))
            }
            GgufType::Bool => {
                let b: [u8; 1] = Self::read_array(reader)?;
                Ok(GgufValue::Bool(b[0] != 0))
            }
            GgufType::String => return Self::read_string(reader).map(GgufValue::String),
            GgufType::Array => return Self::read_array_value(reader),
            GgufType::U64 => {
                let b: [u8; 8] = Self::read_array(reader)?;
                Ok(GgufValue::U64(u64::from_le_bytes(b)))
            }
            GgufType::I64 => {
                let b: [u8; 8] = Self::read_array(reader)?;
                Ok(GgufValue::I64(i64::from_le_bytes(b)))
            }
            GgufType::F128 => {
                let mut buf = [0u8; 16];
                reader.read_exact(&mut buf)?;
                // Simplified: read as F32
                Ok(GgufValue::F32(f32::from_le_bytes([
                    buf[0], buf[1], buf[2], buf[3],
                ])))
            }
        }
    }

    /// Read an array value
    fn read_array_value<R: Read>(reader: &mut R) -> GgufResult<GgufValue>
    where
        Self: Sized,
    {
        let elem_type = Self::read_u32(reader)?;
        let gguf_type = GgufType::from_u32(elem_type)
            .ok_or_else(|| GgufError::InvalidType(elem_type as i32))?;
        let len_bytes: [u8; 8] = Self::read_array(reader)?;
        let len = u64::from_le_bytes(len_bytes) as usize;

        if len as u64 > GGUF_MAX_ARRAY_ELEMENTS {
            return Err(GgufError::Other(format!(
                "Array too large: {len} > {GGUF_MAX_ARRAY_ELEMENTS}"
            )));
        }

        match gguf_type {
            GgufType::U8 => {
                let mut buf = vec![0u8; len];
                reader.read_exact(&mut buf)?;
                Ok(GgufValue::ArrayU8(buf))
            }
            GgufType::I8 => {
                let mut raw = vec![0u8; len];
                reader.read_exact(&mut raw)?;
                Ok(GgufValue::ArrayI8(
                    raw.into_iter().map(|b| b as i8).collect(),
                ))
            }
            GgufType::U16 => {
                let mut buf = vec![0u16; len];
                for v in buf.iter_mut() {
                    let b: [u8; 2] = Self::read_array(reader)?;
                    *v = u16::from_le_bytes(b);
                }
                Ok(GgufValue::ArrayU16(buf))
            }
            GgufType::I16 => {
                let mut raw = vec![0u16; len];
                for v in raw.iter_mut() {
                    let b: [u8; 2] = Self::read_array(reader)?;
                    *v = u16::from_le_bytes(b);
                }
                Ok(GgufValue::ArrayI16(
                    raw.into_iter().map(|v| v as i16).collect(),
                ))
            }
            GgufType::U32 => {
                let mut raw = vec![0u32; len];
                for v in raw.iter_mut() {
                    let b: [u8; 4] = Self::read_array(reader)?;
                    *v = u32::from_le_bytes(b);
                }
                Ok(GgufValue::ArrayU32(raw))
            }
            GgufType::I32 => {
                let mut raw = vec![0u32; len];
                for v in raw.iter_mut() {
                    let b: [u8; 4] = Self::read_array(reader)?;
                    *v = u32::from_le_bytes(b);
                }
                Ok(GgufValue::ArrayI32(
                    raw.into_iter().map(|v| v as i32).collect(),
                ))
            }
            GgufType::F16 => {
                let mut raw = vec![0u16; len];
                for v in raw.iter_mut() {
                    let b: [u8; 2] = Self::read_array(reader)?;
                    *v = u16::from_le_bytes(b);
                }
                Ok(GgufValue::ArrayF16(raw))
            }
            GgufType::F32 => {
                let mut raw = vec![0u32; len];
                for v in raw.iter_mut() {
                    let b: [u8; 4] = Self::read_array(reader)?;
                    *v = u32::from_le_bytes(b);
                }
                Ok(GgufValue::ArrayF32(
                    raw.into_iter().map(|v| f32::from_bits(v)).collect(),
                ))
            }
            GgufType::F64 => {
                let mut raw = vec![0u64; len];
                for v in raw.iter_mut() {
                    let b: [u8; 8] = Self::read_array(reader)?;
                    *v = u64::from_le_bytes(b);
                }
                Ok(GgufValue::ArrayF64(
                    raw.into_iter().map(|v| f64::from_bits(v)).collect(),
                ))
            }
            GgufType::Bool => {
                let mut raw = vec![0u8; len];
                reader.read_exact(&mut raw)?;
                Ok(GgufValue::ArrayBool(
                    raw.into_iter().map(|b| b != 0).collect(),
                ))
            }
            GgufType::String => {
                let mut strs = Vec::with_capacity(len);
                for _ in 0..len {
                    let s = Self::read_string(reader)?;
                    strs.push(s);
                }
                Ok(GgufValue::ArrayString(strs))
            }
            GgufType::U64 => {
                let mut raw = vec![0u64; len];
                for v in raw.iter_mut() {
                    let b: [u8; 8] = Self::read_array(reader)?;
                    *v = u64::from_le_bytes(b);
                }
                Ok(GgufValue::ArrayU64(raw))
            }
            GgufType::I64 => {
                let mut raw = vec![0u64; len];
                for v in raw.iter_mut() {
                    let b: [u8; 8] = Self::read_array(reader)?;
                    *v = u64::from_le_bytes(b);
                }
                Ok(GgufValue::ArrayI64(
                    raw.into_iter().map(|v| v as i64).collect(),
                ))
            }
            _ => Err(GgufError::Other(format!(
                "Unsupported array element type: {:?}",
                gguf_type
            ))),
        }
    }

    /// Get a tensor's data from the file
    pub fn get_tensor_data(&self, index: usize) -> GgufResult<Vec<u8>> {
        let info = self
            .meta
            .get_tensor_info(index)
            .ok_or_else(|| GgufError::Other("Tensor index out of range".to_string()))?;

        let mut file = self
            .file
            .as_ref()
            .ok_or_else(|| GgufError::Other("File not open".to_string()))?;

        file.seek(SeekFrom::Start(info.offset as u64))?;
        let nbytes = info.ne[..info.n_dims].iter().product::<i64>()
            * info.type_.block_size_bytes() as i64
            / info.type_.block_size() as i64;
        let nbytes = ((nbytes + info.type_.block_size() as i64 - 1)
            / info.type_.block_size() as i64)
            * info.type_.block_size_bytes() as i64;

        let mut data = vec![0u8; nbytes as usize];
        file.read_exact(&mut data)?;
        Ok(data)
    }
}
