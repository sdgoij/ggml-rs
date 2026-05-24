//! GGUF file writer

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::gguf::types::*;

/// Writes GGUF metadata and tensor data to a file
pub struct GgufWriter {
    /// Writer
    writer: BufWriter<File>,
    /// Current write position
    position: usize,
}

impl GgufWriter {
    /// Create a new GGUF writer for the given path
    pub fn new<P: AsRef<Path>>(path: P) -> GgufResult<Self> {
        let file = File::create(&path)?;
        Ok(Self {
            writer: BufWriter::new(file),
            position: 0,
        })
    }

    /// Write tensor data to the file
    ///
    /// This is the key missing functionality for saving trained weights.
    ///
    /// # Arguments
    /// * `info` - Tensor info (dimensions, type, etc.)
    /// * `data` - Raw tensor data pointer
    /// * `alignment` - Data alignment in bytes (typically 32)
    ///
    /// # Returns
    /// The byte offset where the tensor data was written
    pub fn write_tensor_data(
        &mut self,
        info: &GgufTensorInfo,
        data: *const std::ffi::c_void,
        alignment: usize,
    ) -> GgufResult<usize> {
        // Pad to alignment
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;

        // Calculate actual data size
        let data_size = info.nbytes();

        // Write tensor data
        if !data.is_null() && data_size > 0 {
            unsafe {
                let data_ptr = data as *const u8;
                for idx in 0..data_size {
                    let byte = *data_ptr.add(idx);
                    self.writer.write_all(&[byte])?;
                }
            }
            self.position += data_size;
        }

        // Pad to alignment after tensor data
        self.pad_to_alignment(alignment)?;

        Ok(data_offset)
    }

    /// Write tensor data as a slice
    pub fn write_tensor_data_slice<T>(
        &mut self,
        data: &[T],
        alignment: usize,
    ) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        let bytes = unsafe {
            std::slice::from_raw_parts(
                data.as_ptr() as *const u8,
                data.len() * std::mem::size_of::<T>(),
            )
        };

        self.writer.write_all(bytes)?;
        self.position += bytes.len();

        // Pad to alignment after tensor data
        self.pad_to_alignment(alignment)?;

        Ok(data_offset)
    }

    /// Write F32 tensor data
    pub fn write_tensor_f32(&mut self, data: &[f32], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;

        for &val in data {
            self.write_f32(val)?;
        }

        self.position += data.len() * 4;

        // Pad to alignment after tensor data
        self.pad_to_alignment(alignment)?;

        Ok(data_offset)
    }

    /// Write F16 tensor data
    pub fn write_tensor_f16(&mut self, data: &[u16], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;

        for &val in data {
            self.write_u16(val)?;
        }

        self.position += data.len() * 2;

        // Pad to alignment after tensor data
        self.pad_to_alignment(alignment)?;

        Ok(data_offset)
    }

    /// Write quantized tensor data (Q4_0 format)
    ///
    /// Q4_0 quantization: 32 elements per block, 18 bytes per block.
    pub fn write_tensor_q4_0(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;

        // Write raw quantized data
        self.writer.write_all(data)?;
        self.position += data.len();

        // Pad to alignment after tensor data
        self.pad_to_alignment(alignment)?;

        Ok(data_offset)
    }

    /// Write quantized tensor data (Q8_0 format)
    ///
    /// Q8_0 quantization: 256 elements per block, 258 bytes per block.
    pub fn write_tensor_q8_0(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;

        // Write raw quantized data
        self.writer.write_all(data)?;
        self.position += data.len();

        // Pad to alignment after tensor data
        self.pad_to_alignment(alignment)?;

        Ok(data_offset)
    }

    /// Write I8 tensor data
    pub fn write_tensor_i8(&mut self, data: &[i8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;

        for &val in data {
            self.write_i8(val)?;
        }

        self.position += data.len();

        // Pad to alignment after tensor data
        self.pad_to_alignment(alignment)?;

        Ok(data_offset)
    }

    /// Write BF16 tensor data
    pub fn write_tensor_bf16(&mut self, data: &[u16], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;

        for &val in data {
            self.write_u16(val)?;
        }

        self.position += data.len() * 2;

        // Pad to alignment after tensor data
        self.pad_to_alignment(alignment)?;

        Ok(data_offset)
    }

    /// Write F64 tensor data
    pub fn write_tensor_f64(&mut self, data: &[f64], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;

        for &val in data {
            self.write_f64(val)?;
        }

        self.position += data.len() * 8;

        // Pad to alignment after tensor data
        self.pad_to_alignment(alignment)?;

        Ok(data_offset)
    }

    /// Write I16 tensor data
    pub fn write_tensor_i16(&mut self, data: &[i16], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;

        for &val in data {
            self.write_i16(val)?;
        }

        self.position += data.len() * 2;

        // Pad to alignment after tensor data
        self.pad_to_alignment(alignment)?;

        Ok(data_offset)
    }

    /// Write I32 tensor data
    pub fn write_tensor_i32(&mut self, data: &[i32], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;

        for &val in data {
            self.write_i32(val)?;
        }

        self.position += data.len() * 4;

        // Pad to alignment after tensor data
        self.pad_to_alignment(alignment)?;

        Ok(data_offset)
    }

    /// Write I64 tensor data
    pub fn write_tensor_i64(&mut self, data: &[i64], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;

        for &val in data {
            self.write_i64(val)?;
        }

        self.position += data.len() * 8;

        // Pad to alignment after tensor data
        self.pad_to_alignment(alignment)?;

        Ok(data_offset)
    }

    /// Write quantized tensor data (Q4_1 format)
    ///
    /// Q4_1: 32 elements per block, 20 bytes per block (similar to Q4_0 with extra min)
    pub fn write_tensor_q4_1(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write quantized tensor data (Q5_0 format)
    pub fn write_tensor_q5_0(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write quantized tensor data (Q5_1 format)
    pub fn write_tensor_q5_1(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write quantized tensor data (Q8_1 format)
    pub fn write_tensor_q8_1(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write quantized tensor data (Q2_K format)
    ///
    /// Q2_K: 256 elements per block, 86 bytes per block
    pub fn write_tensor_q2_k(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write quantized tensor data (Q3_K format)
    ///
    /// Q3_K: 256 elements per block, 106 bytes per block
    pub fn write_tensor_q3_k(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write quantized tensor data (Q4_K format)
    ///
    /// Q4_K: 256 elements per block, 74 bytes per block
    pub fn write_tensor_q4_k(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write quantized tensor data (Q5_K format)
    ///
    /// Q5_K: 256 elements per block, 74 bytes per block
    pub fn write_tensor_q5_k(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write quantized tensor data (Q6_K format)
    ///
    /// Q6_K: 256 elements per block, 138 bytes per block
    pub fn write_tensor_q6_k(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write quantized tensor data (Q8_K format)
    ///
    /// Q8_K: 256 elements per block, 196 bytes per block
    pub fn write_tensor_q8_k(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write IQ2XXS tensor data
    pub fn write_tensor_iq2_xxs(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write IQ2XS tensor data
    pub fn write_tensor_iq2_xs(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write IQ3XXS tensor data
    pub fn write_tensor_iq3_xxs(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write IQ1S tensor data
    pub fn write_tensor_iq1s(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write IQ4NL tensor data
    pub fn write_tensor_iq4_nl(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write IQ3S tensor data
    pub fn write_tensor_iq3s(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write IQ2S tensor data
    pub fn write_tensor_iq2s(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write IQ4XS tensor data
    pub fn write_tensor_iq4_xs(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write IQ1M tensor data
    pub fn write_tensor_iq1m(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write TQ1_0 tensor data
    pub fn write_tensor_tq1_0(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write TQ2_0 tensor data
    pub fn write_tensor_tq2_0(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write MXFP4 tensor data
    pub fn write_tensor_mxfp4(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Write NVFP4 tensor data
    pub fn write_tensor_nvfp4(&mut self, data: &[u8], alignment: usize) -> GgufResult<usize> {
        self.pad_to_alignment(alignment)?;

        let data_offset = self.position;
        self.writer.write_all(data)?;
        self.position += data.len();

        self.pad_to_alignment(alignment)?;
        Ok(data_offset)
    }

    /// Finalize and write the file
    ///
    /// This flushes all buffers and ensures data is written to disk.
    pub fn finalize(&mut self) -> GgufResult<()> {
        self.flush()?;
        Ok(())
    }

    /// Flush the writer
    pub fn flush(&mut self) -> GgufResult<()> {
        self.writer.flush()?;
        Ok(())
    }

    /// Get the current position
    pub fn position(&self) -> usize {
        self.position
    }

    /// Write the GGUF header
    pub fn write_header(
        &mut self,
        version: u32,
        tensor_count: usize,
        kv_count: usize,
    ) -> GgufResult<()> {
        // Magic number
        self.write_u32(GGUF_MAGIC)?;
        // Version
        self.write_u32(version)?;
        // Tensor count
        self.write_u64(tensor_count as u64)?;
        // KV pair count
        self.write_u64(kv_count as u64)?;

        Ok(())
    }

    /// Write a key-value pair
    pub fn write_kv_pair<K: AsRef<str>, V: AsRef<GgufValue>>(
        &mut self,
        key: K,
        value: V,
    ) -> GgufResult<()> {
        let key = key.as_ref();
        let value = value.as_ref();

        // Write key
        self.write_u64(key.len() as u64)?;
        self.writer.write_all(key.as_bytes())?;

        // Write value
        self.write_u32(value.gguf_type() as u32)?;
        self.write_value(value)?;

        Ok(())
    }

    /// Write tensor info
    pub fn write_tensor_info(&mut self, info: &GgufTensorInfo) -> GgufResult<usize> {
        let data_offset = self.position;

        // Write tensor name
        self.write_u64(info.name.len() as u64)?;
        self.writer.write_all(info.name.as_bytes())?;

        // Write number of dimensions
        self.write_u32(info.n_dims as u32)?;

        // Write dimensions
        for i in 0..info.n_dims {
            self.write_u64(info.ne[i] as u64)?;
        }

        // Write tensor type
        self.write_u32(info.type_ as u32)?;

        // Data offset will be updated later
        self.write_u64(0u64)?;

        Ok(data_offset)
    }

    /// Pad to alignment
    pub fn pad_to_alignment(&mut self, alignment: usize) -> GgufResult<()> {
        let padding = (alignment - (self.position % alignment)) % alignment;
        if padding > 0 {
            self.writer.write_all(&vec![0u8; padding])?;
            self.position += padding;
        }
        Ok(())
    }

    // ===== Helper write methods =====

    fn write_u8(&mut self, v: u8) -> GgufResult<()> {
        self.writer.write_all(&[v])?;
        self.position += 1;
        Ok(())
    }

    fn write_u16(&mut self, v: u16) -> GgufResult<()> {
        let bytes = v.to_le_bytes();
        self.writer.write_all(&bytes)?;
        self.position += 2;
        Ok(())
    }

    fn write_u32(&mut self, v: u32) -> GgufResult<()> {
        let bytes = v.to_le_bytes();
        self.writer.write_all(&bytes)?;
        self.position += 4;
        Ok(())
    }

    fn write_u64(&mut self, v: u64) -> GgufResult<()> {
        let bytes = v.to_le_bytes();
        self.writer.write_all(&bytes)?;
        self.position += 8;
        Ok(())
    }

    fn write_i8(&mut self, v: i8) -> GgufResult<()> {
        self.writer.write_all(&[v as u8])?;
        self.position += 1;
        Ok(())
    }

    fn write_i16(&mut self, v: i16) -> GgufResult<()> {
        let bytes = v.to_le_bytes();
        self.writer.write_all(&bytes)?;
        self.position += 2;
        Ok(())
    }

    fn write_i32(&mut self, v: i32) -> GgufResult<()> {
        let bytes = v.to_le_bytes();
        self.writer.write_all(&bytes)?;
        self.position += 4;
        Ok(())
    }

    fn write_i64(&mut self, v: i64) -> GgufResult<()> {
        let bytes = v.to_le_bytes();
        self.writer.write_all(&bytes)?;
        self.position += 8;
        Ok(())
    }

    fn write_f32(&mut self, v: f32) -> GgufResult<()> {
        self.write_u32(v.to_bits())
    }

    fn write_f64(&mut self, v: f64) -> GgufResult<()> {
        self.write_u64(v.to_bits())
    }

    fn write_bool(&mut self, v: bool) -> GgufResult<()> {
        self.write_u8(if v { 1 } else { 0 })
    }

    fn write_value(&mut self, value: &GgufValue) -> GgufResult<()> {
        match value {
            GgufValue::U8(v) => self.write_u8(*v),
            GgufValue::I8(v) => self.write_i8(*v),
            GgufValue::U16(v) => self.write_u16(*v),
            GgufValue::I16(v) => self.write_i16(*v),
            GgufValue::U32(v) => self.write_u32(*v),
            GgufValue::I32(v) => self.write_i32(*v),
            GgufValue::F16(v) => self.write_u16(*v),
            GgufValue::F32(v) => self.write_f32(*v),
            GgufValue::F64(v) => self.write_f64(*v),
            GgufValue::Bool(v) => self.write_bool(*v),
            GgufValue::String(v) => {
                self.write_u64(v.len() as u64)?;
                self.writer.write_all(v.as_bytes())?;
                self.position += v.len();
                Ok(())
            }
            GgufValue::U64(v) => self.write_u64(*v),
            GgufValue::I64(v) => self.write_i64(*v),
            GgufValue::ArrayU8(v) => {
                self.write_array(GgufType::U8, v.len() as u64)?;
                self.writer.write_all(v)?;
                self.position += v.len();
                Ok(())
            }
            GgufValue::ArrayI8(v) => {
                self.write_array(GgufType::I8, v.len() as u64)?;
                for &b in v {
                    self.write_i8(b)?;
                }
                Ok(())
            }
            GgufValue::ArrayU16(v) => {
                self.write_array(GgufType::U16, v.len() as u64)?;
                for &val in v {
                    self.write_u16(val)?;
                }
                Ok(())
            }
            GgufValue::ArrayI16(v) => {
                self.write_array(GgufType::I16, v.len() as u64)?;
                for &val in v {
                    self.write_i16(val)?;
                }
                Ok(())
            }
            GgufValue::ArrayU32(v) => {
                self.write_array(GgufType::U32, v.len() as u64)?;
                for &val in v {
                    self.write_u32(val)?;
                }
                Ok(())
            }
            GgufValue::ArrayI32(v) => {
                self.write_array(GgufType::I32, v.len() as u64)?;
                for &val in v {
                    self.write_i32(val)?;
                }
                Ok(())
            }
            GgufValue::ArrayF16(v) => {
                self.write_array(GgufType::F16, v.len() as u64)?;
                for &val in v {
                    self.write_u16(val)?;
                }
                Ok(())
            }
            GgufValue::ArrayF32(v) => {
                self.write_array(GgufType::F32, v.len() as u64)?;
                for &val in v {
                    self.write_f32(val)?;
                }
                Ok(())
            }
            GgufValue::ArrayF64(v) => {
                self.write_array(GgufType::F64, v.len() as u64)?;
                for &val in v {
                    self.write_f64(val)?;
                }
                Ok(())
            }
            GgufValue::ArrayBool(v) => {
                self.write_array(GgufType::Bool, v.len() as u64)?;
                for &val in v {
                    self.write_bool(val)?;
                }
                Ok(())
            }
            GgufValue::ArrayString(v) => {
                self.write_array(GgufType::String, v.len() as u64)?;
                for s in v {
                    self.write_u64(s.len() as u64)?;
                    self.writer.write_all(s.as_bytes())?;
                    self.position += s.len();
                }
                Ok(())
            }
            GgufValue::ArrayU64(v) => {
                self.write_array(GgufType::U64, v.len() as u64)?;
                for &val in v {
                    self.write_u64(val)?;
                }
                Ok(())
            }
            GgufValue::ArrayI64(v) => {
                self.write_array(GgufType::I64, v.len() as u64)?;
                for &val in v {
                    self.write_i64(val)?;
                }
                Ok(())
            }
        }
    }

    fn write_array(&mut self, elem_type: GgufType, len: u64) -> GgufResult<()> {
        self.write_u32(elem_type as u32)?;
        self.write_u64(len)?;
        Ok(())
    }
}

// ============================================================================
// GgufTensorInfo extensions
// ============================================================================

impl crate::gguf::types::GgufTensorInfo {
    /// Get the size in bytes of this tensor's data
    pub fn nbytes(&self) -> usize {
        if self.ne.iter().any(|&n| n == 0) {
            return 0;
        }

        let block_size = self.type_.block_size();
        let type_size = self.type_.type_size();

        if self.type_.is_quantized() {
            let total_elements: i64 = self.ne[..self.n_dims].iter().product();
            let num_blocks = ((total_elements as usize + block_size - 1) / block_size);
            num_blocks * block_size
        } else {
            let total_elements: i64 = self.ne[..self.n_dims].iter().product();
            (total_elements as usize) * type_size
        }
    }
}
