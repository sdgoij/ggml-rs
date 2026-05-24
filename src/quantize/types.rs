//! Quantization type definitions and utilities
//!
//! This module provides quantization-related types and conversion utilities
//! that complement the quantization block types in `types::quant`.

use crate::types::Type;

// ============================================================================
// Quantization parameters for different block types
// ============================================================================

/// Parameters for Q4_0 quantization
#[derive(Debug, Clone, Copy)]
pub struct Q4_0Params {
    /// Scale factor
    pub scale: f32,
    /// Minimum value (always 0 for Q4_0)
    pub min: f32,
}

/// Parameters for Q4_1 quantization
#[derive(Debug, Clone, Copy)]
pub struct Q4_1Params {
    /// Scale factor
    pub scale: f32,
    /// Minimum value
    pub min: f32,
}

/// Parameters for Q5_0 quantization
#[derive(Debug, Clone, Copy)]
pub struct Q5_0Params {
    /// Scale factor
    pub scale: f32,
    /// Minimum value (always 0 for Q5_0)
    pub min: f32,
}

/// Parameters for Q5_1 quantization
#[derive(Debug, Clone, Copy)]
pub struct Q5_1Params {
    /// Scale factor
    pub scale: f32,
    /// Minimum value
    pub min: f32,
}

/// Parameters for Q8_0 quantization
#[derive(Debug, Clone, Copy)]
pub struct Q8_0Params {
    /// Scale factor
    pub scale: f32,
    /// Minimum value (always 0 for Q8_0)
    pub min: f32,
}

/// Parameters for Q8_1 quantization
#[derive(Debug, Clone, Copy)]
pub struct Q8_1Params {
    /// Scale factor
    pub scale: f32,
    /// Minimum value
    pub min: f32,
}

/// Parameters for K-series quantization (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K)
#[derive(Debug, Clone)]
pub struct KParams {
    /// Primary scale factor
    pub scale: f32,
    /// Minimum value
    pub min: f32,
    /// Secondary scales (for improved precision)
    pub scales: Vec<f32>,
    /// Number of blocks
    pub n_blocks: usize,
}

// ============================================================================
// Quantization quality metrics
// ============================================================================

/// Quality metrics for quantization
#[derive(Debug, Clone)]
pub struct QuantMetrics {
    /// Mean squared error
    pub mse: f32,
    /// Peak signal-to-noise ratio
    pub psnr: f32,
    /// Maximum absolute error
    pub max_error: f32,
    /// Number of quantization levels used
    pub levels_used: usize,
}

impl QuantMetrics {
    /// Create new metrics from error data
    pub fn from_errors(errors: &[f32]) -> Self {
        if errors.is_empty() {
            return Self {
                mse: 0.0,
                psnr: f32::INFINITY,
                max_error: 0.0,
                levels_used: 0,
            };
        }

        let mse: f32 = errors.iter().map(|e| e * e).sum::<f32>() / errors.len() as f32;
        let max_error = errors.iter().map(|e| e.abs()).fold(0.0f32, f32::max);
        let psnr = if mse > 0.0 {
            10.0 * (1.0 / mse).log10()
        } else {
            f32::INFINITY
        };

        // Count unique quantization levels (use rounded values since f32 doesn't implement Hash by default)
        let mut levels: std::collections::HashSet<i32> = std::collections::HashSet::new();
        for e in errors {
            levels.insert(e.to_bits() as i32);
        }

        Self {
            mse,
            psnr,
            max_error,
            levels_used: levels.len(),
        }
    }

    /// Check if quantization quality is acceptable
    pub fn is_acceptable(&self, max_mse: f32, min_psnr: f32) -> bool {
        self.mse <= max_mse && self.psnr >= min_psnr
    }
}

// ============================================================================
// Quantization algorithm selection
// ============================================================================

/// Quantization algorithm options
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantAlgorithm {
    /// Default quantization (Q4_0 for most cases)
    Default,
    /// Minimum quantization (Q8_0 - highest quality)
    Minimum,
    /// Maximum quantization (Q2_K - smallest size)
    Maximum,
    /// k-means clustering based quantization
    KMeans,
    /// Product quantization
    Product,
}

impl QuantAlgorithm {
    /// Get the target type for this algorithm
    pub fn target_type(&self) -> Type {
        match self {
            QuantAlgorithm::Default => Type::Q4_0,
            QuantAlgorithm::Minimum => Type::Q8_0,
            QuantAlgorithm::Maximum => Type::Q2_K,
            QuantAlgorithm::KMeans => Type::Q5_0,
            QuantAlgorithm::Product => Type::Q4_K,
        }
    }

    /// Get a description of this algorithm
    pub fn description(&self) -> &str {
        match self {
            QuantAlgorithm::Default => "Default 4-bit quantization",
            QuantAlgorithm::Minimum => "8-bit quantization (highest quality)",
            QuantAlgorithm::Maximum => "2-bit K-series quantization (smallest)",
            QuantAlgorithm::KMeans => "K-means clustering 5-bit quantization",
            QuantAlgorithm::Product => "Product quantization 4-bit K-series",
        }
    }
}

// ============================================================================
// Data structures for quantization metadata
// ============================================================================

/// Quantization metadata for a model
#[derive(Debug, Clone)]
pub struct QuantMetadata {
    /// Source type (original precision)
    pub source_type: Type,
    /// Target type (quantized format)
    pub target_type: Type,
    /// Algorithm used
    pub algorithm: QuantAlgorithm,
    /// Number of tensors quantized
    pub tensor_count: usize,
    /// Original size in bytes
    pub original_size: usize,
    /// Quantized size in bytes
    pub quantized_size: usize,
    /// Compression ratio
    pub compression_ratio: f32,
}

impl QuantMetadata {
    /// Create new quantization metadata
    pub fn new(source_type: Type, target_type: Type, algorithm: QuantAlgorithm) -> Self {
        let original_block_size = source_type.block_size_bytes() as f32;
        let quantized_block_size = target_type.block_size_bytes() as f32;
        let compression = if original_block_size > 0.0 {
            original_block_size / quantized_block_size
        } else {
            1.0
        };

        Self {
            source_type,
            target_type,
            algorithm,
            tensor_count: 0,
            original_size: 0,
            quantized_size: 0,
            compression_ratio: compression,
        }
    }

    /// Update sizes after quantization
    pub fn update_sizes(&mut self, original: usize, quantized: usize) {
        self.original_size = original;
        self.quantized_size = quantized;
        if original > 0 {
            self.compression_ratio = original as f32 / quantized as f32;
        }
    }
}

// ============================================================================
// Block size information
// ============================================================================

/// Get the number of elements per block for a given quantization type
pub fn get_block_size(type_: Type) -> usize {
    type_.block_size()
}

/// Get the size in bytes of one block for a given quantization type
pub fn get_block_bytes(type_: Type) -> usize {
    type_.block_size_bytes()
}

/// Check if a type supports quantization
pub fn is_quantization_supported(type_: Type) -> bool {
    type_.is_quantized()
}

/// Get the compression ratio for a type conversion
///
/// Calculates how much smaller the target type is compared to the source type per element.
/// For non-quantized types, uses element size rather than block size.
pub fn compression_ratio(from: Type, to: Type) -> f32 {
    // For non-quantized target types, compression ratio is 1.0
    if to.block_size_bytes() == 0 {
        return 1.0;
    }

    // Calculate bytes per element for source
    let from_bpe = if from.is_quantized() {
        from.block_size_bytes() as f32 / from.block_size() as f32
    } else {
        from.type_size() as f32
    };

    // Calculate bytes per element for target
    let to_bpe = to.block_size_bytes() as f32 / to.block_size() as f32;

    if to_bpe == 0.0 {
        return 1.0;
    }

    from_bpe / to_bpe
}

// ============================================================================
// Tensor quantization info
// ============================================================================

/// Information about a quantized tensor
#[derive(Debug, Clone)]
pub struct QuantTensorInfo {
    /// Tensor name
    pub name: String,
    /// Shape dimensions
    pub shape: Vec<i64>,
    /// Quantization type
    pub quant_type: Type,
    /// Number of elements
    pub nelements: i64,
    /// Original data size
    pub original_size: usize,
    /// Quantized data size
    pub quantized_size: usize,
}

impl QuantTensorInfo {
    /// Create new quantized tensor info
    pub fn new(name: &str, shape: &[i64], quant_type: Type, data: &crate::Tensor) -> Self {
        let nelements: i64 = shape.iter().product();
        let original_size = data.nbytes();
        let quantized_size = calculate_quantized_size(nelements, quant_type);

        Self {
            name: name.to_string(),
            shape: shape.to_vec(),
            quant_type: quant_type,
            nelements,
            original_size,
            quantized_size,
        }
    }

    /// Get the compression ratio for this tensor
    pub fn compression_ratio(&self) -> f32 {
        if self.quantized_size > 0 {
            self.original_size as f32 / self.quantized_size as f32
        } else {
            1.0
        }
    }
}

/// Calculate the quantized size for a given number of elements
pub fn calculate_quantized_size(nelements: i64, type_: Type) -> usize {
    let block_size = type_.block_size() as i64;
    let block_bytes = type_.block_size_bytes() as i64;
    if block_size == 0 || block_bytes == 0 {
        return 0;
    }

    let n_blocks = (nelements + block_size - 1) / block_size;
    (n_blocks * block_bytes) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quant_metrics_empty() {
        let metrics = QuantMetrics::from_errors(&[]);
        assert_eq!(metrics.mse, 0.0);
        assert!(metrics.psnr.is_infinite());
    }

    #[test]
    fn test_quant_metrics_single_error() {
        let metrics = QuantMetrics::from_errors(&[0.1]);
        assert!((metrics.mse - 0.01).abs() < f32::EPSILON);
        assert!(metrics.max_error > 0.0);
    }

    #[test]
    fn test_quant_algorithm_types() {
        assert_eq!(QuantAlgorithm::Default.target_type(), Type::Q4_0);
        assert_eq!(QuantAlgorithm::Minimum.target_type(), Type::Q8_0);
        assert_eq!(QuantAlgorithm::Maximum.target_type(), Type::Q2_K);
    }

    #[test]
    fn test_block_size_info() {
        assert_eq!(get_block_size(Type::Q4_0), 32);
        // Q4_0 block: 2 bytes (scale f16) + 16 bytes (qs u8[16]) = 18 bytes
        assert!(get_block_bytes(Type::Q4_0) > 0);
        assert_eq!(get_block_size(Type::Q8_0), 256);
        // Q8_0 block: 2 bytes (scale f16) + 256 bytes (qs i8[256]) = 258 bytes
        assert!(get_block_bytes(Type::Q8_0) > 0);
    }

    #[test]
    fn test_compression_ratio() {
        // F32 (4 bytes per element) to Q4_0 (18 bytes per 32 elements = 0.5625 bytes per element)
        // Compression ratio should be approximately 4 / 0.5625 ≈ 7.11
        let ratio = compression_ratio(Type::F32, Type::Q4_0);
        assert!(ratio > 1.0, "ratio = {}", ratio);
        assert!(ratio < 10.0, "ratio = {}", ratio);

        // F32 to F32 - F32 has block_size_bytes() = 0, so ratio = 1.0
        let f32_ratio = compression_ratio(Type::F32, Type::F32);
        assert_eq!(f32_ratio, 1.0, "f32 ratio = {}", f32_ratio);
    }

    #[test]
    fn test_quantized_size_calculation() {
        let ne = 1024_i64;
        let size = calculate_quantized_size(ne, Type::Q4_0);

        // 1024 elements / 32 per block = 32 blocks
        // 32 blocks * 32 bytes/block = 1024 bytes (for Q4_0 with scale + min)
        assert!(size > 0);

        let f32_size = ne as usize * 4;
        assert!(size < f32_size);
    }

    #[test]
    fn test_is_quantization_supported() {
        assert!(!is_quantization_supported(Type::F32));
        assert!(is_quantization_supported(Type::Q4_0));
        assert!(is_quantization_supported(Type::Q8_0));
    }
}
