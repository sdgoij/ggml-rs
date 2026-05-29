//! Tensor trait analysis and optimization hints
//!
//! This module provides comprehensive tensor trait analysis capabilities,
//! including detection of optimization opportunities based on tensor properties
//! such as contiguity, alignment, shape characteristics, and memory layout.

use crate::tensor::Tensor;
use crate::types::*;

// ============================================================================
// Alignment traits
// ============================================================================

/// Alignment requirements for different data types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Alignment {
    /// 1-byte alignment (no special requirements)
    Byte = 1,
    /// 2-byte alignment
    TwoByte = 2,
    /// 4-byte alignment
    FourByte = 4,
    /// 8-byte alignment
    EightByte = 8,
    /// 16-byte alignment (SIMD standard)
    Simd16 = 16,
    /// 32-byte alignment (AVX2/NEON)
    ThirtyTwoByte = 32,
    /// 64-byte alignment (AVX-512/AMX)
    SixtyFourByte = 64,
}

impl Alignment {
    /// Get the alignment requirement for a given type
    pub fn for_type(t: Type) -> Self {
        match t {
            // Integer types
            Type::I8
            | Type::Q4_0
            | Type::Q4_1
            | Type::Q5_0
            | Type::Q5_1
            | Type::Q8_0
            | Type::Q8_1
            | Type::I16
            | Type::I32
            | Type::I64
            | Type::Q1_0 => Alignment::FourByte,

            // Quantized K-types (larger blocks)
            Type::Q2_K | Type::Q3_K | Type::Q4_K | Type::Q5_K | Type::Q6_K | Type::Q8_K => {
                Alignment::EightByte
            }

            // Intelligent quantization types
            Type::IQ2XXS
            | Type::IQ2XS
            | Type::IQ2S
            | Type::IQ1S
            | Type::IQ3XXS
            | Type::IQ3S
            | Type::IQ4NL
            | Type::IQ4XS
            | Type::IQ1M => Alignment::EightByte,

            // Tensor quantization types
            Type::TQ1_0 | Type::TQ2_0 => Alignment::FourByte,

            // Mixed precision types
            Type::MXFP4 | Type::NVFP4 => Alignment::FourByte,

            // Floating point types
            Type::F32 => Alignment::Simd16,
            Type::F16 => Alignment::TwoByte,
            Type::BF16 => Alignment::TwoByte,
            Type::F64 => Alignment::EightByte,
        }
    }

    /// Get the alignment in bytes as a usize
    pub fn bytes(&self) -> usize {
        match self {
            Alignment::Byte => 1,
            Alignment::TwoByte => 2,
            Alignment::FourByte => 4,
            Alignment::EightByte => 8,
            Alignment::Simd16 => 16,
            Alignment::ThirtyTwoByte => 32,
            Alignment::SixtyFourByte => 64,
        }
    }
}

// ============================================================================
// Contiguity analysis
// ============================================================================

/// Detailed contiguity analysis for a tensor
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContiguityAnalysis {
    /// Whether the tensor is fully contiguous
    pub is_contiguous: bool,
    /// Whether elements are contiguous in dimension 0 (rows)
    pub is_contiguous_rows: bool,
    /// Whether elements are contiguous in dimension >= 1
    pub is_contiguous_dim1: bool,
    /// Whether elements are contiguous in dimension >= 2
    pub is_contiguous_dim2: bool,
    /// Whether the tensor is contiguously allocated
    pub is_contiguously_allocated: bool,
    /// Number of dimensions
    pub n_dims: usize,
}

impl ContiguityAnalysis {
    /// Analyze contiguity for a tensor
    pub fn analyze(tensor: &Tensor) -> Self {
        ContiguityAnalysis {
            is_contiguous: tensor.is_contiguous(),
            is_contiguous_rows: tensor.is_contiguous_rows(),
            is_contiguous_dim1: tensor.is_contiguous_1(),
            is_contiguous_dim2: tensor.is_contiguous_2(),
            is_contiguously_allocated: tensor.is_contiguously_allocated(),
            n_dims: tensor.n_dims(),
        }
    }

    /// Check if tensor has optimal memory layout for SIMD operations
    pub fn is_simd_optimal(&self) -> bool {
        self.is_contiguous && self.n_dims >= 2
    }

    /// Check if tensor can be processed without broadcasting
    pub fn is_no_broadcast(&self) -> bool {
        self.is_contiguous || self.n_dims <= 1
    }
}

// ============================================================================
// Shape traits
// ============================================================================

/// Shape characteristics that affect optimization
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeTraits {
    /// Whether the tensor is a scalar
    pub is_scalar: bool,
    /// Whether the tensor is a vector
    pub is_vector: bool,
    /// Whether the tensor is a matrix
    pub is_matrix: bool,
    /// Whether the tensor is 3D
    pub is_3d: bool,
    /// Whether the tensor has square dimensions
    pub is_square: bool,
    /// Whether dimensions are powers of 2 (useful for hashing, attention)
    pub dimensions_power_of_2: bool,
    /// Largest dimension size
    pub max_dim: i64,
    /// Smallest non-1 dimension size
    pub min_nonone_dim: i64,
}

impl ShapeTraits {
    /// Analyze shape characteristics for a tensor
    pub fn analyze(tensor: &Tensor) -> Self {
        let n_dims = tensor.n_dims();
        let ne = &tensor.ne;

        // Check if all non-zero dimensions are powers of 2
        let dimensions_power_of_2 = if n_dims == 0 {
            true
        } else {
            (0..n_dims)
                .filter(|&i| ne[i] > 0)
                .all(|i| ne[i] > 0 && (ne[i] & (ne[i] - 1) == 0))
        };

        // Find max and min non-1 dimensions
        let non_1_dims: Vec<i64> = (0..n_dims).filter(|&i| ne[i] > 1).map(|i| ne[i]).collect();

        let max_dim = non_1_dims.iter().copied().max().unwrap_or(1);
        let min_nonone_dim = non_1_dims.iter().copied().min().unwrap_or(1);

        // Check if tensor is square (last two non-zero dimensions are equal)
        let is_square = if n_dims >= 2 {
            let last = n_dims - 1;
            let second_last = n_dims - 2;
            // Use the actual dimensions that are set (non-zero)
            if ne[last] > 0 && ne[second_last] > 0 {
                ne[second_last] == ne[last]
            } else {
                false
            }
        } else {
            false
        };

        ShapeTraits {
            is_scalar: tensor.is_scalar(),
            is_vector: tensor.is_vector(),
            is_matrix: tensor.is_matrix(),
            is_3d: tensor.is_3d(),
            is_square,
            dimensions_power_of_2,
            max_dim,
            min_nonone_dim,
        }
    }

    /// Check if tensor shape is suitable for vectorized operations
    pub fn is_vectorizable(&self) -> bool {
        !self.is_scalar && (self.is_vector || self.is_matrix || self.is_3d)
    }

    /// Check if tensor could benefit from matrix multiplication
    pub fn is_matmul_suitable(&self) -> bool {
        self.is_matrix || (self.is_3d && self.max_dim >= 16)
    }
}

// ============================================================================
// Data type traits
// ============================================================================

/// Data type characteristics for optimization
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataTypeTraits {
    /// Whether the type is floating point
    pub is_floating_point: bool,
    /// Whether the type is quantized
    pub is_quantized: bool,
    /// Whether the type is integer
    pub is_integer: bool,
    /// Whether the type is half-precision
    pub is_half_precision: bool,
    /// Whether the type is bfloat16
    pub is_bf16: bool,
    /// Block size for quantized types
    pub block_size: usize,
    /// Size in bytes per element (for quantized, per block)
    pub element_size: usize,
}

impl DataTypeTraits {
    /// Analyze data type characteristics
    pub fn analyze(t: Type) -> Self {
        let is_quantized = t.is_quantized();
        let block_size = t.block_size();

        DataTypeTraits {
            is_floating_point: matches!(t, Type::F32 | Type::F16 | Type::BF16 | Type::F64),
            is_quantized,
            is_integer: matches!(t, Type::I8 | Type::I16 | Type::I32 | Type::I64),
            is_half_precision: matches!(t, Type::F16 | Type::BF16),
            is_bf16: t == Type::BF16,
            block_size: if is_quantized { block_size } else { 1 },
            element_size: t.type_size(),
        }
    }

    /// Check if type is suitable for SIMD operations
    pub fn is_simd_capable(&self) -> bool {
        self.is_floating_point || self.is_integer
    }

    /// Check if quantized type has efficient block size
    pub fn has_efficient_block_size(&self) -> bool {
        if !self.is_quantized {
            return true;
        }
        // Block sizes that are powers of 2 or multiples of 32 are more efficient
        self.block_size > 0
            && (self.block_size & (self.block_size - 1) == 0 || self.block_size.is_multiple_of(32))
    }
}

// ============================================================================
// Operation hints
// ============================================================================

/// Optimization hints based on tensor analysis
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptimizationHints {
    /// Hint for the operation
    pub hint: Hint,
    /// Precision preference
    pub precision: Prec,
    /// Whether to use SIMD optimization
    pub use_simd: bool,
    /// Whether to use parallel execution
    pub use_parallel: bool,
    /// Whether tensor should be contiguous
    pub make_contiguous: bool,
    /// Whether tensor is suitable for in-place operations
    pub in_place_capable: bool,
}

impl OptimizationHints {
    /// Generate optimization hints for a tensor
    pub fn for_tensor(tensor: &Tensor) -> Self {
        let contiguity = ContiguityAnalysis::analyze(tensor);
        let shape = ShapeTraits::analyze(tensor);
        let data_traits = DataTypeTraits::analyze(tensor.type_);

        // Determine if SIMD should be used
        let use_simd = data_traits.is_simd_capable() && contiguity.is_simd_optimal();

        // Determine if parallel execution is beneficial
        let use_parallel = shape.max_dim > 1024 && data_traits.is_floating_point;

        // Determine if tensor should be made contiguous
        let make_contiguous = !contiguity.is_contiguous && !tensor.is_empty();

        // Determine if in-place operations are possible
        let in_place_capable = contiguity.is_contiguous && !tensor.is_empty();

        // Determine precision based on data type
        let precision = if data_traits.is_half_precision {
            Prec::F32 // Upcast to F32 for intermediate calculations
        } else {
            Prec::Default
        };

        // Determine hint based on tensor properties
        let hint = Self::determine_hint(tensor);

        OptimizationHints {
            hint,
            precision,
            use_simd,
            use_parallel,
            make_contiguous,
            in_place_capable,
        }
    }

    /// Determine operation hint based on tensor characteristics
    fn determine_hint(tensor: &Tensor) -> Hint {
        // Check if first source tensor is Hadamard-product-like
        // (element-wise operations benefit from contiguous layout)
        if tensor.is_contiguous() && tensor.n_dims() >= 2 {
            // Check if dimensions are compatible for element-wise operations
            let ne = &tensor.ne;
            let n_dims = tensor.n_dims();

            // Hadamard product often has specific shape patterns
            if n_dims == 2 && (ne[0] == ne[1] || ne[0] <= 128 || ne[1] <= 128) {
                return Hint::Src0IsHadamard;
            }
        }

        Hint::None
    }
}

// ============================================================================
// Tensor trait detector
// ============================================================================

/// Comprehensive tensor trait analysis
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorTraits {
    /// Alignment requirements
    pub alignment: Alignment,
    /// Contiguity analysis
    pub contiguity: ContiguityAnalysis,
    /// Shape characteristics
    pub shape: ShapeTraits,
    /// Data type characteristics
    pub data_type: DataTypeTraits,
    /// Optimization hints
    pub hints: OptimizationHints,
}

impl TensorTraits {
    /// Perform comprehensive trait analysis on a tensor
    pub fn analyze(tensor: &Tensor) -> Self {
        TensorTraits {
            alignment: Alignment::for_type(tensor.type_),
            contiguity: ContiguityAnalysis::analyze(tensor),
            shape: ShapeTraits::analyze(tensor),
            data_type: DataTypeTraits::analyze(tensor.type_),
            hints: OptimizationHints::for_tensor(tensor),
        }
    }

    /// Check if tensor is optimized for memory bandwidth
    pub fn is_bandwidth_optimized(&self) -> bool {
        self.contiguity.is_contiguous
            && self.data_type.is_floating_point
            && self.alignment.bytes() >= 16
    }

    /// Check if tensor is optimized for compute throughput
    pub fn is_compute_optimized(&self) -> bool {
        self.contiguity.is_simd_optimal()
            && self.data_type.is_simd_capable()
            && self.shape.dimensions_power_of_2
    }

    /// Check if tensor can be processed with minimal overhead
    pub fn is_low_overhead(&self) -> bool {
        self.shape.is_scalar
            || (self.shape.is_vector && self.shape.max_dim < 64)
            || self.contiguity.is_contiguously_allocated
    }

    /// Generate a summary string for debugging
    pub fn summary(&self) -> String {
        format!(
            "TensorTraits {{ \n  alignment: {:?}, \n  contiguity: contiguous={}, rows={}, alloc={}, \n  \n             shape: dims={}, scalar={}, vector={}, matrix={}, \n  \n             data_type: {:?}, quantized={}, \n  \n             hints: simd={}, parallel={}, contiguous={}, in_place={} \n}}",
            self.alignment,
            self.contiguity.is_contiguous,
            self.contiguity.is_contiguous_rows,
            self.contiguity.is_contiguously_allocated,
            self.shape.max_dim,
            self.shape.is_scalar,
            self.shape.is_vector,
            self.shape.is_matrix,
            self.data_type,
            self.data_type.is_quantized,
            self.hints.use_simd,
            self.hints.use_parallel,
            self.hints.make_contiguous,
            self.hints.in_place_capable,
        )
    }
}

// ============================================================================
// Batch tensor analysis
// ============================================================================

/// Analyze multiple tensors for batch optimization
pub struct BatchAnalysis {
    /// Number of tensors analyzed
    pub tensor_count: usize,
    /// Tensors suitable for SIMD
    pub simd_count: usize,
    /// Tensors suitable for parallelization
    pub parallel_count: usize,
    /// Tensors needing contiguity fix
    pub non_contiguous_count: usize,
    /// Quantized tensor count
    pub quantized_count: usize,
    /// Total elements across all tensors
    pub total_elements: i64,
}

impl BatchAnalysis {
    /// Analyze a collection of tensors
    pub fn analyze_tensors(tensors: &[&Tensor]) -> Self {
        let mut result = BatchAnalysis {
            tensor_count: tensors.len(),
            simd_count: 0,
            parallel_count: 0,
            non_contiguous_count: 0,
            quantized_count: 0,
            total_elements: 0,
        };

        for tensor in tensors {
            let traits = TensorTraits::analyze(tensor);

            if traits.hints.use_simd {
                result.simd_count += 1;
            }

            if traits.hints.use_parallel {
                result.parallel_count += 1;
            }

            if !traits.contiguity.is_contiguous {
                result.non_contiguous_count += 1;
            }

            if traits.data_type.is_quantized {
                result.quantized_count += 1;
            }

            result.total_elements += tensor.nelements();
        }

        result
    }

    /// Get recommendations for batch processing
    pub fn recommendations(&self) -> Vec<String> {
        let mut recs = Vec::new();

        if self.non_contiguous_count > self.tensor_count / 2 {
            recs.push("Majority of tensors are non-contiguous. Consider making them contiguous before batch processing.".to_string());
        }

        if self.quantized_count > 0 && self.simd_count > 0 {
            recs.push("Mixed quantized and floating-point tensors. Use appropriate kernels for each type.".to_string());
        }

        if self.total_elements > 1_000_000 && self.parallel_count > 0 {
            recs.push(
                "Large tensor batch with parallel candidates. Use multi-threaded execution."
                    .to_string(),
            );
        }

        if self.simd_count == self.tensor_count && self.tensor_count > 0 {
            recs.push(
                "All tensors are SIMD-capable. Consider vectorized batch operations.".to_string(),
            );
        }

        recs
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_tensor(type_: Type, ne: [i64; 4]) -> Tensor {
        Tensor::new(type_, &ne)
    }

    #[test]
    fn test_alignment_for_types() {
        assert_eq!(Alignment::for_type(Type::F32), Alignment::Simd16);
        assert_eq!(Alignment::for_type(Type::F16), Alignment::TwoByte);
        assert_eq!(Alignment::for_type(Type::F64), Alignment::EightByte);
        assert_eq!(Alignment::for_type(Type::I32), Alignment::FourByte);
        assert_eq!(Alignment::for_type(Type::Q4_0), Alignment::FourByte);
        assert_eq!(Alignment::for_type(Type::Q8_K), Alignment::EightByte);
    }

    #[test]
    fn test_contiguity_analysis() {
        let contiguous = create_test_tensor(Type::F32, [128, 128, 0, 0]);
        let analysis = ContiguityAnalysis::analyze(&contiguous);

        assert!(analysis.is_contiguous);
        assert!(analysis.is_contiguous_rows);
        assert!(analysis.is_contiguous_dim1);
        assert!(analysis.is_contiguous_dim2);
        assert!(analysis.is_contiguously_allocated);
        assert!(analysis.is_simd_optimal());
    }

    #[test]
    fn test_shape_traits() {
        let scalar = create_test_tensor(Type::F32, [1, 0, 0, 0]);
        let vector = create_test_tensor(Type::F32, [128, 0, 0, 0]);
        let matrix = create_test_tensor(Type::F32, [128, 128, 0, 0]);

        let scalar_traits = ShapeTraits::analyze(&scalar);
        let vector_traits = ShapeTraits::analyze(&vector);
        let matrix_traits = ShapeTraits::analyze(&matrix);

        assert!(scalar_traits.is_scalar, "Expected scalar to be scalar");
        assert!(vector_traits.is_vector, "Expected vector to be vector");
        assert!(matrix_traits.is_matrix, "Expected matrix to be matrix");
        assert!(
            matrix_traits.is_square,
            "Expected matrix [128,128] to be square, is_square={}",
            matrix_traits.is_square
        );

        let square = create_test_tensor(Type::F32, [128, 128, 0, 0]);
        let square_traits = ShapeTraits::analyze(&square);
        // Verify it's detected as square
        assert!(square_traits.is_square, "Expected [128,128] to be square");
    }

    #[test]
    fn test_data_type_traits() {
        let f32_traits = DataTypeTraits::analyze(Type::F32);
        assert!(f32_traits.is_floating_point);
        assert!(!f32_traits.is_quantized);
        assert!(f32_traits.is_simd_capable());

        let q4_0_traits = DataTypeTraits::analyze(Type::Q4_0);
        assert!(!q4_0_traits.is_floating_point);
        assert!(q4_0_traits.is_quantized);
        assert!(q4_0_traits.has_efficient_block_size());
    }

    #[test]
    fn test_optimization_hints() {
        let tensor = create_test_tensor(Type::F32, [256, 256, 0, 0]);
        let hints = OptimizationHints::for_tensor(&tensor);

        assert!(hints.use_simd);
        assert!(!hints.use_parallel); // 256*256 = 65536, below threshold
        assert!(!hints.make_contiguous);
        assert!(hints.in_place_capable);
    }

    #[test]
    fn test_tensor_traits_comprehensive() {
        let tensor = create_test_tensor(Type::F32, [512, 512, 0, 0]);
        let traits = TensorTraits::analyze(&tensor);

        assert!(traits.contiguity.is_contiguous);
        assert!(traits.shape.is_matrix);
        assert!(traits.data_type.is_floating_point);
        assert!(traits.is_bandwidth_optimized());
        assert!(traits.is_compute_optimized());
    }

    #[test]
    fn test_batch_analysis() {
        let t1 = create_test_tensor(Type::F32, [256, 256, 0, 0]);
        let t2 = create_test_tensor(Type::Q4_0, [512, 128, 0, 0]);
        let t3 = create_test_tensor(Type::F32, [1024, 1024, 0, 0]);

        let tensors = vec![&t1, &t2, &t3];
        let analysis = BatchAnalysis::analyze_tensors(&tensors);

        assert_eq!(analysis.tensor_count, 3);
        assert_eq!(analysis.quantized_count, 1);
        assert_eq!(analysis.total_elements, 256 * 256 + 512 * 128 + 1024 * 1024);

        let recs = analysis.recommendations();
        assert!(!recs.is_empty());
    }

    #[test]
    fn test_power_of_two_detection() {
        let pow2 = create_test_tensor(Type::F32, [256, 512, 1024, 0]);
        assert!(ShapeTraits::analyze(&pow2).dimensions_power_of_2);

        let not_pow2 = create_test_tensor(Type::F32, [128, 100, 512, 0]);
        assert!(!ShapeTraits::analyze(&not_pow2).dimensions_power_of_2);
    }

    #[test]
    fn test_square_detection() {
        let square = create_test_tensor(Type::F32, [128, 128, 0, 0]);
        assert!(ShapeTraits::analyze(&square).is_square);

        let rectangular = create_test_tensor(Type::F32, [128, 256, 0, 0]);
        assert!(!ShapeTraits::analyze(&rectangular).is_square);
    }
}
