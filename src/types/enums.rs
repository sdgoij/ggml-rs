//! Enumerations for ggml types, operations, and related functionality

use bitflags::bitflags;

// ============================================================================
// Tensor types (ggml_type)
// ============================================================================

/// Tensor data types, matching the ggml_type enum
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Type {
    /// 32-bit floating point
    F32 = 0,
    /// 16-bit floating point
    F16 = 1,
    /// Quanted 4-bit (type 0)
    Q4_0 = 2,
    /// Quanted 4-bit (type 1)
    Q4_1 = 3,
    /// Quanted 5-bit (type 0)
    Q5_0 = 6,
    /// Quanted 5-bit (type 1)
    Q5_1 = 7,
    /// Quanted 8-bit (type 0)
    Q8_0 = 8,
    /// Quanted 8-bit (type 1)
    Q8_1 = 9,
    /// K-quants Q2_K
    Q2_K = 10,
    /// K-quants Q3_K
    Q3_K = 11,
    /// K-quants Q4_K
    Q4_K = 12,
    /// K-quants Q5_K
    Q5_K = 13,
    /// K-quants Q6_K
    Q6_K = 14,
    /// K-quants Q8_K
    Q8_K = 15,
    /// IQ2_XXS
    IQ2XXS = 16,
    /// IQ2_XS
    IQ2XS = 17,
    /// IQ3_XXS
    IQ3XXS = 18,
    /// IQ1_S
    IQ1S = 19,
    /// IQ4_NL
    IQ4NL = 20,
    /// IQ3_S
    IQ3S = 21,
    /// IQ2_S
    IQ2S = 22,
    /// IQ4_XS
    IQ4XS = 23,
    /// 8-bit integer
    I8 = 24,
    /// 16-bit integer
    I16 = 25,
    /// 32-bit integer
    I32 = 26,
    /// 64-bit integer
    I64 = 27,
    /// 64-bit floating point
    F64 = 28,
    /// IQ1_M
    IQ1M = 29,
    /// Bfloat16
    BF16 = 30,
    /// TQ1_0
    TQ1_0 = 34,
    /// TQ2_0
    TQ2_0 = 35,
    /// MXFP4
    MXFP4 = 39,
    /// NVFP4
    NVFP4 = 40,
    /// Q1_0
    Q1_0 = 41,
}

impl Type {
    /// Number of elements per block for this type (quantized types)
    pub fn block_size(self) -> usize {
        match self {
            Type::F32 => 1,
            Type::F16 => 1,
            Type::BF16 => 1,
            Type::I8 | Type::I16 | Type::I32 | Type::I64 => 1,
            Type::F64 => 1,
            // Q4_0, Q4_1, Q5_0, Q5_1: 32 values per block
            Type::Q4_0
            | Type::Q4_1
            | Type::Q5_0
            | Type::Q5_1
            | Type::IQ4NL
            | Type::IQ4XS
            | Type::Q1_0 => 32,
            // K-quants and others: 256 values per block
            Type::Q2_K
            | Type::Q3_K
            | Type::Q4_K
            | Type::Q5_K
            | Type::Q6_K
            | Type::Q8_K
            | Type::Q8_0
            | Type::Q8_1
            | Type::IQ2XXS
            | Type::IQ2XS
            | Type::IQ3XXS
            | Type::IQ1S
            | Type::IQ3S
            | Type::IQ2S
            | Type::IQ1M
            | Type::TQ1_0
            | Type::TQ2_0
            | Type::MXFP4
            | Type::NVFP4 => 256,
        }
    }

    /// Size in bytes for a single block of this type
    pub fn block_size_bytes(self) -> usize {
        match self {
            Type::Q4_0 => 18, // 32*1/2 + header
            Type::Q4_1 => 20, // 32*1/2 + min+delta
            Type::Q5_0 => 22,
            Type::Q5_1 => 24,
            Type::Q8_0 => 258,
            Type::Q8_1 => 36,
            Type::Q2_K => 32,
            Type::Q3_K => 80,
            Type::Q4_K => 32,
            Type::Q5_K => 96,
            Type::Q6_K => 112,
            Type::Q8_K => 144,
            Type::IQ2XXS => 68,
            Type::IQ2XS => 68,
            Type::IQ3XXS => 24,
            Type::IQ1S => 24,
            Type::IQ3S => 26,
            Type::IQ2S => 32,
            Type::IQ4NL => 34,
            Type::IQ4XS => 42,
            Type::IQ1M => 38,
            Type::TQ1_0 => 18,
            Type::TQ2_0 => 18,
            Type::MXFP4 => 34,
            Type::NVFP4 => 34,
            Type::Q1_0 => 18,
            _ => 0, // Not quantized
        }
    }

    /// Size in bytes for a single element
    pub fn type_size(self) -> usize {
        match self {
            Type::F32 => 4,
            Type::F16 => 2,
            Type::BF16 => 2,
            Type::I8 => 1,
            Type::I16 => 2,
            Type::I32 => 4,
            Type::I64 => 8,
            Type::F64 => 8,
            _ => self.block_size_bytes(), // Quantized types
        }
    }

    /// Whether this type is quantized
    pub fn is_quantized(self) -> bool {
        matches!(
            self,
            Type::Q4_0
                | Type::Q4_1
                | Type::Q5_0
                | Type::Q5_1
                | Type::Q8_0
                | Type::Q8_1
                | Type::Q2_K
                | Type::Q3_K
                | Type::Q4_K
                | Type::Q5_K
                | Type::Q6_K
                | Type::Q8_K
                | Type::IQ2XXS
                | Type::IQ2XS
                | Type::IQ3XXS
                | Type::IQ1S
                | Type::IQ4NL
                | Type::IQ3S
                | Type::IQ2S
                | Type::IQ4XS
                | Type::IQ1M
                | Type::TQ1_0
                | Type::TQ2_0
                | Type::MXFP4
                | Type::NVFP4
                | Type::Q1_0
        )
    }

    /// Get the name of the type
    pub fn name(self) -> &'static str {
        match self {
            Type::F32 => "F32",
            Type::F16 => "F16",
            Type::Q4_0 => "Q4_0",
            Type::Q4_1 => "Q4_1",
            Type::Q5_0 => "Q5_0",
            Type::Q5_1 => "Q5_1",
            Type::Q8_0 => "Q8_0",
            Type::Q8_1 => "Q8_1",
            Type::Q2_K => "Q2_K",
            Type::Q3_K => "Q3_K",
            Type::Q4_K => "Q4_K",
            Type::Q5_K => "Q5_K",
            Type::Q6_K => "Q6_K",
            Type::Q8_K => "Q8_K",
            Type::IQ2XXS => "IQ2_XXS",
            Type::IQ2XS => "IQ2_XS",
            Type::IQ3XXS => "IQ3_XXS",
            Type::IQ1S => "IQ1_S",
            Type::IQ4NL => "IQ4_NL",
            Type::IQ3S => "IQ3_S",
            Type::IQ2S => "IQ2_S",
            Type::IQ4XS => "IQ4_XS",
            Type::I8 => "I8",
            Type::I16 => "I16",
            Type::I32 => "I32",
            Type::I64 => "I64",
            Type::F64 => "F64",
            Type::IQ1M => "IQ1_M",
            Type::BF16 => "BF16",
            Type::TQ1_0 => "TQ1_0",
            Type::TQ2_0 => "TQ2_0",
            Type::MXFP4 => "MXFP4",
            Type::NVFP4 => "NVFP4",
            Type::Q1_0 => "Q1_0",
        }
    }

    /// Convert from ggml_type integer (used in GGUF format)
    pub fn from_i32(v: i32) -> Option<Type> {
        match v {
            0 => Some(Type::F32),
            1 => Some(Type::F16),
            2 => Some(Type::Q4_0),
            3 => Some(Type::Q4_1),
            6 => Some(Type::Q5_0),
            7 => Some(Type::Q5_1),
            8 => Some(Type::Q8_0),
            9 => Some(Type::Q8_1),
            10 => Some(Type::Q2_K),
            11 => Some(Type::Q3_K),
            12 => Some(Type::Q4_K),
            13 => Some(Type::Q5_K),
            14 => Some(Type::Q6_K),
            15 => Some(Type::Q8_K),
            16 => Some(Type::IQ2XXS),
            17 => Some(Type::IQ2XS),
            18 => Some(Type::IQ3XXS),
            19 => Some(Type::IQ1S),
            20 => Some(Type::IQ4NL),
            21 => Some(Type::IQ3S),
            22 => Some(Type::IQ2S),
            23 => Some(Type::IQ4XS),
            24 => Some(Type::I8),
            25 => Some(Type::I16),
            26 => Some(Type::I32),
            27 => Some(Type::I64),
            28 => Some(Type::F64),
            29 => Some(Type::IQ1M),
            30 => Some(Type::BF16),
            34 => Some(Type::TQ1_0),
            35 => Some(Type::TQ2_0),
            39 => Some(Type::MXFP4),
            40 => Some(Type::NVFP4),
            41 => Some(Type::Q1_0),
            _ => None,
        }
    }
}

// ============================================================================
// Operations (ggml_op)
// ============================================================================

/// Tensor operations
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Op {
    /// No operation
    None = 0,
    /// Duplicate tensor
    Dup,
    /// Element-wise addition
    Add,
    /// Add with indirect indexing
    AddId,
    /// Add1 (broadcast)
    Add1,
    /// Accumulate
    Acc,
    /// Subtraction
    Sub,
    /// Element-wise multiplication
    Mul,
    /// Element-wise division
    Div,
    /// Square
    Sqr,
    /// Square root
    Sqrt,
    /// Natural logarithm
    Log,
    /// Sine
    Sin,
    /// Cosine
    Cos,
    /// Reciprocal (1/x)
    Recipro,
    /// Sum all elements
    Sum,
    /// Sum along rows
    SumRows,
    /// Sum along rows backward
    SumRowsBack,
    /// Cumulative sum
    Cumsum,
    /// Cumulative sum backward
    CumsumBack,
    /// Cumulative max
    Cummax,
    /// Cumulative max backward
    CummaxBack,
    /// Mean along rows
    Mean,
    /// Argmax along rows
    Argmax,
    /// Argmax backward
    ArgmaxBack,
    /// Count equal elements
    CountEqual,
    /// Repeat tensor
    Repeat,
    /// Repeat back
    RepeatBack,
    /// Concatenate tensors
    Concat,
    /// SiLU backward
    SiluBack,
    /// Normalize
    Norm,
    /// RMS normalize
    RMSNorm,
    /// RMS normalize backward
    RMSNormBack,
    /// Layer normalize
    LayerNorm,
    /// Layer normalize backward
    LayerNormBack,
    /// Group normalize
    GroupNorm,
    /// Group normalize backward
    GroupNormBack,
    /// L2 normalize
    L2Norm,
    /// L2 normalize backward
    L2NormBack,
    /// Matrix multiplication
    MulMat,
    /// Matrix multiplication backward
    MulMatBack,
    /// Indirect matrix multiplication
    MulMatId,
    /// Indirect matrix multiplication backward
    MulMatIdBack,
    /// Outer product
    OutProd,
    /// Scale
    Scale,
    /// Set
    Set,
    /// Copy
    Cpy,
    /// Contiguous
    Cont,
    /// Reshape
    Reshape,
    /// View
    View,
    /// Permute
    Permute,
    /// Transpose
    Transpose,
    /// Get rows
    GetRows,
    /// Get rows backward
    GetRowsBack,
    /// Set rows
    SetRows,
    /// Diagonal
    Diag,
    /// Diagonal mask inf
    DiagMaskInf,
    /// Diagonal mask zero
    DiagMaskZero,
    /// Softmax
    Softmax,
    /// Softmax backward
    SoftmaxBack,
    /// RoPE (Rotary Positional Embedding)
    RoPE,
    /// RoPE backward
    RoPEBack,
    /// Clamp
    Clamp,
    /// Transpose 1D convolution
    ConvTranspose1D,
    /// Image to column
    Im2Col,
    /// Image to column backward
    Im2ColBack,
    /// 3D image to column
    Im2Col3D,
    /// 2D convolution
    Conv2D,
    /// 3D convolution
    Conv3D,
    /// 2D depthwise convolution
    Conv2DDW,
    /// Transpose 2D convolution
    ConvTranspose2D,
    /// Conv transpose backward (input gradient)
    ConvTransposeBackwardInput,
    /// Conv transpose backward (kernel gradient)
    ConvTransposeBackwardKernel,
    /// Depthwise conv backward (input gradient)
    DepthwiseConvBackwardInput,
    /// Depthwise conv backward (kernel gradient)
    DepthwiseConvBackwardKernel,
    /// 1D pooling
    Pool1D,
    /// 1D pooling backward
    Pool1DBack,
    /// 2D pooling
    Pool2D,
    /// 2D pooling backward
    Pool2DBack,
    /// Upscale
    Upscale,
    /// Upscale backward
    UpscaleBack,
    /// Interpolate
    Interpolate,
    /// Interpolate backward
    InterpolateBack,
    /// Pad
    Pad,
    /// Reflect 1D pad
    PadReflect1D,
    /// Roll
    Roll,
    /// Arange
    Arange,
    /// Timestep embedding
    TimestepEmbedding,
    /// Argsort
    Argsort,
    /// Argsort backward
    ArgsortBack,
    /// Top K
    TopK,
    /// Top K backward
    TopKBack,
    /// Leaky ReLU
    LeakyRelu,
    /// Triangular solve
    Tri,
    /// Fill
    Fill,
    /// Flash attention external
    FlashAttnExt,
    /// Flash attention backward
    FlashAttnBack,
    /// SSM convolution
    SSMConv,
    /// SSM scan
    SSMScan,
    /// Window partition
    WinPart,
    /// Window unpartition
    WinUnpart,
    /// Get relative position
    GetRelPos,
    /// Add relative position
    AddRelPos,
    /// RWKV WKV6
    RWKWWKV6,
    /// Gated linear attention
    GatedLinearAttn,
    /// RWKV WKV7
    RWKWWKV7,
    /// Solve triangular
    SolveTri,
    /// Gated delta net
    GatedDeltaNet,
    /// Unary operation
    Unary,
    /// Custom map 1
    MapCustom1,
    /// Custom map 2
    MapCustom2,
    /// Custom map 3
    MapCustom3,
    /// Custom operation
    Custom,
    /// Cross entropy loss
    CrossEntropyLoss,
    /// Cross entropy loss backward
    CrossEntropyLossBack,
    /// Adam optimizer step
    OptStepAdamW,
    /// SGD optimizer step
    OptStepSGD,
    /// Gated linear unit
    GLU,
    /// Gated linear unit backward
    GLUBack,
    /// Multiply-add (c = a*b + c)
    MulAdd,
    /// SinCos
    SinCos,
    /// Fast Walsh-Hadamard Transform
    FWHT,
}

impl Op {
    /// Get the operation name
    pub fn name(self) -> &'static str {
        match self {
            Op::None => "none",
            Op::Dup => "dup",
            Op::Add => "add",
            Op::AddId => "add_id",
            Op::Add1 => "add1",
            Op::Acc => "acc",
            Op::Sub => "sub",
            Op::Mul => "mul",
            Op::Div => "div",
            Op::Sqr => "sqr",
            Op::Sqrt => "sqrt",
            Op::Log => "log",
            Op::Sin => "sin",
            Op::Cos => "cos",
            Op::Recipro => "recipro",
            Op::Sum => "sum",
            Op::SumRows => "sum_rows",
            Op::SumRowsBack => "sum_rows_back",
            Op::Cumsum => "cumsum",
            Op::CumsumBack => "cumsum_back",
            Op::Cummax => "cummax",
            Op::CummaxBack => "cummax_back",
            Op::Mean => "mean",
            Op::Argmax => "argmax",
            Op::ArgmaxBack => "argmax_back",
            Op::CountEqual => "count_equal",
            Op::Repeat => "repeat",
            Op::RepeatBack => "repeat_back",
            Op::Concat => "concat",
            Op::SiluBack => "silu_back",
            Op::Norm => "norm",
            Op::RMSNorm => "rms_norm",
            Op::RMSNormBack => "rms_norm_back",
            Op::LayerNorm => "layer_norm",
            Op::LayerNormBack => "layer_norm_back",
            Op::GroupNorm => "group_norm",
            Op::GroupNormBack => "group_norm_back",
            Op::L2Norm => "l2_norm",
            Op::L2NormBack => "l2_norm_back",
            Op::MulMat => "mul_mat",
            Op::MulMatBack => "mul_mat_back",
            Op::MulMatId => "mul_mat_id",
            Op::MulMatIdBack => "mul_mat_id_back",
            Op::OutProd => "out_prod",
            Op::Scale => "scale",
            Op::Set => "set",
            Op::Cpy => "cpy",
            Op::Cont => "cont",
            Op::Reshape => "reshape",
            Op::View => "view",
            Op::Permute => "permute",
            Op::Transpose => "transpose",
            Op::GetRows => "get_rows",
            Op::GetRowsBack => "get_rows_back",
            Op::SetRows => "set_rows",
            Op::Diag => "diag",
            Op::DiagMaskInf => "diag_mask_inf",
            Op::DiagMaskZero => "diag_mask_zero",
            Op::Softmax => "softmax",
            Op::SoftmaxBack => "softmax_back",
            Op::RoPE => "rope",
            Op::RoPEBack => "rope_back",
            Op::Clamp => "clamp",
            Op::ConvTranspose1D => "conv_transpose_1d",
            Op::Im2Col => "im2col",
            Op::Im2ColBack => "im2col_back",
            Op::Im2Col3D => "im2col_3d",
            Op::Conv2D => "conv_2d",
            Op::Conv3D => "conv_3d",
            Op::Conv2DDW => "conv_2d_dw",
            Op::ConvTranspose2D => "conv_transpose_2d",
            Op::ConvTransposeBackwardInput => "conv_transpose_backward_input",
            Op::ConvTransposeBackwardKernel => "conv_transpose_backward_kernel",
            Op::DepthwiseConvBackwardInput => "depthwise_conv_backward_input",
            Op::DepthwiseConvBackwardKernel => "depthwise_conv_backward_kernel",
            Op::Pool1D => "pool_1d",
            Op::Pool1DBack => "pool_1d_back",
            Op::Pool2D => "pool_2d",
            Op::Pool2DBack => "pool_2d_back",
            Op::Upscale => "upscale",
            Op::UpscaleBack => "upscale_back",
            Op::Interpolate => "interpolate",
            Op::InterpolateBack => "interpolate_back",
            Op::Pad => "pad",
            Op::PadReflect1D => "pad_reflect_1d",
            Op::Roll => "roll",
            Op::Arange => "arange",
            Op::TimestepEmbedding => "timestep_embedding",
            Op::Argsort => "argsort",
            Op::ArgsortBack => "argsort_back",
            Op::TopK => "top_k",
            Op::TopKBack => "top_k_back",
            Op::LeakyRelu => "leaky_relu",
            Op::Tri => "tri",
            Op::Fill => "fill",
            Op::FlashAttnExt => "flash_attn_ext",
            Op::FlashAttnBack => "flash_attn_back",
            Op::SSMConv => "ssm_conv",
            Op::SSMScan => "ssm_scan",
            Op::WinPart => "win_part",
            Op::WinUnpart => "win_unpart",
            Op::GetRelPos => "get_rel_pos",
            Op::AddRelPos => "add_rel_pos",
            Op::RWKWWKV6 => "rwkv_wkv6",
            Op::GatedLinearAttn => "gated_linear_attn",
            Op::RWKWWKV7 => "rwkv_wkv7",
            Op::SolveTri => "solve_tri",
            Op::GatedDeltaNet => "gated_delta_net",
            Op::Unary => "unary",
            Op::MapCustom1 => "map_custom1",
            Op::MapCustom2 => "map_custom2",
            Op::MapCustom3 => "map_custom3",
            Op::Custom => "custom",
            Op::CrossEntropyLoss => "cross_entropy_loss",
            Op::CrossEntropyLossBack => "cross_entropy_loss_back",
            Op::OptStepAdamW => "opt_step_adamw",
            Op::OptStepSGD => "opt_step_sgd",
            Op::GLU => "glu",
            Op::GLUBack => "glu_back",
            Op::MulAdd => "mul_add",
            Op::SinCos => "sincos",
            Op::FWHT => "fwht",
        }
    }

    /// Get the operation symbol
    pub fn symbol(self) -> &'static str {
        match self {
            Op::None => "∅",
            Op::Dup => "dup",
            Op::Add => "+",
            Op::AddId => "+id",
            Op::Add1 => "+1",
            Op::Acc => "acc",
            Op::Sub => "-",
            Op::Mul => "*",
            Op::Div => "/",
            Op::Sqr => "sq",
            Op::Sqrt => "√",
            Op::Log => "ln",
            Op::Sin => "sin",
            Op::Cos => "cos",
            Op::Recipro => "recip",
            Op::Sum => "∑",
            Op::SumRows => "∑r",
            Op::SumRowsBack => "∑r_b",
            Op::Cumsum => "cumsum",
            Op::CumsumBack => "cumsum_b",
            Op::Cummax => "cummax",
            Op::CummaxBack => "cummax_b",
            Op::Mean => "mean",
            Op::Argmax => "argmax",
            Op::ArgmaxBack => "argmax_b",
            Op::CountEqual => "count_eq",
            Op::Repeat => "rep",
            Op::RepeatBack => "rep_back",
            Op::Concat => "cat",
            Op::SiluBack => "silu_b",
            Op::Norm => "norm",
            Op::RMSNorm => "rms_norm",
            Op::RMSNormBack => "rms_norm_b",
            Op::LayerNorm => "layer_norm",
            Op::LayerNormBack => "layer_norm_b",
            Op::GroupNorm => "gn",
            Op::GroupNormBack => "gn_b",
            Op::L2Norm => "l2",
            Op::L2NormBack => "l2_b",
            Op::MulMat => "mm",
            Op::MulMatBack => "mm_b",
            Op::MulMatId => "mm_id",
            Op::MulMatIdBack => "mm_id_b",
            Op::OutProd => "outer",
            Op::Scale => "scale",
            Op::Set => "set",
            Op::Cpy => "cpy",
            Op::Cont => "cont",
            Op::Reshape => "reshape",
            Op::View => "view",
            Op::Permute => "permute",
            Op::Transpose => "transpose",
            Op::GetRows => "get_rows",
            Op::GetRowsBack => "get_rows_back",
            Op::SetRows => "set_rows",
            Op::Diag => "diag",
            Op::DiagMaskInf => "diag_mask_inf",
            Op::DiagMaskZero => "diag_mask_zero",
            Op::Softmax => "softmax",
            Op::SoftmaxBack => "softmax_back",
            Op::RoPE => "rope",
            Op::RoPEBack => "rope_back",
            Op::Clamp => "clamp",
            Op::ConvTranspose1D => "conv_transpose_1d",
            Op::Im2Col => "im2col",
            Op::Im2ColBack => "im2col_back",
            Op::Im2Col3D => "im2col3d",
            Op::Conv2D => "conv_2d",
            Op::Conv3D => "conv3d",
            Op::Conv2DDW => "conv2d_dw",
            Op::ConvTranspose2D => "convT2d",
            Op::ConvTransposeBackwardInput => "convT_b_i",
            Op::ConvTransposeBackwardKernel => "convT_b_k",
            Op::DepthwiseConvBackwardInput => "dw_b_i",
            Op::DepthwiseConvBackwardKernel => "dw_b_k",
            Op::Pool1D => "pool_1d",
            Op::Pool1DBack => "pool_1d_b",
            Op::Pool2D => "pool2d",
            Op::Pool2DBack => "pool2d_b",
            Op::Upscale => "upscale",
            Op::UpscaleBack => "upscale_b",
            Op::Interpolate => "interpolate",
            Op::InterpolateBack => "interpolate_b",
            Op::Pad => "pad",
            Op::PadReflect1D => "pad_r1d",
            Op::Roll => "roll",
            Op::Arange => "arange",
            Op::TimestepEmbedding => "timestep_emb",
            Op::Argsort => "argsort",
            Op::ArgsortBack => "argsort_b",
            Op::TopK => "topk",
            Op::TopKBack => "topk_b",
            Op::LeakyRelu => "leaky_relu",
            Op::Tri => "tri",
            Op::Fill => "fill",
            Op::FlashAttnExt => "flash_attn",
            Op::FlashAttnBack => "flash_attn_b",
            Op::SSMConv => "ssm_conv",
            Op::SSMScan => "ssm_scan",
            Op::WinPart => "win_part",
            Op::WinUnpart => "win_unpart",
            Op::GetRelPos => "get_rel_pos",
            Op::AddRelPos => "add_rel_pos",
            Op::RWKWWKV6 => "rwkv6",
            Op::GatedLinearAttn => "gl_a",
            Op::RWKWWKV7 => "rwkv7",
            Op::SolveTri => "solve_tri",
            Op::GatedDeltaNet => "gated_delta",
            Op::Unary => "unary",
            Op::MapCustom1 => "map1",
            Op::MapCustom2 => "map2",
            Op::MapCustom3 => "map3",
            Op::Custom => "custom",
            Op::CrossEntropyLoss => "ce_loss",
            Op::CrossEntropyLossBack => "ce_loss_b",
            Op::OptStepAdamW => "adamw",
            Op::OptStepSGD => "sgd",
            Op::GLU => "glu",
            Op::GLUBack => "glu_b",
            Op::MulAdd => "mul_add",
            Op::SinCos => "sincos",
            Op::FWHT => "fwht",
        }
    }
}

// ============================================================================
// Unary operations
// ============================================================================

/// Unary operations for the Unary op type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum UnaryOp {
    Absolute,
    Sign,
    Negate,
    Step,
    Tanh,
    ELU,
    ReLU,
    Sigmoid,
    GELU,
    GELUQuick,
    SiLU,
    HardSwish,
    HardSigmoid,
    Exp,
    ExpM1,
    Softplus,
    GELUERF,
    XIELU,
    Floor,
    Ceil,
    Round,
    Trunc,
    Reciprocal,
}

impl UnaryOp {
    pub fn name(self) -> &'static str {
        match self {
            UnaryOp::Absolute => "abs",
            UnaryOp::Sign => "sgn",
            UnaryOp::Negate => "neg",
            UnaryOp::Step => "step",
            UnaryOp::Tanh => "tanh",
            UnaryOp::ELU => "elu",
            UnaryOp::ReLU => "relu",
            UnaryOp::Sigmoid => "sigmoid",
            UnaryOp::GELU => "gelu",
            UnaryOp::GELUQuick => "gelu_quick",
            UnaryOp::SiLU => "silu",
            UnaryOp::HardSwish => "hardswish",
            UnaryOp::HardSigmoid => "hardsigmoid",
            UnaryOp::Exp => "exp",
            UnaryOp::ExpM1 => "expm1",
            UnaryOp::Softplus => "softplus",
            UnaryOp::GELUERF => "gelu_erf",
            UnaryOp::XIELU => "xielu",
            UnaryOp::Floor => "floor",
            UnaryOp::Ceil => "ceil",
            UnaryOp::Round => "round",
            UnaryOp::Trunc => "trunc",
            UnaryOp::Reciprocal => "recipro",
        }
    }

    /// Create a UnaryOp from an integer value
    pub fn from_usize(v: usize) -> Self {
        match v {
            0 => UnaryOp::Absolute,
            1 => UnaryOp::Sign,
            2 => UnaryOp::Negate,
            3 => UnaryOp::Step,
            4 => UnaryOp::Tanh,
            5 => UnaryOp::ELU,
            6 => UnaryOp::ReLU,
            7 => UnaryOp::Sigmoid,
            8 => UnaryOp::GELU,
            9 => UnaryOp::GELUQuick,
            10 => UnaryOp::SiLU,
            11 => UnaryOp::HardSwish,
            12 => UnaryOp::HardSigmoid,
            13 => UnaryOp::Exp,
            14 => UnaryOp::ExpM1,
            15 => UnaryOp::Softplus,
            16 => UnaryOp::GELUERF,
            17 => UnaryOp::XIELU,
            18 => UnaryOp::Floor,
            19 => UnaryOp::Ceil,
            20 => UnaryOp::Round,
            21 => UnaryOp::Trunc,
            22 => UnaryOp::Reciprocal,
            _ => UnaryOp::Absolute,
        }
    }
}

// ============================================================================
// GLU operations
// ============================================================================

/// Gated Linear Unit operations
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GLUOp {
    REGLU,
    GEGLU,
    SWIGLU,
    SWIGLUOAI,
    GEGLUERF,
    GEGLUQuick,
}

impl GLUOp {
    pub fn name(self) -> &'static str {
        match self {
            GLUOp::REGLU => "reglu",
            GLUOp::GEGLU => "geglu",
            GLUOp::SWIGLU => "swiglu",
            GLUOp::SWIGLUOAI => "swiglu_oai",
            GLUOp::GEGLUERF => "geglu_erf",
            GLUOp::GEGLUQuick => "geglu_quick",
        }
    }

    pub fn from_usize(v: usize) -> Self {
        match v {
            0 => GLUOp::REGLU,
            1 => GLUOp::GEGLU,
            2 => GLUOp::SWIGLU,
            3 => GLUOp::SWIGLUOAI,
            4 => GLUOp::GEGLUERF,
            5 => GLUOp::GEGLUQuick,
            _ => GLUOp::REGLU,
        }
    }
}

// ============================================================================
// Binary operations
// ============================================================================

/// Binary operations for the Add, Sub, Mul, Div ops
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    Ge,
    Le,
    Eq,
    Gt,
    Ne,
    DivInt,
    Select,
    Concat,
    Repeat,
    Axes,
    Swap,
}

impl BinaryOp {
    pub fn name(self) -> &'static str {
        match self {
            BinaryOp::Add => "add",
            BinaryOp::Sub => "sub",
            BinaryOp::Mul => "mul",
            BinaryOp::Div => "div",
            BinaryOp::Max => "max",
            BinaryOp::Min => "min",
            BinaryOp::Ge => "ge",
            BinaryOp::Le => "le",
            BinaryOp::Eq => "eq",
            BinaryOp::Gt => "gt",
            BinaryOp::Ne => "ne",
            BinaryOp::DivInt => "div_int",
            BinaryOp::Select => "select",
            BinaryOp::Concat => "concat",
            BinaryOp::Repeat => "repeat",
            BinaryOp::Axes => "axes",
            BinaryOp::Swap => "swap",
        }
    }

    pub fn from_usize(v: usize) -> Self {
        match v {
            0 => BinaryOp::Add,
            1 => BinaryOp::Sub,
            2 => BinaryOp::Mul,
            3 => BinaryOp::Div,
            _ => BinaryOp::Add,
        }
    }
}

// ============================================================================
// Reduction operations
// ============================================================================

/// Reduction operations for sum, mean, norm, etc.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ReductionOp {
    Sum,
    Mean,
    SumRows,
    Argmax,
    CountEqual,
    Cumsum,
    Cummax,
    MeanBack,
    SumBack,
    Sgnmask,
    Softmax,
    SoftmaxBack,
}

impl ReductionOp {
    pub fn name(self) -> &'static str {
        match self {
            ReductionOp::Sum => "sum",
            ReductionOp::Mean => "mean",
            ReductionOp::SumRows => "sum_rows",
            ReductionOp::Argmax => "argmax",
            ReductionOp::CountEqual => "count_equal",
            ReductionOp::Cumsum => "cumsum",
            ReductionOp::Cummax => "cummax",
            ReductionOp::MeanBack => "mean_back",
            ReductionOp::SumBack => "sum_back",
            ReductionOp::Sgnmask => "sgnmask",
            ReductionOp::Softmax => "softmax",
            ReductionOp::SoftmaxBack => "softmax_back",
        }
    }

    pub fn from_usize(v: usize) -> Self {
        match v {
            0 => ReductionOp::Sum,
            1 => ReductionOp::Mean,
            2 => ReductionOp::SumRows,
            3 => ReductionOp::Argmax,
            4 => ReductionOp::CountEqual,
            5 => ReductionOp::Cumsum,
            6 => ReductionOp::Cummax,
            7 => ReductionOp::MeanBack,
            8 => ReductionOp::SumBack,
            9 => ReductionOp::Sgnmask,
            10 => ReductionOp::Softmax,
            11 => ReductionOp::SoftmaxBack,
            _ => ReductionOp::Sum,
        }
    }
}

// ============================================================================
// Normalization operations
// ============================================================================

/// Normalization operations for norm, rms_norm, layer_norm, etc.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum NormalizationOp {
    Norm,
    RMSNorm,
    RMSNormBack,
    LayerNorm,
    LayerNormBack,
    GroupNorm,
    GroupNormBack,
    L2Norm,
    L2NormBack,
}

impl NormalizationOp {
    pub fn name(self) -> &'static str {
        match self {
            NormalizationOp::Norm => "norm",
            NormalizationOp::RMSNorm => "rms_norm",
            NormalizationOp::RMSNormBack => "rms_norm_back",
            NormalizationOp::LayerNorm => "layer_norm",
            NormalizationOp::LayerNormBack => "layer_norm_back",
            NormalizationOp::GroupNorm => "group_norm",
            NormalizationOp::GroupNormBack => "group_norm_back",
            NormalizationOp::L2Norm => "l2_norm",
            NormalizationOp::L2NormBack => "l2_norm_back",
        }
    }

    pub fn from_usize(v: usize) -> Self {
        match v {
            0 => NormalizationOp::Norm,
            1 => NormalizationOp::RMSNorm,
            2 => NormalizationOp::RMSNormBack,
            3 => NormalizationOp::LayerNorm,
            4 => NormalizationOp::LayerNormBack,
            5 => NormalizationOp::GroupNorm,
            6 => NormalizationOp::GroupNormBack,
            7 => NormalizationOp::L2Norm,
            8 => NormalizationOp::L2NormBack,
            _ => NormalizationOp::Norm,
        }
    }
}

// ============================================================================
// Tensor flags
// ============================================================================

bitflags! {
    /// Flags for tensor properties
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct TensorFlags: i32 {
        /// Tensor is an input for the compute graph
        const INPUT = 1;
        /// Tensor is an output for the compute graph
        const OUTPUT = 2;
        /// Tensor contains trainable parameters
        const PARAM = 4;
        /// Tensor defines loss for numerical optimization
        const LOSS = 8;
        /// Tensor must be computed
        const COMPUTE = 16;
    }
}

// ============================================================================
// Precision
// ============================================================================

/// Precision for operations
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Prec {
    /// Default precision
    Default = 0,
    /// Use F32 precision
    F32 = 10,
}

// ============================================================================
// Hint types
// ============================================================================

/// Operation hints
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Hint {
    /// No hint
    None = 0,
    /// First source is Hadamard product
    Src0IsHadamard = 1,
}

// ============================================================================
// Log levels
// ============================================================================

/// Log levels for output
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum LogLevel {
    /// No logging
    None = 0,
    /// Debug logging
    Debug = 1,
    /// Informational logging
    Info = 2,
    /// Warning
    Warn = 3,
    /// Error
    Error = 4,
    /// Continue previous log
    Cont = 5,
}

// ============================================================================
// RoPE types
// ============================================================================

/// RoPE (Rotary Positional Embedding) types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RoPEType {
    /// Normal RoPE
    Normal = 0,
    /// NeoX RoPE
    NeoX = 2,
    /// MROPE (Multi-modal RoPE)
    MROPE = 8,
    /// Vision RoPE
    Vision = 24,
    /// Improved MROPE
    IMROPE = 40,
}

impl RoPEType {
    pub const MROPE_SECTIONS: u32 = 4;
}

// ============================================================================
// Triangular types
// ============================================================================

/// Triangular matrix types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum TriType {
    /// Upper triangular with diagonal
    UpperDiag = 0,
    /// Upper triangular without diagonal
    Upper = 1,
    /// Lower triangular with diagonal
    LowerDiag = 2,
    /// Lower triangular without diagonal
    Lower = 3,
    /// Lower triangular
    LowerTri = 5,
    /// Upper triangular
    UpperTri = 6,
}

// ============================================================================
// Pool operations
// ============================================================================

/// Pooling operation types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum PoolOp {
    /// Max pooling
    Max = 0,
    /// Average pooling
    Avg = 1,
    /// 2D pooling backward
    Pool2DBack = 2,
}

impl PoolOp {
    /// Get the operation name
    pub fn name(self) -> &'static str {
        match self {
            PoolOp::Max => "max",
            PoolOp::Avg => "avg",
            PoolOp::Pool2DBack => "pool2d_back",
        }
    }
}

// ============================================================================
// Sort order for argsort
// ============================================================================

/// Sort order for argsort
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SortOrder {
    /// Ascending order (default)
    Default = 0,
    /// Descending order
    Descending = 1,
}

/// Get the sort order name
pub fn sort_order_name(order: SortOrder) -> &'static str {
    match order {
        SortOrder::Default => "default",
        SortOrder::Descending => "descending",
    }
}

// ============================================================================
// Scale/Interpolation modes
// ============================================================================

/// Scale/interpolation mode for upscale and interpolate operations
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ScaleMode {
    /// Nearest neighbor interpolation
    Nearest = 0,
    /// Bilinear interpolation
    Bilinear = 1,
    /// Bicubic interpolation
    Bicubic = 2,
}

/// Get the scale mode name
pub fn scale_mode_name(mode: ScaleMode) -> &'static str {
    match mode {
        ScaleMode::Nearest => "nearest",
        ScaleMode::Bilinear => "bilinear",
        ScaleMode::Bicubic => "bicubic",
    }
}

bitflags! {
    /// Flags for scale/interpolation operations
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ScaleFlag: u32 {
        /// Align corners mode
        const AlignCorners = 1 << 0;
        /// Antialias mode
        const Antialias = 1 << 1;
    }
}

// ============================================================================
// Type conversions
// ============================================================================

/// Convert ggml_type string to Type enum
pub fn type_from_str(s: &str) -> Option<Type> {
    match s {
        "F32" => Some(Type::F32),
        "F16" => Some(Type::F16),
        "Q4_0" => Some(Type::Q4_0),
        "Q4_1" => Some(Type::Q4_1),
        "Q5_0" => Some(Type::Q5_0),
        "Q5_1" => Some(Type::Q5_1),
        "Q8_0" => Some(Type::Q8_0),
        "Q8_1" => Some(Type::Q8_1),
        "Q2_K" => Some(Type::Q2_K),
        "Q3_K" => Some(Type::Q3_K),
        "Q4_K" => Some(Type::Q4_K),
        "Q5_K" => Some(Type::Q5_K),
        "Q6_K" => Some(Type::Q6_K),
        "Q8_K" => Some(Type::Q8_K),
        "IQ2XXS" => Some(Type::IQ2XXS),
        "IQ2XS" => Some(Type::IQ2XS),
        "IQ3XXS" => Some(Type::IQ3XXS),
        "IQ1S" => Some(Type::IQ1S),
        "IQ4NL" => Some(Type::IQ4NL),
        "IQ3S" => Some(Type::IQ3S),
        "IQ2S" => Some(Type::IQ2S),
        "IQ4XS" => Some(Type::IQ4XS),
        "I8" => Some(Type::I8),
        "I16" => Some(Type::I16),
        "I32" => Some(Type::I32),
        "I64" => Some(Type::I64),
        "F64" => Some(Type::F64),
        "IQ1M" => Some(Type::IQ1M),
        "BF16" => Some(Type::BF16),
        "TQ1_0" => Some(Type::TQ1_0),
        "TQ2_0" => Some(Type::TQ2_0),
        "MXFP4" => Some(Type::MXFP4),
        "NVFP4" => Some(Type::NVFP4),
        "Q1_0" => Some(Type::Q1_0),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_type_sizes() {
        assert_eq!(Type::F32.type_size(), 4);
        assert_eq!(Type::F16.type_size(), 2);
        assert_eq!(Type::I32.type_size(), 4);
        assert!(!Type::F32.is_quantized());
        assert!(Type::Q4_0.is_quantized());
        assert!(Type::Q8_0.is_quantized());
    }

    #[test]
    fn test_op_names() {
        assert_eq!(Op::Add.name(), "add");
        assert_eq!(Op::Mul.name(), "mul");
        assert_eq!(Op::MulMat.name(), "mul_mat");
    }

    #[test]
    fn test_op_symbols() {
        assert_eq!(Op::Add.symbol(), "+");
        assert_eq!(Op::Mul.symbol(), "*");
        assert_eq!(Op::MulMat.symbol(), "mm");
    }

    #[test]
    fn test_tensor_flags() {
        let flags = TensorFlags::INPUT | TensorFlags::PARAM;
        assert!(flags.contains(TensorFlags::INPUT));
        assert!(flags.contains(TensorFlags::PARAM));
        assert!(!flags.contains(TensorFlags::OUTPUT));
    }
}
