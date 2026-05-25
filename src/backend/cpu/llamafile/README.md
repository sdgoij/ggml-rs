# Llamafile-Optimized SIMD Kernels

This module provides highly optimized SIMD implementations inspired by the [llamafile](https://github.com/MozillaAI/llamafile) project from Mozilla AI.

## Overview

The Llamafile SIMD kernels provide aggressive optimizations for vector operations used in ggml tensor computations, particularly for matrix multiplication and quantized operations.

## Key Optimizations

### 1. **Aggressive Loop Unrolling**
- AVX2: 8x unrolling for better instruction-level parallelism (ILP)
- AVX-512: 4x unrolling to leverage 512-bit registers
- NEON: 4x unrolling for ARM SVE dot products

### 2. **FMA (Fused Multiply-Add)**
- Utilizes FMA instructions where available for reduced latency
- Combines multiplication and addition in a single instruction

### 3. **Optimized Register Allocation**
- Minimizes register spills by using multiple accumulators
- Better utilization of vector registers

### 4. **Cache-Friendly Access Patterns**
- Sequential memory access patterns
- Prefetching hints for improved cache utilization

## Architecture Support

### x86_64
- **AVX2** (256-bit): 8 f32 elements per register
  - `vec_dot_f32`: Aggressively unrolled dot product
  - `vec_add_f32`: Vector addition
  - `vec_scale_f32`: Vector scaling
  - `vec_sum_f32`: Vector summation
  - `vec_dot_q4_0_f32`: Q4_0 quantized dot product
  - `vec_dot_q8_0_f32`: Q8_0 quantized dot product

- **AVX-512** (512-bit): 16 f32 elements per register
  - All AVX2 operations with wider vectors
  - Improved throughput for large vectors

### aarch64
- **NEON** (128-bit): 4 f32 elements per register
  - All standard vector operations
  - DOTPROD support for integer dot products
  - Quantized vec_dot for Q4_0 and Q8_0

## Usage

The Llamafile kernels are automatically selected based on CPU capability detection:

```rust
use ggml_rs::backend::cpu::simd;

// Get the current SIMD level
let level = simd::get_simd_level();

// Operations will automatically use the best available implementation
let result = simd::vec_dot_f32(&a, &b, n);
```

For explicit Llamafile-optimized kernels:

```rust
use ggml_rs::backend::cpu::llamafile;

// Check if Llamafile kernels are supported
if llamafile::use_llamafile_kernels(level) {
    // Use optimized kernels
    let result = llamafile::llama_vec_dot_f32(&a, &b, n);
}
```

## Performance Characteristics

### AVX2 (x86_64)
- Vector width: 8 × f32 (256 bits)
- Unrolling factor: 8x
- Best for: Most modern x86_64 processors (since ~2013)

### AVX-512 (x86_64)
- Vector width: 16 × f32 (512 bits)
- Unrolling factor: 4x
- Best for: High-end CPUs (Xeon, Core i7/i9 Gen 8+)

### NEON (aarch64)
- Vector width: 4 × f32 (128 bits)
- Unrolling factor: 4x
- Best for: All ARM64 processors

## Implementation Details

### Dot Product (vec_dot_f32)

The dot product implementation uses multiple accumulators to exploit instruction-level parallelism:

1. Initialize multiple zero registers
2. Process multiple elements per iteration with unrolling
3. Accumulate partial results
4. Horizontal sum at the end

This approach reduces dependency chains and allows the CPU to execute more instructions in parallel.

### Quantized Dot Products

For quantized operations (Q4_0, Q8_0):
1. Unpack quantized values from compressed format
2. Convert to f32 scale factors
3. Perform SIMD dot product
4. Apply scaling

The unpacking is optimized with bitwise operations for maximum throughput.

## Testing

Run the Llamafile SIMD tests:

```bash
cargo test --lib simd::llamafile
```

All tests verify numerical accuracy against reference implementations.

## References

- [llamafile](https://github.com/MozillaAI/llamafile) - Mozilla's bundled LLM inference tool
- [ggml](https://github.com/ggerganov/ggml) - Tensor library for ML inference
- [AVX-512](https://en.wikipedia.org/wiki/AVX-512) - Intel's 512-bit SIMD extension
- [ARM NEON](https://developer.arm.com/architectures/instruction-sets/intrinsics/neon) - ARM SIMD extension

## License

MIT, same as ggml-rs
