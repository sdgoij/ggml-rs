# ggml-rs

A Rust port of the [ggml](https://github.com/ggerganov/ggml) tensor library for machine learning.

> **About this project**: This crate is a faithful port of the ggml tensor library from C/C++ to Rust.
> While this port was assisted by AI tools (specifically, LLM-assisted translation), the architecture,
> APIs, constants, and tensor semantics all follow the original ggml specification. The original C++
> code is included in this repo under `ggml/` for reference and comparison.
>
> The original ggml was authored by [Georgi Gerganov](https://github.com/ggerganov) and
> [contributors](ggml/AUTHORS). Their code is exceptional -- well-organized, performant, and
> remarkably clean for a library that punches this far above its weight. It's genuinely easy to read
> and reason about, which made this port possible. (And yes, being easy to read also made it fairly
> easy for an LLM to translate it to Rust. That's a compliment to the original authors, not to me.)

## What is ggml?

[ggml](https://github.com/ggerganov/ggml) is a tensor library for machine learning, famous for
powering [llama.cpp](https://github.com/ggerganov/llama.cpp), [whisper.cpp](https://github.com/ggerganov/whisper.cpp), and many other inference engines. It provides:

- Tensor types (F32, F16, BF16, Q8_0, Q4_0, and many quantized types)
- A computational graph with automatic differentiation
- CPU backends with SIMD optimizations (AVX, AVX2, AVX512, NEON, etc.)
- GPU backends (CUDA, Metal, Vulkan, SYCL)
- Integer quantization (4-bit through 8-bit, K-quants, and more)
- GGUF file format reader/writer
- ADAM and L-BFGS optimizers
- Zero-allocation inference after graph construction

This Rust crate aims to bring that same functionality to Rust with idiomatic Rust semantics where
possible, while staying compatible with the ggml API surface.

## Status

This is a work in progress. The core infrastructure is in place:

| Category | Status |
|---|---|
| Tensor types (F32, F16, BF16, Q4\_0, Q8\_0, etc.) | Complete |
| Memory context & allocator | Complete |
| Backend abstraction (CPU, CUDA, Metal, etc.) | Partial |
| CPU backend (SIMD ops) | In progress |
| Tensor operations (unary, binary, reduction, normalization) | In progress |
| Computational graph & autograd (forward/backward) | Partial |
| Backend scheduler | Partial |
| Threading & thread pool | In progress |
| Quantization types | Complete |
| GGUF reader/writer | Partial |
| Optimizers (SGD, AdamW) | In progress |
| Loss functions (Cross-Entropy) | Complete |
| GPU backends (CUDA, Metal) | Future |

## Features

```toml
[dependencies]
ggml-rs = { version = "0.1", features = ["cpu", "q8", "f16"] }
```

| Feature | Description |
|---|---|
| `cpu` (default) | Enable CPU backend |
| `gpu` | Enable GPU backend support |
| `cuda` | Enable CUDA backend (compiles ggml-cuda) |
| `metal` | Enable Metal backend |
| `q8` | Enable quantization types (Q4\_0, Q8\_0, etc.) |
| `f16` | Enable half-precision float support |
| `amx` | Enable Intel AMX-BF16 support (requires nightly) |

## Quick Start

```rust
use ggml_rs::*;
use ggml_rs::types::*;

// Initialize a memory context
let params = InitParams::default_init();
let mut ctx = Context::new(params);

// Create some tensors
let mut a = ctx.new_tensor_2d(Type::F32, 4, 4);
let mut b = ctx.new_tensor_2d(Type::F32, 4, 4);
let mut c = ctx.new_tensor_2d(Type::F32, 4, 4);

// Build a computation graph
let add_result = ops::add(&mut ctx, &a, &b);
let mul_result = ops::mul(&mut ctx, &add_result, &c);

// Compute
compute::graph_compute(&mut mul_result, MAX_N_THREADS);
```

## Project Structure

```
ggml-rs/
├── src/
│   ├── lib.rs           # Crate root, re-exports, Fp16/Bf16 types
│   ├── tensor.rs        # Tensor struct and methods
│   ├── graph.rs         # Computational graph (forward/backward)
│   ├── context.rs       # Memory context and allocation
│   ├── ops.rs           # Tensor operations (add, mul, softmax, etc.)
│   ├── types/           # Type definitions
│   │   ├── enums.rs     # Type, Op, UnaryOp, etc.
│   │   └── quant.rs     # Quantization structures
│   ├── backend/         # Backend abstraction
│   │   ├── cpu/         # CPU backend (SIMD ops, matmul, etc.)
│   │   └── mod.rs       # Backend, Device, Buffer types
│   ├── allocator.rs     # Tensor hash, graph allocator (gallocr)
│   ├── scheduler.rs     # Multi-backend scheduler
│   ├── threading/       # Thread pool, task graph, work buffers
│   ├── gguf/            # GGUF reader/writer
│   ├── quantize/        # Quantization functions
│   ├── loss/            # Loss functions
│   └── traits/          # Rust traits for tensor operations
├── ggml/                # Original ggml C/C++ source (for reference)
├── benches/             # Benchmarks
├── tests/               # Integration tests
└── examples/            # Usage examples
```

## Comparison Philosophy

This port follows a strict mapping from the C API to Rust. Where idiomatic Rust would suggest a
different design, the C semantics take precedence for correctness. For example:

- `ggml_tensor` maps to a `Tensor` struct with pointer-based identity (matching C semantics)
- Constants like `MAX_DIMS`, `MAX_PARAMS`, `MEM_ALIGN` are preserved exactly
- Tensor operations return mutable references/pointers just like the C API
- Quantization block sizes, type sizes, and layout are identical

This means the code may look slightly unusual to Rust purists -- but it faithfully reproduces
ggml's behavior, which is the point.

## Building

```bash
cargo build
cargo test
```

## Running Examples

```bash
cargo run --example tensor_traits_example
```

## Testing

```bash
cargo test --all
cargo test --test test_ops
cargo test --test test_quantize
```

## Benchmarks

```bash
cargo bench
```

## Acknowledgments

This crate owes its existence to the [ggml](https://github.com/ggerganov/ggml) project:

- **Georgi Gerganov** -- original author of ggml, whose clean, performant C code made this entire
  exercise possible.
- **The ggml contributors** -- [500+ contributors](ggml/AUTHORS) who refined and extended the
  library over years.
- **The llama.cpp community** -- who pushed ggml to handle real-world model workloads.

The original C++ code is included in this repo under `ggml/` and can be used as a reference during
development. It is licensed under MIT (see `ggml/LICENSE`).

## License

This project is licensed under the MIT License (see [LICENSE](LICENSE)), the same as the original
ggml library. See `ggml/LICENSE` for the original license text.
