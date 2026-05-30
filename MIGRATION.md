# C API to Rust API Migration Guide

This guide maps functions and types from the original C/C++ ggml API to their ggml-rs equivalents.

## Quick Reference Table

| C API | Rust Equivalent |
|---|---|
| `ggml_init(params)` | `Context::new(params)` |
| `ggml_free(ctx)` | Drop `Context` (automatic via `Drop`) |
| `ggml_new_tensor_1d(ctx, type, ne)` | `ctx.new_tensor_1d(type, ne)` |
| `ggml_new_tensor_2d(ctx, type, ne0, ne1)` | `ctx.new_tensor_2d(type, ne0, ne1)` |
| `ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2)` | `ctx.new_tensor_3d(type, ne0, ne1, ne2)` |
| `ggml_new_tensor_4d(ctx, type, ne0, ne1, ne2, ne3)` | `ctx.new_tensor_4d(type, ne0, ne1, ne2, ne3)` |
| `ggml_used_mem(ctx)` | `ctx.used_mem()` |
| `ggml_used_mem(ctx)` | `ctx.max_tensor_size()` |
| `ggml_free(ctx)` | `ctx.reset()` (partial reset) |
| `ggml_graph_compute(graph, n_threads)` | `graph_compute(graph, n_threads)` |
| `ggml_build_forward(graph)` | `build_forward(graph)` |
| `ggml_build_forward_expand(graph, node)` | `build_forward_expand(graph, node)` |
| `ggml_build_backward(graph, grad)` | `build_backward(graph, grad)` |
| `ggml_zero_grads(graph)` | `graph_zero_grads(graph)` |
| `ggml_graph_size(graph)` | `graph_size(graph)` |
| `ggml_graph_dup(graph)` | `graph_dup(graph)` |
| `ggml_graph_reset(graph)` | `graph_reset(graph)` |
| `ggml_graph_mem_size(graph)` | `graph_mem_size(graph)` |
| `ggml_graph_plan(graph, n_threads)` | `graph_plan(graph, n_threads)` |
| `ggml_graph_free_plan(plan)` | `graph_plan_free(plan)` |
| `ggml_tensor_overhead()` | `tensor_overhead()` |
| `ggml_nelements(tensor)` | `nelements(tensor)` or `tensor.nelements()` |
| `ggml_nbytes(tensor)` | `tensor.nbytes()` |
| `ggml_nbytes_pad(tensor)` | `tensor.nbytes_pad()` |
| `ggml_is_quantized(type)` | `type.is_quantized()` |
| `ggml_blck_size(type)` | `type.block_size()` |
| `ggml_type_size(type)` | `type.type_size()` |
| `ggml_type_name(type)` | `type.name()` |
| `ggml_is_contiguous(tensor)` | `tensor.is_contiguous()` |
| `ggml_is_transposed(tensor)` | `is_transposed(tensor)` |
| `ggml_is_permuted(tensor)` | `is_permuted(tensor)` |
| `ggml_is_view(tensor)` | `is_view(tensor)` |
| `ggml_is_view_of(tensor, src)` | `is_view_of(tensor, src)` |
| `ggml_can_repeat(a, b)` | `can_repeat(a, b)` |
| `ggml_get_first_tensor(ctx)` | `get_first_tensor_fn(ctx)` |
| `ggml_get_next_tensor(ctx, tensor)` | `get_next_tensor_fn(ctx, tensor)` |
| `ggml_get_tensor(ctx, name)` | `ctx.get_tensor(name)` |

## Unary Operations

| C API | Rust |
|---|---|
| `ggml_dup(a)` | `dup(a)` |
| `ggml_abs(a)` | `abs(a)` |
| `ggml_sgn(a)` | `sgn(a)` |
| `ggml_neg(a)` | `neg(a)` |
| `ggml_step(a)` | `step(a)` |
| `ggml_tanh(a)` | `tanh(a)` |
| `ggml_elu(a)` | `elu(a)` |
| `ggml_relu(a)` | `relu(a)` |
| `ggml_sigmoid(a)` | `sigmoid(a)` |
| `ggml_gelu(a)` | `gelu(a)` |
| `ggml_silu(a)` | `silu(a)` |
| `ggml_exp(a)` | `exp(a)` |
| `ggml_expm1(a)` | `expm1(a)` |
| `ggml_softplus(a)` | `softplus(a)` |
| `ggml_floor(a)` | `floor(a)` |
| `ggml_ceil(a)` | `ceil(a)` |
| `ggml_round(a)` | `round(a)` |
| `ggml_trunc(a)` | `trunc(a)` |
| `ggml_reciprocal(a)` | `reciprocal(a)` |
| `ggml_sqrt(a)` | `sqrt(a)` |
| `ggml_sqr(a)` | `sqr(a)` |
| `ggml_log(a)` | `log(a)` |
| `ggml_sin(a)` | `sin(a)` |
| `ggml_cos(a)` | `cos(a)` |
| `ggml_ln(a)` | `log(a)` (natural log) |
| `ggml_sigmoid(a)` | `sigmoid(a)` |
| `ggml_relu(a)` | `relu(a)` |
| `ggml_leaky_relu(a, negative_slope)` | `leaky_relu(a, negative_slope)` |
| `ggml_tanh(a)` | `tanh(a)` |
| `ggml_step(a)` | `step(a)` |

## Binary Operations

| C API | Rust |
|---|---|
| `ggml_add(a, b)` | `add(a, b)` |
| `ggml_add_inplace(a, b)` | `add_inplace(a, b)` |
| `ggml_sub(a, b)` | `sub(a, b)` |
| `ggml_sub_inplace(a, b)` | `sub_inplace(a, b)` |
| `ggml_mul(a, b)` | `mul(a, b)` |
| `ggml_mul_inplace(a, b)` | `mul_inplace(a, b)` |
| `ggml_div(a, b)` | `div(a, b)` |
| `ggml_div_inplace(a, b)` | `div_inplace(a, b)` |
| `ggml_add1(a, b)` | `add1(a, b)` |
| `ggml_mul_add(a, b, c)` | `mul_add(a, b, c)` |
| `ggml_acc(dst, src, stride, offset, ne0, ne1)` | `acc(dst, src, stride, offset, ne0, ne1)` |
| `ggml_scale(a, s)` | `scale(a, s)` |
| `ggml_scale_inplace(a, s)` | `scale_inplace(a, s)` |
| `ggml_clamp(a, min, max)` | `clamp(a, min, max)` |

## Reduction Operations

| C API | Rust |
|---|---|
| `ggml_sum(a)` | `sum(a)` |
| `ggml_sum_rows(a)` | `sum_rows(a)` |
| `ggml_mean(a)` | `mean(a)` |
| `ggml_cumsum(a)` | `cumsum(a)` |
| `ggml_cummax(a)` | `cummax(a)` |
| `ggml_argmax(a)` | `argmax(a)` |
| `ggml_count_equal(a, b)` | `count_equal(a, b)` |
| `ggml_top_k(a, k)` | `top_k(a, k)` |
| `ggml_argsort(a)` | `argsort(a)` |

## Normalization

| C API | Rust |
|---|---|
| `ggml_norm(a, eps)` | `norm(a, eps)` |
| `ggml_norm_inplace(a, eps)` | `norm_inplace(a, eps)` |
| `ggml_rms_norm(a, eps)` | `rms_norm(a, eps)` |
| `ggml_rms_norm_inplace(a, eps)` | `rms_norm_inplace(a, eps)` |
| `ggml_layer_norm(a, eps)` | `layer_norm(a, eps)` |
| `ggml_layer_norm_inplace(a, eps)` | `layer_norm_inplace(a, eps)` |
| `ggml_group_norm(a, n_groups, eps)` | `group_norm(a, n_groups, eps)` |
| `ggml_group_norm_inplace(a, n_groups, eps)` | `group_norm_inplace(a, n_groups, eps)` |
| `ggml_l2_norm(a)` | `l2_norm(a)` |
| `ggml_l2_norm_inplace(a)` | `l2_norm_inplace(a)` |

## Matrix Operations

| C API | Rust |
|---|---|
| `ggml_mul_mat(a, b)` | `mul_mat(a, b)` |
| `ggml_mul_mat_set_prec(a, b, prec)` | `mul_mat_set_prec(a, b, prec)` |
| `ggml_mul_mat_id(ctx, mats, n, Bx)` | `mul_mat_id(ctx, mats, n, Bx)` |
| `ggml_out_prod(a, b)` | `out_prod(a, b)` |

## Tensor Shapes & Views

| C API | Rust |
|---|---|
| `ggml_set_input(a)` | `set_input(a)` |
| `ggml_set_output(a)` | `set_output(a)` |
| `ggml_set_param(a)` | `set_param(a)` |
| `ggml_set_loss(a)` | `set_loss(a)` |
| `ggml_cont(a)` | `contiguous(a)` |
| `ggml_reshape(a, b)` | `reshape(a, b)` |
| `ggml_reshape_1d(a, ne0)` | `reshape_1d(a, ne0)` |
| `ggml_reshape_2d(a, ne0, ne1)` | `reshape_2d(a, ne0, ne1)` |
| `ggml_reshape_3d(a, ne0, ne1, ne2)` | `reshape_3d(a, ne0, ne1, ne2)` |
| `ggml_reshape_4d(a, ne0, ne1, ne2, ne3)` | `reshape_4d(a, ne0, ne1, ne2, ne3)` |
| `ggml_view_1d(ctx, a, ne, offset)` | `view_1d(ctx, a, ne, offset)` |
| `ggml_view_2d(ctx, a, ne0, ne1, nb1, offset)` | `view_2d(ctx, a, ne0, ne1, nb1, offset)` |
| `ggml_permute(a, axis0, axis1, axis2, axis3)` | `permute(a, axis0, axis1, axis2, axis3)` |
| `ggml_transpose(a)` | `transpose(a)` |
| `ggml_diag(a)` | `diag(a)` |
| `ggml_diag_mask_inf(a, n_past, n_head)` | `diag_mask_inf(a, n_past, n_head)` |
| `ggml_diag_mask_zero(a, n_past, n_head)` | `diag_mask_zero(a, n_past, n_head)` |
| `ggml_pad(a, left, top, before, after)` | `pad(a, left, top, before, after)` |
| `ggml_pad_reflect_1d(a, left, right)` | `pad_reflect_1d(a, left, right)` |
| `ggml_repeat(a, b)` | `repeat(a, b)` |
| `ggml_concat(a, b, axis)` | `concat(a, b, axis)` |

## Rope & Positional Encodings

| C API | Rust |
|---|---|
| `ggml_rope(a, n_past, dims, mode)` | `rope(a, n_past, dims, mode)` |
| `ggml_rope_inplace(a, n_past, dims, mode)` | `rope_inplace(a, n_past, dims, mode)` |
| `ggml_alibi(a, n_past, n_head, max_pos, base)` | `arange` + `reshape` |
| `ggml_timestep_embedding(t, dim, max_period)` | `timestep_embedding(t, dim, max_period)` |

## Convolution

| C API | Rust |
|---|---|
| `ggml_conv_1d(ctx, a, b, s, p, d, ch, w)` | `conv_1d(ctx, a, b, s, p, d, ch, w)` |
| `ggml_conv_2d(ctx, a, b, s, p, d, g)` | `conv_2d(ctx, a, b, s, p, d, g)` |
| `ggml_conv_2d_direct(ctx, a, b, s, p, d, g)` | `conv_2d(ctx, a, b, s, p, d, g)` |
| `ggml_im2col(ctx, a, b, s, p, d, ch, w)` | `im2col(ctx, a, b, s, p, d, ch, w)` |
| `ggml_get_rows(a, b)` | `get_rows(a, b)` |

## Pooling

| C API | Rust |
|---|---|
| `ggml_pool_1d(a, type, k, s, p)` | `pool_1d(a, type, k, s, p)` |
| `ggml_pool_2d(a, type, k, s, p)` | `pool_2d(a, type, k, s, p)` |

## Optimizers

| C API | Rust |
|---|---|
| `ggml_opt_step_sgd(ctx, params, n_params, lr, momentum, weight_decay)` | `opt_step_sgd(params, lr, momentum, weight_decay)` |
| `ggml_opt_step_adamw(ctx, params, grads, m, v, t, lr, beta1, beta2, eps, eps_f, weight_decay)` | `opt_step_adamw(params, grads, m, v, t, lr, beta1, beta2, eps, weight_decay)` |

## Key Differences from C API

### Memory Management

| C | Rust |
|---|---|
| Manual `ggml_init` / `ggml_free` | RAII via `Drop` trait — just let `Context` go out of scope |
| Manual graph plan / free | `GraphPlan` also has `Drop` — automatic cleanup |

### Tensor Operations

In C, most operations take a `struct ggml_tensor*` as the first parameter. In Rust, the first tensor is typically passed by reference (`&Tensor`). The return value is a new `Tensor` that represents the result of the operation.

### No `ggml_set_context`

In C, tensors are implicitly associated with a context. In ggml-rs, `Context` is used for tensor creation and memory management, but individual `Tensor` values are independent data structures.

### Error Handling

The C API uses `ggml_status` (integer codes) for error propagation. In ggml-rs, operations that can fail return `Result` types or `Option` where appropriate. The `Status` enum maps directly to `ggml_status` values.

### Type System

The C API uses `enum ggml_type` as integer types. Rust's `Type` enum provides type-safe dispatch via methods like `is_quantized()`, `block_size()`, and `type_size()`.

## Common Patterns

### Creating a Context and Tensors (C)

```c
struct ggml_context *ctx = ggml_init(params);
struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 10, 10);
struct ggml_tensor *y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 10, 10);
```

### Creating a Context and Tensors (Rust)

```rust
use ggml_rs::*;
use ggml_rs::types::Type;

let params = InitParams::default_init();
let mut ctx = Context::new(params);

let x = ctx.new_tensor_2d(Type::F32, 10, 10);
let y = ctx.new_tensor_2d(Type::F32, 10, 10);
```

### Building and Executing a Graph (C)

```c
struct ggml_cgraph *graph = ggml_new_graph(ctx);
struct ggml_tensor *z = ggml_add(ctx, x, y);
ggml_build_forward_expand(graph, z);
ggml_graph_compute(graph, &wdata, n_threads);
```

### Building and Executing a Graph (Rust)

```rust
use ggml_rs::*;
use ggml_rs::types::Type;

let params = InitParams::default_init();
let mut ctx = Context::new(params);

let x = ctx.new_tensor_2d(Type::F32, 10, 10);
let y = ctx.new_tensor_2d(Type::F32, 10, 10);

let z = add(&x, &y);

let graph = build_forward(&mut ctx);
graph_compute(&mut z, DEFAULT_N_THREADS);
```

### Backpropagation (C)

```c
struct ggml_tensor *grad = ggml_new_tensor(graph->size, GGML_TYPE_F32, ...);
build_backward(graph, grad);
graph_compute_backward(graph, n_threads);
```

### Backpropagation (Rust)

```rust
use ggml_rs::*;

let graph = build_forward(&mut ctx)?;
let grad = build_backward(&mut graph, grad)?;
graph_compute_backward(&mut grad, DEFAULT_N_THREADS);
```

## Module Layout

| C File | Rust Module |
|---|---|
| `ggml.c` / `ggml.cpp` | `lib.rs` + `context.rs` |
| `ggml.h` | `types/enums.rs` |
| `ggml-tensor.h` | `tensor.rs` |
| `ggml-graph.h` | `graph.rs` |
| `ggml-ops.h` | `ops.rs` |
| `ggml-alloc.h` | `allocator.rs` |
| `ggml-backend.h` | `backend.rs` + `backend/cpu/` |
| `ggml-sched.h` | `scheduler.rs` |
| `ggml-cpu.h` | `backend/cpu/mod.rs` |
| `ggml-cpu.cpp` | `backend/cpu/` submodules |
| `ggml-quants.h` | `quantize/` |
| `ggml-gguf.h` | `gguf/` |
| `ggml-cuda.h` | `backend/cpu/` (CUDA stubs) |
| `ggml-metal.h` | `backend/` (Metal stubs) |
| `ggml-threading.h` | `threading/` |

## Platform-Specific Functions

The C API has platform-specific timing functions (`ggml_time_ms`, `ggml_time_us`, `ggml_cycles`, `ggml_cycles_per_ms`). These are available in ggml-rs under the `time` module in `lib.rs`, re-exported at the crate root.

## FFI Compatibility

ggml-rs maintains FFI compatibility with the C API where possible. All `Tensor`, `Context`, and related structs are laid out to match the C ABI where relevant. Function pointers use the same signatures as the C `ggml_custom_t` types via the `custom_ops` module.

For interop with C/C++ code, use the `custom_ops` types:
- `CustomOp1` — single-source custom op
- `CustomOp2` — two-source custom op
- `CustomOp3` — three-source custom op

Each has a `Wrapper` type that stores the function pointer with optional userdata.
