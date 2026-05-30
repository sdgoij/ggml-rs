//! LLM Inference Example
//!
//! Demonstrates the tensor operations and graph construction patterns
//! used in an LLM inference pipeline with ggml-rs.

use ggml_rs::types::Type;
use ggml_rs::*;

fn main() {
    println!("=== LLM Inference Pipeline ===\n");

    // ================================================================
    // Step 1: Initialize the memory context
    // ================================================================

    let params = InitParams::default_init();
    let mut ctx = Context::new(params);
    println!(
        "Memory context created ({} MB)",
        ctx.mem_size() / (1024 * 1024)
    );

    // ================================================================
    // Step 2: Define model dimensions
    // ================================================================

    let d_model = 256;
    let d_ff = 512;
    let seq_len = 32;
    let n_heads = 8;
    let batch_size = 1;
    let head_dim = d_model / n_heads;

    println!("Model configuration:");
    println!("  d_model:  {}", d_model);
    println!("  d_ff:     {}", d_ff);
    println!("  seq_len:  {}", seq_len);
    println!("  n_heads:  {}", n_heads);
    println!("  head_dim: {}", head_dim);
    println!("  batch:    {}", batch_size);
    println!();

    // ================================================================
    // Step 3: Create tensors
    // ================================================================

    let mut x = ctx.new_tensor_2d(Type::F32, seq_len as i64, batch_size as i64);
    set_input(&mut x);
    println!(
        "Input embedding: [{}, {}] ({}, {} elements)",
        x.ne[0],
        x.ne[1],
        x.nelements(),
        nelements(&x)
    );

    // Weight tensors for the transformer block
    let w_q = ctx.new_tensor_2d(Type::F32, d_model as i64, head_dim as i64);
    let w_k = ctx.new_tensor_2d(Type::F32, d_model as i64, head_dim as i64);
    let w_v = ctx.new_tensor_2d(Type::F32, d_model as i64, head_dim as i64);
    let w_ff1 = ctx.new_tensor_2d(Type::F32, d_model as i64, d_ff as i64);
    let w_ff2 = ctx.new_tensor_2d(Type::F32, d_ff as i64, d_model as i64);

    println!("Weight tensors created:");
    println!("  w_q: [{}, {}]", w_q.ne[0], w_q.ne[1]);
    println!("  w_k: [{}, {}]", w_k.ne[0], w_k.ne[1]);
    println!("  w_v: [{}, {}]", w_v.ne[0], w_v.ne[1]);
    println!("  w_ff1: [{}, {}]", w_ff1.ne[0], w_ff1.ne[1]);
    println!("  w_ff2: [{}, {}]", w_ff2.ne[0], w_ff2.ne[1]);
    println!();

    // ================================================================
    // Step 4: Build the transformer block operations
    // ================================================================

    println!("Building transformer block operations:");

    // LayerNorm
    let ln_out = layer_norm(&x, 1e-5);
    println!(
        "  LayerNorm: [{}, {}] -> [{}, {}]",
        x.ne[0], x.ne[1], ln_out.ne[0], ln_out.ne[1]
    );

    // Attention projections
    let q = mul_mat(&ln_out, &w_q);
    let k = mul_mat(&ln_out, &w_k);
    let v = mul_mat(&ln_out, &w_v);
    println!(
        "  Q/K/V projections: [{}, {}] -> [{}, {}]",
        d_model, head_dim, q.ne[0], q.ne[1]
    );

    // Transpose and compute attention scores
    let k_t = transpose(&k);
    let scores = mul_mat(&k_t, &q);
    let scale_val = 1.0 / (head_dim as f32).sqrt();
    let scaled = scale(&scores, scale_val);
    let attn_weights = softmax(&scaled);
    println!(
        "  Attention: scores [{}, {}] -> weights [{}, {}]",
        scores.ne[0], scores.ne[1], attn_weights.ne[0], attn_weights.ne[1]
    );

    // Attention output
    let attn_out = mul_mat(&attn_weights, &v);
    println!(
        "  Attention output: [{}, {}]",
        attn_out.ne[0], attn_out.ne[1]
    );

    // Residual + FFN
    let post_attn = add(&attn_out, &x);
    let post_ln = layer_norm(&post_attn, 1e-5);
    let ff1 = mul_mat(&post_ln, &w_ff1);
    let ff1_act = gelu(&ff1);
    let ff2 = mul_mat(&ff1_act, &w_ff2);
    println!(
        "  FF: [{}, {}] -> [{}, {}] -> [{}, {}]",
        d_model, d_ff, d_ff, d_model, d_model, d_ff
    );

    // Final residual
    let mut output = add(&ff2, &post_attn);
    set_output(&mut output);
    println!("  Final output: [{}, {}]", output.ne[0], output.ne[1]);
    println!();

    // ================================================================
    // Step 5: Show tensor properties
    // ================================================================

    println!("Tensor properties:");
    println!("  is_input: {}", x.is_input());
    println!("  is_output: {}", output.is_output());
    println!("  is_param: {}", w_q.is_param());
    println!("  is_contiguous: {}", x.is_contiguous());
    println!("  n_dims: {}", x.n_dims());
    println!("  nbytes: {}", x.nbytes());
    println!("  is_transposed: {}", is_transposed(&x));
    println!("  is_permuted: {}", is_permuted(&x));
    println!();

    // ================================================================
    // Step 6: Build computation graph
    // ================================================================

    println!("Building computation graph...");
    let mut graph = Graph::new();
    let output_ptr = &output as *const Tensor as *mut Tensor;

    match build_forward(&mut graph, output_ptr) {
        Ok(count) => println!("  Forward graph built: {} nodes", count),
        Err(status) => println!("  Build failed: {}", status.name()),
    }

    match build_forward_expand(&mut graph, output_ptr) {
        Ok(count) => println!("  Graph expanded: {} total nodes", count),
        Err(status) => println!("  Expand failed: {}", status.name()),
    }

    println!("  Graph size: {} nodes", graph_size(&graph));
    println!("  Graph mem size: {} bytes", graph_mem_size(&graph));
    println!();

    // ================================================================
    // Step 7: Show type information
    // ================================================================

    println!("Type information:");
    println!(
        "  F32: block_size={}, type_size={}, is_quantized={}",
        Type::F32.block_size(),
        Type::F32.type_size(),
        Type::F32.is_quantized()
    );
    println!(
        "  F16: block_size={}, type_size={}, is_quantized={}",
        Type::F16.block_size(),
        Type::F16.type_size(),
        Type::F16.is_quantized()
    );
    println!(
        "  Q4_0: block_size={}, type_size={}, block_bytes={}",
        Type::Q4_0.block_size(),
        Type::Q4_0.type_size(),
        Type::Q4_0.block_size_bytes()
    );
    println!(
        "  Q8_0: block_size={}, type_size={}, block_bytes={}",
        Type::Q8_0.block_size(),
        Type::Q8_0.type_size(),
        Type::Q8_0.block_size_bytes()
    );
    println!();

    // ================================================================
    // Step 8: Memory statistics
    // ================================================================

    println!("Memory statistics:");
    println!("  Context mem_size: {} MB", ctx.mem_size() / (1024 * 1024));
    println!("  Context used_mem: {} bytes", ctx.used_mem());
    println!("  Max tensor size: {} bytes", ctx.max_tensor_size());
    println!("  Tensor count: {}", ctx.tensor_count());

    // Print tensor info
    for tensor_ptr in ctx.tensors() {
        if !tensor_ptr.is_null() {
            let tensor = unsafe { &*tensor_ptr };
            let name_len = tensor.name.iter().position(|&b| b == 0).unwrap_or(64);
            let name = std::str::from_utf8(&tensor.name[..name_len]).unwrap_or("<unnamed>");
            if !name.is_empty() {
                println!(
                    "  Tensor '{}': [{}, {}, {}, {}] type={}",
                    name,
                    tensor.ne[0],
                    tensor.ne[1],
                    tensor.ne[2],
                    tensor.ne[3],
                    tensor.type_.name()
                );
            }
        }
    }

    println!("\n=== Inference Pipeline Complete ===");
}
