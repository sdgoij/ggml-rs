//! Training Loop Example
//!
//! Demonstrates the tensor operations, graph construction, and optimization
//! patterns used in a training loop with ggml-rs.

use ggml_rs::types::Type;
use ggml_rs::*;

fn main() {
    println!("=== Training Loop Example ===\n");

    // ================================================================
    // Step 1: Define training configuration
    // ================================================================

    let epochs = 5;
    let batch_size = 4;
    let input_dim = 64;
    let hidden_dim = 128;
    let output_dim = 10;
    let lr = 0.01;

    println!("Training configuration:");
    println!("  epochs:         {}", epochs);
    println!("  batch_size:     {}", batch_size);
    println!("  input_dim:      {}", input_dim);
    println!("  hidden_dim:     {}", hidden_dim);
    println!("  output_dim:     {}", output_dim);
    println!("  learning_rate:  {}", lr);
    println!();

    // ================================================================
    // Step 2: Initialize memory context
    // ================================================================

    let params = InitParams::default_init();
    let mut ctx = Context::new(params);
    println!(
        "Memory context created ({} MB)",
        ctx.mem_size() / (1024 * 1024)
    );

    // ================================================================
    // Step 3: Create model parameters
    // ================================================================

    println!("Creating model parameters...");

    // Weight matrices — in practice these would be loaded from GGUF files
    let mut w1 = ctx.new_tensor_2d(Type::F32, input_dim as i64, hidden_dim as i64);
    let mut b1 = ctx.new_tensor_2d(Type::F32, hidden_dim as i64, 1);
    let mut w2 = ctx.new_tensor_2d(Type::F32, hidden_dim as i64, output_dim as i64);
    let mut b2 = ctx.new_tensor_2d(Type::F32, output_dim as i64, 1);

    // Mark as learnable parameters
    set_param(&mut w1);
    set_param(&mut b1);
    set_param(&mut w2);
    set_param(&mut b2);

    println!(
        "  w1: [{}, {}] (param: {})",
        w1.ne[0],
        w1.ne[1],
        w1.is_param()
    );
    println!(
        "  b1: [{}, {}] (param: {})",
        b1.ne[0],
        b1.ne[1],
        b1.is_param()
    );
    println!(
        "  w2: [{}, {}] (param: {})",
        w2.ne[0],
        w2.ne[1],
        w2.is_param()
    );
    println!(
        "  b2: [{}, {}] (param: {})",
        b2.ne[0],
        b2.ne[1],
        b2.is_param()
    );
    println!();

    // ================================================================
    // Step 4: Create input and target tensors
    // ================================================================

    let mut x = ctx.new_tensor_2d(Type::F32, input_dim as i64, batch_size as i64);
    let mut y = ctx.new_tensor_2d(Type::F32, output_dim as i64, batch_size as i64);
    set_input(&mut x);
    set_input(&mut y);
    set_loss(&mut y);

    println!("Input: [{}, {}] ({})", x.ne[0], x.ne[1], x.type_.name());
    println!("Target: [{}, {}] ({})", y.ne[0], y.ne[1], y.type_.name());
    println!();

    // ================================================================
    // Step 5: Build the forward pass
    // ================================================================

    println!("Building forward pass...");

    // Linear layer 1: h = x @ w1 + b1
    let h = add1(&mul_mat(&x, &w1), &b1);
    println!(
        "  Linear 1: [{}, {}] @ [{}, {}] + [{}, {}] -> [{}, {}]",
        x.ne[0], x.ne[1], w1.ne[0], w1.ne[1], b1.ne[0], b1.ne[1], h.ne[0], h.ne[1]
    );

    // ReLU activation
    let h_act = relu(&h);
    println!(
        "  ReLU: [{}, {}] -> [{}, {}]",
        h.ne[0], h.ne[1], h_act.ne[0], h_act.ne[1]
    );

    // Linear layer 2: logits = h @ w2 + b2
    let logits = add1(&mul_mat(&h_act, &w2), &b2);
    println!(
        "  Linear 2: [{}, {}] @ [{}, {}] + [{}, {}] -> [{}, {}]",
        h_act.ne[0],
        h_act.ne[1],
        w2.ne[0],
        w2.ne[1],
        b2.ne[0],
        b2.ne[1],
        logits.ne[0],
        logits.ne[1]
    );

    // Softmax for classification
    let mut probs = softmax(&logits);
    set_output(&mut probs);
    println!("  Softmax: [{}, {}] -> output", probs.ne[0], probs.ne[1]);

    // Loss: MSE between predictions and targets
    let diff = sub(&probs, &y);
    let mut loss = sum(&sqr(&diff));
    println!(
        "  Loss = sum(sqr(pred - target)): [{}, {}]",
        loss.ne[0], loss.ne[1]
    );
    println!();

    // ================================================================
    // Step 6: Build computation graph
    // ================================================================

    println!("Building computation graph...");
    let mut graph = Graph::new();
    let loss_ptr = &loss as *const Tensor as *mut Tensor;

    let node_count = build_forward(&mut graph, loss_ptr).expect("Failed to build forward graph");
    println!("  Forward graph built: {} nodes", node_count);

    build_forward_expand(&mut graph, loss_ptr).expect("Failed to expand graph");
    println!("  Graph expanded: {} total nodes", graph.n_nodes);

    // Topological ordering
    let topo_order = get_topological_order(&graph);
    println!("  Topological order: {} layers", topo_order.len());

    // Graph size info
    println!("  Graph size: {} nodes", graph_size(&graph));
    println!("  Graph mem size: {} bytes", graph_mem_size(&graph));
    println!();

    // ================================================================
    // Step 7: Show backward pass infrastructure
    // ================================================================

    println!("Backward pass infrastructure:");

    // Zero gradients
    graph_zero_grads(&mut graph);
    println!("  Gradients zeroed");

    // Build backward pass
    match build_backward(&mut graph, loss_ptr) {
        Ok(_target_node) => {
            println!(
                "  Backward pass built: {} gradient nodes",
                graph.n_grad_nodes
            );
        }
        Err(e) => println!("  Backward build error: {}", e),
    }

    // Show topological layers
    let layers = get_topological_layers(&graph);
    println!("  Graph has {} topological layers", layers.len());

    // Show gradient info for each layer
    for (i, layer) in layers.iter().enumerate() {
        let has_grad = layer.iter().any(|&idx| {
            let node_ptr = graph.nodes[idx];
            !node_ptr.is_null() && unsafe { !(*node_ptr).grad.is_null() }
        });
        println!(
            "  Layer {}: {} nodes (has_grad: {})",
            i,
            layer.len(),
            has_grad
        );
    }
    println!();

    // ================================================================
    // Step 8: Show optimizer setup
    // ================================================================

    println!("Optimizer setup:");

    // AdamW optimizer
    let mut grad_m = ctx.new_tensor_1d(Type::F32, w1.nelements());
    let mut grad_v = ctx.new_tensor_1d(Type::F32, w1.nelements());
    set_param(&mut grad_m);
    set_param(&mut grad_v);

    let lr_f32 = lr as f32;
    let adamw_op = opt_step_adamw(
        &mut w1,
        &mut loss,
        &mut grad_m,
        &mut grad_v,
        lr_f32,
        0.9,
        0.999,
        1e-8,
        0.01,
        1,
        true,
    );
    println!("  AdamW configured:");
    println!("    lr: {}, beta1: {}, beta2: {}", lr_f32, 0.9, 0.999);
    println!("    momentum shape: [{}, {}]", grad_m.ne[0], grad_m.ne[1]);
    println!("    variance shape: [{}, {}]", grad_v.ne[0], grad_v.ne[1]);
    println!(
        "    AdamW op tensor shape: [{}, {}]",
        adamw_op.ne[0], adamw_op.ne[1]
    );
    println!();

    // SGD optimizer
    let sgd_op = opt_step_sgd(&mut w1, &mut loss, lr_f32, true, 0.9, false);
    println!("  SGD with momentum configured:");
    println!("    lr: {}, momentum: {}", lr_f32, 0.9);
    println!(
        "    SGD op tensor shape: [{}, {}]",
        sgd_op.ne[0], sgd_op.ne[1]
    );
    println!();

    // ================================================================
    // Step 9: Simulated training loop
    // ================================================================

    println!("Simulated training loop ({} epochs):", epochs);
    for epoch in 1..=epochs {
        println!("  Epoch {}/{}:", epoch, epochs);

        // Forward pass (graph already built)
        // In a real loop, you'd call graph_compute(&mut graph, n_threads) here

        // Backward pass
        // In a real loop, you'd call graph_compute_backward(&mut graph, n_threads) here

        // Parameter update
        let _ = opt_step_sgd(
            &mut w1, &mut loss, lr_f32, // learning rate
            true,   // use momentum
            0.9,    // momentum coefficient
            false,  // no weight decay
        );

        // In a real loop, you'd read loss.value from the computed tensor here
        println!("    SGD step applied (lr={})", lr_f32);
    }

    // ================================================================
    // Step 10: Memory statistics
    // ================================================================

    println!("\nMemory statistics:");
    println!("  Context mem_size: {} MB", ctx.mem_size() / (1024 * 1024));
    println!("  Context used_mem: {} bytes", ctx.used_mem());
    println!("  Max tensor size: {} bytes", ctx.max_tensor_size());
    println!("  Tensor count: {}", ctx.tensor_count());
    println!("  Graph size: {} nodes", graph_size(&graph));

    // Print tensor info
    for tensor_ptr in ctx.tensors() {
        if !tensor_ptr.is_null() {
            let tensor = unsafe { &*tensor_ptr };
            let name_len = tensor.name.iter().position(|&b| b == 0).unwrap_or(64);
            let name = std::str::from_utf8(&tensor.name[..name_len]).unwrap_or("<unnamed>");
            if !name.is_empty() {
                let flags = if tensor.is_input() { "input " } else { "" };
                let flags = if tensor.is_output() {
                    &format!("{}output", flags)
                } else {
                    flags
                };
                let flags = if tensor.is_param() {
                    &format!("{}param", flags)
                } else {
                    flags
                };
                let flags = if tensor.is_loss() {
                    &format!("{}loss", flags)
                } else {
                    flags
                };
                println!(
                    "  Tensor '{}': [{}, {}, {}, {}] type={} flags='{}'",
                    name,
                    tensor.ne[0],
                    tensor.ne[1],
                    tensor.ne[2],
                    tensor.ne[3],
                    tensor.type_.name(),
                    flags
                );
            }
        }
    }

    println!("\n=== Training Loop Complete ===");
}
