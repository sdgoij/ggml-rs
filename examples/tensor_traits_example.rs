//! Example: Using Tensor Traits for Optimization Analysis
//!
//! This example demonstrates how to use the traits module to analyze
//! tensor properties and get optimization recommendations.

use ggml_rs::traits::{BatchAnalysis, OptimizationHints, TensorTraits};
use ggml_rs::types::Type;
use ggml_rs::Tensor;

fn main() {
    println!("=== Tensor Traits Example ===\n");

    // Example 1: Analyze a single tensor
    println!("Example 1: Single Tensor Analysis");
    println!("-----------------------------------");

    let tensor = Tensor::new(Type::F32, &[512, 512, 0, 0]);
    let traits = TensorTraits::analyze(&tensor);

    println!("Tensor type: {:?}", tensor.type_);
    println!("Alignment: {} bytes", traits.alignment.bytes());
    println!("Contiguous: {}", traits.contiguity.is_contiguous);
    println!(
        "Shape: matrix={}, square={}",
        traits.shape.is_matrix, traits.shape.is_square
    );
    println!(
        "Data type: floating_point={}, simd_capable={}",
        traits.data_type.is_floating_point,
        traits.data_type.is_simd_capable()
    );
    println!("Compute optimized: {}", traits.is_compute_optimized());
    println!("Bandwidth optimized: {}", traits.is_bandwidth_optimized());
    println!();

    // Example 2: Get optimization hints
    println!("Example 2: Optimization Hints");
    println!("-------------------------------");

    let hints = OptimizationHints::for_tensor(&tensor);
    println!("Use SIMD: {}", hints.use_simd);
    println!("Use Parallel: {}", hints.use_parallel);
    println!("Make Contiguous: {}", hints.make_contiguous);
    println!("In-place Capable: {}", hints.in_place_capable);
    println!("Precision: {:?}", hints.precision);
    println!();

    // Example 3: Analyze multiple tensors
    println!("Example 3: Batch Tensor Analysis");
    println!("----------------------------------");

    let t1 = Tensor::new(Type::F32, &[256, 256, 0, 0]);
    let t2 = Tensor::new(Type::Q4_0, &[512, 128, 0, 0]);
    let t3 = Tensor::new(Type::F32, &[1024, 1024, 0, 0]);

    let tensors: Vec<&Tensor> = vec![&t1, &t2, &t3];
    let analysis = BatchAnalysis::analyze_tensors(&tensors);

    println!("Total tensors: {}", analysis.tensor_count);
    println!("SIMD-capable: {}", analysis.simd_count);
    println!("Parallel-capable: {}", analysis.parallel_count);
    println!("Non-contiguous: {}", analysis.non_contiguous_count);
    println!("Quantized: {}", analysis.quantized_count);
    println!("Total elements: {}", analysis.total_elements);
    println!();

    println!("Recommendations:");
    for rec in analysis.recommendations() {
        println!("  - {}", rec);
    }
    println!();

    // Example 4: Compare different tensor types
    println!("Example 4: Type Comparison");
    println!("----------------------------");

    let types = vec![
        Type::F32,
        Type::F16,
        Type::BF16,
        Type::Q4_0,
        Type::Q8_0,
        Type::Q4_K,
        Type::Q8_K,
    ];

    for t in types {
        let tensor = Tensor::new(t, &[128, 128, 0, 0]);
        let traits = TensorTraits::analyze(&tensor);

        println!(
            "{:12}: alignment={:14}b, quantized={}, simd={}",
            t.name(),
            traits.alignment.bytes(),
            traits.data_type.is_quantized,
            traits.data_type.is_simd_capable()
        );
    }

    println!("\n=== Example Complete ===");
}
