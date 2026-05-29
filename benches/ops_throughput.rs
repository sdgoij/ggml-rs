//! Per-operation throughput benchmarks
//!
//! Measures throughput of individual operation categories: unary activations,
//! binary ops, reductions, and normalization. Provides granular insight into
//! which operations are compute-bound vs. memory-bound.
//!
//! ## What's Covered
//!
//! - **Unary activation functions** — relu, sigmoid, gelu, tanh, silu, etc.
//! - **Binary operations** — add, sub, mul, div, max, min, select
//! - **Reduction operations** — sum, mean, softmax, argmax, cumsum
//! - **Normalization operations** — layer_norm, rms_norm, l2_norm

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use ggml_rs::backend::cpu::binary_ops::execute_binary;
use ggml_rs::backend::cpu::normalization::execute_normalization;
use ggml_rs::backend::cpu::reduction_ops::execute_reduction;
use ggml_rs::backend::cpu::tensor_ops::set_tensor;
use ggml_rs::backend::cpu::unary_ops::execute_unary;
use ggml_rs::types::NormalizationOp;
use ggml_rs::types::{BinaryOp, ReductionOp, Type, UnaryOp};
use ggml_rs::Tensor;
use rand::Rng;

fn generate_random_f32_slice(size: usize) -> Vec<f32> {
    let mut rng = rand::thread_rng();
    (0..size).map(|_| rng.gen_range(-1.0..1.0)).collect()
}

/// Create a temporary tensor backed by raw data
fn make_tensor(data: &[f32], ne: &[i64; 4], type_: Type) -> Tensor {
    let data_ptr = data.as_ptr() as *mut std::ffi::c_void;
    let type_size = type_.type_size();
    Tensor {
        type_,
        data: data_ptr,
        ne: *ne,
        nb: [type_size as usize, type_size * ne[0] as usize, 0, 0],
        op: ggml_rs::Op::Custom,
        op_params: [0; 64],
        flags: 0,
        src: [std::ptr::null_mut(); 10],
        view_src: std::ptr::null_mut(),
        view_offs: 0,
        name: [0u8; 64],
        extra: std::ptr::null_mut(),
        padding: [0u8; 8],
        grad: std::ptr::null_mut(),
        prev: std::ptr::null_mut(),
        persistent: false,
        custom_op: std::ptr::null_mut(),
        custom_params: [0; 64],
    }
}

// ============================================================================
// Unary Activation Throughput
// ============================================================================

fn benchmark_unary_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("ops/activation");

    let n_elements = 1024 * 1024; // 1M elements
    let _data = generate_random_f32_slice(n_elements);
    let mut output = vec![0.0f32; n_elements];

    let ops = vec![
        UnaryOp::Absolute,
        UnaryOp::Sign,
        UnaryOp::Negate,
        UnaryOp::Step,
        UnaryOp::Tanh,
        UnaryOp::ELU,
        UnaryOp::ReLU,
        UnaryOp::Sigmoid,
        UnaryOp::GELU,
        UnaryOp::GELUQuick,
        UnaryOp::SiLU,
        UnaryOp::HardSwish,
        UnaryOp::Exp,
        UnaryOp::Softplus,
        UnaryOp::Reciprocal,
    ];

    for op in ops {
        group.bench_function(
            BenchmarkId::new(op.name(), format!("{} elements", n_elements)),
            |bench| {
                let mut dst = make_tensor(&mut output, &[n_elements as i64, 1, 0, 0], Type::F32);

                bench.iter(|| {
                    black_box(set_tensor(&mut dst, 0.0));
                    execute_unary(&mut dst, op);
                    black_box(&dst);
                });
            },
        );
    }

    group.finish();
}

// ============================================================================
// Binary Operation Throughput
// ============================================================================

fn benchmark_binary_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("ops/binary");

    let n_elements = 1024 * 1024;
    let a = generate_random_f32_slice(n_elements);
    let b = generate_random_f32_slice(n_elements);
    let mut output = vec![0.0f32; n_elements];

    let ops = vec![
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Max,
        BinaryOp::Min,
    ];

    for op in ops {
        group.bench_function(
            BenchmarkId::new(op.name(), format!("{} elements", n_elements)),
            |bench| {
                let src0 = make_tensor(&a, &[n_elements as i64, 1, 0, 0], Type::F32);
                let src1 = make_tensor(&b, &[n_elements as i64, 1, 0, 0], Type::F32);
                let mut dst = make_tensor(&mut output, &[n_elements as i64, 1, 0, 0], Type::F32);

                bench.iter(|| {
                    black_box(set_tensor(&mut dst, 0.0));
                    execute_binary(&mut dst, op, &src0, &src1);
                    black_box(&dst);
                });
            },
        );
    }

    group.finish();
}

// ============================================================================
// Reduction Operation Throughput
// ============================================================================

fn benchmark_reduction_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("ops/reduction");

    let n_elements = 1024 * 1024;
    let data = generate_random_f32_slice(n_elements);
    let src = make_tensor(&data, &[n_elements as i64, 1, 0, 0], Type::F32);

    let ops = vec![
        ("sum", ReductionOp::Sum),
        ("mean", ReductionOp::Mean),
        ("softmax", ReductionOp::Softmax),
    ];

    for (name, op) in ops {
        group.bench_function(
            BenchmarkId::new(name, format!("{} elements", n_elements)),
            |bench| {
                let mut dst = make_tensor(&mut vec![0.0f32; 1], &[1, 1, 0, 0], Type::F32);

                bench.iter(|| {
                    execute_reduction(&mut dst, op, &src);
                    black_box(&dst);
                });
            },
        );
    }

    group.finish();
}

// ============================================================================
// Normalization Operation Throughput
// ============================================================================

fn benchmark_normalization_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("ops/normalization");

    let dim: i64 = 512;
    let batch: i64 = 32;
    let n_elements = (batch * dim) as usize;
    let data = generate_random_f32_slice(n_elements);
    let src = make_tensor(&data, &[dim, batch, 0, 0], Type::F32);

    let ops = vec![
        ("layer_norm", NormalizationOp::LayerNorm),
        ("rms_norm", NormalizationOp::RMSNorm),
        ("l2_norm", NormalizationOp::L2Norm),
    ];

    for (name, op) in ops {
        group.bench_function(
            BenchmarkId::new(name, format!("dim={} batch={}", dim, batch)),
            |bench| {
                let mut dst = make_tensor(
                    &mut vec![0.0f32; batch as usize],
                    &[1, batch, 0, 0],
                    Type::F32,
                );

                bench.iter(|| {
                    execute_normalization(&mut dst, op, &src, 1e-5);
                    black_box(&dst);
                });
            },
        );
    }

    group.finish();
}

// ============================================================================
// Operation Scaling — dimension sweep for compute-bound ops
// ============================================================================

fn benchmark_unary_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("ops/activation/scaling");

    let op = UnaryOp::Sigmoid;
    let sizes = vec![1024, 4096, 16384, 65536, 262144, 1048576];

    for n in sizes {
        let mut output = vec![0.0f32; n];
        let mut dst = make_tensor(&mut output, &[n as i64, 1, 0, 0], Type::F32);

        group.bench_function(
            BenchmarkId::new(op.name(), format!("{} elements", n)),
            |bench| {
                bench.iter(|| {
                    black_box(set_tensor(&mut dst, 0.0));
                    execute_unary(&mut dst, op);
                    black_box(&dst);
                });
            },
        );
    }

    group.finish();
}

fn benchmark_binary_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("ops/binary/scaling");

    let op = BinaryOp::Mul;
    let sizes = vec![1024, 4096, 16384, 65536, 262144, 1048576];

    for n in sizes {
        let a = generate_random_f32_slice(n);
        let b = generate_random_f32_slice(n);
        let mut output = vec![0.0f32; n];
        let src0 = make_tensor(&a, &[n as i64, 1, 0, 0], Type::F32);
        let src1 = make_tensor(&b, &[n as i64, 1, 0, 0], Type::F32);
        let mut dst = make_tensor(&mut output, &[n as i64, 1, 0, 0], Type::F32);

        group.bench_function(
            BenchmarkId::new(op.name(), format!("{} elements", n)),
            |bench| {
                bench.iter(|| {
                    black_box(set_tensor(&mut dst, 0.0));
                    execute_binary(&mut dst, op, &src0, &src1);
                    black_box(&dst);
                });
            },
        );
    }

    group.finish();
}

criterion_group!(
    name = ops_throughput_benches;
    config = Criterion::default()
        .sample_size(10)
        .with_plots();
    targets =
        benchmark_unary_throughput,
        benchmark_binary_throughput,
        benchmark_reduction_throughput,
        benchmark_normalization_throughput,
        benchmark_unary_scaling,
        benchmark_binary_scaling
);

criterion_main!(ops_throughput_benches);
