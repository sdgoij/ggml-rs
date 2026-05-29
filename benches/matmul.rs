//! Matrix multiplication throughput benchmarks
//!
//! Benchmarks the f32 matmul implementation across various dimensions,
//! including native, transposed, and batched variants. This provides a
//! baseline for comparing single-operation performance and identifying
//! cache-boundary effects as matrix dimensions scale.
//!
//! ## What's Covered
//!
//! - **Matmul_f32 scaling** — M/K/N dimension sweeps
//! - **Matmul_transpose_f32** — transposed source variant
//! - **Matmul_atb_f32** — A * B^T (common in attention)
//! - **Batched matmul** — batched forward pass throughput
//! - **Small matrix edge cases** — where overhead dominates

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use ggml_rs::backend::cpu::matmul::{
    matmul_atb_f32, matmul_batch_f32, matmul_f32, matmul_transpose_f32,
};
use rand::Rng;

fn generate_random_f32_slice(size: usize) -> Vec<f32> {
    let mut rng = rand::thread_rng();
    (0..size).map(|_| rng.gen_range(-1.0..1.0)).collect()
}

// ============================================================================
// F32 Matmul Scaling Benchmarks
// ============================================================================

fn benchmark_matmul_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("matmul_f32/scaling");

    let configs = vec![
        ("64x64x64", 64i64, 64i64, 64i64),
        ("128x128x128", 128i64, 128i64, 128i64),
        ("256x256x256", 256i64, 256i64, 256i64),
        ("512x512x512", 512i64, 512i64, 512i64),
        ("1024x1024x1024", 1024i64, 1024i64, 1024i64),
    ];

    for (label, m, k, n) in configs {
        let a = generate_random_f32_slice((m * k) as usize);
        let b = generate_random_f32_slice((k * n) as usize);
        let c_size = (m * n) as usize;

        let a_ne = [m, k, 0, 0];
        let b_ne = [k, n, 0, 0];

        group.bench_function(BenchmarkId::new("gemm", label), |bench| {
            bench.iter_batched(
                || vec![0.0f32; c_size],
                |mut c| {
                    matmul_f32(&a, &a_ne, &b, &b_ne, &mut c);
                    black_box(c);
                },
                criterion::BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

// ============================================================================
// Transposed Matmul Benchmarks
// ============================================================================

fn benchmark_matmul_transpose_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("matmul_transpose/scaling");

    let configs = vec![
        ("64x64x64", 64i64, 64i64, 64i64),
        ("128x128x128", 128i64, 128i64, 128i64),
        ("256x256x256", 256i64, 256i64, 256i64),
        ("512x512x512", 512i64, 512i64, 512i64),
    ];

    for (label, m, k, n) in configs {
        let a = generate_random_f32_slice((m * k) as usize);
        let b = generate_random_f32_slice((k * n) as usize);
        let c_size = (m * n) as usize;

        let a_ne = [m, k, 0, 0];
        let b_ne = [k, n, 0, 0];

        group.bench_function(BenchmarkId::new("gemm_transpose_a", label), |bench| {
            bench.iter_batched(
                || vec![0.0f32; c_size],
                |mut c| {
                    matmul_transpose_f32(&a, &a_ne, &b, &b_ne, &mut c);
                    black_box(c);
                },
                criterion::BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

// ============================================================================
// A * B^T Benchmarks (Attention-style)
// ============================================================================

fn benchmark_atb_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("matmul_atb/scaling");

    // QK^T pattern: query sequence x head_dim x key sequence
    let configs = vec![
        ("16x64x16", 16i64, 64i64, 16i64),
        ("32x128x32", 32i64, 128i64, 32i64),
        ("64x256x64", 64i64, 256i64, 64i64),
        ("128x512x128", 128i64, 512i64, 128i64),
    ];

    for (label, q_len, head_dim, k_len) in configs {
        let a = generate_random_f32_slice((q_len * head_dim) as usize);
        let b = generate_random_f32_slice((k_len * head_dim) as usize);
        let c_size = (q_len * k_len) as usize;

        let a_ne = [q_len, head_dim, 0, 0];
        let b_ne = [k_len, head_dim, 0, 0];

        group.bench_function(BenchmarkId::new("atb", label), |bench| {
            bench.iter_batched(
                || vec![0.0f32; c_size],
                |mut c| {
                    matmul_atb_f32(&a, &a_ne, &b, &b_ne, &mut c);
                    black_box(c);
                },
                criterion::BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

// ============================================================================
// Batched Matmul Benchmarks
// ============================================================================

fn benchmark_batched_matmul(c: &mut Criterion) {
    let mut group = c.benchmark_group("matmul_batch/scaling");

    let m = 64i64;
    let k = 128i64;
    let n = 64i64;
    let batch_sizes = vec![1, 2, 4, 8, 16, 32];

    for batch in batch_sizes {
        let a = generate_random_f32_slice(batch as usize * (m * k) as usize);
        let b = generate_random_f32_slice(batch as usize * (k * n) as usize);
        let c_size = batch as usize * (m * n) as usize;

        group.bench_function(
            BenchmarkId::new("batch", format!("{}x{}x{}x{}", m, k, n, batch)),
            |bench| {
                bench.iter_batched(
                    || vec![0.0f32; c_size],
                    |mut c| {
                        matmul_batch_f32(&a, &b, &mut c, m, k, n, batch as usize);
                        black_box(c);
                    },
                    criterion::BatchSize::SmallInput,
                );
            },
        );
    }

    group.finish();
}

// ============================================================================
// Small Matrix Edge Cases
// ============================================================================

fn benchmark_small_matmul(c: &mut Criterion) {
    let mut group = c.benchmark_group("matmul_f32/small_matrices");

    let k: i64 = 64;
    let n: i64 = 64;
    let m_sizes = vec![1, 2, 4, 8, 16, 32];

    for m in m_sizes {
        let a = generate_random_f32_slice((m * k) as usize);
        let b = generate_random_f32_slice((k * n) as usize);
        let c_size = (m * n) as usize;

        let a_ne = [m, k, 0, 0];
        let b_ne = [k, n, 0, 0];

        group.bench_function(
            BenchmarkId::new("gemm", format!("{}x{}x{}", m, k, n)),
            |bench| {
                bench.iter_batched(
                    || vec![0.0f32; c_size],
                    |mut c| {
                        matmul_f32(&a, &a_ne, &b, &b_ne, &mut c);
                        black_box(c);
                    },
                    criterion::BatchSize::SmallInput,
                );
            },
        );
    }

    group.finish();
}

// ============================================================================
// K-dimension Sweep (typical transformer pattern)
// ============================================================================

fn benchmark_k_sweep(c: &mut Criterion) {
    let mut group = c.benchmark_group("matmul_f32/k_sweep");

    let m: i64 = 128;
    let n: i64 = 128;
    let k_values = vec![32, 64, 128, 256, 512, 1024, 2048, 4096];

    for k in k_values {
        let a = generate_random_f32_slice((m * k) as usize);
        let b = generate_random_f32_slice((k * n) as usize);
        let c_size = (m * n) as usize;

        let a_ne = [m, k, 0, 0];
        let b_ne = [k, n, 0, 0];

        group.bench_function(
            BenchmarkId::new("gemm", format!("{}x{}x{}", m, k, n)),
            |bench| {
                bench.iter_batched(
                    || vec![0.0f32; c_size],
                    |mut c| {
                        matmul_f32(&a, &a_ne, &b, &b_ne, &mut c);
                        black_box(c);
                    },
                    criterion::BatchSize::SmallInput,
                );
            },
        );
    }

    group.finish();
}

criterion_group!(
    name = matmul_benches;
    config = Criterion::default()
        .sample_size(10)
        .with_plots();
    targets =
        benchmark_matmul_scaling,
        benchmark_matmul_transpose_scaling,
        benchmark_atb_scaling,
        benchmark_batched_matmul,
        benchmark_small_matmul,
        benchmark_k_sweep
);

criterion_main!(matmul_benches);
