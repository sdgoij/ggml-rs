//! Benchmarks for quantized matrix multiplication operations.
//!
//! These benchmarks compare repacked vs. non-repacked paths for quantized
//! GEMM operations to validate cache performance improvements.
//!
//! ## What's Covered
//!
//! - **Repack overhead** — Q4_K, Q5_K, Q6_K, Q2_K, IQ4_NL repack speed
//! - **Repacked matmul** — 8x8, 8x4, 4x8 layouts for K-family types
//! - **End-to-end with_repack** — combined repack+matmul dispatch functions
//! - **Multi-size scaling** — how cache effects vary with matrix dimensions
//! - **GEMV (vector) paths** — 16x1 layout for vector operations
//! - **New repack types** — BlockQ4_Kx4, BlockQ5_Kx4, BlockQ6_Kx4 layouts
//! - **IQ4_NL repack** — indirect quantization format repack performance

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use ggml_rs::backend::cpu::matmul::{
    matmul_q2_k_f32, matmul_q2_k_repacked_f32, matmul_q2_k_with_repack, matmul_q4_k_f32,
    matmul_q4_k_repacked_4x8_f32, matmul_q4_k_repacked_f32, matmul_q4_k_with_repack,
    matmul_q5_k_repacked_4x8_f32, matmul_q5_k_repacked_f32, matmul_q5_k_with_repack,
    matmul_q6_k_f32, matmul_q6_k_repacked_4x8_f32, matmul_q6_k_repacked_f32,
    matmul_q6_k_with_repack,
};
use ggml_rs::backend::cpu::repack::{
    repack_iq4_nl_to_iq4_nlx16, repack_iq4_nl_to_iq4_nlx4, repack_iq4_nl_to_iq4_nlx8,
    repack_mxfp4_to_mxfp4x4, repack_mxfp4_to_mxfp4x8, repack_q2_k_to_q2_kx16,
    repack_q2_k_to_q2_kx8, repack_q4_k_to_q4_kx16, repack_q4_k_to_q4_kx4, repack_q4_k_to_q4_kx8,
    repack_q5_k_to_q5_kx16, repack_q5_k_to_q5_kx4, repack_q5_k_to_q5_kx8, repack_q6_k_to_q6_kx4,
    repack_q6_k_to_q6_kx8, BlockIQ4NLx16, BlockIQ4NLx4, BlockIQ4NLx8, BlockMXFP4x4, BlockMXFP4x8,
    BlockQ2_Kx16, BlockQ2_Kx8, BlockQ4_Kx16, BlockQ4_Kx4, BlockQ4_Kx8, BlockQ5_Kx16, BlockQ5_Kx4,
    BlockQ5_Kx8, BlockQ6_Kx4, BlockQ6_Kx8,
};
use ggml_rs::types::quant::{BlockQ2_K, BlockQ4_K, BlockQ5_K, BlockQ6_K};
use rand::Rng;

fn generate_random_f32_slice(size: usize) -> Vec<f32> {
    let mut rng = rand::thread_rng();
    (0..size).map(|_| rng.gen_range(-1.0..1.0)).collect()
}

fn generate_random_u8_slice(size: usize) -> Vec<u8> {
    let mut rng = rand::thread_rng();
    (0..size).map(|_| rng.gen()).collect()
}

fn benchmark_q4_k_repack(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantized_repack/Q4_K");

    // Benchmark repack to 8x8 format
    group.bench_function(BenchmarkId::new("repack_8x8", "1024x256"), |b| {
        let m: i64 = 1024;
        let k: i64 = 256;
        let nblocks = (m as usize + BlockQ4_K::N - 1) / BlockQ4_K::N;

        let a = generate_random_u8_slice(nblocks * 74);
        let n_repacked = (m as usize + 8 - 1) / 8;
        let dst_template = vec![BlockQ4_Kx8::default(); n_repacked];

        let ne = &[m, k, 0, 0];
        let nb = &[74, 74 * m as usize, 0, 0];

        b.iter(|| {
            let mut dst = dst_template.clone();
            repack_q4_k_to_q4_kx8(&a, ne, nb, &mut dst);
            black_box(dst);
        });
    });

    // Benchmark repack to 4x8 format
    group.bench_function(BenchmarkId::new("repack_4x8", "1024x256"), |b| {
        let m: i64 = 1024;
        let k: i64 = 256;
        let nblocks = (m as usize + BlockQ4_K::N - 1) / BlockQ4_K::N;

        let a = generate_random_u8_slice(nblocks * 74);
        let n_repacked = (m as usize + 4 - 1) / 4;
        let dst_template = vec![BlockQ4_Kx4::default(); n_repacked];

        let ne = &[m, k, 0, 0];
        let nb = &[74, 74 * m as usize, 0, 0];

        b.iter(|| {
            let mut dst = dst_template.clone();
            repack_q4_k_to_q4_kx4(&a, ne, nb, &mut dst);
            black_box(dst);
        });
    });

    group.finish();
}

fn benchmark_q5_k_repack(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantized_repack/Q5_K");

    group.bench_function(BenchmarkId::new("repack_8x4", "1024x256"), |b| {
        let m: i64 = 1024;
        let k: i64 = 256;
        let nblocks = (m as usize + BlockQ5_K::N - 1) / BlockQ5_K::N;

        let a = generate_random_u8_slice(nblocks * 78);
        let n_repacked = (m as usize + 8 - 1) / 8;
        let dst_template = vec![BlockQ5_Kx8::default(); n_repacked];

        let ne = &[m, k, 0, 0];
        let nb = &[78, 78 * m as usize, 0, 0];

        b.iter(|| {
            let mut dst = dst_template.clone();
            repack_q5_k_to_q5_kx8(&a, ne, nb, &mut dst);
            black_box(dst);
        });
    });

    group.finish();
}

fn benchmark_q6_k_repack(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantized_repack/Q6_K");

    group.bench_function(BenchmarkId::new("repack_8x4", "1024x256"), |b| {
        let m: i64 = 1024;
        let k: i64 = 256;
        let nblocks = (m as usize + BlockQ6_K::N - 1) / BlockQ6_K::N;

        let a = generate_random_u8_slice(nblocks * 138);
        let n_repacked = (m as usize + 8 - 1) / 8;
        let dst_template = vec![BlockQ6_Kx8::default(); n_repacked];

        let ne = &[m, k, 0, 0];
        let nb = &[138, 138 * m as usize, 0, 0];

        b.iter(|| {
            let mut dst = dst_template.clone();
            repack_q6_k_to_q6_kx8(&a, ne, nb, &mut dst);
            black_box(dst);
        });
    });

    group.finish();
}

fn benchmark_q4_k_matmul(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantized_matmul/Q4_K");

    // Non-repacked path
    group.bench_function(BenchmarkId::new("gemm_native", "128x1024x256"), |bench| {
        let m: i64 = 128;
        let k: i64 = 1024;
        let n: i64 = 256;

        let nblocks_k = (k as usize + BlockQ4_K::N - 1) / BlockQ4_K::N;
        let a = generate_random_u8_slice(nblocks_k * 74);
        let b_data = generate_random_f32_slice((k * n) as usize);
        let c_size = (m * n) as usize;

        let a_ne = &[m, k, 0, 0];
        let b_ne = &[k, n, 0, 0];

        bench.iter_batched(
            || vec![0.0f32; c_size],
            |mut c| {
                matmul_q4_k_f32(&a, a_ne, &b_data, b_ne, &mut c, BlockQ4_K::N);
                black_box(c);
            },
            criterion::BatchSize::SmallInput,
        );
    });

    // Repacked path (8x8)
    group.bench_function(
        BenchmarkId::new("gemm_repacked_8x8", "128x1024x256"),
        |bench| {
            let m: i64 = 128;
            let k: i64 = 1024;
            let n: i64 = 256;

            let nblocks_k = (k as usize + BlockQ4_K::N - 1) / BlockQ4_K::N;
            let a_native = generate_random_u8_slice(nblocks_k * 74);

            let n_repacked = (m as usize + 8 - 1) / 8;
            let repacked_a_template = vec![BlockQ4_Kx8::default(); n_repacked];
            let a_ne = &[m, k, 0, 0];
            let nb = &[74, 74 * m as usize, 0, 0];
            let repacked_a = {
                let mut tmp = repacked_a_template.clone();
                repack_q4_k_to_q4_kx8(&a_native, a_ne, nb, &mut tmp);
                tmp
            };

            let b_data = generate_random_f32_slice((k * n) as usize);
            let c_size = (m * n) as usize;

            bench.iter_batched(
                || vec![0.0f32; c_size],
                |mut c| {
                    matmul_q4_k_repacked_f32(
                        &repacked_a,
                        &b_data,
                        &[k, n, 0, 0],
                        &mut c,
                        m as usize,
                        n as usize,
                        k as usize,
                    );
                    black_box(c);
                },
                criterion::BatchSize::SmallInput,
            );
        },
    );

    // Repacked path (4x8)
    group.bench_function(
        BenchmarkId::new("gemm_repacked_4x8", "128x1024x256"),
        |bench| {
            let m: i64 = 128;
            let k: i64 = 1024;
            let n: i64 = 256;

            let nblocks_k = (k as usize + BlockQ4_K::N - 1) / BlockQ4_K::N;
            let a_native = generate_random_u8_slice(nblocks_k * 74);

            let n_repacked = (m as usize + 4 - 1) / 4;
            let repacked_a_template = vec![BlockQ4_Kx4::default(); n_repacked];
            let a_ne = &[m, k, 0, 0];
            let nb = &[74, 74 * m as usize, 0, 0];
            let repacked_a = {
                let mut tmp = repacked_a_template.clone();
                repack_q4_k_to_q4_kx4(&a_native, a_ne, nb, &mut tmp);
                tmp
            };

            let b_data = generate_random_f32_slice((k * n) as usize);
            let c_size = (m * n) as usize;

            bench.iter_batched(
                || vec![0.0f32; c_size],
                |mut c| {
                    matmul_q4_k_repacked_4x8_f32(
                        &repacked_a,
                        &b_data,
                        &[k, n, 0, 0],
                        &mut c,
                        m as usize,
                        n as usize,
                        k as usize,
                    );
                    black_box(c);
                },
                criterion::BatchSize::SmallInput,
            );
        },
    );

    group.finish();
}

fn benchmark_q5_k_matmul(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantized_matmul/Q5_K");

    // Repacked path (only repacked version available)
    group.bench_function(
        BenchmarkId::new("gemm_repacked_8x4", "128x1024x256"),
        |bench| {
            let m: i64 = 128;
            let k: i64 = 1024;
            let n: i64 = 256;

            let nblocks_k = (k as usize + BlockQ5_K::N - 1) / BlockQ5_K::N;
            let a_native = generate_random_u8_slice(nblocks_k * 78);

            let n_repacked = (m as usize + 8 - 1) / 8;
            let repacked_a_template = vec![BlockQ5_Kx8::default(); n_repacked];
            let a_ne = &[m, k, 0, 0];
            let nb = &[78, 78 * m as usize, 0, 0];
            let repacked_a = {
                let mut tmp = repacked_a_template.clone();
                repack_q5_k_to_q5_kx8(&a_native, a_ne, nb, &mut tmp);
                tmp
            };

            let b_data = generate_random_f32_slice((k * n) as usize);
            let c_size = (m * n) as usize;

            bench.iter_batched(
                || vec![0.0f32; c_size],
                |mut c| {
                    matmul_q5_k_repacked_f32(
                        &repacked_a,
                        &b_data,
                        &[k, n, 0, 0],
                        &mut c,
                        m as usize,
                        n as usize,
                        k as usize,
                    );
                    black_box(c);
                },
                criterion::BatchSize::SmallInput,
            );
        },
    );

    group.finish();
}

fn benchmark_q6_k_matmul(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantized_matmul/Q6_K");

    // Non-repacked path
    group.bench_function(BenchmarkId::new("gemm_native", "128x1024x256"), |bench| {
        let m: i64 = 128;
        let k: i64 = 1024;
        let n: i64 = 256;

        let nblocks_k = (k as usize + BlockQ6_K::N - 1) / BlockQ6_K::N;
        let a = generate_random_u8_slice(nblocks_k * 138);
        let b_data = generate_random_f32_slice((k * n) as usize);
        let c_size = (m * n) as usize;

        let a_ne = &[m, k, 0, 0];
        let b_ne = &[k, n, 0, 0];

        bench.iter_batched(
            || vec![0.0f32; c_size],
            |mut c| {
                matmul_q6_k_f32(&a, a_ne, &b_data, b_ne, &mut c, BlockQ6_K::N);
                black_box(c);
            },
            criterion::BatchSize::SmallInput,
        );
    });

    // Repacked path
    group.bench_function(
        BenchmarkId::new("gemm_repacked_8x4", "128x1024x256"),
        |bench| {
            let m: i64 = 128;
            let k: i64 = 1024;
            let n: i64 = 256;

            let nblocks_k = (k as usize + BlockQ6_K::N - 1) / BlockQ6_K::N;
            let a_native = generate_random_u8_slice(nblocks_k * 138);

            let n_repacked = (m as usize + 8 - 1) / 8;
            let repacked_a_template = vec![BlockQ6_Kx8::default(); n_repacked];
            let a_ne = &[m, k, 0, 0];
            let nb = &[138, 138 * m as usize, 0, 0];
            let repacked_a = {
                let mut tmp = repacked_a_template.clone();
                repack_q6_k_to_q6_kx8(&a_native, a_ne, nb, &mut tmp);
                tmp
            };

            let b_data = generate_random_f32_slice((k * n) as usize);
            let c_size = (m * n) as usize;

            bench.iter_batched(
                || vec![0.0f32; c_size],
                |mut c| {
                    matmul_q6_k_repacked_f32(
                        &repacked_a,
                        &b_data,
                        &[k, n, 0, 0],
                        &mut c,
                        m as usize,
                        n as usize,
                        k as usize,
                    );
                    black_box(c);
                },
                criterion::BatchSize::SmallInput,
            );
        },
    );

    group.finish();
}

fn benchmark_cache_performance(c: &mut Criterion) {
    let mut group = c.benchmark_group("cache_performance");

    // Test different matrix sizes to show cache effects
    let sizes = vec![64, 128, 256, 512, 1024];

    for size in sizes {
        group.bench_function(
            BenchmarkId::new("repack_overhead", format!("{}x256", size)),
            |b| {
                let k: i64 = 256;
                let nblocks = (size + BlockQ4_K::N - 1) / BlockQ4_K::N;

                let a = generate_random_u8_slice(nblocks * 74);
                let n_repacked = (size + 8 - 1) / 8;
                let dst_template = vec![BlockQ4_Kx8::default(); n_repacked];

                let ne = &[size as i64, k, 0, 0];
                let nb = &[74, 74 * size, 0, 0];

                b.iter(|| {
                    let mut dst = dst_template.clone();
                    repack_q4_k_to_q4_kx8(&a, ne, nb, &mut dst);
                    black_box(dst);
                });
            },
        );
    }

    group.finish();
}

// ============================================================================
// Q2_K Repack Benchmarks
// ============================================================================

fn benchmark_q2_k_repack(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantized_repack/Q2_K");

    // Benchmark repack to 8x8 format
    group.bench_function(BenchmarkId::new("repack_8x8", "1024x256"), |b| {
        let m: i64 = 1024;
        let k: i64 = 256;
        let nblocks = (m as usize + BlockQ2_K::N - 1) / BlockQ2_K::N;

        let a = generate_random_u8_slice(nblocks * BlockQ2_K::SIZE);
        let n_repacked = (m as usize + 8 - 1) / 8;
        let dst_template = vec![BlockQ2_Kx8::default(); n_repacked];

        let ne = &[m, k, 0, 0];
        let nb = &[BlockQ2_K::SIZE, BlockQ2_K::SIZE * m as usize, 0, 0];

        b.iter(|| {
            let mut dst = dst_template.clone();
            repack_q2_k_to_q2_kx8(&a, ne, nb, &mut dst);
            black_box(dst);
        });
    });

    // Benchmark repack to 16x1 (GEMV) format
    group.bench_function(BenchmarkId::new("repack_16x1", "1024x256"), |b| {
        let m: i64 = 1024;
        let k: i64 = 256;
        let nblocks = (m as usize + BlockQ2_K::N - 1) / BlockQ2_K::N;

        let a = generate_random_u8_slice(nblocks * BlockQ2_K::SIZE);
        let n_repacked = (m as usize + 16 - 1) / 16;
        let dst_template = vec![BlockQ2_Kx16::default(); n_repacked];

        let ne = &[m, k, 0, 0];
        let nb = &[BlockQ2_K::SIZE, BlockQ2_K::SIZE * m as usize, 0, 0];

        b.iter(|| {
            let mut dst = dst_template.clone();
            repack_q2_k_to_q2_kx16(&a, ne, nb, &mut dst);
            black_box(dst);
        });
    });

    group.finish();
}

// ============================================================================
// Q2_K Matmul Benchmarks
// ============================================================================

fn benchmark_q2_k_matmul(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantized_matmul/Q2_K");

    // Native (non-repacked) path
    group.bench_function(BenchmarkId::new("gemm_native", "128x1024x256"), |bench| {
        let m: i64 = 128;
        let k: i64 = 1024;
        let n: i64 = 256;

        let nblocks_k = (k as usize + BlockQ2_K::N - 1) / BlockQ2_K::N;
        let a = generate_random_u8_slice(nblocks_k * BlockQ2_K::SIZE);
        let b_data = generate_random_f32_slice((k * n) as usize);
        let c_size = (m * n) as usize;

        let a_ne = &[m, k, 0, 0];
        let b_ne = &[k, n, 0, 0];

        bench.iter_batched(
            || vec![0.0f32; c_size],
            |mut c| {
                matmul_q2_k_f32(&a, a_ne, &b_data, b_ne, &mut c, BlockQ2_K::N);
                black_box(c);
            },
            criterion::BatchSize::SmallInput,
        );
    });

    // Repacked path (8x8)
    group.bench_function(
        BenchmarkId::new("gemm_repacked_8x8", "128x1024x256"),
        |bench| {
            let m: i64 = 128;
            let k: i64 = 1024;
            let n: i64 = 256;

            let nblocks_k = (k as usize + BlockQ2_K::N - 1) / BlockQ2_K::N;
            let a_native = generate_random_u8_slice(nblocks_k * BlockQ2_K::SIZE);

            let n_repacked = (m as usize + 8 - 1) / 8;
            let repacked_a_template = vec![BlockQ2_Kx8::default(); n_repacked];
            let a_ne = &[m, k, 0, 0];
            let nb = &[BlockQ2_K::SIZE, BlockQ2_K::SIZE * m as usize, 0, 0];
            let repacked_a = {
                let mut tmp = repacked_a_template.clone();
                repack_q2_k_to_q2_kx8(&a_native, a_ne, nb, &mut tmp);
                tmp
            };

            let b_data = generate_random_f32_slice((k * n) as usize);
            let c_size = (m * n) as usize;

            bench.iter_batched(
                || vec![0.0f32; c_size],
                |mut c| {
                    matmul_q2_k_repacked_f32(
                        &repacked_a,
                        &b_data,
                        &[k, n, 0, 0],
                        &mut c,
                        m as usize,
                        n as usize,
                        k as usize,
                    );
                    black_box(c);
                },
                criterion::BatchSize::SmallInput,
            );
        },
    );

    // End-to-end with_repack function
    group.bench_function(
        BenchmarkId::new("gemm_with_repack", "128x1024x256"),
        |bench| {
            let m: i64 = 128;
            let k: i64 = 1024;
            let n: i64 = 256;

            let nblocks_k = (k as usize + BlockQ2_K::N - 1) / BlockQ2_K::N;
            let a = generate_random_u8_slice(nblocks_k * BlockQ2_K::SIZE);
            let b_data = generate_random_f32_slice((k * n) as usize);
            let c_size = (m * n) as usize;

            let a_ne = &[m, k, 0, 0];
            let b_ne = &[k, n, 0, 0];
            let a_nb = &[BlockQ2_K::SIZE, BlockQ2_K::SIZE * m as usize, 0, 0];

            bench.iter_batched(
                || vec![0.0f32; c_size],
                |mut c| {
                    let _ = matmul_q2_k_with_repack(&a, a_ne, a_nb, &b_data, b_ne, &mut c, true);
                    black_box(c)
                },
                criterion::BatchSize::SmallInput,
            );
        },
    );

    group.finish();
}

// ============================================================================
// Q4_K 16x1 GEMV Benchmarks
// ============================================================================

fn benchmark_q4_k_gemv_repack(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantized_repack/Q4_K/GEMV");

    // Benchmark repack to 16x1 (GEMV) format
    group.bench_function(BenchmarkId::new("repack_16x1", "1024x256"), |b| {
        let m: i64 = 1024;
        let k: i64 = 256;
        let nblocks = (m as usize + BlockQ4_K::N - 1) / BlockQ4_K::N;

        let a = generate_random_u8_slice(nblocks * 74);
        let n_repacked = (m as usize + 16 - 1) / 16;
        let dst_template = vec![BlockQ4_Kx16::default(); n_repacked];

        let ne = &[m, k, 0, 0];
        let nb = &[74, 74 * m as usize, 0, 0];

        b.iter(|| {
            let mut dst = dst_template.clone();
            repack_q4_k_to_q4_kx16(&a, ne, nb, &mut dst);
            black_box(dst);
        });
    });

    group.finish();
}

fn benchmark_q5_k_gemv_repack(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantized_repack/Q5_K/GEMV");

    // Benchmark repack to 16x1 (GEMV) format
    group.bench_function(BenchmarkId::new("repack_16x1", "1024x256"), |b| {
        let m: i64 = 1024;
        let k: i64 = 256;
        let nblocks = (m as usize + BlockQ5_K::N - 1) / BlockQ5_K::N;

        let a = generate_random_u8_slice(nblocks * 78);
        let n_repacked = (m as usize + 16 - 1) / 16;
        let dst_template = vec![BlockQ5_Kx16::default(); n_repacked];

        let ne = &[m, k, 0, 0];
        let nb = &[78, 78 * m as usize, 0, 0];

        b.iter(|| {
            let mut dst = dst_template.clone();
            repack_q5_k_to_q5_kx16(&a, ne, nb, &mut dst);
            black_box(dst);
        });
    });

    group.finish();
}

// ============================================================================
// 4x8 Matmul Benchmarks (New Layouts)
// ============================================================================

fn benchmark_q4_k_matmul_4x8(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantized_matmul/Q4_K/4x8_layout");

    // Test different M sizes to show alignment effects
    let m_sizes = vec![32, 64, 128, 256];

    for m in m_sizes {
        group.bench_function(
            BenchmarkId::new("gemm_repacked_4x8", format!("{}x1024x256", m)),
            |bench| {
                let m: i64 = m;
                let k: i64 = 1024;
                let n: i64 = 256;

                let nblocks_k = (k as usize + BlockQ4_K::N - 1) / BlockQ4_K::N;
                let a_native = generate_random_u8_slice(nblocks_k * 74);

                let n_repacked = (m as usize + 4 - 1) / 4;
                let repacked_a_template = vec![BlockQ4_Kx4::default(); n_repacked];
                let a_ne = &[m, k, 0, 0];
                let nb = &[74, 74 * m as usize, 0, 0];
                let repacked_a = {
                    let mut tmp = repacked_a_template.clone();
                    repack_q4_k_to_q4_kx4(&a_native, a_ne, nb, &mut tmp);
                    tmp
                };

                let b_data = generate_random_f32_slice((k * n) as usize);
                let c_size = (m * n) as usize;

                bench.iter_batched(
                    || vec![0.0f32; c_size],
                    |mut c| {
                        matmul_q4_k_repacked_4x8_f32(
                            &repacked_a,
                            &b_data,
                            &[k, n, 0, 0],
                            &mut c,
                            m as usize,
                            n as usize,
                            k as usize,
                        );
                        black_box(c);
                    },
                    criterion::BatchSize::SmallInput,
                );
            },
        );
    }

    group.finish();
}

fn benchmark_q5_k_matmul_4x8(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantized_matmul/Q5_K/4x8_layout");

    let m_sizes = vec![32, 64, 128, 256];

    for m in m_sizes {
        group.bench_function(
            BenchmarkId::new("gemm_repacked_4x8", format!("{}x1024x256", m)),
            |bench| {
                let m: i64 = m;
                let k: i64 = 1024;
                let n: i64 = 256;

                let nblocks_k = (k as usize + BlockQ5_K::N - 1) / BlockQ5_K::N;
                let a_native = generate_random_u8_slice(nblocks_k * 78);

                let n_repacked = (m as usize + 4 - 1) / 4;
                let repacked_a_template = vec![BlockQ5_Kx4::default(); n_repacked];
                let a_ne = &[m, k, 0, 0];
                let nb = &[78, 78 * m as usize, 0, 0];
                let repacked_a = {
                    let mut tmp = repacked_a_template.clone();
                    repack_q5_k_to_q5_kx4(&a_native, a_ne, nb, &mut tmp);
                    tmp
                };

                let b_data = generate_random_f32_slice((k * n) as usize);
                let c_size = (m * n) as usize;

                bench.iter_batched(
                    || vec![0.0f32; c_size],
                    |mut c| {
                        matmul_q5_k_repacked_4x8_f32(
                            &repacked_a,
                            &b_data,
                            &[k, n, 0, 0],
                            &mut c,
                            m as usize,
                            n as usize,
                            k as usize,
                        );
                        black_box(c);
                    },
                    criterion::BatchSize::SmallInput,
                );
            },
        );
    }

    group.finish();
}

fn benchmark_q6_k_matmul_4x8(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantized_matmul/Q6_K/4x8_layout");

    let m_sizes = vec![32, 64, 128, 256];

    for m in m_sizes {
        group.bench_function(
            BenchmarkId::new("gemm_repacked_4x8", format!("{}x1024x256", m)),
            |bench| {
                let m: i64 = m;
                let k: i64 = 1024;
                let n: i64 = 256;

                let nblocks_k = (k as usize + BlockQ6_K::N - 1) / BlockQ6_K::N;
                let a_native = generate_random_u8_slice(nblocks_k * 138);

                let n_repacked = (m as usize + 4 - 1) / 4;
                let repacked_a_template = vec![BlockQ6_Kx4::default(); n_repacked];
                let a_ne = &[m, k, 0, 0];
                let nb = &[138, 138 * m as usize, 0, 0];
                let repacked_a = {
                    let mut tmp = repacked_a_template.clone();
                    repack_q6_k_to_q6_kx4(&a_native, a_ne, nb, &mut tmp);
                    tmp
                };

                let b_data = generate_random_f32_slice((k * n) as usize);
                let c_size = (m * n) as usize;

                bench.iter_batched(
                    || vec![0.0f32; c_size],
                    |mut c| {
                        matmul_q6_k_repacked_4x8_f32(
                            &repacked_a,
                            &b_data,
                            &[k, n, 0, 0],
                            &mut c,
                            m as usize,
                            n as usize,
                            k as usize,
                        );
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
// End-to-End with_repack Benchmarks
// ============================================================================

fn benchmark_with_repack_functions(c: &mut Criterion) {
    let mut group = c.benchmark_group("end_to_end/with_repack");

    // Test different matrix sizes
    let test_cases = vec![
        ("64x1024x256", 64i64, 1024i64, 256i64),
        ("128x1024x256", 128i64, 1024i64, 256i64),
        ("256x1024x256", 256i64, 1024i64, 256i64),
        ("512x1024x256", 512i64, 1024i64, 256i64),
        ("1024x1024x256", 1024i64, 1024i64, 256i64),
    ];

    for (label, m, k, n) in test_cases {
        // Q4_K with_repack
        {
            let nblocks_k = (k as usize + BlockQ4_K::N - 1) / BlockQ4_K::N;
            let a = generate_random_u8_slice(nblocks_k * 74);
            let b_data = generate_random_f32_slice((k * n) as usize);
            let c_size = (m * n) as usize;

            group.bench_function(BenchmarkId::new("Q4_K", label), |bench| {
                let a_ne = &[m, k, 0, 0];
                let b_ne = &[k, n, 0, 0];
                let a_nb = &[74, 74 * m as usize, 0, 0];

                bench.iter_batched(
                    || vec![0.0f32; c_size],
                    |mut c| {
                        match matmul_q4_k_with_repack(&a, a_ne, a_nb, &b_data, b_ne, &mut c, true) {
                            Ok(()) => black_box(c),
                            Err(_) => {
                                // Fallback path
                                black_box(c)
                            }
                        }
                    },
                    criterion::BatchSize::SmallInput,
                );
            });
        }

        // Q5_K with_repack
        {
            let nblocks_k = (k as usize + BlockQ5_K::N - 1) / BlockQ5_K::N;
            let a = generate_random_u8_slice(nblocks_k * 78);
            let b_data = generate_random_f32_slice((k * n) as usize);
            let c_size = (m * n) as usize;

            group.bench_function(BenchmarkId::new("Q5_K", label), |bench| {
                let a_ne = &[m, k, 0, 0];
                let b_ne = &[k, n, 0, 0];
                let a_nb = &[78, 78 * m as usize, 0, 0];

                bench.iter_batched(
                    || vec![0.0f32; c_size],
                    |mut c| match matmul_q5_k_with_repack(
                        &a, a_ne, a_nb, &b_data, b_ne, &mut c, true,
                    ) {
                        Ok(()) => black_box(c),
                        Err(_) => black_box(c),
                    },
                    criterion::BatchSize::SmallInput,
                );
            });
        }

        // Q6_K with_repack
        {
            let nblocks_k = (k as usize + BlockQ6_K::N - 1) / BlockQ6_K::N;
            let a = generate_random_u8_slice(nblocks_k * 138);
            let b_data = generate_random_f32_slice((k * n) as usize);
            let c_size = (m * n) as usize;

            group.bench_function(BenchmarkId::new("Q6_K", label), |bench| {
                let a_ne = &[m, k, 0, 0];
                let b_ne = &[k, n, 0, 0];
                let a_nb = &[138, 138 * m as usize, 0, 0];

                bench.iter_batched(
                    || vec![0.0f32; c_size],
                    |mut c| match matmul_q6_k_with_repack(
                        &a, a_ne, a_nb, &b_data, b_ne, &mut c, true,
                    ) {
                        Ok(()) => black_box(c),
                        Err(_) => black_box(c),
                    },
                    criterion::BatchSize::SmallInput,
                );
            });
        }
    }

    group.finish();
}

// ============================================================================
// IQ4_NL Repack Benchmarks
// ============================================================================

fn benchmark_iq4_nl_repack(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantized_repack/IQ4_NL");

    // Benchmark repack to 4x4 format
    group.bench_function(BenchmarkId::new("repack_4x4", "1024x256"), |b| {
        let m: i64 = 1024;
        let k: i64 = 256;
        let nblocks = (m as usize + 256 - 1) / 256;

        let a = generate_random_u8_slice(nblocks * 64);
        let n_repacked = (m as usize + 4 - 1) / 4;
        let dst_template = vec![BlockIQ4NLx4::default(); n_repacked];

        let ne = &[m, k, 0, 0];
        let nb = &[64, 64 * m as usize, 0, 0];

        b.iter(|| {
            let mut dst = dst_template.clone();
            repack_iq4_nl_to_iq4_nlx4(&a, ne, nb, &mut dst);
            black_box(dst);
        });
    });

    // Benchmark repack to 8x8 format
    group.bench_function(BenchmarkId::new("repack_8x8", "1024x256"), |b| {
        let m: i64 = 1024;
        let k: i64 = 256;
        let nblocks = (m as usize + 256 - 1) / 256;

        let a = generate_random_u8_slice(nblocks * 64);
        let n_repacked = (m as usize + 8 - 1) / 8;
        let dst_template = vec![BlockIQ4NLx8::default(); n_repacked];

        let ne = &[m, k, 0, 0];
        let nb = &[64, 64 * m as usize, 0, 0];

        b.iter(|| {
            let mut dst = dst_template.clone();
            repack_iq4_nl_to_iq4_nlx8(&a, ne, nb, &mut dst);
            black_box(dst);
        });
    });

    // Benchmark repack to 16x1 (GEMV) format
    group.bench_function(BenchmarkId::new("repack_16x1", "1024x256"), |b| {
        let m: i64 = 1024;
        let k: i64 = 256;
        let nblocks = (m as usize + 256 - 1) / 256;

        let a = generate_random_u8_slice(nblocks * 64);
        let n_repacked = (m as usize + 16 - 1) / 16;
        let dst_template = vec![BlockIQ4NLx16::default(); n_repacked];

        let ne = &[m, k, 0, 0];
        let nb = &[64, 64 * m as usize, 0, 0];

        b.iter(|| {
            let mut dst = dst_template.clone();
            repack_iq4_nl_to_iq4_nlx16(&a, ne, nb, &mut dst);
            black_box(dst);
        });
    });

    group.finish();
}

// ============================================================================
// MXFP4 Repack Benchmarks
// ============================================================================

fn benchmark_mxfp4_repack(c: &mut Criterion) {
    let mut group = c.benchmark_group("quantized_repack/MXFP4");

    // Benchmark repack to 4x4 format
    group.bench_function(BenchmarkId::new("repack_4x4", "1024x256"), |b| {
        let m: i64 = 1024;
        let k: i64 = 256;
        let nblocks = (m as usize + 256 - 1) / 256;

        let a = generate_random_u8_slice(nblocks * 72);
        let n_repacked = (m as usize + 4 - 1) / 4;
        let dst_template = vec![BlockMXFP4x4::default(); n_repacked];

        let ne = &[m, k, 0, 0];
        let nb = &[72, 72 * m as usize, 0, 0];

        b.iter(|| {
            let mut dst = dst_template.clone();
            repack_mxfp4_to_mxfp4x4(&a, ne, nb, &mut dst);
            black_box(dst);
        });
    });

    // Benchmark repack to 8x8 format
    group.bench_function(BenchmarkId::new("repack_8x8", "1024x256"), |b| {
        let m: i64 = 1024;
        let k: i64 = 256;
        let nblocks = (m as usize + 256 - 1) / 256;

        let a = generate_random_u8_slice(nblocks * 72);
        let n_repacked = (m as usize + 8 - 1) / 8;
        let dst_template = vec![BlockMXFP4x8::default(); n_repacked];

        let ne = &[m, k, 0, 0];
        let nb = &[72, 72 * m as usize, 0, 0];

        b.iter(|| {
            let mut dst = dst_template.clone();
            repack_mxfp4_to_mxfp4x8(&a, ne, nb, &mut dst);
            black_box(dst);
        });
    });

    group.finish();
}

// ============================================================================
// Multi-Size Scaling Benchmarks
// ============================================================================

fn benchmark_q4_k_multisize(c: &mut Criterion) {
    let mut group = c.benchmark_group("scaling/Q4_K");

    // Test different K values to show cache effects with varying inner dimensions
    let k_values = vec![256, 512, 1024, 2048, 4096];
    let m: i64 = 128;
    let n: i64 = 256;

    for k in k_values {
        // Native path
        group.bench_function(
            BenchmarkId::new("native", format!("{}x{}x{}", m, k, n)),
            |bench| {
                let nblocks_k = (k as usize + BlockQ4_K::N - 1) / BlockQ4_K::N;
                let a = generate_random_u8_slice(nblocks_k * 74);
                let b_data = generate_random_f32_slice((k * n) as usize);
                let c_size = (m * n) as usize;

                let a_ne = &[m, k, 0, 0];
                let b_ne = &[k, n, 0, 0];

                bench.iter_batched(
                    || vec![0.0f32; c_size],
                    |mut c| {
                        matmul_q4_k_f32(&a, a_ne, &b_data, b_ne, &mut c, BlockQ4_K::N);
                        black_box(c);
                    },
                    criterion::BatchSize::SmallInput,
                );
            },
        );

        // Repacked path
        group.bench_function(
            BenchmarkId::new("repacked_8x8", format!("{}x{}x{}", m, k, n)),
            |bench| {
                let nblocks_k = (k as usize + BlockQ4_K::N - 1) / BlockQ4_K::N;
                let a_native = generate_random_u8_slice(nblocks_k * 74);

                let n_repacked = (m as usize + 8 - 1) / 8;
                let repacked_a_template = vec![BlockQ4_Kx8::default(); n_repacked];
                let a_ne = &[m, k, 0, 0];
                let nb = &[74, 74 * m as usize, 0, 0];
                let repacked_a = {
                    let mut tmp = repacked_a_template.clone();
                    repack_q4_k_to_q4_kx8(&a_native, a_ne, nb, &mut tmp);
                    tmp
                };

                let b_data = generate_random_f32_slice((k * n) as usize);
                let c_size = (m * n) as usize;

                bench.iter_batched(
                    || vec![0.0f32; c_size],
                    |mut c| {
                        matmul_q4_k_repacked_f32(
                            &repacked_a,
                            &b_data,
                            &[k, n, 0, 0],
                            &mut c,
                            m as usize,
                            n as usize,
                            k as usize,
                        );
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
// Small Matrix Benchmarks (Edge Cases)
// ============================================================================

fn benchmark_small_matrix_performance(c: &mut Criterion) {
    let mut group = c.benchmark_group("small_matrix");

    // Test small matrices where repack overhead may dominate
    let small_m = vec![4, 8, 16, 32, 48, 64];
    let k: i64 = 256;
    let n: i64 = 64;

    for m in small_m {
        // Q4_K native
        group.bench_function(
            BenchmarkId::new("native", format!("{}x{}x{}", m, k, n)),
            |bench| {
                let nblocks_k = (k as usize + BlockQ4_K::N - 1) / BlockQ4_K::N;
                let a = generate_random_u8_slice(nblocks_k * 74);
                let b_data = generate_random_f32_slice((k * n) as usize);
                let c_size = (m * n) as usize;

                let a_ne = &[m, k, 0, 0];
                let b_ne = &[k, n, 0, 0];

                bench.iter_batched(
                    || vec![0.0f32; c_size],
                    |mut c| {
                        matmul_q4_k_f32(&a, a_ne, &b_data, b_ne, &mut c, BlockQ4_K::N);
                        black_box(c);
                    },
                    criterion::BatchSize::SmallInput,
                );
            },
        );

        // Q4_K repacked
        group.bench_function(
            BenchmarkId::new("repacked", format!("{}x{}x{}", m, k, n)),
            |bench| {
                let nblocks_k = (k as usize + BlockQ4_K::N - 1) / BlockQ4_K::N;
                let a_native = generate_random_u8_slice(nblocks_k * 74);

                let n_repacked = (m as usize + 8 - 1) / 8;
                let repacked_a_template = vec![BlockQ4_Kx8::default(); n_repacked];
                let a_ne = &[m, k, 0, 0];
                let nb = &[74, 74 * m as usize, 0, 0];
                let repacked_a = {
                    let mut tmp = repacked_a_template.clone();
                    repack_q4_k_to_q4_kx8(&a_native, a_ne, nb, &mut tmp);
                    tmp
                };

                let b_data = generate_random_f32_slice((k * n) as usize);
                let c_size = (m * n) as usize;

                bench.iter_batched(
                    || vec![0.0f32; c_size],
                    |mut c| {
                        matmul_q4_k_repacked_f32(
                            &repacked_a,
                            &b_data,
                            &[k, n, 0, 0],
                            &mut c,
                            m as usize,
                            n as usize,
                            k as usize,
                        );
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
    name = quantized_matmul_benches;
    config = Criterion::default()
        .sample_size(10)
        .with_plots();
    targets =
        // Repack overhead benchmarks
        benchmark_q4_k_repack,
        benchmark_q5_k_repack,
        benchmark_q6_k_repack,
        benchmark_q2_k_repack,
        benchmark_q4_k_gemv_repack,
        benchmark_q5_k_gemv_repack,
        benchmark_iq4_nl_repack,
        benchmark_mxfp4_repack,
        // Matmul path comparisons
        benchmark_q4_k_matmul,
        benchmark_q4_k_matmul_4x8,
        benchmark_q5_k_matmul,
        benchmark_q5_k_matmul_4x8,
        benchmark_q6_k_matmul,
        benchmark_q6_k_matmul_4x8,
        benchmark_q2_k_matmul,
        // End-to-end with_repack dispatch functions
        benchmark_with_repack_functions,
        // Scaling analysis
        benchmark_cache_performance,
        benchmark_q4_k_multisize,
        benchmark_small_matrix_performance
);

criterion_main!(quantized_matmul_benches);
