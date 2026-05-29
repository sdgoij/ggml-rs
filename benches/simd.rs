//! SIMD speedup benchmarks
//!
//! Compares scalar vs. SIMD-accelerated implementations of core vector
//! operations to quantify the performance benefit of SIMD intrinsics.
//! Also benchmarks quantized vec_dot across different quantization formats.
//!
//! ## What's Covered
//!
//! - **vec_dot_f32** — scalar vs. SSE4.1 / AVX2 / AVX-512 speedup
//! - **vec_add_f32** — scalar vs. SIMD element-wise add
//! - **vec_scale_f32** — scalar vs. SIMD scaling
//! - **vec_sum_f32** — scalar vs. SIMD reduction
//! - **Quantized vec_dot** — all quantization formats
//! - **Length scaling** — how speedup varies with vector length

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use ggml_rs::backend::cpu::simd::scalar::{
    vec_add_f32 as scalar_vec_add, vec_dot_f32 as scalar_vec_dot,
    vec_scale_f32 as scalar_vec_scale, vec_sum_f32 as scalar_vec_sum,
};
use ggml_rs::backend::cpu::simd::{
    get_simd_level, vec_add_f32, vec_dot_f32, vec_scale_f32, vec_sum_f32,
};
#[allow(unused_imports)]
use ggml_rs::backend::cpu::simd::{
    vec_dot_iq1_s_f32, vec_dot_iq2_s_f32, vec_dot_iq3_s_f32, vec_dot_iq4_xs_f32, vec_dot_iq5_k_f32,
    vec_dot_iq6_s_f32, vec_dot_mxfp4_f32, vec_dot_nvfp4_f32, vec_dot_q2_k_f32, vec_dot_q3_k_f32,
    vec_dot_q4_0_f32, vec_dot_q4_k_f32, vec_dot_q5_k_f32, vec_dot_q6_k_f32, vec_dot_q8_0_f32,
    vec_dot_q8_k_f32,
};
use rand::Rng;

fn generate_random_f32_slice(size: usize) -> Vec<f32> {
    let mut rng = rand::thread_rng();
    (0..size).map(|_| rng.gen_range(-1.0..1.0)).collect()
}

// ============================================================================
// vec_dot_f32: Scalar vs. SIMD
// ============================================================================

fn benchmark_vec_dot_f32_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("simd/vec_dot_f32");

    let lengths = vec![16, 32, 64, 128, 256, 512, 1024, 4096, 8192];

    for n in lengths {
        let x = generate_random_f32_slice(n);
        let y = generate_random_f32_slice(n);

        group.bench_function(BenchmarkId::new("scalar", n), |bench| {
            bench.iter(|| {
                let result = scalar_vec_dot(&x, &y, n);
                black_box(result)
            });
        });

        group.bench_function(BenchmarkId::new("simd", n), |bench| {
            bench.iter(|| {
                let result = vec_dot_f32(&x, &y, n);
                black_box(result)
            });
        });
    }

    group.finish();
}

// ============================================================================
// vec_add_f32: Scalar vs. SIMD
// ============================================================================

fn benchmark_vec_add_f32_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("simd/vec_add_f32");

    let lengths = vec![16, 32, 64, 128, 256, 512, 1024, 4096];

    for n in lengths {
        let a = generate_random_f32_slice(n);
        let b = generate_random_f32_slice(n);

        let a_scalar = a.clone();
        group.bench_function(BenchmarkId::new("scalar", n), |bench| {
            bench.iter(|| {
                let mut out = vec![0.0f32; n];
                scalar_vec_add(&a_scalar, &b, &mut out, n);
                black_box(out)
            });
        });

        group.bench_function(BenchmarkId::new("simd", n), |bench| {
            let a_simd = a.clone();
            bench.iter(|| {
                let mut out = vec![0.0f32; n];
                vec_add_f32(&a_simd, &b, &mut out, n);
                black_box(out)
            });
        });
    }

    group.finish();
}

// ============================================================================
// vec_scale_f32: Scalar vs. SIMD
// ============================================================================

fn benchmark_vec_scale_f32_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("simd/vec_scale_f32");

    let lengths = vec![16, 32, 64, 128, 256, 512, 1024, 4096];
    let scale = 2.5f32;

    for n in lengths {
        let a = generate_random_f32_slice(n);

        let a_scalar = a.clone();
        group.bench_function(BenchmarkId::new("scalar", n), |bench| {
            bench.iter(|| {
                let mut out = vec![0.0f32; n];
                scalar_vec_scale(&a_scalar, scale, &mut out, n);
                black_box(out)
            });
        });

        group.bench_function(BenchmarkId::new("simd", n), |bench| {
            let a_simd = a.clone();
            bench.iter(|| {
                let mut out = vec![0.0f32; n];
                vec_scale_f32(&a_simd, scale, &mut out, n);
                black_box(out)
            });
        });
    }

    group.finish();
}

// ============================================================================
// vec_sum_f32: Scalar vs. SIMD
// ============================================================================

fn benchmark_vec_sum_f32_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("simd/vec_sum_f32");

    let lengths = vec![16, 32, 64, 128, 256, 512, 1024, 4096, 8192];

    for n in lengths {
        let a = generate_random_f32_slice(n);

        group.bench_function(BenchmarkId::new("scalar", n), |bench| {
            bench.iter(|| {
                let result = scalar_vec_sum(&a, n);
                black_box(result)
            });
        });

        group.bench_function(BenchmarkId::new("simd", n), |bench| {
            bench.iter(|| {
                let result = vec_sum_f32(&a, n);
                black_box(result)
            });
        });
    }

    group.finish();
}

// ============================================================================
// Quantized vec_dot Benchmarks
// ============================================================================

fn benchmark_quantized_vec_dot(c: &mut Criterion) {
    let mut group = c.benchmark_group("simd/quantized_vec_dot");

    let k = 256usize; // Number of elements per vec_dot call
    let nblocks = (k + 31) / 32; // Number of blocks (32 elems per block for most formats)

    let y = generate_random_f32_slice(k);
    let _simd_level = get_simd_level();

    // Q4_0
    {
        let x_data = (0..nblocks * 18)
            .map(|_| rand::thread_rng().gen::<u8>())
            .collect::<Vec<_>>();
        group.bench_function(BenchmarkId::new("Q4_0", format!("k={}", k)), |bench| {
            bench.iter(|| {
                let result = vec_dot_q4_0_f32(&x_data, &y, k);
                black_box(result)
            });
        });
    }

    // Q8_0
    {
        let x_data = (0..nblocks * 32)
            .map(|_| rand::thread_rng().gen::<u8>())
            .collect::<Vec<_>>();
        group.bench_function(BenchmarkId::new("Q8_0", format!("k={}", k)), |bench| {
            bench.iter(|| {
                let result = vec_dot_q8_0_f32(&x_data, &y, k);
                black_box(result)
            });
        });
    }

    // Q2_K
    {
        let x_data = (0..nblocks * 16 / 2)
            .map(|_| rand::thread_rng().gen::<u8>())
            .collect::<Vec<_>>();
        group.bench_function(BenchmarkId::new("Q2_K", format!("k={}", k)), |bench| {
            bench.iter(|| {
                let result = vec_dot_q2_k_f32(&x_data, &y, k);
                black_box(result)
            });
        });
    }

    // Q4_K
    {
        let x_data = (0..nblocks * 74 / 32)
            .map(|_| rand::thread_rng().gen::<u8>())
            .collect::<Vec<_>>();
        group.bench_function(BenchmarkId::new("Q4_K", format!("k={}", k)), |bench| {
            bench.iter(|| {
                let result = vec_dot_q4_k_f32(&x_data, &y, k);
                black_box(result)
            });
        });
    }

    // Q5_K
    {
        let x_data = (0..nblocks * 78 / 32)
            .map(|_| rand::thread_rng().gen::<u8>())
            .collect::<Vec<_>>();
        group.bench_function(BenchmarkId::new("Q5_K", format!("k={}", k)), |bench| {
            bench.iter(|| {
                let result = vec_dot_q5_k_f32(&x_data, &y, k);
                black_box(result)
            });
        });
    }

    // Q6_K
    {
        let x_data = (0..nblocks * 138 / 32)
            .map(|_| rand::thread_rng().gen::<u8>())
            .collect::<Vec<_>>();
        group.bench_function(BenchmarkId::new("Q6_K", format!("k={}", k)), |bench| {
            bench.iter(|| {
                let result = vec_dot_q6_k_f32(&x_data, &y, k);
                black_box(result)
            });
        });
    }

    // IQ4_XS
    {
        let x_data = (0..nblocks * 18 / 2)
            .map(|_| rand::thread_rng().gen::<u8>())
            .collect::<Vec<_>>();
        group.bench_function(BenchmarkId::new("IQ4_XS", format!("k={}", k)), |bench| {
            bench.iter(|| {
                let result = vec_dot_iq4_xs_f32(&x_data, &y, k);
                black_box(result)
            });
        });
    }

    // MXFP4
    {
        let x_data = (0..nblocks * 18 / 2)
            .map(|_| rand::thread_rng().gen::<u8>())
            .collect::<Vec<_>>();
        group.bench_function(BenchmarkId::new("MXFP4", format!("k={}", k)), |bench| {
            bench.iter(|| {
                let result = vec_dot_mxfp4_f32(&x_data, &y, k);
                black_box(result)
            });
        });
    }

    group.finish();
}

// ============================================================================
// SIMD Speedup Summary
// ============================================================================

fn benchmark_simd_speedup_summary(c: &mut Criterion) {
    let _simd_level = get_simd_level();

    c.bench_function("detected_isa", |bench| {
        bench.iter_custom(|iters| {
            let mut total = std::time::Duration::ZERO;
            for _ in 0..iters {
                let x: Vec<f32> = generate_random_f32_slice(4096);
                let y: Vec<f32> = generate_random_f32_slice(4096);

                let start = std::time::Instant::now();
                for _ in 0..100 {
                    let _ = vec_dot_f32(&x, &y, 4096);
                }
                let elapsed = start.elapsed();
                total += elapsed;
            }
            total
        });
    });

    // Report detected SIMD level for the user
    eprintln!("Detected SIMD level: {:?}", _simd_level);
}

criterion_group!(
    name = simd_benches;
    config = Criterion::default()
        .sample_size(10)
        .with_plots();
    targets =
        benchmark_vec_dot_f32_scaling,
        benchmark_vec_add_f32_scaling,
        benchmark_vec_scale_f32_scaling,
        benchmark_vec_sum_f32_scaling,
        benchmark_quantized_vec_dot,
        benchmark_simd_speedup_summary
);

criterion_main!(simd_benches);
