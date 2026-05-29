//! Memory allocation and cache behavior benchmarks
//!
//! Measures tensor creation overhead, data copy costs, buffer reallocation
//! patterns, and cache-boundary effects. Identifies memory bottlenecks in
//! the allocation and tensor management paths.
//!
//! ## What's Covered
//!
//! - **Tensor creation overhead** — allocate + init costs by size
//! - **Data copy throughput** — memcpy-style operations
//! - **Buffer reallocation patterns** — grow-by-2 vs. amortized allocation
//! - **Cache boundary effects** — how data size relative to L1/L2/L3 matters

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use ggml_rs::backend::cpu::tensor_ops::set_tensor;
use ggml_rs::backend::cpu::tensor_ops::{copy_tensor, dup_tensor};
use ggml_rs::types::{Op, Type};
use ggml_rs::Tensor;
use rand::Rng;

fn generate_random_f32_slice(size: usize) -> Vec<f32> {
    let mut rng = rand::thread_rng();
    (0..size).map(|_| rng.gen_range(-1.0..1.0)).collect()
}

// ============================================================================
// Tensor Creation Overhead
// ============================================================================

fn benchmark_tensor_creation(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory/tensor_creation");

    let sizes = vec![
        ("1K", 1024usize),
        ("4K", 4096),
        ("16K", 16384),
        ("64K", 65536),
        ("256K", 262144),
        ("1M", 1048576),
    ];

    for (label, n) in sizes {
        let n_bytes = n * std::mem::size_of::<f32>();
        let _ = (n_bytes, [n as i64, 1, 0, 0]);

        group.bench_function(BenchmarkId::new("create", label), |bench| {
            let data = vec![0.0f32; n];
            let data_ptr = data.as_ptr() as *mut std::ffi::c_void;
            let ne = [n as i64, 1, 0, 0];

            bench.iter(|| {
                let _tensor = Tensor {
                    type_: Type::F32,
                    data: data_ptr,
                    ne,
                    nb: [4, n, 0, 0],
                    op: Op::None,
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
                };
                black_box(())
            });
        });
    }

    group.finish();
}

// ============================================================================
// Data Copy Throughput (memcpy benchmark)
// ============================================================================

fn benchmark_data_copy_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory/copy_throughput");

    let sizes = [1024, 4096, 16384, 65536, 262144, 1048576, 4194304];

    for n in sizes {
        let data = generate_random_f32_slice(n);

        group.bench_function(
            BenchmarkId::new("dup", format!("{} elements", n)),
            |bench| {
                let src = make_tensor(&data, &[n as i64, 1, 0, 0], Type::F32);
                let mut output = vec![0.0f32; n];
                let mut dst = make_tensor(&mut output, &[n as i64, 1, 0, 0], Type::F32);

                bench.iter(|| {
                    black_box(set_tensor(&mut dst, 0.0));
                    dup_tensor(&mut dst, &src);
                    black_box(&dst);
                });
            },
        );

        group.bench_function(
            BenchmarkId::new("copy", format!("{} elements", n)),
            |bench| {
                let src = make_tensor(&data, &[n as i64, 1, 0, 0], Type::F32);
                let mut output = vec![0.0f32; n];
                let mut dst = make_tensor(&mut output, &[n as i64, 1, 0, 0], Type::F32);

                bench.iter(|| {
                    black_box(set_tensor(&mut dst, 0.0));
                    copy_tensor(&mut dst, &src);
                    black_box(&dst);
                });
            },
        );
    }

    group.finish();
}

fn make_tensor(data: &[f32], ne: &[i64; 4], type_: Type) -> Tensor {
    let data_ptr = data.as_ptr() as *mut std::ffi::c_void;
    let type_size = type_.type_size();
    Tensor {
        type_,
        data: data_ptr,
        ne: *ne,
        nb: [type_size as usize, type_size * ne[0] as usize, 0, 0],
        op: Op::Custom,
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
// Buffer Allocation Patterns
// ============================================================================

fn benchmark_buffer_growth(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory/buffer_growth");

    let growth_factors = vec![
        ("linear", (1..=1024).collect::<Vec<_>>()),
        ("doubling", (1..=1024).flat_map(|i| vec![i, i]).collect()),
        (
            "squaring",
            (1..=32)
                .flat_map(|i| std::iter::repeat(i).take(i))
                .collect(),
        ),
    ];

    for (label, sizes) in growth_factors {
        group.bench_function(BenchmarkId::new("grow", label), |bench| {
            let mut buffers: Vec<Vec<f32>> = Vec::with_capacity(1024);

            bench.iter(|| {
                for &size in &sizes {
                    buffers.push(generate_random_f32_slice(size));
                }
                // Keep the buffers alive
                black_box(&buffers);
            });
        });
    }

    group.finish();
}

// ============================================================================
// Cache Boundary Effects
// ============================================================================

fn benchmark_cache_effects(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory/cache_effects");

    // Approximate cache sizes: L1=32KB, L2=256KB, L3=several MB
    // F32 = 4 bytes, so cache boundaries in elements
    let sizes = vec![
        ("l1", 8192usize),      // ~32KB
        ("l2", 65536),          // ~256KB
        ("l3_small", 262144),   // ~1MB
        ("l3_medium", 1048576), // ~4MB
        ("l3_large", 4194304),  // ~16MB
    ];

    for (label, n) in sizes {
        let data = generate_random_f32_slice(n);

        group.bench_function(BenchmarkId::new("sequential_read", label), |bench| {
            let mut sum = 0.0f32;
            bench.iter(|| {
                for i in 0..n {
                    sum += data[i];
                }
                black_box(sum);
            });
        });

        group.bench_function(BenchmarkId::new("strided_read", label), |bench| {
            let stride = 8;
            let mut sum = 0.0f32;
            bench.iter(|| {
                for i in (0..n).step_by(stride) {
                    sum += data[i];
                }
                black_box(sum);
            });
        });

        group.bench_function(BenchmarkId::new("random_access", label), |bench| {
            let mut rng = rand::thread_rng();
            let indices: Vec<usize> = (0..n).map(|_| rng.gen_range(0..n)).collect();
            let mut sum = 0.0f32;
            bench.iter(|| {
                for &i in &indices {
                    sum += data[i];
                }
                black_box(sum);
            });
        });
    }

    group.finish();
}

// ============================================================================
// Tensor View Overhead (zero-copy)
// ============================================================================

fn benchmark_tensor_view_overhead(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory/tensor_view");

    let size = 1024 * 1024;
    let data = generate_random_f32_slice(size);

    group.bench_function(
        BenchmarkId::new("direct_access", format!("{} elements", size)),
        |bench| {
            bench.iter(|| {
                let mut sum = 0.0f32;
                for i in 0..size {
                    sum += data[i];
                }
                black_box(sum)
            });
        },
    );

    group.bench_function(
        BenchmarkId::new("via_tensor", format!("{} elements", size)),
        |bench| {
            let src = make_tensor(&data, &[size as i64, 1, 0, 0], Type::F32);
            bench.iter(|| {
                let mut sum = 0.0f32;
                let src_data = unsafe {
                    std::slice::from_raw_parts(src.data as *const f32, src.nelements() as usize)
                };
                for i in 0..src.nelements() {
                    sum += src_data[i as usize];
                }
                black_box(sum)
            });
        },
    );

    group.finish();
}

criterion_group!(
    name = memory_benches;
    config = Criterion::default()
        .sample_size(10)
        .with_plots();
    targets =
        benchmark_tensor_creation,
        benchmark_data_copy_throughput,
        benchmark_buffer_growth,
        benchmark_cache_effects,
        benchmark_tensor_view_overhead
);

criterion_main!(memory_benches);
