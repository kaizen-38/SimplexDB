//! Distance kernel benchmarks: naive scalar vs. auto-vectorized chunked vs.
//! hand-written SIMD intrinsics, at common embedding dimensions.
//!
//! Two scenarios:
//! - `pair/*`: one pair of vectors that stays in L1 cache. Measures raw
//!   kernel throughput.
//! - `scan/*`: one query against 4096 stored vectors, the inner loop of
//!   brute-force search. Large dimensions exceed L1/L2, so this shows whether
//!   memory bandwidth erases the differences between kernels.
//!
//! Run with `cargo bench -p simplexdb-bench --bench distance`, then
//! `python3 scripts/bench_table.py` to summarize.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use simplexdb_bench::random_vectors;
use simplexdb_core::distance::simd::{Kernels, available_kernels};

const DIMS: [usize; 4] = [128, 384, 768, 1536];
const SCAN_ROWS: usize = 4096;

type Kernel = fn(&[f32], &[f32]) -> f32;

fn ops(k: &Kernels) -> [(&'static str, Kernel); 2] {
    [("dot", k.dot), ("l2", k.l2_squared)]
}

fn name(k: &Kernels) -> String {
    format!("{:?}", k.backend).to_lowercase()
}

fn bench_pair(c: &mut Criterion) {
    let kernels = available_kernels();
    for op in ["dot", "l2"] {
        let mut group = c.benchmark_group(format!("pair/{op}"));
        for dim in DIMS {
            let v = random_vectors(2, dim, dim as u64);
            group.throughput(Throughput::Elements(dim as u64));
            for k in &kernels {
                let f = ops(k).into_iter().find(|(o, _)| *o == op).unwrap().1;
                group.bench_with_input(BenchmarkId::new(name(k), dim), &v, |b, v| {
                    b.iter(|| f(black_box(&v[0]), black_box(&v[1])));
                });
            }
        }
        group.finish();
    }
}

fn bench_scan(c: &mut Criterion) {
    let kernels = available_kernels();
    let mut group = c.benchmark_group("scan/l2");
    group.sample_size(30);
    for dim in DIMS {
        let query = random_vectors(1, dim, 1).remove(0);
        // One contiguous buffer, like the flat store will use.
        let rows: Vec<f32> = random_vectors(SCAN_ROWS, dim, 2).concat();
        group.throughput(Throughput::Elements((SCAN_ROWS * dim) as u64));
        for k in &kernels {
            let f = k.l2_squared;
            group.bench_with_input(BenchmarkId::new(name(k), dim), &rows, |b, rows| {
                b.iter(|| {
                    let mut best = f32::INFINITY;
                    for row in rows.chunks_exact(dim) {
                        best = best.min(f(black_box(&query), row));
                    }
                    best
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_pair, bench_scan);
criterion_main!(benches);
