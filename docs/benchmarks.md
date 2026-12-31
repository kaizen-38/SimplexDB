# Benchmarks

## Distance kernels

SimplexDB has three implementations of each distance kernel (`dot` and
squared `l2`):

| Backend   | Code                                   | Notes                                     |
|-----------|----------------------------------------|-------------------------------------------|
| `scalar`  | `distance::scalar`                     | One accumulator. The test reference.      |
| `chunked` | `distance::chunked`                    | 16 independent accumulators, no `unsafe`; the compiler vectorizes it. |
| `neon`    | `distance::simd::neon` (aarch64)       | Hand-written NEON intrinsics, 4 FMA accumulators. |
| `avx2`    | `distance::simd::avx2` (x86_64)        | Hand-written AVX2+FMA intrinsics, 4 accumulators, selected at runtime. |

The naive `scalar` loop is slow because floating-point addition is not
associative: the compiler must add elements in order into a single register,
so it cannot use SIMD lanes. `chunked` gives it independent sums that it can
map onto vector registers.

### Method

- `pair/*`: one pair of random vectors that stays in L1 cache. Raw kernel
  throughput.
- `scan/l2`: one query against 4096 vectors stored in one contiguous buffer,
  the inner loop of brute-force search. At 1536 dims that buffer is 24 MiB,
  so this also shows memory bandwidth effects.
- Inputs are seeded random vectors in `[-1, 1)`. Times are criterion medians.
- Builds use the default release profile and baseline target CPU (no
  `-C target-cpu=native`), which is what a distributed binary uses.

Reproduce locally:

```sh
cargo bench -p simplexdb-bench --bench distance
python3 scripts/bench_table.py
```

or on GitHub-hosted runners with `gh workflow run bench.yml`.

### Results

Speedups are relative to the naive `scalar` kernel.

#### Apple M5 (local, aarch64)

| Benchmark   | dim  | scalar    | chunked   | neon      | chunked speedup | neon speedup |
|-------------|------|-----------|-----------|-----------|-----------------|--------------|
| `pair/dot`  | 128  | 24.8 ns   | 6.8 ns    | 6.2 ns    | 3.7x            | 4.0x         |
| `pair/dot`  | 384  | 112.6 ns  | 17.7 ns   | 17.9 ns   | 6.4x            | 6.3x         |
| `pair/dot`  | 768  | 286.4 ns  | 32.9 ns   | 35.4 ns   | 8.7x            | 8.1x         |
| `pair/dot`  | 1536 | 666.3 ns  | 62.9 ns   | 68.0 ns   | 10.6x           | 9.8x         |
| `pair/l2`   | 128  | 28.7 ns   | 7.5 ns    | 6.7 ns    | 3.8x            | 4.3x         |
| `pair/l2`   | 384  | 119.7 ns  | 19.8 ns   | 18.0 ns   | 6.0x            | 6.6x         |
| `pair/l2`   | 768  | 306.5 ns  | 37.0 ns   | 36.0 ns   | 8.3x            | 8.5x         |
| `pair/l2`   | 1536 | 679.9 ns  | 70.4 ns   | 72.0 ns   | 9.7x            | 9.4x         |
| `scan/l2`   | 128  | 118.21 µs | 29.91 µs  | 30.84 µs  | 4.0x            | 3.8x         |
| `scan/l2`   | 384  | 490.55 µs | 84.31 µs  | 75.19 µs  | 5.8x            | 6.5x         |
| `scan/l2`   | 768  | 1.26 ms   | 158.93 µs | 153.27 µs | 8.0x            | 8.2x         |
| `scan/l2`   | 1536 | 2.86 ms   | 318.29 µs | 326.25 µs | 9.0x            | 8.8x         |

#### GitHub `macos-latest` (aarch64)

| Benchmark   | dim  | scalar    | chunked   | neon      | chunked speedup | neon speedup |
|-------------|------|-----------|-----------|-----------|-----------------|--------------|
| `pair/dot`  | 128  | 59.7 ns   | 11.3 ns   | 11.3 ns   | 5.3x            | 5.3x         |
| `pair/dot`  | 384  | 263.5 ns  | 27.1 ns   | 26.3 ns   | 9.7x            | 10.0x        |
| `pair/dot`  | 768  | 653.8 ns  | 50.3 ns   | 47.3 ns   | 13.0x           | 13.8x        |
| `pair/dot`  | 1536 | 1.38 µs   | 99.0 ns   | 102.7 ns  | 13.9x           | 13.4x        |
| `pair/l2`   | 128  | 62.7 ns   | 11.0 ns   | 11.8 ns   | 5.7x            | 5.3x         |
| `pair/l2`   | 384  | 263.6 ns  | 27.4 ns   | 24.5 ns   | 9.6x            | 10.7x        |
| `pair/l2`   | 768  | 607.6 ns  | 49.8 ns   | 51.5 ns   | 12.2x           | 11.8x        |
| `pair/l2`   | 1536 | 1.50 µs   | 101.1 ns  | 105.8 ns  | 14.9x           | 14.2x        |
| `scan/l2`   | 128  | 253.94 µs | 43.26 µs  | 44.12 µs  | 5.9x            | 5.8x         |
| `scan/l2`   | 384  | 1.03 ms   | 126.55 µs | 124.89 µs | 8.1x            | 8.2x         |
| `scan/l2`   | 768  | 2.72 ms   | 277.49 µs | 280.22 µs | 9.8x            | 9.7x         |
| `scan/l2`   | 1536 | 5.49 ms   | 501.15 µs | 501.77 µs | 11.0x           | 10.9x        |

#### GitHub `ubuntu-latest` (x86_64, Intel Xeon Platinum 8370C)

| Benchmark   | dim  | scalar    | chunked   | avx2      | chunked speedup | avx2 speedup |
|-------------|------|-----------|-----------|-----------|-----------------|--------------|
| `pair/dot`  | 128  | 90.3 ns   | 16.2 ns   | 8.4 ns    | 5.6x            | 10.8x        |
| `pair/dot`  | 384  | 385.0 ns  | 39.5 ns   | 23.1 ns   | 9.8x            | 16.7x        |
| `pair/dot`  | 768  | 827.7 ns  | 69.6 ns   | 45.6 ns   | 11.9x           | 18.2x        |
| `pair/dot`  | 1536 | 1.72 µs   | 129.5 ns  | 87.7 ns   | 13.3x           | 19.6x        |
| `pair/l2`   | 128  | 107.9 ns  | 20.7 ns   | 8.6 ns    | 5.2x            | 12.5x        |
| `pair/l2`   | 384  | 402.9 ns  | 48.8 ns   | 23.0 ns   | 8.3x            | 17.5x        |
| `pair/l2`   | 768  | 845.7 ns  | 90.4 ns   | 43.9 ns   | 9.4x            | 19.2x        |
| `pair/l2`   | 1536 | 1.74 µs   | 173.7 ns  | 90.9 ns   | 10.0x           | 19.1x        |
| `scan/l2`   | 128  | 448.33 µs | 103.87 µs | 71.88 µs  | 4.3x            | 6.2x         |
| `scan/l2`   | 384  | 1.66 ms   | 261.82 µs | 209.93 µs | 6.4x            | 7.9x         |
| `scan/l2`   | 768  | 3.53 ms   | 505.83 µs | 425.59 µs | 7.0x            | 8.3x         |
| `scan/l2`   | 1536 | 7.28 ms   | 1.12 ms   | 943.05 µs | 6.5x            | 7.7x         |

Shared CI runners are noisy, so compare columns within one table rather than
across machines.

### Decision

The plan was to keep hand-written intrinsics only where they are clearly
faster than the auto-vectorized `chunked` kernels. The answer differs by
platform, so the decision is made per platform:

- **x86_64: keep AVX2 intrinsics as the default.** They are 1.5-2.4x faster
  than `chunked` on in-cache pairs and 1.2-1.45x faster on scans. Baseline
  x86_64 code may only assume SSE2, so the compiler vectorizes `chunked` to
  4 lanes without FMA, while the AVX2 kernel uses 8 lanes with fused
  multiply-add. Runtime detection keeps the binary portable.
- **aarch64: default to `chunked`.** NEON is part of the aarch64 baseline,
  so the compiler already emits 4-lane NEON for `chunked`. The two are within
  12% of each other in every row, and neither wins consistently (NEON is
  faster in 10 of 24 rows, `chunked` in 13, one tie). `chunked`
  has no `unsafe` code and also vectorizes on WebAssembly, so it is the
  simpler default. The NEON intrinsics stay available behind the
  `neon-intrinsics` cargo feature and are still tested in CI.
- **Everything else (including WebAssembly): `chunked`.**

The naive `scalar` kernels are never selected; they exist as the reference
for the equivalence tests.

Both portable and SIMD kernels clear the 4-8x target over the naive loop at
384 dims and above. At 128 dims fixed per-call costs take a larger share, and the aarch64
speedup is 3.7-5.9x.

## Approximate nearest neighbor (ANN) evaluation

`simplexdb-bench ann` measures recall@k and per-query latency of an index on a
dataset.

### Datasets

| Name        | Vectors   | Dim | Metric | Queries | Source |
|-------------|-----------|-----|--------|---------|--------|
| `sift`      | 1,000,000 | 128 | L2     | 10,000  | [ann-benchmarks](http://ann-benchmarks.com) `sift-128-euclidean` |
| `glove`     | 1,183,514 | 100 | Cosine | 10,000  | [ann-benchmarks](http://ann-benchmarks.com) `glove-100-angular` |
| `synthetic` | any       | any | any    | any     | Seeded uniform random vectors in `[-1, 1)` |

```sh
uv run scripts/fetch_datasets.py sift glove     # ~1 GB download, converted to fvecs/ivecs
cargo run -p simplexdb-bench --release -- ann --dataset sift --limit 100000 --index flat
cargo run -p simplexdb-bench --release -- ann --dataset glove --csv results/glove.csv
```

### Method

- **Recall@k** follows ann-benchmarks: a returned hit is correct if its
  distance is no larger than the true k-th nearest distance. Counting by
  distance rather than ID keeps ties at the k-th position from being scored
  as misses.
- **Ground truth** comes from the dataset's neighbor file when the whole base
  set is loaded (`--ground-truth file`). With `--limit`, or for synthetic
  data, it is computed by an exact scan, because neighbors of the full set
  are wrong for a subset. The k-th neighbor's distance is always recomputed
  with SimplexDB's own kernel so thresholds match the index's distances.
- **Latency** is measured per query, one query at a time, after a 10-query
  warm-up. QPS is queries divided by total query time. The flat index uses
  all cores inside each query; graph indexes will be single-threaded per
  query.
- `--csv` appends one row per run with recall, QPS, p50/p95/p99, build time,
  kernel backend, and thread count.

### Flat (exact) baseline

Apple M5, 10 threads, k=10, 1,000 queries (SIFT1M and GloVe also checked on
all 10,000 queries: recall 1.0, same latency).

| Dataset            | Vectors   | Ground truth | Recall@10 | p50     | p99     | QPS   |
|--------------------|-----------|--------------|-----------|---------|---------|-------|
| `sift`             | 100,000   | exact scan   | 1.0000    | 0.39 ms | 0.49 ms | 2,528 |
| `sift`             | 1,000,000 | file         | 1.0000    | 4.12 ms | 5.08 ms | 240   |
| `glove`            | 1,183,514 | file         | 1.0000    | 3.82 ms | 4.67 ms | 259   |
| `synthetic`, 384-d | 100,000   | exact scan   | 1.0000    | 1.23 ms | 1.47 ms | 804   |

Recall 1.0 against the published neighbor files on both real datasets
confirms that the L2 and cosine kernels agree with the reference
implementation. These rows are the baseline that the HNSW index must beat.

### HNSW, first version (Task 6)

Single-threaded build and search, neighbors chosen as the `M` closest
candidates (no selection heuristic yet). `M = 16`, `ef_construction = 200`.
Apple M5; HNSW uses one thread per query, the flat baseline uses all 10.

**SIFT, first 100,000 vectors** (exact-scan ground truth, build 16-19 s):

| Index | ef_search | Recall@10 | p50     | p99     | QPS    | Speedup vs. flat |
|-------|-----------|-----------|---------|---------|--------|------------------|
| flat  | -         | 1.0000    | 389 µs  | 505 µs  | 2,517  | 1.0x             |
| hnsw  | 16        | 0.8326    | 28 µs   | 48 µs   | 34,955 | 13.9x            |
| hnsw  | 32        | 0.9234    | 50 µs   | 69 µs   | 20,217 | 8.0x             |
| hnsw  | 64        | 0.9707    | 84 µs   | 127 µs  | 12,034 | 4.8x             |
| hnsw  | 128       | 0.9903    | 150 µs  | 213 µs  | 6,683  | 2.7x             |
| hnsw  | 256       | 0.9975    | 275 µs  | 387 µs  | 3,719  | 1.5x             |

**SIFT1M** (file ground truth, build 276 s at 3,620 vectors/s):

| Index | ef_search | Recall@10 | p50      | p99      | QPS   | Speedup vs. flat |
|-------|-----------|-----------|----------|----------|-------|------------------|
| flat  | -         | 1.0000    | 4.12 ms  | 5.08 ms  | 240   | 1.0x             |
| hnsw  | 64        | 0.9161    | 115 µs   | 149 µs   | 8,937 | 37x              |

The gap grows with dataset size: flat search is linear in `N`, while HNSW
visits a roughly logarithmic number of nodes.

**Uniform random vectors are not a useful ANN benchmark.** On 100,000
uniform random 384-dim vectors, HNSW reaches only 0.084 recall@10 at
`ef_search = 64`. In high dimensions, uniform random points are almost
equidistant from each other, so a graph walk has no gradient to follow and
the "nearest" neighbors are barely nearer than anything else. Real
embeddings lie near low-dimensional structure, which is what HNSW exploits.
Synthetic charts will use clustered data instead (Task 7).
