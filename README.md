# SimplexDB

[![CI](https://github.com/kaizen-38/SimplexDB/actions/workflows/ci.yml/badge.svg)](https://github.com/kaizen-38/SimplexDB/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

SimplexDB is a vector search engine written from scratch in Rust. It stores
dense `f32` embeddings with `u64` IDs and JSON metadata, and finds the nearest
neighbors of a query vector using SIMD distance kernels and an HNSW graph index.

The same core runs as an embedded library, as a gRPC/REST server, as a sharded
cluster with replicas, and in the browser through WebAssembly.

> **Status:** early development. The sections below describe the target design;
> see [Roadmap](#roadmap) for what works today.

## Use cases

1. **Local-first semantic search and RAG.** Search hundreds of thousands of
   document embeddings on your own machine, with no cloud vector database and
   no network round trip.
2. **Real-time recommendations.** Find the top 10 items most similar to a
   user's session vector within a few milliseconds.
3. **Zero-backend browser AI.** Embed a query with a small model in the
   browser and search a prebuilt index compiled to WebAssembly, entirely
   client-side.

## Features (planned)

- Cosine, Euclidean (L2), and dot-product metrics. AVX2+FMA kernels are
  selected at runtime on x86_64; elsewhere, portable kernels that the
  compiler auto-vectorizes (NEON on Apple Silicon). Both run about 6-20x faster
  than a naive loop at 384+ dims ([benchmarks](docs/benchmarks.md))
- Exact brute-force search (multi-threaded) and an HNSW approximate index
- Metadata filtering with a planner that picks exact or graph search based on
  filter selectivity
- Optional int8 scalar quantization with full-precision rescoring
- Write-ahead log with CRC32 checksums and memory-mapped snapshots
- gRPC (tonic) and REST (axum) APIs
- Consistent-hash sharding, scatter-gather search, and replica failover
- A browser playground running the engine compiled to WebAssembly

## Roadmap

| Phase | Scope                                         | Status      |
|-------|-----------------------------------------------|-------------|
| 1     | Distance kernels, SIMD, brute-force store     | Done        |
| 2     | HNSW, filtering, quantization, ANN benchmarks | In progress |
| 3     | WAL, snapshots, crash recovery                | Planned     |
| 4     | gRPC/REST server, sharding, replication       | Planned     |
| 5     | WebAssembly playground                        | Planned     |

## Quick start (embedded)

Not published to crates.io yet. Until then, depend on the repository:

```toml
[dependencies]
simplexdb = { git = "https://github.com/kaizen-38/SimplexDB" }
```

```rust
use simplexdb::{Collection, CollectionConfig, Metric};

let mut docs = Collection::new(CollectionConfig::new(384, Metric::Cosine))?;
docs.upsert(42, &embedding)?;
let hits = docs.search(&query_embedding, 10)?; // closest first
```

Search is exact for now (a multi-threaded brute-force scan). On an Apple M5,
one query over 100,000 384-dim vectors takes about 1.3 ms:

```sh
cargo run --release -p simplexdb-bench --example brute_force
```

Exact search returns the published nearest neighbors on SIFT1M and
GloVe-100 (recall 1.0) in about 4 ms per query. The first HNSW version
answers SIFT1M queries in 115 µs at 0.92 recall@10, 37x faster. See
[docs/benchmarks.md](docs/benchmarks.md) for the evaluation harness.

## Building

Requires stable Rust (edition 2024).

```sh
cargo build --workspace
cargo test --workspace
cargo bench -p simplexdb-bench --bench distance
```

## Repository layout

```
crates/
  simplexdb/        the crate to depend on; re-exports the engine
  simplexdb-core/   distance metrics, vector storage, indexes (no I/O, WASM-safe)
  simplexdb-bench/  criterion benchmarks and the `ann` recall/latency harness
docs/               design notes and benchmark results
scripts/            dataset download and benchmark tooling
```

## License

[MIT](LICENSE)
