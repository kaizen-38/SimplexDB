//! Exact search over 100,000 random 384-dimensional vectors.
//!
//! ```sh
//! cargo run --release -p simplexdb-bench --example brute_force
//! ```
//!
//! Optional arguments: `[count] [dim] [queries]`.

use std::time::{Duration, Instant};

use simplexdb_bench::random_vectors;
use simplexdb_core::distance::simd::kernels;
use simplexdb_core::search::{exact_top_k, exact_top_k_sequential};
use simplexdb_core::{Collection, CollectionConfig, Metric};

const K: usize = 10;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1).map(|a| a.parse::<usize>());
    let count = args.next().transpose()?.unwrap_or(100_000);
    let dim = args.next().transpose()?.unwrap_or(384);
    let n_queries = args.next().transpose()?.unwrap_or(200);

    println!(
        "{count} vectors x {dim} dims, cosine, k={K}, kernel backend: {:?}, threads: {}",
        kernels().backend,
        std::thread::available_parallelism().map_or(1, |n| n.get())
    );

    let data = random_vectors(count, dim, 1);
    let mut collection = Collection::new(CollectionConfig::new(dim, Metric::Cosine))?;
    let start = Instant::now();
    for (id, v) in data.iter().enumerate() {
        collection.upsert(id as u64, v)?;
    }
    let insert = start.elapsed();
    println!(
        "insert: {:.2?} ({:.0} vectors/s)",
        insert,
        count as f64 / insert.as_secs_f64()
    );
    drop(data);

    let queries = random_vectors(n_queries, dim, 2);

    // Through the public API (parallel when the feature is on).
    let api = time_queries(&queries, |q| {
        collection.search(q, K).expect("valid query");
    });
    report("Collection::search", &api);

    // The scan alone, parallel vs. sequential, on prepared queries.
    let store = collection_parts(&collection, &queries);
    let dist = Metric::Cosine.prepared_distance_fn();
    let par = time_queries(&store.queries, |q| {
        exact_top_k(store.data, store.ids, dim, q, K, dist);
    });
    report("scan, parallel", &par);
    let seq = time_queries(&store.queries, |q| {
        exact_top_k_sequential(store.data, store.ids, dim, q, K, dist);
    });
    report("scan, sequential", &seq);
    println!(
        "parallel speedup (p50): {:.1}x",
        percentile(&seq, 50.0).as_secs_f64() / percentile(&par, 50.0).as_secs_f64()
    );
    Ok(())
}

struct Parts<'a> {
    data: &'a [f32],
    ids: &'a [u64],
    queries: Vec<Vec<f32>>,
}

/// Borrow the collection's flat buffer and pre-normalize the queries, so the
/// scan timings exclude query preparation.
fn collection_parts<'a>(c: &'a Collection, queries: &[Vec<f32>]) -> Parts<'a> {
    let store = c.store();
    let queries = queries
        .iter()
        .map(|q| {
            let mut q = q.clone();
            Metric::Cosine.prepare(&mut q);
            q
        })
        .collect();
    Parts {
        data: store.data(),
        ids: store.ids(),
        queries,
    }
}

fn time_queries(queries: &[Vec<f32>], mut run: impl FnMut(&[f32])) -> Vec<Duration> {
    // Warm up caches and the thread pool.
    for q in queries.iter().take(5) {
        run(q);
    }
    let mut times: Vec<Duration> = queries
        .iter()
        .map(|q| {
            let start = Instant::now();
            run(q);
            start.elapsed()
        })
        .collect();
    times.sort();
    times
}

fn percentile(sorted: &[Duration], p: f64) -> Duration {
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx]
}

fn report(label: &str, sorted: &[Duration]) {
    let total: Duration = sorted.iter().sum();
    println!(
        "{label:<20} p50 {:>9.2?}  p99 {:>9.2?}  {:>7.0} QPS",
        percentile(sorted, 50.0),
        percentile(sorted, 99.0),
        sorted.len() as f64 / total.as_secs_f64()
    );
}
