//! Recall, latency, and ground truth for approximate search.
//!
//! Recall follows ann-benchmarks: a returned hit counts as correct if its
//! distance is no larger than the true k-th nearest distance. Counting by
//! distance instead of by ID means ties at the k-th position (duplicate
//! vectors are common in SIFT) are not scored as misses.

use std::time::{Duration, Instant};

use rayon::prelude::*;
use simplexdb_core::search::exact_top_k_sequential;
use simplexdb_core::{AnnIndex, SearchHit};

use crate::datasets::Dataset;

/// True k-th nearest distance for each query.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundTruth {
    /// Neighbors per query this was computed for.
    pub k: usize,
    /// Distance of the k-th true neighbor, per query.
    pub kth_distance: Vec<f32>,
    /// Where the neighbors came from.
    pub source: GroundTruthSource,
}

/// Origin of a [`GroundTruth`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroundTruthSource {
    /// Neighbor lists shipped with the dataset.
    File,
    /// Computed here by an exact scan.
    Exact,
}

impl GroundTruth {
    /// Use the dataset's neighbor file, rescoring the k-th neighbor with
    /// SimplexDB's own kernel so thresholds match the index's distances.
    /// Returns `None` if the dataset has no usable file ground truth.
    ///
    /// The dataset must be prepared.
    pub fn from_file(ds: &Dataset, k: usize) -> Option<Self> {
        let gt = ds.ground_truth.as_ref()?;
        if k == 0 || k > gt.dim {
            return None;
        }
        let dist = ds.metric.prepared_distance_fn();
        let kth_distance = (0..ds.queries.rows())
            .map(|q| {
                let row = gt.row(q)[k - 1] as usize;
                dist(ds.queries.row(q), ds.base.row(row))
            })
            .collect();
        Some(Self {
            k,
            kth_distance,
            source: GroundTruthSource::File,
        })
    }

    /// Exact k-NN for every query, parallel across queries.
    ///
    /// The dataset must be prepared.
    pub fn exact(ds: &Dataset, k: usize) -> Self {
        let dim = ds.dim();
        let ids: Vec<u64> = (0..ds.base.rows() as u64).collect();
        let dist = ds.metric.prepared_distance_fn();
        let kth_distance = (0..ds.queries.rows())
            .into_par_iter()
            .map(|q| {
                let hits =
                    exact_top_k_sequential(&ds.base.data, &ids, dim, ds.queries.row(q), k, dist);
                hits.last().map_or(f32::INFINITY, |h| h.distance)
            })
            .collect();
        Self {
            k,
            kth_distance,
            source: GroundTruthSource::Exact,
        }
    }
}

/// Fraction of the first `k` hits whose distance is within the true k-th
/// distance (with a small relative tolerance for summation order).
pub fn recall(hits: &[SearchHit], kth_distance: f32, k: usize) -> f64 {
    if k == 0 {
        return 1.0;
    }
    let threshold = kth_distance + kth_distance.abs() * 1e-5 + 1e-6;
    let correct = hits
        .iter()
        .take(k)
        .filter(|h| h.distance <= threshold)
        .count();
    correct as f64 / k as f64
}

/// Latency distribution of a batch of queries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Latency {
    /// Median.
    pub p50: Duration,
    /// 95th percentile.
    pub p95: Duration,
    /// 99th percentile.
    pub p99: Duration,
    /// Mean.
    pub mean: Duration,
    /// Queries per second, run one at a time.
    pub qps: f64,
}

impl Latency {
    /// Summarize per-query times. Percentiles use the nearest-rank method.
    ///
    /// # Panics
    /// If `times` is empty.
    pub fn from_times(times: &[Duration]) -> Self {
        assert!(!times.is_empty(), "no timings");
        let mut sorted = times.to_vec();
        sorted.sort();
        let rank = |p: f64| {
            let idx = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
            sorted[idx.clamp(1, sorted.len()) - 1]
        };
        let total: Duration = sorted.iter().sum();
        Self {
            p50: rank(50.0),
            p95: rank(95.0),
            p99: rank(99.0),
            mean: total / sorted.len() as u32,
            qps: sorted.len() as f64 / total.as_secs_f64(),
        }
    }
}

/// Result of running every query against an index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Evaluation {
    /// Mean recall@k across queries.
    pub recall: f64,
    /// Per-query latency.
    pub latency: Latency,
}

/// Run each query once (after a short warm-up), timing each one.
///
/// The dataset must be prepared.
pub fn evaluate(index: &dyn AnnIndex, ds: &Dataset, gt: &GroundTruth) -> Evaluation {
    let n = ds.queries.rows();
    assert_eq!(
        gt.kth_distance.len(),
        n,
        "ground truth does not match queries"
    );
    for q in 0..n.min(10) {
        std::hint::black_box(index.search(ds.queries.row(q), gt.k));
    }
    let mut times = Vec::with_capacity(n);
    let mut recall_sum = 0.0;
    for q in 0..n {
        let start = Instant::now();
        let hits = index.search(ds.queries.row(q), gt.k);
        times.push(start.elapsed());
        recall_sum += recall(&hits, gt.kth_distance[q], gt.k);
    }
    Evaluation {
        recall: recall_sum / n as f64,
        latency: Latency::from_times(&times),
    }
}

#[cfg(test)]
mod tests {
    use simplexdb_core::{FlatIndex, Metric};

    use super::*;

    fn hits(distances: &[f32]) -> Vec<SearchHit> {
        distances
            .iter()
            .enumerate()
            .map(|(i, &distance)| SearchHit {
                id: i as u64,
                distance,
            })
            .collect()
    }

    #[test]
    fn recall_counts_hits_within_the_kth_distance() {
        assert_eq!(recall(&hits(&[1.0, 2.0, 3.0]), 3.0, 3), 1.0);
        assert_eq!(recall(&hits(&[1.0, 2.0, 9.0, 9.0]), 3.0, 4), 0.5);
        assert_eq!(recall(&hits(&[5.0, 6.0]), 3.0, 2), 0.0);
    }

    #[test]
    fn recall_treats_ties_at_k_as_correct() {
        // A different ID at the same distance as the true k-th is not a miss.
        assert_eq!(recall(&hits(&[1.0, 3.0, 3.0]), 3.0, 3), 1.0);
    }

    #[test]
    fn recall_penalizes_short_result_lists() {
        assert_eq!(recall(&hits(&[1.0]), 3.0, 4), 0.25);
        assert_eq!(recall(&[], 3.0, 4), 0.0);
        assert_eq!(recall(&[], 3.0, 0), 1.0);
    }

    #[test]
    fn recall_ignores_hits_past_k() {
        assert_eq!(recall(&hits(&[1.0, 9.0, 1.0]), 1.0, 2), 0.5);
    }

    #[test]
    fn latency_percentiles_use_nearest_rank() {
        let times: Vec<Duration> = (1..=100).rev().map(Duration::from_millis).collect();
        let l = Latency::from_times(&times);
        assert_eq!(l.p50, Duration::from_millis(50));
        assert_eq!(l.p95, Duration::from_millis(95));
        assert_eq!(l.p99, Duration::from_millis(99));
        assert_eq!(l.mean, Duration::from_micros(50_500));
        assert!((l.qps - 100.0 / 5.05).abs() < 1e-9);
        let one = Latency::from_times(&[Duration::from_millis(3)]);
        assert_eq!(
            (one.p50, one.p99),
            (Duration::from_millis(3), Duration::from_millis(3))
        );
    }

    fn flat(ds: &Dataset) -> FlatIndex {
        let mut index = FlatIndex::new(ds.dim(), ds.metric);
        for i in 0..ds.base.rows() {
            index.upsert(i as u64, ds.base.row(i));
        }
        index
    }

    #[test]
    fn exact_ground_truth_matches_a_full_sort() {
        let mut ds = Dataset::synthetic(Metric::L2, 300, 6, 15, 9);
        ds.prepare();
        let gt = GroundTruth::exact(&ds, 5);
        assert_eq!(gt.source, GroundTruthSource::Exact);
        assert_eq!(gt.kth_distance.len(), 15);
        for (q, &kth) in gt.kth_distance.iter().enumerate() {
            let mut d: Vec<f32> = (0..300)
                .map(|i| Metric::L2.distance(ds.queries.row(q), ds.base.row(i)))
                .collect();
            d.sort_by(f32::total_cmp);
            assert_eq!(kth, d[4]);
        }
    }

    #[test]
    fn flat_index_has_perfect_recall_for_every_metric() {
        for metric in [Metric::L2, Metric::Cosine, Metric::Dot] {
            let mut ds = Dataset::synthetic(metric, 3000, 32, 40, 3);
            ds.prepare();
            let gt = GroundTruth::exact(&ds, 10);
            let eval = evaluate(&flat(&ds), &ds, &gt);
            assert_eq!(eval.recall, 1.0, "{metric:?}");
        }
    }

    #[test]
    fn file_ground_truth_rescores_the_kth_neighbor() {
        let dir = tempfile::tempdir().unwrap();
        let mut ds = Dataset::synthetic(Metric::L2, 500, 8, 12, 4);
        ds.prepare();
        // Build an ivecs file with the true 10 neighbors of each query.
        let mut gt_rows = Vec::new();
        for q in 0..12 {
            let mut order: Vec<usize> = (0..500).collect();
            order.sort_by(|&a, &b| {
                let da = Metric::L2.distance(ds.queries.row(q), ds.base.row(a));
                let db = Metric::L2.distance(ds.queries.row(q), ds.base.row(b));
                da.total_cmp(&db)
            });
            gt_rows.extend(order[..10].iter().map(|&i| i as i32));
        }
        let p = dir.path();
        crate::datasets::write_vecs(&p.join("base.fvecs"), 8, &ds.base.data).unwrap();
        crate::datasets::write_vecs(&p.join("query.fvecs"), 8, &ds.queries.data).unwrap();
        crate::datasets::write_vecs(&p.join("groundtruth.ivecs"), 10, &gt_rows).unwrap();

        let loaded = Dataset::load(p, "t", Metric::L2, None, None).unwrap();
        let from_file = GroundTruth::from_file(&loaded, 10).unwrap();
        assert_eq!(from_file.source, GroundTruthSource::File);
        assert_eq!(
            from_file.kth_distance,
            GroundTruth::exact(&loaded, 10).kth_distance
        );
        assert_eq!(evaluate(&flat(&loaded), &loaded, &from_file).recall, 1.0);
        // k larger than the stored neighbor lists is unusable.
        assert!(GroundTruth::from_file(&loaded, 11).is_none());
    }
}
