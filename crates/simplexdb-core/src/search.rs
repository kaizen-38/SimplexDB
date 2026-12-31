//! Exact (brute-force) top-k search.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::DistanceFn;

/// One search result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchHit {
    /// External ID of the matching vector.
    pub id: u64,
    /// Distance to the query. Lower is more similar.
    pub distance: f32,
}

impl SearchHit {
    /// Total order used for ranking: by distance, then by ID so that ties
    /// are broken the same way on every run and every thread count.
    pub fn rank_cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then(self.id.cmp(&other.id))
    }
}

/// Heap entry ordered by [`SearchHit::rank_cmp`], so a max-heap keeps the
/// worst of the current best `k` on top.
#[derive(Debug, Clone, Copy)]
struct Ranked(SearchHit);

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Ranked {}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.rank_cmp(&other.0)
    }
}

/// Bounded collector of the `k` best hits.
#[derive(Debug)]
pub(crate) struct TopK {
    k: usize,
    heap: BinaryHeap<Ranked>,
}

impl TopK {
    pub(crate) fn new(k: usize) -> Self {
        Self {
            k,
            heap: BinaryHeap::with_capacity(k + 1),
        }
    }

    /// Offer a candidate. O(log k) when it is kept, O(1) when rejected.
    #[inline]
    pub(crate) fn push(&mut self, hit: SearchHit) {
        if self.heap.len() < self.k {
            self.heap.push(Ranked(hit));
        } else if let Some(mut worst) = self.heap.peek_mut()
            && hit.rank_cmp(&worst.0) == Ordering::Less
        {
            *worst = Ranked(hit);
        }
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn merge(mut self, other: TopK) -> TopK {
        for Ranked(hit) in other.heap {
            self.push(hit);
        }
        self
    }

    /// Hits sorted best first.
    pub(crate) fn into_sorted(self) -> Vec<SearchHit> {
        self.heap
            .into_sorted_vec()
            .into_iter()
            .map(|r| r.0)
            .collect()
    }
}

/// Rows per parallel work unit. Below this many rows the scan stays on the
/// calling thread, because splitting costs more than it saves.
pub const PARALLEL_CHUNK_ROWS: usize = 2048;

/// Exact top-`k` over a row-major buffer.
///
/// `data` holds `ids.len()` rows of `dim` floats. Returns at most `k` hits
/// sorted by [`SearchHit::rank_cmp`]. With the `parallel` feature, buffers
/// larger than [`PARALLEL_CHUNK_ROWS`] rows are scanned on the rayon pool.
/// The result does not depend on how the scan was split.
///
/// # Panics
/// If `data.len() != ids.len() * dim` or `query.len() != dim`.
pub fn exact_top_k(
    data: &[f32],
    ids: &[u64],
    dim: usize,
    query: &[f32],
    k: usize,
    distance: DistanceFn,
) -> Vec<SearchHit> {
    check_shapes(data, ids, dim, query);
    #[cfg(feature = "parallel")]
    if ids.len() > PARALLEL_CHUNK_ROWS && k > 0 {
        use rayon::prelude::*;
        return data
            .par_chunks(PARALLEL_CHUNK_ROWS * dim)
            .zip(ids.par_chunks(PARALLEL_CHUNK_ROWS))
            .map(|(rows, ids)| scan(rows, ids, dim, query, k, distance))
            .reduce(|| TopK::new(k), TopK::merge)
            .into_sorted();
    }
    exact_top_k_sequential(data, ids, dim, query, k, distance)
}

/// Single-threaded version of [`exact_top_k`]. Same results.
///
/// # Panics
/// If `data.len() != ids.len() * dim` or `query.len() != dim`.
pub fn exact_top_k_sequential(
    data: &[f32],
    ids: &[u64],
    dim: usize,
    query: &[f32],
    k: usize,
    distance: DistanceFn,
) -> Vec<SearchHit> {
    check_shapes(data, ids, dim, query);
    if k == 0 {
        return Vec::new();
    }
    scan(data, ids, dim, query, k, distance).into_sorted()
}

fn check_shapes(data: &[f32], ids: &[u64], dim: usize, query: &[f32]) {
    assert!(dim > 0, "dimension must be at least 1");
    assert_eq!(data.len(), ids.len() * dim, "data does not match ids * dim");
    assert_eq!(query.len(), dim, "dimension mismatch");
}

fn scan(
    data: &[f32],
    ids: &[u64],
    dim: usize,
    query: &[f32],
    k: usize,
    distance: DistanceFn,
) -> TopK {
    let mut top = TopK::new(k);
    for (row, &id) in data.chunks_exact(dim).zip(ids) {
        top.push(SearchHit {
            id,
            distance: distance(query, row),
        });
    }
    top
}
