//! Index abstraction shared by exact and approximate search.
//!
//! Indexes work on *prepared* vectors (see [`Metric::prepare`]): a `Cosine`
//! index expects unit-length inputs. [`Collection`](crate::Collection)
//! validates and prepares vectors before they reach an index, and the
//! benchmark harness prepares datasets once up front.

use crate::search::{SearchHit, exact_top_k};
use crate::store::FlatStore;
use crate::{DistanceFn, Metric};

/// A searchable set of prepared vectors.
///
/// Mutation is left to the concrete types, because indexes differ in how
/// they accept writes (the HNSW index will take inserts through `&self`).
pub trait AnnIndex: Send + Sync {
    /// Vector length.
    fn dim(&self) -> usize;
    /// Metric the index ranks by.
    fn metric(&self) -> Metric;
    /// Number of searchable vectors.
    fn len(&self) -> usize;
    /// Whether the index has no searchable vectors.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Up to `k` nearest vectors to the prepared `query`, closest first.
    ///
    /// # Panics
    /// If `query.len() != self.dim()`.
    fn search(&self, query: &[f32], k: usize) -> Vec<SearchHit>;
}

/// Exact index: a brute-force scan over a [`FlatStore`].
#[derive(Debug, Clone)]
pub struct FlatIndex {
    metric: Metric,
    distance: DistanceFn,
    store: FlatStore,
}

impl FlatIndex {
    /// Empty index for prepared vectors of length `dim`.
    ///
    /// # Panics
    /// If `dim` is zero.
    pub fn new(dim: usize, metric: Metric) -> Self {
        Self {
            metric,
            distance: metric.prepared_distance_fn(),
            store: FlatStore::new(dim),
        }
    }

    /// Insert or overwrite a prepared vector. Returns `true` if `id` is new.
    ///
    /// # Panics
    /// If `vector.len() != self.dim()`.
    pub fn upsert(&mut self, id: u64, vector: &[f32]) -> bool {
        self.store.upsert(id, vector)
    }

    /// Remove `id`. Returns `true` if it was present.
    pub fn remove(&mut self, id: u64) -> bool {
        self.store.delete(id)
    }

    /// The stored vector for `id`.
    pub fn get(&self, id: u64) -> Option<&[f32]> {
        self.store.get(id)
    }

    /// Whether `id` is stored.
    pub fn contains(&self, id: u64) -> bool {
        self.store.contains(id)
    }

    /// Read-only access to the underlying storage.
    pub fn store(&self) -> &FlatStore {
        &self.store
    }
}

impl AnnIndex for FlatIndex {
    fn dim(&self) -> usize {
        self.store.dim()
    }

    fn metric(&self) -> Metric {
        self.metric
    }

    fn len(&self) -> usize {
        self.store.len()
    }

    fn search(&self, query: &[f32], k: usize) -> Vec<SearchHit> {
        let store = &self.store;
        exact_top_k(
            store.data(),
            store.ids(),
            store.dim(),
            query,
            k,
            self.distance,
        )
    }
}
