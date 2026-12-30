//! A named set of vectors with one metric and one index.

use crate::Metric;
use crate::error::{Error, Result};
use crate::index::{AnnIndex, FlatIndex};
use crate::search::SearchHit;
use crate::store::FlatStore;

/// How a collection answers queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IndexKind {
    /// Exact brute-force scan. Always returns the true nearest neighbors.
    #[default]
    Flat,
}

/// Settings fixed when a collection is created.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CollectionConfig {
    /// Length of every vector in the collection.
    pub dim: usize,
    /// Distance metric.
    pub metric: Metric,
    /// Index used for search.
    pub index: IndexKind,
}

impl CollectionConfig {
    /// Config with the default (flat) index.
    pub fn new(dim: usize, metric: Metric) -> Self {
        Self {
            dim,
            metric,
            index: IndexKind::default(),
        }
    }
}

/// Most vectors a collection holds. Row and graph IDs are `u32` internally,
/// which halves the memory of HNSW neighbor lists.
pub const MAX_VECTORS: usize = u32::MAX as usize;

/// An in-memory collection of vectors.
///
/// Vectors are stored after [`Metric::prepare`], so a `Cosine` collection
/// stores and returns unit-length vectors.
#[derive(Debug, Clone)]
pub struct Collection {
    config: CollectionConfig,
    index: FlatIndex,
}

impl Collection {
    /// Create an empty collection.
    pub fn new(config: CollectionConfig) -> Result<Self> {
        if config.dim == 0 {
            return Err(Error::ZeroDimension);
        }
        let index = match config.index {
            IndexKind::Flat => FlatIndex::new(config.dim, config.metric),
        };
        Ok(Self { config, index })
    }

    /// The collection's configuration.
    pub fn config(&self) -> &CollectionConfig {
        &self.config
    }

    /// Number of vectors.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Whether the collection is empty.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Insert `vector` under `id`, replacing any existing vector with that ID.
    /// Returns `true` if `id` was new.
    pub fn upsert(&mut self, id: u64, vector: &[f32]) -> Result<bool> {
        let prepared = self.prepare(vector)?;
        if !self.index.contains(id) && self.index.len() >= MAX_VECTORS {
            return Err(Error::CapacityExceeded { max: MAX_VECTORS });
        }
        Ok(self.index.upsert(id, &prepared))
    }

    /// Remove `id`. Returns `true` if it was present.
    pub fn delete(&mut self, id: u64) -> bool {
        self.index.remove(id)
    }

    /// The stored (prepared) vector for `id`.
    pub fn get(&self, id: u64) -> Option<&[f32]> {
        self.index.get(id)
    }

    /// Read-only access to the underlying vector storage.
    pub fn store(&self) -> &FlatStore {
        self.index.store()
    }

    /// The `k` vectors nearest to `query`, closest first.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchHit>> {
        let query = self.prepare(query)?;
        Ok(self.index.search(&query, k))
    }

    /// Validate `vector` and return the form that is stored or compared.
    fn prepare(&self, vector: &[f32]) -> Result<Vec<f32>> {
        if vector.len() != self.config.dim {
            return Err(Error::DimensionMismatch {
                expected: self.config.dim,
                actual: vector.len(),
            });
        }
        if let Some((index, &value)) = vector.iter().enumerate().find(|(_, x)| !x.is_finite()) {
            return Err(Error::NonFinite { index, value });
        }
        let mut v = vector.to_vec();
        self.config.metric.prepare(&mut v);
        Ok(v)
    }
}
