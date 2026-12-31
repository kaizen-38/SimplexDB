//! Core engine for SimplexDB: distance math, vector storage, and indexes.
//!
//! This crate has no I/O or networking so it can be compiled to WebAssembly.
//!
//! ```
//! use simplexdb_core::{Collection, CollectionConfig, Metric};
//!
//! let mut c = Collection::new(CollectionConfig::new(3, Metric::L2))?;
//! c.upsert(1, &[0.0, 0.0, 0.0])?;
//! c.upsert(2, &[1.0, 1.0, 1.0])?;
//! c.upsert(3, &[5.0, 5.0, 5.0])?;
//!
//! let hits = c.search(&[0.9, 1.0, 1.1], 2)?;
//! assert_eq!(hits.iter().map(|h| h.id).collect::<Vec<_>>(), [2, 1]);
//! # Ok::<(), simplexdb_core::Error>(())
//! ```

pub mod collection;
pub mod distance;
pub mod error;
pub mod hnsw;
pub mod index;
pub mod search;
pub mod store;

pub use collection::{Collection, CollectionConfig, IndexKind};
pub use distance::{Backend, DistanceFn, Kernels, Metric};
pub use error::{Error, Result};
pub use hnsw::{HnswIndex, HnswParams};
pub use index::{AnnIndex, FlatIndex};
pub use search::SearchHit;
