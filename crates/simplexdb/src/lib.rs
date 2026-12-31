//! SimplexDB: a vector search engine written from scratch in Rust.
//!
//! This is the crate to depend on. It re-exports the engine from
//! [`simplexdb-core`](https://docs.rs/simplexdb-core) and, as they are
//! released, durability, networking, and cluster support behind cargo
//! features.
//!
//! # Example
//!
//! ```
//! use simplexdb::{Collection, CollectionConfig, Metric};
//!
//! let mut docs = Collection::new(CollectionConfig::new(3, Metric::Cosine))?;
//! docs.upsert(1, &[1.0, 0.0, 0.0])?;
//! docs.upsert(2, &[0.0, 1.0, 0.0])?;
//! docs.upsert(3, &[0.9, 0.1, 0.0])?;
//!
//! let hits = docs.search(&[1.0, 0.05, 0.0], 2)?;
//! assert_eq!(hits.iter().map(|h| h.id).collect::<Vec<_>>(), [1, 3]);
//! # Ok::<(), simplexdb::Error>(())
//! ```
//!
//! # Features
//!
//! - `parallel` (default): multi-threaded exact search on the rayon pool.
//!   Disable for WebAssembly or single-threaded embedding.

pub use simplexdb_core::*;
