//! Core engine for SimplexDB: distance math, vector storage, and indexes.
//!
//! This crate has no I/O or networking so it can be compiled to WebAssembly.

pub mod distance;
pub mod search;
pub mod store;

pub use distance::{Backend, DistanceFn, Kernels, Metric};
pub use search::SearchHit;
