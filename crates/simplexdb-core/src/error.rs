//! Error type for collection operations.

/// Errors returned by collection operations.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    /// A collection was configured with zero dimensions.
    #[error("dimension must be at least 1")]
    ZeroDimension,

    /// A vector's length does not match the collection's dimension.
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// The collection's dimension.
        expected: usize,
        /// The length of the vector that was passed.
        actual: usize,
    },

    /// A vector contains NaN or an infinite value.
    #[error("vector component {index} is not finite ({value})")]
    NonFinite {
        /// Position of the first bad component.
        index: usize,
        /// The bad value.
        value: f32,
    },

    /// The collection cannot address more vectors.
    #[error("collection is full ({max} vectors)")]
    CapacityExceeded {
        /// Maximum number of vectors a collection can hold.
        max: usize,
    },
}

/// Result alias for collection operations.
pub type Result<T> = std::result::Result<T, Error>;
