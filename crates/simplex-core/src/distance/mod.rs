//! Distance metrics.
//!
//! Every metric is expressed as a *distance*: lower always means more similar.
//! That lets indexes rank candidates the same way regardless of metric.
//!
//! | Metric   | Distance returned                  | Range for unit vectors |
//! |----------|------------------------------------|------------------------|
//! | `Cosine` | `1 - cos(a, b)`                    | `[0, 2]`               |
//! | `L2`     | squared Euclidean, `sum((a-b)^2)`  | `[0, 4]`               |
//! | `Dot`    | negated inner product, `-(a . b)`  | `[-1, 1]`              |
//!
//! `L2` returns the *squared* distance. It ranks identically to the true
//! Euclidean distance and skips a square root per comparison.
//!
//! Callers must pass slices of equal length. Collections validate dimensions
//! at their boundary, so the kernels only check this in debug builds.

pub mod scalar;

/// A distance kernel over two equal-length vectors. Lower is more similar.
pub type DistanceFn = fn(&[f32], &[f32]) -> f32;

/// Similarity metric for a collection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metric {
    /// Cosine distance, `1 - cos(a, b)`. Best for text embeddings.
    Cosine,
    /// Squared Euclidean distance. Best for spatial or image embeddings.
    L2,
    /// Negated inner product. Best for embeddings that are already normalized
    /// or where magnitude carries meaning.
    Dot,
}

impl Metric {
    /// Distance between two raw (unprepared) vectors.
    ///
    /// For `Cosine` this computes both norms on every call. Zero vectors have
    /// no direction, so their cosine distance to anything is defined as `1.0`.
    pub fn distance(self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Metric::Cosine => cosine_distance(a, b),
            Metric::L2 => scalar::l2_squared(a, b),
            Metric::Dot => -scalar::dot(a, b),
        }
    }

    /// Kernel to use on vectors that went through [`Metric::prepare`].
    ///
    /// For `Cosine`, prepared vectors are unit length, so the kernel is
    /// `1 - dot(a, b)` and needs no norms. Indexes resolve this once and keep
    /// the function pointer, which avoids a branch per comparison.
    pub fn prepared_distance_fn(self) -> DistanceFn {
        match self {
            Metric::Cosine => prepared_cosine,
            Metric::L2 => scalar::l2_squared,
            Metric::Dot => negated_dot,
        }
    }

    /// Transform a vector in place before it is stored or used as a query.
    ///
    /// `Cosine` normalizes to unit length; the other metrics leave the vector
    /// unchanged. Zero vectors are left as zeros.
    pub fn prepare(self, v: &mut [f32]) {
        if self == Metric::Cosine {
            normalize(v);
        }
    }
}

/// Scale `v` to unit length in place. Returns `false` (and leaves `v`
/// unchanged) if `v` has zero or non-finite norm.
pub fn normalize(v: &mut [f32]) -> bool {
    let n = scalar::norm(v);
    if n == 0.0 || !n.is_finite() {
        return false;
    }
    let inv = 1.0 / n;
    v.iter_mut().for_each(|x| *x *= inv);
    true
}

/// `1 - cos(a, b)` on raw vectors, clamped to `[0, 2]` to absorb rounding.
fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    let denom = scalar::norm(a) * scalar::norm(b);
    if denom == 0.0 || !denom.is_finite() {
        return 1.0;
    }
    (1.0 - scalar::dot(a, b) / denom).clamp(0.0, 2.0)
}

/// Cosine distance for unit vectors. Not clamped: it sits on the hot path and
/// rounding below zero does not change rankings.
fn prepared_cosine(a: &[f32], b: &[f32]) -> f32 {
    1.0 - scalar::dot(a, b)
}

fn negated_dot(a: &[f32], b: &[f32]) -> f32 {
    -scalar::dot(a, b)
}

#[cfg(test)]
mod tests;
