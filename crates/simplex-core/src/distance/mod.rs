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
//! All functions here run on the SIMD backend selected by [`simd::kernels`].
//! Every kernel panics if its two inputs have different lengths.

pub mod chunked;
pub mod scalar;
pub mod simd;

pub use simd::{Backend, Kernels};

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
        let k = simd::kernels();
        match self {
            Metric::Cosine => cosine_distance(k, a, b),
            Metric::L2 => (k.l2_squared)(a, b),
            Metric::Dot => (k.neg_dot)(a, b),
        }
    }

    /// Kernel to use on vectors that went through [`Metric::prepare`].
    ///
    /// For `Cosine`, prepared vectors are unit length, so the kernel is
    /// `1 - dot(a, b)` and needs no norms. Indexes resolve this once and keep
    /// the function pointer, which avoids a branch per comparison.
    pub fn prepared_distance_fn(self) -> DistanceFn {
        let k = simd::kernels();
        match self {
            Metric::Cosine => k.cosine_unit,
            Metric::L2 => k.l2_squared,
            Metric::Dot => k.neg_dot,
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

/// Inner product of `a` and `b`.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    (simd::kernels().dot)(a, b)
}

/// Squared Euclidean distance between `a` and `b`.
pub fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    (simd::kernels().l2_squared)(a, b)
}

/// Euclidean (L2) norm of `v`.
pub fn norm(v: &[f32]) -> f32 {
    dot(v, v).sqrt()
}

/// Scale `v` to unit length in place. Returns `false` (and leaves `v`
/// unchanged) if `v` has zero or non-finite norm.
pub fn normalize(v: &mut [f32]) -> bool {
    let n = norm(v);
    if n == 0.0 || !n.is_finite() {
        return false;
    }
    let inv = 1.0 / n;
    v.iter_mut().for_each(|x| *x *= inv);
    true
}

/// `1 - cos(a, b)` on raw vectors, clamped to `[0, 2]` to absorb rounding.
fn cosine_distance(k: &Kernels, a: &[f32], b: &[f32]) -> f32 {
    let dot = k.dot;
    let denom = dot(a, a).sqrt() * dot(b, b).sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return 1.0;
    }
    (1.0 - dot(a, b) / denom).clamp(0.0, 2.0)
}

#[cfg(test)]
mod tests;
