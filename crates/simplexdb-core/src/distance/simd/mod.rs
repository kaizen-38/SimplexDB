//! SIMD kernels and runtime dispatch.
//!
//! Each backend provides `dot` and `l2_squared`. The best backend for the
//! running CPU is chosen once, on first use, and cached as a [`Kernels`] table
//! of plain function pointers, so hot loops pay no feature checks.
//!
//! | Target                  | Default backend | How it is selected                      |
//! |-------------------------|-----------------|-----------------------------------------|
//! | `x86_64` with AVX2+FMA  | AVX2            | `is_x86_feature_detected!` at first use |
//! | anything else           | Chunked         | Fallback                                |
//!
//! The choice comes from benchmarks (see `docs/benchmarks.md`). AVX2
//! intrinsics run 1.5-2.4x faster than the auto-vectorized chunked kernels
//! on x86_64, because baseline x86_64 code can only vectorize to 128-bit SSE2
//! without FMA. On aarch64 the compiler vectorizes the chunked kernels as well
//! as the hand-written NEON ones (within 12%, no consistent winner), so NEON intrinsics are opt-in
//! through the `neon-intrinsics` cargo feature.
//!
//! The `force-portable` feature always selects the chunked kernels, which
//! lets CI test the fallback on machines that have AVX2.
//!
//! The naive [`Backend::Scalar`] kernels are never selected. They are the
//! reference that every other backend is tested against.

use std::sync::OnceLock;

use super::{chunked, scalar};

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    feature = "neon-intrinsics"
))]
mod neon;

/// Instruction set a [`Kernels`] table runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Backend {
    /// Portable Rust with a single accumulator. The test reference; never
    /// selected, because the compiler cannot vectorize it.
    Scalar,
    /// Portable Rust with independent accumulators that the compiler
    /// auto-vectorizes for the compilation target. The default everywhere
    /// except x86_64 with AVX2.
    Chunked,
    /// Arm NEON intrinsics (128-bit, 4 lanes of `f32`). Opt-in through the
    /// `neon-intrinsics` feature.
    Neon,
    /// x86 AVX2 with FMA (256-bit, 8 lanes of `f32`).
    Avx2,
}

/// A table of kernels for one backend.
///
/// Every kernel panics if its two inputs have different lengths.
#[derive(Debug, Clone, Copy)]
pub struct Kernels {
    /// Instruction set these kernels use.
    pub backend: Backend,
    /// Inner product, `a . b`.
    pub dot: fn(&[f32], &[f32]) -> f32,
    /// Squared Euclidean distance.
    pub l2_squared: fn(&[f32], &[f32]) -> f32,
    /// Negated inner product, `-(a . b)`. The `Dot` metric's distance.
    pub neg_dot: fn(&[f32], &[f32]) -> f32,
    /// `1 - (a . b)`. Cosine distance for unit-length inputs.
    pub cosine_unit: fn(&[f32], &[f32]) -> f32,
}

/// Build a [`Kernels`] table from a backend's `dot` and `l2_squared`.
///
/// The derived kernels are separate functions (rather than closures over a
/// pointer) so each one inlines its backend's `dot` directly.
macro_rules! kernel_table {
    ($backend:expr, $dot:path, $l2:path) => {{
        fn neg_dot(a: &[f32], b: &[f32]) -> f32 {
            -$dot(a, b)
        }
        fn cosine_unit(a: &[f32], b: &[f32]) -> f32 {
            1.0 - $dot(a, b)
        }
        Kernels {
            backend: $backend,
            dot: $dot,
            l2_squared: $l2,
            neg_dot,
            cosine_unit,
        }
    }};
}
// Re-exported for the native backend modules.
#[cfg(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        feature = "neon-intrinsics"
    )
))]
pub(crate) use kernel_table;

/// Kernels for the naive scalar reference backend. Always available.
pub fn scalar_kernels() -> Kernels {
    kernel_table!(Backend::Scalar, scalar::dot, scalar::l2_squared)
}

/// Kernels for the auto-vectorized portable backend. Always available.
pub fn chunked_kernels() -> Kernels {
    kernel_table!(Backend::Chunked, chunked::dot, chunked::l2_squared)
}

/// The kernels selected for this process.
///
/// The choice is made on the first call and never changes afterwards.
pub fn kernels() -> &'static Kernels {
    static SELECTED: OnceLock<Kernels> = OnceLock::new();
    SELECTED.get_or_init(select)
}

/// Every backend this CPU can run: scalar, chunked, then any native SIMD
/// backend. Used by tests and benchmarks to compare backends.
pub fn available_kernels() -> Vec<Kernels> {
    let mut all = vec![scalar_kernels(), chunked_kernels()];
    all.extend(native_kernels());
    all
}

fn select() -> Kernels {
    if cfg!(feature = "force-portable") {
        return chunked_kernels();
    }
    native_kernels().unwrap_or_else(chunked_kernels)
}

#[cfg(target_arch = "x86_64")]
fn native_kernels() -> Option<Kernels> {
    avx2::kernels()
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    feature = "neon-intrinsics"
))]
fn native_kernels() -> Option<Kernels> {
    Some(neon::kernels())
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        feature = "neon-intrinsics"
    )
)))]
fn native_kernels() -> Option<Kernels> {
    None
}

#[cfg(test)]
mod tests;
