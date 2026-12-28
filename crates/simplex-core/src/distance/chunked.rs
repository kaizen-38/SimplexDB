//! Portable kernels written so the compiler can vectorize them.
//!
//! The naive kernels in [`scalar`](super::scalar) sum into one accumulator.
//! Floating-point addition is not associative, so the compiler must keep that
//! order and cannot use SIMD. Here each of `ACC` lanes has its own
//! accumulator, which gives the compiler independent additions it is allowed
//! to map onto vector registers. The result differs from the naive sum only
//! by rounding.
//!
//! No `unsafe`, no intrinsics: the same code vectorizes to whatever the
//! compilation target supports (SSE2 on baseline x86_64, NEON on aarch64,
//! `simd128` on WebAssembly when enabled).

use super::scalar;

/// Independent accumulators. 16 floats fill four 128-bit or two 256-bit
/// registers, enough to hide add latency on current cores.
const ACC: usize = 16;

/// Inner product of `a` and `b`.
///
/// # Panics
/// If `a` and `b` have different lengths.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    let (blocks_a, tail_a) = a.as_chunks::<ACC>();
    let (blocks_b, tail_b) = b.as_chunks::<ACC>();
    let mut acc = [0.0f32; ACC];
    for (x, y) in blocks_a.iter().zip(blocks_b) {
        for ((s, &x), &y) in acc.iter_mut().zip(x).zip(y) {
            *s += x * y;
        }
    }
    reduce(acc) + scalar::dot(tail_a, tail_b)
}

/// Squared Euclidean distance between `a` and `b`.
///
/// # Panics
/// If `a` and `b` have different lengths.
pub fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    let (blocks_a, tail_a) = a.as_chunks::<ACC>();
    let (blocks_b, tail_b) = b.as_chunks::<ACC>();
    let mut acc = [0.0f32; ACC];
    for (x, y) in blocks_a.iter().zip(blocks_b) {
        for ((s, &x), &y) in acc.iter_mut().zip(x).zip(y) {
            let d = x - y;
            *s += d * d;
        }
    }
    reduce(acc) + scalar::l2_squared(tail_a, tail_b)
}

/// Pairwise reduction of the accumulators (also vectorizes).
#[inline(always)]
fn reduce(acc: [f32; ACC]) -> f32 {
    let mut half = [0.0f32; ACC / 2];
    for (h, (lo, hi)) in half
        .iter_mut()
        .zip(acc[..ACC / 2].iter().zip(&acc[ACC / 2..]))
    {
        *h = lo + hi;
    }
    half.iter().sum()
}
