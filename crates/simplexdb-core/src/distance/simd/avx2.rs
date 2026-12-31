//! x86_64 AVX2 + FMA kernels.
//!
//! AVX2 and FMA are not part of the x86_64 baseline, so the kernels are
//! compiled with `#[target_feature]` and are only reachable through
//! [`kernels`], which returns `None` unless the running CPU reports both
//! features. That check is what makes the private safe wrappers sound.
//!
//! The main loop processes 32 floats per iteration into four independent
//! accumulators to hide FMA latency, as in the NEON backend.

use core::arch::x86_64::{
    __m256, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps, _mm256_add_ps,
    _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
    _mm256_setzero_ps, _mm256_sub_ps,
};

use super::{Backend, Kernels, kernel_table};
use crate::distance::scalar;

/// `f32` lanes in one 256-bit AVX register.
const LANES: usize = 8;
/// Floats consumed per iteration of the unrolled loop.
const BLOCK: usize = LANES * 4;

/// AVX2 kernels, or `None` if this CPU lacks AVX2 or FMA.
pub(super) fn kernels() -> Option<Kernels> {
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        Some(kernel_table!(Backend::Avx2, dot, l2_squared))
    } else {
        None
    }
}

// The two wrappers below are private to this module and only handed out by
// `kernels()` after feature detection succeeds. Nothing else may call them.

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: this function is only reachable through `kernels()`, which
    // verified at runtime that the CPU supports AVX2 and FMA.
    unsafe { dot_avx2(a, b) }
}

fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: as for `dot`, AVX2 and FMA support was verified by `kernels()`.
    unsafe { l2_squared_avx2(a, b) }
}

#[target_feature(enable = "avx2,fma")]
fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    let n = a.len();
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;
    let mut acc = [_mm256_setzero_ps(); 4];

    // SAFETY: every load reads LANES floats starting at `i + k` where the
    // loop condition guarantees `i + k + LANES <= n`, and both slices have
    // length `n` (asserted above). `loadu` has no alignment
    // requirement.
    unsafe {
        while i + BLOCK <= n {
            for (k, acc) in acc.iter_mut().enumerate() {
                let off = i + k * LANES;
                *acc = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(off)),
                    _mm256_loadu_ps(pb.add(off)),
                    *acc,
                );
            }
            i += BLOCK;
        }
        while i + LANES <= n {
            acc[0] = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i)),
                _mm256_loadu_ps(pb.add(i)),
                acc[0],
            );
            i += LANES;
        }
    }

    horizontal_sum(acc) + scalar::dot(&a[i..], &b[i..])
}

#[target_feature(enable = "avx2,fma")]
fn l2_squared_avx2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    let n = a.len();
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;
    let mut acc = [_mm256_setzero_ps(); 4];

    // SAFETY: same bounds argument as `dot_avx2`.
    unsafe {
        while i + BLOCK <= n {
            for (k, acc) in acc.iter_mut().enumerate() {
                let off = i + k * LANES;
                let d = _mm256_sub_ps(_mm256_loadu_ps(pa.add(off)), _mm256_loadu_ps(pb.add(off)));
                *acc = _mm256_fmadd_ps(d, d, *acc);
            }
            i += BLOCK;
        }
        while i + LANES <= n {
            let d = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
            acc[0] = _mm256_fmadd_ps(d, d, acc[0]);
            i += LANES;
        }
    }

    horizontal_sum(acc) + scalar::l2_squared(&a[i..], &b[i..])
}

/// Sum all lanes of all four accumulators.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn horizontal_sum(acc: [__m256; 4]) -> f32 {
    let v = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    // Fold 8 lanes -> 4 -> 2 -> 1.
    let quad = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let pair = _mm_add_ps(quad, _mm_movehl_ps(quad, quad));
    let single = _mm_add_ss(pair, _mm_shuffle_ps::<0b01>(pair, pair));
    _mm_cvtss_f32(single)
}
