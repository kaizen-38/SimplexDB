//! Every SIMD backend must agree with the scalar reference.
//!
//! Floating-point addition is not associative, and SIMD kernels sum in a
//! different order than the scalar loop. So every backend (scalar included)
//! is compared against an `f64` reference using the standard worst-case bound
//! for an `n`-term `f32` sum: `|error| <= n * eps * sum(|term_i|)`.
//!
//! The bound scales with `sum(|term_i|)` rather than the result, because heavy
//! cancellation in `dot` can make the result tiny while rounding error stays
//! proportional to the terms.
//!
//! Dropped or double-counted tail elements are caught exactly by
//! `small_integer_inputs_are_exact`, where every partial sum is representable.

use proptest::prelude::*;

use super::*;

/// Exact-enough reference: `(value, sum of |terms|)` computed in `f64`.
fn reference(a: &[f32], b: &[f32], term: fn(f64, f64) -> f64) -> (f64, f64) {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| term(f64::from(x), f64::from(y)))
        .fold((0.0, 0.0), |(sum, mag), t| (sum + t, mag + t.abs()))
}

fn assert_within_bound(name: &str, backend: Backend, got: f32, (want, mag): (f64, f64), n: usize) {
    // +4 covers per-term rounding (L2 rounds the subtraction and the square)
    // and the final horizontal reduction.
    let bound = (n as f64 + 4.0) * f64::from(f32::EPSILON) * mag + f64::from(f32::MIN_POSITIVE);
    let err = (f64::from(got) - want).abs();
    assert!(
        err <= bound,
        "{backend:?} {name} len {n}: got {got}, want {want}, error {err:e} > bound {bound:e}"
    );
}

fn native() -> Vec<Kernels> {
    available_kernels()
        .into_iter()
        .filter(|k| !matches!(k.backend, Backend::Scalar | Backend::Chunked))
        .collect()
}

fn check_all_backends(a: &[f32], b: &[f32]) {
    let n = a.len();
    let want_dot = reference(a, b, |x, y| x * y);
    let want_l2 = reference(a, b, |x, y| (x - y) * (x - y));
    for k in available_kernels() {
        assert_within_bound("dot", k.backend, (k.dot)(a, b), want_dot, n);
        assert_within_bound("l2", k.backend, (k.l2_squared)(a, b), want_l2, n);
        assert_eq!((k.neg_dot)(a, b), -(k.dot)(a, b));
        assert_eq!((k.cosine_unit)(a, b), 1.0 - (k.dot)(a, b));
    }
}

fn ramp(len: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..len)
        .map(|i| ((i as f32 * scale + offset).sin()) * 3.0)
        .collect()
}

#[test]
fn native_backend_matches_target() {
    let backends: Vec<Backend> = native().iter().map(|k| k.backend).collect();
    if cfg!(target_arch = "aarch64") {
        let expected = if cfg!(feature = "neon-intrinsics") {
            vec![Backend::Neon]
        } else {
            vec![]
        };
        assert_eq!(backends, expected);
    }
    #[cfg(target_arch = "x86_64")]
    {
        let has_avx2 =
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        assert_eq!(
            backends,
            if has_avx2 {
                vec![Backend::Avx2]
            } else {
                vec![]
            }
        );
    }
}

#[test]
fn portable_backends_are_always_available() {
    let backends: Vec<Backend> = available_kernels().iter().map(|k| k.backend).collect();
    assert_eq!(backends[..2], [Backend::Scalar, Backend::Chunked]);
}

#[test]
fn selected_backend_is_native_or_chunked() {
    let selected = kernels().backend;
    if cfg!(feature = "force-portable") {
        assert_eq!(selected, Backend::Chunked);
    } else {
        let best = native().first().map_or(Backend::Chunked, |k| k.backend);
        assert_eq!(selected, best);
    }
}

#[test]
fn naive_scalar_is_never_selected() {
    assert_ne!(kernels().backend, Backend::Scalar);
}

/// CI sets `SIMPLEXDB_EXPECT_BACKEND` per runner so that a runner silently
/// lacking AVX2 (which would skip the AVX2 equivalence checks) fails loudly
/// instead of passing.
#[test]
fn selected_backend_matches_ci_expectation() {
    let Ok(expected) = std::env::var("SIMPLEXDB_EXPECT_BACKEND") else {
        return;
    };
    let actual = format!("{:?}", kernels().backend).to_lowercase();
    assert_eq!(actual, expected.to_lowercase(), "unexpected SIMD backend");
}

#[test]
fn every_length_up_to_80_covers_all_tail_paths() {
    // Covers empty input, lengths below one register, every remainder after
    // the unrolled loop, and several full unrolled iterations.
    for len in 0..=80 {
        let a = ramp(len, 0.37, 0.1);
        let b = ramp(len, 0.91, 2.0);
        check_all_backends(&a, &b);
    }
}

#[test]
fn small_integer_inputs_are_exact() {
    // Small integers and their sums are exact in f32, so any summation order
    // must give the exact answer. Element i is (i % 5 + 1), so a skipped or
    // repeated element changes the result.
    for len in 0..=80 {
        let a: Vec<f32> = (0..len).map(|i| (i % 5 + 1) as f32).collect();
        let ones = vec![1.0; len];
        let zeros = vec![0.0; len];
        let want_dot: f32 = a.iter().sum();
        let want_l2: f32 = a.iter().map(|x| x * x).sum();
        for k in available_kernels() {
            assert_eq!(
                (k.dot)(&a, &ones),
                want_dot,
                "{:?} dot len {len}",
                k.backend
            );
            assert_eq!(
                (k.l2_squared)(&a, &zeros),
                want_l2,
                "{:?} l2 len {len}",
                k.backend
            );
        }
    }
}

#[test]
fn identical_inputs_give_zero_l2() {
    for k in available_kernels() {
        for len in [1, 7, 16, 33, 384, 1536] {
            let a = ramp(len, 0.5, 0.0);
            assert_eq!((k.l2_squared)(&a, &a), 0.0, "{:?} len {len}", k.backend);
        }
    }
}

#[test]
fn unaligned_subslices_are_handled() {
    let a = ramp(1100, 0.13, 0.0);
    let b = ramp(1100, 0.29, 1.0);
    for start in 0..8 {
        check_all_backends(&a[start..start + 1024], &b[start + 1..start + 1025]);
    }
}

#[test]
fn mismatched_lengths_panic_on_every_backend() {
    for k in available_kernels() {
        for f in [k.dot, k.l2_squared] {
            let result = std::panic::catch_unwind(|| f(&[1.0; 9], &[1.0; 8]));
            assert!(
                result.is_err(),
                "{:?} accepted mismatched lengths",
                k.backend
            );
        }
    }
}

fn vector_pair() -> impl Strategy<Value = (Vec<f32>, Vec<f32>)> {
    (1usize..=2048).prop_flat_map(|len| {
        (
            prop::collection::vec(-100.0f32..100.0, len),
            prop::collection::vec(-100.0f32..100.0, len),
        )
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn backends_match_scalar_on_random_vectors((a, b) in vector_pair()) {
        check_all_backends(&a, &b);
    }
}
