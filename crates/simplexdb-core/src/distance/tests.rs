use super::*;

const EPS: f32 = 1e-5;

fn assert_close(actual: f32, expected: f32) {
    let tol = EPS * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected}, got {actual} (tolerance {tol})"
    );
}

/// Small deterministic xorshift generator so tests need no extra dependencies.
struct Rng(u64);

impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        // Uniform in [-1, 1).
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    fn vector(&mut self, dim: usize) -> Vec<f32> {
        (0..dim).map(|_| self.next_f32()).collect()
    }
}

const ALL_METRICS: [Metric; 3] = [Metric::Cosine, Metric::L2, Metric::Dot];

// ---- scalar kernels -------------------------------------------------------

#[test]
fn dot_known_value() {
    assert_close(scalar::dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
}

#[test]
fn l2_squared_known_value() {
    assert_close(scalar::l2_squared(&[1.0, 2.0, 3.0], &[4.0, 6.0, 8.0]), 50.0);
}

#[test]
fn norm_known_value() {
    assert_close(scalar::norm(&[3.0, 4.0]), 5.0);
}

#[test]
#[should_panic(expected = "dimension mismatch")]
fn scalar_dot_rejects_mismatched_lengths() {
    scalar::dot(&[1.0, 2.0], &[1.0]);
}

#[test]
#[should_panic(expected = "dimension mismatch")]
fn scalar_l2_rejects_mismatched_lengths() {
    scalar::l2_squared(&[1.0], &[1.0, 2.0]);
}

#[test]
#[should_panic(expected = "dimension mismatch")]
fn metric_distance_rejects_mismatched_lengths() {
    Metric::L2.distance(&[1.0; 16], &[1.0; 17]);
}

#[test]
fn kernels_on_empty_slices_are_zero() {
    assert_eq!(scalar::dot(&[], &[]), 0.0);
    assert_eq!(scalar::l2_squared(&[], &[]), 0.0);
    assert_eq!(scalar::norm(&[]), 0.0);
}

// ---- Metric::distance known values -----------------------------------------

#[test]
fn l2_distance_is_squared_euclidean() {
    assert_close(Metric::L2.distance(&[0.0, 0.0], &[3.0, 4.0]), 25.0);
}

#[test]
fn dot_distance_is_negated_inner_product() {
    assert_close(
        Metric::Dot.distance(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]),
        -32.0,
    );
}

#[test]
fn cosine_distance_reference_angles() {
    let a = [1.0, 0.0];
    assert_close(Metric::Cosine.distance(&a, &[2.0, 0.0]), 0.0); // same direction
    assert_close(Metric::Cosine.distance(&a, &[0.0, 5.0]), 1.0); // orthogonal
    assert_close(Metric::Cosine.distance(&a, &[-3.0, 0.0]), 2.0); // opposite
}

#[test]
fn cosine_distance_ignores_magnitude() {
    let mut rng = Rng(7);
    let a = rng.vector(64);
    let b = rng.vector(64);
    let scaled: Vec<f32> = b.iter().map(|x| x * 42.5).collect();
    assert_close(
        Metric::Cosine.distance(&a, &b),
        Metric::Cosine.distance(&a, &scaled),
    );
}

// ---- metric properties -----------------------------------------------------

#[test]
fn all_metrics_are_symmetric() {
    let mut rng = Rng(42);
    for _ in 0..100 {
        let a = rng.vector(37);
        let b = rng.vector(37);
        for m in ALL_METRICS {
            assert_close(m.distance(&a, &b), m.distance(&b, &a));
        }
    }
}

#[test]
fn self_distance_is_minimal() {
    let mut rng = Rng(3);
    for _ in 0..100 {
        let a = rng.vector(128);
        assert_close(Metric::L2.distance(&a, &a), 0.0);
        assert_close(Metric::Cosine.distance(&a, &a), 0.0);
    }
}

#[test]
fn l2_and_cosine_are_non_negative_and_bounded() {
    let mut rng = Rng(11);
    for _ in 0..200 {
        let a = rng.vector(16);
        let b = rng.vector(16);
        assert!(Metric::L2.distance(&a, &b) >= 0.0);
        let c = Metric::Cosine.distance(&a, &b);
        assert!(
            (0.0..=2.0).contains(&c),
            "cosine distance {c} out of [0, 2]"
        );
    }
}

// ---- zero-vector edge cases ------------------------------------------------

#[test]
fn cosine_with_zero_vector_is_one() {
    let zero = [0.0; 8];
    let v = [1.0, -2.0, 3.0, 0.5, 0.0, 1.0, 1.0, 2.0];
    assert_eq!(Metric::Cosine.distance(&zero, &v), 1.0);
    assert_eq!(Metric::Cosine.distance(&v, &zero), 1.0);
    assert_eq!(Metric::Cosine.distance(&zero, &zero), 1.0);
}

#[test]
fn l2_and_dot_with_zero_vector() {
    let zero = [0.0; 2];
    let v = [3.0, 4.0];
    assert_close(Metric::L2.distance(&zero, &v), 25.0);
    assert_close(Metric::Dot.distance(&zero, &v), 0.0);
}

#[test]
fn distances_are_finite() {
    let zero = [0.0; 4];
    for m in ALL_METRICS {
        assert!(
            m.distance(&zero, &zero).is_finite(),
            "{m:?} produced NaN/inf"
        );
    }
}

// ---- normalization and prepared kernels ------------------------------------

#[test]
fn normalize_produces_unit_vector() {
    let mut v = vec![3.0, 4.0];
    assert!(normalize(&mut v));
    assert_close(v[0], 0.6);
    assert_close(v[1], 0.8);
    assert_close(scalar::norm(&v), 1.0);
}

#[test]
fn normalize_rejects_zero_vector() {
    let mut v = vec![0.0; 4];
    assert!(!normalize(&mut v));
    assert_eq!(v, vec![0.0; 4]);
}

#[test]
fn prepare_only_changes_cosine_vectors() {
    let original = vec![3.0, 4.0];

    let mut v = original.clone();
    Metric::L2.prepare(&mut v);
    assert_eq!(v, original);

    let mut v = original.clone();
    Metric::Dot.prepare(&mut v);
    assert_eq!(v, original);

    let mut v = original.clone();
    Metric::Cosine.prepare(&mut v);
    assert_close(scalar::norm(&v), 1.0);
}

#[test]
fn prepared_kernel_matches_raw_distance() {
    let mut rng = Rng(99);
    for _ in 0..100 {
        let a = rng.vector(96);
        let b = rng.vector(96);
        for m in ALL_METRICS {
            let (mut pa, mut pb) = (a.clone(), b.clone());
            m.prepare(&mut pa);
            m.prepare(&mut pb);
            let kernel = m.prepared_distance_fn();
            let tol = 1e-4 * m.distance(&a, &b).abs().max(1.0);
            assert!(
                (kernel(&pa, &pb) - m.distance(&a, &b)).abs() <= tol,
                "{m:?}: prepared {} vs raw {}",
                kernel(&pa, &pb),
                m.distance(&a, &b)
            );
        }
    }
}
