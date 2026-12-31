//! Shared helpers for SimplexDB benchmarks: datasets, recall, and latency.

pub mod datasets;
pub mod eval;

/// Deterministic pseudo-random vectors with components uniform in `[-1, 1)`.
///
/// Uses SplitMix64 so benchmark inputs are identical across runs, machines,
/// and future dependency upgrades.
pub fn random_vectors(count: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut state = seed;
    (0..count)
        .map(|_| (0..dim).map(|_| unit_f32(splitmix64(&mut state))).collect())
        .collect()
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Map the top 24 bits of `bits` to a float in `[-1, 1)`.
fn unit_f32(bits: u64) -> f32 {
    (bits >> 40) as f32 / (1u64 << 23) as f32 - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_matches_request() {
        let v = random_vectors(5, 384, 1);
        assert_eq!(v.len(), 5);
        assert!(v.iter().all(|x| x.len() == 384));
    }

    #[test]
    fn same_seed_same_vectors() {
        assert_eq!(random_vectors(3, 16, 42), random_vectors(3, 16, 42));
        assert_ne!(random_vectors(3, 16, 42), random_vectors(3, 16, 43));
    }

    #[test]
    fn components_are_in_range_and_spread() {
        let v: Vec<f32> = random_vectors(100, 100, 7).concat();
        assert!(v.iter().all(|x| (-1.0..1.0).contains(x)));
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        assert!(mean.abs() < 0.02, "mean {mean} not centered");
        assert!(v.iter().any(|&x| x < -0.99) && v.iter().any(|&x| x > 0.99));
    }
}
