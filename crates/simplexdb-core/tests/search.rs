//! Flat store layout and the exact top-k scan.

use simplexdb_core::search::{PARALLEL_CHUNK_ROWS, exact_top_k, exact_top_k_sequential};
use simplexdb_core::store::FlatStore;
use simplexdb_core::{Metric, SearchHit};

/// Deterministic vectors in [-1, 1) (SplitMix64), no extra dependencies.
fn vectors(count: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut s = seed;
    let mut next = move || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    (0..count)
        .map(|_| (0..dim).map(|_| next()).collect())
        .collect()
}

#[test]
fn exact_top_k_matches_a_full_sort() {
    let dim = 8;
    let rows = 300;
    let data: Vec<f32> = vectors(rows, dim, 11).concat();
    let ids: Vec<u64> = (0..rows as u64).map(|i| i * 7).collect();
    let dist = Metric::L2.prepared_distance_fn();
    let q = &vectors(1, dim, 12)[0];
    let mut all: Vec<SearchHit> = data
        .chunks_exact(dim)
        .zip(&ids)
        .map(|(row, &id)| SearchHit {
            id,
            distance: dist(q, row),
        })
        .collect();
    all.sort_by(SearchHit::rank_cmp);
    for k in [0, 1, 5, 299, 300, 1000] {
        let want: Vec<SearchHit> = all.iter().copied().take(k).collect();
        assert_eq!(exact_top_k(&data, &ids, dim, q, k, dist), want, "k {k}");
    }
}

#[test]
fn rank_order_breaks_ties_by_id() {
    let a = SearchHit {
        id: 2,
        distance: 1.0,
    };
    let b = SearchHit {
        id: 1,
        distance: 1.0,
    };
    let c = SearchHit {
        id: 0,
        distance: 2.0,
    };
    let mut hits = vec![c, a, b];
    hits.sort_by(SearchHit::rank_cmp);
    assert_eq!(hits, [b, a, c]);
}

#[test]
#[should_panic(expected = "dimension mismatch")]
fn exact_top_k_rejects_wrong_query_length() {
    let dist = Metric::L2.prepared_distance_fn();
    exact_top_k(&[0.0; 4], &[1, 2], 2, &[0.0; 3], 1, dist);
}

#[test]
fn parallel_and_sequential_scans_agree() {
    // Enough rows for several parallel chunks plus a partial one.
    let rows = PARALLEL_CHUNK_ROWS * 3 + 17;
    let dim = 16;
    let data: Vec<f32> = vectors(rows, dim, 5).concat();
    let row_ids: Vec<u64> = (0..rows as u64).rev().collect();
    let dist = Metric::L2.prepared_distance_fn();
    for q in vectors(10, dim, 6) {
        for k in [1, 10, 100] {
            assert_eq!(
                exact_top_k(&data, &row_ids, dim, &q, k, dist),
                exact_top_k_sequential(&data, &row_ids, dim, &q, k, dist),
                "k {k}"
            );
        }
    }
}

#[test]
fn flat_store_keeps_rows_contiguous() {
    let mut s = FlatStore::new(2);
    s.upsert(10, &[1.0, 2.0]);
    s.upsert(20, &[3.0, 4.0]);
    s.upsert(30, &[5.0, 6.0]);
    s.delete(10);
    assert_eq!(s.len(), 2);
    assert_eq!(s.data().len(), 4);
    assert_eq!(s.ids().len(), 2);
    for (row, id) in s.ids().iter().enumerate() {
        assert_eq!(s.get(*id).unwrap(), &s.data()[row * 2..row * 2 + 2]);
    }
}
