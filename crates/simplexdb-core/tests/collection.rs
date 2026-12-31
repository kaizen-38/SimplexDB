//! Collection, flat store, and exact search behavior.

use std::collections::HashMap;

use proptest::prelude::*;
use simplexdb_core::{Collection, CollectionConfig, Error, Metric, SearchHit};

const METRICS: [Metric; 3] = [Metric::Cosine, Metric::L2, Metric::Dot];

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

fn collection(dim: usize, metric: Metric) -> Collection {
    Collection::new(CollectionConfig::new(dim, metric)).unwrap()
}

/// Reference answer: score everything with the raw metric, full sort.
fn naive_top_k(points: &[(u64, Vec<f32>)], query: &[f32], k: usize, m: Metric) -> Vec<u64> {
    let mut scored: Vec<SearchHit> = points
        .iter()
        .map(|(id, v)| SearchHit {
            id: *id,
            distance: m.distance(query, v),
        })
        .collect();
    scored.sort_by(SearchHit::rank_cmp);
    scored.into_iter().take(k).map(|h| h.id).collect()
}

fn ids(hits: &[SearchHit]) -> Vec<u64> {
    hits.iter().map(|h| h.id).collect()
}

// ---- configuration and validation ------------------------------------------

#[test]
fn zero_dimension_is_rejected() {
    let err = Collection::new(CollectionConfig::new(0, Metric::L2)).unwrap_err();
    assert_eq!(err, Error::ZeroDimension);
}

#[test]
fn wrong_dimension_is_rejected_on_upsert_and_search() {
    let mut c = collection(4, Metric::L2);
    let mismatch = Error::DimensionMismatch {
        expected: 4,
        actual: 3,
    };
    assert_eq!(c.upsert(1, &[1.0, 2.0, 3.0]).unwrap_err(), mismatch);
    assert_eq!(c.search(&[1.0, 2.0, 3.0], 1).unwrap_err(), mismatch);
    assert!(c.is_empty());
}

#[test]
fn non_finite_values_are_rejected() {
    let mut c = collection(3, Metric::L2);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = c.upsert(1, &[0.0, bad, 1.0]).unwrap_err();
        assert!(
            matches!(err, Error::NonFinite { index: 1, .. }),
            "got {err:?}"
        );
        let err = c.search(&[bad, 0.0, 0.0], 1).unwrap_err();
        assert!(matches!(err, Error::NonFinite { index: 0, .. }));
    }
    assert!(c.is_empty());
}

// ---- CRUD -------------------------------------------------------------------

#[test]
fn upsert_inserts_then_overwrites() {
    let mut c = collection(2, Metric::L2);
    assert!(c.upsert(7, &[1.0, 2.0]).unwrap());
    assert!(!c.upsert(7, &[3.0, 4.0]).unwrap());
    assert_eq!(c.len(), 1);
    assert_eq!(c.get(7), Some(&[3.0, 4.0][..]));
}

#[test]
fn delete_removes_and_reports_presence() {
    let mut c = collection(2, Metric::L2);
    c.upsert(1, &[1.0, 1.0]).unwrap();
    assert!(c.delete(1));
    assert!(!c.delete(1));
    assert!(!c.delete(99));
    assert_eq!(c.get(1), None);
    assert!(c.is_empty());
    assert!(c.search(&[1.0, 1.0], 5).unwrap().is_empty());
}

#[test]
fn deleting_a_middle_row_keeps_other_ids_correct() {
    // Swap-remove moves the last row into the hole; its ID must follow it.
    let mut c = collection(1, Metric::L2);
    for id in 0..5u64 {
        c.upsert(id, &[id as f32]).unwrap();
    }
    assert!(c.delete(1));
    for id in [0u64, 2, 3, 4] {
        assert_eq!(c.get(id), Some(&[id as f32][..]), "id {id}");
    }
    assert_eq!(ids(&c.search(&[4.0], 1).unwrap()), [4]);
    assert!(c.delete(4)); // the row that was moved
    assert_eq!(c.len(), 3);
    assert_eq!(c.get(3), Some(&[3.0][..]));
}

#[test]
fn deleted_ids_can_be_reinserted() {
    let mut c = collection(1, Metric::L2);
    c.upsert(5, &[5.0]).unwrap();
    c.delete(5);
    assert!(c.upsert(5, &[6.0]).unwrap());
    assert_eq!(c.get(5), Some(&[6.0][..]));
}

#[test]
fn cosine_collections_store_unit_vectors() {
    let mut c = collection(2, Metric::Cosine);
    c.upsert(1, &[3.0, 4.0]).unwrap();
    let v = c.get(1).unwrap();
    assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
}

// ---- search -----------------------------------------------------------------

#[test]
fn search_matches_naive_full_sort_for_every_metric() {
    let data = vectors(500, 24, 1);
    let queries = vectors(20, 24, 2);
    for m in METRICS {
        let mut c = collection(24, m);
        let points: Vec<(u64, Vec<f32>)> = data
            .iter()
            .enumerate()
            .map(|(i, v)| (i as u64 * 3 + 1, v.clone()))
            .collect();
        for (id, v) in &points {
            c.upsert(*id, v).unwrap();
        }
        for q in &queries {
            assert_eq!(
                ids(&c.search(q, 10).unwrap()),
                naive_top_k(&points, q, 10, m),
                "{m:?}"
            );
        }
    }
}

#[test]
fn results_are_sorted_closest_first() {
    let mut c = collection(8, Metric::L2);
    for (i, v) in vectors(200, 8, 3).iter().enumerate() {
        c.upsert(i as u64, v).unwrap();
    }
    let hits = c.search(&vectors(1, 8, 4)[0], 50).unwrap();
    assert_eq!(hits.len(), 50);
    assert!(hits.windows(2).all(|w| w[0].distance <= w[1].distance));
}

#[test]
fn k_zero_and_k_larger_than_len() {
    let mut c = collection(1, Metric::L2);
    for id in 0..3u64 {
        c.upsert(id, &[id as f32]).unwrap();
    }
    assert!(c.search(&[0.0], 0).unwrap().is_empty());
    assert_eq!(ids(&c.search(&[0.0], 100).unwrap()), [0, 1, 2]);
}

#[test]
fn empty_collection_returns_no_hits() {
    let c = collection(3, Metric::Cosine);
    assert!(c.search(&[1.0, 0.0, 0.0], 10).unwrap().is_empty());
}

#[test]
fn ties_are_broken_by_id() {
    let mut c = collection(1, Metric::L2);
    for id in [9u64, 3, 7, 1] {
        c.upsert(id, &[1.0]).unwrap();
    }
    assert_eq!(ids(&c.search(&[1.0], 3).unwrap()), [1, 3, 7]);
}

#[test]
fn distances_use_the_collection_metric() {
    let mut c = collection(2, Metric::L2);
    c.upsert(1, &[3.0, 4.0]).unwrap();
    let hit = c.search(&[0.0, 0.0], 1).unwrap()[0];
    assert_eq!(
        hit,
        SearchHit {
            id: 1,
            distance: 25.0
        }
    );
}

// ---- model-based property test ---------------------------------------------

#[derive(Debug, Clone)]
enum Op {
    Upsert(u64, Vec<f32>),
    Delete(u64),
}

fn op() -> impl Strategy<Value = Op> {
    // Small ID space so upserts overwrite and deletes hit existing IDs.
    prop_oneof![
        3 => (0u64..40, prop::collection::vec(-10.0f32..10.0, 4)).prop_map(|(id, v)| Op::Upsert(id, v)),
        1 => (0u64..40).prop_map(Op::Delete),
    ]
}

proptest! {
    #[test]
    fn collection_matches_a_hashmap_model(
        ops in prop::collection::vec(op(), 1..200),
        query in prop::collection::vec(-10.0f32..10.0, 4),
    ) {
        let mut c = collection(4, Metric::L2);
        let mut model: HashMap<u64, Vec<f32>> = HashMap::new();
        for op in ops {
            match op {
                Op::Upsert(id, v) => {
                    prop_assert_eq!(c.upsert(id, &v).unwrap(), !model.contains_key(&id));
                    model.insert(id, v);
                }
                Op::Delete(id) => {
                    prop_assert_eq!(c.delete(id), model.remove(&id).is_some());
                }
            }
        }
        prop_assert_eq!(c.len(), model.len());
        for (id, v) in &model {
            prop_assert_eq!(c.get(*id), Some(v.as_slice()));
        }
        let points: Vec<(u64, Vec<f32>)> = model.into_iter().collect();
        prop_assert_eq!(
            ids(&c.search(&query, 5).unwrap()),
            naive_top_k(&points, &query, 5, Metric::L2)
        );
    }
}
