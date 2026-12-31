//! The AnnIndex trait and its flat implementation.

use simplexdb_core::search::exact_top_k_sequential;
use simplexdb_core::{AnnIndex, FlatIndex, Metric};

fn grid(n: u64) -> Vec<(u64, [f32; 2])> {
    (0..n)
        .map(|i| (i, [(i % 10) as f32, (i / 10) as f32]))
        .collect()
}

#[test]
fn flat_index_reports_its_shape() {
    let mut index = FlatIndex::new(2, Metric::L2);
    assert!(index.is_empty());
    for (id, v) in grid(25) {
        assert!(index.upsert(id, &v));
    }
    assert_eq!(index.len(), 25);
    assert_eq!(index.dim(), 2);
    assert_eq!(index.metric(), Metric::L2);
}

#[test]
fn flat_index_search_is_exact() {
    let mut index = FlatIndex::new(2, Metric::L2);
    for (id, v) in grid(100) {
        index.upsert(id, &v);
    }
    let store = index.store();
    let dist = Metric::L2.prepared_distance_fn();
    for q in [[0.2, 0.1], [4.6, 7.4], [12.0, -3.0]] {
        assert_eq!(
            index.search(&q, 7),
            exact_top_k_sequential(store.data(), store.ids(), 2, &q, 7, dist)
        );
    }
    // Nearest point to (4.6, 7.4) is (5, 7), id 75.
    assert_eq!(index.search(&[4.6, 7.4], 1)[0].id, 75);
}

#[test]
fn flat_index_upsert_and_remove() {
    let mut index = FlatIndex::new(1, Metric::Dot);
    assert!(index.upsert(1, &[2.0]));
    assert!(!index.upsert(1, &[3.0]));
    assert_eq!(index.get(1), Some(&[3.0][..]));
    assert!(index.contains(1));
    assert!(index.remove(1));
    assert!(!index.remove(1));
    assert!(!index.contains(1));
    assert!(index.search(&[1.0], 3).is_empty());
}

#[test]
fn works_as_a_trait_object() {
    let mut flat = FlatIndex::new(2, Metric::L2);
    for (id, v) in grid(30) {
        flat.upsert(id, &v);
    }
    let index: Box<dyn AnnIndex> = Box::new(flat);
    assert_eq!(index.search(&[0.0, 0.0], 1)[0].id, 0);
}

#[test]
#[should_panic(expected = "dimension mismatch")]
fn search_rejects_wrong_query_length() {
    let index = FlatIndex::new(3, Metric::L2);
    index.search(&[0.0, 0.0], 1);
}
