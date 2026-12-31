//! HNSW graph structure, determinism, and recall.

use std::collections::HashSet;

use simplexdb_core::{AnnIndex, FlatIndex, HnswIndex, HnswParams, Metric, SearchHit};

/// Deterministic vectors in [-1, 1) (SplitMix64).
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

fn prepared(count: usize, dim: usize, seed: u64, metric: Metric) -> Vec<Vec<f32>> {
    let mut v = vectors(count, dim, seed);
    v.iter_mut().for_each(|x| metric.prepare(x));
    v
}

fn build(data: &[Vec<f32>], metric: Metric, params: HnswParams) -> HnswIndex {
    let mut index = HnswIndex::new(data[0].len(), metric, params);
    for (i, v) in data.iter().enumerate() {
        assert!(index.insert(i as u64, v));
    }
    index
}

fn flat(data: &[Vec<f32>], metric: Metric) -> FlatIndex {
    let mut index = FlatIndex::new(data[0].len(), metric);
    for (i, v) in data.iter().enumerate() {
        index.upsert(i as u64, v);
    }
    index
}

/// Mean fraction of true top-k IDs found.
fn recall(index: &dyn AnnIndex, truth: &FlatIndex, queries: &[Vec<f32>], k: usize) -> f64 {
    let total: usize = queries
        .iter()
        .map(|q| {
            let want: HashSet<u64> = truth.search(q, k).iter().map(|h| h.id).collect();
            index
                .search(q, k)
                .iter()
                .filter(|h| want.contains(&h.id))
                .count()
        })
        .sum();
    total as f64 / (queries.len() * k) as f64
}

fn ids(hits: &[SearchHit]) -> Vec<u64> {
    hits.iter().map(|h| h.id).collect()
}

// ---- basics -----------------------------------------------------------------

#[test]
fn empty_index() {
    let index = HnswIndex::new(4, Metric::L2, HnswParams::default());
    assert!(index.is_empty());
    assert_eq!(index.max_level(), None);
    assert_eq!(index.entry_point(), None);
    assert!(index.search(&[0.0; 4], 5).is_empty());
}

#[test]
fn single_vector_is_found() {
    let mut index = HnswIndex::new(2, Metric::L2, HnswParams::default());
    assert!(index.insert(9, &[1.0, 2.0]));
    assert_eq!(index.entry_point(), Some(9));
    assert_eq!(
        index.search(&[0.0, 0.0], 3),
        [SearchHit {
            id: 9,
            distance: 5.0
        }]
    );
}

#[test]
fn duplicate_ids_are_rejected() {
    let mut index = HnswIndex::new(1, Metric::L2, HnswParams::default());
    assert!(index.insert(1, &[1.0]));
    assert!(!index.insert(1, &[2.0]));
    assert_eq!(index.len(), 1);
    assert_eq!(index.search(&[2.0], 1)[0].distance, 1.0);
}

#[test]
#[should_panic(expected = "dimension mismatch")]
fn wrong_dimension_panics() {
    let mut index = HnswIndex::new(3, Metric::L2, HnswParams::default());
    index.insert(1, &[1.0, 2.0]);
}

#[test]
fn k_zero_and_k_larger_than_len() {
    let data = prepared(30, 4, 1, Metric::L2);
    let index = build(&data, Metric::L2, HnswParams::default());
    assert!(index.search(&data[0], 0).is_empty());
    assert_eq!(index.search(&data[0], 100).len(), 30);
}

#[test]
fn results_are_sorted_with_true_distances() {
    let data = prepared(500, 8, 2, Metric::L2);
    let index = build(&data, Metric::L2, HnswParams::default());
    let q = &vectors(1, 8, 3)[0];
    let hits = index.search(q, 20);
    assert_eq!(hits.len(), 20);
    assert!(hits.windows(2).all(|w| w[0].rank_cmp(&w[1]).is_lt()));
    for h in &hits {
        assert_eq!(h.distance, Metric::L2.distance(q, &data[h.id as usize]));
    }
}

// ---- graph invariants -------------------------------------------------------

#[test]
fn graph_invariants_hold() {
    let params = HnswParams {
        m: 8,
        ..HnswParams::default()
    };
    let data = prepared(2000, 12, 4, Metric::L2);
    let index = build(&data, Metric::L2, params);
    let top = index.max_level().unwrap();
    assert_eq!(index.level(index.entry_point().unwrap()), Some(top));

    for id in 0..data.len() as u64 {
        let level = index.level(id).unwrap();
        assert!(level <= top);
        for layer in 0..=top {
            let links = index.neighbors(id, layer).unwrap();
            if layer > level {
                assert!(links.is_empty(), "node {id} has links above its level");
                continue;
            }
            let cap = if layer == 0 { 2 * params.m } else { params.m };
            assert!(
                links.len() <= cap,
                "node {id} layer {layer}: {} links",
                links.len()
            );
            assert!(!links.contains(&id), "node {id} links to itself");
            let unique: HashSet<_> = links.iter().collect();
            assert_eq!(unique.len(), links.len(), "duplicate links on {id}");
            for n in links {
                assert!(
                    index.level(n).unwrap() >= layer,
                    "{n} is not on layer {layer}"
                );
            }
            if index.len() > 1 && layer == 0 {
                assert!(
                    !index.neighbors(id, 0).unwrap().is_empty(),
                    "{id} is isolated"
                );
            }
        }
    }
}

#[test]
fn level_distribution_follows_one_over_m() {
    let params = HnswParams {
        m: 16,
        ef_construction: 32,
        ..HnswParams::default()
    };
    let data = prepared(10_000, 4, 5, Metric::L2);
    let index = build(&data, Metric::L2, params);
    let above_zero = (0..10_000u64)
        .filter(|&id| index.level(id).unwrap() >= 1)
        .count() as f64
        / 10_000.0;
    // Expected 1/16 = 6.25%.
    assert!((0.05..0.075).contains(&above_zero), "{above_zero}");
}

// ---- determinism ------------------------------------------------------------

#[test]
fn same_seed_builds_the_same_graph() {
    let data = prepared(1000, 8, 6, Metric::Cosine);
    let a = build(&data, Metric::Cosine, HnswParams::default());
    let b = build(&data, Metric::Cosine, HnswParams::default());
    for id in 0..1000u64 {
        assert_eq!(a.level(id), b.level(id));
        for layer in 0..=a.level(id).unwrap() {
            assert_eq!(a.neighbors(id, layer), b.neighbors(id, layer));
        }
    }
    let q = &prepared(1, 8, 7, Metric::Cosine)[0];
    assert_eq!(a.search(q, 10), b.search(q, 10));
}

#[test]
fn different_seed_changes_levels() {
    let data = prepared(1000, 8, 6, Metric::L2);
    let a = build(&data, Metric::L2, HnswParams::default());
    let b = build(
        &data,
        Metric::L2,
        HnswParams {
            seed: 99,
            ..HnswParams::default()
        },
    );
    assert!((0..1000u64).any(|id| a.level(id) != b.level(id)));
}

// ---- accuracy ---------------------------------------------------------------

#[test]
fn every_point_finds_itself() {
    let data = prepared(1000, 8, 8, Metric::L2);
    let index = build(&data, Metric::L2, HnswParams::default());
    for (i, v) in data.iter().enumerate() {
        assert_eq!(index.search(v, 1)[0].id, i as u64, "point {i}");
    }
}

#[test]
fn wide_beam_on_a_small_set_is_exact() {
    // With ef >= n the beam can hold every node, so it finds the exact
    // answer as long as the graph is connected.
    let data = prepared(300, 6, 9, Metric::L2);
    let index = build(&data, Metric::L2, HnswParams::default());
    let truth = flat(&data, Metric::L2);
    for q in vectors(30, 6, 10) {
        assert_eq!(
            ids(&index.search_with_ef(&q, 10, 300)),
            ids(&truth.search(&q, 10))
        );
    }
}

#[test]
fn recall_at_10_above_90_percent_on_10k_vectors() {
    for metric in [Metric::L2, Metric::Cosine, Metric::Dot] {
        let data = prepared(10_000, 16, 11, metric);
        let queries = prepared(200, 16, 12, metric);
        let index = build(&data, metric, HnswParams::default());
        let r = recall(&index, &flat(&data, metric), &queries, 10);
        assert!(r > 0.90, "{metric:?} recall@10 = {r:.3}");
    }
}

#[test]
fn larger_ef_does_not_reduce_recall() {
    let data = prepared(5000, 24, 13, Metric::L2);
    let queries = prepared(100, 24, 14, Metric::L2);
    let index = build(&data, Metric::L2, HnswParams::default());
    let truth = flat(&data, Metric::L2);
    let at = |ef| {
        let hits: usize = queries
            .iter()
            .map(|q| {
                let want: HashSet<u64> = ids(&truth.search(q, 10)).into_iter().collect();
                ids(&index.search_with_ef(q, 10, ef))
                    .iter()
                    .filter(|id| want.contains(id))
                    .count()
            })
            .sum();
        hits as f64 / 1000.0
    };
    let (low, high) = (at(10), at(200));
    assert!(high >= low, "ef=10: {low}, ef=200: {high}");
    assert!(high > 0.97, "ef=200 recall {high}");
}
