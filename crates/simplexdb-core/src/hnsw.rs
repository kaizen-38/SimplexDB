//! Hierarchical Navigable Small World (HNSW) graph index.
//!
//! Based on Malkov & Yashunin, "Efficient and robust approximate nearest
//! neighbor search using Hierarchical Navigable Small World graphs" (2016).
//!
//! The index is a stack of proximity graphs. Every node is on layer 0; a node
//! reaches layer `l` with probability `M^-l`, so upper layers are sparse and
//! act like express lanes. A search starts at the single entry point on the
//! top layer, walks greedily toward the query on each layer, and finishes
//! with a wider beam search (width `ef`) on layer 0.
//!
//! This first version is single-threaded and keeps the `M` closest
//! candidates as neighbors. Vectors must be prepared ([`Metric::prepare`]).
//!
//! Nodes have dense internal `u32` IDs in insertion order. Vectors live in
//! one flat buffer indexed by internal ID, and the graph stores internal IDs,
//! which halves the size of neighbor lists compared with `u64`.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};

use crate::search::SearchHit;
use crate::{AnnIndex, DistanceFn, Metric};

/// Levels are capped so a freak random draw cannot create a tall, empty
/// tower. With `M = 16`, reaching level 16 by chance has probability 2^-64.
const MAX_LEVEL: usize = 16;

/// Build and search parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HnswParams {
    /// Links per node on upper layers. Layer 0 allows `2 * m`.
    pub m: usize,
    /// Beam width while inserting. Higher builds a better graph, slower.
    pub ef_construction: usize,
    /// Default beam width while searching. Raised to `k` if smaller.
    pub ef_search: usize,
    /// Seed for level assignment, so builds are reproducible.
    pub seed: u64,
}

impl Default for HnswParams {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 200,
            ef_search: 64,
            seed: 0x5EED,
        }
    }
}

/// A node and its distance to the current query. Ordered by distance, then
/// internal ID, so every heap operation is deterministic.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    distance: f32,
    node: u32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then(self.node.cmp(&other.node))
    }
}

/// HNSW index over prepared vectors.
#[derive(Debug, Clone)]
pub struct HnswIndex {
    params: HnswParams,
    metric: Metric,
    distance: DistanceFn,
    dim: usize,
    /// Vector of internal node `i` at `[i * dim, (i + 1) * dim)`.
    vectors: Vec<f32>,
    /// External ID of each internal node.
    ids: Vec<u64>,
    /// `links[node][layer]`: neighbors of `node` on `layer`. A node on
    /// level `l` has `l + 1` lists.
    links: Vec<Vec<Vec<u32>>>,
    internal: HashMap<u64, u32>,
    entry: Option<u32>,
    /// `1 / ln(M)`, the paper's `mL`.
    level_mult: f64,
    rng: u64,
}

impl HnswIndex {
    /// Empty index for vectors of length `dim`.
    ///
    /// # Panics
    /// If `dim` is zero, `params.m < 2`, or `params.ef_construction` is zero.
    pub fn new(dim: usize, metric: Metric, params: HnswParams) -> Self {
        assert!(dim > 0, "dimension must be at least 1");
        assert!(params.m >= 2, "m must be at least 2");
        assert!(
            params.ef_construction > 0,
            "ef_construction must be positive"
        );
        Self {
            params,
            metric,
            distance: metric.prepared_distance_fn(),
            dim,
            vectors: Vec::new(),
            ids: Vec::new(),
            links: Vec::new(),
            internal: HashMap::new(),
            entry: None,
            level_mult: 1.0 / (params.m as f64).ln(),
            rng: params.seed,
        }
    }

    /// The index's parameters.
    pub fn params(&self) -> &HnswParams {
        &self.params
    }

    /// Insert a prepared vector. Returns `false`, changing nothing, if `id`
    /// is already present.
    ///
    /// # Panics
    /// If `vector.len() != self.dim()`, or the index already holds
    /// `u32::MAX` vectors.
    pub fn insert(&mut self, id: u64, vector: &[f32]) -> bool {
        assert_eq!(vector.len(), self.dim, "dimension mismatch");
        if self.internal.contains_key(&id) {
            return false;
        }
        let node = u32::try_from(self.ids.len())
            .ok()
            .filter(|&n| n < u32::MAX)
            .expect("HNSW index is full");
        let level = self.random_level();
        self.vectors.extend_from_slice(vector);
        self.ids.push(id);
        self.links.push(vec![Vec::new(); level + 1]);
        self.internal.insert(id, node);

        let Some(entry) = self.entry else {
            self.entry = Some(node);
            return true;
        };
        let top = self.top_level(entry);

        // Descend greedily through layers above the new node's level.
        let mut nearest = self.candidate(vector, entry);
        for layer in (level + 1..=top).rev() {
            nearest = self.greedy_closest(vector, nearest, layer);
        }

        // On each shared layer, find neighbors with a beam search and link
        // both ways. The beam's results seed the next layer down.
        let mut entry_points = vec![nearest];
        for layer in (0..=level.min(top)).rev() {
            let found =
                self.search_layer(vector, &entry_points, self.params.ef_construction, layer);
            let chosen: Vec<u32> = found.iter().take(self.params.m).map(|c| c.node).collect();
            for &neighbor in &chosen {
                self.add_link(neighbor, node, layer);
            }
            self.links[node as usize][layer] = chosen;
            entry_points = found;
        }

        if level > top {
            self.entry = Some(node);
        }
        true
    }

    /// Search with an explicit beam width (raised to `k` if smaller).
    ///
    /// # Panics
    /// If `query.len() != self.dim()`.
    pub fn search_with_ef(&self, query: &[f32], k: usize, ef: usize) -> Vec<SearchHit> {
        assert_eq!(query.len(), self.dim, "dimension mismatch");
        let Some(entry) = self.entry else {
            return Vec::new();
        };
        if k == 0 {
            return Vec::new();
        }
        let mut nearest = self.candidate(query, entry);
        for layer in (1..=self.top_level(entry)).rev() {
            nearest = self.greedy_closest(query, nearest, layer);
        }
        let found = self.search_layer(query, &[nearest], ef.max(k), 0);
        let mut hits: Vec<SearchHit> = found
            .into_iter()
            .take(k)
            .map(|c| SearchHit {
                id: self.ids[c.node as usize],
                distance: c.distance,
            })
            .collect();
        // Internal order breaks ties by insertion order; the public contract
        // breaks them by external ID.
        hits.sort_by(SearchHit::rank_cmp);
        hits
    }

    /// Whether `id` is in the index.
    pub fn contains(&self, id: u64) -> bool {
        self.internal.contains_key(&id)
    }

    /// Top layer of node `id`, or `None` if absent.
    pub fn level(&self, id: u64) -> Option<usize> {
        self.internal.get(&id).map(|&n| self.top_level(n))
    }

    /// External IDs linked from `id` on `layer`. Empty if `id` is not on
    /// that layer; `None` if `id` is absent.
    pub fn neighbors(&self, id: u64, layer: usize) -> Option<Vec<u64>> {
        let &node = self.internal.get(&id)?;
        Some(
            self.links[node as usize]
                .get(layer)
                .map(|l| l.iter().map(|&n| self.ids[n as usize]).collect())
                .unwrap_or_default(),
        )
    }

    /// Highest layer in the graph, or `None` if empty.
    pub fn max_level(&self) -> Option<usize> {
        self.entry.map(|e| self.top_level(e))
    }

    /// External ID of the search entry point, or `None` if empty.
    pub fn entry_point(&self) -> Option<u64> {
        self.entry.map(|e| self.ids[e as usize])
    }

    fn top_level(&self, node: u32) -> usize {
        self.links[node as usize].len() - 1
    }

    fn vector(&self, node: u32) -> &[f32] {
        let start = node as usize * self.dim;
        &self.vectors[start..start + self.dim]
    }

    fn candidate(&self, query: &[f32], node: u32) -> Candidate {
        Candidate {
            distance: (self.distance)(query, self.vector(node)),
            node,
        }
    }

    /// `floor(-ln(U) * mL)` with `U` uniform in `(0, 1]`.
    fn random_level(&mut self) -> usize {
        let bits = splitmix64(&mut self.rng) >> 11; // 53 random bits
        let u = 1.0 - bits as f64 / (1u64 << 53) as f64;
        ((-u.ln() * self.level_mult) as usize).min(MAX_LEVEL)
    }

    /// Follow the closest neighbor on `layer` until no neighbor is closer.
    fn greedy_closest(&self, query: &[f32], mut best: Candidate, layer: usize) -> Candidate {
        loop {
            let mut improved = false;
            for &n in &self.links[best.node as usize][layer] {
                let c = self.candidate(query, n);
                if c < best {
                    best = c;
                    improved = true;
                }
            }
            if !improved {
                return best;
            }
        }
    }

    /// Beam search on one layer (the paper's Algorithm 2). Returns up to
    /// `ef` nodes, closest first.
    fn search_layer(
        &self,
        query: &[f32],
        entry_points: &[Candidate],
        ef: usize,
        layer: usize,
    ) -> Vec<Candidate> {
        let mut visited: HashSet<u32> = entry_points.iter().map(|c| c.node).collect();
        // Frontier to expand, closest first.
        let mut frontier: BinaryHeap<Reverse<Candidate>> =
            entry_points.iter().copied().map(Reverse).collect();
        // Best `ef` found so far, worst on top.
        let mut best: BinaryHeap<Candidate> = BinaryHeap::with_capacity(ef + 1);
        for &c in entry_points {
            best.push(c);
            if best.len() > ef {
                best.pop();
            }
        }

        while let Some(Reverse(current)) = frontier.pop() {
            if best.len() >= ef && best.peek().is_some_and(|worst| current > *worst) {
                break; // every remaining frontier node is farther than the beam
            }
            for &n in &self.links[current.node as usize][layer] {
                if !visited.insert(n) {
                    continue;
                }
                let c = self.candidate(query, n);
                if best.len() < ef || best.peek().is_some_and(|worst| c < *worst) {
                    frontier.push(Reverse(c));
                    best.push(c);
                    if best.len() > ef {
                        best.pop();
                    }
                }
            }
        }
        best.into_sorted_vec()
    }

    /// Link `from -> to` on `layer`, pruning `from`'s list to its closest
    /// `cap` neighbors if it overflows.
    fn add_link(&mut self, from: u32, to: u32, layer: usize) {
        let cap = if layer == 0 {
            2 * self.params.m
        } else {
            self.params.m
        };
        self.links[from as usize][layer].push(to);
        if self.links[from as usize][layer].len() <= cap {
            return;
        }
        let base = self.vector(from);
        let mut scored: Vec<Candidate> = self.links[from as usize][layer]
            .iter()
            .map(|&n| self.candidate(base, n))
            .collect();
        scored.sort_unstable();
        scored.truncate(cap);
        self.links[from as usize][layer] = scored.into_iter().map(|c| c.node).collect();
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl AnnIndex for HnswIndex {
    fn dim(&self) -> usize {
        self.dim
    }

    fn metric(&self) -> Metric {
        self.metric
    }

    fn len(&self) -> usize {
        self.ids.len()
    }

    fn search(&self, query: &[f32], k: usize) -> Vec<SearchHit> {
        self.search_with_ef(query, k, self.params.ef_search)
    }
}
