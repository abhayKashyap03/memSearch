//! Hierarchical Navigable Small World graph.
//!
//! Read first: Malkov & Yashunin, "Efficient and robust approximate nearest
//! neighbor search using Hierarchical Navigable Small World graphs" (2016),
//! especially Algorithms 1 to 5. Implement them in that order.
//!
//! Suggested internal pieces (all yours to design):
//! - node storage: vector + per-layer neighbour lists
//! - random level assignment for new nodes
//! - `search_layer`: greedy best-first search with a candidate heap and a
//!   result heap of size `ef`
//! - neighbour selection (simple, then the heuristic from the paper)
//! - entry point tracking
//! - deletes (tombstones are the easy first version)

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use crate::{Ordf32, Metric, SearchResult, VecDbError, VectorId, VectorIndex};

/// Tuning knobs. Names follow the paper.
#[derive(Debug, Clone)]
pub struct HnswConfig {
    /// Max neighbours per node on layers above 0.
    pub m: usize,
    /// Max neighbours per node on layer 0 (paper suggests 2·M).
    pub m_max0: usize,
    /// Candidate list size while building.
    pub ef_construction: usize,
    /// Candidate list size while searching. Must be >= k.
    pub ef_search: usize,
    /// Seed for level assignment, so builds are reproducible in tests.
    pub seed: u64,
}

pub struct HnswIndex {
    dim: usize,
    metric: Metric,
    config: HnswConfig,
    graph: Vec<Vec<Vec<usize>>>,
    vectors: Vec<f32>,
    ids: Vec<VectorId>,
    id2idx: HashMap<VectorId, usize>,
    entry_point: Option<usize>,
}

impl HnswIndex {
    pub fn new(dim: usize, metric: Metric, config: HnswConfig) -> Self {
        HnswIndex {
            dim: dim,
            metric: metric,
            config: config,
            graph: Vec::new(),
            vectors: Vec::new(),
            ids: Vec::new(),
            id2idx: HashMap::new(),
            entry_point: None,
        }
    }

    /// Change `ef_search` without rebuilding. Lets `bench` sweep the
    /// recall/latency curve.
    pub fn set_ef_search(&mut self, ef: usize) {
        self.config.ef_search = ef;
    }

    fn select_neighbors_simple(&self, mut c: Vec<(usize, Ordf32)>, m: usize) -> Vec<(usize, Ordf32)> {
        c.sort_by_key(|x| x.1);
        c.truncate(m);
        c
    }

    fn select_neighbors_heuristic(&self, q: &[f32], c: Vec<(usize, Ordf32)>, m: usize,
        l_c: usize, extend_candidates: bool, keep_pruned_candidates: bool) -> Vec<(usize, Ordf32)> {
        let mut r: Vec<(usize, Ordf32)> = Vec::new();
        let mut w: Vec<(usize, Ordf32)> = c.clone();
        let mut c_indexes: HashSet<usize> = w.iter().map(|(idx, _)| *idx).collect();
        if extend_candidates {
            for e in c {
                let neighborhood = &self.graph[e.0][l_c];
                for e_adj in neighborhood {
                    if c_indexes.insert(*e_adj) {
                        w.push((*e_adj, Ordf32(self.metric.distance(&q, &self.vectors[(e_adj * self.dim)..((e_adj + 1) * self.dim)]))));
                        
                    }
                }
            }
        }
        w.sort_by_key(|x| x.1);

        let mut w_deleted: Vec<(usize, Ordf32)> = Vec::new();

        for e in w {
            if r.len() >= m { break; }
            let e_vec = &self.vectors[(e.0 * self.dim)..((e.0 + 1) * self.dim)];
            if r.iter().all(|(r_i, _)| Ordf32(self.metric.distance(&self.vectors[(r_i * self.dim)..((r_i + 1) * self.dim)], e_vec)) > e.1) {
                r.push(e);
            } else {
                w_deleted.push(e);
            }
        }

        if keep_pruned_candidates {
            for e in w_deleted {
                if r.len() >= m { break; }
                r.push(e);
            }
        }

        return r;
    }

    fn search_layer(&self, q: &[f32], ep: Vec<usize>, ef: usize, l_c: usize) -> Vec<(usize, Ordf32)> {
        let mut v: HashSet<usize> = HashSet::from_iter(ep.clone());
        let mut c: BinaryHeap<Reverse<(usize, Ordf32)>> = BinaryHeap::new();
        let mut w: BinaryHeap<(usize, Ordf32)> = BinaryHeap::new();
        for e in ep {
            let e_d = Ordf32(self.metric.distance(&self.vectors[(e * self.dim)..((e + 1) * self.dim)], q));
            c.push(Reverse((e, e_d)));
            w.push((e, e_d));
        }

        while let Some(Reverse((c_i, c_d))) = c.pop() {
            let f_d = w.peek().unwrap().1;
            if c_d > f_d { break; }
            let neighborhood = &self.graph[c_i][l_c];
            for e in neighborhood {
                if v.insert(*e) {
                    let f2 = w.peek().unwrap().1;
                    let e_d = Ordf32(self.metric.distance(&self.vectors[(*e * self.dim)..((*e + 1) * self.dim)], q));
                    if e_d < f2 || w.len() < ef {
                        c.push(Reverse((*e, e_d)));
                        w.push((*e, e_d));
                        if w.len() > ef { w.pop(); }
                    }
                }
            }
        }

        w.into_iter().map(|(d, i)| (d, i)).collect()
    }
}

impl VectorIndex for HnswIndex {
    fn dim(&self) -> usize {
        self.dim
    }

    fn metric(&self) -> Metric {
        self.metric
    }

    fn insert(&mut self, id: VectorId, vector: &[f32]) -> Result<(), VecDbError> {
        let _ = (id, vector);
        todo!("paper Algorithm 1")
    }

    fn remove(&mut self, id: VectorId) -> Result<bool, VecDbError> {
        let _ = id;
        todo!()
    }

    fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchResult>, VecDbError> {
        if query.len() != self.dim {
            return Err(VecDbError::DimensionMismatch { expected: self.dim, got: query.len() });
        }

        let ef = self.config.ef_search.max(k);

        let Some(mut ep) = self.entry_point else { return Ok(Vec::new()); };

        for layer in (1..self.graph[ep].len()).rev() {
            let w = self.search_layer(query, vec![ep], 1, layer);
            ep = w[0].0;
        }

        let mut w = self.search_layer(query, vec![ep], ef, 0);
        w.sort_by_key(|c| c.1);

        let mut res: Vec<SearchResult> = Vec::new();
        for c in w.iter().take(k) {
            res.push(SearchResult { id: self.ids[c.0], distance: (c.1).0 });
        }

        Ok(res)
    }

    fn len(&self) -> usize {
        todo!()
    }
}
