//! Exact, brute-force index. O(n·d) per query. Slow, but always correct, which
//! makes it the reference that HNSW recall is measured against.

use std::{collections::{BinaryHeap, HashMap}, num::NonZeroUsize};

use crate::{Metric, SearchResult, VecDbError, VectorId, VectorIndex, distance::normalize};

#[derive(Debug, Copy, Clone)]
struct Ordf32(f32);

impl Eq for Ordf32 {}

impl PartialEq for Ordf32 {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl PartialOrd for Ordf32 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Ordf32 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Stores every vector and compares the query against all of them.
///
/// Think about layout: a `Vec<Vec<f32>>` is easy; one contiguous `Vec<f32>`
/// is friendlier to the cache. Pick one, then try the other and measure.
pub struct FlatIndex {
    dim: usize,
    metric: Metric,
    data: Vec<f32>,
    ids: Vec<VectorId>,
    id2slot: HashMap<VectorId, usize>,
}

impl FlatIndex {
    pub fn new(dim: NonZeroUsize, metric: Metric) -> Self {
        FlatIndex {
            dim: dim.get(),
            metric: metric,
            data: Vec::new(),
            ids: Vec::new(),
            id2slot: HashMap::new()
        }
    }
}

impl VectorIndex for FlatIndex {
    fn dim(&self) -> usize {
        self.dim
    }

    fn metric(&self) -> Metric {
        self.metric
    }

    fn insert(&mut self, id: VectorId, vector: &[f32]) -> Result<(), VecDbError> {
        if vector.len() != self.dim {
            return Err(VecDbError::DimensionMismatch { expected: self.dim, got: vector.len() })
        }
        if vector.iter().any(|&v| v.is_nan()) || vector.iter().any(|&v| v.is_infinite()) {
            return Err(VecDbError::ParamError(String::from("Vector contains an invalid value.")));
        }
        match self.id2slot.get(&id) {
            Some(_) => Err(VecDbError::IdAlreadyExists(id)),
            None => {
                self.id2slot.insert(id, self.ids.len());
                self.ids.push(id);
                self.data.extend_from_slice(vector);
                if self.metric == Metric::Cosine {
                    let start = self.data.len() - self.dim;
                    normalize(&mut self.data[start..]);
                }
                Ok(())
            }
        }
    }

    fn remove(&mut self, id: VectorId) -> Result<bool, VecDbError> {
        let Some(&slot) = self.id2slot.get(&id) else { return Ok(false) };

        self.data.copy_within((self.ids.len()*self.dim)-self.dim..(self.ids.len()*self.dim), slot*self.dim);
        self.data.truncate(self.data.len()-self.dim);

        self.id2slot.remove(&id);

        if slot == self.ids.len()-1 {
            self.ids.pop();
        } else {
            self.ids.swap_remove(slot);

            self.id2slot.insert(self.ids[slot], slot);
        }

        Ok(true)
    }

    fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchResult>, VecDbError> {
        if query.iter().any(|&v| v.is_nan()) || query.iter().any(|&v| v.is_infinite()) {
            return Err(VecDbError::ParamError(String::from("Query vector contains an invalid value.")));
        }
        if k == 0 {
            return Err(VecDbError::ParamError(format!("Invalid `k`. k: {}", k)));
        }
        if query.len() != self.dim {
            return Err(VecDbError::DimensionMismatch { expected: self.dim, got: query.len() });
        }

        let k = k.min(self.ids.len());

        let mut query = query.to_vec();
        if self.metric == Metric::Cosine {
            normalize(&mut query);
        }

        let mut distances: BinaryHeap<(Ordf32, VectorId)> = BinaryHeap::with_capacity(k);
        for (slot, doc_vec) in self.data.chunks_exact(self.dim).enumerate() {
            let doc_dist = self.metric.distance(&query, doc_vec);
            let id = self.ids[slot];
            if distances.len() < k {
                distances.push((Ordf32(doc_dist), id));
            } else {
                if Ordf32(doc_dist) < distances.peek().unwrap().0 {
                    distances.pop();
                    distances.push((Ordf32(doc_dist), id));
                }
            }
        }

        let top_k: Vec<SearchResult> = distances.into_sorted_vec().into_iter()
                                        .map(|(dist, id)| SearchResult { id: id, distance: dist.0 })
                                        .collect();

        Ok(top_k)
    }

    fn len(&self) -> usize {
        self.ids.len()
    }
}
