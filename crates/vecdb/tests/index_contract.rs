//! Behaviour every VectorIndex must satisfy. FlatIndex first, then HNSW.
//! Run with: cargo test -p vecdb -- --ignored

use std::collections::HashSet;
use std::num::NonZeroUsize;

use vecdb::flat::FlatIndex;
use vecdb::hnsw::{HnswConfig, HnswIndex};
use vecdb::{Metric, SearchResult, VecDbError, VectorId, VectorIndex};

/// Test inputs are literals, so a 0 here is a bug in the test itself.
fn flat(dim: usize, metric: Metric) -> FlatIndex {
    FlatIndex::new(
        NonZeroUsize::new(dim).expect("test dim must be non-zero"),
        metric,
    )
}

fn hnsw(dim: usize) -> HnswIndex {
    HnswIndex::new(
        dim,
        Metric::L2,
        HnswConfig {
            m: 16,
            m_max0: 32,
            ef_construction: 200,
            ef_search: 64,
            seed: 42,
        },
    )
}

/// Shared checks, run against any index.
fn basic_contract(mut idx: impl VectorIndex) {
    assert!(idx.is_empty());
    idx.insert(1, &[0.0, 0.0]).unwrap();
    idx.insert(2, &[1.0, 0.0]).unwrap();
    idx.insert(3, &[5.0, 5.0]).unwrap();
    assert_eq!(idx.len(), 3);

    let hits = idx.search(&[0.1, 0.0], 2).unwrap();
    let ids: Vec<_> = hits.iter().map(|h| h.id).collect();
    assert_eq!(ids, vec![1, 2], "closest first");
    assert!(hits[0].distance <= hits[1].distance);

    // k larger than the index returns everything.
    assert_eq!(idx.search(&[0.0, 0.0], 10).unwrap().len(), 3);

    // Wrong dimension is an error, not a panic.
    assert!(matches!(
        idx.insert(4, &[1.0, 2.0, 3.0]),
        Err(VecDbError::DimensionMismatch {
            expected: 2,
            got: 3
        })
    ));
    assert!(idx.search(&[1.0], 1).is_err());

    // Removed vectors never come back.
    assert!(idx.remove(1).unwrap());
    assert!(!idx.remove(1).unwrap());
    assert_eq!(idx.len(), 2);
    let ids: Vec<_> = idx
        .search(&[0.0, 0.0], 3)
        .unwrap()
        .iter()
        .map(|h| h.id)
        .collect();
    assert!(!ids.contains(&1));
}

#[test]
fn flat_basic_contract() {
    basic_contract(flat(2, Metric::L2));
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_basic_contract() {
    basic_contract(hnsw(2));
}

#[test]
#[ignore = "implement HnswIndex (needs FlatIndex as ground truth)"]
fn hnsw_recall_at_10_is_high() {
    // TODO(you): generate ~10_000 random vectors (dim 32) with a seeded RNG
    // you write yourself, insert into both FlatIndex and HnswIndex, run ~100
    // queries, and compute recall@10 = |hnsw ∩ flat| / 10 averaged over
    // queries. Target: >= 0.95 at ef_search = 64.
    let recall_at_10 = measure_recall_at_10(flat(32, Metric::L2), hnsw(32));
    assert!(recall_at_10 >= 0.95, "recall@10 = {recall_at_10}");
}

/// TODO(you): fill in. Returns mean recall@10 of `approx` against `exact`.
fn measure_recall_at_10(exact: impl VectorIndex, approx: impl VectorIndex) -> f32 {
    let _ = (exact, approx);
    todo!()
}

// ==== FlatIndex: edge cases and adversarial inputs ====

/// Checks, through the public API only, that every live vector is reachable
/// exactly once: a search with k > len() returns len() results, no id twice.
fn assert_consistent(idx: &impl VectorIndex) {
    let query = vec![0.0; idx.dim()];
    let hits = idx.search(&query, idx.len() + 1).unwrap();
    assert_eq!(
        hits.len(),
        idx.len(),
        "search does not see every live vector"
    );
    let unique: HashSet<VectorId> = hits.iter().map(|h| h.id).collect();
    assert_eq!(unique.len(), hits.len(), "an id appears twice: {hits:?}");
}

fn ids_of(hits: &[SearchResult]) -> Vec<VectorId> {
    hits.iter().map(|h| h.id).collect()
}

/// Vectors on the x-axis, so L2 distance from the origin is just x².
fn line_index(xs: &[(VectorId, f32)]) -> FlatIndex {
    let mut idx = flat(2, Metric::L2);
    for &(id, x) in xs {
        idx.insert(id, &[x, 0.0]).unwrap();
    }
    idx
}

// ---- insert ----

#[test]
fn flat_insert_duplicate_id_is_rejected_and_keeps_original() {
    let mut idx = line_index(&[(1, 1.0)]);
    assert!(matches!(
        idx.insert(1, &[9.0, 9.0]),
        Err(VecDbError::IdAlreadyExists(1))
    ));
    assert_eq!(idx.len(), 1);
    assert_consistent(&idx);
    // Original vector is untouched.
    let hits = idx.search(&[1.0, 0.0], 1).unwrap();
    assert_eq!(hits[0].distance, 0.0);
}

#[test]
fn flat_insert_wrong_dim_leaves_index_unchanged() {
    let mut idx = line_index(&[(1, 1.0)]);
    assert!(matches!(
        idx.insert(2, &[1.0]),
        Err(VecDbError::DimensionMismatch {
            expected: 2,
            got: 1
        })
    ));
    assert!(idx.insert(2, &[]).is_err());
    assert_eq!(idx.len(), 1);
    assert_consistent(&idx);
}

// ---- search ----

#[test]
fn flat_search_empty_index_returns_nothing() {
    let idx = flat(3, Metric::L2);
    assert!(idx.search(&[0.0, 0.0, 0.0], 5).unwrap().is_empty());
}

#[test]
fn flat_search_k_zero_is_param_error() {
    let idx = line_index(&[(1, 1.0)]);
    assert!(matches!(
        idx.search(&[0.0, 0.0], 0),
        Err(VecDbError::ParamError(_))
    ));
}

#[test]
fn flat_search_wrong_query_dim_is_error() {
    let idx = line_index(&[(1, 1.0)]);
    assert!(matches!(
        idx.search(&[0.0, 0.0, 0.0], 1),
        Err(VecDbError::DimensionMismatch {
            expected: 2,
            got: 3
        })
    ));
}

#[test]
fn flat_search_evicts_when_closer_vectors_arrive_last() {
    // Farthest first, closest last: every insert after the heap fills
    // must evict the current worst.
    let idx = line_index(&[(1, 5.0), (2, 4.0), (3, 3.0), (4, 2.0), (5, 1.0)]);
    let hits = idx.search(&[0.0, 0.0], 2).unwrap();
    assert_eq!(ids_of(&hits), vec![5, 4]);
    assert_eq!(hits[0].distance, 1.0);
    assert_eq!(hits[1].distance, 4.0);
}

#[test]
fn flat_search_keeps_best_when_order_is_mixed() {
    let idx = line_index(&[(1, 3.0), (2, 0.5), (3, 9.0), (4, 1.0), (5, 7.0), (6, 2.0)]);
    let hits = idx.search(&[0.0, 0.0], 3).unwrap();
    assert_eq!(ids_of(&hits), vec![2, 4, 6]);
}

#[test]
fn flat_search_results_sorted_closest_first() {
    let idx = line_index(&[(1, 4.0), (2, -1.0), (3, 2.0), (4, -3.0), (5, 0.5)]);
    let hits = idx.search(&[0.0, 0.0], 5).unwrap();
    assert_eq!(hits.len(), 5);
    assert!(hits.windows(2).all(|w| w[0].distance <= w[1].distance));
    assert_eq!(ids_of(&hits), vec![5, 2, 3, 4, 1]);
}

#[test]
fn flat_search_k_larger_than_len_returns_all() {
    let idx = line_index(&[(1, 1.0), (2, 2.0)]);
    assert_eq!(idx.search(&[0.0, 0.0], 100).unwrap().len(), 2);
}

#[test]
fn flat_search_k_equal_to_len_returns_all() {
    let idx = line_index(&[(1, 1.0), (2, 2.0), (3, 3.0)]);
    assert_eq!(ids_of(&idx.search(&[0.0, 0.0], 3).unwrap()), vec![1, 2, 3]);
}

#[test]
fn flat_search_ties_return_k_results_with_equal_distance() {
    let idx = line_index(&[(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)]);
    let hits = idx.search(&[0.0, 0.0], 2).unwrap();
    assert_eq!(hits.len(), 2);
    assert!(hits.iter().all(|h| h.distance == 1.0));
}

#[test]
fn flat_search_dot_metric_ranks_largest_inner_product_first() {
    let mut idx = flat(2, Metric::Dot);
    idx.insert(1, &[1.0, 0.0]).unwrap();
    idx.insert(2, &[3.0, 0.0]).unwrap();
    idx.insert(3, &[-2.0, 0.0]).unwrap();
    assert_eq!(ids_of(&idx.search(&[1.0, 0.0], 3).unwrap()), vec![2, 1, 3]);
}

#[test]
fn flat_search_cosine_metric_ignores_magnitude() {
    let mut idx = flat(2, Metric::Cosine);
    idx.insert(1, &[100.0, 1.0]).unwrap(); // nearly same direction, large
    idx.insert(2, &[0.0, 1.0]).unwrap(); // orthogonal
    idx.insert(3, &[-1.0, 0.0]).unwrap(); // opposite
    assert_eq!(ids_of(&idx.search(&[1.0, 0.0], 3).unwrap()), vec![1, 2, 3]);
}

// ---- remove ----

#[test]
fn flat_remove_missing_id_returns_false() {
    let mut idx = line_index(&[(1, 1.0)]);
    assert!(!idx.remove(42).unwrap());
    assert_eq!(idx.len(), 1);
    assert_consistent(&idx);
}

#[test]
fn flat_remove_from_empty_returns_false() {
    let mut idx = flat(2, Metric::L2);
    assert!(!idx.remove(1).unwrap());
}

#[test]
fn flat_remove_last_slot() {
    let mut idx = line_index(&[(1, 1.0), (2, 2.0), (3, 3.0)]);
    assert!(idx.remove(3).unwrap());
    assert_consistent(&idx);
    assert_eq!(ids_of(&idx.search(&[0.0, 0.0], 10).unwrap()), vec![1, 2]);
}

#[test]
fn flat_remove_only_vector_empties_index() {
    let mut idx = line_index(&[(1, 1.0)]);
    assert!(idx.remove(1).unwrap());
    assert!(idx.is_empty());
    assert_consistent(&idx);
    assert!(idx.search(&[0.0, 0.0], 1).unwrap().is_empty());
}

#[test]
fn flat_remove_first_slot_repoints_moved_id() {
    // Removing slot 0 moves id 3 (last) into slot 0. Removing id 3 next
    // only works if id2slot was updated to point at slot 0.
    let mut idx = line_index(&[(1, 1.0), (2, 2.0), (3, 3.0)]);
    assert!(idx.remove(1).unwrap());
    assert_consistent(&idx);
    assert!(idx.remove(3).unwrap());
    assert_consistent(&idx);
    assert_eq!(ids_of(&idx.search(&[0.0, 0.0], 10).unwrap()), vec![2]);
}

#[test]
fn flat_remove_middle_slot_moves_vector_data_with_its_id() {
    let mut idx = line_index(&[(1, 1.0), (2, 2.0), (3, 3.0), (4, 4.0)]);
    assert!(idx.remove(2).unwrap());
    assert_consistent(&idx);
    // id 4's vector now lives in slot 1; an exact-match query must still
    // find it at distance 0 under its own id.
    let hits = idx.search(&[4.0, 0.0], 1).unwrap();
    assert_eq!(hits[0].id, 4);
    assert_eq!(hits[0].distance, 0.0);
}

#[test]
fn flat_removed_id_can_be_reinserted_with_new_vector() {
    let mut idx = line_index(&[(1, 1.0), (2, 2.0)]);
    assert!(idx.remove(1).unwrap());
    idx.insert(1, &[10.0, 0.0]).unwrap();
    assert_consistent(&idx);
    let hits = idx.search(&[10.0, 0.0], 1).unwrap();
    assert_eq!(hits[0].id, 1);
    assert_eq!(hits[0].distance, 0.0);
}

#[test]
fn flat_remove_all_in_varied_orders() {
    for order in [[1, 2, 3, 4], [4, 3, 2, 1], [2, 4, 1, 3], [3, 1, 4, 2]] {
        let mut idx = line_index(&[(1, 1.0), (2, 2.0), (3, 3.0), (4, 4.0)]);
        for (removed, id) in order.iter().enumerate() {
            assert!(idx.remove(*id).unwrap(), "order {order:?}, id {id}");
            assert!(!idx.remove(*id).unwrap(), "double remove of {id}");
            assert_consistent(&idx);
            assert_eq!(idx.len(), 3 - removed);
            assert!(!ids_of(&idx.search(&[0.0, 0.0], 10).unwrap()).contains(id));
        }
        assert!(idx.is_empty());
    }
}

// ---- randomized, against a brute-force reference ----

/// Small deterministic PRNG (PCG-style LCG), so the test needs no deps.
struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    /// Uniform in [-1, 1).
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
}

#[test]
fn flat_randomized_matches_brute_force_reference() {
    const DIM: usize = 8;
    let mut rng = Lcg(0x5eed);

    for metric in [Metric::L2, Metric::Dot, Metric::Cosine] {
        let mut idx = flat(DIM, metric);
        let mut reference: Vec<(VectorId, Vec<f32>)> = Vec::new();
        let mut next_id: VectorId = 0;

        for step in 0..2_000 {
            // ~70% inserts, ~30% removes of a random live id.
            if reference.is_empty() || rng.next_u64() % 10 < 7 {
                let v: Vec<f32> = (0..DIM).map(|_| rng.next_f32()).collect();
                idx.insert(next_id, &v).unwrap();
                reference.push((next_id, v));
                next_id += 1;
            } else {
                let pos = (rng.next_u64() as usize) % reference.len();
                let (id, _) = reference.swap_remove(pos);
                assert!(idx.remove(id).unwrap());
            }

            if step % 100 == 0 {
                assert_consistent(&idx);
                let q: Vec<f32> = (0..DIM).map(|_| rng.next_f32()).collect();
                for k in [1, 5, 32, reference.len() + 1] {
                    let mut expected: Vec<(f32, VectorId)> = reference
                        .iter()
                        .map(|(id, v)| (metric.distance(&q, v), *id))
                        .collect();
                    expected.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    expected.truncate(k);

                    let got = idx.search(&q, k).unwrap();
                    // Ids must match exactly; distances only up to rounding, since an
                    // index may legitimately store vectors in a transformed form
                    // (e.g. pre-normalized for cosine).
                    let got_ids: Vec<VectorId> = got.iter().map(|h| h.id).collect();
                    let expected_ids: Vec<VectorId> = expected.iter().map(|e| e.1).collect();
                    assert_eq!(
                        got_ids, expected_ids,
                        "metric {metric:?}, step {step}, k {k}"
                    );
                    for (h, e) in got.iter().zip(&expected) {
                        assert!(
                            (h.distance - e.0).abs() <= 1e-5 * e.0.abs().max(1.0),
                            "metric {metric:?}, step {step}, k {k}: {} vs {}",
                            h.distance,
                            e.0
                        );
                    }
                }
            }
        }
        assert_eq!(idx.len(), reference.len());
    }
}

// ---- adversarial: inputs chosen to break the current implementation ----

#[test]
fn flat_search_huge_k_does_not_panic() {
    // `k` is caller-controlled; it should cap at len(), not size an allocation.
    let idx = line_index(&[(1, 1.0), (2, 2.0)]);
    let hits = idx.search(&[0.0, 0.0], usize::MAX).unwrap();
    assert_eq!(ids_of(&hits), vec![1, 2]);
}

#[test]
fn flat_nan_vector_never_outranks_finite_vector() {
    // Either reject non-finite input on insert, or rank it last. Both NaN
    // signs are tried: `total_cmp` puts negative NaN before -inf.
    for nan in [f32::NAN, -f32::NAN] {
        let mut idx = flat(2, Metric::L2);
        idx.insert(1, &[100.0, 0.0]).unwrap();
        if idx.insert(2, &[nan, 0.0]).is_err() {
            continue;
        }
        let hits = idx.search(&[0.0, 0.0], 1).unwrap();
        assert_eq!(
            hits[0].id,
            1,
            "NaN (sign negative: {}) ranked closest",
            nan.is_sign_negative()
        );
    }
}

#[test]
fn flat_nan_query_is_rejected_or_harmless() {
    let idx = line_index(&[(1, 1.0), (2, 2.0)]);
    if let Ok(hits) = idx.search(&[-f32::NAN, 0.0], 2) {
        assert!(
            hits.iter().all(|h| !h.distance.is_nan()) || hits.is_empty(),
            "NaN query produced NaN distances: {hits:?}"
        );
    }
}

#[test]
fn flat_infinite_vector_never_outranks_finite_vector() {
    // inf - inf = NaN inside l2_squared; the sign of that NaN is
    // platform-dependent (positive on ARM, negative on x86).
    let mut idx = flat(2, Metric::L2);
    idx.insert(1, &[1.0, 0.0]).unwrap();
    if idx.insert(2, &[f32::INFINITY, 0.0]).is_ok() {
        let hits = idx.search(&[f32::INFINITY, 0.0], 2);
        if let Ok(hits) = hits {
            assert!(
                hits.iter().all(|h| !h.distance.is_nan()),
                "NaN distance leaked: {hits:?}"
            );
        }
    }
}

#[test]
fn flat_cosine_tiny_vector_keeps_its_direction() {
    // [1e-30, 1e-30] points the same way as the query, so its cosine
    // distance is 0. Squaring 1e-30 underflows f32 to 0, so a magnitude
    // check that compares against 0.0 treats it as a zero vector.
    let mut idx = flat(2, Metric::Cosine);
    idx.insert(1, &[1.0, -1.0]).unwrap(); // orthogonal: distance 1
    idx.insert(2, &[1e-30, 1e-30]).unwrap(); // same direction: distance 0
    let hits = idx.search(&[1.0, 1.0], 2).unwrap();
    assert_eq!(hits[0].id, 2, "tiny same-direction vector lost: {hits:?}");
    assert!(hits[0].distance.abs() < 1e-6);
}

#[test]
fn flat_l2_huge_values_stay_ordered() {
    // Squares of 1e20 overflow f32 to inf; distinct vectors must not all
    // collapse into one tied distance when the true distances differ.
    let mut idx = flat(1, Metric::L2);
    idx.insert(1, &[1e20]).unwrap();
    idx.insert(2, &[2e20]).unwrap();
    let hits = idx.search(&[1e20], 1).unwrap();
    assert_eq!(hits[0].id, 1, "{hits:?}");
}

#[test]
fn flat_extreme_ids_round_trip() {
    let mut idx = flat(1, Metric::L2);
    for id in [0, u64::MAX, u64::MAX - 1, 1 << 63] {
        idx.insert(id, &[id as f32]).unwrap();
    }
    assert!(idx.remove(0).unwrap());
    assert!(idx.remove(u64::MAX).unwrap());
    assert_consistent(&idx);
    assert_eq!(idx.len(), 2);
}

#[test]
fn flat_many_identical_vectors_then_remove_most() {
    let mut idx = flat(4, Metric::L2);
    for id in 0..1_000 {
        idx.insert(id, &[0.5; 4]).unwrap();
    }
    for id in (0..1_000).filter(|i| i % 7 != 0) {
        assert!(idx.remove(id).unwrap());
    }
    assert_consistent(&idx);
    let hits = idx.search(&[0.5; 4], 1_000).unwrap();
    assert_eq!(hits.len(), 143);
    assert!(hits.iter().all(|h| h.id % 7 == 0 && h.distance == 0.0));
}

// ==== HnswIndex ====
//
// Same trait contract as FlatIndex (bench and memory swap the two freely),
// plus what only an approximate graph index can get wrong: reachability,
// entry-point handling, deletes, ties and degenerate configs.
// Run with: cargo test -p vecdb hnsw -- --include-ignored

fn hnsw_with(
    dim: usize,
    metric: Metric,
    m: usize,
    ef_construction: usize,
    ef_search: usize,
    seed: u64,
) -> HnswIndex {
    HnswIndex::new(
        dim,
        metric,
        HnswConfig {
            m,
            m_max0: 2 * m,
            ef_construction,
            ef_search,
            seed,
        },
    )
}

/// Same config as `hnsw(dim)`, any metric.
fn hnsw_metric(dim: usize, metric: Metric) -> HnswIndex {
    hnsw_with(dim, metric, 16, 200, 64, 42)
}

fn random_vecs(rng: &mut Lcg, n: usize, dim: usize) -> Vec<Vec<f32>> {
    (0..n)
        .map(|_| (0..dim).map(|_| rng.next_f32()).collect())
        .collect()
}

/// Inserts `vecs` under ids 0..n and returns them as the live reference set.
fn fill(idx: &mut impl VectorIndex, vecs: &[Vec<f32>]) -> Vec<(VectorId, Vec<f32>)> {
    vecs.iter()
        .enumerate()
        .map(|(i, v)| {
            idx.insert(i as VectorId, v).unwrap();
            (i as VectorId, v.clone())
        })
        .collect()
}

/// Exact top-k ids over `live`, ties broken by id.
fn brute_force(
    live: &[(VectorId, Vec<f32>)],
    q: &[f32],
    k: usize,
    metric: Metric,
) -> Vec<VectorId> {
    let mut all: Vec<(f32, VectorId)> = live
        .iter()
        .map(|(id, v)| (metric.distance(q, v), *id))
        .collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    all.into_iter().take(k).map(|(_, id)| id).collect()
}

/// Invariants every result list must meet, however poor the recall:
/// min(k, len) hits, sorted, no duplicates, only live ids, honest distances.
fn assert_well_formed(
    hits: &[SearchResult],
    live: &[(VectorId, Vec<f32>)],
    q: &[f32],
    k: usize,
    metric: Metric,
) {
    assert_eq!(
        hits.len(),
        k.min(live.len()),
        "wrong hit count for k {k} with {} live",
        live.len()
    );
    assert!(
        hits.windows(2).all(|w| w[0].distance <= w[1].distance),
        "not sorted: {hits:?}"
    );
    let unique: HashSet<VectorId> = hits.iter().map(|h| h.id).collect();
    assert_eq!(unique.len(), hits.len(), "duplicate id: {hits:?}");
    for h in hits {
        let (_, v) = live
            .iter()
            .find(|(id, _)| *id == h.id)
            .unwrap_or_else(|| panic!("removed or unknown id {} returned", h.id));
        let d = metric.distance(q, v);
        assert!(
            (h.distance - d).abs() <= 1e-4 * d.abs().max(1.0),
            "id {}: reported distance {} but true distance {d}",
            h.id,
            h.distance
        );
    }
}

/// Fraction of live vectors returned as their own top-1 hit. Only meaningful
/// for L2 and Cosine, where a vector is its own nearest neighbour.
fn self_find_rate(idx: &impl VectorIndex, live: &[(VectorId, Vec<f32>)]) -> f32 {
    let found = live
        .iter()
        .filter(|(id, v)| idx.search(v, 1).unwrap().first().map(|h| h.id) == Some(*id))
        .count();
    found as f32 / live.len() as f32
}

// ---- empty and tiny indexes ----

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_search_empty_index_returns_nothing() {
    let idx = hnsw(3);
    assert!(idx.is_empty());
    assert!(idx.search(&[0.0, 0.0, 0.0], 5).unwrap().is_empty());
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_remove_from_empty_returns_false() {
    let mut idx = hnsw(2);
    assert!(!idx.remove(1).unwrap());
    assert!(idx.is_empty());
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_single_vector_is_found() {
    let mut idx = hnsw(2);
    idx.insert(7, &[3.0, 4.0]).unwrap();
    let hits = idx.search(&[0.0, 0.0], 5).unwrap();
    assert_eq!(ids_of(&hits), vec![7]);
    assert!((hits[0].distance - 25.0).abs() < 1e-4);
}

// ---- argument validation ----

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_search_k_zero_is_param_error() {
    let mut idx = hnsw(2);
    idx.insert(1, &[1.0, 0.0]).unwrap();
    assert!(matches!(
        idx.search(&[0.0, 0.0], 0),
        Err(VecDbError::ParamError(_))
    ));
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_search_wrong_query_dim_is_error() {
    let mut idx = hnsw(2);
    idx.insert(1, &[1.0, 0.0]).unwrap();
    assert!(matches!(
        idx.search(&[0.0, 0.0, 0.0], 1),
        Err(VecDbError::DimensionMismatch {
            expected: 2,
            got: 3
        })
    ));
    assert!(matches!(
        idx.search(&[], 1),
        Err(VecDbError::DimensionMismatch {
            expected: 2,
            got: 0
        })
    ));
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_insert_wrong_dim_leaves_index_unchanged() {
    let mut rng = Lcg(11);
    let mut idx = hnsw(4);
    fill(&mut idx, &random_vecs(&mut rng, 50, 4));
    assert!(matches!(
        idx.insert(100, &[1.0, 2.0, 3.0]),
        Err(VecDbError::DimensionMismatch {
            expected: 4,
            got: 3
        })
    ));
    assert!(idx.insert(101, &[]).is_err());
    assert_eq!(idx.len(), 50);
    assert_consistent(&idx);
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_insert_duplicate_id_is_rejected_and_keeps_original() {
    let mut rng = Lcg(12);
    let mut idx = hnsw(4);
    let live = fill(&mut idx, &random_vecs(&mut rng, 50, 4));
    assert!(matches!(
        idx.insert(0, &[9.0; 4]),
        Err(VecDbError::IdAlreadyExists(0))
    ));
    assert_eq!(idx.len(), 50);
    assert_consistent(&idx);
    let hits = idx.search(&live[0].1, 1).unwrap();
    assert_eq!(hits[0].id, 0);
    assert!(
        hits[0].distance.abs() < 1e-6,
        "original vector was overwritten: {hits:?}"
    );
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_search_huge_k_does_not_panic() {
    // A naive `ef = max(ef_search, k)` that sizes a heap from k allocates
    // usize::MAX slots here.
    let mut rng = Lcg(13);
    let mut idx = hnsw(4);
    let live = fill(&mut idx, &random_vecs(&mut rng, 30, 4));
    let q = [0.0; 4];
    let hits = idx.search(&q, usize::MAX).unwrap();
    assert_well_formed(&hits, &live, &q, usize::MAX, Metric::L2);
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_k_larger_than_ef_search_still_returns_k() {
    // The trait allows fewer than k hits only when len() < k, so a small
    // ef_search must not cap the result count.
    let mut rng = Lcg(14);
    let mut idx = hnsw_with(4, Metric::L2, 16, 200, 1, 42);
    let live = fill(&mut idx, &random_vecs(&mut rng, 200, 4));
    for k in [2, 10, 50, 199, 200, 201] {
        let q: Vec<f32> = (0..4).map(|_| rng.next_f32()).collect();
        assert_well_formed(&idx.search(&q, k).unwrap(), &live, &q, k, Metric::L2);
    }
    idx.set_ef_search(1);
    let q = [0.0; 4];
    assert_well_formed(&idx.search(&q, 50).unwrap(), &live, &q, 50, Metric::L2);
}

// ---- result quality ----

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_small_index_is_exact_for_every_metric() {
    // With fewer vectors than ef_search, a connected graph search visits
    // every node, so results must match brute force exactly.
    for metric in [Metric::L2, Metric::Dot, Metric::Cosine] {
        let mut rng = Lcg(15);
        let mut idx = hnsw_metric(6, metric);
        let live = fill(&mut idx, &random_vecs(&mut rng, 40, 6));
        for _ in 0..30 {
            let q: Vec<f32> = (0..6).map(|_| rng.next_f32()).collect();
            for k in [1, 5, 40] {
                let hits = idx.search(&q, k).unwrap();
                assert_well_formed(&hits, &live, &q, k, metric);
                assert_eq!(
                    ids_of(&hits),
                    brute_force(&live, &q, k, metric),
                    "metric {metric:?}, k {k}"
                );
            }
        }
    }
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_ef_search_at_least_len_is_exact() {
    // Raising ef_search via set_ef_search must take effect without a rebuild.
    let mut rng = Lcg(16);
    let mut idx = hnsw_with(8, Metric::L2, 8, 100, 8, 42);
    let live = fill(&mut idx, &random_vecs(&mut rng, 300, 8));
    idx.set_ef_search(300);
    for _ in 0..20 {
        let q: Vec<f32> = (0..8).map(|_| rng.next_f32()).collect();
        let hits = idx.search(&q, 10).unwrap();
        assert_well_formed(&hits, &live, &q, 10, Metric::L2);
        assert_eq!(ids_of(&hits), brute_force(&live, &q, 10, Metric::L2));
    }
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_every_vector_finds_itself() {
    for metric in [Metric::L2, Metric::Cosine] {
        let mut rng = Lcg(17);
        let mut idx = hnsw_metric(16, metric);
        let live = fill(&mut idx, &random_vecs(&mut rng, 2_000, 16));
        let rate = self_find_rate(&idx, &live);
        assert!(
            rate >= 0.99,
            "metric {metric:?}: only {rate} of vectors find themselves"
        );
    }
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_results_are_well_formed_for_every_k() {
    let mut rng = Lcg(18);
    let mut idx = hnsw(8);
    let live = fill(&mut idx, &random_vecs(&mut rng, 500, 8));
    for k in [1, 2, 10, 63, 64, 65, 499, 500, 501] {
        let q: Vec<f32> = (0..8).map(|_| rng.next_f32()).collect();
        assert_well_formed(&idx.search(&q, k).unwrap(), &live, &q, k, Metric::L2);
    }
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_build_is_deterministic_for_a_seed() {
    let mut rng = Lcg(19);
    let vecs = random_vecs(&mut rng, 1_000, 8);
    let queries = random_vecs(&mut rng, 20, 8);
    let mut a = hnsw(8);
    let mut b = hnsw(8);
    fill(&mut a, &vecs);
    fill(&mut b, &vecs);
    for q in &queries {
        assert_eq!(
            a.search(q, 10).unwrap(),
            b.search(q, 10).unwrap(),
            "same seed, different results"
        );
    }
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_dot_metric_ranks_largest_inner_product_first() {
    let mut idx = hnsw_metric(2, Metric::Dot);
    idx.insert(1, &[1.0, 0.0]).unwrap();
    idx.insert(2, &[3.0, 0.0]).unwrap();
    idx.insert(3, &[-2.0, 0.0]).unwrap();
    assert_eq!(ids_of(&idx.search(&[1.0, 0.0], 3).unwrap()), vec![2, 1, 3]);
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_cosine_metric_ignores_magnitude() {
    let mut idx = hnsw_metric(2, Metric::Cosine);
    idx.insert(1, &[100.0, 1.0]).unwrap();
    idx.insert(2, &[0.0, 1.0]).unwrap();
    idx.insert(3, &[-1.0, 0.0]).unwrap();
    assert_eq!(ids_of(&idx.search(&[1.0, 0.0], 3).unwrap()), vec![1, 2, 3]);
}

// ---- adversarial graph shapes ----

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_sorted_insertion_on_a_line() {
    // Monotone insertion order is the classic worst case for greedy graph
    // construction: each new node only ever sees one side of itself.
    let mut idx = hnsw(1);
    for i in 0..500u64 {
        idx.insert(i, &[i as f32]).unwrap();
    }
    assert_eq!(
        ids_of(&idx.search(&[250.3], 5).unwrap()),
        vec![250, 251, 249, 252, 248]
    );
    assert_eq!(ids_of(&idx.search(&[-10.0], 2).unwrap()), vec![0, 1]);
    assert_eq!(ids_of(&idx.search(&[1e6], 2).unwrap()), vec![499, 498]);
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_two_far_clusters_are_both_reachable() {
    // Cluster A is inserted first, so the entry point lives there. Queries
    // into cluster B must still cross over.
    let mut rng = Lcg(20);
    let mut idx = hnsw(4);
    let mut live = Vec::new();
    for (offset, base) in [(50.0f32, 0u64), (-50.0, 200)] {
        for i in 0..200u64 {
            let v: Vec<f32> = (0..4).map(|_| offset + rng.next_f32()).collect();
            idx.insert(base + i, &v).unwrap();
            live.push((base + i, v));
        }
    }
    for (center, in_cluster) in [(-50.0f32, 200..400u64), (50.0, 0..200)] {
        let q = [center; 4];
        let hits = idx.search(&q, 10).unwrap();
        assert_well_formed(&hits, &live, &q, 10, Metric::L2);
        assert!(
            hits.iter().all(|h| in_cluster.contains(&h.id)),
            "crossed clusters: {hits:?}"
        );
        assert_eq!(hits[0].id, brute_force(&live, &q, 1, Metric::L2)[0]);
    }
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_identical_vectors_are_all_reachable() {
    // Every distance is 0: neighbour-selection heuristics that compare with
    // strict < can prune every edge and leave nodes stranded.
    let mut idx = hnsw(4);
    for id in 0..1_000 {
        idx.insert(id, &[0.5; 4]).unwrap();
    }
    assert_consistent(&idx);
    let hits = idx.search(&[0.5; 4], 10).unwrap();
    assert_eq!(hits.len(), 10);
    assert!(hits.iter().all(|h| h.distance == 0.0));
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_tiny_config_stays_consistent() {
    // m = 2 gives a sparse graph and many layers; ef = 1 makes every search
    // greedy. Contract still requires min(k, len) hits.
    for seed in [1, 2, 3, 7, 42] {
        let mut rng = Lcg(seed);
        let mut idx = hnsw_with(4, Metric::L2, 2, 4, 1, seed);
        let live = fill(&mut idx, &random_vecs(&mut rng, 300, 4));
        assert_consistent(&idx);
        for k in [1, 10] {
            let q: Vec<f32> = (0..4).map(|_| rng.next_f32()).collect();
            assert_well_formed(&idx.search(&q, k).unwrap(), &live, &q, k, Metric::L2);
        }
    }
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_nan_vector_is_rejected_or_harmless() {
    for nan in [f32::NAN, -f32::NAN] {
        let mut rng = Lcg(21);
        let mut idx = hnsw(4);
        let live = fill(&mut idx, &random_vecs(&mut rng, 200, 4));
        if idx.insert(999, &[nan, 0.0, 0.0, 0.0]).is_err() {
            assert_eq!(idx.len(), 200);
            continue;
        }
        // Accepted: it must neither rank first nor poison the graph around it.
        let rate = self_find_rate(&idx, &live);
        assert!(rate >= 0.99, "NaN node broke the graph: self-find {rate}");
        for _ in 0..20 {
            let q: Vec<f32> = (0..4).map(|_| rng.next_f32()).collect();
            assert_ne!(idx.search(&q, 5).unwrap()[0].id, 999, "NaN ranked closest");
        }
    }
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_extreme_ids_round_trip() {
    let mut idx = hnsw(1);
    for id in [0, u64::MAX, u64::MAX - 1, 1 << 63] {
        idx.insert(id, &[(id >> 40) as f32]).unwrap();
    }
    assert!(idx.remove(0).unwrap());
    assert!(idx.remove(u64::MAX).unwrap());
    assert_eq!(idx.len(), 2);
    assert_consistent(&idx);
}

// ---- remove ----

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_removed_vectors_are_never_returned() {
    let mut rng = Lcg(22);
    let mut idx = hnsw(8);
    let mut live = fill(&mut idx, &random_vecs(&mut rng, 500, 8));
    for id in (0..500).filter(|i| i % 2 == 0) {
        assert!(idx.remove(id).unwrap());
        assert!(!idx.remove(id).unwrap(), "double remove of {id}");
    }
    live.retain(|(id, _)| id % 2 == 1);
    assert_eq!(idx.len(), 250);
    assert_consistent(&idx);
    // Querying exactly at a removed vector is the easiest way to get it back.
    for i in (0..500).step_by(10) {
        let q = random_vecs(&mut Lcg(22), 500, 8).swap_remove(i);
        assert_well_formed(&idx.search(&q, 10).unwrap(), &live, &q, 10, Metric::L2);
    }
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_remove_in_insertion_order_keeps_index_searchable() {
    // The first insert is the initial entry point; removing it (and each
    // successor) forces entry-point replacement over and over.
    let mut rng = Lcg(23);
    let mut idx = hnsw(4);
    let mut live = fill(&mut idx, &random_vecs(&mut rng, 300, 4));
    for id in 0..300u64 {
        assert!(idx.remove(id).unwrap());
        live.remove(0);
        assert_eq!(idx.len(), live.len());
        if id % 25 == 0 {
            assert_consistent(&idx);
            let q: Vec<f32> = (0..4).map(|_| rng.next_f32()).collect();
            assert_well_formed(&idx.search(&q, 10).unwrap(), &live, &q, 10, Metric::L2);
        }
    }
    assert!(idx.is_empty());
    assert!(idx.search(&[0.0; 4], 5).unwrap().is_empty());
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_remove_all_then_reinsert() {
    let mut rng = Lcg(24);
    let mut idx = hnsw(4);
    fill(&mut idx, &random_vecs(&mut rng, 100, 4));
    for id in (0..100).rev() {
        assert!(idx.remove(id).unwrap());
    }
    assert!(idx.is_empty());
    assert!(idx.search(&[0.0; 4], 1).unwrap().is_empty());
    // An emptied index must accept new vectors and route to them.
    let live = fill(&mut idx, &random_vecs(&mut rng, 100, 4));
    assert_eq!(idx.len(), 100);
    assert_consistent(&idx);
    assert!(self_find_rate(&idx, &live) >= 0.99);
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_removed_id_can_be_reinserted_with_new_vector() {
    // A tombstone left behind for the old vector must not resurface under
    // the reused id, either as a duplicate or with the old distance.
    let mut rng = Lcg(25);
    let mut idx = hnsw(4);
    let mut live = fill(&mut idx, &random_vecs(&mut rng, 100, 4));
    let old = live[5].1.clone();
    assert!(idx.remove(5).unwrap());
    let new = vec![10.0; 4];
    idx.insert(5, &new).unwrap();
    live[5].1 = new.clone();
    assert_eq!(idx.len(), 100);
    assert_consistent(&idx);
    let hits = idx.search(&new, 1).unwrap();
    assert_eq!(hits[0].id, 5);
    assert!(hits[0].distance.abs() < 1e-6);
    assert_well_formed(&idx.search(&old, 10).unwrap(), &live, &old, 10, Metric::L2);
}

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_heavy_deletion_still_returns_k() {
    // 90% tombstones: a search that skips dead nodes only at the end can
    // fill its ef-sized beam with them and come back short.
    let mut rng = Lcg(26);
    let mut idx = hnsw(8);
    let mut live = fill(&mut idx, &random_vecs(&mut rng, 2_000, 8));
    for id in (0..2_000).filter(|i| i % 10 != 0) {
        assert!(idx.remove(id).unwrap());
    }
    live.retain(|(id, _)| id % 10 == 0);
    assert_eq!(idx.len(), 200);
    assert_consistent(&idx);
    for _ in 0..20 {
        let q: Vec<f32> = (0..8).map(|_| rng.next_f32()).collect();
        assert_well_formed(&idx.search(&q, 10).unwrap(), &live, &q, 10, Metric::L2);
    }
    let rate = self_find_rate(&idx, &live);
    assert!(
        rate >= 0.95,
        "survivors lost after heavy deletion: self-find {rate}"
    );
}

// ---- randomized, against a brute-force reference ----

#[test]
#[ignore = "implement HnswIndex"]
fn hnsw_randomized_ops_against_reference() {
    const DIM: usize = 8;
    for metric in [Metric::L2, Metric::Dot, Metric::Cosine] {
        let mut rng = Lcg(0xbeef);
        let mut idx = hnsw_metric(DIM, metric);
        let mut live: Vec<(VectorId, Vec<f32>)> = Vec::new();
        let mut next_id: VectorId = 0;
        let (mut found, mut probes) = (0, 0);

        for step in 0..3_000 {
            if live.is_empty() || rng.next_u64() % 10 < 7 {
                let v: Vec<f32> = (0..DIM).map(|_| rng.next_f32()).collect();
                idx.insert(next_id, &v).unwrap();
                live.push((next_id, v));
                next_id += 1;
            } else {
                let pos = (rng.next_u64() as usize) % live.len();
                let (id, _) = live.swap_remove(pos);
                assert!(idx.remove(id).unwrap());
            }
            assert_eq!(idx.len(), live.len(), "metric {metric:?}, step {step}");

            if step % 100 == 0 {
                assert_consistent(&idx);
                let q: Vec<f32> = (0..DIM).map(|_| rng.next_f32()).collect();
                for k in [1, 10, live.len() + 1] {
                    assert_well_formed(&idx.search(&q, k).unwrap(), &live, &q, k, metric);
                }
                if metric != Metric::Dot {
                    let (id, v) = &live[(rng.next_u64() as usize) % live.len()];
                    probes += 1;
                    found += (idx.search(v, 1).unwrap()[0].id == *id) as usize;
                }
            }
        }
        if probes > 0 {
            let rate = found as f32 / probes as f32;
            assert!(
                rate >= 0.95,
                "metric {metric:?}: self-find {rate} under churn"
            );
        }
    }
}
