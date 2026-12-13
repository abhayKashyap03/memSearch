//! Expected behaviour of the distance functions.
//! Run with: cargo test -p vecdb -- --ignored
//! Remove each #[ignore] as you implement the function it covers.

use vecdb::distance::{cosine_distance, dot, l2_squared, magnitude, normalize};
use vecdb::Metric;

const EPS: f32 = 1e-6;

#[test]
fn l2_squared_known_values() {
    assert!((l2_squared(&[0.0, 0.0], &[3.0, 4.0]) - 25.0).abs() < EPS);
    assert_eq!(l2_squared(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]), 0.0);
}

#[test]
fn dot_known_values() {
    assert!((dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]) - 32.0).abs() < EPS);
}

#[test]
fn cosine_distance_known_values() {
    // Same direction: 0. Orthogonal: 1. Opposite: 2.
    assert!(cosine_distance(&[1.0, 0.0], &[5.0, 0.0]).abs() < EPS);
    assert!((cosine_distance(&[1.0, 0.0], &[0.0, 1.0]) - 1.0).abs() < EPS);
    assert!((cosine_distance(&[1.0, 0.0], &[-1.0, 0.0]) - 2.0).abs() < EPS);
}

#[test]
fn normalize_gives_unit_length() {
    let mut v = vec![3.0, 4.0];
    normalize(&mut v);
    assert!((dot(&v, &v) - 1.0).abs() < EPS);
}

#[test]
fn smaller_means_closer_for_every_metric() {
    let q = [1.0, 0.0];
    let near = [0.9, 0.1];
    let far = [-1.0, 0.0];
    for m in [Metric::L2, Metric::Cosine, Metric::Dot] {
        println!(
            "distance(q, near): {}\ndistance(q, far): {}",
            m.distance(&q, &near),
            m.distance(&q, &far)
        );
        assert!(
            m.distance(&q, &near) < m.distance(&q, &far),
            "{m:?} violates smaller = closer"
        );
    }
}

// ---- adversarial: inputs chosen to break the current implementation ----

#[test]
fn cosine_tiny_vector_self_distance_is_zero() {
    // 1e-30 squared underflows f32 to 0, so a magnitude computed by squaring
    // first reports 0 for a vector that is not zero.
    let a = [1e-30, 1e-30];
    assert!(
        cosine_distance(&a, &a).abs() < EPS,
        "got {}",
        cosine_distance(&a, &a)
    );
}

#[test]
fn cosine_huge_vector_self_distance_is_zero() {
    // 1e20 squared overflows f32 to inf, so inf / inf = NaN.
    let a = [1e20, 1e20];
    let d = cosine_distance(&a, &a);
    assert!(d.abs() < EPS, "got {d}");
}

#[test]
fn cosine_self_distance_never_negative() {
    // Rounding can make dot / (|a||b|) land just above 1.0.
    for a in [
        [0.1, 0.2, 0.3],
        [1.0, 1.0, 1.0],
        [3.0, -7.0, 0.001],
        [1e-3, 1e3, 7.0],
    ] {
        let d = cosine_distance(&a, &a);
        assert!(d >= 0.0, "{a:?} -> {d}");
    }
}

#[test]
fn cosine_distance_stays_in_0_to_2() {
    for (a, b) in [
        ([1.0, 0.0], [-1.0, 0.0]),
        ([0.3, 0.7], [-0.3, -0.7]),
        ([1e3, 1e-3], [-1e3, -1e-3]),
    ] {
        let d = cosine_distance(&a, &b);
        assert!((0.0..=2.0).contains(&d), "{a:?} vs {b:?} -> {d}");
    }
}

#[test]
fn normalize_tiny_vector_gives_unit_length() {
    let mut v = vec![1e-30, 0.0];
    normalize(&mut v);
    assert!((v[0] - 1.0).abs() < EPS, "got {v:?}");
}

#[test]
fn normalize_huge_vector_gives_unit_length() {
    let mut v = vec![1e20, 0.0];
    normalize(&mut v);
    assert!((v[0] - 1.0).abs() < EPS, "got {v:?}");
}

#[test]
fn l2_squared_is_symmetric() {
    let pairs: [([f32; 2], [f32; 2]); 3] = [
        ([1e-25, 0.0], [3.0, 4.0]),
        ([0.0, 0.0], [1.0, 1.0]),
        ([1e20, 0.0], [-1e20, 0.0]),
    ];
    for (a, b) in pairs {
        assert_eq!(
            l2_squared(&a, &b).to_bits(),
            l2_squared(&b, &a).to_bits(),
            "{a:?} vs {b:?}"
        );
    }
}

#[test]
fn l2_squared_zero_for_identical_huge_vectors() {
    let a = [1e20, -1e20];
    assert_eq!(l2_squared(&a, &a), 0.0);
}

#[test]
fn dot_metric_of_identical_unit_vectors_beats_any_other_unit_vector() {
    let q = [0.6, 0.8];
    let same = Metric::Dot.distance(&q, &q);
    for other in [[0.8, 0.6], [1.0, 0.0], [0.0, 1.0], [-0.6, -0.8]] {
        assert!(same < Metric::Dot.distance(&q, &other), "{other:?}");
    }
}

// ---- dispatch, empty input, zero norm ----

#[test]
fn metric_distance_dispatches_to_matching_function() {
    let a = [0.3, -1.2, 4.0];
    let b = [2.0, 0.5, -0.7];
    assert_eq!(Metric::L2.distance(&a, &b), l2_squared(&a, &b));
    assert_eq!(Metric::Cosine.distance(&a, &b), cosine_distance(&a, &b));
    assert_eq!(
        Metric::Dot.distance(&a, &b),
        -dot(&a, &b),
        "Dot is documented as the negative inner product"
    );
}

#[test]
fn empty_vectors_have_zero_l2_and_dot() {
    assert_eq!(l2_squared(&[], &[]), 0.0);
    assert_eq!(dot(&[], &[]), 0.0);
    assert_eq!(magnitude(&[]), 0.0);
}

#[test]
fn cosine_with_zero_vector_is_finite_and_in_range() {
    // Whatever value you pick for zero norm, it must not be NaN: NaN breaks
    // every comparison an index makes.
    for (a, b) in [
        ([0.0, 0.0], [1.0, 0.0]),
        ([1.0, 0.0], [0.0, 0.0]),
        ([0.0, 0.0], [0.0, 0.0]),
    ] {
        let d = cosine_distance(&a, &b);
        assert!(
            d.is_finite() && (0.0..=2.0).contains(&d),
            "{a:?} vs {b:?} -> {d}"
        );
    }
    let d = cosine_distance(&[], &[]);
    assert!(d.is_finite(), "empty vectors -> {d}");
}

#[test]
fn normalize_zero_vector_stays_finite() {
    let mut v = vec![0.0, 0.0, 0.0];
    normalize(&mut v);
    assert!(v.iter().all(|x| x.is_finite()), "got {v:?}");
    let mut empty: Vec<f32> = vec![];
    normalize(&mut empty);
}

// ---- known values ----

#[test]
fn magnitude_known_values() {
    assert!((magnitude(&[3.0, 4.0]) - 5.0).abs() < EPS);
    assert!((magnitude(&[-3.0, -4.0]) - 5.0).abs() < EPS);
    assert_eq!(magnitude(&[0.0, 0.0]), 0.0);
}

#[test]
fn magnitude_tiny_and_huge_do_not_underflow_or_overflow() {
    let tiny = magnitude(&[1e-30, 0.0]);
    assert!((tiny / 1e-30 - 1.0).abs() < 1e-5, "got {tiny}");
    let huge = magnitude(&[1e20, 1e20]);
    assert!(
        huge.is_finite() && (huge / 1e20 - 2f32.sqrt()).abs() < 1e-5,
        "got {huge}"
    );
}

#[test]
fn normalize_preserves_direction_and_sign() {
    let mut v = vec![-3.0, 4.0];
    normalize(&mut v);
    assert!(
        (v[0] + 0.6).abs() < EPS && (v[1] - 0.8).abs() < EPS,
        "got {v:?}"
    );
}

#[test]
fn normalize_is_idempotent() {
    let mut once = vec![0.1, -7.0, 3.3, 1e-4];
    normalize(&mut once);
    let mut twice = once.clone();
    normalize(&mut twice);
    for (a, b) in once.iter().zip(&twice) {
        assert!((a - b).abs() < EPS, "{once:?} vs {twice:?}");
    }
}

#[test]
fn single_dimension_values() {
    assert_eq!(l2_squared(&[2.0], &[-3.0]), 25.0);
    assert_eq!(dot(&[2.0], &[-3.0]), -6.0);
    assert!((cosine_distance(&[2.0], &[-3.0]) - 2.0).abs() < EPS);
    assert!(cosine_distance(&[2.0], &[3.0]).abs() < EPS);
}

#[test]
fn cosine_same_direction_at_wildly_different_scales_is_zero() {
    let d = cosine_distance(&[1e-30, 2e-30], &[1e30, 2e30]);
    assert!(d.abs() < EPS, "got {d}");
}

// ---- properties over random inputs ----

/// Small deterministic PRNG, so the test needs no deps.
struct Lcg(u64);

impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    fn vec(&mut self, dim: usize) -> Vec<f32> {
        (0..dim).map(|_| self.next_f32()).collect()
    }
}

#[test]
fn l2_squared_matches_naive_sum_and_is_non_negative() {
    let mut rng = Lcg(1);
    for dim in [1, 2, 3, 7, 8, 15, 16, 17, 64, 127] {
        let (a, b) = (rng.vec(dim), rng.vec(dim));
        let naive: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
        let got = l2_squared(&a, &b);
        assert!(got >= 0.0, "dim {dim}: {got}");
        // Odd dims catch unrolled/SIMD loops that drop the remainder.
        assert!(
            (got - naive).abs() <= 1e-4 * naive.max(1.0),
            "dim {dim}: {got} vs {naive}"
        );
    }
}

#[test]
fn dot_matches_naive_sum_and_is_symmetric() {
    let mut rng = Lcg(2);
    for dim in [1, 3, 8, 9, 31, 32, 33, 100] {
        let (a, b) = (rng.vec(dim), rng.vec(dim));
        let naive: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!(
            (dot(&a, &b) - naive).abs() <= 1e-4 * naive.abs().max(1.0),
            "dim {dim}"
        );
        assert!((dot(&a, &b) - dot(&b, &a)).abs() < EPS, "dim {dim}");
    }
}

#[test]
fn cosine_is_symmetric_scale_invariant_and_flips_with_negation() {
    let mut rng = Lcg(3);
    for dim in [2, 5, 16, 33] {
        let (a, b) = (rng.vec(dim), rng.vec(dim));
        let d = cosine_distance(&a, &b);
        assert!(
            (d - cosine_distance(&b, &a)).abs() < 1e-5,
            "symmetry, dim {dim}"
        );
        let scaled: Vec<f32> = b.iter().map(|x| x * 1000.0).collect();
        assert!(
            (d - cosine_distance(&a, &scaled)).abs() < 1e-5,
            "scale, dim {dim}"
        );
        let neg: Vec<f32> = b.iter().map(|x| -x).collect();
        assert!(
            (cosine_distance(&a, &neg) - (2.0 - d)).abs() < 1e-5,
            "negation, dim {dim}"
        );
    }
}

#[test]
fn cosine_equals_dot_of_normalized_vectors() {
    // The identity that lets an index pre-normalize and use dot for cosine.
    let mut rng = Lcg(4);
    for dim in [2, 8, 17] {
        let (mut a, mut b) = (rng.vec(dim), rng.vec(dim));
        let d = cosine_distance(&a, &b);
        normalize(&mut a);
        normalize(&mut b);
        assert!((d - (1.0 - dot(&a, &b))).abs() < 1e-5, "dim {dim}");
    }
}

#[test]
fn every_metric_ranks_self_closest_among_unit_vectors() {
    let mut rng = Lcg(5);
    let mut q = rng.vec(8);
    normalize(&mut q);
    for _ in 0..50 {
        let mut other = rng.vec(8);
        normalize(&mut other);
        for m in [Metric::L2, Metric::Cosine, Metric::Dot] {
            assert!(m.distance(&q, &q) <= m.distance(&q, &other), "{m:?}");
        }
    }
}
