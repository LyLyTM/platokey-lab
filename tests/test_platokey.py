import random
import unittest
from fractions import Fraction as F

from platokey.core import (
    add_noise, anchor_affine_rank, anchor_gram_det, apply_all, apply_map,
    clustered_points, compose, det_exact, dist2, farthest_point_anchors,
    fit_affine_exact, fit_similarity_float, is_orthogonal, make_similarity,
    max_volume_anchors, mse_exact, mse_float, random_points,
    rational_rotation, similarity_scale2, solve_exact, transfer_accuracy,
)


class TestExactGeometry(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(42)

    def test_rational_rotation_is_orthogonal(self):
        for d in (2, 3, 4, 5, 6):
            Q = rational_rotation(d, self.rng)
            self.assertTrue(is_orthogonal(Q))
            self.assertEqual(abs(det_exact(Q)), 1)

    def test_similarity_scale2(self):
        A, _ = make_similarity(4, self.rng, scale=F(3, 2))
        self.assertEqual(similarity_scale2(A), F(9, 4))

    def test_anisotropic_is_not_similarity(self):
        A, _ = make_similarity(3, self.rng)
        Aa = [[(2 if i == 0 else 1) * A[i][j] for j in range(3)] for i in range(3)]
        self.assertIsNone(similarity_scale2(Aa))

    def test_solve_exact_and_singular(self):
        self.assertEqual(solve_exact([[2, 0], [0, 4]], [6, 8]), [F(3), F(2)])
        self.assertIsNone(solve_exact([[1, 1], [2, 2]], [1, 2]))

    def test_exact_recovery_from_d_plus_1_anchors(self):
        for d in (2, 3, 4, 5):
            A, b = make_similarity(d, self.rng)
            X = random_points(30, d, self.rng)
            Y = apply_all(A, b, X)
            fit = fit_affine_exact(X[:d + 1], Y[:d + 1])
            self.assertIsNotNone(fit)
            self.assertEqual(mse_exact(fit[0], fit[1], X, Y), 0)
            self.assertEqual(fit[0], A)
            self.assertEqual(fit[1], b)

    def test_d_anchors_underdetermine_affine(self):
        for d in (2, 3, 4):
            A, b = make_similarity(d, self.rng)
            X = random_points(d, d, self.rng)
            Y = apply_all(A, b, X)
            self.assertLess(anchor_affine_rank(X), d + 1)
            self.assertIsNone(fit_affine_exact(X, Y))

    def test_similarity_float_recovers_exact_map(self):
        A, b = make_similarity(4, self.rng)
        X = random_points(20, 4, self.rng)
        Y = apply_all(A, b, X)
        fit = fit_similarity_float(X, Y)
        self.assertLess(mse_float(fit[0], fit[1], X, Y), 1e-24)

    def test_similarity_float_fails_below_d_plus_1(self):
        # d anchors: cross-covariance is rank deficient, polar factor is
        # either singular or picks the wrong reflection branch.
        bad = 0
        for _ in range(10):
            A, b = make_similarity(4, self.rng)
            X = random_points(24, 4, self.rng)
            Y = apply_all(A, b, X)
            fit = fit_similarity_float(X[:4], Y[:4])
            if fit is None or mse_float(fit[0], fit[1], X, Y) > 1e-6:
                bad += 1
        self.assertGreaterEqual(bad, 8)

    def test_compose_exact(self):
        A1, b1 = make_similarity(3, self.rng)
        A2, b2 = make_similarity(3, self.rng)
        Ac, bc = compose(A2, b2, A1, b1)
        self.assertIsNotNone(similarity_scale2(Ac))
        for x in random_points(10, 3, self.rng):
            self.assertEqual(apply_map(Ac, bc, x),
                             apply_map(A2, b2, apply_map(A1, b1, x)))

    def test_reflection_ambiguity_on_hyperplane(self):
        d = 4
        A, b = make_similarity(d, self.rng, scale=F(2))
        A_ref = [row[:] for row in A]
        A_ref[d - 1] = [-v for v in A_ref[d - 1]]
        X = [tuple(list(p[:d - 1]) + [F(0)]) for p in random_points(12, d, self.rng)]
        self.assertEqual(apply_all(A, b, X), apply_all(A_ref, b, X))
        off = F(3, 2)
        Xt = [tuple(list(p[:d - 1]) + [off]) for p in random_points(5, d, self.rng)]
        for x in Xt:
            # squared gap is exactly (2 * off * s)^2
            self.assertEqual(dist2(apply_map(A, b, x), apply_map(A_ref, b, x)),
                             (2 * off * 2) ** 2)
        self.assertIsNone(fit_affine_exact(X, apply_all(A, b, X)))
        self.assertIsNone(fit_similarity_float(X, apply_all(A, b, X)))

    def test_ablations_break_exactness(self):
        A, b = make_similarity(4, self.rng, scale=F(2))
        X = random_points(24, 4, self.rng)
        Y = apply_all(A, b, X)
        full = fit_similarity_float(X, Y)
        self.assertLess(mse_float(full[0], full[1], X, Y), 1e-24)
        for kw in ({"center": False}, {"scale": False}):
            fit = fit_similarity_float(X, Y, **kw)
            self.assertGreater(mse_float(fit[0], fit[1], X, Y), 1e-3)

    def test_ridge_shrinks_toward_zero(self):
        A, b = make_similarity(3, self.rng)
        X = random_points(16, 3, self.rng)
        Y = apply_all(A, b, X)
        plain = fit_affine_exact(X, Y)
        ridged = fit_affine_exact(X, Y, ridge=F(10))
        norm = lambda M: sum(v * v for row in M for v in row)
        self.assertLess(norm(ridged[0]), norm(plain[0]))

    def test_anchor_gram_det_zero_when_flat(self):
        X = [tuple(list(p[:3]) + [F(0)]) for p in random_points(10, 4, self.rng)]
        self.assertEqual(anchor_gram_det(X), 0)
        X2 = random_points(10, 4, self.rng)
        self.assertGreater(anchor_gram_det(X2), 0)

    def test_anchor_selection_returns_distinct(self):
        pts = random_points(40, 4, self.rng)
        for sel in (farthest_point_anchors, max_volume_anchors):
            idx = sel(pts, 8, self.rng)
            self.assertEqual(len(set(idx)), 8)

    def test_transfer_accuracy_exact_map(self):
        pts, labels, centres = clustered_points(8, 4, self.rng)
        A, b = make_similarity(4, self.rng)
        protos = apply_all(A, b, centres)
        acc = transfer_accuracy(A, b, pts, labels, protos, list(range(6)))
        self.assertEqual(acc, 1.0)

    def test_noise_zero_is_identity(self):
        pts = random_points(5, 3, self.rng)
        self.assertEqual(add_noise(pts, 0, self.rng), pts)


if __name__ == "__main__":
    unittest.main()
