"""Synthetic regression cases: no model downloads or private datasets."""
import unittest

import numpy as np

from llm_geometry.metrics import (
    anisotropy, knn_overlap, linear_cka, participation_ratio, procrustes_residual,
)


class MetricRegressionTests(unittest.TestCase):
    def test_rank_metrics_scale_and_zero_energy(self):
        x = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        for scale in (1., 1e-12, 1e12):
            self.assertAlmostEqual(participation_ratio(x * scale), 2.)
            self.assertAlmostEqual(anisotropy(x * scale), .5)
        self.assertTrue(np.isnan(participation_ratio(np.ones((4, 3)))))
        self.assertTrue(np.isnan(anisotropy(np.ones((4, 3)))))

    def test_cka_scale_and_alignment(self):
        rng = np.random.default_rng(13)
        x = rng.normal(size=(8, 64))
        self.assertAlmostEqual(linear_cka(x, x * 1e-12), 1.)
        self.assertTrue(np.isnan(linear_cka(x, np.ones_like(x))))
        with self.assertRaises(ValueError):
            linear_cka(x, x[:-1])

    def test_cka_matches_feature_formula(self):
        rng = np.random.default_rng(42)
        for n, dx, dy in [(12, 3, 5), (7, 20, 32)]:
            x, y = rng.normal(size=(n, dx)), rng.normal(size=(n, dy))
            a, b = x - x.mean(0), y - y.mean(0)
            expected = (np.linalg.norm(a.T @ b) ** 2 /
                        (np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)))
            self.assertAlmostEqual(linear_cka(x, y), expected)

    def test_knn_excludes_self_with_duplicate_points(self):
        x = np.array([[1., 0.], [1., 0.], [0., 1.], [-1., 0.]])
        y = np.array([[1., 0.], [1., -.1], [0., 1.], [-1., 0.]])
        self.assertAlmostEqual(knn_overlap(x, y, k=1), 1.)
        with self.assertRaises(ValueError):
            knn_overlap(x, y[:-1], k=1)
        with self.assertRaises(ValueError):
            knn_overlap(x, y, k=0)

    def test_procrustes_preserves_unequal_width_geometry(self):
        x = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        y = np.column_stack((np.zeros(len(x)), x))
        self.assertAlmostEqual(procrustes_residual(x, y), 0., places=6)
        self.assertAlmostEqual(procrustes_residual(x, y * 1e-12), 0., places=6)
        with self.assertRaises(ValueError):
            procrustes_residual(x, y[:-1])

    def test_procrustes_matches_equal_width_reference(self):
        from scipy.linalg import orthogonal_procrustes
        rng = np.random.default_rng(12)
        x, y = rng.normal(size=(10, 4)), rng.normal(size=(10, 4))
        a, b = x - x.mean(0), y - y.mean(0)
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        r, _ = orthogonal_procrustes(b, a)
        expected = np.linalg.norm(a - b @ r) / np.sqrt(len(x))
        self.assertAlmostEqual(procrustes_residual(x, y), expected)


if __name__ == "__main__":
    unittest.main()
