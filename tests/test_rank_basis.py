import unittest
import numpy as np
from FedPCA.rank_basis import rank_aware_projection, leading_covariance_vectors


class RankBasisTests(unittest.TestCase):
    def test_rank_and_subspace(self):
        rng = np.random.default_rng(42)
        left, _ = np.linalg.qr(rng.normal(size=(80, 8)))
        right, _ = np.linalg.qr(rng.normal(size=(12, 8)))
        a = (left * np.array([8, 5, 3, 1, .2, .01, 1e-16, 0])) @ right.T
        original = a.copy()
        p, s, cutoff = rank_aware_projection(a, 3)
        u, ref, _ = np.linalg.svd(a, full_matrices=False)
        self.assertEqual(p.shape, (6, 80))
        np.testing.assert_allclose(s, ref, atol=1e-14)
        np.testing.assert_allclose(p.T @ p, u[:, :6] @ u[:, :6].T, atol=1e-12)
        np.testing.assert_array_equal(a, original)
        np.testing.assert_array_equal(p, rank_aware_projection(a, 3)[0])
        with self.assertRaises(ValueError):
            rank_aware_projection(a, 7)

    def test_wide_and_rank_equal_k(self):
        a = np.array([[1., 0, 0, 0], [0, 2., 0, 0]])
        p, _, _ = rank_aware_projection(a, 2)
        np.testing.assert_allclose(p @ p.T, np.eye(2), atol=1e-14)
        u = leading_covariance_vectors(np.diag([2., 5.]), 2)
        self.assertEqual(u.shape, (2, 2))
        np.testing.assert_allclose(np.diag(u.T @ np.diag([2., 5.]) @ u), [5., 2.])

    def test_invalid_inputs(self):
        for a in (np.zeros((5, 3)), np.full((5, 3), np.nan)):
            with self.assertRaises(ValueError):
                rank_aware_projection(a, 1)


if __name__ == '__main__':
    unittest.main()
