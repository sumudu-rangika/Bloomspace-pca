"""Offline tests of actual numerical classes, without a Flower installation.

The AST loader omits module-level service imports, not method bodies. Full
ClientApp/ServerApp imports and simulation must also be checked on the laptop.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import time
import unittest

import numpy as np
import scipy.linalg as la
from scipy.sparse import linalg as lsa

ROOT = Path(__file__).resolve().parents[1]


def numerical_classes():
    namespace = dict(np=np, la=la, lsa=lsa, time=time,
                     data_print=lambda *args: None, __package__="FedPCA")
    for filename, name in (("FC_Federated_PCA.py", "FCFederatedPCA"),
                           ("Aggregator_FC_Federated_PCA.py", "AggregatorFCFederatedPCA")):
        tree = ast.parse((ROOT / "FedPCA" / filename).read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
        exec(compile(ast.Module(body=[cls], type_ignores=[]), filename, "exec"), namespace)
    return namespace["FCFederatedPCA"], namespace["AggregatorFCFederatedPCA"]


class PreprocessingTests(unittest.TestCase):
    def test_missing_aware_linear_and_log(self):
        FC, AG = numerical_classes()
        raw = np.array([[0., 1., 2., np.nan, 1.], [1., 1., 1., 1., 1.],
                        [2., np.inf, 0., 1., 2.]])
        for log_transform in (False, True):
            clients = []
            for local in np.array_split(raw, 2, axis=1):
                c = FC(k=1, n_iter=2, log_transform=log_transform)
                c.read_input_files(SimpleNamespace(scaled=local.copy(), rows=np.arange(3),
                                                  col_count=local.shape[1], row_count=3))
                clients.append(c)
            stats = [c.compute_sums() for c in clients]
            agg = AG(k=1, n_iter=2)
            agg.total_samples = 5
            means = agg.compute_means(sum(s['LOCAL_SUMS'] for s in stats),
                                     sum(s['VALID_COUNTS'] for s in stats))['MEANS']
            ss = sum(c.compute_sum_of_squares(means)['SUM_OF_SQUARES'] for c in clients)
            scaling = agg.compute_std(ss)
            for c in clients:
                c.apply_scaling(scaling)
            expected = raw.copy()
            expected[~np.isfinite(expected)] = np.nan
            if log_transform:
                expected = np.log2(expected + 1)
            expected = expected[[0, 2]]
            expected = (expected - np.nanmean(expected, axis=1)[:, None]) / np.nanstd(
                expected, axis=1, ddof=1)[:, None]
            expected = np.nan_to_num(expected)
            np.testing.assert_allclose(np.hstack([c.tabdata.scaled for c in clients]),
                                       expected, atol=1e-14)
            np.testing.assert_array_equal(scaling['SELECT'], [0, 2])

    def test_log_domain_rejected(self):
        FC, _ = numerical_classes()
        c = FC(k=1, n_iter=2, log_transform=True)
        with self.assertRaisesRegex(ValueError, 'greater than -1'):
            c.read_input_files(SimpleNamespace(scaled=np.array([[-1., 2.]])))


class FinalizationTests(unittest.TestCase):
    def test_standard_projection_is_not_full_basis_experiment(self):
        FC, _ = numerical_classes()
        c = FC(k=2, n_iter=3, random_seed=42)
        rng = np.random.default_rng(1)
        stack = rng.normal(size=(30, 6))
        local = rng.normal(size=(30, 7))
        c.tabdata = SimpleNamespace(scaled=local)
        c.pca = SimpleNamespace(H_list=list(np.split(stack, 3, axis=1)))
        c.experimental_block_krylov = False
        c.init_reduced()
        h, _, _ = lsa.svds(stack, k=5, rng=42)
        expected = h[:, ::-1].T @ local
        np.testing.assert_allclose(c.pca.reduced, expected, atol=1e-13)
        self.assertEqual(c.pca.reduced.shape, (5, 7))

    def test_reduced_dimension_equal_k(self):
        _, AG = numerical_classes()
        agg = AG(k=3, n_iter=2)
        agg.total_samples = 5
        u = agg.aggregate_randomized([np.diag([1., 9., 4.])])
        self.assertEqual(agg.k, 3)
        self.assertEqual(u.shape, (3, 3))
        np.testing.assert_allclose(np.abs(u[:, 0]), [0, 1, 0])

    def test_distributed_normalization(self):
        FC, AG = numerical_classes()
        rng = np.random.default_rng(42)
        raw = rng.normal(size=(23, 3))
        clients = []
        for local in np.array_split(raw, 4):
            c = FC(k=3, n_iter=2)
            c.pca = SimpleNamespace(G=local.copy())
            clients.append(c)
        agg = AG(k=3, n_iter=2)
        for column in range(3):
            if column:
                conorms = sum(c.calculate_local_vector_conorms(column)['LOCAL_CONORMS']
                              for c in clients)
                for c in clients:
                    c.orthogonalise_current(conorms, column)
            norm = np.sqrt(sum(c.compute_local_eigenvector_norm(column)[
                'LOCAL_EIGENVECTOR_NORM'][0] for c in clients))
            for c in clients:
                c.normalise_current_vector(norm, column)
        g = np.vstack([c.pca.G for c in clients])
        np.testing.assert_allclose(g.T @ g, np.eye(3), atol=1e-14)

    def test_ritz_and_score_identity(self):
        FC, AG = numerical_classes()
        rng = np.random.default_rng(42)
        a = rng.normal(size=(40, 23))
        h, s, _ = la.svd(a, full_matrices=False)
        h = h[:, :3]
        clients = []
        for local in np.array_split(a, 4, axis=1):
            c = FC(k=3, n_iter=2)
            c.tabdata = SimpleNamespace(scaled=local)
            c.pca = SimpleNamespace()
            clients.append(c)
        gram = sum(c.compute_local_ritz_gram(h) for c in clients)
        rotation, values = AG(k=3, n_iter=2).compute_ritz_rotation(gram)
        results = [c.apply_ritz_rotation(rotation, values) for c in clients]
        np.testing.assert_allclose(values, s[:3], rtol=1e-12)
        np.testing.assert_allclose(sum(r['LOCAL_G_GRAM'] for r in results),
                                   np.eye(3), atol=1e-13)
        np.testing.assert_allclose(sum(r['H_LOCAL'] for r in results),
                                   clients[0].pca.H * values, atol=1e-12)
        for c in clients:
            _, error = c.compute_pc_scores()
            self.assertLess(error, 1e-12)


if __name__ == '__main__':
    unittest.main()
