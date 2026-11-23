"""Offline tests: no Flower service, genotype files, or private keys needed."""
import ast
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest

import numpy as np
import scipy.linalg as la

from FedPCA.block_krylov import ReorthogonalizedHistory
from FedPCA.rank_basis import rank_aware_projection


ROOT = Path(__file__).resolve().parents[1]


def method_from_source(filename, class_name, method_name):
    """Execute the actual numerical method without importing missing app dependencies."""
    tree = ast.parse((ROOT / "FedPCA" / filename).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    method.decorator_list = []
    namespace = {"np": np, "la": la, "__package__": "FedPCA"}
    exec(compile(ast.Module(body=[method], type_ignores=[]), filename, "exec"), namespace)
    return namespace[method_name]


class BlockKrylovTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_first_block_matches_baseline(self):
        product = self.rng.normal(size=(80, 4))
        original = product.copy()
        q, r = la.qr(product, mode="economic")
        expected = q * np.where(np.diag(r) < 0, -1., 1.)
        history = ReorthogonalizedHistory(4)
        actual = history.append_product(product)
        np.testing.assert_allclose(actual, expected, atol=1e-14)
        np.testing.assert_array_equal(product, original)
        actual[:] = 0
        np.testing.assert_allclose(history.blocks[0], expected, atol=1e-14)

    def test_partial_rank_and_repeated_direction(self):
        history = ReorthogonalizedHistory(2)
        history.append_product(np.eye(6)[:, :2])
        block = history.append_product(np.eye(6)[:, [0, 2]])
        self.assertEqual(block.shape, (6, 1))
        with self.assertRaisesRegex(RuntimeError, "Krylov breakdown"):
            history.append_product(block)
        self.assertEqual(len(history.blocks), 2)

    def test_invalid_inputs(self):
        for value in (0, True, 1.5):
            with self.assertRaises(ValueError):
                ReorthogonalizedHistory(value)
        history = ReorthogonalizedHistory(2)
        for value in (np.zeros((0, 2)), np.ones(4), np.full((6, 2), np.nan)):
            with self.assertRaises(ValueError):
                history.append_product(value)
        with self.assertRaisesRegex(RuntimeError, "breakdown"):
            history.append_product(np.zeros((6, 2)))
        history.append_product(np.eye(6)[:, :2])
        with self.assertRaises(ValueError):
            history.append_product(np.ones((7, 2)))

    def test_actual_client_history_and_covariance(self):
        update = method_from_source("FC_Federated_PCA.py", "FCFederatedPCA", "update_h")
        reduce = method_from_source("FC_Federated_PCA.py", "FCFederatedPCA", "init_reduced")
        aggregate = method_from_source("Aggregator_FC_Federated_PCA.py",
                                       "AggregatorFCFederatedPCA", "aggregate_h")
        a = self.rng.normal(size=(70, 35))
        clients = []
        for local in np.array_split(a, 4, axis=1):
            client = SimpleNamespace(iteration_counter=0, n_iter=5, k=3,
                                     experimental_block_krylov=True,
                                     pca=SimpleNamespace(H_list=[]),
                                     tabdata=SimpleNamespace(scaled=local))
            client.init_reduced = MethodType(reduce, client)
            clients.append(client)
        server = SimpleNamespace(krylov_history=ReorthogonalizedHistory(3),
                                 iteration_counter=0, n_iter=5)
        h = self.rng.normal(size=(70, 3))
        for _ in range(5):
            sums = [update(c, h, "iter") for c in clients]
            _, h = aggregate(server, [sum(sums)])
        covariances = [update(c, h, "reduced") for c in clients]
        stack = np.concatenate(server.krylov_history.blocks, axis=1)
        self.assertEqual(stack.shape, (70, 15))
        self.assertLess(la.norm(stack.T @ stack - np.eye(15)), 1e-12)
        for c in clients:
            np.testing.assert_array_equal(np.concatenate(c.pca.H_list, axis=1), stack)
        self.assertEqual(len({c.basis_diagnostics["basis_hash"] for c in clients}), 1)
        projection, _, _ = rank_aware_projection(stack, 3)
        reduced = projection @ a
        np.testing.assert_allclose(sum(covariances), reduced @ reduced.T, atol=1e-11)

    def test_baseline_aggregate_unchanged(self):
        aggregate = method_from_source("Aggregator_FC_Federated_PCA.py",
                                       "AggregatorFCFederatedPCA", "aggregate_h")
        qr = method_from_source("Aggregator_FC_Federated_PCA.py",
                               "AggregatorFCFederatedPCA", "_canonical_qr")
        product = self.rng.normal(size=(30, 3))
        server = SimpleNamespace(iteration_counter=0, n_iter=5, _canonical_qr=qr)
        _, actual = aggregate(server, [product])
        np.testing.assert_array_equal(actual, qr(product))

    def test_clustered_spectrum_against_central_svd(self):
        left, _ = la.qr(self.rng.normal(size=(140, 100)), mode="economic")
        right, _ = la.qr(self.rng.normal(size=(100, 100)), mode="economic")
        spectrum = np.r_[8., 7., 6., 5., np.linspace(4.99, 1., 96)]
        a = (left * spectrum) @ right.T
        initial = self.rng.normal(size=(140, 4))
        history = ReorthogonalizedHistory(4)
        h = initial.copy()
        baseline_h = initial.copy()
        baseline_blocks = []
        for _ in range(20):
            h = history.append_product(a @ (a.T @ h))
            baseline_h, _ = la.qr(a @ (a.T @ baseline_h), mode="economic")
            baseline_blocks.append(baseline_h)
        results = {}
        for name, blocks in (("reorthogonalized", history.blocks), ("baseline", baseline_blocks)):
            stack = np.concatenate(blocks, axis=1)
            p, _, _ = rank_aware_projection(stack, 4, retain_all=True)
            u, s, vt = la.svd(p @ a, full_matrices=False)
            h_result = p.T @ u[:, :4]
            g = vt[:4].T
            residual = la.norm(a @ g - h_result * s[:4]) / la.norm(h_result * s[:4])
            angle = np.degrees(la.subspace_angles(g, right[:, :4])).max()
            results[name] = (residual, angle)
        print("SYNTHETIC COMPARISON (left residual, max G angle degrees):", results)
        self.assertLess(results["reorthogonalized"][0], 1e-3)
        self.assertLess(results["reorthogonalized"][1], 1.0)
        # This tests absolute accuracy, not a claim of universal improvement.


if __name__ == "__main__":
    unittest.main()
