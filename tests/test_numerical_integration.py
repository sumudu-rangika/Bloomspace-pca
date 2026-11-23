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


if __name__ == '__main__':
    unittest.main()
