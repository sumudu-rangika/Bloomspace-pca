"""Synthetic tests: raw calls in, scaled matrix out. No Flower server or files."""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from FedPCA.Aggregator_FC_Federated_PCA import AggregatorFCFederatedPCA
from FedPCA.FC_Federated_PCA import FCFederatedPCA


def client(values, plink=False, log=False):
    x = np.array(values, dtype=float)
    tab = SimpleNamespace(scaled=x, rows=np.arange(len(x)),
                          row_count=len(x), col_count=x.shape[1])
    site = FCFederatedPCA(k=1, n_iter=3, log_transform=log)
    site.read_input_files(tab, plink_scaling=plink)
    return site


def preprocess(x, cuts, plink=False, log=False):
    sites = [client(a, plink, log) for a in np.split(x, cuts, axis=1)]
    agg = AggregatorFCFederatedPCA(k=1, n_iter=3)
    agg.total_samples = x.shape[1]
    agg.plink_scaling = plink
    stats = sum(site.compute_sums() for site in sites)
    means = agg.compute_means([stats])["MEANS"]
    ss = sum(site.compute_sum_of_squares(means)["SUM_OF_SQUARES"] for site in sites)
    params = agg.compute_std([ss])
    for site in sites:
        site.apply_scaling(params)
    return sites, agg, np.concatenate([site.tabdata.scaled for site in sites], axis=1)


class TestPreprocessing(unittest.TestCase):
    def check_reference(self, x, cuts, valid, plink=False, log=False):
        sites, agg, scaled = preprocess(x, cuts, plink, log)
        # Independent pooled reference on the known variable rows.
        raw = x[valid]
        if log:
            raw = np.log2(raw + 1)
        means = np.nanmean(raw, axis=1)
        variance = np.nanvar(raw, axis=1, ddof=1)
        sd = np.sqrt(means * (1 - means / 2) if plink else variance)
        order = np.argsort(-np.round(sd, 4), kind="stable")
        ref = (raw - means[:, None]) / sd[:, None]
        assert_allclose(scaled, np.where(np.isnan(raw), 0, ref)[order], atol=1e-13, rtol=1e-13)
        assert_array_equal(agg.values_per_row, (~np.isnan(x)).sum(axis=1))
        assert_array_equal(agg.out["SELECT"], np.array(valid)[order])
        for site in sites:
            self.assertEqual(site.tabdata.row_count, len(valid))
            assert_array_equal(site.tabdata.rows, np.array(valid)[order])
            assert_allclose(site.means[:, 0], means[order])
            assert_allclose(site.std[:, 0], sd[order])
            assert_allclose(site.variances, variance[order])

    def test_one_missing_call(self):
        _, agg, scaled = preprocess(np.array([[0, 1, 2, np.nan]]), [1])
        assert_allclose(agg.means, [1])
        assert_allclose(agg.std, [1])
        assert_allclose(scaled, [[-1, 0, 1, 0]])

    def test_complete_variable_rows(self):
        x = np.array([[0, 0, 1, 0, 0], [1, 0, 2, 0, 1], [1, 1, 0, 1, 1]], dtype=float)
        for plink, log in [(False, False), (False, True), (True, False)]:
            with self.subTest(plink=plink, log=log):
                self.check_reference(x, [1, 3], [0, 1, 2], plink, log)

    def test_uneven_sites_and_global_filtering(self):
        m = np.nan
        x = np.array([[m, m, 2, 1, 0, 1, 2], [m, m, m, m, m, m, m],
                      [0, 1, m, 0, m, m, 0], [m, 1, m, m, m, m, m],
                      [1, m, 1, 1, 1, m, 1], [2, 2, 2, 2, 2, 2, 2],
                      [0, 0, 0, 2, 2, 2, 2]])
        for plink, log in [(False, False), (False, True), (True, False)]:
            for cuts in ([2], [1, 3, 5]):
                with self.subTest(plink=plink, log=log, cuts=cuts):
                    self.check_reference(x, cuts, [0, 2, 6], plink, log)

    def test_rounding_near_zero(self):
        agg = AggregatorFCFederatedPCA(1, 3)
        agg.total_samples = 3
        agg.compute_means([np.array([[2, 0, 3], [2 + 1e-12, 0, 3 - 1e-12]])])
        params = agg.compute_std([np.array([2, -1e-13, 1e-13])], roundoff=1e-11)
        assert_array_equal(params["SELECT"], [0])
        assert_array_equal(params["REMOVE"], [1, 2])
        assert_allclose(params["VARIANCES"], [2, 0, 0])
        with self.assertRaises(ValueError):
            agg.compute_std([np.array([2, -0.5, 0])], roundoff=1e-11)

    def test_invalid_counts(self):
        agg = AggregatorFCFederatedPCA(1, 3)
        agg.total_samples = 3
        for n in (-1, 4, 1.5, np.nan):
            with self.assertRaises(ValueError):
                agg.compute_means([np.array([[1], [n]])])

    def test_no_variable_rows(self):
        with self.assertRaisesRegex(ValueError, "No variable features"):
            preprocess(np.array([[np.nan, np.nan], [1, 1], [np.nan, 2]]), [1])

    def test_bad_input_and_incompatible_options(self):
        for value in (np.inf, -np.inf):
            with self.assertRaises(ValueError):
                client([[value]])
        for value in (-9, 3):
            with self.assertRaises(ValueError):
                client([[value]], plink=True)
        with self.assertRaises(ValueError):
            client([[0]], log=True, plink=True)
        with self.assertRaises(ValueError):
            client([[-1]], log=True)

    def test_preprocessing_clipping(self):
        with self.assertRaisesRegex(ValueError, "clipping range"):
            client([[0, 0, 0]]).compute_sums(clipping_range=2)  # Count alone exceeds bound.
        with self.assertRaisesRegex(ValueError, "clipping range"):
            client([[2, 2]]).compute_sums(clipping_range=2)
        with self.assertRaisesRegex(ValueError, "clipping range"):
            client([[0, 2]]).compute_sum_of_squares(np.array([1.0]), clipping_range=1)
        assert_allclose(client([[0, 2]]).compute_sums(clipping_range=2), [[2], [2]])


if __name__ == "__main__":
    unittest.main()
