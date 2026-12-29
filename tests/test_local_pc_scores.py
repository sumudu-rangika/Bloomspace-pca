"""Finalization tests: real client state and files, no network or genomic data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from FedPCA import client_app, server_app
from FedPCA.FC_Federated_PCA import FCFederatedPCA
from FedPCA.SVD import SVD


class LocalOutputTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.x = np.random.default_rng(42).normal(size=(9, 7))
        self.x -= self.x.mean(axis=1, keepdims=True)
        u, s, vt = np.linalg.svd(self.x, full_matrices=False)
        self.g, self.s = vt[:2].T, s[:2]
        self.h = u[:, :2] * [-1, 1]  # final QR may choose a different sign

    def site(self, i, cols):
        pca = FCFederatedPCA(k=2)
        pca.setup_client_output(i, self.root)
        pca.tabdata = SimpleNamespace(
            scaled=self.x[:, cols], rows=[f"snp{j}" for j in range(9)],
            columns=[f"id{j}" for j in range(7)[cols]],
        )
        pca.pca = SVD(None, self.g[cols], self.s, pca.tabdata, k=2)
        return pca

    def test_local_files_and_ack_only(self):
        root = self.root
        for mode in ("off", "basic"):
            self.root = root / mode
            contributions = []
            for i, cols in enumerate((slice(0, 3), slice(3, 7))):
                pca = self.site(i, cols)
                ctx = SimpleNamespace(
                    node_config={"partition-id": i, "output-dir": str(self.root)},
                    state={}, run_id=1, run_config={"secagg-mode": mode},
                )
                client_app.save_pca_state(ctx, pca, persist_scaled=True)
                msg = SimpleNamespace(content={
                    "config": {"_stage": "finalize_local"},
                    "arrays": {"H_GLOBAL": client_app.Array(self.h)},
                })
                with patch.object(client_app, "Message") as message:
                    client_app.query(msg, ctx)
                content = message.call_args.kwargs["content"]
                self.assertEqual(set(content), {"config", "metrics"})
                self.assertEqual(dict(content["metrics"]), {"FINISHED": 1.0})
                folder = Path(pca.output_dir)
                self.assertFalse((folder / "projections.csv.all").exists())
                scores = pd.read_csv(folder / "pc_scores.csv", sep="\t", index_col=0)
                proj = pd.read_csv(folder / "projections.csv", sep="\t", index_col=0)
                self.assertEqual(list(scores.index), pca.tabdata.columns)
                self.assertEqual(list(scores.columns), ["PC1", "PC2"])
                self.assertEqual(list(proj.index), pca.tabdata.rows)
                h = pd.read_csv(folder / "left_eigenvector.csv", sep="\t", index_col=0)
                np.testing.assert_allclose(h, self.h, atol=1e-12)
                np.testing.assert_allclose(scores, self.g[cols] * self.s * [-1, 1], atol=1e-12)
                np.testing.assert_allclose(proj, self.x[:, cols] @ self.g[cols], atol=1e-12)
                contributions.append(proj.to_numpy())
            np.testing.assert_allclose(sum(contributions), self.x @ self.g, atol=1e-12)

    def test_invalid_loadings(self):
        pca = self.site(0, slice(None))
        for bad in (self.h[:-1], self.h[:, :1], np.full_like(self.h, np.nan)):
            pca.save_h(bad)
            with self.assertRaises(ValueError):
                pca.save_local_projections()
        self.assertFalse(Path(pca.pc_scores_file).exists())

    def test_legacy_file_is_not_overwritten(self):
        folder = self.root / "client_0"
        folder.mkdir()
        old = folder / "projections.csv.all"
        old.write_text("legacy")
        with self.assertRaises(FileExistsError):
            self.site(0, slice(None))
        self.assertEqual(old.read_text(), "legacy")

    def test_server_requires_one_ack_per_node(self):
        def reply(node, **extra):
            return SimpleNamespace(metadata=SimpleNamespace(src_node_id=node),
                                   has_error=lambda: False,
                                   content={"metrics": {"FINISHED": 1.0}, **extra})

        broadcast = Mock()
        broadcast.send.return_value = [reply(12), reply(11)]
        server_app.finalize_clients(broadcast, self.h, [11, 12])
        broadcast.send.assert_called_once_with("pca::finalize_local", arrays={"H_GLOBAL": self.h})
        for invalid in ([reply(11)], [reply(11), reply(11)], [reply(11), reply(13)],
                        [reply(11), reply(12, metrics={})], [reply(11), reply(12, arrays={})]):
            broadcast.send.return_value = invalid
            with self.assertRaises(RuntimeError):
                server_app.finalize_clients(broadcast, self.h, [11, 12])
