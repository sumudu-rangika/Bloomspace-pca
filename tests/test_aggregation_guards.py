"""Offline orchestration guards; masking itself is deliberately not mocked as secure."""
import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import unittest
import numpy as np
from FedPCA.basis_diagnostics import validate_basis_replies

ROOT = Path(__file__).resolve().parents[1]


class GuardTests(unittest.TestCase):
    def test_basis_mismatch_and_duplicate_partition(self):
        def reply(partition, basis="same"):
            return SimpleNamespace(content={
                "config": {"_partition_id": partition},
                "metadata": {"stack_hash": "same", "basis_hash": basis,
                             "stack_rows": 20, "stack_cols": 6, "basis_rows": 6}})
        validate_basis_replies([reply(0), reply(1)])
        with self.assertRaises(RuntimeError):
            validate_basis_replies([reply(0), reply(1, "different")])
        with self.assertRaises(RuntimeError):
            validate_basis_replies([reply(0), reply(0)])

    def test_clipping_and_finite_guards_precede_masking(self):
        tree = ast.parse((ROOT / "FedPCA/secagg.py").read_text())
        function = next(n for n in tree.body
                        if isinstance(n, ast.FunctionDef) and n.name == "mask_arrays")
        calls = []
        def collect(*args):
            calls.append(args)
            return args[2]
        namespace = dict(np=np, Any=Any, SECAGG_PUBKEYS="keys",
                         SECAGG_CLIPING_RANGE="clip", SECAGG_KEY="state",
                         client_collect=collect)
        exec(compile(ast.Module(body=[function], type_ignores=[]),
                     "secagg.py", "exec"), namespace)
        context = SimpleNamespace(run_config={"secagg-mode": "basic", "expected-clients": 2},
                                  node_id=0, state=SimpleNamespace(config_records={}))
        config = {"keys": {0: b"a", 1: b"b"}, "clip": 2., "_stage": "iter"}
        for bad in (np.array([3.]), np.array([np.nan]), np.array([np.inf])):
            with self.assertRaises(ValueError):
                namespace["mask_arrays"]({"x": bad}, context, config)
        for clip in (0., -1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                namespace["mask_arrays"]({"x": np.array([0.])}, context, dict(config, clip=clip))
        self.assertEqual(calls, [])
        namespace["mask_arrays"]({"x": np.array([-2., 2.])}, context, config)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
