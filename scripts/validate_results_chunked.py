#!/usr/bin/env python3
"""Read-only local benchmark: chunked A.T@A reference, not a federated protocol.

Reads saved TSV outputs only. Memory scales with chunk_rows * total_samples
and total_samples**2, not features * total_samples. No full genotype SVD.
Exit 0 means diagnostics completed, NOT that numerical equivalence passed.
The reference is conditional on saved preprocessing and row-order metadata:
scaled_data.csv has no IDs, so its correspondence to H/G cannot be proven here.
"""
import argparse
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh, subspace_angles


def require(ok, message):
    if not ok:
        raise ValueError(message)


def indexed(path):
    frame = pd.read_csv(path, sep="\t", index_col=0)
    frame.index = frame.index.astype(str)
    require(frame.index.is_unique, f"Duplicate IDs: {path}")
    require(np.isfinite(frame.to_numpy(dtype=float)).all(), f"Nonfinite: {path}")
    return frame


def rel(a, b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), np.finfo(float).tiny))


def metadata(root, clients, k):
    pcs = [f"PC{i+1}" for i in range(k)]
    gs, scores, ids, sizes = [], [], [], []
    s0 = v0 = None
    for i in range(clients):
        d = root / f"client_{i}"
        g = indexed(d / "right_eigenvector.csv")
        t = indexed(d / "pc_scores.csv")
        st = indexed(d / "singular_values.csv")
        v = indexed(d / "explained_variance.csv")
        require(g.index.equals(t.index), f"G/score IDs differ: client {i}")
        require(g.columns.tolist() == [str(j) for j in range(k)], "Unexpected G columns")
        require(t.columns.tolist() == pcs and st.index.tolist() == pcs
                and v.index.tolist() == pcs, "Unexpected PC ordering")
        s = st["singular_value"].to_numpy()
        require(np.all(s > 0) and np.all(np.diff(s) <= 0), "Invalid singular values")
        if s0 is None:
            s0, v0 = s, v
        else:
            np.testing.assert_allclose(s, s0, rtol=1e-12, atol=1e-12)
            require(v.columns.equals(v0.columns), "Variance columns differ")
            np.testing.assert_allclose(v, v0, rtol=1e-12, atol=1e-12)
        for name in ("pooled_pc_scores.csv", "projections.csv.all"):
            require(not (d / name).exists(), f"Unexpected pooled output: {d/name}")
        gs.append(g.to_numpy()); scores.append(t.to_numpy())
        ids.extend(g.index.tolist()); sizes.append(len(g))
    require(len(set(ids)) == len(ids), "Sample IDs duplicated across clients")
    return dict(root=root, G=np.vstack(gs), T=np.vstack(scores), S=s0,
                variance=v0, ids=ids, sizes=sizes)


def blocks(run, rows, k):
    """Check all clients' H IDs/values, and stream their matching A rows."""
    with ExitStack() as stack:
        readers = []
        for i in range(len(run["sizes"])):
            d = run["root"] / f"client_{i}"
            readers.append(stack.enter_context(pd.read_csv(
                d / "scaled_data.csv", sep="\t", header=None,
                dtype=float, chunksize=rows)))
            readers.append(stack.enter_context(pd.read_csv(
                d / "left_eigenvector.csv", sep="\t", index_col=0,
                chunksize=rows)))
        seen = set()
        for parts in zip_longest(*readers):
            require(all(p is not None for p in parts), "Unequal file row counts")
            hframe = parts[1]
            feature_ids = hframe.index.astype(str)
            require(feature_ids.is_unique and not seen.intersection(feature_ids),
                    "Duplicate feature IDs")
            seen.update(feature_ids)
            h = hframe.to_numpy(dtype=float)
            require(h.shape[1] == k, "Wrong H width")
            arrays = []
            for i, size in enumerate(run["sizes"]):
                a, other_h = parts[2*i], parts[2*i+1]
                require(other_h.index.astype(str).equals(feature_ids), "Feature ordering differs")
                require(other_h.columns.equals(hframe.columns), "H columns differ")
                np.testing.assert_allclose(other_h.to_numpy(), h, rtol=0, atol=1e-12)
                require(a.shape == (len(h), size), "A/H/G dimensions disagree")
                arrays.append(a.to_numpy(dtype=float))
            a = np.hstack(arrays)
            require(np.isfinite(a).all() and np.isfinite(h).all(), "Nonfinite A or H")
            yield feature_ids, a, h


def accumulator(run, k):
    n = len(run["ids"])
    return dict(C=np.zeros((n, n)), AtH=np.zeros((n, k)),
                HtH=np.zeros((k, k)), left2=0., target2=0.,
                mean=0., variance=0., rows=0)


def update(state, run, a, h):
    state["C"] += a.T @ a
    state["AtH"] += a.T @ h
    state["HtH"] += h.T @ h
    target = h * run["S"]
    state["left2"] += float(np.sum((a @ run["G"] - target)**2))
    state["target2"] += float(np.sum(target**2))
    state["mean"] = max(state["mean"], float(np.max(np.abs(a.mean(axis=1)))))
    state["variance"] = max(state["variance"], float(np.max(np.abs(a.var(axis=1, ddof=1)-1))))
    state["rows"] += len(a)


def reference(c, k):
    values, vectors = eigh((c+c.T)/2)
    values, vectors = values[::-1], vectors[:, ::-1]
    require(values[k-1] > np.finfo(float).eps * max(values[0], 1) * len(c),
            "Requested components exceed reliable numerical rank")
    return np.sqrt(values[:k]), vectors[:, :k], values


def compare(label, run, s, g):
    signs = np.where(np.sum(run["G"]*g, axis=0) < 0, -1., 1.)
    ref_scores = g*s
    print("\n" + label, flush=True)
    print("PC  relative_S_error  G_cosine  relative_score_difference")
    for j in range(len(s)):
        cosine = abs(run["G"][:, j] @ g[:, j]) / (
            np.linalg.norm(run["G"][:, j])*np.linalg.norm(g[:, j]))
        error = rel(run["T"][:, j]*signs[j], ref_scores[:, j])
        print(f"{j+1:2d}  {abs(run['S'][j]-s[j])/s[j]:.6e}  {cosine:.9f}  {error:.6e}")
    print("G principal angles (degrees, largest first):",
          np.degrees(subspace_angles(run["G"], g)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plain-dir", type=Path, required=True)
    p.add_argument("--secure-dir", type=Path, required=True)
    p.add_argument("--expected-clients", type=int, default=4)
    p.add_argument("--components", type=int, default=10)
    p.add_argument("--chunk-rows", type=int, default=1024)
    args = p.parse_args()
    require(args.chunk_rows > 0 and args.components > 0 and args.expected_clients > 0,
            "Arguments must be positive")
    runs = [metadata(root, args.expected_clients, args.components)
            for root in (args.plain_dir, args.secure_dir)]
    require(runs[0]["ids"] == runs[1]["ids"] and runs[0]["sizes"] == runs[1]["sizes"],
            "Plain/secure sample ordering differs")
    require(args.components < len(runs[0]["ids"]), "k must be below sample count")
    states = [accumulator(r, args.components) for r in runs]
    delta2 = norm2 = 0.
    streams = [blocks(r, args.chunk_rows, args.components) for r in runs]
    try:
        for number, pair in enumerate(zip_longest(*streams), start=1):
            require(all(x is not None for x in pair), "Plain/secure row counts differ")
            require(pair[0][0].equals(pair[1][0]), "Plain/secure feature IDs differ")
            delta2 += float(np.sum((pair[1][1]-pair[0][1])**2))
            norm2 += float(np.sum(pair[0][1]**2))
            for st, run, (_, a, h) in zip(states, runs, pair):
                update(st, run, a, h)
            if number % 20 == 0:
                print(f"Processed {states[0]['rows']} variant rows per run", flush=True)
    finally:
        for stream in streams:
            stream.close()
    require(norm2 > 0, "Empty or zero data")
    print("\nStandardized-data relative difference:", np.sqrt(delta2/norm2))
    refs = []
    for name, run, st in zip(("PLAIN", "SECURE"), runs, states):
        s, g, eigenvalues = reference(st["C"], args.components)
        refs.append((s, g))
        print(f"\n{name}: A shape=({st['rows']}, {len(run['ids'])})")
        print("Maximum global mean / sample-variance error:", st["mean"], st["variance"])
        print("H / G orthonormality errors:", np.linalg.norm(st["HtH"]-np.eye(len(s))),
              np.linalg.norm(run["G"].T@run["G"]-np.eye(len(s))))
        print("Left SVD residual:", np.sqrt(st["left2"]/st["target2"]))
        print("Right SVD residual:", rel(st["AtH"], run["G"]*run["S"]))
        print("Saved score identity error:", rel(run["T"], run["G"]*run["S"]))
        print("Central singular values:", s)
        print("Central Gram eigenpair relative residual:",
              rel(st["C"]@g, g*(s*s)))
        print("Relative eigenvalue gap at retained-subspace boundary:",
              (eigenvalues[len(s)-1]-eigenvalues[len(s)])/eigenvalues[len(s)-1])
        total = np.trace(st["C"])
        expected = dict(singular_value=run["S"],
                        covariance_eigenvalue=run["S"]**2/(len(run["ids"])-1),
                        explained_variance_ratio=run["S"]**2/total,
                        cumulative_explained_variance_ratio=np.cumsum(run["S"]**2/total))
        for col, values in expected.items():
            print(f"Variance table {col} max absolute error:",
                  np.max(np.abs(run["variance"][col].to_numpy()-values)))
        compare(name + " versus its own centralized reference", run, s, g)
    compare("SECURE versus PLAIN centralized reference", runs[1], *refs[0])
    print("\nCentral plain/secure G subspace angles (degrees):",
          np.degrees(subspace_angles(refs[0][1], refs[1][1])))
    print("\nDIAGNOSTICS COMPLETED (not an automatic numerical-equivalence PASS)")
    print("No files modified. Saved-data reference does not validate raw preprocessing or security.")


if __name__ == "__main__":
    main()
