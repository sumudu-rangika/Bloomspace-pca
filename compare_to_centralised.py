"""Compare a federated PCA output directory against a centralised SVD.

The centralised reference is computed from the saved per-client
``scaled_data.csv`` files (features x samples, client order = client_0,
client_1, ...), so it checks the federated SVD itself, not the preprocessing.
Columns of the scaled data are assumed to be in the same order as the rows of
each client's ``right_eigenvector.csv`` (scaled_data.csv carries no IDs).

Usage:
    python compare_to_centralised.py FedPCA/output_dir
    python compare_to_centralised.py FedPCA/output_dir --components 4
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles


def ok(msg):
    print(f"✅ {msg}")
    return True


def error(msg):
    print(f"❌ {msg}")
    return False


def client_dirs(output_dir):
    dirs = [d for d in Path(output_dir).iterdir() if d.is_dir() and re.fullmatch(r"client_\d+", d.name)]
    if not dirs:
        sys.exit(f"No client_<i> directories found in {output_dir}")
    return sorted(dirs, key=lambda d: int(d.name.split("_")[1]))


def read_matrix(path):
    return pd.read_csv(path, sep="\t", index_col=0).to_numpy(dtype=float)


def centralised_svd(X, k):
    """Exact thin SVD of X (features x samples) via the small samples x samples Gram matrix."""
    w, Q = np.linalg.eigh(X.T @ X)
    order = np.argsort(w)[::-1][:k]
    sigma = np.sqrt(np.clip(w[order], 0.0, None))
    V = Q[:, order]
    U = X @ V / sigma
    return U, sigma, V


def fmt(values, precision=4):
    return np.array2string(np.asarray(values), precision=precision, max_line_width=200, suppress_small=False)


def check_basis(name, F, C, n, cos_tol, ortho_tol):
    """Unit norm, orthogonality and per-PC agreement of the first n columns of F with C."""
    passed = True
    F, C = F[:, :n], C[:, :n]
    norms = np.linalg.norm(F, axis=0)
    gram = F.T @ F
    off = np.abs(gram - np.diag(np.diag(gram))).max() if n > 1 else 0.0
    cos = np.abs(np.sum(F * C, axis=0) / norms)
    angle = np.degrees(subspace_angles(F, C)).max()

    if np.abs(norms - 1.0).max() <= ortho_tol:
        passed &= ok(f"{name}: unit column norms (max |norm-1|: {np.abs(norms - 1.0).max():.2e})")
    else:
        passed &= error(f"{name}: column norms are not 1 (atol={ortho_tol}): {fmt(norms)}")
    if off <= ortho_tol:
        passed &= ok(f"{name}: orthogonal columns (max |off-diagonal of FtF|: {off:.2e})")
    else:
        passed &= error(f"{name}: columns not orthogonal (max |off-diagonal of FtF|: {off:.2e} vs atol={ortho_tol})")
    bad = np.where(1.0 - cos > cos_tol)[0]
    if bad.size == 0:
        passed &= ok(f"{name}: matches centralised per PC (min |cos|: {cos.min():.6f})")
    else:
        passed &= error(f"{name}: PCs {', '.join(f'PC{i + 1}' for i in bad)} differ from centralised "
                        f"(1-|cos| > {cos_tol})\n   |cos| per PC: {fmt(cos)}")
    print(f"   largest subspace angle to centralised: {angle:.3e} deg")
    return passed


def main():
    parser = argparse.ArgumentParser(description="Compare federated PCA outputs against a centralised SVD.")
    parser.add_argument("output_dir", help="Federated output directory containing client_0, client_1, ...")
    parser.add_argument("--components", type=int, default=None,
                        help="Only check the first n PCs (default: all PCs in the output)")
    parser.add_argument("--rtol", type=float, default=1e-3,
                        help="Relative tolerance for eigenvalues and projections (default: 1e-3)")
    parser.add_argument("--cos-tol", type=float, default=1e-3,
                        help="Max allowed 1-|cos| between federated and centralised PCs (default: 1e-3)")
    parser.add_argument("--ortho-tol", type=float, default=1e-6,
                        help="Max allowed deviation from unit norm / orthogonality (default: 1e-6)")
    args = parser.parse_args()

    clients = client_dirs(args.output_dir)
    print(f"Reading {len(clients)} clients from {args.output_dir} ...")
    X = np.concatenate([pd.read_csv(d / "scaled_data.csv", sep="\t", header=None).to_numpy(dtype=float)
                        for d in clients], axis=1)
    if np.isnan(X).any():
        print("⚠️  scaled_data.csv contains NaNs; treating them as 0 for the reference")
        X = np.nan_to_num(X)
    H = read_matrix(clients[0] / "left_eigenvector.csv")
    G = np.concatenate([read_matrix(d / "right_eigenvector.csv") for d in clients], axis=0)
    eigenvalues = pd.read_csv(clients[0] / "eigenvalue.csv", sep="\t", header=None).to_numpy(dtype=float).ravel()
    k = H.shape[1]
    n = min(args.components or k, k)
    print(f"{X.shape[0]} features x {X.shape[1]} samples, k={k}, checking PC1-PC{n}\n")

    if H.shape[0] != X.shape[0] or G.shape[0] != X.shape[1]:
        sys.exit(error(f"Shape mismatch: scaled data {X.shape}, left {H.shape}, right {G.shape}"))

    U, sigma, V = centralised_svd(X, k)
    passed = True

    # Eigenvalues: the federated code writes singular values (sigma), one per line.
    if eigenvalues.size != k:
        passed &= error(f"eigenvalue.csv: {eigenvalues.size} values for k={k}: {fmt(eigenvalues)}")
    else:
        rel = np.abs(eigenvalues[:n] - sigma[:n]) / sigma[:n]
        bad = np.where(rel > args.rtol)[0]
        if bad.size == 0:
            passed &= ok(f"eigenvalue.csv: {k} values, match centralised sigma (max rel diff: {rel.max():.2e})")
        else:
            passed &= error(f"eigenvalue.csv: PCs {', '.join(f'PC{i + 1}' for i in bad)} differ from "
                            f"centralised sigma (rtol={args.rtol})\n"
                            f"   federated  : {fmt(eigenvalues[:n])}\n   centralised: {fmt(sigma[:n])}\n"
                            f"   rel diff   : {fmt(rel, 2)}")
    print()

    passed &= check_basis("left_eigenvector.csv", H, U, n, args.cos_tol, args.ortho_tol)
    print()
    passed &= check_basis("right_eigenvector.csv (all clients)", G, V, n, args.cos_tol, args.ortho_tol)
    print()

    # Projections: each client writes X_s @ G_s (features x k); their sum must equal X @ G.
    if all((d / "projections.csv").exists() for d in clients):
        P = sum(read_matrix(d / "projections.csv") for d in clients)[:, :n]
        expected = (X @ G)[:, :n]
        rel = np.linalg.norm(P - expected) / np.linalg.norm(expected)
        if rel <= args.rtol:
            passed &= ok(f"projections.csv: sum over clients equals X @ G (rel diff: {rel:.2e})")
        else:
            passed &= error(f"projections.csv: sum over clients differs from X @ G (rel diff: {rel:.2e})")

    print("\n🎉 Federated result matches the centralised SVD" if passed
          else "\n❌ Federated result differs from the centralised SVD")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
