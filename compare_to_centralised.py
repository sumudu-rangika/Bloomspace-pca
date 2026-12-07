"""Compare a federated PCA output directory against a centralised SVD and, optionally, PLINK 2.

The centralised reference is computed from the saved per-client
``scaled_data.csv`` files (features x samples, client order = client_0,
client_1, ...), so it checks the federated SVD itself, not the preprocessing.
Columns of the scaled data are assumed to be in the same order as the rows of
each client's ``right_eigenvector.csv`` (scaled_data.csv carries no IDs).

Centralised references (--reference, default: svd qr):
  svd   numpy.linalg.svd on the pooled matrix X
  qr    numpy.linalg.qr(X), then numpy.linalg.svd of the small R factor
  gram  numpy.linalg.eigh of the samples x samples matrix X^T X

PLINK 2 (--plink PREFIX): reads PREFIX.eigenvec / PREFIX.eigenval from
``plink2 --pca``, aligns samples by IID and compares the sample eigenvectors.
PLINK eigenvalues are GRM eigenvalues, compared as sigma^2 / n_features.
PLINK standardises genotypes itself, so expect small differences even for
the centralised references; they are printed alongside the federated result.

Usage:
    python compare_to_centralised.py FedPCA/output_dir
    python compare_to_centralised.py FedPCA/output_dir --components 4 --reference svd qr gram
    python compare_to_centralised.py FedPCA/output_dir --plink data/plink_run/plink_pca
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles

# Existing PLINK 2 .eigenvec loader (handles #IID / IID headers and PC columns).
from scripts.compare_and_plot_pcs import load_plink_eigenvectors

REFERENCES = ("svd", "qr", "gram")


def ok(msg):
    print(f"✅ {msg}")
    return True


def error(msg):
    print(f"❌ {msg}")
    return False


def fmt(values, precision=4):
    return np.array2string(np.asarray(values), precision=precision, max_line_width=200)


def pcs(indices):
    return ", ".join(f"PC{i + 1}" for i in indices)


# --------------------------------------------------------------------------- loading
def client_dirs(output_dir):
    dirs = [d for d in Path(output_dir).iterdir() if d.is_dir() and re.fullmatch(r"client_\d+", d.name)]
    if not dirs:
        sys.exit(f"No client_<i> directories found in {output_dir}")
    return sorted(dirs, key=lambda d: int(d.name.split("_")[1]))


def load_federated(output_dir):
    clients = client_dirs(output_dir)
    print(f"Reading {len(clients)} clients from {output_dir} ...")
    X = np.concatenate([pd.read_csv(d / "scaled_data.csv", sep="\t", header=None).to_numpy(dtype=float)
                        for d in clients], axis=1)
    if np.isnan(X).any():
        print("⚠️  scaled_data.csv contains NaNs; treating them as 0 for the reference")
        X = np.nan_to_num(X)
    H = pd.read_csv(clients[0] / "left_eigenvector.csv", sep="\t", index_col=0).to_numpy(dtype=float)
    G = pd.concat([pd.read_csv(d / "right_eigenvector.csv", sep="\t", index_col=0) for d in clients])
    G.index = G.index.astype(str)
    eigenvalues = pd.read_csv(clients[0] / "eigenvalue.csv", sep="\t", header=None).to_numpy(dtype=float).ravel()
    projections = None
    if all((d / "projections.csv").exists() for d in clients):
        projections = sum(pd.read_csv(d / "projections.csv", sep="\t", index_col=0).to_numpy(dtype=float)
                          for d in clients)
    return X, H, G, eigenvalues, projections


def load_plink2_pca(prefix):
    """Adapter for ``plink2 --pca`` output.

    ``prefix`` is the --out prefix (or the .eigenvec path). Returns the sample
    eigenvectors as a DataFrame indexed by IID (columns PC1..PCn) and the
    eigenvalues from .eigenval (None if that file is missing).
    """
    prefix = Path(prefix)
    if prefix.suffix == ".eigenvec":
        prefix = prefix.with_suffix("")
    vectors = load_plink_eigenvectors(Path(f"{prefix}.eigenvec"))
    vectors.index = vectors.index.astype(str)
    eigenval_file = Path(f"{prefix}.eigenval")
    values = np.loadtxt(eigenval_file, ndmin=1) if eigenval_file.exists() else None
    return vectors, values


# --------------------------------------------------------------------------- references
def centralised_svd(X, k, method):
    """Leading k singular triplets of X (features x samples), sorted descending."""
    if method == "svd":
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        return U[:, :k], s[:k], Vt[:k].T
    if method == "qr":
        Q, R = np.linalg.qr(X, mode="reduced")
        Ur, s, Vt = np.linalg.svd(R)
        return Q @ Ur[:, :k], s[:k], Vt[:k].T
    if method == "gram":
        w, W = np.linalg.eigh(X.T @ X)
        order = np.argsort(w)[::-1][:k]
        s = np.sqrt(np.clip(w[order], 0.0, None))
        V = W[:, order]
        return X @ V / s, s, V
    raise ValueError(f"Unknown reference method: {method}")


# --------------------------------------------------------------------------- checks
def check_eigenvalues(eigenvalues, sigma, k, n, rtol):
    if eigenvalues.size != k:
        return error(f"eigenvalue.csv: {eigenvalues.size} values for k={k}: {fmt(eigenvalues)}")
    rel = np.abs(eigenvalues[:n] - sigma[:n]) / sigma[:n]
    bad = np.where(rel > rtol)[0]
    if bad.size == 0:
        return ok(f"eigenvalue.csv: {k} values, match centralised sigma (max rel diff: {rel.max():.2e})")
    return error(f"eigenvalue.csv: {pcs(bad)} differ from centralised sigma (rtol={rtol})\n"
                 f"   federated  : {fmt(eigenvalues[:n])}\n   centralised: {fmt(sigma[:n])}\n"
                 f"   rel diff   : {fmt(rel, 2)}")


def check_norms(name, F, ortho_tol):
    passed = True
    norms = np.linalg.norm(F, axis=0)
    gram = F.T @ F
    off = np.abs(gram - np.diag(np.diag(gram))).max() if F.shape[1] > 1 else 0.0
    if np.abs(norms - 1.0).max() <= ortho_tol:
        passed &= ok(f"{name}: unit column norms (max |norm-1|: {np.abs(norms - 1.0).max():.2e})")
    else:
        passed &= error(f"{name}: column norms are not 1 (atol={ortho_tol}): {fmt(norms)}")
    if off <= ortho_tol:
        passed &= ok(f"{name}: orthogonal columns (max |off-diagonal of FtF|: {off:.2e})")
    else:
        passed &= error(f"{name}: columns not orthogonal (max |off-diagonal of FtF|: {off:.2e} vs atol={ortho_tol})")
    return passed


def check_agreement(name, F, C, cos_tol, against="centralised"):
    """Per-PC |cos| (columns normalised) and largest subspace angle between F and C."""
    Fn = F / np.linalg.norm(F, axis=0)
    Cn = C / np.linalg.norm(C, axis=0)
    cos = np.abs(np.sum(Fn * Cn, axis=0))
    angle = np.degrees(subspace_angles(Fn, Cn)).max()
    bad = np.where(1.0 - cos > cos_tol)[0]
    if bad.size == 0:
        passed = ok(f"{name}: matches {against} per PC (min |cos|: {cos.min():.6f})")
    else:
        passed = error(f"{name}: {pcs(bad)} differ from {against} (1-|cos| > {cos_tol})\n"
                       f"   |cos| per PC: {fmt(cos)}")
    print(f"   largest subspace angle to {against}: {angle:.3e} deg")
    return passed


def compare_to_reference(method, X, H, G, eigenvalues, k, n, args):
    print(f"\n=== Centralised reference: {method} ===")
    U, sigma, V = centralised_svd(X, k, method)
    passed = check_eigenvalues(eigenvalues, sigma, k, n, args.rtol)
    passed &= check_agreement("left_eigenvector.csv", H[:, :n], U[:, :n], args.cos_tol)
    passed &= check_agreement("right_eigenvector.csv (all clients)", G[:, :n], V[:, :n], args.cos_tol)
    return passed, V, sigma


def compare_to_plink(prefix, G, eigenvalues, references, n_features, n, args):
    print(f"\n=== PLINK 2: {prefix} ===")
    vectors, plink_values = load_plink2_pca(prefix)
    common = G.index.intersection(vectors.index)
    if len(common) != len(G.index):
        print(f"⚠️  {len(G.index) - len(common)} federated samples not in PLINK output; "
              f"comparing {len(common)} common samples")
    m = min(n, vectors.shape[1])
    plink = vectors.loc[common].to_numpy(dtype=float)[:, :m]
    rows = {"federated": (G.loc[common].to_numpy(dtype=float)[:, :m], eigenvalues)}
    for method, (V, sigma) in references.items():
        rows[f"centralised {method}"] = (pd.DataFrame(V, index=G.index).loc[common].to_numpy()[:, :m], sigma)

    passed = True
    for label, (vecs, sigma) in rows.items():
        result = check_agreement(f"{label} vs PLINK eigenvec", vecs, plink, args.plink_cos_tol, against="PLINK")
        if label == "federated":
            passed &= result
    if plink_values is not None and eigenvalues.size >= m:
        print(f"   PLINK eigenval (PC1-PC{m})       : {fmt(plink_values[:m])}")
        for label, (_, sigma) in rows.items():
            scaled = np.asarray(sigma[:m]) ** 2 / n_features
            rel = np.abs(scaled - plink_values[:m]) / plink_values[:m]
            print(f"   {label + ' sigma^2/M':32s}: {fmt(scaled)}   max rel diff {rel.max():.2e}")
    print("   (PLINK checks only gate on the federated result; centralised rows show "
          "how much of the difference comes from PLINK's own standardisation)")
    return passed


# --------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description="Compare federated PCA outputs against a centralised SVD "
                                                 "and optionally a PLINK 2 PCA.")
    parser.add_argument("output_dir", help="Federated output directory containing client_0, client_1, ...")
    parser.add_argument("--components", type=int, default=None,
                        help="Only check the first n PCs (default: all PCs in the output)")
    parser.add_argument("--reference", nargs="+", choices=REFERENCES, default=["svd", "qr"],
                        help="Centralised reference(s) to compare against (default: svd qr)")
    parser.add_argument("--plink", default=None,
                        help="plink2 --pca output prefix (or .eigenvec path) to compare against")
    parser.add_argument("--rtol", type=float, default=1e-3,
                        help="Relative tolerance for eigenvalues and projections (default: 1e-3)")
    parser.add_argument("--cos-tol", type=float, default=1e-3,
                        help="Max allowed 1-|cos| between federated and centralised PCs (default: 1e-3)")
    parser.add_argument("--ortho-tol", type=float, default=1e-6,
                        help="Max allowed deviation from unit norm / orthogonality (default: 1e-6)")
    parser.add_argument("--plink-cos-tol", type=float, default=1e-2,
                        help="Max allowed 1-|cos| between federated and PLINK PCs (default: 1e-2)")
    args = parser.parse_args()

    X, H, G, eigenvalues, projections = load_federated(args.output_dir)
    k = H.shape[1]
    n = min(args.components or k, k)
    print(f"{X.shape[0]} features x {X.shape[1]} samples, k={k}, checking PC1-PC{n}")
    if H.shape[0] != X.shape[0] or G.shape[0] != X.shape[1]:
        sys.exit(error(f"Shape mismatch: scaled data {X.shape}, left {H.shape}, right {G.shape}"))

    print("\n=== Federated output ===")
    Gm = G.to_numpy(dtype=float)
    passed = check_norms("left_eigenvector.csv", H[:, :n], args.ortho_tol)
    passed &= check_norms("right_eigenvector.csv (all clients)", Gm[:, :n], args.ortho_tol)
    if projections is not None:
        # Each client writes X_s @ G_s (features x k); their sum must equal X @ G.
        expected = (X @ Gm)[:, :n]
        rel = np.linalg.norm(projections[:, :n] - expected) / np.linalg.norm(expected)
        if rel <= args.rtol:
            passed &= ok(f"projections.csv: sum over clients equals X @ G (rel diff: {rel:.2e})")
        else:
            passed &= error(f"projections.csv: sum over clients differs from X @ G (rel diff: {rel:.2e})")

    references = {}
    for method in args.reference:
        result, V, sigma = compare_to_reference(method, X, H, Gm, eigenvalues, k, n, args)
        passed &= result
        references[method] = (V, sigma)

    if args.plink:
        passed &= compare_to_plink(args.plink, G, eigenvalues, references, X.shape[0], n, args)

    print("\n🎉 Federated result matches the reference(s)" if passed
          else "\n❌ Federated result differs from the reference(s)")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
