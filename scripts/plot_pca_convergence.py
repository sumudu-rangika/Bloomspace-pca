#!/usr/bin/env python3
"""Plot convergence of individual PC angles and subspace principal angles.

Generates a 2x2 multi-panel figure comparing k=10 vs. k=20 across power
iterations (n_iter = 1 to 50) against PLINK 2.0.
"""

from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles


def load_datasets(c1_path: Path, c2_path: Path, plink_path: Path, max_k: int = 20):
    """Load client genotype matrices and aligned PLINK eigenvectors.

    Parameters
    ----------
    c1_path : Path
        Path to client 1 transposed TSV matrix.
    c2_path : Path
        Path to client 2 transposed TSV matrix.
    plink_path : Path
        Path to PLINK 2.0 .eigenvec file.
    max_k : int, optional
        Maximum number of PLINK eigenvectors to load (default is 20).

    Returns
    -------
    tuple of (np.ndarray, np.ndarray, np.ndarray)
        Standardized matrices and aligned PLINK eigenvectors (samples x max_k).
    """
    df1 = pd.read_csv(c1_path, sep="\t", index_col=0)
    df2 = pd.read_csv(c2_path, sep="\t", index_col=0)
    X1 = df1.values.astype(np.float64)
    X2 = df2.values.astype(np.float64)
    combined_samples = list(df1.columns) + list(df2.columns)

    plink_df = pd.read_csv(plink_path, sep=r"\s+")
    id_col = "#IID" if "#IID" in plink_df.columns else plink_df.columns[0]
    plink_aligned = plink_df.set_index(id_col).loc[combined_samples]
    pc_cols = [f"PC{i}" for i in range(1, max_k + 1)]
    plink_pcs = plink_aligned[pc_cols].values.astype(np.float64)

    return X1, X2, plink_pcs


def simulate_fedpca_history(
    X1: np.ndarray,
    X2: np.ndarray,
    k: int,
    max_iter: int = 50,
    seed: int = 42,
):
    """Run forward power iterations once up to max_iter and store H history.

    Parameters
    ----------
    X1 : np.ndarray
        Features x samples matrix for client 1.
    X2 : np.ndarray
        Features x samples matrix for client 2.
    k : int
        Number of principal components.
    max_iter : int, optional
        Maximum power iteration count (default is 50).
    seed : int, optional
        Random seed for initial H matrix (default is 42).

    Returns
    -------
    tuple
        Standardized matrices S1, S2, total sample count, and list of H matrices.
    """
    n_samples = X1.shape[1] + X2.shape[1]
    n_features = X1.shape[0]

    # Global standardization (mean centering and unit variance)
    mean = (np.sum(X1, axis=1) + np.sum(X2, axis=1)) / n_samples
    sum_sq1 = np.sum((X1 - mean[:, None]) ** 2, axis=1)
    sum_sq2 = np.sum((X2 - mean[:, None]) ** 2, axis=1)
    var = (sum_sq1 + sum_sq2) / (n_samples - 1)
    std = np.sqrt(var)
    std[std == 0] = 1.0

    S1 = (X1 - mean[:, None]) / std[:, None]
    S2 = (X2 - mean[:, None]) / std[:, None]

    np.random.seed(seed)
    H_global = np.random.randn(n_features, k).astype(np.float64)
    H_history = []

    for rnd in range(max_iter):
        iter_cnt = rnd + 1
        if 2 <= iter_cnt <= max_iter + 1:
            H_history.append(H_global)
        H1 = np.dot(S1, np.dot(S1.T, H_global))
        H2 = np.dot(S2, np.dot(S2.T, H_global))
        H_global, _ = np.linalg.qr(H1 + H2, mode="reduced")

    H_history.append(H_global)
    return S1, S2, n_samples, H_history


def compute_checkpoint_pcs(
    S1: np.ndarray,
    S2: np.ndarray,
    n_samples: int,
    H_history: list,
    n_iter: int,
    k: int,
):
    """Compute sample eigenvectors at a specific iteration checkpoint.

    Parameters
    ----------
    S1 : np.ndarray
        Standardized client 1 matrix.
    S2 : np.ndarray
        Standardized client 2 matrix.
    n_samples : int
        Combined sample count.
    H_history : list of np.ndarray
        Saved H matrices from power iterations.
    n_iter : int
        Iteration count to evaluate.
    k : int
        Number of components.

    Returns
    -------
    np.ndarray
        Concatenated sample eigenvectors G (samples x k).
    """
    h_slice = H_history[:n_iter]
    H_stack = np.concatenate(h_slice, axis=1)
    tempo_k = H_stack.shape[1] - 1

    # Tall-and-skinny exact SVD via Gram matrix for speed and memory bounds
    K = np.dot(H_stack.T, H_stack)
    vals, V = np.linalg.eigh(K)
    idx = np.argsort(vals)[::-1][:tempo_k]
    s = np.sqrt(np.maximum(vals[idx], 1e-12))
    H_svd = np.dot(H_stack, V[:, idx] / s).T

    red1 = np.dot(H_svd, S1)
    red2 = np.dot(H_svd, S2)
    global_cov = (np.dot(red1, red1.T) + np.dot(red2, red2.T)) / (n_samples - 1)

    cov_vals, u_svd = np.linalg.eigh(global_cov)
    cov_idx = np.argsort(cov_vals)[::-1]
    u_svd = u_svd[:, cov_idx]

    G1 = np.dot(red1.T, u_svd)[:, :k]
    G2 = np.dot(red2.T, u_svd)[:, :k]
    G = np.vstack([G1, G2])

    # Federated Gram-Schmidt deflation with squared-norm division
    curr_k = G.shape[1]
    all_global_norms = [np.linalg.norm(G[:, 0])]
    for cv in range(1, curr_k):
        all_global_norms.append(np.linalg.norm(G[:, cv - 1]))
        for cvi in range(cv):
            denom = all_global_norms[cvi] ** 2
            conorm = np.dot(G[:, cvi], G[:, cv]) / (denom if denom > 0 else 1e-12)
            G[:, cv] -= G[:, cvi] * conorm

    all_global_norms.append(np.linalg.norm(G[:, curr_k - 1]))
    for col in range(curr_k):
        denom_col = all_global_norms[col]
        G[:, col] /= denom_col if denom_col > 0 else 1.0

    return G


def compute_alignment_metrics(G: np.ndarray, plink_pcs: np.ndarray, k: int):
    """Compute individual PC angles and sorted subspace principal angles.

    Parameters
    ----------
    G : np.ndarray
        FedPCA eigenvectors (samples x k).
    plink_pcs : np.ndarray
        PLINK eigenvectors (samples x k).
    k : int
        Number of components evaluated.

    Returns
    -------
    tuple of (np.ndarray, np.ndarray)
        Individual PC angles (degrees) and subspace principal angles (degrees).
    """
    individual_angles = []
    for i in range(k):
        if i < G.shape[1] and i < plink_pcs.shape[1]:
            norm_g = np.linalg.norm(G[:, i])
            norm_p = np.linalg.norm(plink_pcs[:, i])
            denom = norm_g * norm_p
            if denom > 0:
                dot = np.abs(np.dot(G[:, i], plink_pcs[:, i])) / denom
                angle = np.rad2deg(np.arccos(np.clip(dot, -1.0, 1.0)))
            else:
                angle = 90.0
        else:
            angle = 90.0
        individual_angles.append(angle)

    # Subspace principal angles (sorted ascending: theta_1 closest, theta_k max)
    eval_dim = min(G.shape[1], plink_pcs.shape[1], k)
    q_plk, _ = np.linalg.qr(plink_pcs[:, :eval_dim])
    q_fed, _ = np.linalg.qr(G[:, :eval_dim])
    raw_subspace = np.rad2deg(subspace_angles(q_plk, q_fed))
    sorted_subspace = np.sort(raw_subspace)

    if len(sorted_subspace) < k:
        sorted_subspace = np.pad(
            sorted_subspace,
            (0, k - len(sorted_subspace)),
            constant_values=90.0,
        )

    return np.array(individual_angles), sorted_subspace


def main():
    """Execute convergence pipeline for k=10 and k=20 up to n_iter=50."""
    c1_path = Path("data/client_1/testData_1transposed.tsv")
    c2_path = Path("data/client_2/testData_2transposed.tsv")
    plink_path = Path("data/plink_run/plink_pca.eigenvec")
    output_dir = Path("plots")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "pca_convergence_angles.png"

    print("Loading datasets...")
    X1, X2, plink_all_pcs = load_datasets(c1_path, c2_path, plink_path, max_k=20)

    iteration_counts = [1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50]
    print(f"Evaluating iteration grid: {iteration_counts}")

    results = {}

    for k in [10, 20]:
        print(f"\n==========================================")
        print(f"Simulating FedPCA for k = {k} (up to 50 iterations)...")
        print(f"==========================================")
        S1, S2, n_samples, H_history = simulate_fedpca_history(
            X1, X2, k=k, max_iter=50, seed=42
        )
        plink_k = plink_all_pcs[:, :k]

        k_indiv_list = []
        k_subspace_list = []

        for n_it in iteration_counts:
            G = compute_checkpoint_pcs(
                S1, S2, n_samples, H_history, n_iter=n_it, k=k
            )
            indiv, sub = compute_alignment_metrics(G, plink_k, k=k)
            k_indiv_list.append(indiv)
            k_subspace_list.append(sub)

        results[k] = {
            "individual": np.array(k_indiv_list),
            "subspace": np.array(k_subspace_list),
        }

    # Print summary tables
    for k in [10, 20]:
        print(f"\n--- Subspace Principal Angles (k={k}, degrees) ---")
        headers = ["n_iter", "θ_1 (min)"]
        if k == 10:
            headers += [f"θ_{i}" for i in range(2, 10)] + ["θ_10 (max)"]
        else:
            headers += ["θ_2", "θ_5", "θ_10", "θ_15", "θ_20 (max)"]
        print("\t".join(headers))

        for idx, n_it in enumerate(iteration_counts):
            sub = results[k]["subspace"][idx]
            if k == 10:
                vals = [f"{v:.2f}°" for v in sub]
            else:
                vals = [
                    f"{sub[0]:.2f}°",
                    f"{sub[1]:.2f}°",
                    f"{sub[4]:.2f}°",
                    f"{sub[9]:.2f}°",
                    f"{sub[14]:.2f}°",
                    f"{sub[19]:.2f}°",
                ]
            print(f"{n_it}\t" + "\t".join(vals))

    # Generate publication-grade 2x2 multiplot
    print("\nGenerating 2x2 convergence figure...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=300, sharey=True)

    # Palette
    cmap_10 = plt.cm.tab10(np.linspace(0, 1, 10))
    cmap_20 = plt.cm.turbo(np.linspace(0.05, 0.95, 20))

    # Panel A: k = 10 Individual PC Angles
    ax_a = axes[0, 0]
    for i in range(10):
        lw = 2.2 if i < 4 else 1.2
        ax_a.plot(
            iteration_counts,
            results[10]["individual"][:, i],
            marker="o" if i < 4 else ".",
            color=cmap_10[i],
            lw=lw,
            markersize=5,
            label=f"PC{i+1}",
        )
    ax_a.set_title("A. k=10: Individual PC Angles vs PLINK", fontsize=12, fontweight="bold")
    ax_a.set_ylabel("Angle to PLINK (°)", fontsize=11)
    ax_a.set_ylim(-2, 92)
    ax_a.grid(True, linestyle=":", alpha=0.6)
    ax_a.legend(ncol=5, loc="upper right", fontsize=8.5, frameon=True)

    # Panel B: k = 10 Subspace Principal Angles
    ax_b = axes[0, 1]
    for i in range(10):
        lbl = (
            r"$\theta_1\ (min)$"
            if i == 0
            else (r"$\theta_{10}\ (max)$" if i == 9 else rf"$\theta_{{{i+1}}}$")
        )
        lw = 2.2 if (i == 0 or i == 9) else 1.2
        ax_b.plot(
            iteration_counts,
            results[10]["subspace"][:, i],
            marker="s" if (i == 0 or i == 9) else ".",
            color=cmap_10[i],
            lw=lw,
            markersize=5,
            label=lbl,
        )
    ax_b.set_title("B. k=10: Subspace Principal Angles vs PLINK", fontsize=12, fontweight="bold")
    ax_b.set_ylim(-2, 92)
    ax_b.grid(True, linestyle=":", alpha=0.6)
    ax_b.legend(ncol=5, loc="upper right", fontsize=8.5, frameon=True)

    # Panel C: k = 20 Individual PC Angles
    ax_c = axes[1, 0]
    for i in range(20):
        # Emphasize leading PCs (PC1-PC4 solid, others dashed/thin)
        is_leading = i < 4
        lw = 2.2 if is_leading else 1.0
        ls = "-" if is_leading else "--"
        ax_c.plot(
            iteration_counts,
            results[20]["individual"][:, i],
            marker="o" if is_leading else "",
            linestyle=ls,
            color=cmap_20[i],
            lw=lw,
            markersize=4,
            label=f"PC{i+1}" if (i < 4 or i % 3 == 0 or i == 19) else None,
        )
    ax_c.set_title("C. k=20: Individual PC Angles vs PLINK", fontsize=12, fontweight="bold")
    ax_c.set_xlabel("Power Iterations (n_iter)", fontsize=11)
    ax_c.set_ylabel("Angle to PLINK (°)", fontsize=11)
    ax_c.set_ylim(-2, 92)
    ax_c.grid(True, linestyle=":", alpha=0.6)
    ax_c.legend(ncol=4, loc="upper right", fontsize=8.5, frameon=True)

    # Panel D: k = 20 Subspace Principal Angles
    ax_d = axes[1, 1]
    for i in range(20):
        is_key = i in [0, 1, 3, 9, 14, 19]
        lbl = (
            r"$\theta_1\ (min)$"
            if i == 0
            else (r"$\theta_{20}\ (max)$" if i == 19 else rf"$\theta_{{{i+1}}}$")
        )
        lw = 2.2 if (i == 0 or i == 19) else 1.0
        ls = "-" if is_key else ":"
        ax_d.plot(
            iteration_counts,
            results[20]["subspace"][:, i],
            marker="s" if (i == 0 or i == 19) else "",
            linestyle=ls,
            color=cmap_20[i],
            lw=lw,
            markersize=4,
            label=lbl if is_key else None,
        )
    ax_d.set_title("D. k=20: Subspace Principal Angles vs PLINK", fontsize=12, fontweight="bold")
    ax_d.set_xlabel("Power Iterations (n_iter)", fontsize=11)
    ax_d.set_ylim(-2, 92)
    ax_d.grid(True, linestyle=":", alpha=0.6)
    ax_d.legend(ncol=3, loc="upper right", fontsize=8.5, frameon=True)

    plt.suptitle("FedPCA Subspace Convergence vs. PLINK 2.0", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Convergence figure saved to: {output_path}")

    # Copy to artifact directory
    artifact_dir = Path("/home/hugo/.gemini/antigravity-cli/brain/7cbf516f-a602-4c67-94b4-988eac1f8cc6")
    if artifact_dir.exists():
        shutil.copy(output_path, artifact_dir / "pca_convergence_angles.png")
        print(f"Copied figure to artifact directory: {artifact_dir / 'pca_convergence_angles.png'}")


if __name__ == "__main__":
    main()
