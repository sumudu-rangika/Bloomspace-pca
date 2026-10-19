#!/usr/bin/env python3
"""Compare PCAs from PLINK 2.0, Flower FedPCA (log-transformed), and Flower FedPCA (linear).

This script aligns sample coordinates across all three methods, computes pairwise
Pearson correlations, R^2 values, and subspace canonical angles, and generates
comparative scatter plots and concordance bar charts across PCs 1-10.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import subspace_angles


def load_flower_dataset(dir_path: Path) -> pd.DataFrame:
    """Load and concatenate sample right eigenvectors for Flower clients.

    Parameters
    ----------
    dir_path : Path
        Directory containing client_0/ and client_1/ right_eigenvector.csv.

    Returns
    -------
    pd.DataFrame
        Concatenated sample eigenvectors indexed by sample ID.
    """
    c0 = dir_path / "client_0" / "right_eigenvector.csv"
    c1 = dir_path / "client_1" / "right_eigenvector.csv"
    if not c0.exists() or not c1.exists():
        raise FileNotFoundError(f"Missing client eigenvector CSVs in {dir_path}")

    df0 = pd.read_csv(c0, sep="\t", index_col=0)
    df1 = pd.read_csv(c1, sep="\t", index_col=0)
    combined = pd.concat([df0, df1], axis=0)
    col_mapping = {col: f"PC{i + 1}" for i, col in enumerate(combined.columns)}
    return combined.rename(columns=col_mapping)


def load_plink_dataset(eigenvec_path: Path) -> pd.DataFrame:
    """Load PLINK 2.0 eigenvectors file.

    Parameters
    ----------
    eigenvec_path : Path
        Path to .eigenvec file.

    Returns
    -------
    pd.DataFrame
        PLINK sample eigenvectors indexed by sample ID.
    """
    if not eigenvec_path.exists():
        raise FileNotFoundError(f"PLINK eigenvectors file not found: {eigenvec_path}")

    df = pd.read_csv(eigenvec_path, sep=r"\s+")
    id_col = (
        "#IID"
        if "#IID" in df.columns
        else ("IID" if "IID" in df.columns else df.columns[0])
    )
    df = df.set_index(id_col)
    pc_cols = [c for c in df.columns if c.startswith("PC")]
    return df[pc_cols]


def compute_pairwise_metrics(
    x: np.ndarray,
    y: np.ndarray,
) -> dict:
    """Compute Pearson r and R^2 between two vectors.

    Parameters
    ----------
    x : np.ndarray
        First coordinate vector.
    y : np.ndarray
        Second coordinate vector.

    Returns
    -------
    dict
        Dictionary with Pearson r, R^2, and two-tailed p-value.
    """
    r_val, p_val = stats.pearsonr(x, y)
    r2_val = r_val**2
    return {"r": r_val, "r2": r2_val, "p": p_val}


def generate_three_way_comparison(
    plink_df: pd.DataFrame,
    flwr_log_df: pd.DataFrame,
    flwr_lin_df: pd.DataFrame,
    num_pcs: int = 10,
) -> pd.DataFrame:
    """Align datasets and compute 3-way pairwise metrics and canonical angles.

    Parameters
    ----------
    plink_df : pd.DataFrame
        PLINK eigenvectors.
    flwr_log_df : pd.DataFrame
        Flower FedPCA log-transformed eigenvectors.
    flwr_lin_df : pd.DataFrame
        Flower FedPCA linear eigenvectors.
    num_pcs : int, optional
        Number of PCs to evaluate (default 10).

    Returns
    -------
    pd.DataFrame
        Summary table of 3-way comparison metrics and canonical angles.
    """
    common = (
        plink_df.index.intersection(flwr_log_df.index)
        .intersection(flwr_lin_df.index)
    )
    print(f"Matched {len(common)} samples across all three datasets.")

    plink_aligned = plink_df.loc[common]
    log_aligned = flwr_log_df.loc[common]
    lin_aligned = flwr_lin_df.loc[common]

    records = []
    for i in range(num_pcs):
        pc = f"PC{i + 1}"
        p_vec = plink_aligned[pc].to_numpy()
        log_vec = log_aligned[pc].to_numpy()
        lin_vec = lin_aligned[pc].to_numpy()

        m_plink_log = compute_pairwise_metrics(p_vec, log_vec)
        m_plink_lin = compute_pairwise_metrics(p_vec, lin_vec)
        m_lin_log = compute_pairwise_metrics(lin_vec, log_vec)

        records.append(
            {
                "PC": pc,
                "R2_PLINK_vs_Log": m_plink_log["r2"],
                "r_PLINK_vs_Log": m_plink_log["r"],
                "R2_PLINK_vs_Linear": m_plink_lin["r2"],
                "r_PLINK_vs_Linear": m_plink_lin["r"],
                "R2_Linear_vs_Log": m_lin_log["r2"],
                "r_Linear_vs_Log": m_lin_log["r"],
            }
        )

    summary_df = pd.DataFrame(records)

    # Subspace Principal Angles (Grassmannian distance)
    q_plk, _ = np.linalg.qr(plink_aligned.iloc[:, :num_pcs].to_numpy())
    q_log, _ = np.linalg.qr(log_aligned.iloc[:, :num_pcs].to_numpy())
    q_lin, _ = np.linalg.qr(lin_aligned.iloc[:, :num_pcs].to_numpy())

    # Calculate full spectrum of principal canonical angles (in degrees)
    angles_log_deg = np.rad2deg(subspace_angles(q_plk, q_log))
    angles_lin_deg = np.rad2deg(subspace_angles(q_plk, q_lin))
    angles_lin_log_deg = np.rad2deg(subspace_angles(q_lin, q_log))

    summary_df["Angle_PLINK_vs_Linear_deg"] = angles_lin_deg
    summary_df["Angle_PLINK_vs_Log_deg"] = angles_log_deg
    summary_df["Angle_Linear_vs_Log_deg"] = angles_lin_log_deg

    return summary_df


def plot_comparative_biplots(
    plink_df: pd.DataFrame,
    flwr_lin_df: pd.DataFrame,
    flwr_log_df: pd.DataFrame,
    output_path: Path,
    pop_metadata_path: Path | None = None,
) -> None:
    """Generate 2x3 comparison biplots of PC1 vs PC2 and PC3 vs PC4 across all 3 methods.

    Parameters
    ----------
    plink_df : pd.DataFrame
        PLINK sample eigenvectors.
    flwr_lin_df : pd.DataFrame
        Flower Linear sample eigenvectors.
    flwr_log_df : pd.DataFrame
        Flower Log-transformed sample eigenvectors.
    output_path : Path
        Destination path for biplot PNG.
    pop_metadata_path : Path, optional
        Path to TSV file with columns (sample_id, population, color).
    """
    common = (
        plink_df.index.intersection(flwr_log_df.index).intersection(flwr_lin_df.index)
    )
    p_df = plink_df.loc[common]
    lin_df = flwr_lin_df.loc[common].copy()
    log_df = flwr_log_df.loc[common].copy()

    # Load actual population metadata if available
    pop_map: dict[str, str] = {}
    color_map: dict[str, str] = {}
    if pop_metadata_path and pop_metadata_path.exists():
        meta_df = pd.read_csv(pop_metadata_path, sep="\t")
        for _, row in meta_df.iterrows():
            sid = str(row["sample_id"])
            pop = str(row["population"])
            col = str(row["color"])
            pop_map[sid] = pop
            color_map[pop] = col

    # Annotate samples with actual population
    sample_pops = [pop_map.get(str(s), "Unknown") for s in common]
    unique_pops = sorted(list(set(sample_pops)))
    pop_colors = {p: color_map.get(p, "#7f7f7f") for p in unique_pops}

    # Align signs with PLINK to ensure matching visual orientations
    for col in ["PC1", "PC2", "PC3", "PC4"]:
        r_lin, _ = stats.pearsonr(p_df[col], lin_df[col])
        if r_lin < 0:
            lin_df[col] *= -1
        r_log, _ = stats.pearsonr(p_df[col], log_df[col])
        if r_log < 0:
            log_df[col] *= -1

    fig, axes = plt.subplots(2, 3, figsize=(18, 12), dpi=200)

    def render_panel(ax, x_s: pd.Series, y_s: pd.Series, x_lbl: str, y_lbl: str, title: str):
        for pop in unique_pops:
            idx = [i for i, p in enumerate(sample_pops) if p == pop]
            ax.scatter(
                x_s.iloc[idx],
                y_s.iloc[idx],
                c=pop_colors[pop],
                label=f"{pop} (N={len(idx)})",
                s=48,
                alpha=0.88,
                edgecolors="white",
                linewidth=0.6,
            )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel(x_lbl, fontsize=11)
        ax.set_ylabel(y_lbl, fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.5)

    # Row 1: PC1 vs PC2
    r2_pc1 = stats.pearsonr(p_df["PC1"], lin_df["PC1"])[0] ** 2
    r2_pc2 = stats.pearsonr(p_df["PC2"], lin_df["PC2"])[0] ** 2
    r2_pc1_log = stats.pearsonr(p_df["PC1"], log_df["PC1"])[0] ** 2
    r2_pc2_log = stats.pearsonr(p_df["PC2"], log_df["PC2"])[0] ** 2

    render_panel(axes[0, 0], p_df["PC1"], p_df["PC2"], "PC1", "PC2", "PLINK 2.0 (Baseline)\nPC1 vs. PC2")
    render_panel(
        axes[0, 1],
        lin_df["PC1"],
        lin_df["PC2"],
        "PC1 (sign-aligned)",
        "PC2 (sign-aligned)",
        f"Flower FedPCA (Linear, n_iter=10)\nPC1 vs. PC2 ($R^2_1={r2_pc1:.4f}$, $R^2_2={r2_pc2:.4f}$)",
    )
    render_panel(
        axes[0, 2],
        log_df["PC1"],
        log_df["PC2"],
        "PC1 (sign-aligned)",
        "PC2 (sign-aligned)",
        f"Flower FedPCA (Log, n_iter=10)\nPC1 vs. PC2 ($R^2_1={r2_pc1_log:.4f}$, $R^2_2={r2_pc2_log:.4f}$)",
    )

    # Row 2: PC3 vs PC4
    r2_pc3 = stats.pearsonr(p_df["PC3"], lin_df["PC3"])[0] ** 2
    r2_pc4 = stats.pearsonr(p_df["PC4"], lin_df["PC4"])[0] ** 2
    r2_pc3_log = stats.pearsonr(p_df["PC3"], log_df["PC3"])[0] ** 2
    r2_pc4_log = stats.pearsonr(p_df["PC4"], log_df["PC4"])[0] ** 2

    render_panel(axes[1, 0], p_df["PC3"], p_df["PC4"], "PC3", "PC4", "PLINK 2.0 (Baseline)\nPC3 vs. PC4")
    render_panel(
        axes[1, 1],
        lin_df["PC3"],
        lin_df["PC4"],
        "PC3 (sign-aligned)",
        "PC4 (sign-aligned)",
        f"Flower FedPCA (Linear, n_iter=10)\nPC3 vs. PC4 ($R^2_3={r2_pc3:.4f}$, $R^2_4={r2_pc4:.4f}$)",
    )
    render_panel(
        axes[1, 2],
        log_df["PC3"],
        log_df["PC4"],
        "PC3 (sign-aligned)",
        "PC4 (sign-aligned)",
        f"Flower FedPCA (Log, n_iter=10)\nPC3 vs. PC4 ($R^2_3={r2_pc3_log:.4f}$, $R^2_4={r2_pc4_log:.4f}$)",
    )

    # Shared population legend
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(len(handles), 6),
        bbox_to_anchor=(0.5, 0.965),
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=12,
        title="Actual Populations (1000G / HGDP Panel)",
        title_fontsize=12,
    )

    plt.suptitle(
        "Comparative Biplots: PLINK 2.0 vs. Linear FedPCA vs. Log FedPCA",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Comparative biplots saved to: {output_path}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Compare PCAs from PLINK 2.0, Flower Log, and Flower Linear."
    )
    parser.add_argument(
        "--plink-eigenvec",
        type=Path,
        default=Path("data/plink_run/plink_pca.eigenvec"),
        help="Path to PLINK .eigenvec file.",
    )
    parser.add_argument(
        "--flower-log-dir",
        type=Path,
        default=Path("FedPCA/output_dir_log"),
        help="Directory with Flower log-transformed outputs.",
    )
    parser.add_argument(
        "--flower-linear-dir",
        type=Path,
        default=Path("FedPCA/output_dir_linear"),
        help="Directory with Flower linear outputs.",
    )
    parser.add_argument(
        "--population-metadata",
        type=Path,
        default=Path("data/sample_populations.tsv"),
        help="Path to TSV file with columns (sample_id, population, color).",
    )
    parser.add_argument(
        "--output-biplots",
        type=Path,
        default=Path("plots/pca_biplots_plink_vs_linear_vs_log.png"),
        help="Destination path for comparison biplots PNG.",
    )
    parser.add_argument(
        "--num-pcs",
        type=int,
        default=10,
        help="Number of PCs to evaluate.",
    )
    return parser.parse_args()


def main() -> None:
    """Main execution function."""
    args = parse_args()

    plink_df = load_plink_dataset(args.plink_eigenvec)
    flwr_log_df = load_flower_dataset(args.flower_log_dir)
    flwr_lin_df = load_flower_dataset(args.flower_linear_dir)

    summary_df = generate_three_way_comparison(
        plink_df=plink_df,
        flwr_log_df=flwr_log_df,
        flwr_lin_df=flwr_lin_df,
        num_pcs=args.num_pcs,
    )

    plot_comparative_biplots(
        plink_df=plink_df,
        flwr_lin_df=flwr_lin_df,
        flwr_log_df=flwr_log_df,
        output_path=args.output_biplots,
        pop_metadata_path=args.population_metadata,
    )

    print("\n=== Three-Way PCA Comparison Summary Table ===")
    print(
        summary_df.to_string(
            index=False,
            formatters={
                "R2_PLINK_vs_Log": "{:.4f}".format,
                "r_PLINK_vs_Log": "{:+.4f}".format,
                "R2_PLINK_vs_Linear": "{:.4f}".format,
                "r_PLINK_vs_Linear": "{:+.4f}".format,
                "R2_Linear_vs_Log": "{:.4f}".format,
                "r_Linear_vs_Log": "{:+.4f}".format,
                "Angle_PLINK_vs_Linear_deg": "{:.2f}°".format,
                "Angle_PLINK_vs_Log_deg": "{:.2f}°".format,
                "Angle_Linear_vs_Log_deg": "{:.2f}°".format,
            },
        )
    )


if __name__ == "__main__":
    main()
