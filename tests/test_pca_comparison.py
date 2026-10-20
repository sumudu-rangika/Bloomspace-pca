"""Unit tests for PLINK and Flower FedPCA PC comparison pipeline."""

from pathlib import Path

from scripts.compare_and_plot_pcs import (
    calculate_metrics_and_plot,
    load_flower_eigenvectors,
    load_plink_eigenvectors,
)


FIXTURES_DIR = Path(__file__).parent / "fixtures"
LINEAR_DIR = FIXTURES_DIR / "linear" if (FIXTURES_DIR / "linear").exists() else Path("FedPCA/output_dir_linear")
LOG_DIR = FIXTURES_DIR / "log" if (FIXTURES_DIR / "log").exists() else Path("FedPCA/output_dir_log")


def _get_flower_eigenvector_paths():
    c0 = Path("FedPCA/output_dir/client_0/right_eigenvector.csv")
    c1 = Path("FedPCA/output_dir/client_1/right_eigenvector.csv")
    if c0.exists() and c1.exists():
        return c0, c1
    return LINEAR_DIR / "client_0/right_eigenvector.csv", LINEAR_DIR / "client_1/right_eigenvector.csv"


def test_flower_eigenvectors_loading():
    """Verify loading and concatenation of Flower sample right eigenvectors."""
    c0, c1 = _get_flower_eigenvector_paths()

    assert c0.exists(), f"Client 0 eigenvectors missing at {c0}"
    assert c1.exists(), f"Client 1 eigenvectors missing at {c1}"

    df = load_flower_eigenvectors(c0, c1)
    assert len(df) == 276, f"Expected 276 samples, got {len(df)}"
    assert df.shape[1] == 10, f"Expected 10 components, got {df.shape[1]}"
    assert "PC1" in df.columns
    assert "PC10" in df.columns


def test_plink_eigenvectors_loading():
    """Verify loading of PLINK 2.0 eigenvec output."""
    plink_file = Path("data/plink_run/plink_pca.eigenvec")
    assert plink_file.exists(), "PLINK eigenvec file missing"

    df = load_plink_eigenvectors(plink_file)
    assert len(df) == 276, f"Expected 276 samples, got {len(df)}"
    assert df.shape[1] == 20, f"Expected 20 components, got {df.shape[1]}"


def test_pca_concordance(tmp_path):
    """Verify high R^2 concordance on leading principal components (PC1, PC2, PC3)."""
    c0, c1 = _get_flower_eigenvector_paths()
    plink_file = Path("data/plink_run/plink_pca.eigenvec")

    flower_df = load_flower_eigenvectors(c0, c1)
    plink_df = load_plink_eigenvectors(plink_file)

    plot_file = tmp_path / "test_plot.png"
    metrics_df = calculate_metrics_and_plot(
        flower_df, plink_df, output_plot=plot_file, num_pcs=10
    )

    # Validate leading components exhibit high R^2
    r2_pc1 = metrics_df.loc[metrics_df["PC"] == "PC1", "R2"].values[0]
    r2_pc2 = metrics_df.loc[metrics_df["PC"] == "PC2", "R2"].values[0]
    r2_pc3 = metrics_df.loc[metrics_df["PC"] == "PC3", "R2"].values[0]

    assert r2_pc1 > 0.99, f"PC1 R2 expected > 0.99, got {r2_pc1}"
    assert r2_pc2 > 0.99, f"PC2 R2 expected > 0.99, got {r2_pc2}"
    assert r2_pc3 > 0.95, f"PC3 R2 expected > 0.95, got {r2_pc3}"
    assert plot_file.exists(), "Plot was not generated"


def test_subspace_angles_and_biplots(tmp_path):
    """Verify principal canonical angles calculation and biplot generation."""
    import numpy as np
    from scipy.linalg import subspace_angles

    from scripts.compare_three_way_pcas import (
        load_flower_dataset,
        load_plink_dataset,
        plot_comparative_biplots,
    )

    plink_df = load_plink_dataset(Path("data/plink_run/plink_pca.eigenvec"))
    lin_df = load_flower_dataset(LINEAR_DIR)
    log_df = load_flower_dataset(LOG_DIR)

    common = plink_df.index.intersection(lin_df.index).intersection(log_df.index)
    assert len(common) == 276

    q_plk, _ = np.linalg.qr(plink_df.loc[common].iloc[:, :10].to_numpy())
    q_lin, _ = np.linalg.qr(lin_df.loc[common].iloc[:, :10].to_numpy())

    angles = np.rad2deg(subspace_angles(q_plk, q_lin))
    assert len(angles) == 10
    # Canonical angles must be strictly bounded between 0 and 90 degrees
    assert np.all(angles >= 0.0)
    assert np.all(angles <= 90.0)
    # At n_iter=10, the closest canonical direction must be within 1.0 degree
    assert angles[-1] < 1.0, f"Closest canonical angle expected < 1.0 deg, got {angles[-1]}"

    biplot_file = tmp_path / "test_biplot.png"
    pop_meta_file = Path("data/sample_populations.tsv")
    assert pop_meta_file.exists(), "Population metadata file missing"

    plot_comparative_biplots(
        plink_df,
        lin_df,
        log_df,
        output_path=biplot_file,
        pop_metadata_path=pop_meta_file,
    )
    assert biplot_file.exists(), "Biplot image was not generated"

