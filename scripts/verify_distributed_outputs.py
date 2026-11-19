#!/usr/bin/env python
"""Verify consensus across distributed Flower FedPCA client outputs."""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def compare_arrays(a: np.ndarray, b: np.ndarray, label: str, tol: float = 1e-4) -> bool:
    """Compare two arrays allowing for sign flips on orthogonal columns."""
    if a.shape != b.shape:
        print(f"❌ {label}: Shape mismatch {a.shape} vs {b.shape}")
        return False

    if a.ndim == 1:
        diff = np.max(np.abs(a - b))
        if diff > tol:
            print(f"❌ {label}: Max abs difference = {diff:.6e} > {tol}")
            return False
        print(f"✅ {label}: Match (max diff = {diff:.6e})")
        return True

    # 2D columns (e.g. eigenvectors): account for +/- column sign ambiguity
    max_col_diffs = []
    for col in range(a.shape[1]):
        col_a = a[:, col]
        col_b = b[:, col]
        diff_direct = np.max(np.abs(col_a - col_b))
        diff_invert = np.max(np.abs(col_a + col_b))
        min_diff = min(diff_direct, diff_invert)
        max_col_diffs.append(min_diff)

    worst_diff = max(max_col_diffs)
    if worst_diff > tol:
        print(f"❌ {label}: Column max diff = {worst_diff:.6e} > {tol}")
        return False

    print(f"✅ {label}: Match across {a.shape[1]} components (max diff = {worst_diff:.6e})")
    return True


def load_numeric_matrix(filepath: Path) -> np.ndarray:
    """Load a FedPCA CSV/TSV output file into a float64 numpy array, stripping optional headers/indices."""
    with filepath.open("r", encoding="utf-8") as handle:
        first_line = handle.readline().rstrip("\n")

    sep = "\t" if "\t" in first_line else ","
    if first_line.startswith(sep) or first_line.startswith(f'""{sep}'):
        df = pd.read_csv(filepath, sep=sep, header=0, index_col=0)
    else:
        df_preview = pd.read_csv(filepath, sep=sep, header=None, index_col=None, nrows=5)
        col0_is_numeric = pd.api.types.is_numeric_dtype(df_preview.iloc[:, 0])
        row0_is_numeric = True
        for val in df_preview.iloc[0].dropna():
            try:
                float(val)
            except (ValueError, TypeError):
                row0_is_numeric = False
                break
        df = pd.read_csv(
            filepath,
            sep=sep,
            header=None if row0_is_numeric else 0,
            index_col=None if col0_is_numeric else 0,
        )

    return df.to_numpy(dtype=float)


def main() -> None:
    """Parse CLI arguments and compare shared FedPCA output matrices between two client directories."""
    parser = argparse.ArgumentParser(description="Compare FedPCA outputs between client directories.")
    parser.add_argument("dir_a", type=Path, help="Path to first client output directory.")
    parser.add_argument("dir_b", type=Path, help="Path to second client output directory.")
    parser.add_argument("--tolerance", type=float, default=1e-4, help="Numerical tolerance for float comparison.")
    args = parser.parse_args()

    if not args.dir_a.exists():
        print(f"Error: Directory {args.dir_a} does not exist", file=sys.stderr)
        sys.exit(1)
    if not args.dir_b.exists():
        print(f"Error: Directory {args.dir_b} does not exist", file=sys.stderr)
        sys.exit(1)

    shared_files = [
        "eigenvalue.csv",
        "left_eigenvector.csv",
        "means_file.csv",
        "stds_file.csv",
    ]

    all_passed = True
    compared_files = 0
    print(f"Comparing shared outputs between:\n  A: {args.dir_a}\n  B: {args.dir_b}\n")

    for fname in shared_files:
        file_a = args.dir_a / fname
        file_b = args.dir_b / fname

        if not file_a.exists() or not file_b.exists():
            print(f"❌ Missing required output file {fname} in one or both directories.")
            all_passed = False
            continue

        compared_files += 1
        passed = compare_arrays(
            load_numeric_matrix(file_a),
            load_numeric_matrix(file_b),
            label=fname,
            tol=args.tolerance,
        )
        if not passed:
            all_passed = False

    if all_passed and compared_files == len(shared_files):
        print("\n🎉 Consensus verified! Shared global matrices match across sites.")
        sys.exit(0)
    else:
        print("\n❌ Verification failed: missing outputs or divergence detected between client directories.")
        sys.exit(1)


if __name__ == "__main__":
    main()
