#!/usr/bin/env python3
"""Validate Bloomspace-pca outputs and compare plain and basic-secure runs."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles


FLOAT_EPSILON = np.finfo(np.float64).eps


def require(condition: bool, message: str) -> None:
    """Raise a readable validation error when a condition is false."""
    if not condition:
        raise AssertionError(message)


def relative_error(observed: np.ndarray, expected: np.ndarray) -> float:
    """Return a norm-wise relative error with a safe zero denominator."""
    denominator = max(float(np.linalg.norm(expected)), FLOAT_EPSILON)
    return float(np.linalg.norm(observed - expected) / denominator)


def maximum_subspace_angle(left: np.ndarray, right: np.ndarray) -> float:
    """Return the largest principal angle in degrees."""
    angles = np.degrees(subspace_angles(left, right))
    return float(np.max(angles, initial=0.0))


def read_indexed(path: Path) -> pd.DataFrame:
    """Read a tab-separated matrix whose first column contains row IDs."""
    require(path.is_file(), f"Missing required output: {path}")
    frame = pd.read_csv(path, sep="\t", index_col=0)
    frame.index = frame.index.astype(str)
    return frame


def read_unlabelled(path: Path) -> np.ndarray:
    """Read a tab-separated numeric matrix without a header or index."""
    require(path.is_file(), f"Missing required output: {path}")
    return pd.read_csv(path, sep="\t", header=None).to_numpy(dtype=float)


@dataclass
class RunOutputs:
    """Matrices and metadata reconstructed from all client output folders."""

    root: Path
    client_a: list[np.ndarray]
    client_g: list[np.ndarray]
    client_scores: list[np.ndarray]
    h: np.ndarray
    g: np.ndarray
    scores: np.ndarray
    a: np.ndarray
    singular_values: np.ndarray
    variance: pd.DataFrame
    feature_ids: pd.Index
    sample_ids: pd.Index
    h_client_difference: float
    singular_client_difference: float
    variance_client_difference: float


def load_run(root: Path, expected_clients: int, components: int) -> RunOutputs:
    """Load and structurally validate one federated run."""
    require(root.is_dir(), f"Run directory does not exist: {root}")

    h_frames: list[pd.DataFrame] = []
    g_frames: list[pd.DataFrame] = []
    score_frames: list[pd.DataFrame] = []
    client_a: list[np.ndarray] = []
    singular_values: list[np.ndarray] = []
    variance_tables: list[pd.DataFrame] = []

    for client_id in range(expected_clients):
        directory = root / f"client_{client_id}"
        require(directory.is_dir(), f"Missing client directory: {directory}")

        h_frame = read_indexed(directory / "left_eigenvector.csv")
        g_frame = read_indexed(directory / "right_eigenvector.csv")
        score_frame = read_indexed(directory / "pc_scores.csv")
        compatibility_scores = read_indexed(directory / "projections.csv")
        a_local = read_unlabelled(directory / "scaled_data.csv")
        singular = read_unlabelled(directory / "eigenvalue.csv").reshape(-1)

        singular_table_path = directory / "singular_values.csv"
        require(
            singular_table_path.is_file(),
            f"Missing required output: {singular_table_path}",
        )
        singular_table = pd.read_csv(singular_table_path, sep="\t")

        variance_path = directory / "explained_variance.csv"
        require(variance_path.is_file(), f"Missing required output: {variance_path}")
        variance = pd.read_csv(variance_path, sep="\t")

        require(h_frame.shape[1] == components, f"Unexpected H shape: {h_frame.shape}")
        require(g_frame.shape[1] == components, f"Unexpected G shape: {g_frame.shape}")
        require(
            score_frame.shape == g_frame.shape,
            f"G/score shape mismatch at client {client_id}: "
            f"{g_frame.shape} vs {score_frame.shape}",
        )
        require(
            a_local.shape == (h_frame.shape[0], g_frame.shape[0]),
            f"A shape is incompatible with H and G at client {client_id}: "
            f"A={a_local.shape}, H={h_frame.shape}, G={g_frame.shape}",
        )
        require(
            h_frame.index.is_unique,
            f"Duplicate feature IDs at client {client_id}",
        )
        require(
            g_frame.index.is_unique,
            f"Duplicate sample IDs at client {client_id}",
        )
        require(
            g_frame.index.equals(score_frame.index),
            f"G and PC-score sample IDs differ at client {client_id}",
        )
        require(
            score_frame.index.equals(compatibility_scores.index)
            and np.allclose(
                score_frame.to_numpy(dtype=float),
                compatibility_scores.to_numpy(dtype=float),
                rtol=0.0,
                atol=0.0,
            ),
            f"projections.csv is not an exact PC-score copy at client {client_id}",
        )
        require(
            singular.size == components,
            f"Expected {components} singular values at client {client_id}",
        )
        require(
            singular_table["singular_value"].to_numpy(dtype=float).shape
            == singular.shape
            and np.allclose(
                singular_table["singular_value"].to_numpy(dtype=float),
                singular,
                rtol=1e-12,
                atol=1e-12,
            ),
            f"Labelled singular values disagree at client {client_id}",
        )

        for private_filename in (
            "pooled_pc_scores.csv",
            "projections.csv.all",
        ):
            require(
                not (directory / private_filename).exists(),
                f"Unexpected pooled score output: {directory / private_filename}",
            )

        h_frames.append(h_frame)
        g_frames.append(g_frame)
        score_frames.append(score_frame)
        client_a.append(a_local)
        singular_values.append(singular)
        variance_tables.append(variance)

    reference_features = h_frames[0].index
    for client_id, h_frame in enumerate(h_frames[1:], start=1):
        require(
            reference_features.equals(h_frame.index),
            f"Feature IDs differ at client {client_id}",
        )

    all_sample_ids = pd.Index(
        np.concatenate([frame.index.to_numpy() for frame in g_frames])
    )
    require(all_sample_ids.is_unique, "Sample IDs are duplicated across clients")

    h_reference = h_frames[0].to_numpy(dtype=float)
    singular_reference = singular_values[0]
    variance_columns = [
        "singular_value",
        "covariance_eigenvalue",
        "explained_variance_ratio",
        "cumulative_explained_variance_ratio",
    ]
    variance_reference = variance_tables[0]

    require(
        all(column in variance_reference for column in variance_columns),
        "explained_variance.csv does not contain all required columns",
    )

    h_client_difference = max(
        float(np.max(np.abs(frame.to_numpy(dtype=float) - h_reference)))
        for frame in h_frames
    )
    singular_client_difference = max(
        float(np.max(np.abs(values - singular_reference)))
        for values in singular_values
    )
    variance_client_difference = max(
        float(
            np.max(
                np.abs(
                    frame[variance_columns].to_numpy(dtype=float)
                    - variance_reference[variance_columns].to_numpy(dtype=float)
                )
            )
        )
        for frame in variance_tables
    )

    return RunOutputs(
        root=root,
        client_a=client_a,
        client_g=[frame.to_numpy(dtype=float) for frame in g_frames],
        client_scores=[frame.to_numpy(dtype=float) for frame in score_frames],
        h=h_reference,
        g=np.vstack([frame.to_numpy(dtype=float) for frame in g_frames]),
        scores=np.vstack(
            [frame.to_numpy(dtype=float) for frame in score_frames]
        ),
        a=np.hstack(client_a),
        singular_values=singular_reference,
        variance=variance_reference,
        feature_ids=reference_features,
        sample_ids=all_sample_ids,
        h_client_difference=h_client_difference,
        singular_client_difference=singular_client_difference,
        variance_client_difference=variance_client_difference,
    )


def validate_run(
    label: str,
    run: RunOutputs,
    orthonormality_tolerance: float,
    score_tolerance: float,
    svd_residual_tolerance: float,
    central_singular_tolerance: float,
    central_angle_tolerance: float,
) -> None:
    """Validate preprocessing, singular triplets and centralized agreement."""
    features, samples = run.a.shape
    components = run.singular_values.size

    require(np.isfinite(run.a).all(), f"{label}: non-finite standardized data")
    require(np.isfinite(run.h).all(), f"{label}: non-finite H values")
    require(np.isfinite(run.g).all(), f"{label}: non-finite G values")
    require(np.isfinite(run.scores).all(), f"{label}: non-finite PC scores")
    require(
        run.h.shape == (features, components),
        f"{label}: incompatible H dimensions {run.h.shape}",
    )
    require(
        run.g.shape == (samples, components),
        f"{label}: incompatible G dimensions {run.g.shape}",
    )

    global_mean_error = float(np.max(np.abs(np.mean(run.a, axis=1))))
    global_variance_error = float(
        np.max(np.abs(np.var(run.a, axis=1, ddof=1) - 1.0))
    )
    h_orthonormality = float(
        np.linalg.norm(run.h.T @ run.h - np.eye(components))
    )
    g_orthonormality = float(
        np.linalg.norm(run.g.T @ run.g - np.eye(components))
    )

    sigma = run.singular_values.reshape(1, -1)
    left_target = run.h * sigma
    right_target = run.g * sigma
    left_residual = relative_error(run.a @ run.g, left_target)
    right_residual = relative_error(run.a.T @ run.h, right_target)
    score_error = relative_error(run.scores, right_target)

    total_sum_squares = float(np.sum(run.a**2))
    expected_covariance = run.singular_values**2 / (samples - 1)
    expected_ratio = run.singular_values**2 / total_sum_squares
    expected_cumulative = np.cumsum(expected_ratio)

    variance_error = max(
        float(
            np.max(
                np.abs(
                    run.variance["singular_value"].to_numpy(dtype=float)
                    - run.singular_values
                )
            )
        ),
        float(
            np.max(
                np.abs(
                    run.variance["covariance_eigenvalue"].to_numpy(dtype=float)
                    - expected_covariance
                )
            )
        ),
        float(
            np.max(
                np.abs(
                    run.variance["explained_variance_ratio"].to_numpy(dtype=float)
                    - expected_ratio
                )
            )
        ),
        float(
            np.max(
                np.abs(
                    run.variance[
                        "cumulative_explained_variance_ratio"
                    ].to_numpy(dtype=float)
                    - expected_cumulative
                )
            )
        ),
    )

    central_h, central_s, central_vt = np.linalg.svd(run.a, full_matrices=False)
    central_h = central_h[:, :components]
    central_s = central_s[:components]
    central_g = central_vt[:components, :].T

    central_singular_error = float(
        np.max(
            np.abs(run.singular_values - central_s)
            / np.maximum(np.abs(central_s), FLOAT_EPSILON)
        )
    )
    central_h_angle = maximum_subspace_angle(run.h, central_h)
    central_g_angle = maximum_subspace_angle(run.g, central_g)

    print(f"\n{label.upper()} RUN")
    print(
        f"  A/H/G/scores: {run.a.shape} / {run.h.shape} / "
        f"{run.g.shape} / {run.scores.shape}"
    )
    print(f"  maximum global mean:               {global_mean_error:.6e}")
    print(f"  maximum global variance error:     {global_variance_error:.6e}")
    print(f"  H orthonormality error:             {h_orthonormality:.6e}")
    print(f"  G orthonormality error:             {g_orthonormality:.6e}")
    print(f"  A G = H Sigma residual:             {left_residual:.6e}")
    print(f"  A.T H = G Sigma residual:           {right_residual:.6e}")
    print(f"  local PC-score identity error:      {score_error:.6e}")
    print(f"  maximum variance-table error:       {variance_error:.6e}")
    print(f"  centralized singular-value error:   {central_singular_error:.6e}")
    print(f"  centralized H angle (degrees):      {central_h_angle:.6e}")
    print(f"  centralized G angle (degrees):      {central_g_angle:.6e}")

    require(run.h_client_difference < 1e-12, f"{label}: H differs between clients")
    require(
        run.singular_client_difference < 1e-12,
        f"{label}: singular values differ between clients",
    )
    require(
        run.variance_client_difference < 1e-12,
        f"{label}: explained variance differs between clients",
    )
    require(global_mean_error < 1e-10, f"{label}: data are not globally centred")
    require(
        global_variance_error < 1e-10,
        f"{label}: data are not globally variance-scaled",
    )
    require(
        h_orthonormality < orthonormality_tolerance,
        f"{label}: H is not orthonormal",
    )
    require(
        g_orthonormality < orthonormality_tolerance,
        f"{label}: G is not orthonormal",
    )
    require(
        left_residual < svd_residual_tolerance,
        f"{label}: randomized SVD residual is too large",
    )
    require(
        right_residual < score_tolerance,
        f"{label}: right singular-vector identity failed",
    )
    require(score_error < score_tolerance, f"{label}: PC-score identity failed")
    require(variance_error < 1e-10, f"{label}: explained variance is incorrect")
    require(
        central_singular_error < central_singular_tolerance,
        f"{label}: singular values disagree with centralized SVD",
    )
    require(
        central_h_angle < central_angle_tolerance,
        f"{label}: H subspace disagrees with centralized SVD",
    )
    require(
        central_g_angle < central_angle_tolerance,
        f"{label}: G subspace disagrees with centralized SVD",
    )


def compare_runs(
    plain: RunOutputs,
    secure: RunOutputs,
    secure_relative_tolerance: float,
    secure_angle_tolerance: float,
) -> None:
    """Confirm numerical equivalence of plain and basic-secure aggregation."""
    require(
        plain.feature_ids.equals(secure.feature_ids),
        "Plain and secure runs contain different feature IDs",
    )
    require(
        plain.sample_ids.equals(secure.sample_ids),
        "Plain and secure runs contain different sample IDs",
    )
    require(plain.a.shape == secure.a.shape, "Plain and secure A shapes differ")

    signs = np.sign(np.diag(plain.h.T @ secure.h))
    signs[signs == 0.0] = 1.0

    standardized_error = relative_error(secure.a, plain.a)
    h_error = relative_error(secure.h * signs, plain.h)
    g_error = relative_error(secure.g * signs, plain.g)
    score_error = relative_error(secure.scores * signs, plain.scores)
    singular_error = float(
        np.max(
            np.abs(secure.singular_values - plain.singular_values)
            / np.maximum(np.abs(plain.singular_values), FLOAT_EPSILON)
        )
    )
    h_angle = maximum_subspace_angle(plain.h, secure.h)
    g_angle = maximum_subspace_angle(plain.g, secure.g)

    variance_columns = [
        "singular_value",
        "covariance_eigenvalue",
        "explained_variance_ratio",
        "cumulative_explained_variance_ratio",
    ]
    variance_error = float(
        np.max(
            np.abs(
                secure.variance[variance_columns].to_numpy(dtype=float)
                - plain.variance[variance_columns].to_numpy(dtype=float)
            )
        )
    )

    print("\nSECURE VERSUS PLAIN")
    print(f"  standardized-data relative error:  {standardized_error:.6e}")
    print(f"  H relative error after sign match: {h_error:.6e}")
    print(f"  G relative error after sign match: {g_error:.6e}")
    print(f"  PC-score relative error:           {score_error:.6e}")
    print(f"  singular-value relative error:     {singular_error:.6e}")
    print(f"  H subspace angle (degrees):        {h_angle:.6e}")
    print(f"  G subspace angle (degrees):        {g_angle:.6e}")
    print(f"  variance-table absolute error:     {variance_error:.6e}")

    require(
        standardized_error < 1e-8,
        "Secure preprocessing disagrees with plain preprocessing",
    )
    require(
        h_error < secure_relative_tolerance,
        "Secure H coordinates disagree with the plain run",
    )
    require(
        g_error < secure_relative_tolerance,
        "Secure G coordinates disagree with the plain run",
    )
    require(
        score_error < secure_relative_tolerance,
        "Secure PC scores disagree with the plain run",
    )
    require(
        singular_error < 1e-6,
        "Secure singular values disagree with the plain run",
    )
    require(
        h_angle < secure_angle_tolerance,
        "Secure H subspace disagrees with the plain run",
    )
    require(
        g_angle < secure_angle_tolerance,
        "Secure G subspace disagrees with the plain run",
    )
    require(
        variance_error < 1e-6,
        "Secure explained variance disagrees with the plain run",
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plain-dir", type=Path, required=True)
    parser.add_argument("--secure-dir", type=Path, required=True)
    parser.add_argument("--expected-clients", type=int, default=4)
    parser.add_argument("--components", type=int, default=3)
    parser.add_argument("--orthonormality-tolerance", type=float, default=1e-8)
    parser.add_argument("--score-tolerance", type=float, default=1e-10)
    parser.add_argument("--svd-residual-tolerance", type=float, default=1e-3)
    parser.add_argument("--central-singular-tolerance", type=float, default=1e-5)
    parser.add_argument("--central-angle-tolerance", type=float, default=0.2)
    parser.add_argument("--secure-relative-tolerance", type=float, default=1e-5)
    parser.add_argument("--secure-angle-tolerance", type=float, default=1e-2)
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    try:
        require(args.expected_clients >= 2, "At least two clients are required")
        require(args.components >= 1, "At least one component is required")

        plain = load_run(
            args.plain_dir,
            args.expected_clients,
            args.components,
        )
        secure = load_run(
            args.secure_dir,
            args.expected_clients,
            args.components,
        )

        validate_run(
            "plain",
            plain,
            args.orthonormality_tolerance,
            args.score_tolerance,
            args.svd_residual_tolerance,
            args.central_singular_tolerance,
            args.central_angle_tolerance,
        )
        validate_run(
            "basic-secure",
            secure,
            args.orthonormality_tolerance,
            args.score_tolerance,
            args.svd_residual_tolerance,
            args.central_singular_tolerance,
            args.central_angle_tolerance,
        )
        compare_runs(
            plain,
            secure,
            args.secure_relative_tolerance,
            args.secure_angle_tolerance,
        )
    except (AssertionError, KeyError, ValueError) as exc:
        print(f"\nVALIDATION FAILED: {exc}", file=sys.stderr)
        return 1

    print("\nPrivacy-safe output behavior: PASSED")
    print("BLOOMSPACE-PCA REGRESSION VALIDATION: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
