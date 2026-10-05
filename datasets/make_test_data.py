#!/usr/bin/env python
"""Sample a subset of identical features and columns across cohorts."""

from pathlib import Path
import numpy as np
import pandas as pd

DATASETS = Path(__file__).parent
INPUT_DIR = DATASETS / "WP6/T6.1/TGP_testdata"
OUTPUT_DIR = DATASETS / "test_data"
N_FEATURES = 500  # Number of features (rows) to sample
N_SAMPLES = 10    # Number of first columns (samples) to keep per cohort; None for all
SEED = 42


def main():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory does not exist: {INPUT_DIR}")

    files = sorted(INPUT_DIR.glob("testData_*transposed.tsv*"))
    if not files:
        raise FileNotFoundError(f"No testData_*transposed files found in {INPUT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    features = pd.read_csv(files[0], sep="\t", index_col=0).index
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(len(features), size=N_FEATURES, replace=False)
    features = features[np.sort(chosen)]

    print(f"Sampling {len(features)} features across {len(files)} files...")
    for f in files:
        df = pd.read_csv(f, sep="\t", index_col=0).loc[features]
        if N_SAMPLES:
            df = df.iloc[:, :N_SAMPLES]

        out_name = f.name if f.name.endswith(".gz") else f"{f.name}.gz"
        out_path = OUTPUT_DIR / out_name
        df.to_csv(out_path, sep="\t", compression="gzip")
        print(f"  {f.name} -> {out_name} {df.shape}")

    # make output dir that should house the correct results
    (OUTPUT_DIR / "expected_output").mkdir(exist_ok=True)


if __name__ == "__main__":
    main()
