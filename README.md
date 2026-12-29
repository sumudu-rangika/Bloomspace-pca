# Bloomspace-pca / Flower-FedSVD

Federated PCA workflow using Flower Federated Framework (Flower version 1.36.0+).

---

## Dataset Setup & Testing

### 1. Link WP6 Raw Data
The `datasets/` directory expects a symlink to the `WP6` repository containing `WP6/T6.1/TGP_testdata`:

```bash
ln -s /path/to/WP6 ./datasets/WP6
```

### 2. Generate Subsampled Test Data
Run the subsampling script to create a lightweight test dataset:

```bash
python datasets/make_test_data.py
```

This script:
- Subsamples features and samples across cohorts.
- Creates `datasets/test_data/`.
- Creates `datasets/test_data/expected_output/`.

### 3. Place Expected Output
Place the desired reference output files you want to match into:
```
datasets/test_data/expected_output/
```
*(Omit any ephemeral log files).*

### 4. Link Test Data for Execution
To use this test dataset with `test.sh`, create a symlink from `./data` to `./datasets/test_data`:

```bash
ln -s ./datasets/test_data ./data
```

### 5. Run Verification
Run the simulation and verify that outputs match:

```bash
./test.sh
```

### Local PCA outputs

Use the same app version at every site and a fresh output directory. With
standardized data `X_s` (SNPs × local samples), final global SNP loadings `H`
and local sample eigenvectors `G_s`, each client writes tab-separated files:

- `pc_scores.csv`: `X_s.T @ H`, one row per local sample in input order,
  columns PC1, PC2, … . The signs follow the saved `left_eigenvector.csv`.
- `projections.csv`: `X_s @ G_s`, one row per SNP. This is the existing
  contribution used by `compare_to_centralised.py`, not individual scores.

The existing aggregation of `X_s @ G_s` still uses the selected mode (`off`
or `basic`). After receiving `H`, clients acknowledge completion without
returning either output matrix. There is no longer a `projections.csv.all`
broadcast or file. Existing files are not removed; choose a different output
directory if an older run left that file behind.
