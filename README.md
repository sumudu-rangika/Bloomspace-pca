# Bloomspace-pca / Flower-FedSVD

Experimental federated PCA/SVD workflow implemented with Flower. The current
code has been tested with Python 3.12 and Flower 1.36 using four simulated
clients.

## What the workflow does

1. Waits for the configured number of clients and validates that all clients
   have identical feature identifiers in identical order.
2. Calculates missing-aware global feature means and sample variances.
3. Mean-centres and variance-scales each local genotype matrix, removing
   globally constant or invalid features.
4. Runs federated subspace/power iterations.
5. Builds and eigendecomposes the aggregated reduced covariance matrix.
6. Applies distributed Gram-Schmidt orthonormalisation.
7. Uses a final Rayleigh-Ritz step to obtain consistent singular triplets.
8. Saves global loadings and singular values, plus local right singular vectors
   and local PC scores.

Sample-level PC scores remain at their originating client unless
`share-pc-scores=true` is explicitly configured.

## Installation

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## Test-data setup

The generator expects the four source datasets under
`datasets/WP6/T6.1/TGP_testdata`. The directory can be a symbolic link:

```bash
mkdir -p datasets/WP6/T6.1
ln -s "/path/to/TGP_testdata" datasets/WP6/T6.1/TGP_testdata
```

Generate the lightweight dataset used by the regression test:

```bash
python datasets/make_test_data.py
```

This creates four files in `datasets/test_data`, with 500 features and 10
samples per client by default. A manually maintained `expected_output`
directory is not required: the test validates the mathematical identities and
compares the plain and securely aggregated runs directly.

## Run the regression test

With the virtual environment active:

```bash
bash test.sh
```

The test:

- detects the four test clients;
- runs the workflow once with `secagg-mode="off"`;
- runs it again with `secagg-mode="basic"`;
- limits local simulation to one ClientApp worker to reduce peak memory;
- verifies preprocessing, dimensions, orthonormality, SVD residuals, singular
  values, explained variance and local PC scores;
- compares both federated results with a centralized SVD of the small test
  matrix;
- verifies numerical equivalence between the plain and basic-secure runs; and
- verifies that pooled sample-level scores were not written.

The output directory is printed at the start and end of the test. To retain
results at a chosen location:

```bash
TEST_OUTPUT_ROOT=/path/to/test_run bash test.sh
```

Other useful overrides include `DATA_DIR`, `EXPECTED_CLIENTS`,
`NUM_COMPONENTS`, `N_ITER` and `RANDOM_SEED`.

## Manual four-client run

For a memory-constrained laptop, process one simulated client at a time:

```bash
flwr run . --stream \
  --run-config 'data-dir="./datasets/test_data"' \
  --run-config 'output-dir="./FedPCA/output_dir"' \
  --run-config 'expected-clients=4' \
  --run-config 'num-components=3' \
  --run-config 'n-iter=10' \
  --run-config 'secagg-mode="basic"' \
  --run-config 'share-pc-scores=false' \
  --run-config 'pc-score-tolerance=1e-10' \
  --run-config 'g-orthonormality-tolerance=1e-8' \
  --run-config 'svd-residual-tolerance=1e-3' \
  --federation-config='num-supernodes=4 client-resources-num-cpus=1 init-args-num-cpus=1'
```

## Output files

Each client writes to `<output-dir>/client_<partition-id>/`.

| File | Scope | Description |
|---|---|---|
| `scaled_data.csv` | Local | Standardized local feature-by-sample matrix |
| `means_file.csv` | Global copy | Federated feature means |
| `stds_file.csv` | Global copy | Federated feature standard deviations |
| `left_eigenvector.csv` | Global copy | Feature loadings, \(H\) |
| `right_eigenvector.csv` | Local | Local block of right singular vectors, \(G_s\) |
| `eigenvalue.csv` | Global copy | Singular values (legacy filename) |
| `singular_values.csv` | Global copy | Labelled singular-value table |
| `pc_scores.csv` | Local | Local PC scores, \(G_s\Sigma\) |
| `explained_variance.csv` | Global copy | Singular values, covariance eigenvalues and explained-variance ratios |
| `pooled_pc_scores.csv` | Optional shared output | Written only when score sharing is explicitly enabled |

`projections.csv` is retained as a backward-compatible copy of
`pc_scores.csv`.

## Secure-aggregation status

`secagg-mode="basic"` is a development prototype. It uses pairwise
Diffie-Hellman masks and fixed-point quantization so that the server reconstructs
aggregated sums rather than the individual arrays used in those aggregation
steps. It is **not** Flower SecAgg+ and currently has no client-dropout recovery.
All configured clients must participate successfully. It should not yet be
described or deployed as production-grade secure aggregation.

`secagg-mode="off"` performs ordinary summation and is intended for numerical
testing only.

## Current limitations

- All clients must expose the same features in the same order.
- All configured clients are required in every stage; dropout is fatal.
- The randomized basis history can require substantial memory for full genomic
  matrices. Full-size GoE testing should therefore be performed in the HPC
  environment with explicit memory and concurrency settings.
- The included centralized comparison is appropriate only for the lightweight
  test dataset, not for private or full-scale federated inputs.
