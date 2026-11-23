# Numerical integration onto main 00e0017

This series ports numerical fixes and the opt-in block-Krylov experiment onto
the supplied main snapshot. It does not replace the repository tree.
Existing benchmark scripts, datasets, fixtures, dependencies, log-transform
configuration, and client-state/partition safeguards are retained.

## Ordered review groups

1. Missing-aware global means, empirical sample-standard-deviation scaling,
   constant-feature handling. Optional log2(x+1) remains supported; invalid
   finite log inputs <= -1 fail explicitly. Genotype regression uses log=false.
2. Distributed column-by-column Gram-Schmidt normalization.
3. Correct local scores and variance tables, Rayleigh-Ritz finalization,
   configured numerical seeds and residual checks. Scores are local by default.
   Reduced dimension == k no longer silently decrements k.
4. Optional reorthogonalized block-Krylov, projection helpers, and inter-client
   basis agreement checks. The default remains experimental-block-krylov=false.
   False uses history svds with width-1, not the former retain-all experiment.
5. Reject nonfinite/clipped secure inputs. No diagnostic rounding override.
   quantize.py is unchanged; cryptographic randomness is not seeded.
6. Integration instructions, single-case runner, and chunked diagnostic tool.

These are dependent changes, not six independent patches to main. In particular
the solver patch assumes the earlier numerical changes. Create stacked PRs or
merge the prerequisite groups first. Do not claim the final solver commit can
be cherry-picked alone. The original experimental branch remains unchanged.

## Evidence and limitations

The original experimental commit 3d5c9b1 was tested on 216072 features, 526
samples and four clients. At k=10 and 20 iterations:

| Seed | Plain relative left residual | Basic-secure relative left residual |
| --- | --- | --- |
| 42 | 1.7001073e-6 | 1.7001073e-6 |
| 43 | 6.3993433e-6 | 6.3993433e-6 |

The maximum G subspace angles against the centralized saved-data reference
were approximately 0.00279 degrees (42) and 0.01136 degrees (43).
Ten iterations were not sufficient in the tested k=10 case.

Those full-data results are evidence for the ORIGINAL experiment. This newly
integrated tree still needs laptop Flower smoke tests and full-data regression.
Offline tests exercise actual numerical method bodies using AST extraction
without importing Flower services. They are not a substitute for service tests.
The build environment has NumPy 2.3.5 / SciPy 1.17.0 and no Flower installed;
the tested laptop environment has different versions.

Exact basis hashes fail closed on disagreement. Same-laptop success does not
guarantee identical bases on heterogeneous numerical libraries, especially for
degenerate singular subspaces. A shared server-built projection is future work.
Krylov rank breakdown raises an error; adaptive stopping/restarts are not added.
History memory grows with features times retained width; no HPC scaling claim.
Security, malicious clients and dropout handling are not certified by these tests.

## Laptop checks after application

Activate /home/olga/Bloomspace-pca/.venv, then in the NEW integration worktree:

```bash
python -m compileall -q FedPCA tests scripts/validate_results_chunked.py
python -m unittest discover -s tests -p test_numerical_integration.py -v
python -m unittest discover -s tests -p test_rank_basis.py -v
python -m unittest discover -s tests -p test_block_krylov.py -v
python -m unittest discover -s tests -p test_aggregation_guards.py -v
python -c 'from FedPCA.client_app import app; from FedPCA.server_app import app; print("Imports: OK")'
```

The pre-existing tests/test_pca_comparison.py and benchmark fixtures are
preserved but were not supplied as source files in this review archive.
Run their normal upstream test command separately; they are not included in
the claim that the added offline tests passed.

## Staged simulations (one at a time)

Do not use the old test.sh for the new output schema: it expects pooled output
by default. It is intentionally left untouched to avoid overwriting upstream
benchmark tooling. The new script creates unique output directories.

```bash
MODE=off KRYLOV=false bash scripts/run_integration_case.sh
MODE=off KRYLOV=true bash scripts/run_integration_case.sh
MODE=basic KRYLOV=true bash scripts/run_integration_case.sh
```

Inspect each result before starting the next. If Flower remains pending with
no worker, inspect the run and runtime first. Never delete state.db or blindly
kill all Flower processes. This patch does not fix the SuperLink SQLite issue.

After smoke tests, specify the full-data directory explicitly and run:

```bash
DATA_DIR="/absolute/path/to/full/datasets" MODE=off K=10 N_ITER=20 SEED=42 bash scripts/run_integration_case.sh
DATA_DIR="/absolute/path/to/full/datasets" MODE=basic K=10 N_ITER=20 SEED=42 bash scripts/run_integration_case.sh
```

Then compare the two printed output directories:

```bash
python -u scripts/validate_results_chunked.py --plain-dir "/actual/plain/output" --secure-dir "/actual/basic/output" --expected-clients 4 --components 10 --chunk-rows 1024
```

The validator reads saved matrices in chunks, but constructs an N-by-N Gram
matrix: suited to this 526-sample reference, not arbitrarily large cohorts.
Exit zero means diagnostics completed, not automatic numerical equivalence.
It neither validates raw-input preprocessing nor proves security. Its reported
last central/central angles are NOT direct federated plain/secure angles.
Rows imputed to the global mean need not have unit sample variance when
variance was estimated from observed values only.

Do not push/merge or mark an integration PR ready until the new-tree regression
has passed. Do not commit sample-level output files or genotype matrices.
