#!/usr/bin/env bash
# Run ONE case. Never stops services, overwrites outputs, or changes dependencies.
set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
PYTHON="${PYTHON:-/home/olga/Bloomspace-pca/.venv/bin/python}"
FLOWER="${FLOWER:-/home/olga/Bloomspace-pca/.venv/bin/flwr}"
DATA_DIR="${DATA_DIR:-/home/olga/Bloomspace-pca/datasets/test_data}"
MODE="${MODE:-off}"
K="${K:-3}"
N_ITER="${N_ITER:-10}"
SEED="${SEED:-42}"
KRYLOV="${KRYLOV:-true}"
LOG_TRANSFORM="${LOG_TRANSFORM:-false}"
RUNS_DIR="${RUNS_DIR:-/home/olga/bloomspace_runs}"
[[ "$MODE" == off || "$MODE" == basic ]] || { echo "Invalid MODE"; exit 1; }
[[ "$KRYLOV" == true || "$KRYLOV" == false ]] || { echo "Invalid KRYLOV"; exit 1; }
[[ "$LOG_TRANSFORM" == true || "$LOG_TRANSFORM" == false ]] || exit 1
for number in "$K" "$N_ITER" "$SEED"; do
    [[ "$number" =~ ^[0-9]+$ ]] || { echo "Expected nonnegative integer"; exit 1; }
done
(( K > 0 && N_ITER > 0 )) || exit 1
[[ -x "$PYTHON" && -x "$FLOWER" ]] || { echo "Python/Flower executable missing"; exit 1; }
export PATH="$(dirname "$FLOWER"):$PATH"
command -v flower-superlink >/dev/null || { echo "flower-superlink missing from PATH"; exit 1; }
[[ -z "$(git status --porcelain)" ]] || { echo "STOP: working tree is not clean"; exit 1; }
for client in 1 2 3 4; do
    [[ -r "$DATA_DIR/testData_${client}transposed.tsv.gz" ]] || {
        echo "Missing input for client $client"; exit 1;
    }
done
mkdir -p "$RUNS_DIR"
OUT="$(mktemp -d "$RUNS_DIR/integration_k${K}_i${N_ITER}_s${SEED}_${MODE}.XXXXXX")"
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
export SVDS_RANDOM_STATE="$SEED"
export FLWR_LOG_LEVEL=INFO
echo "Output directory: $OUT"
git show -s --format='%H %s' HEAD
"$PYTHON" -c 'import sys, numpy, scipy, flwr; print(sys.version); print("NumPy", numpy.__version__, "SciPy", scipy.__version__, "Flower", flwr.__version__)'
echo "k=$K iterations=$N_ITER seed=$SEED mode=$MODE krylov=$KRYLOV log_transform=$LOG_TRANSFORM"
# With set -e disabled around the pipeline we can report BOTH exit statuses.
set +e
"$FLOWER" run . --stream \
  --run-config "data-dir=\"$DATA_DIR\"" \
  --run-config "output-dir=\"$OUT\"" \
  --run-config "expected-clients=4" \
  --run-config "num-components=$K" \
  --run-config "n-iter=$N_ITER" \
  --run-config "random-seed=$SEED" \
  --run-config "log-transform=$LOG_TRANSFORM" \
  --run-config "experimental-block-krylov=$KRYLOV" \
  --run-config "secagg-mode=\"$MODE\"" \
  --run-config "share-pc-scores=false" \
  --run-config "pc-score-tolerance=1e-10" \
  --run-config "g-orthonormality-tolerance=1e-8" \
  --run-config "svd-residual-tolerance=1e-3" \
  --federation-config="num-supernodes=4 client-resources-num-cpus=1 init-args-num-cpus=1" \
  2>&1 | tee "$OUT/run.log"
RUN_STATUS=("${PIPESTATUS[@]}")
set -e
echo "Flower exit status: ${RUN_STATUS[0]}"
echo "Log-writing exit status: ${RUN_STATUS[1]}"
echo "Output directory: $OUT"
if (( RUN_STATUS[0] != 0 || RUN_STATUS[1] != 0 )); then
    echo "STOP: inspect this run's backend status before submitting another run."
    exit 1
fi
if ! grep -qx COMPLETED "$OUT/run.log"; then
    echo "STOP: COMPLETED is absent. Recover backend logs before deciding this run failed."
    exit 1
fi
echo "Simulation completed. Saved-output accuracy checks are a separate step."
