#!/usr/bin/env bash
set -euo pipefail

REPOSITORY_ROOT="$(
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
    pwd
)"
cd "$REPOSITORY_ROOT"

PYTHON="${PYTHON:-$REPOSITORY_ROOT/.venv/bin/python}"
FLOWER="${FLOWER:-$REPOSITORY_ROOT/.venv/bin/flwr}"
#DATA_DIR="${DATA_DIR:-$REPOSITORY_ROOT/datasets/test_data}"
DATA_DIR="${DATA_DIR:-/PROJECTS/GOE/TGP_HGDP}"
NUM_COMPONENTS="${NUM_COMPONENTS:-3}"
N_ITER="${N_ITER:-10}"
RANDOM_SEED="${RANDOM_SEED:-42}"

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: Python executable not found: $PYTHON" >&2
    echo "Activate the virtual environment or set PYTHON explicitly." >&2
    exit 1
fi

if [[ ! -x "$FLOWER" ]]; then
    echo "ERROR: Flower executable not found: $FLOWER" >&2
    echo "Install the project in .venv or set FLOWER explicitly." >&2
    exit 1
fi

if [[ ! -d "$DATA_DIR" ]]; then
    echo "ERROR: Test-data directory not found: $DATA_DIR" >&2
    echo "Run: python datasets/make_test_data.py" >&2
    exit 1
fi

mapfile -t DATA_FILES < <(
    find -L "$DATA_DIR" \
        -maxdepth 1 \
        -type f \
        -name 'testData_*transposed.tsv*' \
        -print |
        sort
)

if (( ${#DATA_FILES[@]} < 2 )); then
    echo "ERROR: Expected at least two client datasets in $DATA_DIR" >&2
    exit 1
fi

EXPECTED_CLIENTS="${EXPECTED_CLIENTS:-${#DATA_FILES[@]}}"
if (( EXPECTED_CLIENTS != ${#DATA_FILES[@]} )); then
    echo "ERROR: expected-clients=$EXPECTED_CLIENTS but found " \
         "${#DATA_FILES[@]} test datasets" >&2
    exit 1
fi

if [[ -n "${TEST_OUTPUT_ROOT:-}" ]]; then
    OUTPUT_ROOT="$TEST_OUTPUT_ROOT"
    mkdir -p "$OUTPUT_ROOT"
else
    #OUTPUT_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/bloomspace-pca-test.XXXXXX")"
    BASE_DIR="/WORKING_DIRECTORY/ssamarasinghe/Fed_PCA_testing/FedPCA_23102026_main/Bloomspace-pca"
    mkdir -p "$BASE_DIR"
    OUTPUT_ROOT="$(mktemp -d "$BASE_DIR/bloomspace-pca-test.XXXXXX")"
fi

PLAIN_OUTPUT="$OUTPUT_ROOT/plain"
SECURE_OUTPUT="$OUTPUT_ROOT/basic"

if [[ -e "$PLAIN_OUTPUT" || -e "$SECURE_OUTPUT" ]]; then
    echo "ERROR: Test output already exists under $OUTPUT_ROOT" >&2
    echo "Choose a new TEST_OUTPUT_ROOT to avoid mixing different runs." >&2
    exit 1
fi

mkdir -p "$PLAIN_OUTPUT" "$SECURE_OUTPUT"

#export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
export FLWR_LOG_LEVEL="${FLWR_LOG_LEVEL:-INFO}"
export SVDS_RANDOM_STATE="$RANDOM_SEED"

echo "Test datasets: ${#DATA_FILES[@]}"
echo "Test output:   $OUTPUT_ROOT"

run_simulation() {
    local mode="$1"
    local output_dir="$2"

    echo
    echo "=== Running secagg-mode=$mode ==="

    "$FLOWER" run . --stream \
        --run-config "data-dir=\"$DATA_DIR\"" \
        --run-config "output-dir=\"$output_dir\"" \
        --run-config "expected-clients=$EXPECTED_CLIENTS" \
        --run-config "num-components=$NUM_COMPONENTS" \
        --run-config "n-iter=$N_ITER" \
        --run-config "random-seed=$RANDOM_SEED" \
        --run-config "secagg-mode=\"$mode\"" \
        --run-config "share-pc-scores=false" \
        --run-config "pc-score-tolerance=1e-10" \
        --run-config "g-orthonormality-tolerance=1e-8" \
        --run-config "svd-residual-tolerance=1e-3" \
        --federation-config="num-supernodes=$EXPECTED_CLIENTS client-resources-num-cpus=1 init-args-num-cpus=1" \
        2>&1 | tee "$output_dir/run.log"

    if ! grep -q '^COMPLETED$' "$output_dir/run.log"; then
        echo "ERROR: secagg-mode=$mode did not reach COMPLETED" >&2
        exit 1
    fi
}

run_simulation "off" "$PLAIN_OUTPUT"
run_simulation "basic" "$SECURE_OUTPUT"

echo
echo "=== Validating outputs ==="

"$PYTHON" validate_results.py \
    --plain-dir "$PLAIN_OUTPUT" \
    --secure-dir "$SECURE_OUTPUT" \
    --expected-clients "$EXPECTED_CLIENTS" \
    --components "$NUM_COMPONENTS"

echo
echo "All Bloomspace-pca regression checks passed."
echo "Outputs retained in: $OUTPUT_ROOT"
