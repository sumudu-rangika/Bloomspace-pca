#!/bin/bash
set -e

# Note: Changing env variables requires killing (restarting):  pkill -f flower
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
export FLWR_LOG_LEVEL=DEBUG
export SVDS_RANDOM_STATE=42

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$SCRIPT_DIR/.venv/bin:$PATH"
DATA_DIR="${DATA_DIR:-./data}"
# DATA_DIR="${DATA_DIR:-./dataset/test_data}"
OUTPUT_DIR="${OUTPUT_DIR:-./FedPCA/output_dir}"
EXPECTED_DIR="$DATA_DIR/expected_output"

flwr run . --stream --run-config "data-dir=\"$DATA_DIR\"" --run-config "output-dir=\"$OUTPUT_DIR\""

SHARED_FILES=(
    means_file.csv
    stds_file.csv
    eigenvalue.csv
    left_eigenvector.csv
)

UNIQUE_FILES=(
    scaled_data.csv
    right_eigenvector.csv
    projections.csv
)

# Older expected_output fixtures have no pc_scores.csv.
for d in "$OUTPUT_DIR/client_0" "$OUTPUT_DIR/client_1"; do
    [[ -s "$d/pc_scores.csv" && ! -e "$d/projections.csv.all" ]] || {
        echo "Missing local PC scores or unexpected shared projections: $d"
        exit 1
    }
done

echo "=== 1. Shared Global Outputs ==="
for f in "${SHARED_FILES[@]}"; do
    cmp -s "$OUTPUT_DIR/client_0/$f" "$OUTPUT_DIR/client_1/$f" || { echo "❌ Client mismatch: $f"; exit 1; }
    if [ -d "$EXPECTED_DIR" ]; then
        .venv/bin/python compare_results.py "$EXPECTED_DIR/client_0/$f" "$OUTPUT_DIR/client_0/$f" --label "$f"
    fi
done

if [ -d "$EXPECTED_DIR" ]; then
    echo -e "\n=== 2. Unique Outputs ==="
    for f in "${UNIQUE_FILES[@]}"; do
        .venv/bin/python compare_results.py "$EXPECTED_DIR/client_0/$f" "$OUTPUT_DIR/client_0/$f" --label "$f [client_0]"
        .venv/bin/python compare_results.py "$EXPECTED_DIR/client_1/$f" "$OUTPUT_DIR/client_1/$f" --label "$f [client_1]"
    done
    echo -e "\n🎉 All outputs match!"
else
    echo -e "\nℹ️  No expected_output directory found at '$EXPECTED_DIR'; client consistency verified."
fi
