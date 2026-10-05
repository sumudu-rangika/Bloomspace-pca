#!/bin/bash
set -e

# Note: Changing env variables requires killing (restarting):  pkill -f flower
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
export FLWR_LOG_LEVEL=DEBUG
export SVDS_RANDOM_STATE=42

flwr run . --stream

echo -e "\n=== Verifying results ==="
fail=0
for exp in data/expected_output/*/*; do
    rel="${exp#data/expected_output/}"
    act="FedPCA/output_dir/${rel/_\///}"
    [ -f "$act" ] || act="FedPCA/output_dir/$rel"

    if cmp -s "$exp" "$act"; then
        echo "✅ MATCH: $rel"
    else
        echo "❌ DIFF:  $rel"
        fail=1
    fi
done

[ $fail -eq 0 ] && echo "🎉 All outputs match!" || exit 1
