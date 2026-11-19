#!/bin/bash
# Generic runner for Flower SuperNode (Flower 1.36+) with automatic TLS / Insecure support
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$SCRIPT_DIR/.venv/bin:$PATH"
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
export SVDS_RANDOM_STATE="${SVDS_RANDOM_STATE:-42}"

SUPERLINK_ADDRESS="${SUPERLINK_ADDRESS:-127.0.0.1:9092}"
PARTITION_ID="${PARTITION_ID:-0}"
DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/data}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/FedPCA/output_dir}"
DATA_FILE="${DATA_FILE:-}"
CLIENTAPP_HOST="${CLIENTAPP_HOST:-127.0.0.1}"
CLIENTAPP_PORT=""

DEFAULT_CA="$SCRIPT_DIR/certificates/ca.crt"
if [ ! -f "$DEFAULT_CA" ] && [ -f "$SCRIPT_DIR/certificates/goe-ca.crt" ]; then
  DEFAULT_CA="$SCRIPT_DIR/certificates/goe-ca.crt"
fi
ROOT_CERTIFICATES="${ROOT_CERTIFICATES:-$DEFAULT_CA}"
FORCE_INSECURE=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --superlink)
      SUPERLINK_ADDRESS="$2"
      shift 2
      ;;
    --partition-id)
      PARTITION_ID="$2"
      shift 2
      ;;
    --data-dir)
      DATA_DIR="$2"
      shift 2
      ;;
    --data-file)
      DATA_FILE="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --host)
      CLIENTAPP_HOST="$2"
      shift 2
      ;;
    --port)
      CLIENTAPP_PORT="$2"
      shift 2
      ;;
    --root-certificates)
      ROOT_CERTIFICATES="$2"
      shift 2
      ;;
    --insecure)
      FORCE_INSECURE=true
      shift 1
      ;;
    *)
      break
      ;;
  esac
done

if [ -z "$CLIENTAPP_PORT" ]; then
  CLIENTAPP_PORT=$((9094 + PARTITION_ID))
fi

if [ "$FORCE_INSECURE" = true ] || [ ! -f "$ROOT_CERTIFICATES" ]; then
  SECURITY_OPTS=("--insecure")
  SEC_STATUS="INSECURE (TLS disabled)"
else
  SECURITY_OPTS=("--root-certificates" "$ROOT_CERTIFICATES")
  SEC_STATUS="SECURE (TLS Enabled with $ROOT_CERTIFICATES)"
fi

# Flower 1.36+ requires space-separated key=value pairs in --node-config
NODE_CONFIG="partition-id=${PARTITION_ID} data-dir=\"${DATA_DIR}\" output-dir=\"${OUTPUT_DIR}\""
if [ -n "$DATA_FILE" ]; then
  NODE_CONFIG="${NODE_CONFIG} data-file=\"${DATA_FILE}\""
fi

export FEDPCA_PARTITION_ID="${PARTITION_ID}"
export FEDPCA_DATA_DIR="${DATA_DIR}"
export FEDPCA_OUTPUT_DIR="${OUTPUT_DIR}"
if [ -n "$DATA_FILE" ]; then
  export FEDPCA_DATA_FILE="${DATA_FILE}"
fi

echo "============================================="
echo "Starting Flower SuperNode"
echo "  Status:          ${SEC_STATUS}"
echo "  SuperLink Fleet: ${SUPERLINK_ADDRESS}"
echo "  Runtime API:     ${CLIENTAPP_HOST}:${CLIENTAPP_PORT}"
echo "  Partition ID:    ${PARTITION_ID}"
echo "  Data Dir:        ${DATA_DIR}"
[ -n "$DATA_FILE" ] && echo "  Data File:       ${DATA_FILE}"
echo "  Base Output Dir: ${OUTPUT_DIR} (writes to client_${PARTITION_ID})"
echo "============================================="

mkdir -p "$OUTPUT_DIR"

exec flower-supernode \
  "${SECURITY_OPTS[@]}" \
  --superlink "${SUPERLINK_ADDRESS}" \
  --host "${CLIENTAPP_HOST}" \
  --port "${CLIENTAPP_PORT}" \
  --node-config "$NODE_CONFIG" \
  "$@"
