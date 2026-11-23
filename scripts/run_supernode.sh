#!/bin/bash
# Generic runner for Flower SuperNode (Flower 1.36+) driven by config/deployments.toml profiles
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$SCRIPT_DIR/.venv/bin:$PATH"
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
export SVDS_RANDOM_STATE="${SVDS_RANDOM_STATE:-42}"

CONFIG_FILE="${DEPLOY_CONFIG:-$SCRIPT_DIR/config/deployments.toml}"
PROFILE="${DEPLOY_PROFILE:-}"
USE_LAN=false

# First pass: extract --config / --profile / --use-lan before applying profile defaults
ORIG_ARGS=("$@")
i=0
while [ $i -lt ${#ORIG_ARGS[@]} ]; do
  case "${ORIG_ARGS[$i]}" in
    --config)
      CONFIG_FILE="${ORIG_ARGS[$((i+1))]}"
      i=$((i+2))
      ;;
    --profile)
      PROFILE="${ORIG_ARGS[$((i+1))]}"
      i=$((i+2))
      ;;
    --use-lan)
      USE_LAN=true
      i=$((i+1))
      ;;
    *)
      i=$((i+1))
      ;;
  esac
done

PROFILE_CMD=(python3 "$SCRIPT_DIR/scripts/deployment_config.py" --config "$CONFIG_FILE" --shell)
[ -n "$PROFILE" ] && PROFILE_CMD+=(--profile "$PROFILE")
[ "$USE_LAN" = true ] && PROFILE_CMD+=(--use-lan)
eval "$("${PROFILE_CMD[@]}")"

SUPERLINK_ADDRESS="${SUPERLINK_ADDRESS:-$DEPLOY_FLEET_ADDRESS}"
PARTITION_ID="${PARTITION_ID:-0}"
DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/data}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/FedPCA/output_dir}"
DATA_FILE="${DATA_FILE:-}"
CLIENTAPP_HOST="${CLIENTAPP_HOST:-127.0.0.1}"
CLIENTAPP_PORT=""
ROOT_CERTIFICATES="${ROOT_CERTIFICATES:-$DEPLOY_ROOT_CERTIFICATES}"
FORCE_INSECURE="$DEPLOY_INSECURE"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config|--profile)
      shift 2
      ;;
    --use-lan)
      shift 1
      ;;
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

# Canonicalize relative paths to absolute paths so flwr-clientapp resolves them reliably
# regardless of the unpacked .fab working directory.
resolve_abs_path() {
  python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"
}

DATA_DIR="$(resolve_abs_path "$DATA_DIR")"
OUTPUT_DIR="$(resolve_abs_path "$OUTPUT_DIR")"
ROOT_CERTIFICATES="$(resolve_abs_path "$ROOT_CERTIFICATES")"
if [ -n "$DATA_FILE" ] && [ -e "$DATA_FILE" ]; then
  DATA_FILE="$(resolve_abs_path "$DATA_FILE")"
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
echo "  Profile:         ${DEPLOY_PROFILE} (${CONFIG_FILE})"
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
