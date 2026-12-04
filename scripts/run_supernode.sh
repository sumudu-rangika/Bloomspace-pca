#!/bin/bash
# Start Flower SuperNode (Flower 1.36+) using settings from a TOML deployment config.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$SCRIPT_DIR/.venv/bin:$PATH"
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
export SVDS_RANDOM_STATE="${SVDS_RANDOM_STATE:-42}"

CONFIG_FILE="${DEPLOY_CONFIG:-$SCRIPT_DIR/config/local.toml}"

# First pass: extract --config before applying config defaults
ORIG_ARGS=("$@")
i=0
while [ $i -lt ${#ORIG_ARGS[@]} ]; do
  case "${ORIG_ARGS[$i]}" in
    --config)
      CONFIG_FILE="${ORIG_ARGS[$((i+1))]}"
      i=$((i+2))
      ;;
    *)
      i=$((i+1))
      ;;
  esac
done

eval "$(python3 "$SCRIPT_DIR/scripts/deployment_config.py" --config "$CONFIG_FILE" --shell)"

SUPERLINK_ADDRESS="${SUPERLINK_ADDRESS:-$DEPLOY_SUPERLINK_ADDRESS}"
PARTITION_ID="${PARTITION_ID:-0}"
DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/data}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/FedPCA/output_dir}"
DATA_FILE="${DATA_FILE:-}"
CLIENTAPP_HOST="${CLIENTAPP_HOST:-127.0.0.1}"
CLIENTAPP_PORT=""
ROOT_CERTIFICATES="${ROOT_CERTIFICATES:-$DEPLOY_ROOT_CERTIFICATES}"
USE_TLS="$DEPLOY_USE_TLS"

DRY_RUN=false
DRY_RUN_JSON=false
DRY_RUN_ALLOW_OFFLINE=false
DRY_RUN_TIMEOUT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      shift 2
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
    --tls)
      USE_TLS=true
      shift 1
      ;;
    --no-tls|--insecure)
      USE_TLS=false
      shift 1
      ;;
    --dry-run)
      DRY_RUN=true
      shift 1
      ;;
    --json)
      DRY_RUN_JSON=true
      shift 1
      ;;
    --allow-superlink-offline)
      DRY_RUN_ALLOW_OFFLINE=true
      shift 1
      ;;
    --timeout)
      DRY_RUN_TIMEOUT="$2"
      shift 2
      ;;
    *)
      break
      ;;
  esac
done

if [ -z "$CLIENTAPP_PORT" ]; then
  CLIENTAPP_PORT=$((9094 + PARTITION_ID))
fi

# Resolve relative paths to absolute paths so flwr-clientapp finds files regardless of working directory.
resolve_abs_path() {
  python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"
}

DATA_DIR="$(resolve_abs_path "$DATA_DIR")"
OUTPUT_DIR="$(resolve_abs_path "$OUTPUT_DIR")"
[ -n "$ROOT_CERTIFICATES" ] && ROOT_CERTIFICATES="$(resolve_abs_path "$ROOT_CERTIFICATES")"
if [ -n "$DATA_FILE" ] && [ -e "$DATA_FILE" ]; then
  DATA_FILE="$(resolve_abs_path "$DATA_FILE")"
fi

if [ "$DRY_RUN" = true ]; then
  PY_BIN="$SCRIPT_DIR/.venv/bin/python"
  [ -x "$PY_BIN" ] || PY_BIN="python3"
  PREFLIGHT_ARGS=(
    "$PY_BIN" "$SCRIPT_DIR/scripts/preflight.py"
    --role client
    --config "$DEPLOY_CONFIG_FILE"
    --superlink "$SUPERLINK_ADDRESS"
    --partition-id "$PARTITION_ID"
    --data-dir "$DATA_DIR"
    --output-dir "$OUTPUT_DIR"
    --host "$CLIENTAPP_HOST"
    --port "$CLIENTAPP_PORT"
  )
  [ -n "$DATA_FILE" ] && PREFLIGHT_ARGS+=(--data-file "$DATA_FILE")
  [ -n "$ROOT_CERTIFICATES" ] && PREFLIGHT_ARGS+=(--root-certificates "$ROOT_CERTIFICATES")
  if [ "$USE_TLS" = true ]; then
    PREFLIGHT_ARGS+=(--tls)
  else
    PREFLIGHT_ARGS+=(--no-tls)
  fi
  [ "$DRY_RUN_JSON" = true ] && PREFLIGHT_ARGS+=(--json)
  [ "$DRY_RUN_ALLOW_OFFLINE" = true ] && PREFLIGHT_ARGS+=(--allow-superlink-offline)
  [ -n "$DRY_RUN_TIMEOUT" ] && PREFLIGHT_ARGS+=(--timeout "$DRY_RUN_TIMEOUT")
  exec "${PREFLIGHT_ARGS[@]}"
fi

if [ "$USE_TLS" = true ]; then
  if [ ! -f "$ROOT_CERTIFICATES" ]; then
    echo "ERROR: TLS is enabled (use_tls = true) in ${DEPLOY_CONFIG_FILE}, but Root CA certificate was not found:" >&2
    echo "  - $ROOT_CERTIFICATES" >&2
    echo "Copy the central server CA certificate to that path, pass \`--root-certificates <PATH>\`, or set \`use_tls = false\` for local-only testing." >&2
    exit 1
  fi
  SECURITY_OPTS=("--root-certificates" "$ROOT_CERTIFICATES")
  SEC_STATUS="SECURE (TLS 1.3 Enabled with $ROOT_CERTIFICATES)"
else
  SECURITY_OPTS=("--insecure")
  SEC_STATUS="INSECURE (TLS DISABLED — plaintext)"
  echo "=============================================" >&2
  echo "WARNING: TLS IS DISABLED (PLAINTEXT MODE)!" >&2
  echo "All traffic between this client and SuperLink is UNENCRYPTED." >&2
  echo "Use ONLY for local testing — set \`use_tls = true\` for distributed deployments." >&2
  echo "=============================================" >&2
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
echo "  Config:          ${DEPLOY_CONFIG_FILE}"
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
