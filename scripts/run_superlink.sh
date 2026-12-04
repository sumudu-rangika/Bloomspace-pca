#!/bin/bash
# Start Flower SuperLink (Flower 1.36+) using settings from a TOML deployment config.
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

FLEET_HOST="${FLEET_HOST:-$DEPLOY_FLEET_BIND_HOST}"
FLEET_PORT="${FLEET_PORT:-$DEPLOY_FLEET_BIND_PORT}"
CONTROL_HOST="${CONTROL_HOST:-$DEPLOY_CONTROL_BIND_HOST}"
CONTROL_PORT="${CONTROL_PORT:-$DEPLOY_CONTROL_BIND_PORT}"

SSL_CERTFILE="${SSL_CERTFILE:-$DEPLOY_SERVER_CERTFILE}"
SSL_KEYFILE="${SSL_KEYFILE:-$DEPLOY_SERVER_KEYFILE}"
SSL_CA_CERTFILE="${SSL_CA_CERTFILE:-$DEPLOY_ROOT_CERTIFICATES}"
CLIENT_WAIT_TIMEOUT="${FEDPCA_CLIENT_WAIT_TIMEOUT:-0}"
USE_TLS="$DEPLOY_USE_TLS"
DRY_RUN=false
DRY_RUN_JSON=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      shift 2
      ;;
    --fleet-host)
      FLEET_HOST="$2"
      shift 2
      ;;
    --fleet-port)
      FLEET_PORT="$2"
      shift 2
      ;;
    --control-host|--exec-host|--host)
      CONTROL_HOST="$2"
      shift 2
      ;;
    --control-port|--exec-port|--port)
      CONTROL_PORT="$2"
      shift 2
      ;;
    --ssl-certfile)
      SSL_CERTFILE="$2"
      shift 2
      ;;
    --ssl-keyfile)
      SSL_KEYFILE="$2"
      shift 2
      ;;
    --ssl-ca-certfile)
      SSL_CA_CERTFILE="$2"
      shift 2
      ;;
    --client-wait-timeout)
      CLIENT_WAIT_TIMEOUT="$2"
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
    *)
      break
      ;;
  esac
done

resolve_abs_path() {
  python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"
}

[ -n "$SSL_CERTFILE" ] && SSL_CERTFILE="$(resolve_abs_path "$SSL_CERTFILE")"
[ -n "$SSL_KEYFILE" ] && SSL_KEYFILE="$(resolve_abs_path "$SSL_KEYFILE")"
[ -n "$SSL_CA_CERTFILE" ] && SSL_CA_CERTFILE="$(resolve_abs_path "$SSL_CA_CERTFILE")"

if [ "$DRY_RUN" = true ]; then
  PY_BIN="$SCRIPT_DIR/.venv/bin/python"
  [ -x "$PY_BIN" ] || PY_BIN="python3"
  PREFLIGHT_ARGS=(
    "$PY_BIN" "$SCRIPT_DIR/scripts/preflight.py"
    --role server
    --config "$DEPLOY_CONFIG_FILE"
    --fleet-host "$FLEET_HOST"
    --fleet-port "$FLEET_PORT"
    --control-host "$CONTROL_HOST"
    --control-port "$CONTROL_PORT"
    --ssl-certfile "$SSL_CERTFILE"
    --ssl-keyfile "$SSL_KEYFILE"
    --ssl-ca-certfile "$SSL_CA_CERTFILE"
  )
  if [ "$USE_TLS" = true ]; then
    PREFLIGHT_ARGS+=(--tls)
  else
    PREFLIGHT_ARGS+=(--no-tls)
  fi
  [ "$DRY_RUN_JSON" = true ] && PREFLIGHT_ARGS+=(--json)
  exec "${PREFLIGHT_ARGS[@]}"
fi

export FEDPCA_CLIENT_WAIT_TIMEOUT="${CLIENT_WAIT_TIMEOUT}"

if [ "$USE_TLS" = true ]; then
  MISSING_TLS=()
  [ ! -f "$SSL_CERTFILE" ] && MISSING_TLS+=("server certificate: $SSL_CERTFILE")
  [ ! -f "$SSL_KEYFILE" ] && MISSING_TLS+=("server private key: $SSL_KEYFILE")
  [ ! -f "$SSL_CA_CERTFILE" ] && MISSING_TLS+=("CA certificate: $SSL_CA_CERTFILE")
  if [ ${#MISSING_TLS[@]} -gt 0 ]; then
    echo "ERROR: TLS is enabled (use_tls = true) in ${DEPLOY_CONFIG_FILE}, but required file(s) are missing:" >&2
    for m in "${MISSING_TLS[@]}"; do
      echo "  - $m" >&2
    done
    echo "Generate certificates with \`./scripts/generate_certificates.sh --server-ip <IP>\`, or set \`use_tls = false\` for local-only testing." >&2
    exit 1
  fi
  SECURITY_OPTS=(
    "--ssl-certfile" "$SSL_CERTFILE"
    "--ssl-keyfile" "$SSL_KEYFILE"
    "--ssl-ca-certfile" "$SSL_CA_CERTFILE"
  )
  SEC_STATUS="SECURE (TLS 1.3 Enabled)"
else
  SECURITY_OPTS=("--insecure")
  SEC_STATUS="INSECURE (TLS DISABLED — plaintext)"
  echo "=============================================" >&2
  echo "WARNING: TLS IS DISABLED (PLAINTEXT MODE)!" >&2
  echo "All server/client traffic is UNENCRYPTED." >&2
  echo "Use ONLY for local testing — set \`use_tls = true\` for distributed deployments." >&2
  echo "=============================================" >&2
fi

echo "============================================="
echo "Starting Flower SuperLink"
echo "  Config:                ${DEPLOY_CONFIG_FILE}"
echo "  Status:                ${SEC_STATUS}"
echo "  Fleet API (clients):   ${FLEET_HOST}:${FLEET_PORT}"
echo "  Control API (flwr):    ${CONTROL_HOST}:${CONTROL_PORT}"
[ "$USE_TLS" = true ] && echo "  Server Certificate:    ${SSL_CERTFILE}"
[ "$USE_TLS" = true ] && echo "  CA Certificate:        ${SSL_CA_CERTFILE}"
echo "============================================="

exec flower-superlink \
  "${SECURITY_OPTS[@]}" \
  --fleet-api-address "${FLEET_HOST}:${FLEET_PORT}" \
  --host "${CONTROL_HOST}" \
  --port "${CONTROL_PORT}" \
  --disable-runtime-dependency-installation \
  "$@"
