#!/bin/bash
# Generic runner for Flower SuperLink (Flower 1.36+) driven by config/deployments.toml profiles
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$SCRIPT_DIR/.venv/bin:$PATH"
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
export SVDS_RANDOM_STATE="${SVDS_RANDOM_STATE:-42}"

CONFIG_FILE="${DEPLOY_CONFIG:-$SCRIPT_DIR/config/deployments.toml}"
PROFILE="${DEPLOY_PROFILE:-}"

# First pass: extract --config / --profile before applying profile defaults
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
    *)
      i=$((i+1))
      ;;
  esac
done

PROFILE_CMD=(python3 "$SCRIPT_DIR/scripts/deployment_config.py" --config "$CONFIG_FILE" --shell)
[ -n "$PROFILE" ] && PROFILE_CMD+=(--profile "$PROFILE")
eval "$("${PROFILE_CMD[@]}")"

FLEET_HOST="${FLEET_HOST:-$DEPLOY_FLEET_BIND_HOST}"
FLEET_PORT="${FLEET_PORT:-$DEPLOY_FLEET_BIND_PORT}"
CONTROL_HOST="${CONTROL_HOST:-$DEPLOY_CONTROL_BIND_HOST}"
CONTROL_PORT="${CONTROL_PORT:-$DEPLOY_CONTROL_BIND_PORT}"

SSL_CERTFILE="${SSL_CERTFILE:-$DEPLOY_SERVER_CERTFILE}"
SSL_KEYFILE="${SSL_KEYFILE:-$DEPLOY_SERVER_KEYFILE}"
SSL_CA_CERTFILE="${SSL_CA_CERTFILE:-$DEPLOY_ROOT_CERTIFICATES}"
CLIENT_WAIT_TIMEOUT="${FEDPCA_CLIENT_WAIT_TIMEOUT:-0}"
FORCE_INSECURE="$DEPLOY_INSECURE"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config|--profile)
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
    --insecure)
      FORCE_INSECURE=true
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

SSL_CERTFILE="$(resolve_abs_path "$SSL_CERTFILE")"
SSL_KEYFILE="$(resolve_abs_path "$SSL_KEYFILE")"
SSL_CA_CERTFILE="$(resolve_abs_path "$SSL_CA_CERTFILE")"
export FEDPCA_CLIENT_WAIT_TIMEOUT="${CLIENT_WAIT_TIMEOUT}"

if [ "$FORCE_INSECURE" = true ] || [ ! -f "$SSL_CERTFILE" ] || [ ! -f "$SSL_KEYFILE" ] || [ ! -f "$SSL_CA_CERTFILE" ]; then
  SECURITY_OPTS=("--insecure")
  SEC_STATUS="INSECURE (TLS disabled)"
else
  SECURITY_OPTS=(
    "--ssl-certfile" "$SSL_CERTFILE"
    "--ssl-keyfile" "$SSL_KEYFILE"
    "--ssl-ca-certfile" "$SSL_CA_CERTFILE"
  )
  SEC_STATUS="SECURE (TLS Enabled)"
fi

echo "============================================="
echo "Starting Flower SuperLink"
echo "  Profile:               ${DEPLOY_PROFILE} (${CONFIG_FILE})"
echo "  Status:                ${SEC_STATUS}"
echo "  Fleet API (clients):   ${FLEET_HOST}:${FLEET_PORT}"
echo "  Control API (flwr):    ${CONTROL_HOST}:${CONTROL_PORT}"
[ "$SEC_STATUS" != "INSECURE (TLS disabled)" ] && echo "  Server Certificate:    ${SSL_CERTFILE}"
[ "$SEC_STATUS" != "INSECURE (TLS disabled)" ] && echo "  CA Certificate:        ${SSL_CA_CERTFILE}"
echo "============================================="

exec flower-superlink \
  "${SECURITY_OPTS[@]}" \
  --fleet-api-address "${FLEET_HOST}:${FLEET_PORT}" \
  --host "${CONTROL_HOST}" \
  --port "${CONTROL_PORT}" \
  --disable-runtime-dependency-installation \
  "$@"
