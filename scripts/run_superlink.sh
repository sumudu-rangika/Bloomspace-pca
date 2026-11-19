#!/bin/bash
# Generic runner for Flower SuperLink (Flower 1.36+) with automatic TLS / Insecure support
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$SCRIPT_DIR/.venv/bin:$PATH"
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
export SVDS_RANDOM_STATE="${SVDS_RANDOM_STATE:-42}"

FLEET_HOST="${FLEET_HOST:-0.0.0.0}"
FLEET_PORT="${FLEET_PORT:-9092}"
CONTROL_HOST="${CONTROL_HOST:-0.0.0.0}"
CONTROL_PORT="${CONTROL_PORT:-9093}"

SSL_CERTFILE="${SSL_CERTFILE:-$SCRIPT_DIR/certificates/server.crt}"
SSL_KEYFILE="${SSL_KEYFILE:-$SCRIPT_DIR/certificates/server.key}"
SSL_CA_CERTFILE="${SSL_CA_CERTFILE:-$SCRIPT_DIR/certificates/ca.crt}"
FORCE_INSECURE=false

while [[ $# -gt 0 ]]; do
  case "$1" in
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
    --insecure)
      FORCE_INSECURE=true
      shift 1
      ;;
    *)
      break
      ;;
  esac
done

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
