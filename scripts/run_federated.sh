#!/bin/bash
# Submit a Federated PCA run to a Flower SuperLink using settings from a TOML deployment config.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$SCRIPT_DIR/.venv/bin:$PATH"
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1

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

SUPERLINK_CONTROL="${SUPERLINK_CONTROL:-$DEPLOY_CONTROL_ADDRESS}"
ROOT_CERTIFICATES="${ROOT_CERTIFICATES:-$DEPLOY_ROOT_CERTIFICATES}"
USE_TLS="$DEPLOY_USE_TLS"
STREAM_FLAG="--stream"

DRY_RUN=false
DRY_RUN_JSON=false
DRY_RUN_ALLOW_OFFLINE=false
DRY_RUN_TIMEOUT=""

EXPECTED_CLIENTS="${EXPECTED_CLIENTS:-}"
NUM_COMPONENTS="${NUM_COMPONENTS:-}"
N_ITER="${N_ITER:-}"
SECAGG_MODE="${SECAGG_MODE:-}"
LOG_TRANSFORM="${LOG_TRANSFORM:-}"
RANDOM_SEED="${RANDOM_SEED:-}"
DATA_DIR="${DATA_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
EXTRA_RUN_CONFIGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      shift 2
      ;;
    --superlink|--control-address)
      SUPERLINK_CONTROL="$2"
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
    --no-stream)
      STREAM_FLAG=""
      shift 1
      ;;
    --expected-clients)
      EXPECTED_CLIENTS="$2"
      shift 2
      ;;
    --num-components|-k)
      NUM_COMPONENTS="$2"
      shift 2
      ;;
    --n-iter)
      N_ITER="$2"
      shift 2
      ;;
    --secagg-mode)
      SECAGG_MODE="$2"
      shift 2
      ;;
    --log-transform)
      LOG_TRANSFORM="$2"
      shift 2
      ;;
    --random-seed)
      RANDOM_SEED="$2"
      shift 2
      ;;
    --data-dir)
      DATA_DIR="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --run-config|-c)
      EXTRA_RUN_CONFIGS+=("--run-config" "$2")
      shift 2
      ;;
    *)
      break
      ;;
  esac
done

resolve_abs_path() {
  python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"
}

[ -n "$ROOT_CERTIFICATES" ] && ROOT_CERTIFICATES="$(resolve_abs_path "$ROOT_CERTIFICATES")"

if [ "$DRY_RUN" = true ]; then
  PY_BIN="$SCRIPT_DIR/.venv/bin/python"
  [ -x "$PY_BIN" ] || PY_BIN="python3"
  PREFLIGHT_ARGS=(
    "$PY_BIN" "$SCRIPT_DIR/scripts/preflight.py"
    --role submit
    --config "$DEPLOY_CONFIG_FILE"
    --superlink "$SUPERLINK_CONTROL"
  )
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

# Store Flower CLI config in .flwr_home to avoid modifying ~/.flwr/config.toml.
export FLWR_HOME="${FLWR_HOME:-$SCRIPT_DIR/.flwr_home}"
mkdir -p "$FLWR_HOME"

if [ "$USE_TLS" = true ]; then
  if [ ! -f "$ROOT_CERTIFICATES" ]; then
    echo "ERROR: TLS is enabled (use_tls = true) in ${DEPLOY_CONFIG_FILE}, but Root CA certificate was not found:" >&2
    echo "  - $ROOT_CERTIFICATES" >&2
    echo "Provide a valid CA certificate or set \`use_tls = false\` for local-only testing." >&2
    exit 1
  fi
  SEC_STATUS="SECURE (TLS 1.3 Enabled with $ROOT_CERTIFICATES)"
  cat > "$FLWR_HOME/config.toml" <<EOF
[superlink]
default = "remote-deployment"

[superlink.remote-deployment]
address = "${SUPERLINK_CONTROL}"
root-certificates = "${ROOT_CERTIFICATES}"
EOF
else
  SEC_STATUS="INSECURE (TLS DISABLED — plaintext)"
  echo "=============================================" >&2
  echo "WARNING: TLS IS DISABLED (PLAINTEXT MODE)!" >&2
  echo "Run submission traffic to SuperLink is UNENCRYPTED." >&2
  echo "Use ONLY for local testing — set \`use_tls = true\` for distributed deployments." >&2
  echo "=============================================" >&2
  cat > "$FLWR_HOME/config.toml" <<EOF
[superlink]
default = "remote-deployment"

[superlink.remote-deployment]
address = "${SUPERLINK_CONTROL}"
insecure = true
EOF
fi

RUN_CONFIG_ARGS=()
[ -n "$EXPECTED_CLIENTS" ] && RUN_CONFIG_ARGS+=("--run-config" "expected-clients=${EXPECTED_CLIENTS}")
[ -n "$NUM_COMPONENTS" ]   && RUN_CONFIG_ARGS+=("--run-config" "num-components=${NUM_COMPONENTS}")
[ -n "$N_ITER" ]           && RUN_CONFIG_ARGS+=("--run-config" "n-iter=${N_ITER}")
[ -n "$SECAGG_MODE" ]      && RUN_CONFIG_ARGS+=("--run-config" "secagg-mode=\"${SECAGG_MODE}\"")
[ -n "$LOG_TRANSFORM" ]    && RUN_CONFIG_ARGS+=("--run-config" "log-transform=${LOG_TRANSFORM}")
[ -n "$RANDOM_SEED" ]      && RUN_CONFIG_ARGS+=("--run-config" "random-seed=${RANDOM_SEED}")
[ -n "$DATA_DIR" ]         && RUN_CONFIG_ARGS+=("--run-config" "data-dir=\"${DATA_DIR}\"")
[ -n "$OUTPUT_DIR" ]       && RUN_CONFIG_ARGS+=("--run-config" "output-dir=\"${OUTPUT_DIR}\"")
RUN_CONFIG_ARGS+=("${EXTRA_RUN_CONFIGS[@]}")

echo "============================================="
echo "Submitting Federated PCA Run to SuperLink"
echo "  Config:       ${DEPLOY_CONFIG_FILE}"
echo "  Control API:  ${SUPERLINK_CONTROL}"
echo "  Security:     ${SEC_STATUS}"
[ ${#RUN_CONFIG_ARGS[@]} -gt 0 ] && echo "  Overrides:    ${RUN_CONFIG_ARGS[*]}"
echo "============================================="

CMD=(flwr run "$SCRIPT_DIR" remote-deployment)
[ -n "$STREAM_FLAG" ] && CMD+=("$STREAM_FLAG")
CMD+=("${RUN_CONFIG_ARGS[@]}" "$@")

exec "${CMD[@]}"
