#!/bin/bash
# Submit a Federated PCA run to a running Flower SuperLink driven by config/deployments.toml profiles
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$SCRIPT_DIR/.venv/bin:$PATH"
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1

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

SUPERLINK_CONTROL="${SUPERLINK_CONTROL:-$DEPLOY_CONTROL_ADDRESS}"
ROOT_CERTIFICATES="${ROOT_CERTIFICATES:-$DEPLOY_ROOT_CERTIFICATES}"
FORCE_INSECURE="$DEPLOY_INSECURE"
STREAM_FLAG="--stream"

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
    --config|--profile)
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
    --insecure)
      FORCE_INSECURE=true
      shift 1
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

# Use a project-scoped FLWR_HOME so we never clobber the user's ~/.flwr/config.toml
export FLWR_HOME="${FLWR_HOME:-$SCRIPT_DIR/.flwr_home}"
mkdir -p "$FLWR_HOME"

if [ "$FORCE_INSECURE" = true ] || [ ! -f "$ROOT_CERTIFICATES" ]; then
  SEC_STATUS="INSECURE (TLS disabled)"
  cat > "$FLWR_HOME/config.toml" <<EOF
[superlink]
default = "remote-deployment"

[superlink.remote-deployment]
address = "${SUPERLINK_CONTROL}"
insecure = true
EOF
else
  ROOT_CERT_ABS="$(python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$ROOT_CERTIFICATES")"
  SEC_STATUS="SECURE (TLS Enabled with $ROOT_CERT_ABS)"
  cat > "$FLWR_HOME/config.toml" <<EOF
[superlink]
default = "remote-deployment"

[superlink.remote-deployment]
address = "${SUPERLINK_CONTROL}"
root-certificates = "${ROOT_CERT_ABS}"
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
echo "  Profile:      ${DEPLOY_PROFILE} (${CONFIG_FILE})"
echo "  Control API:  ${SUPERLINK_CONTROL}"
echo "  Security:     ${SEC_STATUS}"
[ ${#RUN_CONFIG_ARGS[@]} -gt 0 ] && echo "  Overrides:    ${RUN_CONFIG_ARGS[*]}"
echo "============================================="

CMD=(flwr run "$SCRIPT_DIR" remote-deployment)
[ -n "$STREAM_FLAG" ] && CMD+=("$STREAM_FLAG")
CMD+=("${RUN_CONFIG_ARGS[@]}" "$@")

exec "${CMD[@]}"
