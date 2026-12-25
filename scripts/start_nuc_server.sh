#!/usr/bin/env bash
set -euo pipefail

# Parameterized startup script for the NUC 1 kHz real-robot control server.
# Override any default via environment variables or pass additional CLI flags after the script.

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${DIR}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${NUC_PYTHON:-python3}"
ROBOT_HOST="${FR3_HOST:-172.16.0.3}"
BIND_HOST="${BIND_HOST:-${NUC_BIND:-127.0.0.1}}"
PORT="${NUC_PORT:-4243}"
GRIPPER_TYPE="${GRIPPER_TYPE:-robotiq_2f85}"
GRIPPER_PORT="${GRIPPER_PORT:-/dev/ttyUSB0}"
FT_PORT="${FT_PORT:-}"
DEFAULT_MODE="${DEFAULT_MODE:-cartesian_impedance}"
DISABLE_MODES="${DISABLE_MODES:-osc}"
GRIPPER_GEOM="${GRIPPER_GEOM:-${DIR}/configs/fr3_robotiq_2f85_geometry.json}"

EXTRA_ARGS=()
if [[ -n "${GRIPPER_PORT}" && "${GRIPPER_TYPE}" == "robotiq_2f85" ]]; then
  EXTRA_ARGS+=(--gripper-port "${GRIPPER_PORT}")
fi
if [[ -n "${FT_PORT}" ]]; then
  EXTRA_ARGS+=(--ft-port "${FT_PORT}")
fi
if [[ -n "${DISABLE_MODES}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS+=(--disable-modes ${DISABLE_MODES})
fi

exec "${PYTHON_BIN}" -u -m eta_runtime.real.nuc.server \
  --robot-host "${ROBOT_HOST}" \
  --bind "${BIND_HOST}" \
  --port "${PORT}" \
  --gripper "${GRIPPER_TYPE}" \
  --default-mode "${DEFAULT_MODE}" \
  --workspace-min 0.15 -0.45 0.03 \
  --workspace-max 0.82 0.45 0.72 \
  --q-home 0.0 -0.6283185 0.0 -2.5132741 0.0 1.8849556 0.0 \
  --gripper-geometry-json "${GRIPPER_GEOM}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
