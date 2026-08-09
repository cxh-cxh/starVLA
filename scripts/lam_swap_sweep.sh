#!/usr/bin/env bash
# LAM-swap alignment sweep runner.
#
# Enumerates the (backend x scale x steps) grid and runs one config cell per
# invocation of scripts/lam_swap_sweep.py (which launches train_lawam.sh).
# Sequential by default; set SWEEP_JOBS=n to run n cells in parallel.
#
# Usage:
#   bash scripts/lam_swap_sweep.sh            # full LIBERO grid
#   bash scripts/lam_swap_sweep.sh robotwin   # RoboTwin grid
#   SWEEP_JOBS=2 bash scripts/lam_swap_sweep.sh
set -euo pipefail

cd "$(dirname "$0")/.."
REPO_DIR="${PWD}"
PY="${REPO_DIR}/starVLA/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python)"

DATASET="${1:-libero}"
SWEEP_JOBS="${SWEEP_JOBS:-1}"
RUN_ROOT="${RUN_ROOT:-results/sweep}"

if [[ "${DATASET}" == "libero" ]]; then
  CONFIG="${CONFIG:-starVLA/config/training/train_libero.yaml}"
  BACKENDS="${BACKENDS:-lawam dreamdojo}"
  SCALES="${SCALES:-0.10 0.25 0.50 1.00}"
  STEPS="${STEPS:-1000 5000 10000 25000}"
else
  CONFIG="${CONFIG:-starVLA/config/training/train_robotwin.yaml}"
  BACKENDS="${BACKENDS:-lawam dreamdojo}"
  SCALES="${SCALES:-0.10 0.25 0.50 1.00}"
  STEPS="${STEPS:-1000 5000 10000 25000}"
fi

# Assemble the cell list: backend scale steps config
CELLS=()
for backend in ${BACKENDS}; do
  for scale in ${SCALES}; do
    for steps in ${STEPS}; do
      CELLS+=("${backend} ${scale} ${steps} ${CONFIG}")
    done
  done
done

echo "[sweep] dataset=${DATASET} config=${CONFIG} cells=${#CELLS[@]} jobs=${SWEEP_JOBS}"
echo "[sweep] run_root=${RUN_ROOT}"

run_cell() {
  local backend="$1" scale="$2" steps="$3" config="$4"
  local run_id="sweep_${DATASET}_${backend}_s${scale}_st${steps}"
  echo "[sweep] === RUN ${run_id} ==="
  "${PY}" scripts/lam_swap_sweep.py \
    --config "${config}" \
    --backend "${backend}" \
    --scale "${scale}" \
    --steps "${steps}" \
    --run_root "${RUN_ROOT}" \
    --run_id "${run_id}"
}

if [[ "${SWEEP_JOBS}" -gt 1 ]]; then
  printf '%s\n' "${CELLS[@]}" | xargs -P"${SWEEP_JOBS}" -n 1 bash -c '
    run_cell() {
      set -euo pipefail
      local backend="$1" scale="$2" steps="$3" config="$4"
      local run_id="sweep_'"${DATASET}"'_${backend}_s${scale}_st${steps}"
      echo "[sweep] === RUN ${run_id} ==="
      '"${PY}"' scripts/lam_swap_sweep.py \
        --config "${config}" --backend "${backend}" --scale "${scale}" \
        --steps "${steps}" --run_root "'"${RUN_ROOT}"'" --run_id "${run_id}"
    }
    run_cell $1
  '
else
  for cell in "${CELLS[@]}"; do
    run_cell ${cell}
  done
fi
echo "[sweep] grid complete under ${RUN_ROOT}"