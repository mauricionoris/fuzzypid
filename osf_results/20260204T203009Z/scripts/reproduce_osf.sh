#!/usr/bin/env bash
set -euo pipefail

# -----------------------------------------------------------------------------
# reproduce_osf.sh
# OSF one-command reproducer for the fuzzypid artifact.
#
# This script runs:
#   [1/4] Baseline eval (PID-PSO)
#   [2/4] Robustness suite (PID-PSO)
#   [3/4] RL supervisor train+eval (domain randomization)
#   [4/4] RL robustness suite
#
# It then snapshots configs/scripts/README + all runs into:
#   osf_results/<UTC_TIMESTAMP>/
# -----------------------------------------------------------------------------

# Make python hashing deterministic and disable W&B by default (OSF-friendly).
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

# Resolve artifact root (directory containing this script -> parent)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"

# --- configs (override via env if needed) ------------------------------------
SIM_NOMINAL="${SIM_NOMINAL:-configs/sim/rov_depth_nominal.yaml}"
SIM_ROBUST="${SIM_ROBUST:-configs/sim/rov_depth_robust.yaml}"
CTRL_PID_PSO="${CTRL_PID_PSO:-configs/controllers/pid_pso.yaml}"
CTRL_RL_SUP="${CTRL_RL_SUP:-configs/controllers/rl_supervisor.yaml}"
ROBUST_CASES="${ROBUST_CASES:-configs/sweeps/robustness_cases.yaml}"

# --- run parameters -----------------------------------------------------------
SEED="${SEED:-0}"

EVAL_EPISODES="${EVAL_EPISODES:-5}"
ROB_EPISODES_PER_CASE="${ROB_EPISODES_PER_CASE:-1}"

# Keep OSF runtime reasonable; increase if you want stronger curves/statistics.
RL_TRAIN_EPISODES="${RL_TRAIN_EPISODES:-50}"
RL_EVAL_EPISODES_PER_CASE="${RL_EVAL_EPISODES_PER_CASE:-1}"

# Optional stochasticity knobs for RL domainrand training/eval
SENSOR_NOISE_Z="${SENSOR_NOISE_Z:-}"   # e.g. 0.02
SENSOR_NOISE_V="${SENSOR_NOISE_V:-}"   # e.g. 0.01
INIT_Z0_RANGE="${INIT_Z0_RANGE:-}"     # e.g. "-0.3 0.3"
INIT_V0_RANGE="${INIT_V0_RANGE:-}"     # e.g. "-0.1 0.1"

# Domain randomization ranges (multipliers)
MASS_RANGE="${MASS_RANGE:-0.85 1.50}"
DAMPING_RANGE="${DAMPING_RANGE:-0.90 1.10}"
DISTURBANCES="${DISTURBANCES:-none step sinus}"
TRAIN_REF_SCALE="${TRAIN_REF_SCALE:-0.6}"

# --- run names ---------------------------------------------------------------
RUN_BASELINE="${RUN_BASELINE:-eval_pid_pso}"
RUN_ROBUST="${RUN_ROBUST:-robustness_suite}"
RUN_RL_DOMAINRAND="${RUN_RL_DOMAINRAND:-rl_supervisor_domainrand}"
RUN_RL_ROBUST="${RUN_RL_ROBUST:-rl_supervisor_domainrand_robustness}"

# --- helpers -----------------------------------------------------------------
die() { echo "ERROR: $*" 1>&2; exit 1; }
need_file() { [[ -f "$1" ]] || die "Missing required file: $1"; }

run_py() {
  echo "+ $*"
  "$@"
}

# --- sanity checks -----------------------------------------------------------
need_file "${SIM_NOMINAL}"
need_file "${SIM_ROBUST}"
need_file "${CTRL_PID_PSO}"
need_file "${CTRL_RL_SUP}"
need_file "${ROBUST_CASES}"

command -v "${PYTHON_BIN}" >/dev/null 2>&1 || die "Python not found: ${PYTHON_BIN}"

# --- output bundle dir -------------------------------------------------------
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUTDIR="osf_results/${TS}"
mkdir -p "${OUTDIR}"

echo "=== OSF Reproduction ==="
echo "Root: ${ROOT_DIR}"
echo "Seed: ${SEED}"
echo "Output bundle: ${OUTDIR}"
echo

# -----------------------------------------------------------------------------
# [1/4] Baseline eval (PID-PSO)
# -----------------------------------------------------------------------------
echo "[1/4] Baseline eval (PID-PSO)"
run_py "${PYTHON_BIN}" scripts/eval.py \
  --sim "${SIM_NOMINAL}" \
  --controller "${CTRL_PID_PSO}" \
  --episodes "${EVAL_EPISODES}" \
  --seed "${SEED}" \
  --run-name "${RUN_BASELINE}"
echo

# -----------------------------------------------------------------------------
# [2/4] Robustness suite (PID-PSO)
# -----------------------------------------------------------------------------
echo "[2/4] Robustness suite (PID-PSO)"
run_py "${PYTHON_BIN}" scripts/robustness_eval.py \
  --sim "${SIM_ROBUST}" \
  --controller "${CTRL_PID_PSO}" \
  --cases "${ROBUST_CASES}" \
  --episodes-per-case "${ROB_EPISODES_PER_CASE}" \
  --seed "${SEED}" \
  --run-name "${RUN_ROBUST}"
echo

# -----------------------------------------------------------------------------
# [3/4] RL supervisor train+eval (domain randomization)
#
# IMPORTANT: scripts/train_rl_domainrand.py REQUIRES:
#   --sim, --rl, --cases
# -----------------------------------------------------------------------------
echo "[3/4] RL supervisor train+eval (domain randomization)"

RL_FLAGS=(
  --sim "${SIM_ROBUST}"
  --rl "${CTRL_RL_SUP}"
  --cases "${ROBUST_CASES}"
  --train-episodes "${RL_TRAIN_EPISODES}"
  --episodes-per-case "${RL_EVAL_EPISODES_PER_CASE}"
  --seed "${SEED}"
  --run-name "${RUN_RL_DOMAINRAND}"
  --train-ref-scale "${TRAIN_REF_SCALE}"
  --mass-range ${MASS_RANGE}
  --damping-range ${DAMPING_RANGE}
  --disturbances ${DISTURBANCES}
)

# Optional noise / init ranges (only append if provided)
if [[ -n "${SENSOR_NOISE_Z}" ]]; then RL_FLAGS+=(--sensor-noise-z "${SENSOR_NOISE_Z}"); fi
if [[ -n "${SENSOR_NOISE_V}" ]]; then RL_FLAGS+=(--sensor-noise-v "${SENSOR_NOISE_V}"); fi
if [[ -n "${INIT_Z0_RANGE}" ]]; then RL_FLAGS+=(--init-z0-range ${INIT_Z0_RANGE}); fi
if [[ -n "${INIT_V0_RANGE}" ]]; then RL_FLAGS+=(--init-v0-range ${INIT_V0_RANGE}); fi

run_py "${PYTHON_BIN}" scripts/train_rl_domainrand.py "${RL_FLAGS[@]}"
echo

# -----------------------------------------------------------------------------
# [4/4] RL robustness suite
# -----------------------------------------------------------------------------
echo "[4/4] RL robustness suite"
run_py "${PYTHON_BIN}" scripts/robustness_eval.py \
  --sim "${SIM_ROBUST}" \
  --controller "${CTRL_RL_SUP}" \
  --cases "${ROBUST_CASES}" \
  --episodes-per-case "${ROB_EPISODES_PER_CASE}" \
  --seed "${SEED}" \
  --run-name "${RUN_RL_ROBUST}"
echo

# -----------------------------------------------------------------------------
# Snapshot evidence into the OSF bundle
# -----------------------------------------------------------------------------
echo "Copying evidence into ${OUTDIR} ..."
mkdir -p "${OUTDIR}/runs"

# Copy all runs (simple + OSF-friendly). If you prefer only specific runs,
# replace this with per-run copies.
cp -r data/runs "${OUTDIR}/runs"
cp -r configs "${OUTDIR}/configs"
cp -r scripts "${OUTDIR}/scripts"

# Copy top-level metadata files if they exist
for f in README.md requirements.txt pyproject.toml LICENSE MANIFEST.sha256; do
  [[ -f "${f}" ]] && cp "${f}" "${OUTDIR}/"
done

echo "Done. Evidence bundle: ${OUTDIR}"
