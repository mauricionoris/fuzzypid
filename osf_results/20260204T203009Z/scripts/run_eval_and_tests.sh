#!/usr/bin/env bash
set -euo pipefail

SIM=${1:-configs/sim/rov_depth_nominal.yaml}
CTRL=${2:-configs/controllers/pid_pso.yaml}
EPISODES=${3:-3}

python scripts/eval.py --sim "$SIM" --controller "$CTRL" --episodes "$EPISODES" --seed 0
pytest
