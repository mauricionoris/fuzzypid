#!/usr/bin/env bash
set -euo pipefail

TRAIN_SIM=${1:-configs/sim/rov_depth_robust.yaml}
EVAL_SIM=${2:-configs/sim/rov_depth_nominal.yaml}
CTRL=${3:-configs/controllers/rl_supervisor.yaml}
TRAIN_EP=${4:-50}
EVAL_EP=${5:-5}

python -m scripts.train_rl --train-sim "$TRAIN_SIM" --eval-sim "$EVAL_SIM" --controller "$CTRL" --train-episodes "$TRAIN_EP" --eval-episodes "$EVAL_EP" --seed 0
pytest
