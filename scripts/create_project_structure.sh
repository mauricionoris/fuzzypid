#!/usr/bin/env bash
set -euo pipefail

# Creates the fuzzypid-rl repo structure in the current directory.
# Usage: ./scripts/create_project_structure.sh /path/to/new_repo

ROOT="${1:-fuzzypid-rl}"

mkdir -p "$ROOT"
cd "$ROOT"

mkdir -p notebooks configs/sim configs/controllers configs/sweeps data/baselines data/runs src/fuzzypid/{sim,controllers,rl,metrics,logging,utils,experiments} scripts tests wandb

cat > README.md <<'R'
# fuzzypid-rl

Simulation project for ROV depth control with PID/FuzzyPID baselines and a Safe RL gain-scheduling supervisor.
R

cat > pyproject.toml <<'P'
[project]
name = "fuzzypid-rl"
version = "0.1.0"
description = "FuzzyPID + Safe RL supervisor simulation with W&B logging"
requires-python = ">=3.10"
dependencies = [
  "numpy>=1.23",
  "matplotlib>=3.7",
  "pyyaml>=6.0",
  "pandas>=2.0",
  "torch>=2.0",
  "wandb>=0.16",
  "pytest>=7.0",
]

[tool.pytest.ini_options]
addopts = "-q"
testpaths = ["tests"]
P

echo "Created structure at: $(pwd)"
