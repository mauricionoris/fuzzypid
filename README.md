<<<<<<< HEAD
# fuzzypid-rl — OSF Reproducibility Artifact

This repository is an OSF-ready, self-contained artifact accompanying the manuscript **"Robust Depth Control of Underwater Vehicles Using Fuzzy-PID and Metaheuristic Optimization"** (see `paper/paper_rodolfo.pdf`).

It includes:
- the full simulation + controller code (baseline PID / fuzzy-PID / PSO / GWO / DFLC),
- a **safe RL supervisory gain-scheduler** (tabular Q-learning selecting among a small menu of gain sets),
- configuration files (`configs/`) to reproduce each experiment deterministically,
- precomputed run outputs (`data/runs/`) and scripts to regenerate them,
- a checksum manifest (`MANIFEST.sha256`) for integrity verification.

## Quick start (recommended)

### 1) Create a clean environment
Python 3.11 is recommended.

Option A — pip:
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip
pip install -e .
```

Option B — minimal pinned requirements:
```bash
pip install -r requirements.txt
pip install -e .
```

### 2) Reproduce the main evidence bundle
```bash
bash scripts/reproduce_osf.sh
```

Outputs are written to:
- `data/runs/` (per-experiment folders with `episode_*.csv` + `summary.json`)
- `osf_results/<timestamp>/` (a frozen copy of those outputs)

### 3) Run tests
```bash
pytest -q
```

## Determinism and logging
- Scripts default to **seed=0** and do **not** require W&B.
- If you want W&B logging, pass `--wandb --wandb-mode offline|online` to scripts.

## What to cite in the paper
- Use `data/runs/<run_name>/summary.json` for the numeric results and metadata.
- Use `data/runs/<run_name>/episode_*.csv` for traces/plots.

## Artifact integrity
See `MANIFEST.sha256`.
=======
# fuzzypid
>>>>>>> 0694983e5fb2219da26e5d603c15fa2fe8837d4e
