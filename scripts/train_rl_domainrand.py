#!/usr/bin/env python
"""Train the RL gain-scheduler with domain randomization and evaluate robustness.

This is intended to generate manuscript-ready evidence:
  - train/episodes_table (with sampled mass/damping per episode)
  - robustness/episodes_table + robustness/summary_table (evaluation suite)

Example:
  python scripts/train_rl_domainrand.py \
    --sim configs/sim/rov_depth.yaml \
    --rl configs/controllers/rl_supervisor.yaml \
    --cases configs/sweeps/robustness_cases.yaml \
    --train-episodes 200 \
    --episodes-per-case 5
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from fuzzypid.experiments.run_rl import train_and_eval_rl_domainrand
from fuzzypid.experiments.robustness_suite import RobustnessCase
from fuzzypid.experiments.factory import make_controller
from fuzzypid.logging.wandb_logger import WandbConfig, WandbLogger
from fuzzypid.utils.config import load_yaml, parse_sim_config, to_env_cfg
from fuzzypid.sim.sensors import SensorNoise


def _load_cases(path: str | Path) -> List[RobustnessCase]:
    payload = load_yaml(path)
    if isinstance(payload, dict) and "cases" in payload:
        items = payload["cases"]
    elif isinstance(payload, list):
        items = payload
    else:
        raise ValueError("Cases YAML must be a list or a dict with key 'cases'")

    cases: List[RobustnessCase] = []
    for d in items:
        cases.append(RobustnessCase(**d))
    if not cases:
        raise ValueError("No cases found in cases YAML")
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--rl", required=True, help="RL supervisor config YAML")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--train-episodes", type=int, default=200)
    ap.add_argument("--episodes-per-case", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", type=str, default="rl_supervisor_domainrand")
    # For meaningful statistics: add small stochasticity.
    ap.add_argument("--sensor-noise-z", type=float, default=None, help="Z measurement noise std (meters)")
    ap.add_argument("--sensor-noise-v", type=float, default=None, help="Vertical speed noise std (m/s)")
    ap.add_argument("--init-z0-range", type=float, nargs=2, default=None, help="Uniform z0 range")
    ap.add_argument("--init-v0-range", type=float, nargs=2, default=None, help="Uniform v0 range")
    # Simple curriculum to avoid early saturation.
    ap.add_argument("--train-ref-scale", type=float, default=0.6, help="Multiply ref_depth during training")
    ap.add_argument("--mass-range", type=float, nargs=2, default=(0.85, 1.50))
    ap.add_argument("--damping-range", type=float, nargs=2, default=(0.90, 1.10))
    ap.add_argument("--disturbances", type=str, nargs="+", default=["none", "step", "sinus"])
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--wandb-project", type=str, default="fuzzypid")
    ap.add_argument("--wandb-entity", type=str, default=None)
    ap.add_argument("--wandb-mode", type=str, default=None, help="online|offline|disabled")
    args = ap.parse_args()

    sim, model = parse_sim_config(load_yaml(args.sim))
    sim_cfg = to_env_cfg(sim, model)

    if args.sensor_noise_z is not None or args.sensor_noise_v is not None:
        sim_cfg.sensor_noise = SensorNoise(
            z_std=float(sim_cfg.sensor_noise.z_std if args.sensor_noise_z is None else args.sensor_noise_z),
            v_std=float(sim_cfg.sensor_noise.v_std if args.sensor_noise_v is None else args.sensor_noise_v),
        )

    _, sup = make_controller(load_yaml(args.rl), dt=sim_cfg.dt)
    if not hasattr(sup, "q"):
        raise ValueError("The provided --rl config does not build an rl_supervisor controller")
    cases = _load_cases(args.cases)

    logger = None
    if not args.no_wandb:
        logger = WandbLogger(
            WandbConfig(project=args.wandb_project, entity=args.wandb_entity, mode=args.wandb_mode, enabled=True)
        )

    train_and_eval_rl_domainrand(
        base_env_cfg=sim_cfg,
        supervisor=sup,
        eval_cases=cases,
        train_episodes=args.train_episodes,
        eval_episodes_per_case=args.episodes_per_case,
        seed=args.seed,
        init_z0_range=None if args.init_z0_range is None else (float(args.init_z0_range[0]), float(args.init_z0_range[1])),
        init_v0_range=None if args.init_v0_range is None else (float(args.init_v0_range[0]), float(args.init_v0_range[1])),
        logger=logger,
        run_name=args.run_name,
        tags=["rl", "domainrand"],
        mass_scale_range=(float(args.mass_range[0]), float(args.mass_range[1])),
        damping_scale_range=(float(args.damping_range[0]), float(args.damping_range[1])),
        disturbance_kinds=tuple(args.disturbances),
        train_ref_depth=float(sim_cfg.ref_depth) * float(args.train_ref_scale),
    )


if __name__ == "__main__":
    main()
