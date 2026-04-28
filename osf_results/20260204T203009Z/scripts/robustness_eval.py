#!/usr/bin/env python
"""Run a robustness evaluation suite (mass/Zw sweeps) and log to W&B.

This produces manuscript-ready tables:
  - robustness/episodes_table
  - robustness/summary_table
and saves representative trace CSVs as W&B artifacts.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from fuzzypid.experiments.robustness_suite import RobustnessCase, run_robustness_suite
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
    ap.add_argument("--sim", required=True, help="Sim config YAML (e.g. configs/sim/rov_depth.yaml)")
    ap.add_argument("--controller", required=True, help="Controller config YAML")
    ap.add_argument("--cases", default="configs/sweeps/robustness_cases.yaml", help="Robustness cases YAML (default: configs/sweeps/robustness_cases.yaml)")
    ap.add_argument("--episodes-per-case", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", type=str, default="robustness_suite")
    # Recommended for meaningful mean±std
    ap.add_argument("--sensor-noise-z", type=float, default=None)
    ap.add_argument("--sensor-noise-v", type=float, default=None)
    ap.add_argument("--init-z0-range", type=float, nargs=2, default=None)
    ap.add_argument("--init-v0-range", type=float, nargs=2, default=None)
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
    ctrl_cfg = load_yaml(args.controller)
    _, controller = make_controller(ctrl_cfg, dt=sim_cfg.dt)

    # Put RL controllers into eval mode if they support it.
    if hasattr(controller, "set_training"):
        controller.set_training(False)  # type: ignore[attr-defined]

    cases = _load_cases(args.cases)

    logger = None
    if not args.no_wandb:
        logger = WandbLogger(
            WandbConfig(project=args.wandb_project, entity=args.wandb_entity, mode=args.wandb_mode, enabled=True)
        )

    run_robustness_suite(
        base_env_cfg=sim_cfg,
        controller=controller,
        cases=cases,
        episodes_per_case=args.episodes_per_case,
        seed=args.seed,
        init_z0_range=None if args.init_z0_range is None else (float(args.init_z0_range[0]), float(args.init_z0_range[1])),
        init_v0_range=None if args.init_v0_range is None else (float(args.init_v0_range[0]), float(args.init_v0_range[1])),
        logger=logger,
        run_name=args.run_name,
        tags=["robustness"],
        save_traces=True,
    )


if __name__ == "__main__":
    main()
