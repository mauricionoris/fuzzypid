from __future__ import annotations

import argparse

from fuzzypid.experiments.factory import make_controller
from fuzzypid.experiments.run_baseline import run_baseline
from fuzzypid.logging.wandb_logger import WandbConfig, WandbLogger
from fuzzypid.utils.config import load_yaml, parse_sim_config, to_env_cfg


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a controller on the depth environment")
    ap.add_argument("--sim", required=True, help="Path to sim YAML")
    ap.add_argument("--controller", required=True, help="Path to controller YAML")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    ap.add_argument("--wandb-mode", type=str, default=None, help="online | offline | disabled")
    args = ap.parse_args()

    sim_d = load_yaml(args.sim)
    sim_cfg, model_cfg = parse_sim_config(sim_d)
    env_cfg = to_env_cfg(sim_cfg, model_cfg)

    ctrl_d = load_yaml(args.controller)
    ctrl_name, controller = make_controller(ctrl_d, dt=env_cfg.dt)

    run_name = args.run_name or f"eval_{ctrl_name}"

    logger = None
    if args.wandb:
        logger = WandbLogger(WandbConfig(project="fuzzypid", mode=args.wandb_mode, enabled=True))

    run_baseline(
        env_cfg=env_cfg,
        controller=controller,
        episodes=args.episodes,
        seed=args.seed,
        logger=logger,
        run_name=run_name,
        tags=["eval", ctrl_name],
    )


if __name__ == "__main__":
    main()
