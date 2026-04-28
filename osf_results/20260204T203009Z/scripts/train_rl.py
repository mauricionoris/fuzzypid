from __future__ import annotations

import argparse

from fuzzypid.experiments.factory import make_controller
from fuzzypid.experiments.run_rl import train_and_eval_rl
from fuzzypid.logging.wandb_logger import WandbConfig, WandbLogger
from fuzzypid.utils.config import load_yaml, parse_sim_config, to_env_cfg


def main() -> None:
    ap = argparse.ArgumentParser(description="Train and evaluate the safe RL gain supervisor")
    ap.add_argument("--train-sim", required=True, help="Training sim YAML")
    ap.add_argument("--eval-sim", required=True, help="Evaluation sim YAML")
    ap.add_argument("--controller", required=True, help="Controller YAML (type rl_supervisor)")
    ap.add_argument("--train-episodes", type=int, default=50)
    ap.add_argument("--eval-episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    ap.add_argument("--wandb-mode", type=str, default=None, help="online | offline | disabled")
    args = ap.parse_args()

    train_sim_d = load_yaml(args.train_sim)
    train_sim_cfg, train_model_cfg = parse_sim_config(train_sim_d)
    train_env_cfg = to_env_cfg(train_sim_cfg, train_model_cfg)

    eval_sim_d = load_yaml(args.eval_sim)
    eval_sim_cfg, eval_model_cfg = parse_sim_config(eval_sim_d)
    eval_env_cfg = to_env_cfg(eval_sim_cfg, eval_model_cfg)

    ctrl_d = load_yaml(args.controller)
    ctrl_name, controller = make_controller(ctrl_d, dt=train_env_cfg.dt)

    # type check
    from fuzzypid.controllers.rl_supervisor import SafeRLGainSupervisor

    if not isinstance(controller, SafeRLGainSupervisor):
        raise ValueError("Controller YAML must build a SafeRLGainSupervisor")

    run_name = args.run_name or f"train_{ctrl_name}"

    logger = None
    if args.wandb:
        logger = WandbLogger(WandbConfig(project="fuzzypid", mode=args.wandb_mode, enabled=True))

    train_and_eval_rl(
        train_env_cfg=train_env_cfg,
        eval_env_cfg=eval_env_cfg,
        supervisor=controller,
        train_episodes=args.train_episodes,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
        logger=logger,
        run_name=run_name,
        tags=["rl", ctrl_name],
    )


if __name__ == "__main__":
    main()
