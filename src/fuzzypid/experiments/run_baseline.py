from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..logging.wandb_logger import WandbLogger
from ..metrics.summary import EpisodeMetrics, compute_episode_metrics
from ..sim.env import DepthEnv, DepthEnvConfig
from .common import Controller, history_dict, append_history, save_history_csv


@dataclass
class BaselineRunResult:
    run_dir: str
    episode_metrics: List[EpisodeMetrics]


def run_baseline(
    env_cfg: DepthEnvConfig,
    controller: Controller,
    episodes: int = 3,
    seed: Optional[int] = None,
    # Optional initial-condition randomization to produce statistically meaningful runs.
    init_z0_range: Optional[tuple[float, float]] = None,
    init_v0_range: Optional[tuple[float, float]] = None,
    logger: Optional[WandbLogger] = None,
    run_name: str = "baseline",
    tags: Optional[List[str]] = None,
    save_traces: bool = True,
    run_root: str | Path = "data/runs",
) -> BaselineRunResult:
    run_dir = Path(run_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    env = DepthEnv(env_cfg, seed=seed)

    config = {
        "sim": asdict(env_cfg),
        "run": {"episodes": int(episodes), "seed": seed, "name": run_name},
    }
    if logger is not None:
        logger.init(name=run_name, config=config, tags=tags)

    ep_rows = []
    metrics_list: List[EpisodeMetrics] = []

    rng = np.random.default_rng(seed)

    for ep in range(int(episodes)):
        z0 = 0.0 if init_z0_range is None else float(rng.uniform(init_z0_range[0], init_z0_range[1]))
        v0 = 0.0 if init_v0_range is None else float(rng.uniform(init_v0_range[0], init_v0_range[1]))

        obs = env.reset(z0=z0, v0=v0, seed=None if seed is None else seed + ep)
        controller.reset(obs)

        h = history_dict()
        done = False
        while not done:
            u = controller.act(obs)
            obs_next, done, info = env.step(u)
            # record trace after step
            append_history(h, obs_next, u=float(info["u"]), saturated=float(info.get("saturated", 0.0)))

            # controller update hook (e.g., RL)
            window_logs = controller.observe(obs_next, info, done)
            if logger is not None and window_logs is not None:
                logger.log(window_logs)

            obs = obs_next

        m = compute_episode_metrics(h)
        metrics_list.append(m)

        ep_rows.append(
            [
                ep,
                m.itae,
                m.abs_error_int,
                m.effort_l2,
                m.saturation_count,
                m.overshoot,
                m.settling_time,
            ]
        )

        if logger is not None:
            logger.log(
                {
                    "episode/itae": m.itae,
                    "episode/abs_error_int": m.abs_error_int,
                    "episode/effort_l2": m.effort_l2,
                    "episode/saturation_count": m.saturation_count,
                    "episode/overshoot": m.overshoot,
                    "episode/settling_time": m.settling_time,
                },
                step=ep,
            )

        if save_traces:
            csv_path = save_history_csv(run_dir / f"episode_{ep:03d}.csv", h)
            if logger is not None and ep in (0, episodes - 1):
                # Log representative traces as artifacts for the manuscript
                logger.save_artifact_from_files(
                    name=f"{run_name}_trace_ep{ep:03d}",
                    filepaths=[csv_path],
                    artifact_type="trace",
                )

    # Episode summary table for W&B (easy to export to manuscript)
    if logger is not None:
        logger.log_table(
            key="episodes/table",
            columns=[
                "episode",
                "itae",
                "abs_error_int",
                "effort_l2",
                "saturation_count",
                "overshoot",
                "settling_time",
            ],
            rows=ep_rows,
        )
        logger.save_json(run_dir / "summary.json", {"episodes": ep_rows})
        logger.save_artifact_from_files(name=f"{run_name}_summary", filepaths=[str(run_dir / "summary.json")])
        logger.finish()

    return BaselineRunResult(run_dir=str(run_dir), episode_metrics=metrics_list)
