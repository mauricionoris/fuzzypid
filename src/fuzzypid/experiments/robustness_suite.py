from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..logging.wandb_logger import WandbLogger
from ..metrics.summary import EpisodeMetrics, compute_episode_metrics
from ..sim.env import DepthEnv, DepthEnvConfig
from .common import Controller, append_history, history_dict, save_history_csv


@dataclass(frozen=True)
class RobustnessCase:
    """One evaluation condition for robustness testing.

    Only a small subset of env parameters is exposed to keep the suite simple and
    manuscript-friendly (aligned with mass/Zw sweeps).
    """

    name: str
    mass_scale: float = 1.0
    damping_scale: float = 1.0
    disturbance_kind: str = "none"
    disturbance_step_time: float = 5.0
    disturbance_step_value: float = 1.0
    disturbance_sinus_amp: float = 0.5
    disturbance_sinus_freq_hz: float = 0.15


@dataclass
class RobustnessSuiteResult:
    run_dir: str
    per_case_metrics: Dict[str, List[EpisodeMetrics]]


def _metrics_to_array(metrics: Sequence[EpisodeMetrics]) -> np.ndarray:
    # columns: itae, abs_error_int, effort_l2, saturation_count, overshoot, settling_time
    arr = np.zeros((len(metrics), 6), dtype=float)
    for i, m in enumerate(metrics):
        arr[i, 0] = m.itae
        arr[i, 1] = m.abs_error_int
        arr[i, 2] = m.effort_l2
        arr[i, 3] = float(m.saturation_count)
        arr[i, 4] = m.overshoot
        arr[i, 5] = m.settling_time
    return arr


def run_robustness_suite(
    base_env_cfg: DepthEnvConfig,
    controller: Controller,
    cases: Sequence[RobustnessCase],
    episodes_per_case: int = 3,
    seed: Optional[int] = 0,
    # Optional initial-condition randomization (recommended for meaningful mean±std).
    init_z0_range: Optional[tuple[float, float]] = None,
    init_v0_range: Optional[tuple[float, float]] = None,
    logger: Optional[WandbLogger] = None,
    run_name: str = "robustness_suite",
    tags: Optional[List[str]] = None,
    save_traces: bool = True,
    init_logger: bool = True,
    finish_logger: bool = True,
    run_root: str | Path = "data/runs",
) -> RobustnessSuiteResult:
    """Evaluate a controller across a small set of parametric-uncertainty cases.

    Design goal: produce manuscript-ready evidence in W&B as exportable tables
    and a few representative trace artifacts.
    """

    run_dir = Path(run_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "base_sim": asdict(base_env_cfg),
        "suite": {
            "episodes_per_case": int(episodes_per_case),
            "seed": seed,
            "cases": [asdict(c) for c in cases],
        },
    }
    if logger is not None and init_logger:
        logger.init(name=run_name, config=config, tags=tags)

    per_case: Dict[str, List[EpisodeMetrics]] = {}
    episode_rows: List[List[object]] = []
    summary_rows: List[List[object]] = []

    rng = np.random.default_rng(seed)

    for ci, case in enumerate(cases):
        env_cfg = DepthEnvConfig(
            dt=base_env_cfg.dt,
            episode_seconds=base_env_cfg.episode_seconds,
            ref_depth=base_env_cfg.ref_depth,
            u_limit=base_env_cfg.u_limit,
            mass_scale=float(case.mass_scale),
            damping_scale=float(case.damping_scale),
            disturbance_kind=str(case.disturbance_kind),
            disturbance_step_time=float(case.disturbance_step_time),
            disturbance_step_value=float(case.disturbance_step_value),
            disturbance_sinus_amp=float(case.disturbance_sinus_amp),
            disturbance_sinus_freq_hz=float(case.disturbance_sinus_freq_hz),
        )

        env = DepthEnv(env_cfg, seed=seed)
        per_case[case.name] = []
        case_dir = run_dir / case.name
        case_dir.mkdir(parents=True, exist_ok=True)

        for ep in range(int(episodes_per_case)):
            ep_seed = None if seed is None else int(seed) + 1000 * ci + ep
            z0 = 0.0 if init_z0_range is None else float(rng.uniform(init_z0_range[0], init_z0_range[1]))
            v0 = 0.0 if init_v0_range is None else float(rng.uniform(init_v0_range[0], init_v0_range[1]))
            obs = env.reset(z0=z0, v0=v0, seed=ep_seed)
            controller.reset(obs)

            h = history_dict()
            done = False
            while not done:
                u = controller.act(obs)
                obs_next, done, info = env.step(u)
                append_history(h, obs_next, u=float(info["u"]), saturated=float(info.get("saturated", 0.0)))

                window_logs = controller.observe(obs_next, info, done)
                if logger is not None and window_logs is not None:
                    # Prefix to disambiguate from other scripts.
                    logger.log({f"{case.name}/" + k: v for k, v in window_logs.items()})
                obs = obs_next

            m = compute_episode_metrics(h)
            per_case[case.name].append(m)

            episode_rows.append(
                [
                    case.name,
                    ep,
                    float(case.mass_scale),
                    float(case.damping_scale),
                    str(case.disturbance_kind),
                    m.itae,
                    m.abs_error_int,
                    m.effort_l2,
                    m.saturation_count,
                    m.overshoot,
                    m.settling_time,
                ]
            )

            if save_traces and ep in (0,):
                csv_path = save_history_csv(case_dir / f"episode_{ep:03d}.csv", h)
                if logger is not None:
                    logger.save_artifact_from_files(
                        name=f"{run_name}_{case.name}_trace_ep{ep:03d}",
                        filepaths=[csv_path],
                        artifact_type="trace",
                    )

        # Case summary
        arr = _metrics_to_array(per_case[case.name])
        mean = np.mean(arr, axis=0)
        std = np.std(arr, axis=0, ddof=1) if len(arr) > 1 else np.zeros_like(mean)
        summary_rows.append(
            [
                case.name,
                float(case.mass_scale),
                float(case.damping_scale),
                str(case.disturbance_kind),
                float(mean[0]),
                float(std[0]),
                float(mean[1]),
                float(std[1]),
                float(mean[2]),
                float(std[2]),
                float(mean[3]),
                float(std[3]),
                float(mean[4]),
                float(std[4]),
                float(mean[5]),
                float(std[5]),
            ]
        )

        if logger is not None:
            logger.log(
                {
                    f"robustness/{case.name}/itae_mean": float(mean[0]),
                    f"robustness/{case.name}/itae_std": float(std[0]),
                }
            )

    # Tables for manuscript extraction
    if logger is not None:
        logger.log_table(
            key="robustness/episodes_table",
            columns=[
                "case",
                "episode",
                "mass_scale",
                "damping_scale",
                "disturbance",
                "itae",
                "abs_error_int",
                "effort_l2",
                "saturation_count",
                "overshoot",
                "settling_time",
            ],
            rows=episode_rows,
        )
        logger.log_table(
            key="robustness/summary_table",
            columns=[
                "case",
                "mass_scale",
                "damping_scale",
                "disturbance",
                "itae_mean",
                "itae_std",
                "abs_error_int_mean",
                "abs_error_int_std",
                "effort_l2_mean",
                "effort_l2_std",
                "saturation_count_mean",
                "saturation_count_std",
                "overshoot_mean",
                "overshoot_std",
                "settling_time_mean",
                "settling_time_std",
            ],
            rows=summary_rows,
        )

        # Persist summaries as artifacts for convenient reuse in the manuscript.
        summary_json = {
            "episodes_table": episode_rows,
            "summary_table": summary_rows,
        }
        json_path = run_dir / "robustness_summary.json"
        logger.save_json(json_path, summary_json)
        logger.save_artifact_from_files(name=f"{run_name}_robustness_summary", filepaths=[str(json_path)])
        if finish_logger:
            logger.finish()

    return RobustnessSuiteResult(run_dir=str(run_dir), per_case_metrics=per_case)
