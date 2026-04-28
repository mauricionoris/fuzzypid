from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..controllers.rl_supervisor import SafeRLGainSupervisor
from ..logging.wandb_logger import WandbLogger
from ..metrics.summary import EpisodeMetrics, compute_episode_metrics
from ..sim.env import DepthEnv, DepthEnvConfig
from .common import history_dict, append_history, save_history_csv


@dataclass
class RLRunResult:
    run_dir: str
    train_metrics: List[EpisodeMetrics]
    eval_metrics: List[EpisodeMetrics]


def train_and_eval_rl(
    train_env_cfg: DepthEnvConfig,
    eval_env_cfg: DepthEnvConfig,
    supervisor: SafeRLGainSupervisor,
    train_episodes: int = 50,
    eval_episodes: int = 5,
    seed: Optional[int] = None,
    init_z0_range: Optional[tuple[float, float]] = None,
    init_v0_range: Optional[tuple[float, float]] = None,
    logger: Optional[WandbLogger] = None,
    run_name: str = "rl_supervisor",
    tags: Optional[List[str]] = None,
    run_root: str | Path = "data/runs",
) -> RLRunResult:
    run_dir = Path(run_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_env = DepthEnv(train_env_cfg, seed=seed)
    eval_env = DepthEnv(eval_env_cfg, seed=None if seed is None else seed + 1234)

    config = {
        "train_sim": asdict(train_env_cfg),
        "eval_sim": asdict(eval_env_cfg),
        "rl": {
            "decision_period_s": supervisor.cfg.decision_period_s,
            "lam_effort": supervisor.cfg.lam_effort,
            "mu_saturation": supervisor.cfg.mu_saturation,
            "switch_penalty": getattr(supervisor.cfg, "switch_penalty", 0.0),
            "min_dwell_windows": getattr(supervisor.cfg, "min_dwell_windows", 1),
            "n_actions": len(supervisor.menu),
            "n_states": supervisor.discretizer.n_states(),
        },
        "run": {"train_episodes": int(train_episodes), "eval_episodes": int(eval_episodes), "seed": seed},
        "menu": [
            {"name": a.name, "gains": {"Kp": a.gains.Kp, "Ki": a.gains.Ki, "Kd": a.gains.Kd, "N": a.gains.N}}
            for a in supervisor.menu
        ],
    }

    if logger is not None:
        logger.init(name=run_name, config=config, tags=tags)

    rng = np.random.default_rng(seed)

    # --- training ---
    supervisor.set_training(True)
    train_rows = []
    train_metrics: List[EpisodeMetrics] = []

    for ep in range(int(train_episodes)):
        z0 = 0.0 if init_z0_range is None else float(rng.uniform(init_z0_range[0], init_z0_range[1]))
        v0 = 0.0 if init_v0_range is None else float(rng.uniform(init_v0_range[0], init_v0_range[1]))
        obs = train_env.reset(z0=z0, v0=v0, seed=None if seed is None else seed + ep)
        supervisor.reset(obs)
        h = history_dict()
        # Per-episode evidence: action histogram + switching behavior
        action_counts = {a.name: 0 for a in supervisor.menu}
        n_windows = 0
        n_switches = 0
        done = False
        while not done:
            u = supervisor.act(obs)
            obs_next, done, info = train_env.step(u)
            append_history(h, obs_next, u=float(info["u"]), saturated=float(info.get("saturated", 0.0)))

            window_logs = supervisor.observe(obs_next, info, done)
            if window_logs is not None:
                # window_logs is emitted only at window boundaries
                n_windows += 1
                n_switches += int(float(window_logs.get("window/switched", 0.0)) > 0.0)
                action_counts[supervisor.last_action_name] = action_counts.get(supervisor.last_action_name, 0) + 1
            if logger is not None and window_logs is not None:
                window_logs = dict(window_logs)
                window_logs["train/epsilon"] = supervisor.q.epsilon()
                window_logs["train/action_name"] = supervisor.last_action_name
                logger.log(window_logs)

            obs = obs_next

        m = compute_episode_metrics(h)
        train_metrics.append(m)
        train_rows.append([ep, m.itae, m.abs_error_int, m.effort_l2, m.saturation_count])

        if logger is not None:
            extra = {
                "train/episode_windows": float(n_windows),
                "train/episode_switch_rate": float(n_switches / max(1, n_windows)),
            }
            # Make action histogram exportable as a flat dict
            for k, v in action_counts.items():
                extra[f"train/action_count/{k}"] = float(v)
            logger.log(
                {
                    "train/episode_itae": m.itae,
                    "train/episode_abs_error_int": m.abs_error_int,
                    "train/episode_effort_l2": m.effort_l2,
                    "train/episode_saturation_count": m.saturation_count,
                    **extra,
                },
                step=ep,
            )

    if logger is not None:
        logger.log_table(
            key="train/episodes_table",
            columns=["episode", "itae", "abs_error_int", "effort_l2", "saturation_count"],
            rows=train_rows,
        )

    # save q-table
    q_path = run_dir / "q_table.npy"
    np.save(q_path, supervisor.q.Q)
    if logger is not None:
        logger.save_artifact_from_files(name=f"{run_name}_qtable", filepaths=[str(q_path)], artifact_type="model")

    # --- evaluation ---
    supervisor.set_training(False)
    eval_rows = []
    eval_metrics: List[EpisodeMetrics] = []

    for ep in range(int(eval_episodes)):
        z0 = 0.0 if init_z0_range is None else float(rng.uniform(init_z0_range[0], init_z0_range[1]))
        v0 = 0.0 if init_v0_range is None else float(rng.uniform(init_v0_range[0], init_v0_range[1]))
        obs = eval_env.reset(z0=z0, v0=v0, seed=None if seed is None else seed + 9000 + ep)
        supervisor.reset(obs)
        h = history_dict()
        action_counts = {a.name: 0 for a in supervisor.menu}
        n_windows = 0
        n_switches = 0
        done = False
        while not done:
            u = supervisor.act(obs)
            obs_next, done, info = eval_env.step(u)
            append_history(h, obs_next, u=float(info["u"]), saturated=float(info.get("saturated", 0.0)))
            # update internal window state but no learning
            window_logs = supervisor.observe(obs_next, info, done)
            if window_logs is not None:
                n_windows += 1
                n_switches += int(float(window_logs.get("window/switched", 0.0)) > 0.0)
                action_counts[supervisor.last_action_name] = action_counts.get(supervisor.last_action_name, 0) + 1
            obs = obs_next

        m = compute_episode_metrics(h)
        eval_metrics.append(m)
        eval_rows.append([ep, m.itae, m.abs_error_int, m.effort_l2, m.saturation_count, m.overshoot, m.settling_time])

        csv_path = save_history_csv(run_dir / f"eval_episode_{ep:03d}.csv", h)
        if logger is not None and ep in (0, int(eval_episodes) - 1):
            logger.save_artifact_from_files(
                name=f"{run_name}_eval_trace_ep{ep:03d}",
                filepaths=[csv_path],
                artifact_type="trace",
            )

        if logger is not None:
            extra = {
                "eval/episode_windows": float(n_windows),
                "eval/episode_switch_rate": float(n_switches / max(1, n_windows)),
            }
            for k, v in action_counts.items():
                extra[f"eval/action_count/{k}"] = float(v)
            logger.log(
                {
                    "eval/episode_itae": m.itae,
                    "eval/episode_abs_error_int": m.abs_error_int,
                    "eval/episode_effort_l2": m.effort_l2,
                    "eval/episode_saturation_count": m.saturation_count,
                    "eval/episode_overshoot": m.overshoot,
                    "eval/episode_settling_time": m.settling_time,
                    **extra,
                },
                step=ep,
            )

    if logger is not None:
        logger.log_table(
            key="eval/episodes_table",
            columns=[
                "episode",
                "itae",
                "abs_error_int",
                "effort_l2",
                "saturation_count",
                "overshoot",
                "settling_time",
            ],
            rows=eval_rows,
        )

        # Save summary json for manuscript extraction
        summary_path = run_dir / "summary.json"
        logger.save_json(summary_path, {"train": train_rows, "eval": eval_rows})
        logger.save_artifact_from_files(name=f"{run_name}_summary", filepaths=[str(summary_path)], artifact_type="evidence")
        logger.finish()

    return RLRunResult(run_dir=str(run_dir), train_metrics=train_metrics, eval_metrics=eval_metrics)


def train_and_eval_rl_domainrand(
    base_env_cfg: DepthEnvConfig,
    supervisor: SafeRLGainSupervisor,
    eval_cases,
    train_episodes: int = 100,
    eval_episodes_per_case: int = 3,
    seed: Optional[int] = None,
    init_z0_range: Optional[tuple[float, float]] = None,
    init_v0_range: Optional[tuple[float, float]] = None,
    logger: Optional[WandbLogger] = None,
    run_name: str = "rl_supervisor_domainrand",
    tags: Optional[List[str]] = None,
    run_root: str | Path = "data/runs",
    mass_scale_range: tuple[float, float] = (0.85, 1.50),
    damping_scale_range: tuple[float, float] = (0.90, 1.10),
    disturbance_kinds: tuple[str, ...] = ("none", "step", "sinus"),
    # Optional curriculum: train on a smaller setpoint to avoid early saturation.
    train_ref_depth: Optional[float] = None,
) -> RLRunResult:
    """Train the safe RL supervisor under domain randomization.

    Motivation (manuscript-aligned): robustness tests show stronger sensitivity
    to mass than to Zw (damping). Training across a spread of mass/damping
    conditions yields a policy that can choose among pre-vetted gain sets when
    dynamics drift.

    Notes:
      - This keeps your PID(-PSO/GWO) core unchanged; RL only selects a gain set.
      - Evaluation is performed as a robustness suite with exportable W&B tables.
    """

    from .robustness_suite import run_robustness_suite

    run_dir = Path(run_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    config = {
        "base_sim": asdict(base_env_cfg),
        "domain_randomization": {
            "mass_scale_range": list(mass_scale_range),
            "damping_scale_range": list(damping_scale_range),
            "disturbance_kinds": list(disturbance_kinds),
        },
        "curriculum": {
            "train_ref_depth": float(base_env_cfg.ref_depth if train_ref_depth is None else train_ref_depth),
            "eval_ref_depth": float(base_env_cfg.ref_depth),
        },
        "rl": {
            "decision_period_s": supervisor.cfg.decision_period_s,
            "lam_effort": supervisor.cfg.lam_effort,
            "mu_saturation": supervisor.cfg.mu_saturation,
            "switch_penalty": getattr(supervisor.cfg, "switch_penalty", 0.0),
            "min_dwell_windows": getattr(supervisor.cfg, "min_dwell_windows", 1),
            "n_actions": len(supervisor.menu),
            "n_states": supervisor.discretizer.n_states(),
        },
        "run": {
            "train_episodes": int(train_episodes),
            "eval_episodes_per_case": int(eval_episodes_per_case),
            "seed": seed,
        },
        "menu": [
            {"name": a.name, "gains": {"Kp": a.gains.Kp, "Ki": a.gains.Ki, "Kd": a.gains.Kd, "N": a.gains.N}}
            for a in supervisor.menu
        ],
    }

    if logger is not None:
        logger.init(name=run_name, config=config, tags=tags)

    # --- training (domain randomized) ---
    supervisor.set_training(True)
    train_metrics: List[EpisodeMetrics] = []
    train_rows = []

    for ep in range(int(train_episodes)):
        ms = float(rng.uniform(mass_scale_range[0], mass_scale_range[1]))
        ds = float(rng.uniform(damping_scale_range[0], damping_scale_range[1]))
        dk = str(rng.choice(list(disturbance_kinds)))

        env_cfg = DepthEnvConfig(
            dt=base_env_cfg.dt,
            episode_seconds=base_env_cfg.episode_seconds,
            ref_depth=float(base_env_cfg.ref_depth if train_ref_depth is None else train_ref_depth),
            u_limit=base_env_cfg.u_limit,
            mass_scale=ms,
            damping_scale=ds,
            disturbance_kind=dk,
            disturbance_step_time=base_env_cfg.disturbance_step_time,
            disturbance_step_value=base_env_cfg.disturbance_step_value,
            disturbance_sinus_amp=base_env_cfg.disturbance_sinus_amp,
            disturbance_sinus_freq_hz=base_env_cfg.disturbance_sinus_freq_hz,
        )
        env = DepthEnv(env_cfg, seed=None if seed is None else int(seed) + 10000 + ep)

        z0 = 0.0 if init_z0_range is None else float(rng.uniform(init_z0_range[0], init_z0_range[1]))
        v0 = 0.0 if init_v0_range is None else float(rng.uniform(init_v0_range[0], init_v0_range[1]))
        obs = env.reset(z0=z0, v0=v0, seed=None if seed is None else int(seed) + ep)
        supervisor.reset(obs)

        h = history_dict()
        done = False
        while not done:
            u = supervisor.act(obs)
            obs_next, done, info = env.step(u)
            append_history(h, obs_next, u=float(info["u"]), saturated=float(info.get("saturated", 0.0)))

            window_logs = supervisor.observe(obs_next, info, done)
            if logger is not None and window_logs is not None:
                wl = dict(window_logs)
                wl.update({"train/epsilon": supervisor.q.epsilon(), "train/action_name": supervisor.last_action_name})
                wl.update({"train/mass_scale": ms, "train/damping_scale": ds})
                logger.log(wl)
            obs = obs_next

        m = compute_episode_metrics(h)
        train_metrics.append(m)
        train_rows.append([ep, ms, ds, dk, m.itae, m.abs_error_int, m.effort_l2, m.saturation_count])

        if logger is not None:
            logger.log(
                {
                    "train/episode_itae": m.itae,
                    "train/episode_abs_error_int": m.abs_error_int,
                    "train/episode_effort_l2": m.effort_l2,
                    "train/episode_saturation_count": m.saturation_count,
                    "train/episode_mass_scale": ms,
                    "train/episode_damping_scale": ds,
                },
                step=ep,
            )

    if logger is not None:
        logger.log_table(
            key="train/episodes_table",
            columns=[
                "episode",
                "mass_scale",
                "damping_scale",
                "disturbance",
                "itae",
                "abs_error_int",
                "effort_l2",
                "saturation_count",
            ],
            rows=train_rows,
        )

    # Save q-table
    q_path = run_dir / "q_table.npy"
    np.save(q_path, supervisor.q.Q)
    if logger is not None:
        logger.save_artifact_from_files(name=f"{run_name}_qtable", filepaths=[str(q_path)], artifact_type="model")

    # --- evaluation: robustness suite on fixed cases ---
    supervisor.set_training(False)
    suite_result = run_robustness_suite(
        base_env_cfg=base_env_cfg,
        controller=supervisor,
        cases=eval_cases,
        episodes_per_case=int(eval_episodes_per_case),
        seed=seed,
        init_z0_range=init_z0_range,
        init_v0_range=init_v0_range,
        logger=logger,
        run_name=f"{run_name}_robustness",
        tags=["robustness"],
        save_traces=True,
        init_logger=False,
        finish_logger=False,
        run_root=run_root,
    )

    # Save a compact run-level summary
    if logger is not None:
        summary_path = run_dir / "summary.json"
        logger.save_json(
            summary_path,
            {
                "train": train_rows,
                "eval_cases": [asdict(c) for c in eval_cases],
                "robustness_run_dir": suite_result.run_dir,
            },
        )
        logger.save_artifact_from_files(name=f"{run_name}_summary", filepaths=[str(summary_path)], artifact_type="evidence")
        logger.finish()

    # Flatten evaluation metrics into a list (for compatibility with RLRunResult)
    eval_metrics: List[EpisodeMetrics] = []
    for _, ms in suite_result.per_case_metrics.items():
        eval_metrics.extend(ms)

    return RLRunResult(run_dir=str(run_dir), train_metrics=train_metrics, eval_metrics=eval_metrics)
