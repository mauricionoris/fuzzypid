from __future__ import annotations

from pathlib import Path

from fuzzypid.experiments.factory import make_controller
from fuzzypid.experiments.robustness_suite import RobustnessCase
from fuzzypid.experiments.run_rl import train_and_eval_rl_domainrand
from fuzzypid.sim.env import DepthEnvConfig


def test_train_and_eval_rl_domainrand_smoke(tmp_path: Path):
    # Build a minimal rl_supervisor
    _, sup = make_controller(
        {
            "controller": {
                "type": "rl_supervisor",
                "name": "rl",
                "decision_period_s": 0.5,
                "anti_windup": {"integrator_limit": 5.0},
                "menu": [
                    {"name": "a0", "gains_source": "data/baselines/gains_pso.json"},
                    {"name": "a1", "base": "a0", "scale": 1.1},
                ],
                "rl": {
                    "lr": 0.2,
                    "gamma": 0.95,
                    "epsilon_start": 1.0,
                    "epsilon_end": 0.1,
                    "epsilon_decay_steps": 50,
                    "bins": {"abs_e": [0.1], "abs_de": [0.05]},
                    "reward": {"effort_weight": 0.01, "sat_penalty": 2.0, "switch_penalty": 0.0},
                },
            }
        },
        dt=0.05,
    )

    base = DepthEnvConfig(dt=0.05, episode_seconds=2.0, ref_depth=1.0, u_limit=15.0)
    cases = [RobustnessCase(name="nominal", mass_scale=1.0, damping_scale=1.0)]

    res = train_and_eval_rl_domainrand(
        base_env_cfg=base,
        supervisor=sup,
        eval_cases=cases,
        train_episodes=3,
        eval_episodes_per_case=1,
        seed=0,
        logger=None,
        run_name="test_domainrand",
        run_root=tmp_path,
        mass_scale_range=(0.9, 1.1),
        damping_scale_range=(0.95, 1.05),
        disturbance_kinds=("none",),
    )

    assert res.run_dir
    assert (Path(res.run_dir) / "q_table.npy").exists()