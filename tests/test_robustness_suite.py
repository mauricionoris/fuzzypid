from __future__ import annotations

from fuzzypid.experiments.factory import make_controller
from fuzzypid.experiments.robustness_suite import RobustnessCase, run_robustness_suite
from fuzzypid.sim.env import DepthEnvConfig


def test_run_robustness_suite_smoke(tmp_path):
    # Simple PID controller
    _, ctrl = make_controller(
        {
            "controller": {
                "type": "pid",
                "name": "pid",
                "gains": {"Kp": 2.0, "Ki": 0.1, "Kd": 0.2, "N": 25.0},
                "anti_windup": {"integrator_limit": 5.0},
            }
        },
        dt=0.05,
    )

    base = DepthEnvConfig(dt=0.05, episode_seconds=2.0, ref_depth=1.0, u_limit=15.0)
    cases = [
        RobustnessCase(name="nominal", mass_scale=1.0, damping_scale=1.0),
        RobustnessCase(name="mass_high", mass_scale=1.5, damping_scale=1.0),
    ]

    res = run_robustness_suite(
        base_env_cfg=base,
        controller=ctrl,
        cases=cases,
        episodes_per_case=2,
        seed=123,
        logger=None,
        run_name="test_suite",
        save_traces=False,
        run_root=tmp_path,
    )

    assert res.run_dir
    assert set(res.per_case_metrics.keys()) == {"nominal", "mass_high"}
    assert len(res.per_case_metrics["nominal"]) == 2