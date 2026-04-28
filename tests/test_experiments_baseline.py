from fuzzypid.controllers.pid import PIDController, PIDGains
from fuzzypid.experiments.common import PIDPolicy
from fuzzypid.experiments.run_baseline import run_baseline
from fuzzypid.sim.env import DepthEnvConfig


def test_run_baseline_pid_produces_metrics(tmp_path):
    env_cfg = DepthEnvConfig(dt=0.05, episode_seconds=1.0, ref_depth=1.0, u_limit=1.0)
    pid = PIDController(PIDGains(Kp=2.0, Ki=0.3, Kd=0.1, N=20.0), dt=env_cfg.dt)
    ctrl = PIDPolicy(pid)

    res = run_baseline(
        env_cfg=env_cfg,
        controller=ctrl,
        episodes=2,
        seed=0,
        logger=None,
        run_name="test_baseline",
        run_root=tmp_path,
    )

    assert len(res.episode_metrics) == 2
    assert res.episode_metrics[0].itae >= 0.0
