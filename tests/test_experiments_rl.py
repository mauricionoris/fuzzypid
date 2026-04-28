import numpy as np

from fuzzypid.controllers.pid import PIDGains
from fuzzypid.controllers.baseline_sets import MenuAction
from fuzzypid.controllers.rl_supervisor import SafeRLGainSupervisor, RLSupervisorConfig
from fuzzypid.rl.qlearning import QLearningConfig
from fuzzypid.rl.discretizers import StateDiscretizer
from fuzzypid.experiments.run_rl import train_and_eval_rl
from fuzzypid.sim.env import DepthEnvConfig


def test_train_and_eval_rl_updates_q_table(tmp_path):
    # Small, fast setup
    train_cfg = DepthEnvConfig(dt=0.05, episode_seconds=1.0, ref_depth=1.0, u_limit=1.0, mass_scale=1.2, disturbance_kind="step_current")
    eval_cfg = DepthEnvConfig(dt=0.05, episode_seconds=1.0, ref_depth=1.0, u_limit=1.0)

    menu = [
        MenuAction("a0", PIDGains(Kp=2.0, Ki=0.3, Kd=0.1, N=20.0)),
        MenuAction("a1", PIDGains(Kp=2.2, Ki=0.33, Kd=0.12, N=20.0)),
    ]

    sup = SafeRLGainSupervisor(
        menu=menu,
        dt=train_cfg.dt,
        cfg=RLSupervisorConfig(decision_period_s=0.25, lam_effort=0.01, mu_saturation=1.0),
        q_cfg=QLearningConfig(lr=0.2, gamma=0.9, epsilon_start=0.5, epsilon_end=0.1, epsilon_decay_steps=20),
        discretizer=StateDiscretizer(e_edges=(0.2, 0.6), de_edges=(0.2,)),
        seed=0,
    )

    Q_before = sup.q.Q.copy()

    res = train_and_eval_rl(
        train_env_cfg=train_cfg,
        eval_env_cfg=eval_cfg,
        supervisor=sup,
        train_episodes=5,
        eval_episodes=2,
        seed=0,
        logger=None,
        run_name="test_rl",
        run_root=tmp_path,
    )

    assert len(res.train_metrics) == 5
    assert len(res.eval_metrics) == 2

    Q_after = sup.q.Q
    assert np.any(np.abs(Q_after - Q_before) > 1e-8)
