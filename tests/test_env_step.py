from fuzzypid.sim.env import DepthEnv, DepthEnvConfig


def test_env_step_and_done():
    cfg = DepthEnvConfig(dt=0.1, episode_seconds=0.5, ref_depth=1.0, u_limit=1.0)
    env = DepthEnv(cfg, seed=123)
    obs = env.reset(z0=0.0, v0=0.0)
    assert set(obs.keys()) >= {"t", "z", "v", "z_ref", "e", "de", "u", "saturated"}

    done = False
    steps = 0
    while not done:
        obs, done, info = env.step(0.0)
        steps += 1
    assert steps >= 1


def test_env_saturation_flag():
    cfg = DepthEnvConfig(dt=0.1, episode_seconds=0.2, ref_depth=1.0, u_limit=1.0)
    env = DepthEnv(cfg, seed=0)
    env.reset()
    obs, done, info = env.step(10.0)
    assert info["u"] == 1.0
    assert int(info["saturated"]) == 1
