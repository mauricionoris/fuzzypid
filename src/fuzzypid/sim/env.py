from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np

from .disturbances import DisturbanceProfile
from .rov_depth_model import ROVDepthModel, DepthModelParams
from .sensors import SensorNoise


@dataclass
class DepthEnvConfig:
    dt: float
    episode_seconds: float
    ref_depth: float
    u_limit: float
    mass_scale: float = 1.0
    damping_scale: float = 1.0
    disturbance_kind: str = "none"
    disturbance_step_time: float = 5.0
    disturbance_step_value: float = 1.0
    disturbance_sinus_amp: float = 0.5
    disturbance_sinus_freq_hz: float = 0.15
    sensor_noise: SensorNoise = SensorNoise()


class DepthEnv:
    """Gym-like environment for depth tracking with continuous control input u."""

    def __init__(self, cfg: DepthEnvConfig, seed: Optional[int] = None):
        self.cfg = cfg
        base_params = DepthModelParams()
        self.model = ROVDepthModel(
            DepthModelParams(
                mass=base_params.mass * cfg.mass_scale,
                damping=base_params.damping * cfg.damping_scale,
            )
        )
        self.dist = DisturbanceProfile(
            kind=cfg.disturbance_kind,
            step_time=cfg.disturbance_step_time,
            step_value=cfg.disturbance_step_value,
            sinus_amp=cfg.disturbance_sinus_amp,
            sinus_freq_hz=cfg.disturbance_sinus_freq_hz,
        )
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.e_prev = 0.0
        self.saturated_prev = 0

    @property
    def max_steps(self) -> int:
        return int(np.ceil(self.cfg.episode_seconds / self.cfg.dt))

    def reset(self, z0: float = 0.0, v0: float = 0.0, seed: Optional[int] = None) -> Dict[str, float]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.model.reset(z0=z0, v0=v0)
        self.t = 0.0
        self.e_prev = self.cfg.ref_depth - self.model.z
        self.saturated_prev = 0
        return self._observe(u=0.0)

    def step(self, u: float) -> Tuple[Dict[str, float], bool, Dict[str, float]]:
        dt = self.cfg.dt
        u_clip = float(np.clip(u, -self.cfg.u_limit, self.cfg.u_limit))
        saturated = int(abs(u_clip - u) > 1e-12)
        d = float(self.dist.value(self.t))

        z, v = self.model.step(u=u_clip, d=d, dt=dt)
        self.t += dt

        obs = self._observe(u=u_clip)
        obs["saturated"] = saturated

        done = self.t >= (self.cfg.episode_seconds - 1e-12)
        info = {
            "u": u_clip,
            "u_raw": float(u),
            "dist": d,
            "t": self.t,
            "saturated": float(saturated),
        }
        self.saturated_prev = saturated
        return obs, done, info

    def _observe(self, u: float) -> Dict[str, float]:
        z_meas, v_meas = self.cfg.sensor_noise.apply(self.model.z, self.model.v, self.rng)
        e = self.cfg.ref_depth - z_meas
        de = (e - self.e_prev) / self.cfg.dt
        self.e_prev = e
        return {
            "t": float(self.t),
            "z": float(z_meas),
            "v": float(v_meas),
            "z_ref": float(self.cfg.ref_depth),
            "e": float(e),
            "de": float(de),
            "u": float(u),
            "saturated": float(self.saturated_prev),
        }
