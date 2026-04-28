from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DepthModelParams:
    """Simple 2nd-order vertical (heave) model.

    State: z (depth, m), v (vertical speed, m/s).
    Dynamics (continuous-time):
        z_dot = v
        v_dot = (u + d(t) - c*v) / m

    This is a deliberately simple, stable model suitable for controller
    comparisons and RL-supervisor experiments.
    """

    mass: float = 50.0
    damping: float = 20.0


class ROVDepthModel:
    def __init__(self, params: DepthModelParams):
        self.params = params
        self.z = 0.0
        self.v = 0.0

    def reset(self, z0: float = 0.0, v0: float = 0.0) -> None:
        self.z = float(z0)
        self.v = float(v0)

    def step(self, u: float, d: float, dt: float) -> tuple[float, float]:
        """Euler integration."""
        m = self.params.mass
        c = self.params.damping

        z_dot = self.v
        v_dot = (u + d - c * self.v) / m

        self.z = self.z + dt * z_dot
        self.v = self.v + dt * v_dot
        return self.z, self.v
