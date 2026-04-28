from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PIDGains:
    Kp: float
    Ki: float
    Kd: float
    N: float = 25.0  # derivative filter coefficient (dirty derivative)


class PIDController:
    """Discrete PID with derivative filtering + saturation-aware anti-windup hook.

    Notes
    -----
    - Input is tracking error `e`.
    - Derivative term uses a 1st-order low-pass filter controlled by `N` ("dirty derivative").
    - Output saturation is typically handled by the environment.

    Anti-windup
    -----------
    Call `apply_anti_windup(u_applied, saturated)` **after** env.step(u).

    If the environment clipped the control, we reconcile the integrator state so that:
        u_applied ≈ P + Ki*I + D

    This is minimal and safe:
    - If Ki == 0, the integrator is not updated and anti-windup is a no-op.
    - If clipping did not occur, anti-windup is a no-op.
    """

    def __init__(self, gains: PIDGains, dt: float, integrator_limit: float = 1e6):
        self.dt = float(dt)
        self.integrator_limit = float(integrator_limit)
        self.gains = gains

        self._e_prev = 0.0
        self._I = 0.0
        self._D_filt = 0.0

        # last-step cache (for anti-windup reconciliation)
        self._last_e = 0.0
        self._last_p = 0.0
        self._last_d = 0.0
        self._last_u_raw = 0.0

    def reset(self) -> None:
        self._e_prev = 0.0
        self._I = 0.0
        self._D_filt = 0.0
        self._last_e = 0.0
        self._last_p = 0.0
        self._last_d = 0.0
        self._last_u_raw = 0.0

    def set_gains(self, gains: PIDGains) -> None:
        self.gains = gains
        # If Ki becomes zero, keep integrator from carrying stale state.
        if float(self.gains.Ki) == 0.0:
            self._I = 0.0

    def act(self, e: float) -> float:
        g = self.gains
        dt = self.dt

        e = float(e)
        self._last_e = e

        # Integrator (skip if Ki == 0)
        if float(g.Ki) != 0.0:
            self._I += e * dt
            self._I = float(np.clip(self._I, -self.integrator_limit, self.integrator_limit))
        else:
            self._I = 0.0

        # Dirty derivative on error
        de = (e - self._e_prev) / dt
        self._e_prev = e

        # 1st-order low-pass filter on derivative
        alpha = float(g.N) * dt
        self._D_filt = (alpha * de + self._D_filt) / (1.0 + alpha)

        p = float(g.Kp) * e
        d = float(g.Kd) * self._D_filt
        u = p + float(g.Ki) * self._I + d

        # cache for anti-windup reconciliation
        self._last_p = p
        self._last_d = d
        self._last_u_raw = float(u)

        return float(u)

    def apply_anti_windup(self, u_applied: float, saturated: int | bool) -> None:
        """Reconcile integrator state with saturated output (back-calculation hook).

        Call this after env.step(u) using:
            u_applied = info["u"]  (applied/clipped control)
            saturated = info["saturated"] (0/1)
        """
        g = self.gains
        if float(g.Ki) == 0.0:
            return
        if not bool(saturated):
            return

        u_applied = float(u_applied)
        u_raw = float(self._last_u_raw)

        # Only correct if clipping actually happened
        if abs(u_applied) >= abs(u_raw) - 1e-12:
            return

        # Set I so that: u_applied = p + Ki*I + d  ->  I = (u_applied - p - d)/Ki
        I_needed = (u_applied - float(self._last_p) - float(self._last_d)) / float(g.Ki)
        self._I = float(np.clip(I_needed, -self.integrator_limit, self.integrator_limit))
