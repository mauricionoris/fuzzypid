from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from ..rl.discretizers import StateDiscretizer
from ..rl.qlearning import TabularQLearner, QLearningConfig
from .baseline_sets import MenuAction
from .pid import PIDController, PIDGains


@dataclass
class RLSupervisorConfig:
    decision_period_s: float = 1.0
    lam_effort: float = 0.01
    mu_saturation: float = 5.0
    # Penalize changing the gain set too often (reduces chatter in gain scheduling).
    switch_penalty: float = 0.0
    # Minimum number of decision windows to hold a selected action before switching.
    min_dwell_windows: int = 1
    # Safety: force Ki=0 for all RL-selected gain sets (avoids integrator windup under saturation).
    force_ki_zero: bool = True


class SafeRLGainSupervisor:
    """Safe RL supervisor that selects among a small menu of pre-vetted gain sets.

    RL does NOT directly output u; it only chooses a gains profile for the PID.

    Safety choices in this implementation:
    - By default (force_ki_zero=True), Ki is set to 0 for all actions.
    - We keep an anti-windup hook for completeness (no-op if Ki==0).
    """

    def __init__(
        self,
        menu: List[MenuAction],
        dt: float,
        cfg: RLSupervisorConfig = RLSupervisorConfig(),
        q_cfg: QLearningConfig = QLearningConfig(),
        discretizer: StateDiscretizer = StateDiscretizer(),
        seed: Optional[int] = None,
    ):
        if len(menu) < 2:
            raise ValueError("Menu must contain at least 2 actions")
        self.menu = menu
        self.dt = float(dt)
        self.cfg = cfg
        self.discretizer = discretizer
        self.decision_steps = max(1, int(round(cfg.decision_period_s / dt)))

        self.q = TabularQLearner(n_states=discretizer.n_states(), n_actions=len(menu), cfg=q_cfg, seed=seed)
        self.pid = PIDController(gains=menu[0].gains, dt=dt)

        self.training = True
        self._step_in_window = 0
        self._err_int = 0.0
        self._effort_int = 0.0
        self._sat_count = 0

        self._s = 0
        self._a = 0
        self._last_action_name = menu[0].name
        self._dwell_remaining = 0

    def set_training(self, training: bool) -> None:
        self.training = bool(training)

    @property
    def last_action_name(self) -> str:
        return self._last_action_name

    def reset(self, obs: Dict[str, float]) -> None:
        self.pid.reset()
        self._step_in_window = 0
        self._err_int = 0.0
        self._effort_int = 0.0
        self._sat_count = 0
        self._dwell_remaining = 0

        self._s, _ = self.discretizer.encode(
            e=float(obs["e"]),
            de=float(obs["de"]),
            saturated=int(obs.get("saturated", 0)),
        )
        self._a = self.q.select_action(self._s, eval_mode=not self.training)
        self._apply_action(self._a)

    def act(self, obs: Dict[str, float]) -> float:
        e = float(obs["e"])
        return self.pid.act(e)

    def observe(self, obs_next: Dict[str, float], info: Dict[str, float], done: bool) -> Optional[Dict[str, float]]:
        """Update internal RL state at window boundaries.

        Returns a dict with window-level logs when a window closes, else None.
        """
        e = float(obs_next["e"])
        u_applied = float(info["u"])
        sat = int(info.get("saturated", 0))

        # Anti-windup reconciliation (safe no-op if Ki==0)
        try:
            self.pid.apply_anti_windup(u_applied=u_applied, saturated=sat)
        except Exception:
            pass

        self._err_int += abs(e) * self.dt
        self._effort_int += (u_applied * u_applied) * self.dt
        self._sat_count += sat

        self._step_in_window += 1
        window_closed = (self._step_in_window >= self.decision_steps) or bool(done)
        if not window_closed:
            return None

        r = -self._err_int - self.cfg.lam_effort * self._effort_int - self.cfg.mu_saturation * float(self._sat_count)

        s2, _ = self.discretizer.encode(
            e=float(obs_next["e"]),
            de=float(obs_next["de"]),
            saturated=int(obs_next.get("saturated", 0)),
        )

        a_prev = int(self._a)
        if bool(done):
            a_next = a_prev
        elif self._dwell_remaining > 0:
            a_next = a_prev
            self._dwell_remaining -= 1
        else:
            a_next = int(self.q.select_action(s2, eval_mode=not self.training))
            if a_next != a_prev and self.cfg.switch_penalty > 0.0:
                r -= float(self.cfg.switch_penalty)
            if a_next != a_prev:
                self._dwell_remaining = max(0, int(self.cfg.min_dwell_windows) - 1)

        if self.training:
            self.q.update(self._s, a_prev, r, s2, done=bool(done))

        self._s = s2
        self._a = int(a_next)
        self._apply_action(self._a)

        logs = {
            "window/reward": float(r),
            "window/abs_error_int": float(self._err_int),
            "window/effort_int": float(self._effort_int),
            "window/saturation_count": float(self._sat_count),
            "window/action": float(self._a),
            "window/switched": float(1.0 if int(a_next) != int(a_prev) else 0.0),
            "window/dwell_remaining": float(self._dwell_remaining),
        }

        self._step_in_window = 0
        self._err_int = 0.0
        self._effort_int = 0.0
        self._sat_count = 0
        return logs

    def _apply_action(self, a: int) -> None:
        a = int(a)
        base = self.menu[a].gains

        if bool(self.cfg.force_ki_zero):
            g = PIDGains(Kp=float(base.Kp), Ki=0.0, Kd=float(base.Kd), N=float(base.N))
        else:
            g = base

        self.pid.set_gains(g)
        self._last_action_name = self.menu[a].name
