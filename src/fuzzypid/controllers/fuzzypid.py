from __future__ import annotations

from dataclasses import dataclass

from .pid import PIDController, PIDGains


@dataclass(frozen=True)
class FuzzyRules:
    e_low: float = 0.1
    e_high: float = 0.5
    de_high: float = 0.2
    kp_up: float = 1.20
    kp_down: float = 0.80
    ki_up: float = 1.20
    ki_down: float = 0.80
    kd_up: float = 1.15
    kd_down: float = 0.90
    kd_fast: float = 1.20  # additional multiplier when |de| large


class FuzzyPIDController:
    """A lightweight, interpretable Fuzzy-PID gain-scheduler.

    This is intentionally simple for v1: it applies rule-based scalings to
    a base PID gains vector. It is *not* a full fuzzy inference system, but
    it matches the typical goal: boost Kp when |e| is large, boost Ki when
    |e| is small, and boost Kd when dynamics are fast.
    """

    def __init__(self, base_gains: PIDGains, dt: float, rules: FuzzyRules = FuzzyRules()):
        self.base = base_gains
        self.rules = rules
        self.pid = PIDController(gains=base_gains, dt=dt)

    def reset(self) -> None:
        self.pid.reset()

    def act(self, e: float, de: float) -> float:
        r = self.rules
        # Decide scaling based on |e|
        ae = abs(e)
        ade = abs(de)

        if ae >= r.e_high:
            kp_s = r.kp_up
            ki_s = r.ki_down
            kd_s = r.kd_up
        elif ae <= r.e_low:
            kp_s = r.kp_down
            ki_s = r.ki_up
            kd_s = r.kd_down
        else:
            kp_s = 1.0
            ki_s = 1.0
            kd_s = 1.0

        if ade >= r.de_high:
            kd_s *= r.kd_fast

        g = PIDGains(
            Kp=self.base.Kp * kp_s,
            Ki=self.base.Ki * ki_s,
            Kd=self.base.Kd * kd_s,
            N=self.base.N,
        )
        self.pid.set_gains(g)
        return self.pid.act(e)
