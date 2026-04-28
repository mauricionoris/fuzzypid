# src/fuzzypid/sim/disturbances.py
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class Disturbance:
    """
    Disturbance profile used by the environment.

    Canonical kinds:
      - "none"
      - "step_current"
      - "sinus_current"

    Aliases accepted:
      - step, current_step -> step_current
      - sin, sine, sinus, sinusoidal, sine_current -> sinus_current

    Backward-compatible args expected by older tests/code:
      - step_time       (alias of start)
      - step_value      (alias of amplitude)
      - sinus_amp       (alias of amplitude)
      - sinus_freq_hz   (sets omega = 2*pi*freq_hz)
    """
    kind: str = "none"

    # Canonical
    amplitude: float = 0.0
    start: float = 0.0

    # Old/compat
    step_time: float | None = None
    step_value: float | None = None
    sinus_amp: float | None = None
    sinus_freq_hz: float | None = None

    # Sinus parameters
    omega: float = 2.0 * math.pi * 0.2  # rad/s (default 0.2 Hz)
    bias: float = 0.0

    def __post_init__(self) -> None:
        # ---- Backward compatibility normalization ----
        if self.step_time is not None:
            self.start = float(self.step_time)

        # amplitude aliases
        if self.step_value is not None:
            self.amplitude = float(self.step_value)
        if self.sinus_amp is not None:
            self.amplitude = float(self.sinus_amp)

        # frequency alias
        if self.sinus_freq_hz is not None:
            f = float(self.sinus_freq_hz)
            self.omega = 2.0 * math.pi * f

        # ---- Kind normalization (aliases) ----
        k = (self.kind or "none").strip().lower()
        aliases = {
            "": "none",
            "none": "none",
            "no": "none",
            "off": "none",
            "0": "none",
            "null": "none",

            "step": "step_current",
            "step_current": "step_current",
            "current_step": "step_current",

            "sin": "sinus_current",
            "sine": "sinus_current",
            "sinus": "sinus_current",
            "sinusoidal": "sinus_current",
            "sinus_current": "sinus_current",
            "sine_current": "sinus_current",
        }
        self.kind = aliases.get(k, k)

    def value(self, t: float) -> float:
        if self.kind == "none":
            return 0.0

        if self.kind == "step_current":
            return float(self.bias + (self.amplitude if t >= self.start else 0.0))

        if self.kind == "sinus_current":
            if t < self.start:
                return float(self.bias)
            return float(self.bias + self.amplitude * math.sin(self.omega * (t - self.start)))

        raise ValueError(f"Unknown disturbance kind: {self.kind}")


# Backward-compatible name used elsewhere in the codebase
DisturbanceProfile = Disturbance
