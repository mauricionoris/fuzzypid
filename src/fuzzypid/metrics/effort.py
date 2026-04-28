from __future__ import annotations

import numpy as np


def effort_l2(t: np.ndarray, u: np.ndarray) -> float:
    t = np.asarray(t, dtype=float)
    u = np.asarray(u, dtype=float)
    if len(t) < 2:
        return float(np.sum(u * u))
    dt = float(np.mean(np.diff(t)))
    return float(np.sum(u * u) * dt)


def saturation_count(saturated: np.ndarray) -> int:
    saturated = np.asarray(saturated, dtype=int)
    return int(np.sum(saturated != 0))
