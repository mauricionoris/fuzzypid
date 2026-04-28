from __future__ import annotations

import numpy as np


def itae(t: np.ndarray, e: np.ndarray) -> float:
    """Integral of Time-weighted Absolute Error (ITAE).

    Approximated by sum(t * |e|) * dt with dt inferred from t.
    """
    t = np.asarray(t, dtype=float)
    e = np.asarray(e, dtype=float)
    if len(t) < 2:
        return float(abs(e).sum())
    dt = float(np.mean(np.diff(t)))
    return float(np.sum(t * np.abs(e)) * dt)
