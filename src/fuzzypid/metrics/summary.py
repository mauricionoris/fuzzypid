from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

from .itae import itae as itae_metric
from .effort import effort_l2 as effort_l2_metric, saturation_count as saturation_count_metric


@dataclass(frozen=True)
class EpisodeMetrics:
    itae: float
    abs_error_int: float
    effort_l2: float
    saturation_count: int
    overshoot: float
    settling_time: float


def abs_error_integral(t: np.ndarray, e: np.ndarray) -> float:
    t = np.asarray(t, dtype=float)
    e = np.asarray(e, dtype=float)
    if len(t) < 2:
        return float(np.sum(np.abs(e)))
    dt = float(np.mean(np.diff(t)))
    return float(np.sum(np.abs(e)) * dt)


def overshoot(z: np.ndarray, z_ref: float) -> float:
    z = np.asarray(z, dtype=float)
    return float(max(0.0, np.max(z) - float(z_ref)))


def settling_time(t: np.ndarray, e: np.ndarray, z_ref: float, tol_rel: float = 0.02, tol_abs: float = 0.02) -> float:
    """First time after which |e| stays within tolerance for the remainder.

    tol uses: max(tol_abs, tol_rel*|z_ref|)
    """
    t = np.asarray(t, dtype=float)
    e = np.asarray(e, dtype=float)
    if len(t) == 0:
        return float("nan")
    thr = max(float(tol_abs), float(tol_rel) * abs(float(z_ref)))
    mask = np.abs(e) <= thr
    for i in range(len(t)):
        if bool(np.all(mask[i:])):
            return float(t[i])
    return float(t[-1])


def compute_episode_metrics(history: Dict[str, Sequence[float]]) -> EpisodeMetrics:
    t = np.asarray(history["t"], dtype=float)
    z = np.asarray(history["z"], dtype=float)
    z_ref = float(history["z_ref"][0]) if len(history["z_ref"]) else 0.0
    e = np.asarray(history["e"], dtype=float)
    u = np.asarray(history["u"], dtype=float)
    sat = np.asarray(history["saturated"], dtype=int)

    return EpisodeMetrics(
        itae=itae_metric(t, e),
        abs_error_int=abs_error_integral(t, e),
        effort_l2=effort_l2_metric(t, u),
        saturation_count=saturation_count_metric(sat),
        overshoot=overshoot(z, z_ref),
        settling_time=settling_time(t, e, z_ref=z_ref),
    )
