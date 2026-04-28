from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np


@dataclass
class EpisodeTrace:
    t: np.ndarray
    z: np.ndarray
    z_ref: np.ndarray
    u: np.ndarray
    e: np.ndarray
    saturated: np.ndarray


def to_trace(history: Dict[str, Sequence[float]]) -> EpisodeTrace:
    """Convert a dict of lists into numpy arrays."""
    t = np.asarray(history["t"], dtype=float)
    z = np.asarray(history["z"], dtype=float)
    z_ref = np.asarray(history["z_ref"], dtype=float)
    u = np.asarray(history["u"], dtype=float)
    e = np.asarray(history["e"], dtype=float)
    saturated = np.asarray(history["saturated"], dtype=int)
    return EpisodeTrace(t=t, z=z, z_ref=z_ref, u=u, e=e, saturated=saturated)
