from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class SensorNoise:
    z_std: float = 0.0
    v_std: float = 0.0

    def apply(self, z: float, v: float, rng: np.random.Generator) -> Tuple[float, float]:
        if self.z_std <= 0.0 and self.v_std <= 0.0:
            return float(z), float(v)
        z_n = float(z + rng.normal(0.0, self.z_std))
        v_n = float(v + rng.normal(0.0, self.v_std))
        return z_n, v_n
