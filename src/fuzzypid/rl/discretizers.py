from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np


def bin_index(x: float, edges: Sequence[float]) -> int:
    """Return the index of the bin in which x falls.

    edges are increasing thresholds; returns 0..len(edges).
    """
    idx = 0
    for e in edges:
        if x <= e:
            return idx
        idx += 1
    return idx


@dataclass
class StateDiscretizer:
    e_edges: Sequence[float] = (0.1, 0.5)   # abs(e)
    de_edges: Sequence[float] = (0.2,)      # abs(de)

    def n_states(self) -> int:
        return (len(self.e_edges) + 1) * (len(self.de_edges) + 1) * 2

    def encode(self, e: float, de: float, saturated: int) -> Tuple[int, Tuple[int, int, int]]:
        ae = abs(e)
        ade = abs(de)
        be = bin_index(ae, self.e_edges)
        bde = bin_index(ade, self.de_edges)
        bsat = int(1 if saturated else 0)
        # flatten
        n_de = len(self.de_edges) + 1
        idx = (be * n_de + bde) * 2 + bsat
        return idx, (be, bde, bsat)
