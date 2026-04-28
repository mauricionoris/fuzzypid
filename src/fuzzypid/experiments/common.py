from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

import numpy as np

from ..controllers.pid import PIDController
from ..controllers.fuzzypid import FuzzyPIDController


class Controller(Protocol):
    def reset(self, obs: Dict[str, float]) -> None: ...
    def act(self, obs: Dict[str, float]) -> float: ...
    def observe(self, obs_next: Dict[str, float], info: Dict[str, float], done: bool) -> Optional[Dict[str, float]]: ...


class PIDPolicy:
    def __init__(self, pid: PIDController):
        self.pid = pid

    def reset(self, obs: Dict[str, float]) -> None:
        self.pid.reset()

    def act(self, obs: Dict[str, float]) -> float:
        return self.pid.act(float(obs["e"]))

    def observe(self, obs_next: Dict[str, float], info: Dict[str, float], done: bool):
        # Anti-windup correction: reconcile internal integrator with the *applied* u.
        # This is critical under actuator saturation (±u_limit), especially for RL gain scheduling.
        try:
            u_applied = float(info.get("u", 0.0))
            u_raw = float(info.get("u_raw", u_applied))
            sat = bool(int(info.get("saturated", 0)))
            self.pid.apply_antiwindup(u_applied=u_applied, u_raw=u_raw, saturated=sat)
        except Exception:
            # Never fail the simulation because of logging/anti-windup plumbing.
            pass
        return None


class FuzzyPIDPolicy:
    def __init__(self, ctrl: FuzzyPIDController):
        self.ctrl = ctrl

    def reset(self, obs: Dict[str, float]) -> None:
        self.ctrl.reset()

    def act(self, obs: Dict[str, float]) -> float:
        return self.ctrl.act(float(obs["e"]), float(obs["de"]))

    def observe(self, obs_next: Dict[str, float], info: Dict[str, float], done: bool):
        return None


def history_dict() -> Dict[str, List[float]]:
    return {"t": [], "z": [], "v": [], "z_ref": [], "e": [], "de": [], "u": [], "saturated": []}


def append_history(h: Dict[str, List[float]], obs: Dict[str, float], u: float, saturated: float) -> None:
    h["t"].append(float(obs["t"]))
    h["z"].append(float(obs["z"]))
    h["v"].append(float(obs["v"]))
    h["z_ref"].append(float(obs["z_ref"]))
    h["e"].append(float(obs["e"]))
    h["de"].append(float(obs["de"]))
    h["u"].append(float(u))
    h["saturated"].append(float(saturated))


def save_history_csv(path: str | Path, h: Dict[str, List[float]]) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    import csv

    cols = list(h.keys())
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(len(h["t"])):
            w.writerow([h[c][i] for c in cols])
    return str(p)


def flatten_config(prefix: str, d: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten_config(key, v))
        else:
            out[key] = v
    return out
