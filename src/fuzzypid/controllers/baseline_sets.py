from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .pid import PIDGains


def load_gains(path: str | Path) -> PIDGains:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        d = json.load(f)
    return PIDGains(Kp=float(d["Kp"]), Ki=float(d["Ki"]), Kd=float(d["Kd"]), N=float(d.get("N", 25.0)))


@dataclass(frozen=True)
class MenuAction:
    name: str
    gains: PIDGains


def build_gain_menu(
    base: Dict[str, PIDGains],
    specs: List[Dict],
) -> List[MenuAction]:
    """Build menu actions from a list of specs.

    Supported spec formats:
      {"name": "pso", "source": "data/baselines/gains_pso.json"}
      {"name": "pso_plus10", "base": "pso", "scale": 1.10}

    The `scale` applies to Kp, Ki, Kd (N is unchanged unless provided).
    """
    menu: List[MenuAction] = []

    # First pass: load sources
    for s in specs:
        if "source" in s:
            g = load_gains(s["source"])
            base[s["name"]] = g

    # Second pass: derived
    for s in specs:
        name = str(s["name"])
        if "source" in s:
            menu.append(MenuAction(name=name, gains=base[name]))
            continue

        base_name = str(s.get("base"))
        if base_name not in base:
            raise ValueError(f"Unknown base gains: {base_name}")
        scale = float(s.get("scale", 1.0))
        g0 = base[base_name]

        g = PIDGains(
            Kp=g0.Kp * scale,
            Ki=g0.Ki * scale,
            Kd=g0.Kd * scale,
            N=float(s.get("N", g0.N)),
        )
        base[name] = g
        menu.append(MenuAction(name=name, gains=g))

    return menu
