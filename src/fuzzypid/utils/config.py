from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_update(base: Dict[str, Any], other: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively update dict `base` with `other` (returns new dict)."""
    out = dict(base)
    for k, v in other.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


@dataclass(frozen=True)
class SimConfig:
    dt: float = 0.02
    episode_seconds: float = 30.0
    ref_depth: float = 10.0
    u_limit: float = 15.0


@dataclass(frozen=True)
class ModelConfig:
    mass_scale: float = 1.0
    damping_scale: float = 1.0
    disturbance: str = "none"  # none | step_current | sinus_current
    disturbance_step_time: float = 5.0
    disturbance_step_value: float = 1.0
    disturbance_sinus_amp: float = 0.5
    disturbance_sinus_freq_hz: float = 0.15


def parse_sim_config(d: Dict[str, Any]) -> tuple[SimConfig, ModelConfig]:
    sim_d = d.get("sim", {}) or {}
    model_d = d.get("model", {}) or {}

    sim = SimConfig(
        dt=float(sim_d.get("dt", SimConfig.dt)),
        episode_seconds=float(sim_d.get("episode_seconds", SimConfig.episode_seconds)),
        ref_depth=float(sim_d.get("ref_depth", SimConfig.ref_depth)),
        u_limit=float(sim_d.get("u_limit", SimConfig.u_limit)),
    )

    model = ModelConfig(
        mass_scale=float(model_d.get("mass_scale", ModelConfig.mass_scale)),
        damping_scale=float(model_d.get("damping_scale", ModelConfig.damping_scale)),
        disturbance=str(model_d.get("disturbance", ModelConfig.disturbance)),
        disturbance_step_time=float(model_d.get("disturbance_step_time", ModelConfig.disturbance_step_time)),
        disturbance_step_value=float(model_d.get("disturbance_step_value", ModelConfig.disturbance_step_value)),
        disturbance_sinus_amp=float(model_d.get("disturbance_sinus_amp", ModelConfig.disturbance_sinus_amp)),
        disturbance_sinus_freq_hz=float(model_d.get("disturbance_sinus_freq_hz", ModelConfig.disturbance_sinus_freq_hz)),
    )

    return sim, model


def to_env_cfg(sim: SimConfig, model: ModelConfig):
    """Convert parsed SimConfig/ModelConfig into a DepthEnvConfig."""
    from ..sim.env import DepthEnvConfig

    return DepthEnvConfig(
        dt=sim.dt,
        episode_seconds=sim.episode_seconds,
        ref_depth=sim.ref_depth,
        u_limit=sim.u_limit,
        mass_scale=model.mass_scale,
        damping_scale=model.damping_scale,
        disturbance_kind=model.disturbance,
        disturbance_step_time=model.disturbance_step_time,
        disturbance_step_value=model.disturbance_step_value,
        disturbance_sinus_amp=model.disturbance_sinus_amp,
        disturbance_sinus_freq_hz=model.disturbance_sinus_freq_hz,
    )
