from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import json

try:
    import wandb  # type: ignore
except Exception:  # pragma: no cover
    wandb = None


@dataclass
class WandbConfig:
    project: str = "fuzzypid"
    entity: Optional[str] = None
    mode: Optional[str] = None  # online | offline | disabled
    enabled: bool = True
    dir: str = "wandb"


class WandbLogger:
    def __init__(self, cfg: WandbConfig = WandbConfig()):
        self.cfg = cfg
        self.run = None
        self._enabled = bool(cfg.enabled) and wandb is not None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def init(self, name: str, config: Dict[str, Any], tags: Optional[List[str]] = None) -> None:
        if not self._enabled:
            return
        wcfg = dict(config)
        kwargs = {
            "project": self.cfg.project,
            "entity": self.cfg.entity,
            "name": name,
            "config": wcfg,
            "tags": tags or [],
            "dir": self.cfg.dir,
        }
        if self.cfg.mode:
            kwargs["mode"] = self.cfg.mode
        self.run = wandb.init(**kwargs)

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        if not self._enabled or self.run is None:
            return
        wandb.log(metrics, step=step)

    def log_table(self, key: str, columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
        if not self._enabled or self.run is None:
            return
        table = wandb.Table(columns=list(columns), data=[list(r) for r in rows])
        wandb.log({key: table})

    def save_artifact_from_files(self, name: str, filepaths: Sequence[str], artifact_type: str = "evidence") -> None:
        if not self._enabled or self.run is None:
            return
        art = wandb.Artifact(name=name, type=artifact_type)
        for fp in filepaths:
            art.add_file(fp)
        self.run.log_artifact(art)

    def save_json(self, path: str | Path, payload: Dict[str, Any]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)

    def finish(self) -> None:
        if not self._enabled or self.run is None:
            return
        self.run.finish()
        self.run = None
