from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Optional

import csv


class CSVLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = None
        self._file = None

    def log(self, row: Dict[str, Any]) -> None:
        if self._writer is None:
            self._file = self.path.open("w", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._file, fieldnames=list(row.keys()))
            self._writer.writeheader()
        self._writer.writerow(row)

    def close(self) -> None:
        if self._file:
            self._file.close()
            self._file = None
            self._writer = None
