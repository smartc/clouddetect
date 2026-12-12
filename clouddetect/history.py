"""Reading history: one JSON line per cycle in <data_dir>/history/YYYY-MM-DD.jsonl (local date)."""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

log = logging.getLogger(__name__)


class History:
    def __init__(self, data_dir: Path):
        self.dir = data_dir / "history"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._pruned: date | None = None

    def append(self, rec: dict, keep_days: int) -> None:
        day = datetime.fromtimestamp(rec["t"]).date()
        with self._lock:
            with open(self.dir / f"{day.isoformat()}.jsonl", "a") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            if self._pruned != day:
                self._pruned = day
                self._prune(day - timedelta(days=keep_days))

    def _prune(self, before: date) -> None:
        for p in self.dir.glob("*.jsonl"):
            try:
                if date.fromisoformat(p.stem) < before:
                    p.unlink()
            except ValueError:
                pass

    def since(self, hours: float) -> list[dict]:
        start = time.time() - hours * 3600
        first = datetime.fromtimestamp(start).date()
        out = []
        d = first
        today = date.today()
        while d <= today:
            p = self.dir / f"{d.isoformat()}.jsonl"
            if p.exists():
                with open(p) as f:
                    for line in f:
                        try:
                            r = json.loads(line)
                        except ValueError:
                            continue
                        if r.get("t", 0) >= start:
                            out.append(r)
            d += timedelta(days=1)
        return out
