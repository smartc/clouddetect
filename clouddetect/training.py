"""Periodic capture of sky frames for retraining.

Same layout as the old mlCloudDetect capture, so tools/autolabel keeps working::

    <output_dir>/{nighttime,daytime}/YYYYmmdd_HHMMSS.jpg   (UTC, image time)
    <output_dir>/{nighttime,daytime}/capture_log.json      (list of entries)

Only new images are captured: a stale image is never saved twice.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)


class TrainingCapture:
    def __init__(self):
        self.last_capture = 0.0
        self.last_file: str | None = None
        self.count = 0
        self.last_error: str | None = None

    def due(self, interval: float) -> bool:
        return time.monotonic() - self.last_capture >= interval

    def capture(self, out_dir: Path, data: bytes, image_time: float | None,
                daytime: bool, sun_alt: float | None, pred) -> None:
        self.last_capture = time.monotonic()
        sub = out_dir / ("daytime" if daytime else "nighttime")
        try:
            sub.mkdir(parents=True, exist_ok=True)
            ts = datetime.fromtimestamp(image_time or time.time(), timezone.utc)
            name = ts.strftime("%Y%m%d_%H%M%S") + ".jpg"
            tmp = sub / (name + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(sub / name)
            entry = {
                "filename": name,
                "timestamp": ts.isoformat(),
                "is_daytime": daytime,
                "sun_altitude": round(sun_alt, 1) if sun_alt is not None else None,
                "class_name": pred.class_name if pred else None,
                "confidence": round(pred.confidence * 100, 1) if pred else None,
                "is_cloudy": pred.is_cloudy if pred else None,
                "model": pred.model if pred else None,
            }
            self._append(sub / "capture_log.json", entry)
            self.last_file = f"{sub.name}/{name}"
            self.count += 1
            self.last_error = None
            log.info("Training frame saved: %s", self.last_file)
        except OSError as e:
            self.last_error = str(e)
            log.error("Training capture failed: %s", e)

    @staticmethod
    def _append(path: Path, entry: dict) -> None:
        data = []
        if path.exists():
            try:
                data = json.loads(path.read_text())
            except ValueError:
                bad = path.with_suffix(f".corrupt-{int(time.time())}.json")
                shutil.move(path, bad)
                log.error("Corrupt %s moved to %s", path, bad.name)
        data.append(entry)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(path)
