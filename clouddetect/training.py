"""Capture of sky frames for retraining: spread out, at random, skipping near duplicates.

Layout (the same as mlCloudDetect's, which ``autolabel`` reads)::

    <output_dir>/{nighttime,daytime}/YYYYmmdd_HHMMSS.jpg   (UTC, image time)
    <output_dir>/{nighttime,daytime}/capture_log.json      (list of entries)

When to save:

* Each new frame gets a chance of becoming *due* that works out to one capture per
  ``interval`` seconds on average, whatever the camera's frame rate (a Poisson
  process, so captures don't fall on a fixed grid of times of night).
* Nothing is saved within ``min_gap`` seconds of the last capture.
* With ``skip_similar`` on, a due frame that looks like the last capture is passed
  over while that capture is under ``similar_within`` seconds old.  The next new
  frames are checked in turn until one differs, so capture waits for the sky to change.

"Looks like" means: same day/night, same verdict, P(cloudy) within ``similar_p_cloudy``,
and a mean difference under ``similar_image_diff`` (0-255) between 32 x 32 grayscale
thumbnails.  Frames 15 minutes apart have a median difference of about 7; two hours
apart, about 20.
"""

from __future__ import annotations

import json
import logging
import math
import random
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

log = logging.getLogger(__name__)
THUMB = 32
LOG_LOCK = threading.Lock()     # capture_log.json is also edited by the Label page's Purge


@dataclass
class Signature:
    """What a frame looked like, for the near-duplicate test."""
    thumb: np.ndarray
    daytime: bool
    class_name: str | None = None
    p_cloudy: float | None = None


def signature(img: Image.Image, daytime: bool, pred=None) -> Signature:
    small = img.copy() if img.format != "JPEG" else img
    if img.format == "JPEG":
        small.draft("L", (THUMB * 4, THUMB * 4))    # decode at reduced scale
    thumb = np.asarray(ImageOps.fit(small.convert("L"), (THUMB, THUMB)), dtype=np.float32)
    return Signature(thumb, daytime, pred.class_name if pred else None,
                     pred.p_cloudy if pred else None)


def similar(a: Signature, b: Signature, image_diff: float, p_diff: float) -> bool:
    if a.daytime != b.daytime:
        return False
    if a.class_name and b.class_name:
        if a.class_name != b.class_name:
            return False
        if a.p_cloudy is not None and b.p_cloudy is not None and abs(a.p_cloudy - b.p_cloudy) >= p_diff:
            return False
    return float(np.abs(a.thumb - b.thumb).mean()) < image_diff


class TrainingCapture:
    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()
        self.last_offer: float | None = None     # monotonic time of the previous new frame
        self.last_capture: float | None = None   # monotonic time of the last save
        self.last_sig: Signature | None = None
        self.due = False
        self.count = 0
        self.skipped_similar = 0
        self.last_file: str | None = None
        self.last_error: str | None = None
        self._seeded = False

    # --- deciding ---------------------------------------------------------

    def offer(self, now: float, sig: Signature, t: dict) -> str:
        """Call once per new frame.  Returns capture, gap, waiting or similar."""
        dt = 0.0 if self.last_offer is None else max(0.0, now - self.last_offer)
        self.last_offer = now
        since = None if self.last_capture is None else now - self.last_capture
        if since is not None and since < float(t.get("min_gap", 0)):
            return "gap"
        if not self.due:
            # The minimum gap is part of the average interval.
            mean = max(60.0, float(t["interval"]) - float(t.get("min_gap", 0)))
            if self.rng.random() < 1.0 - math.exp(-dt / mean):
                self.due = True
        if not self.due:
            return "waiting"
        if (t.get("skip_similar", True) and self.last_sig is not None and since is not None
                and since < float(t.get("similar_within", 21600))
                and similar(sig, self.last_sig, float(t.get("similar_image_diff", 6.0)),
                            float(t.get("similar_p_cloudy", 0.15)))):
            self.skipped_similar += 1
            return "similar"
        return "capture"

    def seed(self, out_dir: Path, now: float) -> None:
        """Start from the newest saved frame, so a restart doesn't save a duplicate at once."""
        if self._seeded:
            return
        self._seeded = True
        newest = None
        for sub in ("nighttime", "daytime"):
            for p in (out_dir / sub).glob("*.jpg"):
                if newest is None or p.name > newest.name:
                    newest = p
        if newest is None:
            return
        try:
            ts = datetime.strptime(newest.stem, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).timestamp()
            log_file = newest.parent / "capture_log.json"
            entries = json.loads(log_file.read_text()) if log_file.exists() else []
            entry = next((e for e in reversed(entries) if e.get("filename") == newest.name), {})
            with Image.open(newest) as im:
                sig = signature(im, newest.parent.name == "daytime")
            sig.class_name = entry.get("class_name")
            sig.p_cloudy = entry.get("p_cloudy")
        except (OSError, ValueError):
            return
        self.last_sig = sig
        self.last_capture = now - max(0.0, time.time() - ts)
        self.last_file = f"{newest.parent.name}/{newest.name}"

    # --- saving -----------------------------------------------------------

    def capture(self, out_dir: Path, data: bytes, image_time: float | None,
                daytime: bool, sun_alt: float | None, pred, sig: Signature | None = None,
                now: float | None = None) -> None:
        self.last_capture = time.monotonic() if now is None else now
        self.due = False
        if sig is not None:
            self.last_sig = sig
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
                "p_cloudy": round(pred.p_cloudy, 4) if pred else None,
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
        with LOG_LOCK:
            TrainingCapture._append_locked(path, entry)

    @staticmethod
    def _append_locked(path: Path, entry: dict) -> None:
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


def remove_from_log(log_file: Path, filename: str) -> None:
    """Drop a frame's entries from a capture_log.json."""
    with LOG_LOCK:
        if not log_file.exists():
            return
        try:
            data = json.loads(log_file.read_text())
        except ValueError:
            return
        kept = [e for e in data if e.get("filename") != filename]
        if len(kept) != len(data):
            tmp = log_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(kept, indent=2) + "\n")
            tmp.replace(log_file)
