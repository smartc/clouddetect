"""Configuration.

Two files:

* ``config.json``: deployment settings read once at start-up (paths, listen
  addresses, Alpaca identity).  Edit by hand and restart.
* ``<data_dir>/settings.json``: runtime settings edited from the web UI
  (image URL, timing, model, MQTT, training capture).  Saved atomically and
  applied on the next detection cycle.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import threading
import uuid
from pathlib import Path

log = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent.parent

DEFAULT_CONFIG = {
    "data_dir": "data",
    "models_dir": "models",
    "public_url": "https://clouddetect.example.com",
    "log_level": "INFO",
    "web": {"host": "127.0.0.1", "port": 8091},
    "alpaca": {
        "enabled": True,
        "host": "0.0.0.0",
        "port": 11112,
        "discovery": True,
        "device_name": "CloudDetect",
        "location": "Observatory",
    },
}

DEFAULT_SETTINGS = {
    # Image source
    "image_url": "http://allsky.local/indi-allsky/images/latest.jpg",
    "image_link": "http://allsky.local/indi-allsky/",
    "verify_ssl": True,
    "fetch_timeout": 15,
    # Timing
    "interval": 60,          # seconds between cycles
    "stale_after": 300,      # image older than this (s) counts as stale
    "grace_period": 600,     # hold last confirmed state this long (s) without a fresh image
    "pending_count": 3,      # consecutive new readings needed to change state
    # Day / night
    "latitude": 0.0,
    "longitude": 0.0,
    "daytime_threshold": -6.0,
    "detect_by_day": True,   # keep scoring while the sun is up
    "daytime_safe": False,   # what the Alpaca SafetyMonitor reports when detection is paused by day
    # Model
    "active_model": "",
    # Alpaca
    "alpaca_strict_connect": False,
    # MQTT
    "mqtt": {
        "enabled": False,
        "broker": "localhost",
        "port": 1883,
        "username": "",
        "password": "",
        "topic": "mlclouddetect-shadow/status",
        "ha_discovery": False,
        "ha_prefix": "homeassistant",
        "device_name": "Cloud Detector (shadow)",
        "device_id": "mlclouddetect_shadow",
        "thumbnail_enabled": False,
        "thumbnail_topic": "mlclouddetect-shadow/thumbnail",
        "thumbnail_size": 320,
        "thumbnail_quality": 75,
    },
    # Training capture
    "training": {
        "enabled": True,
        "interval": 7200,             # average seconds between captures (random timing)
        "min_gap": 1800,              # never two captures closer than this
        "skip_similar": True,         # pass over frames that look like the last capture...
        "similar_within": 21600,      # ...while it is less than this old
        "similar_image_diff": 6.0,    # mean 32x32 grayscale difference (0-255) that counts as alike
        "similar_p_cloudy": 0.15,     # and P(cloudy) closer than this
        "output_dir": "data/training",
    },
    # Reading history kept for the dashboard
    "history_days": 60,
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _resolve(path: str) -> Path:
    p = Path(os.path.expanduser(path))
    return p if p.is_absolute() else APP_DIR / p


class Config:
    """Static deployment configuration (config.json)."""

    def __init__(self, path: Path | None = None):
        self.path = path or APP_DIR / "config.json"
        data = {}
        if self.path.exists():
            data = json.loads(self.path.read_text())
        else:
            log.warning("No %s: using defaults", self.path)
        self.raw = _merge(DEFAULT_CONFIG, data)
        self.data_dir = _resolve(self.raw["data_dir"])
        self.models_dir = _resolve(self.raw["models_dir"])
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.web = self.raw["web"]
        self.alpaca = self.raw["alpaca"]
        self.public_url = self.raw["public_url"].rstrip("/")
        self.log_level = self.raw["log_level"]
        self.unique_id = self._unique_id()

    def _unique_id(self) -> str:
        f = self.data_dir / "alpaca_unique_id"
        if not f.exists():
            f.write_text(str(uuid.uuid4()))
        return f.read_text().strip()


class Settings:
    """Web-editable settings, persisted to <data_dir>/settings.json."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        data = {}
        if path.exists():
            try:
                data = json.loads(path.read_text())
            except ValueError:
                log.exception("Unreadable %s: using defaults", path)
        self._data = _merge(DEFAULT_SETTINGS, data)

    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._data)

    def get(self, key, default=None):
        with self._lock:
            return copy.deepcopy(self._data.get(key, default))

    def update(self, changes: dict) -> None:
        with self._lock:
            self._data = _merge(self._data, changes)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, indent=2) + "\n")
            os.chmod(tmp, 0o600)  # holds the MQTT password
            tmp.replace(self.path)

    def training_dir(self) -> Path:
        return _resolve(self.get("training")["output_dir"])
