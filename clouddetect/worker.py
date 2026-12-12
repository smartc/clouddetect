"""The detection loop: fetch -> preprocess -> infer -> debounce -> publish."""

from __future__ import annotations

import io
import logging
import threading
import time
from datetime import datetime, timezone

from astral import Observer
from astral.sun import elevation
from PIL import Image

from .history import History
from .models import ModelRegistry, Prediction, preprocess
from .mqtt import MqttPublisher
from .source import ImageSource
from .state import SkyState
from .training import TrainingCapture, signature

log = logging.getLogger(__name__)

STATE_LABEL = {"clear": "Clear", "cloudy": "Cloudy", "unknown": "Unknown", "daytime": "Daytime"}
DISPLAY_WIDTH = 1000


def _iso(ts: float | None) -> str | None:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds") if ts else None


class Worker(threading.Thread):
    def __init__(self, cfg, settings, registry: ModelRegistry):
        super().__init__(name="detector", daemon=True)
        self.cfg = cfg
        self.settings = settings
        self.registry = registry
        self.source = ImageSource()
        self.state = SkyState()
        self.mqtt = MqttPublisher()
        self.history = History(cfg.data_dir)
        self.training = TrainingCapture()
        self.training_decision: str | None = None
        self.model = None
        self.model_error: str | None = None
        self.pred: Prediction | None = None
        self.pred_time: float | None = None
        self.image: Image.Image | None = None      # decoded current frame
        self.image_size: tuple[int, int] | None = None
        self.display_jpeg: bytes | None = None     # current frame, scaled for the page
        self.model_input: Image.Image | None = None
        self.input_png: bytes | None = None        # what the model sees
        self.input_size = 0
        self.sun_alt: float | None = None
        self.daytime = False      # sun above the threshold
        self.paused = False       # daytime and detection by day is off
        self.last_cycle: float | None = None
        self.cycle_ms = 0.0
        self.cycle_error: str | None = None
        self.started = time.time()
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._force = False
        self._halt = threading.Event()

    # -- control -------------------------------------------------------------
    def stop(self):
        self._halt.set()
        self._wake.set()

    def run_now(self, force_detect: bool = False):
        self._force = self._force or force_detect
        self._wake.set()

    def run(self):
        log.info("Detector started")
        while not self._halt.is_set():
            t0 = time.perf_counter()
            try:
                force, self._force = self._force, False
                self.cycle(force)
                self.cycle_error = None
            except Exception as e:  # noqa: BLE001 - keep the loop alive
                self.cycle_error = str(e)
                log.exception("Cycle failed")
            self.cycle_ms = (time.perf_counter() - t0) * 1000
            self.last_cycle = time.time()
            interval = max(10, int(self.settings.get("interval") or 60))
            self._wake.wait(interval)
            self._wake.clear()
        self.mqtt.close()
        log.info("Detector stopped")

    # -- model -----------------------------------------------------------------
    def _ensure_model(self, s: dict) -> None:
        name = s.get("active_model")
        if not name:
            infos = self.registry.list()
            if not infos:
                self.model, self.model_error = None, "No models in the models directory"
                return
            name = infos[0].name
            self.settings.update({"active_model": name})
            log.info("No active model set: using the newest, %s", name)
        if self.model is not None and self.model.name == name:
            return
        try:
            model = self.registry.load(name)
        except Exception as e:  # noqa: BLE001
            self.model, self.model_error = None, f"{name}: {e}"
            log.error("Model load failed: %s", self.model_error)
            return
        with self._lock:
            self.model, self.model_error = model, None
            self.pred = None
        if self.image is not None:
            self._decode_input()
        log.info("Model %s loaded (%dx%d)", name, model.size, model.size)

    def activate(self, name: str) -> None:
        self.registry.load(name)          # raises if it doesn't load
        self.settings.update({"active_model": name})
        self.run_now(force_detect=True)

    # -- one cycle -------------------------------------------------------------
    def cycle(self, force: bool = False) -> None:
        s = self.settings.snapshot()
        now = time.time()
        self._ensure_model(s)
        self.mqtt.apply(s["mqtt"])

        self.sun_alt = elevation(Observer(float(s["latitude"]), float(s["longitude"])),
                                 datetime.now(timezone.utc))
        self.daytime = self.sun_alt > float(s["daytime_threshold"])
        self.paused = self.daytime and not s.get("detect_by_day", True)

        f = self.source.fetch(s["image_url"], float(s["fetch_timeout"]),
                              bool(s["verify_ssl"]), float(s["stale_after"]))
        fresh = f.status == "fresh"

        if f.data is not None and (f.is_new or force or self.image is None):
            self._decode(f.data)

        pred = None
        if fresh and (f.is_new or force) and not self.paused and self.model and self.image:
            pred = self._predict()

        self.state.observe(now, daytime=self.paused, fresh=fresh,
                           reading=pred.is_cloudy if pred else None,
                           pending_count=int(s["pending_count"]), grace=float(s["grace_period"]))

        t = s["training"]
        src = self.model_input or self.image
        if t.get("enabled") and f.is_new and f.data and src is not None:
            mono = time.monotonic()
            self.training.seed(self.settings.training_dir(), mono)
            sig = signature(src, self.daytime, pred)
            self.training_decision = self.training.offer(mono, sig, t)
            if self.training_decision == "capture":
                self.training.capture(self.settings.training_dir(), f.data, f.image_time,
                                      self.daytime, self.sun_alt, pred, sig, mono)

        payload = self.payload(s, now)
        self.history.append({
            "t": round(now), "state": payload["state"], "safe": payload["is_safe"],
            "raw": pred.class_name if pred else None,
            "p": round(pred.p_cloudy, 4) if pred else None,
            "src": f.status, "age": payload["image_age_s"],
            "model": self.model.name if self.model else None,
            "sun": round(self.sun_alt, 1), "hold": self.state.holding,
        }, int(s.get("history_days", 60)))
        self.mqtt.publish(payload, f.data, f.is_new)

    def _decode(self, data: bytes) -> None:
        img = Image.open(io.BytesIO(data))
        img.load()
        img = img.convert("RGB")
        disp = img.copy()
        disp.thumbnail((DISPLAY_WIDTH, DISPLAY_WIDTH), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        disp.save(buf, "JPEG", quality=85)
        model_input, input_png = None, None
        if self.model is not None:
            model_input = preprocess(img, self.model.size)
            pbuf = io.BytesIO()
            model_input.save(pbuf, "PNG")
            input_png = pbuf.getvalue()
        with self._lock:
            self.image = img
            self.image_size = img.size
            self.display_jpeg = buf.getvalue()
            self.model_input = model_input
            self.input_png = input_png
            self.input_size = self.model.size if self.model else 0

    def _predict(self) -> Prediction:
        model = self.model
        if self.model_input is None or self.model_input.size != (model.size, model.size):
            self._decode_input()
        pred = model.predict(self.model_input)
        with self._lock:
            self.pred, self.pred_time = pred, time.time()
        log.info("Reading: %s %.1f%% (%s, %.0f ms)", pred.class_name,
                 pred.confidence * 100, model.name, pred.ms)
        return pred

    def _decode_input(self) -> None:
        """Re-make the model input after a model change (sizes can differ)."""
        model_input = preprocess(self.image, self.model.size)
        pbuf = io.BytesIO()
        model_input.save(pbuf, "PNG")
        with self._lock:
            self.model_input, self.input_png = model_input, pbuf.getvalue()
            self.input_size = self.model.size

    def compare(self) -> list[dict]:
        """Run every model on the current frame (not counted as readings)."""
        with self._lock:
            img = self.image
        if img is None:
            raise RuntimeError("No image yet")
        inputs: dict[int, Image.Image] = {}
        out = []
        for info in self.registry.list():
            row = info.as_dict()
            try:
                m = self.registry.load(info.name)
                inputs.setdefault(m.size, preprocess(img, m.size))
                p = m.predict(inputs[m.size])
                row.update(class_name=p.class_name, confidence=p.confidence,
                           p_cloudy=p.p_cloudy, ms=p.ms, probs=p.probs)
            except Exception as e:  # noqa: BLE001
                row["error"] = str(e)
            out.append(row)
        return out

    # -- results ---------------------------------------------------------------
    def is_safe(self) -> bool:
        s = self.settings.snapshot()
        # A stalled loop must not keep reporting an old "safe".
        limit = max(300, 3 * int(s["interval"]))
        if self.last_cycle is None or time.time() - self.last_cycle > limit:
            return False
        return self.state.is_safe(bool(s["daytime_safe"]))

    def payload(self, s: dict, now: float) -> dict:
        st = self.state.state
        pred = self.pred
        src = self.source.info()
        model_info = self.registry.info(self.model.name) if self.model else None
        pending = self.state.pending
        return {
            "state": st,
            "class_name": STATE_LABEL[st],
            "is_cloudy": None if st == "unknown" else st == "cloudy",
            "is_safe": self.state.is_safe(bool(s["daytime_safe"])),
            "confidence": round(pred.confidence * 100, 1) if pred and not self.paused else 0.0,
            "raw_class": pred.class_name if pred else None,
            "raw_is_cloudy": pred.is_cloudy if pred else None,
            "p_cloudy": round(pred.p_cloudy * 100, 1) if pred else None,
            "reading_time": _iso(self.pred_time),
            "pending_state": None if pending is None else ("cloudy" if pending else "clear"),
            "pending": self.state.count,
            "pending_count": int(s["pending_count"]),
            "holding": self.state.holding,
            "hold_remaining_s": _round(self.state.hold_remaining(now, float(s["grace_period"]))),
            "source_status": src["status"],
            "image_age_s": _round(src["image_age"]),
            "image_time": _iso(src["image_time"]),
            "image_url": s["image_url"],
            "image_path": s["image_url"],
            "model": self.model.name if self.model else None,
            "model_age_days": model_info.age_days if model_info else None,
            "sun_altitude": round(self.sun_alt, 1) if self.sun_alt is not None else None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def status(self) -> dict:
        s = self.settings.snapshot()
        now = time.time()
        out = self.payload(s, now)
        info = self.registry.info(self.model.name) if self.model else None
        out.update({
            "now": now,
            "is_safe": self.is_safe(),   # includes the stalled-loop check
            "source": self.source.info(),
            "image_size": self.image_size,
            "input_size": self.input_size,
            "probs": self.pred.probs if self.pred else None,
            "inference_ms": round(self.pred.ms, 1) if self.pred else None,
            "cycle_ms": round(self.cycle_ms),
            "cycle_error": self.cycle_error,
            "last_cycle": self.last_cycle,
            "interval": int(s["interval"]),
            "grace_period": int(s["grace_period"]),
            "daytime": self.daytime,
            "paused": self.paused,
            "daytime_threshold": s["daytime_threshold"],
            "model_error": self.model_error,
            "model_info": info.as_dict() if info else None,
            "mqtt": {"enabled": s["mqtt"]["enabled"], "connected": self.mqtt.connected,
                     "error": self.mqtt.last_error, "broker": s["mqtt"]["broker"],
                     "topic": s["mqtt"]["topic"]},
            "training": {"enabled": s["training"]["enabled"], "count": self.training.count,
                         "skipped_similar": self.training.skipped_similar,
                         "due": self.training.due, "decision": self.training_decision,
                         "interval": s["training"]["interval"],
                         "last_file": self.training.last_file, "error": self.training.last_error,
                         "dir": str(self.settings.training_dir())},
            "uptime": now - self.started,
        })
        return out


def _round(v):
    return None if v is None else round(v)
