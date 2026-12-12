"""ONNX models: the model registry, preprocessing and inference.

Each model is one self-contained ``*.onnx`` file in the models directory, with
an optional sidecar ``<name>.json``::

    {"trained": "2026-12-12", "val_acc": 97.4, "images": 4210, "notes": "..."}

Models exported with their weights in a separate ``.onnx.data`` file are
rewritten with the weights embedded when imported (``import_model``), so a
model never depends on a second file's name.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# onnxruntime prints GPU-discovery warnings straight to fd 2 on import.
_fd = sys.stderr.fileno()
_saved = os.dup(_fd)
_null = os.open(os.devnull, os.O_WRONLY)
os.dup2(_null, _fd)
try:
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
finally:
    os.dup2(_saved, _fd)
    os.close(_null)
    os.close(_saved)

log = logging.getLogger(__name__)

DATE_RE = re.compile(r"(20\d{2})(\d{2})(\d{2})")
DEFAULT_LABELS = ["Clear", "Cloudy"]


@dataclass
class Prediction:
    model: str
    class_name: str
    is_cloudy: bool
    confidence: float               # probability of the winning class, 0..1
    probs: dict[str, float]         # label -> probability
    ms: float                       # inference time
    p_cloudy: float = 0.0           # 1 - P(Clear)


def preprocess(img: Image.Image, size: int) -> Image.Image:
    """The exact image the model sees: centre crop to square, resized to size x size.

    Matches the old mlCloudDetect service (ImageOps.fit, Lanczos).  Training
    (train_model.py) squashes rather than crops; for the square allsky frames
    the two are identical."""
    return ImageOps.fit(img.convert("RGB"), (size, size), Image.Resampling.LANCZOS)


def to_tensor(img: Image.Image, channels_first: bool) -> np.ndarray:
    a = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    if channels_first:
        a = np.transpose(a, (2, 0, 1))
    return np.expand_dims(a, 0)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class Model:
    def __init__(self, path: Path, labels: list[str]):
        self.path = path
        self.name = path.name
        self.labels = labels
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2   # leave cores for everything else on this host
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.channels_first = len(shape) == 4 and shape[1] == 3
        dim = shape[2] if self.channels_first else shape[1]
        self.size = dim if isinstance(dim, int) else 224
        self._lock = threading.Lock()

    def predict(self, model_input: Image.Image) -> Prediction:
        tensor = to_tensor(model_input, self.channels_first)
        t0 = time.perf_counter()
        with self._lock:
            out = self.session.run(None, {self.input_name: tensor})[0][0]
        ms = (time.perf_counter() - t0) * 1000
        out = np.asarray(out, dtype=np.float64)
        if out.min() < 0 or abs(out.sum() - 1.0) > 1e-3:
            out = _softmax(out)
        labels = self.labels if len(self.labels) >= len(out) else \
            self.labels + [f"Class{i}" for i in range(len(self.labels), len(out))]
        probs = {labels[i]: float(out[i]) for i in range(len(out))}
        idx = int(np.argmax(out))
        name = labels[idx]
        p_clear = next((p for k, p in probs.items() if k.lower() == "clear"), 0.0)
        return Prediction(
            model=self.name, class_name=name, is_cloudy=name.lower() != "clear",
            confidence=float(out[idx]), probs=probs, ms=ms, p_cloudy=1.0 - p_clear)


@dataclass
class ModelInfo:
    name: str
    path: Path
    size: int
    trained: date | None
    meta: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def age_days(self) -> int | None:
        return (date.today() - self.trained).days if self.trained else None

    def as_dict(self) -> dict:
        return {
            "name": self.name, "size": self.size,
            "trained": self.trained.isoformat() if self.trained else None,
            "age_days": self.age_days, "val_acc": self.meta.get("val_acc"),
            "images": self.meta.get("images"), "notes": self.meta.get("notes"),
            "error": self.error,
        }


class ModelRegistry:
    def __init__(self, models_dir: Path):
        self.dir = models_dir
        self._cache: dict[str, tuple[float, Model]] = {}
        self._lock = threading.Lock()

    def labels(self) -> list[str]:
        f = self.dir / "labels.txt"
        if not f.exists():
            return list(DEFAULT_LABELS)
        out = []
        for line in f.read_text().splitlines():
            parts = line.strip().split(maxsplit=1)
            if not parts:
                continue
            out.append(parts[1] if len(parts) == 2 and parts[0].isdigit() else line.strip())
        return out or list(DEFAULT_LABELS)

    def list(self) -> list[ModelInfo]:
        infos = []
        for p in sorted(self.dir.glob("*.onnx")):
            meta = {}
            side = p.with_suffix(".json")
            if side.exists():
                try:
                    meta = json.loads(side.read_text())
                except ValueError:
                    log.warning("Bad sidecar %s", side)
            trained = None
            if meta.get("trained"):
                try:
                    trained = date.fromisoformat(str(meta["trained"])[:10])
                except ValueError:
                    pass
            if trained is None:
                m = DATE_RE.search(p.stem)
                if m:
                    try:
                        trained = date(int(m[1]), int(m[2]), int(m[3]))
                    except ValueError:
                        pass
            if trained is None:
                trained = datetime.fromtimestamp(p.stat().st_mtime).date()
            infos.append(ModelInfo(p.name, p, p.stat().st_size, trained, meta))
        infos.sort(key=lambda i: (i.trained or date.min, i.name), reverse=True)
        return infos

    def info(self, name: str) -> ModelInfo | None:
        return next((i for i in self.list() if i.name == name), None)

    def path(self, name: str) -> Path:
        """The file of a model in the registry (no path tricks), or FileNotFoundError."""
        path = self.dir / name
        if path.parent != self.dir or path.suffix != ".onnx" or not path.is_file():
            raise FileNotFoundError(f"No model {name}")
        return path

    def delete(self, name: str) -> None:
        """Remove a model and its sidecar."""
        path = self.path(name)
        with self._lock:
            self._cache.pop(name, None)
            path.unlink()
            path.with_suffix(".json").unlink(missing_ok=True)
        log.info("Deleted model %s", name)

    def load(self, name: str) -> Model:
        path = self.path(name)
        mtime = path.stat().st_mtime
        with self._lock:
            hit = self._cache.get(name)
            if hit and hit[0] == mtime:
                return hit[1]
            model = Model(path, self.labels())
            self._cache[name] = (mtime, model)
            return model

    def save_meta(self, name: str, meta: dict) -> None:
        side = (self.dir / name).with_suffix(".json")
        cur = json.loads(side.read_text()) if side.exists() else {}
        cur.update({k: v for k, v in meta.items() if v not in (None, "")})
        side.write_text(json.dumps(cur, indent=2) + "\n")

    def import_model(self, onnx_path: Path, data_path: Path | None = None,
                     name: str | None = None, meta: dict | None = None) -> str:
        """Copy a model into the registry as one self-contained .onnx file.

        ``data_path`` is the external weights file, if the model has one; it is
        renamed to whatever file name the graph expects before loading."""
        import onnx  # only needed here

        name = name or onnx_path.name
        if not name.endswith(".onnx"):
            name += ".onnx"
        if "/" in name or name.startswith("."):
            raise ValueError("bad model name")
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            graph = td / "model.onnx"
            shutil.copyfile(onnx_path, graph)
            proto = onnx.load(str(graph), load_external_data=False)
            locations = {e.value for t in proto.graph.initializer
                         for e in t.external_data if e.key == "location"}
            if locations:
                if len(locations) > 1:
                    raise ValueError(f"model uses several weight files: {sorted(locations)}")
                loc = locations.pop()
                src = data_path or onnx_path.parent / loc
                if not src.exists():
                    raise FileNotFoundError(f"model needs its weights file '{loc}'")
                shutil.copyfile(src, td / loc)
                proto = onnx.load(str(graph), load_external_data=True)
            onnx.checker.check_model(proto)
            out = td / "out.onnx"
            onnx.save_model(proto, str(out), save_as_external_data=False)
            # Prove it loads and runs before it goes live.
            test = Model(out, self.labels())
            test.predict(Image.new("RGB", (test.size, test.size)))
            shutil.copyfile(out, self.dir / name)
        if meta:
            self.save_meta(name, meta)
        log.info("Imported model %s", name)
        return name
