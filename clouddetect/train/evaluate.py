"""Compare models on held-out nights or hand-labelled folders.

Images are prepared once with the service's preprocessing and every model scores
the same input.  A frame is called Clear when P(clear) >= threshold (0.5 = the
model's own choice); higher thresholds trade Clear recall for precision.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from ..models import Model, preprocess
from .common import image_folder, split


def folder_set(root: Path) -> list[tuple[Path, str]]:
    classes, samples = image_folder(root)
    return [(p, classes[t].lower()) for p, t in samples]


def heldout_set(dataset: Path, boundary_utc: float) -> list[tuple[Path, str]]:
    """The validation split ``train`` used for this dataset: nights the model never saw."""
    classes, samples = image_folder(dataset)
    _, va, _ = split(samples, boundary_utc)
    return [(samples[i][0], classes[samples[i][1]].lower()) for i in va]


def _load(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(preprocess(im, size), dtype=np.uint8)


def p_clear(models: list[Model], files: list[Path], batch: int = 32) -> list[list[float]]:
    """P(clear) from each model for each file."""
    size = models[0].size
    out: list[list[float]] = [[] for _ in models]
    with ThreadPoolExecutor() as pool:
        for i in range(0, len(files), batch):
            imgs = list(pool.map(lambda f: _load(f, size), files[i:i + batch]))
            for k, m in enumerate(models):
                for a in imgs:
                    p = m.predict(Image.fromarray(a)).probs
                    out[k].append(next((v for c, v in p.items() if c.lower() == "clear"), 0.0))
    return out


def scores(truth: list[str], probs: list[float], threshold: float) -> dict:
    pred = ["clear" if p >= threshold else "cloudy" for p in probs]
    c = Counter(zip(truth, pred))
    tp, fn = c[("clear", "clear")], c[("clear", "cloudy")]
    fp, tn = c[("cloudy", "clear")], c[("cloudy", "cloudy")]
    n = max(1, len(truth))
    return {"n": len(truth), "acc": (tp + tn) / n * 100,
            "clear_ok": tp, "clear_missed": fn, "cloudy_ok": tn, "false_clear": fp,
            "precision": tp / max(1, tp + fp) * 100, "recall": tp / max(1, tp + fn) * 100}


def table(name: str, files: list[tuple[Path, str]], models: list[Model],
          thresholds: list[float]) -> str:
    truth = [t for _, t in files]
    counts = Counter(truth)
    lines = [f"{name}: {len(files)} images ({counts['clear']} clear, {counts['cloudy']} cloudy)",
             f"  {'model':34} {'P(clear)>=':>10} {'acc':>6} {'clear->clear':>12} {'clear->cloudy':>13} "
             f"{'cloudy->clear':>13} {'cloudy->cloudy':>14} {'Clear prec':>10} {'recall':>7}"]
    probs = p_clear(models, [p for p, _ in files])
    for m, pr in zip(models, probs):
        for th in thresholds:
            s = scores(truth, pr, th)
            lines.append(f"  {m.name:34} {th:>10.2f} {s['acc']:5.1f}% {s['clear_ok']:>12} "
                         f"{s['clear_missed']:>13} {s['false_clear']:>13} {s['cloudy_ok']:>14} "
                         f"{s['precision']:9.1f}% {s['recall']:6.1f}%")
    return "\n".join(lines)
