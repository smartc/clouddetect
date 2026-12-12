"""Gather labelled frames into an ImageFolder training set (``clear/``, ``cloudy/``).

Sources: ``autolabel`` output (``{night,day}/{Clear,Cloudy}``; Hold is skipped) and
hand-sorted folders that contain ``Clear/`` and ``Cloudy/`` subfolders.  Images are
shrunk to ``max_size`` on the long side (training uses 224 px).  Filenames keep their
``YYYYmmdd_HHMMSS`` timestamp, behind a source tag, so training can hold out whole nights.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from .common import IMAGE_SUFFIXES

CLASSES = ("Clear", "Cloudy")


def _shrink(job: tuple[Path, Path, int]) -> int:
    src, dst, size = job
    if dst.exists():
        return 0
    with Image.open(src) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
        tmp = dst.with_suffix(".tmp.jpg")
        im.save(tmp, quality=90)
        tmp.replace(dst)
    return 1


def _folder(d: Path) -> list[Path]:
    return sorted(p for p in d.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES) if d.is_dir() else []


def build(out: Path, autolabel: Path | None = None, hand: list[Path] = (), max_size: int = 640,
          include_day: bool = True, workers: int | None = None) -> dict:
    """Build (or top up) the set; returns the class counts."""
    jobs = []

    def add(src_dir: Path, cls: str, tag: str):
        for f in _folder(src_dir):
            jobs.append((f, out / cls.lower() / f"{tag}_{f.stem}.jpg", max_size))

    if autolabel:
        for period in ("night", "day") if include_day else ("night",):
            for cls in CLASSES:
                add(autolabel / period / cls, cls, f"auto{period}")
    for h in hand:
        for cls in CLASSES:
            add(h / cls, cls, f"hand-{h.name}")
    for cls in CLASSES:
        (out / cls.lower()).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as ex:
        made = sum(ex.map(_shrink, jobs, chunksize=32))
    counts = {c.lower(): len(_folder(out / c.lower())) for c in CLASSES}
    return {"sources": len(jobs), "new": made, **counts}
