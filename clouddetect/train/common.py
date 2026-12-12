"""Shared by training and evaluation: capture times, night groups, the train/validation split."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
_TS = re.compile(r"(\d{8})_(\d{6})")


def capture_time(name: str | Path) -> datetime | None:
    """UTC time from a ``YYYYmmdd_HHMMSS`` capture filename (prefixes are allowed)."""
    m = _TS.search(Path(name).name)
    if not m:
        return None
    try:
        return datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def day_boundary_utc(longitude: float) -> float:
    """UTC hour of local solar noon: splitting days there keeps each night in one group."""
    return (12.0 - longitude / 15.0) % 24.0


def night_group(name: str | Path, boundary_utc: float) -> str | None:
    """The date of the night a frame belongs to, from its filename, or None."""
    t = capture_time(name)
    if t is None:
        return None
    return (t - timedelta(hours=boundary_utc)).strftime("%Y-%m-%d")


def image_folder(root: Path) -> tuple[list[str], list[tuple[Path, int]]]:
    """An ImageFolder set without torch: (class names, [(path, class index)]).

    Classes are the sorted subfolder names, as torchvision orders them."""
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    samples = [(p, i) for i, c in enumerate(classes)
               for p in sorted((root / c).iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES]
    return classes, samples


def split(samples: list[tuple[Path, int]], boundary_utc: float, *, grouped: bool = True,
          val_fraction: float = 0.2, seed: int = 42) -> tuple[list[int], list[int], str]:
    """Train and validation indices, and a line describing the split.

    Frames minutes apart are near duplicates, so by default whole nights are
    held out together (stratified by class).  Falls back to a random
    stratified split if a filename has no timestamp."""
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split

    targets = [t for _, t in samples]
    groups = [night_group(p, boundary_utc) for p, _ in samples]
    if grouped and None not in groups:
        folds = StratifiedGroupKFold(n_splits=max(2, round(1 / val_fraction)), shuffle=True,
                                     random_state=seed)
        tr, va = next(folds.split(range(len(samples)), targets, groups))
        tr, va = [int(i) for i in tr], [int(i) for i in va]
        held = len({groups[i] for i in va})
        return tr, va, f"grouped by night: {held} of {len(set(groups))} nights held out"
    tr, va = train_test_split(list(range(len(samples))), test_size=val_fraction,
                              stratify=targets, random_state=seed)
    why = "some filenames have no timestamp" if grouped else "requested"
    return list(tr), list(va), f"random split ({why})"
