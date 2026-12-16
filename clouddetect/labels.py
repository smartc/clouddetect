"""Hand labels for captured training frames, made on the Label page.

Every decision is appended to ``<root>/labels.jsonl`` (``{"file", "label", "at"}``;
the last line for a file wins).  A page of the grid is saved as one batch: its lines
share a ``"batch"`` id, and Undo drops the last batch (or the last single decision).  Clear and
Cloudy frames are mirrored as hard links (copies across file systems) in
``<root>/Clear/`` and ``<root>/Cloudy/``, the layout ``build-dataset --hand`` reads.
Skip is recorded but not linked.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

from astral import Observer
from astral import sun as asun

from .training import remove_from_log
from .train.autolabel import frames as list_frames
from .train.autolabel import moon_altitude

LABELS = ("Clear", "Cloudy", "Skip")
ORDERS = ("grouped", "unsure", "newest", "oldest", "random")
SURE = 80.0      # model confidence (%) at capture that counts as a confident call, for "grouped"
PERIODS = ("all", "night", "day")


class HandLabels:
    def __init__(self, root: Path):
        self.root = root
        self.journal = root / "labels.jsonl"
        self._lock = threading.Lock()
        self._labels: dict[str, str] = {}
        self._history: list[dict] = []
        self._frames_key = None
        self._frames: list[dict] = []
        self._load()

    # --- labels ---------------------------------------------------------

    def _load(self) -> None:
        if not self.journal.exists():
            return
        for line in self.journal.read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("label") in LABELS and e.get("file"):
                self._history.append(e)
                self._labels[e["file"]] = e["label"]

    def _rewrite(self) -> None:
        tmp = self.journal.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(e) + "\n" for e in self._history))
        tmp.replace(self.journal)

    def _place(self, frames_dir: Path, file: str, label: str | None) -> None:
        """Make the Clear/Cloudy links agree with the file's label."""
        name = Path(file).name
        for cls in ("Clear", "Cloudy"):
            link = self.root / cls / name
            if cls == label:
                if not link.exists():
                    link.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(frames_dir / file, link)
                    except OSError:
                        shutil.copy2(frames_dir / file, link)
            elif link.exists():
                link.unlink()

    def set(self, frames_dir: Path, file: str, label: str) -> None:
        if label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}")
        self.check(frames_dir, file)
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            self._place(frames_dir, file, label)
            e = {"file": file, "label": label, "at": round(time.time())}
            self._history.append(e)
            self._labels[file] = label
            with open(self.journal, "a") as fh:
                fh.write(json.dumps(e) + "\n")

    def set_many(self, frames_dir: Path, labels: dict[str, str]) -> int:
        """Label a page of frames as one batch (one Undo reverts it).  All or nothing."""
        for file, label in labels.items():
            if label not in LABELS:
                raise ValueError(f"label must be one of {LABELS}")
            self.check(frames_dir, file)
        if not labels:
            return 0
        now = time.time()
        batch = int(now * 1000)
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            lines = []
            for file, label in labels.items():
                self._place(frames_dir, file, label)
                e = {"file": file, "label": label, "at": round(now), "batch": batch}
                self._history.append(e)
                self._labels[file] = label
                lines.append(json.dumps(e) + "\n")
            with open(self.journal, "a") as fh:
                fh.write("".join(lines))
        return len(labels)

    def undo(self, frames_dir: Path) -> list[dict]:
        """Drop the last batch (a saved page) or the last single decision.

        Returns the undone decisions, newest last; each file is now unlabelled or
        back to its earlier label."""
        with self._lock:
            if not self._history:
                return []
            last = self._history[-1]
            batch = last.get("batch")
            undone = []
            while self._history and (self._history[-1] is last or
                                     (batch is not None and self._history[-1].get("batch") == batch)):
                undone.append(self._history.pop())
            undone.reverse()
            for file in dict.fromkeys(e["file"] for e in undone):
                prev = next((e["label"] for e in reversed(self._history) if e["file"] == file), None)
                if prev:
                    self._labels[file] = prev
                else:
                    self._labels.pop(file, None)
                self._place(frames_dir, file, prev)
            self._rewrite()
            return undone

    def purge(self, frames_dir: Path, file: str, autolabel_root: Path | None = None) -> list[str]:
        """Delete a captured frame for good: the file, its capture-log entry, its hand label
        (links and journal lines) and its links in autolabel output.  Returns what was removed."""
        path = self.check(frames_dir, file)
        name = path.name
        removed = [file]
        with self._lock:
            self._place(frames_dir, file, None)
            if file in self._labels:
                self._labels.pop(file)
                self._history = [e for e in self._history if e["file"] != file]
                self._rewrite()
                removed.append("hand label")
            if autolabel_root and autolabel_root.is_dir():
                links = list(autolabel_root.glob(f"*/*/*/{name}"))
                for link in links:
                    link.unlink()
                if links:
                    removed.append(f"{len(links)} autolabel link{'s' if len(links) > 1 else ''}")
            remove_from_log(path.parent / "capture_log.json", name)
            path.unlink()
            self._frames_key = None
        return removed

    def label_of(self, file: str) -> str | None:
        return self._labels.get(file)

    def recent(self, n: int = 12) -> list[dict]:
        seen, out = set(), []
        for e in reversed(self._history):
            if e["file"] not in seen:
                seen.add(e["file"])
                out.append({"file": e["file"], "label": self._labels[e["file"]]})
            if len(out) >= n:
                break
        return out

    # --- frames ---------------------------------------------------------

    def frames(self, frames_dir: Path) -> list[dict]:
        """Captured frames, cached until a capture folder changes."""
        key = (str(frames_dir),) + tuple(
            (p.stat().st_mtime if p.exists() else 0)
            for sub in ("nighttime", "daytime")
            for p in (frames_dir / sub, frames_dir / sub / "capture_log.json"))
        with self._lock:
            if key != self._frames_key:
                self._frames = [{"file": rel, "period": period, "time": t,
                                 "model_class": e.get("class_name"), "model_conf": e.get("confidence")}
                                for rel, period, t, e in list_frames(frames_dir)]
                self._frames_key = key
            return self._frames

    def check(self, frames_dir: Path, file: str) -> Path:
        """The frame's path, if ``file`` names a captured frame (no path tricks)."""
        parts = Path(file).parts
        if len(parts) != 2 or parts[0] not in ("nighttime", "daytime") or not parts[1].endswith(".jpg"):
            raise ValueError("not a captured frame")
        p = frames_dir / parts[0] / parts[1]
        if not p.is_file():
            raise FileNotFoundError(file)
        return p

    def queue(self, frames_dir: Path, period: str = "all", order: str = "unsure",
              exclude: set[str] = frozenset(), n: int = 5) -> list[dict]:
        """The next ``n`` unlabelled frames."""
        todo = [f for f in self.frames(frames_dir)
                if f["file"] not in self._labels and f["file"] not in exclude
                and (period == "all" or f["period"] == period)]
        if order == "grouped":   # confident Clear, confident Cloudy, unsure, unscored; oldest first in each
            todo.sort(key=lambda f: (group_rank(f), f["time"]))
        elif order == "newest":
            todo.sort(key=lambda f: f["time"], reverse=True)
        elif order == "oldest":
            todo.sort(key=lambda f: f["time"])
        elif order == "random":
            todo = random.sample(todo, min(n, len(todo)))
        else:   # unsure: the model's least confident calls first, frames it never scored last
            todo.sort(key=lambda f: (f["model_conf"] is None, f["model_conf"] or 0, f["time"]))
        return todo[:n]

    def sources(self) -> dict[str, str]:
        """Where each file's current label came from: the "source" of its last journal line
        (e.g. an import), or "label page" for decisions made on the page."""
        with self._lock:
            return {e["file"]: e.get("source") or "label page" for e in self._history}

    def library(self, frames_dir: Path, label: str = "all", period: str = "all", source: str = "all",
                order: str = "newest", page: int = 0, n: int = 40, seed: int = 0) -> dict:
        """A page of labelled frames, for browsing and relabelling.

        label: Clear / Cloudy / Skip / all; source: one of ``sources()``'s values or all;
        order: newest / oldest / random (stable for a given seed)."""
        srcs = self.sources()
        sel = [f for f in self.frames(frames_dir)
               if f["file"] in self._labels
               and (label == "all" or self._labels[f["file"]] == label)
               and (period == "all" or f["period"] == period)
               and (source == "all" or srcs.get(f["file"]) == source)]
        if order == "random":
            random.Random(seed).shuffle(sel)
        else:
            sel.sort(key=lambda f: f["time"], reverse=order != "oldest")
        total = len(sel)
        page = max(0, min(page, max(0, (total - 1) // n)))
        items = [{**f, "label": self._labels[f["file"]], "source": srcs.get(f["file"])}
                 for f in sel[page * n:(page + 1) * n]]
        return {"items": items, "total": total, "page": page, "pages": max(1, -(-total // n)),
                "sources": sorted(set(srcs.values()))}

    def counts(self, frames_dir: Path, period: str = "all") -> dict:
        fs = [f for f in self.frames(frames_dir) if period == "all" or f["period"] == period]
        c = {k: 0 for k in LABELS}
        for f in fs:
            lab = self._labels.get(f["file"])
            if lab:
                c[lab] += 1
        return {"clear": c["Clear"], "cloudy": c["Cloudy"], "skipped": c["Skip"],
                "remaining": len(fs) - sum(c.values()), "total": len(fs)}


def group_rank(f: dict) -> int:
    """0 the model was sure of Clear, 1 sure of Cloudy, 2 unsure, 3 not scored at capture."""
    cls, conf = f.get("model_class"), f.get("model_conf")
    if not cls or conf is None:
        return 3
    if conf < SURE:
        return 2
    return 0 if str(cls).lower() == "clear" else 1


def describe(f: dict, lat: float, lon: float) -> dict:
    """A frame for the page: local time, sun and moon altitude, the model's call at capture."""
    t: datetime = f["time"]
    obs = Observer(lat, lon)
    return {"file": f["file"], "period": f["period"],
            "time": t.astimezone().strftime("%Y-%m-%d %H:%M"),
            "sun": round(asun.elevation(obs, t), 1), "moon": round(moon_altitude(obs, t), 1),
            "model_class": f["model_class"], "model_conf": f["model_conf"],
            "group": ("sure-clear", "sure-cloudy", "unsure", "unscored")[group_rank(f)],
            **{k: f[k] for k in ("label", "source") if k in f}}
