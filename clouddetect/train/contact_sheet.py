"""A contact sheet of a random sample of autolabel decisions, for spot checks."""

from __future__ import annotations

import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw

TILE = 320
COLS = 4


def rows(manifest: Path, label: str | None = None, period: str | None = None,
         reason: str | None = None) -> list[dict]:
    with open(manifest, newline="") as fh:
        out = list(csv.DictReader(fh))
    return [r for r in out
            if (label is None or r["label"].lower() == label.lower())
            and (period is None or r["period"] == period)
            and (reason is None or reason.lower() in r["reason"].lower())]


def sheet(frames_dir: Path, chosen: list[dict], out: Path) -> None:
    n_rows = max(1, (len(chosen) + COLS - 1) // COLS)
    canvas = Image.new("RGB", (COLS * TILE, n_rows * TILE))
    draw = ImageDraw.Draw(canvas)
    for i, r in enumerate(chosen):
        x, y = (i % COLS) * TILE, (i // COLS) * TILE
        try:
            with Image.open(frames_dir / r["file"]) as im:
                im = im.convert("RGB")
                im.thumbnail((TILE, TILE))
                canvas.paste(im, (x, y))
        except OSError:
            draw.text((x + 4, y + 24), "missing", fill=(255, 80, 80))
        draw.text((x + 4, y + 4), f"{i} {r['time'][:16]} {r['label']}", fill=(255, 255, 0))
        draw.text((x + 4, y + TILE - 16),
                  f"stars {r['stars_min'] or '?'}-{r['stars_max'] or '?'}  "
                  f"IR {r['x_min'] or '?'}..{r['x_max'] or '?'}", fill=(255, 255, 0))
    canvas.save(out, quality=85)


def sample(manifest: Path, frames_dir: Path, out: Path, n: int = 16, seed: int = 1,
           **filters) -> list[dict]:
    matching = rows(manifest, **filters)
    chosen = random.Random(seed).sample(matching, min(n, len(matching)))
    if chosen:
        sheet(frames_dir, chosen, out)
    return chosen
