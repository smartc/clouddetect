"""Label captured frames Clear / Cloudy / Hold from sensors that don't depend on the model.

Sources, finest first (each optional; configure them in a labeling JSON file):

* **Star counts** from indi-allsky SQLite databases (the live DB and any backups).
* **IR sky temperature**: JSON-lines readings files (``*.jsonl`` or ``*.jsonl.gz``),
  one object per line with ``time`` (ISO 8601), ``ambient`` and ``sky`` (deg C).
* **Home Assistant hourly statistics** (``ha-stats`` writes them) for star counts,
  ambient and sky temperature, used where the minute data has gaps.

The IR signal is the *excess*: (ambient - sky) - slope x ambient, which takes out
most of the ambient-temperature dependence of a clear sky's IR temperature.

Night, with ``night_sources`` = ``both`` (the default): Clear only when stars and IR
both say clear over the +/- window; Cloudy when one says cloudy and the other doesn't
say clear; anything else is Hold.  ``stars`` or ``ir`` decides from that source alone,
with stricter thresholds (nothing cross-checks it), for setups with only one of the
two; ``available`` uses both where both have data and either one alone otherwise.
Star thresholds drop while the moon is up.  Day: IR only, with stricter thresholds.
Thin and partly cloudy skies count as Cloudy, so the model stays binary.

Writes hard links (copies across file systems) into ``OUT/{night,day}/{Clear,Cloudy,Hold}/``
and every frame's inputs and decision to ``OUT/manifest.csv``.
"""

from __future__ import annotations

import copy
import csv
import glob
import gzip
import json
import logging
import math
import os
import shutil
import sqlite3
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from astral import Observer
from astral import moon as amoon
from astral import sun as asun

from .common import capture_time

log = logging.getLogger(__name__)
UTC = timezone.utc

DEFAULTS = {
    "indi_allsky": {
        "databases": [],      # paths or globs, relative to this file
        "timezone": "UTC",    # indi-allsky stores local times: the camera host's IANA zone
    },
    "ir_readings": None,      # folder of *.jsonl / *.jsonl.gz readings
    "home_assistant": {
        "url": None,
        "token_file": None,
        "verify_ssl": True,
        "stats_file": "ha_stats.json",
        "entities": {"stars": None, "ambient": None, "sky": None},
    },
    "rules": {
        "night_sources": "both",       # both | stars | ir | available
        "single_star_factor": 1.25,    # one source alone: need this many times the stars...
        "single_excess_margin": 3.0,   # ...or this much more IR excess (and less, for cloudy)
        "window_minutes": 15,          # minute data is taken over +/- this
        "min_samples": 10,             # fewer samples in the window: don't trust it
        "ambient_slope": 0.58,
        "stars_cloudy": 50,            # at most this many stars (moon down, sun below the next) = cloudy
        "stars_cloudy_max_sun": -12.0,
        "moon_up_star_factor": 0.65,   # moonlight washes out faint stars
        "day_excess_clear": 28.0,
        "day_excess_cloudy": 12.0,
        # Night thresholds by season. Warm, humid nights have a much lower clear-sky
        # excess, and short twilight nights give fewer stars.
        "seasons": {
            "cold": {"stars_clear": 800, "excess_clear": 26.0, "excess_cloudy": 15.0},
            "shoulder": {"stars_clear": 600, "excess_clear": 20.0, "excess_cloudy": 10.0},
            "warm": {"stars_clear": 600, "excess_clear": 15.0, "excess_cloudy": 6.0},
        },
        # Month (local to the camera) -> season. Northern hemisphere by default.
        "season_by_month": {"1": "cold", "2": "cold", "3": "cold", "4": "shoulder",
                            "5": "warm", "6": "warm", "7": "warm", "8": "warm",
                            "9": "shoulder", "10": "cold", "11": "cold", "12": "cold"},
    },
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Path | None) -> tuple[dict, Path]:
    """The labeling config merged over the defaults, and the folder relative paths start from."""
    if path is None:
        return copy.deepcopy(DEFAULTS), Path.cwd()
    conf = _merge(DEFAULTS, json.loads(path.read_text()))
    mode = conf["rules"]["night_sources"]
    if mode not in ("both", "stars", "ir", "available"):
        raise ValueError(f"rules.night_sources must be both, stars, ir or available, not {mode!r}")
    return conf, path.resolve().parent


def resolve(base: Path, p: str | None) -> Path | None:
    if not p:
        return None
    q = Path(os.path.expanduser(p))
    return q if q.is_absolute() else base / q


class Series:
    """Time-sorted values with a min/max-able window."""

    def __init__(self, pts):
        pts = sorted(pts, key=lambda p: p[0])
        self.t = [p[0] for p in pts]
        self.v = [p[1] for p in pts]

    def __len__(self):
        return len(self.t)

    def window(self, lo: datetime, hi: datetime) -> list:
        return self.v[bisect_left(self.t, lo):bisect_right(self.t, hi)]

    def span(self) -> str:
        return f"{self.t[0]:%Y-%m-%d}..{self.t[-1]:%Y-%m-%d}" if self.t else "none"


def load_stars(paths: list[Path], tz: ZoneInfo) -> Series:
    pts = {}
    for db in paths:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            for created, stars in con.execute(
                    "select createDate, stars from image where stars is not null"):
                t = datetime.fromisoformat(str(created))
                t = (t.replace(tzinfo=tz) if t.tzinfo is None else t).astimezone(UTC)
                pts[t] = stars
        finally:
            con.close()
    return Series(pts.items())


def load_ir(folder: Path | None) -> Series:
    pts = []
    if folder is None:
        return Series(pts)
    for f in sorted(folder.glob("*.jsonl*")):
        opener = gzip.open if f.suffix == ".gz" else open
        with opener(f, "rt") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    amb, sky = r.get("ambient"), r.get("sky")
                    if amb is None or sky is None:
                        continue
                    t = datetime.fromisoformat(r["time"])
                    pts.append(((t if t.tzinfo else t.replace(tzinfo=UTC)).astimezone(UTC),
                                (float(amb), float(sky))))
                except (ValueError, KeyError, TypeError):
                    continue
    return Series(pts)


def load_ha(path: Path | None, entities: dict) -> tuple[dict, dict, dict]:
    """Hourly stats keyed by hour start (UTC), for stars, ambient and sky."""
    if path is None or not path.exists():
        return {}, {}, {}
    data = json.loads(path.read_text())

    def hourly(eid):
        return {datetime.fromtimestamp(e["start"] / 1000, UTC): e for e in data.get(eid or "", [])}

    return hourly(entities.get("stars")), hourly(entities.get("ambient")), hourly(entities.get("sky"))


@dataclass
class Sources:
    stars: Series
    ir: Series
    ha: tuple[dict, dict, dict]


def load_sources(conf: dict, base: Path) -> Sources:
    ia = conf["indi_allsky"]
    dbs = sorted({Path(p) for pat in ia["databases"]
                  for p in glob.glob(str(resolve(base, pat)))})
    ha = conf["home_assistant"]
    return Sources(load_stars(dbs, ZoneInfo(ia["timezone"])),
                   load_ir(resolve(base, conf["ir_readings"])),
                   load_ha(resolve(base, ha["stats_file"]), ha["entities"]))


def excess(ambient: float, sky: float, slope: float) -> float:
    return ambient - sky - slope * ambient


def features(t: datetime, src: Sources, rules: dict) -> tuple[str, float | None, float | None,
                                                              float | None, float | None]:
    """(sources used, stars min, stars max, excess min, excess max) around time t."""
    w = timedelta(minutes=rules["window_minutes"])
    slope = rules["ambient_slope"]
    s = src.stars.window(t - w, t + w)
    x = [excess(a, k, slope) for a, k in src.ir.window(t - w, t + w)]
    used = []
    smin = smax = xmin = xmax = None
    if len(s) >= rules["min_samples"]:
        smin, smax = min(s), max(s)
        used.append("stars:min")
    if len(x) >= rules["min_samples"]:
        xmin, xmax = min(x), max(x)
        used.append("ir:min")
    hour = t.replace(minute=0, second=0, microsecond=0)
    ha_stars, ha_amb, ha_sky = src.ha
    if smin is None and hour in ha_stars and ha_stars[hour].get("min") is not None:
        smin, smax = ha_stars[hour]["min"], ha_stars[hour]["max"]
        used.append("stars:hour")
    if (xmin is None and hour in ha_amb and hour in ha_sky
            and None not in (ha_amb[hour].get("mean"), ha_sky[hour].get("min"), ha_sky[hour].get("max"))):
        # Conservative bounds for the hour: ambient drifts slowly, the sky
        # temperature carries the cloud signal.
        a, k = ha_amb[hour], ha_sky[hour]
        xmin, xmax = excess(a["mean"], k["max"], slope), excess(a["mean"], k["min"], slope)
        used.append("ir:hour")
    return "+".join(used), smin, smax, xmin, xmax


def decide(period: str, smin, smax, xmin, xmax, moon_alt: float, sun_alt: float,
           month: int, rules: dict) -> tuple[str, str]:
    """(label, reason) for one frame."""
    if period == "day":
        if xmin is None:
            return "Hold", "no IR"
        if xmin >= rules["day_excess_clear"]:
            return "Clear", "IR clear"
        if xmax <= rules["day_excess_cloudy"]:
            return "Cloudy", "IR cloudy"
        return "Hold", "IR in between"
    season = rules["seasons"][rules["season_by_month"][str(month)]]
    s_clear = season["stars_clear"] * (rules["moon_up_star_factor"] if moon_alt >= 0 else 1.0)
    if smin is None:
        st = "?"
    elif smin >= s_clear:
        st = "clear"
    elif smax <= rules["stars_cloudy"] and moon_alt < 0 and sun_alt < rules["stars_cloudy_max_sun"]:
        st = "cloudy"
    else:
        st = "mid"
    if xmin is None:
        ir = "?"
    elif xmin >= season["excess_clear"]:
        ir = "clear"
    elif xmax <= season["excess_cloudy"]:
        ir = "cloudy"
    else:
        ir = "mid"
    mode = rules.get("night_sources", "both")
    if mode == "available":
        mode = "both" if st != "?" and ir != "?" else ("stars" if st != "?" else "ir")
    if mode == "stars":
        if smin is not None and smin >= s_clear * rules["single_star_factor"]:
            return "Clear", "stars clear"
        return ("Cloudy", "stars cloudy") if st == "cloudy" else ("Hold", f"stars {st}")
    if mode == "ir":
        margin = rules["single_excess_margin"]
        if xmin is not None and xmin >= season["excess_clear"] + margin:
            return "Clear", "IR clear"
        if xmax is not None and xmax <= season["excess_cloudy"] - margin:
            return "Cloudy", "IR cloudy"
        return "Hold", f"IR {ir}"
    if st == "clear" and ir == "clear":
        return "Clear", "stars+IR clear"
    if "cloudy" in (st, ir) and "clear" not in (st, ir):
        return "Cloudy", f"stars {st} / IR {ir}"
    return "Hold", f"stars {st} / IR {ir}"


def moon_altitude(obs: Observer, t: datetime) -> float:
    """Apparent moon altitude for an observer on the ground, in degrees.

    astral gives the geocentric altitude; subtract the moon's parallax (~0.95 deg,
    which is what decides "moon up" near the horizon) and add refraction."""
    geo = amoon.elevation(obs, t)
    topo = geo - math.degrees(math.asin(math.sin(math.radians(0.95)) * math.cos(math.radians(geo))))
    if topo >= -1.0:
        topo += 1.02 / math.tan(math.radians(topo + 10.3 / (topo + 5.11))) / 60.0
    return topo


def frames(root: Path) -> list[tuple[str, str, datetime, dict]]:
    """(relative path, period, UTC time, capture-log entry) for every captured frame."""
    out = []
    for sub, period in (("nighttime", "night"), ("daytime", "day")):
        d = root / sub
        if not d.is_dir():
            continue
        logged = {}
        cl = d / "capture_log.json"
        if cl.exists():
            try:
                logged = {e["filename"]: e for e in json.loads(cl.read_text())}
            except (ValueError, KeyError, TypeError):
                log.warning("Unreadable %s; using filenames only", cl)
        for p in sorted(d.glob("*.jpg")):
            t = capture_time(p.name)
            if t is not None:
                out.append((f"{sub}/{p.name}", period, t, logged.get(p.name, {})))
    return out


def label(frames_dir: Path, conf: dict, base: Path, latitude: float, longitude: float,
          out: Path | None = None) -> list[dict]:
    """Label every frame; with ``out``, also write the folders and manifest.csv."""
    rules = conf["rules"]
    tz = ZoneInfo(conf["indi_allsky"]["timezone"])
    src = load_sources(conf, base)
    log.info("Stars: %d points (%s); IR: %d points (%s); HA hours: %d",
             len(src.stars), src.stars.span(), len(src.ir), src.ir.span(), len(src.ha[0]))
    obs = Observer(latitude, longitude)
    rows = []
    for rel, period, t, entry in frames(frames_dir):
        moon_alt = round(moon_altitude(obs, t), 1)
        sun_alt = round(asun.elevation(obs, t), 1)
        used, smin, smax, xmin, xmax = features(t, src, rules)
        lab, why = decide(period, smin, smax, xmin, xmax, moon_alt, sun_alt,
                          t.astimezone(tz).month, rules)
        r1 = lambda v: None if v is None else round(v, 1)  # noqa: E731
        rows.append({"file": rel, "period": period, "label": lab, "reason": why, "source": used,
                     "stars_min": smin, "stars_max": smax, "x_min": r1(xmin), "x_max": r1(xmax),
                     "moon_alt": moon_alt, "sun_alt": sun_alt,
                     "model_class": entry.get("class_name"), "model_conf": entry.get("confidence"),
                     "time": t.isoformat()})
    if out is not None and rows:
        write(frames_dir, rows, out)
    return rows


def _link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write(frames_dir: Path, rows: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for r in rows:
        dst = out / r["period"] / r["label"] / Path(r["file"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            _link(frames_dir / r["file"], dst)
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary(rows: list[dict]) -> str:
    c = Counter((r["period"], r["label"]) for r in rows)
    return "\n".join(f"  {p:5} {lab:6} {c[(p, lab)]:6}" for p in ("night", "day")
                     for lab in ("Clear", "Cloudy", "Hold") if c[(p, lab)])
