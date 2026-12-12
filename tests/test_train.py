import csv
import gzip
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from PIL import Image

from clouddetect.train import autolabel, contact_sheet, dataset, evaluate
from clouddetect.train.common import capture_time, day_boundary_utc, image_folder, night_group

UTC = timezone.utc
RULES = autolabel.DEFAULTS["rules"]


def test_capture_time_and_night_group():
    assert capture_time("autonight_20261212_031500.jpg") == datetime(2026, 12, 12, 3, 15, tzinfo=UTC)
    assert capture_time("nothing.jpg") is None
    b = day_boundary_utc(-75.0)                        # local solar noon 17:00 UTC
    assert b == 17.0
    # Evening and the following early morning are the same night...
    assert night_group("20261211_230000.jpg", b) == night_group("20261212_100000.jpg", b)
    # ...the next evening is not.
    assert night_group("20261212_230000.jpg", b) != night_group("20261212_100000.jpg", b)


def test_split_keeps_nights_together(tmp_path):
    pytest.importorskip("sklearn")
    from clouddetect.train.common import split

    for cls in ("clear", "cloudy"):
        (tmp_path / cls).mkdir()
        for night in range(10):
            for k in range(4):
                t = datetime(2026, 11, 1, 4, tzinfo=UTC) + timedelta(days=night, minutes=15 * k)
                (tmp_path / cls / f"{t:%Y%m%d_%H%M%S}.jpg").touch()
    _, samples = image_folder(tmp_path)
    tr, va, how = split(samples, 17.0)
    nights = lambda idx: {night_group(samples[i][0], 17.0) for i in idx}  # noqa: E731
    assert not nights(tr) & nights(va) and "nights held out" in how


def test_decide_rules():
    d = lambda *a: autolabel.decide(*a, RULES)[0]  # noqa: E731
    # night, January (cold): stars >= 800 and excess >= 26 -> Clear
    assert d("night", 900, 1200, 27, 30, -10, -30, 1) == "Clear"
    # moon up lowers the star threshold to 800 * 0.65 = 520
    assert d("night", 600, 900, 27, 30, 20, -30, 1) == "Clear"
    assert d("night", 600, 900, 27, 30, -10, -30, 1) == "Hold"
    # IR cloudy, stars unknown -> Cloudy; IR cloudy but stars clear -> Hold
    assert d("night", None, None, 5, 10, -10, -30, 1) == "Cloudy"
    assert d("night", 900, 1200, 5, 10, -10, -30, 1) == "Hold"
    # summer thresholds are lower
    assert d("night", 700, 900, 16, 20, -10, -30, 7) == "Clear"
    # day: IR only
    assert d("day", None, None, 30, 35, 10, 30, 7) == "Clear"
    assert d("day", None, None, 5, 11, 10, 30, 7) == "Cloudy"
    assert d("day", None, None, None, None, 10, 30, 7) == "Hold"


def test_single_source_rules():
    rules = dict(RULES, night_sources="stars")
    d = lambda *a, r=rules: autolabel.decide(*a, r)[0]  # noqa: E731
    # stars alone: 1.25 x 800 = 1000 needed for Clear (January, moon down)
    assert d("night", 1100, 1500, None, None, -10, -30, 1) == "Clear"
    assert d("night", 900, 1200, None, None, -10, -30, 1) == "Hold"
    assert d("night", 5, 20, None, None, -10, -30, 1) == "Cloudy"
    # the default rule never calls Clear from stars alone
    assert autolabel.decide("night", 1100, 1500, None, None, -10, -30, 1, RULES)[0] == "Hold"
    ir = dict(RULES, night_sources="ir")
    assert d("night", None, None, 30, 33, -10, -30, 1, r=ir) == "Clear"       # >= 26 + 3
    assert d("night", None, None, 27, 30, -10, -30, 1, r=ir) == "Hold"
    assert d("night", None, None, 5, 11, -10, -30, 1, r=ir) == "Cloudy"       # <= 15 - 3
    av = dict(RULES, night_sources="available")
    assert d("night", 1100, 1500, None, None, -10, -30, 1, r=av) == "Clear"   # stars alone
    assert d("night", 900, 1200, 27, 30, -10, -30, 1, r=av) == "Clear"        # both, normal rule


def test_bad_night_sources(tmp_path):
    f = tmp_path / "labeling.json"
    f.write_text(json.dumps({"rules": {"night_sources": "all"}}))
    with pytest.raises(ValueError):
        autolabel.load_config(f)


def _frames(root: Path, times: dict[str, list[datetime]]):
    for sub, ts in times.items():
        (root / sub).mkdir(parents=True)
        log = []
        for t in ts:
            name = f"{t:%Y%m%d_%H%M%S}.jpg"
            Image.new("RGB", (64, 64), (20, 20, 40)).save(root / sub / name)
            log.append({"filename": name, "timestamp": t.isoformat(), "class_name": "Clear",
                        "confidence": 90.0})
        (root / sub / "capture_log.json").write_text(json.dumps(log))


def test_autolabel_end_to_end(tmp_path):
    clear_t = datetime(2026, 1, 10, 7, 0, tzinfo=UTC)     # 2 am local, January
    cloudy_t = datetime(2026, 1, 11, 7, 0, tzinfo=UTC)
    _frames(tmp_path / "frames", {"nighttime": [clear_t, cloudy_t]})

    # indi-allsky DB in local time (UTC-5): many stars the first night, few the second
    db = tmp_path / "indi-allsky.sqlite"
    con = sqlite3.connect(db)
    con.execute("create table image (createDate text, stars integer)")
    tz = timedelta(hours=-5)
    for base, stars in ((clear_t, 1500), (cloudy_t, 10)):
        for m in range(-15, 16, 2):
            con.execute("insert into image values (?, ?)",
                        ((base + timedelta(minutes=m) + tz).replace(tzinfo=None).isoformat(" "), stars))
    con.commit()
    con.close()

    readings = tmp_path / "readings"
    readings.mkdir()
    with gzip.open(readings / "2026-01-10.jsonl.gz", "wt") as fh:
        for base, sky in ((clear_t, -45.0), (cloudy_t, -12.0)):
            for m in range(-15, 16):
                fh.write(json.dumps({"time": (base + timedelta(minutes=m)).isoformat(),
                                     "ambient": -10.0, "sky": sky}) + "\n")

    conf_file = tmp_path / "labeling.json"
    conf_file.write_text(json.dumps({"indi_allsky": {"databases": ["*.sqlite"], "timezone": "Etc/GMT+5"},
                                     "ir_readings": "readings"}))
    conf, base = autolabel.load_config(conf_file)
    out = tmp_path / "out"
    rows = autolabel.label(tmp_path / "frames", conf, base, 40.0, -75.0, out)
    by_time = {r["time"][:10]: r for r in rows}
    assert by_time["2026-01-10"]["label"] == "Clear"
    assert by_time["2026-01-11"]["label"] == "Cloudy"
    assert by_time["2026-01-10"]["source"] == "stars:min+ir:min"
    assert (out / "night" / "Clear" / f"{clear_t:%Y%m%d_%H%M%S}.jpg").exists()
    with open(out / "manifest.csv") as fh:
        assert len(list(csv.DictReader(fh))) == 2

    sheet = tmp_path / "sheet.jpg"
    chosen = contact_sheet.sample(out / "manifest.csv", tmp_path / "frames", sheet, n=4, label="Clear")
    assert len(chosen) == 1 and sheet.exists()

    ds = tmp_path / "ds"
    r = dataset.build(ds, autolabel=out, max_size=32, workers=1)
    assert (r["clear"], r["cloudy"]) == (1, 1)
    f = next((ds / "clear").glob("*.jpg"))
    assert f.name.startswith("autonight_") and capture_time(f.name) == clear_t
    assert max(Image.open(f).size) == 32


def test_moon_altitude_is_topocentric():
    from astral import Observer
    from astral import moon as amoon

    obs = Observer(40.0, -75.0)
    t = next(t for t in (datetime(2026, 12, 1, tzinfo=UTC) + timedelta(hours=h) for h in range(24 * 30))
             if amoon.elevation(obs, t) > 40)
    # High in the sky refraction is tiny: about one parallax (0.95 deg x cos alt) lower.
    assert 0.5 < amoon.elevation(obs, t) - autolabel.moon_altitude(obs, t) < 0.8


def test_scores():
    s = evaluate.scores(["clear", "clear", "cloudy", "cloudy"], [0.95, 0.6, 0.7, 0.1], 0.9)
    assert (s["clear_ok"], s["clear_missed"], s["false_clear"], s["cloudy_ok"]) == (1, 1, 0, 2)
    assert s["acc"] == 75.0 and s["precision"] == 100.0 and s["recall"] == 50.0
