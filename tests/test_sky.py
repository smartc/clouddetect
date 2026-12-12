from datetime import date

from clouddetect.sky import Ephemeris, moon_phase, moon_svg


def test_ephemeris_next_events_are_in_the_future():
    e = Ephemeris().get(51.48, 0.0)
    for k in ("sunrise", "sunset"):
        assert e[k] is not None and e[k] > e["now"]
    assert e["sunrise"] != e["sunset"]
    assert 0 <= e["phase"]["illumination"] <= 1


def test_moon_phase_names():
    # 2026-12-24 is near full moon, 2026-12-09 near new moon
    assert moon_phase(date(2026, 12, 24))["illumination"] > 0.9
    assert moon_phase(date(2026, 12, 9))["illumination"] < 0.1


def test_moon_svg():
    for f in (0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9):
        assert moon_svg(f).startswith("<svg")
