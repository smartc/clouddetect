"""Sun and moon ephemeris for the dashboard: next sunrise/sunset, moonrise/moonset, moon phase."""

from __future__ import annotations

import math
import threading
import time
from datetime import date, datetime, timedelta

from astral import Observer
from astral import moon as amoon
from astral import sun as asun

SYNODIC = 29.530588853  # days
ASTRAL_CYCLE = 28.0      # astral.moon.phase() runs 0..27.99

PHASES = [  # (upper bound in days of age, name)
    (1.84566, "New moon"), (5.53699, "Waxing crescent"), (9.22831, "First quarter"),
    (12.91963, "Waxing gibbous"), (16.61096, "Full moon"), (20.30228, "Waning gibbous"),
    (23.99361, "Last quarter"), (27.68493, "Waning crescent"), (99, "New moon"),
]


def _next_event(fn, obs: Observer, now: datetime, days: int = 3) -> datetime | None:
    """First event from fn(observer, date, tz) after now, searching today and the next days."""
    tz = now.tzinfo
    for d in range(days):
        day = now.date() + timedelta(days=d)
        try:
            t = fn(obs, day, tz)
        except ValueError:  # no such event that day (polar day/night, moon not rising)
            continue
        if t is not None and t > now:
            return t
    return None


def moon_phase(day: date) -> dict:
    frac = amoon.phase(day) / ASTRAL_CYCLE        # 0 new, 0.25 first quarter, 0.5 full, 0.75 last
    age = frac * SYNODIC
    illum = (1 - math.cos(2 * math.pi * frac)) / 2
    name = next(n for bound, n in PHASES if age < bound)
    return {"fraction": frac, "age_days": age, "illumination": illum, "name": name,
            "waxing": frac < 0.5}


def moon_svg(frac: float, size: int = 64) -> str:
    """Moon disc lit for the phase fraction (northern hemisphere: waxing lit on the right)."""
    r = size / 2 - 1
    c = size / 2
    k = math.cos(2 * math.pi * frac)          # 1 new .. -1 full
    rx = abs(k) * r
    # Lit limb: right half when waxing, left half when waning.
    limb_sweep = 1 if frac < 0.5 else 0
    # Terminator bulges toward the lit side when gibbous (k < 0), away when crescent.
    term_sweep = (0 if k > 0 else 1) if frac < 0.5 else (1 if k > 0 else 0)
    top, bottom = f"{c:.2f} {c - r:.2f}", f"{c:.2f} {c + r:.2f}"
    path = (f"M {top} A {r:.2f} {r:.2f} 0 0 {limb_sweep} {bottom} "
            f"A {rx:.2f} {r:.2f} 0 0 {term_sweep} {top} Z")
    return (f'<svg class="moon-icon" width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
            f'role="img" aria-label="Moon phase">'
            f'<circle cx="{c}" cy="{c}" r="{r:.2f}" fill="#2d3561"/>'
            f'<path d="{path}" fill="#e0e0e0"/></svg>')


class Ephemeris:
    """Cached for a minute: moonrise/moonset searches cost a few milliseconds each."""

    def __init__(self):
        self._lock = threading.Lock()
        self._key = None
        self._value: dict | None = None

    def get(self, lat: float, lon: float) -> dict:
        key = (round(lat, 4), round(lon, 4), int(time.time() // 60))
        with self._lock:
            if key != self._key:
                self._value = self._compute(lat, lon)
                self._key = key
            return self._value

    @staticmethod
    def _compute(lat: float, lon: float) -> dict:
        obs = Observer(lat, lon)
        now = datetime.now().astimezone()
        phase = moon_phase(now.date())
        return {
            "now": now,
            "sunrise": _next_event(lambda o, d, tz: asun.sunrise(o, d, tzinfo=tz), obs, now),
            "sunset": _next_event(lambda o, d, tz: asun.sunset(o, d, tzinfo=tz), obs, now),
            "moonrise": _next_event(amoon.moonrise, obs, now),
            "moonset": _next_event(amoon.moonset, obs, now),
            "moon_up": amoon.elevation(obs, now) > 0,
            "phase": phase,
            "svg": moon_svg(phase["fraction"]),
        }
