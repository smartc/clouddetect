"""Sky state: debounce of raw readings, and the grace period without images.

Rules:

* A raw reading only comes from a *new* image, so one image never counts twice.
* The confirmed state changes after ``pending_count`` consecutive new readings
  that disagree with it.  The first reading after start-up, after daytime or
  after an "unknown" period is adopted at once (as the old service did), so a
  restart doesn't leave the monitor unsafe for minutes.
* While the source isn't fresh (stale or unreachable), the last confirmed
  state is *held* for ``grace_period`` seconds, then the state becomes
  ``unknown``.
* By day (sun above the threshold) no detection runs and the state is ``daytime``.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def _word(cloudy: bool) -> str:
    return "cloudy" if cloudy else "clear"


class SkyState:
    def __init__(self):
        self.confirmed: bool | None = None    # True cloudy / False clear / None unknown
        self.pending: bool | None = None
        self.count = 0
        self.daytime = False
        self.lost_since: float | None = None  # when the source stopped being fresh
        self.holding = False
        self.changed_at: float | None = None  # when the confirmed state last changed

    # -- one call per cycle -------------------------------------------------
    def observe(self, now: float, *, daytime: bool, fresh: bool,
                reading: bool | None, pending_count: int, grace: float) -> None:
        if daytime:
            if not self.daytime:
                log.info("Daytime: detection paused")
                self._set(None, now)
            self.daytime = True
            self.holding = False
            self.lost_since = None
            self._clear_pending()
            return
        if self.daytime:
            log.info("Night: detection running")
            self.daytime = False

        if fresh:
            if self.lost_since is not None:
                log.info("Image source fresh again")
            self.lost_since = None
            self.holding = False
            if reading is not None:
                self._reading(reading, max(1, pending_count), now)
            return

        # No fresh image this cycle.
        if self.lost_since is None:
            self.lost_since = now
        if self.confirmed is not None and now - self.lost_since <= grace:
            if not self.holding:
                log.info("No fresh image: holding %s for up to %ds", _word(self.confirmed), grace)
            self.holding = True
        else:
            if self.confirmed is not None:
                log.warning("No fresh image for %ds: state unknown", now - self.lost_since)
            self.holding = False
            self._set(None, now)
            self._clear_pending()

    def _reading(self, cloudy: bool, pending_count: int, now: float) -> None:
        if self.confirmed is None:
            log.info("State: %s (first reading)", _word(cloudy))
            self._set(cloudy, now)
            self._clear_pending()
            return
        if cloudy == self.confirmed:
            if self.pending is not None:
                log.info("Pending change cancelled, staying %s", _word(cloudy))
            self._clear_pending()
            return
        if self.pending != cloudy:
            self.pending, self.count = cloudy, 1
        else:
            self.count += 1
        if self.count >= pending_count:
            log.info("State: %s -> %s", _word(self.confirmed), _word(cloudy))
            self._set(cloudy, now)
            self._clear_pending()
        else:
            log.info("Pending %s (%d/%d)", _word(cloudy), self.count, pending_count)

    def _set(self, value: bool | None, now: float) -> None:
        if value != self.confirmed:
            self.changed_at = now
        self.confirmed = value

    def _clear_pending(self) -> None:
        self.pending, self.count = None, 0

    # -- results -------------------------------------------------------------
    @property
    def state(self) -> str:
        if self.daytime:
            return "daytime"
        if self.confirmed is None:
            return "unknown"
        return _word(self.confirmed)

    def is_safe(self, daytime_safe: bool) -> bool:
        s = self.state
        return s == "clear" or (s == "daytime" and daytime_safe)

    def hold_remaining(self, now: float, grace: float) -> float | None:
        if not self.holding or self.lost_since is None:
            return None
        return max(0.0, grace - (now - self.lost_since))
