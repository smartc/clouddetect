from clouddetect.state import SkyState

N = dict(daytime=False, pending_count=3, grace=600)


def obs(s, t, reading=None, fresh=True, **kw):
    s.observe(t, fresh=fresh, reading=reading, **{**N, **kw})
    return s.state


def test_first_reading_adopted_immediately():
    s = SkyState()
    assert s.state == "unknown"
    assert obs(s, 0, False) == "clear"
    assert s.is_safe(False)


def test_debounce_needs_consecutive_readings():
    s = SkyState()
    obs(s, 0, False)
    assert obs(s, 60, True) == "clear"
    assert s.pending is True and s.count == 1
    assert obs(s, 120, True) == "clear"
    assert obs(s, 180, True) == "cloudy"
    assert s.pending is None


def test_pending_cancelled_by_agreeing_reading():
    s = SkyState()
    obs(s, 0, False)
    obs(s, 60, True)
    obs(s, 120, True)
    assert obs(s, 180, False) == "clear"
    assert s.pending is None
    obs(s, 240, True)
    assert s.count == 1


def test_fresh_without_new_image_changes_nothing():
    s = SkyState()
    obs(s, 0, False)
    obs(s, 60, True)
    obs(s, 120, None)          # same image again: not a reading
    assert s.count == 1


def test_grace_period_holds_then_unknown():
    s = SkyState()
    obs(s, 0, False)
    assert obs(s, 60, fresh=False) == "clear"
    assert s.holding and s.is_safe(False)
    assert s.hold_remaining(360, 600) == 300
    assert obs(s, 660, fresh=False) == "clear"     # exactly at the limit: still held
    assert obs(s, 661, fresh=False) == "unknown"
    assert not s.holding and not s.is_safe(False)


def test_recovery_after_unknown_adopts_first_reading():
    s = SkyState()
    obs(s, 0, True)
    obs(s, 60, fresh=False, grace=0)
    obs(s, 61, fresh=False, grace=0)
    assert s.state == "unknown"
    assert obs(s, 120, False) == "clear"


def test_source_back_within_grace_resumes_without_reset():
    s = SkyState()
    obs(s, 0, False)
    obs(s, 60, True)                 # pending cloudy 1/3
    obs(s, 120, fresh=False)         # holding
    assert obs(s, 180, True) == "clear"
    assert not s.holding
    assert s.count == 2


def test_grace_zero_goes_unknown_at_once():
    s = SkyState()
    obs(s, 0, False)
    assert obs(s, 60, fresh=False, grace=0) == "clear"   # 0 s elapsed at first miss
    assert obs(s, 61, fresh=False, grace=0) == "unknown"


def test_daytime():
    s = SkyState()
    obs(s, 0, False)
    assert obs(s, 60, None, daytime=True) == "daytime"
    assert not s.is_safe(False)
    assert s.is_safe(True)
    assert obs(s, 120, True) == "cloudy"   # first reading at night adopted at once


def test_never_seen_source_is_unknown():
    s = SkyState()
    assert obs(s, 0, fresh=False) == "unknown"
