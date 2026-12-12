import json
import random
from types import SimpleNamespace

import numpy as np
from PIL import Image

from clouddetect.training import Signature, TrainingCapture, signature, similar

T = {"interval": 7200, "min_gap": 1800, "skip_similar": True, "similar_within": 21600,
     "similar_image_diff": 6.0, "similar_p_cloudy": 0.15}


def sig(level=50.0, cls="Clear", p=0.1, day=False):
    return Signature(np.full((32, 32), level, np.float32), day, cls, p)


def run(cap, frames, t=T):
    """Offer (time, signature) pairs; return the times captured."""
    got = []
    for now, s in frames:
        if cap.offer(now, s, t) == "capture":
            cap.last_capture, cap.last_sig, cap.due = now, s, False
            got.append(now)
    return got


def test_average_interval_and_minimum_gap():
    cap = TrainingCapture(random.Random(7))
    # a new frame every minute for 60 days, every one different
    got = run(cap, [(i * 60.0, sig(level=i % 250)) for i in range(60 * 24 * 60)],
              dict(T, skip_similar=False))
    expected = 60 * 86400 / 7200                                   # 720
    assert 0.9 * expected < len(got) < 1.1 * expected
    gaps = np.diff(got)
    assert gaps.min() >= 1800 and gaps.std() > 1000               # spread out, not a fixed grid


def test_near_duplicates_wait_for_change():
    cap = TrainingCapture(SimpleNamespace(random=lambda: -1.0))   # always due
    assert run(cap, [(0.0, sig())]) == [0.0]
    # due again after the gap, but the sky looks the same: keep waiting
    assert cap.offer(2000.0, sig(level=52), T) == "similar" and cap.due
    assert cap.offer(2060.0, sig(level=51, p=0.2), T) == "similar"
    assert cap.skipped_similar == 2
    # a different verdict, a P(cloudy) jump, or a changed image each count as different
    for different in (sig(cls="Cloudy", p=0.9), sig(p=0.4), sig(level=70)):
        assert cap.offer(2120.0, different, T) == "capture"
    # after similar_within the same sky is saved anyway
    assert cap.offer(21600.0 + 1, sig(), T) == "capture"
    # within the minimum gap nothing happens at all
    cap.last_capture = 30000.0
    assert cap.offer(30100.0, sig(level=200), T) == "gap"


def test_similar_rules():
    assert similar(sig(), sig(level=55), 6.0, 0.15)
    assert not similar(sig(), sig(level=57), 6.0, 0.15)
    assert not similar(sig(), sig(day=True), 6.0, 0.15)
    assert similar(sig(cls=None, p=None), sig(), 6.0, 0.15)      # no verdict: the image decides


def test_signature_and_seed_from_disk(tmp_path):
    night = tmp_path / "nighttime"
    night.mkdir()
    Image.new("RGB", (400, 400), (40, 40, 40)).save(night / "20261212_030000.jpg")
    Image.new("RGB", (400, 400), (90, 90, 90)).save(night / "20261212_050000.jpg")
    (night / "capture_log.json").write_text(json.dumps(
        [{"filename": "20261212_050000.jpg", "class_name": "Cloudy", "p_cloudy": 0.97}]))
    cap = TrainingCapture()
    cap.seed(tmp_path, now=1000.0)
    assert cap.last_file == "nighttime/20261212_050000.jpg"
    assert cap.last_sig.class_name == "Cloudy" and abs(cap.last_sig.thumb.mean() - 90) < 2
    assert cap.last_capture < 1000.0
    s = signature(Image.new("RGB", (224, 224), (90, 90, 90)), False)
    assert s.thumb.shape == (32, 32) and similar(s, cap.last_sig, 6.0, 0.15)
