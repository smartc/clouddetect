import json
from datetime import datetime, timedelta, timezone

import pytest
from PIL import Image

from clouddetect.labels import HandLabels


@pytest.fixture
def frames(tmp_path):
    root = tmp_path / "training"
    for sub, base, confs in (("nighttime", datetime(2026, 1, 10, 6, tzinfo=timezone.utc), [55.0, 99.0, 70.0]),
                             ("daytime", datetime(2026, 1, 10, 19, tzinfo=timezone.utc), [None])):
        (root / sub).mkdir(parents=True)
        log = []
        for k, conf in enumerate(confs):
            t = base + timedelta(minutes=15 * k)
            name = f"{t:%Y%m%d_%H%M%S}.jpg"
            Image.new("RGB", (32, 32)).save(root / sub / name)
            if conf is not None:
                log.append({"filename": name, "class_name": "Cloudy", "confidence": conf})
        (root / sub / "capture_log.json").write_text(json.dumps(log))
    return root


def test_queue_orders_and_filters(tmp_path, frames):
    h = HandLabels(tmp_path / "hand")
    unsure = [f["file"] for f in h.queue(frames, order="unsure")]
    assert unsure[0].endswith("060000.jpg") and unsure[-1].startswith("daytime/")   # 55% first, unscored last
    assert [f["file"] for f in h.queue(frames, order="newest")][0].startswith("daytime/")
    assert all(f["period"] == "night" for f in h.queue(frames, period="night"))
    assert len(h.queue(frames, n=2)) == 2
    first = unsure[0]
    assert first not in [f["file"] for f in h.queue(frames, exclude={first})]


def test_label_relabel_undo_and_links(tmp_path, frames):
    h = HandLabels(tmp_path / "hand")
    f = h.queue(frames, order="oldest")[0]["file"]
    name = f.split("/")[1]
    h.set(frames, f, "Clear")
    assert (tmp_path / "hand" / "Clear" / name).exists()
    assert f not in [q["file"] for q in h.queue(frames)]
    h.set(frames, f, "Cloudy")                       # relabel moves the link
    assert not (tmp_path / "hand" / "Clear" / name).exists()
    assert (tmp_path / "hand" / "Cloudy" / name).exists()
    assert h.counts(frames) == {"clear": 0, "cloudy": 1, "skipped": 0, "remaining": 3, "total": 4}
    assert [e["file"] for e in h.undo(frames)] == [f]     # back to Clear
    assert h.label_of(f) == "Clear" and (tmp_path / "hand" / "Clear" / name).exists()
    # the journal survives a restart
    assert HandLabels(tmp_path / "hand").label_of(f) == "Clear"
    assert [e["file"] for e in h.undo(frames)] == [f] and h.label_of(f) is None
    assert not any((tmp_path / "hand" / c / name).exists() for c in ("Clear", "Cloudy"))
    assert h.undo(frames) == []


def test_skip_is_not_linked_and_paths_are_checked(tmp_path, frames):
    h = HandLabels(tmp_path / "hand")
    f = h.queue(frames)[0]["file"]
    h.set(frames, f, "Skip")
    assert h.counts(frames)["skipped"] == 1
    assert not list((tmp_path / "hand").glob("*/*.jpg"))
    for bad in ("../etc/passwd", "nighttime/../../x.jpg", "other/20260110_060000.jpg", "nighttime/nope.jpg"):
        with pytest.raises((ValueError, FileNotFoundError)):
            h.set(frames, bad, "Clear")
    with pytest.raises(ValueError):
        h.set(frames, f, "Maybe")


def test_purge_removes_frame_everywhere(tmp_path, frames):
    import os
    h = HandLabels(tmp_path / "hand")
    f = h.queue(frames, order="oldest")[0]["file"]
    keep = h.queue(frames, order="oldest")[1]["file"]
    name = f.split("/")[1]
    h.set(frames, f, "Cloudy")
    h.set(frames, keep, "Clear")
    auto = tmp_path / "autolabel"
    (auto / "2026-12-12" / "night" / "Cloudy").mkdir(parents=True)
    os.link(frames / f, auto / "2026-12-12" / "night" / "Cloudy" / name)

    removed = h.purge(frames, f, auto)
    assert removed == [f, "hand label", "1 autolabel link"]
    assert not (frames / f).exists()
    assert name not in (frames / "nighttime" / "capture_log.json").read_text()
    assert not (tmp_path / "hand" / "Cloudy" / name).exists()
    assert not (auto / "2026-12-12" / "night" / "Cloudy" / name).exists()
    assert f not in (tmp_path / "hand" / "labels.jsonl").read_text()
    assert f not in [r["file"] for r in h.recent()] and f not in [q["file"] for q in h.queue(frames)]
    # the rest is untouched; undo now reaches the earlier label, not the purged frame
    assert h.label_of(keep) == "Clear" and (frames / keep).exists()
    assert h.counts(frames)["total"] == 3
    assert [e["file"] for e in h.undo(frames)] == [keep]
    with pytest.raises(FileNotFoundError):
        h.purge(frames, f, auto)
    with pytest.raises(ValueError):
        h.purge(frames, "../settings.json", auto)


def test_page_is_saved_and_undone_as_one_batch(tmp_path, frames):
    h = HandLabels(tmp_path / "hand")
    single = h.queue(frames, order="oldest")[0]["file"]
    h.set(frames, single, "Cloudy")
    page = [f["file"] for f in h.queue(frames, order="oldest", n=3)]
    assert h.set_many(frames, {page[0]: "Clear", page[1]: "Cloudy", page[2]: "Skip"}) == 3
    assert h.counts(frames) == {"clear": 1, "cloudy": 2, "skipped": 1, "remaining": 0, "total": 4}
    assert (tmp_path / "hand" / "Clear" / page[0].split("/")[1]).exists()
    # all or nothing: one bad file or label saves none of the page
    for bad in ({page[0]: "Cloudy", "nighttime/nope.jpg": "Clear"}, {page[0]: "Cloudy", page[1]: "Maybe"}):
        with pytest.raises((ValueError, FileNotFoundError)):
            h.set_many(frames, bad)
        assert h.label_of(page[0]) == "Clear"
    undone = h.undo(frames)                          # the whole page, not just its last frame
    assert [(e["file"], e["label"]) for e in undone] == list(zip(page, ("Clear", "Cloudy", "Skip")))
    assert all(h.label_of(f) is None for f in page) and h.label_of(single) == "Cloudy"
    assert not (tmp_path / "hand" / "Clear" / page[0].split("/")[1]).exists()
    assert HandLabels(tmp_path / "hand").label_of(page[0]) is None   # the journal agrees after a restart
    assert [e["file"] for e in h.undo(frames)] == [single]            # then the single decision before it
    assert h.set_many(frames, {}) == 0


def test_grouped_order_puts_confident_calls_together(tmp_path):
    root = tmp_path / "training" / "nighttime"
    root.mkdir(parents=True)
    log = []
    calls = [("Cloudy", 95.0), ("Clear", 60.0), (None, None), ("Clear", 99.0), ("Cloudy", 85.0), ("Clear", 90.0)]
    for k, (cls, conf) in enumerate(calls):
        name = f"20260110_06{k:02d}00.jpg"
        Image.new("RGB", (8, 8)).save(root / name)
        if cls:
            log.append({"filename": name, "class_name": cls, "confidence": conf})
    (root / "capture_log.json").write_text(json.dumps(log))
    h = HandLabels(tmp_path / "hand")
    got = [(f["model_class"], f["model_conf"]) for f in h.queue(root.parent, order="grouped", n=10)]
    assert got == [("Clear", 99.0), ("Clear", 90.0), ("Cloudy", 95.0), ("Cloudy", 85.0), ("Clear", 60.0), (None, None)]


def test_library_filters_pages_and_sources(tmp_path, frames):
    h = HandLabels(tmp_path / "hand")
    files = [f["file"] for f in h.queue(frames, order="oldest", n=4)]
    h.set_many(frames, {files[0]: "Clear", files[1]: "Cloudy", files[2]: "Cloudy"})
    with open(tmp_path / "hand" / "labels.jsonl", "a") as fh:     # an imported label
        fh.write(json.dumps({"file": files[3], "label": "Clear", "at": 1, "source": "import"}) + "\n")
    h = HandLabels(tmp_path / "hand")
    lib = h.library(frames)
    assert lib["total"] == 4 and lib["pages"] == 1 and lib["sources"] == ["import", "label page"]
    assert [i["file"] for i in h.library(frames, order="oldest")["items"]] == files
    assert {i["file"] for i in h.library(frames, label="Cloudy")["items"]} == {files[1], files[2]}
    assert [i["file"] for i in h.library(frames, source="import")["items"]] == [files[3]]
    assert h.library(frames, source="import")["items"][0]["label"] == "Clear"
    assert all(i["period"] == "night" for i in h.library(frames, period="night")["items"])
    paged = h.library(frames, order="oldest", n=3, page=1)
    assert paged["pages"] == 2 and [i["file"] for i in paged["items"]] == [files[3]]
    assert h.library(frames, n=3, page=9)["page"] == 1                    # clamped to the last page
    assert [i["file"] for i in h.library(frames, order="random", seed=4)["items"]] == \
           [i["file"] for i in h.library(frames, order="random", seed=4)["items"]]
    h.set_many(frames, {files[3]: "Cloudy"})                              # relabelled on the page
    assert h.library(frames, source="import")["total"] == 0
