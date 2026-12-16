"""Worker, Alpaca and web UI end to end, with a local file as the image source."""

import os
import time

import pytest

from clouddetect import alpaca, web
from clouddetect.config import Settings
from clouddetect.models import ModelRegistry
from clouddetect.worker import Worker

from .conftest import has_models

pytestmark = pytest.mark.skipif(not has_models(), reason="no models in models/")


@pytest.fixture
def worker(cfg, sky_jpg):
    s = Settings(cfg.data_dir / "settings.json")
    # Pick a night-time sun threshold so detection always runs.
    s.update({"image_url": str(sky_jpg), "daytime_threshold": 90, "pending_count": 2,
              "grace_period": 120, "stale_after": 3600,
              "training": {"enabled": True, "interval": 600, "min_gap": 0,
                           "output_dir": str(cfg.data_dir / "training")}})
    w = Worker(cfg, s, ModelRegistry(cfg.models_dir))
    w.training.rng = AlwaysDue()
    return w


class AlwaysDue:
    """Stands in for random.Random: every new frame makes a capture due."""
    def random(self):
        return -1.0


def run(w, force=False):
    w.cycle(force)
    w.last_cycle = time.time()


def test_cycle_scores_and_publishes(worker):
    run(worker)
    st = worker.status()
    assert st["source"]["status"] == "fresh"
    assert st["raw_class"] in ("Clear", "Cloudy")
    assert st["state"] in ("clear", "cloudy")
    assert worker.input_png and worker.display_jpeg
    assert st["model"] == worker.registry.list()[0].name
    # history and training frame written
    assert worker.history.since(1)
    assert list((worker.settings.training_dir() / "nighttime").glob("*.jpg"))


def test_same_image_is_not_a_second_reading(worker):
    run(worker)
    t = worker.pred_time
    run(worker)
    assert worker.pred_time == t


def test_missing_image_holds_then_unknown(worker, sky_jpg):
    run(worker)
    state = worker.state.state
    os.unlink(sky_jpg)
    run(worker)
    assert worker.status()["source"]["status"] == "unreachable"
    assert worker.state.state == state and worker.state.holding
    worker.state.lost_since -= 1000
    run(worker)
    assert worker.state.state == "unknown"
    assert worker.is_safe() is False


def test_stalled_loop_is_unsafe(worker):
    run(worker)
    worker.state.confirmed = False
    assert worker.is_safe()
    worker.last_cycle = time.time() - 10_000
    assert worker.is_safe() is False


def test_alpaca(worker, cfg):
    run(worker)
    worker.state.confirmed, worker.state.daytime = False, False
    c = alpaca.create_app(worker, cfg).test_client()
    j = c.get("/management/v1/configureddevices?ClientTransactionID=5").get_json()
    assert [d["DeviceType"] for d in j["Value"]] == ["SafetyMonitor", "Switch"] and j["ClientTransactionID"] == 5
    assert j["Value"][0]["UniqueID"] != j["Value"][1]["UniqueID"]
    assert c.get("/management/apiversions").get_json()["Value"] == [1]
    j = c.get("/api/v1/safetymonitor/0/issafe?clientid=7&ClientTransactionID=9").get_json()
    assert j["Value"] is True and j["ErrorNumber"] == 0 and j["ClientTransactionID"] == 9
    assert c.get("/api/v1/safetymonitor/0/connected?ClientID=7").get_json()["Value"] is False
    r = c.put("/api/v1/safetymonitor/0/connected", data={"Connected": "True", "ClientID": "7"})
    assert r.get_json()["ErrorNumber"] == 0 and "Value" not in r.get_json()
    assert c.get("/api/v1/safetymonitor/0/connected?ClientID=7").get_json()["Value"] is True
    assert c.get("/api/v1/safetymonitor/0/connected?ClientID=8").get_json()["Value"] is False
    assert c.get("/api/v1/safetymonitor/0/interfaceversion").get_json()["Value"] == 3
    ds = c.get("/api/v1/safetymonitor/0/devicestate").get_json()["Value"]
    assert ds[0] == {"Name": "IsSafe", "Value": True}
    # strict connect: unconnected client sees False
    worker.settings.update({"alpaca_strict_connect": True})
    assert c.get("/api/v1/safetymonitor/0/issafe?ClientID=8").get_json()["Value"] is False
    assert c.get("/api/v1/safetymonitor/0/issafe?ClientID=7").get_json()["Value"] is True
    # cloudy -> unsafe
    worker.state.confirmed = True
    assert c.get("/api/v1/safetymonitor/0/issafe?ClientID=7").get_json()["Value"] is False
    # errors
    assert c.get("/api/v1/safetymonitor/1/issafe").status_code == 400
    assert c.get("/api/v1/safetymonitor/0/issafe?ClientID=abc").status_code == 400
    assert c.put("/api/v1/safetymonitor/0/connected", data={"Connected": "maybe"}).status_code == 400
    assert c.put("/api/v1/safetymonitor/0/action", data={"Action": "x", "Parameters": ""}).get_json()["ErrorNumber"] == 0x40C
    assert c.put("/api/v1/safetymonitor/0/commandblind", data={"Command": "x", "Raw": "False"}).get_json()["ErrorNumber"] == 0x400
    assert c.put("/api/v1/safetymonitor/0/commandblind", data={}).status_code == 400


def test_web_pages(worker, cfg):
    run(worker)
    info = lambda: {"enabled": True, "port": 11112, "clients": 0, "discovery": "off"}  # noqa: E731
    c = web.create_app(worker, cfg, info).test_client()
    for path in ("/", "/models", "/settings", "/api/status", "/api/history",
                 "/image/latest.jpg", "/image/input.png", "/image/full.jpg"):
        assert c.get(path).status_code == 200, path
    j = c.get("/api/status").get_json()
    assert "sky" in j["cells"] and j["items"]
    cmp = c.post("/api/compare").get_json()
    assert len(cmp) == len(worker.registry.list()) and all("p_cloudy" in m for m in cmp)


def test_settings_form_round_trip(worker, cfg):
    info = lambda: {"enabled": True, "port": 11112, "clients": 0, "discovery": "off"}  # noqa: E731
    c = web.create_app(worker, cfg, info).test_client()
    s = worker.settings.snapshot()
    form = {"image_url": "http://example.invalid/x.jpg", "fetch_timeout": "10", "interval": "45",
            "stale_after_min": "5", "grace_min": "12.5", "pending_count": "4", "latitude": "40.0",
            "longitude": "-75.0", "daytime_threshold": "-8", "history_days": "30", "verify_ssl": "1",
            "mqtt_broker": "b", "mqtt_port": "1883", "mqtt_topic": "t", "mqtt_password": "",
            "training_interval_min": "90", "training_min_gap_min": "20", "training_similar_within_h": "4",
            "training_skip_similar": "1", "training_dir": "data/training", "training_enabled": "1"}
    r = c.post("/settings", data=form)
    assert r.status_code == 303 and "saved=1" in r.headers["Location"]
    n = worker.settings.snapshot()
    assert n["grace_period"] == 750 and n["interval"] == 45 and n["pending_count"] == 4
    t = n["training"]
    assert (t["interval"], t["min_gap"], t["similar_within"], t["skip_similar"]) == (5400, 1200, 14400, True)
    assert n["mqtt"]["password"] == s["mqtt"]["password"]       # empty field keeps it
    assert n["mqtt"]["enabled"] is False and n["daytime_safe"] is False
    bad = dict(form, interval="2")
    r = c.post("/settings", data=bad)
    assert "error=" in r.headers["Location"]
    assert worker.settings.get("interval") == 45


def test_activate_model(worker):
    run(worker)
    names = [i.name for i in worker.registry.list()]
    other = names[-1]
    worker.activate(other)
    run(worker, force=worker._force)
    assert worker.model.name == other and worker.pred.model == other
    with pytest.raises(FileNotFoundError):
        worker.activate("../etc/passwd.onnx")


def test_alpaca_switch(worker, cfg):
    run(worker)
    worker.state.confirmed, worker.state.daytime = True, False   # cloudy
    c = alpaca.create_app(worker, cfg).test_client()
    g = lambda m, **q: c.get(f"/api/v1/switch/0/{m}", query_string=q).get_json()  # noqa: E731
    assert g("maxswitch")["Value"] == 2
    assert g("getswitchname", Id=0)["Value"] == "Cloudy"
    assert g("getswitchname", Id=1)["Value"] == "Cloud probability"
    assert g("getswitch", Id=0)["Value"] is True and g("getswitchvalue", Id=0)["Value"] == 1.0
    p = g("getswitchvalue", Id=1)["Value"]
    assert 0 <= p <= 100 and g("maxswitchvalue", Id=1)["Value"] == 100.0
    assert g("canwrite", Id=0)["Value"] is False and g("canasync", Id=0)["Value"] is False
    # unknown counts as cloudy; clear and daytime don't
    worker.state.confirmed = None
    assert g("getswitch", Id=0)["Value"] is True
    worker.state.confirmed = False
    assert g("getswitch", Id=0)["Value"] is False
    worker.state.daytime = True
    assert g("getswitch", Id=0)["Value"] is False
    # errors
    assert g("getswitch", Id=2)["ErrorNumber"] == 0x401
    assert c.get("/api/v1/switch/0/getswitch").status_code == 400
    assert c.get("/api/v1/switch/0/getswitch?Id=x").status_code == 400
    r = c.put("/api/v1/switch/0/setswitch", data={"Id": "0", "State": "True"}).get_json()
    assert r["ErrorNumber"] == 0x400
    assert c.put("/api/v1/switch/0/setswitch", data={"Id": "0"}).status_code == 400
    assert c.put("/api/v1/switch/0/setswitchvalue", data={"Id": "0", "Value": "x"}).status_code == 400
    ds = {d["Name"]: d["Value"] for d in g("devicestate")["Value"]}
    assert "GetSwitch0" in ds and "GetSwitchValue1" in ds and "GetSwitch2" not in ds and "TimeStamp" in ds
    # strict connect
    worker.settings.update({"alpaca_strict_connect": True})
    assert g("getswitch", Id=0, ClientID=3)["ErrorNumber"] == 0x407
    c.put("/api/v1/switch/0/connect", data={"ClientID": "3"})
    assert g("getswitch", Id=0, ClientID=3)["ErrorNumber"] == 0
    # URL paths and PUT names are case-sensitive
    assert c.get("/api/v1/SWITCH/0/maxswitch").status_code == 400
    assert c.get("/api/v1/switch/0/MaxSwitch").status_code == 400
    assert c.put("/api/v1/switch/0/connected", data={"connected": "True"}).status_code == 400


def test_detect_by_day(worker):
    worker.settings.update({"daytime_threshold": -90})        # the sun is always "up"
    run(worker)
    assert worker.daytime and not worker.paused
    assert worker.pred is not None and worker.state.state in ("clear", "cloudy")
    assert worker.status()["sun_altitude"] is not None


def test_detection_paused_by_day_when_off(worker):
    worker.settings.update({"daytime_threshold": -90, "detect_by_day": False})
    run(worker)
    assert worker.paused and worker.pred is None
    assert worker.state.state == "daytime" and worker.is_safe() is False
    worker.settings.update({"daytime_safe": True})
    assert worker.is_safe() is True


def test_label_page(worker, cfg):
    run(worker)                                   # captures one training frame
    info = lambda: {"enabled": True, "port": 11112, "clients": 0, "discovery": "off"}  # noqa: E731
    c = web.create_app(worker, cfg, info).test_client()
    assert c.get("/label").status_code == 200
    j = c.post("/api/label/queue", json={}).get_json()
    assert j["counts"]["total"] == 1 and len(j["queue"]) == 1
    f = j["queue"][0]["file"]
    img = c.get(f"/label/frame/{f}?w=200")
    assert img.status_code == 200 and img.mimetype == "image/jpeg"
    assert c.get("/label/frame/nighttime/..%2Fsettings.json").status_code == 404
    j = c.post("/api/label", json={"file": f, "label": "Clear"}).get_json()
    assert j["counts"]["clear"] == 1 and not j["queue"] and j["recent"][0]["label"] == "Clear"
    assert c.post("/api/label", json={"file": f, "label": "Nope"}).status_code == 400
    j = c.post("/api/label/undo", json={}).get_json()
    assert j["undone"][0]["file"] == f and j["undone"][0]["label"] == "Clear" and j["counts"]["clear"] == 0
    # a page of the grid: saved as one batch, undone as one
    j = c.post("/api/label/batch", json={"labels": {f: "Cloudy"}, "n": 40}).get_json()
    assert j["saved"] == 1 and j["counts"]["cloudy"] == 1 and not j["queue"]
    assert c.post("/api/label/batch", json={"labels": {f: "Maybe"}}).status_code == 400
    assert c.post("/api/label/batch", json={"labels": ["x"]}).status_code == 400
    j = c.post("/api/label/undo", json={}).get_json()
    assert [u["file"] for u in j["undone"]] == [f] and j["counts"]["cloudy"] == 0
    c.post("/api/label/batch", json={"labels": {f: "Clear"}})
    j = c.post("/api/label/library", json={"label": "Clear"}).get_json()
    assert j["total"] == 1 and j["items"][0]["file"] == f and j["items"][0]["label"] == "Clear"
    assert j["items"][0]["source"] == "label page" and "time" in j["items"][0]
    assert c.post("/api/label/library", json={"label": "Cloudy"}).get_json()["total"] == 0
    assert c.post("/api/label/library", json={"page": "x"}).status_code == 400
    assert c.post("/api/label/library", json={"n": 200}).get_json()["pages"] == 1
    j = c.post("/api/label/undo", json={}).get_json()
    assert j["undone"][0]["restored"] is None
    plain, boosted = (c.get(f"/label/frame/{f}?w=64{q}").data for q in ("", "&boost=1"))
    assert plain != boosted
    j = c.post("/api/label/purge", json={"file": f}).get_json()
    assert j["purged"][0] == f and j["counts"]["total"] == 0
    assert not (worker.settings.training_dir() / f).exists()
    assert c.post("/api/label/purge", json={"file": f}).status_code == 400


def test_model_download_and_delete(worker, cfg):
    run(worker)
    names = [i.name for i in worker.registry.list()]
    if len(names) < 2:
        pytest.skip("needs two models")
    info = lambda: {"enabled": True, "port": 11112, "clients": 0, "discovery": "off"}  # noqa: E731
    c = web.create_app(worker, cfg, info).test_client()
    active = worker.settings.get("active_model")
    other = next(n for n in names if n != active)

    r = c.get(f"/models/download/{other}")
    assert r.status_code == 200 and r.data == (cfg.models_dir / other).read_bytes()
    assert "attachment" in r.headers["Content-Disposition"] and other in r.headers["Content-Disposition"]
    assert c.get("/models/download/..%2Fconfig.json").status_code == 404
    assert c.get("/models/download/labels.txt").status_code == 404

    r = c.post("/models/delete", data={"name": active})
    assert r.status_code == 303 and "error=" in r.headers["Location"]
    assert (cfg.models_dir / active).exists()

    (cfg.models_dir / other).with_suffix(".json").write_text("{}")
    r = c.post("/models/delete", data={"name": other})
    assert r.status_code == 303 and "msg=" in r.headers["Location"]
    assert not (cfg.models_dir / other).exists()
    assert not (cfg.models_dir / other).with_suffix(".json").exists()
    assert other not in [i.name for i in worker.registry.list()]
    assert "error=" in c.post("/models/delete", data={"name": other}).headers["Location"]
    assert "error=" in c.post("/models/delete", data={"name": "../config.json"}).headers["Location"]


def test_worker_and_discovery_stop_cleanly(worker):
    # Thread subclasses must not shadow threading.Thread._stop, or join() raises.
    from clouddetect.alpaca import DiscoveryResponder

    worker.start()
    worker.stop()
    worker.join(timeout=20)
    assert not worker.is_alive()
    d = DiscoveryResponder(0)
    d.start()
    d.stop()
    d.join(timeout=5)
    assert not d.is_alive()
