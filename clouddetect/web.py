"""Flask web UI: dashboard, models, settings, and the JSON the pages poll."""

from __future__ import annotations

import io
import logging
import tempfile
import time
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, abort, jsonify, redirect, render_template, request, send_file, url_for
from markupsafe import Markup, escape
from PIL import Image

from . import __version__
from . import labels as hand
from .alpaca import switch_defs
from .sky import Ephemeris

log = logging.getLogger(__name__)

STATUS_POLL_SEC = 5


# -- server-side formatting (one helper for page load and live updates) -----
def dot(colour: str, text, blink: bool = False) -> Markup:
    cls = f"status-indicator {colour}" + (" blink" if blink else "")
    return Markup(f'<span class="{cls}"></span>') + escape(text)


def ago(seconds) -> str:
    if seconds is None:
        return "Never"
    s = int(seconds)
    if s < 90:
        return f"{s}s ago"
    if s < 5400:
        return f"{s // 60}m ago"
    if s < 172800:
        return f"{s / 3600:.1f}h ago"
    return f"{s / 86400:.1f}d ago"


def dur(seconds) -> str:
    if seconds is None:
        return "&mdash;"
    s = int(seconds)
    return f"{s}s" if s < 90 else f"{s // 60}m {s % 60:02d}s" if s < 3600 else f"{s / 3600:.1f}h"


def local(ts) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else "&mdash;"


def sky_html(st: dict) -> Markup:
    s = st["state"]
    if st.get("holding"):
        return dot("orange", f"{st['class_name']} (held)")
    colour = {"clear": "green", "cloudy": "red", "daytime": "blue", "unknown": "gray"}[s]
    return dot(colour, st["class_name"])


def safe_html(st: dict) -> Markup:
    return dot("green", "Safe") if st["is_safe"] else dot("red", "UNSAFE")


def source_html(st: dict) -> Markup:
    src = st["source"]
    s = src["status"]
    age = f" &middot; {ago(src['image_age'])}" if src["image_age"] is not None else ""
    if s == "fresh":
        return dot("green", "Fresh") + Markup(age)
    if s == "stale":
        return dot("orange", "Stale") + Markup(age)
    if s == "unreachable":
        return dot("red", "Unreachable", blink=True) + Markup(age)
    return dot("gray", "Not seen")


def model_html(st: dict) -> Markup:
    if not st["model"]:
        return dot("red", "None", blink=True)
    age = st.get("model_age_days")
    return escape(st["model"]) + (Markup(f" &middot; {age}d old") if age is not None else "")


def mqtt_html(st: dict) -> Markup:
    m = st["mqtt"]
    if not m["enabled"]:
        return dot("gray", "Disabled")
    return dot("green", "Connected") if m["connected"] else dot("red", "Disconnected", blink=True)


def reading_html(st: dict) -> Markup:
    if st["raw_class"] is None:
        return Markup("&mdash;")
    colour = "red" if st["raw_is_cloudy"] else "green"
    return dot(colour, f"{st['raw_class']} {st['confidence']:.1f}%") if not st["paused"] else \
        dot("gray", f"{st['raw_class']} (before detection paused)")


def pending_html(st: dict) -> Markup:
    if st["pending_state"] is None:
        return Markup("None")
    return dot("orange", f"{st['pending_state'].capitalize()} {st['pending']}/{st['pending_count']}")


def hold_html(st: dict) -> Markup:
    if st["holding"]:
        return dot("orange", f"Holding {st['class_name']}, ") + Markup(f"{dur(st['hold_remaining_s'])} left")
    if st["state"] == "unknown" and st["source"]["status"] in ("stale", "unreachable"):
        return dot("gray", "Grace period over")
    return Markup("Not needed")


def prob_bars(st: dict) -> Markup:
    probs = st.get("probs")
    if not probs:
        return Markup('<span class="muted">No reading yet</span>')
    rows = []
    for label, p in probs.items():
        cls = "clear" if label.lower() == "clear" else "cloudy"
        rows.append(f'<div class="pbar"><span class="pbar-label">{escape(label)}</span>'
                    f'<span class="pbar-track"><span class="pbar-fill {cls}" style="width:{p * 100:.1f}%"></span></span>'
                    f'<span class="pbar-val">{p * 100:.1f}%</span></div>')
    return Markup("".join(rows))


def switch_cells(switches) -> dict[str, Markup]:
    """Live value of each Alpaca switch, as NINA reads it (GetSwitchValue)."""
    out = {}
    for i, sw in enumerate(switches):
        v = sw.read()
        if sw.boolean:
            out[f"sw{i}"] = dot("blue", "True") + Markup(" &middot; value 1") if v > sw.minimum \
                else dot("gray", "False") + Markup(" &middot; value 0")
        else:
            out[f"sw{i}"] = Markup(f"{v:.1f} %")
    return out


def when(t: datetime | None, now: datetime) -> Markup:
    """'Today 17:33 · in 6h 59m' for an event time, or a dash."""
    if t is None:
        return Markup("None in the next 3 days")
    days = (t.date() - now.date()).days
    day = "Today" if days == 0 else "Tomorrow" if days == 1 else t.strftime("%a")
    mins = int((t - now).total_seconds() // 60)
    rel = f"in {mins // 60}h {mins % 60:02d}m" if mins >= 60 else f"in {mins}m"
    return Markup(f"{day} {t.strftime('%H:%M')} <span class=\"muted\">&middot; {rel}</span>")


def sky_cells(e: dict) -> dict[str, Markup]:
    ph = e["phase"]
    return {
        "sunset": when(e["sunset"], e["now"]),
        "sunrise": when(e["sunrise"], e["now"]),
        "moonrise": when(e["moonrise"], e["now"]),
        "moonset": when(e["moonset"], e["now"]),
        "moon_phase": escape(f"{ph['name']}, {ph['illumination'] * 100:.0f}% lit, "
                             f"{ph['age_days']:.1f} days old"),
        "moon_now": dot("blue", "Above the horizon") if e["moon_up"] else dot("gray", "Below the horizon"),
        "moon_icon": Markup(e["svg"]),
    }


def cells(st: dict, alpaca: dict) -> dict[str, str]:
    """Every value a page shows that changes: key -> finished HTML."""
    src = st["source"]
    mi = st.get("model_info") or {}
    sun = st["sun_altitude"]
    tr = st["training"]
    return {k: str(v) for k, v in {
        "sky": sky_html(st),
        "safe": safe_html(st),
        "source": source_html(st),
        "model": model_html(st),
        "mqtt": mqtt_html(st),
        "alpaca": Markup(f"{alpaca['clients']} client{'s' if alpaca['clients'] != 1 else ''}"),
        "reading": reading_html(st),
        "reading_time": Markup(f"{local(_ts(st['reading_time']))} ({ago(_age(st['reading_time']))})")
        if st["reading_time"] else Markup("&mdash;"),
        "probs": prob_bars(st),
        "input_note": Markup("not scored: detection paused by day") if st["paused"] else (
            Markup("what the model scored") if st["reading_time"] else Markup("not scored yet")),
        "pending": pending_html(st),
        "hold": hold_html(st),
        "kpi_state": escape(st["class_name"]),
        "kpi_pcloudy": Markup("&mdash;") if st["p_cloudy"] is None or st["paused"] else f"{st['p_cloudy']:.1f}%",
        "kpi_age": Markup(dur(src["image_age"])),
        "kpi_model_age": Markup("&mdash;") if mi.get("age_days") is None else f"{mi['age_days']} d",
        "kpi_sun": Markup("&mdash;") if sun is None else Markup(f"{sun:+.1f}&deg;"),
        "image_time": Markup(f"{local(src['image_time'])} ({ago(src['image_age'])})"),
        "last_ok": Markup(f"{local(src['last_ok'])} ({ago(src['last_ok_age'])})"),
        "failures": escape(f"{src['failures']}" + (f" ({src['last_error']})" if src["last_error"] else "")),
        "sun": Markup("&mdash;") if sun is None else Markup(
            f"{sun:+.1f}&deg; &middot; " + ("Daytime: detection paused" if st["paused"] else
                                          "Daytime: detecting" if st["daytime"] else "Night: detecting")),
        "model_detail": Markup("&mdash;") if not mi else escape(
            f"{mi['name']} · trained {mi['trained'] or '?'}" + (f" · {mi['age_days']} days old" if mi.get("age_days") is not None else "")
            + (f" · val acc {mi['val_acc']}%" if mi.get("val_acc") else "")),
        "timing": escape(f"inference {st['inference_ms'] or '—'} ms · cycle {st['cycle_ms']} ms · every {st['interval']} s"),
        "mqtt_detail": mqtt_html(st) + escape(f" · {st['mqtt']['broker']} · {st['mqtt']['topic']}")
        + (escape(f" · {st['mqtt']['error']}") if st["mqtt"]["error"] and not st["mqtt"]["connected"] else ""),
        "alpaca_detail": escape(f"SafetyMonitor + Switch on port {alpaca['port']} · {alpaca['clients']} connected"
                                f" · discovery: {alpaca['discovery']}"),
        "training": dot("gray", "Disabled") if not tr["enabled"] else (
            dot("red", f"Error: {tr['error']}") if tr["error"] else
            dot("green", f"{tr['count']} saved since start") + escape(
                f" · last {tr['last_file'] or 'none yet'} · about every {dur(tr['interval'])}"
                + (" · waiting for the sky to change" if tr["decision"] == "similar" else
                   " · due" if tr["due"] else "")
                + (f" · {tr['skipped_similar']} near-duplicates skipped" if tr["skipped_similar"] else ""))),
    }.items()}


def _ts(iso):
    return datetime.fromisoformat(iso).timestamp() if iso else None


def _age(iso):
    return time.time() - _ts(iso) if iso else None


def status_error(st: dict) -> str:
    if st["model_error"]:
        return f"Model: {st['model_error']}"
    if st["cycle_error"]:
        return f"Detection loop: {st['cycle_error']}"
    src = st["source"]
    if src["status"] == "unreachable":
        return f"Image source unreachable: {src['last_error']}"
    if src["status"] == "stale":
        return f"Image hasn't changed for {dur(src['image_age'])}"
    if st["mqtt"]["enabled"] and not st["mqtt"]["connected"] and st["mqtt"]["error"]:
        return f"MQTT: {st['mqtt']['error']}"
    return ""


# -- app ---------------------------------------------------------------------
def create_app(worker, cfg, alpaca_info) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

    switches = switch_defs(worker)
    ephemeris = Ephemeris()
    hand_labels = hand.HandLabels(cfg.data_dir / "labels" / "hand")

    def snapshot():
        st = worker.status()
        a = alpaca_info()
        c = cells(st, a)
        c.update({k: str(v) for k, v in switch_cells(switches).items()})
        s = worker.settings.snapshot()
        c.update({k: str(v) for k, v in sky_cells(ephemeris.get(float(s["latitude"]),
                                                                float(s["longitude"]))).items()})
        return st, a, c

    @app.context_processor
    def common():
        return {"version": __version__, "status_poll_sec": STATUS_POLL_SEC,
                "image_link": worker.settings.get("image_link")}

    @app.get("/")
    def dashboard():
        st, a, c = snapshot()
        return render_template("index.html", title="CloudDetect", st=st, c=c, err=status_error(st),
                               switches=switches, alpaca=a, host_ip=_host_ip())

    @app.get("/models")
    def models_page():
        st, a, c = snapshot()
        infos = [i.as_dict() for i in worker.registry.list()]
        return render_template("models.html", title="Models - CloudDetect", st=st, c=c,
                               err=status_error(st), models=infos, active=st["model"],
                               msg=request.args.get("msg"), error=request.args.get("error"))

    @app.post("/models/activate")
    def models_activate():
        name = request.form.get("name", "")
        try:
            worker.activate(name)
        except Exception as e:  # noqa: BLE001
            return redirect(url_for("models_page", error=f"Could not load {name}: {e}"), 303)
        log.info("Model %s activated from the web UI", name)
        return redirect(url_for("models_page", msg=f"{name} is now active"), 303)

    @app.get("/models/download/<name>")
    def models_download(name):
        try:
            path = worker.registry.path(name)
        except FileNotFoundError:
            abort(404)
        return send_file(path, mimetype="application/octet-stream", as_attachment=True,
                         download_name=name)

    @app.post("/models/delete")
    def models_delete():
        name = request.form.get("name", "")
        if name == worker.settings.get("active_model"):
            return redirect(url_for("models_page", error=f"{name} is the active model: activate another "
                                                         "one before deleting it"), 303)
        try:
            worker.registry.delete(name)
        except FileNotFoundError:
            return redirect(url_for("models_page", error=f"No model {name}"), 303)
        except OSError as e:
            return redirect(url_for("models_page", error=f"Could not delete {name}: {e}"), 303)
        log.info("Model %s deleted from the web UI", name)
        return redirect(url_for("models_page", msg=f"Deleted {name}"), 303)

    @app.post("/models/import")
    def models_import():
        f = request.files.get("onnx")
        if not f or not f.filename:
            return redirect(url_for("models_page", error="Choose an .onnx file"), 303)
        data = request.files.get("data")
        meta = {"trained": request.form.get("trained") or None,
                "val_acc": _num(request.form.get("val_acc")),
                "images": _int(request.form.get("images")),
                "notes": request.form.get("notes") or None}
        name = (request.form.get("name") or "").strip() or Path(f.filename).name
        try:
            with tempfile.TemporaryDirectory() as td:
                onnx_path = Path(td) / "upload.onnx"
                f.save(onnx_path)
                data_path = None
                if data and data.filename:
                    data_path = Path(td) / "upload.data"
                    data.save(data_path)
                if (worker.registry.dir / (name if name.endswith(".onnx") else name + ".onnx")).exists():
                    raise ValueError(f"{name} already exists")
                saved = worker.registry.import_model(onnx_path, data_path, name, meta)
        except Exception as e:  # noqa: BLE001
            return redirect(url_for("models_page", error=f"Import failed: {e}"), 303)
        return redirect(url_for("models_page", msg=f"Imported {saved}"), 303)

    @app.post("/api/compare")
    def api_compare():
        try:
            return jsonify(worker.compare())
        except Exception as e:  # noqa: BLE001
            return jsonify({"error": str(e)}), 409

    @app.get("/settings")
    def settings_page():
        st, a, c = snapshot()
        return render_template("settings.html", title="Settings - CloudDetect", st=st, c=c,
                               err=status_error(st), s=worker.settings.snapshot(), alpaca=a,
                               saved=request.args.get("saved"), error=request.args.get("error"),
                               unique_id=cfg.unique_id, host_ip=_host_ip())

    @app.post("/settings")
    def settings_save():
        try:
            changes = _parse_settings(request.form, worker.settings.snapshot())
        except ValueError as e:
            return redirect(url_for("settings_page", error=str(e)), 303)
        worker.settings.update(changes)
        log.info("Settings saved from the web UI")
        worker.run_now()
        return redirect(url_for("settings_page", saved=1), 303)

    @app.post("/api/run")
    def api_run():
        worker.run_now()
        return jsonify({"ok": True})

    @app.get("/api/status")
    def api_status():
        st, a, c = snapshot()
        items = [{"label": k, "html": c[k]} for k in ("sky", "safe", "source", "model", "mqtt", "alpaca")]
        return jsonify({"cells": c, "items": items, "error": status_error(st),
                        "image_key": st["source"]["image_time"], "reading_key": st["reading_time"],
                        "model": st["model"],
                        "status": st,
                        "alpaca": a})

    @app.get("/api/history")
    def api_history():
        hours = min(max(float(request.args.get("hours", 24)), 1), 24 * 14)
        return jsonify(worker.history.since(hours))

    def image(attr, mimetype):
        with worker._lock:
            data = getattr(worker, attr)
        if not data:
            abort(404)
        return Response(data, mimetype=mimetype, headers={"Cache-Control": "no-store"})

    @app.get("/image/latest.jpg")
    def image_latest():
        return image("display_jpeg", "image/jpeg")

    @app.get("/image/full.jpg")
    def image_full():
        data = worker.source.data
        if not data:
            abort(404)
        return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/image/input.png")
    def image_input():
        return image("input_png", "image/png")

    # --- Label page --------------------------------------------------------

    def frames_dir() -> Path:
        return worker.settings.training_dir()

    def label_state(period: str, order: str, exclude: set[str], n: int = 5) -> dict:
        s = worker.settings.snapshot()
        lat, lon = float(s["latitude"]), float(s["longitude"])
        fd = frames_dir()
        queue = hand_labels.queue(fd, period, order, exclude, n)
        by_file = {f["file"]: f for f in hand_labels.frames(fd)}
        recent = [{**hand.describe(by_file[r["file"]], lat, lon), "label": r["label"]}
                  for r in hand_labels.recent() if r["file"] in by_file]
        return {"queue": [hand.describe(f, lat, lon) for f in queue],
                "counts": hand_labels.counts(fd, period), "recent": recent}

    def label_args(j: dict) -> tuple[str, str, set[str], int]:
        period = j.get("period") if j.get("period") in hand.PERIODS else "all"
        order = j.get("order") if j.get("order") in hand.ORDERS else "grouped"
        try:
            n = min(max(int(j.get("n", 5)), 1), MAX_PAGE)
        except (TypeError, ValueError):
            n = 5
        return period, order, set(j.get("exclude") or []), n

    @app.get("/label")
    def label_page():
        st, a, c = snapshot()
        return render_template("label.html", title="Label - CloudDetect", st=st, c=c,
                               err=status_error(st), frames_dir=frames_dir(),
                               labels_dir=hand_labels.root)

    @app.post("/api/label/queue")
    def label_queue():
        return jsonify(label_state(*label_args(request.get_json(silent=True) or {})))

    @app.post("/api/label")
    def label_set():
        j = request.get_json(silent=True) or {}
        try:
            hand_labels.set(frames_dir(), str(j.get("file", "")), str(j.get("label", "")))
        except (ValueError, FileNotFoundError) as e:
            return jsonify({"error": str(e)}), 400
        return jsonify(label_state(*label_args(j)))

    @app.post("/api/label/library")
    def label_library():
        """Browse labelled frames: {label, period, source, order, page, n, seed}."""
        j = request.get_json(silent=True) or {}
        s = worker.settings.snapshot()
        lat, lon = float(s["latitude"]), float(s["longitude"])
        label = j.get("label") if j.get("label") in hand.LABELS else "all"
        period = j.get("period") if j.get("period") in hand.PERIODS else "all"
        order = j.get("order") if j.get("order") in ("newest", "oldest", "random") else "newest"
        try:
            page, n, seed = max(int(j.get("page", 0)), 0), min(max(int(j.get("n", 40)), 1), MAX_PAGE), int(j.get("seed", 0))
        except (TypeError, ValueError):
            return jsonify({"error": "page, n and seed must be numbers"}), 400
        out = hand_labels.library(frames_dir(), label, period, str(j.get("source") or "all"), order, page, n, seed)
        out["items"] = [hand.describe(f, lat, lon) for f in out["items"]]
        return jsonify({**out, "counts": hand_labels.counts(frames_dir(), period)})

    @app.post("/api/label/batch")
    def label_batch():
        """Save a page of the grid: {"labels": {file: label}} as one batch."""
        j = request.get_json(silent=True) or {}
        labels = j.get("labels")
        if not isinstance(labels, dict):
            return jsonify({"error": "labels must be an object of file: label"}), 400
        try:
            saved = hand_labels.set_many(frames_dir(), {str(k): str(v) for k, v in labels.items()})
        except (ValueError, FileNotFoundError) as e:
            return jsonify({"error": str(e)}), 400
        return jsonify({**label_state(*label_args(j)), "saved": saved})

    @app.post("/api/label/undo")
    def label_undo():
        """Undo the last saved page (or single decision).  "undone" lists those frames with
        the label that was undone, so the page can show them again as they were set."""
        j = request.get_json(silent=True) or {}
        undone = hand_labels.undo(frames_dir())
        out = label_state(*label_args(j))
        if undone:
            s = worker.settings.snapshot()
            by_file = {f["file"]: f for f in hand_labels.frames(frames_dir())}
            out["undone"] = [{**hand.describe(by_file[e["file"]], float(s["latitude"]), float(s["longitude"])),
                              "label": e["label"], "restored": hand_labels.label_of(e["file"])}
                             for e in undone if e["file"] in by_file]
        return jsonify(out)

    @app.post("/api/label/purge")
    def label_purge():
        j = request.get_json(silent=True) or {}
        try:
            removed = hand_labels.purge(frames_dir(), str(j.get("file", "")), cfg.data_dir / "autolabel")
        except (ValueError, FileNotFoundError) as e:
            return jsonify({"error": str(e)}), 400
        except OSError as e:
            return jsonify({"error": f"could not delete: {e}"}), 500
        log.info("Purged training frame: %s", ", ".join(removed))
        return jsonify({**label_state(*label_args(j)), "purged": removed})

    @app.get("/label/frame/<sub>/<name>")
    def label_frame(sub, name):
        try:
            path = hand_labels.check(frames_dir(), f"{sub}/{name}")
        except (ValueError, FileNotFoundError):
            abort(404)
        size = min(max(request.args.get("w", 1000, type=int), 64), 2000)
        with Image.open(path) as im:
            im.draft("RGB", (size, size))      # decode at reduced scale: much faster
            im = im.convert("RGB")
            im.thumbnail((size, size), Image.Resampling.LANCZOS)
            if request.args.get("boost") == "1":
                im = im.point(BOOST_LUT)       # lift dark night frames so cloud shows
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=85)
        return Response(buf.getvalue(), mimetype="image/jpeg",
                        headers={"Cache-Control": "private, max-age=86400"})

    return app


MAX_PAGE = 200      # frames per page of the Label grid

# Gamma 0.55: shadows lifted, highlights kept, for judging cloud on dark night frames.
BOOST_LUT = [round(255 * (i / 255) ** 0.55) for i in range(256)] * 3


def _num(v):
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


def _int(v):
    try:
        return int(v) if v not in (None, "") else None
    except ValueError:
        return None


def _host_ip() -> str:
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # no packet is sent; picks the LAN interface
            return s.getsockname()[0]
    except OSError:
        return "this host"


def _parse_settings(form, cur: dict) -> dict:
    def num(key, lo, hi, cast=float, label=None):
        raw = form.get(key, "").strip()
        try:
            v = cast(raw)
        except ValueError:
            raise ValueError(f"{label or key}: '{raw}' is not a number") from None
        if not lo <= v <= hi:
            raise ValueError(f"{label or key} must be between {lo} and {hi}")
        return v

    url = form.get("image_url", "").strip()
    if not url:
        raise ValueError("Image URL is required")
    mq = cur["mqtt"]
    password = form.get("mqtt_password", "")
    out = {
        "image_url": url,
        "image_link": form.get("image_link", "").strip(),
        "verify_ssl": "verify_ssl" in form,
        "fetch_timeout": num("fetch_timeout", 2, 120, int, "Fetch timeout"),
        "interval": num("interval", 10, 3600, int, "Interval"),
        "stale_after": round(num("stale_after_min", 1, 240, float, "Stale after") * 60),
        "grace_period": round(num("grace_min", 0, 240, float, "Grace period") * 60),
        "pending_count": num("pending_count", 1, 30, int, "Readings to change state"),
        "latitude": num("latitude", -90, 90, float, "Latitude"),
        "longitude": num("longitude", -180, 180, float, "Longitude"),
        "daytime_threshold": num("daytime_threshold", -18, 10, float, "Daytime threshold"),
        "daytime_safe": "daytime_safe" in form,
        "detect_by_day": "detect_by_day" in form,
        "alpaca_strict_connect": "alpaca_strict_connect" in form,
        "history_days": num("history_days", 1, 3650, int, "History"),
        "mqtt": {
            "enabled": "mqtt_enabled" in form,
            "broker": form.get("mqtt_broker", "").strip() or mq["broker"],
            "port": num("mqtt_port", 1, 65535, int, "MQTT port"),
            "username": form.get("mqtt_username", "").strip(),
            "password": password if password else mq["password"],
            "topic": form.get("mqtt_topic", "").strip() or mq["topic"],
            "ha_discovery": "mqtt_ha_discovery" in form,
            "ha_prefix": form.get("mqtt_ha_prefix", "").strip() or "homeassistant",
            "device_name": form.get("mqtt_device_name", "").strip() or mq["device_name"],
            "device_id": form.get("mqtt_device_id", "").strip() or mq["device_id"],
            "thumbnail_enabled": "mqtt_thumbnail" in form,
            "thumbnail_topic": form.get("mqtt_thumbnail_topic", "").strip() or mq["thumbnail_topic"],
        },
        "training": {
            "enabled": "training_enabled" in form,
            "interval": round(num("training_interval_min", 10, 1440, float, "Average interval") * 60),
            "min_gap": round(num("training_min_gap_min", 0, 1440, float, "Minimum gap") * 60),
            "skip_similar": "training_skip_similar" in form,
            "similar_within": round(num("training_similar_within_h", 0.5, 72, float, "Similar within") * 3600),
            "output_dir": form.get("training_dir", "").strip() or cur["training"]["output_dir"],
        },
    }
    if form.get("mqtt_clear_password"):
        out["mqtt"]["password"] = ""
    return out
