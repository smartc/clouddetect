# CloudDetect

Machine-learning clear/cloudy detection from the allsky camera, with a web UI, MQTT
(Home Assistant) and an ASCOM Alpaca SafetyMonitor. A ground-up rework of
[mlCloudDetect](https://github.com/smartc/mlCloudDetect). It can run on a different
machine from the camera, fetching the image over HTTP (e.g. from indi-allsky), so the camera
host going offline no longer takes the detector down with it.

## How it works

Every `interval` seconds (default 60):

1. **Fetch** the image (`image_url`) using a conditional GET (ETag / If-Modified-Since). The
   image time is the `Last-Modified` header. The source is **Fresh**, **Stale** (server up,
   image older than `stale_after`) or **Unreachable**.
2. **Score** a *new*, fresh image, day and night. With **Detect by day** off, scoring pauses
   while the sun is above `daytime_threshold` and the state is Daytime. The threshold also
   decides the training folder (daytime / nighttime). Same preprocessing as the old service: centre crop, 224×224 Lanczos, [-1, 1].
3. **Debounce**: the confirmed state changes after `pending_count` consecutive new readings
   that disagree with it. The first reading after start-up, daytime or Unknown is adopted at once.
4. **Grace period**: with no fresh image, the last confirmed state is held for
   `grace_period` (default 10 min), then the state becomes **Unknown**.
5. **Publish** to MQTT, the Alpaca SafetyMonitor and the reading history. Save a
   training frame every `training.interval`.

| State | Alpaca IsSafe | MQTT `is_cloudy` |
|---|---|---|
| Clear | True | false |
| Cloudy | False | true |
| Held (grace period) | the held state's | the held state's |
| Unknown | False | null |
| Daytime (only with Detect by day off) | False (True if "Safe by day" is on) | false (as the old service) |

If the loop itself stalls for more than `max(300 s, 3 × interval)`, IsSafe reports False.

## Web UI

`https://clouddetect.example.com` (Apache proxy to `127.0.0.1:8091`).

* **Dashboard**: latest frame, model input, sun and moon (next sunset, sunrise, moonrise,
  moonset, moon phase), scores, confirmed state, pending change, grace period, live Alpaca
  values, 24 h history, source / model / MQTT / training status.
* **Models**: dated models with age and validation accuracy. **Activate** swaps the model
  live, with no restart. **Compare** scores the current frame with every model. **Import**
  takes an `.onnx` (plus its `.onnx.data`, if any) and embeds the weights.
* **Settings**: image URL, timing, grace period, location, Alpaca options, MQTT,
  training capture. Saved to `data/settings.json` and applied from the next cycle.

## Alpaca

Two devices on `http://<host>:11112`, both device 0, plus the management API at
`/management/...`. Setup pages redirect to the web UI. Both pass ConformU 4.5.3 (conformance
and Alpaca protocol) with no errors, issues or information messages.

**SafetyMonitor** (ISafetyMonitorV3): IsSafe as in the table above.

**Switch** (ISwitchV3, read-only), for deciding whether to image rather than for safety:

| Id | Name | Value |
|---|---|---|
| 0 | Cloudy | True when Cloudy, or Unknown (no fresh image past the grace period). False when Clear (or Daytime, with Detect by day off) |
| 1 | Cloud probability | P(cloudy) of the latest reading, 0–100 (step 0.1) |

NINA lists read-only switches as gauges showing the raw value, so Cloudy reads 1 or 0.

llamaWatch's Alpaca monitor has no switch-Id field, but the property can carry it: device
type `switch`, property `getswitchvalue?Id=0`, threshold `0`, operator `equal`, safe when true
(Cloudy = 0 counts as safe/clear).

* **Connected** is tracked per device and ClientID, so one client disconnecting doesn't affect another.
* **Require Connect** (off by default): when off, values are reported even to clients that never
  connected. llamaWatch's Alpaca monitors read that way. When on, IsSafe is False and switch
  reads return NotConnected until the client connects.
* **Discovery** (UDP 32227) is shared using SO_REUSEADDR. llamaWatch binds the
  port exclusively, so on this host discovery reports "port held" and retries each minute.
  Add the devices by address (`192.168.1.50:11112`) until llamaWatch shares the port too.

Run ConformU against a device:

```bash
~/tools/conformu/conformu conformance    http://127.0.0.1:11112/api/v1/switch/0
~/tools/conformu/conformu alpacaprotocol http://127.0.0.1:11112/api/v1/safetymonitor/0
```

## MQTT

The payload keeps the old fields (`state`, `class_name`, `confidence`, `is_cloudy`,
`image_url`, `image_path`, `sun_altitude`, `timestamp`). It adds `is_safe`, `raw_class`,
`raw_is_cloudy`, `p_cloudy`, `pending_state`, `pending`, `holding`, `hold_remaining_s`,
`source_status`, `image_age_s`, `image_time`, `model` and `model_age_days`. **Change:**
`is_cloudy` is now the confirmed (debounced) state. The old service sent the raw reading.

Shadow defaults: topic `mlclouddetect-shadow/status`, device id `mlclouddetect_shadow`,
Home Assistant discovery off. At cutover, set the topic to `mlclouddetect/status`, the device
id to `mlclouddetect` and turn discovery on (Settings → MQTT), then stop mlCloudDetect on the camera host.

## Training capture

Frames are saved to `data/training/{nighttime,daytime}/YYYYmmdd_HHMMSS.jpg` (UTC, image time),
with `capture_log.json`, in the same layout as before, so mlCloudDetect's `tools/autolabel`
works unchanged. Only new frames are saved. Each frame is about 0.8 MB, so 96 a day is about 75 MB/day.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp config.example.json config.json           # ports, data/models folders, Alpaca name
.venv/bin/python -m clouddetect import-model model.20261212.onnx --data model.20261212.onnx.data --trained 2026-12-12
sudo sh deploy/install.sh clouddetect.example.com /etc/letsencrypt/live/example.com
```

Logs: `journalctl -u clouddetect -f`.

Other commands:

```bash
.venv/bin/python -m clouddetect detect image.jpg [--model model.20260315.onnx]
.venv/bin/pip install -r requirements-dev.txt && .venv/bin/python -m pytest
```

## Models

`models/*.onnx` (not in git) with optional sidecar `models/<name>.json`:
`{"trained": "2026-12-12", "val_acc": 97.4, "images": 4210, "notes": "..."}`. `labels.txt`
lists the classes (`0 Clear`, `1 Cloudy`). Train with mlCloudDetect's `train_model.py`, then
import.

## Acknowledgements

CloudDetect grew out of [mlCloudDetect](https://github.com/gordtulloch/mlCloudDetect) by
**Gord Tulloch**. Gord came up with the original idea of training an image classifier on
allsky frames to decide Clear or Cloudy for observatory automation, and built the first
version. Much of CloudDetect's design comes from his project: binary Clear/Cloudy labels,
model input preprocessing, waiting for several consecutive readings before changing state,
and the sun-altitude daytime threshold. CloudDetect is a rewrite rather than a fork, but
it would not exist without his work.

MQTT and Home Assistant integration, the ONNX port, and the training and auto-labelling
tools were developed in [smartc/mlCloudDetect](https://github.com/smartc/mlCloudDetect),
which is still the place to train models for CloudDetect.

## License

Copyright (C) 2026 Corey Smart. Released under the GNU General Public License v3.0 or later;
see [LICENSE](LICENSE).
