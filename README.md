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
  takes an `.onnx` (plus its `.onnx.data`, if any) and embeds the weights. **Download** saves a
  model's `.onnx`; **Delete** removes a model and its sidecar (not the active one).
* **Label**: sort captured frames into Clear and Cloudy for training (see *Training a model*).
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
with `capture_log.json`, in the same layout as mlCloudDetect used, so frames captured by
either work with `autolabel`.

Frames close together are near duplicates and add little, so capture is sparse and random:

* About one frame per **average interval** (2 h by default), at random times, so captures
  don't fall at the same times every night. Never two within the **minimum gap** (30 min).
* **Skip near-duplicates**: when a capture is due but the frame looks like the last one saved
  (same verdict, P(cloudy) within 0.15, and nearly the same 32 x 32 grayscale image), capture
  waits for a frame that differs, for up to 6 h. Long clear or overcast spells add fewer
  copies of the same sky, and changing skies get sampled.

That is about 12 frames a day, roughly 10 MB.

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
lists the classes (`0 Clear`, `1 Cloudy`). `train` writes new models here; models trained
elsewhere go in with `import-model`.

## Training a model

The pipeline turns captured frames into a new model. Training frames need labels, from either
or both of:

* **The Label page** (works with any camera): sort captured frames into Clear and Cloudy a
  page at a time. Each frame in the grid starts with the model's call at capture; click the ones
  it got wrong (Clear, Cloudy, Skip) and press <kbd>Enter</kbd> to save the page. <kbd>U</kbd>
  undoes the last saved page. The default order groups frames by the model's call (sure Clear,
  sure Cloudy, unsure, not scored), so each page is mostly one kind and the odd ones stand out;
  "Model least sure first" shows the frames that teach the model the most. Night thumbnails are
  brightened so cloud shows. The full-size view (<kbd>Z</kbd>) has <kbd>P</kbd> Purge, which
  deletes a bad frame (camera fault, dew, glare) for good: the file, its capture-log entry, its
  label and any auto-label links. Labels go to `data/labels/hand/` (`Clear/`, `Cloudy/` and a
  `labels.jsonl` journal). **Labelled** browses everything already labelled, by label, night or day
  and source (the Label page or an import), in the same grid, to check and fix labels.
  A few hundred frames of each class,
  from different nights, moon phases and seasons, is a reasonable start.
* **`autolabel`** (needs sensor data): labels frames from independent sensors, indi-allsky
  star counts and/or an IR sky-temperature sensor. See *Labeling sources* below.

```bash
python3 -m venv .venv-train
.venv-train/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu  # or a CUDA build
.venv-train/bin/pip install -r requirements-training.txt
cp labeling.example.json data/labeling.json   # your sources; see below
```

Steps 1 to 3 are for `autolabel`; skip them if you only label by hand.

1. **(Optional) Home Assistant statistics** fill gaps in the minute data with hourly
   min/mean/max: `python -m clouddetect ha-stats [--days 120]`.
2. **Label**: `python -m clouddetect autolabel` reads `data/training/` and writes
   `data/autolabel/<date>/{night,day}/{Clear,Cloudy,Hold}/` (hard links) and `manifest.csv`.
3. **Spot-check**: `python -m clouddetect contact-sheet data/autolabel/<date> --label Clear`
   (also `--period`, `--reason`, `-n`, `--seed`).
4. **Build the set**: `python -m clouddetect build-dataset --autolabel data/autolabel/<date>
   [--hand data/labels/hand ...] [--night-only]`, or `--hand` alone for hand labels only. Hold
   frames are skipped; `--hand` takes the Label page's folder or any folder sorted into `Clear/`
   and `Cloudy/`.
5. **Train**: `python -m clouddetect train data/datasets/<date>` fine-tunes MobileNetV3-Small
   and adds `models/model.<today>.onnx` with a sidecar of its training details. With a few
   thousand images, `--unfreeze --epochs 25 --lr 0.0005 --patience 6` trains every layer.
6. **Compare**: `python -m clouddetect evaluate --heldout data/datasets/<date>
   [--set hand=DIR] [--thresholds 0.5 0.9]`, then pick the winner on the Models page.

Notes:

* Training and evaluation use the service's own preprocessing, so the model trains on exactly
  what it will see.
* Captures minutes apart are near duplicates, so validation holds out whole nights. A night
  runs from local solar noon to the next (from the longitude in Settings); `--day-boundary`
  overrides it. Pass the same value to `train` and `evaluate --heldout`.
* A CPU works for training with the backbone frozen (the default); a GPU is much faster with
  `--unfreeze`. Copy the dataset and run `train` on any machine with a CloudDetect checkout.
* Thin and partly cloudy skies are labelled Cloudy, so the model stays binary.

### Labeling sources

`data/labeling.json` (see `labeling.example.json`; relative paths are relative to the file):

| Key | What |
|---|---|
| `indi_allsky.databases` | indi-allsky SQLite files (globs allowed): the live DB and backups. Star counts per image |
| `indi_allsky.timezone` | IANA zone of the indi-allsky host (it stores local times) |
| `ir_readings` | Folder of `*.jsonl[.gz]`, one `{"time", "ambient", "sky"}` object per line (deg C) |
| `home_assistant` | `url`, `token_file`, `entities` (stars, ambient, sky) for `ha-stats` and the hourly fallback |
| `rules` | Overrides for any threshold in `clouddetect/train/autolabel.py` `DEFAULTS`, e.g. `{"night_sources": "stars"}` |

Every source is optional, but night labels need star counts or IR, and day labels need IR.
`rules.night_sources` says which to trust at night:

| `night_sources` | Use when | Night Clear needs |
|---|---|---|
| `both` (default) | You have star counts and IR | Both say clear |
| `stars` | indi-allsky only, no IR sensor | 1.25 x the usual star count (nothing cross-checks it) |
| `ir` | IR sensor only | IR excess 3 deg C beyond the usual threshold |
| `available` | Coverage of one source has gaps | Both where both have data, else the stricter one-source rule |

The IR signal is the excess (ambient - sky) - 0.58 x ambient. With `both`, a night frame is
Clear only when stars and IR both say clear over +/- 15 minutes; Cloudy when one says cloudy
and the other doesn't say clear; anything else is Hold. Thresholds change with the season (`season_by_month`
is northern-hemisphere by default) and the star threshold drops while the moon is up. Daytime
uses IR alone with stricter thresholds.

## Acknowledgements

CloudDetect grew out of [mlCloudDetect](https://github.com/gordtulloch/mlCloudDetect) by
**Gord Tulloch**. Gord came up with the original idea of training an image classifier on
allsky frames to decide Clear or Cloudy for observatory automation, and built the first
version. Much of CloudDetect's design comes from his project: binary Clear/Cloudy labels,
model input preprocessing, waiting for several consecutive readings before changing state,
and the sun-altitude daytime threshold. CloudDetect is a rewrite rather than a fork, but
it would not exist without his work.

MQTT and Home Assistant integration, the ONNX port, and the PyTorch training and
auto-labelling tools were first developed in
[smartc/mlCloudDetect](https://github.com/smartc/mlCloudDetect); the training pipeline here
is their successor.

## License

Copyright (C) 2026 Corey Smart. Released under the GNU General Public License v3.0 or later;
see [LICENSE](LICENSE).
