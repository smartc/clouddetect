# CLAUDE.md

CloudDetect: ML clear/cloudy detection service (web UI, MQTT, Alpaca SafetyMonitor). See README.md.

## Layout

- `clouddetect/worker.py`: the loop (fetch → preprocess → infer → `SkyState` → history/MQTT/training).
- `clouddetect/state.py`: debounce and grace-period rules. Pure logic, covered by `tests/test_state.py`.
- `clouddetect/source.py`: HTTP/file image source, Fresh/Stale/Unreachable.
- `clouddetect/models.py`: ONNX registry, preprocessing (must match the old service and training), import with embedded weights.
- `clouddetect/alpaca.py`: Alpaca SafetyMonitor + management + discovery. Its `lock` is not reentrant: never call `reply()` while holding it.
- `clouddetect/web.py` + `templates/` + `static/`: UI. Values that change are formatted server-side in `cells()`. Pages fill `[data-cell]` from `/api/status` (one poll per page).
- `clouddetect/train/`: offline model building (autolabel, build-dataset, train, evaluate; CLI in `__main__.py`). `trainer.py` and `evaluate.py` must use `models.preprocess`, so training matches the service. Only `train`/`evaluate`/`ha-stats` need `requirements-training.txt`; keep torch/sklearn imports out of the service's import path.
- `clouddetect/labels.py` + `templates/label.html`: hand labelling. The Label page is the one exception to "one poll per page": it fetches `/api/label/*` JSON as you save each page of the grid (`/api/label/batch`, one Undo per page).
- `config.json` (deployment, restart to apply) vs `data/settings.json` (web-editable, applied next cycle; holds the MQTT password, mode 600).

## Conventions

- UI follows CloudRoll's `WEB_UI_STYLE_GUIDE.md` (palette, 1040 px column, status bar, dots, Enabled/Disabled toggles, PRG forms).
- Safety stance: avoid spurious unsafe on brief dropouts (grace period, first reading adopted at once), but never report a stale "safe" (stalled-loop check, Unknown after grace).
- Keep MQTT payload fields backwards compatible with mlCloudDetect; llamaWatch reads `is_cloudy`.
- Run tests: `.venv/bin/python -m pytest` (training tests that need sklearn/torch run under `.venv-train`).
