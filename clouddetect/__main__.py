"""Command line.

    python -m clouddetect run                      # the service
    python -m clouddetect detect IMAGE [--model M] # score one image and exit
    python -m clouddetect import-model X.onnx [--data X.onnx.data] [--name N] [--trained YYYY-MM-DD] [--val-acc 97.1]

Building new models (see README, "Training a model"):

    python -m clouddetect ha-stats                 # optional: hourly Home Assistant statistics
    python -m clouddetect autolabel                # label captured frames from star counts and IR
    python -m clouddetect contact-sheet DIR --label Clear
    python -m clouddetect build-dataset --autolabel DIR [--hand DIR ...]
    python -m clouddetect train DATASET            # needs requirements-training.txt
    python -m clouddetect evaluate --heldout DATASET
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import threading
from pathlib import Path

from . import __version__
from .config import Config, Settings


def _logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("werkzeug", "waitress.queue", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_run(args, cfg: Config) -> int:
    from waitress import create_server

    from . import alpaca, web
    from .models import ModelRegistry
    from .worker import Worker

    log = logging.getLogger("clouddetect")
    log.info("CloudDetect %s starting", __version__)
    settings = Settings(cfg.data_dir / "settings.json")
    worker = Worker(cfg, settings, ModelRegistry(cfg.models_dir))

    servers = []
    discovery = None
    alpaca_app = None
    if cfg.alpaca.get("enabled"):
        alpaca_app = alpaca.create_app(worker, cfg)
        servers.append(create_server(alpaca_app, host=cfg.alpaca["host"], port=int(cfg.alpaca["port"]),
                                     threads=4, ident="CloudDetect"))
        log.info("Alpaca SafetyMonitor on %s:%s", cfg.alpaca["host"], cfg.alpaca["port"])
        if cfg.alpaca.get("discovery", True):
            discovery = alpaca.DiscoveryResponder(int(cfg.alpaca["port"]))
            discovery.start()

    def alpaca_info():
        return {"enabled": bool(alpaca_app), "port": cfg.alpaca["port"],
                "clients": alpaca_app.config["client_count"]() if alpaca_app else 0,
                "discovery": discovery.status if discovery else "off"}

    web_app = web.create_app(worker, cfg, alpaca_info)
    servers.append(create_server(web_app, host=cfg.web["host"], port=int(cfg.web["port"]),
                                 threads=6, ident="CloudDetect"))
    log.info("Web UI on http://%s:%s", cfg.web["host"], cfg.web["port"])

    worker.start()
    threads = [threading.Thread(target=s.run, daemon=True) for s in servers]
    for t in threads:
        t.start()

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    stop.wait()
    log.info("Shutting down")
    worker.stop()
    worker.join(timeout=20)
    if discovery:
        discovery.stop()
    for s in servers:
        s.close()
    return 0


def cmd_detect(args, cfg: Config) -> int:
    from PIL import Image

    from .models import ModelRegistry, preprocess

    reg = ModelRegistry(cfg.models_dir)
    name = args.model or Settings(cfg.data_dir / "settings.json").get("active_model") or reg.list()[0].name
    model = reg.load(name)
    p = model.predict(preprocess(Image.open(args.image), model.size))
    probs = ", ".join(f"{k} {v * 100:.1f}%" for k, v in p.probs.items())
    print(f"{args.image}: {p.class_name} ({probs}) [{name}, {p.ms:.0f} ms]")
    return 0


def cmd_import(args, cfg: Config) -> int:
    from .models import ModelRegistry

    meta = {"trained": args.trained, "val_acc": args.val_acc, "notes": args.notes}
    name = ModelRegistry(cfg.models_dir).import_model(
        Path(args.onnx), Path(args.data) if args.data else None, args.name, meta)
    print(f"Imported {cfg.models_dir / name}")
    return 0


# --- training -------------------------------------------------------------

def _settings(cfg: Config) -> Settings:
    return Settings(cfg.data_dir / "settings.json")


def _boundary(args, cfg: Config) -> float:
    from .train.common import day_boundary_utc

    if args.day_boundary is not None:
        return args.day_boundary
    return day_boundary_utc(float(_settings(cfg).get("longitude")))


def _labeling(args, cfg: Config):
    from .train import autolabel

    path = args.labeling or cfg.data_dir / "labeling.json"
    if not path.exists():
        if args.labeling:
            raise SystemExit(f"No {path}")
        print(f"No {path}: copy labeling.example.json there and fill in your sources")
        return autolabel.load_config(None)
    return autolabel.load_config(path)


def cmd_ha_stats(args, cfg: Config) -> int:
    from datetime import datetime, timedelta, timezone

    from .train import autolabel, ha

    conf, base = _labeling(args, cfg)
    h = conf["home_assistant"]
    ids = [e for e in h["entities"].values() if e]
    if not (h["url"] and h["token_file"] and ids):
        raise SystemExit("Set home_assistant url, token_file and entities in the labeling file")
    end = datetime.now(timezone.utc)
    start = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc) if args.start \
        else end - timedelta(days=args.days)
    data = ha.fetch(h["url"], ha.read_token(autolabel.resolve(base, h["token_file"])), ids, start, end,
                    h["verify_ssl"])
    out = autolabel.resolve(base, h["stats_file"])
    out.write_text(json.dumps(data))
    for eid in ids:
        rows = data.get(eid, [])
        print(f"  {eid}: {len(rows)} hours")
    print(f"Wrote {out}")
    return 0


def cmd_autolabel(args, cfg: Config) -> int:
    from datetime import date

    from .train import autolabel

    s = _settings(cfg)
    conf, base = _labeling(args, cfg)
    frames = args.frames or s.training_dir()
    out = None if args.dry_run else (args.out or cfg.data_dir / "autolabel" / date.today().isoformat())
    rows = autolabel.label(frames, conf, base, float(s.get("latitude")), float(s.get("longitude")), out)
    if not rows:
        print(f"No captured frames under {frames}/{{nighttime,daytime}}")
        return 1
    print(f"{len(rows)} frames from {frames}:")
    print(autolabel.summary(rows))
    if out:
        print(f"Wrote {out} (folders and manifest.csv)")
    return 0


def cmd_contact_sheet(args, cfg: Config) -> int:
    from .train import contact_sheet

    frames = args.frames or _settings(cfg).training_dir()
    out = args.out or args.autolabel / f"sheet-{args.label or 'all'}-{args.seed}.jpg"
    chosen = contact_sheet.sample(args.autolabel / "manifest.csv", frames, out, args.n, args.seed,
                                  label=args.label, period=args.period, reason=args.reason)
    for i, r in enumerate(chosen):
        print(f"{i:3} {r['file']} {r['label']} ({r['reason']})")
    print(f"Wrote {out}" if chosen else "Nothing matched")
    return 0


def cmd_build_dataset(args, cfg: Config) -> int:
    from datetime import date

    from .train import dataset

    if not args.autolabel and not args.hand:
        raise SystemExit("Give --autolabel and/or --hand")
    out = args.out or cfg.data_dir / "datasets" / date.today().isoformat()
    r = dataset.build(out, args.autolabel, args.hand, args.max_size, include_day=not args.night_only)
    print(f"{r['sources']} source images ({r['new']} new) -> {out}: "
          f"{r['clear']} clear, {r['cloudy']} cloudy")
    return 0


def cmd_train(args, cfg: Config) -> int:
    from datetime import date

    from .models import ModelRegistry
    from .train import trainer

    name = args.name or f"model.{date.today():%Y%m%d}.onnx"
    trainer.train(args.dataset, ModelRegistry(cfg.models_dir), name, boundary_utc=_boundary(args, cfg),
                  epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, patience=args.patience,
                  unfreeze=args.unfreeze, grouped=not args.random_split, workers=args.workers,
                  work_dir=cfg.data_dir / "train")
    print(f"Pick it on the Models page, or compare first: python -m clouddetect evaluate "
          f"--heldout {args.dataset}")
    return 0


def cmd_evaluate(args, cfg: Config) -> int:
    from .models import Model, ModelRegistry
    from .train import evaluate

    reg = ModelRegistry(cfg.models_dir)
    names = args.models or [i.name for i in reg.list()]
    models = [Model(Path(n), reg.labels()) if Path(n).exists() and "/" in n else reg.load(n)
              for n in names]
    sets = []
    if args.heldout:
        sets.append(("held-out nights", evaluate.heldout_set(args.heldout, _boundary(args, cfg))))
    for spec in args.set:
        label, _, folder = spec.rpartition("=")
        sets.append((label or Path(folder).name, evaluate.folder_set(Path(folder))))
    if not sets:
        raise SystemExit("Give --heldout DATASET and/or --set [NAME=]DIR")
    for label, files in sets:
        print(evaluate.table(label, files, models, args.thresholds))
        print()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="clouddetect", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", type=Path, help="config.json (default: the app folder's)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="run the service")
    d = sub.add_parser("detect", help="score one image")
    d.add_argument("image")
    d.add_argument("--model")
    i = sub.add_parser("import-model", help="add a model (weights embedded)")
    i.add_argument("onnx")
    i.add_argument("--data", help="external weights file, if any")
    i.add_argument("--name", help="file name in models/ (default: the source's)")
    i.add_argument("--trained", help="training date, YYYY-MM-DD")
    i.add_argument("--val-acc", type=float)
    i.add_argument("--notes")

    lab = argparse.ArgumentParser(add_help=False)
    lab.add_argument("--labeling", type=Path, help="labeling config (default: <data_dir>/labeling.json)")
    bnd = argparse.ArgumentParser(add_help=False)
    bnd.add_argument("--day-boundary", type=float, metavar="UTC_HOUR",
                     help="where one night's group ends (default: local solar noon from the longitude)")

    h = sub.add_parser("ha-stats", parents=[lab], help="fetch hourly Home Assistant statistics")
    h.add_argument("--days", type=int, default=120, help="how far back (default 120)")
    h.add_argument("--start", help="start date instead, YYYY-MM-DD (UTC)")

    a = sub.add_parser("autolabel", parents=[lab], help="label captured frames Clear/Cloudy/Hold")
    a.add_argument("--frames", type=Path, help="capture folder (default: the training output folder)")
    a.add_argument("--out", type=Path, help="default: <data_dir>/autolabel/<today>")
    a.add_argument("--dry-run", action="store_true", help="print the counts only")

    c = sub.add_parser("contact-sheet", help="sample autolabel decisions into one image")
    c.add_argument("autolabel", type=Path, help="autolabel output folder (has manifest.csv)")
    c.add_argument("--frames", type=Path, help="capture folder the manifest refers to")
    c.add_argument("--label", choices=["Clear", "Cloudy", "Hold"])
    c.add_argument("--period", choices=["night", "day"])
    c.add_argument("--reason", help="only reasons containing this text")
    c.add_argument("-n", type=int, default=16)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--out", type=Path)

    b = sub.add_parser("build-dataset", help="gather labelled frames into clear/ and cloudy/")
    b.add_argument("--autolabel", type=Path, help="autolabel output folder")
    b.add_argument("--hand", type=Path, nargs="*", default=[],
                   help="hand-sorted folders with Clear/ and Cloudy/ inside")
    b.add_argument("--out", type=Path, help="default: <data_dir>/datasets/<today>")
    b.add_argument("--max-size", type=int, default=640)
    b.add_argument("--night-only", action="store_true", help="leave out daytime autolabels")

    t = sub.add_parser("train", parents=[bnd], help="train a model into the models folder")
    t.add_argument("dataset", type=Path, help="folder with clear/ and cloudy/")
    t.add_argument("--name", help="default: model.<today>.onnx")
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--patience", type=int, default=5, help="stop after this many epochs without gain")
    t.add_argument("--unfreeze", action="store_true", help="train all layers (for a few thousand images+)")
    t.add_argument("--random-split", action="store_true", help="don't hold out whole nights")
    t.add_argument("--workers", type=int, default=4, help="image loading processes")

    e = sub.add_parser("evaluate", parents=[bnd], help="compare models")
    e.add_argument("--models", nargs="*", help="model names in models/ or paths (default: all)")
    e.add_argument("--heldout", type=Path, help="dataset: score the nights train held out")
    e.add_argument("--set", action="append", default=[], metavar="[NAME=]DIR",
                   help="a folder with Clear/ and Cloudy/ (repeatable)")
    e.add_argument("--thresholds", type=float, nargs="+", default=[0.5],
                   help="call Clear when P(clear) >= this (default 0.5)")
    args = ap.parse_args()
    cfg = Config(args.config)
    _logging(cfg.log_level)
    return {"run": cmd_run, "detect": cmd_detect, "import-model": cmd_import,
            "ha-stats": cmd_ha_stats, "autolabel": cmd_autolabel, "contact-sheet": cmd_contact_sheet,
            "build-dataset": cmd_build_dataset, "train": cmd_train,
            "evaluate": cmd_evaluate}[args.cmd](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
