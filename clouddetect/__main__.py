"""Command line.

    python -m clouddetect run                      # the service
    python -m clouddetect detect IMAGE [--model M] # score one image and exit
    python -m clouddetect import-model X.onnx [--data X.onnx.data] [--name N] [--trained YYYY-MM-DD] [--val-acc 97.1]
"""

from __future__ import annotations

import argparse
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
    args = ap.parse_args()
    cfg = Config(args.config)
    _logging(cfg.log_level)
    return {"run": cmd_run, "detect": cmd_detect, "import-model": cmd_import}[args.cmd](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
