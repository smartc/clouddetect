import json
import shutil
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def cfg(tmp_path):
    """A Config in a temp folder, with the real models copied in if there are any."""
    from clouddetect.config import Config

    models = tmp_path / "models"
    models.mkdir()
    for p in (ROOT / "models").glob("*"):
        shutil.copy(p, models / p.name)
    conf = tmp_path / "config.json"
    conf.write_text(json.dumps({"data_dir": str(tmp_path / "data"), "models_dir": str(models),
                                "alpaca": {"port": 0, "discovery": False}}))
    return Config(conf)


@pytest.fixture
def sky_jpg(tmp_path):
    p = tmp_path / "sky.jpg"
    Image.new("RGB", (400, 400), (10, 10, 30)).save(p)
    return p


def has_models():
    return any((ROOT / "models").glob("*.onnx"))
