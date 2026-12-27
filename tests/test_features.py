"""Uji Image Quality Check dan endpoint perbandingan."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as web
import config
from utils import quality


def photo(size=(400, 300), seed=0):
    """Pola bertekstur dengan kecerahan sedang."""
    blocks = np.random.default_rng(seed).integers(50, 200, (size[1] // 4, size[0] // 4, 3), dtype=np.uint8)
    return Image.fromarray(blocks).resize(size, Image.NEAREST)


def post(url, img):
    buffer = io.BytesIO()
    img.save(buffer, "PNG")
    buffer.seek(0)
    return web.app.test_client().post(url, data={"image": (buffer, "a.png")})


def test_good_image():
    assert quality.assess(photo())["level"] == "good"


@pytest.mark.parametrize("img,name", [
    (photo((120, 90)), "Resolusi"),
    (photo().filter(ImageFilter.GaussianBlur(8)), "Ketajaman"),
    (photo().point(lambda v: v // 8), "Kecerahan"),
    (photo().point(lambda v: min(255, v + 190)), "Kecerahan"),
])
def test_poor_images(img, name):
    report = quality.assess(img)
    assert report["level"] == "poor"
    assert next(c for c in report["checks"] if c["name"] == name)["level"] == "poor"


def test_quality_endpoint():
    assert post("/quality-check", photo()).get_json()["title"] == "Good Quality"
    bad = web.app.test_client().post("/quality-check", data={"image": (io.BytesIO(b"x"), "a.jpg")})
    assert bad.status_code == 400


def test_compare_needs_models(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    assert post("/predict-compare", photo()).status_code == 503
    assert web.app.test_client().post("/prepare-models").status_code == 503


def test_landscape_similarity():
    from utils import landscape_filter

    reference = np.eye(8, dtype="float32")[:4]
    scores = landscape_filter.similarity(np.eye(8, dtype="float32")[[0, 7]], reference, neighbors=1)
    assert scores[0] == 1 and scores[1] == 0


def test_landscape_check_without_filter(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    assert post("/landscape-check", photo()).get_json() == {"available": False}
