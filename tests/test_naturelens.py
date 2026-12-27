"""Uji otomatis dengan gambar acak sementara (bukan data penelitian).

Jalankan: pip install pytest  lalu  python -m pytest tests -q
"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import app as web
import config
import prepare_dataset
from utils import data_loader

FOLDERS = {"train": "Training Data", "val": "Validation Data", "test": "Testing Data"}
TARGETS = {"train": 4, "val": 2, "test": 2}


def noise(seed):
    pixels = np.random.default_rng(seed).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def make_source(root, extra=2):
    seed = 0
    for split, folder in FOLDERS.items():
        for cls in config.CLASS_NAMES:
            target = root / "Landscape Classification" / folder / cls
            target.mkdir(parents=True)
            for i in range(TARGETS[split] + extra):
                seed += 1
                noise(seed).save(target / f"{i}.png")
    return root


@pytest.fixture(autouse=True)
def small_targets(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SPLIT_TARGETS", TARGETS)
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "METRICS_DIR", tmp_path / "metrics")


def hashes(folder):
    return {str(p.relative_to(folder)): prepare_dataset.fingerprints(p)[0]
            for p in folder.rglob("*.png")}


def test_counts_reproducible_and_verified(tmp_path):
    source = make_source(tmp_path / "src")
    first = prepare_dataset.prepare(source, tmp_path / "a")
    prepare_dataset.prepare(source, tmp_path / "b")
    assert first["total"] == 5 * sum(TARGETS.values())
    assert hashes(tmp_path / "a") == hashes(tmp_path / "b")
    prepare_dataset.verify(tmp_path / "a")


def test_no_leakage(tmp_path):
    source = make_source(tmp_path / "src")
    base = source / "Landscape Classification"
    for i in range(TARGETS["test"] + 2):  # seluruh test juga disalin ke train
        data = (base / "Testing Data" / "Coast" / f"{i}.png").read_bytes()
        (base / "Training Data" / "Coast" / f"dup{i}.png").write_bytes(data)
    prepare_dataset.prepare(source, tmp_path / "out")
    files = hashes(tmp_path / "out")
    assert len(set(files.values())) == len(files)


def test_shortage_is_an_error(tmp_path):
    source = make_source(tmp_path / "src", extra=-1)
    with pytest.raises(data_loader.DatasetError, match="tidak mencukupi"):
        prepare_dataset.prepare(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_refuses_to_delete_foreign_folder(tmp_path):
    source = make_source(tmp_path / "src")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "skripsi.docx").write_text("penting")
    with pytest.raises(data_loader.DatasetError):
        prepare_dataset.prepare(source, tmp_path / "out")
    assert (tmp_path / "out" / "skripsi.docx").exists()


def test_reads_tfrecords(tmp_path):
    tf = pytest.importorskip("tensorflow")
    seed = 0
    for split, folder in FOLDERS.items():
        target = tmp_path / "src" / "TFRecords" / folder
        target.mkdir(parents=True)
        with tf.io.TFRecordWriter(str(target / "data.tfrecord")) as writer:
            for label in range(5):
                for _ in range(TARGETS[split] + 1):
                    seed += 1
                    buffer = io.BytesIO()
                    noise(seed).save(buffer, "JPEG")
                    feature = {
                        "image": tf.train.Feature(bytes_list=tf.train.BytesList(value=[buffer.getvalue()])),
                        "label": tf.train.Feature(int64_list=tf.train.Int64List(value=[label])),
                    }
                    writer.write(tf.train.Example(features=tf.train.Features(feature=feature)).SerializeToString())
    with pytest.raises(data_loader.DatasetError, match="TFRECORD_LABEL_MAP"):
        prepare_dataset.prepare(tmp_path / "src", tmp_path / "out")
    config.TFRECORD_LABEL_MAP = dict(enumerate(config.CLASS_NAMES))
    try:
        report = prepare_dataset.prepare(tmp_path / "src", tmp_path / "out")
    finally:
        config.TFRECORD_LABEL_MAP = None
    assert report["source_format"] == "TFRecords" and report["total"] == 40


@pytest.mark.parametrize("url", ["/", "/classification", "/camera", "/comparison",
                                 "/gradcam", "/explorer", "/about"])
def test_pages(url):
    assert web.app.test_client().get(url).status_code == 200


@pytest.mark.parametrize("url", ["/predict", "/predict-camera", "/gradcam/analyze"])
def test_no_model_means_no_prediction(url):
    buffer = io.BytesIO()
    noise(1).save(buffer, "JPEG")
    buffer.seek(0)
    response = web.app.test_client().post(url, data={"image": (buffer, "a.jpg")})
    assert response.status_code == 503
    assert "train.py" in response.get_json()["error"]


@pytest.mark.parametrize("name,data", [("a.gif", b"GIF89a"), ("a.jpg", b"bukan gambar"), ("a.png", b"")])
def test_rejects_bad_upload(name, data):
    response = web.app.test_client().post("/predict", data={"image": (io.BytesIO(data), name)})
    assert response.status_code == 400


def test_rejects_large_upload():
    big = io.BytesIO(b"0" * (config.MAX_UPLOAD_MB * 1024 * 1024 + 1))
    response = web.app.test_client().post("/predict", data={"image": (big, "a.jpg")})
    assert response.status_code == 413
