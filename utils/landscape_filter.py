"""Penyaring "apakah ini pemandangan?" untuk halaman Camera.

Model klasifikasi hanya mengenal lima kelas, jadi wajah atau benda pun akan
dipaksa masuk salah satunya. Penyaring ini membandingkan ciri gambar (DenseNet121
ImageNet, tanpa training) dengan ciri foto pemandangan di data train: bila tidak
mirip dengan satu pun, gambar dianggap bukan pemandangan.
"""
import os
import threading

import numpy as np

import config
from utils import lite, preprocessing

SIZE = 224
NEIGHBORS = 5
# Persentase foto pemandangan (validation) yang boleh tertolak saat menentukan ambang.
REJECT_PERCENTILE = 1.0

_lock = threading.Lock()
_backbone = None
_reference = None


def reference_path():
    return config.MODELS_DIR / "landscape_filter.npz"


def backbone():
    global _backbone
    with _lock:
        if _backbone is None and lite.ENABLED:
            _backbone = lite.LiteModel(config.MODELS_DIR / "backbone" / "model.tflite")
        if _backbone is None:
            import tensorflow as tf

            _backbone = tf.keras.applications.DenseNet121(
                include_top=False, pooling="avg", input_shape=(SIZE, SIZE, 3),
                weights=os.environ.get("NATURELENS_BACKBONE_WEIGHTS", "imagenet"))
    return _backbone


def features(images):
    """Daftar gambar PIL -> vektor ciri dengan panjang 1."""
    batch = np.concatenate([preprocessing.to_model_input(i, "densenet121", SIZE) for i in images])
    # predict_on_batch berjalan dalam mode graph sehingga hemat memori.
    output = np.asarray(backbone().predict_on_batch(batch))
    return output / np.linalg.norm(output, axis=1, keepdims=True)


def similarity(vectors, reference, neighbors=NEIGHBORS):
    """Rata-rata kemiripan cosine dengan `neighbors` foto referensi terdekat."""
    scores = vectors @ reference.T
    k = min(neighbors, reference.shape[0])
    return np.sort(scores, axis=1)[:, -k:].mean(axis=1)


def check(img):
    """Kembalikan hasil penyaringan, atau available=False bila belum dibuat."""
    global _reference
    path = reference_path()
    if not path.is_file() or (lite.ENABLED and not (config.MODELS_DIR / "backbone" / "model.tflite").is_file()):
        return {"available": False}
    stamp = path.stat().st_mtime_ns
    if _reference is None or _reference[0] != stamp:
        data = np.load(path)
        _reference = (stamp, data["features"].astype("float32"), float(data["threshold"]))
    _, reference, threshold = _reference
    score = float(similarity(features([img]), reference)[0])
    return {"available": True, "is_landscape": score >= threshold,
            "score": round(score, 3), "threshold": round(threshold, 3)}
