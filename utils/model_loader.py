"""Memuat model terlatih beserta metadatanya (dengan cache di memori)."""
import json
import threading

import config
from utils import lite


class ModelNotAvailable(RuntimeError):
    """Model belum dilatih atau berkasnya tidak lengkap."""


_cache = {}
_lock = threading.Lock()


def model_path(key):
    return config.MODELS_DIR / key / ("model.tflite" if lite.ENABLED else "model.keras")


def metadata_path(key):
    return config.MODELS_DIR / key / "metadata.json"


def is_available(key):
    return model_path(key).is_file() and metadata_path(key).is_file()


def read_metadata(key):
    try:
        return json.loads(metadata_path(key).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def training_command(key):
    extra = " --fine-tune" if key == "densenet121" else ""
    return f"python scripts/train.py --model {key}{extra}"


def load(key):
    """Kembalikan (model, metadata). Dimuat ulang otomatis setelah training baru."""
    if key not in config.MODELS:
        raise ModelNotAvailable("Pilihan model tidak dikenal.")
    name = config.MODELS[key]["display_name"]
    metadata = read_metadata(key)
    if not is_available(key) or metadata is None:
        raise ModelNotAvailable(f"Model {name} belum dilatih. Jalankan: {training_command(key)}")
    if metadata.get("class_names") != config.CLASS_NAMES:
        raise ModelNotAvailable(f"Urutan kelas model {name} tidak cocok dengan config.py. Latih ulang model.")
    with _lock:
        stamp = model_path(key).stat().st_mtime_ns
        cached = _cache.get(key)
        if cached is None or cached[0] != stamp:
            try:
                if lite.ENABLED:
                    model = lite.LiteModel(model_path(key))
                else:
                    import tensorflow as tf

                    model = tf.keras.models.load_model(model_path(key), compile=False)
            except Exception as exc:  # berkas rusak atau versi TensorFlow berbeda
                raise ModelNotAvailable(f"Model {name} gagal dimuat: {exc}. Latih ulang model.") from exc
            _cache[key] = cached = (stamp, model)
    return cached[1], metadata
