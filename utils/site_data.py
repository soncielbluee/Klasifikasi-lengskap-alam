"""Data untuk tampilan web: gambar, statistik dataset, dan hasil evaluasi."""
import json

import config
from utils import model_loader


def image_url(name):
    """Urutan prioritas: foto pilihan pengguna, foto dari dataset, lalu ilustrasi."""
    for folder in ("custom", "dataset"):
        for ext in ("jpg", "jpeg", "png", "webp"):
            path = config.STATIC_DIR / "images" / folder / f"{name}.{ext}"
            if path.is_file():
                return f"/static/images/{folder}/{path.name}?v={int(path.stat().st_mtime)}"
    return f"/static/images/illustrations/{name}.svg"


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def dataset_report():
    return read_json(config.DATASET_PROCESSED_DIR / "report.json")


def model_status():
    status = {}
    for key, cfg in config.MODELS.items():
        status[key] = {
            "name": cfg["display_name"],
            "available": model_loader.is_available(key),
            "metadata": model_loader.read_metadata(key),
            "command": model_loader.training_command(key),
        }
    return status


def evaluation(key):
    """Hasil evaluasi hanya ditampilkan bila berasal dari model yang sedang terpasang."""
    metrics = read_json(config.METRICS_DIR / f"{key}.json")
    metadata = model_loader.read_metadata(key)
    if not metrics or not metadata or not model_loader.is_available(key):
        return None
    if metrics.get("run_id") != metadata.get("run_id"):
        return None
    metrics["history"] = read_json(config.HISTORY_DIR / f"{key}.json")
    if metrics["history"] and metrics["history"].get("run_id") != metadata.get("run_id"):
        metrics["history"] = None
    return metrics
