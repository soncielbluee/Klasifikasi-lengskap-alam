"""Konfigurasi NatureLens AI.

Semua lokasi folder dan parameter penting ada di sini. Lokasi dataset juga bisa
diganti lewat variabel lingkungan NATURELENS_DATASET atau opsi --source.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _path(env_name, default):
    return Path(os.environ.get(env_name) or default).expanduser().resolve()


# Lokasi data ----------------------------------------------------------------
# Contoh Windows: set NATURELENS_DATASET=D:\Data\Landscape Classification
DATASET_ORIGINAL_DIR = _path("NATURELENS_DATASET", BASE_DIR / "dataset" / "original")
DATASET_PROCESSED_DIR = _path("NATURELENS_PROCESSED", BASE_DIR / "dataset" / "processed")
MODELS_DIR = _path("NATURELENS_MODELS", BASE_DIR / "models")
RESULTS_DIR = _path("NATURELENS_RESULTS", BASE_DIR / "results")
METRICS_DIR = RESULTS_DIR / "metrics"
CONFUSION_DIR = RESULTS_DIR / "confusion_matrix"
HISTORY_DIR = RESULTS_DIR / "training_history"
STATIC_DIR = BASE_DIR / "static"
STATIC_RESULTS_DIR = STATIC_DIR / "results"

# Kelas dan pembagian dataset --------------------------------------------------
CLASS_NAMES = ["Coast", "Desert", "Forest", "Glacier", "Mountain"]
SPLIT_TARGETS = {"train": 1000, "val": 150, "test": 50}  # jumlah gambar PER KELAS
RANDOM_SEED = 42

# Hanya dipakai bila dataset HANYA berupa TFRecords dengan label angka tanpa
# nama kelas. Jalankan scripts/inspect_dataset.py lebih dulu, lalu isi, misalnya:
# TFRECORD_LABEL_MAP = {0: "Coast", 1: "Desert", 2: "Forest", 3: "Glacier", 4: "Mountain"}
TFRECORD_LABEL_MAP = None

# Model ------------------------------------------------------------------------
MODELS = {
    "custom_cnn": {
        "display_name": "Custom CNN",
        "image_size": 160,
        "epochs": 30,
        "learning_rate": 1e-3,
    },
    "densenet121": {
        "display_name": "DenseNet121",
        "image_size": 224,
        "epochs": 15,
        "learning_rate": 1e-3,
        "fine_tune_epochs": 10,
        "fine_tune_layers": 60,
        "fine_tune_learning_rate": 1e-5,
    },
}
BATCH_SIZE = 32

# Web --------------------------------------------------------------------------
HOST = "127.0.0.1"
PORT = 5000
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_UPLOAD_MB = 8
MAX_IMAGE_PIXELS = 40_000_000
