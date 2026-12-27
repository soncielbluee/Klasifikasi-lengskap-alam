"""Pembacaan struktur dataset asli dan pipeline tf.data.

Struktur dataset tidak diasumsikan: fungsi discover() mencari sendiri folder
train/validation/test yang berisi folder kelas, atau berkas TFRecords.
"""
import os
import re
from pathlib import Path

import numpy as np

import config
from utils import preprocessing

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}

SPLIT_ALIASES = {
    "train": {"train", "training", "traindata", "trainingdata"},
    "val": {"val", "valid", "validation", "validationdata", "validdata", "valdata"},
    "test": {"test", "testing", "testdata", "testingdata"},
}


class DatasetError(RuntimeError):
    """Masalah pada dataset, dengan pesan yang bisa dibaca pengguna."""


def _key(name):
    return re.sub(r"[^a-z]", "", name.lower())


def split_of(name):
    key = _key(name)
    for split, aliases in SPLIT_ALIASES.items():
        if key in aliases:
            return split
    return None


def class_of(name):
    key = _key(name)
    for cls in config.CLASS_NAMES:
        low = cls.lower()
        if key in (low, low + "s", low + "al"):
            return cls
    return None


def _is_tfrecord(filename):
    low = filename.lower()
    return ".tfrec" in low or low.endswith(".tfr")


def discover(root):
    """Cari gambar dan TFRecords di bawah `root`.

    Mengembalikan (images, tfrecords):
      images[split][kelas]  -> daftar Path gambar
      tfrecords[split]      -> daftar Path berkas TFRecords
    """
    root = Path(root)
    if not root.is_dir():
        raise DatasetError(f"Folder dataset tidak ditemukan: {root}")
    images = {s: {c: [] for c in config.CLASS_NAMES} for s in config.SPLIT_TARGETS}
    tfrecords = {s: [] for s in config.SPLIT_TARGETS}
    for current, dirs, files in os.walk(root):
        dirs.sort()
        parts = Path(current).relative_to(root).parts
        # Bila `root` sendiri adalah folder split, namanya ikut diperhitungkan.
        all_parts = (root.name,) + parts
        for name in sorted(files):
            path = Path(current) / name
            if _is_tfrecord(name):
                tokens = list(all_parts) + re.split(r"[^A-Za-z]+", name)
                split = next((split_of(t) for t in reversed(tokens) if split_of(t)), None)
                if split:
                    tfrecords[split].append(path)
            elif path.suffix.lower() in IMAGE_EXTENSIONS and len(all_parts) >= 2:
                cls = class_of(all_parts[-1])
                split = next((split_of(p) for p in reversed(all_parts[:-1]) if split_of(p)), None)
                if cls and split:
                    images[split][cls].append(path)
    return images, tfrecords


def has_all_images(images):
    return all(images[s][c] for s in images for c in config.CLASS_NAMES)


# TFRecords --------------------------------------------------------------------

def _image_bytes_from_features(features):
    """Ambil gambar dari satu tf.train.Example, apa pun nama fiturnya."""
    import io

    import tensorflow as tf
    from PIL import Image

    byte_values = {
        name: f.bytes_list.value[0]
        for name, f in features.items()
        if f.WhichOneof("kind") == "bytes_list" and f.bytes_list.value
    }
    for value in byte_values.values():
        if value[:3] == b"\xff\xd8\xff" or value[:8] == b"\x89PNG\r\n\x1a\n":
            return value

    def ints(*names):
        for n in names:
            if n in features and features[n].int64_list.value:
                return int(features[n].int64_list.value[0])
        return None

    # Alternatif: tensor terserialisasi atau piksel mentah.
    for value in sorted(byte_values.values(), key=len, reverse=True):
        array = None
        for dtype in (tf.uint8, tf.float32):
            try:
                array = tf.io.parse_tensor(value, out_type=dtype).numpy()
                break
            except (tf.errors.InvalidArgumentError, ValueError):
                continue
        if array is None:
            h, w = ints("height", "image/height"), ints("width", "image/width")
            if h and w and len(value) == h * w * 3:
                array = np.frombuffer(value, np.uint8).reshape(h, w, 3)
        if array is not None and array.ndim == 3 and array.shape[-1] == 3:
            if array.dtype != np.uint8:
                if array.min() < 0:
                    raise DatasetError("Piksel TFRecords sudah dinormalisasi (bernilai negatif). Gunakan folder gambar.")
                scale = 255.0 if array.max() <= 1.0 else 1.0
                array = np.clip(array * scale, 0, 255).astype(np.uint8)
            buffer = io.BytesIO()
            Image.fromarray(array).save(buffer, "PNG")
            return buffer.getvalue()
    return None


def _label_from_features(features, path, label_map):
    """Tentukan nama kelas dari satu record, atau None bila tidak pasti."""
    for name, f in features.items():
        if f.WhichOneof("kind") == "bytes_list" and f.bytes_list.value:
            value = f.bytes_list.value[0]
            if len(value) < 64:
                cls = class_of(value.decode("utf-8", "ignore"))
                if cls:
                    return cls
    from_name = {class_of(t) for t in re.split(r"[^A-Za-z]+", Path(path).name)} - {None}
    if len(from_name) == 1:
        return from_name.pop()
    if not label_map:
        return None
    ignore = {"height", "width", "depth", "channels"}
    keys = [k for k in features if _key(k.split("/")[-1]) not in ignore]
    keys.sort(key=lambda k: not any(w in k.lower() for w in ("label", "class", "target")))
    for name in keys:
        f = features[name]
        kind = f.WhichOneof("kind")
        if kind == "int64_list":
            values = list(f.int64_list.value)
        elif kind == "float_list":
            values = list(f.float_list.value)
        else:
            continue
        if len(values) == 1:
            return label_map.get(int(values[0]))
        if len(values) == len(config.CLASS_NAMES) and sorted(values)[-2:] == [0, 1]:
            return label_map.get(values.index(1))
    return None


def iter_tfrecord(path):
    """Hasilkan dict fitur untuk setiap record."""
    import tensorflow as tf

    with open(path, "rb") as handle:
        head = handle.read(2)
    compression = "GZIP" if head == b"\x1f\x8b" else ""
    for raw in tf.data.TFRecordDataset(str(path), compression_type=compression):
        yield tf.train.Example.FromString(raw.numpy()).features.feature


def extract_tfrecords(tfrecords, out_dir, label_map=None):
    """Ekstrak TFRecords menjadi berkas gambar; hasilnya sama bentuknya dengan discover()."""
    label_map = label_map or config.TFRECORD_LABEL_MAP
    missing = [s for s in config.SPLIT_TARGETS if not tfrecords[s]]
    if missing:
        raise DatasetError(f"TFRecords untuk split {', '.join(missing)} tidak ditemukan.")
    images = {s: {c: [] for c in config.CLASS_NAMES} for s in config.SPLIT_TARGETS}
    for split, files in tfrecords.items():
        for file_no, path in enumerate(files):
            print(f"  Membaca {path.name} ({split}) ...", flush=True)
            for index, features in enumerate(iter_tfrecord(path)):
                data = _image_bytes_from_features(features)
                if data is None:
                    raise DatasetError(
                        f"Tidak menemukan gambar pada {path.name}. Fitur yang ada: {sorted(features)}"
                    )
                cls = _label_from_features(features, path, label_map)
                if cls is None:
                    raise DatasetError(
                        f"Kelas pada {path.name} tidak bisa dipastikan (fitur: {sorted(features)}). "
                        "Jalankan scripts/inspect_dataset.py lalu isi TFRECORD_LABEL_MAP di config.py."
                    )
                ext = ".jpg" if data[:2] == b"\xff\xd8" else ".png"
                target = Path(out_dir) / split / cls / f"{file_no:03d}_{index:06d}{ext}"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                images[split][cls].append(target)
    return images


# Pipeline tf.data --------------------------------------------------------------

def list_processed(split, limit_per_class=None):
    """Daftar (path, label) dari dataset/processed secara berurutan."""
    paths, labels = [], []
    for index, cls in enumerate(config.CLASS_NAMES):
        folder = config.DATASET_PROCESSED_DIR / split / cls
        files = sorted(p for p in folder.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            raise DatasetError(
                f"Dataset belum disiapkan ({folder} kosong). Jalankan: python scripts/prepare_dataset.py"
            )
        files = files[:limit_per_class] if limit_per_class else files
        paths += [str(p) for p in files]
        labels += [index] * len(files)
    return paths, labels


def make_dataset(split, model_key, batch_size, training=False, limit_per_class=None, seed=None):
    """Buat tf.data.Dataset. Mengembalikan (dataset, label_asli)."""
    import tensorflow as tf

    seed = config.RANDOM_SEED if seed is None else seed
    size = config.MODELS[model_key]["image_size"]
    paths, labels = list_processed(split, limit_per_class)

    def load(path):
        return preprocessing.resize_array(preprocessing.open_image(path.decode()), size)

    def tf_load(path, label):
        image = tf.numpy_function(load, [path], tf.uint8)
        image.set_shape((size, size, 3))
        return image, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(tf_load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)

    augment = None
    if training:
        layers = tf.keras.layers
        augment = tf.keras.Sequential([
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(0.04, seed=seed),
            layers.RandomZoom(0.1, seed=seed),
            layers.RandomContrast(0.15, seed=seed),
        ])

    def finish(images, batch_labels):
        images = tf.cast(images, tf.float32)
        if augment is not None:
            images = tf.clip_by_value(augment(images, training=True), 0.0, 255.0)
        return preprocessing.normalize(images, model_key), tf.one_hot(batch_labels, len(config.CLASS_NAMES))

    return ds.map(finish).prefetch(tf.data.AUTOTUNE), np.array(labels)
