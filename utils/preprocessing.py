"""Pembacaan gambar dan preprocessing.

Fungsi yang sama dipakai saat training, evaluasi, dan prediksi di web, sehingga
gambar selalu diperlakukan dengan cara yang identik.
"""
import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import config
from utils import lite

Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS


class InvalidImageError(ValueError):
    """Berkas bukan gambar yang valid."""


def open_image(source, allowed_formats=None):
    """Buka path atau bytes menjadi gambar RGB dengan orientasi EXIF diterapkan."""
    try:
        stream = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
        with Image.open(stream) as img:
            if allowed_formats and img.format not in allowed_formats:
                raise InvalidImageError("Isi berkas bukan JPG atau PNG.")
            if img.width * img.height > config.MAX_IMAGE_PIXELS:
                raise InvalidImageError("Resolusi gambar terlalu besar.")
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA", "P"):
                rgba = img.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                return Image.alpha_composite(background, rgba).convert("RGB")
            return img.convert("RGB")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("Gambar rusak atau formatnya tidak didukung.") from exc


def resize_array(img, size):
    """PIL RGB -> array uint8 (size, size, 3)."""
    return np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def normalize(batch, model_key):
    """Normalisasi batch piksel 0-255 sesuai model (array NumPy atau tensor)."""
    if model_key == "densenet121":
        if lite.ENABLED:  # rumus yang sama dengan preprocess_input DenseNet
            mean = np.array([0.485, 0.456, 0.406], dtype="float32")
            std = np.array([0.229, 0.224, 0.225], dtype="float32")
            return (batch.astype("float32") / 255.0 - mean) / std
        from tensorflow.keras.applications.densenet import preprocess_input

        if isinstance(batch, np.ndarray):
            batch = batch.astype("float32").copy()  # preprocess_input mengubah array di tempat
        return preprocess_input(batch)
    return batch / 255.0


def to_model_input(img, model_key, size):
    """Satu gambar PIL menjadi batch siap prediksi."""
    batch = resize_array(img, size).astype("float32")[None, ...]
    return normalize(batch, model_key)
