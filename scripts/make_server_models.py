"""Ubah model terlatih menjadi TFLite untuk server online (tanpa training ulang).

  python scripts/make_server_models.py
"""
import sys
import tempfile

import numpy as np

import _bootstrap  # noqa: F401
import config
from utils import landscape_filter, lite, model_loader

import tensorflow as tf


def convert(model, outputs, path):
    """Simpan `model` (dengan daftar keluaran tertentu) sebagai TFLite."""
    wrapped = tf.keras.Model(model.inputs[0], outputs)
    size = wrapped.inputs[0].shape[1]
    with tempfile.TemporaryDirectory() as folder:
        wrapped.export(folder, input_signature=[tf.TensorSpec((1, size, size, 3), tf.float32)],
                       verbose=False)
        data = tf.lite.TFLiteConverter.from_saved_model(folder).convert()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"  tersimpan: {path.relative_to(config.BASE_DIR) if path.is_relative_to(config.BASE_DIR) else path}"
          f" ({len(data) / 1e6:.1f} MB)")
    return size


def verify(model, path, size, key):
    """Bandingkan hasil TFLite dengan model asli pada masukan acak."""
    light = lite.LiteModel(path)
    generator = np.random.default_rng(0)
    worst = 0.0
    for _ in range(3):
        batch = generator.random((1, size, size, 3)).astype("float32")
        original = np.asarray(model(batch, training=False))
        worst = max(worst, float(np.abs(original - light(batch).numpy()).max()))
    print(f"  cek {key}: selisih terbesar {worst:.6f}")
    if worst > 1e-3:
        sys.exit("Hasil TFLite berbeda dari model asli. Jangan di-deploy; kirim pesan ini.")


def main():
    for key in config.MODELS:
        print(f"{config.MODELS[key]['display_name']}")
        try:
            model, _ = model_loader.load(key)
        except model_loader.ModelNotAvailable as exc:
            sys.exit(str(exc))
        path = config.MODELS_DIR / key / "model.tflite"
        outputs = [model.outputs[0]]
        if key == "densenet121":
            names = [layer.name for layer in model.layers]
            outputs.append(model.layers[names.index("gap") - 1].output)
            weights = model.get_layer("logits").get_weights()[0]
            (path.parent).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path.parent / "head.npz", weights=weights)
        size = convert(model, outputs, path)
        verify(model, path, size, key)

    if landscape_filter.reference_path().is_file():
        print("Penyaring pemandangan")
        backbone = landscape_filter.backbone()
        path = config.MODELS_DIR / "backbone" / "model.tflite"
        size = convert(backbone, [backbone.outputs[0]], path)
        verify(backbone, path, size, "penyaring")
    else:
        print("Penyaring pemandangan belum dibuat, dilewati.")
    print("Selesai.")


if __name__ == "__main__":
    main()
