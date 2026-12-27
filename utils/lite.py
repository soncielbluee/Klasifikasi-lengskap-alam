"""Mode ringan untuk server online: model TFLite tanpa TensorFlow penuh.

Aktif otomatis bila TensorFlow tidak terpasang (misalnya di Railway).
Di komputer yang punya TensorFlow, aplikasi tetap memakai model .keras.
"""
import importlib.util
import os
import threading

import numpy as np

ENABLED = os.environ.get("NATURELENS_LITE") == "1" or importlib.util.find_spec("tensorflow") is None


def _interpreter(path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:  # untuk pengujian di komputer yang punya TensorFlow
        import tensorflow as tf

        Interpreter = tf.lite.Interpreter
    return Interpreter(model_path=str(path), num_threads=2)


class _Output:
    """Meniru tensor: cukup punya .numpy()."""

    def __init__(self, array):
        self._array = array

    def numpy(self):
        return self._array


class LiteModel:
    def __init__(self, path):
        self._runner = _interpreter(path)
        self._runner.allocate_tensors()
        self._lock = threading.Lock()
        head = path.parent / "head.npz"
        self._weights = np.load(head)["weights"] if head.is_file() else None

    def run(self, batch):
        """Semua keluaran model untuk satu gambar, dipilah menurut jumlah dimensinya."""
        with self._lock:
            index = self._runner.get_input_details()[0]["index"]
            self._runner.set_tensor(index, np.asarray(batch, dtype="float32"))
            self._runner.invoke()
            return {len(o["shape"]): self._runner.get_tensor(o["index"]).copy()
                    for o in self._runner.get_output_details()}

    def __call__(self, batch, training=False):
        return _Output(self.run(batch)[2])

    def predict_on_batch(self, batch):
        return self.run(batch)[2]

    def heatmap(self, batch, class_index=None):
        """Grad-CAM untuk kepala GAP + Dense.

        Gradien logit kelas terhadap tiap feature map sama dengan bobot Dense
        kelas itu dibagi luas map, jadi hasil ternormalisasinya identik.
        """
        outputs = self.run(batch)
        features = outputs[4][0]
        if class_index is None:
            class_index = int(outputs[2][0].argmax())
        cam = np.maximum(features @ self._weights[:, class_index], 0)
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.astype("float32"), class_index
