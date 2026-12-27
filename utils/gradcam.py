"""Grad-CAM (Selvaraju dkk., 2017).

Bobot tiap feature map = rata-rata gradien skor kelas (logit, sebelum softmax)
terhadap feature map tersebut; heatmap = ReLU(jumlah berbobot feature map).
"""
import cv2
import numpy as np
from PIL import Image


def target_layer_name(model):
    """Feature map konvolusional terakhir sebelum global pooling."""
    names = [layer.name for layer in model.layers]
    return names[names.index("gap") - 1]


def compute_heatmap(model, batch, class_index=None):
    """Kembalikan (heatmap 0..1 beresolusi feature map, indeks kelas)."""
    if hasattr(model, "heatmap"):  # mode ringan di server
        return model.heatmap(batch, class_index)

    import tensorflow as tf

    grad_model = tf.keras.Model(
        model.inputs[0],
        [model.get_layer(target_layer_name(model)).output, model.get_layer("logits").output],
    )
    with tf.GradientTape() as tape:
        features, logits = grad_model(tf.convert_to_tensor(batch), training=False)
        if isinstance(features, (list, tuple)):
            features = features[0]
        if class_index is None:
            class_index = int(tf.argmax(logits[0]))
        score = logits[:, class_index]
    gradients = tape.gradient(score, features)
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0].numpy()
    peak = cam.max()
    if peak > 0:
        cam = cam / peak
    return cam.astype("float32"), class_index


def render(img, cam):
    """Kembalikan (heatmap berwarna, overlay) seukuran gambar asli."""
    width, height = img.size
    resized = cv2.resize(cam, (width, height), interpolation=cv2.INTER_LINEAR)
    colored = cv2.applyColorMap(np.uint8(np.clip(resized, 0, 1) * 255), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    alpha = (0.15 + 0.45 * np.clip(resized, 0, 1))[..., None]
    overlay = np.asarray(img, dtype="float32") * (1 - alpha) + colored * alpha
    return Image.fromarray(colored), Image.fromarray(overlay.astype("uint8"))


def describe(cam, label):
    """Penjelasan sederhana yang diturunkan dari nilai heatmap."""
    if cam.max() <= 0:
        return (f"Grad-CAM tidak menemukan area yang mendorong skor kelas {label} secara positif, "
                "sehingga heatmap kosong. Ini bisa terjadi bila model ragu atau belum terlatih baik.")
    grid = cv2.resize(cam, (90, 90), interpolation=cv2.INTER_LINEAR)
    cells = grid.reshape(3, 30, 3, 30).mean(axis=(1, 3))
    row, col = np.unravel_index(int(cells.argmax()), cells.shape)
    vertical = ["atas", "tengah", "bawah"][row]
    horizontal = ["kiri", "tengah", "kanan"][col]
    place = "tengah" if vertical == horizontal == "tengah" else f"{vertical} {horizontal}"
    share = float((grid >= 0.5).mean()) * 100
    spread = "terpusat pada area kecil" if share < 15 else "mencakup beberapa bagian" if share < 45 else "tersebar luas"
    return (f"Perhatian model paling kuat di bagian {place} gambar dan {spread} "
            f"(sekitar {share:.0f}% luas gambar bernilai tinggi). Warna merah menandai area yang paling "
            f"mendorong prediksi {label}; biru berarti hampir tidak berpengaruh. Grad-CAM menunjukkan "
            "letak perhatian, bukan bukti bahwa model memahami objeknya.")
